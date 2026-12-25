"""批量运行任务集中的全部 Agent 拓扑，并使用 AdaRubric 统一评分。

推荐从仓库根目录执行：

    python ai_for_dian/run_experiment.py --experiment-id full-v1

脚本默认读取 ``data/tasks.jsonl``，运行 T0-T4，每个任务完成后立即保存原始
轨迹和评分结果。重复使用同一个 experiment-id 时，已有结果会被跳过，从而支持
断点续跑；传入 ``--overwrite`` 可重新运行。
"""

from __future__ import annotations
from requirement_policy import quality_assessment, REQUIREMENT_PRIORITY_VERSION

import argparse
import asyncio
import csv
import hashlib
import json
import os
import re
import shutil
import urllib.parse
import uuid
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent

from adarubric import (  # noqa: E402
    AdaRubricConfig,
    AdaRubricPipeline,
    DynamicRubric,
    EvaluationRun,
    TaskDescription,
    Trajectory,
    TrajectoryStep,
)
from adarubric.config import (  # noqa: E402
    EvaluatorConfig,
    FilterConfig,
    GeneratorConfig,
    LLMConfig,
)
from adarubric.core.exceptions import RubricGenerationError  # noqa: E402
from adarubric.reward import DPOPairGenerator  # noqa: E402
from agent_tools import (  # noqa: E402
    FUNCTIONAL_ALIAS_TOOL_POLICY,
    TOOL_ROLE_POLICY_VERSION,
    TOOL_POLICY_VERSION,
    TOPOLOGY_ROLE_TOOL_POLICY,
    ToolConfig,
    ToolRegistry,
    build_tool_registry,
)
from agent_system import TOPOLOGIES, create_agent_network  # noqa: E402
from functional_aliases import (  # noqa: E402
    FUNCTIONAL_ALIAS_POLICY_VERSION,
    resolve_functional_aliases,
)
from handoff_policy import HANDOFF_POLICY_VERSION  # noqa: E402
from context_preload import (  # noqa: E402
    CONTEXT_PRELOAD_POLICY_VERSION,
    preload_task_context,
)
from delivery_profiles import (  # noqa: E402
    DELIVERY_PROFILE_POLICY_VERSION,
    build_delivery_manifest,
    classify_delivery_issues,
    delivery_contract_text,
    requires_inline_complete_source,
    resolve_delivery_profiles,
    resolve_logical_deliverables,
    source_artifact_contents,
    task_execution_prompt,
    task_requires_feedback_loop,
    validate_final_delivery,
)
from run_agent_network import (  # noqa: E402
    AgentNetworkRunner,
    _build_executed_json_evidence,
    OpenAICompatibleClient,
    load_environment,
    load_team_info,
    task_requires_team_info,
)
from task_dataset import read_jsonl  # noqa: E402
from policy_registry import (  # noqa: E402
    ADAPTIVE_POLICY_VERSION,
    ARTIFACT_OUTPUT_DIRECTORY,
    EVALUATION_POLICY_VERSION,
    EXECUTION_ATTEMPT_RETENTION,
    FINAL_ANSWER_INLINE_SOURCE_MAX_CHARS,
    FINALIZER_PROSE_MAX_CHARS,
    FINALIZER_VERSION,
    RUBRIC_POLICY_VERSION,
    TASK_REQUIREMENT_POLICY_VERSION,
    load_current_policy,
    validate_execution_plan,
    validate_runtime_config,
)


ALL_TOPOLOGIES = tuple(TOPOLOGIES)
RUBRIC_REVIEW_SCHEMA_VERSION = "1"
ACTIVE_POLICY = load_current_policy()


class ToolInfrastructureError(RuntimeError):
    """All external evidence calls failed for transient infrastructure reasons."""


class IncompatibleTopologyError(RuntimeError):
    """The topology cannot host the audited functional aliases."""

FINALIZER_SYSTEM_PROMPT = """\
你是所有 Agent 拓扑共享的最终答案整理器。你的唯一任务是把候选输出整理为直接回答用户的最终交付。

严格规则：
1. 只能使用候选输出中已经出现的信息，不得补充新事实、数字、链接或结论。
2. 删除内部调度、任务派发、轮次记录和未执行的计划；但若用户原始任务明确要求多个角色、
   阶段或角色交接成果，必须保留面向用户可见的角色分工、各阶段产物和验证结论，不能把它们
   当作内部噪声删除。
3. 若候选输出冲突，采用有明确证据或更保守的说法；无法裁决时明确说明不确定性。
4. 保留完成用户任务所需的关键内容，合并重复信息，结构清晰、语言直接。
5. 只输出面向用户的答案正文，不要解释你的整理过程，不要提及“候选输出”、拓扑编号或内部
   调度机制。用户明确要求的角色名称和角色产物不属于内部拓扑信息。
6. 候选中已有可用的 Markdown、Mermaid、ASCII 图、表格、代码或 JSON 时，必须原样保留其
   完整内容，并把它视为已经交付的实际产物。除非用户明确指定必须提供 PNG、SVG 或独立文件，
   删除“尚未生成正式图片/以后补制/需要后续绘图”等与现有交付相矛盾的表述；不得用这种表述
   把已交付产物降格为计划。
7. 用户明确要求图表时，检查候选图表是否覆盖支撑主要结论的关键指标。若候选文本或表格已经
   给出这些指标的数值，而现有图表只覆盖其中一部分，应仅使用候选中已有数值补成标注明确、
   可直接查看的 Mermaid 或 ASCII 图；至少写清指标名、单位、比较对象和样本量。不得引入候选
   中没有的新数据，也不能用数据表或流程图冒充所要求的对比图。
8. 用户消息后会提供经过人工审核的“必须覆盖项”。输出前逐项核对，每一项都必须在最终答案中
   有可定位的内容；候选中确实没有相应信息时，必须明确指出缺失，不能静默省略或伪造补齐。
9. 多 Agent 任务必须保留不同真实 Agent 的角色名称、各自产物、交接关系与整合结论。不得把
   多个角色的工作改写成一个 Agent 的自述，也不得声称不存在于候选轨迹中的协作已经发生。
10. 若任务要求根据测试或评审反馈修改产物，必须先呈现初始产物和首次测试；发现问题时，再按
    “问题—负责角色修正—修正后复测结论”的顺序呈现闭环。若题目是条件式修改且首次测试真实
    全部通过，保留测试证据并明确无需修改，不得伪造失败。候选缺少必需步骤时应明确标出。
11. 多 Agent 答案按人工审核必答项建立可定位的小节；每节保留对应角色的具体正文、文件或证据，
    不能只留下角色名称、摘要或“已完成”声明。最后再给出交接关系和整合结论。
12. 代码协作任务必须保持同一产物链：实现角色生成明确文件，测试角色读取并运行该文件，修正角色
    修改同一文件，复测仍针对修正版文件。答案保留文件名、命令、实际结果；不得把不同示例拼成闭环。
13. 必须给每个必答项预留输出篇幅，不能让前面的长表格或资料清单挤掉后续必答项。文本型多 Agent
    任务应提炼重复内容，每项保留足以独立使用的具体结果，但不要逐字复制多个版本的相同正文。
14. 若必答项要求交付“最终完整代码”，必须把程序提供的权威源码快照逐字放入对应语言的完整代码块；
    文件路径、哈希、接口摘要、补丁、伪代码和运行命令都不能替代完整源码。不得省略或截断源码。
"""


def _valid_json_fenced_sections(answer: str) -> tuple[str, ...]:
    """Return exact, line-anchored JSON fences that parse successfully."""

    sections: list[str] = []
    for match in re.finditer(
        r"(?ms)^```json[ \t]*\r?\n(?P<body>.*?)^```[ \t]*(?:\r?\n|$)",
        answer,
        re.I,
    ):
        body = match.group("body")
        try:
            json.loads(body)
        except json.JSONDecodeError:
            continue
        sections.append(f"```json\n{body.rstrip()}\n```")
    return tuple(sections)


def _executed_json_fenced_sections(
    report: Mapping[str, Any],
) -> tuple[str, ...]:
    """Render the single authoritative JSON value selected from execution."""

    evidence = (
        dict(report.get("executed_json_evidence", {}))
        if isinstance(report.get("executed_json_evidence"), Mapping)
        else _build_executed_json_evidence(report)
    )
    if not isinstance(evidence, Mapping) or not isinstance(
        evidence.get("json_value"), (dict, list)
    ):
        return ()
    body = json.dumps(
        evidence["json_value"],
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    return (f"```json\n{body}\n```",)


def _enforce_authoritative_executed_json(
    answer: str,
    report: Mapping[str, Any],
) -> str:
    """Replace model-authored JSON fences with current-hash execution output."""

    sections = _executed_json_fenced_sections(report)
    if not sections:
        return answer
    without_json = re.sub(
        r"(?ms)^```json[ \t]*\r?\n.*?^```[ \t]*(?:\r?\n|$)",
        "",
        answer,
        flags=re.I,
    )
    without_json = re.sub(
        r"(?m)^##[ \t]*当前源码真实执行JSON[ \t]*$",
        "",
        without_json,
    )
    without_json = re.sub(r"\n{3,}", "\n\n", without_json).rstrip()
    return without_json + "\n\n## 当前源码真实执行JSON\n\n" + sections[0]


def _restore_executed_json_example(
    answer: str,
    preserved_sections: Sequence[str],
) -> str:
    """Keep a valid example from being lost during repair/staged synthesis."""

    if _valid_json_fenced_sections(answer) or not preserved_sections:
        return answer
    return answer.rstrip() + "\n\n## 实际JSON输出示例\n\n" + preserved_sections[-1]


def utc_now() -> str:
    """返回可排序、带时区的 UTC 时间。"""

    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """原子写入 JSON，避免进程中断后留下半个结果文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """原子写入 JSONL，重建文件时不会产生重复偏好对。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    """读取一个必须为 JSON 对象的结果文件。"""

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 的顶层必须是 JSON 对象")
    return value


def append_failure(path: Path, payload: Mapping[str, Any]) -> None:
    """追加一条失败记录；失败不会覆盖此前成功保存的结果。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def smoke_delivery_error(report: Mapping[str, Any]) -> str | None:
    """Return a deterministic smoke failure instead of treating raw as pass."""

    delivery_validation = report.get("delivery_validation", {})
    if not isinstance(delivery_validation, Mapping):
        return None
    if delivery_validation.get("passed") is not False:
        return None
    issues = delivery_validation.get("issues", [])
    normalized = (
        list(issues) if isinstance(issues, (list, tuple)) else [str(issues)]
    )
    return "确定性交付校验失败：" + json.dumps(normalized, ensure_ascii=False)


def archive_stale_file(
    path: Path,
    *,
    archive_root: Path,
    reason: str,
) -> Path:
    """把陈旧结果移入可恢复归档，并保存失效原因。"""

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive_root.mkdir(parents=True, exist_ok=True)
    destination = archive_root / f"{path.stem}-{timestamp}{path.suffix}"
    path.replace(destination)
    write_json_atomic(
        destination.with_suffix(destination.suffix + ".meta.json"),
        {
            "archived_at": utc_now(),
            "original_path": str(path),
            "reason": reason,
        },
    )
    return destination


def create_execution_attempt_directory(
    trajectory_root: Path,
    *,
    model: str,
    run_id: str,
) -> tuple[Path, tuple[str, ...]]:
    """Create an isolated workspace and retain only the six newest attempts.

    The directory is allocated only immediately before a real topology execution;
    cache hits never call this function. Retention is scoped to one
    task/topology/repeat root, independent of model name, so the total cannot grow
    beyond ``EXECUTION_ATTEMPT_RETENTION`` even after switching models.
    """

    root = trajectory_root.resolve()
    attempts_root = (root / "attempts").resolve()
    if root not in (attempts_root, *attempts_root.parents):
        raise ValueError(f"执行目录越出轨迹根目录：{attempts_root}")
    attempts_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    attempt_id = f"attempt-{timestamp}-{uuid.uuid4().hex[:12]}"
    attempt_dir = attempts_root / attempt_id
    attempt_dir.mkdir(exist_ok=False)
    write_json_atomic(
        attempt_dir / ".execution_attempt.json",
        {
            "schema_version": "1",
            "attempt_id": attempt_id,
            "created_at": utc_now(),
            "model": model,
            "run_id": run_id,
        },
    )

    candidates = sorted(
        (item for item in attempts_root.iterdir() if item.is_dir()),
        key=lambda item: item.name,
    )
    removed: list[str] = []
    while len(candidates) > EXECUTION_ATTEMPT_RETENTION:
        oldest = candidates.pop(0)
        resolved_oldest = oldest.resolve()
        if resolved_oldest.parent != attempts_root or resolved_oldest == attempt_dir.resolve():
            raise RuntimeError(f"拒绝清理非预期执行目录：{resolved_oldest}")
        shutil.rmtree(resolved_oldest)
        removed.append(oldest.name)
    retained_count = sum(1 for item in attempts_root.iterdir() if item.is_dir())
    if retained_count > EXECUTION_ATTEMPT_RETENTION:
        raise RuntimeError(
            f"执行目录保留监测失败：retained={retained_count}, "
            f"limit={EXECUTION_ATTEMPT_RETENTION}"
        )
    return attempt_dir, tuple(removed)


def select_tasks(
    tasks: Sequence[dict[str, Any]],
    requested_ids: Sequence[str],
    limit: int | None,
) -> list[dict[str, Any]]:
    """按 ID 和数量选择任务，并拒绝拼错或重复的任务 ID。"""

    task_by_id = {str(task["task_id"]).upper(): task for task in tasks}
    if len(task_by_id) != len(tasks):
        raise ValueError("任务集中存在重复 task_id")

    if requested_ids:
        normalized = [task_id.upper() for task_id in requested_ids]
        if len(normalized) != len(set(normalized)):
            raise ValueError("--task-id 不能重复")
        missing = [task_id for task_id in normalized if task_id not in task_by_id]
        if missing:
            raise ValueError("未知任务 ID：" + ", ".join(missing))
        selected = [task_by_id[task_id] for task_id in normalized]
    else:
        selected = list(tasks)

    if limit is not None:
        selected = selected[:limit]
    return selected


def validate_task_requirement_records(
    tasks: Sequence[Mapping[str, Any]],
    *,
    num_dimensions: int,
) -> None:
    """Reject an unaudited or internally inconsistent task set before paid calls."""

    errors: list[str] = []
    for task in tasks:
        task_id = str(task.get("task_id", "<unknown>"))
        elements = task.get("required_answer_elements")
        if not isinstance(elements, list) or not elements:
            errors.append(f"{task_id}: required_answer_elements 为空")
        elif len([str(item) for item in elements]) != len(
            {str(item) for item in elements}
        ):
            errors.append(f"{task_id}: required_answer_elements 存在重复项")
        if task.get("schema_version") != TASK_REQUIREMENT_POLICY_VERSION:
            errors.append(
                f"{task_id}: schema_version 必须为 "
                f"{TASK_REQUIREMENT_POLICY_VERSION}"
            )
        metadata = task.get("metadata") or {}
        if (
            metadata.get("task_requirement_audit_version")
            != TASK_REQUIREMENT_POLICY_VERSION
        ):
            errors.append(
                f"{task_id}: task_requirement_audit_version 必须为 "
                f"{TASK_REQUIREMENT_POLICY_VERSION}"
            )
        if metadata.get("required_elements_source") != (
            "data/task_required_elements_review.json"
        ):
            errors.append(f"{task_id}: 必答项未标记为来自人工整理文件")
        if task.get("rubric_dimension_mode") != "dynamic":
            errors.append(f"{task_id}: rubric_dimension_mode 必须为 dynamic")
        if task.get("answer_dimensions"):
            errors.append(f"{task_id}: 动态 Rubric 不允许预设 answer_dimensions")
        if task.get("review_status") != "reviewed":
            errors.append(f"{task_id}: 尚未完成题目要求审核")
        if bool(task.get("requires_multi_agent")) and int(
            task.get("minimum_topology_agents", 1)
        ) < 2:
            errors.append(f"{task_id}: 多 Agent 标签与最小 Agent 数冲突")
        for raw_path in task.get("required_context_files", []):
            if not (SCRIPT_DIR / str(raw_path)).is_file():
                errors.append(f"{task_id}: 上下文文件不存在 {raw_path}")
    if errors:
        raise ValueError("任务审核数据无效：\n" + "\n".join(errors))


def task_preflight_error(task: Mapping[str, Any]) -> str | None:
    """Return a no-charge task blocker, primarily missing referenced context."""

    if bool(task.get("context_required")) and task.get("context_status") != "provided":
        return "题目引用了当前数据集中不存在的上下文，已在模型调用前跳过"
    return None


_FEEDBACK_LOOP_PATTERNS = (
    re.compile(r"反馈.{0,24}(?:修改|修正|调整|改进)"),
    re.compile(r"(?:修改|修正|调整|改进).{0,24}(?:复测|再测试|再次验证|重新测试)"),
    re.compile(r"发现问题.{0,32}(?:修改|修正)"),
    re.compile(r"(?:测试|评审).{0,24}(?:修改|修正).{0,24}(?:复测|验证)"),
)


def effective_rounds_for_task(task: Mapping[str, Any], requested_rounds: int) -> int:
    """Reserve implementation, first-test/revision, and retest phases for feedback tasks."""

    return max(requested_rounds, 3) if task_requires_feedback_loop(task) else requested_rounds


def _compact_finalizer_source(content: Any, *, limit: int = 12_000) -> str:
    """Keep the actionable beginning and final evidence without resending huge histories."""

    text = str(content or "")
    if len(text) <= limit:
        return text
    half = (limit - 120) // 2
    return text[:half] + "\n\n[中间重复内容已由程序压缩]\n\n" + text[-half:]


_SOURCE_LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".java": "java",
    ".c": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".go": "go",
    ".rs": "rust",
}


def _hydrate_source_artifact_contents(
    report: Mapping[str, Any],
    artifact_workspace: Path | None,
) -> dict[str, Any]:
    """Attach hash-verified generated source snapshots for final delivery."""

    updated = dict(report)
    artifacts = [
        dict(item)
        for item in report.get("trajectory_artifacts", [])
        if isinstance(item, Mapping)
    ]
    if artifact_workspace is None:
        updated["trajectory_artifacts"] = artifacts
        return updated
    root = artifact_workspace.resolve()
    if not root.is_dir():
        updated["trajectory_artifacts"] = artifacts
        return updated
    for artifact in artifacts:
        relative = Path(str(artifact.get("path") or ""))
        if relative.suffix.lower() not in _SOURCE_LANGUAGE_BY_SUFFIX:
            continue
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            continue
        if not candidate.is_file() or candidate.stat().st_size > 200_000:
            continue
        payload = candidate.read_bytes()
        expected_sha256 = str(artifact.get("sha256") or "")
        if not expected_sha256 or hashlib.sha256(payload).hexdigest() != expected_sha256:
            continue
        try:
            artifact["content"] = payload.decode("utf-8")
        except UnicodeDecodeError:
            continue
    updated["trajectory_artifacts"] = artifacts
    return updated


def _append_required_source_code(
    task: Mapping[str, Any],
    profiles: Sequence[str],
    answer: str,
    report: Mapping[str, Any],
) -> str:
    """Deterministically preserve exact source when audited items require it."""

    if not requires_inline_complete_source(task, profiles):
        return answer
    sources = source_artifact_contents(report)
    if sum(len(content) for _, content in sources) > FINAL_ANSWER_INLINE_SOURCE_MAX_CHARS:
        return answer
    missing = [
        (path, content)
        for path, content in sources
        if content.strip().replace("\r\n", "\n")
        not in answer.replace("\r\n", "\n")
    ]
    if not missing:
        return answer
    sections = ["## 最终完整源码"]
    for path, content in missing:
        language = _SOURCE_LANGUAGE_BY_SUFFIX.get(Path(path).suffix.lower(), "text")
        sections.append(f"### `{path}`\n\n```{language}\n{content.rstrip()}\n```")
    return answer.rstrip() + "\n\n" + "\n\n".join(sections)


def _append_compact_source_evidence(
    task: Mapping[str, Any],
    profiles: Sequence[str],
    answer: str,
    report: Mapping[str, Any],
) -> str:
    """Append bounded, hash-bound code evidence when full inline source is not required.

    A path and hash prove identity but are not useful enough for an executable-code
    answer on their own.  Conversely, copying a large project into the answer is
    unnecessary unless the audited prompt explicitly requests complete source.
    Keep one small excerpt from a formally registered, hash-verified source file.
    """

    if (
        "executable_code" not in profiles
        or requires_inline_complete_source(task, profiles)
        or re.search(r"```(?:python|py|javascript|js|typescript|ts|java|c|cpp|c\+\+|go|rust|rs)\s*\n", answer, re.I)
    ):
        return answer
    valid_paths = {
        str(item.get("path") or "").replace("\\", "/")
        for item in report.get("logical_artifact_bindings", [])
        if isinstance(item, Mapping)
        and item.get("kind") == "source_code"
        and item.get("valid") is True
        and item.get("path")
    }
    candidates = [
        (path, content)
        for path, content in source_artifact_contents(report)
        if not valid_paths or path.replace("\\", "/") in valid_paths
    ]
    if not candidates:
        return answer
    path, content = candidates[0]
    lines = content.splitlines()
    start = next(
        (
            index
            for index, line in enumerate(lines)
            if re.match(r"\s*(?:async\s+def|def|class|function|export\s+(?:function|class))\s+[A-Za-z_]", line)
        ),
        0,
    )
    excerpt = "\n".join(lines[start : start + 30]).strip()
    if len(excerpt) > 1_600:
        excerpt = excerpt[:1_600].rsplit("\n", 1)[0].rstrip()
    if not excerpt:
        return answer
    language = _SOURCE_LANGUAGE_BY_SUFFIX.get(Path(path).suffix.lower(), "text")
    digest = next(
        (
            str(item.get("sha256") or "")
            for item in report.get("logical_artifact_bindings", [])
            if isinstance(item, Mapping)
            and str(item.get("path") or "").replace("\\", "/")
            == path.replace("\\", "/")
        ),
        "",
    )
    section = (
        "## 已登记实现接口摘录\n\n"
        f"文件：`{path}`；SHA-256：`{digest}`。以下仅为接口级摘录，完整实现以该登记文件为准。\n\n"
        f"```{language}\n{excerpt}\n```"
    )
    return answer.rstrip() + "\n\n" + section


def _finalizer_prose_budget_exceeded(prose: str) -> bool:
    """The prose budget guides generation; it is not a delivery hard gate."""

    return len(prose) > FINALIZER_PROSE_MAX_CHARS


def _accepted_artifact_workspace(
    trajectory_workspace: Path,
    report: Mapping[str, Any],
) -> Path | None:
    attempt_id = str(report.get("accepted_execution_attempt_id") or "").strip()
    if not attempt_id:
        return None
    return trajectory_workspace / "attempts" / attempt_id / "workspace"


def _append_artifact_appendix(answer: str, manifest: Mapping[str, Any]) -> str:
    """Expose real non-image artifacts even when the prose finalizer omits their paths."""

    missing: list[Mapping[str, Any]] = []
    for artifact in manifest.get("artifacts", []):
        if not isinstance(artifact, Mapping):
            continue
        path = str(artifact.get("path") or "")
        suffix = str(artifact.get("suffix") or "").lower()
        if not path or path in answer or suffix in {".png", ".svg", ".jpg", ".jpeg", ".webp", ".pyc"}:
            continue
        missing.append(artifact)
    if not missing:
        return answer
    lines = ["## 可核验交付物"]
    for artifact in missing[:30]:
        lines.append(
            f"- `{artifact.get('path')}`（{artifact.get('size')} bytes；"
            f"SHA-256 `{artifact.get('sha256')}`）"
        )
    return answer.rstrip() + "\n\n" + "\n".join(lines)


def final_answer_from_report(report: Mapping[str, Any]) -> str:
    """按照固定规则从不同拓扑的最终输出构造可比较的系统回答。"""

    unified = str(report.get("unified_final_answer") or "").strip()
    if unified:
        return unified

    topology_id = str(report["topology_id"])
    outputs = list(report.get("final_outputs", []))
    preferred_role = {
        "T0": "generalist",
        "T1": "integrator",
        "T2": "integrator",
        "T4": "manager",
    }.get(topology_id)

    if preferred_role is not None:
        preferred = [item for item in outputs if item.get("role") == preferred_role]
        if preferred:
            outputs = preferred

    # T3 没有统一汇总节点，保留最后一轮所有角色的输出并显式标注角色。
    return "\n\n".join(
        f"[{item.get('role', 'unknown')}]\n{item.get('content', '')}" for item in outputs
    ).strip()


def report_has_current_finalizer(report: Mapping[str, Any]) -> bool:
    """检查缓存是否已经通过当前版本的统一最终答案整理器。"""

    finalizer = report.get("finalizer")
    return (
        bool(str(report.get("unified_final_answer") or "").strip())
        and isinstance(finalizer, Mapping)
        and finalizer.get("version") == FINALIZER_VERSION
    )


def _finalizer_outputs(
    report: Mapping[str, Any],
    profiles: Sequence[str],
) -> list[Mapping[str, Any]]:
    """Select non-duplicative sources while preserving task-required evidence."""

    outputs = [
        item for item in report.get("final_outputs", []) if isinstance(item, Mapping)
    ]
    profile_set = set(profiles)
    artifact_or_feedback = bool(
        profile_set
        & {
            "executable_code",
            "shared_code_artifact",
            "software_project_delivery",
            "plot_artifact",
            "feedback_revision_loop",
        }
    )
    assignments = [
        item
        for item in report.get("functional_alias_assignments", [])
        if isinstance(item, Mapping) and item.get("agent_id")
    ]
    if not assignments or artifact_or_feedback:
        return outputs

    by_agent = {str(item.get("agent_id")): item for item in outputs}
    selected = [
        by_agent[str(assignment["agent_id"])]
        for assignment in assignments
        if str(assignment["agent_id"]) in by_agent
    ]
    # Text-only multi-Agent tasks already have the complete specialist products.
    # A coordinator output usually repeats them verbatim and can consume the whole
    # finalizer context/output budget, so pass only a short coordination excerpt.
    coordinators = [
        item for item in outputs if str(item.get("role")) in {"manager", "integrator"}
    ]
    if coordinators:
        coordinator = dict(coordinators[-1])
        coordinator["content"] = str(coordinator.get("content") or "")[:3000]
        selected.append(coordinator)
    return selected or outputs


def _reply_was_truncated(reply: ModelReply) -> bool:
    reason = str(reply.finish_reason or "").lower()
    return reason in {"length", "max_tokens", "max_output_tokens"} or (
        reply.completion_tokens >= 8192 and reply.completion_tokens % 8192 == 0
    )


async def _staged_text_alias_answer(
    *,
    task: Mapping[str, Any],
    report: Mapping[str, Any],
    model_client: OpenAICompatibleClient,
    profiles: Sequence[str] = (),
) -> tuple[str, list[ModelReply], list[str]]:
    """Condense each real alias output separately, then concatenate deterministically."""

    assignments: list[Mapping[str, Any]] = [
        item
        for item in report.get("functional_alias_assignments", [])
        if isinstance(item, Mapping) and item.get("agent_id")
    ]
    outputs: dict[str, Mapping[str, Any]] = {}
    for item in report.get("final_outputs", []):
        if isinstance(item, Mapping) and item.get("agent_id"):
            outputs[str(item["agent_id"])] = item
    # A DAG's final_outputs normally contains only its sink.  Alias synthesis must
    # instead use each assigned real Agent's latest trace output.
    for item in report.get("trace", []):
        if isinstance(item, Mapping) and item.get("agent_id"):
            outputs[str(item["agent_id"])] = item
    software_delivery = "software_project_delivery" in profiles
    work_items = list(assignments)
    if software_delivery:
        developer_output = next(
            (item for item in reversed(tuple(outputs.values())) if item.get("role") == "developer"),
            None,
        )
        if developer_output is not None and developer_output.get("agent_id"):
            work_items.append(
                {
                    "agent_id": developer_output["agent_id"],
                    "fixed_role": "developer",
                    "functional_alias": "项目集成与入口验证",
                    "alias_key": "software_integration",
                    "requirement_id": "software_integration",
                }
            )
    required_text = "\n".join(
        f"{index}. {value}"
        for index, value in enumerate(
            (
                str(item).strip()
                for item in task.get("required_answer_elements", [])
                if str(item).strip()
            ),
            start=1,
        )
    )
    task_text = " ".join(
        [
            str(task.get("prompt") or ""),
            *(str(value) for value in task.get("required_answer_elements", [])),
        ]
    )
    replies: list[ModelReply] = []
    issues: list[str] = []
    sections: list[str] = []
    artifact_manifest = json.dumps(
        [
            {
                "path": item.get("path"),
                "size": item.get("size"),
                "sha256": item.get("sha256"),
            }
            for item in report.get("trajectory_artifacts", [])
            if isinstance(item, Mapping)
        ],
        ensure_ascii=False,
    )
    for assignment in work_items:
        agent_id = str(assignment["agent_id"])
        source = outputs.get(agent_id)
        alias = str(assignment.get("functional_alias") or "功能产物")
        requirement_id = str(assignment.get("requirement_id") or "unknown")
        if source is None or not str(source.get("content") or "").strip():
            issues.append(f"分阶段整合缺少 {alias} 的真实源产物")
            continue
        special = ""
        if str(assignment.get("alias_key")) == "learning_plan" and "四周" in task_text:
            special = "必须分别保留第一周、第二周、第三周、第四周的目标、任务和可检查产出。"
        if software_delivery:
            special += (
                "只引用共享项目中的真实文件；保留固定路径、关键接口、实际命令、退出码和失败边界，"
                "不要粘贴完整源码。"
            )
            if str(assignment.get("alias_key")) == "summary":
                special += (
                    "必须保留唯一入口的实际运行结果，并给出源产物中已有的完整、可解析JSON代码块；"
                    "若未实际生成report.json，明确写未完成。"
                )
            elif str(assignment.get("alias_key")) == "software_integration":
                special += "列出唯一入口、公共契约、包结构、编译/导入检查及端到端验证结果。"
        reply = await model_client.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "你是多Agent最终答案的单节编辑器。只整理指定真实Agent已有的产物，"
                        "不得引入新事实。输出可直接交付的本节正文，不要写调度过程，不要输出本节标题。"
                        "正文控制在2200个中文字符以内，压缩重复背景和长链接说明，但保留具体结论、"
                        "步骤、证据边界和用户可执行信息。软件项目不得复制完整源码。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"用户任务：\n{task.get('prompt', '')}\n\n"
                        f"全部必答项（仅用于理解整体边界）：\n{required_text}\n\n"
                        f"本节功能别名：{alias}\nrequirement_id={requirement_id}\n"
                        f"{special}\n\n轨迹产物清单：\n{artifact_manifest}\n\n"
                        f"真实Agent源产物：\n{source.get('content', '')}\n\n"
                        "只输出这一节的精炼完整正文。"
                    ),
                },
            ]
        )
        replies.append(reply)
        if _reply_was_truncated(reply):
            issues.append(f"{alias} 的分阶段整合仍因输出长度上限而截断")
        body = reply.content.strip()
        if not body:
            issues.append(f"{alias} 的分阶段整合返回空正文")
            continue
        sections.append(f"## {alias}（{requirement_id}）\n\n{body}")

    if not sections:
        return "", replies, issues or ["分阶段整合没有生成任何功能产物"]
    roster = "；".join(
        f"{item.get('functional_alias')}由{item.get('fixed_role')}产出"
        for item in assignments
    )
    title = str(task.get("title") or "多 Agent 协作结果").strip()
    answer = (
        f"# {title}\n\n"
        + "\n\n".join(sections)
        + "\n\n## 交接与整合结论\n\n"
        + roster
        + "。以上各节分别保留真实功能产物，并按用户必答项整合。"
    )
    return answer, replies, issues


async def finalize_report(
    *,
    task: Mapping[str, Any],
    report: Mapping[str, Any],
    model_client: OpenAICompatibleClient,
    artifact_workspace: Path | None = None,
) -> dict[str, Any]:
    """用所有拓扑共享的同一提示词生成面向用户的最终答案。"""

    report = dict(_hydrate_source_artifact_contents(report, artifact_workspace))
    executed_json_evidence = _build_executed_json_evidence(report)
    if executed_json_evidence is not None:
        report["executed_json_evidence"] = executed_json_evidence
    profiles = resolve_delivery_profiles(task)
    initial_manifest = build_delivery_manifest(task, report)
    outputs = _finalizer_outputs(report, profiles)
    if not outputs:
        raise ValueError(f"{task['task_id']} 的拓扑结果没有 final_outputs")
    candidate_limit = 5_000 if "software_project_delivery" in profiles else 12_000
    candidates = "\n\n".join(
        f"[候选 {index} / role={item.get('role', 'unknown')} / "
        f"agent_id={item.get('agent_id', 'unknown')} / "
        f"functional_alias={item.get('functional_alias') or 'none'} / "
        f"requirement_id={item.get('functional_requirement_id') or 'none'} / "
        f"round={item.get('round_index', 'unknown')}]\n"
        f"{_compact_finalizer_source(item.get('content', ''), limit=candidate_limit)}"
        for index, item in enumerate(outputs, start=1)
    )
    manifest_text = json.dumps(initial_manifest, ensure_ascii=False, indent=2)
    required_elements = [
        str(item).strip()
        for item in task.get("required_answer_elements", [])
        if str(item).strip()
    ]
    required_text = "\n".join(
        f"{index}. {element}"
        for index, element in enumerate(required_elements, start=1)
    )
    feedback_instruction = (
        "\n\n本题明确要求反馈闭环：保留初始产物和首次测试；若发现问题，继续保留修正内容和复测结论。"
        "若条件式修改任务首次测试真实通过，保留证据并明确无需修改，不得虚构失败。"
        if task_requires_feedback_loop(task)
        else ""
    )
    contract = delivery_contract_text(task)
    inline_source_required = requires_inline_complete_source(task, profiles)
    source_snapshots = source_artifact_contents(report)
    inline_source_chars = sum(len(content) for _, content in source_snapshots)
    source_snapshot_text = (
        "完整源码将由程序在模型回复结束后，从已登记且通过SHA-256校验的正式产物中原样追加。"
        "不要在回复中复述、改写、缩写或截取源码；只整理需求、证据边界、实际测试结果、"
        "未执行项、文件路径和运行命令。"
        if inline_source_required
        else "本题不要求在最终答案中内联完整源码"
    )
    executed_json_instruction = (
        "\n\n实际JSON示例将由程序从当前源码哈希的成功执行stdout中"
        "确定性注入。不要自行编写、改写或复述JSON代码块；只说明执行条件和结果。"
        if "executed_json_example" in profiles
        else ""
    )
    text_multi_agent = (
        "structured_multi_agent_synthesis" in profiles
        and not set(profiles)
        & {
            "executable_code",
            "shared_code_artifact",
            "software_project_delivery",
            "plot_artifact",
            "feedback_revision_loop",
        }
    )
    if text_multi_agent:
        length_instruction = (
            "\n\n这是文本型多 Agent 整合。最终答案控制在9000个中文字符以内；先为每个必须覆盖项建立小节，"
            "每项原则上不超过3000字符，再填入具体结果。压缩重复背景和过长资料描述，但不得省略任何小节。"
        )
    elif "software_project_delivery" in profiles:
        length_instruction = (
            "\n\n这是已在共享工作区落盘的软件项目。最终答案控制在"
            f"{FINALIZER_PROSE_MAX_CHARS}个中文字符以内，"
            "不要逐字重复粘贴所有源码；必须列出唯一项目根目录和完整文件清单，说明各模块关键接口，"
            "保留可复制运行命令、实际退出码/测试结果、异常与只读边界，并提供完整可解析的JSON示例。"
            "只有轨迹中真实存在且经过执行的文件和结果才能写成已完成。"
        )
    elif requires_inline_complete_source(task, profiles):
        length_instruction = (
            "\n\n这是要求交付最终完整代码的任务。程序会在你回复结束后确定性追加权威源码，"
            "你不得复述或改写源码。只输出源码之外的交付说明，并压缩重复内容；说明正文控制在"
            f"{FINALIZER_PROSE_MAX_CHARS}字符以内。"
        )
    else:
        length_instruction = ""
    reply = await model_client.complete(
        [
            {"role": "system", "content": FINALIZER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"用户原始任务：\n{task['prompt']}\n\n"
                    f"最终答案必须覆盖项：\n{required_text or '无额外审核项'}"
                    f"{feedback_instruction}\n\n"
                    f"{contract}{length_instruction}{executed_json_instruction}\n\n"
                    f"确定性交付清单（文件、哈希、执行证据和反馈状态）：\n{manifest_text}\n\n"
                    f"哈希校验后的权威源码快照：\n{source_snapshot_text}\n\n"
                    f"待整理的候选输出：\n{candidates}\n\n"
                    "请先在内部逐项核对覆盖情况，再只输出统一的最终答案正文。"
                ),
            },
        ]
    )
    prose_answer = reply.content.strip()
    if not prose_answer:
        raise RuntimeError("统一 finalizer 返回空答案")
    answer = _append_required_source_code(task, profiles, prose_answer, report)
    answer = _append_compact_source_evidence(task, profiles, answer, report)
    if "executed_json_example" in profiles:
        answer = _enforce_authoritative_executed_json(answer, report)

    replies = [reply]
    delivery_issues = [
        *validate_final_delivery(task, answer, report=report),
    ]
    immutable_execution_failure = (
        report.get("logical_artifact_registration_passed") is False
        or report.get("artifact_execution_evidence_passed") is False
    )
    if _reply_was_truncated(reply):
        delivery_issues.insert(0, "统一 finalizer 因输出长度上限而截断")
    issue_layers = classify_delivery_issues(delivery_issues)
    repairable_issues = (
        delivery_issues
        if not immutable_execution_failure
        else issue_layers["presentation"]
    )
    if repairable_issues:
        issue_text = "\n".join(f"- {issue}" for issue in repairable_issues)
        repair_reply = await model_client.complete(
            [
                {"role": "system", "content": FINALIZER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"用户原始任务：\n{task['prompt']}\n\n"
                        f"题型交付契约：\n{contract}{executed_json_instruction}\n\n"
                        f"程序对当前答案执行确定性检查后发现：\n{issue_text}\n\n"
                        f"确定性交付清单：\n{manifest_text}\n\n"
                        f"哈希校验后的权威源码快照：\n{source_snapshot_text}\n\n"
                        f"当前说明正文：\n{prose_answer}\n\n"
                        f"真实Agent候选产物：\n{candidates}\n\n"
                        "请从头重写一份均衡的完整答案，不要从截断位置续写。"
                        "先列出所有必答项小节再填内容。"
                        f"{length_instruction}"
                        "请只利用上述已有内容修正结构、篇幅和交付形式。"
                        "不得虚构尚未生成的文件、运行结果或多Agent协作。"
                        "只输出修正后的最终答案正文。"
                    ),
                },
            ]
        )
        repaired = repair_reply.content.strip()
        if repaired:
            prose_answer = repaired
            answer = _append_required_source_code(task, profiles, repaired, report)
            answer = _append_compact_source_evidence(task, profiles, answer, report)
            if "executed_json_example" in profiles:
                answer = _enforce_authoritative_executed_json(answer, report)
            replies.append(repair_reply)
    remaining_delivery_issues = [
        *validate_final_delivery(task, answer, report=report),
    ]
    if _reply_was_truncated(replies[-1]):
        remaining_delivery_issues.insert(0, "统一 finalizer 修复结果仍因输出长度上限而截断")
    staged_synthesis_attempted = False
    remaining_layers = classify_delivery_issues(remaining_delivery_issues)
    staged_repairable = bool(
        remaining_delivery_issues
        and (
            not immutable_execution_failure
            or remaining_layers["presentation"]
        )
    )
    if (
        text_multi_agent
        or "structured_multi_agent_synthesis" in profiles
        or "software_project_delivery" in profiles
    ) and staged_repairable:
        staged_synthesis_attempted = True
        staged_answer, staged_replies, staged_issues = (
            await _staged_text_alias_answer(
                task=task,
                report=report,
                model_client=model_client,
                profiles=profiles,
            )
        )
        replies.extend(staged_replies)
        if staged_answer:
            prose_answer = staged_answer
            answer = _append_required_source_code(
                task,
                profiles,
                staged_answer,
                report,
            )
            answer = _append_compact_source_evidence(
                task,
                profiles,
                answer,
                report,
            )
            if "executed_json_example" in profiles:
                answer = _enforce_authoritative_executed_json(answer, report)
        remaining_delivery_issues = list(
            dict.fromkeys(
                [
                    *staged_issues,
                    *validate_final_delivery(task, answer, report=report),
                ]
            )
        )

    if "executed_json_example" in profiles:
        answer = _enforce_authoritative_executed_json(answer, report)
        retained_synthesis_issues = [
            issue
            for issue in remaining_delivery_issues
            if "分阶段整合" in issue or "截断" in issue
        ]
        remaining_delivery_issues = list(
            dict.fromkeys(
                [
                    *retained_synthesis_issues,
                    *validate_final_delivery(task, answer, report=report),
                ]
            )
        )
    synthesis_issues = [
        issue
        for issue in remaining_delivery_issues
        if "分阶段整合" in issue or "截断" in issue
    ]
    final_manifest = build_delivery_manifest(task, report, answer=answer)
    if set(profiles) & {
        "executable_code",
        "shared_code_artifact",
        "software_project_delivery",
        "feedback_revision_loop",
        "structured_json",
    }:
        answer = _append_artifact_appendix(answer, final_manifest)
        final_manifest = build_delivery_manifest(task, report, answer=answer)
        remaining_delivery_issues = list(
            dict.fromkeys(
                [
                    *synthesis_issues,
                    *validate_final_delivery(task, answer, report=report),
                ]
            )
        )
    delivery_layers = classify_delivery_issues(remaining_delivery_issues)

    updated = dict(report)
    topology_tokens = int(
        report.get("topology_tokens", report.get("total_tokens", 0))
    )
    finalizer_tokens = sum(
        item.prompt_tokens + item.completion_tokens for item in replies
    )
    topology_model_requests = sum(
        int(item.get("model_requests", 1))
        for item in report.get("trace", [])
        if isinstance(item, Mapping)
    ) + int(report.get("discarded_model_request_count", 0))
    finalizer_model_requests = sum(item.model_requests for item in replies)
    updated.update(
        {
            "topology_tokens": topology_tokens,
            "finalizer_tokens": finalizer_tokens,
            "total_tokens": topology_tokens + finalizer_tokens,
            "topology_model_request_count": topology_model_requests,
            "finalizer_model_request_count": finalizer_model_requests,
            "model_request_count": (
                topology_model_requests + finalizer_model_requests
            ),
            "unified_final_answer": answer,
            "delivery_manifest": final_manifest,
            "executor_thinking_mode": model_client.thinking_mode,
            "finalizer": {
                "version": FINALIZER_VERSION,
                "model": model_client.model,
                "thinking_mode": model_client.thinking_mode,
                "prompt_tokens": sum(item.prompt_tokens for item in replies),
                "completion_tokens": sum(item.completion_tokens for item in replies),
                "finish_reasons": [item.finish_reason for item in replies],
                "delivery_profile_policy_version": DELIVERY_PROFILE_POLICY_VERSION,
                "delivery_profiles": list(profiles),
                "deterministic_repair_attempted": len(replies) > 1,
                "staged_synthesis_attempted": staged_synthesis_attempted,
                "prose_character_count": len(prose_answer),
                "prose_character_budget": FINALIZER_PROSE_MAX_CHARS,
                "prose_budget_exceeded": _finalizer_prose_budget_exceeded(
                    prose_answer
                ),
                "inline_source_required": inline_source_required,
                "inline_source_character_count": inline_source_chars,
                "inline_source_character_budget": (
                    FINAL_ANSWER_INLINE_SOURCE_MAX_CHARS
                ),
                "inline_source_over_budget": (
                    inline_source_chars > FINAL_ANSWER_INLINE_SOURCE_MAX_CHARS
                ),
                "inline_source_appended": bool(
                    inline_source_required
                    and source_snapshots
                    and all(
                        content.strip().replace("\r\n", "\n")
                        in answer.replace("\r\n", "\n")
                        for _, content in source_snapshots
                    )
                ),
                "executed_json_evidence_injected": bool(
                    executed_json_evidence is not None
                    and _valid_json_fenced_sections(answer)
                ),
                "executed_json_canonical_sha256": (
                    executed_json_evidence.get("canonical_sha256")
                    if isinstance(executed_json_evidence, Mapping)
                    else None
                ),
                "initial_delivery_issues": delivery_issues,
                "remaining_delivery_issues": remaining_delivery_issues,
            },
            "delivery_validation": {
                "policy_version": DELIVERY_PROFILE_POLICY_VERSION,
                "profiles": list(profiles),
                "passed": not remaining_delivery_issues,
                "issues": remaining_delivery_issues,
                "layers": delivery_layers,
            },
        }
    )
    return updated


def report_to_trajectory(
    task: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    repeat_index: int,
) -> Trajectory:
    """把 RunReport 转换为 AdaRubric 的 Thought/Action/Observation 轨迹。"""

    topology_id = str(report["topology_id"])
    task_id = str(task["task_id"])
    steps = [
        TrajectoryStep(
            step_id=index,
            thought=None,
            action=f"agent:{item.get('role', 'unknown')}",
            action_input={
                "agent_id": item.get("agent_id", ""),
                "round_index": item.get("round_index", 0),
                "tool_calls": [
                    {
                        "name": call.get("name"),
                        "arguments": {
                            str(key): (
                                value[:2000]
                                if isinstance(value, str)
                                else value
                            )
                            for key, value in (
                                call.get("arguments", {}).items()
                                if isinstance(call.get("arguments"), Mapping)
                                else []
                            )
                        },
                        "ok": call.get("ok"),
                        "output_excerpt": str(call.get("output", ""))[:1000],
                        "duration_ms": call.get("duration_ms", 0),
                    }
                    for call in item.get("tool_calls", [])
                    if isinstance(call, Mapping)
                ],
            },
            observation=str(item.get("content", "")),
        )
        for index, item in enumerate(report.get("trace", []))
    ]
    if not steps:
        raise ValueError(f"{task_id}/{topology_id} 的 trace 为空，无法进行 AdaRubric 评分")

    final_answer = final_answer_from_report(report)
    delivery_profiles = resolve_delivery_profiles(task)
    computed_delivery_issues = validate_final_delivery(
        task,
        final_answer,
        report=report,
    )
    recorded_delivery = report.get("delivery_validation", {})
    recorded_delivery_issues: list[str] = []
    if isinstance(recorded_delivery, Mapping):
        recorded_delivery_issues.extend(
            str(value) for value in recorded_delivery.get("issues", []) if str(value)
        )
        if recorded_delivery.get("passed") is False and not recorded_delivery_issues:
            recorded_delivery_issues.append("最终整理阶段记录交付校验失败")
    delivery_issues = list(
        dict.fromkeys([*recorded_delivery_issues, *computed_delivery_issues])
    )
    required_context_files = [
        str(value) for value in task.get("required_context_files", [])
    ]
    context_files_read = report_context_files_read(report, required_context_files)
    return Trajectory(
        trajectory_id=f"{task_id}-{topology_id}-r{repeat_index}",
        task_id=task_id,
        steps=steps,
        final_answer=final_answer,
        metadata={
            "topology_id": topology_id,
            "repeat_index": repeat_index,
            "run_id": report.get("run_id"),
            "execution_attempt_retention": int(
                report.get("execution_attempt_retention", 0)
            ),
            "execution_attempts": list(report.get("execution_attempts", [])),
            "accepted_execution_attempt_id": report.get(
                "accepted_execution_attempt_id"
            ),
            "total_tokens": int(report.get("total_tokens", 0)),
            "topology_tokens": int(
                report.get("topology_tokens", report.get("total_tokens", 0))
            ),
            "finalizer_tokens": int(report.get("finalizer_tokens", 0)),
            "finalizer_version": (
                report.get("finalizer", {}).get("version")
                if isinstance(report.get("finalizer"), Mapping)
                else None
            ),
            "team_info_used": bool(report.get("team_info_used", False)),
            "team_info_source": report.get("team_info_source"),
            "team_info_sha256": report.get("team_info_sha256"),
            "team_info_matches": list(report.get("team_info_matches", [])),
            "tool_policy_fingerprint": report.get("tool_policy_fingerprint"),
            "functional_alias_policy_version": report.get(
                "functional_alias_policy_version"
            ),
            "handoff_policy_version": report.get("handoff_policy_version"),
            "contract_quality": report.get("contract_quality"),
            "functional_alias_required": bool(
                report.get("functional_alias_required", False)
            ),
            "functional_alias_requirements": list(
                report.get("functional_alias_requirements", [])
            ),
            "functional_alias_assignments": list(
                report.get("functional_alias_assignments", [])
            ),
            "logical_deliverables": list(report.get("logical_deliverables", [])),
            "logical_artifact_bindings": list(
                report.get("logical_artifact_bindings", [])
            ),
            "logical_artifact_registration_passed": bool(
                report.get("logical_artifact_registration_passed", True)
            ),
            "logical_artifact_registration_missing_ids": list(
                report.get("logical_artifact_registration_missing_ids", [])
            ),
            "functional_alias_unmatched_requirement_ids": list(
                report.get("functional_alias_unmatched_requirement_ids", [])
            ),
            "functional_alias_resolution_passed": bool(
                report.get(
                    "functional_alias_resolution_passed",
                    not bool(task.get("requires_multi_agent", False)),
                )
            ),
            "functional_alias_evidence_passed": bool(
                report.get(
                    "functional_alias_evidence_passed",
                    not bool(task.get("requires_multi_agent", False)),
                )
            ),
            "artifact_execution_evidence_passed": bool(
                report.get("artifact_execution_evidence_passed", True)
            ),
            "artifact_execution_evidence_missing_agent_ids": list(
                report.get("artifact_execution_evidence_missing_agent_ids", [])
            ),
            "delivery_profile_policy_version": DELIVERY_PROFILE_POLICY_VERSION,
            "delivery_profiles": list(delivery_profiles),
            "delivery_validation_passed": not delivery_issues,
            "delivery_validation_issues": delivery_issues,
            "delivery_validation_layers": classify_delivery_issues(delivery_issues),
            "delivery_manifest": dict(report.get("delivery_manifest", {})),
            "trajectory_artifacts": list(report.get("trajectory_artifacts", [])),
            "tool_call_count": int(report.get("tool_call_count", 0)),
            "tool_attempt_count": int(report.get("tool_attempt_count", 0)),
            "tool_retry_count": int(report.get("tool_retry_count", 0)),
            "tool_cache_hit_count": int(report.get("tool_cache_hit_count", 0)),
            "model_request_count": int(
                report.get("model_request_count", len(report.get("trace", [])))
            ),
            "topology_model_request_count": int(
                report.get(
                    "topology_model_request_count",
                    report.get("model_request_count", len(report.get("trace", []))),
                )
            ),
            "finalizer_model_request_count": int(
                report.get("finalizer_model_request_count", 0)
            ),
            "infrastructure_retry_count": int(
                report.get("infrastructure_retry_count", 0)
            ),
            "discarded_attempt_tokens": int(
                report.get("discarded_attempt_tokens", 0)
            ),
            "discarded_model_request_count": int(
                report.get("discarded_model_request_count", 0)
            ),
            "discarded_tool_call_count": int(
                report.get("discarded_tool_call_count", 0)
            ),
            "discarded_tool_attempt_count": int(
                report.get("discarded_tool_attempt_count", 0)
            ),
            "discarded_tool_retry_count": int(
                report.get("discarded_tool_retry_count", 0)
            ),
            "discarded_tool_cache_hit_count": int(
                report.get("discarded_tool_cache_hit_count", 0)
            ),
            "requires_multi_agent": bool(task.get("requires_multi_agent", False)),
            "context_required": bool(task.get("context_required", False)),
            "required_context_files": required_context_files,
            "context_files_read": context_files_read,
            "context_preload": dict(report.get("context_preload", {})),
            "context_preload_policy_version": CONTEXT_PRELOAD_POLICY_VERSION,
            "context_bundle_fingerprint": report.get(
                "context_bundle_fingerprint"
            ),
            "context_read_satisfied": (
                not bool(task.get("context_required", False))
                or (
                    task.get("context_status") == "provided"
                    and set(context_files_read) == set(required_context_files)
                    and bool(required_context_files)
                )
            ),
        },
    )


def task_to_description(task: Mapping[str, Any]) -> TaskDescription:
    """保留任务原文和可审计的来源信息。"""

    return TaskDescription(
        task_id=str(task["task_id"]),
        instruction=str(task["prompt"]),
        domain=str(task.get("title") or "未分类"),
        expected_tools=["受控文件读取", "Python", "网页抓取", "网页搜索"],
        context={
            "source": task.get("source", {}),
            "labels": task.get("labels", {}),
            "assets": task.get("assets", []),
            "review_status": task.get("review_status"),
            "required_answer_elements": task.get("required_answer_elements", []),
            "rubric_dimension_mode": task.get("rubric_dimension_mode", "dynamic"),
            "requires_multi_agent": bool(task.get("requires_multi_agent", False)),
            "minimum_topology_agents": int(task.get("minimum_topology_agents", 1)),
            "context_required": bool(task.get("context_required", False)),
            "context_status": task.get("context_status", "not_required"),
            "required_context_files": task.get("required_context_files", []),
            "task_requirement_policy_version": TASK_REQUIREMENT_POLICY_VERSION,
        },
    )


def task_fingerprint(task: Mapping[str, Any]) -> str:
    """计算会影响 rubric 内容的任务描述指纹。"""

    payload = task_to_description(task).model_dump(mode="json")
    payload["context_bundle_fingerprint"] = preload_task_context(
        task, project_root=SCRIPT_DIR
    ).fingerprint
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def rubric_fingerprint(rubric: DynamicRubric | Mapping[str, Any]) -> str:
    """Return a stable hash for the exact rubric used by the judge."""

    payload = (
        rubric.model_dump(mode="json")
        if isinstance(rubric, DynamicRubric)
        else dict(rubric)
    )
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def rubric_review_path(experiment_dir: Path, task_id: str) -> Path:
    return experiment_dir / "rubric_reviews" / f"{task_id}.json"


def save_pending_rubric_review(
    path: Path,
    *,
    task: Mapping[str, Any],
    rubric: DynamicRubric,
    num_dimensions: int,
    judge_model: str,
    judge_thinking_mode: str | None,
    tool_policy_fingerprint: str | None,
) -> None:
    """Save a review form while protecting generated dimensions from manual edits."""

    generated = rubric.model_dump(mode="json")
    write_json_atomic(
        path,
        {
            "schema_version": RUBRIC_REVIEW_SCHEMA_VERSION,
            "task_id": str(task["task_id"]),
            "task_fingerprint": task_fingerprint(task),
            "requested_num_dimensions": num_dimensions,
            "rubric_policy_version": RUBRIC_POLICY_VERSION,
            "task_requirement_policy_version": TASK_REQUIREMENT_POLICY_VERSION,
            "generated_by_model": judge_model,
            "generated_by_thinking_mode": judge_thinking_mode,
            "tool_policy_fingerprint": tool_policy_fingerprint,
            "generated_rubric_sha256": rubric_fingerprint(generated),
            "generated_rubric": generated,
            "reviewed_requirement_coverage": generated.get(
                "requirement_coverage", {}
            ),
            "review_status": "pending",
            "reviewed_by": "",
            "reviewed_at": None,
            "review_notes": "",
            "manual_edit_scope": [
                "reviewed_requirement_coverage",
                "review_status",
                "reviewed_by",
                "reviewed_at",
                "review_notes",
            ],
        },
    )


def load_approved_rubric_review(
    path: Path,
    *,
    task: Mapping[str, Any],
    num_dimensions: int,
    judge_model: str,
    judge_thinking_mode: str | None,
    tool_policy_fingerprint: str | None,
) -> DynamicRubric:
    """Load a human-approved mapping and reject stale or unsafe manual edits."""

    envelope = load_json(path)
    if envelope.get("schema_version") != RUBRIC_REVIEW_SCHEMA_VERSION:
        raise ValueError("Rubric 审核文件 schema_version 不受支持")
    task_id = str(task["task_id"])
    if envelope.get("task_id") != task_id:
        raise ValueError("Rubric 审核文件的 task_id 与当前任务不一致")
    if envelope.get("review_status") != "approved":
        raise ValueError(f"{task_id} 的 Rubric 映射尚未人工批准")
    if envelope.get("task_fingerprint") != task_fingerprint(task):
        raise ValueError(f"{task_id} 的任务内容在审核后发生了变化")
    if envelope.get("rubric_policy_version") != RUBRIC_POLICY_VERSION:
        raise ValueError(f"{task_id} 的 Rubric 策略版本在审核后发生了变化")
    if (
        envelope.get("task_requirement_policy_version")
        != TASK_REQUIREMENT_POLICY_VERSION
    ):
        raise ValueError(f"{task_id} 的题目要求策略在审核后发生了变化")
    if int(envelope.get("requested_num_dimensions", -1)) != num_dimensions:
        raise ValueError(f"{task_id} 的 Rubric 维度数量在审核后发生了变化")
    if envelope.get("generated_by_model") != judge_model:
        raise ValueError(f"{task_id} 的 Rubric 生成模型在审核后发生了变化")
    if envelope.get("generated_by_thinking_mode") != judge_thinking_mode:
        raise ValueError(f"{task_id} 的 Rubric 思考模式在审核后发生了变化")
    if envelope.get("tool_policy_fingerprint") != tool_policy_fingerprint:
        raise ValueError(f"{task_id} 的工具或任务资产在审核后发生了变化")

    generated = envelope.get("generated_rubric")
    if not isinstance(generated, Mapping):
        raise ValueError(f"{task_id} 缺少 generated_rubric")
    if envelope.get("generated_rubric_sha256") != rubric_fingerprint(generated):
        raise ValueError(
            f"{task_id} 的 generated_rubric 被人工修改；"
            "只允许编辑 reviewed_requirement_coverage"
        )
    reviewed_coverage = envelope.get("reviewed_requirement_coverage")
    if not isinstance(reviewed_coverage, Mapping):
        raise ValueError(f"{task_id} 的 reviewed_requirement_coverage 必须是对象")
    reviewed_payload = dict(generated)
    reviewed_payload["requirement_coverage"] = dict(reviewed_coverage)
    rubric = DynamicRubric.model_validate(reviewed_payload)
    if rubric.task_id != task_id:
        raise ValueError(f"{task_id} 的 generated_rubric task_id 不一致")
    if len(rubric.dimensions) != num_dimensions:
        raise ValueError(f"{task_id} 的 Rubric 必须恰好包含 {num_dimensions} 个维度")
    coverage_issues = rubric.requirement_coverage_issues(
        [str(item) for item in task.get("required_answer_elements", [])]
    )
    if coverage_issues:
        raise ValueError(
            f"{task_id} 的人工映射无效：" + "; ".join(coverage_issues)
        )
    return rubric


def load_cached_rubric(
    path: Path,
    *,
    task: Mapping[str, Any],
    num_dimensions: int,
    judge_model: str,
    judge_thinking_mode: str | None,
    tool_policy_fingerprint: str | None = None,
) -> DynamicRubric:
    """加载并校验任务级 rubric 缓存，拒绝静默使用陈旧量规。"""

    envelope = load_json(path)
    if envelope.get("schema_version") != "1":
        raise ValueError("rubric 缓存 schema_version 不受支持")
    if envelope.get("rubric_policy_version") != RUBRIC_POLICY_VERSION:
        raise ValueError("rubric 生成策略版本已变化")
    task_id = str(task["task_id"])
    if envelope.get("task_id") != task_id:
        raise ValueError("rubric 缓存的 task_id 与当前任务不一致")
    if envelope.get("task_fingerprint") != task_fingerprint(task):
        raise ValueError("任务内容已变化")
    if int(envelope.get("requested_num_dimensions", -1)) != num_dimensions:
        raise ValueError("--num-dimensions 已变化")
    if envelope.get("generated_by_model") != judge_model:
        raise ValueError("rubric 的 Judge 模型已变化")
    if envelope.get("generated_by_thinking_mode") != judge_thinking_mode:
        raise ValueError("rubric 的 Judge 思考模式已变化")
    if envelope.get("tool_policy_fingerprint") != tool_policy_fingerprint:
        raise ValueError("Agent 工具策略或任务资产内容已变化")
    rubric = DynamicRubric.model_validate(envelope.get("rubric"))
    if rubric.task_id != task_id:
        raise ValueError("rubric 内容的 task_id 与当前任务不一致")
    if len(rubric.dimensions) != num_dimensions:
        raise ValueError(
            f"rubric 必须恰好包含 {num_dimensions} 个维度，"
            f"实际为 {len(rubric.dimensions)} 个"
        )
    coverage_issues = rubric.requirement_coverage_issues(
        [str(item) for item in task.get("required_answer_elements", [])]
    )
    if coverage_issues:
        raise ValueError("rubric 必答项覆盖映射无效：" + "; ".join(coverage_issues))
    return rubric


def save_cached_rubric(
    path: Path,
    *,
    task: Mapping[str, Any],
    rubric: DynamicRubric,
    num_dimensions: int,
    judge_model: str,
    judge_thinking_mode: str | None,
    tool_policy_fingerprint: str | None = None,
) -> None:
    """独立保存 rubric，使重新评分时无需重新生成量规。"""

    write_json_atomic(
        path,
        {
            "schema_version": "1",
            "task_id": str(task["task_id"]),
            "task_fingerprint": task_fingerprint(task),
            "requested_num_dimensions": num_dimensions,
            "rubric_policy_version": RUBRIC_POLICY_VERSION,
            "generated_by_model": judge_model,
            "generated_by_thinking_mode": judge_thinking_mode,
            "tool_policy_fingerprint": tool_policy_fingerprint,
            "saved_at": utc_now(),
            "rubric": rubric.model_dump(mode="json"),
        },
    )


def raw_result_path(
    experiment_dir: Path,
    task_id: str,
    topology_id: str,
    repeat_index: int,
) -> Path:
    return experiment_dir / "raw" / task_id / topology_id / f"r{repeat_index}.json"


async def run_one(
    *,
    task: Mapping[str, Any],
    topology_id: str,
    repeat_index: int,
    rounds: int,
    max_concurrency: int,
    model_client: OpenAICompatibleClient,
    tool_registry: ToolRegistry | None = None,
    trajectory_workspace: Path | None = None,
    reviewed_contract: tuple[dict[str, Any], dict[str, Any]] | None = None,
    diagnostic_source: tuple[bytes, dict[str, str]] | None = None,
    diagnostic_replay: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """执行一个任务-拓扑组合并返回可序列化报告。"""

    task_id = str(task["task_id"])
    preloaded_context = preload_task_context(task, project_root=SCRIPT_DIR)
    base_run_id = f"{task_id}-{topology_id}-r{repeat_index}"
    infrastructure_retries = (
        tool_registry.config.infrastructure_run_retries
        if tool_registry is not None
        else 0
    )
    discarded_tokens = 0
    discarded_model_requests = 0
    discarded_tool_calls = 0
    discarded_tool_attempts = 0
    discarded_tool_retries = 0
    discarded_tool_cache_hits = 0
    execution_attempts: list[dict[str, Any]] = []
    report_dict: dict[str, Any] | None = None
    accepted_run_registry: ToolRegistry | None = None
    for infrastructure_attempt in range(infrastructure_retries + 1):
        run_id = (
            base_run_id
            if infrastructure_attempt == 0
            else f"{base_run_id}-infra{infrastructure_attempt}"
        )
        network = create_agent_network(topology_id, run_id=run_id)
        profiles = resolve_delivery_profiles(task)
        topology_advisories: list[dict[str, Any]] = []
        if (
            bool(task.get("requires_multi_agent", False))
            and "feedback_revision_loop" in profiles
            and topology_id not in {"T3", "T4"}
        ):
            topology_advisories.append(
                {
                    "code": "feedback_loop_topology_incompatible",
                    "message": (
                        f"{task_id}/{topology_id} 不支持多Agent修改—复测反馈回路；"
                        "该拓扑仍执行和评分，但资格硬门槛将淘汰它"
                    ),
                }
            )
        run_tool_registry = tool_registry
        attempt_directory: Path | None = None
        removed_attempt_directories: tuple[str, ...] = ()
        functional_alias_plan = resolve_functional_aliases(
            str(task["prompt"]),
            network,
            required=bool(task.get("requires_multi_agent", False)),
        ).to_dict()
        functional_alias_plan["logical_deliverables"] = list(
            resolve_logical_deliverables(task, functional_alias_plan)
        )
        for deliverable in functional_alias_plan["logical_deliverables"]:
            if isinstance(deliverable, dict) and deliverable.get("kind") in {
                "source_code",
                "json_report",
                "fixture",
            }:
                deliverable["output_directory"] = ARTIFACT_OUTPUT_DIRECTORY
        if bool(task.get("requires_multi_agent", False)) and not bool(
            functional_alias_plan.get("passed", False)
        ):
            missing = functional_alias_plan.get("unmatched_requirement_ids", [])
            topology_advisories.append(
                {
                    "code": "functional_alias_incompatible_topology",
                    "message": (
                        f"{task_id}/{topology_id} 无法承载全部功能别名；"
                        f"unmatched={list(missing)}；该拓扑仍执行和评分，"
                        "但资格硬门槛将淘汰它"
                    ),
                    "unmatched_requirement_ids": list(missing),
                }
            )
        execution_plan_preflight = validate_execution_plan(
            task_id=task_id,
            delivery_profiles=profiles,
            logical_deliverables=functional_alias_plan.get(
                "logical_deliverables", []
            ),
            snapshot=ACTIVE_POLICY,
            tool_max_output_chars=(
                tool_registry.config.max_output_chars
                if tool_registry is not None
                else None
            ),
        )
        execution_plan_preflight["topology_advisories"] = topology_advisories
        if trajectory_workspace is not None:
            attempt_directory, removed_attempt_directories = (
                create_execution_attempt_directory(
                    trajectory_workspace,
                    model=model_client.model,
                    run_id=run_id,
                )
            )
            execution_attempts.append(
                {
                    "run_id": run_id,
                    "infrastructure_attempt": infrastructure_attempt,
                    "attempt_id": attempt_directory.name,
                    "directory": attempt_directory.relative_to(
                        trajectory_workspace.resolve()
                    ).as_posix(),
                    "workspace_directory": (
                        attempt_directory / "workspace"
                    ).relative_to(trajectory_workspace.resolve()).as_posix(),
                    "output_directory": (
                        attempt_directory / "workspace" / ARTIFACT_OUTPUT_DIRECTORY
                    ).relative_to(trajectory_workspace.resolve()).as_posix(),
                    "created_at": utc_now(),
                    "removed_oldest_attempt_directories": list(
                        removed_attempt_directories
                    ),
                }
            )
            if removed_attempt_directories:
                print(
                    f"  {topology_id}/r{repeat_index}：执行目录保留上限为 "
                    f"{EXECUTION_ATTEMPT_RETENTION}，已删除最旧目录 "
                    + "、".join(removed_attempt_directories),
                    flush=True,
                )
        if tool_registry is not None and attempt_directory is not None:
            run_tool_registry = tool_registry.for_trajectory(
                attempt_directory / "workspace"
            )
        if run_tool_registry is not None:
            run_tool_registry.configure_logical_deliverables(
                functional_alias_plan.get("logical_deliverables", [])
            )
        runner = AgentNetworkRunner(
            network,
            model_client,
            max_concurrency=max_concurrency,
            tool_registry=run_tool_registry,
            functional_alias_plan=functional_alias_plan,
            delivery_profiles=profiles,
            staged_contract_generation=reviewed_contract is None,
        )
        try:
            if reviewed_contract is not None:
                payload, evidence = reviewed_contract
                runner.install_reviewed_contract(task_execution_prompt(task, preloaded_context), payload, evidence["sha256"])
            if diagnostic_source is not None:
                if run_tool_registry is None:
                    raise ValueError("候选源码诊断需要实际工具工作区")
                content, source_info = diagnostic_source
                run_tool_registry.stage_diagnostic_source(source_info["filename"], content)
            if diagnostic_replay is not None:
                runner.install_diagnostic_replay(diagnostic_replay)
            report = await runner.run(
                task_execution_prompt(task, preloaded_context),
                max_rounds=rounds,
                task_title=str(task.get("title") or ""),
            )
        except Exception as exc:
            if attempt_directory is not None:
                write_json_atomic(
                    attempt_directory / "partial_run_report.json",
                    {
                        "schema_version": "1",
                        "attempt_id": attempt_directory.name,
                        "task_id": task_id,
                        "topology_id": topology_id,
                        "repeat_index": repeat_index,
                        "model": model_client.model,
                        "rounds": rounds,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "trace": [asdict(item) for item in runner.trace],
                        "contract_repair_history": runner.contract_repair_history,
                        "reviewed_contract": reviewed_contract[1] if reviewed_contract else None,
                        **({"diagnostic_source": diagnostic_source[1]} if diagnostic_source else {}),
                    },
                )
                write_json_atomic(
                    attempt_directory / ".execution_attempt.json",
                    {
                        "schema_version": "1",
                        "attempt_id": attempt_directory.name,
                        "created_at": execution_attempts[-1]["created_at"],
                        "completed_at": utc_now(),
                        "model": model_client.model,
                        "run_id": run_id,
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
            raise
        candidate = report.to_dict()
        candidate["policy_snapshot"] = ACTIVE_POLICY.payload()
        if reviewed_contract is not None:
            candidate["reviewed_contract"] = reviewed_contract[1]
        if diagnostic_source is not None:
            candidate["diagnostic_source"] = diagnostic_source[1]
        if diagnostic_replay is not None:
            candidate["diagnostic_replay_enabled"] = True
        candidate["policy_fingerprint"] = ACTIVE_POLICY.fingerprint
        candidate["execution_plan_preflight"] = execution_plan_preflight
        candidate["context_preload"] = preloaded_context.evidence()
        candidate["context_bundle_fingerprint"] = preloaded_context.fingerprint
        if attempt_directory is not None:
            write_json_atomic(
                attempt_directory / "run_report.json",
                {
                    "schema_version": "1",
                    "attempt_id": attempt_directory.name,
                    "task_id": task_id,
                    "topology_id": topology_id,
                    "repeat_index": repeat_index,
                    "model": model_client.model,
                    "rounds": rounds,
                    "report": candidate,
                },
            )
            write_json_atomic(
                attempt_directory / ".execution_attempt.json",
                {
                    "schema_version": "1",
                    "attempt_id": attempt_directory.name,
                    "created_at": execution_attempts[-1]["created_at"],
                    "completed_at": utc_now(),
                    "model": model_client.model,
                    "run_id": run_id,
                    "status": "completed",
                    "total_tokens": candidate.get("total_tokens", 0),
                    "model_request_count": candidate.get("model_request_count", 0),
                },
            )
        candidate_tool_audit = report_tool_audit_totals(candidate)
        if not report_all_web_evidence_failed_transiently(candidate):
            report_dict = candidate
            accepted_run_registry = run_tool_registry
            break

        discarded_tokens += int(candidate.get("total_tokens", 0))
        discarded_model_requests += int(candidate.get("model_request_count", 0))
        discarded_tool_calls += int(candidate.get("tool_call_count", 0))
        discarded_tool_attempts += candidate_tool_audit["tool_attempt_count"]
        discarded_tool_retries += candidate_tool_audit["tool_retry_count"]
        discarded_tool_cache_hits += candidate_tool_audit["tool_cache_hit_count"]
        if attempt_directory is not None:
            write_json_atomic(
                attempt_directory / ".execution_attempt.json",
                {
                    "schema_version": "1",
                    "attempt_id": attempt_directory.name,
                    "created_at": execution_attempts[-1]["created_at"],
                    "completed_at": utc_now(),
                    "model": model_client.model,
                    "run_id": run_id,
                    "status": "discarded_transient_web_failure",
                    "total_tokens": candidate.get("total_tokens", 0),
                    "model_request_count": candidate.get("model_request_count", 0),
                },
            )
        if infrastructure_attempt < infrastructure_retries:
            print(
                f"  {topology_id}/r{repeat_index}：全部联网取证临时失败，"
                f"自动重跑 {infrastructure_attempt + 1}/{infrastructure_retries}",
                flush=True,
            )
            continue
        raise ToolInfrastructureError(
            f"{topology_id}/r{repeat_index} 连续 {infrastructure_retries + 1} 次运行的"
            "全部联网取证均因临时网络故障失败；该轨迹未计入质量复测。"
            f"已消耗 tokens={discarded_tokens}, "
            f"model_requests={discarded_model_requests}, "
            f"tool_calls={discarded_tool_calls}"
        )

    if report_dict is None:
        raise RuntimeError("拓扑运行没有生成报告")
    report_dict["infrastructure_retry_count"] = infrastructure_attempt
    report_dict["discarded_attempt_tokens"] = discarded_tokens
    report_dict["discarded_model_request_count"] = discarded_model_requests
    report_dict["discarded_tool_call_count"] = discarded_tool_calls
    report_dict["discarded_tool_attempt_count"] = discarded_tool_attempts
    report_dict["discarded_tool_retry_count"] = discarded_tool_retries
    report_dict["discarded_tool_cache_hit_count"] = discarded_tool_cache_hits
    report_dict["execution_attempt_retention"] = EXECUTION_ATTEMPT_RETENTION
    report_dict["execution_attempts"] = execution_attempts
    report_dict["accepted_execution_attempt_id"] = (
        execution_attempts[-1]["attempt_id"] if execution_attempts else None
    )
    accepted_tool_audit = report_tool_audit_totals(report_dict)
    report_dict["tool_attempt_count"] = (
        accepted_tool_audit["tool_attempt_count"] + discarded_tool_attempts
    )
    report_dict["tool_retry_count"] = (
        accepted_tool_audit["tool_retry_count"] + discarded_tool_retries
    )
    report_dict["tool_cache_hit_count"] = (
        accepted_tool_audit["tool_cache_hit_count"] + discarded_tool_cache_hits
    )
    report_dict["total_tokens"] = (
        int(report_dict.get("total_tokens", 0)) + discarded_tokens
    )
    report_dict["model_request_count"] = (
        int(report_dict.get("model_request_count", 0))
        + discarded_model_requests
    )
    report_dict["tool_call_count"] = (
        int(report_dict.get("tool_call_count", 0)) + discarded_tool_calls
    )
    report_dict["trajectory_artifacts"] = (
        accepted_run_registry.trajectory_artifacts()
        if accepted_run_registry is not None
        else []
    )
    report_dict["logical_artifact_bindings"] = (
        accepted_run_registry.logical_artifact_bindings()
        if accepted_run_registry is not None
        else []
    )
    return await finalize_report(
        task=task,
        report=report_dict,
        model_client=model_client,
        artifact_workspace=(
            accepted_run_registry.config.python_workspace_root
            if accepted_run_registry is not None
            else None
        ),
    )


def report_all_web_evidence_failed_transiently(
    report: Mapping[str, Any],
) -> bool:
    web_calls = [
        call
        for item in report.get("trace", [])
        if isinstance(item, Mapping)
        for call in item.get("tool_calls", [])
        if isinstance(call, Mapping)
        and call.get("name") in {"web_search", "fetch_url"}
    ]
    return bool(web_calls) and not any(bool(call.get("ok")) for call in web_calls) and all(
        call.get("failure_kind") == "transient_network" for call in web_calls
    )


def report_tool_audit_totals(report: Mapping[str, Any]) -> dict[str, int]:
    """Aggregate underlying tool attempts, retries and shared-cache hits."""

    calls = [
        call
        for item in report.get("trace", [])
        if isinstance(item, Mapping)
        for call in item.get("tool_calls", [])
        if isinstance(call, Mapping)
    ]
    return {
        "tool_attempt_count": sum(int(call.get("attempt_count", 1)) for call in calls),
        "tool_retry_count": sum(int(call.get("retry_count", 0)) for call in calls),
        "tool_cache_hit_count": sum(bool(call.get("cache_hit", False)) for call in calls),
    }


def report_context_files_read(
    report: Mapping[str, Any],
    required_files: Sequence[str],
) -> list[str]:
    """Return required context files with evidence of successful content access."""

    normalized = {Path(value).as_posix().lower(): value for value in required_files}
    basenames = {Path(key).name.lower(): key for key in normalized}
    found: set[str] = set()
    preload = report.get("context_preload", {})
    if isinstance(preload, Mapping) and preload.get("status") == "passed":
        for item in preload.get("files", []):
            if not isinstance(item, Mapping) or item.get("status") != "preloaded":
                continue
            raw_path = str(item.get("path", "")).replace("\\", "/").lower()
            if raw_path in normalized and str(item.get("sha256", "")):
                found.add(normalized[raw_path])
    for item in report.get("trace", []):
        if not isinstance(item, Mapping):
            continue
        for call in item.get("tool_calls", []):
            if not isinstance(call, Mapping) or not bool(call.get("ok")):
                continue
            name = str(call.get("name", ""))
            if name not in {"read_file", "run_python"}:
                continue
            arguments = call.get("arguments", {})
            if not isinstance(arguments, Mapping):
                arguments = {}
            if name == "read_file":
                raw_path = str(arguments.get("path", "")).replace("\\", "/").lower()
                if raw_path in normalized:
                    found.add(normalized[raw_path])
                elif Path(raw_path).name.lower() in basenames:
                    found.add(normalized[basenames[Path(raw_path).name.lower()]])
            elif name == "run_python":
                code = str(arguments.get("code", ""))
                if not re.search(
                    r"\b(open|read_text|read_bytes|read_csv|load|loads|VideoCapture)\b",
                    code,
                    flags=re.IGNORECASE,
                ):
                    continue
                evidence = " ".join([code, str(call.get("output", ""))]).replace(
                    "\\", "/"
                ).lower()
                for canonical, original in normalized.items():
                    if canonical in evidence or Path(canonical).name.lower() in evidence:
                        found.add(original)
    return sorted(found)


def build_task_tool_registry(
    task: Mapping[str, Any],
    args: argparse.Namespace,
) -> ToolRegistry | None:
    """Build the same globally configured tool capabilities for every task."""

    if not getattr(args, "enable_tools", False):
        return None
    prompt_domains = {
        (
            parsed.hostname.lower()[4:]
            if parsed.hostname.lower().startswith("www.")
            else parsed.hostname.lower()
        )
        for value in re.findall(r"https?://[^\s，。；、]+", str(task.get("prompt", "")))
        if (parsed := urllib.parse.urlparse(value)).hostname
    }
    allowed_domains = tuple(
        sorted(prompt_domains | set(getattr(args, "tool_allowed_domain", [])))
    )
    declared_assets = tuple(
        dict.fromkeys(
            str(value)
            for value in (
                *task.get("assets", []),
                *task.get("required_context_files", []),
            )
        )
    )
    return build_tool_registry(
        ToolConfig(
            enabled=True,
            workspace_root=SCRIPT_DIR,
            asset_paths=declared_assets,
            allow_workspace_read=args.tool_workspace_read,
            enable_python=args.tool_python,
            enable_web_fetch=args.tool_web_fetch,
            enable_web_search=args.tool_web_search,
            allowed_domains=allowed_domains,
            max_tool_rounds=args.tool_max_rounds,
            max_output_chars=args.tool_max_output_chars,
            max_file_bytes=args.tool_max_file_bytes,
            python_timeout=args.tool_python_timeout,
            web_timeout=args.tool_web_timeout,
            web_max_retries=args.tool_web_max_retries,
            web_retry_base_delay=args.tool_web_retry_base_delay,
            infrastructure_run_retries=args.tool_infrastructure_run_retries,
            output_directory=ARTIFACT_OUTPUT_DIRECTORY,
        )
    )


async def collect_one_trajectory(
    *,
    experiment_dir: Path,
    task: Mapping[str, Any],
    topology_id: str,
    repeat_index: int,
    args: argparse.Namespace,
    model_client: OpenAICompatibleClient,
    tool_registry: ToolRegistry | None = None,
) -> tuple[Trajectory, bool]:
    """Load a compatible raw run or execute exactly one topology/repeat."""

    effective_rounds = effective_rounds_for_task(task, args.rounds)
    path = raw_result_path(
        experiment_dir,
        str(task["task_id"]),
        topology_id,
        repeat_index,
    )
    if tool_registry is None:
        tool_registry = build_task_tool_registry(task, args)
    tool_policy_fingerprint = (
        tool_registry.fingerprint if tool_registry is not None else None
    )
    changed = False
    report: Mapping[str, Any]
    if path.exists() and not args.overwrite:
        envelope = load_json(path)
        candidate = envelope.get("report")
        if isinstance(candidate, Mapping) and cached_run_matches(
            task,
            envelope,
            model=args.model,
            rounds=effective_rounds,
            thinking_mode=args.thinking_mode,
            tool_policy_fingerprint=tool_policy_fingerprint,
            allow_stale_delivery_policy=args.refinalize,
        ):
            report = candidate
            if args.refinalize or not report_has_current_finalizer(report):
                changed = True
                report = await finalize_report(
                    task=task,
                    report=report,
                    model_client=model_client,
                    artifact_workspace=_accepted_artifact_workspace(
                        experiment_dir
                        / "artifacts"
                        / str(task["task_id"])
                        / topology_id
                        / f"r{repeat_index}",
                        report,
                    ),
                )
                write_json_atomic(
                    path,
                    {
                        **envelope,
                        "delivery_profile_policy_version": DELIVERY_PROFILE_POLICY_VERSION,
                        "policy_snapshot": ACTIVE_POLICY.payload(),
                        "policy_fingerprint": ACTIVE_POLICY.fingerprint,
                        "completed_at": utc_now(),
                        "report": report,
                    },
                )
                print(
                    f"  {topology_id}/r{repeat_index}：已复用轨迹并重新整理最终答案",
                    flush=True,
                )
            else:
                print(
                    f"  {topology_id}/r{repeat_index}：使用已有结果",
                    flush=True,
                )
        else:
            changed = True
            archived = archive_stale_file(
                path,
                archive_root=experiment_dir / "stale_raw",
                reason="自适应实验发现原始轨迹缓存与当前执行配置不一致",
            )
            print(
                f"  {topology_id}/r{repeat_index}：旧结果已归档至 {archived}",
                flush=True,
            )
            report = {}
    else:
        report = {}

    if not report:
        changed = True
        started_at = utc_now()
        report = await run_one(
            task=task,
            topology_id=topology_id,
            repeat_index=repeat_index,
            rounds=effective_rounds,
            max_concurrency=args.max_concurrency,
            model_client=model_client,
            tool_registry=tool_registry,
            trajectory_workspace=(
                experiment_dir
                / "artifacts"
                / str(task["task_id"])
                / topology_id
                / f"r{repeat_index}"
            ),
        )
        write_json_atomic(
            path,
            {
                "schema_version": "1",
                "task": task,
                "topology_id": topology_id,
                "repeat_index": repeat_index,
                "model": args.model,
                "rounds": effective_rounds,
                "requested_rounds": args.rounds,
                "thinking_mode": args.thinking_mode,
                "context_preload_policy_version": CONTEXT_PRELOAD_POLICY_VERSION,
                "context_bundle_fingerprint": report.get(
                    "context_bundle_fingerprint"
                ),
                "tool_policy_fingerprint": tool_policy_fingerprint,
                "functional_alias_policy_version": FUNCTIONAL_ALIAS_POLICY_VERSION,
                "handoff_policy_version": HANDOFF_POLICY_VERSION,
                "delivery_profile_policy_version": DELIVERY_PROFILE_POLICY_VERSION,
                "policy_snapshot": ACTIVE_POLICY.payload(),
                "policy_fingerprint": ACTIVE_POLICY.fingerprint,
                "started_at": started_at,
                "completed_at": utc_now(),
                "report": report,
            },
        )
        print(
            f"  {topology_id}/r{repeat_index}：已保存，"
            f"tokens={report.get('total_tokens', 0)}",
            flush=True,
        )

    return (
        report_to_trajectory(task, report, repeat_index=repeat_index),
        changed,
    )


def cached_report_matches_team_info(
    task: Mapping[str, Any],
    report: Mapping[str, Any],
) -> bool:
    """检查缓存是否满足当前任务对 teaminfo 的使用要求和文档版本。"""

    prompt = str(task["prompt"])
    document = load_team_info()
    required = task_requires_team_info(
        prompt,
        document,
        task_title=str(task.get("title") or ""),
    )
    if not required:
        return True
    return bool(report.get("team_info_used")) and report.get(
        "team_info_sha256"
    ) == document.sha256


def cached_run_matches(
    task: Mapping[str, Any],
    envelope: Mapping[str, Any],
    *,
    model: str,
    rounds: int,
    thinking_mode: str | None,
    tool_policy_fingerprint: str | None = None,
    allow_stale_delivery_policy: bool = False,
) -> bool:
    """确认原始轨迹缓存来自完全相同的任务和执行配置。"""

    if envelope.get("schema_version") != "1":
        return False
    if envelope.get("model") != model or envelope.get("rounds") != rounds:
        return False
    if envelope.get("thinking_mode") != thinking_mode:
        return False
    if envelope.get("policy_fingerprint") != ACTIVE_POLICY.fingerprint:
        return False
    current_context_fingerprint = preload_task_context(
        task, project_root=SCRIPT_DIR
    ).fingerprint
    if envelope.get("context_bundle_fingerprint") != current_context_fingerprint:
        return False
    if envelope.get("tool_policy_fingerprint") != tool_policy_fingerprint:
        return False
    if (
        envelope.get("functional_alias_policy_version")
        != FUNCTIONAL_ALIAS_POLICY_VERSION
    ):
        return False
    if envelope.get("handoff_policy_version") != HANDOFF_POLICY_VERSION:
        return False
    if not allow_stale_delivery_policy and (
        envelope.get("delivery_profile_policy_version")
        != DELIVERY_PROFILE_POLICY_VERSION
    ):
        return False
    cached_task = envelope.get("task")
    if not isinstance(cached_task, Mapping):
        return False
    try:
        if task_fingerprint(cached_task) != task_fingerprint(task):
            return False
    except (KeyError, TypeError, ValueError):
        return False
    report = envelope.get("report")
    return isinstance(report, Mapping) and cached_report_matches_team_info(task, report)


def build_adarubric_config(args: argparse.Namespace) -> AdaRubricConfig:
    """让评分器复用 ai_for_dian 的 OpenAI 兼容服务配置。"""

    return AdaRubricConfig(
        llm=LLMConfig(
            provider="openai",
            model=args.judge_model or args.model,
            api_key=args.judge_api_key or args.api_key or "not-required",
            base_url=args.judge_base_url or args.base_url,
            max_retries=args.judge_max_retries,
            max_tokens=args.judge_max_tokens,
            thinking_mode=args.judge_thinking_mode,
        ),
        generator=GeneratorConfig(
            num_dimensions=args.num_dimensions,
            temperature=args.rubric_temperature,
        ),
        evaluator=EvaluatorConfig(
            aggregation_strategy=args.aggregation_strategy,
            recency_decay=args.recency_decay,
            max_concurrent=args.eval_concurrency,
            max_steps_per_request=args.eval_steps_per_request,
            temperature=args.eval_temperature,
            max_tokens=args.eval_max_tokens,
        ),
        filter=FilterConfig(
            strategy="absolute",
            min_score=args.min_score,
        ),
    )


async def close_adarubric_pipeline(pipeline: AdaRubricPipeline | None) -> None:
    """关闭 AdaRubric 内部共享的异步模型客户端。"""

    if pipeline is None:
        return
    generator = getattr(pipeline, "_generator", None)
    client = getattr(generator, "_client", None)
    close = getattr(client, "close", None)
    if close is not None:
        await close()


async def generate_rubrics_for_review(
    *,
    tasks: Sequence[Mapping[str, Any]],
    experiment_dir: Path,
    args: argparse.Namespace,
    pipeline: AdaRubricPipeline,
) -> int:
    """Generate Rubrics and review forms without running or scoring any topology."""

    generated_count = 0
    failed_task_ids: list[str] = []
    for task_number, task in enumerate(tasks, start=1):
        task_id = str(task["task_id"])
        print(f"[{task_number}/{len(tasks)}] {task_id}：准备 Rubric 人工审核", flush=True)
        preflight_error = task_preflight_error(task)
        if preflight_error is not None:
            raise ValueError(f"{task_id}：{preflight_error}")
        registry = build_task_tool_registry(task, args)
        tool_fingerprint = registry.fingerprint if registry is not None else None
        cache_path = experiment_dir / "rubrics" / f"{task_id}.json"
        review_path = rubric_review_path(experiment_dir, task_id)

        rubric: DynamicRubric | None = None
        if cache_path.exists():
            if args.regenerate_rubric:
                archived = archive_stale_file(
                    cache_path,
                    archive_root=experiment_dir / "stale_rubrics",
                    reason="用户要求重新生成 Rubric",
                )
                print(f"  {task_id}：旧 Rubric 已归档至 {archived}", flush=True)
            else:
                try:
                    rubric = load_cached_rubric(
                        cache_path,
                        task=task,
                        num_dimensions=args.num_dimensions,
                        judge_model=args.judge_model or args.model,
                        judge_thinking_mode=args.judge_thinking_mode,
                        tool_policy_fingerprint=tool_fingerprint,
                    )
                    print(f"  {task_id}：复用已缓存 Rubric", flush=True)
                except (KeyError, TypeError, ValueError) as exc:
                    archived = archive_stale_file(
                        cache_path,
                        archive_root=experiment_dir / "stale_rubrics",
                        reason=f"Rubric 缓存失效：{exc}",
                    )
                    print(f"  {task_id}：失效 Rubric 已归档至 {archived}", flush=True)
        if rubric is None:
            try:
                rubric = await pipeline.generate_rubric(
                    task_to_description(task),
                    num_dimensions=args.num_dimensions,
                )
            except RubricGenerationError as exc:
                failed_task_ids.append(task_id)
                append_failure(
                    experiment_dir / "failures.jsonl",
                    {
                        "occurred_at": utc_now(),
                        "stage": "rubric_review_generation",
                        "task_id": task_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
                print(
                    f"  {task_id}：Rubric 生成失败，已记录并继续下一题",
                    flush=True,
                )
                continue
            save_cached_rubric(
                cache_path,
                task=task,
                rubric=rubric,
                num_dimensions=args.num_dimensions,
                judge_model=args.judge_model or args.model,
                judge_thinking_mode=args.judge_thinking_mode,
                tool_policy_fingerprint=tool_fingerprint,
            )
            generated_count += 1
            print(f"  {task_id}：已生成 Rubric", flush=True)

        if review_path.exists() and not args.regenerate_rubric:
            try:
                existing_review = load_json(review_path)
                review_reusable = (
                    existing_review.get("schema_version")
                    == RUBRIC_REVIEW_SCHEMA_VERSION
                    and existing_review.get("task_id") == task_id
                    and existing_review.get("task_fingerprint")
                    == task_fingerprint(task)
                    and existing_review.get("generated_rubric_sha256")
                    == rubric_fingerprint(rubric)
                    and existing_review.get("tool_policy_fingerprint")
                    == tool_fingerprint
                )
            except (OSError, TypeError, ValueError):
                review_reusable = False
            if review_reusable:
                print(f"  {task_id}：保留已有人工审核文件", flush=True)
                continue
            archived = archive_stale_file(
                review_path,
                archive_root=experiment_dir / "stale_rubric_reviews",
                reason="任务、Rubric 或工具资产已变化，旧人工审核不再适用",
            )
            print(f"  {task_id}：失效审核文件已归档至 {archived}", flush=True)
        if review_path.exists():
            archived = archive_stale_file(
                review_path,
                archive_root=experiment_dir / "stale_rubric_reviews",
                reason="用户要求重新生成 Rubric，旧人工审核不再适用",
            )
            print(f"  {task_id}：旧审核文件已归档至 {archived}", flush=True)
        save_pending_rubric_review(
            review_path,
            task=task,
            rubric=rubric,
            num_dimensions=args.num_dimensions,
            judge_model=args.judge_model or args.model,
            judge_thinking_mode=args.judge_thinking_mode,
            tool_policy_fingerprint=tool_fingerprint,
        )
        print(f"  {task_id}：审核文件已写入 {review_path}", flush=True)
    if failed_task_ids:
        print(
            "Rubric 生成失败题目（可使用 --task-id 单独重试）："
            + ", ".join(failed_task_ids),
            flush=True,
        )
    return generated_count


async def evaluate_task(
    *,
    pipeline: AdaRubricPipeline,
    task: Mapping[str, Any],
    trajectories: list[Trajectory],
    experiment_id: str,
    topologies: Sequence[str],
    repeats: int,
    num_dimensions: int,
    rubric: DynamicRubric | None,
    output_path: Path,
    qualification_score_source: str,
    quality_threshold: float,
    final_answer_dimension_min_score: float,
    tool_policy_fingerprint: str | None = None,
) -> DynamicRubric:
    """用同一份动态 rubric 并发评价同一道任务的所有拓扑轨迹。"""

    result = await pipeline.run(
        task_to_description(task),
        trajectories,
        rubric=rubric,
        num_dimensions=num_dimensions,
    )
    result.metadata.update(
        {
            "experiment_id": experiment_id,
            "task_title": task.get("title"),
            "topologies": list(topologies),
            "repeats": repeats,
            "qualification_score_source": qualification_score_source,
            "quality_threshold": quality_threshold,
            "final_answer_dimension_min_score": final_answer_dimension_min_score,
            "rubric_policy_version": RUBRIC_POLICY_VERSION,
            "evaluation_policy_version": EVALUATION_POLICY_VERSION,
            "task_requirement_policy_version": TASK_REQUIREMENT_POLICY_VERSION,
            "functional_alias_policy_version": FUNCTIONAL_ALIAS_POLICY_VERSION,
            "handoff_policy_version": HANDOFF_POLICY_VERSION,
            "delivery_profile_policy_version": DELIVERY_PROFILE_POLICY_VERSION,
            "tool_policy_fingerprint": tool_policy_fingerprint,
        }
    )
    survivors = []
    trajectory_by_id = {
        trajectory.trajectory_id: trajectory for trajectory in trajectories
    }
    task_context = task_to_description(task).context
    for evaluation in result.all_evaluations:
        qualification_score, passed = qualification_result(
            trajectory_score=float(evaluation.global_score),
            final_answer_score=evaluation.metadata.get("final_answer_score"),
            final_answer_dimension_scores=evaluation.metadata.get(
                "final_answer_dimension_scores"
            ),
            score_source=qualification_score_source,
            threshold=quality_threshold,
            final_answer_dimension_threshold=final_answer_dimension_min_score,
        )
        qualification_score, passed, policy_metadata = (
            apply_task_policy_qualification(
                qualification_score,
                passed,
                task_context=task_context,
                trajectory=trajectory_by_id[evaluation.trajectory_id],
                threshold=quality_threshold,
            )
        )
        minimum_dimension_score, dimension_gate_passed = (
            final_answer_dimension_gate(
                evaluation.metadata.get("final_answer_dimension_scores"),
                final_answer_dimension_min_score,
            )
        )
        evaluation.passed_threshold = passed
        evaluation.metadata.update(
            {
                "qualification_score": qualification_score,
                "qualification_score_source": qualification_score_source,
                "quality_threshold": quality_threshold,
                "final_answer_dimension_min_score": final_answer_dimension_min_score,
                "minimum_final_answer_dimension_score": minimum_dimension_score,
                "final_answer_dimension_gate_passed": dimension_gate_passed,
                **policy_metadata,
            }
        )
        if passed:
            survivors.append(evaluation)
    result.surviving_evaluations = survivors
    run = result.to_evaluation_run()
    write_json_atomic(output_path, run.model_dump(mode="json"))
    return result.rubric


async def evaluate_task_incremental(
    *,
    pipeline: AdaRubricPipeline,
    task: Mapping[str, Any],
    trajectories: list[Trajectory],
    rubric: DynamicRubric,
    output_path: Path,
    args: argparse.Namespace,
    adaptive_metadata: Mapping[str, Any],
) -> EvaluationRun:
    """Evaluate only unseen trajectories and atomically merge the task snapshot."""

    previous: EvaluationRun | None = None
    if output_path.exists():
        previous = EvaluationRun.model_validate(load_json(output_path))
    existing_ids = (
        {evaluation.trajectory_id for evaluation in previous.evaluations}
        if previous is not None
        else set()
    )
    new_trajectories = [
        trajectory
        for trajectory in trajectories
        if trajectory.trajectory_id not in existing_ids
    ]

    if new_trajectories:
        result = await pipeline.run(
            task_to_description(task),
            new_trajectories,
            rubric=rubric,
            num_dimensions=args.num_dimensions,
        )
        new_evaluations = result.all_evaluations
        provenance = result.provenance
        run_id = previous.run_id if previous is not None else result.run_id
    elif previous is not None:
        new_evaluations = []
        provenance = previous.provenance
        run_id = previous.run_id
    else:
        raise ValueError("自适应评分没有可评价轨迹")

    for evaluation in new_evaluations:
        score, passed = qualification_result(
            trajectory_score=float(evaluation.global_score),
            final_answer_score=evaluation.metadata.get("final_answer_score"),
            final_answer_dimension_scores=evaluation.metadata.get(
                "final_answer_dimension_scores"
            ),
            score_source=args.qualification_score_source,
            threshold=args.min_score,
            final_answer_dimension_threshold=(
                args.final_answer_dimension_min_score
            ),
        )
        trajectory_by_id = {
            trajectory.trajectory_id: trajectory for trajectory in new_trajectories
        }
        score, passed, policy_metadata = apply_task_policy_qualification(
            score,
            passed,
            task_context=task_to_description(task).context,
            trajectory=trajectory_by_id[evaluation.trajectory_id],
            threshold=args.min_score,
        )
        minimum_dimension_score, dimension_gate_passed = final_answer_dimension_gate(
            evaluation.metadata.get("final_answer_dimension_scores"),
            args.final_answer_dimension_min_score,
        )
        evaluation.passed_threshold = passed
        evaluation.metadata.update(
            {
                "qualification_score": score,
                "qualification_score_source": args.qualification_score_source,
                "quality_threshold": args.min_score,
                "final_answer_dimension_min_score": (
                    args.final_answer_dimension_min_score
                ),
                "minimum_final_answer_dimension_score": minimum_dimension_score,
                "final_answer_dimension_gate_passed": dimension_gate_passed,
                **policy_metadata,
            }
        )

    all_trajectories = (
        list(previous.trajectories) if previous is not None else []
    ) + new_trajectories
    all_evaluations = (
        list(previous.evaluations) if previous is not None else []
    ) + new_evaluations
    survivors = [
        evaluation.trajectory_id
        for evaluation in all_evaluations
        if bool(evaluation.passed_threshold)
    ]
    metadata = {
        "experiment_id": args.experiment_id,
        "task_title": task.get("title"),
        "topologies": list(args.topologies),
        "repeats": args.repeats,
        "qualification_score_source": args.qualification_score_source,
        "quality_threshold": args.min_score,
        "final_answer_dimension_min_score": args.final_answer_dimension_min_score,
        "rubric_policy_version": RUBRIC_POLICY_VERSION,
        "evaluation_policy_version": EVALUATION_POLICY_VERSION,
        "task_requirement_policy_version": TASK_REQUIREMENT_POLICY_VERSION,
        "functional_alias_policy_version": FUNCTIONAL_ALIAS_POLICY_VERSION,
        "handoff_policy_version": HANDOFF_POLICY_VERSION,
        "delivery_profile_policy_version": DELIVERY_PROFILE_POLICY_VERSION,
        "adaptive_policy_version": ADAPTIVE_POLICY_VERSION,
        **dict(adaptive_metadata),
    }
    run = EvaluationRun(
        run_id=run_id,
        task=task_to_description(task),
        trajectories=all_trajectories,
        rubric=rubric,
        evaluations=all_evaluations,
        surviving_trajectory_ids=survivors,
        provenance=provenance,
        metadata=metadata,
    )
    write_json_atomic(output_path, run.model_dump(mode="json"))
    return run


def evaluation_cache_matches(
    path: Path,
    *,
    judge_model: str,
    judge_base_url: str | None,
    judge_thinking_mode: str | None,
    num_dimensions: int,
    qualification_score_source: str,
    quality_threshold: float,
    final_answer_dimension_min_score: float,
    tool_policy_fingerprint: str | None = None,
    expected_rubric_fingerprint: str | None = None,
) -> bool:
    """Reject evaluations produced by another Judge or scoring policy."""

    try:
        run = load_json(path)
        metadata = run.get("metadata", {})
        if metadata.get("rubric_policy_version") != RUBRIC_POLICY_VERSION:
            return False
        if metadata.get("evaluation_policy_version") != EVALUATION_POLICY_VERSION:
            return False
        if (
            metadata.get("task_requirement_policy_version")
            != TASK_REQUIREMENT_POLICY_VERSION
        ):
            return False
        if (
            metadata.get("functional_alias_policy_version")
            != FUNCTIONAL_ALIAS_POLICY_VERSION
        ):
            return False
        if metadata.get("handoff_policy_version") != HANDOFF_POLICY_VERSION:
            return False
        if (
            metadata.get("delivery_profile_policy_version")
            != DELIVERY_PROFILE_POLICY_VERSION
        ):
            return False
        if metadata.get("tool_policy_fingerprint") != tool_policy_fingerprint:
            return False
        if metadata.get("qualification_score_source") != qualification_score_source:
            return False
        if float(metadata.get("quality_threshold", -1)) != quality_threshold:
            return False
        if (
            float(metadata.get("final_answer_dimension_min_score", -1))
            != final_answer_dimension_min_score
        ):
            return False
        rubric = DynamicRubric.model_validate(run.get("rubric"))
        if len(rubric.dimensions) != num_dimensions:
            return False
        if (
            expected_rubric_fingerprint is not None
            and rubric_fingerprint(rubric) != expected_rubric_fingerprint
        ):
            return False
        llm_config = (
            run.get("provenance", {})
            .get("declared_config", {})
            .get("llm", {})
        )
        return (
            llm_config.get("model") == judge_model
            and (llm_config.get("base_url") or None) == (judge_base_url or None)
            and llm_config.get("thinking_mode") == judge_thinking_mode
        )
    except (KeyError, TypeError, ValueError):
        return False


def qualification_result(
    *,
    trajectory_score: float,
    final_answer_score: Any,
    final_answer_dimension_scores: Any = None,
    score_source: str,
    threshold: float,
    final_answer_dimension_threshold: float | None = None,
) -> tuple[float | None, bool]:
    """Return the score used for qualification and whether it passes."""

    final_score = (
        float(final_answer_score) if final_answer_score is not None else None
    )
    if score_source == "trajectory":
        score = trajectory_score
    elif score_source == "final_answer":
        score = final_score
    elif score_source == "both":
        score = min(trajectory_score, final_score) if final_score is not None else None
    else:
        raise ValueError(f"未知的达标分数来源：{score_source}")
    passed = score is not None and score >= threshold
    if score_source in {"final_answer", "both"} and final_answer_dimension_threshold is not None:
        _, dimension_gate_passed = final_answer_dimension_gate(
            final_answer_dimension_scores,
            final_answer_dimension_threshold,
        )
        passed = passed and dimension_gate_passed
    return score, passed


def task_policy_gate(
    task_context: Mapping[str, Any],
    trajectory: Mapping[str, Any] | Trajectory,
) -> tuple[bool, dict[str, Any]]:
    """Apply topology and supplied-context hard requirements after answer scoring."""

    metadata = (
        trajectory.metadata
        if isinstance(trajectory, Trajectory)
        else trajectory.get("metadata", {})
    )
    topology_id = str(metadata.get("topology_id", ""))
    requires_multi_agent = bool(task_context.get("requires_multi_agent", False))
    topology_structure_passed = not requires_multi_agent or topology_id != "T0"
    feedback_loop_required = requires_multi_agent and task_requires_feedback_loop(
        task_context
    )
    feedback_loop_topology_passed = (
        not feedback_loop_required or topology_id in {"T3", "T4"}
    )
    alias_resolution_passed = not requires_multi_agent or bool(
        metadata.get("functional_alias_resolution_passed", False)
    )
    alias_evidence_passed = not requires_multi_agent or bool(
        metadata.get("functional_alias_evidence_passed", False)
    )
    topology_passed = (
        topology_structure_passed
        and feedback_loop_topology_passed
        and alias_resolution_passed
        and alias_evidence_passed
    )
    context_required = bool(task_context.get("context_required", False))
    context_status = str(task_context.get("context_status", "not_required"))
    context_passed = not context_required or (
        context_status == "provided" and bool(metadata.get("context_read_satisfied"))
    )
    delivery_passed = bool(metadata.get("delivery_validation_passed", True))
    reasons: list[str] = []
    if not topology_structure_passed:
        reasons.append("multi_agent_topology_required")
    if topology_structure_passed and not feedback_loop_topology_passed:
        reasons.append("feedback_loop_topology_incompatible")
    if topology_structure_passed and not alias_resolution_passed:
        reasons.append("functional_alias_incompatible_topology")
    elif topology_structure_passed and not alias_evidence_passed:
        reasons.append("functional_alias_evidence_missing")
    if context_required and context_status != "provided":
        reasons.append("required_context_missing_from_dataset")
    elif not context_passed:
        reasons.append("required_context_not_fully_read")
    if not delivery_passed:
        reasons.append("delivery_contract_not_satisfied")
    policy_passed = topology_passed and context_passed and delivery_passed
    return policy_passed, {
        "task_policy_gate_passed": policy_passed,
        "topology_requirement_passed": topology_passed,
        "topology_structure_passed": topology_structure_passed,
        "feedback_loop_required": feedback_loop_required,
        "feedback_loop_topology_passed": feedback_loop_topology_passed,
        "functional_alias_resolution_passed": alias_resolution_passed,
        "functional_alias_evidence_passed": alias_evidence_passed,
        "context_requirement_passed": context_passed,
        "delivery_validation_passed": delivery_passed,
        "delivery_validation_issues": list(
            metadata.get("delivery_validation_issues", [])
        ),
        "task_policy_penalties": reasons,
    }


def apply_task_policy_qualification(
    score: float | None,
    passed: bool,
    *,
    task_context: Mapping[str, Any],
    trajectory: Mapping[str, Any] | Trajectory,
    threshold: float = 4.0,
) -> tuple[float | None, bool, dict[str, Any]]:
    """Hard-fail policy violations and expose a zero adjusted qualification score."""

    policy_passed, policy_metadata = task_policy_gate(task_context, trajectory)
    if policy_passed:
        metadata = trajectory.metadata if isinstance(trajectory, Trajectory) else trajectory.get("metadata", {})
        quality = metadata.get("contract_quality") or {}
        if quality.get("policy_version") == REQUIREMENT_PRIORITY_VERSION:
            assessment = quality_assessment(quality.get("findings", []))
            deduction = assessment["deduction"]
        else:
            assessment, deduction = None, 0.0
        adjusted = round(max(0.0, score - deduction), 10) if score is not None and deduction else score
        policy_metadata.update(pre_quality_qualification_score=score, contract_quality_deduction=deduction,
                               contract_quality_assessment=assessment)
        return adjusted, passed and (adjusted is not None and adjusted >= threshold), policy_metadata
    policy_metadata["pre_policy_qualification_score"] = score
    policy_metadata["qualification_penalty_score"] = 0.0
    return (0.0 if score is not None else None), False, policy_metadata


def final_answer_dimension_gate(
    dimension_scores: Any,
    threshold: float,
) -> tuple[float | None, bool]:
    """Require every answer-visible rubric dimension to meet the quality floor."""

    if not isinstance(dimension_scores, Mapping) or not dimension_scores:
        return None, False
    try:
        values = [float(value) for value in dimension_scores.values()]
    except (TypeError, ValueError):
        return None, False
    minimum = min(values)
    return minimum, minimum >= threshold


def adaptive_observations(
    run: EvaluationRun,
    *,
    score_source: str,
    threshold: float,
    final_answer_dimension_threshold: float,
) -> dict[str, list[dict[str, Any]]]:
    """Group scored adaptive runs by topology in repeat order."""

    trajectory_by_id = {
        trajectory.trajectory_id: trajectory for trajectory in run.trajectories
    }
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for evaluation in run.evaluations:
        trajectory = trajectory_by_id[evaluation.trajectory_id]
        topology_id = str(trajectory.metadata.get("topology_id", ""))
        score, passed = qualification_result(
            trajectory_score=float(evaluation.global_score),
            final_answer_score=evaluation.metadata.get("final_answer_score"),
            final_answer_dimension_scores=evaluation.metadata.get(
                "final_answer_dimension_scores"
            ),
            score_source=score_source,
            threshold=threshold,
            final_answer_dimension_threshold=final_answer_dimension_threshold,
        )
        pre_policy_score = float(score) if score is not None else 0.0
        score, passed, policy_metadata = apply_task_policy_qualification(
            score,
            passed,
            task_context=run.task.context,
            trajectory=trajectory,
            threshold=threshold,
        )
        policy_penalties = tuple(
            str(value)
            for value in policy_metadata.get("task_policy_penalties", [])
        )
        deterministic_ineligibility_reasons = tuple(
            value
            for value in policy_penalties
            if value
            in {
                "multi_agent_topology_required",
                "feedback_loop_topology_incompatible",
                "functional_alias_incompatible_topology",
                "required_context_missing_from_dataset",
            }
        )
        delivery_issues = tuple(
            str(value)
            for value in trajectory.metadata.get("delivery_validation_issues", [])
        )
        registration_missing = tuple(
            str(value)
            for value in trajectory.metadata.get(
                "logical_artifact_registration_missing_ids", []
            )
        )
        execution_missing = tuple(
            str(value)
            for value in trajectory.metadata.get(
                "artifact_execution_evidence_missing_agent_ids", []
            )
        )
        grouped[topology_id].append(
            {
                "repeat_index": int(trajectory.metadata.get("repeat_index", 0)),
                "score": float(score) if score is not None else 0.0,
                "pre_policy_score": pre_policy_score,
                "passed": passed,
                "total_tokens": float(trajectory.metadata.get("total_tokens", 0)),
                "delivery_issue_count": len(delivery_issues),
                "registration_missing_count": len(registration_missing),
                "execution_missing_count": len(execution_missing),
                "eligible_for_adaptive_retest": not bool(
                    deterministic_ineligibility_reasons
                ),
                "adaptive_ineligibility_reasons": list(
                    deterministic_ineligibility_reasons
                ),
            }
        )
    for observations in grouped.values():
        observations.sort(key=lambda item: int(item["repeat_index"]))
    return grouped


def choose_adaptive_stage_two(
    observations: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    threshold: float,
    cost_tolerance: float,
    score_band: float,
    failure_margin: float,
) -> list[str]:
    """Choose topologies that deserve a second independent run."""

    first = {
        topology_id: items[0]
        for topology_id, items in observations.items()
        if items and bool(items[0].get("eligible_for_adaptive_retest", True))
    }
    selected: set[str] = set()
    passed = [
        (topology_id, item)
        for topology_id, item in first.items()
        if bool(item["passed"])
    ]
    if passed:
        cheapest_cost = min(float(item["total_tokens"]) for _, item in passed)
        selected.update(
            topology_id
            for topology_id, item in passed
            if float(item["total_tokens"])
            <= cheapest_cost * (1.0 + cost_tolerance)
        )

    # Borderline failures may be random; borderline passes also need confirmation.
    selected.update(
        topology_id
        for topology_id, item in first.items()
        if abs(float(item["score"]) - threshold) <= score_band
    )
    selected.update(
        topology_id
        for topology_id, item in first.items()
        if not bool(item["passed"])
        and float(item["score"]) >= threshold - failure_margin
    )

    if not selected and first:
        # A delivery hard gate makes every adjusted score zero.  In that case,
        # insertion order is not evidence of quality: continue with the run
        # that is closest to a complete delivery, then use its Judge score and
        # cost as deterministic tie-breakers.
        selected.add(
            min(
                first,
                key=lambda topology_id: (
                    int(first[topology_id].get("delivery_issue_count", 0)),
                    int(first[topology_id].get("registration_missing_count", 0)),
                    int(first[topology_id].get("execution_missing_count", 0)),
                    -float(
                        first[topology_id].get(
                            "pre_policy_score", first[topology_id]["score"]
                        )
                    ),
                    float(first[topology_id]["total_tokens"]),
                    topology_id,
                ),
            )
        )
    return sorted(selected)


def choose_adaptive_stage_three(
    observations: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    threshold: float,
    cost_tolerance: float,
    score_band: float,
    score_gap: float,
    failure_margin: float,
) -> list[str]:
    """Choose uncertain two-run candidates for a final third run."""

    twice = {
        topology_id: list(items)
        for topology_id, items in observations.items()
        if len(items) >= 2
        and all(
            bool(item.get("eligible_for_adaptive_retest", True))
            for item in items[:2]
        )
    }
    selected: set[str] = set()
    stats: dict[str, dict[str, float | int]] = {}
    for topology_id, items in twice.items():
        stats[topology_id] = {
            "passes": sum(bool(item["passed"]) for item in items[:2]),
            "mean_score": mean(float(item["score"]) for item in items[:2]),
            "mean_tokens": mean(float(item["total_tokens"]) for item in items[:2]),
            "mean_pre_policy_score": mean(
                float(item.get("pre_policy_score", item["score"]))
                for item in items[:2]
            ),
            "mean_delivery_issues": mean(
                float(item.get("delivery_issue_count", 0)) for item in items[:2]
            ),
            "mean_registration_missing": mean(
                float(item.get("registration_missing_count", 0))
                for item in items[:2]
            ),
            "mean_execution_missing": mean(
                float(item.get("execution_missing_count", 0))
                for item in items[:2]
            ),
        }

    # A pass/fail split is direct evidence of instability.
    selected.update(
        topology_id
        for topology_id, stat in stats.items()
        if int(stat["passes"]) == 1
    )
    selected.update(
        topology_id
        for topology_id, stat in stats.items()
        if abs(float(stat["mean_score"]) - threshold) <= score_band
    )

    reliable = [
        (topology_id, stat)
        for topology_id, stat in stats.items()
        if int(stat["passes"]) == 2
    ]
    if reliable:
        cheapest_cost = min(float(stat["mean_tokens"]) for _, stat in reliable)
        selected.update(
            topology_id
            for topology_id, stat in reliable
            if float(stat["mean_tokens"])
            <= cheapest_cost * (1.0 + cost_tolerance)
        )
    elif stats:
        best_score = max(float(stat["mean_score"]) for stat in stats.values())
        if best_score >= threshold - failure_margin:
            selected.update(
                topology_id
                for topology_id, stat in stats.items()
                if best_score - float(stat["mean_score"]) <= score_gap
            )

    if not selected and stats:
        selected.add(
            min(
                stats,
                key=lambda topology_id: (
                    float(stats[topology_id]["mean_delivery_issues"]),
                    float(stats[topology_id]["mean_registration_missing"]),
                    float(stats[topology_id]["mean_execution_missing"]),
                    -float(stats[topology_id]["mean_pre_policy_score"]),
                    float(stats[topology_id]["mean_tokens"]),
                    topology_id,
                ),
            )
        )
    return sorted(selected)


def adaptive_final_decision(
    observations: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    threshold: float,
    cost_tolerance: float,
    failure_margin: float,
    required_repeats: int = 3,
) -> dict[str, Any]:
    """Return a conservative selected/uncertain/no-qualified Oracle decision."""

    stats: list[dict[str, Any]] = []
    for topology_id, items in observations.items():
        if len(items) < required_repeats:
            continue
        used = list(items)[:required_repeats]
        if not all(
            bool(item.get("eligible_for_adaptive_retest", True))
            for item in used
        ):
            continue
        stats.append(
            {
                "topology_id": topology_id,
                "passes": sum(bool(item["passed"]) for item in used),
                "mean_score": mean(float(item["score"]) for item in used),
                "mean_tokens": mean(float(item["total_tokens"]) for item in used),
            }
        )

    qualified = [item for item in stats if item["passes"] == required_repeats]
    qualified.sort(key=lambda item: (item["mean_tokens"], -item["mean_score"], item["topology_id"]))
    if qualified:
        cheapest = qualified[0]
        close = [
            item
            for item in qualified
            if item["mean_tokens"]
            <= cheapest["mean_tokens"] * (1.0 + cost_tolerance)
        ]
        if len(close) > 1:
            return {
                "status": "oracle_uncertain",
                "topology_id": "",
                "candidate_topologies": [item["topology_id"] for item in close],
                "uncertainty_reason": "qualified_topology_costs_too_close",
            }
        return {
            "status": "selected",
            "topology_id": cheapest["topology_id"],
            "candidate_topologies": [cheapest["topology_id"]],
            "uncertainty_reason": "",
        }

    plausible = [
        item
        for item in stats
        if item["passes"] > 0 or item["mean_score"] >= threshold - failure_margin
    ]
    if plausible:
        plausible.sort(key=lambda item: (-item["mean_score"], item["mean_tokens"]))
        return {
            "status": "oracle_uncertain",
            "topology_id": "",
            "candidate_topologies": [item["topology_id"] for item in plausible],
            "uncertainty_reason": "no_stable_qualified_topology_after_three_runs",
        }
    return {
        "status": "no_qualified_topology",
        "topology_id": "",
        "candidate_topologies": [],
        "uncertainty_reason": "all_retested_topologies_clearly_below_threshold",
    }


async def run_adaptive_task(
    *,
    experiment_dir: Path,
    task: Mapping[str, Any],
    args: argparse.Namespace,
    executor_client: OpenAICompatibleClient,
    pipeline: AdaRubricPipeline,
    failures_path: Path,
    approved_rubric: DynamicRubric | None = None,
) -> None:
    """Run one task with three-stage adaptive topology racing."""

    task_id = str(task["task_id"])
    evaluation_path = experiment_dir / "evaluations" / f"{task_id}.json"
    rubric_path = experiment_dir / "rubrics" / f"{task_id}.json"
    task_tool_registry = build_task_tool_registry(task, args)
    task_tool_policy_fingerprint = (
        task_tool_registry.fingerprint if task_tool_registry is not None else None
    )

    if evaluation_path.exists() and not (
        args.overwrite or args.rescore or args.regenerate_rubric or args.refinalize
    ):
        if evaluation_cache_matches(
            evaluation_path,
            judge_model=args.judge_model or args.model,
            judge_base_url=args.judge_base_url or args.base_url,
            judge_thinking_mode=args.judge_thinking_mode,
            num_dimensions=args.num_dimensions,
            qualification_score_source=args.qualification_score_source,
            quality_threshold=args.min_score,
            final_answer_dimension_min_score=(
                args.final_answer_dimension_min_score
            ),
            tool_policy_fingerprint=task_tool_policy_fingerprint,
            expected_rubric_fingerprint=(
                rubric_fingerprint(approved_rubric)
                if approved_rubric is not None
                else None
            ),
        ):
            cached = EvaluationRun.model_validate(load_json(evaluation_path))
            tool_policy_matches = cached.metadata.get(
                "tool_policy_fingerprint"
            ) == task_tool_policy_fingerprint
            if tool_policy_matches and (
                cached.metadata.get("adaptive_complete")
                or not cached.metadata.get("adaptive_repeats")
            ):
                print(f"  {task_id}：使用已有完整 AdaRubric 评分", flush=True)
                return
            if not tool_policy_matches:
                archived = archive_stale_file(
                    evaluation_path,
                    archive_root=experiment_dir / "stale_evaluations",
                    reason="Agent 工具策略或任务资产内容已变化",
                )
                print(f"  {task_id}：旧评分已归档至 {archived}", flush=True)
        else:
            archived = archive_stale_file(
                evaluation_path,
                archive_root=experiment_dir / "stale_evaluations",
                reason="自适应实验的 Judge 或评分配置已变化",
            )
            print(f"  {task_id}：旧评分已归档至 {archived}", flush=True)
    elif evaluation_path.exists():
        archived = archive_stale_file(
            evaluation_path,
            archive_root=experiment_dir / "stale_evaluations",
            reason="自适应实验按用户要求重新执行评分阶段",
        )
        print(f"  {task_id}：旧评分已归档至 {archived}", flush=True)

    rubric: DynamicRubric | None = approved_rubric
    if rubric is not None:
        print(f"  {task_id}：使用人工批准的 AdaRubric 映射", flush=True)
    if rubric is None and rubric_path.exists():
        if args.regenerate_rubric:
            archived = archive_stale_file(
                rubric_path,
                archive_root=experiment_dir / "stale_rubrics",
                reason="用户要求为自适应实验重新生成 Rubric",
            )
            print(f"  {task_id}：旧 rubric 已归档至 {archived}", flush=True)
        else:
            try:
                rubric = load_cached_rubric(
                    rubric_path,
                    task=task,
                    num_dimensions=args.num_dimensions,
                    judge_model=args.judge_model or args.model,
                    judge_thinking_mode=args.judge_thinking_mode,
                    tool_policy_fingerprint=task_tool_policy_fingerprint,
                )
                print(f"  {task_id}：复用固定 AdaRubric", flush=True)
            except (KeyError, TypeError, ValueError) as exc:
                archived = archive_stale_file(
                    rubric_path,
                    archive_root=experiment_dir / "stale_rubrics",
                    reason=f"自适应实验 rubric 缓存失效：{exc}",
                )
                print(f"  {task_id}：rubric 已归档至 {archived}", flush=True)
    if rubric is None:
        rubric = await pipeline.generate_rubric(
            task_to_description(task),
            num_dimensions=args.num_dimensions,
        )
        save_cached_rubric(
            rubric_path,
            task=task,
            rubric=rubric,
            num_dimensions=args.num_dimensions,
            judge_model=args.judge_model or args.model,
            judge_thinking_mode=args.judge_thinking_mode,
            tool_policy_fingerprint=task_tool_policy_fingerprint,
        )
        print(f"  {task_id}：新 AdaRubric 已生成并缓存", flush=True)

    stage_candidates: dict[str, list[str]] = {"1": list(args.topologies)}
    latest_run: EvaluationRun | None = None

    async def execute_stage(
        repeat_index: int,
        candidates: Sequence[str],
    ) -> EvaluationRun | None:
        stage_trajectories: list[Trajectory] = []
        stage_ok = True
        for topology_id in candidates:
            try:
                trajectory, _ = await collect_one_trajectory(
                    experiment_dir=experiment_dir,
                    task=task,
                    topology_id=topology_id,
                    repeat_index=repeat_index,
                    args=args,
                    model_client=executor_client,
                    tool_registry=task_tool_registry,
                )
                stage_trajectories.append(trajectory)
            except Exception as exc:
                stage_ok = False
                append_failure(
                    failures_path,
                    {
                        "occurred_at": utc_now(),
                        "stage": f"adaptive_execution_{repeat_index + 1}",
                        "task_id": task_id,
                        "topology_id": topology_id,
                        "repeat_index": repeat_index,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
                print(
                    f"  {topology_id}/r{repeat_index}：失败：{exc}",
                    flush=True,
                )
                if args.fail_fast:
                    raise
        if not stage_ok or len(stage_trajectories) != len(candidates):
            print(
                f"  {task_id}：自适应阶段 {repeat_index + 1} 不完整，"
                "下次运行将从缓存断点继续",
                flush=True,
            )
            return None
        return await evaluate_task_incremental(
            pipeline=pipeline,
            task=task,
            trajectories=stage_trajectories,
            rubric=rubric,
            output_path=evaluation_path,
            args=args,
            adaptive_metadata={
                "adaptive_repeats": True,
                "adaptive_complete": False,
                "adaptive_stage": repeat_index + 1,
                "adaptive_stage_candidates": stage_candidates,
                "adaptive_cost_tolerance": args.adaptive_cost_tolerance,
                "adaptive_score_band": args.adaptive_score_band,
                "adaptive_score_gap": args.adaptive_score_gap,
                "adaptive_failure_margin": args.adaptive_failure_margin,
                "tool_policy_fingerprint": task_tool_policy_fingerprint,
            },
        )

    def finish_adaptive_run(
        run: EvaluationRun,
        observations: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        completed_stage: int,
        decision: Mapping[str, Any],
    ) -> None:
        """Persist a terminal decision, including an early hard-gate stop."""

        repeats_by_topology = {
            topology_id: len(items) for topology_id, items in observations.items()
        }
        payload = run.model_dump(mode="json")
        payload["metadata"].update(
            {
                "adaptive_complete": True,
                "adaptive_stage": completed_stage,
                "adaptive_stage_candidates": stage_candidates,
                "adaptive_repeats_by_topology": repeats_by_topology,
                "oracle_decision": dict(decision),
            }
        )
        write_json_atomic(evaluation_path, payload)
        print(
            f"  {task_id}：自适应 Oracle 完成，status={decision['status']}, "
            f"topology={decision['topology_id'] or '-'}",
            flush=True,
        )

    latest_run = await execute_stage(0, stage_candidates["1"])
    if latest_run is None:
        return
    observations = adaptive_observations(
        latest_run,
        score_source=args.qualification_score_source,
        threshold=args.min_score,
        final_answer_dimension_threshold=args.final_answer_dimension_min_score,
    )
    stage_candidates["2"] = choose_adaptive_stage_two(
        observations,
        threshold=args.min_score,
        cost_tolerance=args.adaptive_cost_tolerance,
        score_band=args.adaptive_score_band,
        failure_margin=args.adaptive_failure_margin,
    )
    print(
        f"  {task_id}：阶段二候选 {', '.join(stage_candidates['2'])}",
        flush=True,
    )

    if not stage_candidates["2"]:
        finish_adaptive_run(
            latest_run,
            observations,
            completed_stage=1,
            decision={
                "status": "no_qualified_topology",
                "topology_id": "",
                "candidate_topologies": [],
                "uncertainty_reason": (
                    "no_topology_eligible_after_deterministic_policy_gates"
                ),
            },
        )
        return

    latest_run = await execute_stage(1, stage_candidates["2"])
    if latest_run is None:
        return
    observations = adaptive_observations(
        latest_run,
        score_source=args.qualification_score_source,
        threshold=args.min_score,
        final_answer_dimension_threshold=args.final_answer_dimension_min_score,
    )
    stage_candidates["3"] = choose_adaptive_stage_three(
        observations,
        threshold=args.min_score,
        cost_tolerance=args.adaptive_cost_tolerance,
        score_band=args.adaptive_score_band,
        score_gap=args.adaptive_score_gap,
        failure_margin=args.adaptive_failure_margin,
    )
    print(
        f"  {task_id}：阶段三候选 {', '.join(stage_candidates['3'])}",
        flush=True,
    )

    if not stage_candidates["3"]:
        finish_adaptive_run(
            latest_run,
            observations,
            completed_stage=2,
            decision={
                "status": "no_qualified_topology",
                "topology_id": "",
                "candidate_topologies": [],
                "uncertainty_reason": (
                    "no_topology_eligible_after_deterministic_policy_gates"
                ),
            },
        )
        return

    latest_run = await execute_stage(2, stage_candidates["3"])
    if latest_run is None:
        return
    observations = adaptive_observations(
        latest_run,
        score_source=args.qualification_score_source,
        threshold=args.min_score,
        final_answer_dimension_threshold=args.final_answer_dimension_min_score,
    )
    decision = adaptive_final_decision(
        observations,
        threshold=args.min_score,
        cost_tolerance=args.adaptive_cost_tolerance,
        failure_margin=args.adaptive_failure_margin,
        required_repeats=args.repeats,
    )
    finish_adaptive_run(
        latest_run,
        observations,
        completed_stage=3,
        decision=decision,
    )


def write_summary(
    experiment_dir: Path,
    *,
    qualification_score_source: str = "final_answer",
    quality_threshold: float = 4.0,
    final_answer_dimension_min_score: float = 4.0,
) -> int:
    """从已保存的评分结果重建汇总 CSV，天然避免断点续跑产生重复行。"""

    rows: list[dict[str, Any]] = []
    for path in sorted((experiment_dir / "evaluations").glob("*.json")):
        run = load_json(path)
        evaluation_by_id = {
            item["trajectory_id"]: item for item in run.get("evaluations", [])
        }
        for trajectory in run.get("trajectories", []):
            evaluation = evaluation_by_id.get(trajectory["trajectory_id"])
            if evaluation is None:
                continue
            metadata = trajectory.get("metadata", {})
            evaluation_metadata = evaluation.get("metadata", {})
            final_answer_score = evaluation_metadata.get("final_answer_score")
            final_answer_dimension_scores = evaluation_metadata.get(
                "final_answer_dimension_scores", {}
            )
            qualification_score, passed = qualification_result(
                trajectory_score=float(evaluation["global_score"]),
                final_answer_score=final_answer_score,
                final_answer_dimension_scores=final_answer_dimension_scores,
                score_source=qualification_score_source,
                threshold=quality_threshold,
                final_answer_dimension_threshold=(
                    final_answer_dimension_min_score
                ),
            )
            qualification_score, passed, policy_metadata = (
                apply_task_policy_qualification(
                    qualification_score,
                    passed,
                    task_context=run.get("task", {}).get("context", {}),
                    trajectory=trajectory,
                    threshold=quality_threshold,
                )
            )
            minimum_dimension_score, dimension_gate_passed = (
                final_answer_dimension_gate(
                    final_answer_dimension_scores,
                    final_answer_dimension_min_score,
                )
            )
            rows.append(
                {
                    "task_id": trajectory["task_id"],
                    "topology_id": metadata.get("topology_id", ""),
                    "repeat_index": metadata.get("repeat_index", ""),
                    "trajectory_id": trajectory["trajectory_id"],
                    "global_score": evaluation["global_score"],
                    "normalized_score": float(evaluation["global_score"]) / 5.0,
                    "trajectory_score": evaluation["global_score"],
                    "final_answer_score": final_answer_score,
                    "final_answer_normalized_score": (
                        float(final_answer_score) / 5.0
                        if final_answer_score is not None
                        else ""
                    ),
                    "qualification_score": qualification_score,
                    "qualification_score_source": qualification_score_source,
                    "quality_threshold": quality_threshold,
                    "final_answer_dimension_min_score": (
                        final_answer_dimension_min_score
                    ),
                    "minimum_final_answer_dimension_score": (
                        minimum_dimension_score
                    ),
                    "final_answer_dimension_gate_passed": dimension_gate_passed,
                    "passed": passed,
                    "pre_quality_qualification_score": policy_metadata.get("pre_quality_qualification_score", ""),
                    "contract_quality_deduction": policy_metadata.get("contract_quality_deduction", 0),
                    "contract_quality_assessment": json.dumps(policy_metadata.get("contract_quality_assessment"), ensure_ascii=False),
                    "topology_requirement_passed": policy_metadata.get(
                        "topology_requirement_passed", True
                    ),
                    "context_requirement_passed": policy_metadata.get(
                        "context_requirement_passed", True
                    ),
                    "task_policy_penalties": json.dumps(
                        policy_metadata.get("task_policy_penalties", []),
                        ensure_ascii=False,
                    ),
                    "context_read_satisfied": metadata.get(
                        "context_read_satisfied", True
                    ),
                    "context_files_read": json.dumps(
                        metadata.get("context_files_read", []),
                        ensure_ascii=False,
                    ),
                    "total_tokens": metadata.get("total_tokens", 0),
                    "topology_tokens": metadata.get("topology_tokens", 0),
                    "finalizer_tokens": metadata.get("finalizer_tokens", 0),
                    "finalizer_version": metadata.get("finalizer_version", ""),
                    "team_info_used": metadata.get("team_info_used", False),
                    "team_info_sha256": metadata.get("team_info_sha256", ""),
                    "team_info_matches": json.dumps(
                        metadata.get("team_info_matches", []),
                        ensure_ascii=False,
                    ),
                    "tool_policy_fingerprint": metadata.get(
                        "tool_policy_fingerprint", ""
                    ),
                    "tool_call_count": metadata.get("tool_call_count", 0),
                    "tool_attempt_count": metadata.get("tool_attempt_count", 0),
                    "tool_retry_count": metadata.get("tool_retry_count", 0),
                    "tool_cache_hit_count": metadata.get("tool_cache_hit_count", 0),
                    "model_request_count": metadata.get("model_request_count", 0),
                    "topology_model_request_count": metadata.get(
                        "topology_model_request_count", 0
                    ),
                    "finalizer_model_request_count": metadata.get(
                        "finalizer_model_request_count", 0
                    ),
                    "infrastructure_retry_count": metadata.get(
                        "infrastructure_retry_count", 0
                    ),
                    "discarded_attempt_tokens": metadata.get(
                        "discarded_attempt_tokens", 0
                    ),
                    "discarded_model_request_count": metadata.get(
                        "discarded_model_request_count", 0
                    ),
                    "discarded_tool_call_count": metadata.get(
                        "discarded_tool_call_count", 0
                    ),
                    "discarded_tool_attempt_count": metadata.get(
                        "discarded_tool_attempt_count", 0
                    ),
                    "discarded_tool_retry_count": metadata.get(
                        "discarded_tool_retry_count", 0
                    ),
                    "discarded_tool_cache_hit_count": metadata.get(
                        "discarded_tool_cache_hit_count", 0
                    ),
                    "dimension_scores": json.dumps(
                        evaluation.get("dimension_global_scores", {}),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    "final_answer_dimension_scores": json.dumps(
                        evaluation_metadata.get(
                            "final_answer_dimension_scores", {}
                        ),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )

    rows.sort(
        key=lambda row: (
            str(row["task_id"]),
            str(row["topology_id"]),
            int(row["repeat_index"]),
        )
    )
    output = experiment_dir / "summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".csv.tmp")
    fieldnames = [
        "pre_quality_qualification_score", "contract_quality_deduction", "contract_quality_assessment",
        "task_id",
        "topology_id",
        "repeat_index",
        "trajectory_id",
        "global_score",
        "normalized_score",
        "trajectory_score",
        "final_answer_score",
        "final_answer_normalized_score",
        "qualification_score",
        "qualification_score_source",
        "quality_threshold",
        "final_answer_dimension_min_score",
        "minimum_final_answer_dimension_score",
        "final_answer_dimension_gate_passed",
        "passed",
        "topology_requirement_passed",
        "context_requirement_passed",
        "task_policy_penalties",
        "context_read_satisfied",
        "context_files_read",
        "total_tokens",
        "topology_tokens",
        "finalizer_tokens",
        "finalizer_version",
        "team_info_used",
        "team_info_sha256",
        "team_info_matches",
        "tool_policy_fingerprint",
        "tool_call_count",
        "tool_attempt_count",
        "tool_retry_count",
        "tool_cache_hit_count",
        "model_request_count",
        "topology_model_request_count",
        "finalizer_model_request_count",
        "infrastructure_retry_count",
        "discarded_attempt_tokens",
        "discarded_model_request_count",
        "discarded_tool_call_count",
        "discarded_tool_attempt_count",
        "discarded_tool_retry_count",
        "discarded_tool_cache_hit_count",
        "dimension_scores",
        "final_answer_dimension_scores",
    ]
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    return len(rows)


def write_topology_selection(
    experiment_dir: Path,
    *,
    min_pass_rate: float,
    adaptive_mode: bool = False,
    required_repeats: int = 1,
    adaptive_cost_tolerance: float = 0.1,
    adaptive_failure_margin: float = 0.5,
) -> tuple[int, int]:
    """Aggregate repeats and select each task's cheapest qualified topology."""

    summary_path = experiment_dir / "summary.csv"
    if not summary_path.exists():
        return 0, 0
    with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
        run_rows = list(csv.DictReader(handle))

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in run_rows:
        grouped[(row["task_id"], row["topology_id"])].append(row)

    topology_rows: list[dict[str, Any]] = []
    for (task_id, topology_id), rows in sorted(grouped.items()):
        pass_rate = sum(row["passed"].lower() == "true" for row in rows) / len(rows)
        qualification_scores = [
            float(row["qualification_score"])
            for row in rows
            if row["qualification_score"] != ""
        ]
        topology_rows.append(
            {
                "task_id": task_id,
                "topology_id": topology_id,
                "repeats": len(rows),
                "mean_trajectory_score": mean(float(row["trajectory_score"]) for row in rows),
                "mean_final_answer_score": mean(float(row["final_answer_score"]) for row in rows),
                "qualification_score_source": rows[0]["qualification_score_source"],
                "mean_qualification_score": (
                    mean(qualification_scores) if qualification_scores else ""
                ),
                "quality_threshold": rows[0]["quality_threshold"],
                "final_answer_dimension_min_score": rows[0][
                    "final_answer_dimension_min_score"
                ],
                "pass_rate": pass_rate,
                "min_pass_rate": min_pass_rate,
                "qualified": (
                    pass_rate >= min_pass_rate and len(rows) >= required_repeats
                ),
                "mean_total_tokens": mean(float(row["total_tokens"]) for row in rows),
                "mean_topology_tokens": mean(float(row["topology_tokens"]) for row in rows),
                "mean_finalizer_tokens": mean(float(row["finalizer_tokens"]) for row in rows),
                "mean_tool_call_count": mean(
                    float(row.get("tool_call_count", 0) or 0) for row in rows
                ),
                "mean_model_request_count": mean(
                    float(row.get("model_request_count", 0) or 0) for row in rows
                ),
            }
        )

    topology_fields = [
        "task_id", "topology_id", "repeats", "mean_trajectory_score",
        "mean_final_answer_score", "qualification_score_source",
        "mean_qualification_score", "quality_threshold", "pass_rate",
        "final_answer_dimension_min_score",
        "min_pass_rate", "qualified", "mean_total_tokens",
        "mean_topology_tokens", "mean_finalizer_tokens",
        "mean_tool_call_count", "mean_model_request_count",
    ]
    topology_path = experiment_dir / "topology_summary.csv"
    topology_tmp = topology_path.with_suffix(".csv.tmp")
    with topology_tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=topology_fields)
        writer.writeheader()
        writer.writerows(topology_rows)
    topology_tmp.replace(topology_path)

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in topology_rows:
        by_task[str(row["task_id"])].append(row)
    selected_rows: list[dict[str, Any]] = []
    for task_id, rows in sorted(by_task.items()):
        eligible = [row for row in rows if row["qualified"]]
        if eligible:
            eligible.sort(
                key=lambda row: (
                    float(row["mean_total_tokens"]),
                    -float(row["mean_qualification_score"]),
                    str(row["topology_id"]),
                )
            )
            chosen = eligible[0]
            close = [
                row
                for row in eligible
                if float(row["mean_total_tokens"])
                <= float(chosen["mean_total_tokens"])
                * (1.0 + adaptive_cost_tolerance)
            ]
            if adaptive_mode and len(close) > 1:
                selected_rows.append(
                    {
                        "status": "oracle_uncertain",
                        "candidate_topologies": ",".join(
                            str(row["topology_id"]) for row in close
                        ),
                        "uncertainty_reason": "qualified_topology_costs_too_close",
                        "task_id": task_id,
                        "topology_id": "",
                        "quality_threshold": rows[0]["quality_threshold"],
                        "final_answer_dimension_min_score": rows[0][
                            "final_answer_dimension_min_score"
                        ],
                        "qualification_score_source": rows[0][
                            "qualification_score_source"
                        ],
                        "min_pass_rate": min_pass_rate,
                    }
                )
            else:
                selected_rows.append(
                    {
                        "status": "selected",
                        "candidate_topologies": str(chosen["topology_id"]),
                        "uncertainty_reason": "",
                        **chosen,
                    }
                )
        else:
            plausible = [
                row
                for row in rows
                if int(row["repeats"]) >= required_repeats
                and (
                    float(row["pass_rate"]) > 0
                    or float(row["mean_qualification_score"])
                    >= float(row["quality_threshold"])
                    - adaptive_failure_margin
                )
            ]
            status = (
                "oracle_uncertain"
                if adaptive_mode and plausible
                else "no_qualified_topology"
            )
            selected_rows.append(
                {
                    "status": status,
                    "candidate_topologies": ",".join(
                        str(row["topology_id"]) for row in plausible
                    ),
                    "uncertainty_reason": (
                        "no_stable_qualified_topology_after_three_runs"
                        if status == "oracle_uncertain"
                        else ""
                    ),
                    "task_id": task_id,
                    "topology_id": "",
                    "quality_threshold": rows[0]["quality_threshold"],
                    "final_answer_dimension_min_score": rows[0][
                        "final_answer_dimension_min_score"
                    ],
                    "qualification_score_source": rows[0]["qualification_score_source"],
                    "min_pass_rate": min_pass_rate,
                }
            )

    selected_fields = ["status", *topology_fields]
    if adaptive_mode:
        selected_fields.extend(["candidate_topologies", "uncertainty_reason"])
    selected_path = experiment_dir / "selected_topologies.csv"
    selected_tmp = selected_path.with_suffix(".csv.tmp")
    with selected_tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=selected_fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(selected_rows)
    selected_tmp.replace(selected_path)
    return len(topology_rows), len(selected_rows)


def build_dpo_records(
    experiment_dir: Path,
    *,
    min_margin: float,
    max_pairs_per_chosen: int | None,
    score_source: str = "trajectory",
    qualification_score_source: str = "final_answer",
    quality_threshold: float = 4.0,
    final_answer_dimension_min_score: float = 4.0,
) -> list[dict[str, Any]]:
    """从已保存的评分结果生成包含完整回答文本的 DPO 偏好对。"""

    records: list[dict[str, Any]] = []
    generator = DPOPairGenerator(
        min_margin=min_margin,
        max_pairs_per_chosen=max_pairs_per_chosen,
    )
    for path in sorted((experiment_dir / "evaluations").glob("*.json")):
        run = EvaluationRun.model_validate(load_json(path))
        trajectory_by_id = {
            trajectory.trajectory_id: trajectory for trajectory in run.trajectories
        }
        evaluation_by_id = {
            evaluation.trajectory_id: evaluation for evaluation in run.evaluations
        }
        qualified_ids = set()
        for evaluation in run.evaluations:
            qualification_score, passed = qualification_result(
                trajectory_score=float(evaluation.global_score),
                final_answer_score=evaluation.metadata.get("final_answer_score"),
                final_answer_dimension_scores=evaluation.metadata.get(
                    "final_answer_dimension_scores"
                ),
                score_source=qualification_score_source,
                threshold=quality_threshold,
                final_answer_dimension_threshold=(
                    final_answer_dimension_min_score
                ),
            )
            _, passed, _ = apply_task_policy_qualification(
                qualification_score,
                passed,
                task_context=run.task.context,
                trajectory=trajectory_by_id[evaluation.trajectory_id],
                threshold=quality_threshold,
            )
            if passed:
                qualified_ids.add(evaluation.trajectory_id)
        scored_evaluations = []
        for evaluation in run.evaluations:
            if score_source == "trajectory":
                preference_score = evaluation.global_score
            elif score_source == "final_answer":
                value = evaluation.metadata.get("final_answer_score")
                if value is None:
                    raise ValueError(
                        f"{evaluation.trajectory_id} 缺少 final_answer_score；"
                        "请先使用 --rescore 重新评分"
                    )
                preference_score = float(value)
            else:
                raise ValueError(f"未知 DPO score_source：{score_source}")
            policy_passed, _ = task_policy_gate(
                run.task.context,
                trajectory_by_id[evaluation.trajectory_id],
            )
            if not policy_passed:
                preference_score = 0.0
            scored_evaluations.append(
                evaluation.model_copy(update={"global_score": preference_score})
            )
        dataset = generator.generate(scored_evaluations)
        for pair_index, pair in enumerate(dataset.pairs, start=1):
            if pair.chosen_id not in qualified_ids:
                continue
            chosen = trajectory_by_id[pair.chosen_id]
            rejected = trajectory_by_id[pair.rejected_id]
            chosen_evaluation = evaluation_by_id[pair.chosen_id]
            rejected_evaluation = evaluation_by_id[pair.rejected_id]
            if not chosen.final_answer or not rejected.final_answer:
                raise ValueError(
                    f"{run.task.task_id} 的偏好对缺少 final_answer："
                    f"{pair.chosen_id}/{pair.rejected_id}"
                )
            records.append(
                {
                    "schema_version": "1",
                    "task_id": run.task.task_id,
                    "pair_id": f"{run.task.task_id}-p{pair_index:03d}",
                    "prompt": run.task.instruction,
                    "chosen_id": pair.chosen_id,
                    "chosen_topology": chosen.metadata.get("topology_id"),
                    "chosen_repeat_index": chosen.metadata.get("repeat_index"),
                    "chosen": chosen.final_answer,
                    "chosen_score": pair.chosen_score,
                    "chosen_trajectory_score": chosen_evaluation.global_score,
                    "chosen_final_answer_score": chosen_evaluation.metadata.get(
                        "final_answer_score"
                    ),
                    "chosen_dimension_scores": (
                        chosen_evaluation.metadata.get(
                            "final_answer_dimension_scores", {}
                        )
                        if score_source == "final_answer"
                        else chosen_evaluation.dimension_global_scores
                    ),
                    "rejected_id": pair.rejected_id,
                    "rejected_topology": rejected.metadata.get("topology_id"),
                    "rejected_repeat_index": rejected.metadata.get("repeat_index"),
                    "rejected": rejected.final_answer,
                    "rejected_score": pair.rejected_score,
                    "rejected_trajectory_score": rejected_evaluation.global_score,
                    "rejected_final_answer_score": rejected_evaluation.metadata.get(
                        "final_answer_score"
                    ),
                    "rejected_dimension_scores": (
                        rejected_evaluation.metadata.get(
                            "final_answer_dimension_scores", {}
                        )
                        if score_source == "final_answer"
                        else rejected_evaluation.dimension_global_scores
                    ),
                    "margin": round(pair.margin, 6),
                    "min_margin": min_margin,
                    "score_source": score_source,
                    "chosen_qualified": True,
                    "quality_threshold": quality_threshold,
                    "final_answer_dimension_min_score": (
                        final_answer_dimension_min_score
                    ),
                    "team_info_sha256": chosen.metadata.get("team_info_sha256")
                    or rejected.metadata.get("team_info_sha256"),
                }
            )
    return records


def write_dpo_outputs(
    experiment_dir: Path,
    *,
    min_margin: float,
    max_pairs_per_chosen: int | None,
    score_source: str = "trajectory",
    qualification_score_source: str = "final_answer",
    quality_threshold: float = 4.0,
    final_answer_dimension_min_score: float = 4.0,
) -> int:
    """重建 DPO JSONL、便于查看的 CSV，以及每个任务的独立 JSONL。"""

    records = build_dpo_records(
        experiment_dir,
        min_margin=min_margin,
        max_pairs_per_chosen=max_pairs_per_chosen,
        score_source=score_source,
        qualification_score_source=qualification_score_source,
        quality_threshold=quality_threshold,
        final_answer_dimension_min_score=final_answer_dimension_min_score,
    )
    write_jsonl_atomic(experiment_dir / "dpo_pairs.jsonl", records)

    active_evaluation_paths = sorted((experiment_dir / "evaluations").glob("*.json"))
    records_by_task: dict[str, list[dict[str, Any]]] = {
        path.stem: [] for path in active_evaluation_paths
    }
    for record in records:
        records_by_task.setdefault(str(record["task_id"]), []).append(record)
    for task_id, task_records in records_by_task.items():
        write_jsonl_atomic(
            experiment_dir / "dpo_pairs" / f"{task_id}.jsonl",
            task_records,
        )
    active_task_ids = set(records_by_task)
    per_task_directory = experiment_dir / "dpo_pairs"
    for stale_path in sorted(per_task_directory.glob("*.jsonl")):
        if stale_path.stem not in active_task_ids:
            archive_stale_file(
                stale_path,
                archive_root=experiment_dir / "stale_dpo_pairs",
                reason="对应任务当前没有有效的 AdaRubric evaluation",
            )

    csv_path = experiment_dir / "dpo_pairs.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = csv_path.with_suffix(".csv.tmp")
    fieldnames = [
        "task_id",
        "pair_id",
        "chosen_id",
        "chosen_topology",
        "chosen_score",
        "chosen_trajectory_score",
        "chosen_final_answer_score",
        "rejected_id",
        "rejected_topology",
        "rejected_score",
        "rejected_trajectory_score",
        "rejected_final_answer_score",
        "margin",
        "score_source",
        "chosen_qualified",
        "quality_threshold",
        "final_answer_dimension_min_score",
    ]
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(csv_path)
    return len(records)


def build_parser() -> argparse.ArgumentParser:
    """创建批量实验命令行接口。"""

    parser = argparse.ArgumentParser(description="批量运行 T0-T4 并使用 AdaRubric 评分")
    parser.add_argument(
        "--tasks-file",
        type=Path,
        default=SCRIPT_DIR / "data" / "tasks.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "results",
    )
    parser.add_argument("--experiment-id", default="default")
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=ALL_TOPOLOGIES,
        default=list(ALL_TOPOLOGIES),
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--adaptive-repeats",
        action="store_true",
        help=(
            "使用三阶段自适应复测：首轮遍历全部拓扑，第二、三轮只运行"
            "有竞争力或不确定的拓扑"
        ),
    )
    parser.add_argument(
        "--adaptive-cost-tolerance",
        type=float,
        default=0.10,
        help="平均 Token 成本相差不超过该比例时视为成本接近，默认 0.10",
    )
    parser.add_argument(
        "--adaptive-score-band",
        type=float,
        default=0.25,
        help="分数距离质量阈值不超过该值时进入复测，默认 0.25",
    )
    parser.add_argument(
        "--adaptive-score-gap",
        type=float,
        default=0.15,
        help="无稳定达标者时，候选均分差不超过该值视为难以区分",
    )
    parser.add_argument(
        "--adaptive-failure-margin",
        type=float,
        default=0.50,
        help="首次失败但距阈值不超过该值时保留复测机会，默认 0.50",
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="复用已有拓扑轨迹和固定 rubric，只重新评分",
    )
    parser.add_argument(
        "--refinalize",
        action="store_true",
        help="复用已有拓扑轨迹，只重新生成统一最终答案；相关评分会自动失效并重建",
    )
    parser.add_argument(
        "--regenerate-rubric",
        action="store_true",
        help="忽略任务级 rubric 缓存并重新生成；默认重新评分会复用固定 rubric",
    )
    parser.add_argument(
        "--rubric-only",
        action="store_true",
        help=(
            "只生成任务 Rubric 与人工审核文件，不运行 Agent 拓扑，也不评价答案"
        ),
    )
    parser.add_argument(
        "--require-approved-rubrics",
        action="store_true",
        help=(
            "运行前要求 rubric_reviews/<task_id>.json 已获人工批准，"
            "并使用其中审核后的 requirement_coverage"
        ),
    )
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--no-evaluate", action="store_true")
    parser.add_argument("--frozen-contract-report", type=Path,
                        help="单次不评分 smoke 使用已真实审查冻结的契约报告")
    parser.add_argument("--candidate-source", type=Path, help="单次诊断使用已修好的只读主源码")
    parser.add_argument("--candidate-source-sha256", help="诊断候选源码的预期 SHA-256")
    parser.add_argument("--diagnostic-replay-plan", type=Path, help="T3 只读源码诊断的本地验收脚本计划")

    parser.add_argument("--model", default=os.getenv("AI_MODEL") or os.getenv("OPENAI_MODEL"))
    parser.add_argument(
        "--base-url",
        default=os.getenv("AI_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "https://api.openai.com/v1",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("AI_API_KEY") or os.getenv("OPENAI_API_KEY") or "",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--execution-max-retries", type=int, default=3)
    parser.add_argument("--retry-base-delay", type=float, default=2.0)
    parser.add_argument(
        "--thinking-mode",
        choices=("enabled", "disabled"),
        default=os.getenv("AI_THINKING_MODE") or None,
        help="控制 DeepSeek 执行模型及 finalizer 的思考模式",
    )
    parser.add_argument(
        "--enable-tools",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="统一启用受控工具；默认开启，可用 --no-enable-tools 关闭全部工具",
    )
    parser.add_argument("--tool-workspace-read", action="store_true")
    parser.add_argument(
        "--tool-python", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--tool-web-fetch", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--tool-web-search", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--tool-allowed-domain", action="append", default=[])
    parser.add_argument("--tool-max-rounds", type=int, default=5)
    parser.add_argument("--tool-max-output-chars", type=int, default=20000)
    parser.add_argument("--tool-max-file-bytes", type=int, default=5000000)
    parser.add_argument("--tool-python-timeout", type=float, default=10.0)
    parser.add_argument("--tool-web-timeout", type=float, default=15.0)
    parser.add_argument("--tool-web-max-retries", type=int, default=3)
    parser.add_argument("--tool-web-retry-base-delay", type=float, default=1.0)
    parser.add_argument("--tool-infrastructure-run-retries", type=int, default=2)

    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL"))
    parser.add_argument("--judge-base-url", default=os.getenv("JUDGE_BASE_URL"))
    parser.add_argument("--judge-api-key", default=os.getenv("JUDGE_API_KEY"))
    parser.add_argument(
        "--judge-reuse-executor-config",
        action="store_true",
        default=(
            os.getenv("JUDGE_REUSE_EXECUTOR_CONFIG", "").strip().lower()
            in {"1", "true", "yes", "on"}
        ),
        help="让 Judge 复用 AI_* 的模型、端点、密钥和思考模式",
    )
    parser.add_argument("--judge-max-retries", type=int, default=3)
    parser.add_argument("--judge-max-tokens", type=int, default=4096)
    parser.add_argument(
        "--judge-thinking-mode",
        choices=("enabled", "disabled"),
        default=os.getenv("JUDGE_THINKING_MODE") or None,
        help=(
            "控制 Judge 思考模式；千问自动使用 enable_thinking，其他兼容网关使用 "
            "thinking.type。不确定时留空并采用服务端默认值"
        ),
    )
    parser.add_argument("--num-dimensions", type=int, default=5)
    parser.add_argument("--rubric-temperature", type=float, default=0.0)
    parser.add_argument("--eval-temperature", type=float, default=0.0)
    parser.add_argument("--eval-max-tokens", type=int, default=8192)
    parser.add_argument("--eval-concurrency", type=int, default=3)
    parser.add_argument(
        "--eval-steps-per-request",
        type=int,
        default=3,
        help="每次 Judge 请求最多评价的轨迹步骤数；较小可避免 DeepSeek JSON 截断",
    )
    parser.add_argument(
        "--aggregation-strategy",
        choices=("weighted_mean", "geometric_mean", "min_score"),
        default="weighted_mean",
    )
    parser.add_argument("--recency-decay", type=float, default=0.5)
    parser.add_argument(
        "--min-score",
        "--quality-threshold",
        dest="min_score",
        type=float,
        default=4.0,
        help="1-5 分制的达标阈值（--quality-threshold 是同义参数）",
    )
    parser.add_argument(
        "--qualification-score-source",
        choices=("final_answer", "trajectory", "both"),
        default="final_answer",
        help="达标判定默认只看最终答案；both 要求轨迹分和最终答案分都达标",
    )
    parser.add_argument(
        "--final-answer-dimension-min-score",
        type=float,
        default=4.0,
        help=(
            "最终答案达标时每个 Rubric 维度必须达到的最低分；"
            "用于防止缺失必需交付被其他高分维度掩盖，默认 4.0"
        ),
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=1.0,
        help="拓扑在多次重复中成为合格拓扑所需的最低通过率，默认全部重复均通过",
    )
    parser.add_argument("--dpo-min-margin", type=float, default=0.5)
    parser.add_argument("--dpo-max-pairs-per-chosen", type=int)
    parser.add_argument(
        "--dpo-score-source",
        choices=("final_answer", "trajectory"),
        default="final_answer",
        help="DPO 文本对默认按独立最终答案分数排序；可选 trajectory 复现实验旧行为",
    )
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """补充 argparse 不便表达的参数约束。"""

    if not args.model:
        parser.error("必须通过 --model 或 AI_MODEL 指定执行模型")
    if args.judge_reuse_executor_config:
        args.judge_model = args.model
        args.judge_base_url = args.base_url
        args.judge_api_key = args.api_key
        args.judge_thinking_mode = args.thinking_mode
    for name in (
        "repeats",
        "rounds",
        "max_concurrency",
        "eval_concurrency",
        "eval_steps_per_request",
        "execution_max_retries",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于 0")
    if args.retry_base_delay < 0:
        parser.error("--retry-base-delay 不能小于 0")
    tool_features = (
        args.tool_workspace_read,
        args.tool_python,
        args.tool_web_fetch,
        args.tool_web_search,
        bool(args.tool_allowed_domain),
    )
    if any(tool_features) and not args.enable_tools:
        parser.error("使用任何 --tool-* 能力前必须同时传入 --enable-tools")
    for name in (
        "tool_max_rounds",
        "tool_max_output_chars",
        "tool_max_file_bytes",
        "tool_web_max_retries",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    for name in ("tool_python_timeout", "tool_web_timeout"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if args.tool_web_retry_base_delay < 0:
        parser.error("--tool-web-retry-base-delay 不能小于 0")
    if args.tool_infrastructure_run_retries < 0:
        parser.error("--tool-infrastructure-run-retries 不能小于 0")
    if args.adaptive_repeats and args.repeats != 3:
        parser.error("--adaptive-repeats 当前要求 --repeats 3")
    if args.adaptive_repeats and args.no_evaluate:
        parser.error("--adaptive-repeats 必须启用阶段评分，不能与 --no-evaluate 同用")
    if args.rubric_only and args.no_evaluate:
        parser.error("--rubric-only 需要调用 Rubric 生成器，不能与 --no-evaluate 同用")
    if args.rubric_only and args.adaptive_repeats:
        parser.error("--rubric-only 不运行拓扑，不能与 --adaptive-repeats 同用")
    if args.rubric_only and (args.rescore or args.refinalize):
        parser.error("--rubric-only 不能与 --rescore/--refinalize 同用")
    if args.rubric_only and args.require_approved_rubrics:
        parser.error("--rubric-only 负责生成待审文件，不能同时要求已批准")
    if args.require_approved_rubrics and args.regenerate_rubric:
        parser.error("已批准 Rubric 不能与 --regenerate-rubric 同时使用")
    if args.require_approved_rubrics and args.no_evaluate:
        parser.error("--require-approved-rubrics 只对评分流程有意义")
    if not 0.0 <= args.adaptive_cost_tolerance <= 1.0:
        parser.error("--adaptive-cost-tolerance 必须在 0 到 1 之间")
    for name in (
        "adaptive_score_band",
        "adaptive_score_gap",
        "adaptive_failure_margin",
    ):
        if not 0.0 <= getattr(args, name) <= 5.0:
            parser.error(f"--{name.replace('_', '-')} 必须在 0 到 5 之间")
    if args.dpo_min_margin < 0:
        parser.error("--dpo-min-margin 不能小于 0")
    if not 0.0 <= args.min_score <= 5.0:
        parser.error("--quality-threshold/--min-score 必须在 0 到 5 之间")
    if not 0.0 <= args.final_answer_dimension_min_score <= 5.0:
        parser.error("--final-answer-dimension-min-score 必须在 0 到 5 之间")
    if not 0.0 <= args.min_pass_rate <= 1.0:
        parser.error("--min-pass-rate 必须在 0 到 1 之间")
    if (
        args.dpo_max_pairs_per_chosen is not None
        and args.dpo_max_pairs_per_chosen < 1
    ):
        parser.error("--dpo-max-pairs-per-chosen 必须大于 0")
    if len(args.topologies) != len(set(args.topologies)):
        parser.error("--topologies 不能包含重复拓扑")
    if not args.experiment_id.strip() or any(
        character in args.experiment_id for character in '<>:"/\\|?*'
    ):
        parser.error("--experiment-id 不能为空，也不能包含 Windows 路径保留字符")


async def async_main(args: argparse.Namespace) -> tuple[int, int]:
    """运行批量实验并返回已写入汇总表的轨迹数量。"""

    validate_runtime_config(
        snapshot=ACTIVE_POLICY,
        executor_model=args.model,
        executor_thinking_mode=args.thinking_mode,
        judge_model=args.judge_model or args.model,
        judge_thinking_mode=args.judge_thinking_mode,
        evaluate=not args.no_evaluate,
    )
    tasks = select_tasks(read_jsonl(args.tasks_file), args.task_id, args.limit)
    validate_task_requirement_records(tasks, num_dimensions=args.num_dimensions)
    context_preloads = {
        str(task["task_id"]): preload_task_context(task, project_root=SCRIPT_DIR)
        for task in tasks
    }
    experiment_dir = args.output_dir.resolve() / args.experiment_id
    reviewed_contract = None
    diagnostic_source = None
    diagnostic_replay = None
    source_path = getattr(args, "candidate_source", None)
    expected_source_hash = getattr(args, "candidate_source_sha256", None)
    if source_path is not None or expected_source_hash is not None:
        if (source_path is None or not expected_source_hash or
                getattr(args, "frozen_contract_report", None) is None or
                not args.tool_python or args.topologies not in (["T3"], ["T4"])):
            raise ValueError("候选源码须同时提供 SHA-256 和已审契约，并使用 T3 或 T4 的单次 Python 工具诊断")
        source_path = source_path.resolve()
        if source_path.suffix.lower() != ".py" or ToolRegistry._is_sensitive_path(source_path):
            raise ValueError("候选源码须为可读的 Python 文件")
        source_bytes = source_path.read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()
        if source_hash != expected_source_hash.lower():
            raise ValueError("候选源码 SHA-256 不匹配")
        compile(source_bytes, source_path.name, "exec")
        diagnostic_source = (source_bytes, {
            "filename": source_path.name, "path": str(source_path), "sha256": source_hash,
        })
    if getattr(args, "frozen_contract_report", None) is not None:
        if (len(tasks) != 1 or len(args.topologies) != 1 or args.repeats != 1 or
            not args.no_evaluate or not args.enable_tools or args.adaptive_repeats or
            args.rubric_only or args.rescore or args.refinalize or args.regenerate_rubric or args.overwrite or
            args.experiment_id == "default"):
            raise ValueError("导入契约只用于一个题目、一个拓扑、一次不评分的工具 smoke，须指定新实验 ID")
        from validate_contract_stage import load_reviewed_contract

        reviewed_contract = load_reviewed_contract(args.frozen_contract_report, tasks[0], args.topologies[0])
    replay_path = getattr(args, "diagnostic_replay_plan", None)
    if replay_path is not None:
        if args.topologies != ["T3"] or diagnostic_source is None or reviewed_contract is None:
            raise ValueError("验收脚本计划只用于 T3 已审契约和只读候选源码的单次不评分诊断")
        if ToolRegistry._is_sensitive_path(replay_path.resolve()) or replay_path.stat().st_size > 128_000:
            raise ValueError("验收脚本计划须为非敏感本地文件且不超过128000字节")
        from contract_facts import strict_json_loads
        replay_bytes = replay_path.read_bytes()
        diagnostic_replay = strict_json_loads(replay_bytes.decode("utf-8-sig"))
        AgentNetworkRunner.validate_diagnostic_replay(
            diagnostic_replay, diagnostic_source[1]["sha256"], reviewed_contract[1]["sha256"],
            [case["id"] for case in reviewed_contract[0]["acceptance_cases"]],
        )
        experiment_dir.mkdir(parents=True, exist_ok=False)
    failures_path = experiment_dir / "failures.jsonl"
    evaluation_dir = experiment_dir / "evaluations"
    current_run_failure_count = 0

    write_json_atomic(
        experiment_dir / "manifest.json",
        {
            "schema_version": "1",
            "experiment_id": args.experiment_id,
            "reviewed_contract": reviewed_contract[1] if reviewed_contract else None,
            **({"diagnostic_source": diagnostic_source[1]} if diagnostic_source else {}),
            **({"diagnostic_replay_plan": {
                "path": str(replay_path.resolve()), "sha256": hashlib.sha256(replay_bytes).hexdigest(),
            }} if replay_path is not None else {}),
            "updated_at": utc_now(),
            "policy_mode": ACTIVE_POLICY.policy_mode,
            "policy_snapshot": ACTIVE_POLICY.payload(),
            "policy_fingerprint": ACTIVE_POLICY.fingerprint,
            "tasks_file": str(args.tasks_file.resolve()),
            "task_ids": [task["task_id"] for task in tasks],
            "multi_agent_task_ids": [
                task["task_id"] for task in tasks if task.get("requires_multi_agent")
            ],
            "context_required_task_ids": [
                task["task_id"] for task in tasks if task.get("context_required")
            ],
            "context_preload_policy_version": CONTEXT_PRELOAD_POLICY_VERSION,
            "context_preloads": {
                task_id: bundle.evidence()
                for task_id, bundle in context_preloads.items()
                if bundle.files
            },
            "missing_context_task_ids": [
                task["task_id"]
                for task in tasks
                if task.get("context_status") == "missing"
            ],
            "topologies": list(args.topologies),
            "repeats": args.repeats,
            "adaptive_repeats": args.adaptive_repeats,
            "adaptive_policy_version": (
                ADAPTIVE_POLICY_VERSION if args.adaptive_repeats else None
            ),
            "adaptive_cost_tolerance": args.adaptive_cost_tolerance,
            "adaptive_score_band": args.adaptive_score_band,
            "adaptive_score_gap": args.adaptive_score_gap,
            "adaptive_failure_margin": args.adaptive_failure_margin,
            "rounds": args.rounds,
            "executor_model": args.model,
            "executor_thinking_mode": args.thinking_mode,
            "tools_enabled": args.enable_tools,
            "tool_workspace_read": args.tool_workspace_read,
            "tool_python": args.tool_python,
            "tool_web_fetch": args.tool_web_fetch,
            "tool_web_search": args.tool_web_search,
            "tool_allowed_domains": list(args.tool_allowed_domain),
            "tool_max_rounds": args.tool_max_rounds,
            "tool_max_output_chars": args.tool_max_output_chars,
            "tool_web_max_retries": args.tool_web_max_retries,
            "tool_web_retry_base_delay": args.tool_web_retry_base_delay,
            "tool_infrastructure_run_retries": (
                args.tool_infrastructure_run_retries
            ),
            "execution_attempt_retention": EXECUTION_ATTEMPT_RETENTION,
            "artifact_output_directory": ARTIFACT_OUTPUT_DIRECTORY,
            "execution_attempt_directory_policy": (
                "unique_per_actual_topology_execution"
            ),
            "tool_policy_version": TOOL_POLICY_VERSION if args.enable_tools else None,
            "tool_role_policy_version": (
                TOOL_ROLE_POLICY_VERSION if args.enable_tools else None
            ),
            "tool_role_policy": (
                TOPOLOGY_ROLE_TOOL_POLICY if args.enable_tools else None
            ),
            "functional_alias_tool_policy": (
                FUNCTIONAL_ALIAS_TOOL_POLICY if args.enable_tools else None
            ),
            "judge_model": args.judge_model or args.model,
            "judge_thinking_mode": args.judge_thinking_mode,
            "judge_reuse_executor_config": args.judge_reuse_executor_config,
            "num_dimensions": args.num_dimensions,
            "aggregation_strategy": args.aggregation_strategy,
            "eval_steps_per_request": args.eval_steps_per_request,
            "min_score": args.min_score,
            "qualification_score_source": args.qualification_score_source,
            "final_answer_dimension_min_score": (
                args.final_answer_dimension_min_score
            ),
            "min_pass_rate": args.min_pass_rate,
            "dpo_min_margin": args.dpo_min_margin,
            "dpo_max_pairs_per_chosen": args.dpo_max_pairs_per_chosen,
            "dpo_score_source": args.dpo_score_source,
            "finalizer_version": FINALIZER_VERSION,
            "finalizer_model": args.model,
            "rubric_policy_version": RUBRIC_POLICY_VERSION,
            "evaluation_policy_version": EVALUATION_POLICY_VERSION,
            "task_requirement_policy_version": TASK_REQUIREMENT_POLICY_VERSION,
            "functional_alias_policy_version": FUNCTIONAL_ALIAS_POLICY_VERSION,
            "handoff_policy_version": HANDOFF_POLICY_VERSION,
            "delivery_profile_policy_version": DELIVERY_PROFILE_POLICY_VERSION,
            "rubric_cache_policy": (
                "regenerate" if args.regenerate_rubric else "reuse_per_task"
            ),
            "rubric_only": args.rubric_only,
            "require_approved_rubrics": args.require_approved_rubrics,
            "team_info_source": str(load_team_info().path),
            "team_info_sha256": load_team_info().sha256,
        },
    )

    executor_client = OpenAICompatibleClient(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        timeout=args.timeout,
        max_retries=args.execution_max_retries,
        retry_base_delay=args.retry_base_delay,
        thinking_mode=args.thinking_mode,
    )
    pipeline: AdaRubricPipeline | None = None
    if not args.no_evaluate:
        pipeline = AdaRubricPipeline.from_config(build_adarubric_config(args))

    if args.rubric_only:
        try:
            assert pipeline is not None
            generated_count = await generate_rubrics_for_review(
                tasks=tasks,
                experiment_dir=experiment_dir,
                args=args,
                pipeline=pipeline,
            )
            print(
                f"Rubric 预审阶段完成：新生成 {generated_count} 份；"
                f"请审核 {experiment_dir / 'rubric_reviews'}。",
                flush=True,
            )
        finally:
            await executor_client.close()
            await close_adarubric_pipeline(pipeline)
        return 0, 0

    approved_rubrics: dict[str, DynamicRubric] = {}
    if args.require_approved_rubrics:
        for task in tasks:
            task_id = str(task["task_id"])
            registry = build_task_tool_registry(task, args)
            tool_fingerprint = registry.fingerprint if registry is not None else None
            approved_rubrics[task_id] = load_approved_rubric_review(
                rubric_review_path(experiment_dir, task_id),
                task=task,
                num_dimensions=args.num_dimensions,
                judge_model=args.judge_model or args.model,
                judge_thinking_mode=args.judge_thinking_mode,
                tool_policy_fingerprint=tool_fingerprint,
            )
        print(
            f"已在执行前验证 {len(approved_rubrics)} 份人工批准的 Rubric 映射。",
            flush=True,
        )

    try:
        for task_number, task in enumerate(tasks, start=1):
            task_id = str(task["task_id"])
            print(f"[{task_number}/{len(tasks)}] {task_id}：开始收集轨迹", flush=True)
            preflight_error = task_preflight_error(task)
            if preflight_error is not None:
                current_run_failure_count += 1
                append_failure(
                    failures_path,
                    {
                        "occurred_at": utc_now(),
                        "stage": "task_preflight",
                        "task_id": task_id,
                        "error_type": "MissingTaskContext",
                        "error": preflight_error,
                    },
                )
                print(f"  {task_id}：{preflight_error}", flush=True)
                continue
            if args.adaptive_repeats:
                try:
                    assert pipeline is not None
                    await run_adaptive_task(
                        experiment_dir=experiment_dir,
                        task=task,
                        args=args,
                        executor_client=executor_client,
                        pipeline=pipeline,
                        failures_path=failures_path,
                        approved_rubric=approved_rubrics.get(task_id),
                    )
                except Exception as exc:
                    current_run_failure_count += 1
                    append_failure(
                        failures_path,
                        {
                            "occurred_at": utc_now(),
                            "stage": "adaptive_task",
                            "task_id": task_id,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                    print(f"  {task_id}：自适应实验失败：{exc}", flush=True)
                    if args.fail_fast:
                        raise
                continue

            task_tool_registry = build_task_tool_registry(task, args)
            task_tool_policy_fingerprint = (
                task_tool_registry.fingerprint
                if task_tool_registry is not None
                else None
            )
            trajectories: list[Trajectory] = []
            task_complete = True
            task_results_changed = False

            for repeat_index in range(args.repeats):
                for topology_id in args.topologies:
                    path = raw_result_path(
                        experiment_dir,
                        task_id,
                        topology_id,
                        repeat_index,
                    )
                    try:
                        if path.exists() and not args.overwrite:
                            envelope = load_json(path)
                            report = envelope["report"]
                            if cached_run_matches(
                                task,
                                envelope,
                                model=args.model,
                                rounds=args.rounds,
                                thinking_mode=args.thinking_mode,
                                tool_policy_fingerprint=task_tool_policy_fingerprint,
                                allow_stale_delivery_policy=args.refinalize,
                            ):
                                if args.refinalize or not report_has_current_finalizer(
                                    report
                                ):
                                    task_results_changed = True
                                    report = await finalize_report(
                                        task=task,
                                        report=report,
                                        model_client=executor_client,
                                        artifact_workspace=_accepted_artifact_workspace(
                                            experiment_dir
                                            / "artifacts"
                                            / task_id
                                            / topology_id
                                            / f"r{repeat_index}",
                                            report,
                                        ),
                                    )
                                    envelope = {
                                        **envelope,
                                        "delivery_profile_policy_version": (
                                            DELIVERY_PROFILE_POLICY_VERSION
                                        ),
                                        "policy_snapshot": ACTIVE_POLICY.payload(),
                                        "policy_fingerprint": ACTIVE_POLICY.fingerprint,
                                        "completed_at": utc_now(),
                                        "report": report,
                                    }
                                    write_json_atomic(path, envelope)
                                    print(
                                        f"  {topology_id}/r{repeat_index}："
                                        "已复用轨迹并生成统一最终答案",
                                        flush=True,
                                    )
                                else:
                                    print(
                                        f"  {topology_id}/r{repeat_index}：使用已有结果",
                                        flush=True,
                                    )
                            else:
                                task_results_changed = True
                                archived = archive_stale_file(
                                    path,
                                    archive_root=experiment_dir / "stale_raw",
                                    reason=(
                                        "原始轨迹与当前任务/执行模型/思考模式/轮数/"
                                        "teaminfo 配置不一致"
                                    ),
                                )
                                print(
                                    f"  {topology_id}/r{repeat_index}：旧结果未使用当前 "
                                    "任务/模型/思考模式/轮数/teaminfo 配置，"
                                    f"已归档至 {archived}，自动重跑",
                                    flush=True,
                                )
                                started_at = utc_now()
                                report = await run_one(
                                    task=task,
                                    topology_id=topology_id,
                                    repeat_index=repeat_index,
                                    rounds=args.rounds,
                                    max_concurrency=args.max_concurrency,
                                    model_client=executor_client,
                                    tool_registry=task_tool_registry,
                                    trajectory_workspace=(
                                        experiment_dir
                                        / "artifacts"
                                        / task_id
                                        / topology_id
                                        / f"r{repeat_index}"
                                    ),
                                )
                                write_json_atomic(
                                    path,
                                    {
                                        "schema_version": "1",
                                        "task": task,
                                        "topology_id": topology_id,
                                        "repeat_index": repeat_index,
                                        "model": args.model,
                                        "rounds": args.rounds,
                                        "thinking_mode": args.thinking_mode,
                                        "context_preload_policy_version": CONTEXT_PRELOAD_POLICY_VERSION,
                                        "context_bundle_fingerprint": report.get(
                                            "context_bundle_fingerprint"
                                        ),
                                        "tool_policy_fingerprint": (
                                            task_tool_policy_fingerprint
                                        ),
                                        "functional_alias_policy_version": (
                                            FUNCTIONAL_ALIAS_POLICY_VERSION
                                        ),
                                        "handoff_policy_version": (
                                            HANDOFF_POLICY_VERSION
                                        ),
                                        "delivery_profile_policy_version": (
                                            DELIVERY_PROFILE_POLICY_VERSION
                                        ),
                                        "policy_snapshot": ACTIVE_POLICY.payload(),
                                        "policy_fingerprint": ACTIVE_POLICY.fingerprint,
                                        "started_at": started_at,
                                        "completed_at": utc_now(),
                                        "report": report,
                                    },
                                )
                        else:
                            task_results_changed = True
                            started_at = utc_now()
                            report = await run_one(
                                task=task,
                                topology_id=topology_id,
                                repeat_index=repeat_index,
                                rounds=args.rounds,
                                max_concurrency=args.max_concurrency,
                                model_client=executor_client,
                                tool_registry=task_tool_registry,
                                reviewed_contract=reviewed_contract,
                                **({"diagnostic_source": diagnostic_source} if diagnostic_source else {}),
                                **({"diagnostic_replay": diagnostic_replay} if diagnostic_replay else {}),
                                trajectory_workspace=(
                                    experiment_dir
                                    / "artifacts"
                                    / task_id
                                    / topology_id
                                    / f"r{repeat_index}"
                                ),
                            )
                            write_json_atomic(
                                path,
                                {
                                    "schema_version": "1",
                                    "task": task,
                                    "topology_id": topology_id,
                                    "repeat_index": repeat_index,
                                    "model": args.model,
                                    "rounds": args.rounds,
                                    "thinking_mode": args.thinking_mode,
                                    "context_preload_policy_version": CONTEXT_PRELOAD_POLICY_VERSION,
                                    "context_bundle_fingerprint": report.get(
                                        "context_bundle_fingerprint"
                                    ),
                                    "tool_policy_fingerprint": (
                                        task_tool_policy_fingerprint
                                    ),
                                    "functional_alias_policy_version": (
                                        FUNCTIONAL_ALIAS_POLICY_VERSION
                                    ),
                                    "handoff_policy_version": (
                                        HANDOFF_POLICY_VERSION
                                    ),
                                    "delivery_profile_policy_version": (
                                        DELIVERY_PROFILE_POLICY_VERSION
                                    ),
                                    "policy_snapshot": ACTIVE_POLICY.payload(),
                                    "policy_fingerprint": ACTIVE_POLICY.fingerprint,
                                    "started_at": started_at,
                                    "completed_at": utc_now(),
                                    "report": report,
                                },
                            )
                            print(
                                f"  {topology_id}/r{repeat_index}：已保存，"
                                f"tokens={report.get('total_tokens', 0)}",
                                flush=True,
                            )
                        # A smoke run is an executable delivery gate, not just
                        # a raw-capture mode.  Persist the raw report first for
                        # diagnosis, then make a failed deterministic delivery
                        # validation a real execution failure so callers cannot
                        # mistake partial/blocked output for success.
                        if args.no_evaluate:
                            delivery_error = smoke_delivery_error(report)
                            if delivery_error is not None:
                                raise RuntimeError(delivery_error)
                        trajectories.append(
                            report_to_trajectory(
                                task,
                                report,
                                repeat_index=repeat_index,
                            )
                        )
                    except Exception as exc:
                        task_complete = False
                        current_run_failure_count += 1
                        append_failure(
                            failures_path,
                            {
                                "occurred_at": utc_now(),
                                "stage": "execution",
                                "task_id": task_id,
                                "topology_id": topology_id,
                                "repeat_index": repeat_index,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                        print(f"  {topology_id}/r{repeat_index}：失败：{exc}", flush=True)
                        if args.fail_fast or reviewed_contract is not None:
                            raise

            evaluation_path = evaluation_dir / f"{task_id}.json"
            rubric_path = experiment_dir / "rubrics" / f"{task_id}.json"
            if (
                evaluation_path.exists()
                and not rubric_path.exists()
                and not args.regenerate_rubric
            ):
                # 兼容升级前的实验目录：旧 evaluation 本身已经保存了所用 rubric。
                # 仅在任务描述和生成维度参数完全匹配时迁移，避免把旧任务量规误缓存。
                try:
                    previous_run = load_json(evaluation_path)
                    previous_task = TaskDescription.model_validate(previous_run["task"])
                    previous_dimensions = (
                        previous_run.get("provenance", {})
                        .get("parameters", {})
                        .get("num_dimensions")
                    )
                    if (
                        previous_task == task_to_description(task)
                        and previous_dimensions == args.num_dimensions
                    ):
                        previous_rubric = DynamicRubric.model_validate(
                            previous_run["rubric"]
                        )
                        save_cached_rubric(
                            rubric_path,
                            task=task,
                            rubric=previous_rubric,
                            num_dimensions=args.num_dimensions,
                            judge_model=args.judge_model or args.model,
                            judge_thinking_mode=args.judge_thinking_mode,
                            tool_policy_fingerprint=task_tool_policy_fingerprint,
                        )
                        print(
                            f"  {task_id}：已从旧评分迁移固定 rubric 缓存",
                            flush=True,
                        )
                except (KeyError, TypeError, ValueError):
                    # 旧文件可能没有 provenance；保守地等待下次评分重新生成。
                    pass
            if task_results_changed and evaluation_path.exists():
                archived = archive_stale_file(
                    evaluation_path,
                    archive_root=experiment_dir / "stale_evaluations",
                    reason="任务轨迹已更新或缓存已失效，旧评分不再对应当前轨迹",
                )
                print(f"  {task_id}：旧评分已归档至 {archived}", flush=True)
            elif evaluation_path.exists() and (
                args.rescore or args.regenerate_rubric
            ):
                archived = archive_stale_file(
                    evaluation_path,
                    archive_root=experiment_dir / "stale_evaluations",
                    reason=(
                        "用户请求重新评分；保留旧评分以便比较评分逻辑或参数变化"
                    ),
                )
                print(f"  {task_id}：重评分前的旧结果已归档至 {archived}", flush=True)
            elif evaluation_path.exists() and not evaluation_cache_matches(
                evaluation_path,
                judge_model=args.judge_model or args.model,
                judge_base_url=args.judge_base_url or args.base_url,
                judge_thinking_mode=args.judge_thinking_mode,
                num_dimensions=args.num_dimensions,
                qualification_score_source=args.qualification_score_source,
                quality_threshold=args.min_score,
                final_answer_dimension_min_score=(
                    args.final_answer_dimension_min_score
                ),
                tool_policy_fingerprint=task_tool_policy_fingerprint,
                expected_rubric_fingerprint=(
                    rubric_fingerprint(approved_rubrics[task_id])
                    if task_id in approved_rubrics
                    else None
                ),
            ):
                archived = archive_stale_file(
                    evaluation_path,
                    archive_root=experiment_dir / "stale_evaluations",
                    reason=(
                        "Judge、Rubric 维度要求或评分策略版本已变化，旧评分不可复用"
                    ),
                )
                print(
                    f"  {task_id}：旧评分策略不兼容，已归档至 {archived}",
                    flush=True,
                )

            if args.no_evaluate:
                continue
            if not task_complete or len(trajectories) != len(args.topologies) * args.repeats:
                print(f"  {task_id}：轨迹不完整，本次暂不评分", flush=True)
                continue

            if evaluation_path.exists() and not (
                args.overwrite
                or args.rescore
                or args.regenerate_rubric
                or task_results_changed
            ):
                print(f"  {task_id}：使用已有 AdaRubric 评分", flush=True)
                continue
            try:
                assert pipeline is not None
                rubric: DynamicRubric | None = approved_rubrics.get(task_id)
                if rubric is not None:
                    print(
                        f"  {task_id}：使用人工批准的 AdaRubric 映射",
                        flush=True,
                    )
                if rubric is None and rubric_path.exists():
                    if args.regenerate_rubric:
                        archived = archive_stale_file(
                            rubric_path,
                            archive_root=experiment_dir / "stale_rubrics",
                            reason="用户通过 --regenerate-rubric 请求重新生成量规",
                        )
                        print(f"  {task_id}：旧 rubric 已归档至 {archived}", flush=True)
                    else:
                        try:
                            rubric = load_cached_rubric(
                                rubric_path,
                                task=task,
                                num_dimensions=args.num_dimensions,
                                judge_model=args.judge_model or args.model,
                                judge_thinking_mode=args.judge_thinking_mode,
                                tool_policy_fingerprint=task_tool_policy_fingerprint,
                            )
                            print(f"  {task_id}：复用固定 AdaRubric", flush=True)
                        except (KeyError, TypeError, ValueError) as exc:
                            archived = archive_stale_file(
                                rubric_path,
                                archive_root=experiment_dir / "stale_rubrics",
                                reason=f"rubric 缓存失效：{exc}",
                            )
                            print(
                                f"  {task_id}：rubric 缓存失效，已归档至 {archived}",
                                flush=True,
                            )

                if rubric is None:
                    rubric = await pipeline.generate_rubric(
                        task_to_description(task),
                        num_dimensions=args.num_dimensions,
                    )
                    save_cached_rubric(
                        rubric_path,
                        task=task,
                        rubric=rubric,
                        num_dimensions=args.num_dimensions,
                        judge_model=args.judge_model or args.model,
                        judge_thinking_mode=args.judge_thinking_mode,
                        tool_policy_fingerprint=task_tool_policy_fingerprint,
                    )
                    print(
                        f"  {task_id}：新 AdaRubric 已生成并独立缓存",
                        flush=True,
                    )

                await evaluate_task(
                    pipeline=pipeline,
                    task=task,
                    trajectories=trajectories,
                    experiment_id=args.experiment_id,
                    topologies=args.topologies,
                    repeats=args.repeats,
                    num_dimensions=args.num_dimensions,
                    rubric=rubric,
                    output_path=evaluation_path,
                    qualification_score_source=args.qualification_score_source,
                    quality_threshold=args.min_score,
                    final_answer_dimension_min_score=(
                        args.final_answer_dimension_min_score
                    ),
                    tool_policy_fingerprint=task_tool_policy_fingerprint,
                )
                print(f"  {task_id}：AdaRubric 评分已保存", flush=True)
            except Exception as exc:
                append_failure(
                    failures_path,
                    {
                        "occurred_at": utc_now(),
                        "stage": "evaluation",
                        "task_id": task_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
                print(f"  {task_id}：评分失败：{exc}", flush=True)
                if args.fail_fast:
                    raise
    finally:
        await executor_client.close()
        await close_adarubric_pipeline(pipeline)

    if args.no_evaluate and current_run_failure_count:
        raise RuntimeError(
            f"smoke运行存在 {current_run_failure_count} 个失败；"
            f"详见 {failures_path}"
        )
    if args.no_evaluate:
        return 0, 0
    summary_count = write_summary(
        experiment_dir,
        qualification_score_source=args.qualification_score_source,
        quality_threshold=args.min_score,
        final_answer_dimension_min_score=args.final_answer_dimension_min_score,
    )
    write_topology_selection(
        experiment_dir,
        min_pass_rate=args.min_pass_rate,
        adaptive_mode=args.adaptive_repeats,
        required_repeats=(args.repeats if args.adaptive_repeats else 1),
        adaptive_cost_tolerance=args.adaptive_cost_tolerance,
        adaptive_failure_margin=args.adaptive_failure_margin,
    )
    dpo_count = write_dpo_outputs(
        experiment_dir,
        min_margin=args.dpo_min_margin,
        max_pairs_per_chosen=args.dpo_max_pairs_per_chosen,
        score_source=args.dpo_score_source,
        qualification_score_source=args.qualification_score_source,
        quality_threshold=args.min_score,
        final_answer_dimension_min_score=args.final_answer_dimension_min_score,
    )
    return summary_count, dpo_count


def main() -> None:
    """加载项目 .env、解析参数并启动异步批量运行。"""

    load_environment()
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    try:
        summary_count, dpo_count = asyncio.run(async_main(args))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"批量实验失败：{exc}\n")
    if args.rubric_only:
        print(
            "Rubric 与映射审核文件已生成；本次未运行 Agent、未生成答案、未评分答案。"
        )
    elif args.no_evaluate:
        print("运行完成；已按要求跳过 AdaRubric 评分。")
    else:
        print(
            f"运行完成；summary.csv 共 {summary_count} 条评分记录，"
            f"DPO 偏好对共 {dpo_count} 对；每题最省 token 的达标拓扑见 "
            "selected_topologies.csv。"
        )


if __name__ == "__main__":
    main()
