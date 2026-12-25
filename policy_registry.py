"""Single source of truth for the active experiment policy bundle.

Each process resolves this bundle once at experiment startup.  The resulting
snapshot is immutable and is persisted with the experiment, so a code update
cannot silently change policy halfway through a multi-repeat run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from context_preload import CONTEXT_PRELOAD_POLICY_VERSION
from requirement_policy import REQUIREMENT_PRIORITY_VERSION
from implementation_contract import (
    IMPLEMENTATION_CONTRACT_LOGICAL_ID,
    IMPLEMENTATION_CONTRACT_POLICY_VERSION,
)


TOOL_POLICY_VERSION = "3.23"
TOOL_ROLE_POLICY_VERSION = "1.6"
FUNCTIONAL_ALIAS_POLICY_VERSION = "1.1"
HANDOFF_POLICY_VERSION = "4.84"
DELIVERY_PROFILE_POLICY_VERSION = "4.3"
FINALIZER_VERSION = "3.2"
RUBRIC_POLICY_VERSION = "2.4"
EVALUATION_POLICY_VERSION = "3.5"
TASK_REQUIREMENT_POLICY_VERSION = "1.3"
ADAPTIVE_POLICY_VERSION = "1.3"
ARTIFACT_OUTPUT_DIRECTORY = "deliverables"
EXECUTION_ATTEMPT_RETENTION = 6
FINALIZER_PROSE_MAX_CHARS = 8_000
FINAL_ANSWER_INLINE_SOURCE_MAX_CHARS = 60_000
FINAL_REMEDIATION_MAX_CYCLES = 2


class PolicyPreflightError(ValueError):
    """The resolved delivery plan is internally inconsistent."""


@dataclass(frozen=True)
class PolicySnapshot:
    requirement_priority_version: str = REQUIREMENT_PRIORITY_VERSION
    policy_mode: str = "latest"
    tool_policy_version: str = TOOL_POLICY_VERSION
    tool_role_policy_version: str = TOOL_ROLE_POLICY_VERSION
    functional_alias_policy_version: str = FUNCTIONAL_ALIAS_POLICY_VERSION
    handoff_policy_version: str = HANDOFF_POLICY_VERSION
    delivery_profile_policy_version: str = DELIVERY_PROFILE_POLICY_VERSION
    implementation_contract_policy_version: str = (
        IMPLEMENTATION_CONTRACT_POLICY_VERSION
    )
    finalizer_version: str = FINALIZER_VERSION
    rubric_policy_version: str = RUBRIC_POLICY_VERSION
    evaluation_policy_version: str = EVALUATION_POLICY_VERSION
    task_requirement_policy_version: str = TASK_REQUIREMENT_POLICY_VERSION
    context_preload_policy_version: str = CONTEXT_PRELOAD_POLICY_VERSION
    adaptive_policy_version: str = ADAPTIVE_POLICY_VERSION
    artifact_output_directory: str = ARTIFACT_OUTPUT_DIRECTORY
    execution_attempt_retention: int = EXECUTION_ATTEMPT_RETENTION
    finalizer_prose_max_chars: int = FINALIZER_PROSE_MAX_CHARS
    final_answer_inline_source_max_chars: int = (
        FINAL_ANSWER_INLINE_SOURCE_MAX_CHARS
    )
    final_remediation_max_cycles: int = FINAL_REMEDIATION_MAX_CYCLES
    require_diagnostic_fixture: bool = True
    require_preflight_contract_validation: bool = True
    stability_repeats: int = 5
    stability_required_passes: int = 4
    diagnostic_min_tool_output_chars: int = 20000
    executor_model: str = "deepseek-flash"
    executor_thinking_mode: str = "disabled"
    judge_model: str = "deepseek-flash"
    judge_thinking_mode: str = "disabled"

    def payload(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.payload(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def load_current_policy() -> PolicySnapshot:
    """Resolve and freeze the current policy for one experiment process."""

    return PolicySnapshot()


def validate_runtime_config(
    *,
    snapshot: PolicySnapshot,
    executor_model: str | None,
    executor_thinking_mode: str | None,
    judge_model: str | None,
    judge_thinking_mode: str | None,
    evaluate: bool,
) -> None:
    """Reject a command that would silently diverge from the active policy."""

    issues = []
    if executor_model != snapshot.executor_model:
        issues.append(
            f"执行模型必须为 {snapshot.executor_model}，实际为 {executor_model}"
        )
    if executor_thinking_mode != snapshot.executor_thinking_mode:
        issues.append(
            "执行思考模式必须为 "
            f"{snapshot.executor_thinking_mode}，实际为 {executor_thinking_mode}"
        )
    if evaluate and judge_model != snapshot.judge_model:
        issues.append(f"Judge 模型必须为 {snapshot.judge_model}，实际为 {judge_model}")
    if evaluate and judge_thinking_mode != snapshot.judge_thinking_mode:
        issues.append(
            "Judge 思考模式必须为 "
            f"{snapshot.judge_thinking_mode}，实际为 {judge_thinking_mode}"
        )
    if issues:
        raise PolicyPreflightError("运行配置不符合当前策略：" + "；".join(issues))


def validate_execution_plan(
    *,
    task_id: str,
    delivery_profiles: Sequence[str],
    logical_deliverables: Sequence[Mapping[str, Any]],
    snapshot: PolicySnapshot,
    tool_max_output_chars: int | None = None,
) -> dict[str, Any]:
    """Validate cross-policy contracts before the first paid model request."""

    issues: list[str] = []
    rows = [dict(item) for item in logical_deliverables]
    ids = [str(item.get("logical_id") or "") for item in rows]
    nonempty_ids = [value for value in ids if value]
    if len(nonempty_ids) != len(set(nonempty_ids)):
        issues.append("逻辑交付物 logical_id 重复")
    if any(not value for value in ids):
        issues.append("逻辑交付物缺少 logical_id")
    if any(not str(item.get("owner") or "") for item in rows):
        issues.append("逻辑交付物缺少唯一 owner")

    declared = set(nonempty_ids)
    for item in rows:
        logical_id = str(item.get("logical_id") or "")
        for dependency_field in ("depends_on", "semantic_dependencies"):
            for dependency in item.get(dependency_field, []):
                if str(dependency) not in declared:
                    issues.append(
                        f"{logical_id} {dependency_field} 未声明交付物 {dependency}"
                    )

    profiles = set(str(value) for value in delivery_profiles)
    primary = next(
        (item for item in rows if item.get("logical_id") == "primary_source"), None
    )
    primary_contract = primary.get("public_contract") if primary else None
    implementation_contract = next(
        (
            item
            for item in rows
            if item.get("logical_id") == IMPLEMENTATION_CONTRACT_LOGICAL_ID
        ),
        None,
    )
    if implementation_contract is not None:
        if implementation_contract.get("scheduler_managed") is not True:
            issues.append("implementation_contract 必须由scheduler校验并冻结")
        if primary is None or IMPLEMENTATION_CONTRACT_LOGICAL_ID not in set(
            str(value) for value in primary.get("semantic_dependencies", [])
        ):
            issues.append("primary_source 未声明对 implementation_contract 的语义依赖")
    diagnostic_entrypoint = bool(
        isinstance(primary_contract, Mapping)
        and primary_contract.get("entrypoint") == "diagnose"
    )
    if (
        snapshot.require_diagnostic_fixture
        and diagnostic_entrypoint
        and "verification_fixture" not in declared
    ):
        issues.append(
            "确定性 diagnose 收口需要 verification_fixture，但交付策略未声明该 logical_id"
        )
    if (
        diagnostic_entrypoint
        and tool_max_output_chars is not None
        and tool_max_output_chars < snapshot.diagnostic_min_tool_output_chars
    ):
        issues.append(
            "诊断型源码的工具输出上限过低："
            f"{tool_max_output_chars}<{snapshot.diagnostic_min_tool_output_chars}；"
            "无法可靠完成定向读取和局部修复"
        )
    if "structured_json" in profiles and "machine_readable_report" not in declared:
        issues.append("structured_json 交付缺少 machine_readable_report 声明")

    if issues:
        raise PolicyPreflightError(f"{task_id} 执行计划预检失败：" + "；".join(issues))
    closure_steps = []
    if implementation_contract is not None:
        closure_steps.append("freeze_implementation_contract")
    if diagnostic_entrypoint:
        closure_steps.append("verify_registered_entrypoint")
    if "structured_json" in profiles:
        closure_steps.append("register_machine_readable_report")
    if "executed_json_example" in profiles:
        closure_steps.append("run_source_and_preserve_json_example")
    return {
        "passed": True,
        "issues": [],
        "logical_deliverable_ids": nonempty_ids,
        "closure_steps": closure_steps,
        "policy_fingerprint": snapshot.fingerprint,
    }
