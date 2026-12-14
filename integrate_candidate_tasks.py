"""Integrate the human-approved complex topology candidates into tasks.jsonl.

The operation is idempotent, validates aliases and audited requirements before
writing, and keeps the original Cxxx id in metadata while assigning the formal
Q141-Q148 ids required by the dataset schema.
"""

from __future__ import annotations

import copy
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from agent_system import create_agent_network
from functional_aliases import resolve_functional_aliases
from run_experiment import validate_task_requirement_records


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
CANDIDATE_PATH = DATA_DIR / "candidate_complex_topology_tasks_review.json"
TASKS_PATH = DATA_DIR / "tasks.jsonl"
REVIEW_PATH = DATA_DIR / "task_required_elements_review.json"
ID_MAPPING = {f"C{index:03d}": f"Q{140 + index:03d}" for index in range(1, 9)}


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 顶层必须是JSON对象")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def normalized_task(candidate: dict[str, Any]) -> dict[str, Any]:
    candidate_id = str(candidate["task_id"])
    if candidate_id not in ID_MAPPING:
        raise ValueError(f"未知候选任务ID：{candidate_id}")
    task = copy.deepcopy(candidate)
    task.setdefault("metadata", {}).pop("official_task_id", None)
    official_id = ID_MAPPING[candidate_id]
    task["task_id"] = official_id
    task["source"] = {
        **dict(task.get("source") or {}),
        "kind": "imitated",
        "file": CANDIDATE_PATH.name,
        "section": "人工审核新增的复杂拓扑任务",
    }
    task["evaluation_spec"] = f"evaluation_specs/{official_id}.json"
    task["review_status"] = "reviewed"
    task["metadata"] = {
        **dict(task.get("metadata") or {}),
        "candidate_task_id": candidate_id,
        "task_requirement_audit_version": "1.3",
        "task_requirement_audit_basis": (
            "human_organized_required_elements_with_dynamic_rubric_dimensions"
        ),
        "required_elements_source": "data/task_required_elements_review.json",
    }
    return task


def validate_alias_preferences(tasks: list[dict[str, Any]]) -> None:
    for task in tasks:
        preferred = task.get("metadata", {}).get("expected_topology_candidates", [])
        if not preferred:
            raise ValueError(f"{task['task_id']} 缺少预期候选拓扑")
        for topology_id in preferred:
            resolution = resolve_functional_aliases(
                str(task["prompt"]),
                create_agent_network(
                    str(topology_id),
                    run_id=f"integration-{task['task_id']}-{topology_id}",
                ),
                required=True,
            )
            if not resolution.passed:
                raise ValueError(
                    f"{task['task_id']} 的预期拓扑 {topology_id} 无法映射全部功能别名"
                )


def main() -> None:
    candidate_document = load_json(CANDIDATE_PATH)
    candidates = list(candidate_document.get("tasks") or [])
    if len(candidates) != len(ID_MAPPING):
        raise ValueError(f"候选题应为8道，实际为{len(candidates)}道")
    if {str(item.get("task_id")) for item in candidates} != set(ID_MAPPING):
        raise ValueError("候选题ID必须完整覆盖C001-C008")

    normalized = [normalized_task(item) for item in candidates]
    validate_task_requirement_records(normalized, num_dimensions=5)
    validate_alias_preferences(normalized)

    existing_tasks = load_jsonl(TASKS_PATH)
    existing_by_id = {str(item["task_id"]): item for item in existing_tasks}
    conflicts = [
        task["task_id"]
        for task in normalized
        if task["task_id"] in existing_by_id
        and existing_by_id[task["task_id"]] != task
    ]
    if conflicts:
        raise ValueError("正式任务ID已有不同内容：" + ", ".join(conflicts))
    merged_tasks = existing_tasks + [
        task for task in normalized if task["task_id"] not in existing_by_id
    ]
    if len({str(item["task_id"]) for item in merged_tasks}) != len(merged_tasks):
        raise ValueError("合并后存在重复task_id")

    review = load_json(REVIEW_PATH)
    reviewed_by_id = {str(item["task_id"]): item for item in review["tasks"]}
    for task in normalized:
        row = {
            "task_id": task["task_id"],
            "candidate_task_id": task["metadata"]["candidate_task_id"],
            "task": task["prompt"],
            "proposed_required_answer_elements": task["required_answer_elements"],
            "review_status": "integrated",
        }
        existing = reviewed_by_id.get(task["task_id"])
        if existing is not None and existing != row:
            raise ValueError(f"必答项审核文件中{task['task_id']}已有不同内容")
        reviewed_by_id[task["task_id"]] = row
    review["source_task_count"] = len(merged_tasks)
    review["status"] = "integrated_into_tasks_jsonl"
    review["tasks"] = [reviewed_by_id[str(task["task_id"])] for task in merged_tasks]

    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    backup_root = DATA_DIR / "integration_backups" / now.strftime("%Y%m%dT%H%M%S%z")
    backup_root.mkdir(parents=True, exist_ok=False)
    for source in (TASKS_PATH, REVIEW_PATH, CANDIDATE_PATH):
        shutil.copy2(source, backup_root / source.name)

    candidate_document["status"] = "human_reviewed"
    candidate_document["integration_status"] = "integrated_into_tasks_jsonl"
    candidate_document["integrated_at"] = now.isoformat()
    candidate_document["official_id_mapping"] = ID_MAPPING
    for candidate in candidates:
        candidate["review_status"] = "reviewed"
        candidate.setdefault("metadata", {})["official_task_id"] = ID_MAPPING[
            str(candidate["task_id"])
        ]

    write_jsonl_atomic(TASKS_PATH, merged_tasks)
    write_json_atomic(REVIEW_PATH, review)
    write_json_atomic(CANDIDATE_PATH, candidate_document)
    print(
        json.dumps(
            {
                "integrated": ID_MAPPING,
                "task_count": len(merged_tasks),
                "backup": str(backup_root),
                "model_api_calls": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
