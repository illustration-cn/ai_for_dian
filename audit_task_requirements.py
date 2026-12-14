"""Audit tasks using the human-organized required-answer elements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "1.3"
AUDIT_VERSION = "1.3"
REQUIRED_ELEMENTS_REVIEW_FILE = "task_required_elements_review.json"

MULTI_AGENT_TASKS = {
    "Q071", "Q072", "Q073", "Q074", "Q077",
    "Q078", "Q079", "Q136", "Q137", "Q138",
}

MISSING_CONTEXT_TASKS = {
    "Q006", "Q048", "Q049", "Q050", "Q054", "Q076",
    "Q093", "Q133", "Q139",
}

SYNTHETIC_CONTEXT_ASSETS = {
    "Q006": ["data/Q006_previous_plan.md"],
    "Q048": ["data/Q048_simple_chat.py"],
    "Q049": ["data/Q049_boundary_check.py"],
    "Q050": ["data/Q050_video_reader.py"],
    "Q054": ["data/Q054_network_latency.csv"],
    "Q076": ["data/Q076_previous_plan.md"],
    "Q093": ["data/Q093"],
    "Q133": ["data/Q133_algorithm_context.md"],
    "Q139": ["data/Q139"],
}

SYNTHETIC_CONTEXT_PROVENANCE = {
    "Q006": "synthetic_by_user_request_2026-11-22",
    "Q093": "synthetic_by_user_request_2026-11-22",
    "Q133": "synthetic_by_user_request_2026-11-22",
    "Q139": "synthetic_by_user_request_2026-11-22",
    "Q048": "synthetic_by_user_request_2026-11-23",
    "Q049": "synthetic_by_user_request_2026-11-23",
    "Q050": "synthetic_by_user_request_2026-11-23",
    "Q054": "synthetic_by_user_request_2026-11-23",
    "Q076": "synthetic_by_user_request_2026-11-23",
}


def load_reviewed_required_elements(
    review_path: Path,
    tasks: list[dict[str, Any]],
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Load the reviewed file as the sole required-elements authority."""

    payload = json.loads(review_path.read_text(encoding="utf-8"))
    rows = payload.get("tasks")
    if not isinstance(rows, list):
        raise ValueError(f"{review_path}: tasks must be a list")

    task_by_id = {str(task["task_id"]): task for task in tasks}
    elements_by_id: dict[str, list[str]] = {}
    errors: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            errors.append("review row is not an object")
            continue
        task_id = str(row.get("task_id", ""))
        if not task_id or task_id in elements_by_id:
            errors.append(f"duplicate or missing task_id: {task_id!r}")
            continue
        source_task = task_by_id.get(task_id)
        if source_task is None:
            errors.append(f"unknown task_id: {task_id}")
            continue
        if str(row.get("task", "")) != str(source_task.get("prompt", "")):
            errors.append(f"{task_id}: reviewed task text differs from tasks.jsonl prompt")
        raw_elements = row.get("proposed_required_answer_elements")
        if not isinstance(raw_elements, list):
            errors.append(f"{task_id}: proposed_required_answer_elements must be a list")
            continue
        elements = [str(item).strip() for item in raw_elements if str(item).strip()]
        if not elements:
            errors.append(f"{task_id}: proposed_required_answer_elements is empty")
        if len(elements) != len(set(elements)):
            errors.append(f"{task_id}: proposed_required_answer_elements contains duplicates")
        elements_by_id[task_id] = elements

    missing = sorted(set(task_by_id) - set(elements_by_id))
    if missing:
        errors.append("missing reviewed task ids: " + ", ".join(missing))
    if len(rows) != len(tasks):
        errors.append(f"review/task count mismatch: {len(rows)} != {len(tasks)}")
    if errors:
        raise ValueError("invalid required-elements review:\n- " + "\n- ".join(errors))
    return elements_by_id, payload


def context_files(task: dict[str, Any], root: Path) -> list[str]:
    files: list[str] = []
    for raw in task.get("assets", []):
        path = (root / str(raw)).resolve()
        if path.is_file():
            files.append(path.relative_to(root).as_posix())
        elif path.is_dir():
            files.extend(
                item.relative_to(root).as_posix()
                for item in sorted(path.rglob("*"))
                if item.is_file() and "__pycache__" not in item.parts
            )
    return files


def audit_task(
    task: dict[str, Any],
    root: Path,
    required_elements_by_task: dict[str, list[str]],
) -> dict[str, Any]:
    task_id = str(task["task_id"])
    audited = dict(task)
    if task_id in SYNTHETIC_CONTEXT_ASSETS:
        audited["assets"] = SYNTHETIC_CONTEXT_ASSETS[task_id]
    required_files = context_files(audited, root)
    context_status = (
        "provided" if required_files
        else "missing" if task_id in MISSING_CONTEXT_TASKS
        else "not_required"
    )
    audited.update(
        {
            "schema_version": SCHEMA_VERSION,
            "required_answer_elements": required_elements_by_task[task_id],
            "rubric_dimension_mode": "dynamic",
            "requires_multi_agent": task_id in MULTI_AGENT_TASKS,
            "minimum_topology_agents": 2 if task_id in MULTI_AGENT_TASKS else 1,
            "context_required": context_status != "not_required",
            "context_status": context_status,
            "required_context_files": required_files,
            "review_status": "reviewed",
        }
    )
    metadata = dict(audited.get("metadata") or {})
    metadata.update(
        {
            "task_requirement_audit_version": AUDIT_VERSION,
            "task_requirement_audit_basis": (
                "human_organized_required_elements_with_dynamic_rubric_dimensions"
            ),
            "required_elements_source": f"data/{REQUIRED_ELEMENTS_REVIEW_FILE}",
        }
    )
    if task_id in SYNTHETIC_CONTEXT_ASSETS:
        metadata.update(
            {
                "context_provenance": SYNTHETIC_CONTEXT_PROVENANCE[task_id],
                "synthetic_context": True,
            }
        )
    audited["metadata"] = metadata
    audited.pop("tool_config", None)
    audited.pop("tool_profile", None)
    audited.pop("answer_dimensions", None)
    audited.pop("answer_dimension_profile", None)
    return audited


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks_file", type=Path)
    args = parser.parse_args()
    tasks_file = args.tasks_file.resolve()
    root = tasks_file.parent.parent
    tasks = [
        json.loads(line)
        for line in tasks_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(tasks) != 140:
        raise ValueError(f"expected 140 tasks, found {len(tasks)}")

    review_path = tasks_file.parent / REQUIRED_ELEMENTS_REVIEW_FILE
    required_elements_by_task, review_payload = load_reviewed_required_elements(
        review_path,
        tasks,
    )
    audited = [
        audit_task(task, root, required_elements_by_task)
        for task in tasks
    ]

    temporary = tasks_file.with_suffix(tasks_file.suffix + ".tmp")
    temporary.write_text(
        "\n".join(json.dumps(task, ensure_ascii=False) for task in audited) + "\n",
        encoding="utf-8",
    )
    temporary.replace(tasks_file)

    review_payload["status"] = "integrated_into_tasks_jsonl"
    review_payload["decomposition_method"] = "human_reviewed_semantic_atomic"
    review_payload["notes"] = [
        "本文件的必答项已整合到data/tasks.jsonl，并是后续审计的唯一必答项来源。",
        "必答项按语义原子拆分，数量不限制为五个；五个是Rubric维度数而非必答项上限。",
        "背景、受众和限制条件仅在会实质影响合格答案时保留为必答项。",
    ]
    review_payload["integrated_schema_version"] = SCHEMA_VERSION
    review_payload["integrated_task_count"] = len(audited)
    for row in review_payload["tasks"]:
        row["review_status"] = "integrated"
    review_temporary = review_path.with_suffix(review_path.suffix + ".tmp")
    review_temporary.write_text(
        json.dumps(review_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    review_temporary.replace(review_path)

    print(
        json.dumps(
            {
                "tasks": len(audited),
                "required_elements": sum(
                    len(task["required_answer_elements"]) for task in audited
                ),
                "multi_agent": sum(task["requires_multi_agent"] for task in audited),
                "provided_context": sum(
                    task["context_status"] == "provided" for task in audited
                ),
                "missing_context": [
                    task["task_id"]
                    for task in audited
                    if task["context_status"] == "missing"
                ],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
