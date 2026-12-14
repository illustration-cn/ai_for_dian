"""Prepare and run an isolated five-repeat rescue experiment.

The baseline experiment is read-only.  Each rescued task gets its own experiment
directory so task-specific topology candidates and feedback-loop rounds do not
conflict with one shared manifest.  Preparing a plan is free; ``--execute`` is
required before any model API is called.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from policy_registry import load_current_policy


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
RESCUE_SCHEMA_VERSION = "3"
ACTIVE_POLICY = load_current_policy()
RESCUE_REPEATS = ACTIVE_POLICY.stability_repeats
RESCUE_REQUIRED_PASSES = ACTIVE_POLICY.stability_required_passes
RESCUE_MIN_PASS_RATE = RESCUE_REQUIRED_PASSES / RESCUE_REPEATS


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_tasks(path: Path) -> dict[str, dict[str, Any]]:
    tasks: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        task = json.loads(line)
        tasks[str(task["task_id"])] = task
    return tasks


def evaluation_observations(
    evaluation: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    trajectories = {
        str(item["trajectory_id"]): item
        for item in evaluation.get("trajectories", [])
    }
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in evaluation.get("evaluations", []):
        trajectory = trajectories[str(item["trajectory_id"])]
        trajectory_metadata = trajectory.get("metadata", {})
        metadata = item.get("metadata", {})
        score = float(metadata.get("final_answer_score") or 0.0)
        minimum_dimension = float(
            metadata.get("minimum_final_answer_dimension_score") or 0.0
        )
        passed = (
            score >= float(metadata.get("quality_threshold", 4.0))
            and minimum_dimension
            >= float(metadata.get("final_answer_dimension_min_score", 4.0))
            and bool(metadata.get("task_policy_gate_passed", True))
        )
        grouped[str(trajectory_metadata.get("topology_id", ""))].append(
            {
                "repeat_index": int(trajectory_metadata.get("repeat_index", 0)),
                "passed": passed,
                "score": score,
                "minimum_dimension_score": minimum_dimension,
                "tokens": int(trajectory_metadata.get("total_tokens", 0)),
                "policy_penalties": list(metadata.get("task_policy_penalties") or []),
            }
        )
    for values in grouped.values():
        values.sort(key=lambda value: int(value["repeat_index"]))
    return dict(grouped)


def feedback_loop_required(task: Mapping[str, Any]) -> bool:
    text = " ".join(
        [str(task.get("prompt") or "")]
        + [str(value) for value in task.get("required_answer_elements", [])]
    )
    patterns = (
        r"(?:测试|评审|审查|检查).{0,40}(?:反馈|问题|结果).{0,40}(?:修改|修正|调整|优化)",
        r"(?:根据|依据).{0,20}(?:测试|评审|审查|检查).{0,20}(?:反馈|问题|结果).{0,30}(?:修改|修正|调整|优化)",
        r"(?:修改|修正|调整|优化).{0,40}(?:复测|重新测试|再次验证)",
    )
    return any(re.search(pattern, text) for pattern in patterns)


def create_rescue_plan(
    baseline_dir: Path,
    *,
    tasks_file: Path,
    excluded_task_ids: Sequence[str],
) -> dict[str, Any]:
    tasks = load_tasks(tasks_file)
    excluded = {value.upper() for value in excluded_task_ids}
    entries: list[dict[str, Any]] = []

    for path in sorted((baseline_dir / "evaluations").glob("Q*.json")):
        task_id = path.stem.upper()
        if task_id in excluded:
            continue
        evaluation = load_json(path)
        decision = evaluation.get("metadata", {}).get("oracle_decision", {})
        if decision.get("status") == "selected":
            continue
        task = tasks[task_id]
        observations = evaluation_observations(evaluation)
        complete = {
            topology_id: values
            for topology_id, values in observations.items()
            if len(values) >= 3
        }
        two_of_three = sorted(
            topology_id
            for topology_id, values in complete.items()
            if sum(bool(value["passed"]) for value in values[:3]) == 2
        )
        is_feedback = feedback_loop_required(task)
        if two_of_three:
            category = "near_stable"
            candidates = two_of_three
        else:
            category = "quality_unstable"
            candidates = [
                str(value) for value in decision.get("candidate_topologies", [])
            ]
            for topology_id, values in observations.items():
                if any(bool(value["passed"]) for value in values):
                    candidates.append(topology_id)
            if is_feedback:
                candidates.extend(("T3", "T4"))
            candidates = sorted(set(candidates))

        if not candidates:
            # Keep the rescue explicit instead of silently falling back to all five.
            raise ValueError(
                f"{task_id} 没有可复测候选拓扑；请人工指定后再执行付费运行"
            )
        entries.append(
            {
                "task_id": task_id,
                "title": task.get("title", ""),
                "category": category,
                "baseline_status": decision.get("status"),
                "baseline_candidates": decision.get("candidate_topologies", []),
                "topologies": candidates,
                "repeats": RESCUE_REPEATS,
                "required_passes": math.ceil(
                    RESCUE_REPEATS * RESCUE_MIN_PASS_RATE
                ),
                "min_pass_rate": RESCUE_MIN_PASS_RATE,
                "rounds": 3 if is_feedback else 2,
                "feedback_loop_required": is_feedback,
                "baseline_passes": {
                    topology_id: sum(
                        bool(value["passed"]) for value in values[:3]
                    )
                    for topology_id, values in complete.items()
                },
            }
        )

    return {
        "schema_version": RESCUE_SCHEMA_VERSION,
        "baseline_experiment": baseline_dir.name,
        "tasks_file": str(tasks_file),
        "excluded_task_ids": sorted(excluded),
        "repeats": RESCUE_REPEATS,
        "required_passes": RESCUE_REQUIRED_PASSES,
        "min_pass_rate": RESCUE_MIN_PASS_RATE,
        "policy_snapshot": ACTIVE_POLICY.payload(),
        "policy_fingerprint": ACTIVE_POLICY.fingerprint,
        "entries": entries,
    }


def boolean_flag(name: str, enabled: bool) -> str:
    return f"--{name}" if enabled else f"--no-{name}"


def build_command(
    entry: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any],
    tasks_file: Path,
    task_output_dir: Path,
) -> list[str]:
    command = [
        sys.executable,
        str(SCRIPT_DIR / "run_experiment.py"),
        "--tasks-file",
        str(tasks_file),
        "--output-dir",
        str(task_output_dir),
        "--experiment-id",
        str(entry["task_id"]),
        "--task-id",
        str(entry["task_id"]),
        "--topologies",
        *[str(value) for value in entry["topologies"]],
        "--repeats",
        str(entry["repeats"]),
        "--rounds",
        str(entry["rounds"]),
        "--min-pass-rate",
        str(entry["min_pass_rate"]),
        "--quality-threshold",
        str(manifest.get("min_score", 4.0)),
        "--final-answer-dimension-min-score",
        str(manifest.get("final_answer_dimension_min_score", 4.0)),
        "--qualification-score-source",
        str(manifest.get("qualification_score_source", "final_answer")),
        "--require-approved-rubrics",
        "--model",
        ACTIVE_POLICY.executor_model,
    ]
    command.extend(("--thinking-mode", ACTIVE_POLICY.executor_thinking_mode))
    command.append("--judge-reuse-executor-config")
    command.extend(("--judge-thinking-mode", ACTIVE_POLICY.judge_thinking_mode))

    command.append(boolean_flag("enable-tools", bool(manifest.get("tools_enabled", True))))
    command.append(boolean_flag("tool-python", bool(manifest.get("tool_python", True))))
    command.append(boolean_flag("tool-web-fetch", bool(manifest.get("tool_web_fetch", True))))
    command.append(boolean_flag("tool-web-search", bool(manifest.get("tool_web_search", True))))
    if bool(manifest.get("tool_workspace_read", False)):
        command.append("--tool-workspace-read")
    for domain in manifest.get("tool_allowed_domains", []):
        command.extend(("--tool-allowed-domain", str(domain)))
    return command


def stage_approved_rubric(
    baseline_dir: Path,
    task_experiment_dir: Path,
    task_id: str,
) -> None:
    review_source = baseline_dir / "rubric_reviews" / f"{task_id}.json"
    if not review_source.is_file():
        raise FileNotFoundError(f"缺少已批准 Rubric：{review_source}")
    review_target = task_experiment_dir / "rubric_reviews" / review_source.name
    review_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(review_source, review_target)
    rubric_source = baseline_dir / "rubrics" / f"{task_id}.json"
    if rubric_source.is_file():
        rubric_target = task_experiment_dir / "rubrics" / rubric_source.name
        rubric_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rubric_source, rubric_target)


def write_commands(path: Path, commands: Sequence[Sequence[str]]) -> None:
    lines = ["$ErrorActionPreference = 'Stop'", ""]
    for command in commands:
        lines.append("& " + " ".join("'" + x.replace("'", "''") + "'" for x in command))
        lines.append("if ($LASTEXITCODE -ne 0) { throw \"Rescue task failed\" }")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def aggregate_status(rescue_dir: Path, plan: Mapping[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    for entry in plan["entries"]:
        task_id = str(entry["task_id"])
        planned_topologies = [str(value) for value in entry["topologies"]]
        planned_repeats = int(entry["repeats"])
        required_passes = int(entry["required_passes"])
        evaluation_path = (
            rescue_dir / "tasks" / task_id / "evaluations" / f"{task_id}.json"
        )
        selected_path = rescue_dir / "tasks" / task_id / "selected_topologies.csv"
        status = "not_started"
        topology_id = ""
        completed_repeats = {value: 0 for value in planned_topologies}
        qualified_passes = {value: 0 for value in planned_topologies}
        if evaluation_path.is_file():
            observations = evaluation_observations(load_json(evaluation_path))
            for candidate in planned_topologies:
                # Count each planned repeat at most once.  This avoids stale or
                # duplicate evaluation rows making an interrupted run look done.
                by_repeat = {
                    int(value["repeat_index"]): value
                    for value in observations.get(candidate, [])
                    if 0 <= int(value["repeat_index"]) < planned_repeats
                }
                completed_repeats[candidate] = len(by_repeat)
                qualified_passes[candidate] = sum(
                    bool(value["passed"]) for value in by_repeat.values()
                )

        stable_topologies = [
            candidate
            for candidate in planned_topologies
            if completed_repeats[candidate] >= planned_repeats
            and qualified_passes[candidate] >= required_passes
        ]
        all_complete = bool(planned_topologies) and all(
            completed_repeats[candidate] >= planned_repeats
            for candidate in planned_topologies
        )
        any_completed = any(completed_repeats.values())

        if stable_topologies:
            status = "selected"
            topology_id = stable_topologies[0]
        elif all_complete:
            status = "no_qualified_topology"
        elif any_completed:
            status = "in_progress"

        # Preserve the experiment's cost-based choice only when that topology
        # independently satisfies the rescue plan's full stability condition.
        if status == "selected" and selected_path.is_file():
            with selected_path.open("r", encoding="utf-8-sig", newline="") as handle:
                selected = list(csv.DictReader(handle))
            if selected:
                selected_topology = str(selected[0].get("topology_id") or "")
                if selected_topology in stable_topologies:
                    topology_id = selected_topology
        rows.append(
            {
                "task_id": task_id,
                "category": entry["category"],
                "topologies": ",".join(planned_topologies),
                "planned_repeats": planned_repeats,
                "completed_repeats": completed_repeats,
                "required_passes": required_passes,
                "qualified_passes": qualified_passes,
                "status": status,
                "selected_topology": topology_id,
            }
        )
    write_json(
        rescue_dir / "status.json",
        {
            "schema_version": RESCUE_SCHEMA_VERSION,
            "policy_snapshot": ACTIVE_POLICY.payload(),
            "policy_fingerprint": ACTIVE_POLICY.fingerprint,
            "tasks": rows,
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-experiment", default="rubric-review-v1")
    parser.add_argument("--rescue-id", default="rubric-rescue-v2")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--tasks-file", type=Path, default=SCRIPT_DIR / "data" / "tasks.jsonl"
    )
    parser.add_argument("--exclude-task-id", action="append", default=["Q100"])
    parser.add_argument(
        "--execute",
        action="store_true",
        help="实际执行付费模型调用；省略时只生成计划与命令文件",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    baseline_dir = args.results_dir / args.baseline_experiment
    rescue_dir = args.results_dir / args.rescue_id
    if not (baseline_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"基线实验不存在：{baseline_dir}")
    plan = create_rescue_plan(
        baseline_dir,
        tasks_file=args.tasks_file.resolve(),
        excluded_task_ids=args.exclude_task_id,
    )
    rescue_dir.mkdir(parents=True, exist_ok=True)
    write_json(rescue_dir / "plan.json", plan)
    manifest = load_json(baseline_dir / "manifest.json")
    commands: list[list[str]] = []
    for entry in plan["entries"]:
        task_id = str(entry["task_id"])
        task_experiment_dir = rescue_dir / "tasks" / task_id
        stage_approved_rubric(baseline_dir, task_experiment_dir, task_id)
        commands.append(
            build_command(
                entry,
                manifest=manifest,
                tasks_file=args.tasks_file.resolve(),
                task_output_dir=rescue_dir / "tasks",
            )
        )
    write_commands(rescue_dir / "run.ps1", commands)
    aggregate_status(rescue_dir, plan)
    print(
        f"救援计划已写入 {rescue_dir / 'plan.json'}，"
        f"共 {len(plan['entries'])} 题。",
        flush=True,
    )
    if not args.execute:
        print("当前为准备模式，未调用任何模型 API。", flush=True)
        return

    failures: list[str] = []
    for entry, command in zip(plan["entries"], commands):
        task_id = str(entry["task_id"])
        print(
            f"[{task_id}] 开始救援：topologies={','.join(entry['topologies'])}, "
            f"repeats={entry['repeats']}, rounds={entry['rounds']}",
            flush=True,
        )
        completed = subprocess.run(command, cwd=SCRIPT_DIR, check=False)
        if completed.returncode:
            failures.append(task_id)
            print(f"[{task_id}] 失败，exit={completed.returncode}", flush=True)
        aggregate_status(rescue_dir, plan)
    if failures:
        raise SystemExit("救援任务失败：" + ", ".join(failures))
    print(f"救援实验完成：{rescue_dir / 'status.json'}", flush=True)


if __name__ == "__main__":
    main()
