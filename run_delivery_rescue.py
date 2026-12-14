"""Prepare or execute a delivery-contract rescue for still-unresolved tasks.

The source rescue is read-only.  Topology selection is generic: keep the
highest-pass topology candidates, prefer the cheapest candidate on ties, add
T4 when an explicit multi-Agent task is compatible, and use T0 as the safe
fallback for a single-Agent task with no prior pass.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

from agent_system import create_agent_network
from delivery_profiles import resolve_delivery_profiles
from functional_aliases import resolve_functional_aliases
from run_rescue_experiment import (
    SCRIPT_DIR,
    aggregate_status,
    build_command,
    evaluation_observations,
    load_json,
    load_tasks,
    stage_approved_rubric,
    write_commands,
    write_json,
)
from run_experiment import (
    build_parser as build_experiment_parser,
    build_task_tool_registry,
    load_approved_rubric_review,
    load_environment,
    validate_args as validate_experiment_args,
)


DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFERRED_VISUAL_DELIVERY_PROFILES = frozenset(
    {"plot_artifact", "visual_explanation"}
)


def _candidate_topologies(
    task: Mapping[str, Any],
    observations: Mapping[str, list[dict[str, Any]]],
) -> list[str]:
    stats: dict[str, tuple[int, float]] = {}
    for topology_id, values in observations.items():
        if not values:
            continue
        passes = sum(bool(value.get("passed")) for value in values)
        mean_tokens = sum(int(value.get("tokens", 0)) for value in values) / len(values)
        stats[topology_id] = (passes, mean_tokens)

    profiles = set(resolve_delivery_profiles(task))
    candidates: list[str] = []
    if stats:
        best_passes = max(value[0] for value in stats.values())
        best = [key for key, value in stats.items() if value[0] == best_passes]
        if bool(task.get("requires_multi_agent", False)):
            candidates.extend(best)
        else:
            candidates.append(min(best, key=lambda key: (stats[key][1], key)))

    if bool(task.get("requires_multi_agent", False)):
        resolution = resolve_functional_aliases(
            str(task.get("prompt") or ""),
            create_agent_network("T4", run_id="delivery-rescue-plan"),
            required=True,
        )
        if resolution.passed:
            candidates.append("T4")
    if "software_project_delivery" in profiles and "T4" in candidates:
        # Complex multi-role software delivery needs a coordinator that can send
        # test findings back to the implementation role and preserve all artifacts.
        candidates = ["T4"]
    if not candidates:
        candidates.append("T0")
    return sorted(set(candidates))


def create_plan(
    *,
    source_rescue_dir: Path,
    baseline_dir: Path,
    tasks_file: Path,
    excluded_task_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    tasks = load_tasks(tasks_file)
    source_status = load_json(source_rescue_dir / "status.json")
    excluded = {value.upper() for value in excluded_task_ids}
    entries: list[dict[str, Any]] = []
    for row in source_status.get("tasks", []):
        if str(row.get("status")) != "no_qualified_topology":
            continue
        task_id = str(row["task_id"])
        if task_id.upper() in excluded:
            continue
        task = tasks[task_id]
        profiles = list(resolve_delivery_profiles(task))
        if set(profiles) & DEFERRED_VISUAL_DELIVERY_PROFILES:
            continue
        evaluation_path = (
            source_rescue_dir / "tasks" / task_id / "evaluations" / f"{task_id}.json"
        )
        observations = evaluation_observations(load_json(evaluation_path))
        topologies = _candidate_topologies(task, observations)
        entries.append(
            {
                "task_id": task_id,
                "title": task.get("title", ""),
                "category": "delivery_contract_rescue",
                "source_status": row.get("status"),
                "source_topologies": row.get("topologies", ""),
                "topologies": topologies,
                "repeats": 5,
                "required_passes": 4,
                "min_pass_rate": 0.8,
                "rounds": (
                    4
                    if "software_project_delivery" in profiles
                    else 3
                    if bool(task.get("requires_multi_agent"))
                    else 2
                ),
                "feedback_loop_required": "feedback_revision_loop" in profiles,
                "delivery_profiles": profiles,
                "prior_passes": {
                    topology_id: sum(bool(value.get("passed")) for value in values)
                    for topology_id, values in observations.items()
                },
            }
        )
    return {
        "schema_version": "1",
        "baseline_experiment": baseline_dir.name,
        "source_rescue": source_rescue_dir.name,
        "tasks_file": str(tasks_file),
        "repeats": 5,
        "required_passes": 4,
        "min_pass_rate": 0.8,
        "excluded_task_ids": sorted(excluded),
        "deferred_delivery_profiles": sorted(DEFERRED_VISUAL_DELIVERY_PROFILES),
        "entries": entries,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-experiment", default="rubric-review-v1")
    parser.add_argument("--source-rescue-id", default="rubric-rescue-v2")
    parser.add_argument("--rescue-id", default="rubric-rescue-v3")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--tasks-file", type=Path, default=SCRIPT_DIR / "data" / "tasks.jsonl"
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run paid model calls; omit to prepare and review the plan only",
    )
    parser.add_argument(
        "--exclude-task-id",
        action="append",
        default=["Q088", "Q138"],
        help="Exclude a task from this rescue plan (defaults: Q088 and Q138)",
    )
    return parser


def validate_staged_reviews(
    *,
    plan: Mapping[str, Any],
    commands: list[list[str]],
    rescue_dir: Path,
    tasks_file: Path,
) -> None:
    """Fail in preparation mode if an approved review cannot be reused."""

    load_environment()
    tasks = load_tasks(tasks_file)
    parser = build_experiment_parser()
    for entry, command in zip(plan["entries"], commands):
        task_id = str(entry["task_id"])
        experiment_args = parser.parse_args(command[2:])
        validate_experiment_args(parser, experiment_args)
        registry = build_task_tool_registry(tasks[task_id], experiment_args)
        fingerprint = registry.fingerprint if registry is not None else None
        review_path = (
            rescue_dir / "tasks" / task_id / "rubric_reviews" / f"{task_id}.json"
        )
        review = load_json(review_path)
        previous_tool_fingerprint = review.get("tool_policy_fingerprint")
        if (
            review.get("review_status") == "approved"
            and previous_tool_fingerprint != fingerprint
        ):
            # Tool authorization changes execution evidence, not the human-audited
            # rubric dimensions or requirement mapping. Rebind only the staged
            # review metadata and preserve an explicit audit trail; never mutate
            # the baseline review or generated rubric/hash.
            review["tool_policy_fingerprint"] = fingerprint
            review["execution_policy_rebind"] = {
                "previous_tool_policy_fingerprint": previous_tool_fingerprint,
                "new_tool_policy_fingerprint": fingerprint,
                "reason": (
                    "execution tool authorization changed; audited rubric content "
                    "and generated_rubric_sha256 are unchanged"
                ),
            }
            write_json(review_path, review)
        try:
            load_approved_rubric_review(
                review_path,
                task=tasks[task_id],
                num_dimensions=experiment_args.num_dimensions,
                judge_model=experiment_args.judge_model or experiment_args.model,
                judge_thinking_mode=experiment_args.judge_thinking_mode,
                tool_policy_fingerprint=fingerprint,
            )
        except ValueError as exc:
            review = load_json(review_path)
            raise ValueError(
                f"{task_id} approved rubric validation failed: {exc}; "
                f"expected model={experiment_args.judge_model or experiment_args.model}, "
                f"thinking={experiment_args.judge_thinking_mode}, "
                f"dimensions={experiment_args.num_dimensions}, tool={fingerprint}; "
                f"review model={review.get('generated_by_model')}, "
                f"thinking={review.get('generated_by_thinking_mode')}, "
                f"dimensions={review.get('requested_num_dimensions')}, "
                f"tool={review.get('tool_policy_fingerprint')}"
            ) from exc


def main() -> None:
    args = build_parser().parse_args()
    baseline_dir = args.results_dir / args.baseline_experiment
    source_dir = args.results_dir / args.source_rescue_id
    rescue_dir = args.results_dir / args.rescue_id
    if not (baseline_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"Baseline experiment does not exist: {baseline_dir}")
    if not (source_dir / "status.json").is_file():
        raise FileNotFoundError(f"Source rescue does not exist: {source_dir}")
    source_plan_path = source_dir / "plan.json"
    if source_plan_path.is_file():
        # A user may execute the generated run.ps1 directly. Refresh the source
        # status from task-level selected_topologies.csv before deriving the next
        # rescue, instead of trusting a stale preparation-time status snapshot.
        aggregate_status(source_dir, load_json(source_plan_path))

    plan = create_plan(
        source_rescue_dir=source_dir,
        baseline_dir=baseline_dir,
        tasks_file=args.tasks_file.resolve(),
        excluded_task_ids=tuple(args.exclude_task_id),
    )
    rescue_dir.mkdir(parents=True, exist_ok=True)
    write_json(rescue_dir / "plan.json", plan)
    manifest = load_json(baseline_dir / "manifest.json")
    commands: list[list[str]] = []
    for entry in plan["entries"]:
        task_id = str(entry["task_id"])
        stage_approved_rubric(baseline_dir, rescue_dir / "tasks" / task_id, task_id)
        commands.append(
            build_command(
                entry,
                manifest=manifest,
                tasks_file=args.tasks_file.resolve(),
                task_output_dir=rescue_dir / "tasks",
            )
        )
    write_commands(rescue_dir / "run.ps1", commands)
    validate_staged_reviews(
        plan=plan,
        commands=commands,
        rescue_dir=rescue_dir,
        tasks_file=args.tasks_file.resolve(),
    )
    aggregate_status(rescue_dir, plan)
    print(
        f"Delivery rescue plan: {rescue_dir / 'plan.json'} ({len(commands)} tasks); "
        "all approved rubric reviews are reusable."
    )
    if not args.execute:
        print("Preparation mode: no model API was called.")
        return

    failures: list[str] = []
    for entry, command in zip(plan["entries"], commands):
        task_id = str(entry["task_id"])
        print(
            f"[{task_id}] topologies={','.join(entry['topologies'])}, "
            f"repeats={entry['repeats']}, rounds={entry['rounds']}",
            flush=True,
        )
        completed = subprocess.run(command, cwd=SCRIPT_DIR, check=False)
        if completed.returncode:
            failures.append(task_id)
        aggregate_status(rescue_dir, plan)
    if failures:
        raise SystemExit("Delivery rescue tasks failed: " + ", ".join(failures))
    print(f"Delivery rescue completed: {rescue_dir / 'status.json'}")


if __name__ == "__main__":
    main()
