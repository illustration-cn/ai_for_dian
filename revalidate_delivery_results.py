"""Reapply deterministic delivery gates to saved experiment results.

This migration never invokes an executor or judge model. It preserves every
saved score and only rebuilds trajectory delivery metadata, qualification
flags, and aggregate CSV files from the current deterministic policy.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from delivery_profiles import (
    DELIVERY_PROFILE_POLICY_VERSION,
    resolve_delivery_profiles,
    validate_final_delivery,
)
from run_experiment import (
    apply_task_policy_qualification,
    final_answer_dimension_gate,
    qualification_result,
    report_to_trajectory,
    write_summary,
    write_topology_selection,
)
from run_rescue_experiment import aggregate_status


SCRIPT_DIR = Path(__file__).resolve().parent


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def backup_file(path: Path, *, root: Path, experiment_dir: Path) -> None:
    if not path.is_file():
        return
    target = root / path.relative_to(experiment_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)


def revalidate_task_experiment(
    experiment_dir: Path,
    *,
    backup_root: Path,
) -> dict[str, Any]:
    manifest_path = experiment_dir / "manifest.json"
    evaluation_paths = sorted((experiment_dir / "evaluations").glob("Q*.json"))
    if not manifest_path.is_file() or not evaluation_paths:
        raise ValueError(f"不是完整任务实验目录：{experiment_dir}")

    manifest = load_json(manifest_path)
    score_source = str(manifest.get("qualification_score_source", "final_answer"))
    quality_threshold = float(manifest.get("min_score", 4.0))
    dimension_threshold = float(
        manifest.get("final_answer_dimension_min_score", 4.0)
    )
    min_pass_rate = float(manifest.get("min_pass_rate", 0.8))
    repeats = int(manifest.get("repeats", 1))

    changed_trajectories = 0
    changed_passes = 0
    for evaluation_path in evaluation_paths:
        run = load_json(evaluation_path)
        task_context = run.get("task", {}).get("context", {})
        trajectories: dict[str, dict[str, Any]] = {}

        raw_root = experiment_dir / "raw" / evaluation_path.stem
        for raw_path in sorted(raw_root.glob("*/r*.json")):
            envelope = load_json(raw_path)
            report = envelope["report"]
            task = envelope["task"]
            repeat_index = int(raw_path.stem.removeprefix("r"))
            trajectory = report_to_trajectory(
                task,
                report,
                repeat_index=repeat_index,
            ).model_dump(mode="json")
            trajectories[str(trajectory["trajectory_id"])] = trajectory

            answer = str(report.get("unified_final_answer") or "")
            profiles = resolve_delivery_profiles(task)
            issues = validate_final_delivery(task, answer, report=report)
            backup_file(raw_path, root=backup_root, experiment_dir=experiment_dir)
            envelope["delivery_profile_policy_version"] = (
                DELIVERY_PROFILE_POLICY_VERSION
            )
            if isinstance(report.get("finalizer"), dict):
                report["finalizer"]["delivery_profile_policy_version"] = (
                    DELIVERY_PROFILE_POLICY_VERSION
                )
                report["finalizer"]["delivery_profiles"] = list(profiles)
                report["finalizer"]["remaining_delivery_issues"] = issues
            report["delivery_validation"] = {
                "policy_version": DELIVERY_PROFILE_POLICY_VERSION,
                "profiles": list(profiles),
                "passed": not issues,
                "issues": issues,
            }
            write_json_atomic(raw_path, envelope)

        old_trajectories = {
            str(item["trajectory_id"]): item for item in run.get("trajectories", [])
        }
        if set(old_trajectories) != set(trajectories):
            raise ValueError(
                f"{evaluation_path}: raw 与 evaluation 的轨迹集合不一致"
            )
        run["trajectories"] = [
            trajectories[str(item["trajectory_id"])]
            for item in run.get("trajectories", [])
        ]
        changed_trajectories += len(run["trajectories"])

        trajectory_by_id = {
            str(item["trajectory_id"]): item for item in run["trajectories"]
        }
        survivors: list[str] = []
        for evaluation in run.get("evaluations", []):
            metadata = evaluation.setdefault("metadata", {})
            score, passed = qualification_result(
                trajectory_score=float(evaluation["global_score"]),
                final_answer_score=metadata.get("final_answer_score"),
                final_answer_dimension_scores=metadata.get(
                    "final_answer_dimension_scores"
                ),
                score_source=score_source,
                threshold=quality_threshold,
                final_answer_dimension_threshold=dimension_threshold,
            )
            score, passed, policy_metadata = apply_task_policy_qualification(
                score,
                passed,
                task_context=task_context,
                trajectory=trajectory_by_id[str(evaluation["trajectory_id"])],
            )
            minimum, dimension_passed = final_answer_dimension_gate(
                metadata.get("final_answer_dimension_scores"),
                dimension_threshold,
            )
            if bool(evaluation.get("passed_threshold")) != passed:
                changed_passes += 1
            evaluation["passed_threshold"] = passed
            metadata.update(
                {
                    "qualification_score": score,
                    "qualification_score_source": score_source,
                    "quality_threshold": quality_threshold,
                    "final_answer_dimension_min_score": dimension_threshold,
                    "minimum_final_answer_dimension_score": minimum,
                    "final_answer_dimension_gate_passed": dimension_passed,
                    **policy_metadata,
                }
            )
            if passed:
                survivors.append(str(evaluation["trajectory_id"]))
        run["surviving_trajectory_ids"] = survivors
        run.setdefault("metadata", {})["delivery_profile_policy_version"] = (
            DELIVERY_PROFILE_POLICY_VERSION
        )
        backup_file(evaluation_path, root=backup_root, experiment_dir=experiment_dir)
        write_json_atomic(evaluation_path, run)

    backup_file(manifest_path, root=backup_root, experiment_dir=experiment_dir)
    manifest["delivery_profile_policy_version"] = DELIVERY_PROFILE_POLICY_VERSION
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    write_json_atomic(manifest_path, manifest)

    for name in ("summary.csv", "topology_summary.csv", "selected_topologies.csv"):
        backup_file(
            experiment_dir / name,
            root=backup_root,
            experiment_dir=experiment_dir,
        )
    write_summary(
        experiment_dir,
        qualification_score_source=score_source,
        quality_threshold=quality_threshold,
        final_answer_dimension_min_score=dimension_threshold,
    )
    write_topology_selection(
        experiment_dir,
        min_pass_rate=min_pass_rate,
        adaptive_mode=bool(manifest.get("adaptive_repeats", False)),
        required_repeats=repeats,
    )
    return {
        "experiment": experiment_dir.name,
        "trajectories": changed_trajectories,
        "pass_flags_changed": changed_passes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment_dir",
        type=Path,
        help="Rescue directory containing plan.json and tasks/<QID>.",
    )
    args = parser.parse_args()
    rescue_dir = args.experiment_dir.resolve()
    plan_path = rescue_dir / "plan.json"
    if not plan_path.is_file():
        parser.error(f"缺少救援计划：{plan_path}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_root = rescue_dir / "policy_revalidation_backups" / timestamp
    results = []
    for task_dir in sorted((rescue_dir / "tasks").glob("Q*")):
        if task_dir.is_dir():
            task_backup = backup_root / task_dir.name
            results.append(
                revalidate_task_experiment(task_dir, backup_root=task_backup)
            )

    backup_file(
        rescue_dir / "status.json",
        root=backup_root / "rescue_root",
        experiment_dir=rescue_dir,
    )
    aggregate_status(rescue_dir, load_json(plan_path))
    print(
        json.dumps(
            {
                "delivery_policy_version": DELIVERY_PROFILE_POLICY_VERSION,
                "model_api_calls": 0,
                "backup": str(backup_root),
                "tasks": results,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
