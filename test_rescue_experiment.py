from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from run_rescue_experiment import (
    aggregate_status,
    build_command,
    create_rescue_plan,
    feedback_loop_required,
)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def evaluation_payload(
    task_id: str,
    topology_passes: dict[str, list[bool]],
    *,
    status: str = "oracle_uncertain",
    candidates: list[str] | None = None,
) -> dict[str, object]:
    trajectories = []
    evaluations = []
    for topology_id, passes in topology_passes.items():
        for repeat_index, passed in enumerate(passes):
            trajectory_id = f"{task_id}-{topology_id}-r{repeat_index}"
            trajectories.append(
                {
                    "trajectory_id": trajectory_id,
                    "metadata": {
                        "topology_id": topology_id,
                        "repeat_index": repeat_index,
                        "total_tokens": 100 + repeat_index,
                    },
                }
            )
            evaluations.append(
                {
                    "trajectory_id": trajectory_id,
                    "metadata": {
                        "final_answer_score": 4.5 if passed else 3.5,
                        "minimum_final_answer_dimension_score": (
                            4.0 if passed else 3.0
                        ),
                        "quality_threshold": 4.0,
                        "final_answer_dimension_min_score": 4.0,
                        "task_policy_gate_passed": True,
                        "task_policy_penalties": [],
                    },
                }
            )
    return {
        "metadata": {
            "oracle_decision": {
                "status": status,
                "topology_id": "",
                "candidate_topologies": candidates or [],
                "uncertainty_reason": "test",
            }
        },
        "trajectories": trajectories,
        "evaluations": evaluations,
    }


class RescueExperimentTests(unittest.TestCase):
    def test_feedback_loop_detection_is_not_plain_modification(self) -> None:
        self.assertFalse(
            feedback_loop_required(
                {
                    "prompt": "修改程序中的参数。",
                    "required_answer_elements": ["说明修改位置"],
                }
            )
        )
        self.assertTrue(
            feedback_loop_required(
                {
                    "prompt": "测试代码；发现问题后根据测试反馈修改代码。",
                    "required_answer_elements": ["按测试反馈修正代码"],
                }
            )
        )

    def test_plan_classifies_near_stable_feedback_and_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = root / "baseline"
            tasks_file = root / "tasks.jsonl"
            tasks = [
                {
                    "task_id": "Q001",
                    "title": "near",
                    "prompt": "ordinary",
                    "required_answer_elements": ["answer"],
                },
                {
                    "task_id": "Q002",
                    "title": "feedback",
                    "prompt": "测试后根据反馈修改代码。",
                    "required_answer_elements": ["按测试反馈修正代码"],
                    "requires_multi_agent": True,
                },
                {
                    "task_id": "Q100",
                    "title": "excluded",
                    "prompt": "missing context",
                    "required_answer_elements": ["answer"],
                },
            ]
            tasks_file.write_text(
                "\n".join(json.dumps(task, ensure_ascii=False) for task in tasks),
                encoding="utf-8",
            )
            write_json(
                baseline / "evaluations" / "Q001.json",
                evaluation_payload("Q001", {"T0": [True, True, False]}),
            )
            write_json(
                baseline / "evaluations" / "Q002.json",
                evaluation_payload(
                    "Q002", {"T4": [False, False, False]}, candidates=[]
                ),
            )
            write_json(
                baseline / "evaluations" / "Q100.json",
                evaluation_payload(
                    "Q100", {"T0": [False, False, False]}, candidates=[]
                ),
            )

            plan = create_rescue_plan(
                baseline,
                tasks_file=tasks_file,
                excluded_task_ids=["Q100"],
            )

            self.assertEqual([entry["task_id"] for entry in plan["entries"]], ["Q001", "Q002"])
            near, feedback = plan["entries"]
            self.assertEqual(near["category"], "near_stable")
            self.assertEqual(near["topologies"], ["T0"])
            self.assertEqual(near["required_passes"], 4)
            self.assertEqual(feedback["category"], "quality_unstable")
            self.assertEqual(feedback["topologies"], ["T3", "T4"])
            self.assertEqual(feedback["rounds"], 3)
            self.assertTrue(feedback["feedback_loop_required"])

    def test_command_uses_five_repeats_and_four_of_five_rate(self) -> None:
        command = build_command(
            {
                "task_id": "Q013",
                "topologies": ["T0"],
                "repeats": 5,
                "rounds": 2,
                "min_pass_rate": 0.8,
            },
            manifest={
                "executor_model": "deepseek-flash",
                "executor_thinking_mode": "disabled",
                "judge_reuse_executor_config": True,
                "judge_thinking_mode": "disabled",
                "min_score": 4.0,
                "final_answer_dimension_min_score": 4.0,
                "qualification_score_source": "final_answer",
                "tools_enabled": True,
                "tool_python": True,
                "tool_web_fetch": True,
                "tool_web_search": True,
            },
            tasks_file=Path("tasks.jsonl"),
            task_output_dir=Path("rescue/tasks"),
        )
        self.assertEqual(command[command.index("--repeats") + 1], "5")
        self.assertEqual(command[command.index("--min-pass-rate") + 1], "0.8")
        self.assertIn("--require-approved-rubrics", command)
        self.assertNotIn("--adaptive-repeats", command)

    def test_status_does_not_promote_one_of_one_to_stable_selection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            rescue_dir = Path(temporary)
            plan = {
                "entries": [
                    {
                        "task_id": "Q074",
                        "category": "delivery_contract_rescue",
                        "topologies": ["T4"],
                        "repeats": 5,
                        "required_passes": 4,
                    }
                ]
            }
            task_dir = rescue_dir / "tasks" / "Q074"
            write_json(
                task_dir / "evaluations" / "Q074.json",
                evaluation_payload("Q074", {"T4": [True]}),
            )
            selected_path = task_dir / "selected_topologies.csv"
            selected_path.parent.mkdir(parents=True, exist_ok=True)
            selected_path.write_text(
                "status,task_id,topology_id,repeats,qualified\n"
                "selected,Q074,T4,1,True\n",
                encoding="utf-8",
            )

            aggregate_status(rescue_dir, plan)

            status_payload = json.loads(
                (rescue_dir / "status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(status_payload["schema_version"], "3")
            self.assertTrue(status_payload["policy_fingerprint"])
            task_status = status_payload["tasks"][0]
            self.assertEqual(task_status["status"], "in_progress")
            self.assertEqual(task_status["planned_repeats"], 5)
            self.assertEqual(task_status["completed_repeats"], {"T4": 1})
            self.assertEqual(task_status["qualified_passes"], {"T4": 1})
            self.assertEqual(task_status["selected_topology"], "")

    def test_status_selects_only_after_four_of_five(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            rescue_dir = Path(temporary)
            plan = {
                "entries": [
                    {
                        "task_id": "Q074",
                        "category": "delivery_contract_rescue",
                        "topologies": ["T4"],
                        "repeats": 5,
                        "required_passes": 4,
                    }
                ]
            }
            write_json(
                rescue_dir / "tasks" / "Q074" / "evaluations" / "Q074.json",
                evaluation_payload("Q074", {"T4": [True, True, False, True, True]}),
            )

            aggregate_status(rescue_dir, plan)

            task_status = json.loads(
                (rescue_dir / "status.json").read_text(encoding="utf-8")
            )["tasks"][0]
            self.assertEqual(task_status["status"], "selected")
            self.assertEqual(task_status["completed_repeats"], {"T4": 5})
            self.assertEqual(task_status["qualified_passes"], {"T4": 4})
            self.assertEqual(task_status["selected_topology"], "T4")


if __name__ == "__main__":
    unittest.main()
