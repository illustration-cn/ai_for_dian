from __future__ import annotations

import json
import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from requirement_policy import contract_quality_findings, quality_assessment
from contract_repair import build_repair_groups, validate_group_invariants, ledger_snapshot, group_pending_issues
from implementation_contract import (canonical_contract_json, contract_payload_hash,
    diagnose_contract_candidate, normalize_contract, ImplementationContractError)
from run_experiment import apply_task_policy_qualification, task_execution_prompt, write_summary, run_one
from run_agent_network import AgentNetworkRunner, AgentOutput, ModelReply
from validate_contract_stage import (success_fixture, FixtureClient, LimitedClient,
    validate_stage, load_reviewed_contract, task_sha256)
from policy_registry import load_current_policy
from agent_tools import ToolConfig, ToolRegistry


class RequirementPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_contract_stage_sends_formal_q146_input_to_every_model_phase(self):
        project = Path(__file__).resolve().parent
        tasks = json.loads((project / "data" / "tasks_q141_q148_pending.json").read_text(encoding="utf-8"))["tasks"]
        task = next(row for row in tasks if row["task_id"] == "Q146")
        formal_input = task_execution_prompt(task)
        unknown_fields_requirement = next(item for item in task["required_answer_elements"] if "x_extra" in item)

        class RecordingClient(FixtureClient):
            def __init__(self):
                super().__init__(repair=True)
                self.requests = []

            async def complete_json(self, messages):
                self.requests.append(messages[-1]["content"])
                return await super().complete_json(messages)

        with tempfile.TemporaryDirectory(dir=project) as directory:
            for topology in ("T3", "T4"):
                with self.subTest(topology=topology):
                    client = RecordingClient()
                    result = await validate_stage(
                        task, Path(directory) / topology, client, topology=topology, offline=True,
                    )
                    self.assertTrue(result["contract_frozen"], result.get("error"))
                    self.assertEqual(len(client.requests), 4)
                    self.assertIn("【规则草案】", client.requests[0])
                    self.assertIn("本轮只返回字段补丁", client.requests[1])
                    self.assertIn("【验收夹具阶段】", client.requests[2])
                    self.assertIn("【冻结前契约一致性检查】", client.requests[3])
                    for request in client.requests:
                        self.assertTrue(request.startswith(f"原始任务：{formal_input}\n"))
                        self.assertIn(unknown_fields_requirement, request)

    def test_diagnostic_review_binds_structured_pass_to_current_inspection_and_ledger(self):
        runner = object.__new__(AgentNetworkRunner)
        runner.implementation_contract_binding = {"sha256": "contract"}
        runner.implementation_contract = {"acceptance_cases": [{"id": "AC1"}]}
        source = "deliverables/app.py"
        verdict = {
            "scope": "review_result", "agent": "reviewer:1", "alias": "code_review",
            "source_path": source, "source_sha256": "source",
            "implementation_contract_sha256": "contract", "ac_verdict": {"AC1": "PASS"},
            "blocking": [], "verdict": "PASS",
        }
        inspection = {
            "name": "inspect_artifacts", "ok": True,
            "output": json.dumps({"logical_artifact_bindings": [{"path": source, "sha256": "source"}]}),
        }

        def review(*structured, tools=(inspection,)):
            blocks = "\n".join("```json\n" + json.dumps(item) + "\n```" for item in structured)
            return AgentOutput("reviewer:1", "reviewer", 3, "结论：全部满足，无 BLOCKED\n" + blocks,
                               0, 0, tool_calls=tools)

        with (
            patch.object(runner, "_bound_source_paths", return_value=(source,)),
            patch.object(runner, "_current_code_artifact_versions", return_value={source: "source"}),
            patch.object(runner, "_implementation_contract_acceptance_status", return_value=(True, (), ())) as ledger,
        ):
            accepted = review(verdict)
            self.assertTrue(runner._output_declares_blocked(accepted))
            self.assertTrue(runner._diagnostic_replay_review_passed(accepted))
            self.assertFalse(runner._diagnostic_replay_review_passed(review()))
            self.assertFalse(runner._diagnostic_replay_review_passed(review(verdict, verdict)))
            self.assertFalse(runner._diagnostic_replay_review_passed(review(verdict, tools=())))
            for invalid in (
                {"verdict": "BLOCKED"}, {"blocking": ["missing"]}, {"ac_verdict": {}},
                {"source_sha256": "old"}, {"implementation_contract_sha256": "old"},
                {"agent": "other:1"},
            ):
                self.assertFalse(runner._diagnostic_replay_review_passed(review({**verdict, **invalid})))
            ledger.return_value = False, ("AC1",), ()
            self.assertFalse(runner._diagnostic_replay_review_passed(accepted))

    def test_diagnostic_replay_rejects_mismatched_source_contract_and_cases(self):
        plan = {
            "schema_version": "1", "source_sha256": "source", "contract_sha256": "contract",
            "developer": "result = run()\nassert result == 0",
            "tester": {"AC1": "observe_acceptance(run)"},
        }
        AgentNetworkRunner.validate_diagnostic_replay(plan, "source", "contract", ["AC1"])
        for source, contract, cases in (
            ("other", "contract", ["AC1"]),
            ("source", "other", ["AC1"]),
            ("source", "contract", ["AC1", "AC2"]),
        ):
            with self.assertRaisesRegex(ValueError, "验收脚本计划必须匹配"):
                AgentNetworkRunner.validate_diagnostic_replay(plan, source, contract, cases)

    async def test_smoke_installs_only_reviewed_bytes_before_topology_dispatch(self):
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True}
        candidate = success_fixture()
        content = (canonical_contract_json(candidate, pretty=False) + "\n").encode()
        digest = hashlib.sha256(content).hexdigest()
        policy = load_current_policy().payload()
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            path = root / "stage_report.json"
            artifact = root / "workspace" / "deliverables" / "implementation_contract.json"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(content)
            metadata = {"task_id": "TEST", "topology": "T4", "policy": policy}
            (root / "manifest.json").write_text(json.dumps({
                **metadata, "offline": False, "task_sha256": task_sha256(task)}), encoding="utf-8")
            path.write_text(json.dumps({
                **metadata, "mode": "paid_candidate_review", "stage_status": "frozen", "contract_frozen": True,
                "imported_candidate": candidate, "candidate_sha256": contract_payload_hash(candidate),
                "review_candidate_sha256": digest,
                "binding": {"path": "deliverables/implementation_contract.json", "frozen": True, "valid": True, "sha256": digest},
                "trace": [{"role": "reviewer", "model_requests": 1, "content": '{"consistent":true,"conflicts":[]}'}],
            }), encoding="utf-8")
            reviewed = load_reviewed_contract(path, task, "T4")
            artifact.write_bytes(content + b" ")
            with self.assertRaisesRegex(ValueError, "哈希不一致"):
                load_reviewed_contract(path, task, "T4")
            artifact.write_bytes(content)
            with self.assertRaisesRegex(ValueError, "拓扑不一致"):
                load_reviewed_contract(path, task, "T3")

            async def stop_at_dispatch(runner, prompt, max_rounds):
                self.assertEqual(runner.implementation_contract_binding["sha256"], digest)
                self.assertEqual(runner.tool_registry.active_implementation_contract_sha256, digest)
                self.assertEqual(runner.trace, [])
                raise RuntimeError("offline dispatch reached")

            class UnusedClient:
                model = "deepseek-flash"

            execution = root / "execution"
            execution.mkdir()
            registry = ToolRegistry(ToolConfig(enabled=True, workspace_root=execution,
                                               output_directory="deliverables", max_output_chars=20000))
            with patch.object(AgentNetworkRunner, "_run_manager", stop_at_dispatch):
                with self.assertRaisesRegex(RuntimeError, "offline dispatch reached"):
                    await run_one(task=task, topology_id="T4", repeat_index=0, rounds=2,
                                  max_concurrency=1, model_client=UnusedClient(), tool_registry=registry,
                                  reviewed_contract=reviewed, trajectory_workspace=execution)
            installed, = execution.glob("attempts/*/workspace/deliverables/implementation_contract.json")
            self.assertEqual(installed.read_bytes(), content)
            self.assertEqual(artifact.read_bytes(), content)

    def test_protected_outcome_cannot_change_with_same_fixture_and_references(self):
        before = success_fixture()
        after = json.loads(json.dumps(before))
        after["behavior_rules"][0]["then"]["exit_code"] = 9
        with self.assertRaisesRegex(ImplementationContractError, "预期结果"):
            validate_group_invariants(before, after, {"protected_case_indices": [0]})

    async def test_imported_candidate_preflight_and_review_use_same_gate(self):
        class ReviewerOnly:
            def __init__(self):
                self.calls = 0

            async def complete_json(self, messages):
                self.calls += 1
                assert "冻结前契约一致性检查" in messages[-1]["content"]
                return ModelReply(content='{"consistent":true,"conflicts":[]}', model_requests=0)

        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True}
        candidate = success_fixture()
        client = ReviewerOnly()
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            result = await validate_stage(task, root / "preflight", client, topology="T4", offline=True,
                                          imported=(candidate, {}))
            self.assertEqual(result["stage_status"], "ready_for_review")
            self.assertFalse(result["contract_frozen"])
            self.assertEqual(client.calls, 0)
            result = await validate_stage(task, root / "review", client, topology="T4", offline=False,
                                          imported=(candidate, {}))
            self.assertTrue(result["contract_frozen"], result.get("error"))
            self.assertEqual(client.calls, 1)
            self.assertEqual([entry["role"] for entry in result["trace"]], ["reviewer"])
            del candidate["acceptance_cases"][0]["fixture"]
            for offline in (True, False):
                result = await validate_stage(task, root / str(offline), client, topology="T4",
                                              offline=offline, imported=(candidate, {}))
                self.assertEqual(result["stage_status"], "static_blocked")
                self.assertIn("fixture", result["error"])
                self.assertEqual(client.calls, 1)

    def test_summary_preserves_judge_score_and_does_not_double_deduct_on_rebuild(self):
        payload = success_fixture()
        del payload["decisions"][0]["subject"]
        run = {"task": {"context": {}}, "trajectories": [{"task_id": "TEST", "trajectory_id": "TEST-T4-r0",
            "metadata": {"topology_id": "T4", "repeat_index": 0,
                         "contract_quality": quality_assessment(contract_quality_findings(payload))}}],
            "evaluations": [{"trajectory_id": "TEST-T4-r0", "global_score": 4.4,
                "metadata": {"final_answer_score": 4.4, "final_answer_dimension_scores": {"correctness": 4.4}}}]}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            (root / "evaluations").mkdir()
            source = root / "evaluations" / "TEST.json"
            source.write_text(json.dumps(run), encoding="utf-8")
            before = source.read_bytes()
            write_summary(root)
            first = (root / "summary.csv").read_bytes()
            write_summary(root)
            self.assertEqual(first, (root / "summary.csv").read_bytes())
            self.assertEqual(before, source.read_bytes())
            with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(float(row["final_answer_score"]), 4.4)
            self.assertEqual(float(row["qualification_score"]), 4.35)
            self.assertEqual(float(row["contract_quality_deduction"]), 0.05)

    def test_soft_documentation_is_reported_without_weakening_executable_fields(self):
        payload = success_fixture()
        del payload["decisions"][0]["subject"]
        del payload["acceptance_cases"][0]["given"]
        payload["decisions"][0]["rationale"] = {"bad": "type"}
        self.assertEqual(diagnose_contract_candidate(payload), [])
        normalize_contract(payload)
        findings = contract_quality_findings(payload)
        self.assertAlmostEqual(quality_assessment(findings)["deduction"], 0.15)
        self.assertEqual(quality_assessment(findings * 3)["deduction"], 0.15)
        del payload["acceptance_cases"][0]["when"]
        self.assertTrue(diagnose_contract_candidate(payload))
        with self.assertRaises(ImplementationContractError):
            normalize_contract(payload)

    def test_absent_rationale_is_not_a_penalty_and_deduction_is_capped(self):
        payload = success_fixture()
        del payload["decisions"][0]["rationale"]
        self.assertEqual(quality_assessment(contract_quality_findings(payload))["deduction"], 0)
        payload["decisions"] *= 10
        for row in payload["decisions"]:
            row.pop("subject", None)
        self.assertEqual(quality_assessment(contract_quality_findings(payload))["deduction"], 0.2)

    def test_quality_penalty_uses_actual_threshold_and_never_bypasses_core_gate(self):
        payload = success_fixture()
        del payload["decisions"][0]["subject"]
        assessment = quality_assessment(contract_quality_findings(payload))
        trajectory = {"metadata": {"contract_quality": assessment}}
        score, passed, meta = apply_task_policy_qualification(4.4, True, task_context={}, trajectory=trajectory)
        self.assertAlmostEqual(score, 4.35)
        self.assertTrue(passed)
        self.assertEqual(meta["pre_quality_qualification_score"], 4.4)
        score, passed, _ = apply_task_policy_qualification(4.03, True, task_context={}, trajectory=trajectory)
        self.assertFalse(passed)
        self.assertAlmostEqual(score, 3.98)
        self.assertTrue(apply_task_policy_qualification(3.6, True, task_context={}, trajectory=trajectory, threshold=3.5)[1])
        del payload["acceptance_cases"][0]["given"]
        trajectory["metadata"]["contract_quality"] = quality_assessment(contract_quality_findings(payload))
        score, passed, _ = apply_task_policy_qualification(4.1, True, task_context={}, trajectory=trajectory)
        self.assertEqual(score, 4.0)
        self.assertTrue(passed)
        trajectory["metadata"]["delivery_validation_passed"] = False
        score, passed, _ = apply_task_policy_qualification(4.9, True, task_context={}, trajectory=trajectory)
        self.assertEqual(score, 0)
        self.assertFalse(passed)

    def test_repair_groups_follow_dependencies_not_error_count(self):
        payload = success_fixture()
        payload["decisions"].append({"id": "D2", "subject": "另一独立功能", "requirement": "另一分支"})
        payload["behavior_rules"][1]["decision_ids"] = ["D2"]
        payload["behavior_rules"][0]["then"] = {}
        payload["behavior_rules"][1]["then"] = {}
        groups = build_repair_groups(payload)
        self.assertEqual(len(groups), 2)
        # The first and third AC share R1; that dependency stays in one group.
        r1 = next(g for g in groups if "R1" in g["resources"])
        self.assertIn("AC1", r1["resources"])
        self.assertIn("AC3", r1["resources"])
        self.assertNotIn("R2", r1["resources"])
        connected = {"kind": "result_conflict", "rule_ids": ["R1", "R2"], "paths": []}
        self.assertEqual(len(build_repair_groups(payload, [*diagnose_contract_candidate(payload), connected])), 1)

    def test_group_preserves_core_requirement_and_previously_passing_inputs(self):
        baseline = success_fixture()
        baseline["behavior_rules"].append({"id": "R3", "decision_ids": ["D1"],
            "when": {"input.format": "yaml", "input.version": 1, "input.host": "blocked"},
            "then": {"exit_code": 2}, "overrides": []})
        group = build_repair_groups(baseline)[0]
        self.assertIn(0, group["protected_case_indices"])
        changed = json.loads(json.dumps(baseline))
        changed["decisions"][0]["requirement"] = "删除原要求"
        with self.assertRaisesRegex(ImplementationContractError, "核心requirement"):
            validate_group_invariants(baseline, changed, group)
        changed = json.loads(json.dumps(baseline))
        changed["acceptance_cases"][0]["fixture"]["input"]["host"] = "changed"
        with self.assertRaisesRegex(ImplementationContractError, "已通过夹具"):
            validate_group_invariants(baseline, changed, group)
        changed = json.loads(json.dumps(baseline))
        changed["behavior_rules"][0]["when"]["input.host"] = "db.local"
        with self.assertRaisesRegex(ImplementationContractError, "退化"):
            validate_group_invariants(baseline, changed, group)

    def test_broken_snapshot_checks_are_not_locked_as_previously_passed(self):
        baseline = success_fixture()
        baseline["acceptance_cases"][0]["checks"][0]["after"] = "input_before"
        group = build_repair_groups(baseline)[0]
        self.assertNotIn(0, group["protected_case_indices"])
        fixed = json.loads(json.dumps(baseline))
        fixed["acceptance_cases"][0]["checks"][0]["after"] = "input_after"
        validate_group_invariants(baseline, fixed, group)

    def test_ledger_distinguishes_resolution_regression_and_exposure(self):
        initial = [{"kind": "invalid_predicate", "rule_id": "R1", "paths": ["/behavior_rules/0/when"]}]
        self.assertEqual(ledger_snapshot(initial, [])[0]["status"], "resolved")
        self.assertEqual(ledger_snapshot(initial, initial, [])[0]["status"], "regressed")
        revealed = {"kind": "fixture_evaluation", "rule_id": "R1", "case_id": "AC1", "paths": ["/acceptance_cases/0/fixture"]}
        rows = ledger_snapshot(initial, [revealed])
        self.assertEqual({r["status"] for r in rows}, {"resolved", "newly_exposed"})
        group = {"resources": ["R1"], "paths": []}
        self.assertEqual(group_pending_issues({}, group, [revealed]), [revealed])

    async def test_soft_findings_survive_freezing_and_are_saved_in_stage_report(self):
        class SoftClient(FixtureClient):
            async def complete_json(self, messages):
                reply = await super().complete_json(messages)
                value = json.loads(reply.content)
                if "decisions" in value:
                    del value["decisions"][0]["subject"]
                return ModelReply(content=json.dumps(value), model_requests=0)
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            result = await validate_stage(task, Path(directory), LimitedClient(SoftClient(), 8), topology="T4", offline=True)
            self.assertTrue(result["contract_frozen"], result.get("error"))
            self.assertEqual(result["contract_quality"]["deduction"], 0.05)
            saved = json.loads((Path(directory) / "stage_report.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["contract_quality"], result["contract_quality"])


if __name__ == "__main__":
    unittest.main()
