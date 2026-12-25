from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from agent_tools import ToolConfig, ToolRegistry
from agent_system import Role, create_agent_network
from delivery_profiles import resolve_logical_deliverables
from functional_aliases import resolve_functional_aliases
from implementation_contract import (
    IMPLEMENTATION_CONTRACT_LOGICAL_ID,
    ImplementationContractError,
    canonical_contract_json,
    contract_artifact_text,
    contract_prompt,
    contract_rule_stage_diagnostics,
    extract_contract,
    extract_staged_field_patch,
    normalize_contract,
    validate_contract_revision,
    require_behavior_contract,
    contract_payload_hash,
    contract_patch_paths,
    apply_contract_patch,
    apply_decision_coverage_patch,
    apply_final_rule_patch,
    diagnose_contract_candidate,
    guard_contract_patch,
    contract_recovery_kind,
)
from run_agent_network import AgentNetworkRunner, AgentOutput, ModelReply, OpenAICompatibleClient
from policy_registry import FINAL_REMEDIATION_MAX_CYCLES, load_current_policy
from replay_contract_history import remove_disjoint_overrides, raw_payload
from validate_contract_stage import validate_stage, FixtureClient, LimitedClient, success_fixture, load_candidate, task_sha256
from contract_facts import evaluate, evaluate_case, verify_checks
from contract_repair import validate_condition_narrowing


def sample_contract() -> dict:
    return {
        "objective": "把旧输入转换为新输出",
        "decisions": [
            {
                "id": "D1",
                "subject": "字段映射",
                "requirement": "debug 必须映射到 service.debug",
                "rationale": "统一实现和测试路径",
            }
        ],
        "acceptance_cases": [
            {
                "id": "AC1",
                "decision_ids": ["D1"],
                "given": "debug=yes",
                "when": "执行迁移",
                "then": "service.debug 为 true",
            }
        ],
        "invariants": ["不得覆盖原输入"],
        "unresolved": [],
    }


def sample_review_conflict() -> dict:
    return {
        "status": "confirmed", "ids": ["D1", "AC1"],
        "quotes": ["debug 必须映射到 service.debug", "service.debug 为 true"],
        "scenario": "同一有效输入，输出不存在",
        "dimension": "exit_code",
        "outcomes": [{"id": "D1", "expected": "结果甲", "value": 0}, {"id": "AC1", "expected": "结果乙", "value": 2}],
        "reason": "模拟需澄清的互斥结果",
    }


def structured_contract() -> dict:
    payload = sample_contract()
    payload["behavior_rules"] = [{
        "id": "R1", "decision_ids": ["D1"], "when": {"input.debug": "yes"},
        "then": {"output.service.debug": True}, "overrides": [],
    }]
    payload["acceptance_cases"] = [{
        "id": "AC1", "rule_ids": ["R1"], "given": "debug=yes", "when": "执行迁移",
    }]
    return payload


def runtime_contract() -> dict:
    payload = structured_contract()
    payload["behavior_rules"][0]["then"]["output.echo_debug"] = {"$op": "copy", "path": "input.debug"}
    payload["acceptance_cases"][0]["fixture"] = {"input": {"debug": "yes"}}
    payload["behavior_rules"][0]["when"] = {"input.debug": {"$type": "string"}}
    payload["acceptance_cases"].append({"id": "AC2", "rule_ids": ["R1"], "given": "第二输入", "when": "迁移",
                                         "fixture": {"input": {"debug": "no"}}})
    return payload


class ImplementationContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_staged_rules_rebuild_constant_results_before_requesting_fixtures(self) -> None:
        task = {"task_id": "TEST",
                "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        corrected = success_fixture()
        cases = corrected.pop("acceptance_cases")
        draft = json.loads(json.dumps(corrected))
        draft["behavior_rules"][0]["then"]["output.host"] = {"$op": "literal", "value": "db.local"}
        draft["behavior_rules"][1]["then"]["output.host"] = {
            "$op": "object", "fields": {"host": {"$op": "literal", "value": "db.local"}},
        }
        self.assertEqual([issue["kind"] for issue in contract_rule_stage_diagnostics(draft)],
                         ["missing_input_dependent_behavior"])
        self.assertEqual(contract_rule_stage_diagnostics(corrected), [])
        replies = iter((draft, corrected, {"acceptance_cases": cases},
                        {"consistent": True, "conflicts": [], "observations": []}))
        prompts = []

        async def complete_json(messages):
            prompts.append(messages[-1]["content"])
            return ModelReply(content=json.dumps(next(replies)), model_requests=0)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            report = await validate_stage(task, root, SimpleNamespace(complete_json=complete_json),
                                          topology="T4", offline=True)
            self.assertTrue(report["contract_frozen"], report.get("error"))
            self.assertIn("【业务规则重建】", prompts[1])
            self.assertIn("【验收夹具阶段】", prompts[2])
            repair = report["repair_history"][0]
            self.assertEqual(repair["repair_mode"], "behavior_rebuild")
            self.assertEqual(repair["base_sha256"], contract_payload_hash(draft))
            self.assertEqual(repair["candidate_sha256"], contract_payload_hash(corrected))
            (root / "manifest.json").write_text(json.dumps({
                "task_id": "TEST", "topology": "T4", "policy": report["policy"], "task_sha256": task_sha256(task),
            }), encoding="utf-8")
            restored, _ = load_candidate(root / "stage_report.json", task, "T4")
        self.assertEqual(restored, corrected)

    async def test_staged_object_syntax_repairs_without_extra_model_request_and_replays(self) -> None:
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        draft = success_fixture()
        cases = draft.pop("acceptance_cases")
        for rule in draft["behavior_rules"]:
            rule["then"]["output"] = {"version": 2, "host": {"$op": "copy", "path": "input.host"}}
            del rule["then"]["output.version"], rule["then"]["output.host"]
        replies = iter((draft, {"acceptance_cases": cases}, {"consistent": True, "conflicts": [], "observations": []}))
        client = SimpleNamespace()

        async def complete_json(messages):
            return ModelReply(content=json.dumps(next(replies)), model_requests=0)

        client.complete_json = complete_json
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            result = await validate_stage(task, root, LimitedClient(client, 3), topology="T4", offline=True)
            self.assertTrue(result["contract_frozen"], result.get("error"))
            self.assertEqual(result["stage_calls_attempted"], 3)
            self.assertEqual(result["repair_history"][0]["repair_mode"], "object_syntax")
            self.assertEqual(result["repair_history"][0]["allowed_paths"], ["/behavior_rules/0/then", "/behavior_rules/1/then"])
            (root / "manifest.json").write_text(json.dumps({"task_id": "TEST", "topology": "T4",
                "policy": result["policy"], "task_sha256": task_sha256(task)}), encoding="utf-8")
            restored, _ = load_candidate(root / "stage_report.json", task, "T4")
        self.assertEqual(contract_rule_stage_diagnostics(restored), [])
        self.assertEqual(restored["behavior_rules"][0]["then"]["output"]["fields"], draft["behavior_rules"][0]["then"]["output"])

    async def test_staged_unresolved_patch_requires_related_rule_change_and_reviewer(self) -> None:
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        draft = success_fixture()
        fixtures = draft.pop("acceptance_cases")
        item = "R1 需要根据实际缺失情况处理 input.extra"
        draft["unresolved"] = [item]
        old_then = draft["behavior_rules"][0]["then"]
        old_then["output.extra"] = {"$op": "copy", "path": "input.extra"}
        fixed_then = {**old_then, "output.extra": {"$op": "default", "path": "input.extra", "value": 0}}
        clear = {"op": "set", "path": "/unresolved", "value": []}
        rule_edit = {"op": "set", "path": "/behavior_rules/0/then", "value": fixed_then}
        digest = contract_payload_hash(draft)
        scope = ["/unresolved", "/behavior_rules/0/then"]
        with self.assertRaisesRegex(ImplementationContractError, "同一补丁"):
            apply_contract_patch(draft, {"base_sha256": digest, "edits": [clear]}, scope, resolve_items=[item])
        with self.assertRaisesRegex(ImplementationContractError, "其他事项"):
            apply_contract_patch({**draft, "unresolved": [item, "无关事项"]}, {
                "base_sha256": contract_payload_hash({**draft, "unresolved": [item, "无关事项"]}),
                "edits": [clear, rule_edit],
            }, scope, resolve_items=[item])
        patch = {"base_sha256": digest, "edits": [clear, rule_edit]}
        responses = iter((draft, patch, {"acceptance_cases": fixtures},
                          {"consistent": True, "conflicts": [], "resolved_items_confirmed": True}))
        requests = []

        async def complete_json(messages):
            requests.append(messages[-1]["content"])
            return ModelReply(content=json.dumps(next(responses)), model_requests=0)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            report = await validate_stage(task, Path(folder), SimpleNamespace(complete_json=complete_json),
                                          topology="T4", offline=True)
        self.assertTrue(report["contract_frozen"], report.get("error"))
        self.assertEqual(report["repair_history"][0]["repair_mode"], "unresolved_patch")
        self.assertIn(item, requests[-1])

    def test_field_patch_recovery_only_removes_short_closing_suffix(self) -> None:
        source = '{"base_sha256":"digest","edits":[{"value":"literal ]}","path":"/behavior_rules/0/when","op":"set"}]}'
        expected = json.loads(source)
        self.assertEqual(extract_staged_field_patch(source + "]}"), (expected, 2))
        self.assertEqual(extract_staged_field_patch(source), (expected, 0))
        rejected = (
            source + ',"unresolved":[]}',
            source + '{}',
            source + ']}]}',
            source[:-2],
            '{"base_sha256":"digest","base_sha256":"other","edits":[]}]}',
            '{"base_sha256":"digest","edits":[{"value":1e999}]}]}',
            '{"objective":"draft","unresolved":[]}]}',
        )
        for response in rejected:
            with self.subTest(response=response), self.assertRaises(ImplementationContractError):
                extract_staged_field_patch(response)

    async def test_staged_final_patch_combines_read_safety_and_decision_coverage(self) -> None:
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        draft = success_fixture()
        fixtures = draft.pop("acceptance_cases")
        valid_when = dict(draft["behavior_rules"][0]["when"])
        del draft["behavior_rules"][0]["when"]["input.host"]
        draft["decisions"].append({"id": "D2", "requirement": "unknown格式返回退出码2"})
        draft_issues = contract_rule_stage_diagnostics(draft)
        self.assertEqual({issue["kind"] for issue in draft_issues}, {"unsafe_operation", "unlinked_decision"})
        patch = {"base_sha256": contract_payload_hash(draft), "edits": [
            {"op": "set", "path": "/behavior_rules/0/when", "value": valid_when},
        ], "links": {}, "new_rules": [{"id": "R3", "decision_ids": ["D2"],
            "when": {"input.format": "unknown"}, "then": {"exit_code": 2}, "overrides": []}]}
        allowed = ["/behavior_rules/0/when", "/behavior_rules/0/then"]
        with self.assertRaises(ImplementationContractError):
            apply_final_rule_patch(draft, {**patch, "base_sha256": "wrong"}, allowed, {"D2"})
        with self.assertRaises(ImplementationContractError):
            apply_final_rule_patch(draft, {**patch, "edits": [
                {"op": "set", "path": "/behavior_rules/1/when", "value": valid_when},
            ]}, allowed, {"D2"})
        fixtures.append({"id": "AC4", "when": "迁移", "rule_ids": ["R3"], "fixture": {"input": {"format": "unknown"}}})
        review = {"consistent": True, "conflicts": [], "coverage_results": [{
            "decision_id": "D2", "status": "covered", "reason": "未知格式退出2",
            "evidence": [{"rule_id": "R3", "case_id": "AC4", "fact_path": "exit_code"}],
        }]}
        responses = iter((draft, patch, {"acceptance_cases": fixtures}, review))
        requests = []

        async def complete_json(messages):
            requests.append(messages[-1]["content"])
            return ModelReply(content=json.dumps(next(responses)), model_requests=0)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            result = await validate_stage(task, Path(folder), SimpleNamespace(complete_json=complete_json),
                                          topology="T4", offline=True)
        self.assertTrue(result["contract_frozen"], result.get("error"))
        self.assertEqual(result["repair_history"][0]["repair_mode"], "final_patch")
        self.assertEqual(result["repair_history"][0]["allowed_paths"], sorted(allowed))
        self.assertIn("【少量剩余规则合并修复】", requests[1])
        self.assertIn("【补齐决策的覆盖审查】", requests[-1])

    async def test_staged_shared_condition_repairs_four_branches_in_one_patch(self) -> None:
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        draft = success_fixture()
        fixtures = draft.pop("acceptance_cases")
        draft["behavior_rules"].append({"id": "R3", "decision_ids": ["D1"],
            "when": {"input.format": "legacy", "input.extra": {"$present": True, "$not": {"$type": "string"}}},
            "then": {"exit_code": 2}, "overrides": []})
        fixtures.append({"id": "AC4", "when": "拒绝异常字段", "rule_ids": ["R3"],
                         "fixture": {"input": {"format": "legacy", "extra": None}}})
        edits = []
        for index in range(4, 8):
            rule_id = f"R{index}"
            conditions = {"input.format": "legacy", "input.variant": index}
            draft["behavior_rules"].append({"id": rule_id, "decision_ids": ["D1"], "when": conditions,
                                             "then": {"exit_code": 0}, "overrides": []})
            edits.append({"op": "set", "path": f"/behavior_rules/{index-1}/when",
                          "value": {**conditions, "input.extra": {"$or": [{"$present": False}, {"$type": "string"}]}}})
            fixtures.append({"id": f"AC{index+1}", "when": "迁移", "rule_ids": [rule_id],
                             "fixture": {"input": {"format": "legacy", "variant": index}}})
        digest = contract_payload_hash(draft)
        broadened = {**edits[0], "value": {"input.variant": 4}}
        broad_patch = {"base_sha256": digest, "edits": [broadened]}
        broad_candidate = apply_contract_patch(draft, broad_patch, [broadened["path"]])
        with self.assertRaisesRegex(ImplementationContractError, "不得放宽"):
            validate_condition_narrowing(draft, broad_candidate, [broadened])
        replies = iter((draft, {"base_sha256": digest, "edits": edits}, {"acceptance_cases": fixtures},
                        {"consistent": True, "conflicts": [], "observations": []}))
        calls = []

        async def complete_json(messages):
            calls.append(messages[-1]["content"])
            return ModelReply(content=json.dumps(next(replies)), model_requests=0)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            result = await validate_stage(task, Path(folder), SimpleNamespace(complete_json=complete_json),
                                          topology="T4", offline=True)
        self.assertTrue(result["contract_frozen"], result.get("error"))
        first = result["repair_history"][0]
        self.assertEqual(first["repair_mode"], "condition_patch")
        self.assertEqual(set(first["allowed_paths"]), {edit["path"] for edit in edits})
        self.assertEqual(first["outcome"], "candidate_staged")
        self.assertIn("【共同前提补丁】", calls[1])

    async def test_staged_rule_fix_keeps_preexisting_unlinked_decision_visible(self) -> None:
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        valid = success_fixture()
        fixtures = valid.pop("acceptance_cases")
        valid["decisions"].append({"id": "D2", "requirement": "R1 的 YAML 转换保留实际 host"})
        malformed = json.loads(json.dumps(valid))
        malformed["behavior_rules"][0]["when"]["input.host"] = {"$type": "bool"}
        original = contract_rule_stage_diagnostics(malformed)
        self.assertEqual({i["kind"] for i in original}, {"invalid_predicate", "unlinked_decision"})
        syntax_patch = {"base_sha256": contract_payload_hash(malformed), "edits": [
            {"op": "set", "path": "/behavior_rules/0/when", "value": valid["behavior_rules"][0]["when"]},
        ]}
        repaired = apply_contract_patch(malformed, syntax_patch, ["/behavior_rules/0/when"])
        guard_contract_patch(malformed, repaired, diagnose=contract_rule_stage_diagnostics)
        self.assertEqual([i["decision_id"] for i in contract_rule_stage_diagnostics(repaired)], ["D2"])
        coverage_patch = {"base_sha256": contract_payload_hash(repaired), "links": {"R1": ["D2"]}, "new_rules": []}
        covered = apply_decision_coverage_patch(repaired, coverage_patch, {"D2"})
        self.assertEqual(contract_rule_stage_diagnostics(covered), [])
        self.assertEqual(covered["behavior_rules"][0]["then"], repaired["behavior_rules"][0]["then"])
        self.assertEqual(covered["behavior_rules"][0]["decision_ids"], ["D1", "D2"])
        moved_gap = json.loads(json.dumps(repaired))
        moved_gap["behavior_rules"][0]["decision_ids"] = ["D2"]
        moved_gap["behavior_rules"][1]["decision_ids"] = ["D2"]
        with self.assertRaisesRegex(ImplementationContractError, "D1"):
            guard_contract_patch(repaired, moved_gap, diagnose=contract_rule_stage_diagnostics)

        replies = iter((malformed, syntax_patch, coverage_patch, {"acceptance_cases": fixtures},
                        {"consistent": True, "conflicts": [], "observations": [], "coverage_results": [{
                            "decision_id": "D2", "status": "covered", "reason": "转换夹具保留其实际host",
                            "evidence": [{"rule_id": "R1", "case_id": "AC1", "fact_path": "output.host"}],
                        }]}))
        requests = []

        async def complete_json(messages):
            requests.append(messages[-1]["content"])
            return ModelReply(content=json.dumps(next(replies)), model_requests=0)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            result = await validate_stage(task, Path(directory), SimpleNamespace(complete_json=complete_json),
                                          topology="T3", offline=True)
        self.assertTrue(result["contract_frozen"], result.get("error"))
        self.assertIn("【决策覆盖修复】", requests[2])
        self.assertIn("【补齐决策的覆盖审查】", requests[4])
        self.assertIn("D2", requests[4])

    def test_decision_coverage_allows_multiple_branches_before_evidence_review(self) -> None:
        initial = success_fixture()
        cases = initial.pop("acceptance_cases")
        initial["decisions"].append({"id": "D2", "requirement": "缺失计数补1；显式null与字符串分别报错"})
        missing = {"D2"}
        new_rules = [
            {"id": f"R{i}", "decision_ids": ["D2"],
             "when": {"input.format": "legacy", "input.count": predicate},
             "then": expected, "overrides": []}
            for i, predicate, expected in (
                (3, {"$present": False}, {"exit_code": 0, "output.count": {"$op": "default", "path": "input.count", "value": 1}}),
                (4, {"$type": "null"}, {"exit_code": 2, "output.error": "null_count"}),
                (5, {"$type": "string"}, {"exit_code": 2, "output.error": "invalid_count"}),
            )
        ]
        patch = {"base_sha256": contract_payload_hash(initial), "links": {}, "new_rules": new_rules}
        proposed = apply_decision_coverage_patch(initial, patch, missing)
        guard_contract_patch(initial, proposed, diagnose=contract_rule_stage_diagnostics)
        self.assertEqual(proposed["behavior_rules"][:2], initial["behavior_rules"])
        with self.assertRaisesRegex(ImplementationContractError, "最多新增"):
            apply_decision_coverage_patch(initial, {**patch, "new_rules": new_rules * 3}, missing)
        cases += [
            {"id": f"AC{i+1}", "when": "执行", "rule_ids": [f"R{i}"], "fixture": {"input": entry}}
            for i, entry in ((3, {"format": "legacy"}), (4, {"format": "legacy", "count": None}),
                             (5, {"format": "legacy", "count": "bad"}))
        ]
        contract = normalize_contract({**proposed, "acceptance_cases": cases})
        review = {"consistent": True, "conflicts": [], "coverage_results": [{
            "decision_id": "D2", "status": "covered", "reason": "三个夹具分别验证缺失、null 和字符串",
            "evidence": [
                {"rule_id": "R3", "case_id": "AC4", "fact_path": "output.count"},
                {"rule_id": "R4", "case_id": "AC5", "fact_path": "output.error"},
                {"rule_id": "R5", "case_id": "AC6", "fact_path": "output.error"},
            ],
        }]}
        AgentNetworkRunner._validate_contract_review(json.dumps(review), contract, coverage_decisions=["D2"])
        with self.assertRaisesRegex(ValueError, "逐项核对"):
            AgentNetworkRunner._validate_contract_review(
                '{"consistent":true,"conflicts":[],"resolved_items_confirmed":true}', contract, coverage_decisions=["D2"],
            )
        review["coverage_results"][0]["evidence"][0]["fact_path"] = "output.invented"
        with self.assertRaisesRegex(ValueError, "未绑定夹具"):
            AgentNetworkRunner._validate_contract_review(json.dumps(review), contract, coverage_decisions=["D2"])
        review["coverage_results"][0]["status"] = "missing"
        review["coverage_results"][0]["reason"] = "缺失分支没有可用证据"
        with self.assertRaisesRegex(ImplementationContractError, "缺少实质覆盖"):
            AgentNetworkRunner._validate_contract_review(json.dumps(review), contract, coverage_decisions=["D2"])

    async def test_staged_semantic_repair_handles_overlapping_branches(self) -> None:
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        for rule_count, mode in ((2, "patch"), (5, "rebuild")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
                fixed = success_fixture()
                fixtures = fixed.pop("acceptance_cases")
                for n in range(3, 3 + rule_count):
                    fixture = {"input": {"format": f"variant-{n}", "version": 2, "host": "test"}}
                    fixed["behavior_rules"].append({"id": f"R{n}", "decision_ids": ["D1"],
                        "when": {"input.format": f"variant-{n}"}, "then": {"exit_code": n}, "overrides": []})
                    fixtures.append({"id": f"AC{n + 1}", "rule_ids": [f"R{n}"], "when": "验证",
                                     "fixture": fixture})
                draft = json.loads(json.dumps(fixed))
                for rule in draft["behavior_rules"][2:]:
                    rule["when"] = draft["behavior_rules"][1]["when"]
                response = fixed if mode == "rebuild" else {"base_sha256": contract_payload_hash(draft),
                    "edits": [{"op": "set", "path": f"/behavior_rules/{index}/when", "value": row["when"]}
                              for index, row in enumerate(fixed["behavior_rules"]) if index >= 2]}
                replies = iter((draft, response, {"acceptance_cases": fixtures},
                                {"consistent": True, "conflicts": [], "observations": []}))
                messages = []

                async def complete_json(request):
                    messages.append(request[-1]["content"])
                    return ModelReply(content=json.dumps(next(replies)), model_requests=0)

                result = await validate_stage(task, Path(directory), SimpleNamespace(complete_json=complete_json),
                                              topology="T4", offline=True)
                self.assertTrue(result["contract_frozen"], result.get("error"))
                repair = result["repair_history"][0]
                self.assertEqual(repair["repair_mode"], mode)
                self.assertGreaterEqual(len(repair["targets"]), 2)
                self.assertNotIn("/behavior_rules/0/when", repair["allowed_paths"])
                self.assertEqual(len(messages), 4)
                self.assertIn("程序复现的共同命中输入和不同结果", messages[1])
                self.assertIn('"format":"json"', messages[1])

    async def test_staged_contract_rejects_out_of_scope_edits_before_freezing(self) -> None:
        task = {"prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        payload = success_fixture()
        cases = payload.pop("acceptance_cases")
        for topology in ("T3", "T4"):
            with self.subTest(topology=topology), tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
                draft = json.loads(json.dumps(payload))
                draft["behavior_rules"][0]["when"]["input.host"] = {"$type": "str"}
                digest = contract_payload_hash(draft)
                fixed_when = payload["behavior_rules"][0]["when"]

                def patch(path, value):
                    return {"base_sha256": digest, "edits": [{"op": "set", "path": path, "value": value}]}

                network = create_agent_network(topology, run_id="staged-contract")
                plan = resolve_functional_aliases(task["prompt"], network, required=True).to_dict()
                plan["logical_deliverables"] = list(resolve_logical_deliverables(task, plan))
                registry = ToolRegistry(ToolConfig(enabled=True, workspace_root=Path(directory),
                                                  python_workspace_root=Path(directory), output_directory="deliverables"))
                registry.configure_logical_deliverables(plan["logical_deliverables"])
                responses = iter((draft, patch("/behavior_rules/1/when", {}),
                                  patch("/behavior_rules/0/when", fixed_when),
                                  {"acceptance_cases": cases, "behavior_rules": []},
                                  {"acceptance_cases": cases},
                                  {"consistent": True, "conflicts": [], "observations": []}))
                requests = []

                async def complete_json(messages):
                    requests.append(messages[-1]["content"])
                    body = json.dumps(next(responses), ensure_ascii=False)
                    return ModelReply(content=body + ("]}" if len(requests) in (2, 3) else ""), model_requests=0)

                runner = AgentNetworkRunner(network, SimpleNamespace(complete_json=complete_json),
                    tool_registry=registry, functional_alias_plan=plan, staged_contract_generation=True)
                planner_id = network.agents_by_role(Role.PLANNER)[0].agent_id
                initial = await runner._call_agent(planner_id, task["prompt"], (), 1)
                await runner._ensure_implementation_contract(task["prompt"], {planner_id: initial}, round_index=1)
                self.assertIn("【规则草案】", requests[0])
                self.assertNotIn('"acceptance_cases"', requests[0])
                self.assertTrue(all(digest in request for request in requests[1:3]))
                self.assertIn("【验收夹具阶段】", requests[3])
                self.assertIn("【冻结前契约一致性检查】", requests[5])
                self.assertEqual([row["outcome"] for row in runner.contract_repair_history], [
                    "rejected", "candidate_staged", "preflight_passed", "rejected", "preflight_passed",
                ])
                self.assertEqual(runner.contract_repair_history[0]["allowed_paths"], ["/behavior_rules/0/when"])
                self.assertIn("未授权", runner.contract_repair_history[0]["error"])
                self.assertEqual([row["trailing_json_closers_removed"] for row in runner.contract_repair_history[:2]], [2, 2])
                expected = normalize_contract({**payload, "acceptance_cases": cases})
                self.assertEqual(runner.implementation_contract, expected)
                self.assertEqual(contract_rule_stage_diagnostics(payload), [])
                self.assertIsNotNone(runner.implementation_contract_binding)

    def test_rule_stage_keeps_predicate_and_result_errors_independent(self) -> None:
        payload = success_fixture()
        del payload["acceptance_cases"]
        valid_when = payload["behavior_rules"][0]["when"]
        draft = json.loads(json.dumps(payload))
        rule = draft["behavior_rules"][0]
        rule["when"]["input.host"] = {"$type": "present"}
        rule["then"] = {"$literal": {"version": 2}}
        issues = contract_rule_stage_diagnostics(draft)
        self.assertEqual([i["kind"] for i in issues], ["invalid_predicate", "invalid_expression"])

        fixed_when = apply_contract_patch(draft, {
            "base_sha256": contract_payload_hash(draft),
            "edits": [{"op": "set", "path": "/behavior_rules/0/when", "value": valid_when}],
        }, ["/behavior_rules/0/when"])
        guard_contract_patch(draft, fixed_when, diagnose=contract_rule_stage_diagnostics, targets=issues)
        self.assertEqual(contract_rule_stage_diagnostics(fixed_when), [issues[1]])
        with self.assertRaises(ImplementationContractError):
            normalize_contract({**fixed_when, "acceptance_cases": success_fixture()["acceptance_cases"]})

        payload["behavior_rules"][0]["then"]["output.$schema"] = "example"
        self.assertEqual(contract_rule_stage_diagnostics(payload), [])

    def test_offline_replay_never_removes_overlapping_predicate_override(self) -> None:
        original = runtime_contract()
        original["behavior_rules"].append({"id": "R2", "decision_ids": ["D1"],
            "when": {"input.debug": "yes"}, "then": {"output.service.debug": False}, "overrides": ["R1"]})
        after, changes = remove_disjoint_overrides(original)
        self.assertEqual(changes, [])
        self.assertEqual(after, original)
        with self.assertRaises(ValueError):
            raw_payload('{"objective":"a","objective":"b"}')

    def test_expression_review_conflict_binds_actual_common_fixture(self) -> None:
        from implementation_contract import ContractReviewOutputError
        contract = {"behavior_rules": [
            {"id": "R1", "when": {"input.x": {"$type": "integer"}},
             "then": {"output.x": {"$op": "copy", "path": "input.x"}}, "overrides": []},
            {"id": "R2", "when": {"input.x": {"$type": "integer"}},
             "then": {"output.x": 0}, "overrides": []}],
            "comparison_obligations": [{"id": "CMP1", "rule_ids": ["R1", "R2"], "path": "output.x"}]}
        audit = {"consistent": False, "conflicts": [{"status": "confirmed", "ids": ["R1", "R2"],
            "scenario": "x=1", "fixture": {"input": {"x": 1}}, "dimension": "field_value", "field_path": "output.x",
            "outcomes": [{"id": "R1", "expected": "输出1", "value": 1},
                         {"id": "R2", "expected": "输出0", "value": 0}], "reason": "同一输入要求不同值"}],
            "comparison_results": [{"id": "CMP1", "status": "conflict", "reason": "共同夹具x=1产生不同输出"}]}
        AgentNetworkRunner._validate_contract_review(json.dumps(audit), contract, allow_conflicts=True)
        audit["conflicts"][0]["fixture"]["input"]["x"] = 0
        with self.assertRaises(ContractReviewOutputError):
            AgentNetworkRunner._validate_contract_review(json.dumps(audit), contract, allow_conflicts=True)
        audit["conflicts"][0]["fixture"]["input"]["x"] = 1
        contract["behavior_rules"][1]["when"]["input.x"] = 2
        with self.assertRaises(ContractReviewOutputError):
            AgentNetworkRunner._validate_contract_review(json.dumps(audit), contract, allow_conflicts=True)

    def test_patch_must_resolve_a_diagnostic_and_not_expand_known_conflicts(self) -> None:
        before = runtime_contract()
        before["behavior_rules"][0]["when"] = {"input.debug": {"$type": {"$not": "string"}}}
        after = json.loads(json.dumps(before))
        after["decisions"][0]["subject"] = "无关说明"
        with self.assertRaisesRegex(ImplementationContractError, "未解决任何指定诊断目标"):
            guard_contract_patch(before, after)
        before = runtime_contract()
        del before["decisions"][0]["subject"]
        after = json.loads(json.dumps(before))
        after["decisions"][0]["subject"] = "已修复"
        after["behavior_rules"].append({"id": "R2", "decision_ids": ["D1"],
            "when": {"input.debug": "yes"}, "then": {"output.service.debug": False}, "overrides": []})
        with self.assertRaisesRegex(ImplementationContractError, "引入新错误"):
            guard_contract_patch(before, after)
        before = runtime_contract()
        before["behavior_rules"][0]["decision_ids"] = ["D404"]
        after = json.loads(json.dumps(before))
        after["behavior_rules"][0]["decision_ids"] = ["D405"]
        with self.assertRaisesRegex(ImplementationContractError, "未解决任何指定诊断目标"):
            guard_contract_patch(before, after)

    def test_equivalent_expression_passes_and_unknown_requires_review(self) -> None:
        payload = success_fixture()
        payload["behavior_rules"].append({"id": "R3", "decision_ids": ["D1"],
            "when": {"input.format": "yaml", "input.version": 1, "input.host": "db.local"},
            "then": {"output.host": "db.local"}, "overrides": []})
        payload["acceptance_cases"][0]["rule_ids"].append("R3")
        self.assertEqual(diagnose_contract_candidate(payload), [])
        self.assertNotIn("comparison_obligations", normalize_contract(payload))
        payload["behavior_rules"][-1]["when"].pop("input.host")
        # Second fixture now proves a real conflict at runtime.
        self.assertTrue(diagnose_contract_candidate(payload))
        payload["behavior_rules"][-1]["when"]["input.host"] = {"$type": "string"}
        payload["behavior_rules"][-1]["then"]["output.host"] = {
            "$op": "default", "path": "input.host", "value": "fallback"}
        self.assertNotIn("comparison_obligations", normalize_contract(payload))
        # Both expressions agree on every saved fixture. Missing host is
        # nevertheless possible, and the two default values then differ.
        payload["behavior_rules"][0]["when"].pop("input.host")
        payload["behavior_rules"][-1]["when"].pop("input.host")
        payload["behavior_rules"][0]["then"]["output.host"] = {
            "$op": "default", "path": "input.host", "value": "other"}
        contract = normalize_contract(payload)
        self.assertEqual(contract["comparison_obligations"][0]["path"], "output.host")
        audit = {"consistent": True, "conflicts": [], "observations": []}
        from implementation_contract import ContractReviewOutputError
        with self.assertRaises(ContractReviewOutputError):
            AgentNetworkRunner._validate_contract_review(json.dumps(audit), contract)
        audit["comparison_results"] = [{"id": "CMP1", "status": "pending", "reason": "尚不明确"}]
        with self.assertRaisesRegex(ImplementationContractError, "表达式比较尚未解决"):
            AgentNetworkRunner._validate_contract_review(json.dumps(audit), contract)

    def test_prefix_paths_fail_before_freeze(self) -> None:
        payload = runtime_contract()
        payload["behavior_rules"][0]["then"]["output"] = {"debug": True}
        with self.assertRaisesRegex(ImplementationContractError, "父子输出路径"):
            normalize_contract(payload)
        self.assertTrue(any(i["kind"] == "invalid_expression" for i in diagnose_contract_candidate(payload)))

    def test_rationale_is_optional_without_fabricating_explanation(self) -> None:
        payload = runtime_contract()
        del payload["decisions"][0]["rationale"]
        parsed = normalize_contract(payload)
        self.assertNotIn("rationale", parsed["decisions"][0])
        self.assertEqual(normalize_contract(json.loads(canonical_contract_json(parsed))), parsed)
        self.assertEqual(diagnose_contract_candidate(payload), [])
        payload["decisions"][0]["rationale"] = ""
        self.assertEqual(normalize_contract(payload)["decisions"][0]["rationale"], "")
        payload["decisions"][0]["rationale"] = 4
        self.assertNotIn("rationale", normalize_contract(payload)["decisions"][0])

    def test_shared_schema_and_behavior_errors_are_reported_together(self) -> None:
        payload = runtime_contract()
        del payload["decisions"][0]["requirement"]
        del payload["acceptance_cases"][0]["when"]
        payload["behavior_rules"].append({"id": "R2", "decision_ids": ["D1"],
            "when": {"input.debug": "yes"}, "then": {"output.service.debug": False}, "overrides": []})
        issues = diagnose_contract_candidate(payload)
        self.assertEqual(sum(i["kind"] == "structure" for i in issues), 2)
        self.assertTrue(any(i["kind"] == "result_conflict" for i in issues))
        message = "契约预检：" + json.dumps(issues, ensure_ascii=False)
        self.assertEqual(contract_recovery_kind(message), "structure")
        self.assertEqual(contract_recovery_kind("契约JSON不可解析：bad"), "format")
        self.assertEqual(contract_recovery_kind("业务规则冲突"), "semantic")
        with self.assertRaises(ImplementationContractError) as caught:
            normalize_contract(payload)
        self.assertIn("/decisions/0/requirement", str(caught.exception))
        self.assertIn("/acceptance_cases/0/when", str(caught.exception))

    def test_fixture_expression_error_is_not_hidden_by_schema_error(self) -> None:
        payload = runtime_contract()
        del payload["decisions"][0]["requirement"]
        payload["behavior_rules"][0]["then"]["converted"] = {"$op": "int", "path": "input.debug"}
        issues = diagnose_contract_candidate(payload)
        self.assertTrue(any(i["kind"] == "structure" for i in issues))
        failures = [i for i in issues if i["kind"] == "fixture_evaluation"]
        self.assertEqual({i["case_id"] for i in failures}, {"AC1", "AC2"})

    async def test_structure_recovery_does_not_spend_semantic_budget(self) -> None:
        original = success_fixture()
        del original["decisions"][0]["requirement"]
        del original["decisions"][0]["rationale"]
        original["behavior_rules"].append({"id": "R3", "decision_ids": ["D1"],
            "when": {"input.format": "yaml", "input.version": 1, "input.host": "blocked"},
            "then": {"exit_code": 2}, "overrides": []})
        original["acceptance_cases"].append({"id": "AC4", "rule_ids": ["R3"],
            "given": "失败分支", "when": "执行", "fixture": {"input": {
                "format": "yaml", "version": 1, "host": "blocked"}}})
        class Client:
            def __init__(self):
                self.kinds = []
                self.hashes = []
            async def complete_json(self, messages):
                instruction = messages[-1]["content"]
                if "【冻结前契约一致性检查】" in instruction:
                    value = {"consistent": True, "conflicts": [], "observations": []}
                elif "定向补丁恢复" in instruction:
                    baseline = json.loads(instruction.split("原始候选：")[-1])
                    self.hashes.append(contract_payload_hash(baseline))
                    self.kinds.append("structure" if "structure恢复" in instruction else "semantic")
                    count = len(self.kinds)
                    path, val = {
                        1: ("/behavior_rules/0/when", {"input.format": {"$type": "bool"}}),
                        2: ("/decisions/0/requirement", "行为见R1和R2"),
                        3: ("/behavior_rules/0/overrides", ["R3"]),
                        4: ("/behavior_rules/2/overrides", ["R1"]),
                    }[count]
                    value = {"base_sha256": contract_payload_hash(baseline), "edits": [
                        {"op": "set", "path": path, "value": val}]}
                else:
                    value = original
                return ModelReply(content=json.dumps(value, ensure_ascii=False), model_requests=0)
        client = Client()
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            result = await validate_stage(task, Path(directory), LimitedClient(client, 8), topology="T4", offline=True, staged=False)
        self.assertTrue(result["contract_frozen"], result.get("error"))
        self.assertEqual(client.kinds, ["structure", "structure", "semantic", "semantic"])
        self.assertEqual(client.hashes[0], client.hashes[1])
        self.assertEqual(client.hashes[2], client.hashes[3])

    def test_candidate_diagnostics_report_directions_and_fixture_mismatches(self) -> None:
        payload = runtime_contract()
        payload["behavior_rules"].append({"id": "R2", "decision_ids": ["D1"],
            "when": {"input.debug": "blocked"}, "then": {"output.service.debug": False}, "overrides": []})
        payload["acceptance_cases"][0]["rule_ids"].append("R2")
        issues = diagnose_contract_candidate(payload)
        conflict = next(i for i in issues if i["kind"] == "result_conflict")
        self.assertEqual(conflict["valid_override_directions"], ["R2 overrides R1"])
        self.assertTrue(any(i["kind"] == "fixture_rule_mismatch" and i["case_id"] == "AC1" for i in issues))
        # Two overlapping conditions on independent fields imply neither direction.
        payload["behavior_rules"][1]["when"] = {"input.other": True}
        conflict = next(i for i in diagnose_contract_candidate(payload) if i["kind"] == "result_conflict")
        self.assertEqual(conflict["valid_override_directions"], [])

    def test_guard_rejects_introduced_syntax_and_reverse_override(self) -> None:
        baseline = runtime_contract()
        baseline["behavior_rules"].append({"id": "R2", "decision_ids": ["D1"],
            "when": {"input.debug": "blocked"}, "then": {"output.service.debug": False}, "overrides": []})
        original_hash = contract_payload_hash(baseline)
        for field, value in (("when", {"input.debug": {"$type": "bool"}}),
                             ("overrides", ["R2"]), ("then", {"value": {"$op": "exec"}})):
            changed = json.loads(json.dumps(baseline))
            changed["behavior_rules"][0][field] = value
            with self.assertRaisesRegex(ImplementationContractError, "未提交候选"):
                guard_contract_patch(baseline, changed)
            self.assertEqual(contract_payload_hash(baseline), original_hash)
        fixed = json.loads(json.dumps(baseline))
        fixed["behavior_rules"][1]["overrides"] = ["R1"]
        guard_contract_patch(baseline, fixed)

    def test_guard_allows_syntax_fix_exposing_existing_invalid_edge(self) -> None:
        baseline = runtime_contract()
        baseline["behavior_rules"][0]["overrides"] = ["R2"]
        baseline["behavior_rules"].append({"id": "R2", "decision_ids": ["D1"],
            "when": {"input.debug": {"$type": "bool"}},
            "then": {"output.service.debug": False}, "overrides": []})
        fixed = json.loads(json.dumps(baseline))
        fixed["behavior_rules"][1]["when"]["input.debug"]["$type"] = "string"
        guard_contract_patch(baseline, fixed)
        self.assertTrue(any(i["kind"] == "invalid_override" for i in diagnose_contract_candidate(fixed)))
        with self.assertRaises(ImplementationContractError):
            normalize_contract(fixed)

    async def test_rejected_patch_keeps_original_hash_for_next_recovery(self) -> None:
        original = success_fixture()
        original["behavior_rules"].append({"id": "R3", "decision_ids": ["D1"],
            "when": {"input.format": "yaml", "input.version": 1, "input.host": "blocked"},
            "then": {"exit_code": 2}, "overrides": []})
        original["acceptance_cases"].append({"id": "AC4", "rule_ids": ["R3"],
            "given": "失败分支", "when": "执行", "fixture": {"input": {
                "format": "yaml", "version": 1, "host": "blocked"}}})
        initial_hash = contract_payload_hash(original)
        class Client:
            def __init__(self):
                self.recoveries = 0
                self.hashes = []
            async def complete_json(self, messages):
                instruction = messages[-1]["content"]
                if "【冻结前契约一致性检查】" in instruction:
                    value = {"consistent": True, "conflicts": [], "observations": []}
                elif "定向补丁恢复" in instruction:
                    baseline = json.loads(instruction.split("原始候选：")[-1])
                    self.hashes.append(contract_payload_hash(baseline))
                    self.recoveries += 1
                    value = {"base_sha256": contract_payload_hash(baseline), "edits": [{
                        "op": "set", "path": "/behavior_rules/0/overrides" if self.recoveries == 1
                        else "/behavior_rules/2/overrides", "value": ["R3"] if self.recoveries == 1 else ["R1"]}]}
                else:
                    value = original
                return ModelReply(content=json.dumps(value, ensure_ascii=False), model_requests=0)
        client = Client()
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            result = await validate_stage(task, Path(directory), LimitedClient(client, 8), topology="T4", offline=True, staged=False)
        self.assertTrue(result["contract_frozen"], result.get("error"))
        self.assertEqual(client.hashes, [initial_hash, initial_hash])

    async def test_fresh_contract_rebuilds_overlapping_output_before_review(self) -> None:
        valid = success_fixture()
        draft = json.loads(json.dumps(valid))
        draft["behavior_rules"][1]["when"] = draft["behavior_rules"][0]["when"]
        draft["behavior_rules"][1]["then"] = {"output": {"$op": "copy", "path": "input"}}

        class Client:
            def __init__(self):
                self.phases = []

            async def complete_json(self, messages):
                instruction = messages[-1]["content"]
                if "本轮从本次任务的原始要求和当前草案重建行为分支" in instruction:
                    self.phases.append("rebuild")
                    if "output_path_overlap" not in instruction:
                        raise AssertionError("The Planner must see the real static conflict")
                    value = valid
                elif "【冻结前契约一致性检查】" in instruction:
                    self.phases.append("review")
                    value = {"consistent": True, "conflicts": [], "observations": []}
                else:
                    self.phases.append("generate")
                    value = draft
                return ModelReply(content=json.dumps(value, ensure_ascii=False), model_requests=0)

        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True}
        for topology in ("T3", "T4"):
            with self.subTest(topology=topology), tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
                client = Client()
                result = await validate_stage(task, Path(directory), LimitedClient(client, 6), topology=topology, offline=True, staged=False)
                self.assertTrue(result["contract_frozen"], result.get("error"))
                self.assertEqual(client.phases, ["generate", "rebuild", "review"])

    async def test_snapshot_repair_uses_only_malformed_paths_and_preserves_valid_checks(self) -> None:
        sample = success_fixture()
        check = {"op": "same_sha256", "before": "input_before", "after": "input_after"}
        sample["acceptance_cases"][0]["checks"] = [check, {"op": "exit_code", "value": 0}]
        sample["acceptance_cases"][1]["checks"] = [check]
        path = "/acceptance_cases/0/checks"

        class Client:
            attempts = 0

            async def complete_json(self, messages):
                prompt = messages[-1]["content"]
                if "本轮只修已有且格式错误" in prompt:
                    allowed = prompt.split("允许路径=", 1)[1].split("。只用", 1)[0]
                    if json.loads(allowed) != [path]:
                        raise AssertionError(allowed)
                    self.attempts += 1
                    value = {"base_sha256": contract_payload_hash(sample), "edits": [{
                        "op": "set", "path": path, "value": [] if self.attempts == 1 else [check],
                    }]}
                elif "【冻结前契约一致性检查】" in prompt:
                    value = {"consistent": True, "conflicts": [], "observations": []}
                else:
                    value = sample
                return ModelReply(content=json.dumps(value, ensure_ascii=False), model_requests=0)

        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True}
        client = Client()
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            result = await validate_stage(task, Path(directory), LimitedClient(client, 6), topology="T4", offline=True, staged=False)
        self.assertTrue(result["contract_frozen"], result.get("error"))
        self.assertEqual(client.attempts, 2)
        self.assertIn("不得删除", result["repair_history"][0]["error"])

    def test_larger_contract_budget_keeps_small_artifacts_and_does_not_drop_cases(self) -> None:
        candidate = normalize_contract(success_fixture())
        self.assertEqual(contract_artifact_text(candidate, budget=20000),
                         contract_artifact_text(candidate, budget=12000))
        candidate["objective"] += "a" * 15000
        with self.assertRaisesRegex(ImplementationContractError, "超过登记预算"):
            contract_artifact_text(candidate, budget=12000)
        increased = contract_artifact_text(candidate, budget=20000)
        self.assertEqual(normalize_contract(json.loads(increased)), candidate)

    def test_condition_clauses_preserve_same_path_conjunction(self) -> None:
        payload = structured_contract()
        payload["behavior_rules"][0]["when"] = [
            {"path": "input.debug", "predicate": {"$type": "string"}},
            {"path": "input.debug", "predicate": {"$ne": "no"}},
        ]
        parsed = normalize_contract(payload)
        condition = parsed["behavior_rules"][0]["when"]["input.debug"]
        from contract_facts import matches
        self.assertTrue(matches("yes", condition))
        self.assertFalse(matches("no", condition))
        self.assertFalse(matches(1, condition))
        stored = json.loads(canonical_contract_json(parsed))
        self.assertIsInstance(stored["behavior_rules"][0]["when"], list)
        self.assertEqual(normalize_contract(stored), parsed)
        payload["behavior_rules"][0]["when"] = [
            {"path": "input.debug", "predicate": "yes"},
            {"path": "input.debug", "predicate": "no"},
        ]
        with self.assertRaises(ImplementationContractError):
            normalize_contract(payload)

    def test_condition_clause_shape_is_strict(self) -> None:
        for conditions in ([], [{"path": "x"}], [{"path": "", "predicate": 1}],
                           [{"path": "x", "predicate": 1, "extra": 2}],
                           [{"path": "x", "predicate": 1}] * 129):
            payload = structured_contract()
            payload["behavior_rules"][0]["when"] = conditions
            with self.assertRaises(ImplementationContractError):
                normalize_contract(payload)

    def test_refinement_reports_all_edges_and_narrow_patch_paths(self) -> None:
        payload = structured_contract()
        payload["behavior_rules"][0]["when"] = {"input.debug": "yes", "input.ready": True}
        payload["behavior_rules"].extend([
            {"id": "R2", "decision_ids": ["D1"], "when": {"input.debug": {"$type": "string"}},
             "then": {"output.service.debug": False}, "overrides": ["R1"]},
            {"id": "R3", "decision_ids": ["D1"],
             "when": {"input.debug": "yes", "input.ready": True},
             "then": {"output.service.debug": False}, "overrides": ["R1"]},
        ])
        with self.assertRaises(ImplementationContractError) as caught:
            normalize_contract(payload)
        error = str(caught.exception)
        details = json.loads(error.split("：", 1)[1])
        self.assertEqual(len(details), 2)
        self.assertEqual(details[0]["missing_parent_conditions"], {"input.ready": True})
        self.assertEqual(details[0]["conflicting_conditions"]["input.debug"],
                         {"parent": "yes", "child": {"$type": "string"}})
        self.assertFalse(details[0]["provably_disjoint"])
        self.assertTrue(details[1]["not_stricter"])
        paths = contract_patch_paths(payload, error)
        self.assertEqual(paths, ["/behavior_rules/1/overrides", "/behavior_rules/1/when",
                                 "/behavior_rules/2/overrides", "/behavior_rules/2/when"])
        fixed = apply_contract_patch(payload, {"base_sha256": contract_payload_hash(payload),
            "edits": [{"op": "set", "path": path, "value": []}
                      for path in paths if path.endswith("/overrides")]}, paths)
        self.assertEqual(fixed["behavior_rules"][0], payload["behavior_rules"][0])

    def test_general_rule_two_fixtures_derive_different_outputs(self) -> None:
        rule = {"id": "R1", "decision_ids": ["D1"],
                "when": {"input.host": {"$type": "string"}, "input.port": {"$convertible": "integer"},
                         "input.timeout_ms": {"$convertible": "integer"}},
                "then": {"output.host": {"$op": "copy", "path": "input.host"},
                         "output.port": {"$op": "int", "path": "input.port"},
                         "output.timeout": {"$op": "divide", "value": {"$op": "int", "path": "input.timeout_ms"}, "divisor": 1000},
                         "output.retries": {"$op": "default", "path": "input.retries", "value": 5},
                         "output.extra": {"$op": "preserve_unknown", "path": "input", "known": ["host", "port", "timeout_ms", "retries"]}},
                "overrides": []}
        payload = structured_contract()
        payload["behavior_rules"] = [rule]
        payload["acceptance_cases"] = [
            {"id": "AC1", "rule_ids": ["R1"], "given": "第一组输入", "when": "迁移",
             "fixture": {"input": {"host": "db.local", "port": 5432, "timeout_ms": 3000, "custom": {"a": [1]}}}},
            {"id": "AC2", "rule_ids": ["R1"], "given": "第二组输入", "when": "迁移",
             "fixture": {"input": {"host": "cache.internal", "port": "9000", "timeout_ms": "1500", "custom": {"b": False}}}},
        ]
        normalized = normalize_contract(payload)
        a, b = [c["expected_facts"] for c in normalized["acceptance_cases"]]
        self.assertEqual((a["output.host"], a["output.port"], a["output.timeout"]), ("db.local", 5432, 3.0))
        self.assertEqual((b["output.host"], b["output.port"], b["output.timeout"]), ("cache.internal", 9000, 1.5))
        self.assertEqual(b["output.extra"], {"custom": {"b": False}})
        self.assertEqual(a["output.retries"], 5)
        encoded = canonical_contract_json(normalized, pretty=False)
        self.assertNotIn("expected_facts", encoded)
        self.assertEqual(normalize_contract(json.loads(encoded)), normalized)

    def test_missing_default_distinguishes_null_empty_false_and_rejects_invalid_int(self) -> None:
        expr = {"$op": "default", "path": "input.x", "value": 5}
        self.assertEqual(evaluate(expr, {"input": {}}), 5)
        for value in (None, "", False, 0):
            self.assertEqual(evaluate(expr, {"input": {"x": value}}), value)
        for value in (True, 1.5, "1.5", "bad"):
            with self.assertRaises(ValueError):
                evaluate({"$op": "int", "path": "input.x"}, {"input": {"x": value}})

    def test_type_predicate_overlaps_literal_and_real_file_check_rejects_changed_bytes(self) -> None:
        payload = structured_contract()
        payload["behavior_rules"][0]["when"] = {"input.debug": {"$type": "string"}}
        payload["behavior_rules"].append({"id": "R2", "decision_ids": ["D1"], "when": {"input.debug": "yes"},
            "then": {"output.service.debug": False}, "overrides": []})
        payload["acceptance_cases"][0]["rule_ids"].append("R2")
        with self.assertRaisesRegex(ImplementationContractError, "互斥"):
            normalize_contract(payload)
        payload["behavior_rules"][1]["overrides"] = ["R1"]
        normalize_contract(payload)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.yaml"
            path.write_bytes(b"host: db.local\n")
            before = path.read_bytes()
            check = [{"op": "same_sha256", "before": "before", "after": "after"}]
            verify_checks(check, {"before": before, "after": path.read_bytes()})
            path.write_bytes(b"host: changed\n")
            with self.assertRaisesRegex(ValueError, "比较失败"):
                verify_checks(check, {"before": before, "after": path.read_bytes()})
            with self.assertRaisesRegex(ValueError, "bytes"):
                verify_checks(check, {"before": True, "after": True})

    def test_patch_ids_are_detected_next_to_chinese_characters(self) -> None:
        paths = contract_patch_paths(structured_contract(), "规则R1与R7条件可重叠但结果互斥")
        self.assertIn("/behavior_rules/0/when", paths)
        self.assertIn("/behavior_rules/0/overrides", paths)

    async def test_contract_stage_freezes_fixture_and_repair_without_downstream_execution(self) -> None:
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        for repair in (False, True):
            with self.subTest(repair=repair), tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
                root = Path(directory)
                result = await validate_stage(task, root, LimitedClient(FixtureClient(repair), 8), topology="T4", offline=True)
                self.assertTrue(result["contract_frozen"], result.get("error"))
                self.assertFalse(result["delivery_passed"])
                self.assertFalse(result["judge_evaluated"])
                self.assertTrue(result["staged_contract_generation"])
                self.assertEqual(result["total_tokens"], 0)
                self.assertEqual({r["role"] for r in result["trace"]}, {"planner", "reviewer"})
                self.assertTrue(all(not r["tool_calls"] for r in result["trace"]))
                self.assertTrue((root / "stage_report.json").is_file())
                if repair:
                    patches = [json.loads(row["content"]) for row in result["trace"] if '"edits"' in row["content"]]
                    self.assertEqual(len(patches), 1)
                    self.assertEqual({edit["path"] for edit in patches[0]["edits"]}, {
                        "/behavior_rules/0/when", "/behavior_rules/0/then", "/behavior_rules/1/when",
                    })

    async def test_t3_replans_unresolved_contract_before_reviewer_confirmation(self) -> None:
        proposal = success_fixture()
        proposal["behavior_rules"][0]["when"]["input.host"] = {"$type": "string"}
        initial = success_fixture()
        initial["behavior_rules"][0]["when"].pop("input.host", None)
        initial["unresolved"] = ["Define the required input host type."]
        empty_only = {**initial, "unresolved": []}

        class Client:
            def __init__(self):
                self.responses = iter((initial, empty_only, proposal))
                self.reviewed = False

            async def complete_json(self, messages):
                prompt = messages[-1]["content"]
                if "【冻结前契约一致性检查】" in prompt:
                    assert initial["unresolved"][0] in prompt
                    self.reviewed = True
                    value = {"consistent": True, "conflicts": [], "observations": [],
                             "resolved_items_confirmed": True}
                else:
                    value = next(self.responses)
                return ModelReply(content=json.dumps(value, ensure_ascii=False), model_requests=0)

            complete = complete_json

        client = Client()
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            result = await validate_stage(task, Path(directory), LimitedClient(client, 8), topology="T3", offline=True, staged=False)
        self.assertTrue(result["contract_frozen"], result.get("error"))
        self.assertTrue(client.reviewed)
        self.assertEqual(
            [entry["outcome"] for entry in result["repair_history"]],
            ["replan_rejected", "replan_ready_for_review"],
        )

    async def test_contract_stage_call_limit_persists_failure_report(self) -> None:
        task = {"task_id": "TEST", "prompt": "需求分析Agent定义规则，代码生成Agent实现app.py，测试Agent验收，代码检查Agent复审。",
                "requires_multi_agent": True, "required_answer_elements": ["修改同一源码并复测"]}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            result = await validate_stage(task, root, LimitedClient(FixtureClient(), 1), topology="T4", offline=True)
            self.assertFalse(result["contract_frozen"])
            self.assertIn("调用上限", result["error"])
            saved = json.loads((root / "stage_report.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["error"], result["error"])
            self.assertEqual(len(saved["trace"]), 1)

    def test_raw_invalid_candidate_patch_fixes_only_reported_reference(self) -> None:
        raw = structured_contract()
        raw["behavior_rules"][0]["decision_ids"] = ["D404"]
        baseline = json.dumps(raw, sort_keys=True)
        with self.assertRaises(ImplementationContractError) as raised:
            normalize_contract(raw)
        paths = contract_patch_paths(raw, str(raised.exception))
        self.assertEqual(paths, ["/behavior_rules/0/decision_ids"])
        fixed = apply_contract_patch(raw, {"base_sha256": contract_payload_hash(raw), "edits": [
            {"op": "set", "path": paths[0], "value": ["D1"]}
        ]}, paths)
        normalize_contract(fixed)
        self.assertEqual(json.dumps(raw, sort_keys=True), baseline)
        self.assertEqual(fixed["acceptance_cases"], raw["acceptance_cases"])

    def test_field_patch_rejects_stale_hash_unrelated_edits_and_is_atomic(self) -> None:
        raw = structured_contract()
        paths = ["/behavior_rules/0/overrides"]
        for patch in (
            {"base_sha256": "stale", "edits": [{"op": "set", "path": paths[0], "value": []}]},
            {"base_sha256": contract_payload_hash(raw), "edits": [
                {"op": "set", "path": paths[0], "value": ["R9"]},
                {"op": "set", "path": "/objective", "value": "重设计"}]},
            {"base_sha256": contract_payload_hash(raw), "objective": "整份重写"},
        ):
            before = json.dumps(raw, sort_keys=True)
            with self.assertRaises(ImplementationContractError):
                apply_contract_patch(raw, patch, paths)
            self.assertEqual(json.dumps(raw, sort_keys=True), before)
        strict = contract_patch_paths(raw, "规则R1的例外条件必须严格细化R2")
        self.assertEqual(strict, ["/behavior_rules/0/when", "/behavior_rules/0/overrides"])

    def test_disjoint_override_simulation_preserves_each_branch_and_original(self) -> None:
        payload = structured_contract()
        payload["behavior_rules"][0]["when"] = {"output.exists": False}
        payload["behavior_rules"].append({
            "id": "R2", "decision_ids": ["D1"], "when": {"output.exists": True},
            "then": {"output.service.debug": False}, "overrides": ["R1"],
        })
        payload["acceptance_cases"][0]["rule_ids"].append("R2")
        original = json.dumps(payload, sort_keys=True)
        result, changes = remove_disjoint_overrides(payload)
        self.assertEqual(json.dumps(payload, sort_keys=True), original)
        self.assertEqual(changes[0]["disjoint_keys"], ["output.exists"])
        normalize_contract(result)
        for exists in (True, False):
            def applicable(p):
                return [r["then"] for r in p["behavior_rules"] if r["when"]["output.exists"] is exists]
            self.assertEqual(applicable(payload), applicable(result))

    def test_disjoint_simulation_does_not_infer_missing_conditions_or_coerce_refs(self) -> None:
        payload = structured_contract()
        payload["behavior_rules"].append({
            "id": "R2", "decision_ids": ["D1"], "when": {"input.unknown": True},
            "then": {"output.service.debug": False}, "overrides": ["R1"],
        })
        payload["acceptance_cases"][0]["rule_ids"].append("R2")
        result, changes = remove_disjoint_overrides(payload)
        self.assertEqual(changes, [])
        with self.assertRaisesRegex(ImplementationContractError, "严格细化"):
            normalize_contract(result)
        payload["behavior_rules"][1]["overrides"] = [{"rule_id": "R1"}]
        result, changes = remove_disjoint_overrides(payload)
        self.assertEqual(changes, [])
        with self.assertRaisesRegex(ImplementationContractError, "引用无效"):
            normalize_contract(result)

    def test_all_rule_reference_errors_report_paths_actual_and_allowed_values(self) -> None:
        payload = structured_contract()
        payload["behavior_rules"][0]["decision_ids"] = ["D404"]
        payload["behavior_rules"].append({
            "id": "R6", "decision_ids": ["D1"], "when": {"input.debug": "no"},
            "then": {"output.service.debug": False},
            "overrides": [{"rule_id": "R1", "when": {"input.debug": "no"}}],
        })
        with self.assertRaises(ImplementationContractError) as raised:
            normalize_contract(payload)
        error = str(raised.exception)
        for expected in ("behavior_rules[0].decision_ids", "D404", "behavior_rules[1].overrides", "rule_id", "allowed"):
            self.assertIn(expected, error)

    def test_bare_json_contract_is_equivalent_and_not_guessed_from_multiple_objects(self) -> None:
        raw = json.dumps(structured_contract(), ensure_ascii=False)
        self.assertEqual(extract_contract(raw), extract_contract('```implementation_contract\n' + raw + '\n```'))
        for invalid in (raw + raw, raw[:-4], raw + '\n额外正文'):
            with self.subTest(invalid=invalid[-20:]), self.assertRaisesRegex(ImplementationContractError, "JSON不可解析"):
                extract_contract(invalid)
        payload = structured_contract()
        payload["behavior_rules"][0]["decision_ids"] = ["D404"]
        with self.assertRaisesRegex(ImplementationContractError, "引用无效"):
            extract_contract(json.dumps(payload, ensure_ascii=False))

    def test_json_mode_contract_prompt_has_no_markdown_contract_requirement(self) -> None:
        prompt = contract_prompt(json_only=True)
        self.assertNotIn("```", prompt)
        self.assertNotIn("闭合代码块", prompt)
        self.assertNotIn("唯一一份契约代码块", prompt)
        self.assertIn("整个回复只能是一个JSON对象", prompt)

    def test_behavior_rules_are_single_source_and_canonical_roundtrip(self) -> None:
        payload = structured_contract()
        parsed = normalize_contract(payload)
        require_behavior_contract(parsed)
        self.assertEqual(parsed["acceptance_cases"][0]["decision_ids"], ["D1"])
        self.assertIn('"output.service.debug":true', parsed["acceptance_cases"][0]["then"])
        stored = canonical_contract_json(parsed, pretty=False)
        self.assertNotIn("then", json.loads(stored)["acceptance_cases"][0])
        self.assertEqual(normalize_contract(json.loads(stored)), parsed)
        payload["acceptance_cases"][0]["then"] = "service.debug为false"
        with self.assertRaisesRegex(ImplementationContractError, "不得另写"):
            normalize_contract(payload)
        with self.assertRaisesRegex(ImplementationContractError, "behavior_rules"):
            require_behavior_contract(normalize_contract(sample_contract()))

    def test_overlapping_rules_need_disjoint_conditions_or_valid_exception(self) -> None:
        payload = structured_contract()
        payload["behavior_rules"].append({
            "id": "R2", "decision_ids": ["D1"], "when": {"input.debug": "yes"},
            "then": {"output.service.debug": False}, "overrides": [],
        })
        payload["acceptance_cases"][0]["rule_ids"].append("R2")
        with self.assertRaisesRegex(ImplementationContractError, "条件可重叠但结果互斥"):
            normalize_contract(payload)
        payload["behavior_rules"][1]["when"]["input.debug"] = "no"
        normalize_contract(payload)
        payload["behavior_rules"][1]["when"] = {"input.debug": "yes", "input.explicit_null": True}
        payload["behavior_rules"][1]["overrides"] = ["R1"]
        normalize_contract(payload)
        payload["behavior_rules"][1]["when"] = {"input.debug": "yes"}
        with self.assertRaisesRegex(ImplementationContractError, "严格细化"):
            normalize_contract(payload)

    def test_revision_rejects_unrelated_rewrite_and_retains_dependent_ac(self) -> None:
        before = normalize_contract(structured_contract())
        updated = structured_contract()
        updated["behavior_rules"][0]["then"]["output.service.debug"] = False
        after = normalize_contract(updated)
        validate_contract_revision(before, after, {"R1"})
        with self.assertRaisesRegex(ImplementationContractError, "未授权条目R1"):
            validate_contract_revision(before, after, {"AC1"})
        after["objective"] = "悄悄换题"
        with self.assertRaisesRegex(ImplementationContractError, "objective"):
            validate_contract_revision(before, after, {"D1", "R1", "AC1"})

    def test_audit_attaches_originals_and_rejects_invented_rule_result(self) -> None:
        contract = normalize_contract(structured_contract())
        conflict = sample_review_conflict()
        conflict.pop("quotes")
        with self.assertRaisesRegex(ImplementationContractError, '"quotes"'):
            AgentNetworkRunner._validate_contract_review(json.dumps({
                "consistent": False, "conflicts": [conflict]
            }, ensure_ascii=False), contract)
        conflict.update({"ids": ["R1", "AC1"], "dimension": "field_value", "field_path": "output.service.debug",
                         "outcomes": [{"id": "R1", "expected": "假", "value": False},
                                      {"id": "AC1", "expected": "真", "value": True}]})
        with self.assertRaisesRegex(ImplementationContractError, "未绑定"):
            AgentNetworkRunner._validate_contract_review(json.dumps({
                "consistent": False, "conflicts": [conflict]
            }, ensure_ascii=False), contract)

    async def test_structured_request_sets_json_mode_and_accounts_usage(self) -> None:
        client = OpenAICompatibleClient(model="deepseek-flash", api_key="offline-test", thinking_mode="disabled")
        create = AsyncMock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"consistent":true,"conflicts":[]}',
                                                            tool_calls=[]), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        ))
        client.client.chat.completions.create = create
        try:
            reply = await client.complete_json([{"role": "user", "content": "输出JSON"}])
            kwargs = create.call_args.kwargs
            self.assertEqual(kwargs["response_format"], {"type": "json_object"})
            self.assertEqual(kwargs["extra_body"], {"thinking": {"type": "disabled"}})
            self.assertNotIn("tools", kwargs)
            self.assertEqual((reply.prompt_tokens, reply.completion_tokens), (10, 5))
        finally:
            await client.client.close()

    async def test_structured_phase_excludes_previous_handoff_and_candidate(self) -> None:
        class Client:
            calls = []
            async def complete_json(self, messages):
                self.calls.append(messages)
                return ModelReply(content='{"consistent":true,"conflicts":[]}')
            async def complete(self, *args, **kwargs):
                raise AssertionError("审查必须走结构化请求")
        client = Client()
        runner = AgentNetworkRunner(create_agent_network("T4", run_id="json-phase"), client)
        reviewer = runner.network.agents_by_role(Role.REVIEWER)[0].agent_id
        runner.histories[reviewer] = [{"role": "assistant", "content": "旧候选和BLOCKED交接"}]
        await runner._call_agent(reviewer, "原任务", (), 2,
            "【冻结前契约一致性检查】当前候选JSON", phase_tool_names=(), phase_json_response=True)
        messages = client.calls[0]
        self.assertEqual(len(messages), 2)
        self.assertNotIn("旧候选", str(messages))
        self.assertIn("当前候选JSON", str(messages))

    def test_contract_audit_requires_referenced_original_quotes(self) -> None:
        contract = sample_contract()
        verdict = {"consistent": False, "conflicts": [sample_review_conflict()]}
        with self.assertRaisesRegex(ImplementationContractError, "互斥结果"):
            AgentNetworkRunner._validate_contract_review(json.dumps(verdict, ensure_ascii=False), contract)
        verdict["conflicts"][0]["quotes"][0] = "并不存在的规则"
        with self.assertRaisesRegex(ImplementationContractError, "无法绑定"):
            AgentNetworkRunner._validate_contract_review(json.dumps(verdict, ensure_ascii=False), contract)

    def test_audit_rejects_self_denial_missing_evidence_and_unstated_scenario(self) -> None:
        cases = [
            {"reason": "本项不构成冲突（误报）"},
            {"reason": "冲突取决于D8规定",},
            {"scenario": ""},
            {"outcomes": [{"id": "D1", "expected": "相同"}, {"id": "AC1", "expected": "相同"}]},
            {"status": "pending"},
            {"outcomes": [{"id": "D1", "expected": "不写输入", "value": False},
                          {"id": "AC1", "expected": "输入字节不变", "value": False}],
             "dimension": "writes_input"},
        ]
        for patch in cases:
            with self.subTest(patch=patch), self.assertRaises(ImplementationContractError):
                AgentNetworkRunner._validate_contract_review(json.dumps({
                    "consistent": False, "conflicts": [{**sample_review_conflict(), **patch}]
                }, ensure_ascii=False), sample_contract())
        AgentNetworkRunner._validate_contract_review(json.dumps({
            "consistent": True, "conflicts": [], "observations": [
                {"status": "pending", "reason": "需要补充示例"},
                {"status": "non_conflict", "reason": "两条规则一致"},
            ]
        }, ensure_ascii=False), sample_contract())

    async def test_audit_output_retry_is_independent_and_exhaustion_stops(self) -> None:
        runner = AgentNetworkRunner(create_agent_network("T4", run_id="audit-retry"), object())
        reviewer = runner.network.agents_by_role(Role.REVIEWER)[0].agent_id
        calls = []
        recover = [True]
        async def audit(ids, task, upstream, round_index, instruction, **kwargs):
            calls.append((ids, instruction))
            content = '{"consistent":true,"conflicts":[]}' if len(calls) == 2 and recover[0] else 'not json'
            return {reviewer: AgentOutput(reviewer, "reviewer", 1, content, 0, 0)}
        runner._run_batch_with_phase = audit
        self.assertIsNone(await runner._review_contract_consistency("任务", sample_contract(), {}, round_index=1))
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(ids == (reviewer,) for ids, _ in calls))
        self.assertIn("审查输出纠错", calls[1][1])
        recover[0] = False
        calls.clear()
        with self.assertRaisesRegex(RuntimeError, "未要求Planner改写契约"):
            await runner._review_contract_consistency("任务", sample_contract(), {}, round_index=1)
        self.assertEqual(len(calls), 2)

    def test_contract_only_blocker_skips_source_repair_but_not_missing_ac(self) -> None:
        network = create_agent_network("T4", run_id="contract-only-blocker")
        runner = AgentNetworkRunner(network, object())
        runner.implementation_contract = sample_contract()
        reviewer = network.agents_by_role(Role.REVIEWER)[0].agent_id
        conflict = {"scope": "contract_only", "conflicts": [sample_review_conflict()]}
        output = AgentOutput(reviewer, "reviewer", 1,
            "# BLOCKED\n```contract_blocker\n" + json.dumps(conflict, ensure_ascii=False) + "\n```", 0, 0)
        runner._implementation_contract_acceptance_status = lambda: (True, (), ())
        self.assertFalse(runner._final_review_requires_remediation({reviewer: output}, (reviewer,)))
        self.assertTrue(runner._output_declares_blocked(output))
        runner._implementation_contract_acceptance_status = lambda: (False, ("AC1",), ())
        self.assertTrue(runner._final_review_requires_remediation({reviewer: output}, (reviewer,)))
        conflict["conflicts"][0]["quotes"][0] = "未定义的文本"
        output = AgentOutput(reviewer, "reviewer", 1,
            "# BLOCKED\n```contract_blocker\n" + json.dumps(conflict, ensure_ascii=False) + "\n```", 0, 0)
        runner._implementation_contract_acceptance_status = lambda: (True, (), ())
        self.assertTrue(runner._final_review_requires_remediation({reviewer: output}, (reviewer,)))

    async def test_prefreeze_audit_uses_existing_role_without_tools(self) -> None:
        runner = AgentNetworkRunner(create_agent_network("T4", run_id="prefreeze-audit"), object())
        reviewer = runner.network.agents_by_role(Role.REVIEWER)[0].agent_id
        calls = []
        async def audit(ids, task, upstream, round_index, instruction, **kwargs):
            calls.append((ids, instruction, kwargs))
            return {reviewer: AgentOutput(reviewer, "reviewer", 1,
                '{"consistent":true,"conflicts":[]}', 0, 0)}
        runner._run_batch_with_phase = audit
        self.assertIsNone(await runner._review_contract_consistency("任务", sample_contract(), {}, round_index=1))
        self.assertEqual(calls[0][0], (reviewer,))
        self.assertEqual(calls[0][2]["phase_tool_names"], ())
        self.assertTrue(calls[0][2]["phase_json_response"])
        self.assertIn("一般规则与例外", calls[0][1])

    def test_contract_prompt_requires_bidirectional_decision_coverage(self) -> None:
        prompt = contract_prompt()
        self.assertIn("每个decision ID都必须至少出现在一个acceptance case", prompt)
        self.assertIn("只能在回复最末尾输出唯一一份契约代码块", prompt)
        self.assertIn("其它必填字段的合法基础值", prompt)
        self.assertIn("第二步的输入必须明确是首步产出的新版文件", prompt)
        self.assertIn("不能仅靠字段名", prompt)
        self.assertIn("明确可观测的区分依据", prompt)

    def test_tester_acceptance_ledger_requires_declared_current_hash_business_call(self) -> None:
        network = create_agent_network("T4", run_id="contract-ledger-test")
        tester_id = network.agents_by_role(Role.TESTER)[0].agent_id
        runner = AgentNetworkRunner(
            network,
            object(),
            functional_alias_plan={
                "assignments": [
                    {
                        "agent_id": tester_id,
                        "alias_key": "testing",
                        "requirement_id": "testing",
                    }
                ],
                "logical_deliverables": [
                    {
                        "logical_id": IMPLEMENTATION_CONTRACT_LOGICAL_ID,
                        "kind": "json_report",
                    }
                ],
            },
        )
        contract = sample_contract()
        contract["acceptance_cases"].append(
            {
                "id": "AC2",
                "decision_ids": ["D1"],
                "given": "debug=no",
                "when": "执行迁移",
                "then": "service.debug 为 false",
            }
        )
        runner.implementation_contract = contract
        runner.implementation_contract_binding = {"sha256": "contract-sha"}
        code = (
            "import importlib.util\n"
            "P='deliverables/app.py'\n"
            "spec=importlib.util.spec_from_file_location('app',P)\n"
            "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "CONTRACT='contract-sha'; CASE='AC1'\n"
            "result=m.main(['--input','x','--output','y'])\n"
            "if result != 0: raise RuntimeError(result)\n"
        )
        snapshot = ({"path": "deliverables/app.py", "sha256": "source-sha"},)
        runner.trace = [
            AgentOutput(
                agent_id=tester_id,
                role="tester",
                round_index=1,
                content="contract-sha AC1 AC2 测试完成",
                prompt_tokens=0,
                completion_tokens=0,
                tool_calls=(
                    {
                        "name": "run_python",
                        "ok": True,
                        "arguments": {
                            "code": code,
                            "acceptance_case_ids": ["AC1"],
                        },
                        "artifacts_before": snapshot,
                        "artifacts_after": snapshot,
                    },
                ),
            )
        ]
        runner._current_code_artifact_versions = lambda: {  # type: ignore[method-assign]
            "deliverables/app.py": "source-sha"
        }

        passed, missing, evidence = runner._implementation_contract_acceptance_status()

        self.assertFalse(passed)
        self.assertEqual(missing, ("AC2",))
        self.assertEqual([row["acceptance_case_id"] for row in evidence], ["AC1"])

        runner.trace[0].tool_calls[0]["arguments"].pop("acceptance_case_ids")
        passed, missing, evidence = runner._implementation_contract_acceptance_status()
        self.assertFalse(passed)
        self.assertEqual(missing, ("AC1", "AC2"))
        self.assertEqual(evidence, ())

    def test_failure_ledger_uses_latest_current_hash_execution_only(self) -> None:
        network = create_agent_network("T4", run_id="contract-failure-ledger-test")
        tester_id = network.agents_by_role(Role.TESTER)[0].agent_id
        runner = AgentNetworkRunner(network, object())
        runner.implementation_contract = sample_contract()
        runner.implementation_contract_binding = {"sha256": "contract-sha"}
        code = (
            "import importlib.util\n"
            "P='deliverables/app.py'\n"
            "spec=importlib.util.spec_from_file_location('app',P)\n"
            "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "CONTRACT='contract-sha'; CASE='AC1'\n"
            "result=m.main(['--input','x','--output','y'])\n"
            "if result != 0: raise RuntimeError(result)\n"
        )

        def failed(snapshot_hash: str, round_index: int, actual: str) -> AgentOutput:
            snapshot = ({"path": "deliverables/app.py", "sha256": snapshot_hash},)
            return AgentOutput(
                agent_id=tester_id,
                role="tester",
                round_index=round_index,
                content="AC1执行失败",
                prompt_tokens=0,
                completion_tokens=0,
                tool_calls=(
                    {
                        "name": "run_python",
                        "ok": False,
                        "failure_kind": "execution_error",
                        "output": actual,
                        "arguments": {
                            "code": code,
                            "acceptance_case_ids": ["AC1"],
                        },
                        "artifacts_before": snapshot,
                        "artifacts_after": snapshot,
                    },
                ),
            )

        runner.trace = [
            failed("old-sha", 1, "旧哈希失败"),
            failed("source-sha", 2, "第一次当前哈希失败"),
            failed("source-sha", 3, "最新当前哈希失败"),
        ]
        runner._current_code_artifact_versions = lambda: {  # type: ignore[method-assign]
            "deliverables/app.py": "source-sha"
        }

        ledger = runner._implementation_contract_failure_ledger(("AC1",))

        self.assertEqual(len(ledger), 1)
        self.assertEqual(ledger[0]["trace_index"], 2)
        self.assertEqual(ledger[0]["actual_result_tail"], "最新当前哈希失败")
        self.assertEqual(ledger[0]["source_versions"], {"deliverables/app.py": "source-sha"})
        self.assertEqual(ledger[0]["acceptance_spec"]["acceptance_case"]["id"], "AC1")
        self.assertEqual(ledger[0]["validation_code"], code)
        runner._remember_contract_regressions(ledger)
        runner._current_code_artifact_versions = lambda: {"deliverables/app.py": "new-sha"}
        self.assertEqual(runner._implementation_contract_failure_ledger(("AC1",)), ())
        instruction = runner._contract_case_execution_instruction(
            "AC1", phase_intro="新哈希回归", correction_attempt=1
        )
        self.assertIn("最新当前哈希失败", instruction)
        self.assertIn("result=m.main", instruction)
        self.assertIn("new-sha", instruction)
        self.assertIn("不得原样保留旧哈希断言", instruction)

    def test_repaired_failures_run_before_remaining_full_regression(self) -> None:
        self.assertEqual(
            AgentNetworkRunner._contract_retest_case_ids_after_remediation(
                ("AC1", "AC2", "AC3", "AC4"), source_was_revised=True,
                priority_ids=("AC3", "AC2"),
            ),
            ("AC2", "AC3", "AC1", "AC4"),
        )

    def test_policy_limits_final_remediation_to_two_cycles(self) -> None:
        self.assertEqual(FINAL_REMEDIATION_MAX_CYCLES, 2)
        self.assertEqual(load_current_policy().final_remediation_max_cycles, 2)

    def test_repair_matrix_retains_failed_and_previously_passed_contract_cases(self) -> None:
        runner = AgentNetworkRunner(create_agent_network("T4", run_id="repair-matrix"), object())
        contract = sample_contract()
        contract["acceptance_cases"].append({
            "id": "AC2", "decision_ids": ["D1"],
            "given": "URL http://a", "when": "执行", "then": "成功保留URL",
        })
        runner.implementation_contract = contract
        matrix = runner._contract_repair_matrix(("AC1",))
        self.assertEqual([item["status_before_repair"] for item in matrix],
                         ["missing_or_failed", "previously_passed"])
        self.assertEqual(matrix[1]["given"], "URL http://a")
        self.assertEqual(matrix[1]["then"], "成功保留URL")

    def test_repeat_invariant_is_preflighted_and_tested_first(self) -> None:
        network = create_agent_network("T4", run_id="repeat-preflight-test")
        runner = AgentNetworkRunner(network, object())
        contract = sample_contract()
        contract["decisions"].append({
            "id": "D2", "subject": "幂等性",
            "requirement": "再次迁移不得改变字节", "rationale": "验证重复输入",
        })
        contract["acceptance_cases"].extend([
            {"id": "AC2", "decision_ids": ["D1"], "given": "坏输入",
             "when": "执行一次", "then": "返回错误"},
            {"id": "AC3", "decision_ids": ["D2"], "given": "已有输出",
             "when": "再次执行", "then": "输出字节与第一次相同"},
        ])
        runner.implementation_contract = contract
        self.assertEqual(
            runner._contract_case_execution_order(("AC1", "AC2", "AC3")),
            ("AC3", "AC1", "AC2"),
        )
        instruction = runner._contract_developer_preflight_instruction()
        self.assertIn("AC3", instruction)
        self.assertIn("输出字节", instruction)
        self.assertNotIn('"id": "AC2"', instruction)
        case_instruction = runner._contract_case_execution_instruction(
            "AC3", phase_intro="复测。", correction_attempt=1
        )
        self.assertIn("argv只放选项和参数，不放脚本文件名", case_instruction)
        self.assertIn("按场景累积失败项", case_instruction)
        self.assertIn("补齐冻结decision规定的其他必填前提", case_instruction)
        self.assertIn("不能把重复读取旧输入", case_instruction)

    def test_case_spec_includes_transitive_decision_prerequisite(self) -> None:
        runner = AgentNetworkRunner(create_agent_network("T4", run_id="decision-deps"), object())
        runner.implementation_contract = {
            "decisions": [
                {"id": "D1", "subject": "必填", "requirement": "app.name 必填"},
                {"id": "D2", "subject": "无关", "requirement": "另一项要求"},
                {"id": "D10", "subject": "再迁移", "requirement": "按 D1 校验后允许再次迁移"},
            ],
            "acceptance_cases": [{
                "id": "AC9", "decision_ids": ["D10"],
                "given": "合法已迁移输入", "when": "运行", "then": "成功",
            }],
        }
        spec = runner._implementation_contract_case_spec("AC9")
        self.assertEqual([item["id"] for item in spec["decisions"]], ["D1", "D10"])

    def test_code_generation_uses_current_source_and_delivery_history(self) -> None:
        network = create_agent_network("T4", run_id="code-generation-closure")
        developer_id = network.agents_by_role(Role.DEVELOPER)[0].agent_id
        runner = AgentNetworkRunner(network, object(), delivery_profiles=("executable_code",))
        runner.trace = [
            AgentOutput(developer_id, "developer", 1,
                        "源码交付：\n```python\ndef main(argv):\n    return 0\n```\n"
                        "已登记同一路径的正式入口，提供参数、返回值和可复现执行结果。" * 3, 0, 0),
            AgentOutput(developer_id, "developer", 2,
                        "机器报告已按当前源码哈希登记并完成交接。", 0, 0),
        ]
        runner._current_code_artifact_versions = lambda: {"deliverables/app.py": "sha"}  # type: ignore[method-assign]
        runner._software_artifact_contract_satisfied = lambda *_: True  # type: ignore[method-assign]
        self.assertTrue(runner._functional_alias_contract_satisfied(developer_id, "code_generation"))
        runner.trace = runner.trace[1:]
        self.assertFalse(runner._functional_alias_contract_satisfied(developer_id, "code_generation"))

    async def test_second_remediation_retests_new_hash_and_rereviews(self) -> None:
        network = create_agent_network("T4", run_id="second-remediation-test")
        manager_id = network.agents_by_role(Role.MANAGER)[0].agent_id
        developer_id = network.agents_by_role(Role.DEVELOPER)[0].agent_id
        tester_id = network.agents_by_role(Role.TESTER)[0].agent_id
        reviewer_id = network.agents_by_role(Role.REVIEWER)[0].agent_id
        runner = AgentNetworkRunner(network, object())
        runner.implementation_contract = sample_contract()
        runner.implementation_contract_binding = {"sha256": "contract-sha"}
        versions = {"deliverables/app.py": "source-v1"}
        missing = ["AC1"]
        phases: list[tuple[str, ...]] = []
        repair_instructions: list[str] = []
        owner_verified = [False]

        def agent_output(agent_id: str) -> AgentOutput:
            return AgentOutput(
                agent_id=agent_id,
                role=network.agents[agent_id].spec.role.value,
                round_index=1,
                content="阶段完成",
                prompt_tokens=0,
                completion_tokens=0,
            )

        async def fake_phase(
            agent_ids: tuple[str, ...],
            task: str,
            upstream: dict[str, tuple[AgentOutput, ...]],
            round_index: int,
            instruction: str,
            **kwargs: object,
        ) -> dict[str, AgentOutput]:
            _ = task, upstream, round_index
            tool_names = tuple(kwargs.get("phase_tool_names", ()))
            phases.append(tool_names)
            if "write_text_file" in tool_names:
                repair_instructions.append(instruction)
                versions["deliverables/app.py"] = "source-v2"
            if tool_names == ("inspect_artifacts", "run_python"):
                owner_verified[0] = True
            if tool_names == ("run_python",) and tester_id in agent_ids:
                missing.clear()
            return {agent_id: agent_output(agent_id) for agent_id in agent_ids}

        runner._run_batch_with_phase = fake_phase  # type: ignore[method-assign]
        runner._current_code_artifact_versions = lambda: dict(versions)  # type: ignore[method-assign]
        runner._implementation_contract_acceptance_status = lambda: (  # type: ignore[method-assign]
            not missing,
            tuple(missing),
            (),
        )
        runner._final_review_requires_remediation = lambda *_: True  # type: ignore[method-assign]
        runner._implementation_contract_failure_ledger = lambda *_: (  # type: ignore[method-assign]
            {"acceptance_case_id": "AC1", "actual_result_tail": "failed"},
        )
        runner._restore_unverified_source_rewrites = lambda: None  # type: ignore[method-assign]
        runner._bound_source_paths = lambda _ids: ("deliverables/app.py",)  # type: ignore[method-assign]
        runner._agent_has_execution_evidence = lambda _id, _paths: owner_verified[0]  # type: ignore[method-assign]

        worker_results = {
            developer_id: agent_output(developer_id),
            tester_id: agent_output(tester_id),
            reviewer_id: agent_output(reviewer_id),
        }
        rounds, changed = await runner._run_additional_manager_contract_remediation(
            task="实现并验证",
            manager_results={manager_id: agent_output(manager_id)},
            worker_results=worker_results,
            final_review_ids=(reviewer_id,),
            remediation_ids=(developer_id,),
            latest_reviews={reviewer_id: agent_output(reviewer_id)},
            round_start=10,
        )

        self.assertTrue(changed)
        self.assertIn("逐个对照每个失败AC", repair_instructions[0])
        self.assertIn("debug=yes", repair_instructions[0])
        self.assertIn("run_python", repair_instructions[0])
        self.assertEqual(rounds, 4)
        self.assertEqual(
            phases,
            [
                (
                    "inspect_artifacts",
                    "read_file",
                    "replace_artifact_text",
                    "write_text_file",
                    "register_artifact",
                ),
                ("inspect_artifacts", "run_python"),
                ("run_python",),
                ("inspect_artifacts", "read_file"),
            ],
        )

    async def test_second_remediation_retries_owner_before_tester(self) -> None:
        network = create_agent_network("T4", run_id="owner-retry-test")
        developer_id = network.agents_by_role(Role.DEVELOPER)[0].agent_id
        tester_id = network.agents_by_role(Role.TESTER)[0].agent_id
        reviewer_id = network.agents_by_role(Role.REVIEWER)[0].agent_id
        runner = AgentNetworkRunner(network, object())
        runner.implementation_contract = sample_contract()
        runner.implementation_contract_binding = {"sha256": "contract-sha"}
        versions = {"deliverables/app.py": "old"}
        owner_attempts = [0]
        phases: list[tuple[str, ...]] = []

        def output(agent_id: str) -> AgentOutput:
            return AgentOutput(agent_id, network.agents[agent_id].spec.role.value,
                               1, "阶段完成", 0, 0)

        async def fake_phase(agent_ids, task, upstream, round_index, instruction, **kwargs):
            _ = task, upstream, round_index, instruction
            names = tuple(kwargs.get("phase_tool_names", ()))
            phases.append(names)
            if "write_text_file" in names:
                versions["deliverables/app.py"] = "new"
            if names == ("inspect_artifacts", "run_python"):
                owner_attempts[0] += 1
            return {agent_id: output(agent_id) for agent_id in agent_ids}

        runner._run_batch_with_phase = fake_phase  # type: ignore[method-assign]
        runner._current_code_artifact_versions = lambda: dict(versions)  # type: ignore[method-assign]
        runner._implementation_contract_acceptance_status = lambda: (False, ("AC1",), ())  # type: ignore[method-assign]
        runner._final_review_requires_remediation = lambda *_: True  # type: ignore[method-assign]
        runner._implementation_contract_failure_ledger = lambda *_: ()  # type: ignore[method-assign]
        runner._bound_source_paths = lambda _ids: ("deliverables/app.py",)  # type: ignore[method-assign]
        runner._agent_has_execution_evidence = lambda _id, _paths: owner_attempts[0] >= 2  # type: ignore[method-assign]
        runner._restore_unverified_source_rewrites = lambda: None  # type: ignore[method-assign]
        workers = {agent_id: output(agent_id) for agent_id in (developer_id, tester_id, reviewer_id)}
        await runner._run_additional_manager_contract_remediation(
            task="任务", manager_results={}, worker_results=workers,
            final_review_ids=(reviewer_id,), remediation_ids=(developer_id,),
            latest_reviews={reviewer_id: output(reviewer_id)}, round_start=10,
        )
        self.assertEqual(owner_attempts[0], 2)
        self.assertEqual(phases.count(("run_python",)), 2)

    def test_missing_acceptance_ledger_overrides_reviewer_release_prose(self) -> None:
        network = create_agent_network("T4", run_id="contract-review-override-test")
        reviewer_id = network.agents_by_role(Role.REVIEWER)[0].agent_id
        runner = AgentNetworkRunner(network, object())
        runner.implementation_contract = sample_contract()
        reviewer = AgentOutput(
            agent_id=reviewer_id,
            role="reviewer",
            round_index=1,
            content="静态审查完成，最终明确放行 RELEASE。",
            prompt_tokens=0,
            completion_tokens=0,
        )

        self.assertTrue(
            runner._final_review_requires_remediation(
                {reviewer_id: reviewer},
                (reviewer_id,),
            )
        )

    def test_testing_alias_uses_aggregate_contract_ledger_not_last_case_prose(self) -> None:
        network = create_agent_network("T4", run_id="aggregate-testing-alias-test")
        tester_id = network.agents_by_role(Role.TESTER)[0].agent_id
        runner = AgentNetworkRunner(
            network,
            object(),
            functional_alias_plan={
                "required": True,
                "passed": True,
                "requirements": [
                    {"requirement_id": "testing", "alias_key": "testing"}
                ],
                "assignments": [
                    {
                        "agent_id": tester_id,
                        "alias_key": "testing",
                        "requirement_id": "testing",
                    }
                ],
                "logical_deliverables": [
                    {
                        "logical_id": IMPLEMENTATION_CONTRACT_LOGICAL_ID,
                        "kind": "json_report",
                    }
                ],
            },
        )
        contract = sample_contract()
        contract["acceptance_cases"].append(
            {
                "id": "AC2",
                "decision_ids": ["D1"],
                "given": "debug=no",
                "when": "执行迁移",
                "then": "service.debug 为 false",
            }
        )
        runner.implementation_contract = contract
        runner.implementation_contract_binding = {"sha256": "contract-sha"}
        runner.implementation_contract_required = True
        snapshot = ({"path": "deliverables/app.py", "sha256": "source-sha"},)

        def output(case_id: str, round_index: int, content: str) -> AgentOutput:
            code = (
                "import importlib.util\n"
                "P='deliverables/app.py'\n"
                "spec=importlib.util.spec_from_file_location('app',P)\n"
                "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
                f"CONTRACT='contract-sha'; CASE='{case_id}'\n"
                "result=m.main(['--input','x','--output','y'])\n"
                "if result != 0: raise RuntimeError(result)\n"
            )
            return AgentOutput(
                agent_id=tester_id,
                role="tester",
                round_index=round_index,
                content=content,
                prompt_tokens=0,
                completion_tokens=0,
                tool_calls=(
                    {
                        "name": "run_python",
                        "ok": True,
                        "arguments": {
                            "code": code,
                            "acceptance_case_ids": [case_id],
                        },
                        "artifacts_before": snapshot,
                        "artifacts_after": snapshot,
                    },
                ),
            )

        runner.trace = [
            output("AC1", 1, "AC1 测试用例执行通过，结果和退出码均符合契约。" * 4),
            output(
                "AC2",
                2,
                "AC2 测试用例执行通过；本条只负责当前用例，其他阶段尚未完成。" * 4,
            ),
        ]
        runner._current_code_artifact_versions = lambda: {  # type: ignore[method-assign]
            "deliverables/app.py": "source-sha"
        }

        self.assertTrue(
            runner._functional_alias_contract_satisfied(tester_id, "testing")
        )

    def test_reviewer_alias_uses_contract_hash_and_aggregate_ledger_not_id_spelling(self) -> None:
        network = create_agent_network("T4", run_id="aggregate-review-alias-test")
        reviewer_id = network.agents_by_role(Role.REVIEWER)[0].agent_id
        runner = AgentNetworkRunner(
            network,
            object(),
            functional_alias_plan={
                "assignments": [
                    {
                        "agent_id": reviewer_id,
                        "alias_key": "code_review",
                        "requirement_id": "code_review",
                    }
                ]
            },
            delivery_profiles=("executable_code",),
        )
        contract = sample_contract()
        contract["acceptance_cases"].extend(
            {
                "id": f"AC{i}",
                "decision_ids": ["D1"],
                "given": "输入",
                "when": "执行",
                "then": "通过",
            }
            for i in range(2, 11)
        )
        runner.implementation_contract = contract
        runner.implementation_contract_binding = {"sha256": "contract-sha"}
        runner.implementation_contract_required = True
        runner.trace = [
            AgentOutput(
                agent_id=reviewer_id,
                role="reviewer",
                round_index=1,
                content=(
                    "最终审查结论：PASS。当前冻结契约 contract-sha，AC1-AC10 均由程序账本"
                    "完成验收；当前源码静态审查未发现阻断缺陷，明确放行。" * 3
                ),
                prompt_tokens=0,
                completion_tokens=0,
            )
        ]
        runner._output_inspected_current_artifacts = lambda output: True  # type: ignore[method-assign]
        runner._implementation_contract_acceptance_status = lambda: (  # type: ignore[method-assign]
            True,
            (),
            (),
        )

        self.assertTrue(
            runner._functional_alias_contract_satisfied(reviewer_id, "code_review")
        )

    def test_missing_cases_retest_even_when_developer_keeps_source(self) -> None:
        self.assertEqual(
            AgentNetworkRunner._contract_retest_case_ids_after_remediation(
                ("AC7", "AC9"),
                source_was_revised=False,
            ),
            ("AC7", "AC9"),
        )

    def test_single_case_instruction_is_decision_scoped_and_path_safe(self) -> None:
        network = create_agent_network("T4", run_id="contract-case-prompt-test")
        runner = AgentNetworkRunner(network, object())
        contract = sample_contract()
        contract["decisions"].append(
            {
                "id": "D2",
                "subject": "无关规则",
                "requirement": "不得进入AC1",
                "rationale": "验证裁剪",
            }
        )
        runner.implementation_contract = contract
        runner.implementation_contract_binding = {"sha256": "contract-sha"}
        runner._current_code_artifact_versions = lambda: {  # type: ignore[method-assign]
            "deliverables/app.py": "source-sha"
        }

        instruction = runner._contract_case_execution_instruction(
            "AC1",
            phase_intro="单用例。",
            correction_attempt=2,
        )

        self.assertIn("contract-sha", instruction)
        self.assertIn("debug 必须映射到 service.debug", instruction)
        self.assertNotIn("不得进入AC1", instruction)
        self.assertIn("不得把程序注入的Windows绝对路径复制", instruction)
        self.assertIn("pathlib.Path('deliverables')", instruction)
        self.assertIn("脚本必须少于2500字符", instruction)

    def test_machine_report_retries_only_when_binding_was_not_published(self) -> None:
        old = ("deliverables/report.json", "old-sha", 2)
        self.assertTrue(
            AgentNetworkRunner._report_publish_retry_required(
                old,
                old,
                attempt=1,
                max_attempts=2,
            )
        )
        self.assertFalse(
            AgentNetworkRunner._report_publish_retry_required(
                old,
                ("deliverables/report.json", "new-sha", 3),
                attempt=1,
                max_attempts=2,
            )
        )
        self.assertTrue(
            AgentNetworkRunner._report_publish_retry_required(
                old,
                ("deliverables/report.json", "new-sha", 3),
                authoritative_closure_issues=("overall_status stale",),
                attempt=1,
                max_attempts=2,
            )
        )
        self.assertFalse(
            AgentNetworkRunner._report_publish_retry_required(
                old,
                old,
                attempt=2,
                max_attempts=2,
            )
        )

    def test_machine_report_must_copy_authoritative_closure_snapshot(self) -> None:
        snapshot = {
            "schema_version": "1.0",
            "implementation_contract_sha256": "contract-sha",
            "source_versions": {"deliverables/app.py": "source-sha"},
            "required_acceptance_case_ids": ["AC1", "AC2"],
            "passed_acceptance_case_ids": ["AC1", "AC2"],
            "missing_acceptance_case_ids": [],
            "acceptance_passed": True,
            "reviewer_agent_ids": ["reviewer:1"],
            "reviewer_release_passed": True,
            "expected_overall_status": "passed",
        }
        valid = {
            "overall_status": "passed",
            "authoritative_closure": dict(snapshot),
        }
        self.assertEqual(
            AgentNetworkRunner._machine_report_authoritative_closure_issues(
                valid,
                snapshot,
            ),
            (),
        )

        stale = {
            "overall_status": "partial_release_blocked",
            "authoritative_closure": {
                **snapshot,
                "acceptance_passed": False,
            },
        }
        issues = AgentNetworkRunner._machine_report_authoritative_closure_issues(
            stale,
            snapshot,
        )
        self.assertTrue(any("overall_status" in issue for issue in issues))
        self.assertTrue(any("acceptance_passed" in issue for issue in issues))

    def test_extracts_one_closed_contract_and_rejects_unknown_decision(self) -> None:
        payload = sample_contract()
        parsed = extract_contract(
            "规格正文\n```implementation_contract\n"
            + json.dumps(payload, ensure_ascii=False)
            + "\n```"
        )
        self.assertEqual(parsed["schema_version"], "3.9")
        self.assertEqual(parsed["acceptance_cases"][0]["decision_ids"], ["D1"])

        payload["acceptance_cases"][0]["decision_ids"] = ["D404"]
        with self.assertRaises(ImplementationContractError):
            extract_contract(
                "```implementation_contract\n"
                + json.dumps(payload, ensure_ascii=False)
                + "\n```"
            )

    def test_json_report_example_does_not_count_as_second_contract(self) -> None:
        payload = sample_contract()
        example = '```json\n{"status":"ok","schema_version":2}\n```'
        contract = '```json\n' + json.dumps(payload, ensure_ascii=False) + '\n```'
        self.assertEqual(
            extract_contract(example + '\n' + contract)["objective"],
            payload["objective"],
        )
        nested_example = '```json\n' + json.dumps({"report": payload}) + '\n```'
        self.assertEqual(
            extract_contract(nested_example + '\n' + contract)["objective"],
            payload["objective"],
        )
        with self.assertRaisesRegex(ImplementationContractError, "实际为 2 个"):
            extract_contract(contract + '\n' + contract)
        named = '```implementation_contract\n' + json.dumps(payload, ensure_ascii=False) + '\n```'
        with self.assertRaisesRegex(ImplementationContractError, "实际为 2 个"):
            extract_contract(named + '\n' + contract)

    def test_rejects_cross_case_byte_identity_with_emptying_same_field(self) -> None:
        payload = sample_contract()
        payload["acceptance_cases"][0]["then"] = (
            "输出的 applied_defaults 包含 auth.password"
        )
        payload["acceptance_cases"].append(
            {
                "id": "AC2",
                "decision_ids": ["D1"],
                "given": "AC1 的输出已经存在",
                "when": "把该输出再次作为输入",
                "then": "第二次输出与AC1逐字节相同，applied_defaults为空",
            }
        )

        with self.assertRaisesRegex(
            ImplementationContractError,
            "逐字节相同.*改为空",
        ):
            canonical_contract_json(payload)

    def test_multi_agent_software_plan_declares_scheduler_contract_dependency(self) -> None:
        task = {
            "prompt": "请让需求分析Agent定义规则，代码生成Agent实现 app.py，测试Agent复测。",
            "required_answer_elements": ["修改同一源码并复测"],
            "requires_multi_agent": True,
        }
        alias_plan = {
            "requirements": [
                {"alias_key": "requirements_analysis"},
                {"alias_key": "code_generation"},
                {"alias_key": "testing"},
            ],
            "assignments": [
                {"alias_key": "requirements_analysis", "agent_id": "planner:1"},
                {"alias_key": "code_generation", "agent_id": "developer:1"},
                {"alias_key": "testing", "agent_id": "tester:1"},
            ],
        }
        rows = resolve_logical_deliverables(task, alias_plan)
        by_id = {row["logical_id"]: row for row in rows}
        self.assertTrue(by_id[IMPLEMENTATION_CONTRACT_LOGICAL_ID]["scheduler_managed"])
        self.assertIn(
            IMPLEMENTATION_CONTRACT_LOGICAL_ID,
            by_id["primary_source"]["semantic_dependencies"],
        )

    async def test_precontract_source_cannot_be_rebound_unchanged(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=root,
                    python_workspace_root=root,
                    output_directory="deliverables",
                )
            )
            registry.configure_logical_deliverables(
                [
                    {
                        "logical_id": IMPLEMENTATION_CONTRACT_LOGICAL_ID,
                        "kind": "json_report",
                        "owner": "requirements_analysis",
                        "explicit_path": "implementation_contract.json",
                        "scheduler_managed": True,
                    },
                    {
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "code_generation",
                        "explicit_path": "app.py",
                    },
                ]
            )
            initial = await registry.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "def main():\n    return 0\n",
                    "logical_id": "primary_source",
                    "finalize": True,
                },
            )
            self.assertTrue(initial.ok, initial.output)

            binding = registry.freeze_scheduler_json_artifact(
                IMPLEMENTATION_CONTRACT_LOGICAL_ID,
                canonical_contract_json(sample_contract()) + "\n",
                caller_scope="T4/planner/alias=requirements_analysis/scheduler_contract_freeze",
            )
            self.assertEqual(
                registry.active_implementation_contract_sha256,
                binding["sha256"],
            )
            source = next(
                row
                for row in registry.logical_artifact_bindings()
                if row["logical_id"] == "primary_source"
            )
            self.assertFalse(source["valid"])

            unchanged = await registry.execute(
                "register_artifact",
                {"logical_id": "primary_source", "path": "app.py"},
            )
            self.assertFalse(unchanged.ok)
            self.assertIn("冻结契约之前的原字节", unchanged.output)

            revised = await registry.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "# contract D1\ndef main():\n    return 0\n",
                    "mode": "overwrite",
                    "logical_id": "primary_source",
                    "finalize": True,
                },
            )
            self.assertTrue(revised.ok, revised.output)
            source = next(
                row
                for row in registry.logical_artifact_bindings()
                if row["logical_id"] == "primary_source"
            )
            self.assertTrue(source["valid"])
            self.assertEqual(
                source["implementation_contract_sha256"],
                binding["sha256"],
            )

    async def test_runner_recovers_and_freezes_planner_contract_before_closure(self) -> None:
        prompt = (
            "请让需求分析Agent定义转换规则，代码生成Agent实现 app.py，"
            "测试Agent执行验收，代码检查Agent复审。"
        )
        network = create_agent_network("T4", run_id="contract-freeze-test")
        alias_plan = resolve_functional_aliases(
            prompt,
            network,
            required=True,
        ).to_dict()
        task = {
            "prompt": prompt,
            "required_answer_elements": ["修改同一源码并复测"],
            "requires_multi_agent": True,
        }
        deliverables = resolve_logical_deliverables(task, alias_plan)
        payload = runtime_contract()
        payload["decisions"][0]["rationale"] = "说明" * 4000
        compact = canonical_contract_json(payload, pretty=False) + "\n"
        pretty = canonical_contract_json(payload, pretty=True) + "\n"
        budget = (len(compact) + len(pretty)) // 2
        deliverables = tuple(
            {**item, "size_budget_chars": budget}
            if item.get("logical_id") == IMPLEMENTATION_CONTRACT_LOGICAL_ID else item
            for item in deliverables
        )
        alias_plan["logical_deliverables"] = list(deliverables)

        class FakeClient:
            calls = 0
            audit_calls = 0

            async def complete(self, _messages: object) -> ModelReply:
                if "【冻结前契约一致性检查】" in str(_messages):
                    self.audit_calls += 1
                    assert registry.active_implementation_contract_sha256 is None
                    return ModelReply(content='{"consistent":true,"conflicts":[]}')
                if "定向补丁恢复" in str(_messages):
                    baseline = json.loads(_messages[-1]["content"].split("原始候选：")[-1])
                    return ModelReply(content=json.dumps({"base_sha256": contract_payload_hash(baseline),
                        "edits": [{"op": "set", "path": "/decisions/0/rationale", "value": payload["decisions"][0]["rationale"]}]}, ensure_ascii=False))
                self.calls += 1
                candidate = json.loads(json.dumps(payload))
                if self.calls == 1:
                    candidate["decisions"][0]["rationale"] += "超限" * 1000
                return ModelReply(
                    content=(
                        "需求规格已收口。\n```implementation_contract\n"
                        + json.dumps(candidate, ensure_ascii=False)
                        + "\n```"
                    )
                )

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=root,
                    python_workspace_root=root,
                    output_directory="deliverables",
                )
            )
            registry.configure_logical_deliverables(deliverables)
            runner = AgentNetworkRunner(
                network,
                FakeClient(),
                tool_registry=registry,
                functional_alias_plan=alias_plan,
                delivery_profiles=("executable_code", "feedback_revision_loop"),
            )
            outputs = await runner._ensure_implementation_contract(
                prompt,
                {},
                round_index=1,
            )
            planner_id = network.agents_by_role(Role.PLANNER)[0].agent_id
            self.assertIn(planner_id, outputs)
            self.assertIsNotNone(runner.implementation_contract)
            self.assertEqual(
                runner.implementation_contract_binding["sha256"],
                registry.active_implementation_contract_sha256,
            )
            self.assertTrue(
                (root / "deliverables" / "implementation_contract.json").is_file()
            )
            saved = (root / "deliverables" / "implementation_contract.json").read_text(encoding="utf-8")
            self.assertEqual(saved, compact)
            self.assertLessEqual(len(saved), budget)
            self.assertGreater(len(pretty), budget)
            self.assertEqual(runner.model_client.audit_calls, 1)

    async def test_contract_format_and_semantic_recoveries_have_separate_budgets(self) -> None:
        prompt = (
            "请让需求分析Agent定义转换规则，代码生成Agent实现 app.py，"
            "测试Agent执行验收，代码检查Agent复审。"
        )
        network = create_agent_network("T4", run_id="contract-recovery-budget-test")
        alias_plan = resolve_functional_aliases(prompt, network, required=True).to_dict()
        task = {
            "prompt": prompt,
            "required_answer_elements": ["修改同一源码并复测"],
            "requires_multi_agent": True,
        }
        deliverables = resolve_logical_deliverables(task, alias_plan)
        alias_plan["logical_deliverables"] = list(deliverables)
        planner_id = network.agents_by_role(Role.PLANNER)[0].agent_id

        def fenced(payload: dict) -> str:
            return (
                "规格正文\n```implementation_contract\n"
                + json.dumps(payload, ensure_ascii=False)
                + "\n```"
            )

        uncovered = runtime_contract()
        uncovered["behavior_rules"][0]["decision_ids"] = ["D404"]
        multiple = fenced(sample_contract()) + "\n" + fenced(sample_contract())
        responses = [multiple, fenced(uncovered), json.dumps({
            "base_sha256": contract_payload_hash(uncovered),
            "edits": [{"op": "set", "path": "/behavior_rules/0/decision_ids", "value": ["D1"]}],
        })]

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=root,
                    python_workspace_root=root,
                    output_directory="deliverables",
                )
            )
            registry.configure_logical_deliverables(deliverables)
            runner = AgentNetworkRunner(
                network,
                object(),
                tool_registry=registry,
                functional_alias_plan=alias_plan,
                delivery_profiles=("executable_code", "feedback_revision_loop"),
            )
            initial = AgentOutput(
                agent_id=planner_id,
                role="planner",
                round_index=1,
                content=multiple,
                prompt_tokens=0,
                completion_tokens=0,
            )
            runner.trace.append(initial)
            calls: list[str] = []

            async def fake_recovery(
                _agent_ids: object,
                _task: object,
                _upstream: object,
                _round_index: object,
                instruction: str,
                **_kwargs: object,
            ) -> dict[str, AgentOutput]:
                if "【冻结前契约一致性检查】" in instruction:
                    audit_id = _agent_ids[0]
                    return {audit_id: AgentOutput(audit_id, "reviewer", 2,
                        '{"consistent":true,"conflicts":[]}', 0, 0)}
                calls.append(instruction)
                output = AgentOutput(
                    agent_id=planner_id,
                    role="planner",
                    round_index=2,
                    content=responses[len(calls) - 1],
                    prompt_tokens=0,
                    completion_tokens=0,
                )
                runner.trace.append(output)
                return {planner_id: output}

            runner._run_batch_with_phase = fake_recovery  # type: ignore[method-assign]
            closed = await runner._ensure_implementation_contract(
                prompt,
                {planner_id: initial},
                round_index=2,
            )

            self.assertIn(planner_id, closed)
            self.assertEqual(len(calls), 3)
            self.assertIn("format恢复", calls[0])
            self.assertIn("format恢复", calls[1])
            self.assertIn("semantic恢复", calls[2])
            self.assertIn("定向补丁恢复", calls[2])
            for instruction in calls[:2]:
                self.assertIn("不要重写规格正文", instruction)
                self.assertIn("沿用上一候选的接口", instruction)
                self.assertNotIn("只重新交付完整需求规格", instruction)
                self.assertIn("接口JSON对象模式", instruction)
            self.assertIsNotNone(runner.implementation_contract)


if __name__ == "__main__":
    unittest.main()

