from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_tools import ToolConfig, ToolRegistry
from agent_system import Role, create_agent_network
from delivery_profiles import resolve_logical_deliverables
from functional_aliases import resolve_functional_aliases
from implementation_contract import (
    IMPLEMENTATION_CONTRACT_LOGICAL_ID,
    ImplementationContractError,
    canonical_contract_json,
    contract_prompt,
    extract_contract,
)
from run_agent_network import AgentNetworkRunner, AgentOutput, ModelReply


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


class ImplementationContractTests(unittest.IsolatedAsyncioTestCase):
    def test_contract_prompt_requires_bidirectional_decision_coverage(self) -> None:
        prompt = contract_prompt()
        self.assertIn("每个decision ID都必须至少出现在一个acceptance case", prompt)
        self.assertIn("只能在回复最末尾输出唯一一份契约代码块", prompt)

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
        self.assertEqual(parsed["schema_version"], "1.2")
        self.assertEqual(parsed["acceptance_cases"][0]["decision_ids"], ["D1"])

        payload["acceptance_cases"][0]["decision_ids"] = ["D404"]
        with self.assertRaises(ImplementationContractError):
            extract_contract(
                "```implementation_contract\n"
                + json.dumps(payload, ensure_ascii=False)
                + "\n```"
            )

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
        alias_plan["logical_deliverables"] = list(deliverables)

        class FakeClient:
            async def complete(self, _messages: object) -> ModelReply:
                return ModelReply(
                    content=(
                        "需求规格已收口。\n```implementation_contract\n"
                        + json.dumps(sample_contract(), ensure_ascii=False)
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

        uncovered = sample_contract()
        uncovered["decisions"].append(
            {
                "id": "D2",
                "subject": "CLI",
                "requirement": "提供 --help",
                "rationale": "接口可发现",
            }
        )
        multiple = fenced(sample_contract()) + "\n" + fenced(sample_contract())
        responses = [multiple, fenced(uncovered), fenced(sample_contract())]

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
            self.assertIsNotNone(runner.implementation_contract)


if __name__ == "__main__":
    unittest.main()

