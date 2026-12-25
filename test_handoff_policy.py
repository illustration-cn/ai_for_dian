from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from agent_tools import ToolConfig, ToolRegistry
from agent_system import Role, TOPOLOGIES, create_agent_network
from functional_aliases import resolve_functional_aliases
from delivery_profiles import resolve_logical_deliverables
from handoff_policy import (
    HANDOFF_POLICY_VERSION,
    render_handoff_contract,
    render_manager_alias_bindings,
    render_shared_software_contract,
)
from run_agent_network import AgentNetworkRunner, AgentOutput, ModelReply


class HandoffPolicyTests(unittest.TestCase):
    def test_standalone_markdown_blocked_verdict_triggers_remediation(self) -> None:
        standalone = AgentOutput(
            agent_id="reviewer:1",
            role="reviewer",
            round_index=3,
            content=(
                "## 最终结论\n\n"
                "# **BLOCKED（不放行）**\n\n"
                "当前哈希仍有可定位的阻断缺陷。"
            ),
            prompt_tokens=0,
            completion_tokens=0,
        )
        historical = AgentOutput(
            agent_id="reviewer:1",
            role="reviewer",
            round_index=3,
            content="此前为 BLOCKED，本轮已经逐项关闭并明确放行。",
            prompt_tokens=0,
            completion_tokens=0,
        )

        self.assertTrue(AgentNetworkRunner._output_declares_blocked(standalone))
        self.assertFalse(AgentNetworkRunner._output_declares_blocked(historical))

    def test_final_reviewer_ruling_blocks_remediation_alias_and_report(self) -> None:
        network = create_agent_network("T4", run_id="final-review-ruling")
        reviewer_id = network.agents_by_role(Role.REVIEWER)[0].agent_id
        runner = AgentNetworkRunner(
            network,
            object(),
            functional_alias_plan={
                "assignments": [{"agent_id": reviewer_id, "alias_key": "code_review"}]
            },
            delivery_profiles=("executable_code",),
        )
        blocked = AgentOutput(
            agent_id=reviewer_id,
            role="reviewer",
            round_index=26,
            content=(
                "当前源码审查与契约核对完成，仍有未关闭的同路径覆盖缺陷。\n"
                "- **最终裁定**：❌ **BLOCKED，不予放行。**"
            ),
            prompt_tokens=0,
            completion_tokens=0,
        )
        runner.trace = [blocked]
        runner._implementation_contract_acceptance_status = lambda: (True, (), ())  # type: ignore[method-assign]
        runner._current_code_artifact_versions = lambda: {"deliverables/app.py": "sha"}  # type: ignore[method-assign]
        runner._output_inspected_current_artifacts = lambda _output: True  # type: ignore[method-assign]

        self.assertTrue(runner._output_declares_blocked(blocked))
        self.assertTrue(runner._final_review_requires_remediation(
            {reviewer_id: blocked}, (reviewer_id,)
        ))
        self.assertFalse(runner._functional_alias_contract_satisfied(reviewer_id, "code_review"))
        snapshot = runner._authoritative_closure_snapshot()
        self.assertFalse(snapshot["reviewer_release_passed"])
        self.assertEqual(snapshot["expected_overall_status"], "partial_release_blocked")

        historical = AgentOutput(
            agent_id=reviewer_id,
            role="reviewer",
            round_index=27,
            content="此前最终裁定为 BLOCKED；现已复审并明确放行。",
            prompt_tokens=0,
            completion_tokens=0,
        )
        self.assertFalse(runner._output_declares_blocked(historical))

    def test_behavior_recovery_uses_runtime_output_and_accepts_multiple_oracles(self) -> None:
        runner = AgentNetworkRunner.__new__(AgentNetworkRunner)
        runner._current_code_artifact_versions = lambda: {
            "deliverables/app.py": "abc"
        }
        runner._entrypoints_for_artifact_paths = lambda _paths: ("main",)  # type: ignore[method-assign]
        instruction = runner._behavior_evidence_recovery_instruction()
        self.assertIn("deliverables/.runtime/", instruction)
        self.assertNotIn("selftest_tmp/", instruction)
        self.assertIn("unittest", instruction)
        self.assertIn("条件失败抛错或非零退出", instruction)
        self.assertIn("不要求把临时检查代码", instruction)
        self.assertIn("严禁使用subprocess", instruction)
        self.assertIn("importlib直接加载", instruction)
        self.assertIn("程序生成的执行目标", instruction)
        self.assertIn('"entrypoints": ["main"]', instruction)

    def test_entrypoint_result_gate_accepts_multi_case_failure_collector(self) -> None:
        code = (
            "import migrate_config as m\n"
            "P='deliverables/migrate_config.py'\n"
            "cases={'a': ['--input','a'], 'b': ['--input','b']}\n"
            "results={}\n"
            "for name, argv in cases.items():\n"
            " results[name]=m.main(argv)\n"
            "bad=[]\n"
            "def check(ok, label):\n"
            " if not ok: bad.append(label)\n"
            "check(results['a']==0, 'a')\n"
            "check(results['b']==0, 'b')\n"
            "if bad: raise AssertionError(bad)\n"
        )
        self.assertTrue(
            AgentNetworkRunner._python_code_checks_entrypoint_result(code, ("main",))
        )
        self.assertTrue(
            AgentNetworkRunner._python_code_exercises_business_behavior(
                code, ("deliverables/migrate_config.py",)
            )
        )
        self.assertFalse(
            AgentNetworkRunner._python_code_checks_entrypoint_result(
                code.replace("if bad: raise AssertionError(bad)", "print(bad)"),
                ("main",),
            )
        )

    def test_late_unverified_primary_rewrite_restores_last_verified_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=root,
                    python_workspace_root=root,
                    output_directory="deliverables",
                    enable_python=True,
                )
            )
            registry.configure_logical_deliverables(
                [
                    {
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "code_generation",
                        "explicit_path": "deliverables/app.py",
                    }
                ]
            )
            source_path = root / "deliverables" / "app.py"
            source_path.parent.mkdir(parents=True)
            verified = b"def main():\n    return 0\n"
            source_path.write_bytes(verified)
            registry._register_artifact(
                "primary_source",
                "deliverables/app.py",
                "T4/developer/alias=code_generation",
            )

            network = create_agent_network("T4", run_id="checkpoint-test")
            developer_id = network.agents_by_role(Role.DEVELOPER)[0].agent_id
            tester_id = network.agents_by_role(Role.TESTER)[0].agent_id
            runner = AgentNetworkRunner.__new__(AgentNetworkRunner)
            runner.network = network
            runner.tool_registry = registry
            runner.functional_alias_plan = {
                "logical_deliverables": [
                    {
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "code_generation",
                    }
                ]
            }
            runner.functional_alias_assignments = {
                developer_id: {"alias_key": "code_generation"},
                tester_id: {"alias_key": "testing"},
            }
            runner.verified_artifact_checkpoints = {}
            runner.verified_artifact_restorations = []
            verified_sha = hashlib.sha256(verified).hexdigest()
            runner._agent_has_execution_evidence = lambda _agent_id, _paths=(): (
                registry.logical_artifact_bindings()[0].get("sha256")
                == verified_sha
            )

            runner._capture_verified_source_checkpoints()
            self.assertIn("primary_source", runner.verified_artifact_checkpoints)
            source_path.write_bytes(b"def main():\n    return 2\n")
            runner._restore_unverified_source_rewrites()

            self.assertEqual(source_path.read_bytes(), verified)
            self.assertEqual(len(runner.verified_artifact_restorations), 1)
            self.assertEqual(
                runner.verified_artifact_restorations[0]["required_agent_ids"],
                [developer_id, tester_id],
            )

    def test_manager_verifier_requires_a_frozen_entrypoint_and_fixture(self) -> None:
        class Registry:
            @staticmethod
            def logical_artifact_bindings():
                return [
                    {"logical_id": "primary_source", "valid": True},
                    {"logical_id": "verification_fixture", "valid": True},
                ]

        runner = AgentNetworkRunner.__new__(AgentNetworkRunner)
        runner.tool_registry = Registry()
        runner.functional_alias_plan = {
            "logical_deliverables": [
                {"logical_id": "primary_source", "kind": "source_code"}
            ]
        }
        self.assertFalse(runner._registered_entrypoint_verifier_available())

        runner.functional_alias_plan = {
            "logical_deliverables": [
                {
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "public_contract": {"entrypoint": "diagnose"},
                },
                {"logical_id": "verification_fixture", "kind": "fixture"},
            ]
        }
        self.assertTrue(runner._registered_entrypoint_verifier_available())

    def test_fixed_topology_snapshot_is_unchanged(self) -> None:
        expected = {
            "T0": ("single", (Role.GENERALIST,), ()),
            "T1": (
                "dag",
                (Role.PLANNER, Role.DEVELOPER, Role.TESTER, Role.INTEGRATOR),
                (
                    (Role.PLANNER, Role.INTEGRATOR),
                    (Role.DEVELOPER, Role.INTEGRATOR),
                    (Role.TESTER, Role.INTEGRATOR),
                ),
            ),
            "T2": (
                "dag",
                (
                    Role.PLANNER,
                    Role.RESEARCHER,
                    Role.DEVELOPER,
                    Role.TESTER,
                    Role.INTEGRATOR,
                ),
                (
                    (Role.PLANNER, Role.RESEARCHER),
                    (Role.RESEARCHER, Role.DEVELOPER),
                    (Role.DEVELOPER, Role.TESTER),
                    (Role.TESTER, Role.INTEGRATOR),
                ),
            ),
            "T3": (
                "cyclic",
                (Role.PLANNER, Role.DEVELOPER, Role.TESTER, Role.REVIEWER),
                (
                    (Role.PLANNER, Role.DEVELOPER),
                    (Role.DEVELOPER, Role.PLANNER),
                    (Role.PLANNER, Role.REVIEWER),
                    (Role.REVIEWER, Role.PLANNER),
                    (Role.DEVELOPER, Role.TESTER),
                    (Role.TESTER, Role.DEVELOPER),
                    (Role.TESTER, Role.REVIEWER),
                    (Role.REVIEWER, Role.TESTER),
                ),
            ),
        }
        for topology_id, (mode, nodes, edges) in expected.items():
            spec = TOPOLOGIES[topology_id]
            self.assertEqual(spec.mode, mode)
            self.assertEqual(spec.nodes, nodes)
            self.assertEqual(spec.edges, edges)

        t4 = TOPOLOGIES["T4"]
        self.assertEqual(t4.mode, "manager")
        self.assertEqual(
            t4.nodes,
            (
                Role.MANAGER,
                Role.PLANNER,
                Role.RESEARCHER,
                Role.DEVELOPER,
                Role.TESTER,
                Role.REVIEWER,
            ),
        )
        self.assertEqual(len(t4.edges), 10)
        self.assertEqual(
            set(t4.edges),
            {
                edge
                for worker in t4.nodes[1:]
                for edge in ((Role.MANAGER, worker), (worker, Role.MANAGER))
            },
        )

    def test_t1_parallel_roles_do_not_claim_cross_handoff(self) -> None:
        text = render_handoff_contract(
            "T1",
            "tester",
            round_index=1,
            outgoing=("integrator",),
        )
        self.assertIn("彼此并行", text)
        self.assertIn("不得声称测试了并行Developer", text)
        self.assertIn(HANDOFF_POLICY_VERSION, text)

    def test_t2_tester_carries_pipeline_context_to_integrator(self) -> None:
        text = render_handoff_contract(
            "T2",
            "tester",
            round_index=1,
            incoming=("developer",),
            outgoing=("integrator",),
        )
        self.assertIn("严格流水线", text)
        self.assertIn("随测试结果一并传给Integrator", text)

    def test_t3_requires_versioned_feedback(self) -> None:
        text = render_handoff_contract("T3", "developer", round_index=2)
        self.assertIn("上一轮相邻节点", text)
        self.assertIn("前后版本和差异", text)

    def test_t4_manager_coordinates_without_replacing_workers(self) -> None:
        text = render_handoff_contract("T4", "manager", round_index=2)
        self.assertIn("Manager只协调", text)
        self.assertIn("覆盖矩阵", text)
        self.assertIn("不能亲自补写", text)

    def test_t4_worker_hands_artifacts_back_to_manager(self) -> None:
        text = render_handoff_contract(
            "T4",
            "tester",
            round_index=2,
            incoming=("manager",),
            outgoing=("manager",),
            has_functional_alias=True,
            delivery_profiles=("shared_code_artifact",),
        )
        self.assertIn("只与Manager通信", text)
        self.assertIn("真实路径和稳定产物身份", text)
        self.assertIn("授权并要求你完整交付", text)
        self.assertIn("不能作为拒绝该产物的理由", text)

    def test_text_handoff_requires_semantics_without_file_metadata(self) -> None:
        text = render_handoff_contract(
            "T4",
            "reviewer",
            round_index=1,
            outgoing=("manager",),
        )
        self.assertIn("信息完整性，不限制固定标题", text)
        self.assertIn("不得要求无意义的路径、版本、哈希或执行命令", text)
        self.assertNotIn("必须给出下游可读取的真实路径和稳定产物身份", text)

    def test_code_handoff_requires_real_artifact_and_execution_evidence(self) -> None:
        text = render_handoff_contract(
            "T2",
            "developer",
            round_index=1,
            delivery_profiles=("executable_code", "shared_code_artifact"),
        )
        self.assertIn("必须给出下游可读取的真实路径和稳定产物身份", text)
        self.assertIn("同一路径的新SHA-256", text)
        self.assertIn("实际命令、结果或退出状态", text)

    def test_feedback_handoff_preserves_revision_relationship(self) -> None:
        text = render_handoff_contract(
            "T3",
            "tester",
            round_index=2,
            delivery_profiles=("feedback_revision_loop",),
        )
        self.assertIn("初始产物和首次测试", text)
        self.assertIn("发现问题时", text)
        self.assertIn("修改同一产物并记录差异", text)

    def test_manager_alias_roster_is_authoritative(self) -> None:
        text = render_manager_alias_bindings(
            (
                {
                    "requirement_id": "knowledge_analysis",
                    "functional_alias": "知识分析Agent",
                    "fixed_role": "reviewer",
                    "agent_id": "run:reviewer:1",
                },
            )
        )
        self.assertIn("功能别名权威绑定表", text)
        self.assertIn("知识分析Agent", text)
        self.assertIn("固定角色=reviewer", text)
        self.assertIn("不得改派", text)
        self.assertIn("文本型别名", text)
        self.assertIn("不得额外要求其读取工作区", text)

    def test_t4_software_aliases_share_one_generic_artifact_chain(self) -> None:
        code_text = render_shared_software_contract(
            topology_id="T4",
            role="reviewer",
            functional_alias_key="code_diagnosis",
            logical_deliverables=(
                {
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "support_role:developer",
                    "explicit_path": None,
                    "path_policy": "first_successful_write_locks_path",
                },
            ),
        )
        self.assertIn("T4通用共享制品契约", code_text)
        self.assertIn("first_successful_write_locks_path", code_text)
        self.assertIn("不预设", code_text)
        self.assertNotIn("diagnosis/agents", code_text)

        manager_text = render_shared_software_contract(
            topology_id="T4",
            role="manager",
            functional_alias_key="summary",
            round_index=4,
            total_rounds=4,
        )
        self.assertIn("仍只负责协调和汇总", manager_text)
        self.assertIn("登记其实际路径", manager_text)
        self.assertIn("不得替其他别名编写缺失源码", manager_text)
        self.assertIn("不得猜路径", manager_text)
        self.assertIn("不得再写‘后续执行’", manager_text)

        dependency_text = render_shared_software_contract(
            topology_id="T4",
            role="researcher",
            functional_alias_key="dependency_diagnosis",
            round_index=4,
            total_rounds=4,
        )
        self.assertIn("同一路径", dependency_text)
        self.assertIn("不得把源码、补丁或待办事项转交Manager", dependency_text)

    def test_component_owner_and_integrator_receive_dependency_contract(self) -> None:
        deliverables = (
            {
                "logical_id": "dependency_diagnosis_component",
                "kind": "source_code",
                "owner": "dependency_diagnosis",
                "explicit_path": None,
                "path_policy": "first_successful_write_locks_path",
                "component_contract": {
                    "family": "diagnostic_component_v1",
                    "entrypoint": "diagnose",
                    "scope": "依赖",
                    "input": "project_dir: str, error_log: str",
                    "output": "list[dict]",
                    "read_only": True,
                },
            },
            {
                "logical_id": "primary_source",
                "kind": "source_code",
                "owner": "support_role:developer",
                "explicit_path": None,
                "path_policy": "first_successful_write_locks_path",
                "depends_on": ["dependency_diagnosis_component"],
            },
        )
        owner_text = render_shared_software_contract(
            topology_id="T4",
            role="researcher",
            functional_alias_key="dependency_diagnosis",
            logical_deliverables=deliverables,
        )
        developer_text = render_shared_software_contract(
            topology_id="T4",
            role="developer",
            functional_alias_key=None,
            logical_deliverables=deliverables,
        )

        self.assertIn("entrypoint=diagnose", owner_text)
        self.assertIn("dependency_diagnosis_component", owner_text)
        self.assertIn("必须按其组件契约创建、登记并自测", owner_text)
        self.assertIn("depends_on=dependency_diagnosis_component", developer_text)
        self.assertIn("实际加载并调用", developer_text)

    def test_non_t4_does_not_receive_t4_shared_project_contract(self) -> None:
        self.assertEqual(
            render_shared_software_contract(
                topology_id="T2",
                role="developer",
                functional_alias_key="code_diagnosis",
            ),
            "",
        )

    def test_developer_receives_live_component_interface_handoff(self) -> None:
        network = create_agent_network("T4", run_id="interface-handoff-test")
        developer_id = network.agents_by_role(Role.DEVELOPER)[0].agent_id
        component = {
            "logical_id": "dependency_diagnosis_component",
            "kind": "source_code",
            "owner": "dependency_diagnosis",
            "component_contract": {
                "entrypoint": "diagnose",
                "input": "project_dir: str, error_log: str",
                "output": "list[dict]",
                "field_constraints": {"priority": "1-5"},
            },
        }
        primary = {
            "logical_id": "primary_source",
            "kind": "source_code",
            "owner": "support_role:developer",
            "depends_on": ["dependency_diagnosis_component"],
        }
        fixture = {
            "logical_id": "verification_fixture",
            "kind": "fixture",
            "owner": "support_role:developer",
        }

        class BindingRegistry:
            @staticmethod
            def logical_artifact_bindings() -> list[dict[str, object]]:
                return [
                    {
                        "logical_id": "dependency_diagnosis_component",
                        "kind": "source_code",
                        "path": "dependency/component.py",
                        "sha256": "a" * 64,
                        "valid": True,
                    }
                ]

        runner = AgentNetworkRunner(
            network,
            object(),
            functional_alias_plan={
                "assignments": [],
                "logical_deliverables": [component, primary, fixture],
            },
        )
        runner.tool_registry = BindingRegistry()  # type: ignore[assignment]
        handoff = runner._artifact_interface_handoff_text(developer_id)

        self.assertIn("dependency_diagnosis_component", handoff)
        self.assertIn("dependency/component.py", handoff)
        self.assertIn("diagnose", handoff)
        self.assertIn('"priority": "1-5"', handoff)
        self.assertIn("primary_source", handoff)
        self.assertEqual(
            runner._missing_owned_formal_ids(developer_id),
            ("primary_source", "verification_fixture"),
        )
        self.assertEqual(
            runner._required_behavior_artifact_paths(developer_id),
            (),
            "未登记自有主入口时不得回退验证其他 Agent 的组件",
        )


class HandoffRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_t4_report_closure_resolves_declared_owner_not_manager(self) -> None:
        network = create_agent_network("T4", run_id="report-owner-test")
        developer_id = network.agents_by_role(Role.DEVELOPER)[0].agent_id
        manager_id = network.agents_by_role(Role.MANAGER)[0].agent_id
        runner = AgentNetworkRunner.__new__(AgentNetworkRunner)
        runner.network = network
        runner.functional_alias_assignments = {
            developer_id: {"alias_key": "code_generation"},
            manager_id: {"alias_key": "summary"},
        }
        runner.functional_alias_plan = {
            "logical_deliverables": [
                {
                    "logical_id": "machine_readable_report",
                    "kind": "json_report",
                    "owner": "code_generation",
                }
            ]
        }

        self.assertEqual(
            runner._logical_deliverable_owner_ids(
                "machine_readable_report",
                kind="json_report",
            ),
            (developer_id,),
        )

    async def test_non_manager_closure_orders_registration_evidence_and_report(self) -> None:
        network = create_agent_network("T1", run_id="non-manager-closure-test")
        developer_id = network.agents_by_role(Role.DEVELOPER)[0].agent_id
        tester_id = network.agents_by_role(Role.TESTER)[0].agent_id
        integrator_id = network.agents_by_role(Role.INTEGRATOR)[0].agent_id
        runner = AgentNetworkRunner.__new__(AgentNetworkRunner)
        runner.network = network
        runner.tool_registry = object()
        runner.delivery_profiles = ("software_project_delivery",)
        runner.functional_alias_plan = {
            "logical_deliverables": [
                {
                    "logical_id": "code_diagnosis_component",
                    "kind": "source_code",
                    "component_contract": {"entrypoint": "diagnose"},
                },
                {"logical_id": "primary_source", "kind": "source_code"},
                {"logical_id": "verification_fixture", "kind": "fixture"},
                {"logical_id": "machine_readable_report", "kind": "json_report"},
            ]
        }
        state = {
            "component": False,
            "source": False,
            "fixture": False,
            "evidence": False,
            "report": False,
        }
        phases: list[str] = []
        phase_primary_source_first: dict[str, bool] = {}

        def output(agent_id: str, content: str = "done") -> AgentOutput:
            return AgentOutput(
                agent_id=agent_id,
                role=network.agents[agent_id].spec.role.value,
                round_index=2,
                content=content,
                prompt_tokens=0,
                completion_tokens=0,
            )

        def missing(agent_id: str, *, kinds: tuple[str, ...]) -> tuple[str, ...]:
            if kinds == ("source_code",) and agent_id == developer_id:
                missing_ids = []
                if not state["component"]:
                    missing_ids.append("code_diagnosis_component")
                if not state["source"]:
                    missing_ids.append("primary_source")
                return tuple(missing_ids)
            if kinds == ("fixture",) and agent_id == developer_id and not state["fixture"]:
                return ("verification_fixture",)
            if kinds == ("json_report",) and agent_id == integrator_id and not state["report"]:
                return ("machine_readable_report",)
            return ()

        async def run_phase(
            agent_ids: tuple[str, ...],
            _task: str,
            _upstream: object,
            _round_index: int,
            instruction: str,
            **kwargs: object,
        ) -> dict[str, AgentOutput]:
            phases.append(instruction)
            if "component source" in instruction:
                state["component"] = True
                phase_primary_source_first["component"] = bool(
                    kwargs.get("phase_primary_source_first")
                )
            elif "remaining source" in instruction:
                state["source"] = True
                phase_primary_source_first["source"] = bool(
                    kwargs.get("phase_primary_source_first")
                )
            elif "verification fixture" in instruction:
                state["fixture"] = True
                phase_primary_source_first["fixture"] = bool(
                    kwargs.get("phase_primary_source_first")
                )
            elif "独立执行证据收口" in instruction:
                state["evidence"] = True
            elif "结构化报告正式收口" in instruction:
                state["report"] = True
            return {agent_id: output(agent_id) for agent_id in agent_ids}

        runner._missing_owned_formal_ids = missing  # type: ignore[method-assign]
        runner._agent_owns_component_source = lambda _agent_id: False  # type: ignore[method-assign]
        runner._evidence_prerequisites_registered = lambda _agent_id: state["fixture"]  # type: ignore[method-assign]
        runner._software_worker_needs_execution_retry = (  # type: ignore[method-assign]
            lambda agent_id, _output: agent_id == tester_id and not state["evidence"]
        )
        runner._behavior_evidence_recovery_instruction = lambda: "真实调用并断言结果。"  # type: ignore[method-assign]
        runner._run_batch_with_phase = run_phase  # type: ignore[method-assign]

        initial = {agent_id: output(agent_id, "initial") for agent_id in network.agents}
        closed = await runner._close_non_manager_artifact_delivery(
            "software task",
            initial,
            round_index=2,
        )

        self.assertTrue(all(state.values()))
        self.assertEqual(set(closed), set(network.agents))
        order = "\n".join(phases)
        self.assertLess(order.index("remaining source"), order.index("verification fixture"))
        self.assertLess(order.index("verification fixture"), order.index("独立执行证据收口"))
        self.assertLess(order.index("独立执行证据收口"), order.index("结构化报告正式收口"))
        self.assertIn("只读 inspect_artifacts", phases[-1])
        self.assertEqual(
            phase_primary_source_first,
            {"component": False, "source": True, "fixture": True},
            "组件阶段必须先于主入口且不可被主入口优先门禁阻塞",
        )

    async def test_runner_injects_contract_and_records_version(self) -> None:
        class FakeClient:
            def __init__(self) -> None:
                self.system_messages: list[str] = []

            async def complete(self, messages: object) -> ModelReply:
                self.system_messages.append(messages[0]["content"])
                return ModelReply(content="交付状态：完成；交付物：可核验结果。")

        client = FakeClient()
        report = await AgentNetworkRunner(
            create_agent_network("T1", run_id="handoff-contract-test"),
            client,
            delivery_profiles=("executable_code",),
        ).run("中性测试任务")

        self.assertEqual(report.handoff_policy_version, HANDOFF_POLICY_VERSION)
        self.assertEqual(len(client.system_messages), 4)
        self.assertTrue(
            all("角色边界与交接契约" in value for value in client.system_messages)
        )
        self.assertTrue(any("彼此并行" in value for value in client.system_messages))
        self.assertTrue(any("逐一登记" in value for value in client.system_messages))
        self.assertTrue(
            all("真实路径和稳定产物身份" in value for value in client.system_messages)
        )

    async def test_t4_manager_receives_complete_alias_roster(self) -> None:
        prompt = (
            "请让一个 Agent 分析需要掌握的知识，一个 Agent 查找免费学习资料，"
            "另一个 Agent 制定四周学习计划。"
        )
        network = create_agent_network("T4", run_id="manager-roster-test")
        alias_plan = resolve_functional_aliases(
            prompt,
            network,
            required=True,
        ).to_dict()
        class FakeClient:
            def __init__(self) -> None:
                self.manager_system_messages: list[str] = []

            async def complete(self, messages: object) -> ModelReply:
                if "你是协调 Agent" in messages[0]["content"]:
                    self.manager_system_messages.append(messages[0]["content"])
                return ModelReply(
                    content=(
                        "完整交付：包含明确正文、事实依据、下游接收方、验收条件和风险说明。"
                        "本轮产物足够详细，可供后续角色直接核验并继续执行，不是占位或计划。"
                    )
                )

        client = FakeClient()
        report = await AgentNetworkRunner(
            network,
            client,
            functional_alias_plan=alias_plan,
        ).run(prompt, max_rounds=1)

        self.assertEqual(report.handoff_policy_version, HANDOFF_POLICY_VERSION)
        self.assertEqual(len(client.manager_system_messages), 2)
        for message in client.manager_system_messages:
            self.assertIn("功能别名权威绑定表", message)
            for assignment in alias_plan["assignments"]:
                self.assertIn(str(assignment["requirement_id"]), message)
                self.assertIn(str(assignment["agent_id"]), message)

    async def test_t4_software_delivery_retries_worker_evidence_without_forced_verifier(self) -> None:
        prompt = (
            "请实现环境诊断Agent、依赖诊断Agent、代码诊断Agent和汇总Agent，"
            "生成可独立运行的软件项目和JSON报告。"
        )
        network = create_agent_network("T4", run_id="software-closure-test")
        alias_plan = resolve_functional_aliases(
            prompt,
            network,
            required=True,
        ).to_dict()
        alias_plan["logical_deliverables"] = list(
            resolve_logical_deliverables(
                {
                    "prompt": prompt,
                    "required_answer_elements": ["独立运行软件项目和JSON报告"],
                },
                alias_plan,
            )
        )

        class FakeClient:
            def __init__(self) -> None:
                self.calls: list[tuple[str, str]] = []

            async def complete(self, messages: object) -> ModelReply:
                system = messages[0]["content"]
                user = messages[-1]["content"]
                self.calls.append((system, user))
                successful_tool = ({
                    "name": "run_python",
                    "arguments": {
                        "code": "def run(): return True\nassert run() is True"
                    },
                    "ok": True,
                    "output": "exit_code=0",
                },)
                # Force the dependency owner to miss evidence on its first final pass.
                missing_dependency_evidence = (
                    "依赖诊断Agent" in user
                    and "软件交付修订恢复" not in user
                    and "证据专用恢复" not in user
                )
                tool_calls = () if missing_dependency_evidence else successful_tool
                return ModelReply(
                    content="已完成固定路径产物并执行验证，退出码0。",
                    tool_calls=tool_calls,
                )

        client = FakeClient()
        report = await AgentNetworkRunner(
            network,
            client,
            functional_alias_plan=alias_plan,
            delivery_profiles=("software_project_delivery",),
        ).run(prompt, max_rounds=1)

        dependency_outputs = [
            item for item in report.trace
            if item.functional_requirement_id == "dependency_diagnosis"
        ]
        self.assertEqual(len(dependency_outputs), 2)
        self.assertFalse(dependency_outputs[0].tool_calls)
        self.assertTrue(dependency_outputs[1].tool_calls)
        manager_outputs = [item for item in report.trace if item.role == "manager"]
        self.assertEqual([item.round_index for item in manager_outputs], [0, 1, 2, 3])
        self.assertNotIn("diagnose(project_dir, error_log)", client.calls[-1][1])
        self.assertIn("machine_readable_report", client.calls[-1][1])
        self.assertIn("上一轮没有发布新的有效机器报告绑定", client.calls[-1][1])
        final_manager = next(
            item for item in report.final_outputs if item.role == "manager"
        )
        self.assertEqual(final_manager.round_index, 3)


if __name__ == "__main__":
    unittest.main()
