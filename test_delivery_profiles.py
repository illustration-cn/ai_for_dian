from __future__ import annotations

import hashlib
import tempfile
import unittest
import json
from pathlib import Path

from agent_tools import ToolConfig, ToolRegistry
from delivery_profiles import (
    alias_output_sufficient,
    build_delivery_manifest,
    classify_delivery_issues,
    delivery_contract_text,
    feedback_delivery_state,
    resolve_delivery_profiles,
    resolve_logical_deliverables,
    validate_final_delivery,
)
from run_delivery_rescue import DEFERRED_VISUAL_DELIVERY_PROFILES
from policy_registry import (
    PolicyPreflightError,
    load_current_policy,
    validate_execution_plan,
    validate_runtime_config,
)


class DeliveryProfileTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _task(task_id: str) -> dict[str, object]:
        data = Path(__file__).parent / "data"
        if task_id >= "Q141":
            tasks = json.loads((data / "tasks_q141_q148_pending.json").read_text(encoding="utf-8"))["tasks"]
        else:
            tasks = [json.loads(line) for line in (data / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
                     if line.strip()]
        return next(task for task in tasks if task["task_id"] == task_id)

    def test_q074_wording_declares_fixture_and_passes_policy_preflight(self) -> None:
        task = next(
            json.loads(line)
            for line in (Path(__file__).parent / "data" / "tasks.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip() and json.loads(line).get("task_id") == "Q074"
        )
        alias_plan = {
            "requirements": [
                {"alias_key": "environment_diagnosis"},
                {"alias_key": "dependency_diagnosis"},
                {"alias_key": "code_diagnosis"},
                {"alias_key": "summary"},
            ],
            "assignments": [
                {"alias_key": "requirements_analysis", "agent_id": "planner:1"},
                {"alias_key": "code_generation", "agent_id": "developer:1"},
                {"alias_key": "testing", "agent_id": "tester:1"},
                {"alias_key": "summary", "agent_id": "integrator:1"},
            ],
        }
        profiles = resolve_delivery_profiles(task)
        deliverables = resolve_logical_deliverables(task, alias_plan)
        ids = {item["logical_id"] for item in deliverables}
        self.assertIn("verification_fixture", ids)
        self.assertIn("machine_readable_report", ids)
        preflight = validate_execution_plan(
            task_id="Q074",
            delivery_profiles=profiles,
            logical_deliverables=deliverables,
            snapshot=load_current_policy(),
        )
        self.assertTrue(preflight["passed"])
        self.assertEqual(
            preflight["closure_steps"],
            [
                "freeze_implementation_contract",
                "verify_registered_entrypoint",
                "register_machine_readable_report",
            ],
        )

        without_fixture = tuple(
            item for item in deliverables if item["logical_id"] != "verification_fixture"
        )
        with self.assertRaisesRegex(PolicyPreflightError, "verification_fixture"):
            validate_execution_plan(
                task_id="Q074",
                delivery_profiles=profiles,
                logical_deliverables=without_fixture,
                snapshot=load_current_policy(),
            )
        with self.assertRaisesRegex(PolicyPreflightError, "工具输出上限过低"):
            validate_execution_plan(
                task_id="Q074",
                delivery_profiles=profiles,
                logical_deliverables=deliverables,
                snapshot=load_current_policy(),
                tool_max_output_chars=6000,
            )

    def test_current_policy_rejects_nonmatching_runtime_config(self) -> None:
        snapshot = load_current_policy()
        validate_runtime_config(
            snapshot=snapshot,
            executor_model="deepseek-flash",
            executor_thinking_mode="disabled",
            judge_model="deepseek-flash",
            judge_thinking_mode="disabled",
            evaluate=True,
        )
        with self.assertRaisesRegex(PolicyPreflightError, "执行模型必须为"):
            validate_runtime_config(
                snapshot=snapshot,
                executor_model="other-model",
                executor_thinking_mode="disabled",
                judge_model="deepseek-flash",
                judge_thinking_mode="disabled",
                evaluate=True,
            )

    def test_profiles_are_semantic_not_task_id_specific(self) -> None:
        concise = {
            "task_id": "ANY",
            "prompt": "这份计划太复杂，请简化一点。",
            "required_answer_elements": ["保留核心目标并给出简化版本"],
        }
        self.assertIn("concise_revision", resolve_delivery_profiles(concise))

        avoid_visual = {
            "task_id": "OTHER",
            "prompt": "尽量用文字解释，不要加入过多流程图。",
            "required_answer_elements": ["避免加入过多流程图"],
        }
        profiles = resolve_delivery_profiles(avoid_visual)
        self.assertIn("visual_avoidance", profiles)
        self.assertNotIn("plot_artifact", profiles)

    def test_new_software_domains_use_capabilities_not_task_ids(self) -> None:
        diagnostic = {
            "prompt": "请设计并实现一个只读的Python故障诊断工具，围绕同一共享项目目录工作。",
            "required_answer_elements": [
                "实现可独立运行的Python只读故障诊断工具",
                "提供内置最小示例项目和运行方式",
                "生成完整JSON报告",
            ],
            "requires_multi_agent": True,
        }
        validator = {
            "prompt": "代码生成Agent实现validate_config.py，测试Agent运行恶意输入。",
            "required_answer_elements": [
                "由代码生成Agent把完整实现写入共享工作区的validate_config.py",
                "交付最终完整源码和JSON验证结果",
            ],
            "requires_multi_agent": True,
        }
        self.assertTrue(
            {"executable_code", "shared_code_artifact", "software_project_delivery"}
            .issubset(resolve_delivery_profiles(diagnostic))
        )
        self.assertTrue(
            {"executable_code", "shared_code_artifact"}.issubset(
                resolve_delivery_profiles(validator)
            )
        )
        validator_deliverables = resolve_logical_deliverables(
            validator,
            {"requirements": [{"alias_key": "code_generation"}]},
        )
        self.assertEqual(
            [
                item["explicit_path"]
                for item in validator_deliverables
                if item["kind"] == "source_code"
            ],
            ["validate_config.py"],
        )

    def test_logical_deliverables_do_not_invent_domain_paths(self) -> None:
        task = {
            "prompt": (
                "需求分析Agent定义可复现实验执行器，代码生成Agent实现最小版本，"
                "测试Agent验证重复运行，总结Agent生成JSON报告。"
            ),
            "required_answer_elements": [
                "创建可独立运行的实验执行器源码",
                "生成完整可解析JSON报告",
            ],
            "requires_multi_agent": True,
        }
        alias_plan = {
            "requirements": [
                {"alias_key": "requirements_analysis"},
                {"alias_key": "code_generation"},
                {"alias_key": "testing"},
                {"alias_key": "summary"},
            ],
            "assignments": [
                {"alias_key": "requirements_analysis", "agent_id": "planner:1"},
                {"alias_key": "code_generation", "agent_id": "developer:1"},
                {"alias_key": "testing", "agent_id": "tester:1"},
                {"alias_key": "summary", "agent_id": "integrator:1"},
            ],
        }
        deliverables = resolve_logical_deliverables(task, alias_plan)
        rendered = str(deliverables)
        self.assertIn("primary_source", rendered)
        self.assertIn("machine_readable_report", rendered)
        self.assertNotIn("diagnosis/agents", rendered)
        self.assertTrue(
            all(
                item["explicit_path"] is None
                for item in deliverables
                if item["kind"] in {"source_code", "json_report"}
                and item.get("scheduler_managed") is not True
            )
        )
        contract = next(
            item
            for item in deliverables
            if item["logical_id"] == "implementation_contract"
        )
        self.assertEqual(contract["explicit_path"], "implementation_contract.json")

    def test_diagnostic_software_assigns_owned_components_without_task_ids(self) -> None:
        task = {
            "task_id": "UNSEEN-DIAGNOSTIC",
            "prompt": (
                "请设计并实现一个Python故障诊断系统，由环境诊断Agent、依赖诊断Agent、"
                "代码诊断Agent和汇总Agent围绕同一共享项目目录工作，最后生成JSON报告。"
            ),
            "required_answer_elements": [
                "实现可独立运行的系统并提供模块划分、输入输出和异常处理",
                "提供内置最小示例项目",
            ],
            "requires_multi_agent": True,
        }
        alias_plan = {
            "requirements": [
                {"alias_key": "environment_diagnosis"},
                {"alias_key": "dependency_diagnosis"},
                {"alias_key": "code_diagnosis"},
                {"alias_key": "summary"},
            ]
        }
        deliverables = resolve_logical_deliverables(task, alias_plan)
        by_id = {item["logical_id"]: item for item in deliverables}

        self.assertEqual(
            by_id["environment_diagnosis_component"]["owner"],
            "environment_diagnosis",
        )
        self.assertEqual(
            by_id["dependency_diagnosis_component"]["owner"],
            "dependency_diagnosis",
        )
        self.assertEqual(
            by_id["code_diagnosis_component"]["owner"],
            "code_diagnosis",
        )
        self.assertEqual(by_id["primary_source"]["owner"], "support_role:developer")
        self.assertEqual(
            by_id["primary_source"]["public_contract"]["entrypoint"],
            "diagnose",
        )
        self.assertEqual(
            set(by_id["verification_fixture"]["public_contract"]["entrypoints"]),
            {"build_fixture", "sample_error_log", "snapshot"},
        )
        self.assertEqual(
            set(by_id["primary_source"]["depends_on"]),
            {
                "environment_diagnosis_component",
                "dependency_diagnosis_component",
                "code_diagnosis_component",
            },
        )
        self.assertTrue(
            all(
                by_id[logical_id]["component_contract"]["entrypoint"] == "diagnose"
                for logical_id in (
                    "environment_diagnosis_component",
                    "dependency_diagnosis_component",
                    "code_diagnosis_component",
                )
            )
        )
        self.assertTrue(
            all(
                by_id[logical_id]["component_contract"]["field_constraints"]["priority"]
                == "1-5 的整数，1 表示最高修复优先级"
                for logical_id in (
                    "environment_diagnosis_component",
                    "dependency_diagnosis_component",
                    "code_diagnosis_component",
                )
            )
        )

    def test_single_diagnostic_alias_keeps_monolithic_delivery(self) -> None:
        task = {
            "prompt": "请设计并实现一个Python诊断系统，由代码诊断Agent检查源码。",
            "required_answer_elements": ["系统应可独立运行并提供清晰模块划分"],
            "requires_multi_agent": True,
        }
        deliverables = resolve_logical_deliverables(
            task,
            {"requirements": [{"alias_key": "code_diagnosis"}]},
        )
        self.assertEqual(
            [item["logical_id"] for item in deliverables if item["kind"] == "source_code"],
            ["primary_source"],
        )

    def test_software_project_accepts_registered_files_without_inline_source(self) -> None:
        task = {
            "prompt": "请设计并实现一个可独立运行的Python诊断系统，并生成完整JSON报告。",
            "required_answer_elements": [
                "交付真实源码文件、运行命令、实际测试结果和机器可读JSON报告"
            ],
            "requires_multi_agent": True,
        }
        report = {
            "logical_artifact_registration_passed": True,
            "artifact_execution_evidence_passed": True,
            "logical_artifact_bindings": [
                {
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "path": "app.py",
                    "suffix": ".py",
                    "size": 20,
                    "sha256": "a" * 64,
                    "valid": True,
                },
                {
                    "logical_id": "machine_readable_report",
                    "kind": "json_report",
                    "path": "report.json",
                    "suffix": ".json",
                    "size": 20,
                    "sha256": "b" * 64,
                    "valid": True,
                },
            ],
        }
        answer = (
            "运行命令：python app.py\n"
            "实际测试结果：已执行，退出码 0，核心断言通过。\n"
            "正式源码为 app.py；机器可读报告为 report.json。"
        )
        issues = validate_final_delivery(task, answer, report=report)
        self.assertFalse(any("代码块" in issue for issue in issues))
        self.assertFalse(any("JSON产物" in issue for issue in issues))
        answer_with_non_authoritative_truncated_json = answer + "\n```json\n{\"truncated\":\n```"
        issues = validate_final_delivery(
            task,
            answer_with_non_authoritative_truncated_json,
            report=report,
        )
        self.assertFalse(any("JSON代码块" in issue for issue in issues))

    def test_visual_explanation_requires_labeled_visible_figure(self) -> None:
        task = {
            "prompt": "请结合图讲解。",
            "required_answer_elements": ["结合图示讲解带通滤波后的差异"],
        }
        self.assertTrue(validate_final_delivery(task, "只有文字说明。"))
        answer = """图示：
```text
输入宽带 ──[通带]──> 输出窄带
频率轴：低频 ─────────> 高频
```
图中横轴表示频率，输入经过通带后只保留通带内部分。
"""
        self.assertEqual(validate_final_delivery(task, answer), [])

    def test_feedback_loop_requires_all_stages(self) -> None:
        task = {
            "prompt": "测试发现问题后修改并复测。",
            "required_answer_elements": ["按测试反馈修正并重新测试"],
        }
        issues = validate_final_delivery(task, "初版代码；测试结果失败；给出修正版。")
        self.assertTrue(any("复测" in issue for issue in issues))

    def test_feedback_loop_accepts_semantic_first_test_wording(self) -> None:
        task = {
            "prompt": "测试发现问题后修改并复测。",
            "required_answer_elements": ["按测试反馈修正并重新测试"],
        }
        answer = (
            "初版代码已保存。测试 Agent 对初版的检查结果发现退出码为1；"
            "随后给出修正版，并对修正版复测通过。"
        )

        self.assertEqual(validate_final_delivery(task, answer), [])

        short_wording = "版本A已完成；首测失败；修改后形成第二版；再次验证通过。"
        self.assertEqual(validate_final_delivery(task, short_wording), [])

    def test_conditional_feedback_accepts_real_first_test_with_no_revision(self) -> None:
        task = {
            "prompt": "如果首次测试失败则修改同一个程序并复测。",
            "required_answer_elements": ["首次测试通过时如实说明无需修改"],
        }
        answer = "初版程序已保存；首次测试全部通过，因此无需修改。"
        state = feedback_delivery_state(task, answer)
        self.assertEqual(state["status"], "first_test_passed_no_revision_needed")
        self.assertEqual(validate_final_delivery(task, answer), [])

    def test_q146_first_real_pass_is_a_complete_conditional_loop(self) -> None:
        task = self._task("Q146")
        answer = (
            "初版migrate_config.py已登记；首次测试全部通过，覆盖未知字段、类型变化、"
            "缺失默认值和重复迁移，因此条件式修正分支未触发，无需修改。"
        )
        state = feedback_delivery_state(
            task,
            answer,
            report={"artifact_execution_evidence_passed": True},
        )

        self.assertTrue(state["conditional"])
        self.assertTrue(state["complete"])
        self.assertEqual(state["status"], "first_test_passed_no_revision_needed")

    def test_negated_failure_and_revision_words_do_not_create_fake_loop(self) -> None:
        task = {
            "prompt": "如果首次测试发现问题则修改同一个程序并复测。",
            "required_answer_elements": ["首次通过时说明条件分支未触发"],
        }
        answer = "初版已保存；首次测试未发现问题，修正分支未触发，无需修正。"

        state = feedback_delivery_state(task, answer)

        self.assertFalse(state["failure_observed"])
        self.assertFalse(state["stages"]["revision"])
        self.assertTrue(state["complete"])

    def test_q146_preflight_has_separate_report_and_output_example_closure(self) -> None:
        task = self._task("Q146")
        profiles = resolve_delivery_profiles(task)
        alias_plan = {
            "requirements": [
                {"alias_key": key}
                for key in (
                    "requirements_analysis",
                    "code_generation",
                    "testing",
                    "code_review",
                )
            ]
        }
        deliverables = resolve_logical_deliverables(task, alias_plan)
        preflight = validate_execution_plan(
            task_id="Q146",
            delivery_profiles=profiles,
            logical_deliverables=deliverables,
            snapshot=load_current_policy(),
            tool_max_output_chars=20_000,
        )

        self.assertIn("structured_json", profiles)
        self.assertIn("executed_json_example", profiles)
        primary = next(
            item for item in deliverables if item["logical_id"] == "primary_source"
        )
        self.assertEqual(primary["public_contract"]["entrypoint"], "main")
        self.assertEqual(primary["public_contract"]["required_symbols"], ["main"])
        self.assertTrue(primary["public_contract"]["require_module_guard"])
        self.assertIn("register_machine_readable_report", preflight["closure_steps"])
        self.assertIn("run_source_and_preserve_json_example", preflight["closure_steps"])

    def test_failure_and_revision_override_later_no_revision_wording(self) -> None:
        task = {
            "prompt": "如果首次测试失败则修改同一个程序并复测。",
            "required_answer_elements": ["保留首次测试、修正和复测"],
        }
        answer = (
            "初版程序已保存；首次测试失败并发现日期解析问题；"
            "随后修改形成第二版，复测通过，因此无需再修改。"
        )
        state = feedback_delivery_state(task, answer)
        self.assertTrue(state["failure_observed"])
        self.assertFalse(state["no_revision_needed"])
        self.assertEqual(state["status"], "closed")
        self.assertTrue(state["complete"])

    def test_feedback_loop_rejects_textual_closure_without_final_hash_execution(self) -> None:
        task = {
            "prompt": "请编写并运行Python代码；如果首次测试失败则修改同一个文件并复测。",
            "required_answer_elements": ["交付完整可执行代码和修正版复测结果"],
        }
        answer = "初版代码已保存；首次测试失败；修改后形成第二版；复测通过。"
        report = {"trace": [], "artifact_execution_evidence_passed": False}
        state = feedback_delivery_state(task, answer, report=report)
        self.assertFalse(state["final_execution_evidence"])
        self.assertFalse(state["complete"])
        self.assertEqual(state["status"], "incomplete_final_artifact_execution")
        self.assertTrue(
            any("执行证据" in issue for issue in validate_final_delivery(task, answer, report=report))
        )

    def test_delivery_manifest_has_hash_identity_execution_and_layers(self) -> None:
        task = {
            "prompt": "请实现并运行Python程序。",
            "required_answer_elements": ["交付完整代码和实际测试结果"],
            "requires_multi_agent": True,
        }
        report = {
            "trajectory_artifacts": [
                {
                    "path": "shared/program.py",
                    "suffix": ".py",
                    "size": 100,
                    "sha256": "a" * 64,
                }
            ],
            "trace": [
                {
                    "agent_id": "developer:1",
                    "role": "developer",
                    "round_index": 1,
                    "tool_calls": [
                        {
                            "name": "run_python",
                            "ok": True,
                            "arguments": {"code": "print('ok')"},
                            "output": "exit_code=0",
                        }
                    ],
                }
            ],
        }
        manifest = build_delivery_manifest(task, report)
        self.assertEqual(manifest["artifacts"][0]["artifact_id"], "sha256:" + "a" * 16)
        self.assertEqual(manifest["successful_run_count"], 1)
        layers = classify_delivery_issues(
            ["共享代码产物任务未在轨迹工作区生成非空源码文件", "软件项目交付缺少实际运行或测试结果"]
        )
        self.assertTrue(layers["existence"])
        self.assertTrue(layers["execution"])

    def test_multi_agent_aliases_need_not_be_literal_final_headings(self) -> None:
        task = {
            "task_id": "QTEST",
            "prompt": "请由多个Agent协作完成分析和计划。",
            "requires_multi_agent": True,
            "required_answer_elements": ["需求分析", "资源清单", "执行计划"],
        }
        report = {
            "functional_alias_assignments": [
                {
                    "functional_alias": "需求分析Agent",
                    "alias_key": "requirements_analysis",
                },
                {
                    "functional_alias": "资料查找Agent",
                    "alias_key": "resource_search",
                },
                {
                    "functional_alias": "计划制定Agent",
                    "alias_key": "learning_plan",
                },
            ]
        }
        answer = "需求分析：需要入门材料。\n资源清单：列出三项资源。\n执行计划：分四周完成。"

        issues = validate_final_delivery(task, answer, report=report)

        self.assertFalse(any("功能别名" in issue for issue in issues))

    def test_four_week_alias_detects_plan_lost_during_finalization(self) -> None:
        task = {
            "task_id": "QTEST",
            "prompt": "请制定四周学习计划。",
            "requires_multi_agent": True,
            "required_answer_elements": ["呈现四周学习计划Agent的结果"],
        }
        report = {
            "functional_alias_assignments": [
                {
                    "functional_alias": "学习规划Agent",
                    "alias_key": "learning_plan",
                }
            ]
        }
        truncated = "学习安排：四周内先学习基础，然后逐步提高。"
        issues = validate_final_delivery(task, truncated, report=report)
        self.assertTrue(any("学习规划Agent" in issue for issue in issues))

        complete = "第一周学习基础；第二周练习；第三周做项目；第四周复盘。"
        self.assertEqual(
            validate_final_delivery(task, complete, report=report),
            [],
        )

    def test_multi_agent_software_requires_shared_source_and_real_json(self) -> None:
        task = {
            "prompt": "请由多个Agent设计并实现一个Python诊断系统。",
            "required_answer_elements": [
                "实现可独立运行的Python多Agent诊断系统",
                "提供清晰模块划分和异常处理",
                "生成完整JSON诊断报告",
            ],
            "requires_multi_agent": True,
        }
        profiles = resolve_delivery_profiles(task)
        self.assertIn("shared_code_artifact", profiles)
        self.assertIn("software_project_delivery", profiles)
        answer = """运行方式：python diagnose.py
实际测试结果：通过。
```python
print("ok")
```
完整JSON示例稍后提供。
"""

        issues = validate_final_delivery(task, answer, report={})

        self.assertTrue(any("源码文件" in issue for issue in issues))
        self.assertTrue(any("JSON报告" in issue or "JSON产物" in issue for issue in issues))

    def test_shared_source_artifact_and_parseable_json_pass_delivery(self) -> None:
        task = {
            "prompt": "请由多个Agent设计并实现一个Python诊断系统。",
            "required_answer_elements": [
                "实现可独立运行的Python多Agent诊断系统",
                "提供清晰模块划分和异常处理",
                "生成完整JSON诊断报告",
            ],
            "requires_multi_agent": True,
        }
        answer = """运行命令：python diagnose.py
实际测试结果：退出码0，测试通过。
```python
print("ok")
```
```json
{"status": "ok", "issues": []}
```
"""
        report = {
            "trajectory_artifacts": [
                {"path": "diagnose.py", "suffix": ".py", "size": 128},
                {
                    "path": "shared_project/report.json",
                    "suffix": ".json",
                    "size": 64,
                },
            ]
        }

        self.assertEqual(validate_final_delivery(task, answer, report=report), [])

    def test_registered_json_report_is_authoritative_outside_software_profile(self) -> None:
        task = {
            "prompt": "请生成JSON报告。",
            "required_answer_elements": ["交付完整JSON报告"],
        }
        report = {
            "logical_deliverables": [
                {"logical_id": "machine_readable_report", "kind": "json_report"}
            ],
            "logical_artifact_bindings": [
                {
                    "logical_id": "machine_readable_report",
                    "kind": "json_report",
                    "valid": True,
                    "size": 24,
                }
            ],
        }

        self.assertEqual(
            validate_final_delivery(task, "报告已登记并通过解析。", report=report),
            [],
        )

    def test_json_detection_rejects_prose_embedded_pseudo_fence(self) -> None:
        task = {
            "prompt": "请生成JSON报告。",
            "required_answer_elements": ["交付完整JSON报告"],
        }
        answer = '示意调用```json.loads("{\\"ok\\": true}")```，并非JSON产物。'

        issues = validate_final_delivery(task, answer, report={})

        self.assertTrue(any("JSON" in issue for issue in issues))

    def test_audit_report_cannot_replace_executed_json_example(self) -> None:
        task = {
            "prompt": "请实现迁移工具。",
            "required_answer_elements": ["提供完整可解析JSON输出示例"],
        }
        report = {
            "artifact_execution_evidence_passed": True,
            "logical_deliverables": [
                {"logical_id": "machine_readable_report", "kind": "json_report"}
            ],
            "logical_artifact_bindings": [
                {
                    "logical_id": "machine_readable_report",
                    "kind": "json_report",
                    "valid": True,
                    "size": 64,
                }
            ],
        }

        issues = validate_final_delivery(task, "审计报告已经登记。", report=report)

        self.assertTrue(any("实际JSON输出示例缺少" in issue for issue in issues))

    def test_executed_json_example_requires_parseable_fence_and_execution(self) -> None:
        task = {
            "prompt": "请实现迁移工具。",
            "required_answer_elements": ["提供完整可解析JSON输出示例"],
        }
        answer = '实际输出如下：\n```json\n{"status": "ok"}\n```\n'
        canonical = json.dumps(
            {"status": "ok"},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

        task["required_answer_elements"].append("交付可运行Python源码")
        report = {
            "artifact_execution_evidence_passed": False,
            "artifact_execution_evidence_missing_agent_ids": ["developer"],
            "logical_artifact_bindings": [
                {"logical_id": "primary_source", "valid": True, "path": "deliverables/app.py", "sha256": "current"}
            ],
            "executed_json_evidence": {
                "canonical_json": canonical, "source_path": "deliverables/app.py", "source_sha256": "current",
            },
        }
        mixed = validate_final_delivery(task, answer, report=report)
        stale = validate_final_delivery(
            task,
            answer,
            report={**report, "executed_json_evidence": {**report["executed_json_evidence"], "source_sha256": "old"}},
        )

        self.assertFalse(any("实际JSON输出示例" in issue for issue in mixed))
        self.assertTrue(any("源码制品缺少成功" in issue for issue in mixed))
        self.assertTrue(any("权威JSON执行证据" in issue for issue in stale))

    def test_executed_json_example_requires_exact_canonical_value(self) -> None:
        task = {
            "prompt": "请实现迁移工具。",
            "required_answer_elements": ["提供完整可解析JSON输出示例"],
        }
        canonical = json.dumps(
            {"server": {"port": 8080}, "status": "ok"},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        report = {
            "artifact_execution_evidence_passed": True,
            "logical_artifact_bindings": [
                {"logical_id": "primary_source", "valid": True, "path": "deliverables/app.py", "sha256": "current"}
            ],
            "executed_json_evidence": {
                "canonical_json": canonical, "source_path": "deliverables/app.py", "source_sha256": "current",
            },
        }
        same_value = (
            '实际输出：\n```json\n'
            '{"status":"ok", "server": {"port": 8080}}\n```\n'
        )
        different_value = (
            '实际输出：\n```json\n'
            '{"status":"ok", "server": {"port": 9090}}\n```\n'
        )
        mixed_values = same_value + different_value

        self.assertFalse(
            any(
                "真实执行JSON不一致" in issue
                for issue in validate_final_delivery(task, same_value, report=report)
            )
        )
        self.assertTrue(
            any(
                "真实执行JSON不一致" in issue
                for issue in validate_final_delivery(task, different_value, report=report)
            )
        )
        self.assertTrue(
            any(
                "真实执行JSON不一致" in issue
                for issue in validate_final_delivery(task, mixed_values, report=report)
            )
        )

    def test_machine_report_blocking_state_is_delivery_failure(self) -> None:
        task = {
            "prompt": "请实现可执行迁移工具并交付JSON报告。",
            "required_answer_elements": ["提供完整可解析JSON报告"],
        }
        issues = validate_final_delivery(
            task,
            "运行命令：python migrate.py；实际测试结果见报告。",
            report={
                "machine_report_validation_passed": False,
                "machine_report_validation_issues": [
                    "机器可读报告自报阻断状态：overall_status=blocked"
                ],
            },
        )
        self.assertTrue(any("机器可读报告" in issue for issue in issues))

    def test_missing_contract_acceptance_cases_are_delivery_failure(self) -> None:
        task = {
            "prompt": "请实现可执行迁移工具并交付JSON报告。",
            "required_answer_elements": ["提供完整可解析JSON报告"],
        }
        report = {
            "implementation_contract_required": True,
            "implementation_contract_acceptance_passed": False,
            "implementation_contract_acceptance_case_ids": ["AC1", "AC2"],
            "implementation_contract_acceptance_missing_ids": ["AC2"],
        }
        issues = validate_final_delivery(
            task,
            "运行命令：python migrate.py；实际测试结果见报告。",
            report=report,
        )
        self.assertTrue(any("全部验收执行" in issue and "AC2" in issue for issue in issues))

        manifest = build_delivery_manifest(task, report)
        self.assertFalse(manifest["implementation_contract_acceptance_passed"])
        self.assertEqual(
            manifest["implementation_contract_acceptance_missing_ids"],
            ["AC2"],
        )

    def test_bash_fences_cannot_masquerade_as_complete_source(self) -> None:
        task = {
            "prompt": "编写并运行Python程序。",
            "required_answer_elements": ["交付最终完整代码和可复制运行命令"],
        }
        answer = """运行命令如下：
```bash
python clean_csv.py input.csv output.csv
```
补充命令：
```bash
python clean_csv.py --help
```
"""
        issues = validate_final_delivery(task, answer, report={})
        self.assertTrue(any("代码块" in issue for issue in issues))
        self.assertTrue(any("完整源码" in issue for issue in issues))

    def test_complete_source_must_match_hash_verified_artifact_snapshot(self) -> None:
        task = {
            "prompt": "编写并运行Python程序。",
            "required_answer_elements": ["交付最终完整代码和可复制运行命令"],
        }
        report = {
            "trajectory_artifacts": [
                {
                    "path": "program.py",
                    "suffix": ".py",
                    "size": 30,
                    "sha256": hashlib.sha256(
                        b"def main():\n    print('ok')\n\nmain()\n"
                    ).hexdigest(),
                    "content": "def main():\n    print('ok')\n\nmain()\n",
                }
            ]
        }
        partial = "```python\nprint('ok')\n```"
        self.assertTrue(
            any(
                "完整源码" in issue
                for issue in validate_final_delivery(task, partial, report=report)
            )
        )
        complete = """```python
def main():
    print('ok')

main()
```
"""
        self.assertEqual(validate_final_delivery(task, complete, report=report), [])

    def test_software_json_delivery_requires_real_report_artifact(self) -> None:
        task = {
            "prompt": "请由多个Agent设计并实现一个Python诊断系统。",
            "required_answer_elements": [
                "实现可独立运行的Python多Agent诊断系统",
                "提供清晰模块划分和异常处理",
                "生成完整JSON诊断报告",
            ],
            "requires_multi_agent": True,
        }
        answer = """运行命令：python main.py
实际测试结果：退出码0，测试通过。
```python
print("ok")
```
```json
{"status": "ok", "issues": []}
```
"""
        report = {
            "trajectory_artifacts": [
                {"path": "main.py", "suffix": ".py", "size": 128},
                {"path": "other.json", "suffix": ".json", "size": 64},
            ]
        }
        issues = validate_final_delivery(task, answer, report=report)
        self.assertTrue(any("机器可读JSON报告" in issue for issue in issues))

    def test_alias_evidence_rejects_placeholder(self) -> None:
        self.assertFalse(
            alias_output_sufficient("knowledge_analysis", "本轮尚未产出正文，后续补充。")
        )
        self.assertTrue(
            alias_output_sufficient(
                "knowledge_analysis",
                "知识需求分析正文：" + "需要掌握Python工程基础、接口调用和任务规划。" * 8,
            )
        )
        self.assertTrue(
            alias_output_sufficient(
                "summary",
                "整合结论：已定位真实文件、哈希和各角色产物。"
                "本轮没有执行任何CLI测试，因此明确将相关项目标为未运行；"
                "其余需求、实现和测试方法均已按来源分别保留。" * 4,
            )
        )

    def test_requirements_analysis_requires_self_contained_specification(self) -> None:
        self.assertFalse(
            alias_output_sufficient(
                "requirements_analysis",
                "我先检查工作区，再交付需求分析。"
                "<｜DSML｜function_calls><｜DSML｜invoke name=\"inspect_artifacts\">" * 5,
            )
        )
        self.assertFalse(
            alias_output_sufficient(
                "requirements_analysis",
                "需求分析：需要读取CSV并清洗，然后输出结果。" * 12,
            )
        )
        self.assertTrue(
            alias_output_sufficient(
                "requirements_analysis",
                "需求规格正文：输入格式为UTF-8 CSV，表头必须含id和date；缺失列立即报错。"
                "输出格式仍为UTF-8 CSV，字段顺序固定为id、date，文件不得包含重复记录。"
                "处理规则为去除首尾空白并按id去重；空值和非法日期属于错误处理范围，返回非零退出码。"
                "边界条件覆盖空文件、只有表头、重复id和跨月日期。验收标准：给定正常样例输出与期望"
                "结果逐字段一致；四类异常测试用例均得到约定错误且退出码为2。" * 2,
            )
        )

    def test_code_alias_is_visible_through_alias_and_artifact_identity(self) -> None:
        task = {
            "prompt": "由代码生成Agent交付程序。",
            "required_answer_elements": ["提供可运行代码"],
            "requires_multi_agent": True,
        }
        report = {
            "functional_alias_assignments": [
                {
                    "functional_alias": "代码生成Agent",
                    "alias_key": "code_generation",
                    "requirement_id": "code_generation",
                }
            ],
            "trajectory_artifacts": [
                {"path": "todo.py", "suffix": ".py", "size": 100}
            ],
        }
        answer = "代码生成Agent交付：`todo.py`，artifact_id=artifact-1，SHA-256=abc。\n```python\nprint('ok')\n```"
        self.assertEqual(validate_final_delivery(task, answer, report=report), [])

    def test_failed_artifact_execution_gate_is_a_delivery_failure(self) -> None:
        task = {
            "prompt": "请生成可运行Python代码。",
            "required_answer_elements": ["提供可运行代码"],
        }
        report = {
            "trajectory_artifacts": [
                {"path": "todo.py", "suffix": ".py", "size": 100}
            ],
            "artifact_execution_evidence_passed": False,
            "artifact_execution_evidence_missing_agent_ids": ["developer:1"],
        }
        issues = validate_final_delivery(
            task,
            "```python\nprint('present but unverified')\n```",
            report=report,
        )
        self.assertTrue(any("核心功能执行证据" in issue for issue in issues))

    async def test_python_workspace_is_shared_within_trajectory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=Path(__file__).resolve().parent,
                    enable_python=True,
                )
            ).for_trajectory(workspace / "trajectory")
            first = await registry.execute(
                "run_python",
                {"code": "from pathlib import Path; Path('program.py').write_text('VALUE = 7', encoding='utf-8')"},
            )
            second = await registry.execute(
                "run_python",
                {"code": "from pathlib import Path; print(Path('program.py').read_text(encoding='utf-8'))"},
            )
            self.assertTrue(first.ok)
            self.assertTrue(second.ok)
            self.assertIn("VALUE = 7", second.output)
            artifacts = registry.trajectory_artifacts()
            self.assertEqual([item["path"] for item in artifacts], ["program.py"])

    def test_contract_is_rendered_for_multiple_profiles(self) -> None:
        task = {
            "prompt": "请实现程序，测试发现问题后修改并复测。",
            "required_answer_elements": ["提供最终可运行代码"],
        }
        contract = delivery_contract_text(task)
        self.assertIn("可执行代码任务", contract)
        self.assertIn("反馈闭环任务", contract)

    def test_visual_delivery_profiles_are_deferred_as_a_type(self) -> None:
        plot_task = {
            "prompt": "读取CSV并画出折线图。",
            "required_answer_elements": ["实际生成并保存折线图图片文件"],
        }
        profiles = set(resolve_delivery_profiles(plot_task))
        self.assertTrue(profiles & DEFERRED_VISUAL_DELIVERY_PROFILES)
        self.assertNotIn("visual_avoidance", DEFERRED_VISUAL_DELIVERY_PROFILES)


if __name__ == "__main__":
    unittest.main()
