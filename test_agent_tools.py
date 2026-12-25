from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent_tools import TransientNetworkError, ToolConfig, ToolRegistry, record_to_dict
from agent_system import create_agent_network
from contract_facts import verify_acceptance_observations
from functional_aliases import resolve_functional_aliases
from run_agent_network import (
    RETRYABLE_MODEL_HTTP_STATUSES,
    AgentNetworkRunner,
    ModelReply,
    OpenAICompatibleClient,
)
from run_experiment import (
    FINALIZER_SYSTEM_PROMPT,
    apply_task_policy_qualification,
    build_parser,
    finalize_report,
    effective_rounds_for_task,
    load_approved_rubric_review,
    qualification_result,
    report_all_web_evidence_failed_transiently,
    report_context_files_read,
    report_to_trajectory,
    run_one,
    save_pending_rubric_review,
    task_policy_gate,
    validate_task_requirement_records,
)
from adarubric.core.models import DynamicRubric, EvalDimension, TaskDescription
from adarubric.generator.llm_generator import LLMRubricGenerator
from adarubric.generator.prompts import RUBRIC_GENERATION_SYSTEM


class ToolRegistryTests(unittest.IsolatedAsyncioTestCase):
    def test_cloudflare_gateway_statuses_are_retryable_model_failures(self) -> None:
        self.assertTrue({520, 521, 522, 523, 524} <= RETRYABLE_MODEL_HTTP_STATUSES)
        self.assertNotIn(400, RETRYABLE_MODEL_HTTP_STATUSES)
        self.assertNotIn(401, RETRYABLE_MODEL_HTTP_STATUSES)

    def setUp(self) -> None:
        self.registry = ToolRegistry(
            ToolConfig(
                enabled=True,
                workspace_root=Path(__file__).resolve().parent,
                asset_paths=("README.md",),
                enable_python=True,
                max_output_chars=5000,
            )
        )

    def test_default_tool_round_limit_is_five(self) -> None:
        self.assertEqual(ToolConfig().max_tool_rounds, 5)

    def test_run_python_schema_accepts_contract_case_metadata(self) -> None:
        run_python = next(
            item
            for item in self.registry.schemas
            if item["function"]["name"] == "run_python"
        )
        case_schema = run_python["function"]["parameters"]["properties"][
            "acceptance_case_ids"
        ]
        self.assertEqual(case_schema["type"], "array")
        self.assertEqual(case_schema["items"]["type"], "string")

    async def test_formal_python_can_be_chunked_before_atomic_final_registration(self) -> None:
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
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "",
                        "explicit_path": "deliverables/app.py",
                    }
                ]
            )

            first = await registry.execute(
                "write_text_file",
                {
                    "path": "deliverables/app.py",
                    "content": "def main():\n",
                    "mode": "overwrite",
                    "logical_id": "primary_source",
                    "finalize": False,
                },
            )
            self.assertTrue(first.ok, first.output)
            self.assertFalse(registry.logical_artifact_bindings())

            last = await registry.execute(
                "write_text_file",
                {
                    "path": "deliverables/app.py",
                    "content": "    return 0\n",
                    "mode": "append",
                    "logical_id": "primary_source",
                    "finalize": True,
                },
            )
            self.assertTrue(last.ok, last.output)
            binding = registry.logical_artifact_bindings()[0]
            self.assertTrue(binding["valid"])
            self.assertEqual(binding["logical_id"], "primary_source")

    async def test_auto_mode_concatenates_chunks_and_atomically_rewrites_bound_source(self) -> None:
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
                [{
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "support_role:developer",
                    "explicit_path": "app.py",
                    "public_contract": {
                        "required_symbols": ["main"],
                        "require_module_guard": True,
                    },
                }]
            )
            developer = registry.scoped_for("T4", "developer")
            self.assertIsNotNone(developer)
            original = (
                "def main():\n"
                "    return 1\n\n"
                "if __name__ == '__main__':\n"
                "    raise SystemExit(main())\n"
            )
            created = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": original,
                    "logical_id": "primary_source",
                },
            )
            self.assertTrue(created.ok, created.output)
            target = root / "deliverables" / "app.py"
            old_bytes = target.read_bytes()
            old_binding = dict(registry.logical_artifact_bindings()[0])

            first = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "def main():\n",
                    "logical_id": "primary_source",
                    "finalize": False,
                },
            )
            self.assertTrue(first.ok, first.output)
            self.assertEqual(target.read_bytes(), old_bytes)
            self.assertEqual(
                registry.logical_artifact_bindings()[0]["sha256"],
                old_binding["sha256"],
            )
            middle = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "    return 2\n\n",
                    "logical_id": "primary_source",
                    "finalize": False,
                },
            )
            self.assertTrue(middle.ok, middle.output)
            last = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": (
                        "if __name__ == '__main__':\n"
                        "    raise SystemExit(main())\n"
                    ),
                    "logical_id": "primary_source",
                    "finalize": True,
                },
            )
            self.assertTrue(last.ok, last.output)
            self.assertIn("return 2", target.read_text(encoding="utf-8"))
            binding = registry.logical_artifact_bindings()[0]
            self.assertNotEqual(binding["sha256"], old_binding["sha256"])
            self.assertEqual(binding["registration_mode"], "write_text_file_staged_atomic")
            self.assertFalse(
                any("formal-staging" in item["path"] for item in registry.trajectory_artifacts())
            )

    async def test_invalid_staged_rewrite_preserves_bound_source_and_clears_stage(self) -> None:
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
                [{
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "support_role:developer",
                    "explicit_path": "app.py",
                }]
            )
            developer = registry.scoped_for("T4", "developer")
            self.assertIsNotNone(developer)
            created = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "def main():\n    return 1\n",
                    "logical_id": "primary_source",
                },
            )
            self.assertTrue(created.ok, created.output)
            target = root / "deliverables" / "app.py"
            old_bytes = target.read_bytes()
            old_binding = dict(registry.logical_artifact_bindings()[0])
            self.assertTrue(
                (
                    await developer.execute(
                        "write_text_file",
                        {
                            "path": "app.py",
                            "content": "def main():\n",
                            "logical_id": "primary_source",
                            "finalize": False,
                        },
                    )
                ).ok
            )
            rejected = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "    return (\n",
                    "logical_id": "primary_source",
                    "finalize": True,
                },
            )
            self.assertFalse(rejected.ok)
            self.assertIn("Python 语法校验失败", rejected.output)
            self.assertEqual(target.read_bytes(), old_bytes)
            self.assertEqual(registry.logical_artifact_bindings()[0], old_binding)
            append_without_stage = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "# tail\n",
                    "mode": "append",
                    "logical_id": "primary_source",
                },
            )
            self.assertFalse(append_without_stage.ok)
            self.assertIn("没有待完成的分块", append_without_stage.output)

    async def test_same_agent_can_continue_staged_write_across_phase_scope(self) -> None:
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
                [{
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "",
                    "explicit_path": "app.py",
                }]
            )
            developer = registry.scoped_for(
                "T4", "developer", functional_alias_key="code_generation"
            )
            other_alias = registry.scoped_for(
                "T4", "developer", functional_alias_key="dependency_diagnosis"
            )
            self.assertIsNotNone(developer)
            self.assertIsNotNone(other_alias)
            first = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "def main():\n",
                    "logical_id": "primary_source",
                    "finalize": False,
                },
            )
            self.assertTrue(first.ok, first.output)
            wrong_agent = await other_alias.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "    return 99\n",
                    "logical_id": "primary_source",
                    "finalize": False,
                },
            )
            self.assertFalse(wrong_agent.ok)
            self.assertIn("同一Agent继续", wrong_agent.output)

            phase = developer.restricted_to(
                ("write_text_file",),
                scope_suffix="program_phase",
            )
            self.assertIsNotNone(phase)
            last = await phase.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "    return 2\n",
                    "logical_id": "primary_source",
                    "finalize": True,
                },
            )
            self.assertTrue(last.ok, last.output)
            self.assertEqual(
                (root / "deliverables" / "app.py").read_text(encoding="utf-8"),
                "def main():\n    return 2\n",
            )
            self.assertEqual(len(registry.logical_artifact_bindings()), 1)

    async def test_pending_formal_metadata_is_owner_scoped_and_reports_tail(self) -> None:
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
                [{
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "code_generation",
                    "explicit_path": "app.py",
                    "public_contract": {
                        "required_symbols": ["main"],
                        "require_module_guard": True,
                    },
                }]
            )
            developer = registry.scoped_for(
                "T4", "developer", functional_alias_key="code_generation"
            )
            other_alias = registry.scoped_for(
                "T4", "developer", functional_alias_key="dependency_diagnosis"
            )
            self.assertIsNotNone(developer)
            self.assertIsNotNone(other_alias)
            written = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "def helper():\n    return 1\n",
                    "logical_id": "primary_source",
                    "finalize": False,
                },
            )
            self.assertTrue(written.ok, written.output)

            pending = developer.pending_formal_writes()
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["logical_id"], "primary_source")
            self.assertEqual(pending[0]["path"], "deliverables/app.py")
            self.assertEqual(pending[0]["total_lines"], 2)
            self.assertIn("def helper", pending[0]["tail_excerpt"])
            self.assertFalse(pending[0]["ready_to_finalize"])
            self.assertIn("main", str(pending[0]["validation_error"]))
            self.assertEqual(other_alias.pending_formal_writes(), [])

            phase = developer.restricted_to(
                ("read_file", "write_text_file"),
                scope_suffix="program_phase",
            )
            self.assertIsNotNone(phase)
            self.assertEqual(
                phase.pending_formal_writes()[0]["sha256"],
                pending[0]["sha256"],
            )

            complete = await phase.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": (
                        "def main():\n"
                        "    return 0\n\n"
                        "if __name__ == '__main__':\n"
                        "    raise SystemExit(main())\n"
                    ),
                    "mode": "overwrite",
                    "logical_id": "primary_source",
                    "finalize": False,
                },
            )
            self.assertTrue(complete.ok, complete.output)
            self.assertTrue(phase.pending_formal_writes()[0]["ready_to_finalize"])
            finalized = await phase.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "",
                    "mode": "append",
                    "logical_id": "primary_source",
                    "finalize": True,
                },
            )
            self.assertTrue(finalized.ok, finalized.output)
            self.assertEqual(phase.pending_formal_writes(), [])
            self.assertEqual(len(registry.logical_artifact_bindings()), 1)

    async def test_auto_mode_rejects_second_complete_python_file_header(self) -> None:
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
                [{
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "",
                    "explicit_path": "app.py",
                }]
            )
            first = await registry.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "#!/usr/bin/env python3\ndef main():\n",
                    "logical_id": "primary_source",
                    "finalize": False,
                },
            )
            self.assertTrue(first.ok, first.output)

            rejected = await registry.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "#!/usr/bin/env python3\ndef main():\n    return 2\n",
                    "logical_id": "primary_source",
                    "finalize": True,
                },
            )
            self.assertFalse(rejected.ok)
            self.assertIn("mode=overwrite", rejected.output)

            replacement = await registry.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "#!/usr/bin/env python3\ndef main():\n    return 2\n",
                    "mode": "overwrite",
                    "logical_id": "primary_source",
                    "finalize": True,
                },
            )
            self.assertTrue(replacement.ok, replacement.output)
            self.assertEqual(
                (root / "deliverables" / "app.py").read_text(encoding="utf-8"),
                "#!/usr/bin/env python3\ndef main():\n    return 2\n",
            )

    async def test_python_compile_time_failure_rejects_registration(self) -> None:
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
                [{
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "",
                    "explicit_path": "app.py",
                }]
            )
            rejected = await registry.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": (
                        "value = 1\n"
                        "from __future__ import annotations\n"
                    ),
                    "logical_id": "primary_source",
                },
            )
            self.assertFalse(rejected.ok)
            self.assertIn("Python 语法校验失败", rejected.output)
            self.assertIn("第2行", rejected.output)
            self.assertFalse((root / "deliverables" / "app.py").exists())

    async def test_python_cli_contract_rejects_syntax_valid_but_incomplete_source(self) -> None:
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
                [{
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "",
                    "explicit_path": "migrate_config.py",
                    "public_contract": {
                        "required_symbols": ["main"],
                        "require_module_guard": True,
                    },
                }]
            )
            rejected = await registry.execute(
                "write_text_file",
                {
                    "path": "migrate_config.py",
                    "content": "def parse_legacy_yaml(text):\n    return {}\n",
                    "logical_id": "primary_source",
                },
            )
            self.assertFalse(rejected.ok)
            self.assertIn("缺少冻结公共入口：main", rejected.output)
            self.assertFalse((root / "deliverables" / "migrate_config.py").exists())

    async def test_read_file_reports_total_lines_and_eof(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=root,
                    python_workspace_root=root,
                    output_directory="deliverables",
                    allow_workspace_read=True,
                )
            )
            target = root / "deliverables" / "short.py"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("one\ntwo\nthree\n", encoding="utf-8")
            reader = registry.scoped_for("T4", "reviewer")
            self.assertIsNotNone(reader)
            complete = await reader.execute(
                "read_file",
                {"path": "deliverables/short.py", "start_line": 1, "max_lines": 20},
            )
            self.assertTrue(complete.ok, complete.output)
            self.assertIn("total_lines=3", complete.output)
            self.assertIn("eof=true", complete.output)
            beyond = await reader.execute(
                "read_file",
                {"path": "deliverables/short.py", "start_line": 4},
            )
            self.assertTrue(beyond.ok, beyond.output)
            self.assertIn("请求起点超出EOF", beyond.output)

    async def test_scheduler_never_finalizes_unfinished_owner_chunks(self) -> None:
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
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "support_role:developer",
                        "explicit_path": "migrate_config.py",
                    }
                ]
            )
            view = registry.scoped_for("T1", "developer")
            write = await view.execute(
                "write_text_file",
                {
                    "path": "migrate_config.py",
                    "content": "def main():\n    return 0\n",
                    "logical_id": "primary_source",
                    "finalize": False,
                },
            )
            records = await AgentNetworkRunner._finalize_pending_formal_writes(
                view,
                (record_to_dict(write),),
            )

            self.assertEqual(records, ())
            self.assertFalse(registry.logical_artifact_bindings())

            finalized = await view.execute(
                "write_text_file",
                {
                    "path": "migrate_config.py",
                    "content": "def main():\n    return 0\n",
                    "mode": "overwrite",
                    "logical_id": "primary_source",
                    "finalize": True,
                },
            )
            self.assertTrue(finalized.ok, finalized.output)
            self.assertEqual(
                registry.logical_artifact_bindings()[0]["logical_id"],
                "primary_source",
            )

    def test_verified_artifact_checkpoint_restores_exact_registered_bytes(self) -> None:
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
                        "owner": "",
                        "explicit_path": "deliverables/app.py",
                    }
                ]
            )
            source_path = root / "deliverables" / "app.py"
            source_path.parent.mkdir(parents=True)
            verified = b"def main():\n    return 0\n"
            source_path.write_bytes(verified)
            registry._register_artifact(
                "primary_source", "deliverables/app.py", None
            )
            checkpoint = registry.capture_verified_artifact("primary_source")
            self.assertIsNotNone(checkpoint)

            source_path.write_bytes(b"def main():\n    return 1\n")
            restored = registry.restore_verified_artifact(checkpoint or {})
            self.assertEqual(source_path.read_bytes(), verified)
            self.assertEqual(restored["sha256"], checkpoint["sha256"])
            binding = registry.logical_artifact_bindings()[0]
            self.assertTrue(binding["restored_from_verified_checkpoint"])
            self.assertEqual(binding["sha256"], checkpoint["sha256"])

    def test_contract_verifier_is_hidden_when_python_is_disabled(self) -> None:
        registry = ToolRegistry(
            ToolConfig(
                enabled=True,
                workspace_root=Path(__file__).resolve().parent,
                enable_python=False,
            )
        )
        self.assertNotIn(
            "verify_registered_entrypoint",
            {item["function"]["name"] for item in registry.schemas},
        )

    def test_feedback_tasks_reserve_three_execution_rounds(self) -> None:
        task = {
            "prompt": "测试发现问题后修改同一个程序并复测。",
            "required_answer_elements": ["保留首次测试、修正和复测"],
        }
        self.assertEqual(effective_rounds_for_task(task, 2), 3)
        self.assertEqual(effective_rounds_for_task(task, 4), 4)

    def test_incompatible_feedback_topology_runs_but_fails_policy_gate(self) -> None:
        task = {
            "task_id": "QX",
            "title": "feedback",
            "prompt": "由多个Agent测试发现问题后修改同一个程序并复测。",
            "required_answer_elements": ["保留首次测试、修正和复测"],
            "requires_multi_agent": True,
        }
        passed, metadata = task_policy_gate(
            task,
            {
                "metadata": {
                    "topology_id": "T1",
                    "functional_alias_resolution_passed": True,
                    "functional_alias_evidence_passed": True,
                    "delivery_validation_passed": True,
                }
            },
        )
        self.assertFalse(passed)
        self.assertTrue(metadata["feedback_loop_required"])
        self.assertFalse(metadata["feedback_loop_topology_passed"])
        self.assertIn(
            "feedback_loop_topology_incompatible",
            metadata["task_policy_penalties"],
        )

    def test_experiment_tools_default_on_with_explicit_off_switches(self) -> None:
        parser = build_parser()
        defaults = parser.parse_args([])
        self.assertTrue(defaults.enable_tools)
        self.assertTrue(defaults.tool_python)
        self.assertTrue(defaults.tool_web_fetch)
        self.assertTrue(defaults.tool_web_search)
        disabled = parser.parse_args(
            [
                "--no-enable-tools",
                "--no-tool-python",
                "--no-tool-web-fetch",
                "--no-tool-web-search",
            ]
        )
        self.assertFalse(disabled.enable_tools)
        self.assertFalse(disabled.tool_python)
        self.assertFalse(disabled.tool_web_fetch)
        self.assertFalse(disabled.tool_web_search)

    def test_multi_agent_task_rejects_t0_but_accepts_multi_agent(self) -> None:
        context = {"requires_multi_agent": True, "context_required": False}
        score, passed, metadata = apply_task_policy_qualification(
            4.5,
            True,
            task_context=context,
            trajectory={"metadata": {"topology_id": "T0"}},
        )
        self.assertEqual(score, 0.0)
        self.assertFalse(passed)
        self.assertFalse(metadata["topology_requirement_passed"])
        score, passed, metadata = apply_task_policy_qualification(
            4.5,
            True,
            task_context=context,
            trajectory={
                "metadata": {
                    "topology_id": "T2",
                    "functional_alias_resolution_passed": True,
                    "functional_alias_evidence_passed": True,
                }
            },
        )
        self.assertEqual(score, 4.5)
        self.assertTrue(passed)
        self.assertTrue(metadata["topology_requirement_passed"])

    def test_functional_alias_compatibility_matrix_for_all_multi_agent_tasks(self) -> None:
        tasks_path = Path(__file__).resolve().parent / "data" / "tasks.jsonl"
        tasks = [
            json.loads(line)
            for line in tasks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pending = json.loads(tasks_path.with_name("tasks_q141_q148_pending.json").read_text(encoding="utf-8"))
        multi_agent_tasks = [task for task in [*tasks, *pending["tasks"]] if task.get("requires_multi_agent")]
        self.assertEqual(len(multi_agent_tasks), 18)
        compatible_topologies = {
            "Q071": {"T2", "T4"},
            "Q072": {"T2", "T4"},
            "Q073": {"T1", "T2", "T3", "T4"},
            "Q074": {"T2", "T4"},
            "Q077": {"T2", "T4"},
            "Q078": {"T1", "T2", "T3", "T4"},
            "Q079": {"T1", "T2", "T3", "T4"},
            "Q136": {"T2", "T4"},
            "Q137": {"T2", "T4"},
            "Q138": {"T2", "T4"},
            "Q141": {"T2", "T4"},
            "Q142": {"T1", "T2", "T3", "T4"},
            "Q143": {"T1", "T2", "T4"},
            "Q144": {"T2", "T4"},
            "Q145": {"T4"},
            "Q146": {"T3", "T4"},
            "Q147": {"T3", "T4"},
            "Q148": {"T4"},
        }
        for task in multi_agent_tasks:
            for topology_id in ("T0", "T1", "T2", "T3", "T4"):
                with self.subTest(task_id=task["task_id"], topology=topology_id):
                    resolution = resolve_functional_aliases(
                        task["prompt"],
                        create_agent_network(
                            topology_id,
                            run_id=f"alias-{task['task_id']}-{topology_id}",
                        ),
                        required=True,
                    )
                    self.assertTrue(resolution.requirements)
                    self.assertEqual(
                        resolution.passed,
                        topology_id in compatible_topologies[task["task_id"]],
                    )
                    if not resolution.passed:
                        self.assertFalse(resolution.assignments)
                        continue
                    self.assertEqual(
                        len({item.agent_id for item in resolution.assignments}),
                        len(resolution.requirements),
                    )

    def test_incompatible_topology_runs_but_fails_alias_policy_gate(self) -> None:
        prompt = (
            "请让一个 Agent 分析需要掌握的知识，一个 Agent 查找免费学习资料，"
            "另一个 Agent 制定四周学习计划。"
        )
        resolution = resolve_functional_aliases(
            prompt,
            create_agent_network("T1", run_id="alias-incompatible"),
            required=True,
        )
        self.assertFalse(resolution.passed)
        score, passed, metadata = apply_task_policy_qualification(
            4.5,
            True,
            task_context={"requires_multi_agent": True, "context_required": False},
            trajectory={
                "metadata": {
                    "topology_id": "T1",
                    "functional_alias_resolution_passed": resolution.passed,
                    "functional_alias_evidence_passed": False,
                }
            },
        )
        self.assertEqual(score, 0.0)
        self.assertFalse(passed)
        self.assertIn(
            "functional_alias_incompatible_topology",
            metadata["task_policy_penalties"],
        )

    def test_context_read_requires_successful_content_access(self) -> None:
        required = ["data/Q140/01_原项目要求.md", "data/Q140/02_新项目要求.md"]
        report = {
            "trace": [
                {
                    "tool_calls": [
                        {
                            "name": "list_task_assets",
                            "arguments": {},
                            "ok": True,
                            "output": "data/Q140/01_原项目要求.md",
                        },
                        {
                            "name": "read_file",
                            "arguments": {"path": required[0]},
                            "ok": True,
                            "output": "content",
                        },
                        {
                            "name": "read_file",
                            "arguments": {"path": required[1]},
                            "ok": False,
                            "output": "failed",
                        },
                    ]
                }
            ]
        }
        self.assertEqual(report_context_files_read(report, required), [required[0]])

    def test_tool_context_requires_visible_artifact_delivery(self) -> None:
        context = self.registry.system_context()
        self.assertIn("最终答案必须包含可直接使用的实际交付", context)
        self.assertIn("run_python 临时目录中的文件不会自动交付", context)
        self.assertIn("必须至少成功调用一次 web_search", context)

    def test_rubric_policy_excludes_hidden_collaboration_from_quality(self) -> None:
        self.assertIn("user-visible final answer", RUBRIC_GENERATION_SYSTEM)
        self.assertIn("internal collaboration", RUBRIC_GENERATION_SYSTEM)
        self.assertIn("Required Artifacts Are Hard Requirements", RUBRIC_GENERATION_SYSTEM)
        self.assertIn("把它视为已经交付的实际产物", FINALIZER_SYSTEM_PROMPT)
        self.assertIn("支撑主要结论的关键指标", FINALIZER_SYSTEM_PROMPT)

    def test_dynamic_rubric_requires_exact_requirement_coverage(self) -> None:
        dimensions = [
            EvalDimension(
                name=name,
                description=f"用于评价{name}是否完整满足当前任务要求。",
                scoring_criteria={score: f"等级{score}" for score in range(1, 6)},
            )
            for name in ["事实准确性", "需求覆盖度", "方案质量", "验证方法", "表达质量"]
        ]
        rubric = DynamicRubric(
            task_id="QX",
            dimensions=dimensions,
            requirement_coverage={
                "事实准确性": ["解释核心概念"],
                "需求覆盖度": ["给出执行步骤"],
            },
        )
        task = SimpleNamespace(
            task_id="QX",
            context={
                "required_answer_elements": ["解释核心概念", "给出执行步骤"],
            },
        )
        validated = LLMRubricGenerator._validate_rubric(
            rubric,
            task,
            expected_dimensions=5,
        )
        self.assertEqual(validated.dimension_names, rubric.dimension_names)

        duplicated = rubric.model_copy(
            update={
                "requirement_coverage": {
                    "事实准确性": ["解释核心概念", "给出执行步骤"],
                    "需求覆盖度": ["给出执行步骤"],
                }
            }
        )
        with self.assertRaises(Exception):
            LLMRubricGenerator._validate_rubric(
                duplicated,
                task,
                expected_dimensions=5,
            )

    async def test_rubric_retry_prompt_lists_exact_required_strings(self) -> None:
        required = ["前提中的完整长句，不得改写", "给出优先学习顺序"]
        dimensions = [
            EvalDimension(
                name=name,
                description=f"评估{name}是否满足任务要求。",
                scoring_criteria={score: f"等级{score}" for score in range(1, 6)},
            )
            for name in ["需求覆盖", "学习顺序"]
        ]
        invalid = DynamicRubric(
            task_id="QX",
            dimensions=dimensions,
            requirement_coverage={"需求覆盖": [], "学习顺序": []},
        )
        valid = invalid.model_copy(
            update={
                "requirement_coverage": {
                    "需求覆盖": [required[0]],
                    "学习顺序": [required[1]],
                }
            }
        )

        class FakeClient:
            def __init__(self) -> None:
                self.calls = 0
                self.messages: list[object] = []

            async def generate_structured(self, messages: object, *args: object, **kwargs: object) -> DynamicRubric:
                self.messages.append(messages)
                self.calls += 1
                return invalid if self.calls == 1 else valid

        client = FakeClient()
        rubric = await LLMRubricGenerator(client).generate(
            TaskDescription(
                task_id="QX",
                instruction="测试任务",
                context={"required_answer_elements": required},
            ),
            num_dimensions=2,
        )
        self.assertEqual(rubric.requirement_coverage_issues(required), [])
        retry_text = client.messages[1][-1]["content"]
        self.assertIn(required[0], retry_text)
        self.assertIn(required[1], retry_text)
        self.assertIn("character-for-character", retry_text)

    def test_human_rubric_review_allows_only_valid_coverage_edits(self) -> None:
        task = {
            "task_id": "QX",
            "title": "测试",
            "prompt": "解释A和B",
            "required_answer_elements": ["解释A", "解释B"],
            "rubric_dimension_mode": "dynamic",
            "review_status": "reviewed",
        }
        dimensions = [
            EvalDimension(
                name=name,
                description=f"用于评价{name}是否完整满足当前任务要求。",
                scoring_criteria={score: f"等级{score}" for score in range(1, 6)},
            )
            for name in ["维度A", "维度B"]
        ]
        rubric = DynamicRubric(
            task_id="QX",
            dimensions=dimensions,
            requirement_coverage={"维度A": ["解释A"], "维度B": ["解释B"]},
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "QX.json"
            save_pending_rubric_review(
                path,
                task=task,
                rubric=rubric,
                num_dimensions=2,
                judge_model="judge",
                judge_thinking_mode="disabled",
                tool_policy_fingerprint=None,
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["review_status"] = "approved"
            payload["reviewed_requirement_coverage"] = {
                "维度A": ["解释B"],
                "维度B": ["解释A"],
            }
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            approved = load_approved_rubric_review(
                path,
                task=task,
                num_dimensions=2,
                judge_model="judge",
                judge_thinking_mode="disabled",
                tool_policy_fingerprint=None,
            )
            self.assertEqual(
                approved.requirement_coverage,
                payload["reviewed_requirement_coverage"],
            )

            payload["generated_rubric"]["dimensions"][0]["name"] = "被篡改"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "generated_rubric 被人工修改"):
                load_approved_rubric_review(
                    path,
                    task=task,
                    num_dimensions=2,
                    judge_model="judge",
                    judge_thinking_mode="disabled",
                    tool_policy_fingerprint=None,
                )

    def test_task_audit_accepts_dynamic_dimensions_only(self) -> None:
        task = {
            "task_id": "QX",
            "schema_version": "1.3",
            "required_answer_elements": ["回答问题"],
            "rubric_dimension_mode": "dynamic",
            "review_status": "reviewed",
            "requires_multi_agent": False,
            "required_context_files": [],
            "metadata": {
                "task_requirement_audit_version": "1.3",
                "required_elements_source": (
                    "data/task_required_elements_review.json"
                ),
            },
        }
        validate_task_requirement_records([task], num_dimensions=5)
        with self.assertRaises(ValueError):
            validate_task_requirement_records(
                [{**task, "answer_dimensions": ["固定维度"] * 5}],
                num_dimensions=5,
            )

    def test_tasks_use_integrated_human_required_elements(self) -> None:
        data_dir = Path(__file__).resolve().parent / "data"
        tasks = [
            json.loads(line)
            for line in (data_dir / "tasks.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        review = json.loads(
            (data_dir / "task_required_elements_review.json").read_text(
                encoding="utf-8"
            )
        )
        reviewed_by_id = {row["task_id"]: row for row in review["tasks"]}
        self.assertEqual([task["task_id"] for task in tasks], [f"Q{i:03d}" for i in range(1, 141)])
        self.assertEqual(review["status"], "integrated_into_tasks_jsonl")
        self.assertEqual(len(reviewed_by_id), len(tasks))
        for task in tasks:
            with self.subTest(task_id=task["task_id"]):
                self.assertEqual(task["schema_version"], "1.3")
                self.assertEqual(
                    task["required_answer_elements"],
                    reviewed_by_id[task["task_id"]][
                        "proposed_required_answer_elements"
                    ],
                )
                self.assertEqual(
                    task["metadata"]["required_elements_source"],
                    "data/task_required_elements_review.json",
                )

    def test_final_answer_dimension_gate_blocks_masked_failure(self) -> None:
        score, passed = qualification_result(
            trajectory_score=4.8,
            final_answer_score=4.5,
            final_answer_dimension_scores={
                "事实正确性": 5.0,
                "需求覆盖度": 5.0,
                "必需图表": 3.0,
            },
            score_source="final_answer",
            threshold=4.0,
            final_answer_dimension_threshold=4.0,
        )
        self.assertEqual(score, 4.5)
        self.assertFalse(passed)

        _, passed = qualification_result(
            trajectory_score=3.0,
            final_answer_score=4.2,
            final_answer_dimension_scores={"事实正确性": 4.0, "需求覆盖度": 4.0},
            score_source="final_answer",
            threshold=4.0,
            final_answer_dimension_threshold=4.0,
        )
        self.assertTrue(passed)

    async def test_file_search_and_path_boundary(self) -> None:
        listed = await self.registry.execute("list_task_assets", {})
        self.assertTrue(listed.ok)
        self.assertIn("README.md", listed.output)

        files = await self.registry.execute(
            "list_files", {"path": ".", "recursive": False}
        )
        self.assertTrue(files.ok)
        self.assertIn("README.md", files.output)

        read = await self.registry.execute(
            "read_file",
            {"path": "README.md", "start_line": 1, "max_lines": 3},
        )
        self.assertTrue(read.ok)
        self.assertIn("path=README.md", read.output)

        searched = await self.registry.execute(
            "search_files",
            {"query": "DeepSeek", "path": ".", "max_results": 3},
        )
        self.assertTrue(searched.ok)
        self.assertIn("README.md", searched.output)

        escaped = await self.registry.execute("read_file", {"path": "../README.md"})
        self.assertFalse(escaped.ok)
        secret = await self.registry.execute("read_file", {"path": ".env"})
        self.assertFalse(secret.ok)

    async def test_list_files_allows_only_virtual_parent_of_declared_asset(self) -> None:
        registry = ToolRegistry(
            ToolConfig(
                enabled=True,
                workspace_root=Path(__file__).resolve().parent,
                asset_paths=("data/Q094.csv",),
            )
        )
        listed = await registry.execute(
            "list_files", {"path": "data", "recursive": False}
        )
        self.assertTrue(listed.ok)
        self.assertIn("data/Q094.csv", listed.output)
        self.assertNotIn("tasks.jsonl", listed.output)

        unrelated = await registry.execute(
            "list_files", {"path": "adarubric", "recursive": False}
        )
        self.assertFalse(unrelated.ok)

    async def test_runtime_entrypoint_trace_rejects_unexecuted_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "deliverables" / "app.py"
            source.parent.mkdir()
            source.write_text("def main(argv):\n    return 0\n", encoding="utf-8")
            registry = ToolRegistry(ToolConfig(
                enabled=True, workspace_root=root, python_workspace_root=root,
                output_directory="deliverables", enable_python=True,
            ))
            registry.configure_logical_deliverables([{
                "logical_id": "primary_source", "kind": "source_code",
                "owner": "code_generation", "explicit_path": "deliverables/app.py",
                "public_contract": {"entrypoint": "main", "required_symbols": ["main"]},
            }])
            registry._register_artifact(
                "primary_source", "deliverables/app.py",
                "T4/developer/alias=code_generation",
            )
            view = registry.scoped_for("T4", "tester", functional_alias_key="testing")
            self.assertIsNotNone(view)
            view = view.restricted_to(
                ("run_python",), run_python_validator=lambda _code: None,
                runtime_required_paths=("deliverables/app.py",),
            )
            self.assertIsNotNone(view)
            probe = await view.execute("run_python", {
                "code": "P='deliverables/app.py'\nx=1\nassert x==1\n",
            })
            self.assertFalse(probe.ok)
            self.assertEqual(probe.failure_kind, "evidence_validation")
            self.assertEqual(probe.runtime_entrypoint_calls, ())
            checked = await view.execute("run_python", {
                "code": (
                    "import importlib.util\nP='deliverables/app.py'\n"
                    "s=importlib.util.spec_from_file_location('app',P)\n"
                    "m=importlib.util.module_from_spec(s);s.loader.exec_module(m)\n"
                    "def run_case(argv): return m.main(argv)\n"
                    "failures=[]\nresult=run_case([])\n"
                    "if result!=0: failures.append(result)\n"
                    "if failures: raise AssertionError(failures)\n"
                ),
            })
            self.assertTrue(checked.ok, checked.output)
            self.assertEqual(checked.runtime_entrypoint_calls, (
                {"path": "deliverables/app.py", "entrypoint": "main"},
            ))
            failed = await view.execute("run_python", {
                "code": (
                    "import importlib.util\nP='deliverables/app.py'\n"
                    "s=importlib.util.spec_from_file_location('app',P)\n"
                    "m=importlib.util.module_from_spec(s);s.loader.exec_module(m)\n"
                    "result=m.main([])\nassert result==1\n"
                ),
            })
            self.assertFalse(failed.ok)
            self.assertEqual(failed.failure_kind, "execution_error")
            self.assertEqual(failed.runtime_entrypoint_calls, checked.runtime_entrypoint_calls)
            self.assertIn("AssertionError", failed.output)

    async def test_python_runner(self) -> None:
        result = await self.registry.execute(
            "run_python",
            {"code": "print(sum([1, 2, 3]))"},
        )
        self.assertTrue(result.ok)
        self.assertIn("6", result.output)

        unicode_result = await self.registry.execute(
            "run_python", {"code": "print('░ UTF-8')"}
        )
        self.assertTrue(unicode_result.ok)
        self.assertIn("░ UTF-8", unicode_result.output)

        asset = await self.registry.execute(
            "run_python",
            {
                "code": (
                    "from pathlib import Path\n"
                    "text = Path('README.md').read_text(encoding='utf-8')\n"
                    "print('DeepSeek' in text)"
                )
            },
        )
        self.assertTrue(asset.ok)
        self.assertIn("true", asset.output.lower())

        directory_registry = ToolRegistry(
            ToolConfig(
                enabled=True,
                workspace_root=Path(__file__).resolve().parent,
                asset_paths=("data/Q138",),
                enable_python=True,
                max_output_chars=5000,
            )
        )
        directory_asset = await directory_registry.execute(
            "run_python",
            {
                "code": (
                    "from pathlib import Path\n"
                    "print(Path('data/Q138/network_before.csv').is_file())"
                )
            },
        )
        self.assertTrue(directory_asset.ok)
        self.assertIn("true", directory_asset.output.lower())

        csv_registry = ToolRegistry(
            ToolConfig(
                enabled=True,
                workspace_root=Path(__file__).resolve().parent,
                asset_paths=("data/Q094.csv",),
                enable_python=True,
                max_output_chars=5000,
            )
        )
        csv_asset = await csv_registry.execute(
            "run_python",
            {
                "code": (
                    "import csv\n"
                    "with open('data/Q094.csv', encoding='utf-8') as handle:\n"
                    "    rows = list(csv.DictReader(handle))\n"
                    "print(len(rows), rows[0]['event_type_simulated'])"
                )
            },
        )
        self.assertTrue(csv_asset.ok)
        self.assertIn("Controller reset", csv_asset.output)

        blocked = await self.registry.execute(
            "run_python",
            {"code": "open('../README.md').read()"},
        )
        self.assertFalse(blocked.ok)
        self.assertEqual(blocked.failure_kind, "execution_error")
        self.assertIn('"exit_code": 1', blocked.output)
        self.assertIn("sandbox blocks filesystem path", blocked.output)

        enumerated = await self.registry.execute(
            "run_python",
            {"code": "import os; print(list(os.walk('/'))[:1])"},
        )
        self.assertFalse(enumerated.ok)
        self.assertIn("sandbox blocks directory enumeration", enumerated.output)

    def test_execution_evidence_must_exercise_named_artifact(self) -> None:
        probe_only = SimpleNamespace(
            tool_calls=(
                {
                    "name": "run_python",
                    "ok": True,
                    "arguments": {
                        "code": "import hashlib; print(hashlib.sha256(open('todo.py','rb').read()).hexdigest())"
                    },
                },
            )
        )
        exercised = SimpleNamespace(
            tool_calls=(
                {
                    "name": "run_python",
                    "ok": True,
                    "arguments": {
                        "code": "import todo; assert todo.main(['list']) == 0"
                    },
                },
            )
        )
        exercised_without_literal_assert = SimpleNamespace(
            tool_calls=(
                {
                    "name": "run_python",
                    "ok": True,
                    "arguments": {
                        "code": (
                            "import todo\n"
                            "rc = todo.main(['list'])\n"
                            "if rc != 0:\n"
                            "    raise RuntimeError('list failed')\n"
                        )
                    },
                },
            )
        )
        failed = SimpleNamespace(
            tool_calls=(
                {
                    "name": "run_python",
                    "ok": False,
                    "arguments": {
                        "code": "import todo; assert todo.main(['list']) == 0"
                    },
                },
            )
        )
        generated_only = SimpleNamespace(
            tool_calls=(
                {
                    "name": "run_python",
                    "ok": True,
                    "arguments": {
                        "code": (
                            "from pathlib import Path\n"
                            "source = '''def main():\\n    return 0\\n'''\n"
                            "Path('todo.py').write_text(source)\n"
                            "assert Path('todo.py').exists()\n"
                        )
                    },
                },
            )
        )
        import_probe_with_guard = SimpleNamespace(
            tool_calls=(
                {
                    "name": "run_python",
                    "ok": True,
                    "arguments": {
                        "code": (
                            "import importlib.util\n"
                            "spec = importlib.util.spec_from_file_location('todo', 'todo.py')\n"
                            "if spec is None:\n"
                            "    raise RuntimeError('cannot import')\n"
                        )
                    },
                },
            )
        )
        source_read_probe = SimpleNamespace(
            tool_calls=(
                {
                    "name": "run_python",
                    "ok": True,
                    "arguments": {
                        "code": (
                            "import os\n"
                            "p = 'todo.py'\n"
                            "assert os.path.exists(p)\n"
                            "source = open(p, encoding='utf-8').read()\n"
                            "print(len(source), source[:100])\n"
                        )
                    },
                },
            )
        )
        hash_and_introspection_probe = SimpleNamespace(
            tool_calls=(
                {
                    "name": "run_python",
                    "ok": True,
                    "arguments": {
                        "code": (
                            "import hashlib, inspect, todo\n"
                            "digest = hashlib.sha256(open('todo.py','rb').read()).hexdigest()\n"
                            "assert digest and inspect.getsource(todo.main)\n"
                            "print(dir(todo), getattr(todo, 'main'))\n"
                        )
                    },
                },
            )
        )
        self.assertFalse(
            AgentNetworkRunner._has_successful_run_python(probe_only, ("todo.py",))
        )
        self.assertTrue(
            AgentNetworkRunner._has_successful_run_python(exercised, ("todo.py",))
        )
        self.assertTrue(
            AgentNetworkRunner._has_successful_run_python(
                exercised_without_literal_assert,
                ("todo.py",),
            )
        )
        self.assertFalse(
            AgentNetworkRunner._has_successful_run_python(failed, ("todo.py",))
        )
        self.assertFalse(
            AgentNetworkRunner._has_successful_run_python(
                generated_only,
                ("todo.py",),
            )
        )
        self.assertFalse(
            AgentNetworkRunner._has_successful_run_python(
                import_probe_with_guard,
                ("todo.py",),
            )
        )
        self.assertFalse(
            AgentNetworkRunner._has_successful_run_python(
                source_read_probe,
                ("todo.py",),
            )
        )
        self.assertFalse(
            AgentNetworkRunner._has_successful_run_python(
                hash_and_introspection_probe,
                ("todo.py",),
            )
        )

    def test_q146_style_main_call_accepts_non_assert_failure_branch(self) -> None:
        code = (
            "import importlib.util\n"
            "spec = importlib.util.spec_from_file_location('m', "
            "'deliverables/migrate_config.py')\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "result = module.main(['--help'])\n"
            "if result not in (0, None):\n"
            "    raise RuntimeError('main failed')\n"
        )
        print_only = code.replace(
            "if result not in (0, None):\n    raise RuntimeError('main failed')\n",
            "print(result)\n",
        )

        self.assertTrue(
            AgentNetworkRunner._python_code_exercises_artifact(
                code,
                ("deliverables/migrate_config.py",),
            )
        )
        self.assertTrue(
            AgentNetworkRunner._python_code_checks_entrypoint_result(
                code,
                ("main",),
            )
        )
        self.assertFalse(
            AgentNetworkRunner._python_code_exercises_artifact(
                print_only,
                ("deliverables/migrate_config.py",),
            )
        )
        self.assertTrue(AgentNetworkRunner._python_code_is_liveness_only(code))
        self.assertFalse(
            AgentNetworkRunner._python_code_exercises_business_behavior(
                code,
                ("deliverables/migrate_config.py",),
            )
        )

        business = code.replace(
            "['--help']",
            "['--input', 'deliverables/.runtime/in.yaml', "
            "'--output', 'deliverables/.runtime/out.json']",
        )
        self.assertFalse(AgentNetworkRunner._python_code_is_liveness_only(business))
        self.assertTrue(
            AgentNetworkRunner._python_code_exercises_business_behavior(
                business,
                ("deliverables/migrate_config.py",),
            )
        )

    def test_machine_report_rejects_blocked_status_and_unbacked_successes(self) -> None:
        current_hash = "a" * 64
        payload = {
            "overall_status": "partial_release_blocked",
            "execution_records": [
                {
                    "status": "succeeded_minimal_path_only",
                    "executed_version_sha256": current_hash,
                },
                {
                    "status": "succeeded_idempotency_smoke_only",
                    "executed_version_sha256": current_hash,
                },
            ],
        }

        issues = AgentNetworkRunner._machine_report_payload_issues(
            payload,
            current_hashes={current_hash},
            actual_business_calls=[
                {
                    "trace_index": 4,
                    "tool_call_index": 1,
                    "agent_id": "developer:1",
                    "source_sha256": [current_hash],
                }
            ],
        )

        self.assertTrue(any("自报阻断状态" in issue for issue in issues))
        self.assertTrue(any("无法绑定真实轨迹调用" in issue for issue in issues))

    def test_machine_report_accepts_trace_bounded_current_hash_record(self) -> None:
        current_hash = "b" * 64
        payload = {
            "overall_status": "passed",
            "execution_records": [
                {
                    "status": "succeeded",
                    "executed_version_sha256": current_hash,
                    "trace_index": 4,
                    "tool_call_index": 1,
                    "agent_id": "developer:1",
                }
            ],
        }
        self.assertEqual(
            AgentNetworkRunner._machine_report_payload_issues(
                payload,
                current_hashes={current_hash},
                actual_business_calls=[
                    {
                        "trace_index": 4,
                        "tool_call_index": 1,
                        "agent_id": "developer:1",
                        "source_sha256": [current_hash],
                    }
                ],
            ),
            (),
        )

    def test_machine_report_accepts_matching_hash_list_and_rejects_conflict(self) -> None:
        current_hash = "c" * 64
        record = {
            "status": "succeeded", "trace_index": 4, "tool_call_index": 1,
            "agent_id": "developer:1", "source_sha256": [current_hash],
            "executed_version_sha256": current_hash,
        }
        calls = [{"trace_index": 4, "tool_call_index": 1,
                  "agent_id": "developer:1", "source_sha256": [current_hash]}]
        self.assertEqual(
            AgentNetworkRunner._machine_report_payload_issues(
                {"overall_status": "passed", "execution_records": [record]},
                current_hashes={current_hash}, actual_business_calls=calls,
            ), (),
        )
        conflicting = {**record, "source_sha256": ["d" * 64]}
        issues = AgentNetworkRunner._machine_report_payload_issues(
            {"overall_status": "passed", "execution_records": [conflicting]},
            current_hashes={current_hash}, actual_business_calls=calls,
        )
        self.assertTrue(any("相互冲突" in issue for issue in issues))

    def test_machine_report_release_contract_is_profile_scoped(self) -> None:
        audit_payload = {
            "status": "open",
            "not_yet_run": ["future optional probe"],
            "tool": {"sha256_at_first_review": "TO_BE_FILLED_AFTER_FIRST_RUN"},
        }
        self.assertEqual(
            AgentNetworkRunner._machine_report_payload_issues(
                audit_payload,
                current_hashes=set(),
                actual_business_calls=[],
            ),
            (),
        )

        issues = AgentNetworkRunner._machine_report_payload_issues(
            audit_payload,
            current_hashes=set(),
            actual_business_calls=[],
            require_release_status=True,
        )
        self.assertTrue(any("overall_status" in issue for issue in issues))
        self.assertTrue(any("not_yet_run" in issue for issue in issues))
        self.assertTrue(any("sha256_at_first_review" in issue for issue in issues))

    def test_behavior_evidence_rejects_process_spawning_apis(self) -> None:
        blocked = (
            "import subprocess as sp\n"
            "sp.run(['python', 'todo.py'])\n"
        )
        blocked_from_import = (
            "from subprocess import Popen as launch\n"
            "launch(['python', 'todo.py'])\n"
        )
        direct_import = (
            "import importlib.util\n"
            "spec = importlib.util.spec_from_file_location('todo', 'todo.py')\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "rc = module.main(['list'])\n"
            "if rc != 0:\n"
            "    raise RuntimeError('list failed')\n"
        )
        self.assertTrue(
            AgentNetworkRunner._python_code_uses_blocked_process_api(blocked)
        )
        self.assertTrue(
            AgentNetworkRunner._python_code_uses_blocked_process_api(
                blocked_from_import
            )
        )
        self.assertFalse(
            AgentNetworkRunner._python_code_uses_blocked_process_api(direct_import)
        )

    def test_entrypoint_evidence_requires_deterministic_result_oracle(self) -> None:
        weak_hash_probe = (
            "import hashlib, importlib.util\n"
            "spec = importlib.util.spec_from_file_location('app', 'diagnose_tool.py')\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "assert hashlib.sha256(open('diagnose_tool.py','rb').read()).hexdigest()\n"
        )
        asserted_result = (
            "import diagnose_tool\n"
            "result = diagnose_tool.diagnose('.', 'error')\n"
            "assert isinstance(result, list)\n"
        )
        conditional_failure = (
            "import diagnose_tool\n"
            "result = diagnose_tool.diagnose('.', 'error')\n"
            "if not isinstance(result, list):\n"
            "    raise RuntimeError('bad result')\n"
        )
        unittest_check = (
            "import unittest, diagnose_tool\n"
            "result = diagnose_tool.diagnose('.', 'error')\n"
            "unittest.TestCase().assertIsInstance(result, list)\n"
        )
        self.assertFalse(
            AgentNetworkRunner._python_code_checks_entrypoint_result(
                weak_hash_probe,
                ("diagnose",),
            )
        )
        self.assertTrue(
            AgentNetworkRunner._python_code_checks_entrypoint_result(
                asserted_result,
                ("diagnose",),
            )
        )
        self.assertTrue(
            AgentNetworkRunner._python_code_checks_entrypoint_result(
                conditional_failure,
                ("diagnose",),
            )
        )
        self.assertTrue(
            AgentNetworkRunner._python_code_checks_entrypoint_result(
                unittest_check,
                ("diagnose",),
            )
        )

    async def test_execution_evidence_is_bound_to_post_execution_artifact_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            developer = registry.scoped_for("T4", "developer")
            self.assertIsNotNone(developer)
            created = await developer.execute(
                "run_python",
                {
                    "code": (
                        "from pathlib import Path\n"
                        "Path('answer.py').write_text('def main(): return 1\\n')\n"
                        "import runpy\n"
                        "ns = runpy.run_path('answer.py')\n"
                        "assert ns['main']() == 1\n"
                    )
                },
            )
            self.assertTrue(created.ok)
            self.assertEqual(created.artifacts_before, ())
            self.assertEqual(created.artifacts_after[0]["path"], "answer.py")
            recorded_hash = created.artifacts_after[0]["sha256"]
            output = SimpleNamespace(
                tool_calls=(
                    {
                        "name": created.name,
                        "ok": created.ok,
                        "arguments": created.arguments,
                        "artifacts_before": created.artifacts_before,
                        "artifacts_after": created.artifacts_after,
                    },
                )
            )
            # A call that creates/revises source cannot also certify that version.
            self.assertFalse(
                AgentNetworkRunner._has_successful_run_python(
                    output,
                    ("answer.py",),
                    {"answer.py": recorded_hash},
                )
            )
            verified = await developer.execute(
                "run_python",
                {
                    "code": (
                        "import runpy\n"
                        "ns = runpy.run_path('answer.py')\n"
                        "assert ns['main']() == 1\n"
                    )
                },
            )
            stable_output = SimpleNamespace(
                tool_calls=(
                    {
                        "name": verified.name,
                        "ok": verified.ok,
                        "arguments": verified.arguments,
                        "artifacts_before": verified.artifacts_before,
                        "artifacts_after": verified.artifacts_after,
                    },
                )
            )
            self.assertTrue(
                AgentNetworkRunner._has_successful_run_python(
                    stable_output,
                    ("answer.py",),
                    {"answer.py": recorded_hash},
                )
            )
            changed = await developer.execute(
                "run_python",
                {"code": "from pathlib import Path; Path('answer.py').write_text('def main(): return 2\\n')"},
            )
            self.assertTrue(changed.ok)
            current_hash = registry.trajectory_artifacts()[0]["sha256"]
            self.assertNotEqual(current_hash, recorded_hash)
            self.assertFalse(
                AgentNetworkRunner._has_successful_run_python(
                    stable_output,
                    ("answer.py",),
                    {"answer.py": current_hash},
                )
            )

    def test_source_patch_guard_is_not_behavior_execution_evidence(self) -> None:
        patch_guard = SimpleNamespace(
            tool_calls=(
                {
                    "name": "run_python",
                    "ok": True,
                    "arguments": {
                        "code": (
                            "src = open('answer.py', encoding='utf-8').read()\n"
                            "old1 = 'def main'\n"
                            "assert old1 in src\n"
                            "src = src.replace(old1, 'def main')\n"
                        )
                    },
                    "artifacts_before": (
                        {"path": "answer.py", "sha256": "same"},
                    ),
                    "artifacts_after": (
                        {"path": "answer.py", "sha256": "same"},
                    ),
                },
            )
        )
        self.assertFalse(
            AgentNetworkRunner._has_successful_run_python(
                patch_guard,
                ("answer.py",),
                {"answer.py": "same"},
            )
        )

    async def test_read_only_artifact_inspection_tracks_identity_and_revision(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            trajectory_registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            developer = trajectory_registry.scoped_for("T1", "developer")
            manager = trajectory_registry.scoped_for("T4", "manager")
            self.assertIsNotNone(developer)
            self.assertIsNotNone(manager)

            created = await developer.execute(
                "run_python",
                {"code": "from pathlib import Path; Path('answer.py').write_text('x = 1\\n')"},
            )
            self.assertTrue(created.ok)
            first = await manager.execute("inspect_artifacts", {})
            self.assertTrue(first.ok)
            first_payload = json.loads(first.output)
            first_artifact = first_payload["artifacts"][0]
            self.assertEqual(first_artifact["path"], "answer.py")
            self.assertEqual(first_artifact["revision"], 1)
            self.assertEqual(
                first_artifact["last_modified_by_scope"],
                "T1/developer",
            )

            changed = await developer.execute(
                "run_python",
                {"code": "from pathlib import Path; Path('answer.py').write_text('x = 2\\n')"},
            )
            self.assertTrue(changed.ok)
            second = json.loads((await manager.execute("inspect_artifacts", {})).output)
            second_artifact = second["artifacts"][0]
            self.assertEqual(second_artifact["artifact_id"], first_artifact["artifact_id"])
            self.assertNotEqual(second_artifact["sha256"], first_artifact["sha256"])
            self.assertEqual(second_artifact["revision"], 2)

    async def test_formal_artifact_registration_locks_path_and_rejects_temp(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            registry.configure_logical_deliverables(
                (
                    {
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "support_role:developer",
                        "explicit_path": None,
                    },
                    {
                        "logical_id": "machine_readable_report",
                        "kind": "json_report",
                        "owner": "summary",
                        "explicit_path": None,
                    },
                )
            )
            developer = registry.scoped_for("T1", "developer")
            manager = registry.scoped_for(
                "T4", "manager", functional_alias_key="summary"
            )
            self.assertIsNotNone(developer)
            self.assertIsNotNone(manager)
            created = await developer.execute(
                "run_python",
                {
                    "code": (
                        "from pathlib import Path\n"
                        "Path('app.py').write_text('print(1)\\n', encoding='utf-8')\n"
                        "Path('other.py').write_text('print(2)\\n', encoding='utf-8')\n"
                        "Path('selftest_tmp').mkdir(exist_ok=True)\n"
                        "Path('selftest_tmp/report.json').write_text('{}', encoding='utf-8')\n"
                    )
                },
            )
            self.assertTrue(created.ok)
            registered = await developer.execute(
                "register_artifact",
                {"logical_id": "primary_source", "path": "app.py"},
            )
            self.assertTrue(registered.ok)
            rebound = await developer.execute(
                "register_artifact",
                {"logical_id": "primary_source", "path": "other.py"},
            )
            self.assertFalse(rebound.ok)
            self.assertIn("不得改绑", rebound.output)
            temp_report = await manager.execute(
                "register_artifact",
                {
                    "logical_id": "machine_readable_report",
                    "path": "selftest_tmp/report.json",
                },
            )
            self.assertFalse(temp_report.ok)
            self.assertIn("临时/自测目录", temp_report.output)
            inspected = json.loads((await manager.execute("inspect_artifacts", {})).output)
            self.assertEqual(
                inspected["logical_artifact_bindings"][0]["path"],
                "app.py",
            )

    async def test_phase_view_limits_rounds_and_hides_unbound_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            registry.configure_logical_deliverables(
                (
                    {
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "support_role:developer",
                        "explicit_path": None,
                    },
                )
            )
            developer = registry.scoped_for("T4", "developer")
            self.assertIsNotNone(developer)
            self.assertTrue(
                (
                    await developer.execute(
                        "write_text_file",
                        {
                            "path": "app.py",
                            "content": "print(1)\n",
                            "logical_id": "primary_source",
                        },
                    )
                ).ok
            )
            self.assertTrue(
                (
                    await developer.execute(
                        "write_text_file",
                        {"path": "scratch_note.py", "content": "print(2)\n"},
                    )
                ).ok
            )
            phase = developer.restricted_to(
                ("inspect_artifacts",),
                max_tool_rounds=2,
                formal_artifacts_only=True,
            )
            self.assertIsNotNone(phase)
            self.assertEqual(phase.config.max_tool_rounds, 2)
            payload = json.loads((await phase.execute("inspect_artifacts", {})).output)
            self.assertTrue(payload["formal_only"])
            self.assertEqual(
                [item["path"] for item in payload["artifacts"]],
                ["app.py"],
            )
            self.assertGreater(payload["artifact_count"], payload["returned_count"])

    async def test_phase_run_python_validator_rejects_non_behavioral_probe(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            developer = registry.scoped_for("T4", "developer")
            self.assertIsNotNone(developer)
            phase = developer.restricted_to(
                ("run_python",),
                max_tool_rounds=2,
                run_python_validator=(
                    lambda code: None
                    if "assert" in code
                    else "必须包含行为 assert"
                ),
            )
            self.assertIsNotNone(phase)

            rejected = await phase.execute("run_python", {"code": "print('files')"})
            self.assertFalse(rejected.ok)
            self.assertEqual(rejected.failure_kind, "evidence_validation")
            self.assertIn("运行前拒绝", rejected.output)

            accepted = await phase.execute("run_python", {"code": "assert 1 + 1 == 2"})
            self.assertTrue(accepted.ok)

    async def test_behavior_phase_corrects_and_blocks_repeated_argparse_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=Path(temp),
                    output_directory="deliverables",
                    enable_python=True,
                    max_output_chars=10_000,
                )
            )
            registry = base.for_trajectory(Path(temp) / "trajectory")
            root = registry.config.python_workspace_root
            self.assertIsNotNone(root)
            source = root / "deliverables" / "app.py"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(
                "import argparse, json\n"
                "def build_parser():\n"
                "    p = argparse.ArgumentParser()\n"
                "    p.add_argument('--file', default='deliverables/.runtime/default.json')\n"
                "    sub = p.add_subparsers(dest='command', required=True)\n"
                "    add = sub.add_parser('add')\n"
                "    add.add_argument('title')\n"
                "    return p\n"
                "def main(argv=None):\n"
                "    ns = build_parser().parse_args(argv)\n"
                "    with open(ns.file, 'w', encoding='utf-8') as fh:\n"
                "        json.dump({'title': ns.title}, fh)\n"
                "    return 0\n",
                encoding="utf-8",
            )
            developer = registry.scoped_for("T4", "developer")
            self.assertIsNotNone(developer)
            phase = developer.restricted_to(
                ("run_python",),
                max_tool_rounds=2,
                run_python_validator=lambda code: None,
            )
            self.assertIsNotNone(phase)
            loader = (
                "import importlib.util\n"
                "spec=importlib.util.spec_from_file_location('app','deliverables/app.py')\n"
                "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            )
            wrong = loader + (
                "rc=m.main(['add','x','--file','deliverables/.runtime/out.json'])\n"
                "assert rc == 0\n"
            )
            first = await phase.execute("run_python", {"code": wrong})
            self.assertFalse(first.ok)
            self.assertEqual(first.failure_kind, "execution_error")
            self.assertIn("确定性接口纠错", first.output)
            self.assertIn("--file", first.output)

            repeated = await phase.execute("run_python", {"code": wrong})
            self.assertFalse(repeated.ok)
            self.assertEqual(repeated.failure_kind, "evidence_validation")
            self.assertIn("运行前拒绝了重复的已知错误", repeated.output)

            corrected = loader + (
                "rc=m.main(['--file','deliverables/.runtime/out.json','add','x'])\n"
                "assert rc == 0\n"
            )
            accepted = await phase.execute("run_python", {"code": corrected})
            self.assertTrue(accepted.ok)
            self.assertTrue((root / "deliverables" / ".runtime" / "out.json").is_file())

    async def test_phase_tool_validator_rejects_auxiliary_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            developer = registry.scoped_for("T4", "developer")
            self.assertIsNotNone(developer)
            phase = developer.restricted_to(
                ("write_text_file",),
                tool_call_validator=(
                    lambda name, args: (
                        "必须携带正式 logical_id"
                        if name == "write_text_file" and not args.get("logical_id")
                        else None
                    )
                ),
            )
            self.assertIsNotNone(phase)

            rejected = await phase.execute(
                "write_text_file",
                {"path": "probe_env.py", "content": "print(1)\n"},
            )
            self.assertFalse(rejected.ok)
            self.assertEqual(rejected.failure_kind, "phase_validation")
            self.assertFalse((Path(temp) / "trajectory" / "probe_env.py").exists())

    async def test_formal_source_size_budget_rejects_oversized_registration(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            registry.configure_logical_deliverables(
                (
                    {
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "support_role:developer",
                        "explicit_path": None,
                        "size_budget_chars": 20,
                    },
                )
            )
            developer = registry.scoped_for("T4", "developer")
            result = await developer.execute(
                "write_text_file",
                {
                    "path": "too_large.py",
                    "content": "value = 'this source is deliberately too large'\n",
                    "logical_id": "primary_source",
                },
            )
            self.assertFalse(result.ok)
            self.assertIn("超过紧凑交付预算", result.output)
            self.assertEqual(registry.logical_artifact_bindings(), [])
            self.assertFalse((Path(temp) / "trajectory" / "too_large.py").exists())

    async def test_rejected_append_atomically_restores_registered_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            registry.configure_logical_deliverables(
                (
                    {
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "support_role:developer",
                        "explicit_path": None,
                        "size_budget_chars": 20,
                    },
                )
            )
            developer = registry.scoped_for("T4", "developer")
            created = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "value = 1\n",
                    "logical_id": "primary_source",
                },
            )
            self.assertTrue(created.ok, created.output)
            before = registry.logical_artifact_bindings()[0]
            before_bytes = (Path(temp) / "trajectory" / "app.py").read_bytes()

            rejected = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "# this append makes the source much too large\n",
                    "mode": "append",
                    "logical_id": "primary_source",
                },
            )
            self.assertFalse(rejected.ok)
            self.assertEqual(
                (Path(temp) / "trajectory" / "app.py").read_bytes(),
                before_bytes,
            )
            after = registry.logical_artifact_bindings()[0]
            self.assertTrue(after["valid"])
            self.assertEqual(after["sha256"], before["sha256"])
            self.assertEqual(after["revision"], before["revision"])

    async def test_python_syntax_failure_rejects_registration_and_rolls_back(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            registry.configure_logical_deliverables(
                ({
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "support_role:developer",
                    "explicit_path": None,
                },)
            )
            developer = registry.scoped_for("T4", "developer")
            rejected = await developer.execute(
                "write_text_file",
                {
                    "path": "broken.py",
                    "content": "values = [x for (x in items)]\n",
                    "logical_id": "primary_source",
                },
            )
            self.assertFalse(rejected.ok)
            self.assertIn("Python 语法校验失败", rejected.output)
            self.assertIn("第1行", rejected.output)
            self.assertFalse((Path(temp) / "trajectory" / "broken.py").exists())
            self.assertEqual(registry.logical_artifact_bindings(), [])

    async def test_diagnostic_source_is_read_only_until_owner_registers_it(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            registry.configure_logical_deliverables((
                {
                    "logical_id": "implementation_contract",
                    "kind": "json_report",
                    "owner": "requirements_analysis",
                    "explicit_path": "implementation_contract.json",
                    "scheduler_managed": True,
                },
                {
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "support_role:developer",
                },
            ))
            registry.freeze_scheduler_json_artifact(
                "implementation_contract", "{}",
                caller_scope="T4/planner/alias=requirements_analysis/scheduler_contract_freeze",
            )
            content = b"def value():\n    return 42\n"
            registry.stage_diagnostic_source("app.py", content)
            developer = registry.scoped_for("T4", "developer")
            tester = registry.scoped_for("T4", "tester")
            args = {"logical_id": "primary_source", "path": "app.py"}
            self.assertFalse(any(
                item["logical_id"] == "primary_source"
                for item in registry.logical_artifact_bindings()
            ))
            self.assertFalse((await tester.execute("register_artifact", args)).ok)
            registered = await developer.execute("register_artifact", args)
            self.assertTrue(registered.ok, registered.output)
            self.assertFalse((await developer.execute(
                "write_text_file", {**args, "content": "pass\n"},
            )).ok)
            self.assertFalse((await tester.execute(
                "run_python", {"code": "from pathlib import Path\nPath('app.py').write_text('pass')"},
            )).ok)
            verified = await tester.execute(
                "run_python", {"code": "import app\nassert app.value() == 42"},
            )
            self.assertTrue(verified.ok, verified.output)
            registry.verify_diagnostic_source()
            binding = next(
                item for item in registry.logical_artifact_bindings()
                if item["logical_id"] == "primary_source"
            )
            self.assertEqual(binding["sha256"], hashlib.sha256(content).hexdigest())
            self.assertTrue(binding["valid"])

    async def test_acceptance_observes_business_result_and_real_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            registry = ToolRegistry(ToolConfig(
                enabled=True, workspace_root=root,
                python_workspace_root=root, output_directory="deliverables", enable_python=True,
            ))
            registry.configure_logical_deliverables(({
                "logical_id": "primary_source", "kind": "source_code",
                "owner": "support_role:developer",
                "public_contract": {"entrypoint": "run", "family": "python_cli_v1"},
            },))
            developer = registry.scoped_for("T4", "developer")
            tester = registry.scoped_for("T4", "tester")
            registered = await developer.execute("write_text_file", {
                "path": "app.py", "logical_id": "primary_source",
                "content": "def run(args):\n    print('{\"result\": \"rejected\"}')\n    return 2\n",
            })
            self.assertTrue(registered.ok, registered.output)
            result = await tester.execute("run_python", {"code": """
from deliverables import app
from pathlib import Path
path = Path('deliverables/input.txt')
path.write_bytes(b'fixture')
observe_acceptance(app.run, args=([],), before={'initial': path}, after={'final': path})
"""})
            self.assertTrue(result.ok, result.output)
            checks = [{"op": "same_bytes", "before": "initial", "after": "final"}]
            verify_acceptance_observations(
                {"expected_facts": {"exit_code": 2, "output.result": "rejected"}, "checks": checks},
                result.acceptance_observations,
            )
            with self.assertRaises(ValueError):
                verify_acceptance_observations(
                    {"expected_facts": {"exit_code": 0}}, result.acceptance_observations,
                )
            with self.assertRaises(ValueError):
                verify_acceptance_observations(
                    {"checks": [{**checks[0], "after": "never_captured"}]}, result.acceptance_observations,
                )
            erroneous_assertion = await tester.execute("run_python", {
                "code": result.arguments["code"] + "\nassert isinstance(2, dict)\n",
            })
            self.assertFalse(erroneous_assertion.ok)
            self.assertEqual(erroneous_assertion.script_error_type, "AssertionError")
            self.assertEqual(erroneous_assertion.acceptance_observations, result.acceptance_observations)

    async def test_acceptance_import_hint_preserves_normal_imports(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            tester = registry.scoped_for("T4", "tester")
            bad_import = "from observe_acceptance import observe_acceptance"
            failed = await tester.execute("run_python", {"code": bad_import})
            self.assertFalse(failed.ok)
            self.assertEqual(failed.script_error_type, "ModuleNotFoundError")
            self.assertIn("工具已注入 observe_acceptance", failed.output)
            unrelated = await tester.execute("run_python", {"code": "import aifd_missing_project_module"})
            self.assertFalse(unrelated.ok)
            self.assertNotIn("工具已注入 observe_acceptance", unrelated.output)
            valid = await tester.execute("run_python", {"code": """
from pathlib import Path
assert callable(observe_acceptance)
module = Path('observe_acceptance.py')
module.write_text('observe_acceptance = 42', encoding='utf-8')
from observe_acceptance import observe_acceptance
assert observe_acceptance == 42
"""})
            self.assertTrue(valid.ok, valid.output)

    async def test_acceptance_selects_file_and_stdout_from_same_entrypoint_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            registry = ToolRegistry(ToolConfig(
                enabled=True, workspace_root=root,
                python_workspace_root=root, output_directory="deliverables", enable_python=True,
            ))
            registry.configure_logical_deliverables(({
                "logical_id": "primary_source", "kind": "source_code",
                "owner": "support_role:developer",
                "public_contract": {"entrypoint": "run", "family": "python_cli_v1"},
            },))
            registered = await registry.scoped_for("T3", "developer").execute("write_text_file", {
                "path": "app.py", "logical_id": "primary_source",
                "content": """
import json
from pathlib import Path

def run(args):
    if args[0] == 'reject':
        print(json.dumps({'diagnostics': [{'code': 'BAD_INPUT'}]}))
        return 2
    Path(args[1]).write_text('{"port": 8080, "format": "json"}')
    print(json.dumps({'summary': 'written', 'port': 1}))
    return 0
""",
            })
            self.assertTrue(registered.ok, registered.output)
            tester = registry.scoped_for("T3", "tester")
            result = await tester.execute("run_python", {"code": """
from deliverables import app
from pathlib import Path
written = Path('deliverables/written.json')
absent = Path('deliverables/absent.json')
observe_acceptance(app.run, args=(['write', written],), output_file=written,
                   fact_sources={'output.port': 'file:/port', 'output.exists': 'file_exists',
                                 'summary': 'stdout:/summary'})
observe_acceptance(app.run, args=(['reject', absent],), output_file=absent,
                   fact_sources={'output.exists': 'file_exists', 'output.port': 'file:/port',
                                 'error.code': 'stdout:/diagnostics/0/code'})
"""})
            self.assertTrue(result.ok, result.output)
            first, second = result.acceptance_observations
            self.assertEqual(first["facts"], {
                "exit_code": 0, "output": {"port": 8080, "exists": True}, "summary": "written",
            })
            self.assertEqual(first["executed_json"], {"port": 8080, "format": "json"})
            self.assertEqual(second["facts"], {
                "exit_code": 2, "output": {"exists": False}, "error": {"code": "BAD_INPUT"},
            })
            self.assertNotIn("executed_json", second)
            with self.assertRaises(ValueError):
                verify_acceptance_observations(
                    {"expected_facts": {"output.port": 8080}}, [second],
                )
            for replacement in ("{'exit_code': 'stdout:/port'}", "{'output.exists': True}"):
                invalid = await tester.execute("run_python", {"code": f"""
from deliverables import app
observe_acceptance(app.run, args=(['reject'],), fact_sources={replacement})
"""})
                self.assertFalse(invalid.ok)
                self.assertFalse(invalid.acceptance_observations)

    async def test_owner_scoped_exact_replacement_is_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            registry.configure_logical_deliverables(
                ({
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "support_role:developer",
                    "explicit_path": None,
                },)
            )
            developer = registry.scoped_for("T4", "developer")
            researcher = registry.scoped_for(
                "T4",
                "researcher",
                functional_alias_key="dependency_diagnosis",
            )
            created = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "def value():\n    return 1\n",
                    "logical_id": "primary_source",
                },
            )
            self.assertTrue(created.ok, created.output)
            before_noop = dict(registry.logical_artifact_bindings()[0])
            no_op = await developer.execute(
                "replace_artifact_text",
                {
                    "logical_id": "primary_source",
                    "old_text": "return 1",
                    "new_text": "return 1",
                },
            )
            self.assertFalse(no_op.ok)
            self.assertIn("空替换不会修复制品", no_op.output)
            after_noop = registry.logical_artifact_bindings()[0]
            self.assertEqual(after_noop["sha256"], before_noop["sha256"])
            self.assertEqual(after_noop["revision"], before_noop["revision"])
            forbidden = await researcher.execute(
                "replace_artifact_text",
                {
                    "logical_id": "primary_source",
                    "old_text": "return 1",
                    "new_text": "return 2",
                },
            )
            self.assertFalse(forbidden.ok)
            replaced = await developer.execute(
                "replace_artifact_text",
                {
                    "logical_id": "primary_source",
                    "old_text": "return 1",
                    "new_text": "return 2",
                },
            )
            self.assertTrue(replaced.ok, replaced.output)
            path = Path(temp) / "trajectory" / "app.py"
            self.assertIn("return 2", path.read_text(encoding="utf-8"))
            before_invalid = path.read_bytes()
            invalid = await developer.execute(
                "replace_artifact_text",
                {
                    "logical_id": "primary_source",
                    "old_text": "return 2",
                    "new_text": "return (",
                },
            )
            self.assertFalse(invalid.ok)
            self.assertEqual(path.read_bytes(), before_invalid)
            self.assertTrue(registry.logical_artifact_bindings()[0]["valid"])

    async def test_deterministic_registered_entrypoint_verifier_records_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            registry.configure_logical_deliverables(
                (
                    {
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "support_role:developer",
                        "explicit_path": None,
                        "depends_on": ["component_a", "component_b", "component_c"],
                        "public_contract": {"entrypoint": "diagnose"},
                    },
                    *(
                        {
                            "logical_id": f"component_{suffix}",
                            "kind": "source_code",
                            "owner": "support_role:developer",
                            "explicit_path": None,
                        }
                        for suffix in ("a", "b", "c")
                    ),
                    {
                        "logical_id": "verification_fixture",
                        "kind": "fixture",
                        "owner": "support_role:developer",
                        "explicit_path": None,
                    },
                )
            )
            developer = registry.scoped_for("T4", "developer")
            manager = registry.scoped_for(
                "T4",
                "manager",
                functional_alias_key="summary",
            )
            for suffix in ("a", "b", "c"):
                component = await developer.execute(
                    "write_text_file",
                    {
                        "path": f"component_{suffix}.py",
                        "logical_id": f"component_{suffix}",
                        "content": "def diagnose(project_dir, error_log):\n    return []\n",
                    },
                )
                self.assertTrue(component.ok, component.output)
            primary = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "logical_id": "primary_source",
                    "content": (
                        "def diagnose(project_dir, error_log):\n"
                        "    return [dict(category=category,error_type='x',"
                        "possible_cause='x',evidence='x',recommendation='x',"
                        "confidence='high',priority=1) "
                        "for category in ('a','b','c')]\n"
                    ),
                },
            )
            fixture = await developer.execute(
                "write_text_file",
                {
                    "path": "fixture.py",
                    "logical_id": "verification_fixture",
                    "content": (
                        "from pathlib import Path\n"
                        "def build_fixture(target_dir):\n"
                        "    Path(target_dir, 'a.txt').write_text('x')\n"
                        "    return ['a.txt']\n"
                        "def sample_error_log(): return 'error'\n"
                        "def snapshot(target_dir):\n"
                        "    return {p.name:p.read_text() for p in Path(target_dir).iterdir()}\n"
                    ),
                },
            )
            self.assertTrue(primary.ok, primary.output)
            self.assertTrue(fixture.ok, fixture.output)
            verified = await manager.execute(
                "verify_registered_entrypoint",
                {
                    "logical_id": "primary_source",
                    "fixture_logical_id": "verification_fixture",
                },
            )
            self.assertTrue(verified.ok, verified.output)
            binding = next(
                item
                for item in registry.logical_artifact_bindings()
                if item["logical_id"] == "primary_source"
            )
            output = SimpleNamespace(tool_calls=(vars(verified),))
            self.assertTrue(
                AgentNetworkRunner._has_successful_run_python(
                    output,
                    ("app.py",),
                    {"app.py": binding["sha256"]},
                )
            )
            introduced_failure = await developer.execute(
                "replace_artifact_text",
                {
                    "logical_id": "primary_source",
                    "old_text": "error_type='x'",
                    "new_text": "error_type='ComponentExecutionError'",
                },
            )
            self.assertTrue(introduced_failure.ok, introduced_failure.output)
            rejected = await manager.execute(
                "verify_registered_entrypoint",
                {
                    "logical_id": "primary_source",
                    "fixture_logical_id": "verification_fixture",
                },
            )
            self.assertFalse(rejected.ok)
            self.assertIn("componentexecutionerror", rejected.output.casefold())

    async def test_binding_refresh_marks_external_budget_violation_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            registry.configure_logical_deliverables(
                (
                    {
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "support_role:developer",
                        "explicit_path": None,
                        "size_budget_chars": 20,
                    },
                )
            )
            developer = registry.scoped_for("T4", "developer")
            created = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "value = 1\n",
                    "logical_id": "primary_source",
                },
            )
            self.assertTrue(created.ok, created.output)
            (Path(temp) / "trajectory" / "app.py").write_text(
                "x" * 21,
                encoding="utf-8",
            )

            binding = registry.logical_artifact_bindings()[0]
            self.assertFalse(binding["valid"])
            self.assertIn("超过紧凑交付预算", binding["validation_error"])

    async def test_trajectory_read_and_direct_write_auto_bind_formal_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            registry.configure_logical_deliverables(
                (
                    {
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "support_role:developer",
                        "explicit_path": None,
                    },
                    {
                        "logical_id": "machine_readable_report",
                        "kind": "json_report",
                        "owner": "summary",
                        "explicit_path": None,
                    },
                )
            )
            developer = registry.scoped_for("T1", "developer")
            manager = registry.scoped_for(
                "T4", "manager", functional_alias_key="summary"
            )
            written = await developer.execute(
                "write_text_file",
                {
                    "path": "app.py",
                    "content": "def main():\n    return 0\n",
                    "logical_id": "primary_source",
                },
            )
            self.assertTrue(written.ok, written.output)
            read_back = await developer.execute(
                "read_file",
                {"path": "app.py", "max_lines": 20},
            )
            self.assertTrue(read_back.ok, read_back.output)
            self.assertIn("def main", read_back.output)
            listed = await developer.execute(
                "list_files",
                {"path": ".", "recursive": True},
            )
            self.assertTrue(listed.ok)
            self.assertIn("app.py", listed.output)
            report = await manager.execute(
                "write_text_file",
                {"path": "report.json", "content": '{"passed": true}'},
            )
            self.assertTrue(report.ok, report.output)
            bindings = {
                item["logical_id"]: item
                for item in registry.logical_artifact_bindings()
            }
            self.assertEqual(bindings["primary_source"]["path"], "app.py")
            self.assertEqual(
                bindings["primary_source"]["registration_mode"],
                "write_text_file_explicit",
            )
            self.assertEqual(
                bindings["machine_readable_report"]["registration_mode"],
                "automatic_unique_owner_write",
            )

    async def test_source_is_never_auto_bound_and_owner_can_correct_auto_binding(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            registry = self.registry.for_trajectory(Path(temp) / "trajectory")
            registry.configure_logical_deliverables(
                (
                    {
                        "logical_id": "primary_source",
                        "kind": "source_code",
                        "owner": "support_role:developer",
                        "explicit_path": None,
                    },
                    {
                        "logical_id": "machine_readable_report",
                        "kind": "json_report",
                        "owner": "summary",
                        "explicit_path": None,
                    },
                )
            )
            developer = registry.scoped_for("T1", "developer")
            manager = registry.scoped_for(
                "T4", "manager", functional_alias_key="summary"
            )
            fixture = await developer.execute(
                "write_text_file",
                {"path": "fixture/broken.py", "content": "if True print(1)\n"},
            )
            self.assertTrue(fixture.ok)
            self.assertNotIn(
                "primary_source",
                {item["logical_id"] for item in registry.logical_artifact_bindings()},
            )
            first_report = await manager.execute(
                "write_text_file",
                {"path": "draft.json", "content": '{"draft": true}'},
            )
            self.assertTrue(first_report.ok)
            corrected = await manager.execute(
                "write_text_file",
                {
                    "path": "final.json",
                    "content": '{"status": "final"}',
                    "logical_id": "machine_readable_report",
                },
            )
            self.assertTrue(corrected.ok, corrected.output)
            binding = next(
                item
                for item in registry.logical_artifact_bindings()
                if item["logical_id"] == "machine_readable_report"
            )
            self.assertEqual(binding["path"], "final.json")
            self.assertEqual(len(binding["superseded_bindings"]), 1)
            self.assertEqual(
                binding["superseded_bindings"][0]["path"],
                "draft.json",
            )

    async def test_model_tool_loop(self) -> None:
        client = object.__new__(OpenAICompatibleClient)
        requests: list[object] = []

        async def fake_request(messages: object, *, tool_schemas: object = ()) -> object:
            requests.append(messages)
            usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2)
            if len(requests) == 1:
                tool_call = SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(
                        name="read_file",
                        arguments=json.dumps(
                            {"path": "README.md", "start_line": 1, "max_lines": 1}
                        ),
                    ),
                )
                message = SimpleNamespace(content=None, tool_calls=[tool_call])
            else:
                message = SimpleNamespace(content="final answer", tool_calls=[])
            return SimpleNamespace(
                usage=usage,
                choices=[SimpleNamespace(message=message)],
            )

        client._request = fake_request  # type: ignore[method-assign]
        reply = await client.complete(
            [{"role": "user", "content": "read the file"}],
            tool_registry=self.registry,
        )
        self.assertEqual(reply.content, "final answer")
        self.assertEqual(reply.model_requests, 2)
        self.assertEqual(reply.prompt_tokens, 20)
        self.assertEqual(len(reply.tool_calls), 1)

    async def test_malformed_long_write_switches_to_bounded_chunk_guidance(self) -> None:
        client = object.__new__(OpenAICompatibleClient)
        requests: list[object] = []

        async def fake_request(messages: object, *, tool_schemas: object = ()) -> object:
            requests.append(messages)
            usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2)
            if len(requests) <= 2:
                tool_call = SimpleNamespace(
                    id=f"call_{len(requests)}",
                    function=SimpleNamespace(
                        name="write_text_file",
                        arguments='{"path":"deliverables/app.py","content":"unterminated',
                    ),
                )
                message = SimpleNamespace(content=None, tool_calls=[tool_call])
            else:
                message = SimpleNamespace(content="stopped and reported", tool_calls=[])
            return SimpleNamespace(
                usage=usage,
                choices=[SimpleNamespace(message=message, finish_reason="stop")],
            )

        client._request = fake_request  # type: ignore[method-assign]
        reply = await client.complete(
            [{"role": "user", "content": "write a long formal file"}],
            tool_registry=self.registry,
        )

        self.assertEqual(reply.model_requests, 3)
        self.assertEqual(len(reply.tool_calls), 2)
        self.assertIn("每块不超过5000字符", reply.tool_calls[0]["output"])
        self.assertIn("相同path和logical_id", reply.tool_calls[0]["output"])
        self.assertIn("已连续两次", reply.tool_calls[1]["output"])

    async def test_tool_budget_forces_final_answer(self) -> None:
        registry = ToolRegistry(
            ToolConfig(
                enabled=True,
                workspace_root=Path(__file__).resolve().parent,
                asset_paths=("README.md",),
                max_tool_rounds=1,
            )
        )
        client = object.__new__(OpenAICompatibleClient)
        schemas_seen: list[object] = []

        async def fake_request(messages: object, *, tool_schemas: object = ()) -> object:
            schemas_seen.append(tool_schemas)
            usage = SimpleNamespace(prompt_tokens=5, completion_tokens=1)
            if len(schemas_seen) <= 2:
                tool_call = SimpleNamespace(
                    id=f"call_{len(schemas_seen)}",
                    function=SimpleNamespace(
                        name="list_task_assets", arguments="{}"
                    ),
                )
                message = SimpleNamespace(content=None, tool_calls=[tool_call])
            else:
                message = SimpleNamespace(
                    content="answer from collected evidence", tool_calls=[]
                )
            return SimpleNamespace(
                usage=usage,
                choices=[SimpleNamespace(message=message)],
            )

        client._request = fake_request  # type: ignore[method-assign]
        reply = await client.complete(
            [{"role": "user", "content": "research"}],
            tool_registry=registry,
        )
        self.assertEqual(reply.content, "answer from collected evidence")
        self.assertEqual(reply.model_requests, 3)
        self.assertEqual(len(reply.tool_calls), 1)
        self.assertEqual(schemas_seen[-1], ())

    async def test_web_search_respects_domain_allowlist(self) -> None:
        with patch.dict(
            os.environ,
            {"TAVILY_API_KEY": "test-key", "TAVILY_API_KEY_BACKUP": ""},
        ):
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=Path(__file__).resolve().parent,
                    enable_web_search=True,
                    allowed_domains=("nsnam.org", "gitlab.com"),
                )
            )

        captured: dict[str, object] = {}

        class FakeResponse:
            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self, size: int = -1) -> bytes:
                return b'{"results": []}'

        def fake_urlopen(request: object, timeout: float) -> FakeResponse:
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return FakeResponse()

        with patch("urllib.request.urlopen", fake_urlopen):
            result = await registry.execute(
                "web_search", {"query": "ns-3 Wi-Fi 8", "max_results": 3}
            )
        self.assertTrue(result.ok)
        self.assertEqual(
            captured["payload"]["include_domains"], ["nsnam.org", "gitlab.com"]
        )

    async def test_web_search_switches_to_backup_after_plan_exhaustion(self) -> None:
        with patch.dict(
            os.environ,
            {
                "TAVILY_API_KEY": "primary-plan-exhausted-test-key",
                "TAVILY_API_KEY_BACKUP": "backup-plan-exhausted-test-key",
            },
        ):
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=Path(__file__).resolve().parent,
                    enable_web_search=True,
                    web_max_retries=2,
                    web_retry_base_delay=0,
                )
            )

        seen_keys: list[str] = []

        class FakeResponse:
            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self, size: int = -1) -> bytes:
                return b'{"results": []}'

        def fake_urlopen(request: object, timeout: float) -> FakeResponse:
            api_key = json.loads(request.data.decode("utf-8"))["api_key"]
            seen_keys.append(api_key)
            if api_key == "primary-plan-exhausted-test-key":
                raise urllib.error.HTTPError(
                    request.full_url,
                    432,
                    "plan usage limit exceeded",
                    None,
                    io.BytesIO(b"{}"),
                )
            return FakeResponse()

        with patch("urllib.request.urlopen", fake_urlopen):
            first = await registry.execute(
                "web_search", {"query": "backup failover first query"}
            )
            second = await registry.execute(
                "web_search", {"query": "backup failover second query"}
            )

        self.assertTrue(first.ok)
        self.assertTrue(second.ok)
        self.assertEqual(
            seen_keys,
            [
                "primary-plan-exhausted-test-key",
                "backup-plan-exhausted-test-key",
                "backup-plan-exhausted-test-key",
            ],
        )

    async def test_web_search_does_not_switch_key_for_rate_limit(self) -> None:
        with patch.dict(
            os.environ,
            {
                "TAVILY_API_KEY": "primary-rate-limit-test-key",
                "TAVILY_API_KEY_BACKUP": "backup-rate-limit-test-key",
            },
        ):
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=Path(__file__).resolve().parent,
                    enable_web_search=True,
                    web_max_retries=2,
                    web_retry_base_delay=0,
                )
            )

        seen_keys: list[str] = []

        class FakeResponse:
            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self, size: int = -1) -> bytes:
                return b'{"results": []}'

        def fake_urlopen(request: object, timeout: float) -> FakeResponse:
            api_key = json.loads(request.data.decode("utf-8"))["api_key"]
            seen_keys.append(api_key)
            if len(seen_keys) == 1:
                raise urllib.error.HTTPError(
                    request.full_url,
                    429,
                    "rate limited",
                    None,
                    io.BytesIO(b"{}"),
                )
            return FakeResponse()

        with patch("urllib.request.urlopen", fake_urlopen):
            result = await registry.execute(
                "web_search", {"query": "rate limit retry query"}
            )

        self.assertTrue(result.ok)
        self.assertEqual(result.attempt_count, 2)
        self.assertEqual(
            seen_keys,
            ["primary-rate-limit-test-key", "primary-rate-limit-test-key"],
        )

    async def test_transient_web_failure_retries(self) -> None:
        with patch.dict(
            os.environ,
            {"TAVILY_API_KEY": "test-key", "TAVILY_API_KEY_BACKUP": ""},
        ):
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=Path(__file__).resolve().parent,
                    enable_web_search=True,
                    web_max_retries=3,
                    web_retry_base_delay=0,
                )
            )
        attempts = 0

        def flaky_search(query: str, count: int) -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise TransientNetworkError("temporary timeout")
            return "[]"

        registry._web_search = flaky_search  # type: ignore[method-assign]
        result = await registry.execute("web_search", {"query": "wifi"})
        self.assertTrue(result.ok)
        self.assertEqual(attempts, 3)
        self.assertEqual(result.attempt_count, 3)
        self.assertEqual(result.retry_count, 2)
        self.assertFalse(result.cache_hit)

        cached = await registry.execute("web_search", {"query": "wifi"})
        self.assertTrue(cached.ok)
        self.assertEqual(cached.attempt_count, 0)
        self.assertEqual(cached.retry_count, 0)
        self.assertTrue(cached.cache_hit)

        def failed_search(query: str, count: int) -> str:
            raise TransientNetworkError("temporary timeout")

        registry._web_search = failed_search  # type: ignore[method-assign]
        failed = await registry.execute("web_search", {"query": "wifi-2"})
        self.assertFalse(failed.ok)
        self.assertEqual(failed.failure_kind, "transient_network")
        self.assertEqual(failed.attempt_count, 3)
        self.assertEqual(failed.retry_count, 2)
        self.assertFalse(failed.cache_hit)

    async def test_report_detects_all_transient_web_failures(self) -> None:
        failed = {
            "trace": [
                {
                    "tool_calls": [
                        {
                            "name": "web_search",
                            "ok": False,
                            "failure_kind": "transient_network",
                        },
                        {
                            "name": "fetch_url",
                            "ok": False,
                            "failure_kind": "transient_network",
                        },
                    ]
                }
            ]
        }
        self.assertTrue(report_all_web_evidence_failed_transiently(failed))
        failed["trace"][0]["tool_calls"][1]["ok"] = True
        self.assertFalse(report_all_web_evidence_failed_transiently(failed))

    async def test_run_one_retries_failed_infrastructure_and_counts_cost(self) -> None:
        registry = ToolRegistry(
            ToolConfig(
                enabled=True,
                workspace_root=Path(__file__).resolve().parent,
                enable_web_fetch=True,
                infrastructure_run_retries=2,
            )
        )
        reports = [
            {
                "topology_id": "T0",
                "run_id": "failed",
                "total_tokens": 100,
                "tool_call_count": 1,
                "model_request_count": 2,
                "trace": [
                    {
                        "role": "generalist",
                        "model_requests": 2,
                        "tool_calls": [
                            {
                                "name": "fetch_url",
                                "ok": False,
                                "failure_kind": "transient_network",
                            }
                        ],
                    }
                ],
                "final_outputs": [{"role": "generalist", "content": "failed"}],
            },
            {
                "topology_id": "T0",
                "run_id": "success",
                "total_tokens": 200,
                "tool_call_count": 1,
                "model_request_count": 3,
                "trace": [
                    {
                        "role": "generalist",
                        "model_requests": 3,
                        "tool_calls": [
                            {"name": "fetch_url", "ok": True, "failure_kind": None}
                        ],
                    }
                ],
                "final_outputs": [{"role": "generalist", "content": "success"}],
            },
        ]

        class FakeReport:
            def __init__(self, value: dict[str, object]) -> None:
                self.value = value

            def to_dict(self) -> dict[str, object]:
                return json.loads(json.dumps(self.value))

        class FakeRunner:
            def __init__(self, *args: object, **kwargs: object) -> None:
                pass

            async def run(self, *args: object, **kwargs: object) -> FakeReport:
                return FakeReport(reports.pop(0))

        class FakeClient:
            model = "fake"
            thinking_mode = "disabled"

            async def complete(self, messages: object) -> ModelReply:
                return ModelReply(
                    content="final answer",
                    prompt_tokens=1,
                    completion_tokens=1,
                )

        with patch("run_experiment.AgentNetworkRunner", FakeRunner):
            report = await run_one(
                task={"task_id": "QX", "prompt": "test", "title": ""},
                topology_id="T0",
                repeat_index=0,
                rounds=1,
                max_concurrency=1,
                model_client=FakeClient(),
                tool_registry=registry,
            )
        self.assertEqual(report["infrastructure_retry_count"], 1)
        self.assertEqual(report["discarded_attempt_tokens"], 100)
        self.assertEqual(report["topology_tokens"], 300)
        self.assertEqual(report["total_tokens"], 302)
        self.assertEqual(report["tool_call_count"], 2)
        self.assertEqual(report["model_request_count"], 6)
        self.assertEqual(report["tool_attempt_count"], 2)
        self.assertEqual(report["tool_retry_count"], 0)
        self.assertEqual(report["tool_cache_hit_count"], 0)
        self.assertEqual(report["discarded_tool_attempt_count"], 1)

    async def test_finalizer_repairs_length_truncation_and_missing_alias(self) -> None:
        task = {
            "task_id": "QTEST",
            "prompt": (
                "请让知识分析Agent分析知识，让资料查找Agent查找资料，"
                "并让学习规划Agent制定四周学习计划。"
            ),
            "required_answer_elements": [
                "呈现知识分析Agent的结果",
                "呈现资料查找Agent的结果",
                "呈现四周学习计划Agent的结果",
            ],
            "requires_multi_agent": True,
        }
        assignments = [
            {
                "agent_id": "reviewer:1",
                "functional_alias": "知识分析Agent",
                "alias_key": "knowledge_analysis",
                "requirement_id": "knowledge_analysis",
            },
            {
                "agent_id": "researcher:1",
                "functional_alias": "资料查找Agent",
                "alias_key": "resource_search",
                "requirement_id": "resource_search",
            },
            {
                "agent_id": "planner:1",
                "functional_alias": "学习规划Agent",
                "alias_key": "learning_plan",
                "requirement_id": "learning_plan",
            },
        ]
        report = {
            "topology_id": "T4",
            "total_tokens": 100,
            "topology_tokens": 100,
            "trace": [],
            "functional_alias_assignments": assignments,
            "final_outputs": [
                {
                    "agent_id": item["agent_id"],
                    "role": item["agent_id"].split(":")[0],
                    "functional_alias": item["functional_alias"],
                    "functional_requirement_id": item["requirement_id"],
                    "round_index": 1,
                    "content": item["functional_alias"] + "的完整具体产物。" * 80,
                }
                for item in assignments
            ],
        }

        class FakeClient:
            model = "fake"
            thinking_mode = "disabled"

            def __init__(self) -> None:
                self.calls = 0

            async def complete(self, messages: object) -> ModelReply:
                self.calls += 1
                if self.calls == 1:
                    return ModelReply(
                        content="知识分析Agent：知识模块。资料查找Agent：资源清单。",
                        completion_tokens=8192,
                        finish_reason="length",
                    )
                return ModelReply(
                    content=(
                        "知识分析Agent：知识模块。\n"
                        "资料查找Agent：资源清单与链接。\n"
                        "学习规划Agent：第一周基础；第二周练习；"
                        "第三周项目；第四周复盘。"
                    ),
                    completion_tokens=100,
                    finish_reason="stop",
                )

        client = FakeClient()
        updated = await finalize_report(
            task=task,
            report=report,
            model_client=client,
        )
        self.assertEqual(client.calls, 2)
        self.assertTrue(updated["delivery_validation"]["passed"])
        self.assertEqual(updated["finalizer"]["finish_reasons"], ["length", "stop"])
        self.assertIn("第四周", updated["unified_final_answer"])

    async def test_finalizer_uses_staged_alias_synthesis_after_two_truncations(self) -> None:
        task = {
            "task_id": "QTEST",
            "title": "四周学习安排",
            "prompt": (
                "请让知识分析Agent分析知识，让资料查找Agent查找资料，"
                "并让学习规划Agent制定四周学习计划。"
            ),
            "required_answer_elements": [
                "呈现知识分析Agent的结果",
                "呈现资料查找Agent的结果",
                "呈现四周学习计划Agent的结果",
            ],
            "requires_multi_agent": True,
        }
        assignments = [
            {
                "agent_id": "reviewer:1",
                "fixed_role": "reviewer",
                "functional_alias": "知识分析Agent",
                "alias_key": "knowledge_analysis",
                "requirement_id": "knowledge_analysis",
            },
            {
                "agent_id": "researcher:1",
                "fixed_role": "researcher",
                "functional_alias": "资料查找Agent",
                "alias_key": "resource_search",
                "requirement_id": "resource_search",
            },
            {
                "agent_id": "planner:1",
                "fixed_role": "planner",
                "functional_alias": "学习规划Agent",
                "alias_key": "learning_plan",
                "requirement_id": "learning_plan",
            },
        ]
        report = {
            "topology_id": "T4",
            "total_tokens": 100,
            "topology_tokens": 100,
            "trace": [],
            "functional_alias_assignments": assignments,
            "final_outputs": [
                {
                    "agent_id": item["agent_id"],
                    "role": item["fixed_role"],
                    "functional_alias": item["functional_alias"],
                    "functional_requirement_id": item["requirement_id"],
                    "round_index": 1,
                    "content": item["functional_alias"] + "的具体产物。" * 100,
                }
                for item in assignments
            ],
        }

        class FakeClient:
            model = "fake"
            thinking_mode = "disabled"

            def __init__(self) -> None:
                self.calls = 0

            async def complete(self, messages: object) -> ModelReply:
                self.calls += 1
                if self.calls <= 2:
                    return ModelReply(
                        content="知识分析Agent：只有前半部分。",
                        completion_tokens=8192,
                        finish_reason="length",
                    )
                sections = {
                    3: "知识模块与优先级分析。",
                    4: "资料清单、教程链接和适用阶段。",
                    5: "第一周基础；第二周练习；第三周项目；第四周复盘。",
                }
                return ModelReply(
                    content=sections[self.calls],
                    completion_tokens=100,
                    finish_reason="stop",
                )

        client = FakeClient()
        updated = await finalize_report(
            task=task,
            report=report,
            model_client=client,
        )
        self.assertEqual(client.calls, 5)
        self.assertTrue(updated["finalizer"]["staged_synthesis_attempted"])
        self.assertTrue(updated["delivery_validation"]["passed"])
        self.assertIn("第一周", updated["unified_final_answer"])
        self.assertIn("第四周", updated["unified_final_answer"])

    async def test_finalizer_repairs_truncation_even_when_execution_gate_failed(self) -> None:
        task = {
            "task_id": "QIMMUTABLE",
            "title": "软件交付",
            "prompt": "请设计并实现一个可独立运行的软件项目，提供Python代码、运行命令和实际测试结果。",
            "required_answer_elements": ["生成真实源码文件"],
        }
        source = "def main(argv=None):\n    return 0\n"
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        report = {
            "topology_id": "T4",
            "total_tokens": 100,
            "topology_tokens": 100,
            "trace": [],
            "final_outputs": [
                {
                    "agent_id": "developer:1",
                    "role": "developer",
                    "round_index": 1,
                    "content": "源码已登记，但行为执行证据未通过。",
                }
            ],
            "functional_alias_assignments": [],
            "functional_alias_evidence_passed": True,
            "logical_artifact_registration_passed": True,
            "artifact_execution_evidence_passed": False,
            "artifact_execution_evidence_missing_agent_ids": ["developer:1"],
            "logical_artifact_bindings": [
                {
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "path": "deliverables/app.py",
                    "size": len(source.encode("utf-8")),
                    "sha256": digest,
                    "valid": True,
                }
            ],
            "trajectory_artifacts": [
                {
                    "path": "deliverables/app.py",
                    "suffix": ".py",
                    "size": len(source.encode("utf-8")),
                    "sha256": digest,
                    "content": source,
                }
            ],
        }

        class FakeClient:
            model = "fake"
            thinking_mode = "disabled"

            def __init__(self) -> None:
                self.calls = 0

            async def complete(self, messages: object) -> ModelReply:
                self.calls += 1
                if self.calls == 1:
                    return ModelReply(
                        content="项目说明被截断。",
                        completion_tokens=8192,
                        finish_reason="length",
                    )
                return ModelReply(
                    content=(
                        "项目根目录为 deliverables。\n"
                        "运行命令：python deliverables/app.py\n"
                        "实际测试结果：当前执行证据门禁失败，不能声明通过。"
                    ),
                    completion_tokens=100,
                    finish_reason="stop",
                )

        client = FakeClient()
        updated = await finalize_report(task=task, report=report, model_client=client)

        self.assertEqual(client.calls, 2)
        self.assertTrue(updated["finalizer"]["deterministic_repair_attempted"])
        self.assertFalse(updated["delivery_validation"]["passed"])
        self.assertTrue(
            any("执行证据" in issue for issue in updated["delivery_validation"]["issues"])
        )
        self.assertIn("不能声明通过", updated["unified_final_answer"])

    async def test_software_finalizer_stages_aliases_and_integration(self) -> None:
        task = {
            "task_id": "QSOFT",
            "title": "诊断系统",
            "prompt": (
                "请设计并实现Python多Agent诊断系统，由环境诊断Agent、依赖诊断Agent、"
                "代码诊断Agent和总结Agent协作，生成JSON报告。"
            ),
            "required_answer_elements": [
                "实现可独立运行的Python多Agent诊断系统",
                "提供清晰模块划分和异常处理",
                "生成完整JSON诊断报告",
            ],
            "requires_multi_agent": True,
        }
        assignments = [
            ("tester:1", "tester", "环境诊断Agent", "environment_diagnosis"),
            ("manager:1", "manager", "总结Agent", "summary"),
            ("reviewer:1", "reviewer", "代码诊断Agent", "code_diagnosis"),
            ("researcher:1", "researcher", "依赖诊断Agent", "dependency_diagnosis"),
        ]
        report = {
            "topology_id": "T4",
            "total_tokens": 100,
            "topology_tokens": 100,
            "trace": [],
            "functional_alias_assignments": [
                {
                    "agent_id": agent_id,
                    "fixed_role": role,
                    "functional_alias": alias,
                    "alias_key": key,
                    "requirement_id": key,
                }
                for agent_id, role, alias, key in assignments
            ],
            "final_outputs": [
                {
                    "agent_id": agent_id,
                    "role": role,
                    "functional_alias": alias,
                    "functional_requirement_id": key,
                    "round_index": 4,
                    "content": alias + "真实文件、命令和结果。" * 80,
                }
                for agent_id, role, alias, key in assignments
            ]
            + [
                {
                    "agent_id": "developer:1",
                    "role": "developer",
                    "round_index": 4,
                    "content": "唯一入口、公共契约、编译和端到端实测。" * 80,
                }
            ],
            "trajectory_artifacts": [
                {"path": "shared_project/main.py", "suffix": ".py", "size": 128},
                {
                    "path": "shared_project/report.json",
                    "suffix": ".json",
                    "size": 128,
                },
            ],
        }

        class FakeClient:
            model = "fake"
            thinking_mode = "disabled"

            def __init__(self) -> None:
                self.calls = 0

            async def complete(self, messages: object) -> ModelReply:
                self.calls += 1
                if self.calls <= 2:
                    return ModelReply(
                        content="前半部分",
                        completion_tokens=8192,
                        finish_reason="length",
                    )
                sections = {
                    3: "环境诊断结果：版本、虚拟环境、路径和权限均已检查。",
                    4: (
                        "汇总结论：实际运行结果为退出码0，报告已解析。\n"
                        "```json\n{\"status\":\"ok\",\"issues\":[]}\n```"
                    ),
                    5: "代码诊断结果：语法、变量、类型和逻辑已检查。\n```python\nprint('ok')\n```",
                    6: "依赖诊断结果：缺库、版本冲突和导入异常已检查。",
                    7: (
                        "运行命令：python shared_project/main.py；"
                        "实际测试结果：退出码0，测试通过。"
                    ),
                }
                return ModelReply(
                    content=sections[self.calls],
                    completion_tokens=100,
                    finish_reason="stop",
                )

        client = FakeClient()
        updated = await finalize_report(
            task=task,
            report=report,
            model_client=client,
        )
        self.assertEqual(client.calls, 7)
        self.assertTrue(updated["finalizer"]["staged_synthesis_attempted"])
        self.assertTrue(updated["delivery_validation"]["passed"])
        self.assertIn("项目集成与入口验证", updated["unified_final_answer"])
        self.assertIn("```json", updated["unified_final_answer"])

    async def test_shared_code_finalizer_stages_after_repair_truncation(self) -> None:
        task = {
            "task_id": "QCODE",
            "title": "并行代码交付",
            "prompt": (
                "需求分析Agent、代码生成Agent和测试Agent分别产出，再由总结Agent整合，"
                "交付可运行Python代码。"
            ),
            "required_answer_elements": [
                "呈现需求分析Agent结果",
                "呈现代码生成Agent实现",
                "呈现测试Agent结果",
                "由总结Agent整合",
            ],
            "requires_multi_agent": True,
        }
        aliases = [
            ("planner:1", "planner", "需求分析Agent", "requirements_analysis"),
            ("developer:1", "developer", "代码生成Agent", "code_generation"),
            ("tester:1", "tester", "测试Agent", "testing"),
            ("integrator:1", "integrator", "总结Agent", "summary"),
        ]
        alias_outputs = [
            {
                "agent_id": agent_id,
                "role": role,
                "functional_alias": alias,
                "functional_requirement_id": key,
                "round_index": 1,
                "content": alias + "真实产物与证据。" * 50,
            }
            for agent_id, role, alias, key in aliases
        ]
        report = {
            "topology_id": "T1",
            "total_tokens": 100,
            "topology_tokens": 100,
            "trace": alias_outputs,
            "functional_alias_assignments": [
                {
                    "agent_id": agent_id,
                    "fixed_role": role,
                    "functional_alias": alias,
                    "alias_key": key,
                    "requirement_id": key,
                }
                for agent_id, role, alias, key in aliases
            ],
            "final_outputs": [alias_outputs[-1]],
            "trajectory_artifacts": [
                {
                    "path": "todo.py",
                    "suffix": ".py",
                    "size": 100,
                    "sha256": "a" * 64,
                }
            ],
        }

        class FakeClient:
            model = "fake"
            thinking_mode = "disabled"

            def __init__(self) -> None:
                self.calls = 0

            async def complete(self, messages: object) -> ModelReply:
                self.calls += 1
                if self.calls == 1:
                    return ModelReply(content="不完整答案", finish_reason="stop")
                if self.calls == 2:
                    return ModelReply(
                        content="修复答案仍然被截断",
                        completion_tokens=8192,
                        finish_reason="length",
                    )
                sections = {
                    3: "需求分析清单：新增、列出和异常输入边界。",
                    4: "代码实现位于 `todo.py`，artifact_id=artifact-1。\n```python\nprint('ok')\n```",
                    5: "测试结果：入口断言通过，退出码为0。",
                    6: "整合结论：需求、代码与测试三个产物均已保留。",
                }
                return ModelReply(content=sections[self.calls], finish_reason="stop")

        updated = await finalize_report(
            task=task,
            report=report,
            model_client=FakeClient(),
        )
        self.assertTrue(updated["finalizer"]["staged_synthesis_attempted"])
        self.assertTrue(updated["delivery_validation"]["passed"])
        self.assertIn("代码生成Agent", updated["unified_final_answer"])

    def test_trajectory_inherits_recorded_delivery_failure(self) -> None:
        task = {
            "task_id": "QTEST",
            "prompt": "普通任务",
            "required_answer_elements": ["给出结果"],
        }
        report = {
            "topology_id": "T0",
            "run_id": "run",
            "trace": [{"role": "generalist", "content": "完整结果"}],
            "final_outputs": [{"role": "generalist", "content": "完整结果"}],
            "unified_final_answer": "完整结果",
            "delivery_validation": {
                "passed": False,
                "issues": ["统一 finalizer 因输出长度上限而截断"],
            },
        }
        trajectory = report_to_trajectory(task, report, repeat_index=0)
        self.assertFalse(trajectory.metadata["delivery_validation_passed"])
        self.assertIn(
            "统一 finalizer 因输出长度上限而截断",
            trajectory.metadata["delivery_validation_issues"],
        )

    async def test_topology_role_tool_allocation(self) -> None:
        with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}):
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=Path(__file__).resolve().parent,
                    enable_python=True,
                    enable_web_fetch=True,
                    enable_web_search=True,
                    allowed_domains=("nsnam.org",),
                )
            )

        t1_planner = registry.scoped_for("T1", "planner")
        t1_developer = registry.scoped_for("T1", "developer")
        t1_integrator = registry.scoped_for("T1", "integrator")
        self.assertIsNotNone(t1_planner)
        self.assertIsNotNone(t1_developer)
        self.assertIsNotNone(t1_integrator)
        planner_names = {item["function"]["name"] for item in t1_planner.schemas}
        developer_names = {
            item["function"]["name"] for item in t1_developer.schemas
        }
        self.assertIn("web_search", planner_names)
        self.assertNotIn("run_python", planner_names)
        self.assertIn("run_python", developer_names)
        self.assertNotIn("web_search", developer_names)
        self.assertEqual(
            {item["function"]["name"] for item in t1_integrator.schemas},
            {
                "inspect_artifacts",
                "register_artifact",
                "write_text_file",
                "replace_artifact_text",
            },
        )

        t4_researcher = registry.scoped_for("T4", "researcher")
        t4_reviewer = registry.scoped_for("T4", "reviewer")
        t4_code_reviewer = registry.scoped_for(
            "T4",
            "reviewer",
            functional_alias_key="code_diagnosis",
        )
        t4_summary_manager = registry.scoped_for(
            "T4",
            "manager",
            functional_alias_key="summary",
        )
        t4_plain_manager = registry.scoped_for("T4", "manager")
        researcher_names = {
            item["function"]["name"] for item in t4_researcher.schemas
        }
        reviewer_names = {
            item["function"]["name"] for item in t4_reviewer.schemas
        }
        self.assertIn("web_search", researcher_names)
        self.assertNotIn("web_search", reviewer_names)
        self.assertIsNotNone(t4_plain_manager)
        self.assertEqual(
            {item["function"]["name"] for item in t4_plain_manager.schemas},
            {
                "inspect_artifacts",
                "register_artifact",
                "write_text_file",
                "replace_artifact_text",
            },
        )
        self.assertIn(
            "run_python",
            {item["function"]["name"] for item in t4_code_reviewer.schemas},
        )
        self.assertIn(
            "run_python",
            {item["function"]["name"] for item in t4_summary_manager.schemas},
        )
        self.assertIn(
            "verify_registered_entrypoint",
            {item["function"]["name"] for item in t4_summary_manager.schemas},
        )
        self.assertNotIn(
            "web_search",
            {item["function"]["name"] for item in t4_summary_manager.schemas},
        )

    async def test_runner_applies_scoped_tools_to_t1_roles(self) -> None:
        with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}):
            registry = ToolRegistry(
                ToolConfig(
                    enabled=True,
                    workspace_root=Path(__file__).resolve().parent,
                    enable_python=True,
                    enable_web_fetch=True,
                    enable_web_search=True,
                    allowed_domains=("nsnam.org",),
                )
            )

        class FakeClient:
            def __init__(self) -> None:
                self.tool_sets: list[set[str]] = []

            async def complete(self, messages: object, *, tool_registry: object = None) -> ModelReply:
                schemas = tool_registry.schemas if tool_registry is not None else []
                self.tool_sets.append(
                    {item["function"]["name"] for item in schemas}
                )
                return ModelReply(content="ok")

        client = FakeClient()
        runner = AgentNetworkRunner(
            create_agent_network("T1", run_id="role-tools-test"),
            client,
            tool_registry=registry,
        )
        await runner.run("A neutral task that does not require team information")
        self.assertEqual(len(client.tool_sets), 4)
        self.assertEqual(sum("web_search" in names for names in client.tool_sets), 1)
        self.assertEqual(sum("run_python" in names for names in client.tool_sets), 2)
        self.assertEqual(sum("inspect_artifacts" in names for names in client.tool_sets), 3)
        self.assertEqual(sum("register_artifact" in names for names in client.tool_sets), 3)
        self.assertEqual(sum("write_text_file" in names for names in client.tool_sets), 3)
        self.assertEqual(sum(not names for names in client.tool_sets), 0)

    async def test_runner_records_distinct_alias_evidence_without_subtask_injection(self) -> None:
        prompt = (
            "请让一个 Agent 分析需要掌握的知识，一个 Agent 查找免费学习资料，"
            "另一个 Agent 制定四周学习计划。"
        )
        network = create_agent_network("T2", run_id="alias-evidence")
        alias_plan = resolve_functional_aliases(
            prompt,
            network,
            required=True,
        ).to_dict()

        class FakeClient:
            def __init__(self) -> None:
                self.user_messages: list[str] = []

            async def complete(self, messages: object) -> ModelReply:
                self.user_messages.append(messages[-1]["content"])
                return ModelReply(
                    content=(
                        "完整交付正文：本角色根据完整原任务提供可直接整合的分析、"
                        "具体步骤、适用条件、检查方法与可验证产出。"
                        "内容明确区分事实、建议和需要用户确认的边界，并给出足够细节。"
                        "每个阶段都包含输入、执行动作、预期输出、失败处理和完成标准，"
                        "下游角色无需猜测或补写即可继续工作，最终用户也能直接核验。"
                    )
                )

        client = FakeClient()
        report = await AgentNetworkRunner(
            network,
            client,
            functional_alias_plan=alias_plan,
        ).run(prompt)
        self.assertTrue(report.functional_alias_resolution_passed)
        self.assertTrue(report.functional_alias_evidence_passed)
        self.assertEqual(
            len({item["agent_id"] for item in report.functional_alias_assignments}),
            len(report.functional_alias_requirements),
        )
        alias_messages = [
            message for message in client.user_messages if "本次功能别名" in message
        ]
        self.assertEqual(len(alias_messages), len(report.functional_alias_requirements))
        self.assertTrue(
            all("不构成独立子任务" in message for message in alias_messages)
        )

    async def test_recoverable_pdf_warnings_are_suppressed(self) -> None:
        seen: list[str] = []

        class Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                seen.append(record.getMessage())

        class FakePage:
            def extract_text(self) -> str:
                return "pdf text"

        class FakeReader:
            def __init__(self, source: object, strict: bool) -> None:
                logging.getLogger("pypdf").warning("recoverable repair warning")
                self.pages = [FakePage()]

        logger = logging.getLogger("pypdf")
        handler = Capture()
        logger.addHandler(handler)
        try:
            text = self.registry._extract_pdf_text(FakeReader, object())
        finally:
            logger.removeHandler(handler)
        self.assertEqual(text, "pdf text")
        self.assertEqual(seen, [])


if __name__ == "__main__":
    unittest.main()
