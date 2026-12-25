from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from delivery_profiles import (
    requires_inline_complete_source,
    resolve_delivery_profiles,
    validate_final_delivery,
)
from policy_registry import (
    FINAL_ANSWER_INLINE_SOURCE_MAX_CHARS,
    FINALIZER_PROSE_MAX_CHARS,
)
from run_experiment import (
    _append_compact_source_evidence,
    _append_required_source_code,
    _build_executed_json_evidence,
    _enforce_authoritative_executed_json,
    _executed_json_fenced_sections,
    _finalizer_prose_budget_exceeded,
    _hydrate_source_artifact_contents,
    _restore_executed_json_example,
    _valid_json_fenced_sections,
)


def source_report(content: str, *, sha256: str | None = None) -> dict[str, object]:
    digest = sha256 or hashlib.sha256(content.encode("utf-8")).hexdigest()
    return {
        "trajectory_artifacts": [
            {
                "path": "deliverables/todo_cli.py",
                "suffix": ".py",
                "size": len(content.encode("utf-8")),
                "sha256": digest,
                "content": content,
            }
        ]
    }


class FinalizerPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        path = Path(__file__).parent / "data" / "tasks_q141_q148_pending.json"
        tasks = json.loads(path.read_text(encoding="utf-8"))["tasks"]
        cls.q143 = next(task for task in tasks if task["task_id"] == "Q143")
        cls.q143_profiles = resolve_delivery_profiles(cls.q143)

    def test_q143_complete_implementation_requires_inline_source(self) -> None:
        self.assertTrue(
            requires_inline_complete_source(self.q143, self.q143_profiles)
        )

    def test_hash_verified_source_is_appended_once_with_language_fence(self) -> None:
        source = "def main():\n    return 0\n"
        report = source_report(source)
        answer = _append_required_source_code(
            self.q143,
            self.q143_profiles,
            "需求、测试和运行说明。",
            report,
        )
        self.assertIn(f"```python\n{source.rstrip()}\n```", answer)
        self.assertEqual(answer.count(source.rstrip()), 1)

        repeated = _append_required_source_code(
            self.q143,
            self.q143_profiles,
            answer,
            report,
        )
        self.assertEqual(repeated, answer)

    def test_valid_json_example_survives_staged_rewrite(self) -> None:
        original = '真实输出：\n```json\n{"status": "ok"}\n```\n'
        preserved = _valid_json_fenced_sections(original)

        restored = _restore_executed_json_example("分阶段整合正文。", preserved)

        self.assertEqual(len(preserved), 1)
        self.assertIn('```json\n{"status": "ok"}\n```', restored)

    def test_pseudo_json_fence_is_not_preserved(self) -> None:
        pseudo = '调用```json.loads("{\\"status\\": \\"ok\\"}")```'
        self.assertEqual(_valid_json_fenced_sections(pseudo), ())

    def test_successful_current_source_stdout_becomes_json_example(self) -> None:
        stdout = 'result: {"status":"ok","unknown":{"kept":true}}\n'
        report = {
            "functional_alias_assignments": [
                {"alias_key": "code_generation", "agent_id": "developer:1"}
            ],
            "logical_artifact_bindings": [
                {
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": "code_generation",
                    "path": "deliverables/migrate_config.py",
                    "sha256": "abc123",
                    "valid": True,
                }
            ],
            "trace": [
                {
                    "agent_id": "developer:1",
                    "tool_calls": [
                        {
                            "name": "run_python",
                            "ok": True,
                            "arguments": {
                                "code": (
                                    "load('deliverables/migrate_config.py')\n"
                                    "result = module.main(argv)\n"
                                    "if result not in (0, None):\n"
                                    "    raise RuntimeError(result)\n"
                                )
                            },
                            "output": json.dumps(
                                {"exit_code": 0, "stdout": stdout, "stderr": ""}
                            ),
                            "artifacts_after": [
                                {
                                    "path": "deliverables/migrate_config.py",
                                    "sha256": "abc123",
                                }
                            ],
                        }
                    ],
                }
            ],
        }

        sections = _executed_json_fenced_sections(report)

        self.assertEqual(len(sections), 1)
        self.assertIn('"status": "ok"', sections[0])
        self.assertIn('"kept": true', sections[0])

    def test_tester_json_is_authoritative_and_replaces_model_json(self) -> None:
        report = {
            "functional_alias_assignments": [
                {"alias_key": "code_generation", "agent_id": "developer:1"},
                {"alias_key": "testing", "agent_id": "tester:1"},
            ],
            "logical_artifact_bindings": [
                {
                    "logical_id": "primary_source",
                    "owner": "code_generation",
                    "path": "deliverables/app.py",
                    "sha256": "current-hash",
                    "valid": True,
                }
            ],
            "trace": [
                self._json_execution_trace(
                    "developer:1",
                    '{"origin":"developer","port":7000}',
                ),
                self._json_execution_trace(
                    "tester:1",
                    '{"origin":"tester","port":8080}',
                ),
            ],
        }

        evidence = _build_executed_json_evidence(report)
        self.assertIsNotNone(evidence)
        self.assertEqual(evidence["agent_id"], "tester:1")
        report["executed_json_evidence"] = evidence
        answer = _enforce_authoritative_executed_json(
            '说明。\n```json\n{"invented":true}\n```\n',
            report,
        )

        blocks = _valid_json_fenced_sections(answer)
        self.assertEqual(len(blocks), 1)
        self.assertNotIn('"invented"', answer)
        self.assertIn('"origin": "tester"', answer)
        self.assertIn('"port": 8080', answer)

        repeated = _enforce_authoritative_executed_json(answer, report)
        self.assertEqual(repeated.count("## 当前源码真实执行JSON"), 1)
        self.assertEqual(len(_valid_json_fenced_sections(repeated)), 1)

    @staticmethod
    def _json_execution_trace(agent_id: str, stdout: str) -> dict[str, object]:
        return {
            "agent_id": agent_id,
            "tool_calls": [
                {
                    "name": "run_python",
                    "ok": True,
                    "arguments": {
                        "code": (
                            "load('deliverables/app.py')\n"
                            "result = module.main(argv)\n"
                            "if result not in (0, None):\n"
                            "    raise RuntimeError(result)\n"
                        )
                    },
                    "output": json.dumps(
                        {"exit_code": 0, "stdout": stdout, "stderr": ""}
                    ),
                    "artifacts_after": [
                        {
                            "path": "deliverables/app.py",
                            "sha256": "current-hash",
                        }
                    ],
                }
            ],
        }

    def test_diagnostic_json_uses_complete_document_only_from_verified_current_call(self) -> None:
        trace = self._json_execution_trace("tester:1", "{}")
        call = trace["tool_calls"][0]
        call["runtime_entrypoint_calls"] = [{"path": "deliverables/app.py", "entrypoint": "main"}]
        call["artifacts_before"] = call["artifacts_after"]
        call["acceptance_observations"] = [{
            "path": "deliverables/app.py", "facts": {"exit_code": 0, "output": {"port": 8080}},
            "executed_json": {"port": 8080, "format": "json"},
        }]
        report = {
            "diagnostic_replay_enabled": True,
            "functional_alias_assignments": [{"alias_key": "testing", "agent_id": "tester:1"}],
            "logical_artifact_bindings": [{
                "logical_id": "primary_source", "path": "deliverables/app.py",
                "sha256": "current-hash", "valid": True,
            }],
            "implementation_contract_acceptance_evidence": [{
                "trace_index": 0, "tool_call_index": 0, "contract_observation_verified": True,
            }],
            "trace": [trace],
        }
        evidence = _build_executed_json_evidence(report)
        self.assertEqual(evidence["json_value"], {"port": 8080, "format": "json"})
        self.assertEqual(_build_executed_json_evidence({
            **report, "diagnostic_replay_enabled": False,
        })["json_value"], {"port": 8080})
        self.assertIsNone(_build_executed_json_evidence({
            **report, "implementation_contract_acceptance_evidence": [],
        }))
        call["artifacts_before"] = [{"path": "deliverables/app.py", "sha256": "stale-hash"}]
        self.assertIsNone(_build_executed_json_evidence(report))

    def test_json_stdout_from_stale_source_hash_is_not_preserved(self) -> None:
        report = {
            "functional_alias_assignments": [
                {"alias_key": "code_generation", "agent_id": "developer:1"}
            ],
            "logical_artifact_bindings": [
                {
                    "logical_id": "primary_source",
                    "owner": "code_generation",
                    "path": "deliverables/app.py",
                    "sha256": "new",
                    "valid": True,
                }
            ],
            "trace": [
                {
                    "agent_id": "developer:1",
                    "tool_calls": [
                        {
                            "name": "run_python",
                            "ok": True,
                            "arguments": {"code": "load('deliverables/app.py')"},
                            "output": json.dumps(
                                {"exit_code": 0, "stdout": '{"status":"old"}'}
                            ),
                            "artifacts_after": [
                                {"path": "deliverables/app.py", "sha256": "old"}
                            ],
                        }
                    ],
                }
            ],
        }

        self.assertEqual(_executed_json_fenced_sections(report), ())

    def test_mismatched_hash_snapshot_is_not_appended(self) -> None:
        source = "def main():\n    return 0\n"
        report = source_report(source, sha256="0" * 64)
        answer = _append_required_source_code(
            self.q143,
            self.q143_profiles,
            "说明正文。",
            report,
        )
        self.assertNotIn(source, answer)
        forged = f"```python\n{source}```"
        self.assertTrue(
            any(
                "完整源码" in item
                for item in validate_final_delivery(
                    self.q143,
                    forged,
                    report=report,
                )
            )
        )

    def test_hydration_accepts_only_matching_sha256(self) -> None:
        source = "def main():\n    return 0\n"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "deliverables" / "todo_cli.py"
            path.parent.mkdir(parents=True)
            path.write_text(source, encoding="utf-8")
            good = _hydrate_source_artifact_contents(
                source_report(source),
                root,
            )
            self.assertEqual(
                good["trajectory_artifacts"][0].get("content"),
                source,
            )
            bad_report = source_report(source, sha256="0" * 64)
            del bad_report["trajectory_artifacts"][0]["content"]
            bad = _hydrate_source_artifact_contents(bad_report, root)
            self.assertNotIn("content", bad["trajectory_artifacts"][0])

    def test_over_budget_source_is_rejected_without_truncation(self) -> None:
        source = "#" * (FINAL_ANSWER_INLINE_SOURCE_MAX_CHARS + 1)
        report = source_report(source)
        answer = _append_required_source_code(
            self.q143,
            self.q143_profiles,
            "说明正文。",
            report,
        )
        self.assertEqual(answer, "说明正文。")
        issues = validate_final_delivery(
            self.q143,
            answer,
            report=report,
        )
        self.assertTrue(any("超过最终答案内联安全预算" in item for item in issues))

    def test_non_full_source_task_gets_bounded_hash_bound_interface_excerpt(self) -> None:
        task = {
            "prompt": "请编写一个可运行的Python脚本并说明接口。",
            "required_answer_elements": ["提供代码实现和测试结果"],
        }
        profiles = resolve_delivery_profiles(task)
        source = "def main(argv=None):\n    return 0\n"
        report = source_report(source)
        report["logical_artifact_bindings"] = [
            {
                "logical_id": "primary_source",
                "kind": "source_code",
                "path": "deliverables/todo_cli.py",
                "size": len(source.encode("utf-8")),
                "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                "valid": True,
            }
        ]

        answer = _append_compact_source_evidence(
            task,
            profiles,
            "运行与测试说明。",
            report,
        )

        self.assertIn("已登记实现接口摘录", answer)
        self.assertIn("deliverables/todo_cli.py", answer)
        self.assertIn("```python\ndef main(argv=None):", answer)
        self.assertFalse(requires_inline_complete_source(task, profiles))
        self.assertFalse(any("代码块" in issue for issue in validate_final_delivery(task, answer, report=report)))

    def test_prose_budget_is_advisory_with_deterministic_boundary(self) -> None:
        self.assertFalse(
            _finalizer_prose_budget_exceeded("x" * FINALIZER_PROSE_MAX_CHARS)
        )
        self.assertTrue(
            _finalizer_prose_budget_exceeded(
                "x" * (FINALIZER_PROSE_MAX_CHARS + 1)
            )
        )


if __name__ == "__main__":
    unittest.main()
