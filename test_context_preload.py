from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from context_preload import preload_task_context, render_preloaded_context
from run_experiment import (
    ACTIVE_POLICY,
    DELIVERY_PROFILE_POLICY_VERSION,
    FUNCTIONAL_ALIAS_POLICY_VERSION,
    HANDOFF_POLICY_VERSION,
    cached_run_matches,
    report_context_files_read,
    task_execution_prompt,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def _tasks() -> list[dict]:
    return [
        json.loads(line)
        for line in (PROJECT_ROOT / "data" / "tasks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]


class ContextPreloadTests(unittest.TestCase):
    def test_every_declared_context_file_is_deterministically_preloadable(self) -> None:
        context_tasks = [task for task in _tasks() if task.get("required_context_files")]
        self.assertEqual(len(context_tasks), 18)
        for task in context_tasks:
            bundle = preload_task_context(task, project_root=PROJECT_ROOT)
            self.assertEqual(bundle.status, "passed")
            self.assertEqual(
                [item.path for item in bundle.files], task["required_context_files"]
            )
            self.assertTrue(
                all(item.content and len(item.sha256) == 64 for item in bundle.files)
            )
            self.assertEqual(
                bundle.total_bytes, sum(item.size_bytes for item in bundle.files)
            )

    def test_preloaded_context_is_injected_and_counts_as_read(self) -> None:
        task = next(task for task in _tasks() if task["task_id"] == "Q074")
        bundle = preload_task_context(task, project_root=PROJECT_ROOT)
        prompt = task_execution_prompt(task, bundle)
        self.assertIn(render_preloaded_context(bundle), prompt)
        for item in bundle.files:
            self.assertIn("context://" + item.path.removeprefix("data/"), prompt)
            self.assertIn(item.sha256, prompt)
            self.assertIn(item.content, prompt)
        self.assertIn("`deliverables/`", prompt)
        self.assertNotIn('<required_context path="data/', prompt)

        report = {"context_preload": bundle.evidence(), "trace": []}
        self.assertEqual(
            report_context_files_read(report, task["required_context_files"]),
            sorted(task["required_context_files"]),
        )

    def test_context_path_cannot_escape_data_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            (root / "outside.txt").write_text("secret", encoding="utf-8")
            task = {"task_id": "QX", "required_context_files": ["outside.txt"]}
            with self.assertRaisesRegex(ValueError, "inside data"):
                preload_task_context(task, project_root=root)

    def test_context_bundle_fingerprint_changes_with_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "data"
            data_dir.mkdir()
            context_path = data_dir / "context.txt"
            task = {"task_id": "QX", "required_context_files": ["data/context.txt"]}
            context_path.write_text("first", encoding="utf-8")
            first = preload_task_context(task, project_root=root)
            context_path.write_text("second", encoding="utf-8")
            second = preload_task_context(task, project_root=root)
            self.assertNotEqual(first.fingerprint, second.fingerprint)
            self.assertNotEqual(first.files[0].sha256, second.files[0].sha256)

    def test_raw_cache_requires_current_context_fingerprint(self) -> None:
        task = next(task for task in _tasks() if task["task_id"] == "Q074")
        bundle = preload_task_context(task, project_root=PROJECT_ROOT)
        envelope = {
            "schema_version": "1",
            "task": task,
            "model": "deepseek-flash",
            "rounds": 4,
            "thinking_mode": "disabled",
            "policy_fingerprint": ACTIVE_POLICY.fingerprint,
            "context_bundle_fingerprint": bundle.fingerprint,
            "tool_policy_fingerprint": None,
            "functional_alias_policy_version": FUNCTIONAL_ALIAS_POLICY_VERSION,
            "handoff_policy_version": HANDOFF_POLICY_VERSION,
            "delivery_profile_policy_version": DELIVERY_PROFILE_POLICY_VERSION,
            "report": {},
        }
        self.assertTrue(
            cached_run_matches(
                task,
                envelope,
                model="deepseek-flash",
                rounds=4,
                thinking_mode="disabled",
            )
        )
        envelope["context_bundle_fingerprint"] = "stale"
        self.assertFalse(
            cached_run_matches(
                task,
                envelope,
                model="deepseek-flash",
                rounds=4,
                thinking_mode="disabled",
            )
        )


if __name__ == "__main__":
    unittest.main()
