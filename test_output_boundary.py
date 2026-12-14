from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_tools import ToolConfig, ToolRegistry
from run_experiment import create_execution_attempt_directory


class OutputBoundaryTests(unittest.IsolatedAsyncioTestCase):
    def _registry(self, root: Path) -> ToolRegistry:
        data = root / "data"
        data.mkdir()
        (data / "input.txt").write_text("immutable", encoding="utf-8")
        registry = ToolRegistry(
            ToolConfig(
                enabled=True,
                workspace_root=root,
                asset_paths=("data/input.txt",),
                enable_python=True,
                output_directory="deliverables",
            )
        ).for_trajectory(root / "attempt" / "workspace")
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
        return registry

    async def test_tool_writes_are_redirected_to_only_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = self._registry(root)
            call = await registry.execute(
                "write_text_file",
                {
                    "path": "data/generated.py",
                    "content": "print('ok')\n",
                    "logical_id": "primary_source",
                },
                caller_scope="T1/developer/program_phase",
            )
            self.assertTrue(call.ok, call.output)
            workspace = registry.config.python_workspace_root
            assert workspace is not None
            self.assertTrue((workspace / "deliverables/data/generated.py").is_file())
            self.assertFalse((workspace / "data/generated.py").exists())
            self.assertEqual((root / "data/input.txt").read_text(encoding="utf-8"), "immutable")
            binding = registry.logical_artifact_bindings()[0]
            self.assertEqual(binding["path"], "deliverables/data/generated.py")
            self.assertEqual(
                [item["path"] for item in registry.trajectory_artifacts()],
                ["deliverables/data/generated.py"],
            )

    async def test_python_can_read_context_but_cannot_write_outside_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = self._registry(root)
            denied = await registry.execute(
                "run_python",
                {"code": "open('data/input.txt', encoding='utf-8').read(); "
                "open('data/hack.txt', 'w', encoding='utf-8').write('bad')"},
                caller_scope="T1/developer/program_phase",
            )
            self.assertFalse(denied.ok)
            self.assertIn("deliverables", denied.output)
            workspace = registry.config.python_workspace_root
            assert workspace is not None
            self.assertFalse((workspace / "data/hack.txt").exists())

            allowed = await registry.execute(
                "run_python",
                {"code": "from pathlib import Path; p=Path('deliverables/runtime.txt'); "
                "p.write_text('ok', encoding='utf-8'); assert p.read_text() == 'ok'"},
                caller_scope="T1/developer/program_phase",
            )
            self.assertTrue(allowed.ok, allowed.output)
            self.assertTrue((workspace / "deliverables/runtime.txt").is_file())

    def test_attempt_retention_keeps_at_most_six_output_folders(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trajectory_root = Path(directory) / "QX" / "T4" / "r0"
            for index in range(7):
                attempt, _ = create_execution_attempt_directory(
                    trajectory_root,
                    model="deepseek-flash",
                    run_id=f"QX-T4-r0-{index}",
                )
                (attempt / "workspace" / "deliverables").mkdir(parents=True)
            attempts = [item for item in (trajectory_root / "attempts").iterdir() if item.is_dir()]
            self.assertEqual(len(attempts), 6)
            self.assertEqual(
                sum((item / "workspace" / "deliverables").is_dir() for item in attempts),
                6,
            )


if __name__ == "__main__":
    unittest.main()
