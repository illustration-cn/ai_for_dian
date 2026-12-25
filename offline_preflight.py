"""Run local syntax and regression checks before a paid experiment."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import unittest


def main() -> int:
    root = Path(__file__).resolve().parent
    for name in (
        "run_experiment.py", "run_agent_network.py", "agent_tools.py",
        "implementation_contract.py", "policy_registry.py",
        "validate_contract_stage.py", "replay_contract_history.py",
        "contract_facts.py",
        "requirement_policy.py", "contract_repair.py",
        "offline_contract_audit.py",
    ):
        ast.parse((root / name).read_text(encoding="utf-8-sig"), filename=name)
    from policy_registry import load_current_policy

    policy = load_current_policy()
    print(
        f"Offline preflight: handoff={policy.handoff_policy_version}, "
        f"contract={policy.implementation_contract_policy_version}, "
        f"fingerprint={policy.fingerprint}", flush=True,
    )
    # These are local regression tests with mocked model requests, including
    # the real SDK payload shape and structured-phase prompt assembly.
    suite = unittest.defaultTestLoader.discover(str(root), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
