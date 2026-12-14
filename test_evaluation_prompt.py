from __future__ import annotations

import unittest

from adarubric.evaluator.prompts import EVALUATION_SYSTEM
from policy_registry import EVALUATION_POLICY_VERSION


class EvaluationPromptTests(unittest.TestCase):
    def test_conditional_first_pass_does_not_require_fabricated_revision(self) -> None:
        self.assertIn("first test fully passed", EVALUATION_SYSTEM)
        self.assertIn("Do not penalize", EVALUATION_SYSTEM)
        self.assertIn("fabricated failure", EVALUATION_SYSTEM)

    def test_registered_executed_source_counts_as_delivery(self) -> None:
        self.assertIn("real path and SHA-256", EVALUATION_SYSTEM)
        self.assertIn("successful execution", EVALUATION_SYSTEM)
        self.assertIn("requires inline source text", EVALUATION_SYSTEM)

    def test_policy_version_records_semantic_change(self) -> None:
        self.assertEqual(EVALUATION_POLICY_VERSION, "3.4")


if __name__ == "__main__":
    unittest.main()
