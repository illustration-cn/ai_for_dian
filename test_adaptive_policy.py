from __future__ import annotations

import unittest

from run_experiment import (
    adaptive_final_decision,
    choose_adaptive_stage_three,
    choose_adaptive_stage_two,
    smoke_delivery_error,
)


def observation(
    score: float,
    *,
    passed: bool = False,
    eligible: bool = True,
    tokens: float = 100.0,
    pre_policy_score: float | None = None,
    delivery_issues: int = 0,
    registration_missing: int = 0,
    execution_missing: int = 0,
) -> dict[str, object]:
    return {
        "repeat_index": 0,
        "score": score,
        "passed": passed,
        "total_tokens": tokens,
        "pre_policy_score": score if pre_policy_score is None else pre_policy_score,
        "delivery_issue_count": delivery_issues,
        "registration_missing_count": registration_missing,
        "execution_missing_count": execution_missing,
        "eligible_for_adaptive_retest": eligible,
    }


class AdaptivePolicyTests(unittest.TestCase):
    def test_smoke_delivery_failure_is_not_treated_as_successful_raw(self) -> None:
        self.assertIsNone(
            smoke_delivery_error({"delivery_validation": {"passed": True}})
        )
        message = smoke_delivery_error(
            {
                "delivery_validation": {
                    "passed": False,
                    "issues": ["AC4缺少执行证据"],
                }
            }
        )
        self.assertIsNotNone(message)
        self.assertIn("AC4缺少执行证据", str(message))

    def test_stage_two_zero_score_fallback_prefers_nearest_complete_delivery(self) -> None:
        selected = choose_adaptive_stage_two(
            {
                "T2": [
                    observation(
                        0.0,
                        pre_policy_score=1.56,
                        delivery_issues=4,
                        registration_missing=2,
                    )
                ],
                "T4": [
                    observation(
                        0.0,
                        pre_policy_score=3.88,
                        delivery_issues=1,
                    )
                ],
            },
            threshold=4.0,
            cost_tolerance=0.1,
            score_band=0.25,
            failure_margin=0.5,
        )
        self.assertEqual(selected, ["T4"])

    def test_stage_two_fallback_excludes_deterministic_hard_gate_failure(self) -> None:
        selected = choose_adaptive_stage_two(
            {
                "T0": [observation(0.0, eligible=False)],
                "T4": [observation(3.0)],
            },
            threshold=4.0,
            cost_tolerance=0.1,
            score_band=0.25,
            failure_margin=0.5,
        )
        self.assertEqual(selected, ["T4"])

    def test_stage_two_stops_when_every_topology_is_deterministically_ineligible(self) -> None:
        selected = choose_adaptive_stage_two(
            {
                "T0": [observation(0.0, eligible=False)],
                "T1": [observation(0.0, eligible=False)],
            },
            threshold=4.0,
            cost_tolerance=0.1,
            score_band=0.25,
            failure_margin=0.5,
        )
        self.assertEqual(selected, [])

    def test_stage_three_excludes_deterministic_hard_gate_failure(self) -> None:
        selected = choose_adaptive_stage_three(
            {
                "T0": [
                    observation(0.0, eligible=False),
                    observation(0.0, eligible=False),
                ],
                "T4": [observation(3.0), observation(3.1)],
            },
            threshold=4.0,
            cost_tolerance=0.1,
            score_band=0.25,
            score_gap=0.15,
            failure_margin=0.5,
        )
        self.assertEqual(selected, ["T4"])

    def test_final_decision_never_selects_ineligible_observations(self) -> None:
        decision = adaptive_final_decision(
            {
                "T0": [
                    observation(5.0, passed=True, eligible=False),
                    observation(5.0, passed=True, eligible=False),
                    observation(5.0, passed=True, eligible=False),
                ]
            },
            threshold=4.0,
            cost_tolerance=0.1,
            failure_margin=0.5,
        )
        self.assertEqual(decision["status"], "no_qualified_topology")


if __name__ == "__main__":
    unittest.main()
