"""Boundary and regression checks that never call a model or run submitted code."""
import json
import unittest
import tempfile
from pathlib import Path
from copy import deepcopy

from contract_facts import (MISSING, matches, overlap, implies, lookup, evaluate, evaluate_case,
    conditions_possible, conditions_overlap, conditions_imply, operation_preconditions, validate_expression)
from implementation_contract import normalize_contract, diagnose_contract_candidate, contract_static_notes, ImplementationContractError
from offline_contract_audit import audit_report
from contract_repair import build_repair_groups, validate_group_invariants


def contract(rules, cases):
    return {"objective": "通用离线边界验证", "decisions": [{"id": "D1", "requirement": "行为见规则"}],
            "behavior_rules": rules, "acceptance_cases": cases, "invariants": ["输入只读"], "unresolved": []}


def rule(rid, when, then, overrides=None):
    return {"id": rid, "decision_ids": ["D1"], "when": when, "then": then, "overrides": overrides or []}


def case(cid, refs, fixture):
    return {"id": cid, "given": "完整夹具", "when": "执行", "rule_ids": refs, "fixture": fixture}


class StaticPreflightTests(unittest.TestCase):
    def test_missing_coverage_appears_alongside_other_errors_and_can_extend_protected_case(self):
        payload = contract([rule("R1", {"x": 1}, {"exit_code": 0}),
                            rule("R2", {"x": 1}, {"exit_code": 0}),
                            rule("R3", {"x": 2}, {})],
                           [case("AC1", ["R1"], {"x": 1}), case("AC2", ["R3"], {"x": 2})])
        issues = diagnose_contract_candidate(payload)
        self.assertTrue(any(i["kind"] == "invalid_expression" for i in issues))
        coverage = next(i for i in issues if i["kind"] == "uncovered_rule")
        self.assertEqual(coverage["paths"], ["/acceptance_cases/0/rule_ids"])
        group = next(g for g in build_repair_groups(payload, issues) if "R2" in g["resources"])
        self.assertIn(0, group["protected_case_indices"])
        fixed = deepcopy(payload)
        fixed["acceptance_cases"][0]["rule_ids"].append("R2")
        validate_group_invariants(payload, fixed, group)
        self.assertFalse(any(i["kind"] == "uncovered_rule" for i in diagnose_contract_candidate(fixed)))
        fixed["behavior_rules"][1]["then"]["new_result"] = 1
        with self.assertRaisesRegex(ImplementationContractError, "不得改变"):
            validate_group_invariants(payload, fixed, group)

    def test_offline_report_audit_never_changes_old_report_or_claims_review_approval(self):
        payload = contract([rule("R1", {"x": 1}, {"exit_code": 0})], [case("AC1", ["R1"], {"x": 1})])
        data = {"trace": [{"role": "planner", "content": json.dumps(payload)}]}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            source = Path(directory) / "stage_report.json"
            source.write_text(json.dumps(data), encoding="utf-8")
            before = source.read_bytes()
            rows = audit_report(source)
            self.assertEqual(before, source.read_bytes())
            self.assertTrue(rows[0]["deterministic_checks_passed"])
            self.assertFalse(rows[0]["reviewer_approved"])
            self.assertFalse(rows[0]["delivery_passed"])
    def test_integer_guard_and_execution_share_explicit_boundary_semantics(self):
        valid = [(0, 0), (-8, -8), (" +008 ", 8), ("-0", 0), ("\t12\n", 12)]
        invalid = [True, False, None, MISSING, 1.0, 1.5, "1.0", "1e2", "0x10", "", " ", "١٢", [], {}]
        expr = {"$op": "int", "path": "input.value"}
        for value, expected in valid:
            self.assertTrue(matches(value, {"$convertible": "integer"}))
            self.assertEqual(evaluate(expr, {"input": {"value": value}}), expected)
        for value in invalid:
            self.assertFalse(matches(value, {"$convertible": "integer"}))
            with self.assertRaises(ValueError):
                evaluate(expr, {"input": {"value": value}} if value is not MISSING else {})
        self.assertTrue(matches(" 0 ", {"$int_range": {"min": 0, "max": 10}}))
        self.assertFalse(matches(-1, {"$int_range": {"min": 0}}))
        self.assertFalse(matches(True, {"$int_range": {"min": 0}}))

    def test_conversion_range_boolean_algebra_matches_exhaustive_boundaries(self):
        predicates = [{"$convertible": "integer"}, {"$not": {"$convertible": "integer"}},
            {"$int_range": {"min": -2, "max": 3}}, {"$int_range": {"min": 0}}, {"$int_range": {"max": 2}},
            {"$type": "integer"}, {"$type": "string"}, {"$type": "number"}, {"const": "02"},
            {"$and": [{"$convertible": "integer"}, {"$ne": 2}, {"$ne": "2"}]}]
        values = [MISSING, None, True, False, [], {}, "bad", "02", "1.0", .5, 1.0]
        values += list(range(-10, 11)) + [str(n) for n in range(-10, 11)] + [f" +{n} " for n in range(11)]
        for left in predicates:
            for right in predicates:
                with self.subTest(left=left, right=right):
                    self.assertEqual(overlap(left, right), any(matches(v, left) and matches(v, right) for v in values))
                    self.assertEqual(implies(left, right), all(not matches(v, left) or matches(v, right) for v in values))

    def test_parent_child_facts_cannot_be_independent(self):
        self.assertFalse(conditions_overlap({"input.version": 1}, {"input": {"$type": "string"}}))
        self.assertFalse(conditions_overlap({"input.version": 1}, {"input": {"$type": "array"}}))
        self.assertTrue(conditions_imply({"input.version": 1}, {"input": {"$type": "object"}}))
        self.assertTrue(conditions_overlap({"input.version": {"$present": False}}, {"input": None}))
        self.assertFalse(conditions_possible({"input": {"version": 2}, "input.version": 1}))
        self.assertTrue(conditions_imply({"input": {"$in": [{"version": 1}, {"version": 2}]},
                                         "input.version": 1}, {"input": {"const": {"version": 1}}}))

    def test_flat_aliases_form_one_tree_and_conflicting_ancestors_are_rejected(self):
        facts = {"input.x": 1, "input.y": 2}
        self.assertEqual(lookup(facts, "input"), {"x": 1, "y": 2})
        self.assertEqual(lookup(facts, "input.x"), 1)
        for invalid in ({"input": 1, "input.x": 1}, {"input": {}, "input.x": 1},
                        {"input.x": {}, "input.x.y": 2}):
            with self.assertRaisesRegex(ValueError, "歧义"):
                lookup(invalid, "input.x")
        self.assertEqual(facts, {"input.x": 1, "input.y": 2})

    def test_type_mismatch_in_known_json_status_fields_is_static(self):
        payload = contract([rule("R1", {"x": 1}, {"exit_code": True})], [case("AC1", ["R1"], {"x": 1})])
        self.assertTrue(any(i["kind"] == "invalid_output_type" for i in diagnose_contract_candidate(payload)))
        with self.assertRaises(ImplementationContractError):
            normalize_contract(payload)

    def test_general_conversion_needs_a_general_precondition(self):
        r = rule("R1", {"input.value": {"$type": ["integer", "string"]}},
                 {"output": {"$op": "int", "path": "input.value"}})
        payload = contract([r], [case("AC1", ["R1"], {"input": {"value": "8"}})])
        self.assertTrue(any(i["kind"] == "unsafe_operation" for i in diagnose_contract_candidate(payload)))
        r["when"]["input.value"] = {"$convertible": "integer"}
        self.assertEqual(normalize_contract(payload)["acceptance_cases"][0]["expected_facts"]["output"], 8)

    def test_fake_validation_flag_does_not_prove_convertibility(self):
        r = rule("R1", {"input.value": {"$type": "string"}, "input.value_valid": True},
                 {"output": {"$op": "int", "path": "input.value"}})
        payload = contract([r], [case("AC1", ["R1"], {"input": {"value": "8"}})])
        kinds = {i["kind"] for i in diagnose_contract_candidate(payload)}
        self.assertIn("unsafe_operation", kinds)
        self.assertIn("fixture_rule_mismatch", kinds)

    def test_effective_error_branch_suppresses_parent_conversion(self):
        base = {"input.value": {"$type": ["integer", "string"]}}
        r1 = rule("R1", base, {"exit_code": 0, "output": {"$op": "int", "path": "input.value"}})
        r2 = rule("R2", {"input.value": {"$and": [base["input.value"], {"$not": {"$convertible": "integer"}}]}},
                  {"exit_code": 2, "output": None}, ["R1"])
        payload = contract([r1, r2], [case("AC1", ["R1"], {"input": {"value": "8"}}),
                                     case("AC2", ["R1", "R2"], {"input": {"value": "abc"}})])
        parsed = normalize_contract(payload)
        self.assertEqual(parsed["acceptance_cases"][1]["expected_facts"], {"exit_code": 2, "output": None})
        self.assertEqual(diagnose_contract_candidate(payload), [])
        self.assertEqual(evaluate_case(list(reversed(parsed["behavior_rules"])), {"input": {"value": "abc"}}),
                         {"exit_code": 2, "output": None})
        # An error exit code alone cannot suppress an unhandled output conversion.
        del r2["then"]["output"]
        self.assertTrue(any(i["kind"] == "unsafe_operation" for i in diagnose_contract_candidate(payload)))

    def test_duplicate_and_disjoint_no_effect_overrides_are_canonicalized(self):
        r1 = rule("R1", {"x": 1}, {"output": 1})
        r2 = rule("R2", {"x": 1}, {"output": 1}, ["R1"])
        r3 = rule("R3", {"x": 2}, {"output": 2}, ["R1"])
        payload = contract([r1, r2, r3], [case("AC1", ["R1", "R2"], {"x": 1}), case("AC2", ["R3"], {"x": 2})])
        before = deepcopy(payload)
        parsed = normalize_contract(payload)
        self.assertEqual([r["overrides"] for r in parsed["behavior_rules"]], [[], [], []])
        self.assertEqual(len(contract_static_notes(payload)), 2)
        self.assertEqual(payload, before)

    def test_literal_math_errors_and_missing_dollar_prefix_are_early_errors(self):
        for expr in ({"$op": "divide", "value": True, "divisor": 2},
                     {"$op": "divide", "value": 1e308, "divisor": 1e-308},
                     {"literal": 0}):
            with self.assertRaises(ValueError):
                validate_expression(expr)
        with self.assertRaises(ValueError):
            matches(MISSING, {"present": False})
        self.assertTrue(matches({"present": False}, {"$eq": {"present": False}}))

    def test_scalar_input_and_object_child_rule_do_not_false_conflict(self):
        payload = contract([rule("R1", {"input.version": 1}, {"exit_code": 0}),
                            rule("R2", {"input": {"$type": "string"}}, {"exit_code": 2})],
                           [case("AC1", ["R1"], {"input": {"version": 1}}),
                            case("AC2", ["R2"], {"input": "bad"})])
        self.assertEqual(diagnose_contract_candidate(payload), [])
        normalize_contract(payload)


if __name__ == "__main__":
    unittest.main()
