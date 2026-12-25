import json
import unittest

from contract_facts import MISSING, conditions_overlap, domain, matches, overlap, implies, lookup, evaluate, strict_json_loads, verify_checks, evaluate_case, expression_relation
from contract_facts import condition_witness
from implementation_contract import apply_contract_patch, contract_payload_hash, ImplementationContractError


class PredicateAlgebraTests(unittest.TestCase):
    def test_condition_witness_compares_nested_fields_and_distinguishes_missing_from_null(self):
        conditions = {
            "input": {"$keys_subset": ["name", "value", "optional"]},
            "input.name": {"$eq": "example"},
            "input.value": {"$type": "null"},
            "input.optional": {"$present": False},
        }
        self.assertEqual(condition_witness(conditions), {"input": {"name": "example", "value": None}})
        self.assertIsNone(condition_witness({**conditions, "input": {"$keys_subset": ["name"]}}))
        self.assertEqual(condition_witness({"input.value": {"$eq": False}}), {"input": {"value": False}})

    def test_object_key_subset_uses_real_keys_and_distinguishes_overlap(self):
        only_port = {"$keys_subset": ["port"]}
        only_host = {"$keys_subset": ["host"]}
        self.assertTrue(matches({"port": 80}, only_port))
        self.assertFalse(matches({"port": 80, "arbitrary": True}, only_port))
        self.assertFalse(matches([], only_port))
        self.assertFalse(overlap(only_port, {"$not": only_port}))
        self.assertTrue(overlap(only_port, {"$not": {"$eq": {}}}))
        self.assertTrue(overlap({"$not": only_port}, {"$not": only_host}))
        self.assertTrue(implies(only_port, {"$keys_subset": ["host", "port"]}))
        self.assertFalse(conditions_overlap({"input": only_port}, {"input.host": {"$present": True}}))
        self.assertFalse(conditions_overlap(
            {"input": only_port}, {"input": {"$not": {"$eq": {}}}, "input.port": {"$present": False}},
        ))
        self.assertTrue(conditions_overlap(
            {"input": only_port}, {"input.port": {"$present": True}},
        ))
    def test_object_construction_and_nested_operation_rejection(self):
        nested = {"port": {"$op": "int", "path": "input.port"}}
        with self.assertRaises(ValueError):
            evaluate(nested, {"input": {"port": "8080"}})
        with self.assertRaises(ValueError):
            evaluate([nested], {"input": {"port": "8080"}})
        self.assertEqual(evaluate({"$op": "object", "fields": nested}, {"input": {"port": "8080"}}), {"port": 8080})
        self.assertEqual(evaluate({"$op": "literal", "value": nested}, {}), nested)

    def test_prefix_assignments_rejected_only_for_coapplicable_rules(self):
        rules = [{"id": "R1", "when": {"x": 1}, "then": {"output": {"port": 80}}, "overrides": []},
                 {"id": "R2", "when": {"x": 1}, "then": {"output.port": 90}, "overrides": []}]
        with self.assertRaisesRegex(ValueError, "父子输出路径"):
            evaluate_case(rules, {"x": 1})
        rules[1]["when"] = {"x": 2}
        self.assertEqual(evaluate_case(rules, {"x": 1}), {"output": {"port": 80}})

    def test_expression_comparison_is_proof_based_not_fixture_sampling(self):
        copy = {"$op": "copy", "path": "input.host"}
        self.assertEqual(expression_relation(copy, "db.local", {"input.host": "db.local"}), "equal")
        self.assertEqual(expression_relation(copy, "other", {"input.host": "db.local"}), "different")
        self.assertEqual(expression_relation(copy, "db.local", {"input.host": {"$type": "string"}}), "unknown")
        self.assertEqual(expression_relation(True, 1, {}), "different")
        self.assertEqual(expression_relation({"$op": "default", "path": "x", "value": 5}, 5,
                                             {"x": {"$present": False}}), "equal")
    def test_integer_excluding_version_one_and_missing_null_bool(self):
        predicate = {"$type": "integer", "$not": {"const": 1}}
        self.assertTrue(matches(2, predicate))
        for value in (1, True, False, 1.0, "2", None, MISSING):
            self.assertFalse(matches(value, predicate))
        self.assertFalse(overlap(1, predicate))
        self.assertTrue(overlap(2, predicate))
        self.assertTrue(implies(predicate, {"$type": "integer"}))
        self.assertFalse(implies({"$type": "integer"}, predicate))
        self.assertTrue(matches(MISSING, {"$not": {"const": 1}}))
        self.assertFalse(matches(MISSING, {"$present": True, "$ne": 1}))
        self.assertTrue(matches(None, {"$present": True, "$ne": 1}))

    def test_algebra_agrees_with_exhaustive_truth_table_for_represented_types(self):
        predicates = [1, True, None, {"$present": False}, {"$type": "integer"},
            {"$type": "integer", "$not": {"const": 1}},
            {"$not": {"$type": "number"}}, {"$in": [1, "x", None]},
            {"$or": [{"const": 2}, {"$type": "boolean"}]},
            {"$and": [{"$present": True}, {"$ne": "x"}]}]
        universe = [MISSING, None, True, False, -1, 0, 1, 2, 3, 1.0, .5, "x", "other", {}, {"a": 1}, [], [1]]
        for a in predicates:
            for b in predicates:
                with self.subTest(a=a, b=b):
                    self.assertEqual(overlap(a, b), any(matches(v, a) and matches(v, b) for v in universe))
                    self.assertEqual(implies(a, b), all(not matches(v, a) or matches(v, b) for v in universe))

    def test_unknown_unsatisfiable_and_literal_reserved_keys(self):
        for invalid in ({"$wat": 1}, {"$or": []}, {"$type": "int"}, {"$present": 1},
                        {"$type": "integer", "$not": {"$type": "integer"}}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                domain(invalid)
        self.assertTrue(matches({"$not": 1}, {"$eq": {"$not": 1}}))
        with self.assertRaisesRegex(ValueError, "歧义"):
            lookup({"input.host": "a", "input": {"host": "b"}}, "input.host")

    def test_strict_json_and_expression_boundaries(self):
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}'):
            with self.assertRaises(ValueError):
                strict_json_loads(text)
        with self.assertRaises(ValueError):
            evaluate({"$unknown": "input.host"}, {})
        with self.assertRaises(ValueError):
            evaluate({"$op": "divide", "value": 10, "divisor": 0}, {})
        with self.assertRaises(ValueError):
            verify_checks([{"op": "json_equal", "before": "a", "after": "b"}],
                          {"a": b'{"x":true}', "b": b'{"x":1}'})

    def test_unchanged_patch_is_rejected(self):
        payload = {"behavior_rules": [{"id": "R1", "overrides": []}]}
        with self.assertRaisesRegex(ImplementationContractError, "没有实际变化"):
            apply_contract_patch(payload, {"base_sha256": contract_payload_hash(payload), "edits": [
                {"op": "set", "path": "/behavior_rules/0/overrides", "value": []}
            ]}, ["/behavior_rules/0/overrides"])


if __name__ == "__main__":
    unittest.main()
