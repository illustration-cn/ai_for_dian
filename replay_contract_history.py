"""Replay saved Planner candidates without model calls or changing old results."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from implementation_contract import (
    extract_contract_payload, normalize_conditions,
    extract_contract, normalize_contract, require_behavior_contract,
    require_fixture_contract,
    contract_payload_hash, contract_patch_paths, apply_contract_patch,
)
from policy_registry import load_current_policy
from dataclasses import asdict
from contract_facts import overlap, conditions_overlap


def remove_disjoint_overrides(payload: dict) -> tuple[dict, list[dict]]:
    """A/B experiment only: never infer conditions or repair other errors."""
    result = deepcopy(payload)
    rules = {r.get("id"): r for r in result.get("behavior_rules", [])
             if isinstance(r, dict) and isinstance(r.get("id"), str)}
    changes = []
    for rid, rule in rules.items():
        refs, child = rule.get("overrides", []), rule.get("when")
        if not isinstance(refs, list):
            continue
        try:
            child = normalize_conditions(child, rid + ".when")
        except ValueError:
            continue
        kept = []
        for ref in refs:
            try:
                parent = normalize_conditions(rules.get(ref, {}).get("when"), str(ref) + ".when") if isinstance(ref, str) else {}
                differing = ([k for k in child.keys() & parent.keys() if not overlap(child[k], parent[k])]
                             or ["parent_child_constraints"]) if not conditions_overlap(child, parent) else []
            except ValueError:
                differing = []
            if differing:
                changes.append({"rule_id": rid, "removed_override": ref, "disjoint_keys": differing})
            else:
                kept.append(ref)
        rule["overrides"] = kept
    return result, changes


def status(text: str) -> tuple[str, str]:
    try:
        contract = extract_contract(text)
        require_behavior_contract(contract)
        require_fixture_contract(contract)
        return "valid_current_schema", ""
    except Exception as exc:
        message = str(exc)
        if "必须提供behavior_rules" in message:
            kind = "legacy_schema"
        elif "JSON不可解析" in message or "代码块" in message:
            kind = "syntax_or_wrapper"
        elif "引用" in message or "ID" in message:
            kind = "reference_or_id"
        elif "严格细化" in message or "overrides" in message:
            kind = "override_conditions"
        elif "互斥" in message or "矛盾" in message:
            kind = "contradictory_results"
        else:
            kind = "other_schema"
        return kind, f"{type(exc).__name__}: {message}"


def raw_payload(text: str) -> dict:
    return extract_contract_payload(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    root = args.results_dir.resolve()
    paths = sorted(set(root.glob("*/raw/Q146/T4/r0.json")) |
                   set(root.glob("*/artifacts/Q146/T4/r0/attempts/*/partial_run_report.json")))
    rows = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        trace = data.get("report", data).get("trace", [])
        for index, item in enumerate(trace):
            text = item.get("content", "")
            if item.get("role") != "planner":
                continue
            kind, error = status(text)
            row = {"source": str(path.relative_to(root)), "trace_index": index,
                   "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                   "mentions_behavior_rules": '"behavior_rules"' in text,
                   "status": kind, "error": error}
            try:
                candidate = raw_payload(text)
                allowed_paths = contract_patch_paths(candidate, error)
                row["raw_baseline_sha256"] = contract_payload_hash(candidate)
                row["allowed_patch_paths"] = allowed_paths
                alternative, changes = remove_disjoint_overrides(candidate)
                if changes:
                    ab_status, ab_error = status(json.dumps(alternative, ensure_ascii=False))
                    row.update({"simulation_changes": changes, "simulation_status": ab_status,
                                "simulation_error": ab_error})
                    edits = []
                    for index, rule in enumerate(candidate.get("behavior_rules", [])):
                        path_to_field = f"/behavior_rules/{index}/overrides"
                        if path_to_field in allowed_paths and rule.get("overrides", []) != alternative["behavior_rules"][index].get("overrides", []):
                            edits.append({"op": "set", "path": path_to_field,
                                          "value": alternative["behavior_rules"][index]["overrides"]})
                    if edits:
                        patched = apply_contract_patch(candidate, {
                            "base_sha256": contract_payload_hash(candidate), "edits": edits,
                        }, allowed_paths)
                        patch_status, patch_error = status(json.dumps(patched, ensure_ascii=False))
                        row.update({"scoped_patch_edits": edits, "scoped_patch_status": patch_status,
                                    "scoped_patch_error": patch_error})
            except (ValueError, TypeError, AttributeError):
                pass
            rows.append(row)
    output = root / ("offline-contract-replay-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8])
    output.mkdir(exist_ok=False)
    summary = {"policy": asdict(load_current_policy()),
               "files_read": len(paths), "planner_candidates": len(rows),
               "statuses": dict(Counter(r["status"] for r in rows)),
               "structured_output_statuses": dict(Counter(r["status"] for r in rows if r["mentions_behavior_rules"])),
               "ab_candidates": sum("simulation_status" in r for r in rows),
               "ab_statuses": dict(Counter(r["simulation_status"] for r in rows if "simulation_status" in r)),
               "scoped_patch_statuses": dict(Counter(r["scoped_patch_status"] for r in rows if "scoped_patch_status" in r)),
               "paid_calls": 0, "historical_results_modified": False}
    (output / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True))
    print(output)


if __name__ == "__main__":
    main()
