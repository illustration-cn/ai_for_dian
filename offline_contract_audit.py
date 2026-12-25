"""Audit saved contract-stage candidates and patches. No model, SDK or .env loading."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4

from implementation_contract import (extract_contract_payload, diagnose_contract_candidate, contract_static_notes,
    apply_contract_patch, guard_contract_patch, contract_payload_hash)
from contract_repair import build_repair_groups, validate_group_invariants
from policy_registry import load_current_policy


def audit_report(path):
    report = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    baseline = None
    rows = []
    for index, trace in enumerate(report.get("trace", [])):
        if trace.get("role") != "planner":
            continue
        row = {"trace_index": index, "source": str(path)}
        try:
            value = extract_contract_payload(trace.get("content", ""))
            if "behavior_rules" in value:
                baseline = value
                row["kind"] = "candidate"
            elif "edits" in value and baseline is not None:
                row["kind"] = "historical_patch_replay"
                groups = build_repair_groups(baseline)
                if not groups:
                    raise ValueError("当前无阻断修复组，不应用旧补丁")
                group = groups[0]
                updated = apply_contract_patch(baseline, value, group["paths"])
                guard_contract_patch(baseline, updated)
                validate_group_invariants(baseline, updated, group)
                baseline = updated
                row["patch_accepted"] = True
            else:
                continue
            diagnostics = diagnose_contract_candidate(baseline)
            row.update(candidate_sha256=contract_payload_hash(baseline), diagnostics=diagnostics,
                       diagnostic_counts=dict(Counter(i["kind"] for i in diagnostics)),
                       nonblocking_notes=contract_static_notes(baseline),
                       deterministic_checks_passed=not bool(diagnostics),
                       reviewer_approved=False, delivery_passed=False)
            row["scope"] = "contract_schema_and_rule_logic; task-specific fixture completeness not evaluated"
        except (ValueError, TypeError) as exc:
            row.update(error=str(exc), deterministic_checks_passed=False)
            if row.get("kind") == "historical_patch_replay":
                row["patch_accepted"] = False
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, action="append", help="stage_report.json；可重复指定")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--fail-on-blockers", action="store_true")
    args = parser.parse_args()
    paths = args.report if args.report else sorted(args.results_dir.glob("contract-stage-*/stage_report.json"))
    if not paths:
        parser.error("没有待审计报告")
    rows = []
    for path in paths:
        rows.extend(audit_report(path))
    output = args.results_dir / ("offline-contract-audit-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    payload = {"policy": asdict(load_current_policy()), "model_calls": 0, "historical_results_modified": False,
               "files_read": len(paths), "rows": rows,
               "note": "Deterministic audit only. Neither reviewer approval nor complete delivery verification."}
    (output / "report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    passed = sum(bool(row.get("deterministic_checks_passed")) for row in rows)
    print(output)
    print(f"deterministic_checks_passed={passed}/{len(rows)}; model_calls=0; historical_results_modified=False")
    if args.fail_on_blockers and passed != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
