"""Dependency groups and a persistent diagnostic ledger for contract recovery."""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from implementation_contract import (diagnose_contract_candidate, contract_patch_paths, contract_payload_hash,
    normalize_conditions, contract_structure_issues, ImplementationContractError)
from contract_facts import (condition_witness, conjoin, domain, evaluate, explicit_object_expression, implies,
                            validate_expression, validate_fact_paths, matches, lookup, evaluate_case)
from requirement_policy import priority_for_diagnostic


def staged_rule_repair_groups(issues, *, max_fields=12):
    """Groups of executable fixes sharing a directly diagnosed rule."""
    def fields(issue):
        paths = {path for path in issue["paths"] if re.fullmatch(
            r"/(?:behavior_rules/\d+/(?:when|then|overrides|decision_ids)|decisions/\d+/requirement)", path)}
        if issue["kind"] == "output_path_overlap":
            paths.update(path.rsplit("/", 1)[0] + "/when" for path in issue["paths"]
                         if path in paths and path.endswith("/then"))
        return paths

    syntax, semantic = [], {}
    for issue in issues:
        paths = fields(issue)
        if not paths:
            continue
        if issue["kind"] in ("invalid_predicate", "invalid_expression"):
            syntax.append((issue, paths))
        else:
            rule_paths = {path.rsplit("/", 1)[0] for path in paths}
            for rule_path in sorted(rule_paths):
                semantic.setdefault(rule_path, []).append((issue, paths))

    groups = []
    seen = set()

    def append_groups(entries):
        targets, allowed = [], set()
        for issue, paths in entries:
            if len(allowed | paths) > max_fields:
                continue
            targets.append(issue)
            allowed.update(paths)
        scope = tuple(sorted(allowed))
        if scope and scope not in seen:
            groups.append((targets, scope))
            seen.add(scope)

    # Cover more than one syntax batch, so a rejected batch can leave room for
    # the other fields or semantic conflicts on already parseable rules.
    for offset in range(0, len(syntax), max_fields):
        append_groups(syntax[offset:offset + max_fields])
    for entries in sorted(semantic.values(), key=len, reverse=True):
        append_groups(entries)
    return groups


def staged_unresolved_repair_groups(items, unsafe_issues):
    """Link an open item only when it names the reported rule or input path."""
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        return ()
    groups = []
    for issue in unsafe_issues:
        references = (issue.get("rule_id"), issue.get("input_path"))
        linked = [item for item in items if any(
            ref and re.search(rf"(?<![A-Za-z0-9_.]){re.escape(ref)}(?![A-Za-z0-9_.])", item)
            for ref in references
        )]
        scope = tuple(sorted(["/unresolved", *(p for p in issue["paths"] if p.endswith(("/when", "/then")))]))
        if linked and len(scope) > 1:
            groups.append((issue, scope, linked))
    return groups


def staged_object_syntax_patch(payload, issues):
    edits = []
    for issue in issues:
        if issue["kind"] != "invalid_expression":
            continue
        path, = issue["paths"]
        results = payload["behavior_rules"][int(path.split("/")[2])].get("then")
        if not isinstance(results, dict):
            continue
        updated = {key: explicit_object_expression(value) for key, value in results.items()}
        if updated == results:
            continue
        try:
            validate_fact_paths(updated)
            for value in updated.values():
                validate_expression(value)
        except (ValueError, TypeError):
            continue
        edits.append({"op": "set", "path": path, "value": updated})
    return {"base_sha256": contract_payload_hash(payload), "edits": edits} if edits else None


def staged_output_shape_groups(payload, issues, *, max_fields=12):
    """Group collisions on one whole-object path, keeping its writers intact."""
    rows = {rule["id"]: (index, rule["then"]) for index, rule in enumerate(payload["behavior_rules"])
            if isinstance(rule, dict) and isinstance(rule.get("id"), str) and isinstance(rule.get("then"), dict)}
    groups = {}
    for issue in issues:
        if issue["kind"] != "output_path_overlap":
            continue
        a, b = (rows[rule_id] for rule_id in issue["rule_ids"])
        for (_, parent), (index, child) in ((a, b), (b, a)):
            for path in parent:
                if any(field.startswith(path + ".") for field in child):
                    by_rule = groups.setdefault(path, {})
                    by_rule.setdefault(index, []).append(issue)
    options = []
    for path, by_rule in groups.items():
        selected = list(by_rule.items())[:max_fields // 2]
        targets = list({diagnostic_id(issue): issue for _, rule_issues in selected for issue in rule_issues}.values())
        if len(targets) >= 4:
            scope = tuple(sorted(f"/behavior_rules/{index}/{field}"
                                 for index, _ in selected for field in ("when", "then")))
            options.append((targets, scope, path))
    return sorted(options, key=lambda option: -len(option[0]))


def staged_conflict_examples(payload, issues, *, limit=3):
    """Show only independently reproducible conflicts in the current draft."""
    rules = {row["id"]: row for row in payload.get("behavior_rules", ())
             if isinstance(row, dict) and isinstance(row.get("id"), str)}
    examples = []
    candidates = [issue for issue in issues if issue["kind"] in ("result_conflict", "output_path_overlap")]
    for issue in candidates[:limit * 4]:
        a, b = issue["rule_ids"]
        try:
            left, right = rules[a], rules[b]
            common = normalize_conditions(left["when"], a)
            for path, pred in normalize_conditions(right["when"], b).items():
                common[path] = conjoin(common[path], pred) if path in common else pred
            fixture = condition_witness(common)
            if fixture is None:
                continue
            if issue["kind"] == "result_conflict":
                outcomes = {}
                for path in issue["dimensions"]:
                    av = evaluate(left["then"][path], fixture)
                    bv = evaluate(right["then"][path], fixture)
                    if json.dumps(av, sort_keys=True) != json.dumps(bv, sort_keys=True):
                        outcomes[path] = {a: av, b: bv}
                if not outcomes:
                    continue
            else:
                pair = next(((x, y) for x in sorted(left["then"]) for y in sorted(right["then"])
                             if x.startswith(y + ".") or y.startswith(x + ".")), None)
                if pair is None:
                    continue
                outcomes = {"assigned_paths": {a: pair[0], b: pair[1]}}
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
        examples.append({"rule_ids": [a, b], "fixture": fixture, "outcomes": outcomes})
        if len(examples) >= limit:
            break
    return examples


def shared_condition_repair_groups(payload, issues, *, max_fields=12):
    """Find peers that already imply all but one condition of a shared rule."""
    pairs = [issue for issue in issues if issue["kind"] == "result_conflict"
             and not issue.get("valid_override_directions")]
    by_rule = {}
    for issue in pairs:
        for rule_id in issue["rule_ids"]:
            by_rule.setdefault(rule_id, []).append(issue)
    rows = {row["id"]: (index, row) for index, row in enumerate(payload["behavior_rules"])
            if isinstance(row, dict) and isinstance(row.get("id"), str)}
    groups = {}
    for anchor, pairs in by_rule.items():
        if len(pairs) < 4:
            continue
        anchor_conditions = normalize_conditions(rows[anchor][1]["when"], anchor)
        for issue in pairs:
            peer = next(rule_id for rule_id in issue["rule_ids"] if rule_id != anchor)
            index, row = rows[peer]
            peer_conditions = normalize_conditions(row["when"], peer)
            try:
                gaps = [path for path, pred in anchor_conditions.items()
                        if path not in peer_conditions or not implies(peer_conditions[path], pred)]
            except ValueError:
                continue
            if len(gaps) != 1:
                continue
            key = (anchor, gaps[0], tuple(sorted(issue["dimensions"])))
            groups.setdefault(key, []).append((issue, f"/behavior_rules/{index}/when"))
    options = []
    for (anchor, path, _), entries in groups.items():
        if len(entries) >= 4:
            targets, scope = zip(*entries[:max_fields])
            options.append((list(targets), tuple(sorted(scope)), anchor, path))
    return sorted(options, key=lambda option: -len(option[0]))


def validate_condition_narrowing(before, after, edits, *, predicate_path=None):
    """A condition-only repair may add constraints to old trigger domains."""
    for edit in edits:
        index = int(edit["path"].split("/")[2])
        previous, updated = (value["behavior_rules"][index] for value in (before, after))
        old = normalize_conditions(previous["when"], previous["id"])
        new = normalize_conditions(updated["when"], updated["id"])
        if predicate_path is not None and (
                {key: value for key, value in old.items() if key != predicate_path}
                != {key: value for key, value in new.items() if key != predicate_path}):
            raise ImplementationContractError(f"{previous['id']}条件补丁只能修改共同前提 {predicate_path}")
        try:
            narrowed = all(path in new and implies(new[path], pred) for path, pred in old.items())
        except ValueError as exc:
            raise ImplementationContractError(f"{previous['id']}条件比较失败：{exc}") from exc
        if not narrowed:
            raise ImplementationContractError(f"{previous['id']}的条件补丁不得放宽原触发条件")


def diagnostic_id(issue):
    identity = {key: issue.get(key) for key in
        ("kind", "rule_id", "parent_id", "rule_ids", "case_id", "paths", "input_path", "output_path", "decision_id")}
    if not issue.get("paths"):
        identity["reason"] = issue.get("reason")
    return "ISS-" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]


def _resources(issue, payload):
    resources = set(issue.get("rule_ids", []))
    resources.update(v for v in (issue.get("rule_id"), issue.get("parent_id"), issue.get("case_id")) if v)
    for path in issue.get("paths", []):
        parts = path.split("/")
        if len(parts) >= 3 and parts[1] in ("behavior_rules", "acceptance_cases", "decisions"):
            try:
                item_id = payload[parts[1]][int(parts[2])].get("id")
                if isinstance(item_id, str):
                    resources.add(item_id)
            except (KeyError, IndexError, ValueError, TypeError, AttributeError):
                pass
    return resources


def _passed_fixtures(payload):
    rules = []
    excluded = []
    structural_paths = [p for issue in contract_structure_issues(payload) for p in issue["paths"]]
    for row in payload.get("behavior_rules", []) if isinstance(payload.get("behavior_rules"), list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            continue
        try:
            conditions = normalize_conditions(row.get("when"), str(row.get("id")))
            for predicate in conditions.values():
                domain(predicate)
            if not isinstance(row.get("then"), dict) or not row["then"]:
                excluded.append(conditions)
                continue
            for expr in row["then"].values():
                validate_expression(expr)
            rules.append({**row, "when": conditions})
        except (ValueError, TypeError, AttributeError):
            excluded.append(None)
            continue
    ids = {r["id"] for r in rules}
    passed = {}
    for index, case in enumerate(payload.get("acceptance_cases", []) if isinstance(payload.get("acceptance_cases"), list) else []):
        if not isinstance(case, dict) or not isinstance(case.get("fixture"), dict):
            continue
        if any(p.startswith(f"/acceptance_cases/{index}/") for p in structural_paths):
            continue
        refs = case.get("rule_ids")
        if not isinstance(refs, list) or not refs or any(not isinstance(r, str) or r not in ids for r in refs):
            continue
        try:
            if any(condition is None or all(matches(lookup(case["fixture"], k), v) for k, v in condition.items())
                   for condition in excluded):
                continue
            applied = {r["id"] for r in rules if all(matches(lookup(case["fixture"], k), v) for k, v in r["when"].items())}
            if not set(refs) <= applied:
                continue
            passed[index] = evaluate_case(rules, case["fixture"])
        except (ValueError, TypeError, OverflowError):
            pass
    return passed


def build_repair_groups(payload, issues=None):
    issues = diagnose_contract_candidate(payload) if issues is None else issues
    nodes = [_resources(i, payload) for i in issues]
    # Direct override and acceptance references are real dependencies, not
    # merely a shared word or an arbitrary chunk of N errors.
    edges = []
    for collection, key in (("behavior_rules", "overrides"), ("behavior_rules", "decision_ids"), ("acceptance_cases", "rule_ids")):
        for row in payload.get(collection, []) if isinstance(payload.get(collection), list) else []:
            if isinstance(row, dict) and isinstance(row.get("id"), str) and isinstance(row.get(key, []), list):
                edges.append({row.get("id"), *[r for r in row.get(key, []) if isinstance(r, str)]} - {None})
    for resources in nodes:
        changed = True
        while changed:
            changed = False
            for edge in edges:
                if resources & edge and not edge <= resources:
                    resources.update(edge)
                    changed = True
    components = []
    for index, resources in enumerate(nodes):
        joined = [c for c in components if resources & c["resources"]]
        component = {"indices": {index}, "resources": set(resources)}
        for old in joined:
            component["indices"].update(old["indices"])
            component["resources"].update(old["resources"])
            components.remove(old)
        components.append(component)
    groups = []
    protected = sorted(_passed_fixtures(payload))
    for component in components:
        selected = [issues[i] for i in sorted(component["indices"])]
        targets = sorted(diagnostic_id(i) for i in selected)
        paths = set(contract_patch_paths(payload, json.dumps(selected, ensure_ascii=False)))
        for collection, fields in (("behavior_rules", ("when", "then", "overrides")),
                                   ("acceptance_cases", ("fixture", "rule_ids"))):
            for index, row in enumerate(payload.get(collection, []) if isinstance(payload.get(collection), list) else []):
                if isinstance(row, dict) and row.get("id") in component["resources"]:
                    paths.update(f"/{collection}/{index}/{field}" for field in fields)
        groups.append({"id": "GRP-" + hashlib.sha256("|".join(targets).encode()).hexdigest()[:10],
            "targets": targets, "resources": sorted(component["resources"]), "paths": sorted(paths),
            "issues": selected, "protected_case_indices": protected,
            "tier": "blocker" if any(priority_for_diagnostic(i) == "blocker" for i in selected) else "core"})
    return sorted(groups, key=lambda g: (g["tier"] != "blocker", g["id"]))


def group_pending_issues(payload, group, issues):
    return [i for i in issues if _resources(i, payload) & set(group["resources"]) or
            set(i.get("paths", [])) & set(group["paths"])]


def validate_group_invariants(baseline, after, group):
    """Protect task decisions and previously passing inputs across group steps."""
    for index, row in enumerate(baseline.get("decisions", []) if isinstance(baseline.get("decisions"), list) else []):
        if isinstance(row, dict) and isinstance(row.get("requirement"), str) and row["requirement"].strip():
            if after["decisions"][index].get("requirement") != row["requirement"]:
                raise ImplementationContractError("修复组不能改写既有核心requirement以消除诊断")
    for index in group["protected_case_indices"]:
        before, candidate = baseline["acceptance_cases"][index], after["acceptance_cases"][index]
        for field in ("fixture", "checks"):
            if candidate.get(field) != before.get(field):
                raise ImplementationContractError(f"修复组不得改写已通过夹具{before['id']}的{field}")
        refs = candidate.get("rule_ids")
        if refs != before["rule_ids"]:
            if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs) or not set(before["rule_ids"]) <= set(refs):
                raise ImplementationContractError(f"修复组不得删除已通过夹具{before['id']}的规则引用")
    passed_after = _passed_fixtures(after)
    regressed = set(group["protected_case_indices"]) - passed_after.keys()
    if regressed:
        raise ImplementationContractError("修复组造成已通过夹具退化：" + json.dumps(sorted(regressed)))
    if group["protected_case_indices"]:
        passed_before = _passed_fixtures(baseline)
        for index in group["protected_case_indices"]:
            if json.dumps(passed_before[index], sort_keys=True) != json.dumps(passed_after[index], sort_keys=True):
                raise ImplementationContractError("修复不得改变已通过夹具的预期结果：" + baseline["acceptance_cases"][index]["id"])


def ledger_snapshot(baseline_issues, current_issues, previous_issues=None):
    baseline = {diagnostic_id(i): i for i in baseline_issues}
    current = {diagnostic_id(i): i for i in current_issues}
    previous = set(baseline) if previous_issues is None else {diagnostic_id(i) for i in previous_issues}
    invalid_baseline_rules = {i.get("rule_id") for i in baseline_issues if i["kind"] in ("invalid_predicate", "invalid_expression")}
    rows = []
    for key in sorted(set(baseline) | set(current)):
        issue = current.get(key, baseline.get(key))
        status = "resolved" if key not in current else "remaining" if key in baseline else "new"
        if key in current and key in baseline and key not in previous:
            status = "regressed"
        related = set(issue.get("rule_ids", [])) | {issue.get("rule_id")}
        if status == "new" and related & invalid_baseline_rules:
            status = "newly_exposed"
        rows.append({"id": key, "status": status, "tier": priority_for_diagnostic(issue), "issue": deepcopy(issue)})
    return rows
