"""Fixed requirement priorities. Model output cannot lower a requirement tier."""
from __future__ import annotations

REQUIREMENT_PRIORITY_VERSION = "1.0"
QUALITY_DEDUCTION_PER_ITEM = 0.05
QUALITY_DEDUCTION_CAP = 0.20
REQUIREMENT_TIERS = {
    "blocker": {"blocks_execution": True, "blocks_qualification": True},
    "core": {"blocks_execution": False, "blocks_qualification": True},
    "quality": {"blocks_execution": False, "blocks_qualification": False},
}


def contract_quality_findings(payload):
    """Only nonbehavioral documentation is soft; absent rationale is allowed."""
    findings = []
    for index, row in enumerate(payload.get("decisions", []) if isinstance(payload.get("decisions"), list) else []):
        if not isinstance(row, dict):
            continue
        if not isinstance(row.get("subject"), str) or not row["subject"].strip():
            findings.append({"code": "decision_subject_missing", "path": f"/decisions/{index}/subject"})
        if "rationale" in row and not isinstance(row["rationale"], str):
            findings.append({"code": "rationale_type_invalid", "path": f"/decisions/{index}/rationale"})
    for index, row in enumerate(payload.get("acceptance_cases", []) if isinstance(payload.get("acceptance_cases"), list) else []):
        if isinstance(row, dict) and isinstance(row.get("fixture"), dict) and row["fixture"] and (
                not isinstance(row.get("given"), str) or not row["given"].strip()):
            findings.append({"code": "fixture_description_missing", "path": f"/acceptance_cases/{index}/given"})
    return [{**f, "tier": "quality", "deduction": QUALITY_DEDUCTION_PER_ITEM} for f in findings]


def quality_assessment(findings):
    unique = {(f["code"], f["path"]): f for f in findings}
    rows = list(unique.values())
    return {"policy_version": REQUIREMENT_PRIORITY_VERSION, "findings": rows,
            "deduction": round(min(QUALITY_DEDUCTION_CAP, len(rows) * QUALITY_DEDUCTION_PER_ITEM), 4),
            "scale": "0-5", "blocks_execution": False}


def priority_for_diagnostic(issue):
    return "core" if issue.get("kind") in {"fixture_rule_mismatch", "fixture_evaluation", "uncovered_rule"} else "blocker"


def priority_prompt():
    return (f"统一要求优先级{REQUIREMENT_PRIORITY_VERSION}：可执行语法、无矛盾、只读与真实证据为阻断要求；"
            "题目核心功能和验收不能降级。仅decision.subject、提供fixture后的given文字不足及非法rationale类型"
            f"是质量项，每项扣{QUALITY_DEDUCTION_PER_ITEM}分、累计最多{QUALITY_DEDUCTION_CAP}分（5分制资格分）；"
            "缺省rationale不扣分。缺少标题/说明可以省略，程序不编造业务。模型不能自行改优先级或权重。")
