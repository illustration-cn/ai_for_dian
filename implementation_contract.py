"""Task-independent semantic contract shared by software-delivery roles.

The topology still decides who talks to whom.  This module only turns the
Planner's semantic decisions into one small, immutable JSON object so that a
Developer, Tester and Reviewer cannot silently invent different interfaces or
acceptance expectations for the same run.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping


IMPLEMENTATION_CONTRACT_POLICY_VERSION = "1.2"
IMPLEMENTATION_CONTRACT_LOGICAL_ID = "implementation_contract"
IMPLEMENTATION_CONTRACT_PATH = "implementation_contract.json"

_FENCED_CONTRACT = re.compile(
    r"```implementation_contract\s*(\{.*?\})\s*```",
    re.I | re.S,
)
_FENCED_JSON = re.compile(r"```json\s*(\{.*?\})\s*```", re.I | re.S)


class ImplementationContractError(ValueError):
    """The Planner did not provide one usable, closed semantic contract."""


_BYTE_IDENTITY_MARKERS = (
    "逐字节相同",
    "字节完全相同",
    "字节相同",
    "byte-identical",
    "byte identical",
    "identical bytes",
)
_EMPTY_VALUE_MARKERS = (
    "为空",
    "空数组",
    "空列表",
    "=[]",
    "==[]",
    "is empty",
    "must be empty",
)
_NONEMPTY_VALUE_MARKERS = (
    "包含",
    "含有",
    "含",
    "非空",
    "contains",
    "include",
    "non-empty",
)


def _field_tokens(text: str) -> set[str]:
    """Return stable machine-looking field names from free-form expectations."""

    return {
        value.lower()
        for value in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", text or "")
        if len(value) >= 3
    }


def _fields_near_markers(text: str, markers: tuple[str, ...]) -> set[str]:
    """Bind a value claim to fields in the same punctuation-delimited clause."""

    fields: set[str] = set()
    for clause in re.split(r"[，,；;。\n]", text or ""):
        lowered = clause.lower()
        if any(marker in lowered for marker in markers):
            fields.update(_field_tokens(clause))
    return fields


def _validate_obvious_cross_case_consistency(cases: list[dict[str, Any]]) -> None:
    """Reject directly contradictory identity assertions before freezing.

    This deliberately checks only contradictions that can be established from
    the contract text itself.  It does not try to solve arbitrary requirements.
    A common impossible pattern is: AC2 takes AC1's output, requires byte-for-
    byte identity, but simultaneously requires a field that AC1 says is
    populated to become empty.
    """

    by_id = {str(item["id"]): item for item in cases}
    for case in cases:
        then = str(case.get("then") or "")
        lowered_then = then.lower()
        if not any(marker in lowered_then for marker in _BYTE_IDENTITY_MARKERS):
            continue
        reference_text = f"{case.get('given', '')} {case.get('when', '')}"
        referenced_ids = [
            case_id
            for case_id in by_id
            if case_id != case["id"]
            and re.search(rf"(?<![A-Za-z0-9_]){re.escape(case_id)}(?![A-Za-z0-9_])", reference_text, re.I)
        ]
        if not referenced_ids:
            continue
        current_empty_fields = _fields_near_markers(then, _EMPTY_VALUE_MARKERS)
        if not current_empty_fields:
            continue
        for referenced_id in referenced_ids:
            referenced_then = str(by_id[referenced_id].get("then") or "")
            referenced_nonempty_fields = _fields_near_markers(
                referenced_then,
                _NONEMPTY_VALUE_MARKERS,
            )
            shared_fields = current_empty_fields & referenced_nonempty_fields
            if shared_fields:
                raise ImplementationContractError(
                    f"acceptance case {case['id']} 与 {referenced_id} 存在直接矛盾："
                    "要求输出逐字节相同，却同时把同一字段从有内容改为空；"
                    f"冲突字段={sorted(shared_fields)}"
                )


def contract_prompt() -> str:
    """Return the compact schema instruction injected into Planner calls."""

    return (
        "本题需要多个角色共同交付软件。除需求规格正文外，你必须在回复末尾提供且只提供一份 "
        "```implementation_contract JSON代码块，作为所有后续角色唯一语义标准。结构必须为："
        '{"objective":"非空目标","decisions":[{"id":"D1","subject":"接口/字段/行为",'
        '"requirement":"唯一明确规则","rationale":"简短理由"}],'
        '"acceptance_cases":[{"id":"AC1","decision_ids":["D1"],"given":"输入/前置",'
        '"when":"动作","then":"可自动判定的期望"}],"invariants":["始终成立的约束"],'
        '"unresolved":[]}。decisions、acceptance_cases、invariants均不得为空；ID必须唯一；'
        "引用关系必须双向闭合：每个验收用例必须引用至少一个已声明decision，并且每个decision ID"
        "都必须至少出现在一个acceptance case的decision_ids中。一个用例可以引用多个decision，"
        "一个decision也可以被多个用例引用；无法自动验收的说明应移入objective、rationale或"
        "invariants，不得保留为无验收覆盖的decision。unresolved必须为空。正文中禁止出现其他"
        "冻结前必须做跨用例一致性检查：如果后续用例引用前一用例的输出并要求逐字节或完全相同，"
        "就不得同时要求前一用例已填充的字段在后续变为空、删除或改值；发现冲突必须重写规则，"
        "不能把互斥期待交给Developer自行选择。"
        "implementation_contract或json围栏示例；只能在回复最末尾输出唯一一份契约代码块。"
        "不得让下游自行选择另一套字段、接口、默认值或预期结果；不要加入Markdown注释、尾逗号或省略号。"
    )


def _nonempty(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ImplementationContractError(f"{label} 不能为空")
    return text


def normalize_contract(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and canonicalize the generic semantic contract schema."""

    objective = _nonempty(payload.get("objective"), "objective")
    raw_decisions = payload.get("decisions")
    raw_cases = payload.get("acceptance_cases")
    raw_invariants = payload.get("invariants")
    unresolved = payload.get("unresolved")
    if not isinstance(raw_decisions, list) or not raw_decisions:
        raise ImplementationContractError("decisions 必须是非空数组")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ImplementationContractError("acceptance_cases 必须是非空数组")
    if not isinstance(raw_invariants, list) or not raw_invariants:
        raise ImplementationContractError("invariants 必须是非空数组")
    if unresolved != []:
        raise ImplementationContractError("unresolved 必须为空数组；语义未收口时不得冻结")

    decisions: list[dict[str, str]] = []
    decision_ids: set[str] = set()
    for index, raw in enumerate(raw_decisions, start=1):
        if not isinstance(raw, Mapping):
            raise ImplementationContractError(f"decisions[{index}] 必须是对象")
        row = {
            "id": _nonempty(raw.get("id"), f"decisions[{index}].id"),
            "subject": _nonempty(raw.get("subject"), f"decisions[{index}].subject"),
            "requirement": _nonempty(
                raw.get("requirement"), f"decisions[{index}].requirement"
            ),
            "rationale": _nonempty(
                raw.get("rationale"), f"decisions[{index}].rationale"
            ),
        }
        if row["id"] in decision_ids:
            raise ImplementationContractError(f"重复 decision id：{row['id']}")
        decision_ids.add(row["id"])
        decisions.append(row)

    cases: list[dict[str, Any]] = []
    case_ids: set[str] = set()
    referenced: set[str] = set()
    for index, raw in enumerate(raw_cases, start=1):
        if not isinstance(raw, Mapping):
            raise ImplementationContractError(f"acceptance_cases[{index}] 必须是对象")
        case_id = _nonempty(raw.get("id"), f"acceptance_cases[{index}].id")
        if case_id in case_ids:
            raise ImplementationContractError(f"重复 acceptance case id：{case_id}")
        case_ids.add(case_id)
        raw_refs = raw.get("decision_ids")
        if not isinstance(raw_refs, list) or not raw_refs:
            raise ImplementationContractError(
                f"acceptance_cases[{index}].decision_ids 必须是非空数组"
            )
        refs = [_nonempty(value, f"acceptance_cases[{index}].decision_ids") for value in raw_refs]
        unknown = set(refs) - decision_ids
        if unknown:
            raise ImplementationContractError(
                f"acceptance case {case_id} 引用了未知 decision：{sorted(unknown)}"
            )
        referenced.update(refs)
        cases.append(
            {
                "id": case_id,
                "decision_ids": list(dict.fromkeys(refs)),
                "given": _nonempty(raw.get("given"), f"acceptance_cases[{index}].given"),
                "when": _nonempty(raw.get("when"), f"acceptance_cases[{index}].when"),
                "then": _nonempty(raw.get("then"), f"acceptance_cases[{index}].then"),
            }
        )
    uncovered = decision_ids - referenced
    if uncovered:
        raise ImplementationContractError(
            f"以下 decision 没有验收用例：{sorted(uncovered)}"
        )

    _validate_obvious_cross_case_consistency(cases)

    invariants = [
        _nonempty(value, f"invariants[{index}]")
        for index, value in enumerate(raw_invariants, start=1)
    ]
    return {
        "schema_version": IMPLEMENTATION_CONTRACT_POLICY_VERSION,
        "objective": objective,
        "decisions": decisions,
        "acceptance_cases": cases,
        "invariants": list(dict.fromkeys(invariants)),
        "unresolved": [],
    }


def extract_contract(text: str) -> dict[str, Any]:
    """Extract exactly one fenced contract and validate it."""

    matches = _FENCED_CONTRACT.findall(text or "")
    if not matches:
        # Recovery prompts always request the named fence.  Accept one plain JSON
        # fence for model compatibility, but never guess among several examples.
        matches = _FENCED_JSON.findall(text or "")
    if len(matches) != 1:
        raise ImplementationContractError(
            f"必须恰好包含一个 implementation_contract JSON代码块，实际为 {len(matches)} 个"
        )
    try:
        payload = json.loads(matches[0])
    except json.JSONDecodeError as exc:
        raise ImplementationContractError(f"契约JSON不可解析：{exc.msg}") from exc
    if not isinstance(payload, Mapping):
        raise ImplementationContractError("契约JSON顶层必须是对象")
    return normalize_contract(payload)


def canonical_contract_json(payload: Mapping[str, Any], *, pretty: bool = True) -> str:
    normalized = normalize_contract(payload)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        indent=2 if pretty else None,
        separators=None if pretty else (",", ":"),
    )


def contract_sha256(payload: Mapping[str, Any]) -> str:
    encoded = canonical_contract_json(payload, pretty=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

