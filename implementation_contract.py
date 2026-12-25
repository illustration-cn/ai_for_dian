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
from typing import Any, Callable, Mapping, Sequence
from requirement_policy import priority_prompt
from contract_facts import domain, overlap, implies, validate_expression, evaluate, evaluate_case, matches, lookup, strict_json_loads, validate_fact_paths, expression_relation
from contract_facts import (conditions_possible, conditions_overlap, conditions_imply, conjoin,
                           operation_preconditions, effective_assignments, enrich_conditions)
from contract_facts import expression_kinds, kind


IMPLEMENTATION_CONTRACT_POLICY_VERSION = "3.9"
IMPLEMENTATION_CONTRACT_TARGET_CHARS = 12000
IMPLEMENTATION_CONTRACT_MAX_CHARS = 20000
DECISION_COVERAGE_MAX_NEW_RULES = 8

CONTRACT_RULE_STAGE_FIELDS = frozenset(("objective", "decisions", "behavior_rules", "invariants", "unresolved"))


def contract_rule_stage_prompt() -> str:
    return (
        "【规则草案】只输出一个紧凑JSON对象，包含 objective、decisions、behavior_rules、invariants、unresolved。"
        'decisions格式为[{"id":"D1","requirement":"范围及规则引用"}]；'
        'behavior_rules格式为[{"id":"R1","decision_ids":["D1"],'
        '"when":[{"path":"context.format","predicate":"yaml"},'
        '{"path":"input","predicate":{"$keys_subset":["port"]}},'
        '{"path":"input.port","predicate":{"$convertible":"integer"}}],'
        '"then":{"output.port":{"$op":"int","path":"input.port"}},"overrides":[]}]。'
        "按原题填写全部接口、输入识别、成功及失败分支和可共同命中的错误优先级。"
        "先按实际输入格式或版本区分路径，再定义拒绝条件与剩余的完整成功条件。"
        "将文件格式等外部元数据放进context，解析后的业务对象单独放进input。"
        "白名单只检查业务对象，不能要求同一对象存在一个又禁止该键的字段。"
        "同一输入同时有多个错误时，依原题明确先报哪一项或如何合并；成功分支须排除已拒绝输入。"
        "识别输入格式或判定可开始处理，不能直接给最终status/exit_code赋值；"
        "将最终状态留给完整成功、拒绝或重复运行分支，避免把中间状态当成另一个结果。"
        "不能把字段可转换写成转换失败，也不能把白名单匹配写成发现未知键。"
        "每个decision须对应可执行的业务规则；源码修改复测、证据留存等协作要求写进invariants，"
        "由原有交付校验核验，不为它们编造程序行为。"
        "至少一条通用规则须从实际输入派生业务结果，使两组不同合法输入能产生不同结果。"
        "literal、常量对象及交付清单不能充当该规则。文件输出可用其实际内容或由真实输入计算的关键事实验证。"
        "字段映射不得附带无条件的退出码。相同事实使用同一路径，整对象与子字段赋值不能并用。"
        "如果output是完整业务对象，另用result记录状态、错误或幂等标记，"
        "除非题目明确要求这些字段出现在业务对象里。不要同时写output和output.status。"
        "规则条件须保证每个表达式的输入成立。条件是条目数组，多项取交集，禁止重复JSON键。"
        '支持$type的string/integer/float/number/boolean/null/object/array/missing，以及$present、$not、'
        '$in、$and、$or、$eq、$ne、$convertible、$int_range和$keys_subset。'
        '缺失不同于null，用{"$present":false}，没有$missing操作。'
        '$int_range用整数min/max，例如{"$int_range":{"min":0}}。$not须包住完整谓词。'
        '仅严格细化的一方可在overrides填写被覆盖规则ID。'
        + CONTRACT_EXPRESSION_GUIDANCE
        + "invariants为非空字符串数组，rationale可省略。仍有未决事项须写入unresolved，已收口填[]。"
        "本阶段只写规则，验收夹具将在规则通过静态检查后另写。"
        + CONDITION_INPUT_GUIDANCE
    )


def contract_rule_stage_diagnostics(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Run the shared rules validator before fixture generation."""
    issues = [i for i in contract_structure_issues(payload) if i["paths"] != ["/acceptance_cases"]]
    if payload.keys() != CONTRACT_RULE_STAGE_FIELDS:
        issues.append({"kind": "structure", "paths": [], "reason": "规则阶段必须恰好包含五个声明字段"})
    issues.extend(_diagnose_behavior_candidate(payload))
    raw_decisions = payload.get("decisions")
    raw_rules = payload.get("behavior_rules")
    if (not isinstance(raw_decisions, list) or not raw_decisions
            or any(not isinstance(row, dict) or not isinstance(row.get("id"), str)
                   or not row["id"].strip() for row in raw_decisions)
            or not isinstance(raw_rules, list) or not raw_rules):
        return issues
    decision_ids = [row["id"].strip() for row in raw_decisions]
    if len(set(decision_ids)) != len(decision_ids):
        return issues + [{"kind": "structure", "paths": [], "reason": "decision ID重复"}]
    known_rules = {row["id"] for row in raw_rules if isinstance(row, dict) and isinstance(row.get("id"), str)}
    seen_ids = set(decision_ids)
    referenced = set()
    for index, rule in enumerate(raw_rules):
        path = f"/behavior_rules/{index}"
        if not isinstance(rule, dict):
            issues.append({"kind": "structure", "paths": [path], "reason": "行为规则必须为对象"})
            continue
        rid = rule.get("id")
        if not isinstance(rid, str) or not re.fullmatch(r"R\d+", rid) or rid in seen_ids:
            issues.append({"kind": "structure", "paths": [path + "/id"], "reason": "规则ID须为R加数字且全局唯一"})
        if isinstance(rid, str):
            seen_ids.add(rid)
        refs = rule.get("decision_ids")
        if (not isinstance(refs, list) or not refs
                or any(not isinstance(ref, str) or ref not in decision_ids for ref in refs)):
            issues.append({"kind": "rule_validation", "rule_id": rid if isinstance(rid, str) else None,
                           "paths": [path + "/decision_ids"],
                           "reason": "decision_ids必须为已声明decision ID的非空字符串数组"})
        if isinstance(refs, list):
            referenced.update(ref for ref in refs if isinstance(ref, str))
        overrides = rule.get("overrides", [])
        if not isinstance(overrides, list) or any(not isinstance(ref, str) or ref not in known_rules for ref in overrides):
            issues.append({"kind": "rule_validation", "rule_id": rid if isinstance(rid, str) else None,
                           "paths": [path + "/overrides"], "reason": "overrides必须为已声明规则ID的字符串数组"})
    issues.extend({"kind": "unlinked_decision", "decision_id": row["id"].strip(), "paths": [],
                   "requirement": row.get("requirement"),
                   "reason": f"decision未关联任何规则：{row['id'].strip()}"}
                  for row in raw_decisions if row["id"].strip() not in referenced)
    if issues:
        return issues
    try:
        rules = _normalize_behavior_rules(raw_rules, set(decision_ids))
    except ImplementationContractError as exc:
        reason = str(exc)
        return [{"kind": "rule_validation", "paths": contract_patch_paths(payload, reason), "reason": reason}]
    if not any(_input_dependent_result_paths(rule) for rule in rules):
        return [{
            "kind": "missing_input_dependent_behavior",
            "paths": ["/behavior_rules"],
            "reason": "至少一条通用规则须从实际输入派生业务结果；固定状态、交付清单和literal无法为两组输入产生不同结果",
        }]
    return []

CONTRACT_EXPRESSION_GUIDANCE = (
    'then用结果路径作为键，常量直接写true、2或字符串，不能写$literal作键或表达式；'
    '确需保护字面对象用{"$op":"literal","value":{"version":2}}。'
    '动态对象用{"$op":"object","fields":{"host":{"$op":"copy","path":"input.host"}}}；fields是对象。'
    '保留未列出字段用{"$op":"preserve_unknown","path":"input","known":["host"]}，known必填。'
    '其他允许操作为int、divide和default。$present:true表示存在，$type没有present或bool。'
)

CONDITION_INPUT_GUIDANCE = (
    "when只读取当前步骤执行前已知的夹具事实；then描述执行结果。"
    "不要用本步产生的output字段作为同一步的when条件。若引用上一步的输出，"
    "把它作为下一步夹具的输入事实。格式识别等前提须来自明确的输入事实。"
    "外部元数据与实际业务键分开，例如context.format和input.port；$keys_subset只检查业务对象。"
)
IMPLEMENTATION_CONTRACT_LOGICAL_ID = "implementation_contract"
IMPLEMENTATION_CONTRACT_PATH = "implementation_contract.json"

_FENCED_CONTRACT = re.compile(
    r"```implementation_contract\s*(\{.*?\})\s*```",
    re.I | re.S,
)
_FENCED_JSON = re.compile(r"```json\s*(\{.*?\})\s*```", re.I | re.S)


class ImplementationContractError(ValueError):
    """The Planner did not provide one usable, closed semantic contract."""


class ContractReviewOutputError(ImplementationContractError):
    """The review response is malformed, not evidence of a contract conflict."""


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


def contract_prompt(*, json_only: bool = False) -> str:
    """Return the compact schema instruction injected into Planner calls."""

    prompt = (
        f"冻结登记以紧凑表示计数，建议不超过{IMPLEMENTATION_CONTRACT_TARGET_CHARS}字符，"
        f"硬上限为{IMPLEMENTATION_CONTRACT_MAX_CHARS}字符。避免复制条件、说明和夹具数据。"
        "本题需要多个角色共同交付软件。除需求规格正文外，你必须在回复末尾提供且只提供一份 "
        "```implementation_contract JSON代码块，作为所有后续角色唯一语义标准。结构必须为："
        '{"objective":"非空目标","decisions":[{"id":"D1","subject":"接口/字段/行为",'
        '"requirement":"范围说明，具体行为见R1"}],'
        '"behavior_rules":[{"id":"R1","decision_ids":["D1"],"when":[{"path":"input.version","predicate":1}],'
        '"then":{"exit_code":0,"output.host":{"$op":"copy","path":"input.host"}},"overrides":[]}],'
        '"acceptance_cases":[{"id":"AC1","rule_ids":["R1"],"given":"完整输入夹具/前置",'
        '"when":"操作步骤","fixture":{"input":{"version":1,"host":"example"}}}],"invariants":["始终成立的约束"],'
        '"unresolved":[]}。decisions、acceptance_cases、invariants均不得为空；ID必须唯一；'
        "behavior_rules是行为期望唯一来源；decision.requirement只写范围、解释和引用R规则，"
        "不得另写相反退出码或默认值。规则when必须用path/predicate条目数组，全部条目逻辑与；"
        "同一路径的多个条件写成多个条目，程序合取，不要重复JSON对象键。then是"
        "结果路径到精确JSON值；相同事实用同一路径，不得换同义键绕过检查。"
        "AC只引用rule_ids，不另写then或decision_ids，程序从规则生成。每条规则至少被一个AC覆盖。"
        "两个条件可能同时满足且同一路径结果不同时，必须区分条件；例外用overrides引用一般规则，"
        "且例外when必须包含一般条件并增加更具体条件，不得循环覆盖。"
        '规则id必须是R加数字。overrides类型严格为字符串数组，例如["R1"]或[]，'
        '禁止写成[{"rule_id":"R1","when":{...}}]；例外条件只放在当前例外规则自身when中。'
        '覆盖方向为“具体例外规则覆盖一般规则”，例如R2.when包含R1.when并增加条件，R2.overrides=["R1"]；'
        "一般规则不得反向覆盖其具体失败分支。decision_ids也只能是已声明D编号的字符串数组。"
        "所有适用规则同时生效，冲突结果按显式overrides优先；AC应覆盖一般与例外分支。"
        "成功退出码只属于完整成功分支；字段映射规则不要无条件附带全局exit_code=0。"
        "先按原题列出成功、各失败及可共同发生的失败，选定唯一结果后再写规则。"
        "原题明确的拒绝、保留、写盘限制等必须同时落实为可执行条件和真实夹具；不能仅写入说明。"
        "未知字段确需原样保留时，使用已约定的独立结果字段或统一构造整个输出对象，"
        "不要让保留规则写入已有子字段的整个输出对象。"
        "每个AC.fixture只代表一个执行阶段；多步流程拆成独立AC和对应输入状态，不能同时引用前后版本规则。"
        '规则不得绑定db.local/5432等样例值。一般输入条件支持{"$type":"string"}、'
        '类型名称仅支持string/integer/float/number/boolean/null/object/array/missing，布尔类型不得写bool。'
        '同一路径的操作可合取：{"$type":"integer","$not":{"const":1}}表示整数且不等于1。'
        '支持const/$eq精确值、$ne排除值、$in精确集合、$not否定、$and/$or谓词数组；'
        '操作组合为逻辑与，缺失不同于null，$not:{const:1}本身也接受缺失，需存在时加$present:true。'
        '未列出的操作（如范围比较）会被拒绝，不能假装字面对象；含保留键的字面对象用$eq包装。'
        '{"$type":["integer","string"]}及{"$present":false}；fixture保存实际输入对象与路径状态。'
        '对象键白名单用 input:{"$keys_subset":["kind","port"]}；未知键分支用$not取反，'
        '并由输入对象类型或子路径条件限定对象，夹具直接填写真实键。'
        'then支持受限表达式：{"$op":"copy","path":"input.host"}、'
        '{"$op":"int","path":"input.port"}（去空白十进制整数，拒绝bool及小数）、'
        '{"$op":"divide","value":{"$op":"int","path":"input.timeout_ms"},"divisor":1000}、'
        '{"$op":"default","path":"input.retries","value":5}（仅缺失默认，null/空串/false保留）、'
        '{"$op":"preserve_unknown","path":"input","known":["host","port"]}（保留其余顶层键原结构）。'
        '对象构造用{"$op":"object","fields":{"port":{"$op":"int","path":"input.port"}}}；'
        '普通对象/数组内禁止嵌套保留操作；确需原样保留用{"$op":"literal","value":原始数据}。'
        '输出路径不得同时出现output与output.port等父子路径，整对象替换和字段赋值必须选一种。'
        "不能exec/eval任意代码，超出这些操作的要求须明确报告而非编造表达式。"
        "每个AC必须提供fixture，由程序计算expected_facts，不得另写；至少两个不同合法取值"
        "的夹具引用同一一般规则，证明预期跟随输入变化。"
        '文件状态检查用checks:[{"op":"same_sha256","before":"input_before","after":"input_after"}]，'
        "op还可为same_bytes/json_equal；before/after是测试脚本真实采集的文件快照标识，"
        "重复迁移用两次输出快照、输入只读和回滚用操作前后输入快照，不能只检查输出自报true。"
        "引用关系必须双向闭合：每个验收用例经rule_ids引用至少一个已声明decision，并且每个decision ID"
        "都必须至少出现在一个acceptance case经规则派生的decision_ids中。不要自行输出AC.decision_ids；"
        "后文提到AC.then均指程序派生的结果，不要另写。无法自动验收的说明应移入objective、rationale或"
        "invariants，不得保留为无验收覆盖的decision。unresolved必须为空。"
        "每个要求成功产出文件的AC，其given应明确其它必填字段的合法基础值，或明确引用"
        "一个已定义的完整合法基础输入；‘含某字段’不表示‘仅含该字段’。测试某个字段的"
        "转换或碰撞时，不能因省略无关必填字段而得到与then冲突的失败夹具。"
        "多步AC必须逐步写明每次的输入和输出路径；若第二步预期‘已迁移’或幂等状态，"
        "第二步的输入必须明确是首步产出的新版文件，或者规则须明确说明同一旧版输入"
        "为何会触发该状态。不得让相同旧版输入的两次独立运行同时要求不同状态。"
        "若支持不同格式、版本或输入形态，必须用一个decision明确输入识别规则、判断优先级"
        "和歧义输入的处理，并由AC覆盖。不同版本出现同名字段但行为不同时，不能仅靠字段名"
        "集合识别版本；必须明确可观测的区分依据，例如显式版本标记、格式来源或结构特征。"
        "若解析会抹去格式/版本来源，应规定保留该来源再选择转换分支；无法区分时须明确"
        "拒绝或统一处理，不能为同一可观测输入规定两个不同结果。"
        "冻结前必须做跨用例一致性检查：如果后续用例引用前一用例的输出并要求逐字节或完全相同，"
        "就不得同时要求前一用例已填充的字段在后续变为空、删除或改值；发现冲突必须重写规则，"
        "不能把互斥期待交给Developer自行选择。"
        "一般失败规则必须显式列明例外及其优先级；例如转换失败保留原值继续与类型不符退出"
        "不能同时覆盖同一输入。相关AC必须引用一般规则和例外，给出唯一退出码及产物状态。"
        "需求正文只写简短概述，具体规则以契约为准，不要在正文与JSON重复长篇规格；"
        "契约用紧凑JSON，目标不超过10000字符；rationale是可选解释字符串，可以省略，不影响验收。必须完整闭合代码块。"
        "正文中禁止出现其他implementation_contract或json围栏示例；"
        "只能在回复最末尾输出唯一一份契约代码块。"
        "不得让下游自行选择另一套字段、接口、默认值或预期结果；不要加入Markdown注释、尾逗号或省略号。"
    )
    if json_only:
        prompt = prompt.replace("除需求规格正文外，你必须在回复末尾提供且只提供一份 ", "本阶段只输出一个")
        prompt = prompt.replace("```implementation_contract JSON代码块", "完整JSON对象")
        prompt = prompt.replace("需求正文只写简短概述，具体规则以契约为准，不要在正文与JSON重复长篇规格；", "不要输出规格正文；")
        prompt = prompt.replace("必须完整闭合代码块", "必须完整闭合JSON对象")
        prompt = prompt.replace("正文中禁止出现其他implementation_contract或json围栏示例；", "不要输出代码围栏或示例；")
        prompt = prompt.replace("只能在回复最末尾输出唯一一份契约代码块。", "整个回复只能是一个JSON对象。")
    return prompt + (
        'number包含integer和float，不是float的同义词。转整数条件用{"$convertible":"integer"}，'
        '整数范围用{"$int_range":{"min":0,"max":100}}；接受整数和去空白十进制整数字符串，拒绝bool、小数、缺失。'
        '否定用$not包装。int/copy/preserve_unknown操作由条件保证输入前提，或由有效覆盖分支处理。'
        '禁止用无来源的*_valid字段或逐个排除坏样例代替通用转换判断。父子输入路径必须描述同一JSON树。'
    ) + CONDITION_INPUT_GUIDANCE + priority_prompt()


def _nonempty(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ImplementationContractError(f"{label} 不能为空")
    return text


def _facts(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not value or any(
        not isinstance(k, str) or not k.strip() for k in value
    ):
        raise ImplementationContractError(f"{label}必须是非空事实对象")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ImplementationContractError(f"{label}必须为有限JSON值") from exc
    return dict(value)


def _same_fact(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, ensure_ascii=False) == json.dumps(right, sort_keys=True, ensure_ascii=False)


def normalize_conditions(raw: Any, label: str) -> dict[str, Any]:
    """Combine repeated path clauses without losing predicates; read legacy maps."""
    if isinstance(raw, dict):
        return _facts(raw, label)
    if not isinstance(raw, list) or not raw or len(raw) > 128:
        raise ImplementationContractError(f"{label}必须为1至128条path/predicate条件数组")
    grouped: dict[str, list[Any]] = {}
    for index, clause in enumerate(raw):
        if (not isinstance(clause, dict) or set(clause) != {"path", "predicate"}
                or not isinstance(clause["path"], str) or not clause["path"].strip()):
            raise ImplementationContractError(f"{label}条件{index}必须只含非空path和predicate")
        grouped.setdefault(clause["path"], []).append(clause["predicate"])
    return _facts({path: values[0] if len(values) == 1 else {"$and": values}
                   for path, values in grouped.items()}, label)


def _strictly_refines(child: Mapping[str, Any], parent: Mapping[str, Any]) -> bool:
    return conditions_imply(child, parent) and not conditions_imply(parent, child)


def _override_relation(child, parent):
    if not conditions_overlap(child["when"], parent["when"]):
        return "redundant"
    if _strictly_refines(child["when"], parent["when"]):
        return "strict"
    try:
        if all(v == "equal" for v in _rule_comparisons(child, parent).values()):
            return "redundant"
    except (ValueError, TypeError, AttributeError):
        pass
    return "invalid"


def contract_static_notes(payload):
    rules = {}
    for raw in payload.get("behavior_rules", []) if isinstance(payload.get("behavior_rules"), list) else []:
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
            continue
        try:
            rule = {**raw, "when": normalize_conditions(raw.get("when"), raw["id"])}
            for pred in rule["when"].values():
                domain(pred)
            if isinstance(rule.get("then"), dict):
                rules[rule["id"]] = rule
        except (ValueError, TypeError):
            pass
    notes = []
    for rid, rule in rules.items():
        for parent in rule.get("overrides", []) if isinstance(rule.get("overrides", []), list) else []:
            if isinstance(parent, str) and parent in rules and _override_relation(rule, rules[parent]) == "redundant":
                notes.append({"kind": "redundant_override", "rule_id": rid, "parent_id": parent,
                              "action": "nonblocking_no_effect_edge", "blocks": False})
    return notes


def output_type_issues(rule, index):
    issues = []
    for path, expected in {"exit_code": "integer", "writes_input": "boolean", "output_exists": "boolean"}.items():
        if path not in rule["then"]:
            continue
        try:
            actual = expression_kinds(rule["then"][path], rule["when"])
        except (ValueError, TypeError):
            continue
        if not actual <= {expected}:
            issues.append({"kind": "invalid_output_type", "rule_id": rule["id"], "output_path": path,
                "expected": expected, "possible_types": sorted(actual),
                "paths": [f"/behavior_rules/{index}/when", f"/behavior_rules/{index}/then"],
                "reason": "通用机器状态字段的结果类型不正确；bool不等于integer"})
    return issues


def operation_safety_issues(rules, index_by_id=None):
    """Check operator preconditions over their effective (not overridden) domain."""
    by_id = {r["id"]: r for r in rules}
    ancestors = {r["id"]: set(p for p in (r.get("overrides", []) if isinstance(r.get("overrides", []), list) else []) if isinstance(p, str) and p in by_id
                and _override_relation(r, by_id[p]) == "strict") for r in rules}
    for _ in rules:
        for rid in ancestors:
            ancestors[rid] |= set().union(*(ancestors[p] for p in list(ancestors[rid]))) if ancestors[rid] else set()
    issues = []
    for index, rule in enumerate(rules):
        index = index_by_id[rule["id"]] if index_by_id else index
        for output_path, expr in rule["then"].items():
            try:
                required = operation_preconditions(expr)
            except (ValueError, TypeError):
                continue
            for input_path, predicate in required.items():
                states = [{**rule["when"], input_path: conjoin(rule["when"].get(input_path, {"$type": ["string", "integer", "float", "boolean", "null", "object", "array", "missing"]}), {"$not": predicate})}]
                for handler in rules:
                    if rule["id"] not in ancestors[handler["id"]] or output_path not in handler["then"]:
                        continue
                    remaining = []
                    for state in states:
                        if not conditions_possible(state) or conditions_imply(state, handler["when"]):
                            continue
                        for path, pred in handler["when"].items():
                            branch = dict(state)
                            branch[path] = conjoin(branch[path], {"$not": pred}) if path in branch else {"$not": pred}
                            if conditions_possible(branch):
                                remaining.append(branch)
                    states = remaining
                    if len(states) > 64:
                        break  # Cannot prove coverage within the deterministic bound.
                if any(conditions_possible(state) for state in states):
                    issues.append({"kind": "unsafe_operation", "rule_id": rule["id"], "input_path": input_path,
                        "output_path": output_path, "required_predicate": predicate,
                        "paths": [f"/behavior_rules/{index}/when", f"/behavior_rules/{index}/then", f"/behavior_rules/{index}/overrides"],
                        "reason": "操作的有效输入域未保证转换/读取前提；使用真实输入上的条件，不能只排除几个样例或虚构*_valid字段"})
    return issues


def _rule_comparisons(left, right):
    conditions = dict(left["when"])
    for path, predicate in right["when"].items():
        conditions[path] = {"$and": [conditions[path], predicate]} if path in conditions else predicate
    return {path: expression_relation(left["then"][path], right["then"][path], conditions)
            for path in left["then"].keys() & right["then"].keys()}


def comparison_obligations(rules):
    """Unproven comparisons go to the existing reviewer, never auto-pass."""
    by_id = {r["id"]: r for r in rules}
    def covers(start, target):
        pending, seen = [start], set()
        while pending:
            rid = pending.pop()
            if rid in seen:
                continue
            seen.add(rid)
            for parent in by_id[rid]["overrides"]:
                if parent == target:
                    return True
                pending.append(parent)
        return False
    result = []
    for index, left in enumerate(rules):
        for right in rules[index + 1:]:
            if not conditions_overlap(left["when"], right["when"]):
                continue
            if covers(left["id"], right["id"]) or covers(right["id"], left["id"]):
                continue
            for path, relation in sorted(_rule_comparisons(left, right).items()):
                if relation == "unknown":
                    result.append({"id": f"CMP{len(result) + 1}", "rule_ids": [left["id"], right["id"]], "path": path})
    return result


def contract_structure_issues(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Shared field schema for both normalization and recovery diagnostics."""
    issues: list[dict[str, Any]] = []
    def add(path, reason):
        issues.append({"kind": "structure", "paths": [path], "reason": reason})
    def text(value, path):
        if not isinstance(value, str) or not value.strip():
            add(path, path + " 必须是非空字符串，不能为空")
    text(payload.get("objective"), "/objective")
    for collection in ("decisions", "acceptance_cases", "invariants"):
        rows = payload.get(collection)
        if not isinstance(rows, list) or not rows:
            add("/" + collection, collection + " 必须是非空数组")
    if payload.get("unresolved") != []:
        add("/unresolved", "unresolved 必须为空数组；语义未收口时不得冻结")
    structured = "behavior_rules" in payload
    if structured and (not isinstance(payload["behavior_rules"], list) or not payload["behavior_rules"]):
        add("/behavior_rules", "behavior_rules必须为非空数组")
    for collection, fields in (("decisions", ("id", "requirement")),
                               ("acceptance_cases", ("id", "when") + (() if structured else ("then",)))):
        rows = payload.get(collection)
        for index, row in enumerate(rows if isinstance(rows, list) else []):
            path = f"/{collection}/{index}"
            if not isinstance(row, dict):
                add(path, path + " 必须是对象")
                continue
            for field in fields:
                text(row.get(field), path + "/" + field)
            if collection == "acceptance_cases":
                if not isinstance(row.get("fixture"), dict) or not row["fixture"]:
                    text(row.get("given"), path + "/given")
                if "fixture" in row and (not isinstance(row["fixture"], dict) or not row["fixture"]):
                    add(path + "/fixture", "fixture必须是非空事实对象")
                if "checks" in row and not _valid_checks(row["checks"]):
                    add(path + "/checks", "checks必须为文件快照比较规范")
    values = payload.get("invariants")
    for index, value in enumerate(values if isinstance(values, list) else []):
        text(value, f"/invariants/{index}")
    return issues


def _valid_checks(checks: Any) -> bool:
    return isinstance(checks, list) and all(isinstance(c, dict) and
        set(c) == {"op", "before", "after"} and c["op"] in ("same_bytes", "same_sha256", "json_equal") and
        all(isinstance(c[k], str) and c[k].strip() for k in ("before", "after")) and
        c["before"] != c["after"] for c in checks)


def contract_snapshot_patch_paths(payload: Mapping[str, Any]) -> list[str]:
    return [
        path for issue in contract_structure_issues(payload) for path in issue["paths"]
        if path.startswith("/acceptance_cases/") and path.endswith("/checks")
    ]


def validate_contract_snapshot_patch(before: Mapping[str, Any], after: Mapping[str, Any], paths: Sequence[str]) -> None:
    for path in paths:
        index = int(path.split("/")[2])
        previous = before["acceptance_cases"][index]["checks"]
        current = after["acceptance_cases"][index].get("checks")
        if not _valid_checks(current):
            raise ImplementationContractError(f"快照修复须为 {path} 写入合法 checks 数组")
        if isinstance(previous, list) and any(
            _valid_checks([item]) and item not in current for item in previous
        ):
            raise ImplementationContractError(f"快照修复不得删除 {path} 中已有的合法检查")


def diagnose_contract_candidate(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One recovery entry point: shared schema, behavior checks, normalization."""
    issues = contract_structure_issues(payload) + _diagnose_behavior_candidate(payload)
    issues.extend(_coverage_issues(payload))
    if not issues:
        try:
            normalize_contract(payload)
        except ImplementationContractError as exc:
            issues.append({"kind": "full_validation", "reason": str(exc),
                           "paths": contract_patch_paths(payload, str(exc))})
    return issues


def summarize_contract_diagnostics(issues):
    """Condense repeated missing-fixture facts for prompts and terminal errors."""
    summary = []
    groups = {}
    for issue in issues:
        details = issue.get("predicate_details", [])
        missing = tuple(sorted(d["path"] for d in details if d["actual_type"] == "missing"))
        if issue["kind"] != "fixture_rule_mismatch" or not missing:
            summary.append(issue)
            continue
        group = groups.get(missing)
        if group is None:
            group = {"kind": "fixture_missing_facts", "missing_paths": list(missing),
                     "paths": [], "affected": [], "reason": CONDITION_INPUT_GUIDANCE}
            groups[missing] = group
            summary.append(group)
        group["affected"].append([issue["case_id"], issue["rule_id"], issue["mismatched_paths"]])
        group["paths"].extend(issue["paths"])
    for group in groups.values():
        group["paths"] = sorted(set(group["paths"]))
    return summary


def _coverage_issues(payload):
    rules = payload.get("behavior_rules")
    cases = payload.get("acceptance_cases")
    if not isinstance(rules, list) or not rules or not isinstance(cases, list):
        return []
    known = {rule["id"]: rule for rule in rules
             if isinstance(rule, dict) and isinstance(rule.get("id"), str)}
    if len(known) != len(rules):
        return []  # Leave malformed and duplicate rule IDs to schema validation.
    referenced = set()
    issues = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            continue
        refs = case.get("rule_ids")
        if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in known for ref in refs):
            issues.append({"kind": "invalid_case_reference", "case_id": case.get("id"),
                           "paths": [f"/acceptance_cases/{index}/rule_ids"],
                           "reason": "rule_ids必须引用已定义行为规则"})
        if isinstance(refs, list):
            referenced.update(ref for ref in refs if isinstance(ref, str) and ref in known)
    for rid in sorted(known.keys() - referenced):
        paths = []
        try:
            when = normalize_conditions(known[rid].get("when"), f"{rid}.when")
            for index, case in enumerate(cases):
                fixture = case.get("fixture") if isinstance(case, dict) else None
                if isinstance(fixture, dict) and all(matches(lookup(fixture, key), pred) for key, pred in when.items()):
                    paths.append(f"/acceptance_cases/{index}/rule_ids")
        except (ValueError, TypeError):
            pass
        issues.append({"kind": "uncovered_rule", "rule_id": rid, "paths": paths,
                       "reason": f"行为规则缺少AC覆盖：{rid}。仅在现有夹具命中该规则时补充引用。"})
    return issues


def _diagnose_behavior_candidate(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect independent, provable errors without evaluating unsafe expressions.

    This supplements full normalization; an empty list is not freeze approval.
    Invalid predicates are excluded from subsequent semantic comparisons.
    """
    raw_rules = payload.get("behavior_rules")
    if not isinstance(raw_rules, list):
        return []
    issues: list[dict[str, Any]] = []
    valid = {}
    malformed_results = set()
    indices = {}
    for index, raw in enumerate(raw_rules):
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
            continue
        rid = raw["id"]
        if rid in indices:
            return []  # Full normalization diagnoses ambiguous IDs.
        indices[rid] = index
        try:
            conditions = normalize_conditions(raw.get("when"), rid + ".when")
            for predicate in conditions.values():
                domain(predicate)
            if not conditions_possible(conditions):
                raise ValueError("父子路径或组合条件不可同时满足")
        except (ValueError, TypeError) as exc:
            issues.append({"kind": "invalid_predicate", "rule_id": rid,
                           "paths": [f"/behavior_rules/{index}/when"], "reason": str(exc)})
        else:
            valid[rid] = {**raw, "when": conditions}
        try:
            results = _facts(raw.get("then"), rid + ".then")
            validate_fact_paths(results)
            for expression in results.values():
                validate_expression(expression)
        except (ValueError, TypeError) as exc:
            malformed_results.add(rid)
            issues.append({"kind": "invalid_expression", "rule_id": rid,
                           "paths": [f"/behavior_rules/{index}/then"], "reason": str(exc)})
    for rid, rule in valid.items():
        refs = rule.get("overrides", [])
        if not isinstance(refs, list):
            continue
        for parent_id in refs:
            if not isinstance(parent_id, str) or parent_id not in valid:
                continue
            if _override_relation(rule, valid[parent_id]) == "invalid":
                issues.append({"kind": "invalid_override", "rule_id": rid, "parent_id": parent_id,
                    "paths": [f"/behavior_rules/{indices[rid]}/when", f"/behavior_rules/{indices[rid]}/overrides"],
                    "reverse_is_strict_refinement": _strictly_refines(valid[parent_id]["when"], rule["when"]),
                    "reason": "例外条件必须严格细化被覆盖规则；禁止一般成功规则反向覆盖错误分支"})
    # All unresolved result collisions are reported, with both direction proofs.
    def reaches(start, target, seen=None):
        seen = set() if seen is None else seen
        if start in seen:
            return False
        seen.add(start)
        refs = valid[start].get("overrides", [])
        return isinstance(refs, list) and any(isinstance(r, str) and r in valid and
            _strictly_refines(valid[start]["when"], valid[r]["when"]) and
            (r == target or reaches(r, target, seen)) for r in refs)
    executable = [r for rid, r in valid.items() if rid not in malformed_results]
    for i, left in enumerate(executable):
        for right in executable[i + 1:]:
            a, b = left["id"], right["id"]
            if not conditions_overlap(left["when"], right["when"]):
                continue
            try:
                validate_fact_paths(set(left["then"]) | set(right["then"]))
            except ValueError as exc:
                issues.append({"kind": "output_path_overlap", "rule_ids": [a, b], "reason": str(exc),
                    "paths": [f"/behavior_rules/{indices[r]}/then" for r in (a, b)]})
                continue
            try:
                differing = [k for k, relation in _rule_comparisons(left, right).items() if relation == "different"]
            except (ValueError, TypeError):
                continue  # Invalid expressions already have their own diagnostics.
            if differing and not reaches(a, b) and not reaches(b, a):
                directions = [f"{x} overrides {y}" for x, y in ((a, b), (b, a))
                              if _strictly_refines(valid[x]["when"], valid[y]["when"])]
                issues.append({"kind": "result_conflict", "rule_ids": [a, b], "dimensions": differing,
                    "valid_override_directions": directions,
                    "reason": "条件可重叠但结果互斥；无有效覆盖方向时须拆分条件，不能任意添加overrides",
                    "paths": [f"/behavior_rules/{indices[r]}/{field}" for r in (a, b)
                              for field in ("when", "then", "overrides")]})
    cases = payload.get("acceptance_cases", [])
    issues.extend(operation_safety_issues(executable, indices))
    for rule in executable:
        issues.extend(output_type_issues(rule, indices[rule["id"]]))
    for index, case in enumerate(cases if isinstance(cases, list) else []):
        if not isinstance(case, dict) or not isinstance(case.get("fixture"), dict):
            continue
        refs = case.get("rule_ids", [])
        if not isinstance(refs, list):
            continue
        for rid in refs:
            if not isinstance(rid, str) or rid not in valid:
                continue
            try:
                mismatch = [k for k, pred in valid[rid]["when"].items()
                            if not matches(lookup(case["fixture"], k), pred)]
            except (ValueError, TypeError) as exc:
                mismatch = [str(exc)]
            if mismatch:
                issues.append({"kind": "fixture_rule_mismatch", "case_id": case.get("id"),
                    "rule_id": rid, "mismatched_paths": mismatch,
                    "predicate_details": [{"path": p, "expected": valid[rid]["when"].get(p),
                                           "actual_type": kind(lookup(case["fixture"], p))} for p in mismatch if p in valid[rid]["when"]],
                    "paths": [f"/acceptance_cases/{index}/fixture", f"/acceptance_cases/{index}/rule_ids",
                              f"/behavior_rules/{indices[rid]}/when"],
                    "reason": "夹具未命中引用规则；多步骤操作应拆成独立夹具，不得将不同阶段规则绑定一个状态"})
        # Evaluate independent expressions even when another fixture or rule
        # pair is invalid. Use the exact same restricted evaluator as freezing.
        try:
            effective = effective_assignments(executable, case["fixture"])
        except (ValueError, TypeError):
            effective = {}
        for output_path, rows in effective.items():
            for rid, expression in rows:
                try:
                    evaluate(expression, case["fixture"])
                except (ValueError, TypeError, OverflowError) as exc:
                    issues.append({"kind": "fixture_evaluation", "case_id": case.get("id"), "rule_id": rid,
                        "paths": [f"/acceptance_cases/{index}/fixture", f"/acceptance_cases/{index}/rule_ids",
                                  f"/behavior_rules/{indices[rid]}/when", f"/behavior_rules/{indices[rid]}/then"],
                        "reason": str(exc)})
    return issues


def contract_recovery_kind(message: str) -> str:
    """Distinguish encoding, schema and behavior errors without guessing values."""
    if (message == "尚无Planner契约输出" or message.startswith(("必须恰好包含一个", "契约JSON不可解析",
            "契约补丁JSON不可解析", "契约JSON顶层不是", "紧凑契约超过登记预算", "契约补丁路径校验失败"))):
        return "format"
    try:
        issues, _ = json.JSONDecoder().raw_decode(message[message.index("["):])
    except (ValueError, TypeError):
        issues = []
    if isinstance(issues, list) and any(isinstance(i, dict) and i.get("kind") in
            {"structure", "invalid_predicate", "invalid_expression"} for i in issues):
        return "structure"
    return "semantic"


def guard_contract_patch(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    diagnose: Callable[[Mapping[str, Any]], list[dict[str, Any]]] | None = None,
    targets: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Reject introduced schema/override errors before advancing the raw base."""
    def key(issue):
        return (issue["kind"], issue.get("rule_id"), issue.get("parent_id"), issue.get("case_id"),
                tuple(sorted(issue.get("rule_ids", []))), tuple(issue.get("paths", [])),
                issue.get("input_path"), issue.get("output_path"), issue.get("decision_id"),
                issue.get("reason") if issue["kind"] == "full_validation" and not issue.get("paths") else None)
    diagnose = diagnose or diagnose_contract_candidate
    previous = diagnose(before)
    existing = {key(i) for i in previous}
    invalid_conditions = {i["rule_id"] for i in previous if i["kind"] == "invalid_predicate"}
    invalid_results = {i["rule_id"] for i in previous if i["kind"] in ("invalid_expression", "unsafe_operation")}
    invalid_source = {i["rule_id"] for i in previous if i["kind"] in ("invalid_expression", "invalid_predicate")}
    rules = before.get("behavior_rules")
    old_edges = {(r.get("id"), parent) for r in (rules if isinstance(rules, list) else [])
                 if isinstance(r, dict) and isinstance(r.get("overrides", []), list)
                 and isinstance(r.get("id"), str)
                 for parent in r.get("overrides", []) if isinstance(parent, str)}
    remaining = diagnose(after)
    introduced = [i for i in remaining
                  if i["kind"] in {"structure", "invalid_predicate", "invalid_expression", "invalid_override", "output_path_overlap",
                                   "result_conflict", "fixture_rule_mismatch", "fixture_evaluation", "unsafe_operation", "invalid_output_type", "rule_validation",
                                   "unlinked_decision"}
                  and key(i) not in existing
                  and not (i["kind"] in {"unsafe_operation", "invalid_output_type"} and i.get("rule_id") in invalid_source)
                  and not (i["kind"] in {"result_conflict", "output_path_overlap", "fixture_rule_mismatch", "fixture_evaluation"}
                      and (set(i.get("rule_ids", [])) | {i.get("rule_id")}) & (invalid_conditions | invalid_results))
                  # Fixing syntax can expose an already-present invalid edge.
                  # Retain that progress; full validation still blocks freezing.
                  and not (i["kind"] == "invalid_override"
                      and (i["rule_id"], i["parent_id"]) in old_edges
                      and {i["rule_id"], i["parent_id"]} & invalid_conditions)]
    if introduced:
        conflicting_ids = {rid for issue in introduced if issue["kind"] == "result_conflict"
                           for rid in issue.get("rule_ids", ())}
        previous_rules = {rule.get("id"): rule for rule in before.get("behavior_rules", ())
                          if isinstance(rule, Mapping)}
        broadened = []
        for rule in after.get("behavior_rules", ()):
            rid = rule.get("id") if isinstance(rule, Mapping) else None
            if rid not in conflicting_ids or rid not in previous_rules:
                continue
            try:
                old = normalize_conditions(previous_rules[rid]["when"], f"{rid}.when")
                new = normalize_conditions(rule["when"], f"{rid}.when")
            except (ValueError, KeyError):
                continue
            if not conditions_imply(new, old):
                broadened.append({"rule_id": rid, "removed_paths": sorted(old.keys() - new.keys())})
        guidance = ""
        if broadened:
            guidance = (
                "；修改后的条件不再蕴含原条件：" + json.dumps(broadened, ensure_ascii=False)
                + "。在解决交集前保留原触发条件。按任务要求分别确认各条件单独成立、同时成立及均不成立时的结果；"
                  "需要独立交集规则时重新规划获授权候选，不能删原条件或自行设定优先级。"
            )
        raise ImplementationContractError(
            "补丁引入新错误，未提交候选：" + json.dumps(introduced, ensure_ascii=False) + guidance
        )
    required_progress = previous if targets is None else targets
    if required_progress and not ({key(i) for i in required_progress} - {key(i) for i in remaining}):
        raise ImplementationContractError("补丁未解决任何指定诊断目标，未提交候选：" +
                                          json.dumps(required_progress, ensure_ascii=False))


def _normalize_behavior_rules(raw: Any, decision_ids: set[str]) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ImplementationContractError("behavior_rules必须为非空数组")
    issues: list[dict[str, Any]] = []
    known_rules = {r.get("id") for r in raw if isinstance(r, Mapping) and isinstance(r.get("id"), str)}
    for index, item in enumerate(raw):
        path = f"behavior_rules[{index}]"
        if not isinstance(item, Mapping):
            issues.append({"path": path, "expected": "object"})
            continue
        rid = item.get("id")
        if not isinstance(rid, str) or not re.fullmatch(r"R\d+", rid):
            issues.append({"path": path + ".id", "actual": rid, "expected": "R加数字，如R1"})
        refs = item.get("decision_ids")
        if (not isinstance(refs, list) or not refs or
            any(not isinstance(i, str) or i not in decision_ids for i in refs)):
            issues.append({"path": path + ".decision_ids", "rule_id": rid, "actual": refs,
                           "expected": "非空字符串数组", "allowed": sorted(decision_ids)})
        overrides = item.get("overrides", [])
        if not isinstance(overrides, list) or any(not isinstance(i, str) or i not in known_rules for i in overrides):
            issues.append({"path": path + ".overrides", "rule_id": rid, "actual": overrides,
                           "expected": '规则ID字符串数组，如["R1"]；条件放自身when', "allowed": sorted(known_rules)})
    if issues:
        raise ImplementationContractError("行为规则引用无效（全部字段错误）：" + json.dumps(issues, ensure_ascii=False))
    rules: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ImplementationContractError("behavior_rules条目必须为对象")
        rule_id = _nonempty(item.get("id"), "rule.id")
        if not re.fullmatch(r"R\d+", rule_id):
            raise ImplementationContractError("行为规则ID必须使用R加数字")
        refs, overrides = item.get("decision_ids"), item.get("overrides", [])
        if (not isinstance(refs, list) or not refs or any(not isinstance(i, str) or i not in decision_ids for i in refs)
            or not isinstance(overrides, list) or any(not isinstance(i, str) for i in overrides)):
            raise ImplementationContractError(f"规则{rule_id}引用无效")
        rules.append({"id": rule_id, "decision_ids": list(dict.fromkeys(refs)),
                      "when": normalize_conditions(item.get("when"), f"{rule_id}.when"),
                      "then": _facts(item.get("then"), f"{rule_id}.then"),
                      "overrides": list(dict.fromkeys(overrides))})
        try:
            for predicate in rules[-1]["when"].values():
                domain(predicate)
            if not conditions_possible(rules[-1]["when"]):
                raise ValueError("父子路径或组合条件不可同时满足")
            for expression in rules[-1]["then"].values():
                validate_expression(expression)
            validate_fact_paths(rules[-1]["then"])
        except (ValueError, TypeError) as exc:
            raise ImplementationContractError(f"规则{rule_id}条件/表达式无效：{exc}") from exc
    by_id = {r["id"]: r for r in rules}
    if len(by_id) != len(rules) or set(by_id) & decision_ids:
        raise ImplementationContractError("规则ID重复或与decision ID重合")
    refinement_errors = []
    for index, rule in enumerate(rules):
        # Remove only proven no-effect edges in the canonical contract. Raw
        # candidates and their hashes remain unchanged in trace/recovery.
        rule["overrides"] = [p for p in rule["overrides"] if _override_relation(rule, by_id[p]) != "redundant"]
        for parent_id in rule["overrides"]:
            parent, child = by_id[parent_id]["when"], rule["when"]
            missing = {k: v for k, v in parent.items() if k not in child}
            incompatible = {k: {"parent": v, "child": child[k]} for k, v in parent.items()
                            if k in child and not implies(child[k], v)}
            stricter = len(child) > len(parent) or any(
                k in child and not implies(v, child[k]) for k, v in parent.items())
            if _override_relation(rule, by_id[parent_id]) == "invalid":
                disjoint = not conditions_overlap(parent, child)
                refinement_errors.append({"rule_id": rule["id"], "parent_id": parent_id,
                    "paths": [f"/behavior_rules/{index}/when", f"/behavior_rules/{index}/overrides"],
                    "missing_parent_conditions": missing, "conflicting_conditions": incompatible,
                    "not_stricter": not stricter, "provably_disjoint": disjoint,
                    "guidance": "互斥分支应删除多余覆盖声明" if disjoint else
                                "明确父条件与例外条件，不能猜测继承或改写结果"})
    if refinement_errors:
        raise ImplementationContractError("例外条件必须严格细化（全部问题）：" +
                                          json.dumps(refinement_errors, ensure_ascii=False))
    def ancestors(rule_id: str, path: tuple[str, ...] = ()) -> set[str]:
        if rule_id in path:
            raise ImplementationContractError("规则overrides不得循环")
        found: set[str] = set()
        for parent_id in by_id[rule_id]["overrides"]:
            if parent_id not in by_id:
                raise ImplementationContractError(f"规则{rule_id}覆盖未知规则{parent_id}")
            parent, child = by_id[parent_id]["when"], by_id[rule_id]["when"]
            if not _strictly_refines(child, parent):
                raise ImplementationContractError(f"规则{rule_id}的例外条件必须严格细化{parent_id}")
            found.add(parent_id)
            found.update(ancestors(parent_id, (*path, rule_id)))
        return found
    precedence = {r["id"]: ancestors(r["id"]) for r in rules}
    for index, left in enumerate(rules):
        for right in rules[index + 1:]:
            # Predicates are equality conjunctions. Only contradictory values
            # on a shared key prove disjointness; no language inference here.
            if not conditions_overlap(left["when"], right["when"]):
                continue
            try:
                validate_fact_paths(set(left["then"]) | set(right["then"]))
            except ValueError as exc:
                raise ImplementationContractError(f"规则{left['id']}与{right['id']}：{exc}") from exc
            differing = [k for k, relation in _rule_comparisons(left, right).items() if relation == "different"]
            if differing and left["id"] not in precedence[right["id"]] and right["id"] not in precedence[left["id"]]:
                raise ImplementationContractError(
                    f"规则{left['id']}与{right['id']}条件可重叠但结果互斥：{differing}；须区分条件或声明有效例外"
                )
    unsafe = operation_safety_issues(rules)
    for index, rule in enumerate(rules):
        unsafe.extend(output_type_issues(rule, index))
    if unsafe:
        raise ImplementationContractError("操作前提未满足：" + json.dumps(unsafe, ensure_ascii=False))
    return rules


def require_behavior_contract(contract: Mapping[str, Any]) -> None:
    """New executions require facts; historical contract readers stay usable."""
    if not contract.get("behavior_rules"):
        raise ImplementationContractError("当前执行必须提供behavior_rules及AC.rule_ids，不能仅用自然语言then")


def _input_dependent_result_paths(rule: Mapping[str, Any]) -> tuple[str, ...]:
    """Identify assignments whose expressions read facts instead of building constants."""
    def reads_facts(value: Any) -> bool:
        if not isinstance(value, Mapping):
            return False
        op = value.get("$op")
        if op in ("copy", "int", "default", "preserve_unknown"):
            return True
        if op == "object":
            return any(reads_facts(child) for child in value["fields"].values())
        if op == "divide":
            return reads_facts(value["value"])
        return False

    return tuple(path for path, value in rule["then"].items() if reads_facts(value))


def require_fixture_contract(contract: Mapping[str, Any], *, task: str = "") -> None:
    if any("fixture" not in case for case in contract.get("acceptance_cases", ())):
        raise ImplementationContractError("当前执行每个AC必须提供独立fixture，不得仅用given样例代替")
    dynamic_rules = [(rule["id"], _input_dependent_result_paths(rule))
                     for rule in contract.get("behavior_rules", ())]
    if not any(paths for _, paths in dynamic_rules):
        raise ImplementationContractError("当前执行须定义输入到输出的通用$op关系，不能只枚举固定结果")
    demonstrated = False
    for rule_id, expression_paths in dynamic_rules:
        if not expression_paths:
            continue
        cases = [c for c in contract.get("acceptance_cases", ()) if rule_id in c.get("rule_ids", ())]
        if (len({json.dumps(c["fixture"], sort_keys=True) for c in cases}) >= 2 and
            len({json.dumps({k: c.get("expected_facts", {}).get(k) for k in expression_paths}, sort_keys=True) for c in cases}) >= 2):
            demonstrated = True
    if not demonstrated:
        raise ImplementationContractError("至少两个不同fixture须引用同一通用表达式规则，并产生不同expected_facts")
    checks = [c for case in contract.get("acceptance_cases", ()) for c in case.get("checks", ())]
    if re.search("重复|幂等|回滚", task) and not any(c["op"] in ("same_bytes", "same_sha256", "json_equal") for c in checks):
        raise ImplementationContractError("任务要求重复迁移/回滚，必须提供真实文件快照checks，不能只自报true")


def validate_contract_revision(before: Mapping[str, Any], after: Mapping[str, Any], allowed_ids: set[str]) -> None:
    """Reject unrelated rewrites during a pre-freeze conflict correction."""
    allowed = set(allowed_ids)
    for key in ("behavior_rules", "acceptance_cases"):
        refs_key = "decision_ids" if key == "behavior_rules" else "rule_ids"
        for item in before.get(key, ()):
            if set(item.get(refs_key, ())) & allowed:
                allowed.add(item["id"])
    for key in ("objective", "invariants"):
        if before.get(key) != after.get(key):
            raise ImplementationContractError(f"定向恢复不得重写无关{key}")
    for key in ("decisions", "behavior_rules", "acceptance_cases"):
        old = {r["id"]: r for r in before.get(key, ())}
        new = {r["id"]: r for r in after.get(key, ())}
        for item_id in old.keys() | new.keys():
            if item_id not in allowed and old.get(item_id) != new.get(item_id):
                raise ImplementationContractError(f"定向恢复修改了未授权条目{item_id}；只修复{sorted(allowed)}")


def normalize_contract(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and canonicalize the generic semantic contract schema."""

    structural = contract_structure_issues(payload)
    if structural:
        raise ImplementationContractError("契约结构错误（全部字段）：" + json.dumps(structural, ensure_ascii=False))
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
            **({"subject": raw["subject"].strip()} if isinstance(raw.get("subject"), str) and raw["subject"].strip() else {}),
            "requirement": _nonempty(
                raw.get("requirement"), f"decisions[{index}].requirement"
            ),
            **({"rationale": raw["rationale"].strip()} if isinstance(raw.get("rationale"), str) else {}),
        }
        if row["id"] in decision_ids:
            raise ImplementationContractError(f"重复 decision id：{row['id']}")
        decision_ids.add(row["id"])
        decisions.append(row)

    rules = (_normalize_behavior_rules(payload["behavior_rules"], decision_ids)
             if "behavior_rules" in payload else [])
    rules_by_id = {r["id"]: r for r in rules}
    rule_coverage: set[str] = set()
    cases: list[dict[str, Any]] = []
    case_ids: set[str] = set()
    referenced: set[str] = set()
    for index, raw in enumerate(raw_cases, start=1):
        if not isinstance(raw, Mapping):
            raise ImplementationContractError(f"acceptance_cases[{index}] 必须是对象")
        case_id = _nonempty(raw.get("id"), f"acceptance_cases[{index}].id")
        if rules and (case_id in decision_ids or case_id in rules_by_id):
            raise ImplementationContractError("验收ID不得与decision或规则ID重合")
        if case_id in case_ids:
            raise ImplementationContractError(f"重复 acceptance case id：{case_id}")
        case_ids.add(case_id)
        rule_ids = raw.get("rule_ids", [])
        derived_then = None
        if rules:
            if (not isinstance(rule_ids, list) or not rule_ids
                or any(not isinstance(i, str) or i not in rules_by_id for i in rule_ids)):
                raise ImplementationContractError(f"{case_id}.rule_ids必须引用已定义行为规则")
            rule_ids = list(dict.fromkeys(rule_ids))
            rule_coverage.update(rule_ids)
            derived_refs = list(dict.fromkeys(i for r in rule_ids for i in rules_by_id[r]["decision_ids"]))
            if "decision_ids" in raw and (not isinstance(raw["decision_ids"], list) or
                any(not isinstance(i, str) for i in raw["decision_ids"]) or set(raw["decision_ids"]) != set(derived_refs)):
                raise ImplementationContractError(f"{case_id}.decision_ids须由rule_ids派生")
            raw_refs = derived_refs
            derived_then = json.dumps(
                [{"rule_id": r, "when": rules_by_id[r]["when"], "then": rules_by_id[r]["then"],
                  "overrides": rules_by_id[r]["overrides"]} for r in rule_ids],
                ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            )
            if "then" in raw and raw["then"] != derived_then:
                raise ImplementationContractError(f"{case_id}.then不得另写期望，程序从规则生成")
        else:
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
                **({"given": raw["given"].strip()} if isinstance(raw.get("given"), str) and raw["given"].strip() else {}),
                "when": _nonempty(raw.get("when"), f"acceptance_cases[{index}].when"),
                "then": derived_then if rules else _nonempty(raw.get("then"), f"acceptance_cases[{index}].then"),
                **({"rule_ids": rule_ids} if rules else {}),
            }
        )
        if "fixture" in raw:
            fixture = _facts(raw["fixture"], f"{case_id}.fixture")
            try:
                expected = evaluate_case(rules, fixture)
                applied_ids = {r["id"] for r in rules if all(
                    matches(lookup(fixture, k), v)
                    for k, v in r["when"].items())}
                if not set(rule_ids) <= applied_ids:
                    raise ValueError(f"夹具未命中引用规则：{sorted(set(rule_ids) - applied_ids)}")
            except (ValueError, TypeError, OverflowError) as exc:
                raise ImplementationContractError(f"{case_id}夹具求值失败：{exc}") from exc
            if "expected_facts" in raw and raw["expected_facts"] != expected:
                raise ImplementationContractError(f"{case_id}不得另写expected_facts")
            cases[-1].update(fixture=fixture, expected_facts=expected)
        if "checks" in raw:
            checks = raw["checks"]
            if not _valid_checks(checks):
                raise ImplementationContractError(f"{case_id}.checks必须为文件快照比较规范")
            cases[-1]["checks"] = checks
    uncovered = decision_ids - referenced
    if uncovered:
        raise ImplementationContractError(
            f"以下 decision 没有验收用例：{sorted(uncovered)}"
        )
    if rules and set(rules_by_id) - rule_coverage:
        raise ImplementationContractError(f"行为规则缺少AC覆盖：{sorted(set(rules_by_id) - rule_coverage)}")

    _validate_obvious_cross_case_consistency(cases)

    invariants = [
        _nonempty(value, f"invariants[{index}]")
        for index, value in enumerate(raw_invariants, start=1)
    ]
    obligations = comparison_obligations(rules) if rules else []
    return {
        "schema_version": IMPLEMENTATION_CONTRACT_POLICY_VERSION,
        "objective": objective,
        "decisions": decisions,
        "acceptance_cases": cases,
        "invariants": list(dict.fromkeys(invariants)),
        "unresolved": [],
        **({"behavior_rules": rules} if rules else {}),
        **({"comparison_obligations": obligations} if obligations else {}),
    }


def extract_contract_payload(text: str) -> dict[str, Any]:
    """Extract the unique contract, ignoring unrelated JSON examples."""

    raw = (text or "").strip()
    # JSON object mode intentionally has no Markdown wrapper. Parse the entire
    # response, never select the first object from concatenated candidates.
    if raw.startswith("{"):
        try:
            payload = strict_json_loads(raw)
        except ValueError as exc:
            raise ImplementationContractError(f"契约JSON不可解析：{exc}") from exc
        return payload
    named = _FENCED_CONTRACT.findall(text or "")
    json_fences = _FENCED_JSON.findall(text or "")
    required_keys = frozenset(("objective", "decisions", "acceptance_cases",
                               "invariants", "unresolved"))
    contract_json: list[str] = []
    for payload in json_fences:
        try:
            parsed = strict_json_loads(payload)
        except ValueError:
            # Keep a malformed but recognizable contract for the normal JSON
            # error path.  Other malformed examples should not count as one.
            if all(f'"{key}"' in payload for key in required_keys):
                contract_json.append(payload)
        else:
            if isinstance(parsed, Mapping) and required_keys <= parsed.keys():
                contract_json.append(payload)
    # A plain JSON fence is accepted for model compatibility.  Report examples
    # are common in the requirements prose and must not count as contracts.
    # Two actual contracts, including one named and one plain, remain invalid.
    matches = named + contract_json
    if not matches and len(json_fences) == 1:
        matches = json_fences
    if len(matches) != 1:
        raise ImplementationContractError(
            f"必须恰好包含一个 implementation_contract JSON代码块，实际为 {len(matches)} 个"
        )
    try:
        payload = strict_json_loads(matches[0])
    except ValueError as exc:
        raise ImplementationContractError(f"契约JSON不可解析：{exc}") from exc
    if not isinstance(payload, Mapping):
        raise ImplementationContractError("契约JSON顶层必须是对象")
    return dict(payload)


def extract_contract(text: str) -> dict[str, Any]:
    return normalize_contract(extract_contract_payload(text))


def extract_staged_field_patch(text: str) -> tuple[dict[str, Any], int]:
    """Recover at most two redundant closing brackets after one strict patch."""
    try:
        return extract_contract_payload(text), 0
    except ImplementationContractError as exc:
        error = exc.__cause__
        if not isinstance(error, json.JSONDecodeError) or error.msg != "Extra data" or error.doc != text.strip():
            raise
        tail = error.doc[error.pos:].strip()
        if not re.fullmatch(r"[}\]]{1,2}", tail):
            raise
        prefix = extract_contract_payload(error.doc[:error.pos])
        if prefix.keys() != {"base_sha256", "edits"}:
            raise
        return prefix, len(tail)


def contract_payload_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def apply_decision_coverage_patch(
    payload: Mapping[str, Any], patch: Mapping[str, Any], missing: set[str], *,
    related_decisions: Sequence[str] = (),
) -> dict[str, Any]:
    """Link uncovered decisions without rewriting any existing rule behavior."""
    if (not isinstance(patch, Mapping) or patch.keys() != {"base_sha256", "links", "new_rules"}
            or patch["base_sha256"] != contract_payload_hash(payload)):
        raise ImplementationContractError("决策覆盖补丁必须绑定当前草案哈希")
    links, new_rules = patch["links"], patch["new_rules"]
    previous = payload["behavior_rules"]
    existing_ids = {rule["id"] for rule in previous}
    if not isinstance(links, dict) or not links.keys() <= existing_ids:
        raise ImplementationContractError("links只能引用既有规则ID")
    if any(not isinstance(refs, list) or not refs
           or any(not isinstance(ref, str) or ref not in missing for ref in refs)
           for refs in links.values()):
        raise ImplementationContractError("links只能补充当前缺覆盖的decision ID")
    if not isinstance(new_rules, list) or len(new_rules) > DECISION_COVERAGE_MAX_NEW_RULES:
        raise ImplementationContractError(f"单份决策覆盖补丁最多新增 {DECISION_COVERAGE_MAX_NEW_RULES} 条关联规则")
    authorized = missing.union(related_decisions)
    for rule in new_rules:
        if (not isinstance(rule, dict) or not isinstance(rule.get("id"), str)
                or rule["id"] in existing_ids or not isinstance(rule.get("decision_ids"), list)
                or not any(isinstance(ref, str) and ref in authorized for ref in rule["decision_ids"])):
            raise ImplementationContractError("新增规则必须使用独立ID并关联本轮授权的decision")
        existing_ids.add(rule["id"])
    return {**payload, "behavior_rules": [
        {**rule, "decision_ids": list(dict.fromkeys(rule["decision_ids"] + links[rule["id"]]))}
        if rule["id"] in links else rule
        for rule in previous
    ] + new_rules}


def apply_final_rule_patch(
    payload: Mapping[str, Any], patch: Mapping[str, Any], allowed_paths: list[str], missing: set[str],
) -> dict[str, Any]:
    """Apply a small mixed patch atomically against the current rule snapshot."""
    if not isinstance(patch, Mapping) or patch.keys() != {"base_sha256", "edits", "links", "new_rules"}:
        raise ImplementationContractError("合并补丁必须包含base_sha256、edits、links、new_rules")
    updated = apply_contract_patch(payload, {"base_sha256": patch["base_sha256"], "edits": patch["edits"]}, allowed_paths)
    indices = {int(path.split("/")[2]) for path in allowed_paths}
    related = [decision for index in indices for decision in payload["behavior_rules"][index]["decision_ids"]]
    coverage = {"base_sha256": contract_payload_hash(updated), "links": patch["links"], "new_rules": patch["new_rules"]}
    return apply_decision_coverage_patch(updated, coverage, missing, related_decisions=related)


def contract_patch_paths(payload: Mapping[str, Any], error: str) -> list[str]:
    """Derive a narrow field scope from current deterministic diagnostics."""
    paths = {f"/{collection}/{index}/{field}" for collection, index, field in re.findall(
        r"(behavior_rules|acceptance_cases|decisions)\[(\d+)\]\.([a-z_]+)", error
    )}
    paths.update(re.findall(r"/(?:behavior_rules|acceptance_cases|decisions)/\d+/[a-z_]+", error))
    if "超过登记预算" in error:
        return [f"/decisions/{i}/rationale" for i, row in enumerate(payload.get("decisions", ()))
                if isinstance(row, Mapping) and row.get("rationale")]
    if error.startswith("契约补丁路径校验失败"):
        return []
    strict_rule = re.search(r"规则(R\d+)的例外条件必须严格细化", error)
    if strict_rule:
        return [f"/behavior_rules/{i}/{field}" for i, row in enumerate(payload.get("behavior_rules", ()))
                if isinstance(row, Mapping) and row.get("id") == strict_rule[1] for field in ("when", "overrides")]
    ids = set(re.findall(r"(?<![A-Za-z0-9_])(?:R|D|AC)\d+(?![A-Za-z0-9_])", error))
    if not paths:
        for collection in ("behavior_rules", "acceptance_cases", "decisions"):
            for index, row in enumerate(payload.get(collection, ())):
                if isinstance(row, Mapping) and row.get("id") in ids:
                    fields = {"behavior_rules": ("when", "then", "overrides", "decision_ids"),
                              "acceptance_cases": ("rule_ids", "given", "when", "then", "decision_ids", "fixture", "checks"),
                              "decisions": ("requirement", "rationale")}[collection]
                    paths.update(f"/{collection}/{index}/{field}" for field in fields)
    return sorted(paths)


def apply_contract_patch(
    payload: Mapping[str, Any], patch: Mapping[str, Any], allowed_paths: list[str], *,
    resolve_items: Sequence[str] = (),
) -> dict[str, Any]:
    """Apply atomic, field-only edits to a hash-bound raw candidate."""
    if not isinstance(patch, Mapping) or patch.get("base_sha256") != contract_payload_hash(payload):
        raise ImplementationContractError("契约补丁base_sha256与原始候选不一致")
    edits = patch.get("edits")
    if not isinstance(edits, list) or not edits or len(edits) > 64:
        raise ImplementationContractError("契约补丁edits必须为1至64条字段修改")
    allowed = set(allowed_paths)
    seen: set[str] = set()
    rejected = []
    for edit in edits:
        if not isinstance(edit, Mapping):
            raise ImplementationContractError("契约补丁条目必须为对象")
        path = edit.get("path")
        if not isinstance(path, str):
            rejected.append({"path": path, "reason": "路径必须为字符串"})
            continue
        if path not in allowed:
            prefix = path.rsplit("/", 1)[0] + "/"
            rejected.append({"path": path, "reason": "未授权",
                             "allowed_same_row": sorted(item for item in allowed if item.startswith(prefix))})
        if path in seen:
            rejected.append({"path": path, "reason": "重复"})
        seen.add(path)
    if rejected:
        raise ImplementationContractError("契约补丁路径校验失败：" + json.dumps(rejected, ensure_ascii=False))
    result = json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    for edit in edits:
        path = edit["path"]
        if path == "/unresolved":
            previous = payload.get("unresolved")
            remaining = edit.get("value")
            if (not resolve_items or edit.get("op") != "set" or not isinstance(previous, list)
                    or not isinstance(remaining, list) or not any(other != path for other in seen)):
                raise ImplementationContractError("清理未决事项须与同一补丁中的规则修复绑定")
            removed = [item for item in previous if item not in remaining]
            if (not removed or any(item not in resolve_items for item in removed)
                    or remaining != [item for item in previous if item not in removed]):
                raise ImplementationContractError("只能移除本轮直接关联的未决事项，其他事项须原样保留")
            result["unresolved"] = remaining
            continue
        _, collection, index, field = path.split("/")
        try:
            row = result[collection][int(index)]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ImplementationContractError(f"契约补丁路径不存在：{path}") from exc
        if not isinstance(row, dict):
            raise ImplementationContractError(f"契约补丁目标不是对象：{path}")
        if edit.get("op") == "set" and "value" in edit:
            row[field] = edit["value"]
        elif edit.get("op") == "remove" and field in row:
            del row[field]
        else:
            raise ImplementationContractError(f"契约补丁op或value无效：{path}")
    if contract_payload_hash(result) == contract_payload_hash(payload):
        raise ImplementationContractError("契约补丁没有实际变化，不得重复提交同一无效修改")
    return result


def canonical_contract_json(payload: Mapping[str, Any], *, pretty: bool = True, compact_rules: bool = False) -> str:
    normalized = normalize_contract(payload)
    if normalized.get("behavior_rules"):
        for rule in normalized["behavior_rules"]:
            if compact_rules:
                if not rule["overrides"]:
                    del rule["overrides"]
            else:
                rule["when"] = [{"path": path, "predicate": predicate}
                                for path, predicate in sorted(rule["when"].items())]
        # Store expectations once. Readers derive the compatibility fields.
        normalized["acceptance_cases"] = [
            {k: v for k, v in case.items() if k not in ("then", "decision_ids", "expected_facts")}
            for case in normalized["acceptance_cases"]
        ]
    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        indent=2 if pretty else None,
        separators=None if pretty else (",", ":"),
    )


def contract_artifact_text(payload: Mapping[str, Any], *, budget: int) -> str:
    """Preserve existing hashes when possible; shrink only equivalent JSON representation."""
    standard = canonical_contract_json(payload, pretty=False) + "\n"
    if not budget or len(standard) <= min(IMPLEMENTATION_CONTRACT_TARGET_CHARS, budget):
        return standard
    compact = canonical_contract_json(payload, pretty=False, compact_rules=True) + "\n"
    if len(compact) <= budget:
        if normalize_contract(strict_json_loads(compact)) != normalize_contract(payload):
            raise ImplementationContractError("紧凑契约往返校验未保留原语义")
        return compact
    raise ImplementationContractError(
        f"紧凑契约超过登记预算：{len(compact)}>{budget}字符（常规表示{len(standard)}）；"
        "已消除可无损压缩的规则表示。只精简确实可省略的说明，保留全部decision/AC及输入识别规则。"
    )


def contract_sha256(payload: Mapping[str, Any]) -> str:
    encoded = canonical_contract_json(payload, pretty=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

