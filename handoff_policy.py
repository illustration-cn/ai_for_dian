"""Role boundaries and handoff contracts for the fixed T0-T4 topologies.

This module changes prompts only.  It must never add roles, nodes, edges, or a
new scheduling mode; those remain exclusively defined by ``agent_system``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from policy_registry import HANDOFF_POLICY_VERSION


_FILE_ARTIFACT_PROFILES = frozenset(
    {
        "executable_code",
        "shared_code_artifact",
        "software_project_delivery",
        "plot_artifact",
    }
)


def _render_completeness_rules(delivery_profiles: Sequence[str]) -> str:
    """Render semantic completeness requirements without imposing prose layout."""

    profiles = set(delivery_profiles)
    rules = [
        "交接限制的是信息完整性，不限制固定标题、字段顺序或措辞。只要语义可识别，允许使用自然语言、表格或结构化数据。",
        "每次交接都要让下游识别：实际交付内容、对应需求/功能、完成或阻断状态、事实或验证依据、"
        "未解决项，以及下游下一步动作。不得只写‘已完成’、计划、占位符或字段清单。",
    ]
    if profiles & _FILE_ARTIFACT_PROFILES:
        rules.append(
            "本题要求文件或可执行产物：必须给出下游可读取的真实路径和稳定产物身份；每次修改后"
            "报告同一路径的新SHA-256，测试/评审必须引用其实际读取的路径与哈希。涉及执行时还要给出"
            "实际命令、结果或退出状态，禁止另建平行副本冒充同一产物。"
        )
    else:
        rules.append(
            "本题未识别为文件交付任务：正文、分析、方案或结论可直接内联交接；不得仅因交接格式而"
            "强制创建文件，也不得要求无意义的路径、版本、哈希或执行命令。"
        )
    if "feedback_revision_loop" in profiles:
        rules.append(
            "反馈闭环必须保留初始产物和首次测试；首次测试发现问题时，继续保留修正内容和复测结论。"
            "若题目是条件式修正且首次测试真实全部通过，必须明确给出测试证据和‘无需修正’，不得伪造失败。"
        )
    if "structured_json" in profiles:
        rules.append(
            "机器可读JSON报告属于正式审计产物，必须登记真实文件并可解析；它不自动证明程序产生了实际JSON输出。"
        )
    if "executed_json_example" in profiles:
        rules.append(
            "实际JSON输出示例必须来自已登记源码的一次成功执行，并以完整、可解析、无注释或省略号的"
            "独立JSON代码块交接；不得用审计报告或推测值替代。"
        )
    if "plot_artifact" in profiles:
        rules.append("图表是本题交付物的一部分，必须给出真实非空图片文件及可核对的读图结论。")
    if "data_comparison" in profiles:
        rules.append("数据比较必须说明可比条件、证据边界，并区分有数据支持、仅相关和无法确认的结论。")
    return "\n".join(f"- {rule}" for rule in rules)


def render_manager_alias_bindings(
    assignments: Sequence[Mapping[str, Any]],
    *,
    unmatched_requirement_ids: Sequence[str] = (),
    logical_deliverables: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Render the authoritative alias roster visible only to a T4 Manager."""

    lines = [
        "【T4功能别名权威绑定表】",
        "下列绑定由程序在拓扑运行前完成，不是Manager自行分派的独立子任务，"
        "也不改变节点、边或固定角色。Manager必须把对应产物交给绑定Agent追踪，"
        "不得改派给其他Agent，不得由自己补写；Tester/Reviewer可以验证，但不能替代产出者。",
        "需求分析等文本型别名必须由绑定Agent直接在回复中交付自包含正文；除非原题明确要求文件，"
        "Manager不得额外要求其读取工作区、调用工具、创建文件或提供路径与SHA-256。",
    ]
    for item in assignments:
        lines.append(
            "- "
            f"requirement_id={item.get('requirement_id')}；"
            f"功能别名={item.get('functional_alias')}；"
            f"固定角色={item.get('fixed_role')}；"
            f"绑定Agent={item.get('agent_id')}"
        )
    if unmatched_requirement_ids:
        lines.append(
            "- 未匹配需求=" + "、".join(str(value) for value in unmatched_requirement_ids)
            + "；这些需求必须标记为阻断，禁止临时改派或伪造完成。"
        )
    if logical_deliverables:
        lines.append("【逻辑交付清单（不预设领域目录）】")
        for item in logical_deliverables:
            explicit_path = item.get("explicit_path") or "由首次成功写入登记"
            dependencies = ",".join(str(value) for value in item.get("depends_on", [])) or "无"
            lines.append(
                f"- logical_id={item.get('logical_id')}；kind={item.get('kind')}；"
                f"owner={item.get('owner')}；path={explicit_path}；"
                f"path_policy={item.get('path_policy')}；depends_on={dependencies}"
            )
        lines.append(
            "Manager只核对逻辑产物到真实path/artifact_id/SHA-256的映射；不得为未指定路径的产物"
            "臆造领域目录，也不得把一个题目的模块树复制给另一题。kind 为 source_code、json_report "
            "或 fixture 的项目只有在 register_artifact 成功，或工具返回 automatic_bindings 明确显示程序"
            "已按责任人唯一写入规则自动绑定后，才算登记完成。"
        )
        lines.append(
            "kind 为 verification_evidence、repeatability_evidence 等 evidence_only 项只在交接和执行记录中"
            "引用，不调用 register_artifact，也不计入缺失文件登记。"
        )
    lines.append(
        "每轮覆盖矩阵必须使用上述requirement_id，并分别记录：绑定Agent、收到的实际产物、"
        "验证状态、缺口和下一轮关闭条件。"
    )
    return "\n".join(lines)


def render_shared_software_contract(
    *,
    topology_id: str,
    role: str,
    functional_alias_key: str | None,
    logical_deliverables: Sequence[Mapping[str, Any]] = (),
    round_index: int = 1,
    total_rounds: int = 1,
) -> str:
    """Define one shared artifact chain for software-project delivery tasks."""

    if topology_id.upper() != "T4":
        return ""
    alias_key = str(functional_alias_key or "")
    lines = [
        "【T4通用共享制品契约】",
        "所有Agent的 run_python 使用同一轨迹工作区。程序只规定逻辑产物及证据关系，不预设"
        "诊断、实验、迁移或其他领域的目录树。题干明确给出的文件名优先且必须保持；未指定路径时，"
        "由负责实现的Agent首次成功写入并调用 register_artifact(logical_id, path) 登记；工具返回"
        "path、artifact_id 与 SHA-256，此后该逻辑"
        "产物只能沿同一路径修订，禁止另建平行替代实现。",
        "正式源码、JSON报告和夹具不得放在 tmp、temp、selftest、probe、scratch 或 reviewer_evidence "
        "等临时目录；这些目录中的文件只能作为过程证据，不能登记为正式交付物。",
        "源码、JSON、配置和说明文件优先用 write_text_file 写入；长文件可 overwrite 后分块 append，"
        "最后一块源码必须显式带 logical_id 写入并登记；程序绝不会根据第一个.py猜测主源码。"
        "禁止再把长源码嵌套进 run_python 的 code JSON 参数。若旧绑定的 registration_mode 以 automatic_"
        "开头，责任角色可用显式 logical_id 纠正一次，旧绑定会进入 superseded_bindings 审计记录。",
        "verification_evidence、repeatability_evidence 等 evidence_only 项只需在正文中引用真实执行记录，"
        "不得调用 register_artifact；登记工具拒绝此类调用属于正确行为，不是阻断。",
        "Tester/Reviewer必须先用 inspect_artifacts 取得当前路径和哈希，再验证同一版本；Manager只做"
        "映射核对、缺陷转发和最终整合，不得凭空补写专业源码。真实入口、报告和夹具路径以登记结果"
        "为准，不得套用其他题目的固定模块名。",
        "源码落盘后，交接只报告 logical_id、真实路径、SHA-256、差异、实际命令、退出码和关键输出；"
        "不得用聊天正文、计划、推演结果或其他目录中的副本冒充已验证产物。",
    ]
    if logical_deliverables:
        lines.append("本题逻辑交付清单：")
        for item in logical_deliverables:
            dependencies = ",".join(str(value) for value in item.get("depends_on", [])) or "无"
            lines.append(
                f"- logical_id={item.get('logical_id')}；kind={item.get('kind')}；"
                f"owner={item.get('owner')}；explicit_path={item.get('explicit_path') or '未指定'}；"
                f"path_policy={item.get('path_policy')}；depends_on={dependencies}；"
                f"size_budget_chars={item.get('size_budget_chars') or '未限制'}"
            )
            contract = item.get("component_contract")
            if isinstance(contract, Mapping):
                lines.append(
                    "  组件契约："
                    f"family={contract.get('family')}；entrypoint={contract.get('entrypoint')}；"
                    f"scope={contract.get('scope')}；input={contract.get('input')}；"
                    f"output={contract.get('output')}；read_only={contract.get('read_only')}"
                    f"；size_budget_chars={contract.get('size_budget_chars') or '未限制'}"
                )
    ownership = {
        "environment_diagnosis": (
            "你只负责环境诊断及其证据；逻辑清单分配 environment_diagnosis_component 时，必须按其"
            "组件契约创建、登记并自测该组件；否则只交付诊断正文。不得规定或改写主源码及其他组件。"
        ),
        "dependency_diagnosis": (
            "你只负责依赖诊断及其证据；逻辑清单分配 dependency_diagnosis_component 时，必须按其"
            "组件契约创建、登记并自测该组件；否则只交付诊断正文。不得另建项目副本。"
        ),
        "code_diagnosis": (
            "你只负责代码诊断产物及其证据；逻辑清单分配 code_diagnosis_component 时，必须按其"
            "组件契约创建、登记并自测该组件；不得以通用评审身份越界重写其他组件。"
        ),
        "summary": (
            "你作为Manager仍只负责协调和汇总；summary别名只授权你把已有真实产物整合为题目要求的"
            "报告，并登记其实际路径。不得替其他别名编写缺失源码；任一必需产物缺失或执行失败时"
            "必须保持阻断状态。"
        ),
    }.get(alias_key)
    if ownership:
        lines.append(ownership)
    elif role == "developer":
        lines.append(
            "Developer负责未绑定给专业别名的主源码、入口、公共契约、夹具和包结构；首次成功写入后"
            "登记逻辑产物映射。若 primary_source 声明 depends_on，必须先从 inspect_artifacts 读取这些"
            "组件的真实路径和哈希，再由入口实际加载并调用它们；不得复制、内联或重写其他别名的专业产物。"
        )
    elif role == "planner":
        lines.append("Planner只维护需求—路径—验收矩阵，不创建源码替代版本。")
    if round_index >= total_rounds:
        if role == "manager" and alias_key == "summary":
            lines.append(
                "这是最后收口轮：先从逻辑交付清单与 inspect_artifacts 的 logical_artifact_bindings "
                "找到实际登记的唯一入口和JSON"
                "报告，不得猜路径；必须实际运行入口并取得退出码，再用标准JSON解析器解析实际报告。"
                "若机器可读报告尚未登记，必须将正式报告写到非临时路径并调用 register_artifact 登记；"
                "只有执行成功、JSON可解析、必需字段齐全且受保护目标哈希符合题意时才能宣布完成。"
                "不得再写‘后续执行’、‘修复后执行’或预期结果。"
            )
        elif role == "developer":
            lines.append(
                "这是最后修复轮：读取Manager上一轮缺陷清单，只修改公共契约、入口和包结构；"
                "完成后必须执行编译/导入检查并把实际结果交回Manager。"
            )
        elif alias_key:
            lines.append(
                "这是最后自测轮：读取Manager上一轮针对本逻辑产物的缺陷，只修改自己已登记的路径，"
                "先用 inspect_artifacts 确认当前哈希，再用 run_python 检查组件和已登记入口；发现缺失、"
                "不可导入或契约不完整时，必须由你在本轮自行写回同一路径并完成模块级测试。不得把源码、补丁或待办事项"
                "转交Manager、Developer或其他Agent代为落盘；必须报告真实命令、退出码和修改后路径。"
                "禁止再提供计划或未落盘补丁。"
            )
    else:
        lines.append(
            f"当前为第{round_index}/{total_rounds}轮；优先关闭Manager上一轮列出的缺陷，"
            "并为下一轮提供可直接执行的同一路径产物。"
        )
    return "\n".join(lines)


def render_handoff_contract(
    topology_id: str,
    role: str,
    *,
    round_index: int,
    incoming: Sequence[str] = (),
    outgoing: Sequence[str] = (),
    has_functional_alias: bool = False,
    delivery_profiles: Sequence[str] = (),
) -> str:
    """Return a topology-aware contract without altering graph structure."""

    topology = topology_id.upper()
    incoming_text = "、".join(incoming) if incoming else "无"
    outgoing_text = "、".join(outgoing) if outgoing else "无"
    common = (
        f"【角色边界与交接契约 v{HANDOFF_POLICY_VERSION}】\n"
        f"拓扑={topology}，固定角色={role}，当前轮次={round_index}；"
        f"直接上游={incoming_text}；直接下游={outgoing_text}。\n"
        "不得替代其他专业角色完成其职责，也不得声称未收到、未读取或未执行的产物已经完成。\n"
        "【信息完整性要求】\n"
        f"{_render_completeness_rules(delivery_profiles)}"
    )
    alias = (
        "你已绑定功能别名：该绑定授权并要求你完整交付别名对应产物；固定角色决定完成方法、"
        "证据标准和质量边界，不能作为拒绝该产物的理由。不要扩写其他别名的完整产物。"
        if has_functional_alias
        else "你未绑定功能别名：只做固定角色范围内的必要支持、核验或缺项检查，避免重写整道题。"
    )
    feedback_phase = ""
    if "feedback_revision_loop" in set(delivery_profiles):
        if round_index <= 1:
            feedback_phase = (
                "\n【反馈阶段】当前阶段优先形成可运行初版和可执行首测条件；"
                "不得提前声称已经修正或复测。"
            )
        elif round_index == 2:
            feedback_phase = (
                "\n【反馈阶段】当前阶段必须实际执行首次测试/评审；发现问题后修改同一产物并记录差异。"
                "若条件式任务全部通过，记录证据并明确无需修改。"
            )
        else:
            feedback_phase = (
                "\n【反馈阶段】当前阶段必须针对修正版执行复测并关闭缺陷；"
                "若上一阶段有证据表明无需修改，则复核该结论并如实收口。"
            )

    if topology == "T0":
        specific = (
            "T0没有角色间交接。你独立负责从需求、产物到验证的完整闭环，"
            "最终直接交付用户可用结果。"
        )
    elif topology == "T1":
        if role == "integrator":
            specific = (
                "T1为并行上游向Integrator单向汇聚。逐一登记Planner、Developer、Tester的独立产物，"
                "按验收项做覆盖矩阵后整合；不得虚构三个并行角色之间发生过交接或把测试计划写成"
                "对Developer产物的实测。冲突无法裁决时保留冲突和证据边界。"
            )
        else:
            specific = (
                "T1的Planner、Developer、Tester彼此并行且不可读取同层角色输出。"
                "向Integrator提交自包含产物；Tester只能验证自己实际取得的资产或夹具，"
                "不得声称测试了并行Developer尚未交给它的实现。"
            )
    elif topology == "T2":
        specific = (
            "T2为Planner→Researcher→Developer→Tester→Integrator的严格流水线。"
            "你只从直接上游接收，但交付时必须携带后续仍需要的需求编号、来源、交付内容或产物身份、"
            "验证状态和未决项，避免信息在逐级传递中丢失。下游不得静默改写上游事实。"
        )
        if role == "tester":
            specific += "Tester还必须把关键上游产物随测试结果一并传给Integrator，因为Integrator只直接接收Tester。"
    elif topology == "T3":
        specific = (
            "T3为多轮双向稀疏协作，只能读取上一轮相邻节点结果。逐条回应收到的反馈，"
            "使用稳定的需求/缺陷编号；若本题确需修改文件，报告同一路径的前后版本和差异；"
            "若要求邻居复核，明确复核对象、方法与通过条件。T3没有Integrator，最后一轮各角色"
            "仍须分别保留自己的最终产物和证据，不能假设另一个角色会代为补全。"
        )
    elif topology == "T4":
        if role == "manager":
            specific = (
                "T4中Manager只协调，不代替专业角色写研究正文、代码或测试结论。初始分派为每项必答项"
                "给出责任角色、输入、预期产物、适合题型的交付形态和验收条件；收到工作节点结果后建立覆盖矩阵与"
                "产物清单，选择唯一集成版本，并把缺陷按目标角色、产物标识、修改要求、复验条件"
                "明确转发到下一轮。只有全部必答项已有可定位产物且阻断问题已关闭时才能给出完成决定；"
                "否则必须标记未完成，不能亲自补写来掩盖缺口。"
            )
        else:
            specific = (
                "T4工作节点只与Manager通信。围绕Manager分派和本角色边界交付完整产物；"
                "同伴不会直接看到你的文字，因此必须向Manager写清可直接整合的正文或本题确需的共享产物身份、"
                "证据、需要转交的目标角色和验收请求。使用共享文件时不得另起不相干替代版本；"
                "测试或评审必须指明实际检查的文件身份。"
            )
    else:
        raise ValueError(f"未知拓扑：{topology_id}")
    return common + "\n" + alias + feedback_phase + "\n" + specific
