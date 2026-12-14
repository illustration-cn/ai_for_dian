from __future__ import annotations

import html
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path


OUTPUT = Path(__file__).resolve().parent / "ai_for_dian组会汇报_拓扑限制优化与后续计划_20261204.docx"


def esc(value: str) -> str:
    return html.escape(value, quote=False)


def run(text: str, *, bold: bool = False, size: int = 24) -> str:
    bold_xml = "<w:b/><w:bCs/>" if bold else ""
    return (
        "<w:r><w:rPr>"
        '<w:rFonts w:ascii="SimSun" w:hAnsi="SimSun" w:eastAsia="宋体" w:cs="SimSun"/>'
        f"{bold_xml}<w:sz w:val=\"{size}\"/><w:szCs w:val=\"{size}\"/>"
        '<w:lang w:val="zh-CN" w:eastAsia="zh-CN"/>'
        f"</w:rPr><w:t xml:space=\"preserve\">{esc(text)}</w:t></w:r>"
    )


def paragraph(
    text: str,
    *,
    kind: str = "body",
    bold: bool = False,
    size: int = 24,
    keep_next: bool = False,
) -> str:
    if kind == "title":
        ppr = '<w:jc w:val="center"/><w:spacing w:after="240" w:line="360" w:lineRule="auto"/>'
    elif kind == "subtitle":
        ppr = '<w:jc w:val="center"/><w:spacing w:after="120" w:line="360" w:lineRule="auto"/>'
    elif kind == "heading1":
        ppr = (
            '<w:spacing w:before="240" w:after="120" w:line="360" w:lineRule="auto"/>'
            '<w:keepNext/><w:outlineLvl w:val="0"/>'
        )
    elif kind == "heading2":
        ppr = (
            '<w:spacing w:before="120" w:after="60" w:line="360" w:lineRule="auto"/>'
            '<w:keepNext/><w:outlineLvl w:val="1"/>'
        )
    elif kind == "bullet":
        ppr = (
            '<w:jc w:val="both"/><w:ind w:left="480" w:hanging="360"/>'
            '<w:spacing w:after="60" w:line="360" w:lineRule="auto"/>'
        )
    else:
        ppr = (
            '<w:jc w:val="both"/><w:ind w:firstLineChars="200"/>'
            '<w:spacing w:after="80" w:line="360" w:lineRule="auto"/>'
        )
    if keep_next and "<w:keepNext/>" not in ppr:
        ppr += "<w:keepNext/>"
    return f"<w:p><w:pPr>{ppr}</w:pPr>{run(text, bold=bold, size=size)}</w:p>"


def build_document() -> str:
    parts: list[str] = []
    parts.append(paragraph("ai_for_dian 多 Agent 拓扑限制、优化与实验计划", kind="title", bold=True, size=36))
    parts.append(paragraph("——工程训练组会阶段汇报", kind="subtitle", size=24))
    parts.append(paragraph("汇报日期：2026 年 12 月 4 日", kind="subtitle", size=24))

    parts.append(paragraph("一、项目目标与拓扑设置", kind="heading1", bold=True, size=28))
    parts.append(
        paragraph(
            "ai_for_dian 以 AdaRubrics 为评价内核，研究目标不是微调大模型权重，而是让同一道任务在不同 Agent 组织方式下完成，利用任务自适应 Rubric、交付硬门槛和 Token 成本进行比较，最终选择质量合格、结果稳定且成本较低的拓扑。当前执行模型和 Judge 均为 deepseek-flash，关闭 thinking，候选网络固定为 T0—T4。"
        )
    )
    parts.append(
        paragraph(
            "五种网络分别为：T0 单 Generalist；T1 由 Planner、Developer、Tester 并行工作，再交给 Integrator；T2 采用 Planner—Researcher—Developer—Tester—Integrator 顺序流水线；T3 允许 Planner、Developer、Tester、Reviewer 进行稀疏循环反馈；T4 由 Manager 统一协调 Planner、Researcher、Developer、Tester、Reviewer。拓扑的节点、连边和调度方式保持固定，实验只比较组织结构，不为某一道题临时增删角色。"
        )
    )

    parts.append(paragraph("二、为保证拓扑真正完成问题设置的限制", kind="heading1", bold=True, size=28))
    restrictions = [
        (
            "1. 固定拓扑与固定角色边界",
            "所有题目只能使用既定 T0—T4，不允许为某题创建新角色、修改连边或把 Manager、Integrator 变成万能执行者。Planner 负责需求与分解，Researcher 负责证据，Developer 负责实现，Tester 负责实际执行，Reviewer 负责审查，Integrator 只整合真实上游产物，Manager 只协调和收口。这样可以避免拓扑比较被逐题定制破坏，也能追踪失败究竟来自结构还是执行。",
        ),
        (
            "2. 功能别名兼容性限制",
            "题目中的需求分析、环境诊断、代码实现、测试、评审、总结等功能通过全局规则映射到已有角色，不能建立逐题映射，也不把功能拆成额外独立任务。多个功能必须一对一落到相容的不同 Agent；拓扑承载不了全部功能时仍记录执行和评分，但资格硬门槛置零。T0 对真实多 Agent 题必然不合格；要求修改—复测闭环的题目只有具备循环或 Manager 复派能力的 T3/T4 结构可能通过。",
        ),
        (
            "3. 角色级工具权限限制",
            "角色名称本身不代表拥有全部工具。Researcher 可检索网页和证据；Developer、Tester 只能在本次工作区内写入、读取和执行；Reviewer 以只读检查为主；Manager、Integrator 只拥有受控产物管理工具，不能替代组件 owner。Python 工具禁止联网、启动子进程和越界写入；网页工具只能访问题目出现或白名单允许的域名。工具调用、输入、输出、成功状态和耗时全部进入轨迹。",
        ),
        (
            "4. 输入只读与输出唯一目录限制",
            "data、任务 assets 和 context:// 全部只读。所有源码、JSON、测试夹具、说明和临时输出只能写入本次 attempt 的 workspace/deliverables，不能把运行结果写回任务数据。每个 task/topology/repeat 最多保留最近 6 个真实 attempt，并在删除最旧目录前校验路径边界。这一限制解决了早期实验污染 data、产物散落和不同运行相互覆盖的问题。",
        ),
        (
            "5. 产物所有者、路径与哈希限制",
            "系统按题意识别源码、共享项目、JSON 报告、验证夹具和证据等逻辑交付物，为每项规定唯一 owner、允许路径、依赖和大小预算。组件只能由绑定角色正式登记；正式源码不会因为存在文件就自动登记。登记后记录 SHA-256，文件一旦被修改，旧测试证据立即失效，Tester 必须针对当前最终哈希重新执行。这样防止不同 Agent 各写一份互不一致的文件，也防止用旧版本测试结果证明新版本可用。",
        ),
        (
            "6. 实际执行证据限制",
            "最终文字中的“已运行”“已通过”不算证据。代码任务必须真实导入或调用正式入口，对返回值执行行为断言，并记录路径、当前哈希、命令、标准输出、错误输出和退出码。诊断型入口由确定性 verify_registered_entrypoint 检查返回 list[dict]、必需字段、优先级、诊断类别覆盖和项目只读性。单纯查看源码、编译成功或打印文件内容不能替代行为验证。",
        ),
        (
            "7. 反馈闭环与交接限制",
            "需要反馈修正的任务必须保留初始产物、首次测试或评审、具体问题、同一正式文件上的修正以及修正版复测；若首次测试无问题，也要有真实证据说明无需修改。角色交接必须说明实际交付、需求对应关系、路径、哈希、执行结果、未解决项和下一步，计划、占位符或未来承诺不能当作完成。T4 中 Manager 只能转发和复派，不能替代缺失的专业角色证据。",
        ),
        (
            "8. Finalizer 与评分资格限制",
            "所有拓扑使用同一 Finalizer，且 Finalizer 只能整理真实 Agent 输出和已登记产物，不能补造执行、协作或文件。交付门槛分为 existence、execution、presentation 三层。正式评分使用 5 个中文动态维度，640 项审计后的必答项必须各映射一次；最终答案总分需达到 4.0，且每个维度不得低于 4.0。多 Agent 结构、功能别名证据、上下文读取和交付验证作为独立硬门槛，质量分高也不能掩盖关键交付缺失。",
        ),
    ]
    for heading, body in restrictions:
        parts.append(paragraph(heading, kind="heading2", bold=True, size=24))
        parts.append(paragraph(body))

    parts.append(paragraph("三、围绕完成率、稳定性与成本进行的优化", kind="heading1", bold=True, size=28))
    optimizations = [
        (
            "1. 上下文确定性预加载",
            "所有 required_context_files 在第一次付费请求前一次性只读加载，记录大小、SHA-256 和 bundle 指纹，再注入每个 Agent。该优化避免模型漏读材料，也避免不同拓扑因读取顺序或工具波动获得不同输入；上下文变化会使旧缓存自动失效。",
        ),
        (
            "2. T4 软件任务分阶段收口",
            "T4 不再让所有角色自由写文件，而是依次完成组件 owner 交付、Developer 集成公共入口、测试夹具、Tester/Reviewer 验证和 Manager 确定性收口。预算紧张时优先保住 primary_source；统一入口验证通过后才允许生成机器可读报告，减少“辅助文件很多但核心程序缺失”的情况。",
        ),
        (
            "3. 定向恢复与局部修补",
            "缺少组件登记、当前哈希执行证据或别名交付时，运行器根据失败类型向对应 owner 发起恢复轮；Developer 可进行有边界的精确文本替换，之后必须重新登记、重测。工具写入采用原子操作，语法错误、JSON 无效、越权路径或大小超限时回滚，避免一次修补破坏已有正式产物。",
        ),
        (
            "4. 长轨迹和 Judge 稳定性优化",
            "长轨迹按固定步数分块送给 Judge，但每块都看到同一最终答案；轨迹过程分和最终答案分分别保存。结构化响应出现截断、裸键、漏逗号或尾逗号时，先进行不改变字段语义的确定性窄修复，再把解析错误反馈给 Judge 重试。该机制已经覆盖 Q141、Q147 早期出现过的 JSON 解析问题。",
        ),
        (
            "5. 策略快照、缓存与断点续跑",
            "policy_registry 集中管理工具、角色、别名、交接、交付、Finalizer、Rubric、评价、上下文和自适应版本，生成不可变快照及 SHA-256。manifest、raw、evaluation 和汇总保存完整指纹；任务、模型、工具、上下文或策略变化时旧结果会归档而不是静默复用。同一实验中断后可从已完成 raw 继续，降低长批次失败带来的重复费用。",
        ),
        (
            "6. 离线测试与确定性验证",
            "目前有 119 项离线测试，覆盖固定拓扑快照、角色工具权限、上下文只读、唯一输出目录、产物 owner/path/hash、T4 恢复、入口实际调用、Finalizer、Judge JSON 修复、救援 4/5 状态等。最近一次完整运行全部通过，使付费实验前能够先排除大部分确定性代码错误。",
        ),
    ]
    for heading, body in optimizations:
        parts.append(paragraph(heading, kind="heading2", bold=True, size=24))
        parts.append(paragraph(body))

    parts.append(paragraph("四、Token 消耗、上下文与三阶段节省策略", kind="heading1", bold=True, size=28))
    token_notes = [
        "（1）当前消耗：新八题正式目录现有 18 条 raw，记录的拓扑执行与 Finalizer 合计为 7,001,929 Token、586 次模型请求和 517 次工具调用。其中拓扑执行 6,684,293 Token，约占 95.5%；Finalizer 为 317,636 Token，约占 4.5%；废弃基础设施重跑为 0。分题看，Q141 为 2,422,152，Q142 为 3,264,035，尚未完成的 Q143 为 1,315,742。evaluation 没有单独保存 Judge 的实际用量，因此 700 万只代表已落盘的执行与整理成本，完整付费量还应加上 Judge 评分 Token。",
        "（2）Token 的用途：拓扑执行部分用于完整题目和角色约束、Agent 之间的交接、工具调用及结果、代码或 JSON 产物生成、测试与恢复轮；Finalizer 用于把不同拓扑的真实输出、登记清单和执行证据整理成统一最终答案；Judge 另行读取批准后的 Rubric、分块轨迹和最终答案，生成逐维评分。对应产物包括 raw 轨迹、deliverables 下的正式文件、哈希和登记记录、evaluation 评分，以及实验完成后的 summary、topology_summary、selected_topologies 和 DPO 偏好数据。当前八题批次尚未完成，所以后三类全局汇总文件还没有生成。",
        "（3）是否引用了不必要的上下文：Q141—Q148 的 tasks.jsonl 均未声明 assets 或 required_context_files；当前 18 条 raw 中带文件的 context bundle 数量为 0，teaminfo 使用次数也为 0，因此没有把 data 中其他题目的文件、旧实验产物或无关 teaminfo 注入本批次。每次请求仍必须包含完成任务所需的原题、当前角色和交付契约、可用工具说明、必要的上游交接和本轮工具结果；Judge 分块时重复提供同一最终答案，是为了让每段轨迹按同一用户可见结果评分。这些属于必要上下文。仍可优化的是过长工具输出、重复交接以及确定性不合格拓扑的重复运行，而不是删减题目或交付合同。",
        "（4）三阶段策略为什么节省 Token：若八题的五种拓扑全部固定运行三次，需要 8×5×3=120 条拓扑轨迹。当前策略第一阶段先让 T0—T4 各运行一次，第二阶段只保留首次达标、成本接近、阈值附近或仍有希望的拓扑，第三阶段再复测通过不一致或成本难区分的候选。理论最低为 8×5=40 条，再加少量候选复测；只有累计 3/3 通过的拓扑才能 selected。Q141、Q142 实际各运行 7 条而不是 15 条，说明框架已经减少了全量重复，但两题后两轮错误选择已被结构硬门槛淘汰的 T0，节省效果被部分抵消。",
        "（5）三阶段策略的后续优化：候选筛选必须在质量分之外读取资格硬门槛。出现 multi_agent_topology_required、functional_alias_incompatible_topology 或 feedback_loop_topology_incompatible 的拓扑，只保留第一阶段审计记录，不应进入第二、三阶段；所有拓扑资格分均为 0 时应直接停止并输出 no_qualified_topology。这样既保留 T0—T4 的公平首轮比较，又避免明知不可能合格的额外付费。历史候选的 5 次至少 4 次稳定性救援仍保持独立，不与三阶段选择混用。",
    ]
    for item in token_notes:
        parts.append(paragraph(item, kind="bullet"))

    parts.append(paragraph("五、当前进度与现存问题", kind="heading1", bold=True, size=28))
    parts.append(
        paragraph(
            "这里的“训练进度”指多次推理、评分和拓扑选择，不涉及更新模型权重。当前任务集共有 148 题，其中 18 题要求真实多 Agent 协作，18 题带外部上下文。"
        )
    )
    progress = [
        "（1）历史进度：原 140 题的基线选出 122 题，后续救援再选出 13 题，历史策略下累计 135 题已有拓扑结论。Q073、Q088、Q138 因视觉交付暂缓，Q100 暂不处理，Q074/T4 的稳定性尚未收口。",
        "（2）新增八题：Q141—Q148 已进入正式任务集，当前策略的 5 维 Rubric 已重新生成、人工审核并全部 approved。正式目录为 current-adaptive-q141-q148-20261203-122034555。",
        "（3）最新运行：Q141、Q142 已完成第一阶段和三阶段流程，但所有拓扑均触发协作或交付硬门槛，结论均为 no_qualified_topology，尚未得到候选拓扑。Q143 已生成 T0—T3 的首轮 raw，T4 尚未完成，也没有 evaluation。Q144—Q148 尚未开始当前策略实验。",
        "（4）运行状态：截至 2026 年 12 月 4 日没有活动 Python 实验进程；新八题目录共有 18 条 raw、2 份 evaluation，尚未生成全局 summary 和 selected_topologies.csv。",
        "（5）问题一——候选回退低效：Q141、Q142 在五个拓扑资格分均为 0 时，自适应回退仍选择 T0 运行 r1、r2；但 T0 对多 Agent 题已被结构硬门槛确定淘汰，因此这两次复测没有成为候选的可能，造成额外付费。",
        "（6）问题二——严格交付下的稳定性不足：Q141 的兼容拓扑 T2/T4、Q142 的 T3/T4 也因交付门槛失败，说明功能别名可承载并不等于真实产物、当前哈希执行证据和反馈闭环能够稳定完成，需要进一步区分模型执行波动与门槛/状态传播问题。",
        "（7）问题三——实验尚未连续收口：Q143 在 T4 前停止，当前没有进程。继续批量运行前应先修复自适应回退，否则后续题目仍可能重复消耗在确定性不合格拓扑上。",
    ]
    for item in progress:
        parts.append(paragraph(item, kind="bullet"))

    parts.append(paragraph("六、下一步任务计划", kind="heading1", bold=True, size=28))
    next_steps = [
        "（1）优先修复自适应候选筛选：第二、三阶段必须排除 multi_agent_topology_required、functional_alias_incompatible_topology、feedback_loop_topology_incompatible 等确定性结构失败，若全部候选资格分为 0，应停止无效复测并输出明确失败原因。",
        "（2）只读对比 Q141、Q142 各拓扑 raw：按 existence、execution、presentation 三层统计失败，重点检查兼容拓扑的 owner 登记、最终哈希执行、机器 JSON、反馈闭环和 Finalizer 展示，判断是提示词波动、阶段预算、恢复轮还是工具状态传播导致。",
        "（3）通用修复后运行 119 项离线测试并升级相应策略指纹；不要对 Q141/Q142 写题号特判，也不要混用旧 raw。",
        "（4）在同一八题实验目标下，先完成 Q143/T4 和正式评分，再依次推进 Q144—Q148。每题完成后立即核对阶段候选、资格失败原因、交付清单和 Token，避免问题积累到批次末尾。",
        "（5）三阶段后得到 selected 或带明确候选集合的 oracle_uncertain 才算该题获得候选拓扑。仍为 no_qualified_topology 的题目，先做通用交付修复；只有已有合理候选但稳定性不足时，才进入独立的 5 次至少 4 次通过救援。",
        "（6）新增八题收口后，再单独处理 Q074 的 T4 稳定性；视觉交付 Q073、Q088、Q138 和暂缓任务 Q100 继续保持现状，不混入当前主线。",
    ]
    for item in next_steps:
        parts.append(paragraph(item, kind="bullet"))

    parts.append(paragraph("七、阶段性结论", kind="heading1", bold=True, size=28))
    parts.append(
        paragraph(
            "当前拓扑系统的核心思路是：结构固定、角色不越权、输入只读、输出唯一、产物有 owner 和哈希、测试必须针对最终版本、Finalizer 不补造事实、评分之后还有资格硬门槛。在此基础上，通过上下文预加载、T4 分阶段交付、定向恢复、长轨迹分块、JSON 修复、三阶段选择和断点缓存提高完成率并控制成本。框架能力已经基本完成，当前主线应从继续增加规则转向两项收口工作：先消除确定性不合格拓扑的无效复测，再提升兼容拓扑在严格交付门槛下的稳定完成率。"
        )
    )

    body = "".join(parts)
    sect = (
        "<w:sectPr>"
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
        'w:header="720" w:footer="720" w:gutter="0"/>'
        '<w:cols w:space="425"/><w:docGrid w:type="lines" w:linePitch="312"/>'
        "</w:sectPr>"
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<w:body>{body}{sect}</w:body></w:document>"
    )


def styles_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault><w:rPr>
      <w:rFonts w:ascii="SimSun" w:hAnsi="SimSun" w:eastAsia="宋体" w:cs="SimSun"/>
      <w:sz w:val="24"/><w:szCs w:val="24"/><w:lang w:val="zh-CN" w:eastAsia="zh-CN"/>
    </w:rPr></w:rPrDefault>
    <w:pPrDefault><w:pPr><w:spacing w:line="360" w:lineRule="auto"/></w:pPr></w:pPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/><w:qFormat/>
    <w:pPr><w:jc w:val="both"/><w:spacing w:line="360" w:lineRule="auto"/></w:pPr>
    <w:rPr><w:rFonts w:ascii="SimSun" w:hAnsi="SimSun" w:eastAsia="宋体"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>
  </w:style>
</w:styles>"""


def write_docx() -> None:
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""
    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""
    doc_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>
</Relationships>"""
    settings = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:zoom w:percent="100"/><w:defaultTabStop w:val="420"/><w:characterSpacingControl w:val="doNotCompress"/>
</w:settings>"""
    core = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>ai_for_dian 多 Agent 拓扑限制、优化与实验计划</dc:title><dc:subject>工程训练组会汇报</dc:subject>
  <dc:creator>ai_for_dian 项目组</dc:creator><cp:lastModifiedBy>Codex</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">2026-12-04T00:00:00Z</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">2026-12-04T00:00:00Z</dcterms:modified>
</cp:coreProperties>"""
    app = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Microsoft Office Word</Application><DocSecurity>0</DocSecurity><ScaleCrop>false</ScaleCrop>
</Properties>"""

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", root_rels)
        archive.writestr("word/document.xml", build_document())
        archive.writestr("word/styles.xml", styles_xml())
        archive.writestr("word/settings.xml", settings)
        archive.writestr("word/_rels/document.xml.rels", doc_rels)
        archive.writestr("docProps/core.xml", core)
        archive.writestr("docProps/app.xml", app)
    print(OUTPUT)


def verify_docx() -> None:
    with zipfile.ZipFile(OUTPUT) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("DOCX ZIP integrity check failed")
        for name in archive.namelist():
            if name.endswith(".xml"):
                ET.fromstring(archive.read(name))
        document = archive.read("word/document.xml").decode("utf-8")
        styles = archive.read("word/styles.xml").decode("utf-8")
    checks = {
        "paragraphs": document.count("<w:p>"),
        "body_size_24": document.count('w:sz w:val="24"'),
        "line_360": document.count('w:line="360"'),
        "simsun": document.count('w:eastAsia="宋体"'),
        "text_chars": sum(
            len(value) for value in re.findall(r"<w:t[^>]*>(.*?)</w:t>", document)
        ),
        "styles_ok": all(
            marker in styles
            for marker in (
                'w:sz w:val="24"',
                'w:line="360"',
                'w:eastAsia="宋体"',
            )
        ),
    }
    if checks["paragraphs"] < 30 or checks["text_chars"] < 3000:
        raise RuntimeError(f"DOCX content check failed: {checks}")
    if not checks["styles_ok"] or checks["line_360"] < checks["paragraphs"]:
        raise RuntimeError(f"DOCX format check failed: {checks}")
    print(checks)


if __name__ == "__main__":
    write_docx()
    verify_docx()
