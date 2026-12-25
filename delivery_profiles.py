"""Task-type delivery contracts and deterministic final-answer checks.

The rules are intentionally task-id independent.  They are resolved from the
audited prompt and required-answer elements, recorded with every run, and used
both before generation and after finalization.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from context_preload import PreloadedContextBundle, render_preloaded_context
from policy_registry import (
    ARTIFACT_OUTPUT_DIRECTORY,
    DELIVERY_PROFILE_POLICY_VERSION,
    FINAL_ANSWER_INLINE_SOURCE_MAX_CHARS,
)
from implementation_contract import (
    IMPLEMENTATION_CONTRACT_LOGICAL_ID,
    IMPLEMENTATION_CONTRACT_MAX_CHARS,
    IMPLEMENTATION_CONTRACT_PATH,
    IMPLEMENTATION_CONTRACT_POLICY_VERSION,
)


_SOURCE_SUFFIXES = frozenset(
    {".py", ".js", ".ts", ".java", ".c", ".cc", ".cpp", ".h", ".hpp", ".go", ".rs"}
)
_CODE_FENCE_LANGUAGES = frozenset(
    {"python", "py", "javascript", "js", "typescript", "ts", "java", "c", "cpp", "c++", "go", "rust", "rs"}
)


ALIAS_DELIVERABLE_CONTRACTS: dict[str, str] = {
    "environment_diagnosis": "独立交付环境诊断结果，覆盖版本、虚拟环境、路径和权限，并给出诊断依据。",
    "dependency_diagnosis": "独立交付依赖诊断结果，覆盖缺库、版本冲突和导入异常，并给出诊断依据。",
    "code_diagnosis": "独立交付代码诊断结果，覆盖语法、变量、类型和逻辑问题，并给出诊断依据。",
    "requirements_analysis": (
        "直接在本次回复中交付可供下游使用的自包含需求规格正文，至少明确输入格式、输出格式、"
        "处理与错误规则、边界条件和可判定的验收标准；无需读取工作区、调用工具、落盘或提供哈希。"
        "不得只给分析计划、字段清单、工具调用意图或待定项。"
    ),
    "knowledge_analysis": "独立交付完整的知识需求分析正文，不得只声明稍后补充。",
    "resource_search": "独立交付已核验的资料清单、用途和适用顺序，不得只给搜索关键词。",
    "learning_plan": "独立交付可执行的学习计划，包含顺序、时间或阶段动作和可检查产出。",
    "explanation": "独立交付面向用户的完整讲解正文，关键术语需用通俗语言解释。",
    "exercise_development": "独立交付完整练习说明和可直接使用的实现，不得只给设计思路。",
    "code_generation": "独立交付完整可运行代码；必须把代码写入共享轨迹工作区中的明确文件，供测试角色读取和执行。",
    "testing": "读取并执行代码角色在共享轨迹工作区生成的同一文件，独立交付测试对象、命令、退出码或实际结果和结论；不得另写替代实现或把测试计划当成测试结果。",
    "code_review": "独立交付基于实际代码的检查结果，明确可保留部分、问题和修改建议。",
    "model_input_analysis": "独立交付模型输入格式分析和可验证的边界条件。",
    "learning_analysis": "独立交付学习所需基础、顺序和取舍依据。",
    "data_analysis": "独立读取数据并交付可比性检查、统计依据和证据边界。",
    "plotting": "独立交付实际图表；使用工具时必须在共享轨迹工作区生成非空图片文件。",
    "summary": "基于其他真实 Agent 产物完成整合，按必答项保留各自产物、真实文件、测试证据和证据边界，不得用摘要替代完整交付物。",
}


# These aliases describe independently executable parts of the same diagnostic
# program.  The mapping is capability based rather than task-id based: any new
# software-delivery task that explicitly requests at least two of these
# functions receives the same component ownership model.
DIAGNOSTIC_COMPONENT_CONTRACTS: dict[str, dict[str, str]] = {
    "environment_diagnosis": {
        "logical_id": "environment_diagnosis_component",
        "entrypoint": "diagnose",
        "scope": "解释器、虚拟环境、环境变量、路径和权限",
    },
    "dependency_diagnosis": {
        "logical_id": "dependency_diagnosis_component",
        "entrypoint": "diagnose",
        "scope": "缺失包、版本冲突和模块导入链",
    },
    "code_diagnosis": {
        "logical_id": "code_diagnosis_component",
        "entrypoint": "diagnose",
        "scope": "语法错误、异常栈、变量、类型和明显逻辑错误",
    },
}


def _diagnostic_component_aliases(
    profiles: set[str],
    alias_keys: set[str],
) -> tuple[str, ...]:
    """Return component owners only when a shared software project is intended."""

    matches = tuple(
        alias_key
        for alias_key in DIAGNOSTIC_COMPONENT_CONTRACTS
        if alias_key in alias_keys
    )
    if "software_project_delivery" not in profiles or len(matches) < 2:
        return ()
    return matches


def _task_text(task: Mapping[str, Any]) -> tuple[str, str]:
    prompt = str(task.get("prompt") or "")
    elements = " ".join(
        str(value) for value in task.get("required_answer_elements", [])
    )
    return prompt, elements


def resolve_delivery_profiles(task: Mapping[str, Any]) -> tuple[str, ...]:
    """Resolve audited delivery types without consulting the task id."""

    prompt, elements = _task_text(task)
    combined = f"{prompt} {elements}"
    profiles: list[str] = []

    if re.search(
        r"(?:计划|内容|方案).{0,8}太复杂|太复杂了.{0,12}简化|简化一点|精简(?:计划|内容|版本)|缩短(?:计划|内容)",
        combined,
    ):
        profiles.append("concise_revision")
    if re.search(r"最简单|最小可运行|不要使用太复杂|避免.*复杂算法", combined):
        profiles.append("minimal_implementation")

    element_values = [
        str(value) for value in task.get("required_answer_elements", [])
    ]
    executable_patterns = (
        r"(?:提供(?!的)|生成|编写|交付)[^，。；\n]{0,80}(?:完整)?(?:代码|程序|脚本)",
        r"(?:修改|修正)[^，。；\n]{0,24}(?:代码|程序|脚本)",
        r"添加[^，。；\n]{0,24}代码",
        r"(?:代码|程序|脚本|系统)[^，。；\n]{0,30}(?:可运行|独立运行|功能测试)",
        r"(?:可运行代码|可执行替代实现|每部分提供代码)",
        r"在[^，。；\n]{0,24}(?:代码|程序)结构上(?:增加|修改)",
        r"用(?:Python|NetworkX|Three\.js)[^，。；\n]{0,24}(?:实现|创建|绘制)",
    )
    executable_requested = any(
        re.search(pattern, element)
        for element in element_values
        for pattern in executable_patterns
    )
    implementation_prompt = bool(
        re.search(
            r"简单的?\s*Python\s*程序|基于\s*Python\s*的.{0,20}系统|完成最基础的版本|设计一个简单的小项目",
            prompt,
        )
        and re.search(r"实现|创建|完成|编写|绘制", elements)
    )
    executable_requested = executable_requested or implementation_prompt
    # Capability inference is based on audited delivery semantics, not task ids
    # or a closed list of project domains. This catches new validators, runners,
    # migration tools and diagnostic utilities without prescribing their layout.
    if re.search(
        r"(?:设计并实现|实现|编写|创建).{0,36}(?:Python|JavaScript|TypeScript|Java|Go|Rust)?"
        r".{0,12}(?:工具|执行器|验证器|迁移程序|原型|源码|脚本)",
        combined,
        re.I,
    ):
        executable_requested = True
    if re.search(
        r"(?:代码生成|编程练习)\s*Agent.{0,30}(?:实现|编写|生成)",
        combined,
        re.I,
    ):
        executable_requested = True
    if re.search(
        r"(?:完整实现|完整源码|完整代码).{0,24}(?:写入|保存|交付)|"
        r"(?:写入|保存|交付).{0,24}(?:完整实现|完整源码|完整代码)",
        combined,
    ):
        executable_requested = True
    if (
        re.search(r"实现.{0,24}系统", elements)
        and re.search(r"独立运行|功能测试", elements)
    ):
        executable_requested = True
    if "暂不直接编写代码" in elements:
        executable_requested = False
    if executable_requested:
        profiles.append("executable_code")

    if executable_requested and bool(task.get("requires_multi_agent", False)):
        profiles.append("shared_code_artifact")
    if executable_requested and re.search(
        r"(?:系统|项目).{0,24}(?:模块|独立运行|输入输出|异常处理)|"
        r"(?:模块划分|独立运行|示例错误日志|共享项目目录|内置(?:的)?最小示例项目)|"
        r"(?:可运行项目|项目和证据报告)",
        combined,
    ):
        profiles.append("software_project_delivery")

    feedback_patterns = (
        r"(?:根据|依据)[^，。；\n]{0,16}(?:测试|评审)[^，。；\n]{0,16}反馈[^，。；\n]{0,24}(?:修改|修正|调整)",
        r"(?:测试|评审)[^，。；\n]{0,24}(?:发现|结果)[^，。；\n]{0,24}(?:修改|修正|调整)[^，。；\n]{0,24}(?:复测|重新测试|再次验证)",
        r"如果出现问题[^。；\n]{0,30}根据测试反馈修改",
        r"(?:若|如果|如)[^。；\n]{0,24}(?:测试|评审)[^。；\n]{0,16}(?:失败|未通过|发现问题)"
        r"[^。；\n]{0,32}(?:修改|修正|调整)",
    )
    if any(re.search(pattern, combined) for pattern in feedback_patterns):
        profiles.append("feedback_revision_loop")

    if re.search(r"结合图示讲解|结合图讲解|用图示解释", elements):
        profiles.append("visual_explanation")
    actual_plot_patterns = (
        r"(?:实际)?(?:绘制|生成|画出|展示).{0,16}(?:图表|折线图|柱状图|散点图|绘图效果|图片)",
        r"(?:图表|折线图|柱状图|散点图|图片).{0,16}(?:实际生成|文件|保存|输出)",
        r"(?:用Python|实现|提供).{0,16}(?:绘制|画出).{0,16}(?:图|停车区)",
        r"实现.{0,12}图表绘制",
    )
    if any(re.search(pattern, elements) for pattern in actual_plot_patterns):
        profiles.append("plot_artifact")
    if re.search(r"避免.{0,8}(?:流程图|图表)|不要.{0,8}(?:流程图|图表)", combined):
        profiles.append("visual_avoidance")

    if bool(task.get("requires_multi_agent", False)):
        profiles.append("multi_agent_deliverables")
        profiles.append("structured_multi_agent_synthesis")
    if re.search(r"JSON.{0,12}(?:报告|输出)|(?:报告|输出).{0,12}JSON", combined, re.I):
        profiles.append("structured_json")
    if re.search(
        r"(?:完整)?(?:可解析)?JSON.{0,12}(?:输出)?示例|"
        r"(?:输出)?示例.{0,12}(?:完整)?(?:可解析)?JSON",
        combined,
        re.I,
    ):
        profiles.append("executed_json_example")
    if (
        re.search(r"改动前|修改前|处理前", combined)
        and re.search(r"改动后|修改后|处理后", combined)
    ) or re.search(r"公平.{0,8}(?:对比|比较)", combined):
        profiles.append("data_comparison")
    if re.search(r"初学者|通俗易懂|只会基础", combined):
        profiles.append("beginner_explanation")

    return tuple(dict.fromkeys(profiles))


def resolve_logical_deliverables(
    task: Mapping[str, Any],
    alias_plan: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Derive logical artifacts without inventing domain-specific file paths."""

    profiles = set(resolve_delivery_profiles(task))
    prompt, elements = _task_text(task)
    combined = f"{prompt} {elements}"
    alias_keys = {
        str(item.get("alias_key") or "")
        for item in (alias_plan or {}).get("requirements", [])
        if isinstance(item, Mapping)
    }
    assigned_alias_keys = {
        str(item.get("alias_key") or "")
        for item in (alias_plan or {}).get("assignments", [])
        if isinstance(item, Mapping) and item.get("agent_id")
    }
    explicit_paths = tuple(
        dict.fromkeys(
            match.group(0)
            for match in re.finditer(
                r"(?<![A-Za-z0-9_.-])[A-Za-z0-9_.-]+\.(?:py|js|ts|java|go|rs|c|cc|cpp|json|ya?ml|toml|csv)",
                combined,
                re.I,
            )
        )
    )
    source_paths = tuple(
        path
        for path in explicit_paths
        if Path(path).suffix.lower() in _SOURCE_SUFFIXES
    )
    json_paths = tuple(
        path for path in explicit_paths if Path(path).suffix.lower() == ".json"
    )
    deliverables: list[dict[str, Any]] = []

    semantic_contract_required = bool(
        "executable_code" in profiles
        and "requirements_analysis" in assigned_alias_keys
        and task.get("requires_multi_agent") is True
    )
    if semantic_contract_required:
        deliverables.append(
            {
                "logical_id": IMPLEMENTATION_CONTRACT_LOGICAL_ID,
                "kind": "json_report",
                "owner": "requirements_analysis",
                "explicit_path": IMPLEMENTATION_CONTRACT_PATH,
                "path_policy": "scheduler_frozen_from_planner",
                "scheduler_managed": True,
                "contract_schema": (
                    "implementation_contract/"
                    + IMPLEMENTATION_CONTRACT_POLICY_VERSION
                ),
                "size_budget_chars": IMPLEMENTATION_CONTRACT_MAX_CHARS,
            }
        )

    component_aliases = _diagnostic_component_aliases(profiles, alias_keys)
    generic_python_cli_contract = {
        "family": "python_cli_v1",
        "entrypoint": "main",
        "required_symbols": ["main"],
        "require_module_guard": True,
        "execution_scope": "必须执行main或等价完整业务入口；内部解析辅助函数不能单独代表完整交付",
    }
    for alias_key in component_aliases:
        contract = DIAGNOSTIC_COMPONENT_CONTRACTS[alias_key]
        deliverables.append(
            {
                "logical_id": contract["logical_id"],
                "kind": "source_code",
                "owner": alias_key,
                "explicit_path": None,
                "path_policy": "first_successful_write_locks_path",
                "component_contract": {
                    "family": "diagnostic_component_v1",
                    "entrypoint": contract["entrypoint"],
                    "scope": contract["scope"],
                    "input": "project_dir: str, error_log: str",
                    "output": "list[dict]，每项含category/error_type/possible_cause/evidence/recommendation/confidence/priority",
                    "field_constraints": {
                        "confidence": "high/medium/low 或 0.0-1.0 的可比较置信度",
                        "priority": "1-5 的整数，1 表示最高修复优先级",
                    },
                    "read_only": True,
                    "size_budget_chars": 20000,
                },
            }
        )

    if "executable_code" in profiles:
        owner = (
            "code_generation"
            if "code_generation" in alias_keys
            else "support_role:developer"
        )
        if source_paths:
            for index, path in enumerate(source_paths, start=1):
                deliverables.append(
                    {
                        "logical_id": "primary_source" if index == 1 else f"source_{index}",
                        "kind": "source_code",
                        "owner": owner,
                        "explicit_path": path,
                        "path_policy": "prompt_locked",
                        "depends_on": [
                            *[
                                DIAGNOSTIC_COMPONENT_CONTRACTS[key]["logical_id"]
                                for key in component_aliases
                            ],
                        ],
                        "semantic_dependencies": (
                            [IMPLEMENTATION_CONTRACT_LOGICAL_ID]
                            if semantic_contract_required
                            else []
                        ),
                        "public_contract": (
                            {
                                "entrypoint": "diagnose",
                                "input": "project_dir: str, error_log: str",
                                "output": "list[dict]，聚合全部依赖组件并按置信度与修复优先级排序",
                                "cli_entrypoint": "main",
                                "read_only": True,
                            }
                            if component_aliases
                            else generic_python_cli_contract
                            if Path(path).suffix.lower() == ".py"
                            else None
                        ),
                        "size_budget_chars": 16000 if component_aliases else None,
                    }
                )
        else:
            deliverables.append(
                {
                    "logical_id": "primary_source",
                    "kind": "source_code",
                    "owner": owner,
                    "explicit_path": None,
                    "path_policy": "first_successful_write_locks_path",
                    "depends_on": [
                        *[
                            DIAGNOSTIC_COMPONENT_CONTRACTS[key]["logical_id"]
                            for key in component_aliases
                        ],
                    ],
                    "semantic_dependencies": (
                        [IMPLEMENTATION_CONTRACT_LOGICAL_ID]
                        if semantic_contract_required
                        else []
                    ),
                    "public_contract": (
                        {
                            "entrypoint": "diagnose",
                            "input": "project_dir: str, error_log: str",
                            "output": "list[dict]，聚合全部依赖组件并按置信度与修复优先级排序",
                            "cli_entrypoint": "main",
                            "read_only": True,
                        }
                        if component_aliases
                        else generic_python_cli_contract
                        if re.search(r"\bPython\b|\.py\b", combined, re.I)
                        else None
                    ),
                    "size_budget_chars": 16000 if component_aliases else None,
                }
            )

    if "structured_json" in profiles:
        deliverables.append(
            {
                "logical_id": "machine_readable_report",
                "kind": "json_report",
                "owner": "summary" if "summary" in alias_keys else owner if "executable_code" in profiles else "support_role:integrator",
                "explicit_path": json_paths[0] if json_paths else None,
                "path_policy": "prompt_locked" if json_paths else "first_successful_write_locks_path",
            }
        )
    diagnostic_fixture_required = bool(
        component_aliases and "executable_code" in profiles
    )
    explicit_fixture_required = bool(
        re.search(
            r"内置(?:的)?最小示例|示例项目|示例配置|测试夹具|"
            r"示例错误日志|功能测试|结果验证",
            combined,
        )
    )
    if diagnostic_fixture_required or explicit_fixture_required:
        deliverables.append(
            {
                "logical_id": "verification_fixture",
                "kind": "fixture",
                "owner": "support_role:developer",
                "explicit_path": None,
                "path_policy": "first_successful_write_locks_path",
                "public_contract": {
                    "family": "diagnostic_fixture_v1",
                    "entrypoints": {
                        "build_fixture": "build_fixture(target_dir: str) -> list[str]",
                        "sample_error_log": "sample_error_log() -> str",
                        "snapshot": "snapshot(target_dir: str) -> dict",
                    },
                    "read_only_verification": True,
                },
                "size_budget_chars": 10000 if component_aliases else None,
            }
        )
    if re.search(r"只读|不得修改|不修改被诊断|不会覆盖旧结果", combined):
        deliverables.append(
            {
                "logical_id": "preservation_evidence",
                "kind": "verification_evidence",
                "owner": "testing" if "testing" in alias_keys else "support_role:tester",
                "explicit_path": None,
                "path_policy": "evidence_only",
            }
        )
    if re.search(r"重复运行一致|可复现|配置变化可追踪|重启恢复", combined):
        deliverables.append(
            {
                "logical_id": "repeatability_evidence",
                "kind": "verification_evidence",
                "owner": "testing" if "testing" in alias_keys else "support_role:tester",
                "explicit_path": None,
                "path_policy": "evidence_only",
            }
        )
    return tuple(deliverables)


def delivery_contract_text(task: Mapping[str, Any]) -> str:
    """Render generation-time constraints for the resolved task types."""

    profiles = resolve_delivery_profiles(task)
    rules: list[str] = []
    if "concise_revision" in profiles:
        rules.append("这是精简改写任务：直接交付精简版，最终正文不超过900个中文字符，避免复述原文和长篇方法说明。")
    if "minimal_implementation" in profiles:
        rules.append("这是最小实现任务：仅保留完成目标所需的依赖、步骤和功能，不扩展无关框架。")
    if "executable_code" in profiles:
        rules.append("这是可执行代码任务：交付完整代码、运行方式和实际验证结果；不得只给伪代码或设计规格。")
    if "shared_code_artifact" in profiles:
        rules.append("这是共享代码产物任务：实现角色必须把代码写入明确文件，测试角色必须读取并执行同一文件；答案需列出文件名、测试命令、实际结果和修正前后关系。")
    if "software_project_delivery" in profiles:
        rules.append("这是软件项目交付任务：在共享工作区创建真实源码文件，覆盖模块划分、输入输出、异常处理和安全边界；提供可复制运行命令、实际测试结果及完整示例输出。")
    if "feedback_revision_loop" in profiles:
        rules.append(
            "这是反馈闭环任务：必须保留初版和首次测试；若发现问题，继续保留具体问题、同一产物的"
            "修正版和复测结论。若题目是条件式修改且首次测试真实通过，保留测试证据并明确无需修改。"
        )
    if "visual_explanation" in profiles:
        rules.append("这是图示讲解任务：图中必须有比较对象、方向或坐标、关键标签，并在图后解释如何读图。")
    if "plot_artifact" in profiles:
        rules.append("这是实际绘图任务：应使用工具在共享轨迹工作区生成非空PNG/SVG，并在答案中给出图表内容、文件名和读图结论。")
    if "visual_avoidance" in profiles:
        rules.append("用户要求以文字为主：不要主动增加大段流程图或无必要图表。")
    if "multi_agent_deliverables" in profiles:
        rules.append("每个功能别名对应的真实Agent必须交付自己的完整正文；非空占位、计划或字段清单不算交付。")
    if "structured_multi_agent_synthesis" in profiles:
        rules.append("整合答案必须用可定位的小节分别保留每项人工审核必答产物，再给出交接和整合结论；不得因压缩篇幅删除任一角色的具体结果。")
    if "structured_json" in profiles:
        rules.append(
            "机器可读JSON报告是正式审计产物，必须登记为真实非空文件并能被标准JSON解析器解析；"
            "它不能替代题目另行要求的程序实际JSON输出示例。"
        )
    if "executed_json_example" in profiles:
        rules.append(
            "题目要求实际JSON输出示例：必须先成功运行已登记源码，再在最终答案中原样保留一段"
            "独立、完整、行首围栏配对的```json代码块；不得用审计报告、伪代码、json.loads调用或手写推测代替。"
        )
    if "data_comparison" in profiles:
        rules.append("比较前先核对样本与条件是否可比；把有数据支持、仅相关和无法确认的结论分开。")
    if "beginner_explanation" in profiles:
        rules.append("面向初学者解释首次出现的术语，先给直观结论，再给必要细节和最小例子。")
    if not rules:
        return ""
    return "题型交付契约（由题干与人工审核必答项自动解析）：\n" + "\n".join(
        f"- {rule}" for rule in rules
    )


def task_requires_feedback_loop(task: Mapping[str, Any]) -> bool:
    """Return whether the audited task explicitly requires a feedback/revision loop."""
    return "feedback_revision_loop" in resolve_delivery_profiles(task)


def task_execution_prompt(
    task: Mapping[str, Any],
    preloaded_context: PreloadedContextBundle | None = None,
) -> str:
    """Add audited requirements without inventing per-task role assignments."""

    elements = [
        str(item).strip()
        for item in task.get("required_answer_elements", [])
        if str(item).strip()
    ]
    sections = [str(task["prompt"]).strip()]
    if elements:
        checklist = "\n".join(
            f"{index}. {element}" for index, element in enumerate(elements, start=1)
        )
        sections.append(
            "以下是经过人工审核的最终回答必须覆盖项。各角色应围绕自身职责提供可供"
            f"最终整合的实际内容：\n{checklist}"
        )
    if bool(task.get("requires_multi_agent", False)):
        sections.append(
            "这是一个真实多 Agent 协作任务。不同功能必须由拓扑中实际运行的不同 Agent "
            "分别产出；允许整合角色汇总，但不得把单个 Agent 的输出伪装成多人协作。"
        )
    if task_requires_feedback_loop(task):
        sections.append(
            "本任务要求真实反馈闭环：先给出初始产物，由测试/评审角色检查并列出具体"
            "发现，再由负责实现的角色依据反馈修正，最后对修正版复测并报告结论。"
        )
    contract = delivery_contract_text(task)
    if contract:
        sections.append(contract)
    if preloaded_context is not None:
        rendered_context = render_preloaded_context(preloaded_context)
        if rendered_context:
            sections.append(rendered_context)
    sections.append(
        f"权威文件边界：`{ARTIFACT_OUTPUT_DIRECTORY}/` 是本次运行唯一可写输出目录。"
        "data/、context:// 和所有任务输入严格只读；任何源码、JSON、配置、说明、夹具或临时输出"
        f"都必须位于 `{ARTIFACT_OUTPUT_DIRECTORY}/`。入口及返回类型仍必须遵守前述交付契约。"
    )
    return "\n\n".join(sections)


def _code_blocks(answer: str) -> list[tuple[str, str]]:
    """Return only line-anchored, properly paired fenced blocks."""

    return [
        (match.group("language").casefold(), match.group("body"))
        for match in re.finditer(
            r"(?ms)^```(?P<language>[A-Za-z0-9_+.-]*)[ \t]*\r?\n"
            r"(?P<body>.*?)^```[ \t]*(?:\r?\n|$)",
            answer,
        )
    ]


def _parseable_json_blocks(answer: str) -> list[Any]:
    """Parse only complete, line-anchored JSON fences.

    Looking for an arbitrary `````json`` substring lets prose, nested examples
    and Python calls masquerade as a JSON deliverable.  Reuse the same strict
    fence parser as source-code validation and accept any valid JSON block.
    """

    parsed: list[Any] = []
    for language, body in _code_blocks(answer):
        if language != "json" or not body.strip():
            continue
        try:
            parsed.append(json.loads(body))
        except json.JSONDecodeError:
            continue
    return parsed


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _has_json_fence(answer: str) -> bool:
    return any(language == "json" for language, _ in _code_blocks(answer))


def _has_code_block(answer: str) -> bool:
    for language, body in _code_blocks(answer):
        source = body.strip()
        if not source:
            continue
        if language in _CODE_FENCE_LANGUAGES:
            return True
        if not language and re.search(
            r"(?:^|\n)\s*(?:def |class |import |from |function |const |let |var |#include|package |fn |func )",
            source,
        ):
            return True
    return False


def requires_inline_complete_source(task: Mapping[str, Any], profiles: Sequence[str]) -> bool:
    if "executable_code" not in profiles or "software_project_delivery" in profiles:
        return False
    audited_text = " ".join(
        [
            str(task.get("prompt") or ""),
            *(str(value) for value in task.get("required_answer_elements", [])),
        ]
    )
    return bool(
        re.search(
            r"(?:最终|交付|提供).{0,12}完整(?:源)?代码|"
            r"完整(?:源)?代码.{0,12}(?:交付|提供)|"
            r"(?:代码生成|编程|程序|工具).{0,24}完整实现|"
            r"完整实现.{0,24}(?:代码生成|编程|程序|工具)",
            audited_text,
        )
    )


def source_artifact_contents(report: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    if not isinstance(report, Mapping):
        return []
    result: list[tuple[str, str]] = []
    for artifact in report.get("trajectory_artifacts", []):
        if not isinstance(artifact, Mapping):
            continue
        path = str(artifact.get("path") or "")
        content = artifact.get("content")
        if Path(path).suffix.lower() not in _SOURCE_SUFFIXES or not isinstance(content, str):
            continue
        expected_sha256 = str(artifact.get("sha256") or "")
        if not expected_sha256 or hashlib.sha256(content.encode("utf-8")).hexdigest() != expected_sha256:
            continue
        if content.strip():
            result.append((path, content))
    return result


def _contains_complete_source_artifact(
    answer: str,
    report: Mapping[str, Any] | None,
) -> bool:
    source_artifacts = source_artifact_contents(report)
    if not source_artifacts:
        declared_source_exists = bool(
            isinstance(report, Mapping)
            and any(
                isinstance(item, Mapping)
                and Path(str(item.get("path") or "")).suffix.lower()
                in _SOURCE_SUFFIXES
                for item in report.get("trajectory_artifacts", [])
            )
        )
        if declared_source_exists:
            return False
        return _has_code_block(answer)
    normalized_blocks = {body.strip().replace("\r\n", "\n") for _, body in _code_blocks(answer)}
    return any(
        content.strip().replace("\r\n", "\n") in normalized_blocks
        for _, content in source_artifacts
    )


def _has_visual(answer: str) -> bool:
    return (
        "```mermaid" in answer.lower()
        or bool(re.search(r"```(?:text)?\s*\n[\s\S]{40,}?```", answer, re.I))
        or sum(answer.count(char) for char in "│─┌┐└┘█▲▼→←") >= 8
    )


def _image_artifacts(report: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    if not isinstance(report, Mapping):
        return []
    return [
        item
        for item in report.get("trajectory_artifacts", [])
        if isinstance(item, Mapping)
        and str(item.get("suffix", "")).lower() in {".png", ".svg", ".jpg", ".jpeg", ".webp"}
        and int(item.get("size", 0)) > 0
    ]


def _code_artifacts(report: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    if not isinstance(report, Mapping):
        return []
    registered = [
        item
        for item in report.get("logical_artifact_bindings", [])
        if isinstance(item, Mapping)
        and item.get("kind") == "source_code"
        and item.get("valid") is True
        and int(item.get("size", 0)) > 0
    ]
    has_logical_source = any(
        isinstance(item, Mapping) and item.get("kind") == "source_code"
        for item in report.get("logical_deliverables", [])
    )
    if registered or has_logical_source:
        return registered
    return [
        item
        for item in report.get("trajectory_artifacts", [])
        if isinstance(item, Mapping)
        and str(item.get("suffix", "")).lower() in {".py", ".js", ".ts", ".java", ".go", ".rs"}
        and int(item.get("size", 0)) > 0
    ]


def _generated_json_reports(
    report: Mapping[str, Any] | None,
) -> list[Mapping[str, Any]]:
    if not isinstance(report, Mapping):
        return []
    registered = [
        item
        for item in report.get("logical_artifact_bindings", [])
        if isinstance(item, Mapping)
        and item.get("kind") == "json_report"
        and item.get("valid") is True
        and int(item.get("size", 0)) > 2
    ]
    has_logical_report = any(
        isinstance(item, Mapping) and item.get("kind") == "json_report"
        for item in report.get("logical_deliverables", [])
    )
    if registered or has_logical_report:
        return registered
    explicit_report_paths = {
        str(item.get("explicit_path") or "").replace("\\", "/").casefold()
        for item in report.get("logical_deliverables", [])
        if isinstance(item, Mapping)
        and item.get("kind") == "json_report"
        and item.get("explicit_path")
    }
    return [
        item
        for item in report.get("trajectory_artifacts", [])
        if isinstance(item, Mapping)
        and str(item.get("suffix", "")).lower() == ".json"
        and (
            str(item.get("path", "")).replace("\\", "/").casefold()
            in explicit_report_paths
            or bool(
                re.search(
                    r"(?:report|result|output|validation|diagnostic|summary|metadata)",
                    Path(str(item.get("path", ""))).stem,
                    re.I,
                )
            )
        )
        and int(item.get("size", 0)) > 2
    ]


def feedback_delivery_state(
    task: Mapping[str, Any],
    answer: str,
    *,
    report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return an auditable feedback state, including the valid no-revision path."""

    profiles = resolve_delivery_profiles(task)
    if "feedback_revision_loop" not in profiles:
        return {"required": False, "status": "not_required", "complete": True}
    combined = " ".join(_task_text(task))
    conditional = bool(
        re.search(r"(?:若|如果|如).{0,24}(?:失败|未通过|发现问题|出现问题)", combined)
    )
    evidence_text = "\n".join(
        [
            answer,
            *(
                str(item.get("content") or "")
                for item in (report or {}).get("trace", [])
                if isinstance(item, Mapping)
            ),
        ]
    )
    # Remove explicit negative statements before looking for an actual failure
    # or revision.  Otherwise phrases such as “未发现问题”“无需修正” and
    # “修正分支未触发” contain the same positive keywords and create a false
    # feedback loop.
    positive_failure_text = re.sub(
        r"(?:未发现|没有发现|无)(?:任何)?(?:问题|失败|缺陷)|"
        r"(?:全部|均|已经)(?:测试)?通过",
        "",
        evidence_text,
    )
    positive_revision_text = re.sub(
        r"(?:无需|不需要|未进行|没有进行).{0,8}(?:修改|修正)|"
        r"(?:修改|修正).{0,8}(?:分支)?(?:未触发|没有触发|不适用)",
        "",
        evidence_text,
    )
    stages = {
        "initial": bool(re.search(r"初始|初版|第一版|版本\s*A", evidence_text, re.I))
        or _registered_diagnostic_initial_source(report),
        "first_test": bool(
            re.search(
                r"首次(?:测试|执行|运行|检查|验证)|首测|初测|测试发现|测试结果|"
                r"(?:初版|第一版|版本\s*A).{0,24}(?:测试|检查|验证)|"
                r"(?:测试|检查|验证).{0,24}(?:初版|第一版|版本\s*A)",
                evidence_text,
                re.I,
            )
        ),
        "revision": bool(
            re.search(r"修正|修改后|修正版|第二版", positive_revision_text)
        ),
        "retest": bool(re.search(r"复测|重新测试|再次验证", evidence_text)),
    }
    failure_observed = bool(
        re.search(
            r"(?:首次|首测|初测|测试|评审).{0,40}(?:失败|未通过|报错|缺陷|发现问题)",
            positive_failure_text,
            re.I,
        )
    )
    raw_no_revision_needed = bool(
        re.search(
            r"(?:首次|首测|初测|测试).{0,40}(?:全部通过|未发现问题|无失败)|"
            r"(?:无需|不需要).{0,8}(?:修改|修正)",
            evidence_text,
            re.I,
        )
    )
    # A no-revision path is valid only when the run contains neither an observed
    # failure nor an actual revision.  Later prose such as "无需再修改" must not
    # contradict a recorded failure -> revision -> retest chain.
    no_revision_needed = bool(
        raw_no_revision_needed
        and not failure_observed
        and not stages["revision"]
    )
    if conditional and stages["initial"] and stages["first_test"] and no_revision_needed and not failure_observed:
        status = "first_test_passed_no_revision_needed"
        complete = True
        required_stages = ("initial", "first_test")
    else:
        required_stages = ("initial", "first_test", "revision", "retest")
        complete = all(stages[name] for name in required_stages)
        status = "closed" if complete else "incomplete"
    execution_bound = bool(
        set(profiles)
        & {"executable_code", "shared_code_artifact", "software_project_delivery"}
    )
    final_execution_evidence = not execution_bound or not isinstance(report, Mapping) or (
        report.get("artifact_execution_evidence_passed") is True
    )
    if not final_execution_evidence:
        complete = False
        status = "incomplete_final_artifact_execution"
    return {
        "required": True,
        "conditional": conditional,
        "failure_observed": failure_observed,
        "no_revision_needed": no_revision_needed,
        "required_stages": list(required_stages),
        "stages": stages,
        "final_execution_evidence": final_execution_evidence,
        "status": status,
        "complete": complete,
    }


def _registered_diagnostic_initial_source(report: Mapping[str, Any] | None) -> bool:
    """A read-only diagnostic starts from its registered, hash-bound input."""
    report = report or {}
    if report.get("topology_id") != "T3" or report.get("diagnostic_replay_enabled") is not True:
        return False
    candidate = report.get("diagnostic_source")
    if not isinstance(candidate, Mapping) or not candidate.get("sha256"):
        return False
    primary = next((
        item for item in report.get("logical_artifact_bindings", ())
        if isinstance(item, Mapping) and item.get("logical_id") == "primary_source"
        and item.get("valid") is True and item.get("sha256") == candidate["sha256"]
    ), None)
    if primary is None:
        return False
    owner_ids = {
        row.get("agent_id") for row in report.get("functional_alias_assignments", ())
        if isinstance(row, Mapping) and row.get("alias_key") == primary.get("owner")
    }
    for step in report.get("trace", ()):
        if not isinstance(step, Mapping) or step.get("agent_id") not in owner_ids:
            continue
        for call in step.get("tool_calls", ()):
            if not isinstance(call, Mapping) or call.get("name") != "register_artifact" or call.get("ok") is not True:
                continue
            try:
                receipt = json.loads(call.get("output", ""))
            except (TypeError, ValueError):
                continue
            if isinstance(receipt, Mapping) and all(
                receipt.get(key) == primary.get(key) for key in ("logical_id", "path", "sha256")
            ):
                return True
    return False


def build_delivery_manifest(
    task: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    answer: str = "",
) -> dict[str, Any]:
    """Build a compact deterministic manifest for handoff and finalization."""

    artifacts: list[dict[str, Any]] = []
    auxiliary_artifact_count = 0
    for item in report.get("trajectory_artifacts", []):
        if not isinstance(item, Mapping):
            continue
        path = str(item.get("path") or "").replace("\\", "/")
        sha256 = str(item.get("sha256") or "")
        if not path or int(item.get("size", 0) or 0) <= 0:
            continue
        first_part = path.split("/", 1)[0]
        auxiliary = (
            "__pycache__" in path
            or bool(
                re.match(
                    r"^(?:tmp|iso_|selftest|smell_|dc(?:fix|sm|i|_)|big_|codeproj|cadiag)",
                    first_part,
                    re.I,
                )
            )
        )
        if auxiliary:
            auxiliary_artifact_count += 1
            continue
        artifacts.append(
            {
                "artifact_id": f"sha256:{sha256[:16]}" if sha256 else f"path:{path}",
                "path": path,
                "suffix": str(item.get("suffix") or "").lower(),
                "size": int(item.get("size", 0)),
                "sha256": sha256,
            }
        )
    successful_runs: list[dict[str, Any]] = []
    for output in report.get("trace", []):
        if not isinstance(output, Mapping):
            continue
        for call in output.get("tool_calls", []):
            if not isinstance(call, Mapping) or call.get("name") != "run_python" or not call.get("ok"):
                continue
            arguments = call.get("arguments")
            successful_runs.append(
                {
                    "agent_id": output.get("agent_id"),
                    "role": output.get("role"),
                    "round_index": output.get("round_index"),
                    "command_excerpt": str(
                        arguments.get("code", "")
                        if isinstance(arguments, Mapping)
                        else ""
                    )[:500],
                    "result_excerpt": str(call.get("output") or "")[-700:],
                }
            )
    profiles = resolve_delivery_profiles(task)
    required_slots: list[str] = []
    if "shared_code_artifact" in profiles:
        required_slots.append("source_files")
    if "software_project_delivery" in profiles:
        required_slots.extend(["entrypoint", "execution_evidence"])
    if "structured_json" in profiles:
        required_slots.append("structured_json")
    if "executed_json_example" in profiles:
        required_slots.append("executed_json_example")
    if "feedback_revision_loop" in profiles:
        required_slots.append("feedback_state")
    return {
        "policy_version": DELIVERY_PROFILE_POLICY_VERSION,
        "profiles": list(profiles),
        "required_slots": list(dict.fromkeys(required_slots)),
        "artifacts": artifacts,
        "auxiliary_artifact_count": auxiliary_artifact_count,
        "successful_run_count": len(successful_runs),
        "successful_runs": successful_runs[-12:],
        "executed_json_evidence": (
            dict(report.get("executed_json_evidence", {}))
            if isinstance(report.get("executed_json_evidence"), Mapping)
            else None
        ),
        "machine_report_validation_passed": report.get(
            "machine_report_validation_passed"
        ),
        "machine_report_validation_issues": list(
            report.get("machine_report_validation_issues", [])
        ),
        "implementation_contract_acceptance_passed": report.get(
            "implementation_contract_acceptance_passed"
        ),
        "implementation_contract_acceptance_case_ids": list(
            report.get("implementation_contract_acceptance_case_ids", [])
        ),
        "implementation_contract_acceptance_missing_ids": list(
            report.get("implementation_contract_acceptance_missing_ids", [])
        ),
        "implementation_contract_acceptance_evidence": list(
            report.get("implementation_contract_acceptance_evidence", [])
        ),
        "feedback": feedback_delivery_state(task, answer, report=report),
    }


def classify_delivery_issues(issues: Sequence[str]) -> dict[str, list[str]]:
    """Separate existence, execution, and presentation failures."""

    layers = {"existence": [], "execution": [], "presentation": []}
    for issue in issues:
        if re.search(r"未在.*生成|缺少.*(?:文件|源码|JSON产物)|没有生成", issue):
            layers["existence"].append(issue)
        elif re.search(r"测试|运行|执行|退出码|反馈闭环|复测", issue):
            layers["execution"].append(issue)
        else:
            layers["presentation"].append(issue)
    return layers


def _alias_deliverable_visible(
    task: Mapping[str, Any],
    answer: str,
    assignment: Mapping[str, Any],
) -> bool:
    """Check that an assigned deliverable survived final synthesis semantically."""

    alias = str(assignment.get("functional_alias") or "").strip()
    alias_key = str(
        assignment.get("alias_key") or assignment.get("requirement_id") or ""
    )
    alias_key = re.sub(r"_\d+$", "", alias_key)
    if alias_key in {"code_generation", "exercise_development"}:
        explicit_alias = bool(alias and alias in answer)
        artifact_locator = bool(
            re.search(
                r"(?:artifact[_ -]?id|sha-?256|(?:^|[\\/`\s])[^\\/\s`]+\.(?:py|js|ts|java|c|cpp)(?:$|[\\/`\s]))",
                answer,
                re.I | re.M,
            )
        )
        if explicit_alias and artifact_locator:
            return True
    if alias_key == "learning_plan" or ("学习" in alias and "计划" in alias):
        task_text = " ".join(
            [
                str(task.get("prompt") or ""),
                *(str(value) for value in task.get("required_answer_elements", [])),
            ]
        )
        if "四周" in task_text:
            week_patterns = (
                r"第一周|第\s*1\s*周|Week\s*1",
                r"第二周|第\s*2\s*周|Week\s*2",
                r"第三周|第\s*3\s*周|Week\s*3",
                r"第四周|第\s*4\s*周|Week\s*4",
            )
            return all(re.search(pattern, answer, re.I) for pattern in week_patterns)
        return bool(re.search(r"(?:学习|执行).{0,8}(?:计划|安排)|阶段.{0,8}任务", answer))
    patterns: dict[str, str] = {
        "environment_diagnosis": r"环境.{0,12}(?:诊断|检查|结果)",
        "dependency_diagnosis": r"依赖.{0,12}(?:诊断|检查|结果)",
        "code_diagnosis": r"代码.{0,12}(?:诊断|检查|结果)",
        "requirements_analysis": r"需求.{0,12}(?:分析|梳理|清单)",
        "knowledge_analysis": r"知识.{0,12}(?:分析|需求|模块)|需要掌握",
        "resource_search": r"(?:资料|资源|教程).{0,16}(?:清单|链接|平台|推荐|查找)",
        "explanation": r"(?:讲解|解释|核心概念)",
        "exercise_development": r"(?:编程练习|练习说明|小项目)",
        "code_generation": r"(?:完整代码|代码实现|源代码|代码生成\s*Agent|代码产物)",
        "testing": r"(?:测试结果|测试结论|退出码|复测)",
        "code_review": r"代码.{0,12}(?:检查|评审|修改建议)",
        "model_input_analysis": r"模型输入.{0,12}(?:分析|格式|边界)",
        "learning_analysis": r"学习.{0,12}(?:分析|基础|顺序)",
        "data_analysis": r"数据.{0,12}(?:分析|统计|比较)",
        "plotting": r"(?:图表|绘图|图片文件|读图结论)",
        "summary": r"(?:整合结论|汇总结论|最终总结)",
    }
    pattern = patterns.get(alias_key)
    if pattern is not None:
        return bool(re.search(pattern, answer, re.I))
    # Unknown aliases have no safe semantic rule. Keep them auditable through
    # their explicit label instead of guessing from arbitrary keywords.
    return bool(alias and alias in answer)


def validate_final_delivery(
    task: Mapping[str, Any],
    answer: str,
    *,
    report: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return deterministic, non-Rubric delivery failures."""

    profiles = resolve_delivery_profiles(task)
    issues: list[str] = []
    if not answer.strip():
        return ["最终答案为空"]
    if "concise_revision" in profiles and len(answer) > 900:
        issues.append(f"精简任务正文长度为{len(answer)}字符，超过900字符上限")
    if (
        "executable_code" in profiles
        and "software_project_delivery" not in profiles
        and not _has_code_block(answer)
    ):
        issues.append("可执行代码任务缺少正确配对且标注语言的代码块")
    if requires_inline_complete_source(task, profiles):
        inline_source_chars = sum(
            len(content) for _, content in source_artifact_contents(report)
        )
        if inline_source_chars > FINAL_ANSWER_INLINE_SOURCE_MAX_CHARS:
            issues.append(
                "完整源码超过最终答案内联安全预算，禁止静默截断："
                f"{inline_source_chars}>{FINAL_ANSWER_INLINE_SOURCE_MAX_CHARS}字符"
            )
        elif not _contains_complete_source_artifact(answer, report):
            issues.append("最终答案未内联交付共享工作区中的完整源码")
    if "shared_code_artifact" in profiles and not _code_artifacts(report):
        issues.append("共享代码产物任务未在轨迹工作区生成非空源码文件")
    if (
        isinstance(report, Mapping)
        and bool(
            set(profiles)
            & {"executable_code", "shared_code_artifact", "software_project_delivery"}
        )
        and report.get("artifact_execution_evidence_passed") is False
        and (
            report.get("artifact_execution_evidence_missing_agent_ids")
            or report.get("logical_artifact_registration_passed") is not False
        )
    ):
        owners = report.get("artifact_execution_evidence_missing_agent_ids", [])
        suffix = "：" + "、".join(str(value) for value in owners) if owners else ""
        issues.append("源码制品缺少成功的入口或核心功能执行证据" + suffix)
    if (
        isinstance(report, Mapping)
        and report.get("machine_report_validation_passed") is False
    ):
        detail = "；".join(
            str(value)
            for value in report.get("machine_report_validation_issues", [])
            if str(value).strip()
        )
        if report.get("machine_report_validation_issues") == ["机器可读报告未正式登记"]:
            issues.append("机器可读报告未正式登记")
        else:
            issues.append(
                "机器可读报告存在自报阻断状态或无法由真实轨迹支持的执行声明"
                + ("：" + detail if detail else "")
            )
    if (
        isinstance(report, Mapping)
        and report.get("implementation_contract_required") is True
        and report.get("implementation_contract_acceptance_passed") is False
    ):
        missing = report.get("implementation_contract_acceptance_missing_ids", [])
        suffix = "：" + "、".join(str(value) for value in missing) if missing else ""
        issues.append("当前源码哈希未完成冻结实现契约的全部验收执行" + suffix)
    if "software_project_delivery" in profiles:
        if (
            isinstance(report, Mapping)
            and report.get("logical_artifact_registration_passed") is False
        ):
            missing = report.get("logical_artifact_registration_missing_ids", [])
            suffix = "：" + "、".join(str(value) for value in missing) if missing else ""
            issues.append("软件项目缺少正式逻辑产物登记" + suffix)
        if not re.search(r"(?:运行方式|运行命令|执行命令|python\s+[^\s]+\.py)", answer, re.I):
            issues.append("软件项目交付缺少可复制的运行命令")
        if not re.search(
            r"(?:实际|已执行|运行|测试).{0,24}(?:结果|通过|失败|退出码|输出)",
            answer,
            re.I,
        ):
            issues.append("软件项目交付缺少实际运行或测试结果")
        if "structured_json" in profiles and not _generated_json_reports(report):
            issues.append("软件项目未生成已登记的非空机器可读JSON报告")
    if "feedback_revision_loop" in profiles:
        feedback = feedback_delivery_state(task, answer, report=report)
        labels = {
            "initial": "初始产物",
            "first_test": "首次测试",
            "revision": "修正",
            "retest": "复测",
        }
        missing = [
            labels[name]
            for name in feedback.get("required_stages", [])
            if not feedback.get("stages", {}).get(name)
        ]
        if missing:
            issues.append("反馈闭环缺少阶段：" + "、".join(missing))
    if "visual_explanation" in profiles:
        if not _has_visual(answer):
            issues.append("图示讲解任务缺少可直接查看的完整图示")
        if not re.search(r"频率|时间|输入|输出|通带|横轴|纵轴|图例", answer):
            issues.append("图示缺少坐标、方向或关键标签")
    if "plot_artifact" in profiles and not _image_artifacts(report):
        issues.append("实际绘图任务未在共享轨迹工作区生成非空图片文件")
    if isinstance(report, Mapping):
        if report.get("functional_alias_evidence_passed") is False:
            issues.append("多Agent功能别名缺少绑定Agent的实际合格交付")
        missing_aliases = [
            str(item.get("functional_alias") or item.get("requirement_id") or "未知功能")
            for item in report.get("functional_alias_assignments", [])
            if isinstance(item, Mapping)
            and not _alias_deliverable_visible(task, answer, item)
        ]
        if missing_aliases:
            issues.append(
                "最终答案缺少功能别名对应的可定位产物："
                + "、".join(missing_aliases)
            )
    if "structured_json" in profiles:
        # A registered report is authoritative for the audit-report slot in
        # every task type, not only software_project_delivery.  Inline JSON is
        # retained as a compatibility path for text-only tasks.
        if not _generated_json_reports(report) and not _parseable_json_blocks(answer):
            if _has_json_fence(answer):
                issues.append("JSON代码块不能被标准JSON解析器解析")
            else:
                issues.append("结构化JSON任务缺少已登记报告或完整JSON产物")
    if "executed_json_example" in profiles:
        parsed_blocks = _parseable_json_blocks(answer)
        evidence = (
            report.get("executed_json_evidence")
            if isinstance(report, Mapping)
            and isinstance(report.get("executed_json_evidence"), Mapping)
            else None
        )
        evidence_canonical = str(
            evidence.get("canonical_json") or ""
        ) if isinstance(evidence, Mapping) else ""
        evidence_bound = bool(
            evidence_canonical
            and evidence.get("source_path")
            and evidence.get("source_sha256")
            and any(
                isinstance(binding, Mapping)
                and binding.get("logical_id") == "primary_source"
                and binding.get("valid") is True
                and str(binding.get("path") or "").replace("\\", "/") == evidence["source_path"]
                and binding.get("sha256") == evidence["source_sha256"]
                for binding in report.get("logical_artifact_bindings", ())
            )
        )
        if not parsed_blocks:
            if _has_json_fence(answer):
                issues.append("实际JSON输出示例不能被标准JSON解析器解析")
            else:
                issues.append("实际JSON输出示例缺少完整可解析JSON代码块")
        elif not evidence_bound:
            issues.append("实际JSON输出示例缺少当前源码哈希绑定的权威JSON执行证据")
        elif any(
            _canonical_json(value) != evidence_canonical
            for value in parsed_blocks
        ):
            issues.append("最终答案JSON与当前源码哈希的真实执行JSON不一致")
    return issues


def alias_delivery_contract(alias_key: str) -> str:
    return ALIAS_DELIVERABLE_CONTRACTS.get(
        alias_key,
        "独立交付该功能对应的完整正文；非空占位、计划或字段清单不算完成。",
    )


def alias_output_sufficient(alias_key: str, content: str) -> bool:
    """Reject empty or explicit non-deliveries before alias evidence passes."""

    text = content.strip()
    if len(text) < 120:
        return False
    # Some models print their private tool-call notation as ordinary text when
    # the role has no tools. That is an intention to inspect, not a deliverable.
    if re.search(r"<[｜|]{1,2}DSML[｜|]{1,2}|<tool(?:_call)?\b", text, re.I):
        return False
    non_delivery = re.compile(
        r"(?:本轮|当前|尚)(?:未|没有).{0,12}(?:产出|生成|提供|完成(?:交付|正文|代码|报告))"
        r"|无法.{0,8}(?:提供正文|交付代码)"
        r"|(?:稍后|后续).{0,8}(?:补充|生成|完成)"
        r"|仅(?:提供|给出).{0,8}(?:计划|框架|字段|思路)"
    )
    if non_delivery.search(text):
        return False
    if alias_key == "requirements_analysis":
        if re.search(r"调用\s*(?:inspect_artifacts|run_python)", text, re.I):
            return False
        # A self-contained handoff must let the downstream worker implement and
        # verify the task without another clarification round.
        semantic_groups = (
            r"输入格式|输入文件|输入数据|编码|表头|必需列|参数",
            r"输出格式|输出文件|输出数据|字段顺序|输出编码|返回值",
            r"处理规则|错误规则|错误处理|异常处理|缺失列|空值|重复|非法|边界条件",
            r"验收标准|期望结果|退出码|可判定|测试用例|通过条件",
        )
        return len(text) >= 240 and all(
            re.search(pattern, text, re.I) for pattern in semantic_groups
        )
    if alias_key in {"code_generation", "exercise_development"}:
        return _has_code_block(text)
    if alias_key == "testing":
        return bool(re.search(r"测试|用例", text)) and bool(
            re.search(r"通过|失败|PASS|FAIL|退出码|结果", text, re.I)
        )
    if alias_key == "plotting":
        return bool(re.search(r"图|PNG|SVG|坐标|图例", text, re.I))
    return True

