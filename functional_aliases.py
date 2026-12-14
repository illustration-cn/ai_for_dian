"""Global functional aliases for explicit multi-Agent requests.

The rules in this module are task-independent.  They recognize functions named
in a prompt, match them one-to-one to compatible fixed roles in the selected
topology, and produce auditable aliases.  They do not create new roles, change
topology edges, or inject separate per-Agent subtasks.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Pattern, Sequence

from agent_system import AgentNetwork, Role
from policy_registry import FUNCTIONAL_ALIAS_POLICY_VERSION


@dataclass(frozen=True)
class FunctionalAliasRule:
    key: str
    label: str
    patterns: tuple[Pattern[str], ...]
    compatible_roles: tuple[Role, ...]
    count_pattern: Pattern[str] | None = None


@dataclass(frozen=True)
class FunctionalAliasRequirement:
    requirement_id: str
    alias_key: str
    functional_alias: str
    compatible_roles: tuple[str, ...]


@dataclass(frozen=True)
class FunctionalAliasAssignment:
    requirement_id: str
    alias_key: str
    functional_alias: str
    agent_id: str
    fixed_role: str


@dataclass(frozen=True)
class FunctionalAliasResolution:
    required: bool
    requirements: tuple[FunctionalAliasRequirement, ...]
    assignments: tuple[FunctionalAliasAssignment, ...]
    unmatched_requirement_ids: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "policy_version": FUNCTIONAL_ALIAS_POLICY_VERSION,
            "required": self.required,
            "requirements": [asdict(item) for item in self.requirements],
            "assignments": [asdict(item) for item in self.assignments],
            "unmatched_requirement_ids": list(self.unmatched_requirement_ids),
            "passed": self.passed,
        }


def _patterns(*values: str) -> tuple[Pattern[str], ...]:
    return tuple(re.compile(value, flags=re.IGNORECASE) for value in values)


# Order is significant only for stable audit output.  Role order expresses the
# preferred fixed-role match; backtracking still finds an alternative complete
# one-to-one assignment when the preferred choice would block another alias.
FUNCTIONAL_ALIAS_RULES: tuple[FunctionalAliasRule, ...] = (
    FunctionalAliasRule(
        key="environment_diagnosis",
        label="环境诊断Agent",
        patterns=_patterns(r"环境诊断\s*Agent"),
        compatible_roles=(Role.TESTER,),
    ),
    FunctionalAliasRule(
        key="dependency_diagnosis",
        label="依赖诊断Agent",
        patterns=_patterns(r"依赖诊断\s*Agent"),
        compatible_roles=(Role.RESEARCHER, Role.DEVELOPER),
    ),
    FunctionalAliasRule(
        key="code_diagnosis",
        label="代码诊断Agent",
        patterns=_patterns(r"代码诊断\s*Agent"),
        compatible_roles=(Role.REVIEWER, Role.DEVELOPER),
    ),
    FunctionalAliasRule(
        key="requirements_analysis",
        label="需求分析Agent",
        patterns=_patterns(
            r"需求分析\s*Agent",
            r"Agent.{0,12}(?:分析|梳理)需求",
        ),
        compatible_roles=(Role.PLANNER,),
    ),
    FunctionalAliasRule(
        key="knowledge_analysis",
        label="知识分析Agent",
        patterns=_patterns(
            r"知识分析\s*Agent",
            r"Agent.{0,12}分析.{0,16}(?:需要掌握的知识|知识需求)",
        ),
        compatible_roles=(Role.REVIEWER, Role.TESTER, Role.PLANNER),
    ),
    FunctionalAliasRule(
        key="resource_search",
        label="资料查找Agent",
        patterns=_patterns(
            r"(?:资料查找|资料检索|论文查找|教程查找|检索)\s*Agent",
            r"Agent.{0,16}(?:查找|检索|找).{0,24}(?:资料|论文|教程)",
            r"(?:查找|检索|找).{0,12}(?:入门)?(?:资料|论文|教程)",
        ),
        compatible_roles=(Role.RESEARCHER,),
    ),
    FunctionalAliasRule(
        key="learning_plan",
        label="学习规划Agent",
        patterns=_patterns(
            r"(?:学习规划|计划制定)\s*Agent",
            r"Agent.{0,16}(?:制定|安排).{0,16}(?:学习计划|学习安排)",
        ),
        compatible_roles=(Role.PLANNER, Role.RESEARCHER),
        count_pattern=re.compile(r"两个\s*学习规划\s*Agent", flags=re.IGNORECASE),
    ),
    FunctionalAliasRule(
        key="explanation",
        label="讲解Agent",
        patterns=_patterns(
            r"(?:讲解|教学)\s*Agent",
            r"Agent.{0,20}(?:解释|介绍).{0,24}(?:用途|核心概念|修改建议)",
        ),
        compatible_roles=(Role.PLANNER, Role.REVIEWER, Role.RESEARCHER),
    ),
    FunctionalAliasRule(
        key="exercise_development",
        label="编程练习Agent",
        patterns=_patterns(
            r"(?:练习|编程)\s*Agent",
            r"Agent.{0,24}(?:设计|完成).{0,24}(?:练习|代码小任务|小项目)",
            r"(?:设计|完成).{0,24}(?:练习|代码小任务|小项目)",
        ),
        compatible_roles=(Role.DEVELOPER,),
    ),
    FunctionalAliasRule(
        key="code_generation",
        label="代码生成Agent",
        patterns=_patterns(
            r"代码生成\s*Agent",
            r"Agent.{0,16}(?:生成|编写).{0,12}代码",
        ),
        compatible_roles=(Role.DEVELOPER,),
    ),
    FunctionalAliasRule(
        key="testing",
        label="测试Agent",
        patterns=_patterns(
            r"测试\s*Agent",
            r"Agent.{0,16}(?:测试|检查).{0,20}(?:能否运行|运行结果|测试用例)",
        ),
        compatible_roles=(Role.TESTER,),
    ),
    FunctionalAliasRule(
        key="code_review",
        label="代码检查Agent",
        patterns=_patterns(
            r"代码检查\s*Agent",
            r"Agent.{0,12}检查视频读取代码",
        ),
        compatible_roles=(Role.REVIEWER, Role.DEVELOPER),
    ),
    FunctionalAliasRule(
        key="model_input_analysis",
        label="模型输入分析Agent",
        patterns=_patterns(
            r"模型输入(?:格式)?分析\s*Agent",
            r"Agent.{0,16}(?:分析|检查).{0,16}模型输入格式",
        ),
        compatible_roles=(Role.RESEARCHER,),
    ),
    FunctionalAliasRule(
        key="learning_analysis",
        label="学习Agent",
        patterns=_patterns(r"学习\s*Agent"),
        compatible_roles=(Role.PLANNER, Role.RESEARCHER),
    ),
    FunctionalAliasRule(
        key="data_analysis",
        label="数据分析Agent",
        patterns=_patterns(r"数据分析\s*Agent"),
        compatible_roles=(Role.RESEARCHER,),
    ),
    FunctionalAliasRule(
        key="plotting",
        label="绘图Agent",
        patterns=_patterns(
            r"(?:绘图|画图)\s*Agent",
            r"Agent.{0,12}(?:绘图|画图)",
        ),
        compatible_roles=(Role.DEVELOPER,),
    ),
    FunctionalAliasRule(
        key="summary",
        label="总结Agent",
        patterns=_patterns(r"(?:总结|汇总|整合)\s*Agent"),
        compatible_roles=(Role.INTEGRATOR, Role.MANAGER),
    ),
)


def detect_functional_alias_requirements(
    task: str,
) -> tuple[FunctionalAliasRequirement, ...]:
    """Detect explicit requested Agent functions with global rules only."""

    requirements: list[FunctionalAliasRequirement] = []
    for rule in FUNCTIONAL_ALIAS_RULES:
        if not any(pattern.search(task) for pattern in rule.patterns):
            continue
        count = 2 if rule.count_pattern and rule.count_pattern.search(task) else 1
        for index in range(1, count + 1):
            suffix = f"_{index}" if count > 1 else ""
            label = f"{rule.label}{index}" if count > 1 else rule.label
            requirements.append(
                FunctionalAliasRequirement(
                    requirement_id=f"{rule.key}{suffix}",
                    alias_key=rule.key,
                    functional_alias=label,
                    compatible_roles=tuple(role.value for role in rule.compatible_roles),
                )
            )
    return tuple(requirements)


def _match_requirements(
    requirements: Sequence[FunctionalAliasRequirement],
    network: AgentNetwork,
) -> tuple[FunctionalAliasAssignment, ...] | None:
    """Find a complete one-to-one requirement-to-Agent match, if one exists."""

    candidates: dict[str, list[str]] = {}
    for requirement in requirements:
        ranked: list[str] = []
        for role_name in requirement.compatible_roles:
            ranked.extend(
                agent_id
                for agent_id, agent in network.agents.items()
                if agent.spec.role.value == role_name
            )
        candidates[requirement.requirement_id] = ranked

    ordered = sorted(
        requirements,
        key=lambda item: (len(candidates[item.requirement_id]), item.requirement_id),
    )
    selected: dict[str, str] = {}

    def search(position: int, used_agent_ids: set[str]) -> bool:
        if position >= len(ordered):
            return True
        requirement = ordered[position]
        for agent_id in candidates[requirement.requirement_id]:
            if agent_id in used_agent_ids:
                continue
            selected[requirement.requirement_id] = agent_id
            used_agent_ids.add(agent_id)
            if search(position + 1, used_agent_ids):
                return True
            used_agent_ids.remove(agent_id)
            selected.pop(requirement.requirement_id, None)
        return False

    if not search(0, set()):
        return None
    by_id = {item.requirement_id: item for item in requirements}
    return tuple(
        FunctionalAliasAssignment(
            requirement_id=requirement_id,
            alias_key=by_id[requirement_id].alias_key,
            functional_alias=by_id[requirement_id].functional_alias,
            agent_id=agent_id,
            fixed_role=network.agents[agent_id].spec.role.value,
        )
        for requirement_id, agent_id in selected.items()
    )


def resolve_functional_aliases(
    task: str,
    network: AgentNetwork,
    *,
    required: bool,
) -> FunctionalAliasResolution:
    """Resolve aliases without stopping an incompatible topology from running."""

    if not required:
        return FunctionalAliasResolution(False, (), (), (), True)
    requirements = detect_functional_alias_requirements(task)
    if not requirements:
        return FunctionalAliasResolution(True, (), (), ("no_alias_detected",), False)
    assignments = _match_requirements(requirements, network)
    if assignments is None:
        return FunctionalAliasResolution(
            True,
            requirements,
            (),
            tuple(item.requirement_id for item in requirements),
            False,
        )
    return FunctionalAliasResolution(True, requirements, assignments, (), True)
