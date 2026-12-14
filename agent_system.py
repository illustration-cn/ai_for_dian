"""Agent 角色池与 T0-T4 拓扑定义。

当前阶段只负责从 ``Role`` 目录读取角色配置，并按 Router 的选择创建
Agent 网络；不调用大模型，也不执行文件、命令等工具，因此不依赖模型
客户端或沙盒。

运行 ``python agent_system.py --topology T2`` 可查看拓扑实例。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping


# 得到同级 Role 目录。
ROLE_DIRECTORY = Path(__file__).with_name("Role")


class Role(str, Enum):
    """答辩 PPT 中的 8 种 Agent 角色。"""

    GENERALIST = "generalist"
    PLANNER = "planner"
    DEVELOPER = "developer"
    RESEARCHER = "researcher"
    TESTER = "tester"
    INTEGRATOR = "integrator"
    REVIEWER = "reviewer"
    MANAGER = "manager"


# frozen=True 使加载后的角色配置不可修改，避免运行期间意外污染全局配置。
@dataclass(frozen=True)
class AgentSpec:
    """与 MasRouter RoleRegistry 字段兼容的角色配置。"""

    # role 是本项目内部使用的标准角色枚举，由 JSON 文件名推导。
    role: Role
    # name 对应 JSON 的 Name，是角色的英文名称。
    name: str
    # message_aggregation 指定如何聚合其他 Agent 的消息。
    message_aggregation: str
    # description 是发送给该角色的职责和行为提示词。
    description: str
    # output_format 指定该角色的主要输出格式。
    output_format: str
    # post_process 指定主输出生成后的处理方式。
    post_process: str
    # post_description 是执行后处理时使用的附加提示词。
    post_description: str
    # post_output_format 指定后处理结果的输出格式。
    post_output_format: str

    # classmethod 允许直接用 AgentSpec.from_mapping(...) 创建配置对象。
    @classmethod
    def from_mapping(
        # cls 指向 AgentSpec 类本身，用于在方法末尾构造对象。
        cls,
        # data 是从单个角色 JSON 文件解析出的键值映射。
        data: Mapping[str, object],
        # source 只能通过关键字传入，用于推导角色并生成准确的错误信息。
        *,
        source: Path,
    ) -> "AgentSpec":
        """校验一份角色 JSON，并将它转换为 ``AgentSpec``。"""

        # 这些字段与 MasRouter 的 RoleRegistry 读取字段保持一致。
        required = {
            "Name",
            "MessageAggregation",
            "Description",
            "OutputFormat",
            "PostProcess",
            "PostDescription",
            "PostOutputFormat",
        }
        # difference 返回 required 中存在、但 data 中缺失的字段。
        missing = required.difference(data)
        # 只要缺少任意必填字段，就立即拒绝该角色配置。
        if missing:
            # 排序后拼接字段名，使错误输出稳定且便于阅读。
            fields = ", ".join(sorted(missing))
            # 抛出 ValueError，指出具体文件和缺失字段。
            raise ValueError(f"角色配置 {source} 缺少字段：{fields}")

        # 文件名必须是 generalist、planner 等 Role 枚举值之一。
        try:
            # source.stem 去除 .json 后缀，例如 planner.json 变成 planner。
            role = Role(source.stem)
        # Role(...) 在文件名不属于枚举时抛出 ValueError。
        except ValueError as exc:
            # 使用 from exc 保留原异常链，方便调试具体原因。
            raise ValueError(f"角色配置文件名不是有效角色：{source.name}") from exc

        # 逐个校验所有必填字段的值。
        for field_name in required:
            # 按字段名读取对应值；字段存在性已经在上面检查过。
            value = data[field_name]
            # 所有字段都必须是去除空白后仍有内容的字符串。
            if not isinstance(value, str) or not value.strip():
                # 错误信息同时包含文件路径和非法字段名。
                raise ValueError(f"角色配置 {source} 的 {field_name} 必须是非空字符串")

        # 所有校验通过后，创建不可变的 AgentSpec 对象。
        return cls(
            # 使用根据文件名得到的角色枚举。
            role=role,
            # 以下字段分别读取与 MasRouter 一致的 JSON 键。
            name=data["Name"],
            message_aggregation=data["MessageAggregation"],
            description=data["Description"],
            output_format=data["OutputFormat"],
            post_process=data["PostProcess"],
            post_description=data["PostDescription"],
            post_output_format=data["PostOutputFormat"],
        )


def build_role_pool(role_directory: Path = ROLE_DIRECTORY) -> dict[Role, AgentSpec]:
    """读取 Role 目录下的 JSON 文件并建立角色池。"""

    # 在读取文件前确认传入路径确实是一个目录。
    if not role_directory.is_dir():
        raise FileNotFoundError(f"角色目录不存在：{role_directory}")

    # 创建空字典，后续以 Role 枚举为键保存每个角色配置。
    role_pool: dict[Role, AgentSpec] = {}
    # glob 只选取目录中的 JSON 文件；sorted 保证每次读取顺序稳定。
    for path in sorted(role_directory.glob("*.json")):
        # JSON 文本可能存在语法错误，因此单独捕获解析异常。
        try:
            # 明确使用 UTF-8 读取中文提示词，再解析为 Python 对象。
            data = json.loads(path.read_text(encoding="utf-8"))
        # json.loads 在 JSON 语法非法时抛出 JSONDecodeError。
        except json.JSONDecodeError as exc:
            # 转换为面向本模块的错误信息，同时保留原异常链。
            raise ValueError(f"角色配置不是有效 JSON：{path}") from exc
        # 每个角色配置的顶层必须是对象，而不能是数组、字符串等类型。
        if not isinstance(data, dict):
            # 非对象结构无法按字段名读取，因此直接拒绝。
            raise ValueError(f"角色配置顶层必须是对象：{path}")

        # 校验字段，并把原始字典转换成类型明确的 AgentSpec。
        spec = AgentSpec.from_mapping(data, source=path)
        # 如果多个文件推导出同一个 Role，就会造成角色定义冲突。
        if spec.role in role_pool:
            # 拒绝覆盖已有角色，避免错误被文件加载顺序掩盖。
            raise ValueError(f"角色 {spec.role.value} 存在重复配置：{path}")
        # 将本次成功加载的角色加入角色池。
        role_pool[spec.role] = spec

    # 不在这里强制八种角色齐全；创建具体拓扑时再检查它实际需要的角色。
    # 返回当前目录中成功加载的“角色枚举 -> 角色配置”映射。
    return role_pool


# 模块导入时立即加载并校验所有角色，后续创建网络时可以直接复用。
ROLE_POOL = build_role_pool()


# frozen=True 防止拓扑在创建后被意外修改。
@dataclass(frozen=True)
class TopologySpec:
    """拓扑的声明式定义；边 ``(A, B)`` 表示 A 的结果传给 B。"""

    # topology_id 是 Router 输出的标准编号，例如 T0 或 T4。
    topology_id: str
    # display_name 是用于日志和命令行展示的中文名称。
    display_name: str
    # nodes 列出该拓扑需要创建的全部角色节点。
    nodes: tuple[Role, ...]
    # edges 列出有向边，每条边表示 source 的结果可以发送给 target。
    edges: tuple[tuple[Role, Role], ...]
    # mode 提示后续调度器应使用单节点、DAG、循环或中心协调方式运行。
    mode: str


# 连接关系来自开题答辩 PPT 第 16 页。
# 字典键与 topology_id 保持一致，便于用 Router 输出直接查找拓扑。
TOPOLOGIES: dict[str, TopologySpec] = {
    # T0：仅创建一个通用 Agent，由它独立完成任务。
    "T0": TopologySpec(
        # Router 对该拓扑使用编号 T0。
        topology_id="T0",
        # 展示名称对应 PPT 中的“单 Agent”。
        display_name="单 Agent",
        # 单元素元组末尾必须有逗号，否则会被当作普通括号表达式。
        nodes=(Role.GENERALIST,),
        # 单 Agent 不需要与其他节点通信，因此没有边。
        edges=(),
        # single 表示后续只需执行一个节点。
        mode="single",
    ),
    # T1：规划、开发、测试可以分别工作，结果统一发送给整合 Agent。
    "T1": TopologySpec(
        # Router 对该拓扑使用编号 T1。
        topology_id="T1",
        # 展示名称对应 PPT 中的“单向汇聚”。
        display_name="单向汇聚",
        # T1 由三个上游工作角色和一个下游整合角色组成。
        nodes=(Role.PLANNER, Role.DEVELOPER, Role.TESTER, Role.INTEGRATOR),
        # 三条有向边都指向 Integrator，形成多路汇聚结构。
        edges=(
            # 规划结果传给整合角色。
            (Role.PLANNER, Role.INTEGRATOR),
            # 开发结果传给整合角色。
            (Role.DEVELOPER, Role.INTEGRATOR),
            # 测试结果传给整合角色。
            (Role.TESTER, Role.INTEGRATOR),
        ),
        # 该图无环，可以按照 DAG 的依赖顺序运行。
        mode="dag",
    ),
    # T2：任务按照规划、检索、开发、测试、整合的顺序逐级传递。
    "T2": TopologySpec(
        # Router 对该拓扑使用编号 T2。
        topology_id="T2",
        # 展示名称对应 PPT 中的“单向流水线”。
        display_name="单向流水线",
        # nodes 的排列也直观表达了流水线阶段顺序。
        nodes=(
            # 第一阶段负责规划任务。
            Role.PLANNER,
            # 第二阶段根据规划检索和分析资料。
            Role.RESEARCHER,
            # 第三阶段根据上游信息进行开发。
            Role.DEVELOPER,
            # 第四阶段验证开发结果。
            Role.TESTER,
            # 最后整合全部阶段的产物。
            Role.INTEGRATOR,
        ),
        # 每个节点只把结果传给紧接着的下一阶段。
        edges=(
            # 规划结果进入检索阶段。
            (Role.PLANNER, Role.RESEARCHER),
            # 检索结果进入开发阶段。
            (Role.RESEARCHER, Role.DEVELOPER),
            # 开发结果进入测试阶段。
            (Role.DEVELOPER, Role.TESTER),
            # 测试结果进入最终整合阶段。
            (Role.TESTER, Role.INTEGRATOR),
        ),
        # 单向流水线同样是无环图。
        mode="dag",
    ),
    # T3：四个角色只与部分相邻角色双向通信，而不是建立全连接图。
    "T3": TopologySpec(
        # Router 对该拓扑使用编号 T3。
        topology_id="T3",
        # 展示名称对应 PPT 中的“双向稀疏”。
        display_name="双向稀疏",
        # 该拓扑包含规划、开发、测试和独立评审角色。
        nodes=(Role.PLANNER, Role.DEVELOPER, Role.TESTER, Role.REVIEWER),
        # 每组逻辑连接都用两个方向相反的有向边表示双向通信。
        edges=(
            # Planner 可以把规划发送给 Developer。
            (Role.PLANNER, Role.DEVELOPER),
            # Developer 也可以把实现反馈给 Planner。
            (Role.DEVELOPER, Role.PLANNER),
            # Planner 可以请求 Reviewer 检查规划。
            (Role.PLANNER, Role.REVIEWER),
            # Reviewer 可以把评审意见反馈给 Planner。
            (Role.REVIEWER, Role.PLANNER),
            # Developer 可以把实现发送给 Tester。
            (Role.DEVELOPER, Role.TESTER),
            # Tester 可以把失败信息反馈给 Developer。
            (Role.TESTER, Role.DEVELOPER),
            # Tester 可以把测试结果发送给 Reviewer。
            (Role.TESTER, Role.REVIEWER),
            # Reviewer 也可以要求 Tester 补充验证。
            (Role.REVIEWER, Role.TESTER),
        ),
        # 双向边会形成环，因此后续调度器需要轮次和停止条件。
        mode="cyclic",
    ),
    # T4：Manager 位于中心，所有专业角色只通过 Manager 协调。
    "T4": TopologySpec(
        # Router 对该拓扑使用编号 T4。
        topology_id="T4",
        # 展示名称对应 PPT 中的“中心协调”。
        display_name="中心协调",
        # Manager 是中心节点，其余五个角色是被调度的工作节点。
        nodes=(
            # 中心协调节点。
            Role.MANAGER,
            # 负责规划的工作节点。
            Role.PLANNER,
            # 负责检索的工作节点。
            Role.RESEARCHER,
            # 负责开发的工作节点。
            Role.DEVELOPER,
            # 负责测试的工作节点。
            Role.TESTER,
            # 负责独立评审的工作节点。
            Role.REVIEWER,
        ),
        # 使用推导式为每个工作节点自动生成一对双向边。
        edges=tuple(
            # edge 每次分别取得 Manager->worker 和 worker->Manager。
            edge
            # 外层循环依次处理五个工作角色。
            for worker in (
                Role.PLANNER,
                Role.RESEARCHER,
                Role.DEVELOPER,
                Role.TESTER,
                Role.REVIEWER,
            )
            # 每个 worker 与 Manager 之间都生成两个方向的连接。
            for edge in ((Role.MANAGER, worker), (worker, Role.MANAGER))
        ),
        # manager 表示后续应由中心节点决定派发和停止。
        mode="manager",
    ),
}


def validate_topology(spec: TopologySpec) -> None:
    """检查节点、边和模式是否自洽。"""

    # 只允许当前系统已经约定的四种调度模式。
    allowed_modes = {"single", "dag", "cyclic", "manager"}
    # 未知模式无法被后续调度器正确处理。
    if spec.mode not in allowed_modes:
        # 错误中包含拓扑编号和具体非法值。
        raise ValueError(f"{spec.topology_id} 的模式无效：{spec.mode}")

    # 转换为集合，便于检查重复节点和边端点是否存在。
    node_set = set(spec.nodes)
    # 集合会去重；长度变化说明原始 nodes 中存在重复角色。
    if len(node_set) != len(spec.nodes):
        # 同一拓扑不允许重复创建同一种角色节点。
        raise ValueError(f"{spec.topology_id} 包含重复节点")
    # 一个合法拓扑至少需要包含一个 Agent 节点。
    if not node_set:
        # 空拓扑没有执行意义，因此直接拒绝。
        raise ValueError(f"{spec.topology_id} 不包含节点")
    # 边集合长度变小说明同一条边被声明了多次。
    if len(set(spec.edges)) != len(spec.edges):
        # 重复边会导致重复传递消息，因此视为配置错误。
        raise ValueError(f"{spec.topology_id} 包含重复边")
    # 逐条检查每条有向边的起点和终点。
    for source, target in spec.edges:
        # 边的两个端点都必须已经在 nodes 中声明。
        if source not in node_set or target not in node_set:
            # 指出具体非法边，方便快速定位拓扑定义错误。
            raise ValueError(
                f"{spec.topology_id} 的边 {source.value}->{target.value} 引用了未声明节点"
            )
        # 当前五种拓扑都不需要节点向自身发送消息。
        if source == target:
            # 禁止 source 和 target 相同的自环边。
            raise ValueError(f"{spec.topology_id} 不允许自环：{source.value}")


# frozen=True 保证 Agent 身份和角色配置在创建后不被替换。
@dataclass(frozen=True)
class Agent:
    """本次网络中的 Agent 实例；当前只保存身份和角色配置。"""

    # agent_id 在一次运行中唯一，格式为“run_id:role”。
    agent_id: str
    # spec 指向该 Agent 使用的角色提示词和格式配置。
    spec: AgentSpec


# frozen=True 防止运行标识和拓扑被意外替换。
@dataclass(frozen=True)
class AgentNetwork:
    """Router 选定拓扑后创建的 Agent 集合与连接关系。"""

    # run_id 用于区分不同任务或不同实验运行。
    run_id: str
    # topology 保存这次网络使用的节点、边和模式。
    topology: TopologySpec
    # agents 按唯一 agent_id 索引实例，因此同一种 Role 可以出现多次。
    agents: dict[str, Agent]
    # edges 是展开后的实例级连接，边的两个端点都是 agent_id。
    edges: tuple[tuple[str, str], ...]

    def agents_by_role(self, role: Role) -> tuple[Agent, ...]:
        """返回网络中属于指定角色的全部 Agent 实例。"""

        # 过滤实例并保留创建顺序，调用方不需要了解 agent_id 的编码规则。
        return tuple(agent for agent in self.agents.values() if agent.spec.role == role)

    def describe(self) -> str:
        """生成便于人工检查的多行网络说明。"""

        # 直接展示唯一 agent_id，使同角色的多个实例可以被区分。
        node_text = ", ".join(self.agents)
        # 把每条实例级边格式化为 source->target，再连接成一个字符串。
        edge_text = ", ".join(
            # source 和 target 已经是唯一 agent_id。
            f"{source}->{target}"
            # 遍历由角色级边展开得到的全部实例级边。
            for source, target in self.edges
        # 当 edges 为空时，or 表达式将展示“无”。
        ) or "无"
        # 拼接拓扑编号、名称、运行 ID、模式、节点和连接信息。
        return (
            f"{self.topology.topology_id} {self.topology.display_name}\n"
            f"运行 ID: {self.run_id}\n"
            f"模式: {self.topology.mode}\n"
            f"Agent: {node_text}\n"
            f"连接: {edge_text}"
        )


def create_agent_network(
    # topology_id 接收 Router 选出的 T0-T4，也允许传入小写形式。
    topology_id: str,
    # 星号表示后续参数必须使用关键字传入，避免位置参数含义不清。
    *,
    # run_id 默认用于本地预览，正式实验时应传入唯一任务标识。
    run_id: str = "local-preview",
    # role_pool 可注入自定义角色池；不传时使用模块加载的 ROLE_POOL。
    role_pool: Mapping[Role, AgentSpec] | None = None,
    # role_counts 指定每种拓扑角色要创建几个实例；未指定的角色默认为 1 个。
    role_counts: Mapping[Role, int] | None = None,
) -> AgentNetwork:
    """根据 Router 给出的 T0-T4 创建所需 Agent，不执行这些 Agent。"""

    # 统一转成大写，使 t2 和 T2 都可以被识别。
    normalized_id = topology_id.upper()
    # 字典查找可能因为非法拓扑编号失败，因此转换为更清晰的业务错误。
    try:
        # 根据标准拓扑编号取得对应定义。
        topology = TOPOLOGIES[normalized_id]
    # 当 normalized_id 不在 TOPOLOGIES 中时会抛出 KeyError。
    except KeyError as exc:
        # 拼接所有合法编号，为调用方提供可选值。
        valid = ", ".join(TOPOLOGIES)
        # 抛出 ValueError 表示调用参数非法，并保留原异常链。
        raise ValueError(f"未知拓扑 {topology_id!r}，可选值：{valid}") from exc

    # 创建网络前再次检查拓扑本身是否自洽。
    validate_topology(topology)
    # 未注入角色池时复用全局配置，否则使用调用方提供的配置。
    specs = ROLE_POOL if role_pool is None else role_pool
    # 计算拓扑需要但当前角色池没有提供的角色。
    missing_roles = set(topology.nodes).difference(specs)
    # 缺少任何节点配置时都不能完整创建网络。
    if missing_roles:
        # 对缺失角色排序并生成稳定、清晰的错误文本。
        missing = ", ".join(sorted(role.value for role in missing_roles))
        # 指出是哪个拓扑缺少哪些角色。
        raise ValueError(f"创建 {normalized_id} 缺少角色配置：{missing}")

    # 没有传入数量配置时使用空映射，所有拓扑角色都会采用默认数量 1。
    counts = {} if role_counts is None else role_counts
    # 数量配置只能引用当前拓扑包含的角色，避免创建与拓扑无关的孤立实例。
    unexpected_roles = set(counts).difference(topology.nodes)
    # 如果存在拓扑之外的角色，说明调用参数与所选拓扑不一致。
    if unexpected_roles:
        # 把非法角色排序后放入错误信息。
        unexpected = ", ".join(sorted(role.value for role in unexpected_roles))
        raise ValueError(f"{normalized_id} 不包含以下角色：{unexpected}")

    # 记录每种角色创建出的 agent_id，后面据此展开拓扑边。
    agent_ids_by_role: dict[Role, list[str]] = {}
    # 网络实例以唯一 agent_id 为键，同角色的实例不会互相覆盖。
    agents: dict[str, Agent] = {}
    # 按当前拓扑需要的角色逐类创建实例。
    for role in topology.nodes:
        # 未显式指定时，每种角色默认创建一个实例。
        count = counts.get(role, 1)
        # bool 是 int 的子类，因此显式排除 True 和 False。
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"角色 {role.value} 的实例数量必须是大于 0 的整数")
        # 初始化该角色的实例 ID 列表。
        agent_ids_by_role[role] = []
        # 序号从 1 开始，更适合日志展示和人工阅读。
        for index in range(1, count + 1):
            # ID 同时包含运行、角色和序号，保证同一网络内唯一。
            agent_id = f"{run_id}:{role.value}:{index}"
            # 创建实例并保存到以 ID 为键的网络字典中。
            agents[agent_id] = Agent(agent_id=agent_id, spec=specs[role])
            # 保存 ID，供角色级边展开使用。
            agent_ids_by_role[role].append(agent_id)

    # 一条角色级边会展开为两端所有实例之间的笛卡尔积连接。
    expanded_edges = tuple(
        # 例如两个 Developer 指向一个 Tester 时，会得到两条实例级边。
        (source_id, target_id)
        # 先遍历拓扑声明的角色级边。
        for source_role, target_role in topology.edges
        # 再遍历该起点角色的所有实例。
        for source_id in agent_ids_by_role[source_role]
        # 最后遍历该终点角色的所有实例。
        for target_id in agent_ids_by_role[target_role]
    )
    # 返回包含运行标识、拓扑、Agent 实例和实例级边的完整网络对象。
    return AgentNetwork(
        run_id=run_id,
        topology=topology,
        agents=agents,
        edges=expanded_edges,
    )


def main() -> None:
    """处理命令行参数并打印所选拓扑的预览信息。"""

    # 创建参数解析器，并设置命令行帮助中的程序说明。
    parser = argparse.ArgumentParser(description="创建并查看 Agent 拓扑")
    # 注册用于选择 T0-T4 的 --topology 参数。
    parser.add_argument(
        # 参数在命令行中的名称。
        "--topology",
        # 用户未指定时默认预览 T0。
        default="T0",
        # 解析时先转成大写，因此输入 t2 也会得到 T2。
        type=str.upper,
        # choices 让 argparse 自动拒绝 T0-T4 以外的编号。
        choices=tuple(TOPOLOGIES),
        # help 会显示在 --help 输出中。
        help="要创建的拓扑",
    )
    # 注册本次运行标识；该参数可用于区分不同任务的 Agent ID。
    parser.add_argument("--run-id", default="local-preview", help="本次网络标识")
    # 读取并校验用户实际传入的命令行参数。
    args = parser.parse_args()
    # 创建网络，调用 describe 生成说明，并输出到终端。
    print(create_agent_network(args.topology, run_id=args.run_id).describe())


# 只有直接运行本文件时才进入 main；被测试或其他模块导入时不会执行。
if __name__ == "__main__":
    # 启动命令行入口。
    main()
