# ai_for_dian 项目交接说明

> 用途：把本文件提供给下一次 GPT/Codex 对话，使新对话可以直接继续当前工作，而不必重新梳理历史。
>
> 最近更新：2026-12-14（Asia/Shanghai；工具3.18、交接4.25、交付4.1、实现契约1.2及192项离线测试已核对）

## 0. 2026-12-14 最新完整交接（当前唯一有效，新接手的 AI 必须先读）

### 0.0 当前主目标：为新增八题得到当前策略下的候选拓扑

当前工作的最终目标明确限定为新增的 **Q141、Q142、Q143、Q144、Q145、Q146、Q147、Q148**：
在当前完整策略和固定 T0-T4 下，为每一道题得到可审计的候选拓扑结论。原 140 题（包括 Q074）
不属于这个目标的前置条件；Q074 的稳定性问题保留为独立待办，不能继续阻塞新增八题。

这里的“得到候选拓扑”必须使用项目原有的三阶段自适应选择语义，而不是根据旧实验或人工预期只跑
某一个拓扑：

1. 第一阶段对该题的 T0、T1、T2、T3、T4 各运行和评分一次；
2. 第二、三阶段由 `--adaptive-repeats` 根据质量、失败边界和成本保留候选；
3. 最终记录 `selected`、`oracle_uncertain` 或 `no_qualified_topology`，并保留各阶段候选及理由；其中
   `selected` 或带明确候选集合的 `oracle_uncertain` 才算得到候选拓扑，`no_qualified_topology` 只表示
   本轮选择完成但目标尚未达成，必须依据本轮证据另行诊断或救援；
4. `selected` 要求候选拓扑累计 3/3 通过；`oracle_uncertain` 也属于有效的候选结论，但不能伪称已经
   选出唯一稳定拓扑；
5. 旧实验中的预测（例如 Q145/T4）只能作为诊断先验，八题都必须经过当前策略的 T0-T4 第一阶段，
   不允许按题号直接指定候选拓扑，也不允许用单次 smoke 代替正式候选选择。

八题应使用同一个新的唯一 experiment ID、已批准 Rubric、`repeats=3`、`adaptive-repeats` 和正式评分。
`complex-topology-v2` 中八题的审核文件虽然是 Rubric 2.4、题目要求 1.3 且状态为 approved，但它们
使用加入 context bundle 指纹之前的任务指纹算法，工具指纹也早于当前工具3.6。2026-12-03 将它们
复制到新目录的预检已经证明八题全部不相容：旧任务指纹恰好等于当前描述移除
`context_bundle_fingerprint` 后的值，旧工具指纹为 `bcdf09...`，当前为 `a0c58b...`。因此不得手工
篡改指纹或沿用 approved 状态，必须在新实验目录用 `--rubric-only --regenerate-rubric` 重新生成，
人工审核后再批准。该步骤已于 2026-12-03 完成：Q141-Q148 八份新 Rubric 均为当前任务/工具指纹、
五个维度且通过严格加载验证；Q147 的最终 JSON 验证结果要求经人工审核移到“机器可读结果与可复现
证据”维度。八份状态均为 approved。正式实验现已在
`results/current-adaptive-q141-q148-20261203-122034555` 完整结束：56 条 raw、8 份 evaluation 和全部
汇总/DPO 产物均已生成。该目录属于自适应1.1/交接3.8的历史完整结果，升级到当前自适应1.2/交接3.9
后不得续跑或覆盖；新验证必须使用新的唯一 experiment ID。

本节依据当前代码、`data/tasks.jsonl`、最新 manifest/raw/evaluation、救援汇总和 2026-12-06 的完整离线测试
重新核对。它取代后面两个历史快照。后文旧版本号、旧命令、旧任务数量和旧结果仅供追溯，不得用来
覆盖本节。

### 0.1 项目目标和当前实验边界

项目当前共有 148 道任务。目标不是寻找一个全局最佳拓扑，而是对每道题在固定 T0-T4 中选择：

1. 满足题目必答项、上下文、多 Agent、真实产物和最终答案质量门槛；
2. 在重复运行中达到稳定性要求；
3. 在合格拓扑中选择实际生成 Token 成本较低者；
4. 保存 raw、Rubric、evaluation、Oracle、工具证据、产物哈希和 DPO 数据。

当前不可随意改变的实验不变量：

- 执行与 Judge 均为 `deepseek-flash / thinking disabled`。
- T0-T4 的节点、边和调度模式固定，不能为单题增删角色或重画拓扑。
- Manager 和 Integrator 的职责不变；允许向 Manager 注入程序生成的功能别名绑定表，但不允许
  Manager 冒充下属角色交付。
- 功能别名是全局、题号无关的语义规则；不建立逐题角色映射，不注入额外独立任务。
- 同题全部拓扑和重复必须共用同一份已批准 Rubric。
- 正式资格默认看最终答案：加权总分不低于 4.0，且每个维度不低于 4.0；再叠加多 Agent、上下文、
  功能别名、产物登记和执行证据等确定性硬门槛。
- 图片、绘图和视觉解释类任务当前按类型暂缓；Q100 按用户要求暂不处理。
- 不读取或输出 `.env` 密钥；未经用户明确授权，不启动新的大批量付费调用。

### 0.2 当前唯一策略来源

策略常量已经从多个模块分散定义改为由 `policy_registry.py` 集中管理。`run_experiment.py` 导入时只
解析一次 `ACTIVE_POLICY`，随后把不可变快照和 SHA-256 指纹写入 manifest、raw 和救援计划，避免
长任务运行途中代码更新后悄悄混入新策略。

当前策略：

| 项目 | 当前值 |
|---|---:|
| 工具策略 | 3.18 |
| 角色工具策略 | 1.6 |
| 功能别名策略 | 1.1 |
| 交接策略 | 4.25 |
| 交付类型策略 | 4.1 |
| 实现契约策略 | 1.2 |
| 上下文预加载策略 | 1.0 |
| finalizer | 3.2 |
| Rubric策略 | 2.4 |
| 评价策略 | 3.4 |
| 题目要求策略 | 1.3 |
| 自适应策略 | 1.3 |
| 正式产物输出目录 | `deliverables` |
| 每个 task/topology/repeat 保留的真实执行 attempt | 6 |
| finalizer说明正文生成目标 | 8,000字符（超出只记录，不作为资格硬门槛） |
| 最终答案内联源码安全预算 | 60,000字符 |
| 救援稳定性目标 | 5 次中至少 4 次通过 |
| 当前策略指纹 | `b667e794e088c5f95276e79ac11792d2eb56945557c7c3e9d65a40c5eecae61d` |

运行前 `validate_runtime_config()` 会直接拒绝不符合当前策略的执行/Judge模型或思考模式；这不再只是
文档建议。`validate_execution_plan()` 还会在首次付费请求前检查逻辑交付物 ID、owner、依赖、诊断
fixture、结构化 JSON 报告和诊断任务所需的工具输出上限。

### 0.3 当前任务集事实

`data/tasks.jsonl` 当前统计：

```text
任务数                         148（Q001-Q148）
schema_version                 1.3
动态Rubric任务                 148/148
必答项非空                     148/148
必答项总数                     640
requires_multi_agent           18题
context_required               18题
登记assets                     18题
```

18 道多 Agent 题为：Q071、Q072、Q073、Q074、Q077、Q078、Q079、Q136、Q137、Q138、
Q141-Q148。新增八题已经进入正式任务集，不再是仓外候选 JSON。

18 道上下文题为：Q006、Q047、Q048、Q049、Q050、Q054、Q074、Q076、Q078、Q093、Q094、
Q133、Q134、Q135、Q137、Q138、Q139、Q140。对应 assets 均已登记。

Rubric 审核状态：

- `results/rubric-review-v1`：Q001-Q140 共 140 份，全部 approved；
- `results/complex-topology-v2`：Q141-Q148 共 8 份，全部 approved；
- 最新 Q074 正式实验目录中已复制 1 份 approved 审核文件。

### 0.4 固定拓扑和调度语义

| 拓扑 | 模式 | 角色 | 边/调度 |
|---|---|---|---|
| T0 | single | generalist | 单节点独立完成 |
| T1 | dag | planner、developer、tester、integrator | 三个上游并行汇聚到 integrator，上游之间不直接交接 |
| T2 | dag | planner、researcher、developer、tester、integrator | 单向流水线逐级传递 |
| T3 | cyclic | planner、developer、tester、reviewer | 稀疏双向反馈，多轮执行，无 integrator |
| T4 | manager | manager、planner、researcher、developer、tester、reviewer | Manager 先分派，工作节点并发，Manager 每轮汇总和转发 |

当前代码虽然支持同一固定角色创建多个实例，但正式拓扑默认每种角色一个实例；功能别名不会自动新增
重复角色。若一个题要求两个同功能 Agent，而现有拓扑无法一对一绑定，拓扑仍可保留诊断轨迹，但
功能别名资格门槛失败，不能成为合格拓扑。

### 0.5 角色边界

- Generalist：仅用于 T0，独立完成需求、产物和验证，不得伪造多角色协作。
- Planner：只做需求编号、拆分、依赖和验收标准，不编写实现或伪造测试。
- Researcher：读取资产/检索/核对来源和比较方案，不替代 Developer 或 Tester。
- Developer：实现、集成、按反馈修改同一正式产物；不得代替 Tester 宣布通过。软件交付预算不足时
  必须优先生成并登记可导入、可调用的 `primary_source` 主入口，再处理 fixture。
- Tester：针对指定路径和当前哈希执行真实测试，记录命令、输入、退出码和 stdout/stderr；失败形成
  编号缺陷并交回 Developer，不另写替代实现。
- Reviewer：静态/证据评审，不把审查冒充运行测试，也不直接替 Developer 改代码。
- Integrator：只验收、选择和编排上游真实产物；建立必答项覆盖矩阵，不能补造上游没有的事实、代码
  或测试。现在具有受控的产物检查、登记和文本写入工具，不再是完全无工具角色。
- Manager：只协调、跟踪、转发反馈、选择唯一集成版本和决定关闭；不能代写专业产物。现在可查看、
  登记和整理产物，并接收功能别名权威绑定表，但专业角色缺失交付时仍必须让绑定 Agent 恢复，不能
  由 Manager 补写掩盖。

### 0.6 当前工具集合和角色权限

工具已经从旧文档中的“读文件、Python、搜索、抓取”扩展为完整的产物生命周期：

```text
读取：list_task_assets, list_files, read_file, search_files
执行：run_python
合同验证：verify_registered_entrypoint
联网：web_search, fetch_url
产物：inspect_artifacts, register_artifact, write_text_file, replace_artifact_text
```

没有任意 Shell 工具。默认 CLI 为工具总开关开启，Python/网页抓取/网页搜索也默认开启；角色级权限再
收窄能力。正式 Q074 当前实验显式关闭了 web fetch/search，因为该题只需要本地上下文。

角色级工具策略：

| 拓扑 | 联网角色 | 可执行/写正式产物 | 只做产物管理或只读 |
|---|---|---|---|
| T0 | generalist | generalist | — |
| T1 | planner | developer、tester | integrator 管理产物 |
| T2 | researcher | researcher、developer、tester | integrator 管理产物；planner 无工具 |
| T3 | reviewer | developer、tester | reviewer 可读和检查产物；planner 无工具 |
| T4 | researcher | researcher、developer、tester | manager 管理产物；reviewer 只读/检查；planner 无工具 |

功能别名可按全局规则给绑定角色追加本地执行和产物工具，但不会追加网络工具，也不会改拓扑边。

Tavily 支持 `TAVILY_API_KEY` 和代码中的 `TAVILY_API_KEY_BACKUP`。主 key 遇到计划额度耗尽类状态
（如 HTTP 432）会标记不可用并切换备用 key；普通限流不应被误判为永久耗尽。注意 `.env.example`
目前尚未列出 `TAVILY_API_KEY_BACKUP`，这是文档示例与实现的小缺口，不代表代码不支持。

### 0.7 上下文、团队资料和输出边界

上下文题不再依赖 Agent 自己决定是否调用 `read_file`：运行器在任何模型请求前确定性读取全部
`required_context_files`，限制单文件 5 MB、总计 20 MB、必须是 `data/` 内 UTF-8 文件；随后以
只读 `context://` 块注入所有 Agent，并把路径、大小、SHA-256 和 bundle fingerprint 写入 manifest/raw。
上下文内容变化会使旧 raw 缓存失效。

涉及“团队、Dian、项目组、小组、研究组、各组、加入某组”或正式组名的题，仍会匹配并把
`teaminfo.txt` 作为高优先级系统事实注入所有相关 Agent；资料冲突时以 teaminfo 为准，资料未说明的
内容不得猜测。该能力仍然有效。

工具策略 3.10 保留严格输出边界，并补充长文本工具协议：

- 预加载上下文和原始资产只读；
- Agent 新文件只能写入本次 attempt 的 `workspace/deliverables/`；
- 正式源码、JSON、fixture 必须登记逻辑身份，临时 probe/selftest/tmp 路径不能冒充正式产物；
- 修改登记产物时使用 owner 限制和原子替换；
- 执行证据绑定到执行后的文件哈希，之后修改文件会自然使旧执行证据失效；
- 入口验证必须实际调用登记入口并断言返回行为，只导入、打印符号、算哈希或匹配源码文字不算测试。
- `write_text_file` 的正式长文件按不超过5,000字符分块；首块 overwrite、后续块 append，每块都重复
  同一 path 和 logical_id；未完成块`finalize=false`，最后一块`finalize=true`后才原子校验和登记。
  工具参数JSON损坏时不会猜测或写入残片；连续两次失败会强制提示紧凑分块。
- 模型接口的标准瞬时状态以及Cloudflare 520-524均在当前请求内指数退避重试；401等不可恢复4xx仍
  立即失败。该修复来自`handoff48-smoke-q146-t4-20261211-204343115`中后段HTTP 522，避免已经完成
  多轮Agent协作后因一次网关波动丢弃整条轨迹。

### 0.8 功能别名、逻辑交付物和交接完整性

功能别名当前可识别环境诊断、依赖诊断、代码诊断、需求分析、知识分析、资料检索、学习规划、讲解、
编程练习、代码生成、测试、代码检查、模型输入分析、学习分析、数据分析、绘图和总结等功能。解析采用
一对一回溯匹配，优先相容固定角色；无相容角色时不新增角色、不改变拓扑，而是记录 unmatched 并使
该拓扑协作资格失败。

交接策略 4.4 强调“语义完整而非固定格式”：不强制标题、字段顺序或措辞，但必须让下游识别实际
交付、对应需求、状态、依据、未解决项和下一步。文件任务还必须交接真实路径、当前 SHA-256、运行
命令/结果；文本任务不会为了格式被迫创建无意义文件。

软件任务会按题意解析逻辑交付物，而不是按题号硬编码，包括：组件源码、`primary_source`、
`machine_readable_report`、`verification_fixture`、只读保持证据和可重复性证据。每项都有唯一 owner、
依赖和路径锁定策略。诊断主入口通常要求 `diagnose(project_dir, error_log)` 公共合同，并由确定性
`verify_registered_entrypoint` 收口。

T4 包含以下通用恢复策略：

1. Manager 收到权威别名绑定和逻辑交付物清单；
2. 组件 owner 分别交付，不允许 Developer 逐个重写所有组件；
3. Developer 集成公共主入口，预算不足优先保住主入口；
4. Tester/Reviewer 基于当前登记路径和哈希验证；
5. 缺少绑定 Agent 证据时，程序发起定向恢复轮；Manager 只能转发，不能替补；
6. 软件收口阶段检查主入口是否引用依赖组件、Manager 是否检查当前哈希、机器可读报告是否真实登记；
7. 只有任务实际声明冻结公共入口和正式验证夹具时，Manager 才调用诊断型确定性入口验证器；普通
   CLI/代码题继续由绑定 Tester 验证最终哈希，避免把不适用工具的必然失败记到 Manager；
8. `primary_source` 只有在实现 owner 与独立 Tester 都对同一哈希留下成功行为执行证据后，才成为
   “最后已验证版本”内存检查点。后续改写必须重新完成同样验证；最终收口仍未闭环时，程序原子恢复
   检查点字节和绑定，使最终源码与旧的有效哈希证据重新一致，不额外创建任务输出文件；
9. Tester必须对当前正式源码建立确定性行为判据，但不要求使用或保留字面Python `assert`。`assert`、
   `unittest`、条件失败抛错或非零退出均可；只导入、打印、算哈希或检查文件存在仍不算证据。临时
   测试代码不登记、不进入最终答案，临时输入输出只能位于`deliverables/.runtime/`；
10. `run_python`沙箱禁止子进程，因此行为证据阶段在运行前拒绝`subprocess`、`Popen`、`os.system`、
    spawn和`multiprocessing.Process`，并要求用`importlib`直接加载当前正式源码、调用`main(argv)`或
    公开业务接口。普通`.read()`、源码存在断言和源码打印均归为探针，不能冒充行为执行。
11. 交接4.3要求行为测试先从公开`build_parser()/format_usage()`、`--help`或`public_contract`确认真实
    参数层级；argparse usage中位于`<command>`之前的全局选项必须放在子命令之前。工具会把
    `unrecognized arguments`与当前源码哈希绑定，返回确定性纠错；同一哈希再次采用已知错误的字面
    argv顺序时在执行前拒绝，源码变化后旧接口失败记录自动失效。该机制不放宽行为判据。

交接4.5延续交接4.4且不改变上述 T4 Manager 流程，补齐非 Manager 软件拓扑的共同收口能力：T1/T2/T3 在原有
拓扑轮次结束后，按照“组件源码—主源码—fixture—当前哈希行为执行—JSON报告”的依赖顺序，给既定
owner 最多两次定向补交机会，最后仅让既有 Integrator 做一次只读综合；不增加角色、边或逐题任务。
同时行为证据门禁进一步拒绝 `inspect.getsource`、`getattr`、`dir`、`signature` 与源码哈希混合探针；
只有真实调用当前登记入口并对返回结果建立确定性判据才算执行证据。没有冻结公共入口与正式 fixture
时，Manager 不再因题型属于 software_project_delivery 就被强制列为执行 owner。

2026-12-11 根据 Q141/T2 当前 raw 修复了非 Manager 收口的阶段门禁冲突：当同一个既有 Developer
同时承载功能组件和 `primary_source` 时，旧4.4在“组件源码”阶段错误开启主入口优先门禁，导致组件
必须先于主入口、却又被要求等待主入口的确定性死锁。交接4.5明确只在“剩余主源码”和 fixture 阶段
启用主入口优先；组件阶段保持关闭，严格落实“组件→主入口→fixture”的既定依赖顺序。不新增角色、
边、逐题映射或独立任务。

交接4.6继续保持固定拓扑和角色职责，修复 T4 报告收口的 owner 错配：只要 manifest 声明
`machine_readable_report`，程序就按该逻辑产物的实际 owner 调用既有 Agent；报告归 Developer 时不再
错误交给 Manager，验证失败时也必须生成报告并如实记录失败，而不是跳过。执行证据恢复会注入程序
生成的当前路径、SHA-256和已识别公开入口，要求验证脚本字面引用正式路径，并给 inspect/首次失败后
的纠正调用保留有限工具轮次；门禁仍拒绝只导入、探测、打印或哈希检查。

交接4.8根据`handoff47-smoke-q146-t4-20261211-152814625`纠正交接4.7的错误假设：该raw中的
`migrate_config.py`虽然语法可编译，但正文在`migrate()`返回后结束，缺少CLI、写出与回滚等题目要求；
语法成功不能证明语义完整。因此调度器不再把任何`finalize=false`分块自动登记。只有owner明确使用
`finalize=true`完成最终写入，或显式调用`register_artifact`，逻辑产物才可绑定；之后仍须由当前哈希上
的真实入口/核心行为执行证据证明源码可用。这样既不把截断文件误当成完整源码，也不依赖模型在正文
中声称“已完成”。

### 0.9 finalizer、交付门槛、评分和成本

finalizer 2.9 只可整理真实 Agent 已有内容，不可补造事实或协作。对于明确要求完整实现/完整代码的
可执行代码题，模型只生成不超过8,000字符的需求、证据、测试边界和运行说明；程序随后从正式绑定中
读取通过SHA-256校验的源码，按文件语言确定性追加完整代码块。源码不再进入finalizer提示词，也不靠
模型复述。内联源码总量超过60,000字符时明确失败并禁止静默截断；软件/代码/JSON题仍会追加产物附录。
不可修复的执行或登记失败不能靠改写正文洗白；但不再因此连带跳过可修复的截断、结构和别名展示。
软件项目正文目标也统一为8,000字符。8,000字符现为生成目标和观测指标，超出会写入
`prose_budget_exceeded`，但不再单独触发资格失败或额外finalizer修复；完整源码和最终答案的硬预算仍保留。

交付策略3.8继续区分“完整源码”和“存在可执行实现”：只有题目明确要求完整源码时才确定性追加
全部哈希校验源码；其他可执行代码题追加有界的接口摘录、正式路径和SHA-256，配合真实执行结果证明
实现存在，避免为满足代码块展示而把整个项目塞入最终答案。3.6另外把机器审计JSON报告与程序实际
JSON输出示例拆成两个收口槽：前者必须是已登记、可解析的正式报告文件；后者必须有已登记源码的成功
执行证据，并在最终答案中保留严格行首配对、可被标准解析器读取的独立`json`围栏。审计报告不能替代
实际输出示例，`json.loads(...)`、伪围栏、注释和省略号也不能通过。3.7进一步要求最终答案中每个
可解析JSON围栏规范化后都必须与当前源码哈希的权威执行JSON完全相等；只是格式合法、字段臆造或
“一真一假”并存都不能通过。finalizer3.1会删除模型自行生成的JSON围栏，只注入该权威值。

交接4.9清理了交接4.1之后仍残留在两个T4专用阶段中的“行为assert/Python assert”旧措辞，全部统一
为“确定性行为判据”。字面`assert`不是硬要求；`unittest`、根据入口返回值条件抛错或非零退出同样
有效。恢复提示现在给出`module.main(argv)`直接调用和自动失败分支的最小结构，禁止把入口另存为`fn`
后只打印结果。门禁没有放宽：只导入、列符号、打印返回码、检查哈希或文件存在仍不能证明业务正确。
finalizer3.1还会从Tester（有合格候选时优先）或实现owner针对当前正式源码哈希的成功
`run_python` stdout中确定性提取完整JSON，记录来源Agent、轨迹/工具调用位置和规范值哈希；旧源码
哈希、无确定性行为判据的运行或无关角色JSON都不会采用。

交付策略 3.4 将失败分为 existence、execution、presentation 三层，并检查：

- 真实源码/图片/JSON是否存在；
- 逻辑产物是否登记且 owner/path/hash 正确；
- 主入口或核心行为是否被当前哈希上的真实执行证据覆盖；
- 反馈闭环是否包含首次产物、首次测试、必要修正和复测，或有证据的“无需修正”；
- 功能别名绑定 Agent 是否真正交付，而非计划、占位、伪工具标记或未来承诺；
- 最终答案是否保留运行命令、实际结果、完整代码/JSON和多 Agent 可见交付。

Rubric 仍为每题动态五维，人工审核只允许调整 requirement coverage；正式运行应使用
`--require-approved-rubrics`。`--rubric-only` 只生成映射审核文件，不能与
`--require-approved-rubrics`、`--no-evaluate`、`--rescore` 或 `--refinalize` 混用。
评价3.4统一了条件式闭环和源码交付的Judge语义：首次真实测试全部通过时，条件式“发现问题后修改”
分支属于未触发，不得因没有虚构失败、修改和复测而扣分；正式源码若在最终答案中给出已登记路径、
SHA-256及针对该制品的成功执行证据，即视为已交付，不要求为评分重复粘贴完整大文件，除非题目明确
要求在答案正文内联源码。没有登记身份或执行证据的单纯路径/口头声明仍不算交付。

旧交接曾写“废弃重跑 Token 尚未进入选择成本”，现在已不成立。当前代码先把
`discarded_attempt_tokens` 加入 `total_tokens`，并把废弃模型请求和工具调用也累计后再写 summary；
拓扑汇总和选择仍按 `mean_total_tokens`，因此实际已包含为得到成功轨迹发生的基础设施重跑成本。

### 0.10 两套重复运行语义必须区分

当前代码同时保留两套机制：

1. 通用 `run_experiment.py --adaptive-repeats` 仍强制 `--repeats 3`，默认 `min_pass_rate=1.0`，用于
   旧的三阶段自适应筛选；
2. `run_rescue_experiment.py` / `run_delivery_rescue.py` 从当前策略快照读取 5 次、至少 4 次，命令使用
   `min_pass_rate=0.8`。

因此不能笼统说所有 `run_experiment.py` 都自动执行 4/5。当前策略快照声明 5/4，但普通 CLI 默认仍是
`repeats=1`；正式救援必须显式传 `--repeats 5 --min-pass-rate 0.8`，或通过救援脚本生成命令。这个
双轨状态是后续需要统一或至少持续明确记录的实验风险。

### 0.11 唯一执行目录和保留规则的真实含义

每次真正调用拓扑模型前，代码在当前 `task/topology/repeat` 的 artifacts 根下创建：

```text
attempts/attempt-<UTC时间>-<随机ID>/workspace/deliverables/
```

缓存命中不会创建 attempt。同一个 task/topology/repeat 最多保留最近 6 个 attempt，创建第 7 个时仅
删除该 attempts 根下最旧目录，并验证目标没有越界。这个规则**不是**“整个 results 下同一模型只保留
6个 experiment目录”；人工命名的 experiment 目录不会自动清理。因此旧交接中“模型总目录不超过6”
如果被理解为 results 全局目录，是不准确的。

### 0.12 当前结果总览

原 140 题基线 `rubric-review-v1`：

```text
selected                 122
oracle_uncertain          16
no_qualified_topology      2（Q073、Q100）
selected分布：T0=112，T1=8，T3=1，T4=1
```

基线中的 16 个 uncertain 为 Q006、Q013、Q024、Q060、Q071、Q072、Q074、Q077、Q086、Q088、
Q093、Q094、Q099、Q136、Q137、Q138。后续 rescue v2-v6 已分别为 Q006、Q013、Q024、Q060、Q071、
Q072、Q077、Q086、Q093、Q094、Q099、Q136、Q137 找到选择；Q073/Q088/Q138 因视觉类型暂缓，
Q100暂不处理。非视觉未收口核心仍是 Q074。

新增八题首轮历史完整实验 `current-adaptive-q141-q148-20261203-122034555`：Q145 选择 T4，3/3 通过，
最终答案均分 4.3333；Q141、Q142、Q143、Q144、Q146、Q147、Q148 为
`no_qualified_topology`。Q141、Q147 已重新正式评分，未再出现旧 Judge JSON 解析异常，因此不要继续
依据旧 failure 修改解析器。八题共 56 条 raw、25,063,069 个已记录执行/finalizer Token、2,043 次
模型请求；Judge Token 当前没有独立计数。七个未选题第二、三阶段都错误重试 T0，共浪费 14 条轨迹、
1,084,325 Token 和 108 次模型请求。原因是硬门槛将确定性不兼容拓扑置零后，旧自适应兜底在全零时
按插入顺序选中 T0；自适应1.2先排除了确定性结构硬门槛失败，但后续完整实验又证明普通交付失败
导致的全零并列仍会误选，自适应1.3才补齐该兜底排序。
2026-12-06 核对时没有正在运行的 Python 实验进程。

2026-12-10 的 `handoff44-overnight-smoke-q141-q144-q146-q148-20261210-015557853` 只完成
Q141/T0-T3 四条不评分 raw，记录3,208,110 Token；Q141/T4仅留下未完成 attempt，Q144/Q146/Q147/Q148
没有开始。四条均未通过交付门槛，其中T2已通过别名解析和交付证据，但缺少
`code_diagnosis_component`、`verification_fixture`登记及Researcher执行证据。raw证明其Developer同时
拥有组件和主入口时遭遇上述4.4门禁死锁，因此已升级交接4.5；该不完整目录不得作为候选结论。

2026-12-08 的 `policy39-smoke-q143-t4-20261208-102357215` 使用交接3.9/交付3.3/finalizer2.5完成
Q143/T4单次正式评分。源码登记、最终哈希执行证据、功能别名均通过，证明交接3.9修复有效；唯一
确定性失败是最终答案没有Python实现代码块，最终答案3.4667、最低维度2.0、资格分归零。根因是旧的
“必须内联完整源码”措辞识别只覆盖“完整代码”，没有覆盖Q143的“完整实现”。现已升级交付3.4和
finalizer2.6：源码不再让模型复述，而是在模型说明后从哈希校验正式产物中确定性追加。用该smoke的
同一raw纯离线回放，16,556字符源码使答案由12,005增至28,619字符，Python围栏、逐字源码和全部交付
检查均通过。2026-12-08再次核对时没有正在运行的Python实验进程。

同日 `finalizer26-smoke-q143-t4-20261208-112604180` 证明确定性源码追加成功且Judge最终答案均分
4.4667，但资格仍失败：Developer与Tester共同验证过的rev1随后被Developer的未闭环rev2/rev3覆盖，
最终哈希没有双方执行证据；说明正文10,526字符又被旧8,000字符硬门槛判失败。交接4.0/finalizer2.7
已经分别加入最后已验证源码回退和正文预算软化；132项离线测试全部通过，尚需新的Q143/T4付费smoke
验证真实轨迹。

`handoff40-finalizer27-smoke-q143-t4-20261208-163301915` 使用交接4.0/finalizer2.7完成一次正式评分：
最终答案37,350字符，完整源码25,601字符已确定性追加，正文11,560字符超出8,000目标但未再误判；
Judge最终答案4.3733且五维为4/4/4/5/5。唯一失败是最终源码哈希只有Developer成功行为证据，Tester
恢复脚本按旧提示写入`selftest_tmp/`被输出边界拒绝，随后无字面`assert`的脚本又被过严门禁拒绝。
该轨迹从未形成双方共同验证的同一哈希，因此`verified_artifact_restorations=[]`是正确行为，不是回退
失效。交接4.1现已统一为“确定性行为判据而非字面assert”，并固定运行期目录为
`deliverables/.runtime/`；完整源码内联、哈希存在性和60,000字符硬预算均未改变。133项离线测试通过。

`handoff41-smoke-q143-t4-20261208-235813148` 使用交接4.1再次正式评分：最终答案4.5333，五维
5/4/4/5/4，完整源码15,584字符已追加，最终答案25,563字符，正文9,921字符超目标但未误判。唯一硬
失败仍显示Tester缺最终哈希执行证据。raw证明4.1的确定性判据和`.runtime`路径已生效，真实失败是
Tester连续使用被沙箱禁止的`subprocess.run`；同时Developer仅用`assert exists + open().read()`读取
源码却被误记为行为证据，暴露`.read()`探针漏排除。交接4.2已在运行前拒绝进程生成API、明确直接
import调用，并将`.read()`归入探针；源码内联与assert策略未再修改。134项离线测试全部通过。

`handoff42-smoke-q143-t4-20261209-002513794` 使用交接4.2完成一次正式评分：最终答案4.7333，五维
5/4/5/5/5，完整源码19,631字符已确定性追加，正文7,515字符，finalizer与Judge均已通过。唯一硬失败
是Developer和Tester缺少最终哈希成功行为证据。raw证明子进程预拒绝和`.read()`探针排除都正确；
八次直接导入测试均把argparse全局`--file`错误放在子命令之后，得到`unrecognized arguments`，所以
业务路径一次也未成功执行。Agent最后虽从usage识别正确顺序，但工具预算已经耗尽。交接4.3现已要求
调用前确认公开parser/usage，并按源码哈希记录接口失败、在首次失败后返回纠错、在运行前拒绝相同
错误argv排列；不改变assert语义、执行证据标准、源码内联或Judge。135项离线测试全部通过。

`handoff43-adaptive-q141-q148-20261209-012626288` 已在交接4.3/自适应1.2下完整结束，不是中断目录：
共56条raw、8份evaluation、34,574,501个执行/finalizer Token、2,770次模型请求和2,441次工具调用。
Q145/T4再次以3/3通过被选定，最终答案均分4.4048；其余七题仍为`no_qualified_topology`。Q143/T1
三次Judge均通过（4.80/4.64/4.7333），但正式交付因Developer/Tester执行证据或登记未闭环而失败；
Q142/T4有两次名义交付通过但Judge未过；其余任务主要仍缺源码、JSON报告或当前哈希执行证据。
本轮还暴露出：当全部候选被交付硬门槛归零时，自适应1.2仍会按插入顺序兜底，以及源码哈希配合
`getsource/getattr/dir`仍可形成执行证据假阳性。交接4.4/自适应1.3已分别修复非Manager产物收口、
反射探针和全零候选排序；该历史目录不得用新代码续跑或覆盖。

### 0.13 Q074 最新实验（已取代旧 handoff 中的 rescue-v9 单次结论）

2026-12-02 的 Q074/T4 演进：

| 实验 | 策略 | 结果 |
|---|---|---|
| `current-smoke-q074-t4-...` | 工具3.5/交接3.5/交付3.1 | 失败：执行证据、JSON登记和实际结果缺失 |
| `policy32-smoke-q074-t4-...` | 工具3.5/交接3.6/交付3.2 | 单次交付通过 |
| `context-preload-smoke-q074-t4-...` | 加上下文预加载1.0、交接3.7 | 失败：多角色执行证据和JSON登记缺失 |
| `readonly-output-smoke-q074-t4-...` | 当前工具3.6/交接3.8/交付3.3 | 单次交付通过 |
| `formal-q074-t4-20261202-204628857` | 当前完整策略，计划5次 | 只完成 r0-r2 后停止，无活动 Python 进程 |

正式目录当前 raw：

- r0：失败；Manager 缺少主产物成功执行证据，机器可读 JSON 未正式登记；
- r1：失败；Tester 缺少当前正式源码的成功执行证据；
- r2：交付门槛通过；
- r3、r4：不存在；
- 因执行阶段未完成，目录中尚无 evaluation、summary 或 selected_topologies。

这一轮已经有 2 次失败，所以即使 r3、r4 全通过也最多 3/5，数学上不可能达到 4/5。不要把继续运行
这个目录描述为“仍可能获得稳定合格拓扑”。如仅为收集波动样本可以续跑；如目标是获得合格拓扑，
应先对 r0/r1/r2 做同策略差异诊断，实施题型通用而非 Q074 特判的修复，升级相应 policy，再用新
experiment ID 从头运行 5 次。

### 0.14 Q141-Q148 当前状态

最新交付验证目录为
`results/handoff45-long-smoke-q141-q148-20261211-024147737`。它使用交接4.5、`--no-evaluate`，
覆盖除已选定Q145外七题的T0-T4，共35条raw，消耗21,359,775 Token；已完整结束且当前无运行进程，
没有Judge/evaluation。确定性交付通过的是Q142/T2、Q143/T2、Q143/T4。该轮证明交接4.5已解除
非Manager组件阶段死锁，但剩余失败集中在：正式入口行为证据、T4报告owner收口、长工具参数JSON和
finalizer截断后的展示修复。该批结果是修复前证据，不能代表当前4.8/3.6/2.9策略已经验证通过。

随后`results/handoff46-smoke-q146-t4-20261211-151228140`使用工具3.7/交接4.6完成Q146/T4单次
不评分smoke：697,944 Token、69次模型请求、48次工具调用；没有活动进程。Developer实际生成了
`deliverables/migrate_config.py`（15,286 bytes，SHA-256 `a685a2b4...a434`），但所有正式分块都标为
`finalize=false`且没有最后登记，所以`primary_source`与`machine_readable_report`均缺失，执行证据
阶段因没有正式绑定而被正确拒绝。finalizer2.8确实在该不可变失败下完成了截断修复和分阶段综合，
说明展示层修复有效。随后交接4.7尝试自动登记未结束分块，但最新Q146证据证明该方向不安全。

`results/handoff47-smoke-q146-t4-20261211-152814625`进一步证明：语法可解析不等于源码完整；自动登记
后的`migrate_config.py`实际在业务函数返回处截断，没有CLI、写出和回滚收口，且没有成功执行证据。
同轮还把机器审计报告误当成题目要求的真实迁移JSON输出示例。工具3.10/交接4.9已撤销未完成
分块自动登记，交付3.6/finalizer3.0先拆分并验证两类JSON。

最新付费验证`results/handoff49-finalizer30-smoke-q146-t4-20261211-213634842`已完整结束，无活动进程：
Q146/T4单次不评分，1,091,703 Token、94次模型请求。正式源码、审计报告和Developer/Tester行为执行门禁
都通过，说明字面`assert`不再是必需条件。但finalizer展示的JSON字段与真实stdout不同：当时的门禁只检查
“可解析+有执行证据”，没有检查值相等，因而造成交付假阳性。当前交接4.10/交付3.7/finalizer3.1已把这一缺口
改为当前哈希执行JSON的确定性预加载、替换和规范值全等门禁。对该raw离线回放时，旧答案被正确拒绝，
注入权威stdout JSON后交付问题为空；新策略尚需一次新唯一目录的付费smoke验证。

`results/handoff410-delivery37-finalizer31-smoke-q146-t4-20261211-231514049`已完成上述验证：
Q146/T4单次不评分，1,443,552 Token、120次模型请求。JSON全等修复真实生效，最终答案只有一份数据块，
与当前源码哈希的Developer真实stdout规范值完全相等。但该轮又暴露了更上游的执行证据假阳性：
Tester对最终哈希只执行`main(["--help"])`即被算作业务证据，并在正文中明确标注BLOCKED/四场景未验证；
Reviewer仍审查旧哈希并不予放行；正式报告自报`overall_status=partial_release_blocked`，却虚构3条成功执行记录，
而当前哈希只有1条真实业务调用。因此该轮是“JSON机制通过、整体交付假阳性”，不能当作Q146合格smoke。

当前工具3.11/交接4.11/交付3.8/finalizer3.2已确定性修复：`--help/-h/--version`只算入口存活，不算业务执行；
testing别名必须同时有当前哈希业务调用且最后输出不能自报BLOCKED；code_review必须检查当前全部源码哈希且放行；
机器报告的放行状态及每条成功execution_record会按`trace_index/tool_call_index/agent_id/source_sha256`与程序注入的真实业务证据账本逐条绑定；重复、虚构或旧哈希声明均失败；报告阻断会直接导致执行和交付门禁失败。
finalizer的权威JSON标题注入也已改为幂等。对上述raw离线重判后，新门禁同时报出Tester缺业务证据、报告自报阻断与`3>1`虚构执行记录。

第一轮五次长验证`results/overnight-tool311-handoff411-q146-t4-20261212-a`已经完整结束且没有活动进程：
Q146/T4、5次、不评分，共4,919,554 Token和433次模型请求。严格门禁没有再出现整体假阳性；5次交付均失败。
r0与r3的当前哈希业务执行和机器报告都通过，唯一失败是功能别名；r1/r2/r4则还真实存在Tester/Reviewer阻断
或机器报告`blocked/partial_release_blocked`。逐轨迹核对确定了共同的调度缺口：五次Reviewer最后输出都停在
第11条轨迹，Developer随后在第16至23条轨迹修订或恢复源码，所以Reviewer审查的不是最终冻结哈希。
交接4.12不放宽审查标准，而是在源码恢复/冻结后、Manager确定性验证和机器报告之前，让原有`code_review`
绑定角色以`inspect_artifacts + read_file`做一次只读终审；它仍可基于真实缺陷判定BLOCKED，且不改变角色、拓扑或任务。

第二轮五次长验证`results/overnight-tool311-handoff412-q146-t4-20261212-b`也已完整结束且没有活动进程：
Q146/T4、5次、不评分，共5,929,838 Token和492次模型请求。交接4.12的冻结后终审在5次中都真实执行并绑定
最终哈希，证明旧哈希问题已修复；5次仍全部交付失败，但原因已经转为Reviewer发现的真实实现缺陷。
r0/r1的执行证据和机器报告均通过，只因Reviewer发现报告路径覆盖输入、嵌套未知字段丢失、假幂等或回滚
证据不足等问题而BLOCKED；r2另有报告自报`partial_release_blocked`；r3/r4还缺Tester当前哈希业务证据。
交接4.13把冻结后终审改为有界闭环：终审BLOCKED时只允许一次“原Developer定向读取和精确修复→原Developer
行为验证→原Tester新哈希复测→恢复未验证改写→原Reviewer新哈希复审”，源码若改变则强制重写机器报告。
该闭环不放宽任何门禁、不增加角色、不改变T4图，也不会无限重试。

交接4.13单次验证`results/handoff413-smoke-q146-t4-20261212-142225544`已经完整结束且无活动进程：
Q146/T4、不评分，1,565,458 Token、144次模型请求、96次工具调用。4.13终审修复闭环确实运行，但最终
源码只有255行/8,682字节，停在`parse_legacy_yaml`结尾，声明的`main/migrate/rules_matrix`、CLI、写盘和
回滚均不存在；Developer仅成功执行解析辅助函数，Tester没有最终哈希业务证据，报告因此诚实写为blocked。
根因是工具分块协议自相矛盾：省略mode时每块默认overwrite，且已绑定产物禁止`finalize=false`分块，
但单次长内容又会发生工具参数JSON截断。因此这不是继续增加提示词或放宽Reviewer能解决的问题。

工具3.12/交接4.14/交付3.9已经统一修复：正式分块写入`deliverables/.runtime/formal-staging`隔离暂存，
默认`mode=auto`自动把首块视为overwrite、后续块视为append；最后一块通过语法、大小、所有权和公共
契约校验后才原子替换已绑定文件，失败时保留旧字节/哈希/绑定并清理暂存。暂存文件不进入制品清单。
`read_file`现在返回`total_lines/eof/truncated`，明确区分真实EOF与输出截断。Python CLI按题型而非题号
冻结`main`公共入口和模块启动守卫；只含内部解析函数的语法合法半成品不能登记，执行证据也必须调用
完整`main`业务入口。终审修复提示已同步新协议并禁止创建源码读取探针或借用报告路径。

工具3.12单次验证`results/tool312-handoff414-delivery39-smoke-q146-t4-20261212-232037871`已完整结束：
Q146/T4、不评分，633,883 Token、69次模型请求、44次工具调用。`mode=auto`已成功把前两块拼接为
14,316字节隐藏暂存且没有泄露半成品，但同一Developer跨普通阶段和`program_phase`时scope字符串增加
临时后缀，暂存所有权误将其判为不同Agent，后续分块全部被拒绝，最终无正式源码/报告。工具3.13已将
暂存所有权改为稳定身份`topology/role/alias`，忽略阶段后缀；同一角色但不同功能别名仍不能接管暂存。

工具3.13单次验证`results/tool313-handoff414-delivery39-smoke-q146-t4-20261213-000405268`已完整结束且
没有活动进程：Q146/T4、不评分，1,529,499 Token、135次模型请求、97次工具调用。跨`program_phase`
续写和正式登记均成功，证明稳定身份修复有效；但前三块已暂存一份源码后，最后一块又从shebang开始
提交另一份完整程序，`mode=auto`将其追加成46,898字节的双模块文件。文件含两个行首shebang和两个
`from __future__ import annotations`，真实`compile(..., 'exec')`在第527行失败；旧门禁只调用
`ast.parse()`，因此漏过该编译期规则。正式JSON报告还只有普通`status=open`、`not_yet_run`和
`TO_BE_FILLED_AFTER_FIRST_RUN`占位值，却因没有使用规定的`overall_status`而绕过旧状态检查。
工具3.14现对正式Python先执行不运行代码的真实编译校验，并仅在已有暂存、`mode=auto`且后续Python
块重新出现shebang/编码文件头时拒绝自动追加，提示显式`mode=overwrite`；显式append不受影响。
交接4.15只对`software_project_delivery`或`feedback_revision_loop`要求机器报告使用正式收口状态、
清空未运行项和关键证据占位值；普通审查/诊断JSON仍可合法使用`status=open`，不做全文关键词拦截。

工具3.14单次验证`results/tool314-handoff415-delivery39-smoke-q146-t4-20261213-005214322`已完整结束且
无活动进程：Q146/T4、不评分，809,210 Token、75次模型请求、49次工具调用。重复Python文件头门禁
两次准确拒绝盲目追加，Developer也按提示改用overwrite，因此没有再产生双模块文件；但每个补交阶段
都不知道已有pending的真实尾部，反复从文件头重写，并在工具预算耗尽前始终没有发送finalize=true。
最终仅留下14,452字节/424行隐藏暂存，真实compile通过但没有main和模块守卫；没有正式源码、报告或
执行证据。工具3.15现向同一稳定owner暴露只读pending元数据（正式path、隐藏staging_path、大小、
SHA-256、总行数、末尾摘录、合同校验结果），其他角色/别名不可见；交接4.16的补交阶段据此先读尾部、
只续写缺失部分，并提供最多8轮的有界专用写入机会。若暂存已满足合同，owner可用空content、append、
finalize=true直接原子发布；若仍不完整则必须预留最后一次finalize=true，只有能在本阶段完整写完时才
允许显式overwrite。没有有效正式源码的Developer和Tester不再被错误送入执行验证阶段；专业正文角色
仍按原拓扑运行。系统仍不自动登记finalize=false半成品。

工具3.15/交接4.16单次验证
`results/tool315-handoff416-delivery39-smoke-q146-t4-20261213-011955771`已完整结束且无活动进程：
Q146/T4、不评分，1,507,563 Token、126次模型请求、79次工具调用。`primary_source`与
`machine_readable_report`均已原子发布并正式登记，源码真实compile通过且包含`main`与模块守卫，
证明pending跨阶段续写、尾部注入与显式finalize修复有效。Tester对最终哈希完成一次真实业务调用，
Reviewer也逐行审查最终哈希；但Tester实测返回码4与`status=migrated`及已写盘结果不自洽，四个必测
场景未完整执行，Reviewer最终以独立Markdown行`# **BLOCKED（不放行）**`列出数据覆盖、未迁移字段、
幂等和回滚证据链等真实阻断。旧`_output_declares_blocked`只识别同一行附近的“状态/结论...BLOCKED”，
没有识别这个独立Markdown判决，因此错误跳过代码中已经存在的唯一最终修复闭环，直接进入blocked报告。
交接4.17现增加行首Markdown BLOCKED识别，同时避免把“此前为BLOCKED”历史叙述当成当前判决；触发后
仍只执行一次既有Developer修复、Developer最小业务验证、Tester分场景复测和Reviewer复审。最终验证
明确要求每个`run_python`只覆盖一个少于3000字符的场景，并以有限工具轮次分别检查未知字段、类型变化、
缺失默认、重复迁移和回滚；不放宽任何执行、报告或Reviewer门槛。

交接4.17授权验证
`results/handoff417-authorized-final-smoke-q146-t4-20261213-021500000`已完整结束且无活动进程：
Q146/T4、不评分，1,985,908 Token、156次模型请求、110次工具调用。独立Markdown BLOCKED被正确
识别，trace 28-30真实进入“Developer定向读取→唯一修复阶段→Reviewer复审”，证明4.17触发时序
有效；但修复阶段本身只开放写工具，禁止`read_file`和`inspect_artifacts`。虽然前一模型调用读过源码，
权威刷新后的写入调用拿不到逐字源码原文，而`replace_artifact_text`又要求old_text精确唯一，Developer
只能猜锚点：6次调用中5次失败，唯一成功是`old_text == new_text`的空替换，导致revision从2增为3但
SHA-256仍为`91f07e68...a57a81`，语义缺陷一项未修。最终Reviewer正确保持BLOCKED；源码与报告虽已
登记，但Developer/Tester均无最终哈希成功行为证据，机器报告诚实为blocked。工具3.16现禁止空替换在
不改字节时虚增revision；交接4.18在同一个唯一修复阶段开放受限`inspect_artifacts/read_file`，仅允许
读取Reviewer编号指向的当前源码区段，再做精确替换，工具轮次有界为10。固定拓扑、角色、一次修复
循环和全部执行/Reviewer/报告门槛不变。本轮用户授权的唯一新增付费实验已经使用，不得自动再跑。

工具3.16/交接4.18验证
`results/tool316-handoff418-smoke-q146-t4-20261214-085956563`已完整结束且无活动Python进程：
Q146/T4、不评分，2,153,863 Token、133次模型请求、102次工具调用。Developer成功读取精确锚点并把
`primary_source`更新到revision 4 / SHA-256 `eccd8e8b...86ff0`，机器报告也成功登记；空替换问题没有
再出现，证明3.16/4.18的机械修复有效。但Planner、Developer、Tester使用了三套互不一致的迁移语义：
Planner规定顶层`debug/timeout -> service.debug/service.timeout_ms`，Developer实现为
`features.debug/server.timeout_ms`，Tester又以`app.debug/app.timeout`为输入并断言Developer路径。
因此Tester的D-1/D-2并不能可靠证明源码转换缺陷，而是共享语义标准缺失；最终报告诚实为
`partial_release_blocked`。旧框架只冻结文件路径和执行哈希，没有冻结“实现什么”，仍属于发现一次
不一致再补一次提示的反应式修复。

工具3.17/交接4.19/交付4.0/实现契约1.0现以题号无关的通用流程解决此类问题：相容的多Agent软件题
由`requirements_analysis` Planner交付唯一结构化`implementation_contract`，程序校验decision、
acceptance case、invariant及无未决项后自动写入并冻结JSON和SHA-256；Developer、Tester、Reviewer、
Manager收到同一份契约，源码登记自动携带契约哈希。契约冻结前产生的源码只算草稿，原字节不能直接
重绑，必须按契约修改同一文件；Tester的行为脚本必须携带当前契约哈希和全部验收用例ID，Reviewer
与Tester的最终正文也必须引用同一哈希/用例，机器报告顶层必须绑定该哈希。契约缺失或不闭合最多
由原Planner有界补交两次，仍失败则在正式实现前终止；不新增角色、节点、边或逐题映射。不相容拓扑
不声明契约制品，仍按原规则执行并因功能别名门禁不合格，而不是在预检阶段崩溃。

最新验证`results/contract10-tool317-handoff419-smoke-q146-t4-20261214-094638701`已完整结束且无活动
Python进程：Q146/T4单次不评分，2,459,504 Token、171次模型请求、124次工具调用。冻结契约、源码登记、
最终源码业务执行、报告登记和实际JSON执行证据均已建立，说明统一语义链生效；但Tester在最终源码
`ab425091...c3fb`上只执行AC1-AC3，AC4-AC9未执行，Reviewer和报告因此正确保持
`partial_release_blocked`。根因是旧最终复测固定6个工具轮次，却要求9个验收场景拆分调用；同时程序
只检查Tester正文是否提到全部AC，没有按当前哈希记录每个AC的真实执行覆盖，且报告只有在源码变化时
重写。

工具3.18/交接4.20/交付4.1现加入题号无关的验收执行账本：Tester每次`run_python`通过
`acceptance_case_ids`只声明一个实际用例，只有当前源码哈希下成功的真实业务调用才计入；最终审查前
程序确定性计算缺项并自动补测，工具预算按缺项数动态增长；源码修订后旧账本自动失效并按完整AC数
复测；缺项直接进入raw、delivery manifest和硬门槛，正文列举不再算覆盖；补测发生后即使源码未变也
强制重写报告，并避免把报告写入前的旧自绑定状态误记为本轮阻断。不新增角色、节点、边或逐题规则。

`results/tool318-handoff420-delivery41-smoke-q146-t4-20261214-103826467`在实现前终止：Planner初始输出和
第一次恢复均包含多个契约围栏；第二次恢复形成唯一可解析契约，但CLI决策D1未被任何AC引用。当时格式
错误和语义错误共用两次恢复预算，语义问题在最后一次才暴露，已经没有后续修复机会。该目录只有9条
partial trace、219,822 Token、31次模型请求和25次工具调用，无raw/evaluation，不能用于判断逐AC账本。
实现契约1.1/交接4.21现明确双向闭合：每个AC引用已声明decision，且每个decision至少被一个AC引用；
不可验收说明应移入objective/rationale/invariants。格式恢复和语义恢复各有两次独立有界预算，正文禁止
出现额外围栏示例，避免多围栏耗尽语义修复机会。严格覆盖门槛没有放宽。

最新验证`results/tool318-handoff421-contract11-smoke-q146-t4-20261214-114707993`已结束且无活动进程：
Q146/T4单次不评分，1,460,647 Token、118次模型请求、75次工具调用。实现契约已冻结，AC1-AC3在当前
源码哈希上通过；AC4真实执行失败，AC5-AC7因同一补测阶段的前置脚本纠错耗尽工具轮次而未执行。
根因不是单纯源码缺陷：AC4引用AC1产物并同时要求“逐字节相同”和把AC1已填充的
`applied_defaults`改为空，契约本身不可同时满足；Reviewer仍以静态可达为由放行，旧流程没有让
确定性Tester账本覆盖该放行。raw存在但`delivery_validation.passed=false`，旧`--no-evaluate`仍返回0且
未写`failures.jsonl`，因此外层脚本曾误报实验成功。

实现契约1.2/交接4.22已作通用修复：冻结前检查引用前一AC且要求字节恒等时的字段状态矛盾，并让原
Planner走语义恢复；每个缺失AC获得独立模型调用和独立4轮工具预算，单个脚本错误或真实失败不再饿死
后续AC；最终Reviewer即使写“放行”，只要当前哈希逐AC执行账本仍缺项，仍强制进入既有
Developer→Tester→Reviewer有界修复闭环；源码修订后的最终复测也按AC拆分独立预算；smoke保存诊断raw
后，只要确定性交付校验失败就写`failures.jsonl`并返回非零。旧Q146契约已离线回放并被1.2准确拒绝，
全套186项离线测试通过。

随后`results/tool318-handoff422-contract12-smoke-q146-t4-20261214-122933844`验证了上述修复：Q146/T4
单次不评分，2,557,330 Token、190次模型请求、131次工具调用；AC1-AC10均获得独立阶段，AC1-AC6、
AC8、AC10在同一源码哈希上通过，说明独立预算有效。剩余AC7是Tester把未被AC7/D6要求的
`x_unmapped[log_level]`附加断言混入判据，AC9则把夹具目录建在`deliverables`外而被沙箱拒绝，均属于
测试脚本错误而非已证实源码缺陷。既有修复闭环已触发，但Developer正确保持源码不变后，旧代码只在
源码哈希变化时才再次调用Tester，导致AC7/AC9没有纠错复测；最终机器报告刷新又因分块JSON闭合错误
未发布新绑定。smoke已正确保存raw、写`failures.jsonl`并返回非零，证明4.22失败出口生效。

交接4.23现把“源码未变化”从Tester复测的门槛中移除：只要账本仍缺AC，修复闭环后都给予单AC独立
纠错复测；提示明确只允许使用当前AC的then及其直接引用decision，禁止混入其他decision要求，且所有
夹具必须位于`deliverables`内。机器报告收口若绑定的路径/SHA/revision没有变化，自动给予第二次独立
发布机会，并明确禁止拼接多个JSON对象或对象外逗号。相应回归测试已加入。

`results/tool318-handoff423-contract12-smoke-q146-t4-20261214-160700529`随后单次不评分消耗
3,061,468 Token、227次模型请求、163次工具调用。Developer把源码从`2843ae46...`修订为
`8ebe2d81...`后，旧哈希AC证据被正确全部作废；新哈希下系统确实重新安排AC1-AC9，但只有AC9成功，
AC1-AC8多因测试脚本门禁失败而缺证据。具体共性是模型把程序注入的Windows绝对路径直接写入Python
字符串，导致`\r`等反斜杠转义破坏路径；另有脚本超过3000字符、先做探针而未直接调用main等错误。
机器报告第二版已成功发布并如实写`partial_release_blocked`，因此报告和功能别名失败只是缺AC证据的
连带结果，不应单独修改报告解析器。当前另有`D:\software\miniconda3\python.exe`进程，与指定实验
解释器不同，未终止也未操作。

交接4.24现为每个AC确定性注入裁剪后的唯一规范（当前AC及其直接引用decisions）、完整契约哈希和
当前源码相对路径；明确禁止把Windows绝对路径复制进脚本，要求用`module.__file__`或
`pathlib.Path('deliverables')`，首轮直接调用公开入口，脚本小于2500字符。每个仍缺证据的AC最多获得
两个相互独立的执行阶段；第一阶段未形成账本时第二阶段读取前次错误进行纠正，成功即停止，不无限
重试。该规则同时用于初次缺项补测、源码修订后的全量复测和非Manager拓扑。

| 任务 | 当前正式结论 | 第一阶段最佳相容证据/主要问题 | 下一步 |
|---|---|---|---|
| Q141 | no qualified | T2三次最终答案1.5625/1.75/2.1875；T4首轮3.875但被全零兜底排序漏选；缺组件、主源码、fixture和报告 | 先离线确认自适应1.3会选离完整交付更近者，再按新策略smoke |
| Q142 | no qualified | T4三次2.8533-3.7067；其中两次名义交付通过，Judge主要指出反馈闭环、测试事实和交付结构不足 | 交接4.4定向smoke后再评分 |
| Q143 | no qualified | T1三次Judge均通过4.64-4.80；只因Developer/Tester证据或登记闭环失败 | **优先用T1验证交接4.4非Manager收口** |
| Q144 | no qualified | T2三次1.3784-3.3243；T4首轮3.2973且交付缺口更少，但旧全零兜底误选T2 | 先验证自适应1.3候选排序，再做定向smoke |
| Q145 | **selected T4** | 新实验再次3/3通过，最终答案均分4.4048，均值总Token 918,551 | 保留为当前候选，不重跑 |
| Q146 | no qualified | T3三次2.875-3.3125；T4首轮3.4375且缺口更少，旧全零兜底仍选T3 | 交接4.4定向smoke |
| Q147 | no qualified | T3三次2.6875-3.0；报告和真实执行证据持续缺失，Judge JSON解析正常 | 交接4.4定向smoke |
| Q148 | no qualified | T4三次2.9429-3.1714；报告、Manager/Tester证据不足；无冻结入口时Manager门禁曾过宽 | 交接4.4定向smoke |

这七题不能把本轮 `no_qualified_topology` 当成已经得到候选拓扑；应先验证通用修复，再用新目录重新
进行正式候选选择。Q145 已达到当前三阶段候选目标，不应因其余题失败而重复消耗。

自适应1.3在所有调整后分数均为零时，不再按拓扑插入顺序兜底，而按交付问题数、登记缺口、执行缺口、
门禁前Judge分数和成本依次排序。这只修复“下一轮该验证谁”，不会把交付失败改成通过，也不能替代
交接4.4下的新真实模型验证。

### 0.15 当前离线测试

2026-12-14 使用指定 Conda Python 运行完整：

```powershell
& "C:\Users\illumination\.conda\envs\learn_agent\python.exe" -m unittest discover -p 'test_*.py'
```

结果：**183 项全部通过**，相关文件`py_compile`通过；Q141-Q148 × T0-T4共40份执行计划离线预检
全部通过。除既有覆盖外，本轮新增：

- policy runtime约束和诊断任务预检；
- 全部上下文确定性预加载、指纹和缓存失效；
- 只读上下文与 `deliverables` 唯一写入边界；
- attempt目录最多保留6个；
- 逻辑产物 owner/path/hash/size budget；
- 主入口实际调用和确定性返回值判据；
- Tester执行证据接受assert、unittest、条件失败抛错或非零退出等确定性行为判据，但拒绝纯导入/哈希探针；
- 临时测试代码不作为正式交付，运行期输入输出统一位于`deliverables/.runtime/`；
- T4组件交付、集成、定向恢复和Manager不替补；
- 救援状态不会把1/1误升为稳定 selected，只有完整4/5才选定。
- 自适应第二/三阶段不会再选择确定性结构/别名/数据上下文不合格拓扑；全无候选时可在当前阶段
  正常写入终态，不会对空列表发起评分；
- T4 Manager 的确定性诊断入口验证只在冻结入口和正式夹具存在时启用，普通代码题仍由 Tester
  对最终哈希承担执行证据。
- 行为证据阶段会把argparse接口失败绑定到当前源码哈希，返回参数层级纠错，并在执行前拒绝同一哈希
  上重复的已知错误字面argv排列；修正为公开usage要求的顺序后可以真实执行。
- 哈希、`inspect.getsource`、`getattr`、`dir`等反射/符号查看的组合仍不算行为测试；真实入口调用及
  返回值断言继续通过。
- 自适应全零回退按交付闭环程度和门禁前Judge分数选取，不再把拓扑顺序当作质量证据。
- 非Manager软件拓扑的确定性测试验证了源码、fixture、行为证据、JSON报告和Integrator只读收口的
  依赖顺序，且不改变固定拓扑。
- “完整实现”措辞会触发完整源码内联；仅接受SHA-256一致的源码快照；按后缀生成正确语言围栏；
  重复调用不重复追加；超过60,000字符明确拒绝且不截断；说明正文8,000字符预算边界确定。
- T4机器报告按manifest实际owner收口，Developer拥有的报告不会由Manager代写；验证失败也不跳过报告。
- 执行失败仍保持不合格，但finalizer会继续修复截断等presentation问题，不会把执行失败洗白。
- 非完整源码任务会追加有界接口摘录、正式路径和SHA-256；完整源码任务仍执行原有完整哈希追加规则。
- 长`write_text_file`参数JSON损坏会收到5,000字符分块协议，连续两次同类错误会强制切换紧凑分块。
- 正式Python可先用`finalize=false`写入语法未闭合的中间块，最后一块`finalize=true`后才原子校验、登记。
- owner分块完整但遗漏最后登记时，调度器只尝试正式注册完整文件；已绑定文件不能用未完成块覆盖。
- 有效但内容不同的JSON、真假两个JSON并存都会失败；键顺序/空白不同但规范值相同会通过。
- 权威JSON只从当前源码哈希的确定性行为运行中选取，有合格Tester候选时优先，否则回退实现owner。
- `--help/-h/--version`只是入口存活探测，不能单独满足当前哈希的业务执行证据。
- 机器报告自报blocked/not ready/incomplete会失败；每条成功execution_record必须逐字绑定程序证据账本中的轨迹索引、调用索引、Agent和当前哈希。
- testing最后结论自报BLOCKED或code_review未检查当前哈希时，功能别名证据直接失败。
- T4源码恢复和最终冻结后会重新调度原有Reviewer做只读终审，避免用旧哈希审查判定最终交付。
- 冻结后Reviewer发现真实阻断时，只执行一次Developer修复、Tester复测和Reviewer复审闭环；失败证据会恢复最后已验证源码，源码改变会使旧机器报告失效并重写。
- 已绑定正式源码可在隐藏暂存区分块重写；省略mode会确定性自动拼接，最终校验失败不改变旧正式版本，暂存内容不进入制品清单。
- Python CLI正式源码必须实现冻结的`main`公共入口和模块启动守卫；语法合法但只有辅助函数的半成品会在登记前失败。
- `read_file`显式返回总行数、EOF和是否截断，请求超过文件尾时明确说明文件真实结束。
- 同一Agent可跨普通视图与`program_phase`继续同一正式产物暂存；不同角色或不同功能别名不能接管。
- 正式Python除`ast.parse`外还必须通过真实`compile(..., 'exec')`，可拦截位置非法的future import；
  `mode=auto`后续块若重新出现Python文件头会要求显式overwrite，合法普通续写和显式append不受影响。
- 机器报告完成态合同按交付类型启用：软件交付/反馈闭环必须提供正式收口状态且不得保留未运行项或
  关键证据占位值；普通审查报告的`status=open`不会被误伤。
- pending正式分块只向原稳定owner暴露确定性尾部和合同状态；跨阶段可继续，其他角色/别名不可见；
  合同已满足时空append+finalize可原子发布，未完成时不会进入无对象执行验证。
- Reviewer把最终判决写成独立Markdown标题`# **BLOCKED（不放行）**`时仍会触发唯一一次最终修复闭环；
  “此前为BLOCKED、当前已放行”等历史叙述不会误触发。最终Developer与Tester验证按单场景、少于3000
  字符的`run_python`调用拆分，并保持有限工具轮次。
- 最终修复阶段可在同一调用中受限读取Reviewer明确指出的当前源码区段后再精确修改；禁止
  `old_text == new_text`空替换虚增revision或冒充修复。
- 统一实现契约必须是唯一、可解析、无未决项的通用JSON；decision ID和acceptance case ID唯一，
  每个decision至少有一个验收用例，未知引用会在付费实现前失败。
- Planner契约由调度器自动落到`deliverables/implementation_contract.json`并冻结哈希；冻结前源码
  原字节不能原样重绑，修订后源码/fixture自动携带当前契约SHA-256。
- T0或其他无法承载全部功能别名的拓扑不会错误要求不存在的Planner契约；相容拓扑才启用契约链。
- Tester执行脚本及Tester/Reviewer最终交付必须绑定契约哈希和全部验收用例ID；机器报告也必须绑定
  当前契约哈希，避免角色各自发明输入路径、目标字段或预期结果。
- `artifact_execution_evidence_passed`只表示当前登记源码是否有合格行为执行，不再与机器报告状态
  混为一个布尔值；`machine_report_validation_passed`仍独立作为交付硬门槛，blocked报告照样使总交付失败，
  但不会再误报“源码从未执行”。
- 冻结实现契约的验收用例具有当前源码哈希执行账本；Tester工具调用必须逐次声明单个
  `acceptance_case_ids`，正文列举全部ID不能冒充执行覆盖；缺项会在最终审查前自动补测，工具预算按
  缺项数量增长，源码变化后旧覆盖自动失效。缺项状态写入raw和delivery manifest并形成独立硬门槛。

### 0.16 与上一版交接的全部关键差异

| 上一版交接描述 | 当前事实 |
|---|---|
| 工具3.5、交接3.5、交付3.1 | 已升级为工具3.18、交接4.22、交付4.1、实现契约1.2、finalizer3.2、评价3.4 |
| 没有上下文预加载策略 | 新增 context preload 1.0，付费调用前冻结全部上下文 |
| 策略常量分散在各模块 | 新增 `policy_registry.py` 单一来源、不可变快照和指纹 |
| Q074 下一步是开始当前策略5次运行 | 已经开始但只完成3次，结果1通过2失败，4/5已不可达 |
| Q074 rescue-v9 单次通过是最新证据 | 已被12月2日五个更晚实验取代 |
| Q141 交付3.1通过可直接进入评分 | 当前策略已到3.3，Q141应先按当前策略复验 |
| 救援状态同步和1/1误选仍待修 | `aggregate_status` 已增加 planned/completed/qualified 计数和 `in_progress`，相关测试通过 |
| 107项测试通过 | 当前完整测试为178项通过；修改文件逐项`py_compile`及八题40份计划预检通过 |
| 任务数沿用140 | 当前为148，必答项640，多Agent题18 |
| Integrator/Manager基本无工具 | 现在拥有受控产物管理工具；Manager仍不能替代专业角色 |
| 工具主要是读、Python和联网 | 新增正式产物写入、原子替换、登记、检查、入口验证 |
| assets由Agent主动读取证明 | required context在首个请求前确定性预加载并记录指纹 |
| 每次运行目录保留规则可能被理解为results全局最多6个 | 实际只限制每个task/topology/repeat下的真实attempt目录 |
| discarded tokens未纳入排序 | 当前已累计进`total_tokens`，`mean_total_tokens`已含废弃重跑成本 |
| 交付主要依靠提示词和最终文本 | 新增逻辑交付物、owner、路径锁、哈希、size budget和执行证据硬门槛 |
| Developer可能先做辅助文件再主入口 | 当前写入阶段硬性要求预算不足时先保住`primary_source` |
| 视觉任务按题号排除 | 现在由 `plot_artifact`/`visual_explanation` 类型统一暂缓 |
| 普通运行与救援稳定性容易混称 | 已明确普通adaptive仍是3次，救援才是5次4/5；该双轨仍需注意 |
| 硬门槛失败后自适应兜底会重复错误候选 | 自适应1.3先排除确定性不合格拓扑；全零时按交付缺口和门禁前评分排序 |
| T4所有代码题都要求Manager调用诊断入口验证器 | 交接4.5只在冻结入口+正式fixture存在时启用；普通代码题直接import当前源码、先确认公开接口、以确定性行为判据验证，并可回退最后已双重验证源码；非Manager组件阶段不再被主入口优先门禁阻塞 |
| 八题正式实验尚未开始 | 已完成56条raw；Q145/T4 selected，其余七题 no qualified |
| 完整代码依赖finalizer模型复述 | finalizer3.2确定性追加哈希校验源码，以当前哈希成功执行stdout替换模型JSON，且重复收口不再叠加标题；非完整源码任务只追加接口摘录；8,000字符为正文目标，60,000字符完整源码预算仍是硬门槛 |
| Planner/Developer/Tester仅靠自然语言各自解释需求 | 实现契约1.2把Planner语义冻结为唯一JSON和哈希，要求decision/AC双向覆盖并在冻结前拒绝可确定的跨AC状态矛盾；逐AC测试使用独立预算，Tester账本高于Reviewer文字放行 |

### 0.17 当前未完成工作和建议顺序

1. 不再续跑或覆盖 `current-adaptive-q141-q148-20261203-122034555` 和
   `handoff43-adaptive-q141-q148-20261209-012626288`；二者都是已完成的历史策略证据。
2. Q146/T4两轮各5次以及后续单次不评分验证都已完成；不得自动再启动付费实验。
   工具3.18、交接4.24、交付4.1、实现契约1.2已离线修复真实编译漏检、自动续写重复文件头、完成态报告绕过、
   pending补交反复重写、独立Markdown BLOCKED漏触发，以及最终修复阶段无法读取精确补丁锚点和
   空替换虚增revision、Planner/Developer/Tester语义分叉，以及固定测试预算导致验收项只执行一部分的问题。
   下一次应在用户重新授权后先做Q146/T4单次不评分smoke，不应直接运行5次；单次确认
   `implementation_contract`成功冻结、逐AC执行账本完整、源码/测试/复审/报告绑定同一哈希，以及原子分块、完整main、
   Tester、终审闭环和完成态报告后，
   再决定是否做稳定性验证。
3. 上述smoke只验证交付，不评分。通过后再按相同题/拓扑各做一次正式评分；正式评分需准备与
   工具3.18/交接4.24/交付4.1/实现契约1.2指纹相容且人工approved的Rubric，不得手工篡改旧审核指纹；因当前
   工具指纹已变化，正式评分前须在新的唯一目录重新生成并人工批准Rubric，不能复制旧approved状态。
4. Q142/T2、Q143/T2、Q143/T4是交接4.5已通过的回归对照。新代码至少抽查其中一个单次smoke，
   确保报告owner、接口摘录和finalizer修改没有破坏已通过路径。
5. 代表性修复和回归对照通过后，再用新目录进行未完成题的T0-T4三阶段自适应正式选择；不要在
   通用smoke尚未通过时直接再次批量消耗七题全矩阵。
6. Q145/T4 已3/3稳定选定，保留其 raw/evaluation/DPO，不再重跑。
7. Q074 的5次4/5稳定性仍是独立待办；Q073、Q088、Q138继续暂缓，Q100继续不处理。
8. 任何付费运行前都需说明题目、拓扑、次数、是否评分、预计消耗和新输出目录并取得用户明确授权。
9. 若要统一实验定义，再评估普通三轮adaptive与救援5次4/5的双轨；本轮不要顺手改拓扑或稳定性协议。

### 0.18 当前重要路径

| 路径 | 作用 |
|---|---|
| `policy_registry.py` | 当前策略单一来源、快照、运行时和执行计划预检 |
| `context_preload.py` | required context确定性预加载和指纹 |
| `agent_system.py` | 固定T0-T4节点、边、调度模式 |
| `Role/*.json` | 八个固定角色的静态职责边界 |
| `functional_aliases.py` | 全局功能别名检测、一对一匹配和不相容记录 |
| `handoff_policy.py` | 拓扑感知、语义完整的交接合同 |
| `implementation_contract.py` | 通用实现契约schema、解析、闭合校验、规范化和哈希 |
| `delivery_profiles.py` | 题型识别、逻辑交付物、交付门槛和失败分层 |
| `agent_tools.py` | 工具、角色权限、产物注册、输出边界和Tavily备用key |
| `run_agent_network.py` | T0-T4调度、T4阶段恢复、真实多Agent执行和证据收口 |
| `run_experiment.py` | 预检、raw/finalizer/evaluation/汇总/选择/DPO总编排 |
| `run_rescue_experiment.py` | 5次4/5救援计划和稳定状态聚合 |
| `run_delivery_rescue.py` | 未解决交付任务的通用候选拓扑救援 |
| `results/formal-q074-t4-20261202-204628857` | 当前策略Q074正式但中断的3条raw |
| `results/readonly-output-smoke-q074-t4-20261202-202140979` | 当前策略Q074单次通过样本 |
| `results/complex-topology-v2` | Q141-Q148旧策略结果和已批准Rubric |
| `results/current-adaptive-q141-q148-20261203-122034555` | 八题自适应1.1完整正式结果：56 raw，Q145/T4 selected |
| `results/policy39-smoke-q143-t4-20261208-102357215` | 交接3.9执行证据通过、finalizer2.5代码块失败的Q143/T4样本 |
| `results/handoff40-finalizer27-smoke-q143-t4-20261208-163301915` | finalizer2.7正文/源码/Judge通过，Tester行为证据因旧临时路径和字面assert门禁失败 |
| `results/handoff41-smoke-q143-t4-20261208-235813148` | Judge与源码交付通过；Tester子进程被沙箱拒绝，并暴露Developer `.read()`证据假阳性 |
| `results/handoff42-smoke-q143-t4-20261209-002513794` | 最终答案4.7333；双方直接导入测试因重复错误argv顺序而无成功行为证据 |
| `results/handoff43-adaptive-q141-q148-20261209-012626288` | 交接4.3/自适应1.2完整正式结果：56 raw；Q145/T4 selected；其余七题no qualified |
| `results/handoff45-long-smoke-q141-q148-20261211-024147737` | 交接4.5七题T0-T4交付smoke：35 raw，无评分；Q142/T2、Q143/T2、Q143/T4交付通过 |
| `results/handoff46-smoke-q146-t4-20261211-151228140` | 工具3.7/交接4.6 Q146/T4单次不评分：源码已落盘但全部分块未finalize，正式登记失败；促成交接4.7确定性注册收尾 |
| `results/handoff47-smoke-q146-t4-20261211-152814625` | 交接4.7 Q146/T4单次不评分：调度器把语法可解析但语义截断的源码自动登记，且把审计JSON误当实际输出示例；促成交接4.8/交付3.6修复 |
| `results/handoff48-smoke-q146-t4-20261211-204343115` | 交接4.8 Q146/T4运行到16条轨迹，完整源码已显式finalize；后续恢复请求遇HTTP 522且旧重试表遗漏该状态，只有partial报告；促成工具3.10网关重试 |
| `results/tool310-handoff48-smoke-q146-t4-20261211-210905584` | 完整源码和审计报告已登记，Developer真实执行产出JSON；Tester只打印/探测而无自动失败判据，finalizer未展示stdout JSON；促成交接4.9/finalizer3.0 |
| `results/handoff49-finalizer30-smoke-q146-t4-20261211-213634842` | 交接4.9/finalizer3.0 Q146/T4单次不评分；源码、报告、Developer/Tester行为证据均通过，但最终JSON与真实stdout不同仍被误判通过；促成交接4.10/交付3.7/finalizer3.1 |
| `results/handoff410-delivery37-finalizer31-smoke-q146-t4-20261211-231514049` | JSON全等通过，但Tester只跑`--help`且自报BLOCKED、Reviewer审旧哈希、报告自报blocked并虚构3条成功执行；是整体交付假阳性，促成工具3.11/交接4.11/交付3.8/finalizer3.2 |
| `results/overnight-tool311-handoff411-q146-t4-20261212-a` | Q146/T4五次不评分，4,919,554 Token；严格门禁均未放行，r0/r3只剩Reviewer旧哈希，五次共同暴露最终冻结后没有重新审查，促成交接4.12 |
| `results/overnight-tool311-handoff412-q146-t4-20261212-b` | Q146/T4五次不评分，5,929,838 Token；冻结后终审5/5绑定当前哈希但均发现真实阻断，证明交接4.12时序修复有效，并暴露终审无修复机会，促成交接4.13有界闭环 |
| `results/handoff413-smoke-q146-t4-20261212-142225544` | Q146/T4单次不评分，1,565,458 Token；4.13闭环已运行，但分块默认overwrite产生255行半成品，已绑定文件又无法安全分块重写，促成工具3.12/交接4.14/交付3.9 |
| `results/tool312-handoff414-delivery39-smoke-q146-t4-20261212-232037871` | Q146/T4单次不评分，633,883 Token；原子暂存已拼接14,316字节且未泄露半成品，但阶段scope后缀误触发跨Agent拒绝，促成工具3.13稳定身份归一化 |
| `results/tool313-handoff414-delivery39-smoke-q146-t4-20261213-000405268` | Q146/T4单次不评分，1,529,499 Token；跨阶段续写成功，但完整新文件被auto追加到旧暂存，且ast.parse漏过编译期future-import错误，报告完成态合同也被普通status绕过，促成工具3.14/交接4.15 |
| `results/tool314-handoff415-delivery39-smoke-q146-t4-20261213-005214322` | Q146/T4单次不评分，809,210 Token；重复文件头被正确拒绝，但补交阶段看不到pending尾部并反复overwrite，最终14,452字节暂存缺main且未finalize，促成工具3.15/交接4.16的owner专属pending续写 |
| `results/tool315-handoff416-delivery39-smoke-q146-t4-20261213-011955771` | Q146/T4单次不评分，1,507,563 Token；源码和报告首次均正式登记，pending续写成功；最终Reviewer用独立Markdown BLOCKED指出真实实现缺陷，但旧识别器漏触发已有修复闭环，促成交接4.17 |
| `results/handoff417-authorized-final-smoke-q146-t4-20261213-021500000` | Q146/T4单次不评分，1,985,908 Token；4.17正确触发最终修复，但写阶段无读取工具，只能猜精确锚点；空替换虚增revision且哈希不变，促成工具3.16/交接4.18 |
| `results/tool316-handoff418-smoke-q146-t4-20261214-085956563` | Q146/T4单次不评分，2,153,863 Token；精确读取/修复和新哈希成功，但Planner、Developer、Tester三套字段语义冲突，促成通用实现契约1.0及工具3.17/交接4.19/交付4.0 |
| `results/contract10-tool317-handoff419-smoke-q146-t4-20261214-094638701` | Q146/T4单次不评分，2,459,504 Token；统一契约和当前哈希执行生效，但固定6轮复测只完成AC1-AC3，促成工具3.18/交接4.20/交付4.1的逐AC执行账本、动态预算和缺项自动补测 |
| `results/tool318-handoff420-delivery41-smoke-q146-t4-20261214-103826467` | Q146/T4在契约冻结前失败；partial共219,822 Token，前两次多围栏，最后一次D1无AC覆盖；促成实现契约1.1/交接4.21的双向覆盖提示和格式/语义独立恢复预算 |
| `results/tool318-handoff421-contract11-smoke-q146-t4-20261214-114707993` | Q146/T4单次不评分，1,460,647 Token；契约冻结且AC1-AC3通过，AC4暴露“字节相同但已填充字段变空”的契约矛盾，AC5-AC7被共享预算饿死，Reviewer文字放行覆盖真实失败且smoke返回0；促成实现契约1.2/交接4.22 |
| `results/tool318-handoff422-contract12-smoke-q146-t4-20261214-122933844` | Q146/T4单次不评分，2,557,330 Token；10个AC均获独立阶段，8项通过；AC7混入非引用decision断言，AC9夹具越出输出目录，源码未变时旧闭环不再复测；报告分块未发布。失败正确写入failure并非零退出，促成交接4.23 |
| `results/tool318-handoff423-contract12-smoke-q146-t4-20261214-160700529` | Q146/T4单次不评分，3,061,468 Token；源码修订使旧证据正确失效，新哈希AC1-AC9均获复测但仅AC9通过，AC1-AC8主要因绝对Windows路径转义、超长脚本和入口门禁失败；报告成功发布阻断状态，促成交接4.24的裁剪规范、相对路径和二次独立纠错 |
| `results/tool318-handoff424-contract12-smoke-q146-t4-20261214-163638773` | Q146/T4单次不评分，1,644,871 Token；当前源码哈希上的AC1-AC10确定性账本全部通过，Reviewer最终PASS，但机器报告错误沿用早期Manager的AC2失败/R-01、R-02、R-08未关闭结论，testing别名又错误依赖最后一条AC10文本而非聚合账本；促成交接4.25的程序权威收口快照、报告冲突重试和Tester聚合别名证据 |

### 0.19 交给下一次 AI 的提示词

```text
请继续处理 E:\pytest\lightAI\ai_for_dian。先完整阅读 GPT_HANDOFF.md 第0节“2026-12-14
最新完整交接”，再核对 policy_registry.py、最新 results 和当前进程；后面的历史章节不能覆盖第0节。

当前固定策略为：deepseek-flash / thinking disabled；工具3.18、角色工具1.6、功能别名1.1、交接4.25、
交付4.1、实现契约1.2、上下文预加载1.0、finalizer3.2、Rubric2.4、评价3.4、题目要求1.3、自适应1.3。固定T0-T4、Manager
和Integrator职责不变；不新增角色、不建立逐题别名映射、不注入独立任务。Python只能使用：
C:\Users\illumination\.conda\envs\learn_agent\python.exe

当前主目标是为新增 Q141-Q148 八题得到候选拓扑。最新交接4.3/自适应1.2正式实验已完整结束：
Q145/T4为3/3 selected，其余七题no qualified。最新交接4.5七题T0-T4交付smoke共35条raw，
Q142/T2、Q143/T2、Q143/T4通过，未评分。交接4.14按manifest真实owner收口机器报告并执行有界终审修复闭环；
工具3.18延续隐藏暂存、真实compile与owner pending机制，并拒绝`old_text==new_text`空替换虚增revision；交接4.25/交付4.1在实现契约1.2之上维护逐AC执行账本：Planner契约必须双向覆盖decision与AC并消除可确定的跨AC矛盾，格式和语义恢复各有独立有限预算；程序冻结JSON和SHA-256，契约前源码不能原样重绑，Developer/Tester/Reviewer/机器报告必须绑定同一契约；Tester每次调用只登记一个实际执行的acceptance case，每个缺失AC最多获得两次独立补测阶段，程序只注入当前AC及直接引用decision、完整契约哈希与相对源码路径，禁止Windows绝对路径转义和超长探针脚本。Reviewer文字放行不能覆盖失败账本；Developer不改源码时仍会纠错复测缺失AC。4.25新增程序生成的权威收口快照：机器报告必须逐字段复制当前契约、源码版本、AC通过/缺失集合、Reviewer放行状态和预期overall_status；报告即使发布了新绑定，只要与快照冲突也会获得一次定向重试。testing功能别名改用绑定Agent全部轨迹形成的当前哈希聚合验收账本，不再用最后一条单AC正文代表整体状态；报告收口不再把过期Manager正文作为状态来源。smoke交付失败会写failure并返回非零。4.25仍延续Markdown BLOCKED识别、完成态报告验证和唯一有界修复闭环，并允许Developer定向读取精确锚点；交付4.1继续冻结Python CLI的main入口并拒绝半成品登记；工具仍区分入口存活与业务执行并交叉核对报告成功记录；finalizer3.2在保持执行失败的同时继续修复截断展示，
Reviewer收口只要求绑定当前契约哈希、实读当前产物并明确放行；逐AC覆盖由程序账本判断，不再要求Reviewer正文逐字枚举每个ID。
非完整源码任务只追加紧凑接口证据。自适应1.3在资格分全零时按交付缺口和门禁前Judge评分选择候选。
交付3.9把审计JSON报告和实际JSON输出示例分开验证，后者必须与当前哈希成功执行的规范JSON全等；前者自报阻断或执行声明无轨迹支持时直接失败。
Tester验证要求确定性行为判据但不要求保留字面assert，临时输出只进`deliverables/.runtime/`。
行为证据禁止子进程，必须直接import当前源码；`.read()`/存在性/源码打印都不算行为执行。
交接4.3会按当前源码哈希记录argparse接口失败、返回参数层级纠错，并预拒绝重复的已知错误argv排列。
明确要求完整源码时仍确定性追加哈希校验源码，8,000字符只是正文目标。当前离线测试结果以本节最新记录为准。
不要续跑旧完整目录。Q146/T4两轮五次长验证均已结束，第二轮授权已经使用；当前不得自动开启第三轮。
工具3.18/交接4.25/交付4.1/实现契约1.2的下一步是得到用户新的明确授权后做一次Q146/T4不评分smoke，重点验证AC1-AC10全部通过后权威收口快照令机器报告写入`overall_status=passed`，且testing功能别名由聚合账本通过；当前不得自动再跑。Q145不重跑；
Q074稳定性问题作为独立待办；Q073/Q088/Q138视觉任务暂缓，Q100暂不处理。

不要读取或打印.env；不要覆盖旧实验；每次真实执行使用唯一experiment ID。任何付费DeepSeek调用、
批量运行或删除结果前，先向我说明题目、拓扑、次数、是否评分、预计调用量和输出目录并等待授权。
```

## A. 2026-12-02 较早快照（已被第0节取代，仅供追溯）

本节是 2026-12-02 较早时点的快照，其中部分版本号、Q074状态和待办已经被第0节更新。它只用于
追溯方案演变，不能作为当前执行入口，也不能直接照抄其中命令启动实验。

### 0.1 当前目标与不变量

- 使用 `deepseek-flash / thinking disabled` 执行和评价任务。
- T0-T4 拓扑结构固定；不能为了单题新增、删除或重排拓扑角色。
- 多 Agent 题通过全局功能别名把题干功能映射到已有相容角色，不建立逐题角色映射，不注入独立任务。
- Manager 和 Integrator 的既有职责保持不变；Manager 可接收映射信息并协调，Integrator 负责整合已有交付。
- 同题所有拓扑复用同一份已批准 Rubric；最终资格以最终答案总分、各维最低分、交付硬门槛和稳定性为准。
- 当前稳定性标准是运行 5 次且至少 4 次合格（4/5），单次 smoke 通过不代表拓扑已经稳定选定。
- 图片、图表和其他视觉交付题当前暂缓；Q100 按用户要求暂不处理。
- 不得读取、打印或复制 `.env` 中的密钥；不得未经用户明确授权启动大规模付费运行。

### 0.2 当前代码策略版本

```text
执行模型                         deepseek-flash
执行思考模式                     disabled
Judge模型                        deepseek-flash
Judge思考模式                    disabled
工具策略                         3.6
角色工具策略                     1.6
功能别名策略                     1.1
交接策略                         3.8
交付类型策略                     3.3
finalizer                        2.5
Rubric策略                       2.4
评价策略                         3.3
题目要求策略                     1.3
上下文预加载策略                 1.0
自适应策略                       1.0
Python                           C:\Users\illumination\.conda\envs\learn_agent\python.exe
```

任何语义策略变化都必须升级相应版本或 fingerprint，并使用新的实验 ID。旧策略结果可以诊断，不能
与新策略结果直接合并成同一正式结论。

### 0.3 最近离线验证

2026-12-02 使用指定 Conda Python 运行：

```powershell
& "C:\Users\illumination\.conda\envs\learn_agent\python.exe" -m unittest `
  test_delivery_profiles.py test_handoff_policy.py test_json_repair.py `
  test_agent_tools.py test_rescue_experiment.py test_context_preload.py test_output_boundary.py
```

结果：**119 项全部通过**。其中包括交付类型、角色边界与交接、结构化 JSON 确定性修复、工具权限、
备用 Tavily key 和救援实验逻辑。单元测试通过只证明代码路径没有显性回归，不能代替付费模型的行为级
验证。

2026-12-02 后续收口新增统一 `policy_registry.py`：每次实验进程启动时读取一次当前策略并冻结快照，
manifest/raw 记录统一 fingerprint；诊断型软件交付必须声明 `verification_fixture`，且在首次付费请求前
执行跨策略预检。诊断任务的 `tool_max_output_chars` 不得低于 20000。Q074/T4 仍需在新策略下重新做
单次不评分 smoke，旧 `current-smoke-q074-t4-20261202-141626630` 的失败结果不能复用。

2026-12-02 增加确定性上下文预加载策略1.0：所有声明 `required_context_files` 的题目均由运行器在
首个模型请求前一次性读取、校验并冻结 UTF-8 内容，完整注入公共任务提示；manifest、raw 和 trajectory
记录文件路径、字节数、SHA-256 与 bundle fingerprint。上下文内容变化会使旧 raw/Rubric 缓存失效；
缺失、重复、非 UTF-8、超限或越出 `data/` 的路径会在付费调用前失败。Agent 无需再调用工具证明读取。

2026-12-02 增加严格输入/输出隔离：预加载内容只以 `context://` 只读命名空间提供，项目 `data/`、
任务资产和上下文均禁止写入；每个实际执行 attempt 只有 `workspace/deliverables/` 可写，正式产物登记、
执行证据和 Python 运行期输出都必须位于该目录。同一 task/topology/repeat 最多保留6个 attempt，创建
第7个时只删除最旧的自动 attempt。对应版本为工具3.6、交接3.8、交付类型3.3。

### 0.4 原 140 题当前结果

1. `rubric-review-v1/selected_topologies.csv` 当前仍显示 Q073、Q100 没有合格拓扑。
2. Q073 同时包含 `plot_artifact`，属于当前暂缓的图片/图表交付任务，不继续救援。
3. Q088 是 `visual_explanation`，Q138 包含 `plot_artifact`，均按用户要求暂缓。
4. Q100 按用户要求暂不处理。
5. Q074 是当前仍需完成稳定性验证的非视觉任务：
   - `results/rubric-rescue-v9/tasks/Q074/selected_topologies.csv` 已有 T4 的 1 次正式评分通过；
   - 最终答案分 4.1875，最低维度 4.0，交付门槛通过；
   - 但计划要求 5 次中至少 4 次通过，而且这次结果使用较旧的交付策略；
   - 顶层 `results/rubric-rescue-v9/status.json` 仍为 `not_started`，说明总状态没有和子任务结果同步；
   - 因此 Q074 只能视为“单次成功、稳定性未确认”，应使用当前策略重新完整运行 5 次 T4。

不要把 Q074 子目录中的单次 `selected` 当成最终稳定结论。救援汇总必须同时检查计划次数、已完成次数、
合格次数和策略版本。

### 0.5 新增八题 Q141-Q148 当前结果

旧实验 `results/complex-topology-v2` 中只有 Q145 选择了 T4；Q141、Q142、Q143、Q144、Q146、Q147、
Q148 均显示 `no_qualified_topology`。这些是旧策略结果，必须与后续定向验证叠加解读：

| 任务 | 当前最新证据 | 下一步 |
|---|---|---|
| Q141 | `modular-diagnosis-q141-v9` 中 T4 在交付策略 3.1 下通过，但使用 `--no-evaluate` | 用 T4 做正式评分和 5 次稳定性验证 |
| Q142 | `artifact-tool-smoke-q142-t4-v9` 中 T4 单次交付通过，但交付策略为 2.0 | 当前策略下先验证 T3、T4，再对通过者做 5 次评分 |
| Q143 | `artifact-tool-smoke-q143-t1-v3` 中 T1 单次交付通过，但策略较旧 | 当前策略下重新验证 T1，再做 5 次评分 |
| Q144 | 只有旧版所有拓扑交付失败记录 | 先用当前策略单次验证预期拓扑 T2 |
| Q145 | 旧实验已选择 T4 | 无需进入本轮救援 |
| Q146 | 只有旧版所有拓扑交付失败记录 | 先分别单次验证 T3、T4 |
| Q147 | 旧版仅 T1 交付通过，但题目预期 T3；旧评分还发生 JSON 解析失败 | 当前策略验证 T3，并验证修复后的正式评分 |
| Q148 | 只有旧版所有拓扑交付失败记录 | 先用当前策略单次验证 T4 |

Q141 和 Q147 在 `complex-topology-v2/failures.jsonl` 中出现过 Judge 结构化 JSON 解析失败。当前代码已经
加入确定性修复且相关单测通过，因此现阶段不要继续凭旧 failure 修改解析器；应重新评分验证真实效果。

### 0.6 仍需修改或核验的程序内容

1. **救援状态同步**：顶层 `status.json` 应从子任务输出刷新，不能长期停留在 `not_started`。
2. **稳定性完成条件**：救援计划为 5 次/至少 4 次通过时，单次 1/1 通过不能被上层当成最终稳定
   `selected`。建议显式记录 `in_progress`、`completed_repeats`、`planned_repeats` 和
   `qualified_passes`。
3. **定向验证回写**：Q141-Q143 的后续定向结果尚未合并回 `complex-topology-v2` 总汇总。不要直接
   覆盖旧实验；应生成新的验证实验或一份来源清晰的综合状态报告。
4. **旧结果策略失效**：Q142、Q143 和 Q074 的单次成功来自旧交付策略，只能证明修复方向有效，不能
   替代当前策略下的正式复测。
5. **评分 JSON 验证**：对 Q141、Q147 重新评分，确认确定性修复在真实 Judge 输出上有效。

### 0.7 推荐的下一步顺序

1. 先检查是否有仍在运行的 Python 实验进程；不要干扰当前进程或复用其输出目录。
2. 修复/验证救援状态汇总：未完成计划次数时保持 `in_progress`，不得提前写最终稳定选择。
3. 用当前代码做低成本单次交付验证：Q074/T4、Q142/T3+T4、Q143/T1、Q144/T2、Q146/T3+T4、
   Q147/T3、Q148/T4。Q141 已完成当前策略的单次交付验证。
4. 单次交付通过后，再对候选拓扑运行正式评分和 5 次稳定性验证，以 4/5 为准。
5. Q073、Q088、Q138 暂缓；Q100 暂不处理。
6. 每次实际模型执行必须使用唯一目录；同一模型保留最近 6 个自动生成目录，旧目录删除逻辑必须只
   作用于自动目录且不能误删人工命名或当前运行目录。

### 0.8 当前最重要的结果路径

| 路径 | 内容 |
|---|---|
| `results/rubric-rescue-v9/plan.json` | Q074 的 5 次、4/5 救援计划 |
| `results/rubric-rescue-v9/status.json` | 当前仍未同步的顶层状态 |
| `results/rubric-rescue-v9/tasks/Q074/selected_topologies.csv` | Q074 单次 T4 评分通过证据 |
| `results/complex-topology-v2/selected_topologies.csv` | 新增八题的旧版拓扑选择汇总 |
| `results/complex-topology-v2/failures.jsonl` | Q141、Q147 的旧 Judge JSON 失败 |
| `results/modular-diagnosis-q141-v9/raw/Q141/T4/r0.json` | Q141 最新交付策略 3.1 单次通过证据 |
| `results/artifact-tool-smoke-q142-t4-v9/raw/Q142/T4/r0.json` | Q142 T4 旧策略单次交付通过证据 |
| `results/artifact-tool-smoke-q143-t1-v3/raw/Q143/T1/r0.json` | Q143 T1 旧策略单次交付通过证据 |

### 0.9 给下一次 AI 的直接工作提示词

```text
请继续处理 E:\pytest\lightAI\ai_for_dian 项目。第一步必须完整阅读
E:\pytest\lightAI\ai_for_dian\GPT_HANDOFF.md 的“2026-12-02 当前有效交接”部分，随后核对当前
代码常量、最新 results 和是否存在仍在运行的实验进程。不要从头重新设计，也不要直接相信旧汇总；
应以最新 raw、manifest、evaluation 和当前策略版本为准。

当前固定条件：执行与 Judge 都使用 deepseek-flash / thinking disabled；T0-T4 拓扑不变；Manager
和 Integrator 功能不变；多 Agent 题使用全局功能别名映射到已有相容角色，不建立逐题映射，不注入
独立任务。当前代码版本应为：工具3.6、角色工具1.6、功能别名1.1、交接3.8、交付类型3.3、
finalizer 2.5、Rubric 2.4、评价3.3、题目要求1.3。Python 必须使用：
C:\Users\illumination\.conda\envs\learn_agent\python.exe

当前需处理的核心问题不是继续改拓扑，而是完成验证和状态收口：
1. Q074/T4 已单次评分通过，但没有满足5次中至少4次通过，且顶层status仍为not_started；先检查并
   修复/验证救援状态同步和稳定性完成条件，不能把1/1误当成最终稳定选择。
2. Q141/T4 已在当前交付策略3.1下单次交付通过但未评分，需要正式评分和5次稳定性验证。
3. Q142/T4、Q143/T1 仅在旧策略下单次交付通过，需要当前策略复测。
4. Q144/T2、Q146/T3+T4、Q147/T3、Q148/T4 尚未用当前通用模块验证；先单次交付smoke，通过后
   才做5次正式评分。
5. Q141和Q147旧实验发生过Judge JSON解析失败；当前确定性修复单测已通过，应重新评分验证，
   不要仅凭旧failure继续改解析器。
6. Q073、Q088、Q138属于当前暂缓的视觉交付；Q100暂不处理。

先使用指定Python运行相关离线测试。任何付费DeepSeek调用、批量运行或删除结果目录之前都要向我
说明将运行哪些题、拓扑、次数、是否评分和预计消耗；未经我明确授权，不要启动大规模付费运行。
不要读取或输出.env密钥，不要覆盖旧实验目录，每次真实模型执行使用新的唯一目录。
```

## B. 2026-11-23 历史总览（仅供追溯，当前执行以第0节为准）

本节记录 2026-11-23 当时的状态。其版本号、未完成事项、测试数量和运行命令已经过时；保留它们
只用于理解历史决策，不能覆盖第0节的当前结论。

### 0.1 最终目标

本项目不是寻找一个对所有题都通用的“最佳拓扑”，而是要对 `data/tasks.jsonl` 的每一道任务分别求解：

> 使用 `deepseek-flash / thinking disabled` 复用 AdaRubric，对同一任务运行 T0-T4 五个固定拓扑；
> 在最终答案质量稳定达标的拓扑中，选择实际生成 Token 最少的拓扑，并保存可审计轨迹、Oracle
> 选择和 DPO 数据。

形式化地说，对每个任务先施加质量与稳定性约束，再最小化生成成本：

```text
候选拓扑必须：最终答案总分 >= 4.0
             且每个最终答案维度 >= 4.0
             且三次独立复测全部通过
             且满足多 Agent / 上下文硬门槛

在满足以上条件的拓扑中：minimize mean(effective_total_tokens)
```

目标中的 `effective_total_tokens` 应等于成功尝试的执行拓扑与共享finalizer Token，再加上为了得到
该答案而发生的 `discarded_attempt_tokens`。Rubric生成和Judge评价的Token不属于未来部署某个拓扑
时的生成成本，因此不参与拓扑成本排序，但应单独审计实验预算。成本永远不能反向影响质量分。

**当前实现缺口**：代码已经完整记录 `discarded_attempt_tokens`，但
`adaptive_observations()` 和 `write_topology_selection()` 目前仍只用 `total_tokens` 排序，没有把
废弃重跑Token相加。因此“包含废弃尝试的真实成本最小化”尚未完全实现。修复时应新增明确的
`effective_total_tokens = total_tokens + discarded_attempt_tokens` 并让阶段筛选、最终Oracle、
summary/topology_summary/selected_topologies统一使用；这属于自适应成本策略变更，必须升级policy并
重新做代表性验证，不能静默改写旧结果。

### 0.2 当前版本和不可替换的运行环境

```text
执行模型              deepseek-flash
执行思考模式          disabled
Judge模型             deepseek-flash
Judge思考模式         disabled
工具策略              2.2
finalizer             1.3
Rubric策略            2.4
评价策略              3.2
题目要求策略          1.2
自适应策略            1.0
默认工具执行批次      5
Python                 C:\Users\illumination\.conda\envs\learn_agent\python.exe
```

不得读取、打印或复制 `.env` 中的密钥。执行与Judge不得换成思考模型或其他模型后仍冒充同一实验。

### 0.3 当前端到端工作流

1. **任务预检**：140题必须有非空 `required_answer_elements` 和
   `rubric_dimension_mode=dynamic`。上下文题的文件必须存在；缺失时在付费调用前跳过。
2. **生成同题唯一 Rubric**：AdaRubric读取题目、必答项和上下文，自行生成恰好五个任务特定、
   尽量正交的中文维度、权重和1-5分标准。同一道题所有拓扑和复测共享同一份Rubric。
3. **校验必答项覆盖**：Rubric必须输出 `requirement_coverage`。每个必答项必须逐字、恰好一次
   映射到一个真实维度；遗漏、虚构、重复或未知维度会触发重新生成，最多3次。
4. **第一阶段执行**：T0-T4各运行一次。角色和拓扑固定，不能按题临时改拓扑。工具总开关、
   Python、网页抓取和网页搜索默认开启，再由角色级权限限制谁能联网或执行。
5. **统一最终答案**：finalizer 1.3只整理候选已有内容，不得补充新事实；必须保留题目要求的代码、
   表格、图表、文件内容和用户可见的角色/阶段产物。
6. **Judge双评分**：同一Rubric分别产生 `trajectory_score` 和独立的
   `final_answer_score/final_answer_dimension_scores`。长轨迹分块时每块都看到同一最终答案。
7. **资格判断只看最终答案**：正式配置为 `qualification_score_source=final_answer`。总分必须>=4，
   且每一维都>=4；轨迹分只用于诊断，不进入Oracle质量门槛。
8. **应用独立硬门槛**：明确要求多Agent的10道题不允许T0成为chosen；18道上下文题必须实际成功
   读取所有 `required_context_files`，只列目录或文件名不算读取。违反时资格分置0。
9. **第二、三阶段自适应复测**：优先复测低成本达标、阈值附近、前两次不一致或仍有希望的拓扑，
   而不是无差别让所有拓扑跑三遍。
10. **Oracle决策**：只有完成三次且3/3通过的拓扑算稳定合格。当前代码选择三次平均
    `total_tokens`最低者；目标状态应改为平均`effective_total_tokens`最低者，见0.1中的实现缺口；
    若多个合格拓扑成本在最低值10%范围内，输出 `oracle_uncertain`，不强行选择。没有稳定合格者时，
    根据是否仍有部分通过/接近阈值输出 `oracle_uncertain` 或 `no_qualified_topology`。
11. **DPO生成**：默认按最终答案分配对，分差至少0.5；chosen必须通过总分、每维、多Agent和上下文
    全部门槛。不得跨题配对，也不得因为便宜就把低质量答案标为chosen。
12. **逐题原子保存与容错**：raw、rubric、evaluation、failure均逐步落盘。140题长任务不要传
    `--fail-fast`；单题失败写入 `failures.jsonl` 后继续，断点和废弃尝试均需可审计。

### 0.4 必答项目前如何产生

当前 `required_answer_elements` 不是由AdaRubric生成，而是来自
`data/task_required_elements_review.json` 的140题逐题语义整理结果。题目要求策略1.3已将其573个必答项
整合到 `data/tasks.jsonl`；`audit_task_requirements.py` 强制以该审核文件为唯一必答项数据源，不再按标点拆句。
AdaRubric只负责把这些审核后必答项语义映射到动态维度。程序能验证映射结构完整，却不能完全验证
“映射到这个维度是否语义最合理”。

题目要求策略1.2新增人工预审工作流：`--rubric-only`只调用Rubric生成器，写出
`rubric_reviews/Qxxx.json`，不运行拓扑、不生成答案也不评分答案；审核者只能修改
`reviewed_requirement_coverage`并把`review_status`设为`approved`。正式运行配合
`--require-approved-rubrics`时，会在任何Agent调用前校验任务/工具/模型/策略指纹、生成Rubric哈希、
五维结构和必答项完整唯一覆盖。`data/task_required_elements_review.json`已标记为
`integrated_into_tasks_jsonl`，其 `proposed_required_answer_elements` 已全部写入主任务集，后续审计脚本也会继续以它为唯一来源。
- 同一 `deepseek-flash` 既生成回答又生成Rubric/评分，存在自偏好和评分饱和风险；固定温度、同题
  同尺和重复测量只能降低混杂，不能消除，阈值仍需代表题校准。
- DeepSeek非思考模式可能输出损坏JSON；Rubric和Judge已有最多3次结构化纠错，但仍可能单题失败。
- “工具可用”不等于模型会正确选工具；曾出现不运行Python、重复读取、未真正画图、finalizer删除
  交付物等问题。函数测试全绿不能替代行为级付费smoke。
- Tavily额度曾发出80%告警。旧全量到Q027附近累计大量搜索与重试，跨题缓存复用仍弱。额度耗尽会
  返回计划限制错误并污染后续工具条件。不要在同一实验中途切换Tavily/Exa/Brave或关闭搜索；
  搜索供应商属于实验条件，若切换必须记录供应商、升级指纹并使用新实验ID。
- 严格的“总分>=4 + 每维>=4 + 3/3通过”会产生较多 `oracle_uncertain`。这不是自动应当放宽的bug；
  先区分真实持续缺项、Judge波动、Rubric不合理和基础设施失败，再决定是否修改政策。
- 五个动态维度尚未做真实付费smoke验证 `requirement_coverage` 的稳定返回；离线测试只能证明校验
  代码正确，不能证明DeepSeek每次都能在3次内生成合规映射。
- Oracle当前没有把`discarded_attempt_tokens`计入排序成本，是与最终目标直接相关的高优先级缺口；
  在宣称“已得到真实Token最少拓扑”前必须修复并验证。

### 0.5 当前数据和实验状态

- `data/tasks.jsonl`：140题，schema 1.2；140/140为动态维度，140/140有非空必答项；不存在固定
  `answer_dimensions`。10道多Agent题，18道提供上下文且文件齐全。
- Q006、Q093、Q133、Q139的上下文是按用户要求模拟补充，带
  `synthetic_context=true`，不得在论文或报告中称为真实学生材料。
- 离线测试：使用指定Conda Python，最近为22项全部通过，并通过`py_compile`。
- `results/deepseek-full-140-policy22-v1`：这是Rubric 2.3/题目要求1.0的旧策略实验，现有75个
  evaluation、666个raw，最后停在Q078/T1-r0；检查时无活动Python进程。近期failure包含Q072/Q073
  的模型连接失败。该目录可用于旧策略分析，不能与2.4结果合并。
- Rubric 2.4尚未进行任何真实付费smoke。当前代码继续使用旧experiment ID会使旧rubric/evaluation
  失效或归档，产生方法混杂；必须使用新ID。

### 0.6 新接手AI的下一步顺序

1. 完整读本文件，再核对代码常量、`data/tasks.jsonl`和最新results，不要从头重构。
2. 使用指定Python运行离线测试；不得读取`.env`。
3. 先用新experiment ID选少量代表题做Rubric 2.4付费smoke，至少包含：普通知识/比较题、联网资源题、
   单文件或代码题、多文件统计/图表题、多Agent题。重点检查五维正交性、必答项映射、实际交付物、
   上下文读取、最终答案每维门槛和JSON稳定性。
4. smoke通过后再决定是继续分析旧2.3实验，还是启动全新的2.4代表性自适应实验。未经用户明确授权，
   不得启动新的140题全量付费运行。
5. 若最终启动2.4全量，运行前必须确认Tavily或替代搜索服务的额度足够；供应商和工具策略在同一
   实验内保持固定。长任务省略`--fail-fast`。

### 0.7 不可轻易更改的不变量

- 固定T0-T4和固定角色是实验自变量；不能为某道题临时增删角色或拓扑。
- 同题所有拓扑与复测必须共享完全相同的Rubric。
- 质量先于成本；Judge不得看到成本后调整质量分。
- 成本必须按真实生成消耗计算；成功尝试、finalizer和为得到该结果而废弃的基础设施尝试均要计入，
  但Judge/Rubric评价开销与部署拓扑生成成本分开报告。
- 正式质量依据是最终答案，不是内部协作评分；轨迹只用于诊断。
- 明确要求多Agent时使用独立拓扑硬门槛，不把隐藏协作混入Rubric。
- 多Agent题使用 `functional_aliases.py` 的全局功能别名规则，不建立逐题映射。每个题干功能必须
  映射到不同且相容的真实Agent，并在轨迹中有非空输出证据。不相容拓扑仍执行，但协作资格置零；
  不注入独立子任务，不改变Integrator和Manager功能。
- 上下文题必须实际读取全部登记文件；实际交付物不能用计划或承诺替代。
- 工具默认批次为5，不要为了单个联网题的成本把全局轮数再次降到2。
- 所有语义策略变化都必须升级policy/fingerprint并使用新experiment ID；不能静默混用缓存。
- 不删除旧结果，不覆盖旧实验，不泄露密钥，不未经授权启动全量付费训练。

### 0.8 代码与产物地图

新接手时优先查看这些文件，不要先全仓重构：

| 路径 | 作用 |
|---|---|
| `run_experiment.py` | 总编排、缓存、三阶段复测、资格门槛、Oracle、summary和DPO |
| `agent_system.py` | 固定T0-T4拓扑与角色连接关系 |
| `Role/*.json` | 固定角色提示和职责 |
| `run_agent_network.py` | 多Agent轮次执行、模型工具循环、Token与trace统计 |
| `agent_tools.py` | 工具实现、安全边界、角色权限、联网重试、缓存与工具指纹 |
| `audit_task_requirements.py` | 140题必答项、上下文、多Agent标签的数据迁移/审核脚本 |
| `data/tasks.jsonl` | 当前140题主数据；schema 1.2，动态维度模式 |
| `adarubric/generator/` | 动态五维Rubric提示、结构化生成、覆盖映射校验 |
| `adarubric/evaluator/` | 轨迹分块评分、最终答案独立评分、聚合 |
| `test_agent_tools.py` | 当前离线回归测试 |
| `results/<experiment-id>/manifest.json` | 实验条件快照，判断结果能否比较的第一依据 |
| `results/<id>/raw/Qxxx/Tx/rN.json` | 原始执行轨迹、最终答案、工具与Token审计 |
| `results/<id>/rubrics/Qxxx.json` | 同题共享的固定Rubric缓存及生成条件 |
| `results/<id>/evaluations/Qxxx.json` | 轨迹分、最终答案分、维度分、资格与Oracle元数据 |
| `results/<id>/failures.jsonl` | 单题/单拓扑失败记录；长任务应记录后继续 |
| `summary.csv` | 每条轨迹与重复的明细汇总 |
| `topology_summary.csv` | 每题每拓扑的重复均值、通过率和成本 |
| `selected_topologies.csv` | 每题最终selected/uncertain/no-qualified决策 |
| `dpo*.jsonl/csv` | 通过资格检查的chosen/rejected最终答案对 |

判断结果是否可合并时至少比较：执行/Judge模型及思考模式、题目指纹、Rubric/评价/题目要求策略、
finalizer版本、工具指纹、资产摘要、自适应参数、质量阈值、每维阈值和搜索供应商。目录名相似不代表
实验条件相同，必须以manifest和evaluation metadata为准。

## B.1 项目在做什么（历史说明）

`ai_for_dian` 复用了 `AdaRubrics-main` 的多 Agent 与 AdaRubric 评价思路，并参考
`AdaRubrics-copy` 接入 DeepSeek。项目的目标是：

1. 对 `data/tasks.jsonl` 中的140道任务（包含整理题、真实提问题和模仿题），分别运行T0-T4五种Agent拓扑；
2. 用统一的 AdaRubric 对轨迹和最终答案评分；
3. 在质量达标的拓扑中选择成本最低且结果稳定的拓扑；
4. 生成 `selected_topologies.csv` 和 DPO pairs，供后续训练使用；
5. 对需要源码、日志、草案、论文或最新资料的问题，提供安全、可审计的 Agent 工具。

当前执行模型和 Judge 都要求使用：

- 模型：`deepseek-flash`
- 思考模式：`disabled`（非思考模式）
- `.env` 中 `JUDGE_REUSE_EXECUTOR_CONFIG=true`，因此 Judge 会复用 DeepSeek，
  即使 `.env` 还保留 Qwen 的 `JUDGE_*` 字段，这些字段也会被覆盖。

## B.2 训练与拓扑逻辑（历史说明）

角色定义位于 `Role/*.json`，角色不是根据问题动态生成的，而是固定角色：

- generalist
- planner
- developer
- researcher
- tester
- integrator
- reviewer
- manager

固定拓扑位于 `agent_system.py`：

| 拓扑 | 角色 |
|---|---|
| T0 | generalist |
| T1 | planner、developer、tester、integrator |
| T2 | planner、researcher、developer、tester、integrator |
| T3 | planner、developer、tester、reviewer |
| T4 | manager、planner、researcher、developer、tester、reviewer |

自适应复测使用三阶段策略：

1. 阶段一：五个拓扑各运行一次；
2. 阶段二：复测首次达标且成本低、成本接近、分数接近阈值或接近达标的拓扑；
3. 阶段三：复测前两次不一致或仍无法确认的拓扑；
4. 三次后仍不稳定则输出 `oracle_uncertain`，不强行选择。

正式阈值目前使用：

- `quality_threshold=4.0`
- `qualification_score_source=final_answer`
- `final_answer_dimension_min_score=4.0`
- `min_pass_rate=1.0`
- 自适应模式要求 `--repeats 3`

### 2.1 正式目标函数：最终答案质量优先

项目最终目标已经明确为：**对每道题，在最终答案质量稳定达到阈值的前提下，选择实际生成
Token 消耗最低的拓扑**。因此：

- 达标判定固定使用 `qualification_score_source=final_answer`；
- DPO 文本对固定使用 `dpo_score_source=final_answer`；
- 内部角色分工、协作次数、拓扑形状、工具调用数量和工作流是否“看起来完整”不进入质量分；
- `trajectory_score`、逐步评分、工具审计和角色轨迹继续保存，但只用于诊断失败、检查取证真实性、
  发现提示词/工具问题和研究分析，不作为 topology qualification gate；
- 如果题目要求“不同角色/阶段”的产物，Rubric 评价最终答案是否呈现了这些用户可见的观点、章节、
  交接内容或验证结果，而不是评价内部是否真的由某个命名 Agent 完成；
- 在达到质量阈值且通过三阶段稳定性要求的拓扑中，按生成轨迹记录的实际总 Token（包括 finalizer
  和废弃基础设施重试成本）选择最低者。Judge/Rubric 的离线评价开销不作为部署拓扑成本。

Rubric 策略 2.4 要求所有维度既能从轨迹中核查，也必须能从最终答案本身评分；五个维度由
AdaRubric按每题原文动态生成，并用 `requirement_coverage` 覆盖逐题保存的必答项，同时禁止生成
“内部协作质量”“角色分配”“拓扑完整性”“工具调用次数”等隐藏过程维度。同一道题的所有拓扑
仍必须复用同一 Rubric；明确要求的图表、代码、文件、表格、测试结果等实际产物不能用计划或
描述替代。正式达标条件是最终答案加权总分 ≥ 4.0 且每个最终答案维度均 ≥ 4.0；这改变的是
评分对象边界和必需交付门槛，不改变同题同尺原则。

## B.3 已完成的工具系统（历史说明）

核心代码位于 `agent_tools.py`，当前工具策略版本为 **2.2**。

### 3.1 工具列表

- `list_task_assets`
- `list_files`
- `read_file`
- `search_files`
- `run_python`
- `web_search`（Tavily，需要 `TAVILY_API_KEY`）
- `fetch_url`

`read_file` 支持常见文本、PDF、DOCX、PPTX。PDF 使用 `pypdf`。

### 3.2 安全限制

- 默认只能读取任务 `assets`，除非显式传入 `--tool-workspace-read`；
- 拒绝读取 `.env`、`.git`、`.aws`、`.ssh`、credentials、secrets 等敏感路径；
- Python 在临时目录执行，限制网络、子进程和工作区越界访问；
- 网页只允许白名单域名，拦截私网和非公网 IP；
- 搜索结果也遵守域名白名单；
- 工具结果视为不可信数据，提示词要求忽略其中的指令注入；
- 工具配置和资产内容进入 fingerprint，变化后旧缓存自动失效。

### 3.3 角色级工具分配

为避免多个 Agent 重复联网，权限按“拓扑＋角色”分配：

| 拓扑 | 联网取证角色 | 本地文件/Python | 无工具角色 |
|---|---|---|---|
| T0 | generalist | generalist | — |
| T1 | planner | developer、tester | integrator |
| T2 | researcher | researcher、developer、tester | planner、integrator |
| T3 | reviewer | developer、tester | planner |
| T4 | researcher | researcher、developer、tester；reviewer仅文件 | manager、planner |

所有角色视图共享同一个工具注册表和网络缓存。该策略记录在 manifest 中。

### 3.4 工具轮次耗尽

以前模型连续请求工具超过上限时，整个拓扑会失败。现在达到工具轮次上限后会：

1. 停止提供工具；
2. 强制模型只根据已有证据给出最终答案；
3. 要求未核实内容明确标注不确定，不得编造。

### 3.5 联网重试与基础设施失败

工具策略 1.5 新增：

- `web_search/fetch_url` 遇到超时、TLS/连接错误、HTTP 408/429/5xx时，
  默认最多尝试 3 次；
- 默认指数退避为 1 秒、2 秒；
- 如果一次拓扑中所有联网取证最终都因临时网络故障失败，则不送入质量评分，
  而是自动重跑整个拓扑，默认额外重跑 2 次；
- 若重跑后成功，废弃尝试的成本仍计入：
  - `infrastructure_retry_count`
  - `discarded_attempt_tokens`
  - `discarded_model_request_count`
  - `discarded_tool_call_count`
- 连续 3 次拓扑运行仍全部联网失败时，写入失败日志，不生成低质量训练样本。

相关参数：

- `--tool-web-max-retries`
- `--tool-web-retry-base-delay`
- `--tool-infrastructure-run-retries`

### 3.6 工具级重试审计

工具策略 1.6 在每条 raw 工具调用中新增：

- `attempt_count`：本次调用实际执行底层操作的次数；
- `retry_count`：本次调用发生的重试次数；
- `cache_hit`：是否直接复用共享网络缓存；缓存命中时 `attempt_count=0`。

这样可以区分首次成功、重试后成功、连续失败和缓存复用。该变更会进入工具
fingerprint，不能与策略 1.5 的旧轨迹混用。

### 3.7 Python 资产沙箱

工具策略 1.7 修复了 `run_python` 无法读取声明 assets 的问题：

- 运行前把声明资产复制到独立临时目录，并保留 `data/...` 相对路径；
- Python 只能访问临时副本和解释器自身文件，不能修改工作区原文件；
- 目录资产递归复制普通文件，跳过符号链接和敏感路径；
- 非零退出码现在记录为 `ok=false`、`failure_kind=execution_error`。

### 3.8 工具轮数与角色执行引导

工具策略 1.8 做了三项修正：

- `max_tool_rounds` 的默认值恢复为 **5**，CLI 默认值也统一为 5；它表示最多实际执行
  5 批工具调用，不是总模型请求数。实现中的 `range(max_rounds + 1)` 会允许模型在工具
  批次之后再返回答案；若第 6 次仍请求工具，还会额外发起一次无工具的强制总结请求。
- 当任务声明的是单个文件时，`list_files` 可以安全列出其虚拟父目录，但只显示已声明资产，
  不泄露未授权的同级文件。这样 `data/Q078` 之类的定位请求不会白白消耗一轮。
- planner/developer/tester 收到不同的执行提示：planner 避免重复通读，developer 对表格和代码
  尽早执行 Python，tester 必须进行独立的可执行验证，而不是再次复述文件。

联网成本仍依靠角色级联网权限、共享缓存、`--tool-max-output-chars 6000` 和审计控制，不能再用
全局压缩工具轮数的方式解决。需要多步本地验证的任务不能沿用 Q095 的 `--tool-max-rounds 2`。

### 3.9 必需产物交付

工具策略 2.2 明确要求：用户需要图表、代码、表格或文件时，最终答案必须包含可直接使用的实际
交付，不能只给绘图规格、实现计划或“稍后生成”的承诺。`run_python` 临时目录中的文件不会自动
交付，因此 Agent 必须把关键结果转为答案内可见的 Markdown/Mermaid/ASCII 图、表格、代码块或
完整内容。该提示变化进入工具 fingerprint，不能与策略 1.8 轨迹混用。

## B.4 已遇到的问题和解决办法（历史说明）

### 4.1 Agent 不能联网、检查代码或读取附件

原因：原始运行器只调用模型，没有工具协议。

解决：实现 OpenAI-compatible 原生 `tool_calls` 循环，加入文件、Python、网页搜索与抓取工具，
并将工具调用记录写入轨迹。

### 4.2 启用 web_search 后提示缺少 TAVILY_API_KEY

原因：Tavily 搜索需要独立 API Key。

解决：在 `.env` 配置 `TAVILY_API_KEY`。不要在日志、文档或对话中暴露真实密钥。

### 4.3 IDE 提示无法导入 pypdf

原因：最初 Codex 终端使用了系统 Python 3.13，而项目实际使用 Conda 环境。

当前推荐解释器：

```text
C:\Users\illumination\.conda\envs\learn_agent\python.exe
```

该环境已经可以导入 `pypdf`。若 IDE 仍提示错误，应重新选择上述解释器并 Reload Window。

### 4.4 pypdf 输出大量 `Ignoring wrong pointing object` 警告

原因：ns-3 官方 PDF 的交叉引用表有瑕疵，但 pypdf 可以自动修复并提取文字。

解决：只屏蔽 pypdf 的可恢复修复噪声；真正的解析失败仍会抛异常。已添加测试。

### 4.5 T2/T3/T4 因工具调用超过 4 轮而失败

原因：旧逻辑达到上限后直接抛异常。

解决：工具预算耗尽后强制总结，不再让整条拓扑失败。

### 4.6 T1 Token 从约 5 万暴涨到约 32 万

原因：旧版给 T1 的 planner、developer、tester 都开放完整联网工具，每个角色都独立搜索；
工具输出在后续请求中反复进入上下文。

解决：实施角色级工具分配、共享联网缓存和 6000 字符工具输出上限。曾经为了 Q095 的联网
smoke 临时把推荐参数写成：

```text
--tool-max-rounds 2
--tool-max-output-chars 6000
```

在策略 1.4 的 Q095 实验中，T1 从 319,823 Token 降到 82,601，约下降 74%。
其中“2 轮”只是针对该联网样例的局部降本参数，不应成为全局默认。它使数据任务没有足够
步骤完成“定位→读取→计算→复核”。策略 1.8 已把默认和后续推荐值恢复为 5，成本控制保留
在角色权限、缓存和输出截断层。

### 4.7 Judge 到底是 Qwen 还是 DeepSeek

曾经 `.env` 中有 Qwen Judge 配置，容易混淆。

当前确认：

```text
JUDGE_REUSE_EXECUTOR_CONFIG=true
executor_model=deepseek-flash
judge_model=deepseek-flash
executor_thinking_mode=disabled
judge_thinking_mode=disabled
```

### 4.8 Q095 第三次 T0 跌到 3.7143

原因不是普通模型波动，而是两次搜索和一次抓取全部超时。旧代码仍把该答案送给 Judge，
造成 `oracle_uncertain`。

解决：工具策略 1.5 增加单次联网重试和整条拓扑基础设施重跑；全网失败样本不再计入质量复测。

## B.5 重要实验结果（历史说明）

### 5.1 旧基线

`results/deepseek-nonthinking-qwen-judge-v1`

- 旧的无工具基线；
- Judge 当时是 Qwen；
- 可以保留用于对照，不应覆盖或删除；
- 不能与当前工具策略轨迹混为同一实验条件。

### 5.2 工具实验 v1/v2

- `deepseek-tools-qwen-pilot-v1`：T2-T4曾因工具轮次耗尽失败；
- `deepseek-tools-deepseek-pilot-v2`：所有角色重复联网，T1达到319,823 Token；
- 仅用于问题定位和成本对比，不作为正式训练结果。

### 5.3 角色级工具实验 v3

目录：`results/deepseek-role-tools-pilot-v3`

该实验完整结束，无执行失败，角色权限正确。结果：

| 拓扑 | 次数 | 最终答案均分 | 通过率 | 平均 Token |
|---|---:|---:|---:|---:|
| T0 | 3 | 4.5238 | 66.7% | 27,612 |
| T1 | 1 | 4.2857 | 100% | 82,601 |
| T2 | 1 | 3.0000 | 0% | 111,341 |
| T3 | 1 | 5.0000 | 100% | 138,213 |
| T4 | 1 | 3.4286 | 0% | 208,341 |

最终为：

```text
oracle_uncertain
candidate_topologies=T0
reason=no_stable_qualified_topology_after_three_runs
```

但 T0 第三次是网络全部超时导致的无证据答案，所以 v3 的 Oracle 结果不应作为最终结论。
v3 生成的 16 条 DPO pair 也不建议直接作为正式训练数据。

### 5.4 工具审计与资产 smoke v5

目录：`results/deepseek-tool-audit-assets-smoke-v5`

策略 1.6 下运行 Q008、Q047、Q078、Q094、Q095、Q138、Q140 的 T0 各一次：

- Q008、Q047、Q095、Q140 达标；Q078、Q094、Q138 未达标；
- Q095 的 PDF 抓取在第 3 次尝试成功，验证了 `attempt_count=3/retry_count=2`；
- Q008 没有产生不必要工具调用；
- Q094 暴露 `run_python` 临时目录看不到 CSV 的问题；
- Q078/Q138 主要受 T0 无法满足显式多 Agent 分工影响，Q138 还未完成绘图。

Q094 问题已在策略 1.7 修复，旧 v5 结果只用于定位问题，不能作为 1.7 的训练结果。

### 5.5 Python 与多 Agent smoke v6/v7

- `results/deepseek-python-assets-smoke-v6`：Q094/T0，策略 1.7，最终答案分数 3.0714。
  Python 已经可以访问资产，但模型没有选择 `run_python`，而是读取被截断的整份 CSV，说明
  “工具可用”不等于“模型会正确使用工具”。
- `results/deepseek-multiagent-assets-smoke-v7`：Q078、Q138 的 T1 各一次，均未达标；
  Q078 最终答案 3.5、51,214 Token、15 次工具调用；Q138 最终答案 3.0、115,172 Token、
  12 次工具调用。planner/developer/tester 重复列举和读取资产，均未调用 Python；Q138 没有
  完成统计和图表。Q078 还暴露 finalizer 删除角色交接信息、但 Rubric 又评价协作过程的冲突。
- v6/v7 没有 `failures.jsonl`，不是网络基础设施失败；问题在工具选择、轮数和评价语义。

策略 1.8 已针对这些现象恢复 5 轮、加入虚拟父目录和角色执行引导；finalizer 升为 1.1，
当原任务明确要求角色/阶段交付时必须保留这些可见产物。旧 v6/v7 不能与 1.8 混用。

### 5.6 最终答案 Rubric smoke v8

目录：`results/deepseek-answer-rubric21-smoke-v8`。Q078、Q094、Q138 的 T0/T1 各运行一次，
无 `failures.jsonl`，配置为 DeepSeek Flash 非思考、工具 1.8、Rubric 2.1、finalizer 1.1。

- Rubric 已成功排除隐藏协作维度；6 条轨迹均实际调用 Python。
- 单次候选为 Q078/T0（4.8，40,419 Token）、Q094/T1（4.3571，124,257 Token）、
  Q138/T0（4.5，91,724 Token）；因仅一次重复，这些不是稳定 Oracle。
- Q078/T1 两次使用 Windows 沙箱外的 `/tmp` 导致 `execution_error`，随后恢复成功；审计正确。
- Q138/T0 和 T1 都没有实际交付图表，但加权总分仍达到 4.5/4.0，证明单靠平均分会让其他
  高分维度掩盖必需交付失败。v8 的 Q138 DPO pair 不应使用。
- 用新门槛对 v8 只读回放后，Q138 pair 被排除，只保留 Q078、Q094 两条 chosen 达标 pair。

因此评价策略升级到 3.1：最终答案必须同时满足总分阈值和每维最低分，DPO chosen 也必须通过
同一门槛。Rubric 升级到 2.2，工具策略升级到 1.9。v8 仅用于定位问题，不能作为新策略训练结果。

## B.6 AdaRubrics-main 方法契约（历史方法说明）

以下内容来自对 `AdaRubrics-main` 的 pipeline、models、generator、evaluator、aggregator、filters、
reward 和 reliability 实现的核对，是本项目的方法基础。任何修改若改变这些契约，都必须视为
实验方法变更：升级对应 policy version、使用新 experiment ID，并重新做代表性校准。

1. **顺序固定**：先为任务生成 Rubric，再按同一 Rubric 逐步评价轨迹，最后过滤；拓扑选择和
   成本最小化发生在质量评分之后，不能混入 Rubric 或让 Judge 因成本给质量加减分。
2. **同题同尺**：同一道题所有 T0-T4、所有复测必须复用完全相同的 Rubric。不得为某个拓扑、
   某次轨迹或高低成本结果重新生成更有利的 Rubric。
3. **Rubric 约束**：维度必须来自任务、彼此尽量正交、具有完整且具体的 1–5 级标准，并且能从
   Thought→Action→Observation 轨迹中观察。维度权重是评价方法的一部分，不能随意调整。
4. **轨迹不能失真**：`report_to_trajectory` 必须保留真实角色步骤、工具调用和 observation 的顺序；
   不能先用 finalizer 压缩过程再冒充原始轨迹进行评分。
5. **逐步、逐维评价**：原实现对每个轨迹 step 的每个 Rubric dimension 给出 score 与 confidence，
   再由 aggregator 汇总。当前分块 Judge 是为上下文长度做的工程扩展，必须让每块使用同一 Rubric
   和最终答案，并保持 step ID/维度集合完整。
6. **聚合器和过滤器是实验定义**：weighted mean、geometric mean、min score，以及 absolute、
   percentile、dimension-aware、composite 并不等价。平均分可能掩盖单维灾难；若正式改用
   DimensionAwareFilter，需单独校准阈值，不能在同一实验中途切换。
7. **最终答案分数是本项目明确采用的扩展**：原 AdaRubrics 的核心对象是轨迹评价；本项目因目标是
   “质量达标后选最低生成成本拓扑”，明确以 `final_answer_score` 作为达标与 DPO 排序依据。
   当前 Rubric 策略2.4继承“禁止隐藏协作/工具过程维度进入质量分、明确实际产物为硬要求”，并恢复
   AdaRubric动态生成五维、增加必答项覆盖映射校验。
   轨迹评价继续保存用于诊断，但不作为
   达标门槛。finalizer 必须保留用户明确要求的可见角色/阶段产物，但无需暴露内部拓扑或证明协作。
8. **DPO 配对边界**：chosen/rejected 必须来自同一道题，分差达到 margin，并保存评分与来源；
   不能跨题配对，也不能仅因某拓扑更便宜就把它标成 chosen。成本只用于质量达标后的拓扑选择。
9. **可靠性依赖重复评价**：上游 reliability 明确要求重复评分并检查一致性。本项目的三阶段自适应
   复测是对此的工程实现；单次 smoke 只能验证管线，不能证明拓扑稳定。
10. **可追溯性不可删**：任务、资产摘要、模型/思考模式、Rubric、Judge、聚合/过滤策略、工具策略、
    finalizer 和自适应策略都必须进入 manifest/fingerprint。任一语义变化后不能复用旧 raw/evaluation。

固定 T0-T4 和角色定义是本项目实验自变量，不是 AdaRubrics 自动生成的内容；不得根据某道题临时
增删角色或重写拓扑，否则五种拓扑不再可比较。工具轮数属于执行策略，不是 AdaRubrics 原理，但应
足够覆盖任务的自然证据链，不能依据单个联网题的成本表现全局缩短。

## B.7 为什么每次修完仍暴露很多问题（历史分析）

这不是一个单点 bug，而是生成、工具、拓扑、finalizer、Judge、筛选和成本统计组成的实验系统。
此前主要问题是按最新失败逐点修补，却缺少跨任务的端到端不变量和代表性验收矩阵：

1. Q095 的联网成本问题被泛化成全局 2 工具轮，随后伤害了 Q094/Q138 的本地多步计算。
2. 单元测试证明“Python 可以读 CSV”，但不能证明非思考模型会主动选择 Python；v6 正好暴露
   capability 与 behavior 的差异。
3. assets 最初大量为空，许多旧测试实际只测了模型语言能力，没有覆盖文件定位、执行和图表链路。
4. 固定拓扑角色与题目文字中的角色未必一一对应；finalizer 1.0 又删除角色信息，而旧动态 Rubric
   可能把协作可见性列为维度，形成生成—整理—评价之间的目标冲突。finalizer 1.1 与 Rubric
   策略 2.2 已把评价边界统一为用户可见交付，不再评价隐藏协作。
5. v5、v6、v7 可能重新生成不同动态 Rubric；不同实验 ID 的分数可用于定位趋势，但不是严格的
   同尺 A/B。正式比较必须在同一任务内固定 Rubric。
6. DeepSeek Flash 非思考模式的工具选择具有波动；一次 smoke 成功或失败都不能替代三阶段复测。
7. 过去离线测试偏向函数正确性，没有 Q078/Q094/Q138 这种行为级验收；因此代码全绿仍可能产生
   重复读取、未执行统计、未画图的有效但低质轨迹。
8. 同一个模型既生成又评价会有评分饱和和自偏好风险。固定 Judge 配置和重复测量只能降低混杂，
   不能消除它；正式阈值仍需代表性样本校准。

后续修改应先问“是否破坏上述方法契约”，再跑离线单测，最后用覆盖知识题、联网题、单文件数据题、
多文件统计/绘图题、多角色交接题的小矩阵做付费 smoke，而不是直接扩大到 140 题。

## B.8 当时的数据限制（历史说明）

`data/tasks.jsonl` 中共有 140 道题。当前已有 18 道题登记了实际存在的 assets：
原有资料题 Q047、Q074、Q078、Q094、Q134、Q135、Q137、Q138、Q140，以及按用户要求
明确模拟补充上下文的 Q006、Q048、Q049、Q050、Q054、Q076、Q093、Q133、Q139。Q006、Q093、Q133、Q139带有
`synthetic_context=true` 和 `context_provenance=synthetic_by_user_request_2026-11-22`，不得在研究报告中
误称为真实学生材料；Q048、Q049、Q050、Q054、Q076使用
`synthetic_by_user_request_2026-11-23`。其余122道为空，但它们不再引用缺失的本地上下文。

因此：

- 普通知识题可以直接回答；
- 最新状态题可使用联网工具；
- 源码、日志、表格、草案条款类问题必须读取登记的 assets；
- Q100 必须提供对应版本的草案 PDF，才能进行条款级核查；
- 资产为空不再自动阻塞全量训练；只有题目引用外部上下文却没有登记文件时才阻塞。当前140题预检均可运行。

旧的无工具140题结果只是在其原始条件下有效的历史基线。另有工具2.2但Rubric2.3的
`deepseek-full-140-policy22-v1` 部分全量结果。两者都不能与当前Rubric2.4结果合并；若正式采用2.4，
必须使用新experiment ID，并先完成0.6节的代表性smoke和搜索额度核对。

## B.9 当时的测试状态（历史说明）

当前使用 `learn_agent` Conda 环境运行：

```powershell
& "C:\Users\illumination\.conda\envs\learn_agent\python.exe" -m unittest discover -v
```

最近一次结果：**22 项测试全部通过**，并通过相关文件的 `py_compile`。测试集合已新增默认 5 轮、虚拟父目录授权边界、
Rubric 禁止隐藏协作维度、必需产物交付，以及最终答案单维门槛检查。

- 路径边界与敏感文件拦截；
- Python 沙箱；
- 原生工具调用循环；
- 工具预算耗尽强制总结；
- PDF 修复警告抑制；
- 搜索域名白名单；
- 拓扑/角色工具分配；
- T1运行器权限路由；
- 单次网络重试；
- 工具级 `attempt_count/retry_count/cache_hit` 审计；
- 全部联网临时失败识别；
- 拓扑级自动重跑和废弃成本统计。
- 动态Rubric必答项覆盖映射的完整、唯一、无虚构校验；
- 任务集只接受`rubric_dimension_mode=dynamic`并拒绝残留固定维度。

## B.10 当时的下一步建议（已过时）

### 10.1 网络重试 smoke 已完成

`deepseek-network-retry-smoke-v4` 已在工具策略 1.5 下完成 Q095/T0 三次运行：

- 最终答案分数：5.0000、4.5833、4.5833；
- 通过率 100%，平均总 Token 39,635.3；
- 无 `failures.jsonl`，三次均未触发基础设施重跑；
- Oracle 结果为 `selected / T0`；
- 执行、finalizer、Judge 均为 `deepseek-flash / disabled`。

该实验验证了网络正常时的稳定性，但没有真实触发重试。策略 1.6 已补充工具级
`attempt_count/retry_count/cache_hit`，下一次付费实验必须使用新的 experiment ID。

### 10.2 历史定向复测命令（已完成/已过时，不要照抄）

下面内容记录当时用于验证Q138实际图表交付与单维门槛的旧计划；当前已升级到工具2.2、Rubric2.4、
评价3.2，因此该命令只作历史参考，不能作为下一次2.4 smoke命令：

- Q138 必须完成全量统计并在最终答案中提供实际可见图表；
- 缺少图表时，即使最终答案总分达到 4.0，也必须因图表维度低于 4.0 而失败；
- DPO chosen 必须是通过总分和每维门槛的答案；
- raw 中 Python 非零退出必须显示 `ok=false / failure_kind=execution_error`。

准确命令（会产生付费模型调用，必须由用户执行或明确授权后再启动）：

```powershell
& "C:\Users\illumination\.conda\envs\learn_agent\python.exe" run_experiment.py `
  --experiment-id deepseek-artifact-gate-smoke-v9 `
  --task-id Q138 `
  --topologies T0 T1 --repeats 1 --rounds 2 --max-concurrency 1 `
  --model deepseek-flash --thinking-mode disabled `
  --judge-reuse-executor-config --judge-thinking-mode disabled `
  --enable-tools --tool-python `
  --tool-max-rounds 5 --tool-max-output-chars 6000 `
  --quality-threshold 4.0 --qualification-score-source final_answer `
  --final-answer-dimension-min-score 4.0 --dpo-score-source final_answer `
  --min-pass-rate 1.0
```

统一使用 `--tool-max-rounds 5 --tool-max-output-chars 6000`。先不要运行全部 T0-T4 或
三次自适应；该 smoke 通过后，再运行 Q008、Q047、Q078、Q094、Q095、Q138、Q140 的
T0-T4 三阶段自适应代表性训练。Q100 暂缓，直到提供对应版本草案 PDF。

v9 通过后，再单独对 Q094 做启用受限联网的 T0/T1 smoke，核实 Omarchy/NVMe 机制，而不是只依赖
模型知识。两项都通过后，下一步才是“7 道代表题、T0-T4、三阶段自适应、最多 3 次”的拓扑选择
训练，而不是 140 题全量训练。

### 10.3 当前下一步以0.6节为准

只有在Rubric2.4代表性问题通过、搜索额度与成本可接受，并得到用户明确授权后，才能创建新的全量实验，例如：

```text
deepseek-role-tools-full-v1
```

不要覆盖旧实验目录。

## B.11 当时给下一次 GPT/Codex 的工作要求（已过时）

1. 从本文件和当前代码继续，不要重新设计一套无关方案；
2. 使用 `learn_agent` Conda Python，不要使用系统 Python 3.13；
3. 不要泄露或打印 `.env` 中的 API Key；
4. 生成与 Judge 都必须保持 DeepSeek 非思考模式；
5. 保留旧实验作为基线，新的策略必须使用新 experiment ID；
6. 修改工具、角色权限、评价或自适应策略后必须更新 fingerprint/policy version；
7. 先运行离线测试，再进行付费模型调用；
8. 关注真实总成本，包括工具重试产生但被废弃的模型调用；
9. 不要把联网基础设施失败当成答案质量失败；
10. 未完成新策略代表性smoke、搜索额度核对和用户明确授权时，不要启动新的140题正式全量训练。

## B.12 当时的聊天提示词（已过时，不要复制）

```text
请继续处理 E:\pytest\lightAI\ai_for_dian 项目。先完整阅读
E:\pytest\lightAI\ai_for_dian\GPT_HANDOFF.md，并检查其中描述与当前代码、最新 results
目录是否一致，不要从头重新设计。

项目目标是用 DeepSeek Flash 非思考模式生成与评价 140 道问题在 T0-T4 多 Agent
拓扑下的轨迹，通过三阶段自适应复测选择质量达标且成本最低的稳定拓扑，并生成 DPO 数据。

当前工具策略版本应为 2.2，Rubric 策略为 2.4，评价策略为 3.2，题目要求策略为1.2，默认工具执行批次为 5，
已经实现角色级工具权限、工具预算耗尽强制总结、联网调用重试、
工具级重试/缓存审计、Python 资产临时副本、Python 失败审计、全部联网临时失败时整条拓扑自动重跑，
以及废弃尝试成本审计。执行与 Judge 都必须是
deepseek-flash / thinking disabled。Python 必须使用：
C:\Users\illumination\.conda\envs\learn_agent\python.exe

请先运行离线测试并检查最新实验状态。`deepseek-full-140-policy22-v1` 是不能与新策略混合的旧2.3
实验；请以工具策略2.2、Rubric2.4、评价3.2、题目要求1.2、动态五维、必答项覆盖映射、
最终答案总分＋每维门槛和已登记assets为基础，先用新ID运行代表题smoke，再决定是否运行
T0-T4 三阶段自适应代表性训练。未经我明确要求，不要直接启动 140 题全量付费训练，
也不要读取或输出 .env 中的密钥。
```

## B.13 2026-11-22至2026-11-23题目审核与硬约束（历史来源，以第0节重述为准）

本节记录用户最新明确决定，后续不能因为某次 smoke 的成本或结果而轻易撤销：

1. `data/tasks.jsonl` 的140题均保留非空 `required_answer_elements`，但不再保存固定
   `answer_dimensions`。从 Rubric 2.4 / 题目要求1.1开始，AdaRubric 必须按每题原文动态生成恰好
   五个任务特定、尽量正交的维度，并输出 `requirement_coverage`。每个必答项必须逐字且恰好映射
   到一个现有维度；遗漏、虚构、重复映射或未知维度都会触发最多3次 Rubric 重新生成。题目要求1.3
   已将 `task_required_elements_review.json` 中逐题语义整理的573个必答项写入主数据，并保留Rubric映射人工预审和批准门槛。
2. Q071–Q074、Q077–Q079、Q136–Q138 明确要求不同 Agent 分工，已标记
   `requires_multi_agent=true`。这是独立于最终答案质量分的拓扑硬门槛：T0 保留用于负样本和成本
   对照，但资格分必须降为0且不能成为 Oracle/DPO chosen；T1–T4 仍按最终答案评分。
3. 仍然坚持“答案质量由最终答案评分”，不把隐藏协作质量混入 Rubric。多 Agent 标签是用户要求的
   实验约束，不是让 Judge 猜测内部协作；因此拓扑门槛和答案 Rubric 必须分层保存。
4. 18道已提供资产的题包括原有9题 Q047、Q074、Q078、Q094、Q134、Q135、Q137、Q138、Q140，
   以及模拟上下文9题 Q006、Q048、Q049、Q050、Q054、Q076、Q093、Q133、Q139。
   回答前必须成功读取 `required_context_files` 的全部文件；`list_task_assets` 或只列目录不算读取。
   未满足时资格分降为0，不能进入 Oracle/DPO chosen。
5. Q006、Q093、Q133、Q139 的缺失材料已按用户明确要求模拟补充并登记，当前均为
   `context_status=provided`。运行时仍必须实际读取全部文件；研究分析必须保留其模拟来源标记。
6. 用户取消逐题工具配置。不要添加 `tool_config`/`tool_profile`；所有题使用统一工具策略，再由现有
   拓扑角色权限收窄。工具总开关、Python、网页抓取、网页搜索默认开启，后三项仍可分别用
   `--no-tool-python`、`--no-tool-web-fetch`、`--no-tool-web-search` 关闭；全部工具可用
   `--no-enable-tools` 关闭。
7. 工具轮数继续固定默认5。工具策略2.0的变化是“统一默认开启＋资产必须实际读取”，不是降低轮数，
   也不是按题限制能力。
8. 任何题目字段、Rubric策略、拓扑资格或上下文读取规则变化都会使旧缓存语义失效；必须升级策略
   版本并使用新 experiment ID。当前代码版本：工具2.2、finalizer 1.3、Rubric 2.4、评价3.2、
   题目要求1.2。`deepseek-full-140-policy22-v1` 是旧进程加载的 Rubric 2.3 / 题目要求1.0实验，
   不得把它的中间结果与2.4实验合并。
9. v10 smoke 证明“工具默认开启”不等于模型会正确选择工具：Q071/T1 没有调用 web_search，资源维度
   只有3分；Q138/T1 的 developer/tester 已生成 Mermaid 图，但 integrator 删除图表后只声称已经
   交付，图表维度只有2分。工具2.2因此增加全局联网触发规则，Integrator必须原样保留所需实际
   交付物，并修复隔离 Python 在 Windows 下输出块字符时的 GBK 编码失败。这是统一行为规则，
   不是逐题工具配置；绝对路径和子进程仍继续由沙箱拦截。
10. v11 中 Q071/T1 已以4.7692达标，证明全局联网触发规则生效。Q138/T1 已保留2个 Mermaid
    图和ASCII图，但finalizer又写“正式PNG/SVG尚未生成、需后续补制”，Judge因此把图表维度评为2。
    finalizer 1.2 必须把已有Markdown/Mermaid/ASCII视为实际交付，并删除这种自相矛盾的未来承诺；
    对v11应优先使用 `--refinalize --rescore`，不能为此重跑已耗费232178 Token的T1拓扑。
11. v11首次refinalize后，Q138图表维度从2升到3：矛盾的未来承诺已删除，但图只覆盖吞吐和平均
    RTT，未覆盖支撑结论的p95、丢包、抖动、CPU等关键指标。finalizer 1.3增加通用完整性规则：
    当候选已经含完整数值时，用这些既有数值补齐关键指标的Mermaid/ASCII图，不得新增事实；仍应
    继续使用 `--refinalize --rescore`，不能重新运行拓扑。
12. 140题长任务必须采用默认的“记录失败并继续”行为，不要传 `--fail-fast`。2026-11-22 的
    `deepseek-full-140-policy22-v1` 在 Q013 阶段二评分时遇到 DeepSeek 连续输出损坏 JSON；已生成的
    T0–T4/r0 和 T0/T2/r1 raw、固定 Rubric、阶段一 evaluation 均已保存。该实验后来继续到75个
    evaluation/666个raw，但它仍属于Rubric2.3。当前2.4代码不得用同一ID续跑并混合结果；只有在
    明确恢复旧代码环境分析旧策略时才能续接旧ID。新2.4长任务必须使用新ID并省略`--fail-fast`。

当前离线测试命令仍必须使用指定 Conda Python；2026-11-23 最近结果为22项全部通过。尚未运行
Rubric 2.4 的新付费实验。旧的10.2节 v9 命令已经过时。四道缺失上下文已经以明确标注的模拟资料补齐；v10/v11
已经确认T0惩罚、文件读取证据和统一默认工具均落盘。现有答案不要求每题一定达标，
`no_qualified_topology` 是允许的正式结果；但Rubric2.4尚未付费验证，且真实成本尚未纳入
`discarded_attempt_tokens`，因此不能只确认预算就直接启动新的140题全量。必须先完成0.6节的
代表性smoke、真实成本修复/验证和搜索额度核对，再由用户明确授权。

`deepseek-full-140-policy22-v1` 已在旧 Rubric 2.3 规则下留下75个 evaluation、666个 raw；
2026-11-23检查时没有活动 Python 进程，最后文件停在 Q078/T1-r0。该目录只能作为旧策略实验继续或
分析，不能用当前2.4代码直接续跑并把新旧评价合并。若要验证2.4，先用新 experiment ID 做少量代表题
smoke，确认 DeepSeek 能稳定返回 `requirement_coverage` 后再决定是否启动新全量。

