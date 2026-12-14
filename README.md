# ai_for_dian：使用 DeepSeek + AdaRubric 评价多 Agent 拓扑

本项目的正式评价入口是 `run_experiment.py`。它运行 T0–T4 拓扑，把执行记录转换为
AdaRubric `Trajectory`，为每道任务生成一份自适应 Rubric，并使用同一份 Rubric 比较
该任务的所有候选轨迹。

## 1. 环境配置

```powershell
cd E:\pytest\lightAI\ai_for_dian
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

在 `.env` 中至少配置：

```dotenv
AI_API_KEY=你的密钥
AI_BASE_URL=你的 DeepSeek OpenAI 兼容地址
AI_MODEL=你的 DeepSeek 模型名
AI_THINKING_MODE=disabled
```

`AI_THINKING_MODE=disabled` 会关闭拓扑 Agent 和统一 finalizer 的 DeepSeek 思考模式。
思考模式是轨迹生成条件的一部分；修改它后，旧轨迹缓存会自动判定为不兼容并重新运行，
不能把思考与非思考模式的 Token 结果混在同一实验中。

若执行与 Judge 都使用同一个 DeepSeek，可在 `.env` 中设置：

```dotenv
JUDGE_REUSE_EXECUTOR_CONFIG=true
```

此时 Judge 自动复用 `AI_MODEL`、`AI_BASE_URL`、`AI_API_KEY` 和
`AI_THINKING_MODE`，独立的 `JUDGE_*` 值会被忽略，也不需要复制密钥。更换 Judge 模型
或思考模式后，旧 Rubric 和评分会自动归档，原始轨迹在执行配置未变化时仍会复用。

默认使用同一个模型生成回答和评分。如需单独配置 Judge，再填写 `JUDGE_API_KEY`、
`JUDGE_BASE_URL`、`JUDGE_MODEL`。若兼容网关会把输出放入 `reasoning_content` 而使
结构化 JSON 的 `content` 为空，可尝试 `JUDGE_THINKING_MODE=disabled`；网关不支持
该参数时留空。

### 使用千问作为 Judge

执行模型仍使用 `AI_*` 中的 DeepSeek，只需在项目根目录的 `.env` 中另外填写：

```dotenv
JUDGE_API_KEY=你的阿里云百炼APIKey
JUDGE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
JUDGE_MODEL=qwen3.7-plus
JUDGE_THINKING_MODE=
```

`qwen3.7-plus` 适合全量实验，兼顾评价能力和成本；少量高质量复核可改为
`qwen4-max`，成本优先可改为 `qwen3.8-flash`。API Key 与 Base URL 必须属于同一地域。
北京公共端点如上；使用工作空间专属端点时，以百炼控制台显示的 API Host 为准。
千问通过 OpenAI-compatible 接口使用 `enable_thinking`，代码会自动转换；建议先让
`JUDGE_THINKING_MODE` 留空，采用模型默认值。

若要用千问重评已有轨迹而不重新执行 Agent，可运行：

```powershell
python run_experiment.py `
  --experiment-id deepseek-formal-v1 `
  --task-id Q001 `
  --rescore `
  --judge-max-retries 5 `
  --eval-concurrency 2 `
  --eval-steps-per-request 2
```

这会复用 Q001 的原始轨迹和既有 Rubric。若要让千问同时重新生成 Rubric，再增加
`--regenerate-rubric`。正式切换 Judge 前建议先用一题验证结构化输出。

## 2. 先做最小验证

```powershell
.\.venv\Scripts\python.exe run_experiment.py `
  --experiment-id deepseek-smoke `
  --task-id Q001 `
  --topologies T0 T1 `
  --repeats 1 `
  --rounds 2 `
  --fail-fast
```

成功后会生成：

- `results/deepseek-smoke/raw/`：原始 Agent 轨迹；
- `results/deepseek-smoke/rubrics/Q001.json`：任务级固定 Rubric；
- `results/deepseek-smoke/evaluations/Q001.json`：逐步、逐维度评分；
- `results/deepseek-smoke/summary.csv`：同时包含轨迹分数和独立最终答案分数；
- `results/deepseek-smoke/topology_summary.csv`：按任务和拓扑汇总重复实验；
- `results/deepseek-smoke/selected_topologies.csv`：每道任务最省 Token 的达标拓扑；
- `results/deepseek-smoke/dpo_pairs.jsonl`：默认按最终答案分数生成的偏好对。

## 3. 正式实验

```powershell
.\.venv\Scripts\python.exe run_experiment.py `
  --experiment-id deepseek-formal-v1 `
  --repeats 3 `
  --rounds 2 `
  --quality-threshold 4.0 `
  --qualification-score-source final_answer `
  --min-pass-rate 1.0 `
  --eval-concurrency 3
```

分数范围为 0–5。上述参数表示：每次重复的最终答案分数至少达到 4.0 才算通过，某个
拓扑的 3 次重复必须全部通过才算该题的合格拓扑，再从合格拓扑中选择平均
`total_tokens` 最小者。若希望轨迹分和最终答案分都达标，使用
`--qualification-score-source both`；若允许 3 次中 2 次通过，可设置
`--min-pass-rate 0.66`。

### 三阶段自适应复测

若希望先让每个拓扑各运行一次，再只复测有竞争力或不确定的拓扑，可增加：

```powershell
python run_experiment.py `
  --experiment-id deepseek-nonthinking-qwen-judge-v1 `
  --repeats 3 `
  --adaptive-repeats `
  --adaptive-cost-tolerance 0.10 `
  --adaptive-score-band 0.25 `
  --adaptive-score-gap 0.15 `
  --adaptive-failure-margin 0.50 `
  --rounds 2 `
  --quality-threshold 4.0 `
  --qualification-score-source final_answer `
  --min-pass-rate 1.0 `
  --eval-steps-per-request 2
```

阶段一对 T0–T4 各运行一次；阶段二保留首次达标且成本最低、成本接近、
分数接近阈值以及距阈值不超过失败容差的拓扑；阶段三复测前两轮通过情况不一致、
成本接近或尚无明确最优者。只有完成三次且三次全部达标的拓扑才能成为正式最优拓扑。
多个合格拓扑成本仍处于容差范围内，或三次后仍没有稳定合格但存在临界候选时，
`selected_topologies.csv` 会写入 `oracle_uncertain`，不会强行选出唯一拓扑。

已有完整 evaluation 的任务会直接复用，因此可以在同一个实验目录中让尚未运行的题目
改用自适应模式。运行中的 Python 进程不会热加载代码；应先停止旧进程，再用上述命令续跑。

### 多 Agent 功能别名与资格门

对 `requires_multi_agent=true` 的题目，`functional_aliases.py` 使用全局规则从题干识别功能，
再把每个功能一对一映射到当前拓扑中的不同 Agent。功能别名不改变固定角色、连边、
Integrator 或 Manager 的调度行为，也不注入独立子任务；Agent 仍接收完整原题。

若当前拓扑没有足够的相容角色，该拓扑仍正常执行和评分答案质量，但独立协作资格门失败，
`qualification_score` 调整为 0，原因记为 `functional_alias_incompatible_topology`。轨迹还会记录
映射和每个别名对应的真实 Agent 输出；缺少证据时使用 `functional_alias_evidence_missing`。

### 受控 Agent 工具

角色名称本身不会赋予联网、读文件或执行代码的能力。工具总开关、Python、网页抓取和网页搜索
现在默认开启；三个能力开关仍可分别用 `--no-tool-python`、`--no-tool-web-fetch`、
`--no-tool-web-search` 关闭，全部工具可用 `--no-enable-tools` 关闭。新策略应使用新的实验 ID：

```powershell
python run_experiment.py `
  --experiment-id deepseek-tools-v1 `
  --repeats 3 `
  --adaptive-repeats `
  --tool-allowed-domain nsnam.org `
  --tool-allowed-domain github.com `
  --quality-threshold 4.0 `
  --qualification-score-source final_answer
```

默认情况下，所有任务和拓扑使用同一基础工具策略，再按拓扑和角色收窄权限；不存在逐题工具配置。
`read_file` 支持常见文本、PDF、DOCX 和 PPTX（PDF 依赖 `pypdf`）。其他开关包括：

- `--tool-workspace-read`：允许只读项目工作区；默认只能读取任务 `assets`；
- `--tool-python/--no-tool-python`：在临时目录执行 Python，限制超时、网络、子进程和工作区文件访问；
- `--tool-web-fetch/--no-tool-web-fetch`：抓取任务中明确出现或白名单授权的公网域名；
- `--tool-web-search/--no-tool-web-search`：使用 Tavily 搜索，需要配置 `TAVILY_API_KEY`；可另行配置 `TAVILY_API_KEY_BACKUP` 作为备用 Key；
- `--tool-allowed-domain`：补充网络域名白名单，可重复传入。

每个拓扑只有一个联网取证角色：T0 的 `generalist`、T1 的 `planner`、T2/T4
的 `researcher`、T3 的 `reviewer`。`developer` 和 `tester` 只使用任务文件与
Python 验证；`manager`、`integrator` 不直接调用工具，而是整合上游证据。
所有角色视图共享同一工具缓存，角色分配策略及版本会写入 manifest 和缓存指纹。

联网工具默认对超时、TLS/连接错误及可重试 HTTP 状态执行 3 次指数退避尝试。
Tavily 主 Key 返回 HTTP 401、432 或 433 时，会在同一次搜索中切换到备用 Key，
此后本进程跳过已失效的 Key；HTTP 429 仅按限流重试，不触发 Key 切换。
`.env` 只在进程启动时加载，新增或修改备用 Key 后需要重启实验进程。
如果一次拓扑运行中所有联网取证最终仍因临时网络故障失败，该轨迹不会进入质量评分，
而会自动重跑整个拓扑（默认额外重跑 2 次）。废弃尝试消耗的 Token、模型请求和工具
调用仍计入审计字段。可通过 `--tool-web-max-retries`、
`--tool-web-retry-base-delay` 和 `--tool-infrastructure-run-retries` 调整。

`data/tasks.jsonl` 的 `assets` 路径相对项目根目录，例如：

```json
"assets": ["assets/Q047/program.py", "assets/Q047/sample.csv"]
```

资产内容、工具策略或域名白名单变化都会改变工具策略指纹，使旧 raw/evaluation 缓存自动
失效。轨迹会记录每次工具调用、成功状态、输出摘要、耗时，以及 `attempt_count`、
`retry_count`、`cache_hit`；汇总文件同时记录工具调用数、底层尝试数、重试数、缓存命中数、
模型请求数及废弃尝试对应统计。网页实验应优先保存官方资料快照到 `assets`，
实时联网只作为补充，以保证不同拓扑和重复实验看到一致证据。

`run_python` 会把任务声明的 assets 复制到临时沙箱并保留相对路径，例如代码可在沙箱内
读取 `data/Q094.csv`；所有修改只影响临时副本。非零退出码会记录为
`ok=false` 和 `failure_kind=execution_error`。

任务审核字段位于 `data/tasks.jsonl`：每题都有非空 `required_answer_elements`，这些必答项来自
`data/task_required_elements_review.json` 中的140题人工整理结果，不再按标点自动拆句。当前任务要求策略版本为1.3，并使用
`rubric_dimension_mode=dynamic`。AdaRubric 根据每题原文和必答项自行生成恰好五个正交维度，
同时输出 `requirement_coverage`；程序要求每个必答项必须逐字且恰好映射到一个生成维度，
否则自动重新生成 Rubric。明确要求不同 Agent 分工的题使用 `requires_multi_agent=true`；T0 即使
最终答案语言质量较高也会被资格门槛降为 0 分。有 `assets` 的题必须在回答前实际读取
`required_context_files` 中的全部文件，只有列出文件名不算读取；缺少引用上下文的题在付费调用前跳过。

同一个 `experiment-id` 可断点续跑。`--rescore` 会复用 `rubrics/` 中的固定 Rubric，
只重新评价轨迹；只有明确需要研究 Rubric 生成波动时才使用
`--regenerate-rubric`。任务文本或 `--num-dimensions` 变化时，旧 Rubric 会自动归档，
不会静默复用。

若要在评分前人工审核必答项映射，先使用同一个新实验 ID 运行 `--rubric-only`。该模式只调用
Rubric 生成模型并写出 `rubric_reviews/Qxxx.json`，不会运行 T0–T4，也不会生成或评分答案。
审核者只修改 `reviewed_requirement_coverage`，确认每个必答项逐字出现一次且维度名来自
`generated_rubric.dimensions`，再把 `review_status` 改为 `approved`。正式运行时增加
`--require-approved-rubrics`；程序会在任何 Agent API 调用前校验任务、模型、工具、策略、生成
Rubric 哈希和映射结构，拒绝陈旧或越界修改。

```powershell
python run_experiment.py --experiment-id rubric-review-v1 --rubric-only `
  --model deepseek-flash --thinking-mode disabled `
  --judge-reuse-executor-config --judge-thinking-mode disabled

# 人工审核并批准 rubric_reviews/Qxxx.json 后，使用同一个实验 ID：
python run_experiment.py --experiment-id rubric-review-v1 `
  --require-approved-rubrics --model deepseek-flash --thinking-mode disabled `
  --judge-reuse-executor-config --judge-thinking-mode disabled
```

长轨迹会按 `--eval-steps-per-request` 分块，但每个分块都会看到相同的最终答案，
避免步骤较多的拓扑因缺少答案上下文而受到额外惩罚。评分结果同时保存：

- `trajectory_score`：过程轨迹的 AdaRubric 聚合分；
- `final_answer_score`：仅评价最终交付文本的独立分数。

`--num-dimensions 5` 表示必须动态生成恰好 5 个互不重复的维度，而不是上限；数据集不再
预设固定维度名称。若模型返回其他数量、覆盖映射遗漏/虚构/重复必答项，Rubric 生成器会自动
纠正并重试，连续 3 次不合格才终止该题评分。评分器采用
严格满分规则：存在任何实质遗漏、不精确、弱支撑或重要无依据陈述时不得给 5 分；流畅、
篇幅长或结构清晰本身不能获得满分。Rubric 与评分提示都有策略版本，规则升级后旧缓存会
自动归档，原始 Agent 轨迹仍可复用。

Judge 输出还会执行严格语义校验：每个 step 必须出现一次且仅一次，每个 step 必须恰好
包含 Rubric 的全部维度，`dimension_name` 必须逐字一致。近义改写、缺失、额外或重复维度
都会触发最多 3 次纠错重试；不会再把未知维度静默丢弃并按 0 分聚合。

DPO 文件保存的是最终答案文本，因此默认使用 `final_answer_score` 排序。只有为复现旧实验
时才使用 `--dpo-score-source trajectory`。

为保证不同拓扑的出口可比，T0–T4 的候选输出都会经过同一版本的 finalizer。它只允许
合并、删减已有内容，不得新增事实。raw 结果分别记录 `topology_tokens`、
`finalizer_tokens` 和二者之和 `total_tokens`。更新 finalizer 后可使用 `--refinalize`
复用已有昂贵轨迹，只重新整理最终答案；相关旧评分会自动归档并重建。

## 4. 结果能够与不能够说明什么

当前流程可以比较同一道任务下不同拓扑的 AdaRubric 分数、通过率、Token 成本，并自动
选出每题最省 Token 的达标拓扑。正式结论至少应报告多次重复的均值/方差，并人工抽查
Rubric 和高低分样本。

仅凭模型自评不能证明 DeepSeek 与人工专家评分等价。若要把结果写入论文，还需要对一小批
样本做盲法人工评分，报告与人工分数的相关性或排序一致率；同时冻结任务集、模型名、
提示词代码版本、Rubric 缓存和实验参数。`data/tasks.jsonl` 中目前仍是 `pending` 的任务，
也应先完成人工审核，特别是团队资料依赖、任务边界和期望答案是否明确。

## 5. 未决题五次复测

`run_rescue_experiment.py` 从已完成的基线中只读取未选出拓扑的题目，并在独立目录中生成复测计划。默认排除 Q100；原先 3 次中通过 2 次的拓扑重新独立运行 5 次，其余质量不稳定题按基线候选和曾通过的拓扑追加复测。合格门槛统一为至少 4/5。显式要求“测试或评审反馈后修改并复测”的任务（当前为 Q073）使用 3 轮协作，并优先复测 T3、T4。

先生成并审核计划，不调用模型 API：

```powershell
python run_rescue_experiment.py `
  --baseline-experiment rubric-review-v1 `
  --rescue-id rubric-rescue-v2
```

计划位于 `results/rubric-rescue-v2/plan.json`，状态位于 `status.json`，可执行命令备份位于 `run.ps1`。确认计划后增加 `--execute` 才会实际调用 DeepSeek 和可能使用的 Tavily API：

```powershell
python run_rescue_experiment.py `
  --baseline-experiment rubric-review-v1 `
  --rescue-id rubric-rescue-v2 `
  --execute
```

每题使用独立实验子目录，保留已经批准的 Rubric，且不会覆盖 `rubric-review-v1`。脚本逐题更新状态；中断后用相同命令继续即可复用已完成结果。由于 finalizer 策略已升级，本轮使用全新的 5 次结果，不把旧版 3 次结果与新版结果混合计算 4/5。

### 交付契约救援实验

`delivery_profiles.py` 根据题干和人工审核必答项解析通用题型，不使用题号分支。当前支持精简改写、最小实现、可执行代码、测试反馈闭环、图示讲解、实际绘图、多 Agent 交付、JSON、数据比较、初学者说明和避免图表等类型。解析结果会写入轨迹与 manifest。

同一轨迹中的 `run_python` 使用共享隔离目录，developer、tester 和绘图角色可以读取同一份代码、测试结果和图片；不同题目、拓扑和重复轮次互不共享。功能别名只有在对应 Agent 实际交付足够完整的正文时才通过证据门。Finalizer 之后执行确定性检查；若发现缺代码块、缺反馈阶段、缺图示标签、缺实际图片或精简答案过长，会按具体缺项修正一次。这不是额外的 Rubric Critic，也不会改变人工批准的 Rubric。

针对 `rubric-rescue-v2` 仍未选出拓扑的题，先免费生成新计划：

```powershell
python run_delivery_rescue.py `
  --baseline-experiment rubric-review-v1 `
  --source-rescue-id rubric-rescue-v2 `
  --rescue-id rubric-rescue-v3
```

审核 `results/rubric-rescue-v3/plan.json` 后，增加 `--execute` 才会实际调用模型：

```powershell
python run_delivery_rescue.py `
  --baseline-experiment rubric-review-v1 `
  --source-rescue-id rubric-rescue-v2 `
  --rescue-id rubric-rescue-v3 `
  --execute
```

本轮仍使用独立的 5 次运行和 4/5 门槛，不与 v2 结果混合。确定性检查本身不消耗 API；只有首次 Finalizer 未满足交付契约、需要修正时才额外产生一次模型调用。

