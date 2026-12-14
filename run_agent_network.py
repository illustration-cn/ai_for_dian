
"""实际调用大模型并运行 ``agent_system`` 中定义的 Agent 拓扑。

本文件使用官方 ``openai`` Python SDK，通过 OpenAI 兼容的
``/chat/completions`` 接口调用模型。它支持：

* T0：单 Agent；
* T1/T2：按照依赖关系运行 DAG，同层节点并发；
* T3：按照实例级边进行多轮双向协作；
* T4：Manager 派发任务、工作节点并发执行、Manager 汇总；
* 使用 ``--role-count role=count`` 创建同一角色的多个实例。

示例：

    python run_agent_network.py --topology T2 --task "实现一个 LRU 缓存" \
        --model your-model --role-count developer=2
"""

from __future__ import annotations

import argparse
import asyncio
import ast
import hashlib
import json
import os
import re
import unicodedata
import urllib.parse
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from delivery_profiles import alias_delivery_contract, alias_output_sufficient
from implementation_contract import (
    IMPLEMENTATION_CONTRACT_LOGICAL_ID,
    ImplementationContractError,
    canonical_contract_json,
    contract_prompt,
    extract_contract,
)
from handoff_policy import (
    HANDOFF_POLICY_VERSION,
    render_handoff_contract,
    render_manager_alias_bindings,
    render_shared_software_contract,
)

# load_dotenv 将 .env 文件中的配置加载到当前 Python 进程环境。
from dotenv import load_dotenv
# 导入 SDK 的异步客户端以及可区分的异常类型。
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAIError,
)

# 从配置模块导入网络结构、角色枚举和网络创建函数。
from agent_system import AgentNetwork, Role, create_agent_network
from agent_tools import (
    ToolConfig,
    ToolRegistry,
    ToolRegistryView,
    build_tool_registry,
    record_to_dict,
)

ToolRegistryLike = ToolRegistry | ToolRegistryView


# 520-524 are Cloudflare origin/gateway failures.  Like the standard 5xx
# statuses below, they are transient for an otherwise valid read-only model
# request and should be retried in-place instead of discarding the trajectory.
RETRYABLE_MODEL_HTTP_STATUSES = frozenset(
    {408, 409, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}
)


# 始终读取脚本所在目录的 .env，不受启动命令当前目录影响。
ENV_FILE = Path(__file__).resolve().with_name(".env")
TEAM_INFO_FILE = Path(__file__).resolve().with_name("teaminfo.txt")


@dataclass(frozen=True)
class TeamInfoDocument:
    """团队资料及用于复现实验的内容指纹。"""

    path: Path
    content: str
    sha256: str
    group_names: tuple[str, ...]


def _normalize_match_text(value: str) -> str:
    """统一大小写、全半角和空白，供组名匹配使用。"""

    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[\s_\-—–·（）()]+", "", normalized)


@lru_cache(maxsize=4)
def load_team_info(path: str | Path = TEAM_INFO_FILE) -> TeamInfoDocument:
    """读取 teaminfo 文档，并从编号标题中提取正式组名。"""

    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"团队资料不存在：{source}")
    content = source.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"团队资料为空：{source}")
    group_names = tuple(
        match.group("name").strip()
        for match in re.finditer(
            r"^\s*\d+[.、]\s*(?P<name>[^\r\n]+?组)\s*$",
            content,
            flags=re.MULTILINE,
        )
    )
    if not group_names:
        raise ValueError(f"团队资料中没有识别到编号组名：{source}")
    return TeamInfoDocument(
        path=source,
        content=content,
        sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        group_names=group_names,
    )


def match_team_info(
    task: str,
    document: TeamInfoDocument | None = None,
    *,
    task_title: str = "",
) -> tuple[str, ...]:
    """返回使任务需要团队资料的通用词或正式组名。"""

    document = document or load_team_info()
    matches: list[str] = []
    generic_patterns = {
        "团队": r"团队|\bDian\b|项目组|小组|研究组|组名|各个组|各组|哪个组|哪些组",
        "加入组": r"(?:加入|参加|参与|选择|了解).{0,10}组",
    }
    for label, pattern in generic_patterns.items():
        if re.search(pattern, task, flags=re.IGNORECASE):
            matches.append(label)

    normalized_task = _normalize_match_text(task)
    normalized_title = _normalize_match_text(task_title)
    for group_name in document.group_names:
        variants = {_normalize_match_text(group_name)}
        short_name = group_name.removesuffix("组").strip()
        normalized_short_name = _normalize_match_text(short_name)
        # 拉丁字母组名和较长中文专名即使省略“组”也仍有较强辨识度。
        if re.search(r"[A-Za-z0-9]", short_name) or len(short_name) >= 4:
            variants.add(normalized_short_name)
        title_matches = bool(
            normalized_title
            and normalized_short_name
            and (
                normalized_title in normalized_short_name
                or normalized_short_name in normalized_title
            )
        )
        if title_matches or any(variant and variant in normalized_task for variant in variants):
            matches.append(group_name)

    return tuple(dict.fromkeys(matches))


def task_requires_team_info(
    task: str,
    document: TeamInfoDocument | None = None,
    *,
    task_title: str = "",
) -> bool:
    """判断一个任务是否必须优先读取团队资料。"""

    return bool(match_team_info(task, document, task_title=task_title))


def build_team_info_system_context(document: TeamInfoDocument) -> str:
    """构造注入给相关任务所有 Agent 的高优先级资料块。"""

    return (
        "【高优先级团队事实资料：teaminfo.txt】\n"
        "回答涉及 Dian 团队、项目组或具体组名的问题前，必须先阅读并优先依据"
        "以下资料。资料与模型既有知识冲突时以本资料为准；资料未说明的事实不得"
        "猜测，应明确说明资料中未提供。可以补充通用技术解释，但要与资料事实"
        "明确区分。\n\n"
        + document.content
    )


def load_environment() -> None:
    """读取项目 .env，同时保留终端中已经设置的同名环境变量。"""

    # override=False 表示系统、Conda 或终端变量优先于 .env 中的值。
    load_dotenv(dotenv_path=ENV_FILE, override=False)


@dataclass(frozen=True)
class ModelReply:
    """一次模型请求返回的文本与 Token 用量。"""

    content: str        #保存模型生成的纯文本回答。
    prompt_tokens: int = 0      #本次请求输入部分消耗的 Token 数。
    completion_tokens: int = 0      #本次请求输出部分消耗的 Token 数。
    model_requests: int = 1
    tool_calls: tuple[dict[str, Any], ...] = ()
    finish_reason: str | None = None


class ModelClient(Protocol):
    """运行器依赖的最小异步模型接口。"""

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tool_registry: ToolRegistryLike | None = None,
    ) -> ModelReply:
        """根据消息列表生成一次回复。"""


class OpenAICompatibleClient:
    """使用官方异步 SDK 调用 OpenAI 兼容的 Chat Completions 接口。"""

    def __init__(
        self,                                           #表示当前客户端实例。
        *,                                              #*指其之后的参数仅限关键字参数
        model: str,                                     #是每个 Agent 实际调用的模型标识。
        api_key: str = "",                              #默认空字符串，便于连接不验证密钥的本地兼容服务。
        base_url: str = "https://api.openai.com/v1",    #默认指向 OpenAI 官方 v1 API，也可以替换为兼容网关。
        timeout: float = 120.0,                         #控制单次模型请求允许等待的最长秒数。
        max_retries: int = 3,                           #网络错误、限流和服务端错误的最大尝试次数。
        retry_base_delay: float = 2.0,                  #指数退避的初始等待秒数。
        thinking_mode: str | None = None,               #DeepSeek 思考模式：enabled / disabled / None。
    ) -> None:
        # 模型名为空时无法生成有效请求，因此提前报错。
        if not model.strip():
            raise ValueError("模型名称不能为空")
        if timeout <= 0:
            raise ValueError("timeout 必须大于 0")
        if max_retries < 1:
            raise ValueError("max_retries 必须大于 0")
        if retry_base_delay < 0:
            raise ValueError("retry_base_delay 不能小于 0")
        if thinking_mode not in {None, "enabled", "disabled"}:
            raise ValueError("thinking_mode 必须是 enabled、disabled 或 None")
        self.model = model                              # 保存模型名
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.thinking_mode = thinking_mode
        # 创建一个可复用连接池的异步 SDK 客户端，用于调用封装函数完成网络通信。
        self.client = AsyncOpenAI(
            api_key=api_key or "not-required",
            base_url=base_url.rstrip("/"),              # 去掉末尾斜杠，避免 SDK 拼接接口路径时出现重复斜杠。
            timeout=timeout,                            # 把命令行或调用方提供的超时传给 SDK。
            max_retries=0,                             # 由本类统一重试，避免 SDK 与外层重试次数相乘。
        )

    async def _request(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tool_schemas: Sequence[Mapping[str, Any]] = (),
    ) -> Any:
        """完成一次可重试的 Chat Completions 请求。"""

        response = None
        last_error: BaseException | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                # 调用 Chat Completions，以兼容当前基于 role/content 的消息历史。
                extra_body = (
                    {"thinking": {"type": self.thinking_mode}}
                    if self.thinking_mode is not None
                    else None
                )
                request_args: dict[str, Any] = {
                    "model": self.model,
                    "messages": list(messages),
                    "extra_body": extra_body,
                }
                if tool_schemas:
                    request_args.update(
                        {
                            "tools": list(tool_schemas),
                            "tool_choice": "auto",
                        }
                    )
                response = await self.client.chat.completions.create(
                    **request_args,
                )
                message = response.choices[0].message
                candidate = message.content
                if (candidate is not None and candidate.strip()) or message.tool_calls:
                    break
                last_error = RuntimeError("模型接口返回空文本")
                response = None
            except (APITimeoutError, APIConnectionError) as exc:
                # 超时和连接中断通常是瞬时故障，可以安全重试同一次只读模型请求。
                last_error = exc
            except APIStatusError as exc:
                # 认证、参数等普通 4xx 错误不会因重试恢复，应立即报告。
                response_text = exc.response.text
                quota_markers = (
                    "insufficient_quota",
                    "credit_balance_exhausted",
                    "no credits remaining",
                )
                if exc.status_code == 429 and any(
                    marker in response_text.lower() for marker in quota_markers
                ):
                    raise RuntimeError(
                        "模型 API 额度已用尽，请充值或更换可用的 API 密钥后继续："
                        f"{response_text}"
                    ) from exc
                if exc.status_code not in RETRYABLE_MODEL_HTTP_STATUSES:
                    raise RuntimeError(
                        f"模型接口返回 HTTP {exc.status_code}：{response_text}"
                    ) from exc
                last_error = exc
            except OpenAIError as exc:
                raise RuntimeError(f"模型调用失败：{exc}") from exc

            if attempt < self.max_retries:
                delay = min(self.retry_base_delay * (2 ** (attempt - 1)), 30.0)
                print(
                    f"模型请求暂时失败，{delay:g} 秒后进行第 {attempt + 1}/"
                    f"{self.max_retries} 次尝试：{last_error}",
                    flush=True,
                )
                if delay:
                    await asyncio.sleep(delay)

        if response is None:
            if isinstance(last_error, APITimeoutError):
                raise RuntimeError(
                    f"模型请求连续 {self.max_retries} 次超时"
                ) from last_error
            if isinstance(last_error, APIConnectionError):
                raise RuntimeError(
                    f"连续 {self.max_retries} 次无法连接模型接口：{last_error}"
                ) from last_error
            if isinstance(last_error, APIStatusError):
                raise RuntimeError(
                    f"模型接口连续 {self.max_retries} 次返回 HTTP "
                    f"{last_error.status_code}：{last_error.response.text}"
                ) from last_error
            raise RuntimeError("模型请求失败，且没有返回可用响应")

        return response

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tool_registry: ToolRegistryLike | None = None,
    ) -> ModelReply:
        """调用模型；若返回 tool_calls，则执行工具并继续直到得到最终文本。"""

        conversation: list[dict[str, Any]] = [dict(message) for message in messages]
        schemas = tool_registry.schemas if tool_registry is not None else []
        max_rounds = tool_registry.config.max_tool_rounds if tool_registry else 1
        total_prompt_tokens = 0
        total_completion_tokens = 0
        request_count = 0
        records: list[dict[str, Any]] = []
        malformed_tool_calls: dict[str, int] = {}

        for tool_round in range(max_rounds + 1):
            response = await self._request(conversation, tool_schemas=schemas)
            request_count += 1
            usage = response.usage
            if usage is not None:
                total_prompt_tokens += usage.prompt_tokens
                total_completion_tokens += usage.completion_tokens
            message = response.choices[0].message
            calls = list(message.tool_calls or [])
            if not calls:
                content = message.content
                if content is None or not content.strip():
                    raise RuntimeError("模型接口没有返回可用文本内容")
                return ModelReply(
                    content=content,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    model_requests=request_count,
                    tool_calls=tuple(records),
                    finish_reason=str(
                        getattr(response.choices[0], "finish_reason", "") or ""
                    ),
                )

            if tool_registry is None:
                raise RuntimeError("模型请求了工具，但当前运行没有工具注册表")
            if tool_round >= max_rounds:
                conversation.append(
                    {
                        "role": "user",
                        "content": (
                            f"工具调用预算（{max_rounds} 轮）已经用完。不要再调用任何工具；"
                            "请仅依据已经取得的工具结果完成当前任务。未核实的信息必须明确"
                            "标注为不确定，不得编造证据、链接或结论。现在直接输出最终答案。"
                        ),
                    }
                )
                final_response = await self._request(conversation, tool_schemas=())
                request_count += 1
                final_usage = final_response.usage
                if final_usage is not None:
                    total_prompt_tokens += final_usage.prompt_tokens
                    total_completion_tokens += final_usage.completion_tokens
                final_message = final_response.choices[0].message
                content = final_message.content
                if content is None or not content.strip():
                    raise RuntimeError(
                        "工具预算耗尽后，模型仍未返回可用的最终答案"
                    )
                return ModelReply(
                    content=content,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    model_requests=request_count,
                    tool_calls=tuple(records),
                    finish_reason=str(
                        getattr(
                            final_response.choices[0], "finish_reason", ""
                        )
                        or ""
                    ),
                )

            assistant_tool_calls: list[dict[str, Any]] = []
            for call in calls:
                assistant_tool_calls.append(
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                )
            conversation.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": assistant_tool_calls,
                }
            )

            for call in calls:
                try:
                    parsed = json.loads(call.function.arguments or "{}")
                    if not isinstance(parsed, dict):
                        raise ValueError("工具参数顶层必须是 JSON 对象")
                except (json.JSONDecodeError, ValueError) as exc:
                    tool_name = str(call.function.name or "")
                    malformed_tool_calls[tool_name] = malformed_tool_calls.get(tool_name, 0) + 1
                    correction = ""
                    if tool_name == "write_text_file":
                        correction = (
                            " 工具参数JSON不完整，通常是单次content过长导致。不要补写或猜测本次残缺内容；"
                            "请把正式文件拆成每块不超过5000字符：每一块都重复提供相同path和"
                            "logical_id并保持mode=auto；程序会让第一块overwrite、后续块append。"
                            "未完成块finalize=false，最后一块finalize=true并原子发布。"
                        )
                        if malformed_tool_calls[tool_name] >= 2:
                            correction += (
                                " 已连续两次发生同类错误，本轮必须改用紧凑实现和分块写入，"
                                "禁止再次发送同等长度的单次调用。"
                            )
                    record = {
                        "name": tool_name,
                        "arguments": {},
                        "ok": False,
                        "output": f"{type(exc).__name__}: {exc}.{correction}",
                        "duration_ms": 0,
                    }
                else:
                    execution = await tool_registry.execute(call.function.name, parsed)
                    record = record_to_dict(execution)
                records.append(record)
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(
                            {
                                "ok": record["ok"],
                                "output": record["output"],
                            },
                            ensure_ascii=False,
                        ),
                    }
                )

        raise RuntimeError("工具调用循环异常结束")

    async def close(self) -> None:
        """关闭 SDK 持有的异步 HTTP 连接池。"""

        await self.client.close()                       # 显式关闭连接，避免事件循环退出时残留未释放资源。


@dataclass(frozen=True)
class AgentOutput:
    """一个 Agent 在某一轮协作中的输出记录。"""

    agent_id: str
    role: str
    round_index: int
    content: str
    prompt_tokens: int
    completion_tokens: int
    model_requests: int = 1
    tool_calls: tuple[dict[str, Any], ...] = ()
    functional_alias: str | None = None
    functional_requirement_id: str | None = None


@dataclass(frozen=True)
class RunReport:
    """整次拓扑执行的最终结果和完整调用轨迹。"""

    topology_id: str
    run_id: str                                         # run_id 用于关联同一次任务创建的全部 Agent。
    final_outputs: tuple[AgentOutput, ...]              #tuple表示元组，...表示元素数量不固定，保存最后一次输出
    trace: tuple[AgentOutput, ...]                      #保存从第一次到最后一次模型调用的完整轨迹。
    team_info_used: bool = False
    team_info_source: str | None = None
    team_info_sha256: str | None = None
    team_info_matches: tuple[str, ...] = ()
    tool_policy_fingerprint: str | None = None
    handoff_policy_version: str = HANDOFF_POLICY_VERSION
    functional_alias_policy_version: str | None = None
    functional_alias_required: bool = False
    functional_alias_requirements: tuple[dict[str, Any], ...] = ()
    functional_alias_assignments: tuple[dict[str, Any], ...] = ()
    logical_deliverables: tuple[dict[str, Any], ...] = ()
    logical_artifact_bindings: tuple[dict[str, Any], ...] = ()
    logical_artifact_registration_passed: bool = True
    logical_artifact_registration_missing_ids: tuple[str, ...] = ()
    functional_alias_unmatched_requirement_ids: tuple[str, ...] = ()
    functional_alias_resolution_passed: bool = True
    functional_alias_evidence_passed: bool = True
    artifact_execution_evidence_passed: bool = True
    artifact_execution_evidence_missing_agent_ids: tuple[str, ...] = ()
    machine_report_validation_passed: bool = True
    machine_report_validation_issues: tuple[str, ...] = ()
    implementation_contract_required: bool = False
    implementation_contract_frozen: bool = False
    implementation_contract_sha256: str | None = None
    implementation_contract_acceptance_passed: bool = True
    implementation_contract_acceptance_case_ids: tuple[str, ...] = ()
    implementation_contract_acceptance_missing_ids: tuple[str, ...] = ()
    implementation_contract_acceptance_evidence: tuple[dict[str, Any], ...] = ()
    verified_artifact_restorations: tuple[dict[str, Any], ...] = ()

    @property
    def total_tokens(self) -> int:
        """计算整次运行的输入与输出 Token 总和。"""
        return sum(item.prompt_tokens + item.completion_tokens for item in self.trace)

    def to_dict(self) -> dict[str, object]:
        """转换为可以直接交给 json.dumps 的字典。"""

        return {
            "topology_id": self.topology_id,
            "run_id": self.run_id,
            "total_tokens": self.total_tokens,
            "team_info_used": self.team_info_used,
            "team_info_source": self.team_info_source,
            "team_info_sha256": self.team_info_sha256,
            "team_info_matches": list(self.team_info_matches),
            "tool_policy_fingerprint": self.tool_policy_fingerprint,
            "handoff_policy_version": self.handoff_policy_version,
            "functional_alias_policy_version": self.functional_alias_policy_version,
            "functional_alias_required": self.functional_alias_required,
            "functional_alias_requirements": list(self.functional_alias_requirements),
            "functional_alias_assignments": list(self.functional_alias_assignments),
            "logical_deliverables": list(self.logical_deliverables),
            "logical_artifact_bindings": list(self.logical_artifact_bindings),
            "logical_artifact_registration_passed": self.logical_artifact_registration_passed,
            "logical_artifact_registration_missing_ids": list(
                self.logical_artifact_registration_missing_ids
            ),
            "functional_alias_unmatched_requirement_ids": list(
                self.functional_alias_unmatched_requirement_ids
            ),
            "functional_alias_resolution_passed": self.functional_alias_resolution_passed,
            "functional_alias_evidence_passed": self.functional_alias_evidence_passed,
            "artifact_execution_evidence_passed": self.artifact_execution_evidence_passed,
            "artifact_execution_evidence_missing_agent_ids": list(
                self.artifact_execution_evidence_missing_agent_ids
            ),
            "machine_report_validation_passed": self.machine_report_validation_passed,
            "machine_report_validation_issues": list(
                self.machine_report_validation_issues
            ),
            "implementation_contract_required": self.implementation_contract_required,
            "implementation_contract_frozen": self.implementation_contract_frozen,
            "implementation_contract_sha256": self.implementation_contract_sha256,
            "implementation_contract_acceptance_passed": (
                self.implementation_contract_acceptance_passed
            ),
            "implementation_contract_acceptance_case_ids": list(
                self.implementation_contract_acceptance_case_ids
            ),
            "implementation_contract_acceptance_missing_ids": list(
                self.implementation_contract_acceptance_missing_ids
            ),
            "implementation_contract_acceptance_evidence": list(
                self.implementation_contract_acceptance_evidence
            ),
            "verified_artifact_restorations": list(
                self.verified_artifact_restorations
            ),
            "tool_call_count": sum(len(item.tool_calls) for item in self.trace),
            "model_request_count": sum(item.model_requests for item in self.trace),
            "final_outputs": [asdict(item) for item in self.final_outputs],        # asdict 把每个最终输出数据类转换成普通字典。

            "trace": [asdict(item) for item in self.trace],            # 完整轨迹用于分析中间协作过程和每轮成本。
        }

"""为 AgentNetwork 提供真实模型调用和四类拓扑调度。"""
class AgentNetworkRunner:

    def __init__(
        self,                                           # self 表示当前运行器实例。
        network: AgentNetwork,                          # 包含 Agent 实例、实例级连接和拓扑模式。
        model_client: ModelClient,                      # 可以是真实SDK客户端，也可以是实现Protocol的模拟客户端。
        *,
        max_concurrency: int = 4,                       # 限制同时进行的模型请求数量。
        tool_registry: ToolRegistry | None = None,
        functional_alias_plan: Mapping[str, Any] | None = None,
        delivery_profiles: Sequence[str] = (),
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency 必须大于 0")
        self.network = network
        self.model_client = model_client
        self.tool_registry = tool_registry
        self.functional_alias_plan = dict(functional_alias_plan or {})
        self.delivery_profiles = tuple(dict.fromkeys(str(value) for value in delivery_profiles))
        self.functional_alias_assignments = {
            str(item.get("agent_id")): dict(item)
            for item in self.functional_alias_plan.get("assignments", [])
            if isinstance(item, Mapping) and item.get("agent_id")
        }
        self.agent_tool_registries: dict[str, ToolRegistryView | None] = {
            agent_id: (
                tool_registry.scoped_for(
                    network.topology.topology_id,
                    agent.spec.role.value,
                    functional_alias_key=str(
                        self.functional_alias_assignments.get(agent_id, {}).get(
                            "alias_key",
                            "",
                        )
                        or ""
                    ),
                )
                if tool_registry is not None
                else None
            )
            for agent_id, agent in network.agents.items()
        }
        self.semaphore = asyncio.Semaphore(max_concurrency)        #确保同时进入模型调用区的任务不超过上限。
        # 为每个 Agent 实例创建独立历史，避免不同角色上下文互相污染。
        self.histories: dict[str, list[dict[str, Any]]] = {
            agent_id: []
            for agent_id in network.agents              # 遍历网络中所有Agent ID，为每一个创建一个空列表。
        }
        self.trace: list[AgentOutput] = []
        self.active_max_rounds = 1
        self.team_info_document = load_team_info()
        self.active_team_info: TeamInfoDocument | None = None
        self.team_info_matches: tuple[str, ...] = ()
        self.verified_artifact_checkpoints: dict[str, dict[str, Any]] = {}
        self.verified_artifact_restorations: list[dict[str, Any]] = []
        self.implementation_contract_required = any(
            isinstance(item, Mapping)
            and item.get("logical_id") == IMPLEMENTATION_CONTRACT_LOGICAL_ID
            for item in self.functional_alias_plan.get("logical_deliverables", [])
        )
        self.implementation_contract: dict[str, Any] | None = None
        self.implementation_contract_binding: dict[str, Any] | None = None

    """按照网络模式执行任务并返回结果。"""
    async def run(
        self,
        task: str,
        *,
        max_rounds: int = 2,
        task_title: str = "",
    ) -> RunReport:

        if not task.strip():
            raise ValueError("任务不能为空")
        if max_rounds < 1:
            raise ValueError("max_rounds 必须大于 0")
        self.active_max_rounds = max_rounds

        self.team_info_matches = match_team_info(
            task,
            self.team_info_document,
            task_title=task_title,
        )
        self.active_team_info = self.team_info_document if self.team_info_matches else None

        mode = self.network.topology.mode               # 从网络定义中读取调度模式。
        if mode in {"single", "dag"}:                   # T0 的 single 和 T1/T2 的 dag 都可以使用依赖调度器。
            final = await self._run_dag(task)
        elif mode == "cyclic":                          # T3 包含双向边，需要按轮次读取上一轮结果。
            final = await self._run_cyclic(task, max_rounds)
        elif mode == "manager":                         # T4 由 Manager 在每轮前后协调工作角色。
            final = await self._run_manager(task, max_rounds)
        else:
            raise ValueError(f"不支持的拓扑模式：{mode}")

        # A late unverified rewrite must not replace an earlier version that was
        # actually exercised by both its owner and the independent verifier.
        # Manager mode also performs this before its deterministic closure so
        # any generated report sees the restored bytes.
        self._restore_unverified_source_rewrites()

        alias_required = bool(self.functional_alias_plan.get("required", False))
        alias_resolution_passed = bool(
            self.functional_alias_plan.get("passed", not alias_required)
        )
        required_ids = {
            str(item.get("requirement_id"))
            for item in self.functional_alias_plan.get("requirements", [])
            if isinstance(item, Mapping) and item.get("requirement_id")
        }
        evidenced_by_requirement: dict[str, str] = {}
        for agent_id, assignment in self.functional_alias_assignments.items():
            requirement_id = str(assignment.get("requirement_id") or "")
            if requirement_id and self._functional_alias_contract_satisfied(
                agent_id,
                str(assignment.get("alias_key") or ""),
            ):
                evidenced_by_requirement[requirement_id] = agent_id
        alias_evidence_passed = (
            not alias_required
            or (
                alias_resolution_passed
                and bool(required_ids)
                and required_ids.issubset(evidenced_by_requirement)
                and len(
                    {
                        evidenced_by_requirement[requirement_id]
                        for requirement_id in required_ids
                    }
                )
                == len(required_ids)
            )
        )
        execution_profiles = {
            "executable_code",
            "shared_code_artifact",
            "software_project_delivery",
        }
        execution_aliases = {
            "environment_diagnosis",
            "dependency_diagnosis",
            "code_diagnosis",
            "code_generation",
            "exercise_development",
            "testing",
            "software_integration",
        }
        execution_owner_ids = tuple(
            agent_id
            for agent_id, agent in self.network.agents.items()
            if agent.spec.role in {Role.GENERALIST, Role.DEVELOPER}
            or str(
                self.functional_alias_assignments.get(agent_id, {}).get(
                    "alias_key", ""
                )
            ) in execution_aliases
        )
        missing_execution_owner_ids = list(
            agent_id
            for agent_id in execution_owner_ids
            if self._evidence_prerequisites_registered(agent_id)
            and not self._software_artifact_contract_satisfied(
                agent_id,
                str(
                    self.functional_alias_assignments.get(agent_id, {}).get(
                        "alias_key", ""
                    )
                    or ""
                ),
                self.network.agents[agent_id].spec.role,
            )
        ) if self.tool_registry is not None and set(self.delivery_profiles) & execution_profiles else []
        if (
            self.tool_registry is not None
            and set(self.delivery_profiles) & execution_profiles
            and self.network.topology.mode == "manager"
            and self._registered_entrypoint_verifier_available()
        ):
            for manager in self.network.agents_by_role(Role.MANAGER):
                primary_paths = self._bound_source_paths(("primary_source",))
                if (
                    primary_paths
                    and not self._agent_has_execution_evidence(
                        manager.agent_id,
                        primary_paths,
                    )
                    and manager.agent_id not in missing_execution_owner_ids
                ):
                    missing_execution_owner_ids.append(manager.agent_id)
        logical_bindings = tuple(
            self.tool_registry.logical_artifact_bindings()
            if self.tool_registry is not None
            else ()
        )
        valid_binding_ids = {
            str(item.get("logical_id") or "")
            for item in logical_bindings
            if item.get("valid") is True
        }
        required_registration_ids = {
            str(item.get("logical_id") or "")
            for item in self.functional_alias_plan.get("logical_deliverables", [])
            if isinstance(item, Mapping)
            and str(item.get("kind") or "") in {"source_code", "json_report", "fixture"}
            and item.get("logical_id")
        }
        missing_registration_ids = tuple(
            sorted(required_registration_ids - valid_binding_ids)
        )
        registration_passed = not missing_registration_ids
        machine_report_passed, machine_report_issues = (
            self._validate_machine_readable_report()
        )
        (
            contract_acceptance_passed,
            contract_acceptance_missing_ids,
            contract_acceptance_evidence,
        ) = self._implementation_contract_acceptance_status()
        if self.implementation_contract_required and not contract_acceptance_passed:
            machine_report_passed = False
            machine_report_issues = tuple(
                dict.fromkeys(
                    (
                        *machine_report_issues,
                        "当前源码哈希缺少Tester验收执行证据："
                        + ", ".join(contract_acceptance_missing_ids),
                    )
                )
            )
        missing_execution_owner_ids_tuple = tuple(dict.fromkeys(missing_execution_owner_ids))
        artifact_execution_evidence_passed = (
            not missing_execution_owner_ids_tuple
            and registration_passed
        )

        return RunReport(
            topology_id=self.network.topology.topology_id,
            run_id=self.network.run_id,
            final_outputs=tuple(final.values()),        # 字典值转为不可变元组，作为最终输出。

            trace=tuple(self.trace),                    # 将可变的内部轨迹复制成不可变元组。
            team_info_used=self.active_team_info is not None,
            team_info_source=(
                str(self.active_team_info.path) if self.active_team_info is not None else None
            ),
            team_info_sha256=(
                self.active_team_info.sha256 if self.active_team_info is not None else None
            ),
            team_info_matches=self.team_info_matches,
            tool_policy_fingerprint=(
                self.tool_registry.fingerprint if self.tool_registry is not None else None
            ),
            handoff_policy_version=HANDOFF_POLICY_VERSION,
            functional_alias_policy_version=self.functional_alias_plan.get(
                "policy_version"
            ),
            functional_alias_required=alias_required,
            functional_alias_requirements=tuple(
                dict(item)
                for item in self.functional_alias_plan.get("requirements", [])
                if isinstance(item, Mapping)
            ),
            functional_alias_assignments=tuple(
                dict(item)
                for item in self.functional_alias_plan.get("assignments", [])
                if isinstance(item, Mapping)
            ),
            logical_deliverables=tuple(
                dict(item)
                for item in self.functional_alias_plan.get(
                    "logical_deliverables", []
                )
                if isinstance(item, Mapping)
            ),
            logical_artifact_bindings=logical_bindings,
            logical_artifact_registration_passed=registration_passed,
            logical_artifact_registration_missing_ids=missing_registration_ids,
            functional_alias_unmatched_requirement_ids=tuple(
                str(item)
                for item in self.functional_alias_plan.get(
                    "unmatched_requirement_ids", []
                )
            ),
            functional_alias_resolution_passed=alias_resolution_passed,
            functional_alias_evidence_passed=alias_evidence_passed,
            artifact_execution_evidence_passed=artifact_execution_evidence_passed,
            artifact_execution_evidence_missing_agent_ids=missing_execution_owner_ids_tuple,
            machine_report_validation_passed=machine_report_passed,
            machine_report_validation_issues=machine_report_issues,
            implementation_contract_required=self.implementation_contract_required,
            implementation_contract_frozen=self.implementation_contract is not None,
            implementation_contract_sha256=(
                str((self.implementation_contract_binding or {}).get("sha256") or "")
                or None
            ),
            implementation_contract_acceptance_passed=contract_acceptance_passed,
            implementation_contract_acceptance_case_ids=(
                self._implementation_contract_case_ids()
            ),
            implementation_contract_acceptance_missing_ids=(
                contract_acceptance_missing_ids
            ),
            implementation_contract_acceptance_evidence=(
                contract_acceptance_evidence
            ),
            verified_artifact_restorations=tuple(
                dict(item) for item in self.verified_artifact_restorations
            ),
        )

    """返回所有直接指向当前 Agent 的上游Agent ID。"""
    def _incoming_ids(self, agent_id: str) -> tuple[str, ...]:

        return tuple(
            source                                      # 保存符合条件的边起点 ID。
            for source, target in self.network.edges    # 遍历网络的全部实例级有向边。
            if target == agent_id                       # 仅保留终点为指定 Agent 的边。
        )

    def _outgoing_ids(self, agent_id: str) -> tuple[str, ...]:
        """Return instance ids that directly receive this Agent's output."""

        return tuple(
            target
            for source, target in self.network.edges
            if source == agent_id
        )

    async def _call_agent(
        self,
        agent_id: str,
        task: str,                                      # 所有 Agent 共享的原始任务。
        upstream: Sequence[AgentOutput],                # 允许传给当前 Agent 的上游输出。
        round_index: int,                               # 标记本次调用所处协作轮次。
        phase_instruction: str = "",
        authoritative_artifact_refresh: bool = False,
        phase_tool_names: Sequence[str] | None = None,
        phase_max_tool_rounds: int | None = None,
        phase_require_behavioral_run: bool = False,
        phase_require_owned_formal_writes: bool = False,
        phase_primary_source_first: bool = False,
    ) -> AgentOutput:
        """构造提示词、调用一个 Agent，并记录结果。"""

        agent = self.network.agents[agent_id]           # 根据唯一 ID 取得 Agent 实例及其角色配置。
        artifact_workflow = bool(
            set(self.delivery_profiles)
            & {
                "executable_code",
                "shared_code_artifact",
                "software_project_delivery",
                "feedback_revision_loop",
                "structured_json",
            }
        )
        upstream_text = "\n\n".join(                    # 把多个上游输出整理成带来源标识的可读文本。
            f"[{item.agent_id} / {item.role}]\n"
            f"{self._compact_context(item.content, 2200) if artifact_workflow else item.content}"
            for item in upstream                        # 按调度器传入的顺序遍历上游结果。
        )
        user_content = f"原始任务：\n{task}\n\n当前协作轮次：{round_index}"
        if upstream_text:
            user_content += f"\n\n上游 Agent 的输出：\n{upstream_text}"
        alias_assignment = self.functional_alias_assignments.get(agent_id)
        if alias_assignment is not None:
            alias_key = str(alias_assignment.get("alias_key") or "")
            user_content += (
                "\n\n本次功能别名："
                f"{alias_assignment.get('functional_alias')}。"
                "该绑定授权并要求你产出此功能对应的内容，但不构成独立子任务，也不进行独立任务注入；"
                "仍以完整原任务为共同上下文，固定角色用于约束完成方法、证据标准和质量边界，"
                "不能作为拒绝该别名产物的理由。你必须独立交付可直接整合的完整产物，"
                "不能只给计划、占位或字段清单，也不要越界代写其他别名的产物。\n"
                f"交付契约：{alias_delivery_contract(alias_key)}"
            )
        if phase_instruction.strip():
            user_content += f"\n\n本轮强制阶段要求：\n{phase_instruction.strip()}"
        if self.implementation_contract_required:
            if self.implementation_contract is None:
                if agent.spec.role is Role.PLANNER:
                    user_content += "\n\n【必须形成的统一实现契约】\n" + contract_prompt()
                else:
                    user_content += (
                        "\n\n【统一实现契约尚未冻结】\n"
                        "本轮只能提供风险、候选方案或草稿；不得把自行选择的接口、字段映射、默认值或"
                        "测试预期宣称为最终标准。程序会在Planner契约冻结后重新开放正式收口。"
                    )
            else:
                contract_text = canonical_contract_json(
                    self.implementation_contract,
                    pretty=False,
                )
                contract_sha = str(
                    (self.implementation_contract_binding or {}).get("sha256") or ""
                )
                user_content += (
                    "\n\n【程序冻结的统一实现契约：唯一语义标准】\n"
                    f"logical_id={IMPLEMENTATION_CONTRACT_LOGICAL_ID}; sha256={contract_sha}\n"
                    + contract_text
                    + "\n不得采用上游正文、历史实现或自行推断中与该契约冲突的接口、字段、默认值或"
                    "期望结果。Developer必须按它实现；Tester必须直接从acceptance_cases构造判据；"
                    "Reviewer和Manager只按该哈希审查。机器可读报告顶层必须写入"
                    "implementation_contract_sha256并与上述值完全一致。若契约本身错误，只能明确阻断，"
                    "不能私自改写。"
                )
                if (
                    agent.spec.role is Role.TESTER
                    or str((alias_assignment or {}).get("alias_key") or "")
                    == "testing"
                ):
                    user_content += (
                        "\nTester的每次run_python调用必须通过参数 acceptance_case_ids 只声明"
                        "本次实际执行的一个验收用例；脚本字面包含契约SHA-256和该用例ID。"
                        "程序仅把当前源码哈希下成功的真实业务调用计入验收账本；正文列举、"
                        "未执行用例和一次调用虚报多个ID均不计入。"
                    )
        if artifact_workflow and self.tool_registry is not None:
            artifact_refresh_instruction = (
                "本阶段工具已由程序限制，inspect_artifacts 不可用；直接采用上述实时状态并执行强制阶段要求，"
                "不要用清点或读取动作替代交付。"
                if phase_tool_names is not None
                and "inspect_artifacts" not in phase_tool_names
                else "必须先以工具重新确认它；不得因旧交接声称文件不存在、仍是旧版本或已经通过。"
            )
            user_content += (
                "\n\n【程序在本次调用开始前读取的权威制品状态】\n"
                + self._current_artifact_manifest_text()
                + "\n该状态来自共享工作区实时扫描，优先级高于历史对话、上游正文和任何旧哈希。"
                + artifact_refresh_instruction
            )
            interface_handoff = self._artifact_interface_handoff_text(agent_id)
            if interface_handoff:
                user_content += (
                    "\n\n【程序生成的当前角色接口交接表】\n"
                    + interface_handoff
                    + "\n路径与哈希来自当前正式绑定；public_contract 是集成依据。"
                    "首次集成不得通过逐个阅读组件源码重新推导这些信息。"
                )
        user_content += "\n\n请根据你的角色职责完成本轮工作。"

        history = self.histories[agent_id]
        # Final artifact phases must not let a long prior conversation outweigh
        # the authoritative workspace snapshot injected into the current request.
        # The role/system contract and explicit latest upstream remain available.
        request_history = [] if authoritative_artifact_refresh else history
        if artifact_workflow and len(history) > 4:
            if not authoritative_artifact_refresh:
                request_history = [
                    {
                        **message,
                        "content": self._compact_context(message.get("content", ""), 3000),
                    }
                    for message in history[-4:]
                ]
        system_content = agent.spec.description
        if self.active_team_info is not None:
            system_content += "\n\n" + build_team_info_system_context(self.active_team_info)
        agent_tool_registry = self.agent_tool_registries[agent_id]
        if agent_tool_registry is not None and phase_tool_names is not None:
            run_python_validator = None
            tool_call_validator = None
            if phase_require_behavioral_run and "run_python" in phase_tool_names:
                required_behavior_paths = self._required_behavior_artifact_paths(agent_id)
                contract_case_ids = self._implementation_contract_case_ids()
                is_contract_tester = bool(
                    self.implementation_contract is not None
                    and (
                        agent.spec.role is Role.TESTER
                        or str((alias_assignment or {}).get("alias_key") or "")
                        == "testing"
                    )
                )

                if is_contract_tester:
                    known_case_ids = frozenset(contract_case_ids)
                    contract_sha = str(
                        (self.implementation_contract_binding or {}).get("sha256")
                        or ""
                    )

                    def validate_acceptance_case_call(
                        name: str,
                        arguments: Mapping[str, Any],
                    ) -> str | None:
                        if name != "run_python":
                            return None
                        raw_ids = arguments.get("acceptance_case_ids")
                        if not isinstance(raw_ids, (list, tuple)) or not raw_ids:
                            return (
                                "统一实现契约测试必须在 acceptance_case_ids 中声明本次真正"
                                "执行的验收用例；每次调用只验证一个用例。"
                            )
                        declared = tuple(str(value).strip() for value in raw_ids)
                        if len(declared) != 1 or not declared[0]:
                            return "每次 run_python 必须且只能声明一个 acceptance case ID。"
                        unknown = tuple(value for value in declared if value not in known_case_ids)
                        if unknown:
                            return "声明了冻结契约中不存在的验收用例：" + ", ".join(unknown)
                        code = str(arguments.get("code") or "")
                        missing_markers = tuple(
                            marker
                            for marker in (contract_sha, *declared)
                            if marker and marker not in code
                        )
                        if missing_markers:
                            return (
                                "测试脚本必须字面绑定当前契约SHA-256和本次声明的验收ID；缺少："
                                + ", ".join(missing_markers)
                            )
                        return None

                    tool_call_validator = validate_acceptance_case_call

                def validate_behavioral_run(code: str) -> str | None:
                    if len(code) > 3000:
                        return "验证代码超过3000字符；请缩减为一个最小夹具和一组核心行为判据。"
                    if not required_behavior_paths:
                        return "当前没有可绑定执行证据的正式源码路径。"
                    if self._python_code_uses_blocked_process_api(code):
                        return (
                            "run_python 沙箱禁止子进程：不得使用 subprocess、Popen、os.system、"
                            "os.popen、spawn 或 multiprocessing.Process。请用 importlib 从当前正式"
                            "源码路径直接导入模块，调用 main(argv) 或公开业务接口，并在"
                            "deliverables/.runtime/ 创建最小输入后检查返回值、输出和落盘文件。"
                        )
                    missing_paths = tuple(
                        path
                        for path in required_behavior_paths
                        if not self._python_code_exercises_artifact(code, (path,))
                    )
                    if missing_paths:
                        return (
                            "脚本必须直接引用并调用以下当前正式产物，并包含确定性行为判据"
                            "（assert、unittest、条件失败抛错或非零退出均可）："
                            + ", ".join(missing_paths)
                            + "。仅列目录、计算哈希、导入、打印符号或匹配源码文字均不算执行证据。"
                            "请直接调用 module.main(argv) 或公开业务接口；把返回值保存为 result 后，"
                            "至少使用 if result错误: raise RuntimeError(...)、assert 或 unittest 之一，"
                            "并对真实输出文件或关键字段设置同类自动失败条件。"
                        )
                    if self._python_code_is_liveness_only(code):
                        return (
                            "--help、-h 或 --version 只能证明入口存活，不能作为业务行为执行证据。"
                            "请使用一个最小真实输入调用公开业务入口，并对返回值以及实际输出文件、"
                            "返回对象或关键业务字段设置自动失败判据。"
                        )
                    required_entrypoints = self._entrypoints_for_artifact_paths(
                        required_behavior_paths
                    )
                    if required_entrypoints and not self._python_code_checks_entrypoint_result(
                        code,
                        required_entrypoints,
                    ):
                        return (
                            "脚本必须实际调用公开入口 "
                            + ", ".join(required_entrypoints)
                            + "，并用确定性判据检查其返回值；可以使用 assert、unittest、"
                            "条件失败抛错或非零退出。哈希检查、模块导入、符号打印或与入口"
                            "结果无关的检查不算证据。请直接调用入口并把结果用于自动失败分支，"
                            "例如 result = module.main(argv); if result not in (0, None): raise RuntimeError(...)。"
                        )
                    return None

                run_python_validator = validate_behavioral_run
            if phase_require_owned_formal_writes:
                owned_formal_ids = {
                    str(item.get("logical_id") or "")
                    for item in self.functional_alias_plan.get(
                        "logical_deliverables", []
                    )
                    if isinstance(item, Mapping)
                    and str(item.get("kind") or "")
                    in {"source_code", "fixture", "json_report"}
                    and item.get("logical_id")
                    and self._agent_matches_deliverable_owner(
                        agent_id,
                        str(item.get("owner") or ""),
                    )
                }

                def validate_formal_write(
                    name: str,
                    arguments: Mapping[str, Any],
                ) -> str | None:
                    if name not in {
                        "write_text_file",
                        "replace_artifact_text",
                        "register_artifact",
                    }:
                        return None
                    logical_id = str(arguments.get("logical_id") or "").strip()
                    if not logical_id:
                        return (
                            "本阶段禁止无 logical_id 的辅助、探针或自测文件；"
                            "每次写入或登记必须直接对应自己拥有的正式逻辑产物。"
                        )
                    if logical_id not in owned_formal_ids:
                        return (
                            f"logical_id={logical_id} 不属于当前 Agent；允许值为："
                            + ", ".join(sorted(owned_formal_ids))
                        )
                    if (
                        phase_primary_source_first
                        and "primary_source" in owned_formal_ids
                        and logical_id != "primary_source"
                        and self._missing_owned_formal_ids(
                            agent_id,
                            kinds=("source_code",),
                        )
                    ):
                        return (
                            "primary_source 尚未形成有效绑定；预算不足时必须优先交付可用主入口，"
                            "主入口成功后才可写入或登记夹具。"
                        )
                    if logical_id == "primary_source":
                        path = str(arguments.get("path") or "").replace("\\", "/")
                        if re.search(
                            r"(?:^|/)(?:tmp|probe|selftest|scratch|test)(?:[_./-]|$)",
                            path,
                            re.I,
                        ):
                            return "primary_source 不得登记到 probe/selftest/tmp/test 等辅助路径。"
                    return None

                previous_tool_call_validator = tool_call_validator

                def validate_phase_tool_call(
                    name: str,
                    arguments: Mapping[str, Any],
                ) -> str | None:
                    if previous_tool_call_validator is not None:
                        issue = previous_tool_call_validator(name, arguments)
                        if issue:
                            return issue
                    return validate_formal_write(name, arguments)

                tool_call_validator = validate_phase_tool_call
            agent_tool_registry = agent_tool_registry.restricted_to(
                phase_tool_names,
                scope_suffix="program_phase",
                max_tool_rounds=phase_max_tool_rounds,
                formal_artifacts_only=artifact_workflow,
                run_python_validator=run_python_validator,
                tool_call_validator=tool_call_validator,
            )
        if agent_tool_registry is not None:
            system_content += "\n\n" + agent_tool_registry.system_context()
        incoming = tuple(
            f"{source}/{self.network.agents[source].spec.role.value}"
            for source in self._incoming_ids(agent_id)
        )
        outgoing = tuple(
            f"{target}/{self.network.agents[target].spec.role.value}"
            for target in self._outgoing_ids(agent_id)
        )
        system_content += "\n\n" + render_handoff_contract(
            self.network.topology.topology_id,
            agent.spec.role.value,
            round_index=round_index,
            incoming=incoming,
            outgoing=outgoing,
            has_functional_alias=alias_assignment is not None,
            delivery_profiles=self.delivery_profiles,
        )
        if "software_project_delivery" in self.delivery_profiles:
            shared_contract = render_shared_software_contract(
                topology_id=self.network.topology.topology_id,
                role=agent.spec.role.value,
                functional_alias_key=(
                    str(alias_assignment.get("alias_key") or "")
                    if alias_assignment is not None
                    else None
                ),
                logical_deliverables=tuple(
                    dict(item)
                    for item in self.functional_alias_plan.get(
                        "logical_deliverables", []
                    )
                    if isinstance(item, Mapping)
                ),
                round_index=round_index,
                total_rounds=self.active_max_rounds,
            )
            if shared_contract:
                system_content += "\n\n" + shared_contract
        if (
            self.network.topology.topology_id == "T4"
            and agent.spec.role is Role.MANAGER
            and bool(self.functional_alias_plan.get("required", False))
        ):
            system_content += "\n\n" + render_manager_alias_bindings(
                tuple(
                    dict(item)
                    for item in self.functional_alias_plan.get("assignments", [])
                    if isinstance(item, Mapping)
                ),
                unmatched_requirement_ids=tuple(
                    str(value)
                    for value in self.functional_alias_plan.get(
                        "unmatched_requirement_ids", []
                    )
                ),
                logical_deliverables=tuple(
                    dict(item)
                    for item in self.functional_alias_plan.get(
                        "logical_deliverables", []
                    )
                    if isinstance(item, Mapping)
                ),
            )
        messages: list[dict[str, Any]] = [              # 按 system、历史、当前 user 的顺序构造完整消息列表。
            {"role": "system", "content": system_content},
            *request_history,                           # 产物任务只携带最近的有界历史，真实文件保留在共享工作区。
            {"role": "user", "content": user_content},
        ]
        async with self.semaphore:
            if agent_tool_registry is None:
                reply = await self.model_client.complete(messages)
            else:
                reply = await self.model_client.complete(
                    messages,
                    tool_registry=agent_tool_registry,
                )
        recorded_tool_calls = list(reply.tool_calls)
        if (
            phase_require_owned_formal_writes
            and agent_tool_registry is not None
            and "register_artifact" in agent_tool_registry.allowed_names
        ):
            recorded_tool_calls.extend(
                await self._finalize_pending_formal_writes(
                    agent_tool_registry,
                    recorded_tool_calls,
                )
            )
        history.extend(
            [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": reply.content},          # 保存模型返回的助手消息。
            ]
        )
        output = AgentOutput(
            agent_id=agent_id,
            role=agent.spec.role.value,
            round_index=round_index,
            content=reply.content,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            model_requests=reply.model_requests,
            tool_calls=tuple(recorded_tool_calls),
            functional_alias=(
                str(alias_assignment.get("functional_alias"))
                if alias_assignment is not None
                else None
            ),
            functional_requirement_id=(
                str(alias_assignment.get("requirement_id"))
                if alias_assignment is not None
                else None
            ),
        )
        self.trace.append(output)                       # 将本次输出加入整次运行的完整调用轨迹。
        return output

    @staticmethod
    async def _finalize_pending_formal_writes(
        tool_registry: ToolRegistryView,
        calls: Sequence[Mapping[str, Any]],
    ) -> tuple[dict[str, Any], ...]:
        """Never promote an unfinished chunk into a formal artifact.

        ``finalize=False`` is an explicit statement that more bytes are still
        expected.  Syntax checks cannot prove that a program is semantically
        complete (a truncated module may still parse), so only an explicit
        ``finalize=True`` write or ``register_artifact`` call may bind a logical
        deliverable.  Keeping this hook as a no-op preserves the call site and
        makes the non-promotion rule easy to regression-test.
        """

        del tool_registry, calls
        return ()

    async def _run_batch(
        self,
        agent_ids: Sequence[str],                       #本批允许并发执行的实例列表。
        task: str,                                      #本批所有 Agent 共享的原始任务。
        upstream_by_agent: Mapping[str, Sequence[AgentOutput]],     #分别指定每个 Agent 可以读取的上游结果。
        round_index: int,
    ) -> dict[str, AgentOutput]:
        """并发调用一批互不依赖的 Agent。"""

        outputs = await asyncio.gather(                 #asyncio.gather用来同时等待多个异步任务完成，并收集它们的返回结果。
            *(                                          # 星号把生成器产生的多个协程展开为 gather 参数。
                self._call_agent(
                    agent_id,
                    task,
                    upstream_by_agent.get(agent_id, ()),    # 没有上游记录时使用空元组。
                    round_index,
                )
                for agent_id in agent_ids               # 为本批的每个 Agent 生成一个协程。
            )
        )
        self._capture_verified_source_checkpoints()
        return {output.agent_id: output for output in outputs}

    async def _ensure_implementation_contract(
        self,
        task: str,
        outputs: Mapping[str, AgentOutput],
        *,
        round_index: int,
    ) -> dict[str, AgentOutput]:
        """Freeze one Planner-authored contract before final software delivery."""

        current = dict(outputs)
        if not self.implementation_contract_required or self.implementation_contract is not None:
            return current
        if self.tool_registry is None:
            raise RuntimeError("统一实现契约需要持久化工具工作区")
        planner_ids = tuple(
            agent_id
            for agent_id, agent in self.network.agents.items()
            if agent.spec.role is Role.PLANNER
            and str(
                self.functional_alias_assignments.get(agent_id, {}).get("alias_key")
                or ""
            )
            == "requirements_analysis"
        )
        if len(planner_ids) != 1:
            raise RuntimeError(
                "统一实现契约要求恰好一个 requirements_analysis Planner，实际为 "
                f"{len(planner_ids)}"
            )
        planner_id = planner_ids[0]

        def latest_candidate() -> AgentOutput | None:
            return next(
                (
                    item
                    for item in reversed(self.trace)
                    if item.agent_id == planner_id
                ),
                current.get(planner_id),
            )

        parsed: dict[str, Any] | None = None
        error_text = "尚无Planner契约输出"
        candidate = latest_candidate()
        if candidate is not None:
            try:
                parsed = extract_contract(candidate.content)
            except ImplementationContractError as exc:
                error_text = str(exc)

        # Formatting failures (multiple fences / malformed JSON) and semantic
        # closure failures (unknown or uncovered decisions) have independent
        # bounded budgets.  Otherwise two formatting mistakes can consume the
        # only chances before the model ever receives the first semantic error.
        format_recoveries = 0
        semantic_recoveries = 0
        total_recoveries = 0

        def recovery_kind(message: str) -> str:
            return (
                "format"
                if message == "尚无Planner契约输出"
                or message.startswith("必须恰好包含一个")
                or message.startswith("契约JSON不可解析")
                or message.startswith("契约JSON顶层不是")
                else "semantic"
            )

        while parsed is None:
            kind = recovery_kind(error_text)
            if kind == "format":
                if format_recoveries >= 2:
                    break
                format_recoveries += 1
                kind_attempt = format_recoveries
                kind_instruction = (
                    "这是格式恢复：正文中不要出现任何围栏示例、旧契约副本或第二个JSON代码块；"
                    "只在回复最末尾输出一份implementation_contract围栏。"
                )
            else:
                if semantic_recoveries >= 2:
                    break
                semantic_recoveries += 1
                kind_attempt = semantic_recoveries
                kind_instruction = (
                    "这是语义闭合恢复：逐项核对所有decision ID与acceptance_cases。每个AC必须"
                    "引用已声明decision，同时每个decision必须至少被一个AC引用；若某条只是背景"
                    "说明而不可验收，将其移入objective、rationale或invariants。还必须逐项消除"
                    "跨用例矛盾：引用前一用例输出并要求逐字节相同时，不得同时要求已有字段"
                    "变空、删除或改值；必须选择一套可同时实现和自动验证的唯一规则。"
                )
            total_recoveries += 1
            context = tuple(
                item for agent_id, item in current.items() if agent_id != planner_id
            )
            recovered = await self._run_batch_with_phase(
                (planner_id,),
                task,
                {planner_id: context},
                round_index,
                (
                    f"这是统一实现契约的第{kind_attempt}次{kind}恢复（总恢复"
                    f"{total_recoveries}/4）。上一份输出无效：{error_text}。"
                    + kind_instruction
                    + "只重新交付完整需求规格和回复末尾唯一的 implementation_contract JSON代码块；"
                    "必须消除全部unresolved，明确所有会影响实现与测试的接口、字段、默认值、转换、"
                    "错误和验收预期。不得调用工具或引用尚未冻结的源码作为标准。"
                ),
                authoritative_artifact_refresh=True,
                phase_tool_names=(),
            )
            current.update(recovered)
            candidate = recovered[planner_id]
            try:
                parsed = extract_contract(candidate.content)
            except ImplementationContractError as exc:
                error_text = str(exc)
        if parsed is None:
            raise RuntimeError("Planner无法形成可冻结的统一实现契约：" + error_text)

        caller_scope = (
            f"{self.network.topology.topology_id}/planner/"
            "alias=requirements_analysis/scheduler_contract_freeze"
        )
        binding = self.tool_registry.freeze_scheduler_json_artifact(
            IMPLEMENTATION_CONTRACT_LOGICAL_ID,
            canonical_contract_json(parsed, pretty=True) + "\n",
            caller_scope=caller_scope,
        )
        self.implementation_contract = parsed
        self.implementation_contract_binding = binding
        return current

    async def _run_dag(self, task: str) -> dict[str, AgentOutput]:
        """按拓扑依赖分层执行，处于同一层的节点并发调用。"""

        pending = set(self.network.agents)              #set指创建集合，用pending包含网络中所有尚未执行的Agent ID。
        completed: dict[str, AgentOutput] = {}          # completed 保存已经执行完成且可供下游读取的输出。
        # 只要还有未执行节点，就继续寻找下一层可运行节点。
        while pending:
            ready = sorted(                             # ready 收集所有上游依赖均已完成的节点。
                agent_id
                for agent_id in pending
                # 当前节点全部上游 ID 都必须已出现在 completed 中。
                if set(self._incoming_ids(agent_id)).issubset(completed)
            )
            # 如果尚有待执行节点却没有 ready 节点，图中就存在无法解析的环。
            if not ready:
                raise RuntimeError("DAG 调度失败：拓扑中可能存在环或无效依赖")
            upstream = {
                agent_id: tuple(
                    completed[source_id]
                    # 遍历直接指向当前 Agent 的全部实例。
                    for source_id in self._incoming_ids(agent_id)
                )
                # 为 ready 中的每个节点建立独立上游列表。
                for agent_id in ready
            }
            # 并发执行本层节点，并把结果合并进 completed。
            batch_results = await self._run_batch(ready, task, upstream, 1)
            artifact_delivery = bool(
                set(self.delivery_profiles)
                & {"executable_code", "shared_code_artifact", "software_project_delivery"}
            )
            if artifact_delivery and self.tool_registry is not None:
                retry_ids = tuple(
                    agent_id
                    for agent_id, output in batch_results.items()
                    if self.network.agents[agent_id].spec.role is Role.DEVELOPER
                    and self._software_worker_needs_execution_retry(agent_id, output)
                )
                for recovery_attempt in range(1, 3):
                    if not retry_ids:
                        break
                    retried = await self._run_batch_with_phase(
                        retry_ids,
                        task,
                        upstream,
                        1,
                        (
                            f"这是第{recovery_attempt}次制品执行恢复。门禁没有找到针对你所生成源码的"
                            "成功入口或核心功能验证。"
                            + self._behavior_evidence_recovery_instruction()
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("inspect_artifacts", "run_python"),
                        phase_max_tool_rounds=4,
                        phase_require_behavioral_run=True,
                    )
                    batch_results.update(retried)
                    retry_ids = tuple(
                        agent_id
                        for agent_id in retry_ids
                        if self._software_worker_needs_execution_retry(
                            agent_id,
                            retried[agent_id],
                        )
                    )
            completed.update(batch_results)
            # 从 pending 删除刚刚完成的节点。
            pending.difference_update(ready)

        completed = await self._ensure_implementation_contract(
            task,
            completed,
            round_index=2,
        )
        completed = await self._close_non_manager_artifact_delivery(
            task,
            completed,
            round_index=2,
        )

        sink_ids = {                                    # 汇点是没有任何出边的节点，它们代表 DAG 的最终结果。
            agent_id                                    # 保留没有作为任意边起点出现的 Agent ID。
            for agent_id in self.network.agents
            if not any(source == agent_id for source, _ in self.network.edges)
        }
        # 仅返回排序后的汇点输出，完整中间结果仍保存在 trace 中。
        return {agent_id: completed[agent_id] for agent_id in sorted(sink_ids)}

    async def _run_cyclic(
        self,
        task: str,
        max_rounds: int,
    ) -> dict[str, AgentOutput]:
        """每轮读取上一轮相邻节点结果，避免同一轮内顺序偏差。"""

        previous: dict[str, AgentOutput] = {}
        agent_ids = tuple(self.network.agents)        # 固定 Agent 顺序，保证每轮批处理结构一致。
        for round_index in range(1, max_rounds + 1):
            upstream = {
                agent_id: tuple(
                    previous[source_id]               # 从上一轮结果中读取该上游 Agent 的输出。
                    for source_id in self._incoming_ids(agent_id)
                    if source_id in previous
                )
                for agent_id in agent_ids
            }
            previous = await self._run_batch(         # 同一轮所有节点并发执行，只读取稳定的上一轮快照。
                agent_ids,
                task,
                upstream,
                round_index,
            )
        previous = await self._ensure_implementation_contract(
            task,
            previous,
            round_index=max_rounds + 1,
        )
        previous = await self._close_non_manager_artifact_delivery(
            task,
            previous,
            round_index=max_rounds + 1,
        )
        return previous                               # 达到最大轮次后，最后一轮的全部输出作为最终结果。

    async def _close_non_manager_artifact_delivery(
        self,
        task: str,
        outputs: Mapping[str, AgentOutput],
        *,
        round_index: int,
    ) -> dict[str, AgentOutput]:
        """Bounded formal-artifact closure shared by non-Manager topologies.

        T4 keeps its existing Manager/Integrator workflow.  T1-T3 previously
        stopped immediately after their topology rounds, even when the model
        had produced the right implementation in prose but had missed one
        formal registration, behavioral proof, or JSON report.  This method
        gives the already assigned owners bounded, ordered chances to close
        those exact gaps without changing the topology or inventing work.
        """

        current = dict(outputs)
        if (
            self.tool_registry is None
            or self.network.topology.topology_id in {"T0", "T4"}
            or not set(self.delivery_profiles).intersection(
                {"executable_code", "shared_code_artifact", "software_project_delivery"}
            )
        ):
            return current

        def all_context(agent_id: str) -> tuple[AgentOutput, ...]:
            return tuple(
                output
                for other_id, output in current.items()
                if other_id != agent_id
            )

        def missing_by_owner(kinds: Sequence[str]) -> dict[str, tuple[str, ...]]:
            return {
                agent_id: missing
                for agent_id in self.network.agents
                if (
                    missing := self._missing_owned_formal_ids(
                        agent_id,
                        kinds=kinds,
                    )
                )
            }

        # Preserve dependency order: specialist components, integration source,
        # then fixture.  Each pass names only IDs already assigned by policy.
        registration_stages = (
            ("component source", ("source_code",), True),
            ("remaining source", ("source_code",), False),
            ("verification fixture", ("fixture",), False),
        )
        component_logical_ids = {
            str(item.get("logical_id") or "")
            for item in self.functional_alias_plan.get("logical_deliverables", [])
            if isinstance(item, Mapping)
            and item.get("kind") == "source_code"
            and isinstance(item.get("component_contract"), Mapping)
            and item.get("logical_id")
        }
        for stage_name, kinds, components_only in registration_stages:
            for attempt in range(1, 3):
                missing = missing_by_owner(kinds)
                if components_only:
                    missing = {
                        agent_id: tuple(
                            logical_id
                            for logical_id in logical_ids
                            if logical_id in component_logical_ids
                        )
                        for agent_id, logical_ids in missing.items()
                    }
                elif kinds == ("source_code",):
                    missing = {
                        agent_id: tuple(
                            logical_id
                            for logical_id in logical_ids
                            if logical_id not in component_logical_ids
                        )
                        for agent_id, logical_ids in missing.items()
                    }
                missing = {
                    agent_id: logical_ids
                    for agent_id, logical_ids in missing.items()
                    if logical_ids
                }
                if not missing:
                    break
                repaired = await self._run_batch_with_phase(
                    tuple(sorted(missing)),
                    task,
                    {
                        agent_id: all_context(agent_id)
                        for agent_id in missing
                    },
                    round_index,
                    (
                        f"这是非 Manager 拓扑的第{attempt}次{stage_name}正式收口。"
                        "以下 logical_id 已由当前通用策略分配给各 owner，但尚无有效绑定："
                        f"{json.dumps(missing, ensure_ascii=False, sort_keys=True)}。"
                        "只处理自己名下列出的项目：若正式文件已存在则直接 register_artifact；"
                        "否则按清单契约写入完整、紧凑的正式文件并登记。不得创建 probe、scratch、"
                        "tmp 或平行副本，不得改写其他 Agent 的产物。"
                    ),
                    authoritative_artifact_refresh=True,
                    phase_tool_names=("inspect_artifacts", "write_text_file", "register_artifact"),
                    phase_max_tool_rounds=4,
                    phase_require_owned_formal_writes=True,
                    # Component owners must be allowed to finish their assigned
                    # component before the integration entrypoint exists.  A
                    # fixed Developer can own both a functional component and
                    # primary_source; enabling the primary-first guard here
                    # deadlocks the documented component -> primary -> fixture
                    # dependency order.  Keep the guard for the remaining-source
                    # and fixture stages only.
                    phase_primary_source_first=not components_only,
                )
                current.update(repaired)

        # Evidence is deliberately separated from writing.  It must exercise
        # the current registered version and contain a result oracle.
        for attempt in range(1, 3):
            retry_ids = tuple(
                agent_id
                for agent_id, output in current.items()
                if self._evidence_prerequisites_registered(agent_id)
                and self._software_worker_needs_execution_retry(agent_id, output)
            )
            if not retry_ids:
                break
            verified = await self._run_batch_with_phase(
                retry_ids,
                task,
                {agent_id: all_context(agent_id) for agent_id in retry_ids},
                round_index,
                (
                    f"这是非 Manager 拓扑的第{attempt}次独立执行证据收口。禁止修改文件。"
                    + self._behavior_evidence_recovery_instruction()
                ),
                authoritative_artifact_refresh=True,
                phase_tool_names=("inspect_artifacts", "run_python"),
                phase_max_tool_rounds=4,
                phase_require_behavioral_run=True,
            )
            current.update(verified)

        # Apply the same frozen-contract ledger used by T4.  Non-Manager
        # topologies must not qualify merely because the Tester mentioned every
        # case in prose while exercising only one current-hash behavior.
        contract_case_ids = self._implementation_contract_case_ids()
        (
            contract_acceptance_passed,
            contract_acceptance_missing_ids,
            _,
        ) = self._implementation_contract_acceptance_status()
        contract_tester_ids = tuple(
            agent_id
            for agent_id in self.network.agents
            if self.network.agents[agent_id].spec.role is Role.TESTER
            or str(
                getattr(self, "functional_alias_assignments", {}).get(agent_id, {}).get(
                    "alias_key", ""
                )
            )
            == "testing"
        )
        if (
            contract_case_ids
            and not contract_acceptance_passed
            and contract_acceptance_missing_ids
            and contract_tester_ids
            and self._current_code_artifact_versions()
        ):
            # Each AC gets an independent model call and tool budget.  A bad
            # assertion or a genuine failure in one case cannot starve later
            # cases of their opportunity to execute.
            phase_count = 0
            for case_id in contract_acceptance_missing_ids:
                for case_attempt in range(1, 3):
                    phase_count += 1
                    completed_cases = await self._run_batch_with_phase(
                        contract_tester_ids,
                        task,
                        {
                            agent_id: all_context(agent_id)
                            for agent_id in contract_tester_ids
                        },
                        round_index + phase_count - 1,
                        self._contract_case_execution_instruction(
                            case_id,
                            phase_intro=(
                                "这是非Manager拓扑的冻结实现契约单用例补测。"
                                if case_attempt == 1
                                else "上一独立阶段未形成有效账本，这是测试脚本纠错重试。"
                            ),
                            correction_attempt=case_attempt,
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("run_python",),
                        phase_max_tool_rounds=4,
                        phase_require_behavioral_run=True,
                    )
                    current.update(completed_cases)
                    _, still_missing, _ = (
                        self._implementation_contract_acceptance_status()
                    )
                    if case_id not in still_missing:
                        break

        final_review_ids = tuple(
            agent_id
            for agent_id in self.network.agents
            if str(
                getattr(self, "functional_alias_assignments", {}).get(agent_id, {}).get(
                    "alias_key", ""
                )
            )
            == "code_review"
        )
        if final_review_ids and self._current_code_artifact_versions():
            reviewed = await self._run_batch_with_phase(
                final_review_ids,
                task,
                {agent_id: all_context(agent_id) for agent_id in final_review_ids},
                round_index,
                (
                    "这是非Manager收口的最终只读复审。先inspect_artifacts确认当前全部源码哈希，"
                    "再用read_file核对实现与冻结契约；同时依据程序注入的Tester逐AC当前哈希"
                    "执行账本逐项放行。不得运行或修改源码。缺项或真实缺陷必须BLOCKED；全部"
                    "满足时明确放行并列出契约SHA-256、AC ID和源码SHA-256。"
                ),
                authoritative_artifact_refresh=True,
                phase_tool_names=("inspect_artifacts", "read_file"),
                phase_max_tool_rounds=5,
            )
            current.update(reviewed)

        # Reports come last so they can cite the final bindings and real tests.
        for attempt in range(1, 3):
            missing_reports = missing_by_owner(("json_report",))
            closure_snapshot = (
                self._authoritative_closure_snapshot()
                if getattr(self, "implementation_contract_required", False)
                else {}
            )
            closure_issues = (
                self._current_machine_report_authoritative_closure_issues(
                    closure_snapshot
                )
                if getattr(self, "implementation_contract_required", False)
                else ()
            )
            if not missing_reports and not closure_issues:
                break
            report_agent_ids = (
                tuple(sorted(missing_reports))
                if missing_reports
                else self._logical_deliverable_owner_ids(
                    "machine_readable_report",
                    kind="json_report",
                )
            )
            if not report_agent_ids:
                break
            reports = await self._run_batch_with_phase(
                report_agent_ids,
                task,
                {
                    agent_id: all_context(agent_id)
                    for agent_id in report_agent_ids
                },
                round_index,
                (
                    f"这是第{attempt}次结构化报告正式收口。仍缺少的 owner/logical_id 为："
                    f"{json.dumps(missing_reports, ensure_ascii=False, sort_keys=True)}。"
                    f"上一报告的权威冲突项为：{json.dumps(closure_issues, ensure_ascii=False)}。"
                    "先 inspect_artifacts，依据当前有效绑定和已发生的执行记录生成可解析 JSON；"
                    "不得臆造测试结果。将报告写入正式 .json 路径并用准确 logical_id 登记。"
                    + (
                        "下方程序权威收口快照是最终状态的唯一来源，必须逐字段复制为顶层"
                        "authoritative_closure，并令顶层overall_status逐字等于其中"
                        "expected_overall_status；不得沿用历史正文里的阶段性结论。"
                        f"权威收口快照：{json.dumps(closure_snapshot, ensure_ascii=False, sort_keys=True)}"
                        if closure_snapshot
                        else ""
                    )
                ),
                authoritative_artifact_refresh=True,
                phase_tool_names=("inspect_artifacts", "write_text_file", "register_artifact"),
                phase_max_tool_rounds=4,
                phase_require_owned_formal_writes=True,
            )
            current.update(reports)

        # Refresh only the existing Integrator nodes.  This is a final read-only
        # synthesis over the closed workspace, not a new task or topology edge.
        integrator_ids = tuple(
            agent_id
            for agent_id in self.network.agents
            if self.network.agents[agent_id].spec.role is Role.INTEGRATOR
        )
        if integrator_ids:
            refreshed = await self._run_batch_with_phase(
                integrator_ids,
                task,
                {agent_id: all_context(agent_id) for agent_id in integrator_ids},
                round_index,
                (
                    "正式产物收口已结束。只读 inspect_artifacts 核对最终 logical_id、路径和哈希，"
                    "然后基于真实登记与执行结果更新最终综合结论；不得写文件或声称未发生的验证。"
                ),
                authoritative_artifact_refresh=True,
                phase_tool_names=("inspect_artifacts",),
                phase_max_tool_rounds=1,
            )
            current.update(refreshed)
        return current

    async def _run_manager(
        self,
        task: str,
        max_rounds: int,
    ) -> dict[str, AgentOutput]:
        """Manager 先规划，工作节点并发执行，再由 Manager 汇总。"""

        manager_ids = tuple(
            agent.agent_id                            # 从 Agent 对象读取唯一 ID。
            # agents_by_role 会筛选角色为 Manager 的全部实例。
            for agent in self.network.agents_by_role(Role.MANAGER)
        )
        worker_ids = tuple(
            agent_id
            for agent_id in self.network.agents
            if agent_id not in manager_ids
        )
        # 第 0 轮先让 Manager 理解任务并给出初始分工。
        manager_results = await self._run_batch_with_phase(
            manager_ids,
            task,
            {},
            0,
            (
                "这是初始协调轮，只依据原题和程序预绑定清单建立责任—产物—验收矩阵。"
                "当前尚无工作节点产物，不得调用工具、猜测路径或提前执行验证。"
            ),
            authoritative_artifact_refresh=True,
            phase_tool_names=(),
        )
        worker_results: dict[str, AgentOutput] = {}
        artifact_execution_gate = bool(
            set(self.delivery_profiles)
            & {"executable_code", "shared_code_artifact", "software_project_delivery"}
        )

        for round_index in range(1, max_rounds + 1):
            if (
                artifact_execution_gate
                and round_index == max_rounds
                and self.implementation_contract_required
                and self.implementation_contract is None
            ):
                worker_results = await self._ensure_implementation_contract(
                    task,
                    worker_results,
                    round_index=round_index,
                )
            worker_upstream = {                         # 所有工作节点都接收上一阶段的全部 Manager 指令。
                worker_id: tuple(manager_results.values())
                for worker_id in worker_ids
            }
            if artifact_execution_gate and round_index == max_rounds:
                component_builder_ids = tuple(
                    agent_id
                    for agent_id in worker_ids
                    if self._agent_owns_component_source(agent_id)
                )
                final_verifier_ids = tuple(
                    agent_id
                    for agent_id in worker_ids
                    if self.network.agents[agent_id].spec.role is Role.TESTER
                    or str(
                        self.functional_alias_assignments.get(agent_id, {}).get(
                            "alias_key", ""
                        )
                    ) == "testing"
                )
                final_builder_ids = tuple(
                    agent_id
                    for agent_id in worker_ids
                    if (
                        self.network.agents[agent_id].spec.role is Role.DEVELOPER
                        or str(
                            self.functional_alias_assignments.get(agent_id, {}).get(
                                "alias_key", ""
                            )
                        ) in {"code_generation", "exercise_development"}
                    )
                )
                final_specialist_ids = tuple(
                    agent_id
                    for agent_id in worker_ids
                    if agent_id not in final_verifier_ids
                    and agent_id not in final_builder_ids
                    and agent_id not in component_builder_ids
                )
                worker_results = {}
                if component_builder_ids:
                    component_outputs = await self._run_batch_with_phase(
                        component_builder_ids,
                        task,
                        worker_upstream,
                        round_index,
                        (
                            "这是专业组件正式实现阶段，不是核验阶段。逻辑交付清单已经为你的功能别名"
                            "分配了唯一 source_code 组件；只用 write_text_file/register_artifact 创建或续写"
                            "自己拥有的 logical_id，严格实现清单中的 component_contract，并显式登记。"
                            "实现必须紧凑并遵守 size_budget_chars，不要生成说明性样板、内置大段测试或"
                            "第二套项目；"
                            "不得写 primary_source、不得修改其他组件、不得创建整套项目副本。长源码分块"
                            "append 时每一块都必须携带同一个自有 logical_id，以锁定并持续更新同一路径；"
                            "禁止创建 probe/selftest/scratch/tmp 辅助脚本；evidence_only 项不得登记。"
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("write_text_file", "register_artifact"),
                        phase_max_tool_rounds=4,
                        phase_require_owned_formal_writes=True,
                    )
                    worker_results.update(component_outputs)
                    registered_component_builder_ids = tuple(
                        agent_id
                        for agent_id in component_builder_ids
                        if agent_id not in self._missing_component_owner_ids()
                    )
                    component_context = tuple(
                        [*manager_results.values(), *worker_results.values()]
                    )
                    verified_components = await self._run_batch_with_phase(
                        registered_component_builder_ids,
                        task,
                        {
                            agent_id: component_context
                            for agent_id in component_builder_ids
                        },
                        round_index,
                        (
                            "专业组件写入已经结束，本阶段只验证自己登记的组件，不得写文件。先用 "
                            "inspect_artifacts 找到自己拥有的 logical_id 和当前哈希，再直接用 run_python "
                            "导入组件并调用 component_contract 指定的公开入口；至少确定性检查返回类型、必需字段"
                            "和一个本专业核心行为，且调用前后源码哈希不变。外部验证代码不超过"
                            "3000字符，只建立一个最小夹具，避免长三引号日志。priority 的通用合法范围为"
                            "1-5（1最高）；不得自行缩小。不得测试未登记副本。"
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("inspect_artifacts", "run_python"),
                        phase_max_tool_rounds=4,
                        phase_require_behavioral_run=True,
                    )
                    worker_results.update(verified_components)

                    # Do not ask Developer to integrate a component that has not
                    # been formally registered. Give only the missing owners two
                    # bounded retries before declaring the dependency chain blocked.
                    for component_retry in range(1, 3):
                        missing_component_ids = self._missing_component_owner_ids()
                        if not missing_component_ids:
                            break
                        retry_context = tuple(
                            [*manager_results.values(), *worker_results.values()]
                        )
                        repaired_components = await self._run_batch_with_phase(
                            missing_component_ids,
                            task,
                            {
                                agent_id: retry_context
                                for agent_id in missing_component_ids
                            },
                            round_index,
                            (
                                f"这是第{component_retry}次组件登记补交。程序确认你拥有的必需组件尚未"
                                "形成有效 logical_artifact_binding。立即按 component_contract 把完整实现"
                                "写入正式非临时路径，并用清单中的 logical_id 显式登记；只处理自己的组件，"
                                "不得写主入口或其他组件。"
                            ),
                            authoritative_artifact_refresh=True,
                            phase_tool_names=("write_text_file", "register_artifact"),
                            phase_max_tool_rounds=3,
                            phase_require_owned_formal_writes=True,
                        )
                        worker_results.update(repaired_components)
                        registered_repaired_ids = tuple(
                            agent_id
                            for agent_id in missing_component_ids
                            if agent_id not in self._missing_component_owner_ids()
                        )
                        repaired_context = tuple(
                            [*manager_results.values(), *worker_results.values()]
                        )
                        repaired_verification = await self._run_batch_with_phase(
                            registered_repaired_ids,
                            task,
                            {
                                agent_id: repaired_context
                                for agent_id in missing_component_ids
                            },
                            round_index,
                            (
                                "组件补交写入已经关闭。先 inspect_artifacts 确认自己的 logical_id、路径和"
                                "当前哈希，再直接导入并调用契约入口完成至少一个确定性行为判据；"
                                "代码不超过3000字符，priority 接受1-5（1最高），不得修改文件。"
                            ),
                            authoritative_artifact_refresh=True,
                            phase_tool_names=("inspect_artifacts", "run_python"),
                            phase_max_tool_rounds=3,
                            phase_require_behavioral_run=True,
                        )
                        worker_results.update(repaired_verification)

                integration_context = tuple(
                    [*manager_results.values(), *worker_results.values()]
                )
                integration_builder_ids = (
                    final_builder_ids
                    if not self._missing_component_owner_ids()
                    else ()
                )
                if integration_builder_ids:
                    built_integrations = await self._run_batch_with_phase(
                        integration_builder_ids,
                        task,
                        {
                            agent_id: integration_context
                            for agent_id in integration_builder_ids
                        },
                        round_index,
                        (
                            "这是公共契约与集成入口正式实现阶段。程序已注入 primary_source "
                            "的 depends_on 组件路径、哈希和 public_contract，无需再次清点或读取组件。"
                            "第一次工具调用必须直接创建并登记可导入、可调用的 primary_source；实现必须"
                            "紧凑，优先复用上游已经确认可用的依赖，不要为可选回退重写大型解析器。若需分块，"
                            "必须为最后一次finalize=true预留至少一个工具轮次；宁可缩小非必需功能，也不能"
                            "留下只有辅助函数而没有main/模块守卫的半成品。主入口成功绑定后才创建"
                            " verification_fixture。"
                            "本阶段每次写入都必须携带自己拥有的准确 logical_id，禁止创建 probe、selftest、"
                            "scratch、tmp 等辅助脚本。只创建或修改"
                            "自己拥有的主入口、公共结构和夹具，并显式登记。主入口必须实际加载并调用全部"
                            "依赖组件，统一输入输出和异常隔离；遵守 size_budget_chars，不得复制、内联或"
                            "重写专业组件，也不得生成额外测试脚本。"
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=(
                            "write_text_file",
                            "register_artifact",
                        ),
                        phase_max_tool_rounds=5,
                        phase_require_owned_formal_writes=True,
                        phase_primary_source_first=True,
                    )
                    worker_results.update(built_integrations)
                    # Give missing formal deliverables independent bounded chances.
                    # A rejected/oversized primary source must not consume the only
                    # opportunity to create the fixture on the following pass.
                    for integration_retry in range(1, 3):
                        missing_by_agent = {
                            agent_id: self._missing_owned_formal_ids(agent_id)
                            for agent_id in integration_builder_ids
                        }
                        missing_by_agent = {
                            agent_id: logical_ids
                            for agent_id, logical_ids in missing_by_agent.items()
                            if logical_ids
                        }
                        if not missing_by_agent:
                            break
                        pending_by_agent = {
                            agent_id: self._pending_owned_formal_writes(agent_id)
                            for agent_id in missing_by_agent
                        }
                        pending_by_agent = {
                            agent_id: rows
                            for agent_id, rows in pending_by_agent.items()
                            if rows
                        }
                        registration_context = tuple(
                            [*manager_results.values(), *worker_results.values()]
                        )
                        repaired_registrations = await self._run_batch_with_phase(
                            tuple(missing_by_agent),
                            task,
                            {
                                agent_id: registration_context
                                for agent_id in missing_by_agent
                            },
                            round_index,
                            (
                                f"这是第{integration_retry}次集成产物补交。程序确认下列 owner 仍有正式逻辑ID"
                                "未形成有效绑定："
                                f"{json.dumps(missing_by_agent, ensure_ascii=False, sort_keys=True)}。"
                                "程序同时注入该owner现存的未完成暂存元数据（含真实路径、大小、总行数、"
                                "末尾摘录和合同校验结果）："
                                f"{json.dumps(pending_by_agent, ensure_ascii=False, sort_keys=True)}。"
                                "严格按照清单逐项处理；若已有pending，先用read_file从tail_start_line读取"
                                "暂存末尾并只续写尚缺部分，禁止重新从shebang、编码头、模块说明或imports"
                                "开始。ready_to_finalize=true时第一调用直接对正式path使用空content、"
                                "mode=append、finalize=true完成原子发布；否则用mode=append续写，且必须"
                                "为最后一个finalize=true调用预留轮次。只有明确决定放弃旧暂存且能在本阶段"
                                "完整写完时才显式mode=overwrite。若 primary_source 在清单中，必须首先登记一个"
                                "可导入、可调用且实际加载依赖组件的紧凑主入口，预算不足时优先保住主入口。"
                                "根据上述确定性暂存元数据和紧邻的集成交付记录定位已经写入的内容；"
                                "文件完整时只调用 register_artifact(logical_id, path)，不要重写。只有文件确实"
                                "不存在或不完整时才用 write_text_file 创建或补全，并在最后一次写入中携带"
                                "准确 logical_id。主入口有效后再处理 verification_fixture。不得修改已经有效"
                                "绑定的组件或主入口，不得创建平行副本或辅助探针。"
                            ),
                            authoritative_artifact_refresh=True,
                            phase_tool_names=(
                                "read_file",
                                "register_artifact",
                                "write_text_file",
                            ),
                            phase_max_tool_rounds=8,
                            phase_require_owned_formal_writes=True,
                            phase_primary_source_first=True,
                        )
                        worker_results.update(repaired_registrations)
                if integration_builder_ids:
                    builder_context = tuple(
                        [*manager_results.values(), *worker_results.values()]
                    )
                    registered_integration_builder_ids = tuple(
                        agent_id
                        for agent_id in integration_builder_ids
                        if not (
                            set(self._missing_owned_formal_ids(agent_id))
                            & set(self._owned_source_logical_ids(agent_id))
                        )
                    )
                    verified_builders = await self._run_batch_with_phase(
                        registered_integration_builder_ids,
                        task,
                        {
                            agent_id: builder_context
                            for agent_id in registered_integration_builder_ids
                        },
                        round_index,
                        (
                            "集成写入阶段已经结束，本阶段只验证，不再写文件。先 inspect_artifacts 确认主入口"
                            "及其 depends_on 组件均已登记，再直接用 run_python 调用主入口执行一次集成行为"
                            "判据。必须检查返回状态、可解析JSON、全部依赖组件确实产生结果及至少一个题目核心"
                            "行为；验证代码不超过3000字符，priority 合法范围为1-5（1最高）；"
                            "不得测试未登记候选源码，所有源码哈希在调用前后必须相同。"
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("inspect_artifacts", "run_python"),
                        phase_max_tool_rounds=3,
                        phase_require_behavioral_run=True,
                    )
                    worker_results.update(verified_builders)
                if final_specialist_ids:
                    stable_versions = self._current_code_artifact_versions()
                    specialist_context = tuple(
                        [*manager_results.values(), *worker_results.values()]
                    )
                    specialized = await self._run_batch_with_phase(
                        final_specialist_ids,
                        task,
                        {
                            agent_id: specialist_context
                            for agent_id in final_specialist_ids
                        },
                        round_index,
                        (
                            "这是最终工作轮的专业核验阶段。Developer 已结束正式源码写入并登记逻辑产物。"
                            "先调用 inspect_artifacts，从 logical_artifact_bindings 取得登记源码的路径和"
                            "当前哈希，只对该版本完成你的专业诊断或审查。除非逻辑交付清单明确把某个"
                            "正式产物分配给你，否则不得修改已登记源码，也不得把自测文件登记为正式产物。"
                            + self._behavior_evidence_recovery_instruction()
                            + f"\n阶段开始登记源码版本：{json.dumps(stable_versions, ensure_ascii=False, sort_keys=True)}"
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("inspect_artifacts", "read_file", "run_python"),
                        phase_max_tool_rounds=2,
                    )
                    worker_results.update(specialized)
                if final_verifier_ids and self._bound_source_paths(("primary_source",)):
                    stable_versions = self._current_code_artifact_versions()
                    verifier_context = tuple(
                        [*manager_results.values(), *worker_results.values()]
                    )
                    verified = await self._run_batch_with_phase(
                        final_verifier_ids,
                        task,
                        {
                            agent_id: verifier_context
                            for agent_id in final_verifier_ids
                        },
                        round_index,
                        (
                            "这是最终工作轮的稳定版本验证阶段。所有实现角色已经结束本轮写入。"
                            "必须先调用 inspect_artifacts，并只测试下列程序实时注入的当前哈希。"
                            "验证代码必须直接引用并执行 logical_id=primary_source 的登记路径；若你还拥有"
                            "专业组件，再分别直接引用该组件路径。每个目标只做一次带确定性行为判据的测试，"
                            "不得反复读取源码、创建替代项目或只测试自己的组件；"
                            "历史消息中的任何其他哈希均已失效。完成实际核心行为检查后报告哈希和结果。"
                            "Tester 不得修改交付源码；行为判据失败时只记录事实和缺陷。"
                            + self._behavior_evidence_recovery_instruction()
                            + f"\n阶段开始源码版本：{json.dumps(stable_versions, ensure_ascii=False, sort_keys=True)}"
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("inspect_artifacts", "read_file", "run_python"),
                        phase_max_tool_rounds=3,
                        phase_require_behavioral_run=True,
                    )
                    worker_results.update(verified)
            else:
                modular_preparation = any(
                    isinstance(item, Mapping)
                    and isinstance(item.get("component_contract"), Mapping)
                    for item in self.functional_alias_plan.get(
                        "logical_deliverables", []
                    )
                )
                if modular_preparation:
                    worker_results = await self._run_batch_with_phase(
                        worker_ids,
                        task,
                        worker_upstream,
                        round_index,
                        (
                            "这是模块化交付的准备轮，只提交本角色的紧凑接口约束、风险和验收条件。"
                            "不得调用工具、写文件、创建候选实现或运行探针；程序会在最终工作轮按 owner "
                            "依次开放组件写入、集成和验证工具。"
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=(),
                    )
                else:
                    worker_results = await self._run_batch(
                        worker_ids,
                        task,
                        worker_upstream,
                        round_index,
                    )
            if artifact_execution_gate and round_index == max_rounds:
                for recovery_attempt in range(1, 3):
                    retry_ids = tuple(
                        agent_id
                        for agent_id, output in worker_results.items()
                        if self._evidence_prerequisites_registered(agent_id)
                        and self._software_worker_needs_execution_retry(agent_id, output)
                    )
                    if not retry_ids:
                        break
                    proof_context = tuple(
                        [*manager_results.values(), *worker_results.values()]
                    )
                    proof_outputs = await self._run_batch_with_phase(
                        retry_ids,
                        task,
                        {
                            agent_id: tuple(
                                output
                                for output in proof_context
                                if output.agent_id != agent_id
                            )
                            for agent_id in retry_ids
                        },
                        round_index,
                        (
                            f"这是第{recovery_attempt}次证据专用恢复，禁止修改任何正式文件。"
                            "程序已经注入自己拥有的 source_code 和 primary_source 当前路径；直接调用"
                            "公开入口并使用确定性行为判据检查真实返回结构和至少"
                            "一个核心行为。Tester必须明确执行 primary_source；专业组件 owner 必须明确执行"
                            "自己的组件。验证代码不超过3000字符，只使用一个最小夹具，priority 接受1-5"
                            "（1最高）。不要读取整份源码，不要创建测试脚本，不要只打印或检查源码文字。"
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("run_python",),
                        phase_max_tool_rounds=2,
                        phase_require_behavioral_run=True,
                    )
                    worker_results.update(proof_outputs)
                    retry_ids = tuple(
                        agent_id
                        for agent_id in retry_ids
                        if self._software_worker_needs_execution_retry(
                            agent_id,
                            worker_results[agent_id],
                        )
                    )
                    if not retry_ids:
                        break
                    verifier_ids = tuple(
                        agent_id
                        for agent_id in retry_ids
                        if self.network.agents[agent_id].spec.role is Role.TESTER
                        or str(
                            self.functional_alias_assignments.get(agent_id, {}).get(
                                "alias_key", ""
                            )
                        ) == "testing"
                    )
                    builder_ids = tuple(
                        agent_id
                        for agent_id in retry_ids
                        if self._owned_source_logical_ids(agent_id)
                        and (
                            self.network.agents[agent_id].spec.role is not Role.TESTER
                            or self._agent_owns_component_source(agent_id)
                        )
                        and self._output_has_failed_python_execution(
                            worker_results[agent_id]
                        )
                    )
                    specialist_ids: tuple[str, ...] = ()
                    # Recovery is deliberately ordered. A verifier may only test the
                    # stable workspace produced by the preceding builder phase; it
                    # must not race a Developer that is still revising the artifact.
                    if builder_ids:
                        versions_before_builder = self._current_code_artifact_versions()
                        repair_inspection_upstream = {
                            # Include the builder's own immediately preceding failed
                            # assertion.  Authoritative phases clear chat history, so
                            # omitting it would force another blind source survey.
                            agent_id: tuple(
                                [*manager_results.values(), *worker_results.values()]
                            )
                            for agent_id in builder_ids
                        }
                        repair_inspections = await self._run_batch_with_phase(
                            builder_ids,
                            task,
                            repair_inspection_upstream,
                            round_index,
                            (
                                f"这是第{recovery_attempt}次软件修订的定向读取阶段。只允许读取一次自己"
                                "拥有且被紧邻失败判据指向的正式源码；不得遍历或读取其他组件。读取后立即"
                                "给出需要改写的最小范围，下一阶段会单独开放写入工具。"
                            ),
                            authoritative_artifact_refresh=True,
                            phase_tool_names=("read_file",),
                            phase_max_tool_rounds=1,
                        )
                        worker_results.update(repair_inspections)
                        builder_upstream = {
                            agent_id: tuple(
                                [*manager_results.values(), *worker_results.values()]
                            )
                            for agent_id in builder_ids
                        }
                        rebuilt = await self._run_batch_with_phase(
                            builder_ids,
                            task,
                            builder_upstream,
                            round_index,
                            (
                                f"这是第{recovery_attempt}次软件交付修订恢复。证据门禁未检测到"
                                "当前文件哈希对应的成功核心行为检查。旧版本成功记录不会用于新版本。"
                                "只允许修复逻辑清单中 owner 与你匹配的 source_code；专业组件必须保持"
                                "component_contract，集成入口必须保持 depends_on 组件调用。"
                                "固定角色为 Tester 但同时拥有专业组件功能别名时，只可修复该自有组件，"
                                "不得修改 primary_source 或其他 Agent 的源码。"
                                "定向读取阶段已经结束，本阶段不再允许读文件。如果自己负责的源码尚不完整，"
                                "若失败只指向一个函数、返回类型或局部契约，第一次写入必须使用 "
                                "replace_artifact_text 对精确旧文本做最小修复，禁止优先整文件重写。只有缺陷"
                                "确实跨越多处且无法精确替换时，才可用 write_text_file 在已锁定路径覆盖；"
                                "覆盖前必须确保完整内容不超过逻辑清单的 size_budget_chars 并携带 logical_id。"
                                "本阶段只负责写入和显式登记；程序会在紧随其后的独立阶段提供验证工具。"
                            ),
                            authoritative_artifact_refresh=True,
                            phase_tool_names=(
                                "write_text_file",
                                "replace_artifact_text",
                                "register_artifact",
                            ),
                            phase_max_tool_rounds=3,
                            phase_require_owned_formal_writes=True,
                        )
                        worker_results.update(rebuilt)
                        recovery_verify_context = tuple(
                            [*manager_results.values(), *worker_results.values()]
                        )
                        rebuilt_verification = await self._run_batch_with_phase(
                            builder_ids,
                            task,
                            {
                                agent_id: recovery_verify_context
                                for agent_id in builder_ids
                            },
                            round_index,
                            (
                                f"这是第{recovery_attempt}次修订后的独立验证阶段。写入工具已经关闭。"
                                "先 inspect_artifacts 确认显式登记的源码路径和当前哈希，再直接用 run_python "
                                "调用自己拥有组件的契约入口，或调用自己拥有的集成入口执行核心行为判据。"
                                "必须检查返回状态、结构化输出和至少一个核心行为；验证代码不超过3000字符；"
                                "不得测试未登记候选文件，不得写入或修改正式产物。"
                            ),
                            authoritative_artifact_refresh=True,
                            phase_tool_names=(
                                "inspect_artifacts",
                                "run_python",
                            ),
                            phase_max_tool_rounds=3,
                            phase_require_behavioral_run=True,
                        )
                        worker_results.update(rebuilt_verification)
                        versions_after_builder = self._current_code_artifact_versions()
                    else:
                        versions_before_builder = self._current_code_artifact_versions()
                        versions_after_builder = versions_before_builder

                    if specialist_ids:
                        specialist_context = tuple(
                            [*manager_results.values(), *worker_results.values()]
                        )
                        specialized = await self._run_batch_with_phase(
                            specialist_ids,
                            task,
                            {
                                agent_id: tuple(
                                    output
                                    for output in specialist_context
                                    if output.agent_id != agent_id
                                )
                                for agent_id in specialist_ids
                            },
                            round_index,
                            (
                                f"这是第{recovery_attempt}次软件交付修订恢复中的最终登记版本专业核验。"
                                "Developer 修订与登记已结束；从 inspect_artifacts 的 "
                                "logical_artifact_bindings 读取唯一正式源码并验证当前哈希。"
                                "不得修改已登记源码，不得用临时探针代替正式源码。"
                                + self._behavior_evidence_recovery_instruction()
                                + f"\n本次登记源码版本：{json.dumps(versions_after_builder, ensure_ascii=False, sort_keys=True)}"
                            ),
                            authoritative_artifact_refresh=True,
                        )
                        worker_results.update(specialized)

                    verifier_ids = tuple(
                        agent_id
                        for agent_id, output in worker_results.items()
                        if (
                            self.network.agents[agent_id].spec.role is Role.TESTER
                            or str(
                                self.functional_alias_assignments.get(agent_id, {}).get(
                                    "alias_key", ""
                                )
                            ) == "testing"
                        )
                        and (
                            self._versions_changed(
                                versions_before_builder,
                                versions_after_builder,
                            )
                        )
                    )
                    if verifier_ids:
                        verifier_upstream = {
                            agent_id: tuple(
                                [
                                    *manager_results.values(),
                                    *(
                                        output
                                        for other_id, output in worker_results.items()
                                        if other_id != agent_id
                                    ),
                                ]
                            )
                            for agent_id in verifier_ids
                        }
                        retested = await self._run_batch_with_phase(
                            verifier_ids,
                            task,
                            verifier_upstream,
                            round_index,
                            (
                                f"这是第{recovery_attempt}次最终版本独立复测。Developer修订阶段已结束。"
                                "程序已经注入当前文件路径、artifact_id 与 SHA-256；直接执行该确切版本"
                                "的入口或核心行为判据。必须报告所测哈希和真实结果；"
                                "不得复用旧版本测试、预期输出或Developer自述。"
                                "Tester 不得修改交付源码；行为判据失败时只记录事实和缺陷。"
                                + self._behavior_evidence_recovery_instruction()
                                + f"\n本次唯一有效源码版本：{json.dumps(versions_after_builder, ensure_ascii=False, sort_keys=True)}"
                            ),
                            authoritative_artifact_refresh=True,
                            phase_tool_names=("run_python",),
                            phase_max_tool_rounds=3,
                            phase_require_behavioral_run=True,
                        )
                        worker_results.update(retested)

                # If independent verification already covers the current hash but
                # the software owner still lacks its own deterministic evidence,
                # grant one final proof-only call. This call uses a fresh context
                # and explicitly forbids changing delivery source merely to add a
                # self-test entry point. Any source change invalidates the Tester
                # evidence and therefore triggers one more independent retest.
                proof_only_ids = tuple(
                    agent_id
                    for agent_id, output in worker_results.items()
                    if self.network.agents[agent_id].spec.role is Role.DEVELOPER
                    and self._evidence_prerequisites_registered(agent_id)
                    and self._software_worker_needs_execution_retry(agent_id, output)
                )
                if proof_only_ids:
                    versions_before_proof = self._current_code_artifact_versions()
                    proof_context = tuple(
                        [*manager_results.values(), *worker_results.values()]
                    )
                    proof_outputs = await self._run_batch_with_phase(
                        proof_only_ids,
                        task,
                        {
                            agent_id: tuple(
                                output
                                for output in proof_context
                                if output.agent_id != agent_id
                            )
                            for agent_id in proof_only_ids
                        },
                        round_index,
                        (
                            "这是最后一次仅修复执行证据的机会。不得修改交付源码、不得添加 run_selftest、"
                            "不得做源码文字匹配；直接对当前公开入口运行最小外部行为判据。"
                            + self._behavior_evidence_recovery_instruction()
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("run_python",),
                        phase_max_tool_rounds=3,
                        phase_require_behavioral_run=True,
                    )
                    worker_results.update(proof_outputs)
                    versions_after_proof = self._current_code_artifact_versions()
                    if self._versions_changed(
                        versions_before_proof,
                        versions_after_proof,
                    ):
                        final_retester_ids = tuple(
                            agent_id
                            for agent_id in worker_results
                            if self.network.agents[agent_id].spec.role is Role.TESTER
                            or str(
                                self.functional_alias_assignments.get(agent_id, {}).get(
                                    "alias_key", ""
                                )
                            ) == "testing"
                        )
                        if final_retester_ids:
                            final_context = tuple(
                                [*manager_results.values(), *worker_results.values()]
                            )
                            final_retests = await self._run_batch_with_phase(
                                final_retester_ids,
                                task,
                                {
                                    agent_id: tuple(
                                        output
                                        for output in final_context
                                        if output.agent_id != agent_id
                                    )
                                    for agent_id in final_retester_ids
                                },
                                round_index,
                                (
                                    "Developer 在证据专用阶段仍改变了源码，因此此前复测自动失效。"
                                    "必须对下面的新哈希重新执行独立行为判据；不得复用旧结果。"
                                    "Tester 不得修改交付源码；行为判据失败时只记录事实和缺陷。"
                                    + self._behavior_evidence_recovery_instruction()
                                    + f"\n唯一有效源码版本：{json.dumps(versions_after_proof, ensure_ascii=False, sort_keys=True)}"
                                ),
                                authoritative_artifact_refresh=True,
                                phase_tool_names=("run_python",),
                                phase_max_tool_rounds=3,
                                phase_require_behavioral_run=True,
                            )
                            worker_results.update(final_retests)
            manager_upstream = {                        # 每个 Manager 都接收本轮全部工作节点的结果。
                manager_id: tuple(worker_results.values())
                for manager_id in manager_ids
            }
            manager_results = await self._run_batch_with_phase(  # Manager 根据工作结果进行本轮汇总或下一轮分派。
                manager_ids,
                task,
                manager_upstream,
                round_index,
                (
                    "这是协调与缺陷路由轮。最多检查一次正式逻辑绑定，只输出覆盖矩阵、责任 owner、"
                    "尚缺证据和下一步关闭条件；不得运行程序、读取整份源码或创建报告。最终执行与"
                    "JSON报告登记由后续程序收口阶段完成。"
                ),
                authoritative_artifact_refresh=True,
                phase_tool_names=("inspect_artifacts",),
                phase_max_tool_rounds=1,
            )
        # Text deliverables can fail without any artifact error (for example a
        # Planner emits a tool-call intention even though it has no tools). Give
        # the same bound Agent a fresh, explicit chance to deliver; roles and
        # topology remain unchanged and Manager is not allowed to substitute.
        alias_recovery_performed = False
        for alias_recovery_attempt in range(1, 3):
            missing_alias_agent_ids = tuple(
                agent_id
                for agent_id in self._missing_functional_alias_agent_ids()
                if agent_id in worker_ids
                and str(
                    self.functional_alias_assignments.get(agent_id, {}).get(
                        "alias_key", ""
                    )
                )
                == "requirements_analysis"
            )
            if not missing_alias_agent_ids:
                break
            alias_recovery_performed = True
            recovery_upstream = {
                agent_id: tuple(
                    [
                        *manager_results.values(),
                        *(
                            output
                            for other_id, output in worker_results.items()
                            if other_id != agent_id
                        ),
                    ]
                )
                for agent_id in missing_alias_agent_ids
            }
            recovered_aliases = await self._run_batch_with_phase(
                missing_alias_agent_ids,
                task,
                recovery_upstream,
                max_rounds + alias_recovery_attempt,
                (
                    f"这是第{alias_recovery_attempt}次功能别名正文补交。此前输出未形成可直接整合的实际产物。"
                    "不要输出计划、工具调用标记或稍后处理承诺；立即在本次回复中完整交付你的别名产物。"
                    "若别名是需求分析，必须给出自包含规格，明确输入、输出、处理/错误规则、边界条件和"
                    "可判定验收标准；无需读取工作区、无需调用工具、无需创建文件或提供哈希。"
                ),
                authoritative_artifact_refresh=True,
            )
            worker_results.update(recovered_aliases)

        if alias_recovery_performed:
            manager_results = await self._run_batch_with_phase(
                manager_ids,
                task,
                {
                    manager_id: tuple(worker_results.values())
                    for manager_id in manager_ids
                },
                max_rounds + 3,
                (
                    "功能别名补交阶段已经结束。只按绑定Agent本次实际交付的正文更新覆盖矩阵并完成整合；"
                    "不得用旧的缺失判断覆盖新产物，也不得由Manager替绑定Agent补写。"
                ),
            )

        # Restore the last fully verified source before Manager's deterministic
        # entrypoint/report closure.  This keeps the report, final bindings and
        # old hash-bound evidence aligned to the same exact bytes.
        self._restore_unverified_source_rewrites()
        closure_round_offset = 3 if alias_recovery_performed else 0

        # The frozen contract is executable state, not merely prose.  Before
        # final review, deterministically compare the current-source Tester
        # ledger with every acceptance case and route all missing cases back to
        # the already-bound Tester in one bounded batch.  The tool budget grows
        # with the number of missing cases so a nine-case contract cannot be
        # silently truncated by a fixed six-call phase.
        contract_case_ids = self._implementation_contract_case_ids()
        (
            contract_acceptance_passed,
            contract_acceptance_missing_ids,
            _,
        ) = self._implementation_contract_acceptance_status()
        contract_tester_ids = tuple(
            agent_id
            for agent_id in worker_results
            if self.network.agents[agent_id].spec.role is Role.TESTER
            or str(
                self.functional_alias_assignments.get(agent_id, {}).get(
                    "alias_key", ""
                )
            )
            == "testing"
        )
        contract_acceptance_completion_performed = False
        if (
            contract_case_ids
            and not contract_acceptance_passed
            and contract_acceptance_missing_ids
            and contract_tester_ids
            and self._current_code_artifact_versions()
        ):
            contract_acceptance_completion_performed = True
            acceptance_phase_count = 0
            for case_id in contract_acceptance_missing_ids:
                for case_attempt in range(1, 3):
                    acceptance_phase_count += 1
                    completion_context = tuple(
                        [*manager_results.values(), *worker_results.values()]
                    )
                    acceptance_completions = await self._run_batch_with_phase(
                        contract_tester_ids,
                        task,
                        {
                            agent_id: tuple(
                                output
                                for output in completion_context
                                if output.agent_id != agent_id
                            )
                            for agent_id in contract_tester_ids
                        },
                        max_rounds + closure_round_offset + acceptance_phase_count,
                        self._contract_case_execution_instruction(
                            case_id,
                            phase_intro=(
                                "这是统一实现契约的单用例缺项补测。"
                                if case_attempt == 1
                                else "上一独立阶段未形成有效账本，这是测试脚本纠错重试。"
                            ),
                            correction_attempt=case_attempt,
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("run_python",),
                        phase_max_tool_rounds=4,
                        phase_require_behavioral_run=True,
                    )
                    worker_results.update(acceptance_completions)
                    _, still_missing, _ = (
                        self._implementation_contract_acceptance_status()
                    )
                    if case_id not in still_missing:
                        break
            closure_round_offset += acceptance_phase_count

        # Developer recovery and checkpoint restoration can both change the
        # authoritative source after the ordinary Reviewer round.  A review of
        # an older hash must never qualify the final delivery, so let the same
        # globally bound code-review Agent perform one read-only review after
        # the source bytes have been frozen.  This is a closure phase of the
        # existing task, not a new subtask or a topology/role change.
        final_review_ids = tuple(
            agent_id
            for agent_id in worker_results
            if str(
                self.functional_alias_assignments.get(agent_id, {}).get(
                    "alias_key", ""
                )
            )
            == "code_review"
        )
        final_review_versions = self._current_code_artifact_versions()
        final_review_round_offset = 0
        source_changed_during_final_remediation = False
        if final_review_ids and final_review_versions:
            final_review_round_offset = 1
            final_review_context = tuple(
                [*manager_results.values(), *worker_results.values()]
            )
            final_reviews = await self._run_batch_with_phase(
                final_review_ids,
                task,
                {
                    agent_id: tuple(
                        output
                        for output in final_review_context
                        if output.agent_id != agent_id
                    )
                    for agent_id in final_review_ids
                },
                max_rounds + closure_round_offset + 1,
                (
                    "这是源码冻结后的最终只读代码审查。此前任何旧哈希审查均已失效。"
                    "必须先用 inspect_artifacts 核对下面列出的全部当前源码路径和SHA-256，"
                    "再用 read_file 阅读足以判断公开契约、关键逻辑和已知缺陷的当前源码。"
                    "不得写文件、不得修改源码、不得代替Tester运行测试，也不得仅复述上游结论。"
                    "最终明确给出放行或BLOCKED结论；发现真实阻断缺陷时必须如实BLOCKED，"
                    "没有阻断缺陷时必须明确放行并列出实际审查的当前哈希。"
                    f"\n本次唯一有效源码版本：{json.dumps(final_review_versions, ensure_ascii=False, sort_keys=True)}"
                ),
                authoritative_artifact_refresh=True,
                phase_tool_names=("inspect_artifacts", "read_file"),
                phase_max_tool_rounds=5,
            )
            worker_results.update(final_reviews)

            # A truthful final review may discover a defect that no earlier
            # phase could see on the ultimately frozen bytes.  Do not leave
            # that review as an unactionable last step: allow exactly one
            # bounded remediation cycle using the already-bound Developer,
            # Tester and Reviewer.  This preserves the T4 graph and roles while
            # turning review -> repair -> retest -> rereview into a real
            # closure rather than repeatedly generating a known-blocked report.
            _, acceptance_missing, _ = (
                self._implementation_contract_acceptance_status()
            )
            review_blocked = self._final_review_requires_remediation(
                final_reviews,
                final_review_ids,
            )
            remediation_ids = self._logical_deliverable_owner_ids(
                "primary_source",
                kind="source_code",
            )
            if review_blocked and remediation_ids:
                versions_before_remediation = dict(final_review_versions)
                remediation_context = tuple(
                    [*manager_results.values(), *worker_results.values()]
                )
                remediation_reads = await self._run_batch_with_phase(
                    remediation_ids,
                    task,
                    {
                        agent_id: tuple(
                            output
                            for output in remediation_context
                            if output.agent_id != agent_id
                        )
                        for agent_id in remediation_ids
                    },
                    max_rounds + closure_round_offset + 2,
                    (
                        "冻结哈希终审或确定性Tester逐AC账本已经阻断交付。这是唯一一次最终修复的"
                        "定向读取阶段。先用inspect_artifacts确认终审哈希，再只读取终审编号指向的"
                        "当前源码区段；read_file返回的total_lines/eof是确定性文件边界，eof=true表示"
                        "文件确实结束，不得创建探针文件重复确认。不得遍历无关文件、不得写文件。"
                        f"当前账本仍缺失或失败的AC：{json.dumps(list(acceptance_missing), ensure_ascii=False)}。"
                        "下一阶段将单独开放修改工具。"
                    ),
                    authoritative_artifact_refresh=True,
                    phase_tool_names=("inspect_artifacts", "read_file"),
                    phase_max_tool_rounds=3,
                )
                worker_results.update(remediation_reads)
                remediation_context = tuple(
                    [*manager_results.values(), *worker_results.values()]
                )
                remediated = await self._run_batch_with_phase(
                    remediation_ids,
                    task,
                    {
                        agent_id: tuple(
                            output
                            for output in remediation_context
                            if output.agent_id != agent_id
                        )
                        for agent_id in remediation_ids
                    },
                    max_rounds + closure_round_offset + 3,
                    (
                        "这是冻结哈希终审后的唯一修复阶段。只修复Reviewer最终报告中有源码证据的"
                        "BLOCKED项，并保持当前公开接口、已有正确行为和固定正式路径。可以先用"
                        "inspect_artifacts确认当前绑定，并用read_file只读取Reviewer编号明确指向的"
                        "当前源码区段，以取得逐字精确且唯一的替换锚点；不得用猜测字符串或空替换"
                        "探测源码。取得精确上下文后优先使用"
                        "replace_artifact_text做精确局部修改；确实无法局部替换时才完整覆盖"
                        "primary_source。长源码必须按每块不超过5000字符调用write_text_file，每块重复"
                        "同一path和logical_id，mode保持auto，未完成块finalize=false，最后一块"
                        "finalize=true；工具会隔离暂存并在完整校验后原子替换已绑定版本。不得改写题意、"
                        "测试标准或其他角色产物，不得创建源码副本、读取探针或借用机器报告路径。"
                        "完成后核对同一logical_id的新绑定；本阶段不运行测试。Reviewer列出多个"
                        "阻断项时先修复所有优先级1-2且能由当前源码定位的项目，不要只修第一项。"
                    ),
                    authoritative_artifact_refresh=True,
                    phase_tool_names=(
                        "inspect_artifacts",
                        "read_file",
                        "replace_artifact_text",
                        "write_text_file",
                        "register_artifact",
                    ),
                    phase_max_tool_rounds=10,
                    phase_require_owned_formal_writes=True,
                    phase_primary_source_first=True,
                )
                worker_results.update(remediated)
                versions_after_remediation = self._current_code_artifact_versions()
                source_was_revised = self._versions_changed(
                    versions_before_remediation,
                    versions_after_remediation,
                )
                if source_was_revised:
                    verification_context = tuple(
                        [*manager_results.values(), *worker_results.values()]
                    )
                    owner_verification = await self._run_batch_with_phase(
                        remediation_ids,
                        task,
                        {
                            agent_id: tuple(
                                output
                                for output in verification_context
                                if output.agent_id != agent_id
                            )
                            for agent_id in remediation_ids
                        },
                        max_rounds + closure_round_offset + 4,
                        (
                            "最终修复写入已经关闭。先inspect_artifacts确认新哈希，再直接import该"
                            "正式源码并执行Reviewer阻断项对应的最小业务回归判据；必须自动判定失败，"
                            "不得使用--help、源码文本搜索或仅打印结果代替行为验证，不得再修改源码。"
                            "每次run_python只验证一个最小业务场景，代码必须少于3000字符；需要验证"
                            "多个场景时分成多次独立调用，不得把整套测试塞进一次调用。"
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("inspect_artifacts", "run_python"),
                        phase_max_tool_rounds=5,
                        phase_require_behavioral_run=True,
                    )
                    worker_results.update(owner_verification)

                # Retest missing ACs even when Developer correctly concludes
                # that the source needs no rewrite.  A previous failure may be
                # a Tester oracle/path mistake (for example an expectation not
                # present in the referenced decision, or a fixture outside the
                # writable output directory).  Restricting this branch to a
                # changed source would strand those correctable test failures.
                final_tester_ids = tuple(
                    agent_id
                    for agent_id in worker_results
                    if self.network.agents[agent_id].spec.role is Role.TESTER
                    or str(
                        self.functional_alias_assignments.get(agent_id, {}).get(
                            "alias_key", ""
                        )
                    )
                    == "testing"
                )
                if final_tester_ids:
                    _, ledger_missing_ids, _ = (
                        self._implementation_contract_acceptance_status()
                    )
                    retest_case_ids = self._contract_retest_case_ids_after_remediation(
                        ledger_missing_ids,
                        source_was_revised=source_was_revised,
                    )
                    retest_phase_count = 0
                    for case_id in retest_case_ids:
                        for case_attempt in range(1, 3):
                            retest_phase_count += 1
                            tester_context = tuple(
                                [*manager_results.values(), *worker_results.values()]
                            )
                            final_tests = await self._run_batch_with_phase(
                                final_tester_ids,
                                task,
                                {
                                    agent_id: tuple(
                                        output
                                        for output in tester_context
                                        if output.agent_id != agent_id
                                    )
                                    for agent_id in final_tester_ids
                                },
                                max_rounds
                                + closure_round_offset
                                + 4
                                + retest_phase_count,
                                self._contract_case_execution_instruction(
                                    case_id,
                                    phase_intro=(
                                        "这是终审修复后的单用例最终复测。"
                                        if case_attempt == 1
                                        else (
                                            "上一独立复测阶段仍未形成有效账本；这是最后一次"
                                            "测试脚本纠错重试。"
                                        )
                                    ),
                                    correction_attempt=case_attempt,
                                ),
                                authoritative_artifact_refresh=True,
                                phase_tool_names=("run_python",),
                                phase_max_tool_rounds=4,
                                phase_require_behavioral_run=True,
                            )
                            worker_results.update(final_tests)
                            _, still_missing, _ = (
                                self._implementation_contract_acceptance_status()
                            )
                            if case_id not in still_missing:
                                break
                else:
                    retest_phase_count = 0

                # Failed or incomplete evidence must not strand an unverified
                # rewrite as the final source.  Restore first, then make the
                # Reviewer bind its last verdict to whichever bytes are truly
                # authoritative after the evidence gate.
                self._restore_unverified_source_rewrites()
                rereview_versions = self._current_code_artifact_versions()
                rereview_context = tuple(
                    [*manager_results.values(), *worker_results.values()]
                )
                rereviews = await self._run_batch_with_phase(
                    final_review_ids,
                    task,
                    {
                        agent_id: tuple(
                            output
                            for output in rereview_context
                            if output.agent_id != agent_id
                        )
                        for agent_id in final_review_ids
                    },
                    max_rounds + closure_round_offset + 5 + retest_phase_count,
                    (
                        "这是唯一一次终审修复闭环后的只读复审。必须先inspect_artifacts确认下面"
                        "最终权威哈希，再用read_file核对原BLOCKED项及其相邻逻辑；同时核对Developer"
                        "与Tester是否真的在同一哈希上留下行为证据。不得修改或运行源码。逐项给出"
                        "原阻断编号的closed/open状态，并明确最终放行或BLOCKED；不能因发生过修复就"
                        "默认放行，也不能沿用旧哈希结论。"
                        f"\n本次唯一有效源码版本：{json.dumps(rereview_versions, ensure_ascii=False, sort_keys=True)}"
                    ),
                    authoritative_artifact_refresh=True,
                    phase_tool_names=("inspect_artifacts", "read_file"),
                    phase_max_tool_rounds=5,
                )
                worker_results.update(rereviews)
                final_review_round_offset = 5 + retest_phase_count
                source_changed_during_final_remediation = self._versions_changed(
                    versions_before_remediation,
                    rereview_versions,
                )

        preclosure_missing_ids = self._missing_preclosure_registration_ids()
        deterministic_verifier_available = (
            artifact_execution_gate
            and self._registered_entrypoint_verifier_available()
        )
        if (
            deterministic_verifier_available
            and not preclosure_missing_ids
        ):
            closure_upstream = {
                manager_id: tuple(worker_results.values())
                for manager_id in manager_ids
            }
            closure_versions = self._current_code_artifact_versions()
            manager_results = await self._run_batch_with_phase(
                manager_ids,
                task,
                closure_upstream,
                max_rounds + closure_round_offset + final_review_round_offset + 1,
                (
                    "这是最终收口的确定性执行阶段，不是新任务。不得自行编写Python、列目录、读取源码、"
                    "导入探测或计算哈希。程序已经根据正式绑定和冻结公共契约生成验证器；只调用一次 "
                    "verify_registered_entrypoint(logical_id='primary_source', "
                    "fixture_logical_id='verification_fixture')。该工具会实际调用 diagnose(project_dir, "
                    "error_log)，并自动断言list[dict]、字段、至少三类组件结果、无组件集成失败、"
                    "priority 1-5与目录只读性。"
                    "如工具失败，如实报告结构化错误并停止；不得用其他探针消耗剩余轮次。"
                    f"\n本次唯一有效源码版本：{json.dumps(closure_versions, ensure_ascii=False, sort_keys=True)}"
                ),
                authoritative_artifact_refresh=True,
                phase_tool_names=("verify_registered_entrypoint",),
                phase_max_tool_rounds=1,
                phase_require_behavioral_run=True,
            )
        report_owner_ids = self._logical_deliverable_owner_ids(
            "machine_readable_report",
            kind="json_report",
        )
        report_already_bound = bool(
            self.tool_registry is not None
            and any(
                item.get("logical_id") == "machine_readable_report"
                and item.get("valid") is True
                for item in self.tool_registry.logical_artifact_bindings()
            )
        )
        # A report is a truthful record of the closure result, not a reward for
        # a successful verifier.  Resolve its real manifest owner and let that
        # existing Agent record either success or failure.  This also covers
        # code-generation-owned reports without making Manager impersonate the
        # Developer or changing the fixed T4 topology.
        if (
            report_owner_ids
            and not preclosure_missing_ids
            and (
                not report_already_bound
                or source_changed_during_final_remediation
                or contract_acceptance_completion_performed
            )
        ):
            def report_binding_signature() -> tuple[str, str, int] | None:
                if self.tool_registry is None:
                    return None
                row = next(
                    (
                        item
                        for item in self.tool_registry.logical_artifact_bindings()
                        if item.get("logical_id") == "machine_readable_report"
                        and item.get("valid") is True
                    ),
                    None,
                )
                if row is None:
                    return None
                return (
                    str(row.get("path") or ""),
                    str(row.get("sha256") or ""),
                    int(row.get("revision") or 0),
                )

            report_signature_before = report_binding_signature()
            report_closure_issues: tuple[str, ...] = ()
            for report_attempt in range(1, 3):
                report_evidence_ledger = self._successful_current_business_calls()
                closure_snapshot = self._authoritative_closure_snapshot()
                # Historical Manager/worker summaries can describe an earlier
                # source revision or an incomplete AC stage.  The report owner
                # receives only the final Reviewer output as prose context;
                # current artifacts, calls and closure status are injected by
                # the program below.
                report_context = tuple(
                    output
                    for output in worker_results.values()
                    if self.network.agents[output.agent_id].spec.role is Role.REVIEWER
                )
                retry_instruction = (
                    ""
                    if report_attempt == 1
                    else (
                        "上一轮没有发布新的有效机器报告绑定，或发布内容与程序权威收口快照冲突。"
                        f"冲突项：{json.dumps(report_closure_issues, ensure_ascii=False)}。"
                        "必须重新生成一份完整JSON；"
                        "不要把多个完整对象相接，不要让续块以对象外逗号开头。可使用原子分块，"
                        "但末块必须闭合唯一顶层对象并finalize=true。"
                    )
                )
                report_results = await self._run_batch_with_phase(
                    report_owner_ids,
                    task,
                    {
                        owner_id: report_context
                        for owner_id in report_owner_ids
                    },
                    max_rounds
                    + closure_round_offset
                    + final_review_round_offset
                    + (2 if deterministic_verifier_available else 1)
                    + report_attempt
                    - 1,
                    retry_instruction
                    + (
                    "这是机器可读报告收口，不是额外的入口执行任务。先用 inspect_artifacts 核对"
                    "当前有效路径和哈希；若程序提供了冻结入口验证器，则引用上一阶段的真实结果，"
                    "否则只引用绑定worker已经留下的真实行为执行记录。验证失败也必须如实写入报告，"
                    "不得因失败而跳过报告，不得编造或代跑测试。"
                    "顶层必须提供overall_status；只要Tester/Reviewer尚未放行、必测项未执行或存在"
                    "优先级1-2的未关闭阻断项，就写partial_release_blocked或blocked，不得写passed。"
                    "但最终状态不得从历史正文自行推断：下方程序权威收口快照是唯一最终状态来源。"
                    "必须把它逐字段复制为顶层authoritative_closure对象，并令顶层overall_status逐字"
                    "等于其中expected_overall_status；任何旧Manager、Tester或Developer正文与它冲突时"
                    "均视为过期信息。"
                    f"\n程序生成的权威收口快照："
                    f"{json.dumps(closure_snapshot, ensure_ascii=False, sort_keys=True)}\n"
                    "若提供execution_records，每一条成功记录必须对应轨迹中一次当前源码哈希的真实"
                    "业务run_python调用；--help/--version不算业务调用，禁止把计划、被门禁拒绝的脚本"
                    "或同一次调用拆成多条成功记录。每条记录必须写executed_version_sha256；没有可"
                    "核验成功调用时使用空数组。成功记录还必须逐字复制下方证据账本对应行的"
                    "trace_index、tool_call_index和agent_id，不得自行编号。"
                    f"\n程序生成的当前哈希业务证据账本："
                    f"{json.dumps(report_evidence_ledger, ensure_ascii=False, sort_keys=True)}\n"
                    "写入一个非临时、非空、可由标准解析器读取的 JSON 文件，并严格采用原题和逻辑"
                    "交付清单要求的字段；若本题属于诊断报告，每个诊断项才必须包含错误类型、证据、"
                    "置信度、修复建议和1-5优先级。报告应记录相关真实产物、哈希、执行状态和交接关系。"
                    "第一次 write_text_file 就携带 "
                    "logical_id=machine_readable_report；不得读取源码或用 Markdown 代码块代替正式JSON。"
                    "报告写入前看到的旧 machine_readable_report 绑定不代表本次新报告的最终绑定；"
                    "不得把旧绑定的契约哈希字段为空作为本次报告阻断项。程序会在写入完成后按新"
                    "文件重新提取并校验契约哈希。"
                    ),
                    authoritative_artifact_refresh=True,
                    phase_tool_names=(
                        "inspect_artifacts",
                        "write_text_file",
                        "register_artifact",
                    ),
                    phase_max_tool_rounds=5,
                    phase_require_owned_formal_writes=True,
                )
                for owner_id, owner_result in report_results.items():
                    if self.network.agents[owner_id].spec.role is Role.MANAGER:
                        manager_results[owner_id] = owner_result
                    else:
                        worker_results[owner_id] = owner_result
                report_signature_after = report_binding_signature()
                report_closure_issues = (
                    self._current_machine_report_authoritative_closure_issues(
                        closure_snapshot
                    )
                )
                if not self._report_publish_retry_required(
                    report_signature_before,
                    report_signature_after,
                    authoritative_closure_issues=report_closure_issues,
                    attempt=report_attempt,
                    max_attempts=2,
                ):
                    break
        return {**worker_results, **manager_results}

    @staticmethod
    def _python_code_uses_blocked_process_api(code: str) -> bool:
        """Detect process-spawning APIs that the run_python sandbox will reject."""

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        module_aliases: dict[str, str] = {
            "subprocess": "subprocess",
            "multiprocessing": "multiprocessing",
            "asyncio": "asyncio",
            "os": "os",
        }
        blocked_by_module = {
            "subprocess": {
                "run",
                "popen",
                "call",
                "check_call",
                "check_output",
                "getoutput",
                "getstatusoutput",
            },
            "multiprocessing": {"process", "pool"},
            "asyncio": {"create_subprocess_exec", "create_subprocess_shell"},
            "os": {"system", "popen", "posix_spawn", "posix_spawnp", "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe"},
        }
        direct_process_calls: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0].casefold()
                    if root in module_aliases.values():
                        module_aliases[(alias.asname or root).casefold()] = root
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0].casefold()
                if root in {"subprocess", "multiprocessing", "asyncio", "os"}:
                    for alias in node.names:
                        if alias.name.casefold() in blocked_by_module[root]:
                            direct_process_calls.add(
                                (alias.asname or alias.name).casefold()
                            )
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            target = call.func
            if isinstance(target, ast.Name):
                if target.id.casefold() in direct_process_calls:
                    return True
                continue
            if not isinstance(target, ast.Attribute):
                continue
            owner = target.value
            if isinstance(owner, ast.Name):
                module = module_aliases.get(owner.id.casefold(), owner.id.casefold())
                if target.attr.casefold() in blocked_by_module.get(module, set()):
                    return True
        return False

    @staticmethod
    def _python_code_exercises_artifact(
        code: str,
        artifact_paths: Sequence[str],
    ) -> bool:
        """Use the Python AST so function names inside generated source strings do not count."""

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        identifiers = tuple(
            dict.fromkeys(
                value.casefold()
                for path_value in artifact_paths
                for value in (
                    str(path_value).replace("\\", "/"),
                    Path(path_value).name,
                    Path(path_value).stem,
                )
                if value
            )
        )
        if identifiers:
            observed: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    if isinstance(node, ast.Import):
                        observed.update(alias.name.casefold() for alias in node.names)
                    elif node.module:
                        observed.add(node.module.casefold())
                elif isinstance(node, ast.Name):
                    observed.add(node.id.casefold())
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    observed.add(node.value.replace("\\", "/").casefold())
            if not any(
                identifier in value
                for identifier in identifiers
                for value in observed
            ):
                return False

        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]

        def call_name(call: ast.Call) -> str:
            target = call.func
            if isinstance(target, ast.Name):
                return target.id.casefold()
            if isinstance(target, ast.Attribute):
                return target.attr.casefold()
            return ""

        excluded = {
            "compile",
            "count",
            "decode",
            "dir",
            "encode",
            "endswith",
            "exec_module",
            "exists",
            "find",
            "get",
            "getattr",
            "getsource",
            "hasattr",
            "hexdigest",
            "is_file",
            "items",
            "keys",
            "len",
            "listdir",
            "lower",
            "makedirs",
            "mkdtemp",
            "module_from_spec",
            "open",
            "path",
            "print",
            "read",
            "read_bytes",
            "read_text",
            "replace",
            "scandir",
            "sha256",
            "signature",
            "sorted",
            "split",
            "splitlines",
            "spec_from_file_location",
            "startswith",
            "stat",
            "strip",
            "upper",
            "values",
            "walk",
            "write",
            "write_bytes",
            "write_text",
        }
        nontrivial_calls = [call for call in calls if call_name(call) not in excluded]

        def source_text_probe(assertion: ast.Assert) -> bool:
            """Reject patch guards such as ``assert old_text in src``."""

            test = assertion.test
            if not isinstance(test, ast.Compare) or not any(
                isinstance(operator, (ast.In, ast.NotIn))
                for operator in test.ops
            ):
                return False
            names = {
                node.id.casefold()
                for node in ast.walk(test)
                if isinstance(node, ast.Name)
            }
            source_names = {
                "code",
                "old",
                "old1",
                "old2",
                "old3",
                "source",
                "source_code",
                "source_text",
                "src",
            }
            return bool(names & source_names)

        behavior_asserts = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assert) and not source_text_probe(node)
        ]
        # A deterministic oracle does not have to use Python's literal
        # ``assert`` statement.  unittest-style checks and explicit
        # ``if bad_result: raise/exit`` branches carry the same semantics while
        # allowing the Tester to keep all verification code transient.
        result_names: set[str] = set()
        for node in ast.walk(tree):
            value: ast.AST | None = None
            targets: Sequence[ast.AST] = ()
            if isinstance(node, ast.Assign):
                value = node.value
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                value = node.value
                targets = (node.target,)
            if isinstance(value, ast.Call) and call_name(value) not in excluded:
                for target in targets:
                    result_names.update(
                        child.id
                        for child in ast.walk(target)
                        if isinstance(child, ast.Name)
                    )

        for assertion in behavior_asserts:
            if any(
                isinstance(child, ast.Call)
                and call_name(child) not in excluded
                for child in ast.walk(assertion.test)
            ) or result_names.intersection(
                child.id
                for child in ast.walk(assertion.test)
                if isinstance(child, ast.Name)
            ):
                return True

        for call in nontrivial_calls:
            name = call_name(call)
            if name.startswith("assert") and (
                any(
                    isinstance(child, ast.Call)
                    and call_name(child) not in excluded
                    for child in ast.walk(call)
                )
                or result_names.intersection(
                    child.id
                    for child in ast.walk(call)
                    if isinstance(child, ast.Name)
                )
            ):
                return True

        def branch_fails(statements: Sequence[ast.stmt]) -> bool:
            return any(
                isinstance(child, ast.Raise)
                or (
                    isinstance(child, ast.Call)
                    and call_name(child) in {"exit", "quit"}
                )
                for statement in statements
                for child in ast.walk(statement)
            )

        for node in ast.walk(tree):
            if not isinstance(node, ast.If) or not branch_fails(node.body):
                continue
            test_names = {
                child.id
                for child in ast.walk(node.test)
                if isinstance(child, ast.Name)
            }
            directly_calls_behavior = any(
                isinstance(child, ast.Call) and call_name(child) not in excluded
                for child in ast.walk(node.test)
            )
            if directly_calls_behavior or result_names.intersection(test_names):
                return True
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                if call_name(node.exc) == "systemexit" and any(
                    isinstance(arg, ast.Call) and call_name(arg) not in excluded
                    for arg in node.exc.args
                ):
                    return True
            if isinstance(node, ast.Call) and call_name(node) == "exit":
                if any(
                    isinstance(arg, ast.Call) and call_name(arg) not in excluded
                    for arg in node.args
                ):
                    return True
        return any(call_name(call) == "run_path" for call in nontrivial_calls)

    @staticmethod
    def _python_code_is_liveness_only(code: str) -> bool:
        """Reject CLI help/version probes as business-behavior evidence."""

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        literal_sequences: dict[str, tuple[str, ...]] = {}
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            value = node.value
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            if not isinstance(value, (ast.List, ast.Tuple)) or not all(
                isinstance(item, ast.Constant) and isinstance(item.value, str)
                for item in value.elts
            ):
                continue
            sequence = tuple(str(item.value) for item in value.elts)
            for target in targets:
                if isinstance(target, ast.Name):
                    literal_sequences[target.id] = sequence

        def call_name(call: ast.Call) -> str:
            if isinstance(call.func, ast.Name):
                return call.func.id.casefold()
            if isinstance(call.func, ast.Attribute):
                return call.func.attr.casefold()
            return ""

        behavior_calls: list[tuple[str, ...] | None] = []
        for call in (item for item in ast.walk(tree) if isinstance(item, ast.Call)):
            if call_name(call) not in {"main", "run", "execute", "process"}:
                continue
            argv: tuple[str, ...] | None = None
            if call.args:
                candidate = call.args[0]
                if isinstance(candidate, (ast.List, ast.Tuple)) and all(
                    isinstance(item, ast.Constant) and isinstance(item.value, str)
                    for item in candidate.elts
                ):
                    argv = tuple(str(item.value) for item in candidate.elts)
                elif isinstance(candidate, ast.Name):
                    argv = literal_sequences.get(candidate.id)
            behavior_calls.append(argv)
        if not behavior_calls:
            return False
        liveness_flags = {"-h", "--help", "--version"}
        return all(
            argv is not None
            and bool(argv)
            and all(value in liveness_flags for value in argv)
            for argv in behavior_calls
        )

    @staticmethod
    def _python_code_exercises_business_behavior(
        code: str,
        artifact_paths: Sequence[str],
    ) -> bool:
        """Distinguish real domain behavior from a successful CLI liveness probe."""

        return (
            AgentNetworkRunner._python_code_exercises_artifact(code, artifact_paths)
            and not AgentNetworkRunner._python_code_is_liveness_only(code)
        )

    @staticmethod
    def _python_code_checks_entrypoint_result(
        code: str,
        entrypoints: Sequence[str],
    ) -> bool:
        """Require a deterministic oracle tied to a frozen entrypoint result."""

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        wanted = {str(value).casefold() for value in entrypoints if value}

        def call_name(call: ast.Call) -> str:
            target = call.func
            if isinstance(target, ast.Name):
                return target.id.casefold()
            if isinstance(target, ast.Attribute):
                return target.attr.casefold()
            return ""

        result_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                if call_name(node.value) in wanted:
                    for target in node.targets:
                        result_names.update(
                            child.id
                            for child in ast.walk(target)
                            if isinstance(child, ast.Name)
                        )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Call):
                if call_name(node.value) in wanted:
                    result_names.update(
                        child.id
                        for child in ast.walk(node.target)
                        if isinstance(child, ast.Name)
                    )
        for assertion in (
            node for node in ast.walk(tree) if isinstance(node, ast.Assert)
        ):
            if any(
                isinstance(child, ast.Call) and call_name(child) in wanted
                for child in ast.walk(assertion.test)
            ):
                return True
            if result_names.intersection(
                child.id
                for child in ast.walk(assertion.test)
                if isinstance(child, ast.Name)
            ):
                return True

        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            if not call_name(call).startswith("assert"):
                continue
            if any(
                isinstance(child, ast.Call) and call_name(child) in wanted
                for child in ast.walk(call)
            ) or result_names.intersection(
                child.id
                for child in ast.walk(call)
                if isinstance(child, ast.Name)
            ):
                return True

        def branch_fails(statements: Sequence[ast.stmt]) -> bool:
            return any(
                isinstance(child, ast.Raise)
                or (
                    isinstance(child, ast.Call)
                    and call_name(child) in {"exit", "quit"}
                )
                for statement in statements
                for child in ast.walk(statement)
            )

        for node in ast.walk(tree):
            if not isinstance(node, ast.If) or not branch_fails(node.body):
                continue
            if any(
                isinstance(child, ast.Call) and call_name(child) in wanted
                for child in ast.walk(node.test)
            ) or result_names.intersection(
                child.id
                for child in ast.walk(node.test)
                if isinstance(child, ast.Name)
            ):
                return True

        for node in ast.walk(tree):
            if not isinstance(node, (ast.Raise, ast.Call)):
                continue
            target_call = node.exc if isinstance(node, ast.Raise) else node
            if not isinstance(target_call, ast.Call) or call_name(target_call) not in {
                "systemexit",
                "exit",
                "quit",
            }:
                continue
            if any(
                isinstance(child, ast.Call) and call_name(child) in wanted
                for child in ast.walk(target_call)
            ):
                return True
        return False

    # Backwards-compatible alias for older offline consumers.  New policy and
    # prompts use "checks" because literal assert is only one valid oracle.
    _python_code_asserts_entrypoint_result = _python_code_checks_entrypoint_result

    @staticmethod
    def _has_successful_run_python(
        output: AgentOutput,
        artifact_paths: Sequence[str] = (),
        current_artifact_versions: Mapping[str, str] | None = None,
    ) -> bool:
        """Require a successful call against the current delivered artifact version."""

        normalized_paths = tuple(str(path).replace("\\", "/") for path in artifact_paths)
        for call in output.tool_calls:
            tool_name = str(call.get("name") or call.get("tool_name") or "")
            if not bool(call.get("ok", False)):
                continue
            arguments = call.get("arguments")
            if tool_name == "verify_registered_entrypoint":
                if not isinstance(arguments, Mapping) or str(
                    arguments.get("logical_id") or ""
                ) != "primary_source":
                    continue
                if current_artifact_versions is not None:
                    recorded_after = {
                        str(item.get("path") or "").replace("\\", "/"): str(
                            item.get("sha256") or ""
                        )
                        for item in call.get("artifacts_after", ())
                        if isinstance(item, Mapping) and item.get("path")
                    }
                    recorded_before = {
                        str(item.get("path") or "").replace("\\", "/"): str(
                            item.get("sha256") or ""
                        )
                        for item in call.get("artifacts_before", ())
                        if isinstance(item, Mapping) and item.get("path")
                    }
                    if not normalized_paths or not all(
                        recorded_after.get(path) == current_artifact_versions.get(path)
                        and recorded_before.get(path) == recorded_after.get(path)
                        and bool(recorded_after.get(path))
                        for path in normalized_paths
                    ):
                        continue
                return True
            if tool_name != "run_python":
                continue
            code = str(arguments.get("code") or "") if isinstance(arguments, Mapping) else ""
            if not AgentNetworkRunner._python_code_exercises_business_behavior(
                code,
                normalized_paths,
            ):
                continue
            if current_artifact_versions is not None:
                recorded_after = {
                    str(item.get("path") or "").replace("\\", "/"): str(
                        item.get("sha256") or ""
                    )
                    for item in call.get("artifacts_after", ())
                    if isinstance(item, Mapping) and item.get("path")
                }
                recorded_before = {
                    str(item.get("path") or "").replace("\\", "/"): str(
                        item.get("sha256") or ""
                    )
                    for item in call.get("artifacts_before", ())
                    if isinstance(item, Mapping) and item.get("path")
                }
                # At least one artifact explicitly exercised by this call must be
                # present in the atomic post-execution snapshot, and every exercised
                # artifact must still have that exact hash. This invalidates a
                # previously successful test as soon as its source file is revised.
                exercised_paths = tuple(
                    path
                    for path in normalized_paths
                    if AgentNetworkRunner._python_code_exercises_artifact(code, (path,))
                )
                if not exercised_paths or not all(
                    recorded_after.get(path) == current_artifact_versions.get(path)
                    and recorded_before.get(path) == recorded_after.get(path)
                    and bool(recorded_after.get(path))
                    for path in exercised_paths
                ):
                    continue
            return True
        return False

    @staticmethod
    def _compact_context(value: Any, limit: int) -> str:
        text = str(value or "")
        if len(text) <= limit:
            return text
        half = (limit - 100) // 2
        return text[:half] + "\n[中间重复交接已压缩]\n" + text[-half:]

    def _current_code_artifact_versions(self) -> dict[str, str]:
        if self.tool_registry is None:
            return {}
        source_ids = {
            str(item.get("logical_id") or "")
            for item in self.functional_alias_plan.get("logical_deliverables", [])
            if isinstance(item, Mapping) and item.get("kind") == "source_code"
        }
        if source_ids:
            return {
                str(item.get("path") or "").replace("\\", "/"): str(
                    item.get("sha256") or ""
                )
                for item in self.tool_registry.logical_artifact_bindings()
                if str(item.get("logical_id") or "") in source_ids
                and item.get("valid") is True
                and item.get("path")
                and item.get("sha256")
            }
        return {
            str(item.get("path") or "").replace("\\", "/"): str(
                item.get("sha256") or ""
            )
            for item in self.tool_registry.trajectory_artifacts()
            if str(item.get("suffix") or "").lower()
            in {".py", ".js", ".ts", ".java", ".c", ".cc", ".cpp"}
            and item.get("path")
            and item.get("sha256")
        }

    def _current_artifact_manifest_text(self) -> str:
        versions = self._current_code_artifact_versions()
        if not versions:
            return "当前尚无源码制品。"
        return "\n".join(
            f"- path={path}; sha256={sha256}"
            for path, sha256 in sorted(versions.items())
        )

    def _artifact_interface_handoff_text(self, agent_id: str) -> str:
        """Render the current role's compact, machine-derived interface handoff.

        Integration roles need stable paths and public contracts, not a second
        review of every component implementation.  The handoff is rebuilt from
        the live logical bindings for every call, so stale prose cannot override
        the registered artifact identity.
        """

        deliverables = tuple(
            item
            for item in self.functional_alias_plan.get("logical_deliverables", [])
            if isinstance(item, Mapping) and item.get("logical_id")
        )
        if not deliverables:
            return ""
        bindings = {
            str(item.get("logical_id") or ""): item
            for item in (
                self.tool_registry.logical_artifact_bindings()
                if self.tool_registry is not None
                else ()
            )
            if isinstance(item, Mapping) and item.get("valid") is True
        }
        owned_ids = {
            str(item.get("logical_id") or "")
            for item in deliverables
            if self._agent_matches_deliverable_owner(
                agent_id,
                str(item.get("owner") or ""),
            )
        }
        relevant_ids = set(owned_ids)
        by_id = {
            str(item.get("logical_id") or ""): item for item in deliverables
        }
        if "primary_source" in owned_ids:
            relevant_ids.update(
                str(value)
                for value in by_id.get("primary_source", {}).get("depends_on", [])
                if value
            )
            relevant_ids.update(
                str(value)
                for value in by_id.get("primary_source", {}).get(
                    "semantic_dependencies", []
                )
                if value
            )
        agent = self.network.agents[agent_id]
        alias_key = str(
            self.functional_alias_assignments.get(agent_id, {}).get("alias_key") or ""
        )
        if agent.spec.role is Role.TESTER or alias_key == "testing":
            relevant_ids.add("primary_source")
        if agent.spec.role is Role.MANAGER:
            relevant_ids.update(by_id)
        if not relevant_ids:
            return ""

        rows: list[dict[str, Any]] = []
        for logical_id in sorted(relevant_ids):
            spec = by_id.get(logical_id)
            if not isinstance(spec, Mapping):
                continue
            binding = bindings.get(logical_id, {})
            row: dict[str, Any] = {
                "logical_id": logical_id,
                "kind": spec.get("kind"),
                "owner": spec.get("owner"),
                "artifact_id": binding.get("artifact_id"),
                "path": binding.get("path"),
                "sha256": binding.get("sha256"),
                "revision": binding.get("revision"),
                "valid": binding.get("valid"),
            }
            if spec.get("depends_on"):
                row["depends_on"] = list(spec.get("depends_on", []))
            if spec.get("semantic_dependencies"):
                row["semantic_dependencies"] = list(
                    spec.get("semantic_dependencies", [])
                )
            contract = spec.get("component_contract")
            if isinstance(contract, Mapping):
                row["public_contract"] = dict(contract)
            integration_contract = spec.get("public_contract")
            if isinstance(integration_contract, Mapping):
                row["public_contract"] = dict(integration_contract)
            rows.append(row)
        return json.dumps(rows, ensure_ascii=False, sort_keys=True, indent=2)

    def _behavior_evidence_recovery_instruction(self) -> str:
        """Tell a software owner how to prove behavior without mutating for the gate."""

        versions = self._current_code_artifact_versions()
        execution_targets = [
            {
                "path": path,
                "sha256": sha256,
                "entrypoints": list(self._entrypoints_for_artifact_paths((path,))),
            }
            for path, sha256 in sorted(versions.items())
        ]
        return (
            "当前目标是补齐执行证据，不是继续设计功能。若当前源码本来没有 run_selftest()，"
            "严禁仅为满足门禁而修改源码或强行添加该函数；应在 run_python 的外部临时测试代码中"
            "加载现有公开入口，创建最小输入，并用确定性行为判据检查返回码、输出文件和至少一个"
            "关键内容；可以使用 assert、unittest、条件失败抛错或非零退出，但不要求把临时检查代码"
            "保存为正式文件或放入最终答案。只打印结果不算证据。不得检查源码包含注释、规格编号、"
            "说明文字或固定源码片段。run_python沙箱禁止子进程，严禁使用subprocess、Popen、"
            "os.system、os.popen、spawn或multiprocessing.Process；必须用importlib直接加载当前正式"
            "源码并调用main(argv)或公开业务接口。CLI输出可用redirect_stdout/redirect_stderr捕获。"
            "调用CLI前必须从公开build_parser()/format_usage()、--help或已声明public_contract确认"
            "真实参数层级，不得根据题目措辞猜测argv。对于argparse，usage中列在<command>之前的"
            "全局选项必须放在子命令之前。若返回unrecognized arguments或退出码2，下一次必须依据"
            "usage改变参数顺序或改调公开业务接口，严禁重复同一argv排列；先完成一条最小成功路径，"
            "再扩展异常和并发测试。"
            "当前制品清单已由程序注入，避免重复 list/read/inspect；实现角色若确认行为缺陷，应先用 "
            "write_text_file 修复，再执行一次带确定性行为判据的测试。"
            "实现角色只有在行为判据真实失败且证明交付逻辑有缺陷时才允许修改源码；"
            "Tester 等验证角色始终不得修改交付源码，只能报告失败；其余情况必须保持哈希不变。"
            "外部验证代码不超过3000字符，仅使用一个最小夹具，避免嵌入长日志或"
            "长三引号字符串。诊断组件的 priority 通用合法范围为1-5，1表示最高修复优先级。"
            "临时输入输出只能放入 deliverables/.runtime/，不得写入工作区其他位置，"
            "不得登记临时文件，也不得生成新的交付源码文件。"
            "外部验证脚本必须把下表中的path作为字符串字面量直接交给importlib，不得动态搜索文件；"
            "entrypoints非空时必须实际调用其中至少一个并检查该调用结果。"
            "建议直接采用这一最小结构，不要把入口保存为fn后只打印："
            "result = module.main(argv)；if result not in (0, None): raise RuntimeError(...)；"
            "随后读取实际输出；if 输出缺失或关键字段错误: raise RuntimeError(...)。"
            "这里的raise可替换为assert或unittest，但至少必须存在一种自动失败路径。"
            f"\n程序生成的执行目标：{json.dumps(execution_targets, ensure_ascii=False, sort_keys=True)}"
        )

    @staticmethod
    def _versions_changed(before: Mapping[str, str], after: Mapping[str, str]) -> bool:
        return dict(before) != dict(after)

    def _source_checkpoint_agent_ids(self, logical_id: str) -> tuple[str, ...]:
        """Return the implementation and independent verification owners."""

        if logical_id != "primary_source":
            return ()
        spec = next(
            (
                item
                for item in self.functional_alias_plan.get("logical_deliverables", [])
                if isinstance(item, Mapping)
                and item.get("logical_id") == logical_id
                and item.get("kind") == "source_code"
            ),
            None,
        )
        if not isinstance(spec, Mapping):
            return ()
        owner = str(spec.get("owner") or "")
        implementation_ids = tuple(
            agent_id
            for agent_id in self.network.agents
            if self._agent_matches_deliverable_owner(agent_id, owner)
        )
        verifier_ids = tuple(
            agent_id
            for agent_id, agent in self.network.agents.items()
            if agent.spec.role is Role.TESTER
            or str(
                self.functional_alias_assignments.get(agent_id, {}).get(
                    "alias_key", ""
                )
            )
            == "testing"
        )
        if self.network.topology.mode == "single":
            verifier_ids = ()
            if not implementation_ids:
                implementation_ids = tuple(
                    agent_id
                    for agent_id, agent in self.network.agents.items()
                    if agent.spec.role is Role.GENERALIST
                )
        if not implementation_ids or (
            self.network.topology.mode != "single" and not verifier_ids
        ):
            return ()
        return tuple(dict.fromkeys((*implementation_ids, *verifier_ids)))

    def _capture_verified_source_checkpoints(self) -> None:
        """Remember exact source bytes only after all required evidence passes."""

        if self.tool_registry is None:
            return
        bindings = self.tool_registry.logical_artifact_bindings()
        for binding in bindings:
            logical_id = str(binding.get("logical_id") or "")
            if (
                logical_id != "primary_source"
                or binding.get("kind") != "source_code"
                or binding.get("valid") is not True
                or bool(binding.get("is_directory"))
            ):
                continue
            path = str(binding.get("path") or "")
            required_agent_ids = self._source_checkpoint_agent_ids(logical_id)
            if not path or not required_agent_ids:
                continue
            if not all(
                self._agent_has_execution_evidence(agent_id, (path,))
                for agent_id in required_agent_ids
            ):
                continue
            checkpoint = self.tool_registry.capture_verified_artifact(logical_id)
            if checkpoint is None:
                continue
            checkpoint["required_agent_ids"] = required_agent_ids
            self.verified_artifact_checkpoints[logical_id] = checkpoint

    def _restore_unverified_source_rewrites(self) -> None:
        """Roll back a late source rewrite when its verification never closed."""

        if self.tool_registry is None:
            return
        self._capture_verified_source_checkpoints()
        current_by_id = {
            str(item.get("logical_id") or ""): item
            for item in self.tool_registry.logical_artifact_bindings()
        }
        for logical_id, checkpoint in tuple(
            self.verified_artifact_checkpoints.items()
        ):
            current = current_by_id.get(logical_id, {})
            current_sha256 = str(current.get("sha256") or "")
            checkpoint_sha256 = str(checkpoint.get("sha256") or "")
            if current_sha256 == checkpoint_sha256 and current.get("valid") is True:
                continue
            path = str(checkpoint.get("path") or "")
            required_agent_ids = tuple(checkpoint.get("required_agent_ids") or ())
            if path and required_agent_ids and all(
                self._agent_has_execution_evidence(agent_id, (path,))
                for agent_id in required_agent_ids
            ):
                # The current rewrite is itself fully verified; a batch-level
                # capture should normally have updated the checkpoint already.
                continue
            restored = self.tool_registry.restore_verified_artifact(checkpoint)
            restored.update(
                {
                    "required_agent_ids": list(required_agent_ids),
                    "reason": "later_source_revision_lacked_complete_execution_evidence",
                }
            )
            self.verified_artifact_restorations.append(restored)

    def _agent_has_execution_evidence(
        self,
        agent_id: str,
        artifact_paths: Sequence[str] = (),
    ) -> bool:
        current_versions: dict[str, str] | None = None
        if self.tool_registry is not None:
            current_versions = self._current_code_artifact_versions()
        return any(
            output.agent_id == agent_id
            and self._has_successful_run_python(
                output,
                artifact_paths,
                current_versions,
            )
            for output in self.trace
        )

    def _latest_output_for_agent(self, agent_id: str) -> AgentOutput | None:
        return next(
            (item for item in reversed(self.trace) if item.agent_id == agent_id),
            None,
        )

    def _outputs_for_agent(self, agent_id: str) -> tuple[AgentOutput, ...]:
        """Return the complete ordered delivery history for one fixed Agent."""

        return tuple(item for item in self.trace if item.agent_id == agent_id)

    @staticmethod
    def _output_declares_blocked(output: AgentOutput | None) -> bool:
        """Recognize an Agent's explicit final non-release verdict."""

        if output is None:
            return True
        text = output.content
        return bool(
            re.search(
                r"(?:本轮|最终|完成)?(?:状态|结论|判定|完成状态)"
                r".{0,40}(?:BLOCKED|不予放行|不可放行|未放行|测试未完成|未完成)"
                r"|overall_status\s*[:=]\s*[\"']?[^\n,}]*blocked"
                r"|未完成\s*[（(]?\s*BLOCKED"
                # Reviewers commonly put the verdict on its own Markdown
                # heading after a separate ``最终结论`` heading.  Requiring
                # both phrases on one line silently skipped the intended
                # bounded remediation cycle.  Keep this anchored to the
                # beginning of a line so historical prose such as
                # ``此前为 BLOCKED`` does not become the latest verdict.
                r"|^\s{0,3}(?:#{1,6}\s*)?(?:\*{1,2})?\s*BLOCKED\b",
                text,
                re.I | re.M,
            )
        )

    def _functional_alias_contract_satisfied(
        self,
        agent_id: str,
        alias_key: str,
    ) -> bool:
        """Bind text delivery to role-specific current-artifact evidence."""

        output = self._latest_output_for_agent(agent_id)
        if output is None or not alias_output_sufficient(alias_key, output.content):
            return False
        if alias_key == "testing":
            if getattr(self, "implementation_contract_required", False):
                # Frozen-contract acceptance is deliberately executed as one
                # isolated model/tool phase per AC.  The last Tester message is
                # therefore only the last case, not a reliable aggregate
                # verdict.  Use the program-owned current-hash ledger for the
                # aggregate decision and retain prose only as proof that the
                # bound Agent actually delivered test results.
                has_test_delivery = any(
                    alias_output_sufficient(alias_key, item.content)
                    for item in self._outputs_for_agent(agent_id)
                )
                return (
                    has_test_delivery
                    and self._implementation_contract_acceptance_status()[0]
                    and self._software_artifact_contract_satisfied(
                        agent_id,
                        alias_key,
                        self.network.agents[agent_id].spec.role,
                    )
                )
            if self._output_declares_blocked(output):
                return False
            return (
                self._output_uses_current_implementation_contract(output)
                and self._implementation_contract_acceptance_status()[0]
                and self._software_artifact_contract_satisfied(
                    agent_id,
                    alias_key,
                    self.network.agents[agent_id].spec.role,
                )
            )
        if alias_key == "code_review":
            if not set(self.delivery_profiles) & {
                "executable_code",
                "shared_code_artifact",
                "software_project_delivery",
            }:
                return not self._output_declares_blocked(output)
            return (
                not self._output_declares_blocked(output)
                and self._output_inspected_current_artifacts(output)
                and self._output_uses_current_implementation_contract(output)
                and (
                    not getattr(self, "implementation_contract_required", False)
                    or self._implementation_contract_acceptance_status()[0]
                )
            )
        return True

    def _output_uses_current_implementation_contract(
        self,
        output: AgentOutput,
    ) -> bool:
        """Require validation roles to identify the exact frozen semantic basis.

        Per-case coverage belongs to the program ledger.  Requiring prose to
        spell every ID makes compact ranges such as ``AC1-AC10`` fail despite
        complete current-hash evidence.
        """

        if not getattr(self, "implementation_contract_required", False):
            return True
        if getattr(self, "implementation_contract", None) is None:
            return False
        contract_sha = str(
            (getattr(self, "implementation_contract_binding", None) or {}).get("sha256")
            or ""
        )
        return bool(contract_sha) and contract_sha in output.content

    def _implementation_contract_case_ids(self) -> tuple[str, ...]:
        """Return the frozen acceptance IDs in their authoritative order."""

        contract = getattr(self, "implementation_contract", None)
        if contract is None:
            return ()
        return tuple(
            str(item.get("id") or "")
            for item in contract.get("acceptance_cases", [])
            if isinstance(item, Mapping) and item.get("id")
        )

    def _implementation_contract_case_spec(self, case_id: str) -> dict[str, Any]:
        """Return only one AC and its directly referenced decisions."""

        contract = getattr(self, "implementation_contract", None) or {}
        case = next(
            (
                dict(item)
                for item in contract.get("acceptance_cases", [])
                if isinstance(item, Mapping) and str(item.get("id") or "") == case_id
            ),
            {},
        )
        decision_ids = {
            str(value) for value in case.get("decision_ids", []) if str(value)
        }
        decisions = [
            dict(item)
            for item in contract.get("decisions", [])
            if isinstance(item, Mapping)
            and str(item.get("id") or "") in decision_ids
        ]
        return {"acceptance_case": case, "decisions": decisions}

    def _contract_case_execution_instruction(
        self,
        case_id: str,
        *,
        phase_intro: str,
        correction_attempt: int,
    ) -> str:
        """Build one compact, path-safe, decision-scoped Tester instruction."""

        contract_sha = str(
            (getattr(self, "implementation_contract_binding", None) or {}).get(
                "sha256"
            )
            or ""
        )
        source_versions = self._current_code_artifact_versions()
        return (
            phase_intro
            + f"当前只执行{case_id}；这是该用例第{correction_attempt}次独立执行机会。"
            "不得顺带执行其他AC。唯一允许的验收规范如下："
            + json.dumps(
                self._implementation_contract_case_spec(case_id),
                ensure_ascii=False,
                sort_keys=True,
            )
            + f"。冻结契约SHA-256={contract_sha}；当前正式源码="
            + json.dumps(source_versions, ensure_ascii=False, sort_keys=True)
            + "。run_python参数acceptance_case_ids必须只含当前ID，代码中必须字面包含"
            "当前ID、完整契约SHA-256和相对源码路径。第一轮工具调用就必须直接import相对路径"
            "deliverables下的正式源码、调用其公开main(argv)或公共业务接口，把返回值保存为"
            "result并设置自动失败判据；不要先做目录、哈希或导入探针。脚本必须少于2500字符。"
            "不得把程序注入的Windows绝对路径复制进Python字符串，因为反斜杠会形成转义；"
            "源码身份用module.__file__或相对路径核对，夹具和输出使用"
            "pathlib.Path('deliverables')下的相对子目录。判据只能来自上面的当前AC then和"
            "直接引用decision，不得混入其他decision。失败时如实记录，不得修改源码。"
        )

    @staticmethod
    def _contract_retest_case_ids_after_remediation(
        missing_ids: Sequence[str],
        *,
        source_was_revised: bool,
    ) -> tuple[str, ...]:
        """Retest ledger gaps even when remediation leaves source unchanged.

        ``source_was_revised`` is intentionally not a gate: Developer may
        correctly identify the prior failure as a Tester oracle or fixture-path
        defect.  Those cases still need one corrected execution opportunity.
        """

        _ = source_was_revised
        return tuple(str(value) for value in missing_ids if str(value))

    @staticmethod
    def _report_publish_retry_required(
        before: tuple[str, str, int] | None,
        after: tuple[str, str, int] | None,
        *,
        authoritative_closure_issues: Sequence[str] = (),
        attempt: int,
        max_attempts: int,
    ) -> bool:
        """Retry a missing publication or a report contradicting final facts."""

        return (
            before == after or bool(authoritative_closure_issues)
        ) and attempt < max_attempts

    def _authoritative_closure_snapshot(self) -> dict[str, Any]:
        """Build the model-independent final status for contract workflows."""

        required_case_ids = self._implementation_contract_case_ids()
        acceptance_passed, missing_case_ids, evidence = (
            self._implementation_contract_acceptance_status()
        )
        evidenced_case_ids = {
            str(item.get("acceptance_case_id") or "")
            for item in evidence
            if item.get("acceptance_case_id")
        }
        reviewer_ids = tuple(
            agent_id
            for agent_id, assignment in getattr(
                self,
                "functional_alias_assignments",
                {},
            ).items()
            if str(assignment.get("alias_key") or "") == "code_review"
        )
        reviewer_release_passed = not reviewer_ids or all(
            self._functional_alias_contract_satisfied(agent_id, "code_review")
            for agent_id in reviewer_ids
        )
        ready = bool(
            acceptance_passed
            and reviewer_release_passed
            and self._current_code_artifact_versions()
        )
        return {
            "schema_version": "1.0",
            "implementation_contract_sha256": str(
                (self.implementation_contract_binding or {}).get("sha256") or ""
            ),
            "source_versions": self._current_code_artifact_versions(),
            "required_acceptance_case_ids": list(required_case_ids),
            "passed_acceptance_case_ids": [
                case_id for case_id in required_case_ids if case_id in evidenced_case_ids
            ],
            "missing_acceptance_case_ids": list(missing_case_ids),
            "acceptance_passed": bool(acceptance_passed),
            "reviewer_agent_ids": list(reviewer_ids),
            "reviewer_release_passed": bool(reviewer_release_passed),
            "expected_overall_status": "passed" if ready else "partial_release_blocked",
        }

    @staticmethod
    def _machine_report_authoritative_closure_issues(
        payload: Mapping[str, Any],
        snapshot: Mapping[str, Any],
    ) -> tuple[str, ...]:
        """Reject a machine report that reintroduces stale prose conclusions."""

        issues: list[str] = []
        expected_status = str(snapshot.get("expected_overall_status") or "")
        if str(payload.get("overall_status") or "") != expected_status:
            issues.append(
                "机器可读报告overall_status与程序权威收口快照不一致："
                f"expected={expected_status}, actual={payload.get('overall_status')}"
            )
        embedded = payload.get("authoritative_closure")
        if not isinstance(embedded, Mapping):
            issues.append("机器可读报告缺少程序权威收口快照 authoritative_closure")
        else:
            for key, expected in snapshot.items():
                if embedded.get(key) != expected:
                    issues.append(f"机器可读报告权威收口字段与程序账本不一致：{key}")
        return tuple(dict.fromkeys(issues))

    def _final_review_requires_remediation(
        self,
        final_reviews: Mapping[str, AgentOutput],
        final_review_ids: Sequence[str],
    ) -> bool:
        """Make the deterministic Tester ledger authoritative over prose.

        A Reviewer may incorrectly release statically plausible code after a
        real acceptance execution failed.  Such prose can never override a
        missing current-hash AC in the execution ledger.
        """

        acceptance_passed, _, _ = self._implementation_contract_acceptance_status()
        return (not acceptance_passed) or any(
            self._output_declares_blocked(final_reviews.get(agent_id))
            for agent_id in final_review_ids
        )

    def _implementation_contract_acceptance_status(
        self,
    ) -> tuple[bool, tuple[str, ...], tuple[dict[str, Any], ...]]:
        """Build a hash-bound Tester ledger from successful business calls.

        A case is covered only when the testing-bound Agent made a successful
        current-source business call and declared exactly that case in the tool
        arguments.  Merely mentioning case IDs in prose or Python constants is
        deliberately insufficient.
        """

        required = self._implementation_contract_case_ids()
        if not required:
            return (
                not bool(getattr(self, "implementation_contract_required", False)),
                (),
                (),
            )
        required_set = set(required)
        evidence: list[dict[str, Any]] = []
        covered: set[str] = set()
        for row in self._successful_current_business_calls():
            agent_id = str(row.get("agent_id") or "")
            agent = self.network.agents.get(agent_id)
            alias_key = str(
                self.functional_alias_assignments.get(agent_id, {}).get(
                    "alias_key", ""
                )
            )
            if agent is None or not (
                agent.spec.role is Role.TESTER or alias_key == "testing"
            ):
                continue
            declared = tuple(
                str(value)
                for value in row.get("acceptance_case_ids", ())
                if str(value) in required_set
            )
            if len(declared) != 1:
                continue
            case_id = declared[0]
            covered.add(case_id)
            evidence.append({**row, "acceptance_case_id": case_id})
        missing = tuple(case_id for case_id in required if case_id not in covered)
        return not missing, missing, tuple(evidence)

    def _successful_current_business_calls(self) -> list[dict[str, Any]]:
        """Return trace-bound successful business calls for current source hashes."""

        current = self._current_code_artifact_versions()
        rows: list[dict[str, Any]] = []
        for trace_index, output in enumerate(self.trace):
            for call_index, call in enumerate(output.tool_calls):
                if call.get("name") != "run_python" or call.get("ok") is not True:
                    continue
                arguments = call.get("arguments")
                code = str(arguments.get("code") or "") if isinstance(arguments, Mapping) else ""
                exercised = tuple(
                    path
                    for path in current
                    if self._python_code_exercises_business_behavior(code, (path,))
                )
                if not exercised:
                    continue
                before = {
                    str(item.get("path") or "").replace("\\", "/"): str(
                        item.get("sha256") or ""
                    )
                    for item in call.get("artifacts_before", ())
                    if isinstance(item, Mapping)
                }
                after = {
                    str(item.get("path") or "").replace("\\", "/"): str(
                        item.get("sha256") or ""
                    )
                    for item in call.get("artifacts_after", ())
                    if isinstance(item, Mapping)
                }
                if not all(
                    before.get(path) == current[path]
                    and after.get(path) == current[path]
                    for path in exercised
                ):
                    continue
                rows.append(
                    {
                        "trace_index": trace_index,
                        "tool_call_index": call_index,
                        "agent_id": output.agent_id,
                        "agent_role": output.role,
                        "source_sha256": [current[path] for path in exercised],
                        "acceptance_case_ids": list(
                            arguments.get("acceptance_case_ids", ())
                            if isinstance(arguments, Mapping)
                            and isinstance(
                                arguments.get("acceptance_case_ids"),
                                (list, tuple),
                            )
                            else ()
                        ),
                    }
                )
        return rows

    def _validate_machine_readable_report(self) -> tuple[bool, tuple[str, ...]]:
        """Reject self-declared blocked or trace-inconsistent formal reports."""

        declared = any(
            isinstance(item, Mapping)
            and item.get("logical_id") == "machine_readable_report"
            and item.get("kind") == "json_report"
            for item in self.functional_alias_plan.get("logical_deliverables", [])
        )
        if not declared:
            return True, ()
        if self.tool_registry is None or self.tool_registry.config.python_workspace_root is None:
            return False, ("机器可读报告缺少可核验工作区",)
        binding = next(
            (
                item
                for item in self.tool_registry.logical_artifact_bindings()
                if item.get("logical_id") == "machine_readable_report"
                and item.get("valid") is True
            ),
            None,
        )
        if not isinstance(binding, Mapping):
            return False, ("机器可读报告未正式登记",)
        workspace = self.tool_registry.config.python_workspace_root.resolve()
        path = (workspace / str(binding.get("path") or "")).resolve()
        try:
            path.relative_to(workspace)
            report_bytes = path.read_bytes()
            if hashlib.sha256(report_bytes).hexdigest() != str(
                binding.get("sha256") or ""
            ):
                return False, ("机器可读报告登记哈希与磁盘内容不一致",)
            payload = json.loads(report_bytes.decode("utf-8"))
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
            return False, ("机器可读报告不能从登记路径解析为JSON对象",)
        if not isinstance(payload, Mapping):
            return False, ("机器可读报告顶层不是JSON对象",)

        issues: list[str] = []
        if self.implementation_contract_required:
            expected_contract_sha = str(
                (self.implementation_contract_binding or {}).get("sha256") or ""
            )
            if not expected_contract_sha or str(
                payload.get("implementation_contract_sha256") or ""
            ) != expected_contract_sha:
                issues.append(
                    "机器可读报告未绑定当前冻结 implementation_contract SHA-256"
                )
            issues.extend(
                self._machine_report_authoritative_closure_issues(
                    payload,
                    self._authoritative_closure_snapshot(),
                )
            )
        issues.extend(
            self._machine_report_payload_issues(
                payload,
                current_hashes=set(self._current_code_artifact_versions().values()),
                actual_business_calls=self._successful_current_business_calls(),
                require_release_status=bool(
                    set(self.delivery_profiles)
                    & {"software_project_delivery", "feedback_revision_loop"}
                ),
            )
        )
        return not issues, tuple(dict.fromkeys(issues))

    def _current_machine_report_authoritative_closure_issues(
        self,
        snapshot: Mapping[str, Any],
    ) -> tuple[str, ...]:
        """Read the newly bound report and compare only program-owned facts."""

        if self.tool_registry is None or self.tool_registry.config.python_workspace_root is None:
            return ("机器可读报告缺少可核验工作区",)
        binding = next(
            (
                item
                for item in self.tool_registry.logical_artifact_bindings()
                if item.get("logical_id") == "machine_readable_report"
                and item.get("valid") is True
            ),
            None,
        )
        if not isinstance(binding, Mapping):
            return ("机器可读报告未正式登记",)
        workspace = self.tool_registry.config.python_workspace_root.resolve()
        path = (workspace / str(binding.get("path") or "")).resolve()
        try:
            path.relative_to(workspace)
            report_bytes = path.read_bytes()
            if hashlib.sha256(report_bytes).hexdigest() != str(
                binding.get("sha256") or ""
            ):
                return ("机器可读报告登记哈希与磁盘内容不一致",)
            payload = json.loads(report_bytes.decode("utf-8"))
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
            return ("机器可读报告不能从登记路径解析为JSON对象",)
        if not isinstance(payload, Mapping):
            return ("机器可读报告顶层不是JSON对象",)
        return self._machine_report_authoritative_closure_issues(payload, snapshot)

    @staticmethod
    def _machine_report_payload_issues(
        payload: Mapping[str, Any],
        *,
        current_hashes: set[str],
        actual_business_calls: Sequence[Mapping[str, Any]],
        require_release_status: bool = False,
    ) -> tuple[str, ...]:
        """Validate profile-scoped release status and trace-bounded claims."""

        issues: list[str] = []
        blocking_status = re.compile(
            r"blocked|not[_ -]?ready|incomplete|unverified|failed|failure|"
            r"不可放行|不予放行|未放行|未完成|验证失败",
            re.I,
        )
        release_status_keys = (
            "overall_status",
            "release_status",
            "delivery_status",
            "qualification_status",
        )
        release_status_found = False
        for key in release_status_keys:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                release_status_found = True
                if blocking_status.search(value):
                    issues.append(f"机器可读报告自报阻断状态：{key}={value}")
                elif require_release_status and re.fullmatch(
                    r"open|pending|in[_ -]?progress|待处理|进行中",
                    value.strip(),
                    re.I,
                ):
                    issues.append(f"机器可读报告仍处于未完成状态：{key}={value}")

        if require_release_status and not release_status_found:
            issues.append(
                "当前交付类型要求机器报告顶层提供overall_status等正式收口状态；"
                "普通status字段不能替代交付状态合同"
            )

        if require_release_status:
            for key in ("not_yet_run", "pending_tests", "unverified_items"):
                value = payload.get(key)
                if isinstance(value, (list, tuple, dict)) and value:
                    issues.append(f"机器可读报告仍列有未完成验证项：{key}")

            placeholder = re.compile(
                r"(?:TO[_ -]?BE[_ -]?FILLED(?:.*)|TBD|UNKNOWN|PLACEHOLDER|待填写|待补充)",
                re.I,
            )

            def collect_placeholder_fields(
                value: Any,
                path: str = "",
            ) -> list[str]:
                found: list[str] = []
                if isinstance(value, Mapping):
                    for raw_key, child in value.items():
                        key = str(raw_key)
                        child_path = f"{path}.{key}" if path else key
                        if (
                            isinstance(child, str)
                            and re.search(
                                r"(?:^|_)(?:sha(?:256)?|hash)(?:_|$)|"
                                r"(?:artifact_id|agent_id|trace_index|tool_call_index)$",
                                key,
                                re.I,
                            )
                            and placeholder.fullmatch(child.strip())
                        ):
                            found.append(child_path)
                        found.extend(collect_placeholder_fields(child, child_path))
                elif isinstance(value, list):
                    for index, child in enumerate(value):
                        found.extend(
                            collect_placeholder_fields(child, f"{path}[{index}]")
                        )
                return found

            for field_path in collect_placeholder_fields(payload):
                issues.append(f"机器可读报告关键证据字段仍为占位值：{field_path}")

        records = payload.get("execution_records")
        if isinstance(records, list):
            succeeded = [
                item
                for item in records
                if isinstance(item, Mapping)
                and re.search(
                    r"success|succeeded|passed|ok",
                    str(item.get("status") or ""),
                    re.I,
                )
            ]
            allowed: set[tuple[int, int, str, str]] = set()
            for call in actual_business_calls:
                for source_hash in call.get("source_sha256", []):
                    allowed.add(
                        (
                            int(call.get("trace_index", -1)),
                            int(call.get("tool_call_index", -1)),
                            str(call.get("agent_id") or ""),
                            str(source_hash or ""),
                        )
                    )
            claimed: set[tuple[int, int, str, str]] = set()
            for index, item in enumerate(succeeded, start=1):
                recorded_hash = str(
                    item.get("source_sha256")
                    or item.get("executed_version_sha256")
                    or ""
                )
                if not recorded_hash or recorded_hash not in current_hashes:
                    issues.append(
                        f"机器可读报告成功执行记录{index}未绑定当前源码哈希"
                    )
                try:
                    key = (
                        int(item.get("trace_index", -1)),
                        int(item.get("tool_call_index", -1)),
                        str(item.get("agent_id") or ""),
                        recorded_hash,
                    )
                except (TypeError, ValueError):
                    key = (-1, -1, "", recorded_hash)
                if key not in allowed:
                    issues.append(
                        f"机器可读报告成功执行记录{index}无法绑定真实轨迹调用"
                    )
                elif key in claimed:
                    issues.append(
                        f"机器可读报告成功执行记录{index}重复声明同一真实轨迹调用"
                    )
                claimed.add(key)
        return tuple(dict.fromkeys(issues))

    def _agent_matches_deliverable_owner(self, agent_id: str, owner: str) -> bool:
        """Match the same alias/support-role ownership enforced by ToolRegistry."""

        agent = self.network.agents[agent_id]
        alias_key = str(
            self.functional_alias_assignments.get(agent_id, {}).get("alias_key") or ""
        )
        if owner.startswith("support_role:"):
            return owner.split(":", 1)[1] == agent.spec.role.value
        return bool(alias_key) and owner == alias_key

    def _logical_deliverable_owner_ids(
        self,
        logical_id: str,
        *,
        kind: str | None = None,
    ) -> tuple[str, ...]:
        """Resolve a formal deliverable to existing Agents without task mapping."""

        spec = next(
            (
                item
                for item in self.functional_alias_plan.get("logical_deliverables", [])
                if isinstance(item, Mapping)
                and item.get("logical_id") == logical_id
                and (kind is None or item.get("kind") == kind)
            ),
            None,
        )
        if not isinstance(spec, Mapping):
            return ()
        owner = str(spec.get("owner") or "")
        return tuple(
            agent_id
            for agent_id in self.network.agents
            if self._agent_matches_deliverable_owner(agent_id, owner)
        )

    def _owned_source_logical_ids(self, agent_id: str) -> tuple[str, ...]:
        return tuple(
            str(item.get("logical_id") or "")
            for item in self.functional_alias_plan.get("logical_deliverables", [])
            if isinstance(item, Mapping)
            and item.get("kind") == "source_code"
            and item.get("logical_id")
            and self._agent_matches_deliverable_owner(
                agent_id,
                str(item.get("owner") or ""),
            )
        )

    def _agent_owns_component_source(self, agent_id: str) -> bool:
        """Return True only for pre-bound modular components, not prompt assignments."""

        return any(
            isinstance(item, Mapping)
            and item.get("kind") == "source_code"
            and isinstance(item.get("component_contract"), Mapping)
            and self._agent_matches_deliverable_owner(
                agent_id,
                str(item.get("owner") or ""),
            )
            for item in self.functional_alias_plan.get("logical_deliverables", [])
        )

    def _missing_component_owner_ids(self) -> tuple[str, ...]:
        component_ids = {
            str(item.get("logical_id") or "")
            for item in self.functional_alias_plan.get("logical_deliverables", [])
            if isinstance(item, Mapping)
            and item.get("kind") == "source_code"
            and isinstance(item.get("component_contract"), Mapping)
            and item.get("logical_id")
        }
        if not component_ids or self.tool_registry is None:
            return ()
        bound_ids = {
            str(item.get("logical_id") or "")
            for item in self.tool_registry.logical_artifact_bindings()
            if item.get("valid") is True
        }
        missing_ids = component_ids - bound_ids
        return tuple(
            agent_id
            for agent_id in self.network.agents
            if missing_ids.intersection(self._owned_source_logical_ids(agent_id))
        )

    def _evidence_prerequisites_registered(self, agent_id: str) -> bool:
        """Keep missing registration out of the execution-evidence recovery path."""

        owned_ids = self._owned_source_logical_ids(agent_id)
        if owned_ids and len(self._bound_source_paths(owned_ids)) != len(owned_ids):
            return False
        agent = self.network.agents[agent_id]
        alias_key = str(
            self.functional_alias_assignments.get(agent_id, {}).get("alias_key") or ""
        )
        if agent.spec.role is Role.TESTER or alias_key == "testing":
            if not self._bound_source_paths(("primary_source",)):
                return False
        if "primary_source" in owned_ids:
            primary_spec = next(
                (
                    item
                    for item in self.functional_alias_plan.get(
                        "logical_deliverables", []
                    )
                    if isinstance(item, Mapping)
                    and item.get("logical_id") == "primary_source"
                ),
                {},
            )
            dependencies = tuple(
                str(value)
                for value in primary_spec.get("depends_on", [])
                if value
            )
            if dependencies and len(self._bound_source_paths(dependencies)) != len(
                dependencies
            ):
                return False
        return True

    def _registered_entrypoint_verifier_available(self) -> bool:
        """Return whether the deterministic Manager verifier has a real contract.

        ``verify_registered_entrypoint`` is intentionally contract-specific: it
        needs a frozen public entrypoint plus a registered verification fixture.
        Generic executable-code tasks (for example a CLI with only
        ``primary_source``) must be verified by their bound Tester, not sent to a
        diagnostic-only Manager tool that is guaranteed to reject the request.
        """

        specs = {
            str(item.get("logical_id") or ""): item
            for item in self.functional_alias_plan.get("logical_deliverables", [])
            if isinstance(item, Mapping) and item.get("logical_id")
        }
        primary = specs.get("primary_source")
        fixture = specs.get("verification_fixture")
        if not isinstance(primary, Mapping) or not isinstance(fixture, Mapping):
            return False
        public_contract = primary.get("public_contract")
        if not isinstance(public_contract, Mapping) or not str(
            public_contract.get("entrypoint") or ""
        ).strip():
            return False
        # Unit/dry-run networks may intentionally omit a ToolRegistry while
        # exercising the orchestration prompt.  The frozen plan is sufficient
        # there; real tool-backed runs additionally require valid bindings.
        if self.tool_registry is None:
            return True
        valid_ids = {
            str(item.get("logical_id") or "")
            for item in self.tool_registry.logical_artifact_bindings()
            if item.get("valid") is True
        }
        return {"primary_source", "verification_fixture"}.issubset(valid_ids)

    def _missing_preclosure_registration_ids(self) -> tuple[str, ...]:
        """Return non-report artifacts that Manager cannot create during closure."""

        required_ids = {
            str(item.get("logical_id") or "")
            for item in self.functional_alias_plan.get("logical_deliverables", [])
            if isinstance(item, Mapping)
            and str(item.get("kind") or "") in {"source_code", "fixture"}
            and item.get("logical_id")
        }
        if not required_ids or self.tool_registry is None:
            return ()
        bound_ids = {
            str(item.get("logical_id") or "")
            for item in self.tool_registry.logical_artifact_bindings()
            if item.get("valid") is True
        }
        return tuple(sorted(required_ids - bound_ids))

    def _bound_source_paths(self, logical_ids: Sequence[str]) -> tuple[str, ...]:
        if self.tool_registry is None:
            return ()
        wanted = set(logical_ids)
        return tuple(
            str(item.get("path") or "").replace("\\", "/")
            for item in self.tool_registry.logical_artifact_bindings()
            if str(item.get("logical_id") or "") in wanted
            and item.get("kind") == "source_code"
            and item.get("valid") is True
            and item.get("path")
        )

    def _required_behavior_artifact_paths(self, agent_id: str) -> tuple[str, ...]:
        """Return exact current artifacts a proof-only call must exercise."""

        owned_ids = self._owned_source_logical_ids(agent_id)
        paths = list(self._bound_source_paths(owned_ids))
        agent = self.network.agents[agent_id]
        alias_key = str(
            self.functional_alias_assignments.get(agent_id, {}).get("alias_key") or ""
        )
        if agent.spec.role is Role.MANAGER:
            return self._bound_source_paths(("primary_source",))
        if agent.spec.role is Role.TESTER or alias_key == "testing":
            paths.extend(
                path
                for path in self._bound_source_paths(("primary_source",))
                if path not in paths
            )
        # An Agent with an assigned but still-unregistered source must not be
        # redirected to whatever other Agents happened to register first.
        # The component registration recovery owns that case.  Fallback remains
        # only for backward-compatible monolithic tasks without owned logical IDs.
        if not owned_ids and not paths:
            paths.extend(self._current_code_artifact_versions())
        return tuple(dict.fromkeys(paths))

    def _entrypoints_for_artifact_paths(
        self,
        artifact_paths: Sequence[str],
    ) -> tuple[str, ...]:
        """Resolve frozen public entrypoints for the supplied registered paths."""

        if self.tool_registry is None:
            return ()
        path_to_logical_id = {
            str(item.get("path") or "").replace("\\", "/"): str(
                item.get("logical_id") or ""
            )
            for item in self.tool_registry.logical_artifact_bindings()
            if item.get("valid") is True and item.get("path")
        }
        specs = {
            str(item.get("logical_id") or ""): item
            for item in self.functional_alias_plan.get("logical_deliverables", [])
            if isinstance(item, Mapping) and item.get("logical_id")
        }
        entrypoints: list[str] = []
        for path in artifact_paths:
            spec = specs.get(path_to_logical_id.get(str(path).replace("\\", "/"), ""), {})
            contract = spec.get("public_contract") or spec.get("component_contract")
            if isinstance(contract, Mapping) and contract.get("entrypoint"):
                entrypoints.append(str(contract["entrypoint"]))
                continue
            # Monolithic code tasks often have no frozen public_contract.  Do
            # not let that metadata omission turn a hash/symbol probe into
            # execution evidence: infer callable behavior names from the actual
            # registered Python source and require an oracle tied to one call.
            if self.tool_registry is None or not str(path).lower().endswith(".py"):
                continue
            workspace = self.tool_registry.config.python_workspace_root
            if workspace is None:
                continue
            source_path = workspace / str(path)
            try:
                tree = ast.parse(source_path.read_text(encoding="utf-8"))
            except (OSError, SyntaxError, UnicodeError):
                continue
            discovered: list[str] = []
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not node.name.startswith("_") and node.name not in {
                        "build_parser",
                        "render_json",
                        "render_text",
                    }:
                        discovered.append(node.name)
                elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                    discovered.extend(
                        child.name
                        for child in node.body
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and not child.name.startswith("_")
                    )
            preferred = [
                name
                for name in discovered
                if name.casefold()
                in {
                    "main",
                    "run",
                    "execute",
                    "process",
                    "diagnose",
                    "validate",
                    "migrate",
                    "clean",
                    "add",
                    "done",
                    "list",
                }
            ]
            entrypoints.extend(preferred or discovered)
        return tuple(dict.fromkeys(entrypoints))

    def _pending_owned_formal_writes(
        self,
        agent_id: str,
    ) -> tuple[dict[str, Any], ...]:
        """Return unfinished formal bytes visible to their original owner only."""

        registry = self.agent_tool_registries.get(agent_id)
        if registry is None:
            return ()
        return tuple(registry.pending_formal_writes())

    def _missing_owned_formal_ids(
        self,
        agent_id: str,
        *,
        kinds: Sequence[str] = ("source_code", "fixture"),
    ) -> tuple[str, ...]:
        """Find required formal artifacts owned by one Agent but not registered."""

        if self.tool_registry is None:
            return ()
        bound_ids = {
            str(item.get("logical_id") or "")
            for item in self.tool_registry.logical_artifact_bindings()
            if item.get("valid") is True
        }
        wanted_kinds = set(kinds)
        return tuple(
            str(item.get("logical_id") or "")
            for item in self.functional_alias_plan.get("logical_deliverables", [])
            if isinstance(item, Mapping)
            and str(item.get("kind") or "") in wanted_kinds
            and item.get("logical_id")
            and str(item.get("logical_id") or "") not in bound_ids
            and self._agent_matches_deliverable_owner(
                agent_id,
                str(item.get("owner") or ""),
            )
        )

    def _primary_source_references_dependencies(self) -> bool:
        """Reject a nominal integration entry that ignores registered components."""

        if self.tool_registry is None:
            return True
        primary_spec = next(
            (
                item
                for item in self.functional_alias_plan.get("logical_deliverables", [])
                if isinstance(item, Mapping)
                and item.get("logical_id") == "primary_source"
            ),
            None,
        )
        dependencies = tuple(
            str(value)
            for value in (primary_spec or {}).get("depends_on", [])
            if value
        )
        if not dependencies:
            return True
        bindings = {
            str(item.get("logical_id") or ""): item
            for item in self.tool_registry.logical_artifact_bindings()
            if item.get("valid") is True
        }
        primary_binding = bindings.get("primary_source")
        if primary_binding is None or any(value not in bindings for value in dependencies):
            return False
        workspace = self.tool_registry.config.python_workspace_root
        if workspace is None:
            return False
        primary_path = workspace / str(primary_binding.get("path") or "")
        source_paths = (
            tuple(
                item
                for item in primary_path.rglob("*")
                if item.is_file()
                and item.suffix.lower() in {".py", ".js", ".ts", ".java", ".go", ".rs", ".c", ".cc", ".cpp"}
            )
            if primary_path.is_dir()
            else (primary_path,)
        )
        try:
            corpus = "\n".join(
                path.read_text(encoding="utf-8", errors="replace")
                for path in source_paths
                if path.is_file()
            ).casefold()
        except OSError:
            return False
        for logical_id in dependencies:
            relative = Path(str(bindings[logical_id].get("path") or ""))
            markers = {
                relative.as_posix().casefold(),
                relative.name.casefold(),
                relative.stem.casefold(),
            }
            if not any(marker and marker in corpus for marker in markers):
                return False
        return True

    def _manager_inspected_current_artifacts(self) -> bool:
        """Require a final Manager inspection that contains every current code hash."""

        manager_ids = {
            agent.agent_id for agent in self.network.agents_by_role(Role.MANAGER)
        }
        latest_by_manager: dict[str, AgentOutput] = {}
        for output in reversed(self.trace):
            if output.agent_id in manager_ids and output.agent_id not in latest_by_manager:
                latest_by_manager[output.agent_id] = output
        return bool(manager_ids) and manager_ids.issubset(latest_by_manager) and all(
            self._output_inspected_current_artifacts(latest_by_manager[agent_id])
            for agent_id in manager_ids
        )

    def _output_inspected_current_artifacts(self, output: AgentOutput) -> bool:
        current = self._current_code_artifact_versions()
        if not current:
            return False
        for call in reversed(output.tool_calls):
            if call.get("name") != "inspect_artifacts" or not call.get("ok"):
                continue
            try:
                payload = json.loads(str(call.get("output") or ""))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            inspected_rows = payload.get("logical_artifact_bindings")
            if not isinstance(inspected_rows, list) or not inspected_rows:
                inspected_rows = payload.get("artifacts", [])
            inspected = {
                str(item.get("path") or "").replace("\\", "/"): str(
                    item.get("sha256") or ""
                )
                for item in inspected_rows
                if isinstance(item, Mapping) and item.get("path")
            }
            if all(inspected.get(path) == sha256 for path, sha256 in current.items()):
                return True
        return False

    def _python_file_has_function(self, path: Path, function_name: str) -> bool:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeError):
            return False
        return any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == function_name
            for node in ast.walk(tree)
        )

    def _software_artifact_contract_satisfied(
        self,
        agent_id: str,
        alias_key: str,
        role: Role,
    ) -> bool:
        if self.tool_registry is None:
            return self._agent_has_execution_evidence(agent_id)
        workspace = self.tool_registry.config.python_workspace_root
        if workspace is None:
            return self._agent_has_execution_evidence(agent_id)
        current_artifacts = tuple(self._current_code_artifact_versions())
        if not current_artifacts:
            return False
        owned_ids = self._owned_source_logical_ids(agent_id)
        required_paths = list(self._bound_source_paths(owned_ids))
        if owned_ids and len(required_paths) != len(owned_ids):
            return False
        if "primary_source" in owned_ids and not self._primary_source_references_dependencies():
            return False

        # A Tester may also own one specialist component. It must prove that
        # component and independently exercise the registered integration entry.
        if role is Role.TESTER or alias_key == "testing":
            primary_paths = self._bound_source_paths(("primary_source",))
            required_paths.extend(
                path for path in primary_paths if path not in required_paths
            )

        # Backward-compatible monolithic mode: execution-capable aliases without
        # a component assignment still prove at least one current source artifact.
        if not required_paths:
            return self._agent_has_execution_evidence(agent_id, current_artifacts)
        return all(
            self._agent_has_execution_evidence(agent_id, (path,))
            for path in required_paths
        )

    def _software_worker_needs_execution_retry(
        self,
        agent_id: str,
        output: AgentOutput,
    ) -> bool:
        """Require final execution evidence from roles that own software artifacts."""

        role = self.network.agents[agent_id].spec.role
        alias_key = str(
            self.functional_alias_assignments.get(agent_id, {}).get("alias_key") or ""
        )
        execution_aliases = {
            "environment_diagnosis",
            "dependency_diagnosis",
            "code_diagnosis",
            "code_generation",
            "exercise_development",
            "testing",
            "software_integration",
        }
        owns_software_artifact = role is Role.DEVELOPER or alias_key in execution_aliases
        return owns_software_artifact and not self._software_artifact_contract_satisfied(
            agent_id,
            alias_key,
            role,
        )

    @staticmethod
    def _output_has_failed_python_execution(output: AgentOutput) -> bool:
        """A source rewrite is allowed only after an actual execution failure."""

        return any(
            str(call.get("name") or call.get("tool_name") or "") == "run_python"
            and not bool(call.get("ok", False))
            for call in output.tool_calls
        )

    def _missing_functional_alias_agent_ids(self) -> tuple[str, ...]:
        """Return bound agents that have not produced a valid alias deliverable."""

        evidenced_requirement_ids = {
            str(item.functional_requirement_id)
            for item in self.trace
            if item.functional_requirement_id
            and alias_output_sufficient(
                str(
                    self.functional_alias_assignments.get(item.agent_id, {}).get(
                        "alias_key", ""
                    )
                ),
                item.content,
            )
        }
        return tuple(
            agent_id
            for agent_id, assignment in self.functional_alias_assignments.items()
            if str(assignment.get("requirement_id") or "")
            not in evidenced_requirement_ids
        )

    async def _run_batch_with_phase(
        self,
        agent_ids: Sequence[str],
        task: str,
        upstream_by_agent: Mapping[str, Sequence[AgentOutput]],
        round_index: int,
        phase_instruction: str,
        *,
        authoritative_artifact_refresh: bool = False,
        phase_tool_names: Sequence[str] | None = None,
        phase_max_tool_rounds: int | None = None,
        phase_require_behavioral_run: bool = False,
        phase_require_owned_formal_writes: bool = False,
        phase_primary_source_first: bool = False,
    ) -> dict[str, AgentOutput]:
        outputs = await asyncio.gather(
            *(
                self._call_agent(
                    agent_id,
                    task,
                    upstream_by_agent.get(agent_id, ()),
                    round_index,
                    phase_instruction,
                    authoritative_artifact_refresh,
                    phase_tool_names,
                    phase_max_tool_rounds,
                    phase_require_behavioral_run,
                    phase_require_owned_formal_writes,
                    phase_primary_source_first,
                )
                for agent_id in agent_ids
            )
        )
        self._capture_verified_source_checkpoints()
        return {output.agent_id: output for output in outputs}


def parse_role_counts(values: Sequence[str]) -> dict[Role, int]:
    """解析重复出现的 ``--role-count role=count`` 参数。"""

    result: dict[Role, int] = {}
    # 逐个处理命令行中出现的 role=count 字符串。
    for value in values:
        # 拆分或类型转换都可能失败，因此统一捕获。
        try:
            # 只按第一个等号拆分，得到角色文本和数量文本。
            role_text, count_text = value.split("=", 1)
            # 去除空白并转小写，再转换为受约束的 Role 枚举。
            role = Role(role_text.strip().lower())
            # 把数量文本转换成整数。
            count = int(count_text)
        # 非法角色、缺少等号或非整数数量都会进入这里。
        except (ValueError, TypeError) as exc:
            # 生成全部合法角色名称，帮助用户修正参数。
            valid = ", ".join(role.value for role in Role)
            # 用统一错误格式指出正确写法和可选角色。
            raise ValueError(
                f"无效的角色数量 {value!r}；格式应为 role=count，角色可选：{valid}"
            ) from exc
        # 每种角色至少需要创建一个实例。
        if count < 1:
            # 拒绝零和负数。
            raise ValueError(f"角色 {role.value} 的数量必须大于 0")
        # 同一角色重复传参容易产生歧义，因此不允许覆盖。
        if role in result:
            # 指出被重复指定的角色。
            raise ValueError(f"角色 {role.value} 的数量被重复指定")
        # 保存校验通过的角色数量。
        result[role] = count
    # 返回可直接传给 create_agent_network 的数量映射。
    return result


def build_parser() -> argparse.ArgumentParser:
    """创建并配置命令行参数解析器。"""

    # 创建解析器，并设置 --help 中显示的程序说明。
    parser = argparse.ArgumentParser(description="实际运行 T0-T4 Agent 拓扑")
    # topology 必填，并限制为当前已实现的五种拓扑。
    parser.add_argument(
        "--topology",
        required=True,
        choices=("T0", "T1", "T2", "T3", "T4"),
    )
    # task 必填，内容会原样交给所有 Agent。
    parser.add_argument("--task", required=True, help="要交给 Agent 网络处理的任务")
    # run-id 用于生成唯一 Agent ID，默认适合手动运行。
    parser.add_argument("--run-id", default="manual-run")
    # action=append 允许多次传入不同角色的实例数量。
    parser.add_argument(
        "--role-count",
        action="append",
        default=[],
        metavar="ROLE=COUNT",
    )
    # rounds 仅影响 T3 和 T4，多轮拓扑默认执行两轮。
    parser.add_argument("--rounds", type=int, default=2, help="T3/T4 的最大协作轮数")
    # max-concurrency 控制同时发往模型服务的请求数量。
    parser.add_argument("--max-concurrency", type=int, default=4)
    # 模型名优先使用命令行，其默认值来自项目或 OpenAI 环境变量。
    parser.add_argument(
        "--model",
        default=os.getenv("AI_MODEL") or os.getenv("OPENAI_MODEL"),
    )
    # 接口地址依次兼容本项目、OpenAI 和原 MasRouter 的环境变量名。
    parser.add_argument(
        "--base-url",
        default=(
            # 本项目建议使用的接口地址变量。
            os.getenv("AI_BASE_URL")
            # OpenAI SDK 通用接口地址变量。
            or os.getenv("OPENAI_BASE_URL")
            # 兼容 MasRouter 已使用的 URL 变量。
            or os.getenv("URL")
            # 都未设置时使用 OpenAI 官方地址。
            or "https://api.openai.com/v1"
        ),
    )
    # API 密钥同样兼容三套环境变量命名。
    parser.add_argument(
        "--api-key",
        default=(
            # 本项目建议使用的密钥变量。
            os.getenv("AI_API_KEY")
            # OpenAI SDK 默认使用的密钥变量。
            or os.getenv("OPENAI_API_KEY")
            # 兼容 MasRouter 已使用的 KEY 变量。
            or os.getenv("KEY")
            # 本地无认证服务可以使用空字符串。
            or ""
        ),
    )
    # timeout 接受浮点秒数，并传入 SDK 客户端。
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-base-delay", type=float, default=2.0)
    parser.add_argument(
        "--thinking-mode",
        choices=("enabled", "disabled"),
        default=os.getenv("AI_THINKING_MODE") or None,
        help="控制执行模型的思考模式；DeepSeek 使用 thinking.type",
    )
    parser.add_argument("--enable-tools", action="store_true")
    parser.add_argument(
        "--asset",
        action="append",
        default=[],
        help="相对 ai_for_dian 根目录的任务附件；可重复传入",
    )
    parser.add_argument("--tool-workspace-read", action="store_true")
    parser.add_argument("--tool-python", action="store_true")
    parser.add_argument("--tool-web-fetch", action="store_true")
    parser.add_argument("--tool-web-search", action="store_true")
    parser.add_argument("--tool-allowed-domain", action="append", default=[])
    parser.add_argument("--tool-max-rounds", type=int, default=5)
    parser.add_argument("--tool-max-output-chars", type=int, default=20000)
    # 返回配置完成的解析器供 main 使用。
    return parser


async def async_main(args: argparse.Namespace) -> RunReport:
    """创建网络和客户端，异步执行拓扑，并保证资源被关闭。"""

    # 将命令行的 role=count 字符串转换成 Role 到数量的映射。
    role_counts = parse_role_counts(args.role_count)
    # 根据拓扑编号、运行 ID 和角色数量创建实际 Agent 网络。
    network = create_agent_network(
        # 使用命令行选择的 T0-T4。
        args.topology,
        # 使用命令行运行标识生成唯一 Agent ID。
        run_id=args.run_id,
        # 为指定角色创建一个或多个实例。
        role_counts=role_counts,
    )
    # 创建真实 OpenAI 兼容模型客户端。
    client = OpenAICompatibleClient(
        # 使用命令行或环境变量中的模型名。
        model=args.model,
        # 使用命令行或环境变量中的 API 密钥。
        api_key=args.api_key,
        # 使用命令行或环境变量中的兼容接口地址。
        base_url=args.base_url,
        # 使用用户配置的单请求超时。
        timeout=args.timeout,
        max_retries=args.max_retries,
        retry_base_delay=args.retry_base_delay,
        thinking_mode=args.thinking_mode,
    )
    prompt_domains = {
        (
            parsed.hostname.lower()[4:]
            if parsed.hostname.lower().startswith("www.")
            else parsed.hostname.lower()
        )
        for value in re.findall(r"https?://[^\s，。；、]+", args.task)
        if (parsed := urllib.parse.urlparse(value)).hostname
    }
    tool_registry = build_tool_registry(
        ToolConfig(
            enabled=args.enable_tools,
            workspace_root=Path(__file__).resolve().parent,
            asset_paths=tuple(args.asset),
            allow_workspace_read=args.tool_workspace_read,
            enable_python=args.tool_python,
            enable_web_fetch=args.tool_web_fetch,
            enable_web_search=args.tool_web_search,
            allowed_domains=tuple(
                sorted(prompt_domains | set(args.tool_allowed_domain))
            ),
            max_tool_rounds=args.tool_max_rounds,
            max_output_chars=args.tool_max_output_chars,
        )
    )
    # 把网络和模型客户端组合成可执行运行器。
    runner = AgentNetworkRunner(
        # 传入需要执行的 Agent 网络。
        network,
        # 传入真实异步模型客户端。
        client,
        # 传入模型请求并发上限。
        max_concurrency=args.max_concurrency,
        tool_registry=tool_registry,
    )
    # 无论执行成功还是异常，都必须关闭 SDK 连接池。
    try:
        # 等待整个拓扑完成并返回运行报告。
        return await runner.run(args.task, max_rounds=args.rounds)
    # finally 在正常返回和异常退出时都会执行。
    finally:
        # 释放客户端持有的 HTTP 连接资源。
        await client.close()


def main() -> None:
    """同步命令行入口：解析参数、运行事件循环并输出 JSON。"""

    # 必须在 build_parser 通过 os.getenv 读取变量之前加载 .env。
    load_environment()
    # 构建包含所有命令行选项的解析器。
    parser = build_parser()
    # 读取并校验用户传入的命令行参数。
    args = parser.parse_args()
    # 模型没有合理默认值，因此命令行和环境变量都为空时直接报错。
    if not args.model:
        # parser.error 会打印用法并以参数错误状态退出。
        parser.error("必须通过 --model、AI_MODEL 或 OPENAI_MODEL 指定模型")
    if any(
        (
            args.tool_workspace_read,
            args.tool_python,
            args.tool_web_fetch,
            args.tool_web_search,
            bool(args.tool_allowed_domain),
            bool(args.asset),
        )
    ) and not args.enable_tools:
        parser.error("使用 --asset 或任何 --tool-* 能力前必须传入 --enable-tools")
    if args.tool_max_rounds < 1 or args.tool_max_output_chars < 256:
        parser.error("工具轮数必须大于0，最大输出字符数不能小于256")
    # 将业务错误转换成简洁的命令行错误，而不是显示完整堆栈。
    try:
        # asyncio.run 创建事件循环并等待异步主函数完成。
        report = asyncio.run(async_main(args))
    # 捕获配置错误以及模型、调度运行错误。
    except (ValueError, RuntimeError) as exc:
        # 以退出码 1 结束，并向终端显示具体原因。
        parser.exit(1, f"执行失败：{exc}\n")
    # ensure_ascii=False 保留中文，indent=2 生成便于阅读的格式。
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))


# 直接运行本文件时进入 CLI；被其他模块导入时不会自动调用模型。
if __name__ == "__main__":
    # 启动同步命令行入口。
    main()
