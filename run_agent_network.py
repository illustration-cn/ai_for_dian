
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
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from delivery_profiles import alias_delivery_contract, alias_output_sufficient
from implementation_contract import (
    ContractReviewOutputError,
    IMPLEMENTATION_CONTRACT_LOGICAL_ID,
    ImplementationContractError,
    canonical_contract_json,
    contract_artifact_text,
    contract_structure_issues,
    contract_snapshot_patch_paths,
    validate_contract_snapshot_patch,
    contract_prompt,
    CONTRACT_EXPRESSION_GUIDANCE,
    contract_rule_stage_diagnostics,
    contract_rule_stage_prompt,
    extract_contract,
    require_behavior_contract,
    require_fixture_contract,
    validate_contract_revision,
    extract_contract_payload,
    extract_staged_field_patch,
    normalize_contract,
    contract_payload_hash,
    contract_patch_paths,
    diagnose_contract_candidate,
    summarize_contract_diagnostics,
    CONDITION_INPUT_GUIDANCE,
    guard_contract_patch,
    contract_recovery_kind,
    contract_static_notes,
    apply_contract_patch,
    apply_decision_coverage_patch,
    apply_final_rule_patch,
    DECISION_COVERAGE_MAX_NEW_RULES,
)
from contract_facts import effective_assignments, strict_json_loads, verify_acceptance_observations
from contract_repair import (build_repair_groups, validate_group_invariants, ledger_snapshot, group_pending_issues,
                             shared_condition_repair_groups, staged_conflict_examples, staged_rule_repair_groups,
                             staged_unresolved_repair_groups, staged_object_syntax_patch, staged_output_shape_groups,
                             validate_condition_narrowing)
from requirement_policy import contract_quality_findings, quality_assessment, priority_prompt
from handoff_policy import (
    HANDOFF_POLICY_VERSION,
    render_handoff_contract,
    render_manager_alias_bindings,
    render_shared_software_contract,
)
from policy_registry import FINAL_REMEDIATION_MAX_CYCLES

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
        json_object: bool = False,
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
                if json_object:
                    request_args["response_format"] = {"type": "json_object"}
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

    async def complete_json(self, messages: Sequence[Mapping[str, Any]]) -> ModelReply:
        """Tool-free structured phases use the provider's JSON object mode."""
        response = await self._request(messages, json_object=True)
        choice = response.choices[0]
        usage = response.usage
        return ModelReply(
            content=choice.message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            finish_reason=str(getattr(choice, "finish_reason", "") or ""),
        )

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
    contract_quality: dict[str, Any] | None = None
    contract_repair_history: tuple[dict[str, Any], ...] = ()
    contract_static_notes: tuple[dict[str, Any], ...] = ()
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
            "contract_quality": self.contract_quality,
            "contract_repair_history": list(self.contract_repair_history),
            "contract_static_notes": list(self.contract_static_notes),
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
        staged_contract_generation: bool = False,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency 必须大于 0")
        self.network = network
        self.model_client = model_client
        self.tool_registry = tool_registry
        self.functional_alias_plan = dict(functional_alias_plan or {})
        self.delivery_profiles = tuple(dict.fromkeys(str(value) for value in delivery_profiles))
        self.staged_contract_generation = staged_contract_generation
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
        self.contract_quality = quality_assessment([])
        self.contract_repair_history: list[dict[str, Any]] = []
        self.contract_static_notes: list[dict[str, Any]] = []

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
        if self.tool_registry is not None:
            self.tool_registry.verify_diagnostic_source()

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
            contract_quality=self.contract_quality,
            contract_repair_history=tuple(self.contract_repair_history),
            contract_static_notes=tuple(self.contract_static_notes),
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
        phase_json_response: bool = False,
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
        if (self.staged_contract_generation and self.implementation_contract_required
                and self.implementation_contract is None and agent.spec.role is Role.PLANNER
                and not phase_json_response):
            phase_json_response = True
            phase_tool_names = ()
            phase_instruction = contract_rule_stage_prompt()
            if upstream_text:
                phase_instruction += "\n上游协调建议（以原题为准）：\n" + self._compact_context(upstream_text, 2200)
        user_content = f"原始任务：\n{task}\n\n当前协作轮次：{round_index}"
        user_content += "\n" + priority_prompt()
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
        if self.tool_registry is not None and self.tool_registry.diagnostic_source is not None:
            path, sha256 = self.tool_registry.diagnostic_source
            root = self.tool_registry.config.python_workspace_root
            relative_path = path.relative_to(root).as_posix()
            user_content += (
                f"\n\n本次诊断已导入只读 primary_source：{relative_path}，SHA-256={sha256}。"
                "任何创建、重写或修复主源码的指令在本次诊断中均改为检查该文件。"
                "主源码 owner 应使用 register_artifact 登记上述现有路径，再按原流程完成其余产物和执行验证。"
                "Tester 和 Reviewer 仍须对当前哈希执行各自的验收。有缺陷则报告阻断。"
                "调用方式以该文件的入口声明、用法或参数定义为准。先读必要的接口段落，"
                "或使用本轨迹中同一哈希已成功调用的 argv 结构，再由本角色独立执行。"
            )
        if agent.spec.role is Role.REVIEWER and self.implementation_contract is not None:
            user_content += (
                "\n若最终BLOCKED仅由冻结契约内部矛盾造成且无源码阻断，另输出唯一"
                '```contract_blocker围栏JSON：{"scope":"contract_only","conflicts":'
                '[{"status":"confirmed","ids":["R1","R2"],'
                '"scenario":"同一输入前提","dimension":"exit_code","outcomes":[{"id":"R1","expected":"退出0","value":0},'
                '{"id":"R2","expected":"退出2","value":2}],'
                '"reason":"同一输入的互斥要求"}]}。每项ID和对应引用必须能绑定冻结契约；'
                "原文由程序按ID附加，勿自行转述引用。否则不要声明contract_only。契约不可在冻结后修改，契约阻断须保留为BLOCKED，"
                "由Planner在下一次新实验中解决，不能要求Developer选择一边或自动关闭。"
            )
        if self.implementation_contract_required:
            if self.implementation_contract is None:
                if agent.spec.role is Role.PLANNER:
                    if not self.staged_contract_generation:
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
                alias_key = str((alias_assignment or {}).get("alias_key") or "")
                if self.network.topology.topology_id == "T3" and (
                    agent.spec.role is Role.DEVELOPER or alias_key == "code_generation"
                ):
                    user_content += (
                        "\n实现公开入口前，逐项对照冻结验收事实决定其可观测来源。"
                        "业务落盘字段以真实产物为准；若契约要求拒绝且禁止写文件，仍须通过真实业务诊断"
                        "暴露该用例要求的错误字段及实际已计算的结果。若契约要求无法同时成立，交给Reviewer"
                        "明确阻断。交接时给Tester列出实际stdout JSON、输出文件或文件状态的字段路径，"
                        "不得用独立测试脚本或机器报告的自报结果替代入口证据。"
                    )
                if agent.spec.role is Role.TESTER or alias_key == "testing":
                    user_content += (
                        "\nTester的每次run_python调用必须通过参数 acceptance_case_ids 只声明"
                        "本次实际执行的一个验收用例；脚本字面包含契约SHA-256和该用例ID。"
                        "程序仅把当前源码哈希下成功的真实业务调用计入验收账本；正文列举、"
                        "未执行用例和一次调用虚报多个ID均不计入。"
                    )
                    if self.network.topology.topology_id == "T3":
                        user_content += (
                            "\n验收同时依赖业务文件、诊断或文件是否存在时，用实际路径传入 output_file，"
                            "并用 fact_sources 显式选择证据。键是冻结用例的点分事实名，值为真实 JSON Pointer"
                            "或文件状态。例如 {'output.port':'file:/port',"
                            "'error.code':'stdout:/diagnostics/0/code','output.exists':'file_exists'}。"
                            "只列当前用例需要且实现确实提供的字段；同次入口执行后由工具采集。"
                            "输出不存在时仍可采集诊断和文件状态，不能从夹具或预期补齐缺失字段。"
                            "若 stdout 自身已按契约返回全部业务事实，沿用默认捕获；真实快照和退出码规则不变。"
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
                    user_content += (
                        "\n有 expected_facts 或 checks 的用例必须用工具提供的 "
                        "observe_acceptance(module.main, args=(argv,), before={快照名:路径}, "
                        "after={快照名:路径}) 直接包裹公开入口。库接口传真实 args/kwargs；"
                        "业务 JSON 写文件时传 output_file=实际路径。"
                        "before/after 用契约声明的快照标识，路径放在 deliverables 内。"
                        "observe_acceptance 由 run_python 注入脚本全局，直接调用，无需 import 或自定义同名函数。"
                        "结构化字段和快照由程序统一核验。observe_acceptance 返回公开入口的原返回值，"
                        "CLI 通常返回整数，JSON stdout 由工具单独捕获。调用完成后直接结束脚本；"
                        "不要重复断言业务结果，也不要从应保持不变的文件读取 stdout 字段。"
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
                        spec = self._implementation_contract_case_spec(declared[0])["acceptance_case"]
                        if (spec.get("expected_facts") or spec.get("checks")) and not re.search(r"\bobserve_acceptance\s*\(", code):
                            return "结构化验收需要用 observe_acceptance 直接捕获实际业务返回值、输出和快照。"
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
                        if not self._python_code_references_artifact(code, (path,))
                    )
                    if missing_paths:
                        return (
                            "脚本必须直接引用并调用以下当前正式产物，并包含确定性行为判据"
                            "（assert、unittest、条件失败抛错或非零退出均可）："
                            + ", ".join(missing_paths)
                            + "。仅列目录、计算哈希、导入、打印符号或匹配源码文字均不算执行证据。"
                            "请调用 module.main(argv) 或公开业务接口，并对真实返回值、输出文件或"
                            "关键字段设置自动失败条件；工具将在运行后记录正式入口的实际调用。"
                        )
                    if self._python_code_is_liveness_only(code):
                        return (
                            "--help、-h 或 --version 只能证明入口存活，不能作为业务行为执行证据。"
                            "请使用一个最小真实输入调用公开业务入口，并对返回值以及实际输出文件、"
                            "返回对象或关键业务字段设置自动失败判据。"
                        )
                    if not self._python_code_has_failure_oracle(code) and not (
                        is_contract_tester and re.search(r"\bobserve_acceptance\s*\(", code)
                    ):
                        return (
                            "脚本必须包含会自动失败的行为判据（assert、unittest 或条件抛错），"
                            "只打印结果不算验证。实际入口调用和正式源码身份将在运行后由工具记录。"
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
                runtime_required_paths=(required_behavior_paths if run_python_validator else ()),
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
        if phase_json_response:
            if phase_tool_names != ():
                raise ValueError("结构化审查阶段必须显式禁用全部工具")
            # Keep role identity, but exclude ordinary handoff templates and
            # previous candidate history from this single-purpose response.
            messages = [
                {"role": "system", "content": (
                    f"你是{agent.spec.role.value}，严格执行本轮强制阶段要求。"
                    "只输出一个完整JSON对象，不输出Markdown或角色交接正文。"
                    + priority_prompt()
                )},
                {"role": "user", "content": f"原始任务：{task}\n{phase_instruction}"},
            ]
        async with self.semaphore:
            if phase_json_response:
                structured_complete = getattr(self.model_client, "complete_json", None)
                reply = await (structured_complete(messages) if callable(structured_complete)
                               else self.model_client.complete(messages))
            elif agent_tool_registry is None:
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

    def preflight_implementation_contract(self, task: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Use the same deterministic gates for a draft and for freezing."""
        diagnostics = diagnose_contract_candidate(payload)
        if diagnostics:
            raise ImplementationContractError("契约预检发现全部可独立判定问题：" +
                                              json.dumps(summarize_contract_diagnostics(diagnostics), ensure_ascii=False))
        contract = normalize_contract(payload)
        require_behavior_contract(contract)
        require_fixture_contract(contract, task=task)
        self.implementation_contract_artifact_text(contract)
        return contract

    def implementation_contract_artifact_text(self, contract: Mapping[str, Any]) -> str:
        spec = next((item for item in self.functional_alias_plan.get("logical_deliverables", [])
                     if isinstance(item, Mapping) and item.get("logical_id") == IMPLEMENTATION_CONTRACT_LOGICAL_ID), {})
        return contract_artifact_text(contract, budget=int(spec.get("size_budget_chars") or 0))

    def install_reviewed_contract(self, task: str, payload: Mapping[str, Any], expected_sha256: str) -> None:
        """Bind the approved bytes in the fresh workspace before agents run."""
        if not self.implementation_contract_required or self.tool_registry is None or self.implementation_contract is not None:
            raise ValueError("当前运行不能安装已冻结契约")
        parsed = self.preflight_implementation_contract(task, payload)
        content = self.implementation_contract_artifact_text(parsed)
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != expected_sha256:
            raise ValueError("当前执行配置生成的契约哈希与审查版本不同")
        self._freeze_implementation_contract(parsed, payload, content)

    @staticmethod
    def validate_diagnostic_replay(plan, source_sha256, contract_sha256, case_ids) -> None:
        if (
            not isinstance(plan, dict) or plan.get("schema_version") != "1"
            or plan.get("source_sha256") != source_sha256
            or plan.get("contract_sha256") != contract_sha256
            or not case_ids or not isinstance(plan.get("tester"), dict)
            or set(plan["tester"]) != set(case_ids)
        ):
            raise ValueError("验收脚本计划必须匹配候选源码、冻结契约及全部用例编号")
        scripts = [plan.get("developer"), *plan["tester"].values()]
        for code in scripts:
            if not isinstance(code, str) or not code.strip() or len(code) > 3000:
                raise ValueError("验收脚本须为不超过3000字符的非空 Python 代码")
            ast.parse(code)
        if not AgentNetworkRunner._python_code_has_failure_oracle(plan["developer"]):
            raise ValueError("Developer 独立脚本缺少可失败的业务判据")

    def install_diagnostic_replay(self, plan: dict[str, Any]) -> None:
        source = self.tool_registry.diagnostic_source if self.tool_registry else None
        if self.network.topology.topology_id != "T3" or not source or not self.implementation_contract_binding:
            raise ValueError("验收脚本计划只支持 T3 只读源码诊断")
        self.validate_diagnostic_replay(
            plan, source[1], self.implementation_contract_binding["sha256"],
            self._implementation_contract_case_ids(),
        )
        self._diagnostic_replay = plan

    async def _execute_diagnostic_replay(self, round_index: int) -> dict[str, AgentOutput]:
        plan = self._diagnostic_replay
        owners = self._logical_deliverable_owner_ids("primary_source", kind="source_code")
        testers = tuple(agent_id for agent_id in self.network.agents if self._is_acceptance_tester(agent_id))
        if len(owners) != 1 or len(testers) != 1 or owners[0] == testers[0]:
            raise ValueError("验收脚本计划需要独立且唯一的源码 owner 和 Tester")
        outputs = {}
        for agent_id, scripts in (
            (owners[0], {None: plan["developer"]}),
            (testers[0], plan["tester"]),
        ):
            registry = self.agent_tool_registries[agent_id]
            view = registry.restricted_to(
                ("run_python",), scope_suffix="diagnostic_replay",
                runtime_required_paths=tuple(self._current_code_artifact_versions()),
            ) if registry is not None else None
            if view is None:
                raise ValueError("验收脚本计划需要源码 owner 和 Tester 的 Python 工具权限")
            records = []
            for case_id, script in scripts.items():
                arguments = {"code": script}
                if case_id is not None:
                    arguments["acceptance_case_ids"] = [case_id]
                records.append(record_to_dict(await view.execute("run_python", arguments)))
            assignment = self.functional_alias_assignments.get(agent_id, {})
            result = AgentOutput(
                agent_id=agent_id, role=self.network.agents[agent_id].spec.role.value,
                round_index=round_index, prompt_tokens=0, completion_tokens=0, model_requests=0,
                content="程序在此角色的工具权限内执行操作者提供的只读诊断脚本；结论以本轨迹的实际证据判定。",
                tool_calls=tuple(records), functional_alias=assignment.get("functional_alias"),
                functional_requirement_id=assignment.get("requirement_id"),
            )
            self.trace.append(result)
            outputs[agent_id] = result
        return outputs

    def _freeze_implementation_contract(self, parsed, raw, content):
        self.implementation_contract_binding = self.tool_registry.freeze_scheduler_json_artifact(
            IMPLEMENTATION_CONTRACT_LOGICAL_ID, content,
            caller_scope=f"{self.network.topology.topology_id}/planner/alias=requirements_analysis/scheduler_contract_freeze",
        )
        self.implementation_contract = parsed
        self.contract_quality = quality_assessment(contract_quality_findings(raw))

    async def _generate_staged_contract(
        self, task: str, current: dict[str, AgentOutput], planner_id: str,
        candidate: AgentOutput | None, round_index: int,
    ) -> tuple[dict[str, Any], list[Any], list[str]]:
        async def ask(instruction: str, *, field_patch_log: dict[str, Any] | None = None) -> dict[str, Any]:
            replies = await self._run_batch_with_phase(
                (planner_id,), task, {planner_id: ()}, round_index, instruction,
                authoritative_artifact_refresh=True, phase_tool_names=(), phase_json_response=True,
            )
            current.update(replies)
            content = replies[planner_id].content
            if field_patch_log is None:
                return extract_contract_payload(content)
            patch, removed = extract_staged_field_patch(content)
            if removed:
                field_patch_log["trailing_json_closers_removed"] = removed
            return patch

        def dump(value: Any) -> str:
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

        def record(phase: str, outcome: str, error: str = "", **evidence: Any) -> None:
            self.contract_repair_history.append({"phase": phase, "outcome": outcome, "error": error, **evidence})

        rules = None
        error = "尚无Planner规则输出"
        unresolved: list[Any] = []
        repaired_decisions: set[str] = set()
        rejected_scopes: set[tuple[str, ...]] = set()
        attempted_object_patches: set[str] = set()
        rebuilt = False
        tried_behavior_rebuild = False
        tried_final_patch = False
        try:
            if candidate is not None:
                rules = extract_contract_payload(candidate.content)
        except ImplementationContractError as exc:
            error = str(exc)
            record("rules", "rejected", error)

        for attempt in range(7):
            issues = contract_rule_stage_diagnostics(rules) if rules is not None else []
            if rules is not None and any(issue["kind"] == "invalid_expression" for issue in issues):
                program_patch = staged_object_syntax_patch(rules, issues)
                if program_patch and program_patch["base_sha256"] not in attempted_object_patches:
                    attempted_object_patches.add(program_patch["base_sha256"])
                    scope = [edit["path"] for edit in program_patch["edits"]]
                    targets = [i for i in issues if i["kind"] == "invalid_expression" and i["paths"][0] in scope]
                    try:
                        normalized = apply_contract_patch(rules, program_patch, scope)
                        guard_contract_patch(rules, normalized, diagnose=contract_rule_stage_diagnostics, targets=targets)
                    except ImplementationContractError as exc:
                        record("rules", "rejected", str(exc), repair_mode="object_syntax", allowed_paths=scope)
                    else:
                        rules = normalized
                        issues = contract_rule_stage_diagnostics(rules)
                        record("rules", "candidate_staged", repair_mode="object_syntax", allowed_paths=scope,
                               program_patch=program_patch, candidate_sha256=contract_payload_hash(rules))
                        rejected_scopes.clear()
            if rules is not None and not issues:
                break
            if rules is not None and isinstance(rules.get("unresolved"), list):
                for item in rules["unresolved"]:
                    if item not in unresolved:
                        unresolved.append(item)
            unsafe = [issue for issue in issues if issue["kind"] == "unsafe_operation"]
            uncovered = [issue for issue in issues if issue["kind"] == "unlinked_decision"]
            final_patch = (not tried_final_patch and 1 <= len(unsafe) <= 2 and 1 <= len(uncovered) <= 2
                           and len(issues) == len(unsafe) + len(uncovered))
            last_repair = self.contract_repair_history[-1] if self.contract_repair_history else {}
            if attempt >= 5 and (attempt > 5 or not final_patch or last_repair.get("outcome") != "candidate_staged"):
                raise RuntimeError("Planner规则阶段未通过静态预检：" + (dump(issues) if issues else error))
            behavior_rebuild = bool(issues) and issues[0]["kind"] == "missing_input_dependent_behavior"
            if behavior_rebuild and tried_behavior_rebuild:
                raise RuntimeError("Planner业务规则重建未通过静态预检：" + error)
            groups = staged_rule_repair_groups(issues)
            targets, scope = next(((targets, fields) for targets, fields in groups if fields not in rejected_scopes),
                                  groups[0] if groups else (issues[:1], ()))
            syntax = bool(targets) and all(i["kind"] in ("invalid_predicate", "invalid_expression") for i in targets)
            coverage_only = bool(issues) and all(i["kind"] == "unlinked_decision" for i in issues)
            if coverage_only:
                targets = issues
            open_items = rules.get("unresolved") if rules is not None else None
            structural = any(issue["kind"] == "structure" and
                             (issue["paths"] != ["/unresolved"] or not isinstance(open_items, list))
                             for issue in issues)
            unresolved_group = None
            if not (syntax or structural):
                unresolved_group = next((group for group in staged_unresolved_repair_groups(open_items, unsafe)
                                         if group[1] not in rejected_scopes), None)
                if unresolved_group:
                    target, scope, resolve_items = unresolved_group
                    targets = [target]
            semantic_count = sum(i["kind"] in ("result_conflict", "output_path_overlap", "invalid_override")
                                 for i in issues)
            condition_group = None
            if rules is not None and not (coverage_only or structural or syntax or unresolved_group) and semantic_count >= 4:
                condition_group = next((group for group in shared_condition_repair_groups(rules, issues)
                                        if 2 * len(group[0]) >= semantic_count and group[1] not in rejected_scopes), None)
                if condition_group:
                    targets, scope, anchor, predicate_path = condition_group
            output_group = None
            if rules is not None and not (structural or syntax or unresolved_group or condition_group):
                output_group = next((group for group in staged_output_shape_groups(rules, issues)
                                     if 2 * len(group[0]) >= semantic_count and group[1] not in rejected_scopes), None)
                if output_group:
                    targets, scope, output_path = output_group
            rules_text = dump(rules) if rules is not None else ""
            rebuild_due = (rules is not None and bool(scope) and not rebuilt and not structural and not syntax
                           and (semantic_count >= max(4, 2 * len(rules["behavior_rules"])) or len(rejected_scopes) >= 2))
            heavy_draft = len(rules_text) > 16000 or (candidate is not None and candidate.completion_tokens >= 6144)
            rebuild = behavior_rebuild or (
                rebuild_due and not (condition_group or unresolved_group or output_group or heavy_draft or final_patch)
            )
            allowed = list(scope) if not rebuild and (syntax or not structural) else []
            if final_patch:
                targets = issues
                allowed = sorted({path for issue in unsafe for path in issue["paths"] if path.endswith(("/when", "/then"))})
            instruction = "本轮目标诊断：" + dump(targets) + "\n上次提交结果：" + error
            if rules is not None:
                instruction += "\n当前草案：" + rules_text
                if any(i["kind"] == "output_path_overlap" for i in targets):
                    instruction += ("\n保留完整业务输出对象的字段和值。把判定状态放在统一的独立结果路径；"
                                    "当两个分支应互斥时，修输入前提而不是拆平输出对象。")
                if output_group:
                    instruction += (f"\n【同一输出对象冲突】保留写入整体 {output_path} 的规则。"
                                    "只修授权的子字段规则，不得用同义键隐藏同一个业务状态的冲突。")
                if rebuild or (allowed and not syntax):
                    examples = staged_conflict_examples(rules, issues if rebuild else targets)
                    if examples:
                        instruction += ("\n程序复现的共同命中输入和不同结果：" + dump(examples)
                                        + "。按原题判断这些输入应进入的分支；修复通用条件，"
                                          "不得只排除示例字面值或把输出状态改成同义路径。")
            repair_mode = ("final_patch" if final_patch else "unresolved_patch" if unresolved_group
                           else "condition_patch" if condition_group else "coverage" if coverage_only
                           else "output_shape_patch" if output_group
                           else "behavior_rebuild" if behavior_rebuild
                           else "rebuild" if rebuild else "patch" if allowed else "format")
            repair_log = {"repair_mode": repair_mode, "targets": targets}
            if rebuild_due and heavy_draft:
                repair_log["rebuild_skipped"] = "draft_output_budget"
            try:
                if final_patch:
                    tried_final_patch = True
                    missing = {issue["decision_id"] for issue in uncovered}
                    patch = await ask(
                        "【少量剩余规则合并修复】先修可执行前提：读取或转换必须由同一规则的真实输入条件保证；"
                        "原题规定缺失时拒绝或使用默认值的，要落实对应分支，不能只让缺失输入落空。"
                        "再为缺覆盖决策提供经实际规则能观察到的结果。"
                        "有先后顺序的错误要让共同触发场景得到唯一结果，并保留能报告的具体字段。"
                        f"edits只允许修改 {dump(allowed)}，links只可追加本轮缺覆盖的decision。"
                        f"new_rules最多{DECISION_COVERAGE_MAX_NEW_RULES}条，与本轮缺覆盖或前提问题直接相关。"
                        f"当前草案哈希={contract_payload_hash(rules)}。"
                        '返回 {"base_sha256":"当前草案哈希","edits":[{"op":"set","path":"允许路径","value":修正值}],'
                        '"links":{},"new_rules":[]}。\n' + instruction
                    )
                    proposed = apply_final_rule_patch(rules, patch, allowed, missing)
                    guard_contract_patch(rules, proposed, diagnose=contract_rule_stage_diagnostics, targets=targets)
                    remaining = contract_rule_stage_diagnostics(proposed)
                    if remaining:
                        raise ImplementationContractError("合并补丁未清除全部剩余规则问题：" + dump(remaining))
                    repaired_decisions.update(missing)
                elif coverage_only:
                    missing = {issue["decision_id"] for issue in targets}
                    patch = await ask(
                        "【决策覆盖修复】只补当前未关联的决策。只有既有条件与结果已落实该决策时才能追加引用；"
                        "确需额外业务行为时添加独立且可执行的规则，不得为流程或报告要求编造行为。"
                        f"同一个决策可以由多条互斥规则覆盖，整份补丁最多新增{DECISION_COVERAGE_MAX_NEW_RULES}条。"
                        '缺失与null、类型不符分开；默认表达式写{"$op":"default","path":"input.port","value":8080}。'
                        "既有规则条件、结果和覆盖关系保持原值。返回一个JSON对象："
                        '{"base_sha256":"当前草案哈希","links":{"已有规则ID":["缺覆盖的decision ID"]},"new_rules":[]}。'
                        f"当前草案哈希={contract_payload_hash(rules)}。\n" + instruction
                    )
                    proposed = apply_decision_coverage_patch(rules, patch, missing)
                    guard_contract_patch(rules, proposed, diagnose=contract_rule_stage_diagnostics, targets=targets)
                    pending = {issue["decision_id"] for issue in contract_rule_stage_diagnostics(proposed)
                               if issue["kind"] == "unlinked_decision"}
                    repaired_decisions.update(missing - pending)
                elif rebuild:
                    if behavior_rebuild:
                        tried_behavior_rebuild = True
                        repair_log["base_sha256"] = contract_payload_hash(rules)
                    else:
                        rebuilt = True
                    affected_indices = {int(path.split("/")[2]) for issue in issues for path in issue["paths"]
                                        if re.match(r"/behavior_rules/\d+/", path)}
                    protected_rules = {row["id"]: row for index, row in enumerate(rules["behavior_rules"])
                                       if not behavior_rebuild and index not in affected_indices and isinstance(row, dict)
                                       and isinstance(row.get("id"), str)}
                    rebuild_instruction = (
                        "【业务规则重建】依据原题写出程序对实际输入的处理规则。至少一条通用规则应能让"
                        "两组不同合法输入得到不同的、可核验的业务结果。保留必要的拒绝分支。"
                        "工作区权限、协作阶段和复测通过状态由运行器与执行证据校验；"
                        "不得仅把这些流程状态放进输入来决定业务产物。"
                        if behavior_rebuild else
                        "【关联分支重建】当前多条规则的触发条件和结果交叠。先把输入格式和版本分开，"
                        "再成组处理成功、各错误及共同触发的错误。优先去掉重复的分支表达，"
                        "给每个输入指定唯一的结果。"
                    )
                    preserved_fields = "objective、decisions、invariants及unresolved" if behavior_rebuild else (
                        "objective、decisions及invariants"
                    )
                    proposed = await ask(contract_rule_stage_prompt() + "\n" + rebuild_instruction
                        + f"保留{preserved_fields}的原值。"
                        "保留未涉及规则的ID和完整内容，规则ID列表=" + dump(sorted(protected_rules))
                        + "。只提交规则草案，不提交验收用例。\n其他分组的代表诊断："
                        + dump([group[:2] for group, fields in groups[:6] if fields != scope])
                        + "\n" + instruction)
                    protected_fields = ("objective", "decisions", "invariants", "unresolved") if behavior_rebuild else (
                        "objective", "decisions", "invariants"
                    )
                    if any(proposed.get(key) != rules[key] for key in protected_fields):
                        raise ImplementationContractError(f"规则重建不得改写{preserved_fields}")
                    remaining = contract_rule_stage_diagnostics(proposed)
                    if len(remaining) >= len(issues):
                        raise ImplementationContractError("规则重建未减少预检问题")
                    new_rows = proposed.get("behavior_rules")
                    if not isinstance(new_rows, list):
                        raise ImplementationContractError("规则重建缺少行为规则")
                    new_rules = {row["id"]: row for row in new_rows if isinstance(row, dict)
                                 and isinstance(row.get("id"), str)}
                    if any(new_rules.get(key) != row for key, row in protected_rules.items()):
                        raise ImplementationContractError("规则重建不得改写未涉及诊断的规则")
                    guard_contract_patch(rules, proposed, diagnose=contract_rule_stage_diagnostics)
                elif allowed:
                    if unresolved_group:
                        instruction += (
                            "\n【关联未决事项修复】同时修复上述规则和它直接关联的未决事项。"
                            "若要报告未知字段，从真实业务对象的额外键派生结果，可用"
                            '{"$op":"preserve_unknown","path":"input","known":["port"]}，'
                            "不能复制没有来源的字段名。只有规则已落实该事项时才从/unresolved删除它，"
                            "其余事项原样保留。本轮允许处理的事项：" + dump(resolve_items)
                        )
                    if condition_group:
                        instruction += (f"\n【共同前提补丁】规则 {anchor} 与这些规则只有 {predicate_path} 的适用范围需要区分。"
                                        "保持该规则及结果不变；若原题要求它处理此分支，对各相关when补齐统一前提。"
                                        "原有条件均须保留。")
                    patch = await ask(instruction + "\n本轮只返回字段补丁。"
                        + ("只修改列出的规则及其未决事项，保留其余行为。"
                           if unresolved_group else
                           "在一份补丁中修复尽可能多的目标语法；所有有效条件、结果和值须保留，只纠正语法。"
                           '缺失写{"$present":false}，没有$missing；$int_range的min/max为整数。'
                           '布尔类型判断写{"$type":"boolean"}，不要用$convertible:boolean。'
                           + CONDITION_INPUT_GUIDANCE
                           + CONTRACT_EXPRESSION_GUIDANCE if syntax else
                           "本轮同期修复共享规则的冲突。核对条件分别成立与共同成立的情况，"
                           "保留原题规定的分支与错误处理。不要删除触发前提或通过改名避开冲突。"
                           "同一结果字段只由合适的终结分支写入。")
                        + f"base_sha256={contract_payload_hash(rules)}；只允许修改 {dump(allowed)}。"
                        '返回 {"base_sha256":"上述哈希","edits":[{"op":"set","path":"允许路径","value":修正值}]}。',
                        field_patch_log=repair_log)
                    proposed = apply_contract_patch(rules, patch, allowed,
                                                    resolve_items=resolve_items if unresolved_group else ())
                    if condition_group:
                        validate_condition_narrowing(rules, proposed, patch["edits"], predicate_path=predicate_path)
                    guard_contract_patch(rules, proposed, diagnose=contract_rule_stage_diagnostics, targets=targets)
                else:
                    proposed = await ask(contract_rule_stage_prompt() + "\n" + instruction)
                    if rules is not None:
                        invalid_fields = {path.split("/")[1] for issue in issues for path in issue["paths"]}
                        for key in ("objective", "decisions", "invariants"):
                            if rules.get(key) and key not in invalid_fields and proposed.get(key) != rules[key]:
                                raise ImplementationContractError(f"规则阶段格式修复不得改写已有 {key}")
                        if rules.get("unresolved") == [] and all(
                            issue["kind"] == "structure" and not issue["paths"] for issue in issues
                        ) and proposed.get("behavior_rules") != rules.get("behavior_rules"):
                            raise ImplementationContractError("规则阶段外层结构修复不得改写行为规则")
                rules = proposed
                error = ""
                rejected_scopes.clear()
                record("rules", "candidate_staged", candidate_sha256=contract_payload_hash(rules), allowed_paths=allowed,
                       **repair_log)
            except ImplementationContractError as exc:
                error = str(exc)
                if allowed:
                    rejected_scopes.add(scope)
                record("rules", "rejected", error, allowed_paths=allowed,
                       **repair_log)

        rule_hash = contract_payload_hash(rules)
        record("rules", "preflight_passed", candidate_sha256=rule_hash)
        fixture_request = (
            "【验收夹具阶段】规则已通过静态预检。只返回一个对象，唯一字段为 acceptance_cases。"
            '每项为{"id":"AC1","rule_ids":["R1"],"when":"实际操作","fixture":{"input":{"port":"8080"}}}。'
            "每个夹具只代表一个真实执行阶段，填写完整输入和规则读取的客观事实。"
            "每条规则和每个decision都须覆盖，通用转换规则须有不同合法值。程序从规则派生期望。"
            '文件快照用可选 checks:[{"op":"same_sha256","before":"input_before","after":"input_after"}]，'
            "还支持same_bytes和json_equal。不得提交规则、额外期望或decision_ids。\n"
            + ("本轮补齐的decision为 " + dump(sorted(repaired_decisions))
               + "。逐项阅读requirement；每个独立结果分支都要有单独夹具和对应规则。"
                 "若条款区分缺失、显式null、类型不符或正常值，分别造真实输入并覆盖各自结果。\n"
               if repaired_decisions else "")
            + CONDITION_INPUT_GUIDANCE + "\n已通过预检的规则：" + dump(rules)
        )
        protected: dict[str, Any] = {}
        error = ""
        for _ in range(3):
            try:
                reply = await ask(fixture_request + ("\n上次提交结果：" + error + "\n已通过局部检查的夹具须保留：" + dump(protected) if error else ""))
                if reply.keys() != {"acceptance_cases"} or not isinstance(reply["acceptance_cases"], list):
                    raise ImplementationContractError("夹具阶段只能提交 acceptance_cases 数组")
                cases = reply["acceptance_cases"]
                if any(case not in cases for case in protected.values()):
                    raise ImplementationContractError("夹具修复改写了已通过局部检查的用例")
                combined = {**rules, "acceptance_cases": cases}
                issues = diagnose_contract_candidate(combined)
                invalid_indexes = {int(path.split("/")[2]) for issue in issues for path in issue["paths"]
                                   if re.match(r"/acceptance_cases/\d+(?:/|$)", path)}
                if issues and not any(issue["kind"] == "full_validation" for issue in issues):
                    protected.update({case["id"]: case for i, case in enumerate(cases)
                                      if i not in invalid_indexes and isinstance(case, dict)
                                      and isinstance(case.get("id"), str)})
                self.preflight_implementation_contract(task, combined)
                record("fixtures", "preflight_passed", candidate_sha256=contract_payload_hash(combined), rules_sha256=rule_hash,
                       coverage_decisions=sorted(repaired_decisions))
                return combined, unresolved, sorted(repaired_decisions)
            except ImplementationContractError as exc:
                error = str(exc)
                record("fixtures", "rejected", error, rules_sha256=rule_hash)
        raise RuntimeError("Planner夹具阶段未通过正式契约预检：" + error)

    async def _ensure_implementation_contract(
        self,
        task: str,
        outputs: Mapping[str, AgentOutput],
        *,
        round_index: int,
        review_only: bool = False,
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
        revision_base: dict[str, Any] | None = None
        revision_ids: set[str] = set()
        raw_base: dict[str, Any] | None = None
        patch_paths: list[str] = []
        active_group = None
        group_baseline = None
        initial_issues = None
        previous_issues = None

        def parse_freezable_contract(content: str) -> dict[str, Any]:
            nonlocal raw_base
            raw_base = extract_contract_payload(content)
            self.contract_static_notes = contract_static_notes(raw_base)
            self.contract_quality = quality_assessment(contract_quality_findings(raw_base))
            contract = self.preflight_implementation_contract(task, raw_base)
            if revision_base is not None:
                validate_contract_revision(revision_base, contract, revision_ids)
            return contract

        candidate = latest_candidate()
        if self.staged_contract_generation and not review_only:
            raw_base, resolved_items, coverage_decisions = await self._generate_staged_contract(
                task, current, planner_id, candidate, round_index,
            )
            parsed = parse_freezable_contract(json.dumps(raw_base, ensure_ascii=False))
            review_error = await self._review_contract_consistency(
                task, parsed, current, round_index=round_index, resolved_items=resolved_items,
                coverage_decisions=coverage_decisions,
            )
            if review_error is not None:
                revised = await self._repair_staged_review_conflict(
                    task, current, planner_id, round_index, raw_base, parsed, review_error,
                )
                if revised is not None:
                    parsed = parse_freezable_contract(json.dumps(revised, ensure_ascii=False))
                    review_error = await self._review_contract_consistency(
                        task, parsed, current, round_index=round_index, resolved_items=resolved_items,
                        coverage_decisions=coverage_decisions,
                    )
            if review_error is not None:
                self.contract_repair_history.append({"phase": "review", "outcome": "rejected", "error": review_error})
                raise RuntimeError("Planner契约未通过独立冻结审查：" + review_error)
            frozen_text = self.implementation_contract_artifact_text(parsed)
            self._freeze_implementation_contract(parsed, raw_base, frozen_text)
            current[planner_id] = replace(current[planner_id], content=(
                "程序合并规则和验收夹具、完成独立审查后冻结的契约：\n"
                "```implementation_contract\n" + frozen_text + "```"
            ))
            return current
        if candidate is not None:
            try:
                parsed = parse_freezable_contract(candidate.content)
            except ImplementationContractError as exc:
                error_text = str(exc)

        # Formatting failures (multiple fences / malformed JSON) and semantic
        # closure failures (unknown or uncovered decisions) have independent
        # bounded budgets.  Otherwise two formatting mistakes can consume the
        # only chances before the model ever receives the first semantic error.
        format_recoveries = 0
        structure_recoveries = 0
        snapshot_recoveries = 0
        semantic_recoveries = 0
        total_recoveries = 0
        t3_replans = 0
        semantic_replanned = False
        t3_review_context = {}
        t3_recovery = self.network.topology.topology_id == "T3"
        snapshot_schema = (
            'checks 只能是数组，例如 [{"op":"same_sha256","before":"input_before","after":"input_after"}]。'
            "op 仅允许 same_bytes、same_sha256、json_equal；before/after 是不同的真实快照标识。"
            "业务返回码和 JSON 字段由规则派生。已有合法快照检查必须保留。"
        )

        def recovery_kind(message: str) -> str:
            if message.startswith("补丁快照字段无效"):
                return "format"
            return contract_recovery_kind(message)

        while True:
            if parsed is not None:
                review_error = await self._review_contract_consistency(
                    task, parsed, current, round_index=round_index, **t3_review_context
                )
                if review_error is None:
                    break
                error_text = review_error
                revision_base = parsed
                revision_ids = set(re.findall(r"(?<![A-Za-z0-9_])(?:D|AC|R)\d+(?![A-Za-z0-9_])", review_error))
                parsed = None
            if review_only or total_recoveries >= 4:
                break
            unresolved_replan = t3_recovery and raw_base is not None and raw_base.get("unresolved") != []
            if raw_base is not None and revision_base is None and not semantic_replanned:
                issues = diagnose_contract_candidate(raw_base)
                semantic_replan = not any(
                    i["kind"] in {"structure", "invalid_predicate", "invalid_expression"} for i in issues
                ) and (
                    any(i["kind"] == "output_path_overlap" for i in issues)
                    or any(i["kind"] == "result_conflict" and not i.get("valid_override_directions") for i in issues)
                    or (semantic_recoveries >= 2 and bool(issues))
                    or (error_text.startswith("紧凑契约超过登记预算")
                        and not contract_patch_paths(raw_base, error_text))
                )
            else:
                semantic_replan = False
            if unresolved_replan or semantic_replan:
                if unresolved_replan:
                    if t3_replans >= 2:
                        break
                    t3_replans += 1
                else:
                    semantic_replanned = True
                total_recoveries += 1
                baseline = raw_base
                unresolved = baseline.get("unresolved")
                issues = diagnose_contract_candidate(baseline)
                groups = build_repair_groups(baseline, issues)
                instruction = (
                    "字段补丁无法处理顶层 unresolved 缺失、类型异常或非空的问题。本轮输出一份完整候选JSON，"
                    "先在规则和用例中明确每项未决事项的处理。仅在有原题依据并已经落实到规则与用例时才清空unresolved。"
                    "确实无法确认的事项继续留在unresolved。"
                    if unresolved_replan else
                    "本轮从本次任务的原始要求和当前草案重建行为分支，只输出一份完整候选JSON。"
                    "不要继续堆叠字段补丁或借用任何历史题目的契约。先划分完整成功分支与失败分支，再定义字段映射。"
                    "如果两个错误可同时成立，按原题明确优先级或聚合结果，并覆盖共同命中的真实夹具。"
                    "同一对象只采用整对象构造或子字段赋值一种表达。复制或转换必须有相应输入前提。"
                    "覆盖关系只在例外条件确实严格细化时使用；否则拆分互斥条件。"
                )
                recovered = await self._run_batch_with_phase(
                    (planner_id,), task, {planner_id: ()}, round_index,
                    instruction
                    + "保留目标、不变量、原有decision需求和全部AC编号顺序；保留已通过夹具的预期和检查。"
                    "候选须经过静态预检和既有Reviewer确认。"
                    + ("本轮超出登记预算，优先消除重复表达并合并等价规则；不得丢失用例和已确认行为。"
                       if error_text.startswith("紧凑契约超过登记预算") else "")
                    + snapshot_schema + "\n上次错误：" + error_text
                    + "\n程序诊断：" + json.dumps(summarize_contract_diagnostics(issues), ensure_ascii=False)
                    + "\n原候选：" + json.dumps(baseline, ensure_ascii=False, separators=(",", ":"))
                    + "\n" + contract_prompt(json_only=True),
                    authoritative_artifact_refresh=True, phase_tool_names=(), phase_json_response=True,
                )
                current.update(recovered)
                try:
                    proposed = extract_contract_payload(recovered[planner_id].content)
                    preflight = self.preflight_implementation_contract(task, proposed)
                    for key in ("objective", "invariants"):
                        if proposed.get(key) != baseline.get(key):
                            raise ImplementationContractError(f"完整候选恢复不得改写 {key}")
                    for key in ("decisions", "acceptance_cases"):
                        old = [row["id"] for row in baseline[key]]
                        if [row["id"] for row in proposed[key]][:len(old)] != old:
                            raise ImplementationContractError(f"完整候选恢复必须保留 {key} 的编号顺序")
                    if isinstance(unresolved, list) and unresolved and proposed.get("behavior_rules") == baseline.get("behavior_rules"):
                        raise ImplementationContractError("T3 未决事项必须落实到行为规则，不能只清空 unresolved")
                    malformed = {path for issue in contract_structure_issues(baseline) for path in issue["paths"]}
                    for index, row in enumerate(baseline["acceptance_cases"]):
                        if row.get("checks") and f"/acceptance_cases/{index}/checks" not in malformed:
                            if proposed["acceptance_cases"][index].get("checks") != row["checks"]:
                                raise ImplementationContractError(f"完整候选恢复须保留 {row['id']} 的快照检查")
                    validate_group_invariants(baseline, proposed, groups[0] if groups else {"protected_case_indices": []})
                    raw_base, parsed = proposed, preflight
                    active_group, group_baseline, patch_paths = None, None, []
                    if isinstance(unresolved, list) and unresolved:
                        t3_review_context = {"resolved_items": unresolved}
                    self.contract_static_notes = contract_static_notes(proposed)
                    self.contract_quality = quality_assessment(contract_quality_findings(proposed))
                    self.contract_repair_history.append({
                        "outcome": "replan_ready_for_review", "candidate_sha256": contract_payload_hash(proposed),
                    })
                except (ValueError, KeyError, TypeError) as exc:
                    error_text = str(exc)
                    self.contract_repair_history.append({
                        "outcome": "replan_rejected", "error": error_text,
                        "candidate_sha256": contract_payload_hash(baseline),
                    })
                continue
            snapshot_paths = contract_snapshot_patch_paths(raw_base) if raw_base is not None else []
            if raw_base is not None and active_group is None and not snapshot_paths:
                current_issues = diagnose_contract_candidate(raw_base)
                if initial_issues is None:
                    initial_issues = current_issues
                groups = build_repair_groups(raw_base, current_issues)
                active_group = groups[0] if groups else None
                group_baseline = json.loads(json.dumps(raw_base))
            kind = recovery_kind(error_text)
            if (
                active_group is not None
                and (kind != "format" or error_text.startswith("契约补丁路径校验失败"))
                and not error_text.startswith("补丁引入新错误")
            ):
                scoped = group_pending_issues(raw_base, active_group, diagnose_contract_candidate(raw_base))
                if scoped:
                    kind = recovery_kind("当前修复组诊断：" + json.dumps(scoped, ensure_ascii=False))
            if snapshot_paths:
                if snapshot_recoveries >= 2:
                    break
                snapshot_recoveries += 1
                patch_paths = snapshot_paths
                active_group = None
                kind = "snapshot"
                kind_attempt = snapshot_recoveries
            elif kind == "format":
                if format_recoveries >= 2:
                    break
                format_recoveries += 1
                kind_attempt = format_recoveries
                kind_instruction = (
                    "这是格式恢复：正文中不要出现任何围栏示例、旧契约副本或第二个JSON代码块；"
                    "只在回复最末尾输出一份implementation_contract围栏。"
                )
            elif kind == "structure":
                if structure_recoveries >= 2:
                    break
                structure_recoveries += 1
                kind_attempt = structure_recoveries
                kind_instruction = (
                    "这是结构恢复：只修复列出的字段缺失、类型或受限语法错误。"
                    "rationale可省略，不编造理由；保留业务规则语义。"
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
            if raw_base is not None:
                if not patch_paths:
                    structural_issues = [
                        i for i in group_pending_issues(
                            raw_base, active_group, diagnose_contract_candidate(raw_base),
                        )
                        if i["kind"] in {"structure", "invalid_predicate", "invalid_expression"}
                    ] if active_group and kind == "structure" else []
                    if structural_issues:
                        patch_paths = contract_patch_paths(raw_base, json.dumps(structural_issues, ensure_ascii=False))
                    else:
                        patch_paths = active_group["paths"] if active_group else contract_patch_paths(raw_base, error_text)
                if not patch_paths:
                    raise RuntimeError("候选JSON已保留，但当前诊断无法生成安全字段补丁范围：" + error_text)
            context = tuple(
                item for agent_id, item in current.items() if agent_id != planner_id
            )
            recovered = await self._run_batch_with_phase(
                (planner_id,),
                task,
                {planner_id: context},
                round_index,
                ((
                    "这是基于原始JSON候选的定向补丁恢复。本轮只修已有且格式错误的文件快照，不调用工具。"
                    f"base_sha256={contract_payload_hash(raw_base)}；允许路径="
                    + json.dumps(snapshot_paths, ensure_ascii=False)
                    + "。只用 op=set；不要删除或修改其他字段。"
                    + snapshot_schema
                    + "原 checks 内的退出码、输出内容等业务断言不能当作快照。业务规则的修复留给后续阶段。"
                    + '只输出紧凑JSON对象 {"base_sha256":"上述哈希","edits":[{"op":"set","path":"允许的字段","value":[]}]}。'
                    + "原始候选：" + json.dumps(raw_base, ensure_ascii=False, separators=(",", ":"))
                ) if snapshot_paths else (
                    "这是基于原始JSON候选的定向补丁恢复。不要重写完整契约，不调用工具。"
                    f"第{kind_attempt}次{kind}恢复；当前错误：{error_text}。"
                    "下一份补丁仅能使用下面的完整允许路径列表，每条至多一次。诊断或示例提到的其他"
                    "路径不增加权限。若上一份包含越权项，删除该项并重新提交本组的合法修改。"
                    + ("超预算时只可精简或删除列表中已存在的可选 rationale；禁止新增说明。"
                       if error_text.startswith("紧凑契约超过登记预算") else "")
                    + f"base_sha256={contract_payload_hash(raw_base)}；允许路径="
                    + json.dumps(patch_paths, ensure_ascii=False)
                    + "；当前修复组=" + json.dumps({k: active_group[k] for k in (
                        "id", "targets", "resources", "tier", "protected_case_indices")}
                        if active_group else None, ensure_ascii=False)
                    + "。只修复本组及必要依赖；保留已有requirement及受保护夹具。补充规则覆盖时，可追加夹具确实命中且不改变预期结果的引用。"
                    "本组可分步推进，但目标全解决才算完成。"
                    + '。只输出JSON对象{"base_sha256":"上述哈希","edits":[{"op":"set",'
                    '"path":"允许的字段路径","value":"替换值"}]}。只有现有可选字段允许用op=remove；'
                    "缺失字段不能删除，合法 checks 必须保留。"
                    "字段值必须符合契约schema；overrides是ID字符串数组，例外条件放自身when。"
                    '替换规则when时使用[{"path":"属性路径","predicate":条件}]数组；'
                    "同路径多条件写多个条目，由程序逻辑与合并，不得重复JSON对象键。"
                    "指定修复目标是当前候选诊断条目；本次必须解决至少一条，保留同一错误只改说明会被拒绝。"
                    '否定类型写{"$not":{"$type":"string"}}，不能把$not放在$type里面。'
                    '整数转换用{"$convertible":"integer"}，范围用{"$int_range":{"min":0}}；'
                    "number包含整数和小数，不能表示仅小数。不能引用无来源的虚拟标记。"
                    '输出字段用output.port等点分路径；构造整个对象用{"$op":"object","fields":{"port":{"$op":"int","path":"input.port"}}}。'
                    "不要同时赋值output与output.port；嵌套表达式不能放在普通字面对象内。"
                    "不能修改未授权字段，不能新增/删除整个条目，不能改objective/invariants。"
                    + snapshot_schema
                    + CONDITION_INPUT_GUIDANCE + "原始候选："
                    + json.dumps(raw_base, ensure_ascii=False, separators=(",", ":"))
                ) if raw_base is not None else (
                    f"这是统一实现契约的第{kind_attempt}次{kind}恢复（总恢复"
                    f"{total_recoveries}/4）。上一份输出无效：{error_text}。"
                    + kind_instruction
                    + ("本次允许修订的条目ID=" + json.dumps(sorted(revision_ids))
                       + "；程序会拒绝无关条目、objective及invariants的改写。"
                       if revision_base is not None else "")
                    + "本恢复阶段使用接口JSON对象模式，只输出完整紧凑JSON对象，不加Markdown围栏；"
                    "不要重写规格正文、示例、表格、解释或交接说明。契约本身就是完整需求规格。"
                    "沿用上一候选的接口、字段和decision ID，针对已报告错误修正，避免每次重设计。"
                    "用简短rationale消除重复叙述，目标JSON不超过10000字符，确保在输出额度内闭合；"
                    "不能通过删除必答规则或AC覆盖来缩短。"
                    "必须消除全部unresolved，明确所有会影响实现与测试的接口、字段、默认值、转换、"
                    "错误和验收预期。不得调用工具或引用尚未冻结的源码作为标准。"
                    + "\n契约schema与规则要求如下："
                    + contract_prompt(json_only=True)
                    + "\n本阶段只输出裸JSON对象，不加代码围栏、不写规格正文。"
                )),
                authoritative_artifact_refresh=True,
                phase_tool_names=(),
                phase_json_response=True,
            )
            current.update(recovered)
            candidate = recovered[planner_id]
            try:
                if raw_base is not None:
                    patch = strict_json_loads(candidate.content)
                    updated = apply_contract_patch(raw_base, patch, patch_paths)
                    edited = {edit["path"] for edit in patch["edits"]}
                    if snapshot_paths:
                        validate_contract_snapshot_patch(raw_base, updated, sorted(edited))
                    invalid_checks = edited.intersection(contract_snapshot_patch_paths(updated))
                    if invalid_checks:
                        raise ImplementationContractError(
                            "补丁快照字段无效：" + json.dumps(sorted(invalid_checks)) + "。" + snapshot_schema
                        )
                    try:
                        guard_contract_patch(raw_base, updated)
                        if active_group is not None:
                            validate_group_invariants(group_baseline, updated, active_group)
                    except ImplementationContractError as exc:
                        # Preserve the original hash and scope on rejection.
                        error_text = str(exc) + "；当前候选问题：" + json.dumps(
                            summarize_contract_diagnostics(diagnose_contract_candidate(raw_base)), ensure_ascii=False)
                        parsed = None
                        self.contract_repair_history.append({"group_id": active_group["id"] if active_group else None,
                            "outcome": "rejected", "error": str(exc), "candidate_sha256": contract_payload_hash(raw_base),
                            "proposed_ledger": ledger_snapshot(initial_issues or [], diagnose_contract_candidate(updated), previous_issues),
                            "ledger": ledger_snapshot(initial_issues or [], diagnose_contract_candidate(raw_base), previous_issues)})
                        continue
                    next_issues = diagnose_contract_candidate(updated)
                    group_complete = active_group is None or not group_pending_issues(updated, active_group, next_issues)
                    try:
                        parsed = parse_freezable_contract(json.dumps(updated, ensure_ascii=False))
                        error_text = ""
                    except ImplementationContractError as exc:
                        parsed = None
                        error_text = str(exc)
                    self.contract_repair_history.append({"group_id": active_group["id"] if active_group else None,
                        "outcome": "complete" if parsed is not None else "candidate_staged",
                        "error": error_text,
                        "candidate_sha256": contract_payload_hash(updated),
                        "pending_group_issues": group_pending_issues(updated, active_group, next_issues) if active_group else [],
                        "ledger": ledger_snapshot(initial_issues or [], next_issues, previous_issues)})
                    previous_issues = next_issues
                    if group_complete:
                        active_group = None
                    patch_paths = []
                else:
                    parsed = parse_freezable_contract(candidate.content)
            except ImplementationContractError as exc:
                parsed = None
                error_text = str(exc)
                self.contract_repair_history.append({"group_id": active_group["id"] if active_group else None,
                    "outcome": "validation_failed", "error": error_text,
                    "allowed_paths": list(patch_paths),
                    "candidate_sha256": contract_payload_hash(raw_base) if raw_base is not None else None})
            except (ValueError, TypeError) as exc:
                parsed = None
                error_text = "契约补丁JSON不可解析：" + str(exc)
                self.contract_repair_history.append({"group_id": active_group["id"] if active_group else None,
                    "outcome": "parse_failed", "error": error_text,
                    "candidate_sha256": contract_payload_hash(raw_base) if raw_base is not None else None})
        if parsed is None:
            raise RuntimeError("Planner无法形成可冻结的统一实现契约：" + error_text)

        frozen_text = self.implementation_contract_artifact_text(parsed)
        self._freeze_implementation_contract(parsed, raw_base, frozen_text)
        if planner_id in current:
            current[planner_id] = replace(current[planner_id], content=(
                "程序按Planner字段补丁合并并校验后的冻结契约（原始补丁保存在trace）：\n"
                "```implementation_contract\n" + frozen_text + "```"
            ))
        return current

    async def _repair_staged_review_conflict(
        self, task: str, current: dict[str, AgentOutput], planner_id: str, round_index: int,
        raw: dict[str, Any], baseline: dict[str, Any], review_error: str,
    ) -> dict[str, Any] | None:
        # Only verified, structured Reviewer conflicts authorize a correction.
        prefix = "契约一致性检查未通过：["
        if not review_error.startswith(prefix):
            return None
        conflicts = strict_json_loads(review_error[len(prefix) - 1:])
        conflict_ids = set(conflicts[0]["ids"])
        allowed = [f"/behavior_rules/{index}/{field}"
                   for index, rule in enumerate(raw["behavior_rules"]) if rule["id"] in conflict_ids
                   for field in ("when", "then", "overrides")]
        if not allowed:
            return None
        instruction = (
            "仅修复独立审查确认的这一项冲突。保留未涉及规则、用例输入和文件检查。"
            f"base_sha256={contract_payload_hash(raw)}；只允许路径={json.dumps(allowed)}。"
            '只输出 {"base_sha256":"上述哈希","edits":[{"op":"set","path":"允许路径","value":修正值}]}。'
            "\n已验证冲突：" + json.dumps(conflicts[0], ensure_ascii=False)
            + "\n原候选：" + json.dumps(raw, ensure_ascii=False, separators=(",", ":"))
        )
        replies = await self._run_batch_with_phase(
            (planner_id,), task, {planner_id: ()}, round_index, instruction,
            authoritative_artifact_refresh=True, phase_tool_names=(), phase_json_response=True,
        )
        current.update(replies)
        try:
            updated = apply_contract_patch(raw, extract_contract_payload(replies[planner_id].content), allowed)
            revised = self.preflight_implementation_contract(task, updated)
            validate_contract_revision(baseline, revised, conflict_ids)
        except ImplementationContractError as exc:
            self.contract_repair_history.append({"phase": "review_patch", "outcome": "rejected", "error": str(exc), "allowed_paths": allowed})
            return None
        self.contract_repair_history.append({"phase": "review_patch", "outcome": "ready_for_review",
                                            "candidate_sha256": contract_payload_hash(updated), "allowed_paths": allowed})
        return updated

    async def _review_contract_consistency(
        self, task: str, contract: Mapping[str, Any],
        outputs: Mapping[str, AgentOutput], *, round_index: int,
        resolved_items: Sequence[Any] = (),
        coverage_decisions: Sequence[str] = (),
    ) -> str | None:
        """Audit before freezing, using an existing review/testing role."""
        reviewers = self.network.agents_by_role(Role.REVIEWER)
        if not reviewers:
            reviewers = self.network.agents_by_role(Role.TESTER)
        if not reviewers:
            return "契约一致性检查缺少既有Reviewer或Tester角色"
        agent_id = reviewers[0].agent_id
        coverage_facts = {
            case["id"]: case.get("expected_facts", {})
            for case in contract.get("acceptance_cases", ())
            if set(case.get("decision_ids", ())).intersection(coverage_decisions)
        }
        instruction = (
            "【冻结前契约一致性检查】只审查下面尚未冻结的候选，不运行源码或改写契约。"
            "比较一般规则与例外、同输入退出码和写盘结果。conflicts只放确认冲突；"
            "待明确或非冲突放observations，不阻断。不能把未声明的容忍行为自动判为矛盾。"
            "只输出JSON：consistent为是否无确认冲突；conflicts和observations均为数组。"
            '确认冲突格式：{"status":"confirmed","ids":["D1","AC1"],'
            '"scenario":"同一输入及相同路径存在状态",'
            '"dimension":"exit_code","outcomes":[{"id":"D1","expected":"退出0","value":0},'
            '{"id":"AC1","expected":"退出2","value":2}],'
            '"reason":"为何不能同时满足"}。引用完整列出推理涉及的所有decision/AC。'
            'observations每项为{"status":"pending或non_conflict","reason":"说明"}。'
            "理由若说明不构成冲突，必须移至observations，不能列入conflicts。"
            "dimension只允许exit_code、output_exists、writes_input、field_value；前三者value分别"
            "为整数、布尔、布尔，field_value须另给field_path及可序列化的精确value。"
            "两条规则必须在同一维度要求不同value。重复约束、补充断言或允许范围不等于冲突；"
            "不写输入与输入字节不变兼容，只读比对不算写入，也不要求实现执行额外读操作。"
            "只输出最关键的确认冲突，observations最多3条；简短表达，避免长篇推理引号转义。"
            "不要输出quotes，程序按有效ID附加原文；不要把缺少测试覆盖或解释重复当冲突。"
            "结构化behavior_rules为行为事实来源，AC期望由rule_ids派生；decision只作解释。"
            '若有comparison_obligations，必须输出comparison_results数组，逐项给出id、status和reason；'
            'status为compatible、conflict或pending，reason说明同一输入上是否可同时满足，不能用有限夹具一致代替一般性论证。'
            '表达式冲突必须给出conflict.fixture作为共同命中的具体输入，value为表达式在该输入的求值结果。'
            '确有冲突时另列入conflicts；只要存在pending就不能冻结。没有该字段时无需comparison_results。'
            + ("上一候选的未决事项：" + json.dumps(resolved_items, ensure_ascii=False)
               + "。核对新规则是否实质解决这些事项，并另外输出布尔字段 resolved_items_confirmed，"
                 "仅当所有事项已落实到规则及验收时填 true。\n"
               if resolved_items else "")
            + ("【补齐决策的覆盖审查】逐项审查 " + json.dumps(list(coverage_decisions), ensure_ascii=False)
               + "，核对requirement的每个行为分支是否被实际规则与验收夹具覆盖。"
                 "仅有规则引用、成功标记或无关字段取值不能放行。若要求区分缺失、显式null、"
                 "类型不符和合法值，按条款规定的不同结果分别核对实际夹具。"
                 '同时输出coverage_results数组，每个决策一项：{"decision_id":"D1","status":"covered",'
                 '"reason":"说明每个分支如何覆盖","evidence":[{"rule_id":"R1","case_id":"AC1","fact_path":"output.config"}]}。'
                 "证据逐行为列举，fact_path使用夹具的实际派生结果键；文件检查可改用从0开始的check_index。"
                 '任一要求无证据填status="missing"并说明缺口。\n程序派生的夹具结果：'
               + json.dumps(coverage_facts, ensure_ascii=False, separators=(",", ":")) + "\n"
               if coverage_decisions else "")
            + self.implementation_contract_artifact_text(contract)
        )
        last_error = ""
        for attempt in range(2):
            reviewed = await self._run_batch_with_phase(
                (agent_id,), task,
                {agent_id: ()}, round_index,
                instruction + ("\n审查输出纠错：" + last_error if attempt else ""),
                phase_tool_names=(),
                phase_json_response=True,
            )
            output = reviewed[agent_id]
            try:
                self._validate_contract_review(output.content, contract, coverage_decisions=coverage_decisions)
                if resolved_items:
                    verdict = strict_json_loads(output.content)
                    confirmed = verdict.get("resolved_items_confirmed")
                    if type(confirmed) is not bool:
                        raise ContractReviewOutputError("审查结果缺少布尔字段 resolved_items_confirmed")
                    if not confirmed:
                        raise ImplementationContractError("Reviewer 未确认原未决事项已解决")
            except ContractReviewOutputError as exc:
                last_error = str(exc)
                continue
            except ImplementationContractError as exc:
                return "契约一致性检查未通过：" + str(exc)
            return None
        raise RuntimeError("契约审查输出两次不合格，未要求Planner改写契约：" + last_error)

    @staticmethod
    def _validate_contract_review(
        content: str, contract: Mapping[str, Any], *, allow_conflicts: bool = False,
        coverage_decisions: Sequence[str] = (),
    ) -> None:
        text = content.strip()
        if text.startswith("```json") and text.endswith("```"):
            text = text[7:-3].strip()
        try:
            verdict = strict_json_loads(text)
        except (ValueError, TypeError) as exc:
            raise ContractReviewOutputError("审查结果不是完整JSON对象") from exc
        if not isinstance(verdict, dict) or not isinstance(verdict.get("conflicts"), list):
            raise ContractReviewOutputError("审查结果缺少conflicts数组")
        observations = verdict.get("observations", [])
        if not isinstance(observations, list) or any(
            not isinstance(item, dict) or item.get("status") not in ("pending", "non_conflict")
            or not isinstance(item.get("reason"), str) or not item["reason"].strip()
            for item in observations
        ):
            raise ContractReviewOutputError("observations只允许待明确或非冲突说明")
        entries = {str(row["id"]): "\n".join(str(v) for v in row.values())
                   for key in ("decisions", "acceptance_cases", "behavior_rules")
                   for row in contract.get(key, ())}
        conflicts = verdict["conflicts"]
        if verdict.get("consistent") is not (not bool(conflicts)):
            raise ContractReviewOutputError("审查判决与冲突列表不一致")
        for conflict in conflicts:
            if not isinstance(conflict, dict):
                raise ContractReviewOutputError("冲突条目必须为对象")
            ids = conflict.get("ids", [])
            quotes = conflict.get("quotes")
            if (quotes is None or contract.get("behavior_rules")) and isinstance(ids, list) and all(isinstance(i, str) and i in entries for i in ids):
                quotes = [entries[i] for i in ids]
                conflict["quotes"] = quotes
            if (not isinstance(ids, list) or not isinstance(quotes, list)
                    or len(ids) < 2 or len(ids) != len(quotes)
                    or any(not isinstance(i, str) for i in ids) or len(set(ids)) < 2
                    or not conflict.get("reason")):
                raise ContractReviewOutputError("冲突缺少不同条目ID及对应引用")
            reason = str(conflict["reason"])
            if (conflict.get("status") != "confirmed" or re.search(
                r"不构成冲突|不作为冲突|本项.*(?:误报|不成立)|non.conflict|false positive", reason, re.I
            )):
                raise ContractReviewOutputError("conflicts混入非冲突或未确认条目，请移至observations")
            if set(re.findall(r"(?<![A-Za-z0-9_])(?:D|AC|R)\d+(?![A-Za-z0-9_])", reason)) - set(ids):
                raise ContractReviewOutputError("冲突推理引用的ID缺少对应原文证据")
            outcomes = conflict.get("outcomes")
            if (not isinstance(conflict.get("scenario"), str) or not conflict["scenario"].strip()
                or not isinstance(outcomes, list) or len(outcomes) < 2
                or any(not isinstance(o, dict) or o.get("id") not in ids
                       or not isinstance(o.get("expected"), str) or not o["expected"].strip() for o in outcomes)
                or len({o["id"] for o in outcomes}) < 2
                or len({o["expected"] for o in outcomes}) < 2):
                raise ContractReviewOutputError("确认冲突必须说明同一场景和不同条目的互斥预期")
            dimension = conflict.get("dimension")
            if dimension not in ("exit_code", "output_exists", "writes_input", "field_value"):
                raise ContractReviewOutputError("冲突缺少受支持的同一结果维度")
            values = [o.get("value") for o in outcomes]
            if (any("value" not in o for o in outcomes)
                or (dimension == "exit_code" and any(type(v) is not int for v in values))
                or (dimension in ("output_exists", "writes_input") and any(type(v) is not bool for v in values))
                or (dimension == "field_value" and not isinstance(conflict.get("field_path"), str))
                or len({json.dumps(v, ensure_ascii=False, sort_keys=True) for v in values}) < 2):
                raise ContractReviewOutputError("同一维度未给出类型正确且不同的结果value；兼容断言不能阻断")
            rules_by_id = {r["id"]: r for r in contract.get("behavior_rules", ())}
            fact_path = conflict.get("field_path") if dimension == "field_value" else dimension
            for outcome in outcomes:
                if outcome["id"] in rules_by_id:
                    facts = rules_by_id[outcome["id"]]["then"]
                    if isinstance(conflict.get("fixture"), dict):
                        from contract_facts import lookup, matches
                        try:
                            if not all(matches(lookup(conflict["fixture"], path), pred)
                                       for path, pred in rules_by_id[outcome["id"]]["when"].items()):
                                raise ValueError("场景未共同命中")
                        except (ValueError, TypeError) as exc:
                            raise ContractReviewOutputError("冲突fixture未共同命中全部引用规则") from exc
                    actual = facts.get(fact_path)
                    if isinstance(actual, dict) and "$op" in actual:
                        from contract_facts import evaluate, lookup, matches
                        fixture = conflict.get("fixture")
                        try:
                            if not isinstance(fixture, dict) or not all(
                                matches(lookup(fixture, path), pred) for path, pred in rules_by_id[outcome["id"]]["when"].items()):
                                raise ValueError("共同夹具未命中规则")
                            actual = evaluate(actual, fixture)
                        except (ValueError, TypeError, OverflowError) as exc:
                            raise ContractReviewOutputError("表达式冲突必须绑定可求值的共同fixture") from exc
                    if (fact_path not in facts or json.dumps(actual, sort_keys=True) !=
                            json.dumps(outcome["value"], sort_keys=True)):
                        raise ContractReviewOutputError("审查结果value未绑定所引用行为规则的真实结果")
            for item_id, quote in zip(ids, quotes):
                if item_id not in entries or not isinstance(quote, str) or not quote or quote not in entries[item_id]:
                    raise ContractReviewOutputError("冲突引用无法绑定候选契约原文")
        obligations = contract.get("comparison_obligations", [])
        if obligations:
            comparisons = verdict.get("comparison_results")
            if (not isinstance(comparisons, list) or len(comparisons) != len(obligations)
                or any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in comparisons)
                or {row["id"] for row in comparisons} != {row["id"] for row in obligations}):
                raise ContractReviewOutputError("comparison_results必须逐项覆盖所有未决表达式比较")
            for row in comparisons:
                if row.get("status") not in ("compatible", "conflict", "pending") or not isinstance(row.get("reason"), str) or not row["reason"].strip():
                    raise ContractReviewOutputError("未决表达式比较缺少明确判断及理由，不能冻结")
                obligation = next(o for o in obligations if o["id"] == row["id"])
                if row["status"] == "pending":
                    raise ImplementationContractError("表达式比较尚未解决：" + json.dumps({
                        "ids": obligation["rule_ids"], "path": obligation["path"], "reason": row["reason"]}, ensure_ascii=False))
                linked = any(set(obligation["rule_ids"]) <= set(c["ids"]) and
                    c.get("field_path", c.get("dimension")) == obligation["path"] for c in conflicts)
                if linked != (row["status"] == "conflict"):
                    raise ContractReviewOutputError("表达式比较判断与已验证冲突不一致")
        if conflicts and not allow_conflicts:
            raise ImplementationContractError(json.dumps(conflicts, ensure_ascii=False))
        if coverage_decisions:
            AgentNetworkRunner._validate_repaired_decision_review(
                verdict.get("coverage_results"), contract, set(coverage_decisions),
            )

    @staticmethod
    def _validate_repaired_decision_review(results, contract, required_decisions):
        if (not isinstance(results, list) or len(results) != len(required_decisions)
                or any(not isinstance(row, dict) or not isinstance(row.get("decision_id"), str) for row in results)
                or {row["decision_id"] for row in results} != required_decisions):
            raise ContractReviewOutputError("coverage_results必须逐项核对本轮补齐的决策")
        rules = {row["id"]: row for row in contract["behavior_rules"]}
        cases = {row["id"]: row for row in contract["acceptance_cases"]}
        for row in results:
            decision_id, status, reason = row["decision_id"], row.get("status"), row.get("reason")
            if status not in ("covered", "missing") or not isinstance(reason, str) or not reason.strip():
                raise ContractReviewOutputError("决策覆盖审查缺少有效结论或理由")
            if status == "missing":
                raise ImplementationContractError(f"Reviewer确认{decision_id}缺少实质覆盖：{reason}")
            evidence = row.get("evidence")
            if not isinstance(evidence, list) or not evidence:
                raise ContractReviewOutputError(f"{decision_id}覆盖确认缺少规则及夹具证据")
            for item in evidence:
                if (not isinstance(item, dict) or not isinstance(item.get("rule_id"), str)
                        or not isinstance(item.get("case_id"), str)):
                    raise ContractReviewOutputError("覆盖证据必须引用规则ID和夹具ID")
                rule_id, case_id = item["rule_id"], item["case_id"]
                case = cases.get(case_id, {})
                if (decision_id not in rules.get(rule_id, {}).get("decision_ids", [])
                        or rule_id not in case.get("rule_ids", []) or not isinstance(case.get("fixture"), dict)):
                    raise ContractReviewOutputError(f"{decision_id}的证据未绑定实际规则和夹具：{rule_id}/{case_id}")
                if "check_index" in item and "fact_path" not in item:
                    index = item["check_index"]
                    if type(index) is int and 0 <= index < len(case.get("checks", [])):
                        continue
                elif "fact_path" in item and "check_index" not in item:
                    fact_path = item["fact_path"]
                    if isinstance(fact_path, str) and fact_path in case.get("expected_facts", {}):
                        assignments = effective_assignments(contract["behavior_rules"], case["fixture"])
                        if any(rid == rule_id for rid, _ in assignments.get(fact_path, [])):
                            continue
                raise ContractReviewOutputError(f"{decision_id}的证据未绑定夹具中的有效结果或文件检查：{case_id}")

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
        plan_before_build = (
            self.implementation_contract_required and self.tool_registry is not None
            and self.implementation_contract is None
        )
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
            if plan_before_build and round_index == 1:
                previous = await self._run_batch_with_phase(
                    agent_ids, task, upstream, round_index,
                    ("首轮只做需求讨论与验收设计。Planner只提交规则草案；"
                     if self.staged_contract_generation else "首轮只做需求讨论与验收设计。Planner提交可预检的候选契约；")
                    + "其余角色记录接口、"
                    "测试和审查要点。多个异常能同时命中且写入同一结果字段时，明确各自单独出现与共同出现"
                    "时的唯一结果，并提供对应夹具。聚合或优先级依据原题确定，交由Reviewer复核。"
                    "正式写入和执行必须等待契约冻结，本轮不得声称已实现或已实测。",
                    phase_tool_names=("list_task_assets", "list_files", "read_file", "search_files", "inspect_artifacts"),
                )
                previous = await self._ensure_implementation_contract(task, previous, round_index=round_index)
            else:
                previous = await self._run_batch(agent_ids, task, upstream, round_index)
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
        replayed_diagnostic = bool(getattr(self, "_diagnostic_replay", None)) and bool(
            self._current_code_artifact_versions()
        )
        if replayed_diagnostic:
            current.update(await self._execute_diagnostic_replay(round_index))
        for attempt in range(1, 3):
            if replayed_diagnostic:
                break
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
            and not replayed_diagnostic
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
                    self._current_contract_review_evidence()
                    + (self._diagnostic_json_review_instruction() if replayed_diagnostic else "")
                    + "这是非Manager收口的最终只读复审。先inspect_artifacts确认当前全部源码哈希，"
                    "再用read_file核对实现与冻结契约；同时依据程序注入的Tester逐AC当前哈希"
                    "执行账本逐项放行。不得运行或修改源码。缺项或真实缺陷必须BLOCKED；全部"
                    "满足时明确放行并列出契约SHA-256、AC ID和源码SHA-256。"
                    + (
                        "\n末尾必须提供一个标注 json 的围栏作为权威结论。"
                        '填写 {"scope":"review_result","agent":"当前Reviewer的Agent ID",'
                        '"alias":"code_review","source_path":"当前正式主源码路径",'
                        '"source_sha256":"当前主源码SHA-256","implementation_contract_sha256":"当前冻结契约SHA-256",'
                        '"ac_verdict":{"每个冻结AC ID":"PASS或BLOCKED"},'
                        '"blocking":[],"verdict":"PASS或BLOCKED"}。逐项写全实际AC ID。'
                        "仅在无阻断且全部用例放行时填写 PASS 和空 blocking，否则填写 BLOCKED 并列出证据。"
                        if replayed_diagnostic else ""
                    )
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
                    + (
                        "首个工具调用直接将正式报告写到 deliverables/machine_readable_report.json，"
                        "logical_id=machine_readable_report，finalize=true。"
                        "顶层写入当前 implementation_contract_sha256。不要清点目录、运行自测或写辅助文件；"
                        if replayed_diagnostic else "先 inspect_artifacts，"
                    )
                    + "依据当前有效绑定和已发生的执行记录生成可解析 JSON；"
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
                phase_tool_names=(
                    ("write_text_file", "register_artifact") if replayed_diagnostic
                    else ("inspect_artifacts", "write_text_file", "register_artifact")
                ),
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
                            + (
                                "若已有有效绑定，直接复用只读主入口；否则先登记。"
                                "本阶段只可创建或更新其余已声明制品。"
                                if getattr(self.tool_registry, "diagnostic_source", None)
                                else "第一次工具调用必须直接创建并登记可导入、可调用的 primary_source；实现必须"
                            "紧凑，优先复用上游已经确认可用的依赖，不要为可选回退重写大型解析器。若需分块，"
                            "必须为最后一次finalize=true预留至少一个工具轮次；宁可缩小非必需功能，也不能"
                            "留下只有辅助函数而没有main/模块守卫的半成品。主入口成功绑定后才创建"
                            " verification_fixture。"
                            "本阶段每次写入都必须携带自己拥有的准确 logical_id，禁止创建 probe、selftest、"
                            "scratch、tmp 等辅助脚本。只创建或修改"
                            "自己拥有的主入口、公共结构和夹具，并显式登记。主入口必须实际加载并调用全部"
                            "依赖组件，统一输入输出和异常隔离；遵守 size_budget_chars，不得复制、内联或"
                                "重写专业组件，也不得生成额外测试脚本。"
                            )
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
                            + self._contract_developer_preflight_instruction()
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
                if modular_preparation or (self.implementation_contract_required and self.implementation_contract is None):
                    worker_results = await self._run_batch_with_phase(
                        worker_ids,
                        task,
                        worker_upstream,
                        round_index,
                        (
                            "这是正式实现前的准备轮，只提交本角色的紧凑接口约束、风险和验收条件。"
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
                        and not getattr(self.tool_registry, "diagnostic_source", None)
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
            for case_id in self._contract_case_execution_order(
                contract_acceptance_missing_ids
            ):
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
                # Give Tester both correction attempts before routing a
                # current-hash execution failure to the source owner.  This
                # avoids treating a first-attempt oracle mistake as a product
                # defect.  Gate-rejected scripts have no failure-ledger entry.
                if (
                    case_id in still_missing
                    and not getattr(self.tool_registry, "diagnostic_source", None)
                    and self._implementation_contract_failure_ledger((case_id,))
                ):
                    break
            closure_round_offset += acceptance_phase_count

        if getattr(self.tool_registry, "diagnostic_source", None):
            _, _, verified_cases = self._implementation_contract_acceptance_status()
            owner_ids = tuple(
                agent_id for agent_id in self._logical_deliverable_owner_ids("primary_source", kind="source_code")
                if not self._agent_has_execution_evidence(agent_id, self._bound_source_paths(("primary_source",)))
            )
            if owner_ids and verified_cases:
                example = next(
                    (row for row in verified_cases if self._implementation_contract_case_spec(
                        row["acceptance_case_id"]
                    )["acceptance_case"].get("expected_facts", {}).get("exit_code") == 0),
                    verified_cases[0],
                )
                call = self.trace[example["trace_index"]].tool_calls[example["tool_call_index"]]
                code = str(call["arguments"].get("code", ""))
                closure_round_offset += 1
                owner_proof = await self._run_batch_with_phase(
                    owner_ids, task, {agent_id: () for agent_id in owner_ids},
                    max_rounds + closure_round_offset,
                    (
                        "这是只读候选的最后一次 owner 独立执行。下方是当前哈希已成功的验收调用，"
                        "按同一入口和参数在自己的 run_python 工具中重新执行，核对返回值和业务结果。"
                        "owner 的执行须保留自己的自动失败判据，例如核对真实 CLI 返回码和 stdout 字段。"
                        "可换隔离夹具目录，但不得改动预期或源码。Tester 的记录不能代替你的执行。\n"
                        + code
                    ),
                    authoritative_artifact_refresh=True,
                    phase_tool_names=("run_python",),
                    phase_max_tool_rounds=2,
                    phase_require_behavioral_run=True,
                )
                worker_results.update(owner_proof)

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
                    self._current_contract_review_evidence()
                    + "这是源码冻结后的最终只读代码审查。此前任何旧哈希审查均已失效。"
                    "必须先用 inspect_artifacts 核对下面列出的全部当前源码路径和SHA-256，"
                    "再用 read_file 阅读足以判断公开契约、关键逻辑和已知缺陷的当前源码。"
                    "不得写文件、不得修改源码、不得代替Tester运行测试，也不得仅复述上游结论。"
                    "逐项对照原题和冻结契约要求的实际交付内容，区分已交付内容、仅有引用的文件和未要求独立落盘的说明。"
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
            # that review as an unactionable last step.  The first bounded
            # remediation cycle runs here; if its new-hash full retest exposes
            # further product failures, one additional cycle is allowed below.
            # The existing Developer, Tester and Reviewer remain unchanged.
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
            if review_blocked and remediation_ids and not getattr(self.tool_registry, "diagnostic_source", None):
                versions_before_remediation = dict(final_review_versions)
                failure_ledger = self._implementation_contract_failure_ledger(
                    acceptance_missing
                )
                self._remember_contract_regressions(failure_ledger)
                repair_matrix = self._contract_repair_matrix(acceptance_missing)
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
                        "冻结哈希终审或确定性Tester逐AC账本已经阻断交付。这是最多两轮最终修复中的"
                        "第1轮定向读取阶段。"
                        "先用inspect_artifacts确认终审哈希，再只读取终审编号指向的"
                        "当前源码区段；read_file返回的total_lines/eof是确定性文件边界，eof=true表示"
                        "文件确实结束，不得创建探针文件重复确认。不得遍历无关文件、不得写文件。"
                        f"当前账本仍缺失或失败的AC：{json.dumps(list(acceptance_missing), ensure_ascii=False)}。"
                        "程序按当前源码哈希汇总的真实执行失败如下；没有列入的AC表示未形成可绑定的"
                        "真实执行，不能据此猜测源码缺陷："
                        f"{json.dumps(failure_ledger, ensure_ascii=False, sort_keys=True)}。"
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
                        "这是冻结哈希终审后最多两轮修复中的第1轮。只修复Reviewer最终报告或程序"
                        "失败账本中有当前源码证据的BLOCKED项，并保持当前公开接口、已有正确行为和"
                        "固定正式路径。应集中修复所有具有共同根因的失败AC，而不是只修第一个。可以先用"
                        "inspect_artifacts确认当前绑定，并用read_file只读取Reviewer编号明确指向的"
                        "当前源码区段，以取得逐字精确且唯一的替换锚点；不得用猜测字符串或空替换"
                        "探测源码。取得精确上下文后优先使用"
                        "replace_artifact_text做精确局部修改；确实无法局部替换时才完整覆盖"
                        "primary_source。长源码必须按每块不超过5000字符调用write_text_file，每块重复"
                        "同一path和logical_id，mode保持auto，未完成块finalize=false，最后一块"
                        "finalize=true；工具会隔离暂存并在完整校验后原子替换已绑定版本。不得改写题意、"
                        "测试标准或其他角色产物，不得创建源码副本、读取探针或借用机器报告路径。"
                        "逐项核对失败AC的given/then及实际结果，不得把不同失败未经验证归为同一根因。"
                        + self._contract_repair_diagnosis_instruction()
                        +
                        "全部冻结AC回归矩阵如下；先前通过的用例也要维护完整要求，避免局部修复回退："
                        f"{json.dumps(repair_matrix, ensure_ascii=False, sort_keys=True)}。"
                        "完成后核对同一logical_id的新绑定；本阶段仅用于定向读取和写入，"
                        "源码写入后的独立验证阶段会开放run_python，不要在写入前消耗预算"
                        "复现旧哈希问题。Reviewer列出多个阻断项时先修复所有"
                        "优先级1-2且能由当前源码定位的项目，不要只修第一项。"
                    ),
                    authoritative_artifact_refresh=True,
                    phase_tool_names=(
                        "inspect_artifacts",
                        "read_file",
                        "replace_artifact_text",
                        "write_text_file",
                        "register_artifact",
                    ),
                    phase_max_tool_rounds=16,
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
                            "优先检查本轮修复所针对的缺失AC，不能只验证一个无关的最小成功路径；"
                            "given未说‘仅含’时应补齐其他必填前提。待检查AC="
                            f"{json.dumps(list(acceptance_missing), ensure_ascii=False)}。"
                            + self._contract_regression_instruction(acceptance_missing)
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
                        priority_ids=acceptance_missing,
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
                        self._current_contract_review_evidence()
                        + "这是第1轮终审修复闭环后的只读复审。必须先inspect_artifacts确认下面"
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
                additional_rounds, additional_source_changed = (
                    await self._run_additional_manager_contract_remediation(
                        task=task,
                        manager_results=manager_results,
                        worker_results=worker_results,
                        final_review_ids=final_review_ids,
                        remediation_ids=remediation_ids,
                        latest_reviews=rereviews,
                        round_start=(
                            max_rounds
                            + closure_round_offset
                            + final_review_round_offset
                        ),
                    )
                )
                final_review_round_offset += additional_rounds
                source_changed_during_final_remediation = (
                    source_changed_during_final_remediation
                    or additional_source_changed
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
                    "没有题目指定路径或现有正式绑定时，使用 deliverables/machine_readable_report.json。"
                    "若本角色曾在错误路径暂存这份未登记报告，用 mode=overwrite 提交正确路径的完整JSON。"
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
    def _python_code_references_artifact(
        code: str, artifact_paths: Sequence[str]
    ) -> bool:
        """Cheap preflight identity check; runtime tracing proves the call."""

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        observed = {
            node.value.replace("\\", "/").casefold()
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        observed.update(
            alias.name.casefold()
            for node in ast.walk(tree) if isinstance(node, ast.Import)
            for alias in node.names
        )
        observed.update(
            str(node.module).casefold()
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        )
        return all(
            any(
                identifier in value
                for value in observed
                for identifier in (
                    str(path).replace("\\", "/").casefold(),
                    Path(path).name.casefold(),
                    Path(path).stem.casefold(),
                )
            )
            for path in artifact_paths
        )

    @staticmethod
    def _python_code_has_failure_oracle(code: str) -> bool:
        """Allow natural assertion styles; actual source calls are checked later."""

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert) and any(
                isinstance(child, (ast.Name, ast.Call, ast.Attribute, ast.Subscript))
                for child in ast.walk(node.test)
            ):
                return True
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr.startswith("assert"):
                return True
            if isinstance(node, ast.If) and any(
                isinstance(child, (ast.Name, ast.Call, ast.Attribute, ast.Subscript))
                for child in ast.walk(node.test)
            ) and any(isinstance(child, ast.Raise) for stmt in node.body for child in ast.walk(stmt)):
                return True
        return False

    @staticmethod
    def _business_paths_for_call(
        call: Mapping[str, Any], artifact_paths: Sequence[str], *, use_observations: bool = False
    ) -> tuple[str, ...]:
        """Prefer actual instrumented entrypoint calls over AST predictions."""

        arguments = call.get("arguments")
        code = str(arguments.get("code") or "") if isinstance(arguments, Mapping) else ""
        runtime_calls = call.get("runtime_entrypoint_calls")
        if runtime_calls is not None:
            if not use_observations and not AgentNetworkRunner._python_code_has_failure_oracle(code):
                return ()
            observed = {
                str(item.get("path") or "").replace("\\", "/")
                for item in runtime_calls if isinstance(item, Mapping)
            }
            if not artifact_paths:
                return ("",) if observed else ()
            return tuple(
                path for path in artifact_paths
                if path.replace("\\", "/") in observed
            )
        # Old stored trajectories predate runtime tracing. They remain readable
        # but cannot be mixed with the new policy fingerprint in an experiment.
        if not artifact_paths:
            return ("",) if AgentNetworkRunner._python_code_exercises_business_behavior(
                code, ()
            ) else ()
        return tuple(
            path for path in artifact_paths
            if AgentNetworkRunner._python_code_exercises_business_behavior(code, (path,))
        )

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

        # Multi-scenario acceptance scripts often collect return codes in a
        # dict, pass comparisons to a small failure collector, then raise once
        # after all scenarios have run.  Keep the same result-to-failure link
        # without requiring every comparison to be a literal assert.
        collectors: dict[str, set[str]] = {}
        for definition in (
            node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ):
            parameters = {arg.arg for arg in definition.args.args}
            accumulators: set[str] = set()
            for branch in (node for node in ast.walk(definition) if isinstance(node, ast.If)):
                if not parameters.intersection(
                    child.id for child in ast.walk(branch.test) if isinstance(child, ast.Name)
                ):
                    continue
                for statement in branch.body:
                    for child in ast.walk(statement):
                        if (
                            isinstance(child, ast.Call)
                            and isinstance(child.func, ast.Attribute)
                            and child.func.attr in {"append", "add"}
                            and isinstance(child.func.value, ast.Name)
                        ):
                            accumulators.add(child.func.value.id)
            if accumulators:
                collectors[definition.name] = accumulators
        linked_accumulators: set[str] = set()
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            if call_name(call) not in collectors:
                continue
            if result_names.intersection(
                child.id for arg in call.args for child in ast.walk(arg)
                if isinstance(child, ast.Name)
            ):
                linked_accumulators.update(collectors[call_name(call)])
        for branch in (node for node in ast.walk(tree) if isinstance(node, ast.If)):
            if linked_accumulators.intersection(
                child.id for child in ast.walk(branch.test) if isinstance(child, ast.Name)
            ) and branch_fails(branch.body):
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
            exercised_paths = AgentNetworkRunner._business_paths_for_call(
                call, normalized_paths
            )
            if not exercised_paths:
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
            "当前制品清单已由程序注入，避免重复 list/read/inspect。"
            + (
                "当前为只读候选诊断。入口调用错误只更正调用；确认业务缺陷后报告阻断，保留源码。"
                if getattr(getattr(self, "tool_registry", None), "diagnostic_source", None)
                else "实现角色只有在行为判据真实失败且证明交付逻辑有缺陷时才允许修改源码，随后重新执行。"
            )
            + "Tester 等验证角色始终不得修改交付源码，只能报告失败。"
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
        if self._implementation_contract_case_ids() and self._is_acceptance_tester(agent_id):
            _, _, cases = self._implementation_contract_acceptance_status()
            return any(
                row["agent_id"] == agent_id
                and (not artifact_paths or set(artifact_paths).issubset(row.get("source_paths", ())))
                for row in cases
            )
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
                r"|^\s{0,3}(?:#{1,6}\s*)?(?:\*{1,2})?\s*BLOCKED\b"
                # A final ruling may be a bulleted Markdown field with an
                # emoji and bold verdict.  Anchor the label to the line start
                # so historical prose cannot become the current ruling.
                r"|^\s{0,3}(?:[-*]\s*)?(?:\*{1,2})?\s*(?:本轮|最终)裁定"
                r".{0,40}(?:BLOCKED|不予放行|不可放行|未放行)",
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
        if (
            self.network.topology.topology_id == "T3"
            and getattr(self, "_diagnostic_replay", None)
        ):
            if alias_key in {"code_generation", "testing"}:
                return self._diagnostic_replay_alias_satisfied(agent_id, alias_key)
            if alias_key == "code_review":
                return self._diagnostic_replay_review_passed(output)
        if alias_key in {"code_generation", "exercise_development"} and self._current_code_artifact_versions():
            return bool(
                output is not None
                and not self._output_declares_blocked(output)
                and any(
                    alias_output_sufficient(alias_key, item.content)
                    for item in self._outputs_for_agent(agent_id)
                )
                and self._output_uses_current_implementation_contract(output)
                and self._software_artifact_contract_satisfied(
                    agent_id, alias_key, self.network.agents[agent_id].spec.role
                )
            )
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

    def _diagnostic_replay_review_passed(self, output: AgentOutput | None) -> bool:
        """Read the bound terminal verdict for a T3 replay diagnostic."""
        if output is None or not self._output_inspected_current_artifacts(output):
            return False
        blocks = re.findall(
            r"(?ms)^[ \t]{0,3}```json[ \t]*\r?\n(.*?)^[ \t]{0,3}```[ \t]*\r?$",
            output.content,
        )
        verdicts = []
        for block in blocks or [output.content]:
            try:
                verdict = strict_json_loads(block)
            except ValueError:
                return False
            if isinstance(verdict, Mapping) and verdict.get("scope") == "review_result":
                verdicts.append(verdict)
        if len(verdicts) != 1:
            return False
        verdict = verdicts[0]
        source_paths = self._bound_source_paths(("primary_source",))
        current_contract = (self.implementation_contract_binding or {}).get("sha256")
        if len(source_paths) != 1 or not current_contract:
            return False
        source_path = source_paths[0]
        source_sha = self._current_code_artifact_versions().get(source_path)
        cases = self._implementation_contract_case_ids()
        return (
            bool(source_sha and cases)
            and verdict.get("agent") == output.agent_id
            and verdict.get("alias") == "code_review"
            and verdict.get("source_path") == source_path
            and verdict.get("source_sha256") == source_sha
            and verdict.get("implementation_contract_sha256") == current_contract
            and verdict.get("verdict") == "PASS"
            and verdict.get("blocking") == []
            and verdict.get("ac_verdict") == dict.fromkeys(cases, "PASS")
            and self._implementation_contract_acceptance_status()[0]
        )

    def _diagnostic_replay_alias_satisfied(
        self, agent_id: str, alias_key: str,
    ) -> bool:
        """Use the registered source and the executed plan for T3 diagnostic roles."""
        plan = self._diagnostic_replay
        primary_paths = self._bound_source_paths(("primary_source",))
        current = self._current_code_artifact_versions()
        if (
            len(primary_paths) != 1
            or current.get(primary_paths[0]) != plan["source_sha256"]
            or (self.implementation_contract_binding or {}).get("sha256") != plan["contract_sha256"]
            or not self._software_artifact_contract_satisfied(
                agent_id, alias_key, self.network.agents[agent_id].spec.role,
            )
        ):
            return False
        if alias_key == "code_generation":
            return (
                agent_id in self._logical_deliverable_owner_ids("primary_source", kind="source_code")
                and any(
                    item.model_requests == 0
                    and len(item.tool_calls) == 1
                    and item.tool_calls[0].get("name") == "run_python"
                    and item.tool_calls[0].get("arguments", {}).get("code") == plan["developer"]
                    and self._has_successful_run_python(item, primary_paths, current)
                    for item in self._outputs_for_agent(agent_id)
                )
            )

        passed, _, evidence = self._implementation_contract_acceptance_status()
        if not passed:
            return False
        covered = set()
        for row in evidence:
            if (
                row["agent_id"] != agent_id
                or row.get("contract_observation_verified") is not True
                or primary_paths[0] not in row["source_paths"]
            ):
                continue
            recorded = self.trace[row["trace_index"]]
            call = recorded.tool_calls[row["tool_call_index"]]
            case_id = row["acceptance_case_id"]
            if recorded.model_requests == 0 and call["arguments"].get("code") == plan["tester"].get(case_id):
                covered.add(case_id)
        return covered == set(plan["tester"])

    def _diagnostic_json_review_instruction(self) -> str:
        if "executed_json_example" not in self.delivery_profiles:
            return ""
        _, _, ledger = self._implementation_contract_acceptance_status()
        evidence = _build_executed_json_evidence({
            "logical_artifact_bindings": self.tool_registry.logical_artifact_bindings(),
            "functional_alias_assignments": tuple(self.functional_alias_assignments.values()),
            "implementation_contract_acceptance_evidence": ledger,
            "diagnostic_replay_enabled": True,
            "trace": [asdict(item) for item in self.trace],
        })
        if evidence is None:
            return "【实际业务 JSON 样例】当前源码哈希缺少来自成功执行的可核验证据，请记录缺项。\n"
        provenance = {
            key: evidence[key] for key in (
                "source_path", "source_sha256", "agent_id", "trace_index", "tool_call_index", "canonical_sha256",
            )
        }
        return (
            "【终审可核验的实际业务 JSON 样例】"
            + json.dumps(provenance, ensure_ascii=False)
            + "\n```json\n" + evidence["canonical_json"] + "\n```\n"
            "样例由程序从上述当前源码的真实成功调用中提取，最终答案使用同一来源。"
            "请核对完整内容及其证据，勿要求将业务样例登记为机器报告。"
            "Developer 在本次终审后写入 machine_readable_report，记录独立复审结论；"
            "本阶段报告尚未登记是正常顺序，报告与样例分别核验各自的哈希。"
            "如有真实源码、样例或契约问题，仍须说明证据并判 BLOCKED。\n"
        )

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

    def _contract_high_risk_case_ids(self) -> tuple[str, ...]:
        """Identify repeat-execution invariants from the frozen contract.

        These cases are cheap to find before the expensive full acceptance
        sweep and often expose source defects that a single happy-path call
        cannot see.  This only changes test order, never the acceptance bar.
        """

        contract = getattr(self, "implementation_contract", None) or {}
        repeat_terms = (
            "幂等", "重复", "再次", "重跑", "第二次", "第三次", "三次",
            "idempoten", "repeat", "rerun", "re-run", "round-trip",
        )
        return tuple(
            str(case.get("id"))
            for case in contract.get("acceptance_cases", ())
            if isinstance(case, Mapping)
            and case.get("id")
            and any(
                term in " ".join(str(case.get(key) or "") for key in ("given", "when", "then")).lower()
                for term in repeat_terms
            )
        )

    def _contract_case_execution_order(
        self, case_ids: Sequence[str]
    ) -> tuple[str, ...]:
        """Run repeated-behavior cases first while preserving all other order."""

        priority = set(self._contract_high_risk_case_ids())
        requested = tuple(dict.fromkeys(str(value) for value in case_ids if str(value)))
        return tuple(case for case in requested if case in priority) + tuple(
            case for case in requested if case not in priority
        )

    def _contract_developer_preflight_instruction(self) -> str:
        """Give the source owner the exact frozen repeat invariant to self-check."""

        case_ids = self._contract_high_risk_case_ids()
        if not case_ids:
            return ""
        cases = [self._implementation_contract_case_spec(case_id) for case_id in case_ids]
        return (
            "冻结实现契约含重复执行验收。交给Tester前，须用当前登记源码的公开入口"
            "独立执行输入→输出→再次输入，并以自动失败判据比较输出字节及保留字段；"
            "不能只调用一次或只检查报告中的自报idempotent。若失败，应如实报告并交修复流程，"
            "不得宣称通过。对应的冻结用例与decision："
            + json.dumps(cases, ensure_ascii=False, sort_keys=True)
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
        contract_decisions = [
            dict(item) for item in contract.get("decisions", [])
            if isinstance(item, Mapping) and item.get("id")
        ]
        # A directly referenced decision can itself say "按 D1 校验".  The
        # Tester needs that prerequisite to build a valid fixture, while
        # unrelated decisions should still stay out of this single-AC prompt.
        while True:
            expanded = set(decision_ids)
            for item in contract_decisions:
                if str(item.get("id")) in decision_ids:
                    expanded.update(
                        re.findall(
                            r"\bD\d+\b",
                            " ".join(str(item.get(key) or "") for key in (
                                "subject", "requirement", "rationale"
                            )),
                        )
                    )
            if expanded == decision_ids:
                break
            decision_ids = expanded
        decisions = [
            item for item in contract_decisions
            if str(item.get("id") or "") in decision_ids
        ]
        all_rules = list(contract.get("behavior_rules", ()))
        selected = set(case.get("rule_ids", ()))
        while True:
            related = selected | {r["id"] for r in all_rules if set(r.get("overrides", ())) & selected}
            related |= {i for r in all_rules if r["id"] in selected for i in r.get("overrides", ())}
            if related == selected:
                break
            selected = related
        rules = [dict(r) for r in all_rules if r.get("id") in selected]
        return {"acceptance_case": case, "decisions": decisions,
                **({"behavior_rules": rules} if rules else {})}

    def _contract_repair_matrix(self, missing_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Keep every frozen acceptance condition visible during source repair.

        A previously green AC can have a narrower test fixture than its frozen
        given/then, and a source rewrite can regress it.  This matrix is a
        compact reminder of the contract, not a substitute for Tester evidence.
        """

        contract = getattr(self, "implementation_contract", None) or {}
        missing = set(missing_ids)
        return [
            {
                "id": str(case.get("id")),
                "status_before_repair": (
                    "missing_or_failed" if str(case.get("id")) in missing else "previously_passed"
                ),
                "given": case.get("given"),
                "when": case.get("when"),
                "then": case.get("then"),
            }
            for case in contract.get("acceptance_cases", ())
            if isinstance(case, Mapping) and case.get("id")
        ]

    @staticmethod
    def _contract_repair_diagnosis_instruction() -> str:
        return (
            "每个失败AC须逐项交接：原触发输入、错误分支、修改位置、修改后为何改变该输入的"
            "结果、尚待验证的条件。修改前先检查拟议补丁是否真的改变原失败输入的分支选择；"
            "若同名字段在两版本集合中都存在，仅修改大小写比较不会消除集合重叠。"
            "应按冻结契约的输入识别依据选择分支并保留解析来源；若契约未定义可区分依据，"
            "如实报告契约缺口，不得猜测或改写契约。写入后的验证必须先重放原失败场景，"
            "不能用另一个简单成功输入代替。"
        )

    def _remember_contract_regressions(self, ledger: Sequence[Mapping[str, Any]]) -> None:
        # Capture before editing: current-hash filtering would otherwise hide
        # the original reproducer as soon as the source bytes change.
        saved = dict(getattr(self, "_contract_regressions", {}))
        for entry in ledger:
            case_id = str(entry.get("acceptance_case_id") or "")
            if case_id:
                saved[case_id] = dict(entry)
        self._contract_regressions = saved

    def _contract_regression_instruction(self, case_ids: Sequence[str]) -> str:
        saved = getattr(self, "_contract_regressions", {})
        records = [saved[case_id] for case_id in case_ids if case_id in saved]
        if not records:
            return ""
        return (
            "原失败场景回归证据（旧哈希只用于定位，不是当前通过证据）："
            + json.dumps(records, ensure_ascii=False, sort_keys=True)
            + "。先使用原输入构造与原契约判据验证当前正式哈希；更新源码身份绑定和临时输出"
            "路径，不得原样保留旧哈希断言。若原脚本夹具或判据不符合契约，先明确记录错误"
            "及依据再纠正；不得删除失败断言或换成简单成功输入。"
        )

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
        case_spec = self._implementation_contract_case_spec(case_id)
        structured = bool(case_spec["acceptance_case"].get("expected_facts") or case_spec["acceptance_case"].get("checks"))
        return (
            phase_intro
            + self._contract_regression_instruction((case_id,))
            + f"当前只执行{case_id}；这是该用例第{correction_attempt}次独立执行机会。"
            "不得顺带执行其他AC。唯一允许的验收规范如下："
            + json.dumps(
                case_spec,
                ensure_ascii=False,
                sort_keys=True,
            )
            + f"。冻结契约SHA-256={contract_sha}；当前正式源码="
            + json.dumps(source_versions, ensure_ascii=False, sort_keys=True)
            + "。run_python参数acceptance_case_ids必须只含当前ID，代码中必须字面包含"
            "当前ID、完整契约SHA-256和相对源码路径。第一轮工具调用就必须直接import相对路径"
            "deliverables下的正式源码，调用其公开main(argv)或公共业务接口。不要先做目录、哈希或导入探针。"
            "脚本必须少于2500字符。"
            "不得把程序注入的Windows绝对路径复制进Python字符串，因为反斜杠会形成转义；"
            "源码身份用module.__file__或相对路径核对，夹具和输出使用"
            "pathlib.Path('deliverables')下的相对子目录。若given写的是‘含’某些目标字段而非"
            "‘仅含’这些字段，测试夹具还须补齐冻结decision规定的其他必填前提，并使用合法"
            "基础值；不得把遗漏无关必填字段导致的失败误归因为当前AC的产品缺陷。"
            "多步AC必须按given/when明确的输入来源执行；若预期已迁移状态，却未明确第二次"
            "读取首步产物或其他新版输入，应如实报告契约前提不完整，不能把重复读取旧输入"
            "得到普通成功状态记为源码缺陷。"
            "调用argparse式main(argv)时argv只放选项和参数，不放脚本文件名；报告字段应按"
            "实际JSON类型检查，不得臆造字段层级或列表元素类型。失败时如实记录，不得修改源码。"
            + (
                "使用完整 fixture，直接调用工具已注入的 observe_acceptance 包裹真实入口，无需 import，"
                "并绑定 checks 指定的 before/after 路径。"
                "调用完成后结束脚本，程序将实际业务结果和快照与冻结预期比对。"
                if structured else
                "判据只来自本用例及直接引用的决定。脚本应自动失败；多个场景可按场景累积失败项后抛错。"
            )
        )

    @staticmethod
    def _contract_retest_case_ids_after_remediation(
        missing_ids: Sequence[str],
        *,
        source_was_revised: bool,
        priority_ids: Sequence[str] = (),
    ) -> tuple[str, ...]:
        """Retest ledger gaps even when remediation leaves source unchanged.

        ``source_was_revised`` is intentionally not a gate: Developer may
        correctly identify the prior failure as a Tester oracle or fixture-path
        defect.  Those cases still need one corrected execution opportunity.
        """

        _ = source_was_revised
        requested = tuple(dict.fromkeys(str(value) for value in missing_ids if str(value)))
        priority = set(priority_ids)
        return tuple(case for case in requested if case in priority) + tuple(
            case for case in requested if case not in priority
        )

    def _implementation_contract_failure_ledger(
        self,
        case_ids: Sequence[str],
        *,
        output_limit: int = 1600,
    ) -> tuple[dict[str, Any], ...]:
        """Return the latest current-hash execution failure for each AC.

        Only calls whose before/after artifact snapshots both match the current
        formal source are included.  Gate-rejected or stale-hash scripts are
        therefore left to Tester correction instead of being misreported to
        Developer as product defects.
        """

        requested = tuple(dict.fromkeys(str(value) for value in case_ids if str(value)))
        requested_set = set(requested)
        current = self._current_code_artifact_versions()
        latest: dict[str, dict[str, Any]] = {}
        if not requested or not current:
            return ()
        for trace_index, output in enumerate(self.trace):
            for call_index, call in enumerate(output.tool_calls):
                if (
                    call.get("name") != "run_python"
                    or call.get("ok") is True
                    or call.get("failure_kind") not in (None, "execution_error")
                ):
                    continue
                arguments = call.get("arguments")
                if not isinstance(arguments, Mapping):
                    continue
                declared = tuple(
                    str(value)
                    for value in arguments.get("acceptance_case_ids", ())
                    if str(value) in requested_set
                )
                if len(declared) != 1:
                    continue
                exercised = self._business_paths_for_call(call, tuple(current))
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
                case_id = declared[0]
                actual = str(call.get("output") or "")
                if len(actual) > output_limit:
                    actual = actual[-output_limit:]
                latest[case_id] = {
                    "acceptance_case_id": case_id,
                    "acceptance_spec": self._implementation_contract_case_spec(case_id),
                    "trace_index": trace_index,
                    "tool_call_index": call_index,
                    "agent_id": output.agent_id,
                    "failure_kind": str(call.get("failure_kind") or "execution_error"),
                    "actual_result_tail": actual,
                    "validation_code": str(arguments.get("code") or "")[:3000],
                    "source_versions": {path: current[path] for path in exercised},
                }
        return tuple(latest[case_id] for case_id in requested if case_id in latest)

    async def _run_additional_manager_contract_remediation(
        self,
        *,
        task: str,
        manager_results: Mapping[str, AgentOutput],
        worker_results: dict[str, AgentOutput],
        final_review_ids: Sequence[str],
        remediation_ids: Sequence[str],
        latest_reviews: Mapping[str, AgentOutput],
        round_start: int,
    ) -> tuple[int, bool]:
        """Run the second and final contract remediation cycle for T4.

        The first cycle remains the normal final-review closure.  This second
        cycle exists only for failures first revealed by the full new-hash AC
        retest.  It reuses the same fixed-role Agents and never loops beyond
        the policy limit.
        """

        if FINAL_REMEDIATION_MAX_CYCLES < 2:
            return 0, False
        if getattr(self.tool_registry, "diagnostic_source", None):
            return 0, False
        _, missing_ids, _ = self._implementation_contract_acceptance_status()
        if not self._final_review_requires_remediation(
            latest_reviews,
            final_review_ids,
        ):
            return 0, False
        versions_before = self._current_code_artifact_versions()
        if not versions_before or not remediation_ids:
            return 0, False
        failure_ledger = self._implementation_contract_failure_ledger(missing_ids)
        self._remember_contract_regressions(failure_ledger)
        repair_matrix = self._contract_repair_matrix(missing_ids)
        phase_count = 1
        context = tuple([*manager_results.values(), *worker_results.values()])
        remediated = await self._run_batch_with_phase(
            tuple(remediation_ids),
            task,
            {
                agent_id: tuple(
                    output for output in context if output.agent_id != agent_id
                )
                for agent_id in remediation_ids
            },
            round_start + phase_count,
            (
                "这是最多两轮最终修复中的第2轮，也是最后一轮。第1轮后的完整新哈希复测仍"
                "发现阻断。先inspect_artifacts确认当前源码，再用read_file读取失败AC共同涉及的"
                "精确区段；逐个对照每个失败AC的给定输入、预期结果和实际结果，再修复各自"
                "有当前哈希执行证据的根因。只有证据支持时才合并为共同根因，不得只修第一项，"
                "不得改写冻结契约或测试标准。当前缺失或失败AC="
                f"{json.dumps(list(missing_ids), ensure_ascii=False)}。程序生成的当前哈希失败账本="
                f"{json.dumps(failure_ledger, ensure_ascii=False, sort_keys=True)}。"
                + self._contract_repair_diagnosis_instruction()
                +
                "以下是全部冻结AC的精简回归矩阵；previously_passed也必须维持其完整given/then，"
                "旧测试只覆盖部分场景不代表整个契约已经由新源码满足："
                f"{json.dumps(repair_matrix, ensure_ascii=False, sort_keys=True)}。"
                "账本未列出的AC没有可归因于源码的真实执行失败，只能由Tester纠正脚本。优先用"
                "replace_artifact_text精确修改；确需完整覆盖时继续使用同一路径和logical_id，长源码"
                "按不超过5000字符分块、mode=auto、最后一块finalize=true。保持公开接口和固定"
                "路径，不得创建平行源码、探针或借用报告路径。本阶段只读取和写入，"
                "不要在写入前消耗预算复现旧哈希问题。写入后的独立验证阶段才开放"
                "run_python；Developer验证不替代Tester在最终哈希上的全部AC独立复测。"
            ),
            authoritative_artifact_refresh=True,
            phase_tool_names=(
                "inspect_artifacts",
                "read_file",
                "replace_artifact_text",
                "write_text_file",
                "register_artifact",
            ),
            phase_max_tool_rounds=18,
            phase_require_owned_formal_writes=True,
            phase_primary_source_first=True,
        )
        worker_results.update(remediated)
        versions_after_write = self._current_code_artifact_versions()
        source_was_revised = self._versions_changed(
            versions_before,
            versions_after_write,
        )
        if source_was_revised:
            source_paths = self._bound_source_paths(("primary_source",))
            for owner_attempt in range(1, 3):
                missing_owners = tuple(
                    agent_id for agent_id in remediation_ids
                    if not self._agent_has_execution_evidence(agent_id, source_paths)
                )
                if not missing_owners:
                    break
                phase_count += 1
                context = tuple([*manager_results.values(), *worker_results.values()])
                previous_errors = [
                    str(call.get("output") or "")[-1200:]
                    for output in self.trace
                    if output.agent_id in missing_owners
                    for call in output.tool_calls
                    if call.get("name") == "run_python" and call.get("ok") is False
                ][-3:]
                owner_verification = await self._run_batch_with_phase(
                    missing_owners,
                    task,
                    {
                        agent_id: tuple(
                            output for output in context if output.agent_id != agent_id
                        )
                        for agent_id in missing_owners
                    },
                    round_start + phase_count,
                    (
                        f"第2轮源码新哈希的Developer业务验证，第{owner_attempt}/2次机会。"
                        "确认正式路径后直接import并调用公开业务入口，给result和实际输出设置自动失败"
                        "判据；每次脚本少于3000字符。不得使用--help、文本搜索或哈希探针，"
                            "不得继续修改源码。优先验证本轮失败AC的真实场景，不得只做AC1之类"
                            "无关的最小成功路径；given未说‘仅含’时应补齐其他必填前提。"
                            "只有当前哈希真实成功执行业务才进入Tester全量复测。待检查AC="
                            f"{json.dumps(list(missing_ids), ensure_ascii=False)}。"
                        f"前次运行错误：{json.dumps(previous_errors, ensure_ascii=False)}"
                            + self._contract_regression_instruction(missing_ids)
                    ),
                    authoritative_artifact_refresh=True,
                    phase_tool_names=("inspect_artifacts", "run_python"),
                    phase_max_tool_rounds=5,
                    phase_require_behavioral_run=True,
                )
                worker_results.update(owner_verification)

        owner_verification_passed = all(
            self._agent_has_execution_evidence(
                agent_id, self._bound_source_paths(("primary_source",))
            )
            for agent_id in remediation_ids
        )

        tester_ids = tuple(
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
        if tester_ids and owner_verification_passed:
            _, ledger_missing_ids, _ = self._implementation_contract_acceptance_status()
            retest_case_ids = self._contract_retest_case_ids_after_remediation(
                ledger_missing_ids,
                source_was_revised=source_was_revised,
                priority_ids=missing_ids,
            )
            for case_id in retest_case_ids:
                for case_attempt in range(1, 3):
                    phase_count += 1
                    context = tuple([*manager_results.values(), *worker_results.values()])
                    tests = await self._run_batch_with_phase(
                        tester_ids,
                        task,
                        {
                            agent_id: tuple(
                                output
                                for output in context
                                if output.agent_id != agent_id
                            )
                            for agent_id in tester_ids
                        },
                        round_start + phase_count,
                        self._contract_case_execution_instruction(
                            case_id,
                            phase_intro=(
                                "这是第2轮修复后的单用例最终复测。"
                                if case_attempt == 1
                                else "上一阶段未形成有效账本；这是最后一次测试脚本纠错。"
                            ),
                            correction_attempt=case_attempt,
                        ),
                        authoritative_artifact_refresh=True,
                        phase_tool_names=("run_python",),
                        phase_max_tool_rounds=4,
                        phase_require_behavioral_run=True,
                    )
                    worker_results.update(tests)
                    _, still_missing, _ = self._implementation_contract_acceptance_status()
                    if case_id not in still_missing:
                        break

        self._restore_unverified_source_rewrites()
        authoritative_versions = self._current_code_artifact_versions()
        phase_count += 1
        context = tuple([*manager_results.values(), *worker_results.values()])
        reviews = await self._run_batch_with_phase(
            tuple(final_review_ids),
            task,
            {
                agent_id: tuple(
                    output for output in context if output.agent_id != agent_id
                )
                for agent_id in final_review_ids
            },
            round_start + phase_count,
            (
                self._current_contract_review_evidence()
                + "这是第2轮且最后一轮修复后的只读复审。先inspect_artifacts确认最终权威哈希，"
                "再用read_file核对失败根因和相邻逻辑，并以程序当前哈希逐AC账本为准。不得修改或"
                "运行源码；逐项给出closed/open状态并明确放行或BLOCKED，不得沿用旧哈希结论。"
                f"本次唯一有效源码版本：{json.dumps(authoritative_versions, ensure_ascii=False, sort_keys=True)}"
            ),
            authoritative_artifact_refresh=True,
            phase_tool_names=("inspect_artifacts", "read_file"),
            phase_max_tool_rounds=5,
        )
        worker_results.update(reviews)
        return phase_count, self._versions_changed(
            versions_before,
            authoritative_versions,
        )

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
        if acceptance_passed and self._reviews_declare_contract_only_blocker(
            final_reviews, final_review_ids
        ):
            return False
        return (not acceptance_passed) or any(
            self._output_declares_blocked(final_reviews.get(agent_id))
            for agent_id in final_review_ids
        )

    def _reviews_declare_contract_only_blocker(
        self, reviews: Mapping[str, AgentOutput], reviewer_ids: Sequence[str]
    ) -> bool:
        """Never infer a contract-only blocker from free-form prose.

        This skips source remediation; the blocked review still prevents
        release and the frozen contract remains immutable.
        """
        blocked = [reviews.get(i) for i in reviewer_ids
                   if self._output_declares_blocked(reviews.get(i))]
        if not blocked:
            return False
        for output in blocked:
            matches = re.findall(r"```contract_blocker\s*(\{.*?\})\s*```",
                                 output.content, re.S)
            if len(matches) != 1:
                return False
            try:
                payload = json.loads(matches[0])
                if payload.get("scope") != "contract_only":
                    return False
                self._validate_contract_review(
                    json.dumps({"consistent": False, "conflicts": payload.get("conflicts")}, ensure_ascii=False),
                    self.implementation_contract or {},
                    allow_conflicts=True,
                )
            except (ImplementationContractError, ValueError, AttributeError):
                return False
        return True

    def _current_contract_review_evidence(self) -> str:
        if not self._implementation_contract_case_ids():
            return ""
        _, missing, ledger = self._implementation_contract_acceptance_status()
        witnesses = {}
        for row in ledger:
            case_id = row["acceptance_case_id"]
            if row.get("contract_observation_verified") is not True:
                continue
            call = self.trace[row["trace_index"]].tool_calls[row["tool_call_index"]]
            case = self._implementation_contract_case_spec(case_id)["acceptance_case"]
            record = {
                "trace_index": row["trace_index"],
                "tool_call_index": row["tool_call_index"],
                "verified_facts": case.get("expected_facts", {}),
                "verified_snapshot_checks": case.get("checks", []),
            }
            json_witness = None
            for obs in call.get("acceptance_observations", ()):
                facts = obs.get("facts", {})
                value = facts.get("output")
                if getattr(self, "_diagnostic_replay", None):
                    value = obs.get("executed_json", value)
                if obs.get("path") in row["source_paths"] and facts.get("exit_code") == 0 and isinstance(value, (list, dict)):
                    json_witness = value
                    break
            if json_witness is not None:
                record["observed_json_example_keys"] = list(json_witness) if isinstance(json_witness, dict) else []
                record["observed_json_sha256"] = hashlib.sha256(
                    json.dumps(json_witness, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
            witnesses[case_id] = record
        snapshot = {
            "current_source": self._current_code_artifact_versions(),
            "missing_cases": list(missing),
            "verified_cases": witnesses,
        }
        return (
            "【程序从当前源码哈希提取的 Tester 验收证据】"
            + json.dumps(snapshot, ensure_ascii=False, sort_keys=True)
            + "。请独立审核契约冲突和交付缺陷。若认为实测证据不适用，须说明用例前提或实际证据"
              "与冻结要求的具体差异；不同夹具的退出码不构成同一场景冲突。\n"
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
            if not self._is_acceptance_tester(agent_id):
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

    def _is_acceptance_tester(self, agent_id: str) -> bool:
        agent = self.network.agents.get(agent_id)
        return agent is not None and (
            agent.spec.role is Role.TESTER
            or self.functional_alias_assignments.get(agent_id, {}).get("alias_key") == "testing"
        )

    def _successful_current_business_calls(self) -> list[dict[str, Any]]:
        """Return trace-bound successful business calls for current source hashes."""

        current = self._current_code_artifact_versions()
        rows: list[dict[str, Any]] = []
        if not current:
            return rows
        for trace_index, output in enumerate(self.trace):
            for call_index, call in enumerate(output.tool_calls):
                if call.get("name") != "run_python":
                    continue
                arguments = call.get("arguments")
                declared = arguments.get("acceptance_case_ids") if isinstance(arguments, Mapping) else None
                case = (
                    self._implementation_contract_case_spec(str(declared[0]))["acceptance_case"]
                    if isinstance(declared, (tuple, list)) and len(declared) == 1
                    and self._is_acceptance_tester(output.agent_id) else {}
                )
                structured = bool(case.get("expected_facts") or case.get("checks"))
                if call.get("ok") is not True and not (
                    structured and call.get("failure_kind") == "execution_error"
                    and call.get("script_error_type") == "AssertionError"
                ):
                    continue
                exercised = self._business_paths_for_call(call, tuple(current), use_observations=structured)
                if structured:
                    observations = [
                        item for item in call.get("acceptance_observations", ())
                        if isinstance(item, Mapping) and item.get("path") in exercised
                        and any(
                            item.get("path") == entry.get("path") and item.get("entrypoint") == entry.get("entrypoint")
                            for entry in (call.get("runtime_entrypoint_calls") or ())
                        )
                    ]
                    try:
                        verify_acceptance_observations(case, observations)
                    except (ValueError, TypeError, KeyError):
                        continue
                    exercised = tuple(path for path in exercised if any(item["path"] == path for item in observations))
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
                        "source_paths": list(exercised),
                        "contract_observation_verified": structured,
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
                raw_source = item.get("source_sha256")
                source_hashes = (
                    [str(value) for value in raw_source]
                    if isinstance(raw_source, (list, tuple))
                    else [str(raw_source)] if raw_source else []
                )
                executed_hash = str(item.get("executed_version_sha256") or "")
                recorded_hash = executed_hash or (
                    source_hashes[0] if len(source_hashes) == 1 else ""
                )
                if source_hashes and (
                    recorded_hash not in source_hashes
                    or any(value not in current_hashes for value in source_hashes)
                ):
                    issues.append(
                        f"机器可读报告成功执行记录{index}的源码哈希字段相互冲突"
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
        phase_json_response: bool = False,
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
                    phase_json_response,
                )
                for agent_id in agent_ids
            )
        )
        self._capture_verified_source_checkpoints()
        return {output.agent_id: output for output in outputs}


def _json_objects_in_text(text: str) -> tuple[dict[str, Any] | list[Any], ...]:
    """Extract complete JSON objects/arrays embedded in ordinary stdout."""

    decoder = json.JSONDecoder()
    found: list[dict[str, Any] | list[Any]] = []
    seen: set[str] = set()
    for index, character in enumerate(text):
        if character not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            continue
        if not isinstance(value, (dict, list)):
            continue
        canonical = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        if canonical in seen:
            continue
        seen.add(canonical)
        found.append(value)
    return tuple(found)


def _build_executed_json_evidence(
    report: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Bind one actual JSON stdout value to a current-source behavioral run."""

    primary = next(
        (
            item
            for item in report.get("logical_artifact_bindings", [])
            if isinstance(item, Mapping)
            and item.get("logical_id") == "primary_source"
            and item.get("valid") is True
        ),
        None,
    )
    if not isinstance(primary, Mapping):
        return None
    source_path = str(primary.get("path") or "").replace("\\", "/")
    source_hash = str(primary.get("sha256") or "")
    source_name = Path(source_path).name
    assignments = [
        item
        for item in report.get("functional_alias_assignments", [])
        if isinstance(item, Mapping) and item.get("agent_id")
    ]
    tester_ids = {
        str(item.get("agent_id"))
        for item in assignments
        if str(item.get("alias_key") or "") == "testing"
    }
    owner_ids = {
        str(item.get("agent_id"))
        for item in assignments
        if str(item.get("alias_key") or "") == str(primary.get("owner") or "")
    }
    verified_calls = {
        (row.get("trace_index"), row.get("tool_call_index"))
        for row in report.get("implementation_contract_acceptance_evidence", ())
        if row.get("contract_observation_verified") is True
    }
    candidates: list[dict[str, Any]] = []
    for trace_index, output in enumerate(report.get("trace", [])):
        if not isinstance(output, Mapping):
            continue
        agent_id = str(output.get("agent_id") or "")
        if (tester_ids or owner_ids) and agent_id not in tester_ids | owner_ids:
            continue
        for call_index, call in enumerate(output.get("tool_calls", [])):
            structured_verified = (trace_index, call_index) in verified_calls
            if (
                not isinstance(call, Mapping)
                or call.get("name") != "run_python"
                or (call.get("ok") is not True and not structured_verified)
            ):
                continue
            arguments = call.get("arguments")
            code = str(arguments.get("code") or "") if isinstance(arguments, Mapping) else ""
            normalized_code = code.replace("\\", "/")
            if source_path not in normalized_code and source_name not in normalized_code:
                continue
            if not AgentNetworkRunner._business_paths_for_call(call, (source_path,), use_observations=structured_verified):
                continue
            def has_current_hash(snapshot: str) -> bool:
                return any(
                    isinstance(item, Mapping)
                    and str(item.get("path") or "").replace("\\", "/") == source_path
                    and str(item.get("sha256") or "") == source_hash
                    for item in call.get(snapshot, [])
                )
            if not has_current_hash("artifacts_after") or (
                call.get("runtime_entrypoint_calls") is not None and not has_current_hash("artifacts_before")
            ):
                continue
            observations = [
                item for item in call.get("acceptance_observations", ())
                if isinstance(item, Mapping) and item.get("path") == source_path
            ]
            if observations:
                if agent_id in tester_ids and not structured_verified:
                    continue
                values = []
                for item in observations:
                    facts = item.get("facts", {})
                    value = facts.get("output")
                    if report.get("diagnostic_replay_enabled") is True:
                        value = item.get("executed_json", value)
                    if facts.get("exit_code") == 0 and isinstance(value, (dict, list)):
                        values.append(value)
            else:
                try:
                    payload = json.loads(str(call.get("output") or ""))
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(payload, Mapping) or payload.get("exit_code") != 0:
                    continue
                values = _json_objects_in_text(str(payload.get("stdout") or ""))
            if not values:
                continue
            value = max(
                values,
                key=lambda item: len(json.dumps(item, ensure_ascii=False)),
            )
            canonical = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            candidates.append(
                {
                    "source_path": source_path,
                    "source_sha256": source_hash,
                    "agent_id": agent_id,
                    "agent_role": output.get("role"),
                    "trace_index": trace_index,
                    "tool_call_index": call_index,
                    "canonical_json": canonical,
                    "observed_business_output": bool(observations),
                    "canonical_sha256": hashlib.sha256(
                        canonical.encode("utf-8")
                    ).hexdigest(),
                    "json_value": value,
                }
            )
    tester_candidates = [
        item for item in candidates if str(item.get("agent_id")) in tester_ids
    ]
    pool = tester_candidates or [
        item for item in candidates if str(item.get("agent_id")) in owner_ids
    ]
    observed_pool = [item for item in pool if item["observed_business_output"]]
    return dict((observed_pool or pool)[-1]) if pool else None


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
