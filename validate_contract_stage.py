"""Validate only contract generation/recovery/review/freeze; default is offline."""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime
import json
import os
import hashlib
from pathlib import Path
from uuid import uuid4

from agent_system import Role, create_agent_network
from agent_tools import ToolConfig, ToolRegistry
from delivery_profiles import resolve_delivery_profiles, resolve_logical_deliverables, task_execution_prompt
from functional_aliases import resolve_functional_aliases
from contract_facts import strict_json_loads
from contract_repair import build_repair_groups, staged_object_syntax_patch, validate_group_invariants
from implementation_contract import (IMPLEMENTATION_CONTRACT_PATH, contract_prompt, contract_payload_hash, extract_contract_payload,
    apply_contract_patch, guard_contract_patch, contract_rule_stage_diagnostics)
from policy_registry import load_current_policy
from requirement_policy import contract_quality_findings, quality_assessment
from run_agent_network import AgentNetworkRunner, AgentOutput, ModelReply, OpenAICompatibleClient, load_environment

STAGE_DRIVER_VERSION = "1.5"


def task_sha256(task):
    return hashlib.sha256(json.dumps(task, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_candidate(report_path, task, topology, patch_path=None):
    """Recover a recorded draft. Its old review status grants no approval."""
    manifest = strict_json_loads(report_path.with_name("manifest.json").read_text(encoding="utf-8-sig"))
    report = strict_json_loads(report_path.read_text(encoding="utf-8-sig"))
    if (manifest.get("task_sha256") != task_sha256(task) or
        any(doc.get("task_id") != task["task_id"] or doc.get("topology") != topology for doc in (manifest, report)) or
        manifest.get("policy") != report.get("policy")):
        raise ValueError("来源报告与manifest、当前任务内容或拓扑不一致")
    candidate = report.get("imported_candidate")
    if candidate is not None:
        if contract_payload_hash(candidate) != report.get("candidate_sha256"):
            raise ValueError("已保存候选的哈希不一致")
    else:
        committed = [row for row in report.get("repair_history", [])
                     if row.get("outcome") in {"candidate_staged", "complete"}]
        for row in report.get("trace", []):
            if row.get("role") != "planner":
                continue
            try:
                value = extract_contract_payload(row["content"])
            except ValueError:
                continue
            if "behavior_rules" in value and candidate is None:
                candidate = value
            elif (candidate is not None and committed and "behavior_rules" in value
                  and committed[0].get("repair_mode") == "behavior_rebuild"
                  and committed[0].get("base_sha256") == contract_payload_hash(candidate)
                  and committed[0].get("candidate_sha256") == contract_payload_hash(value)):
                candidate = value
                committed.pop(0)
            elif candidate is not None and value.get("base_sha256") == contract_payload_hash(candidate):
                # Replay recorded edits only when the resulting hash matches
                # the next committed ledger entry, in order.
                if not committed:
                    continue
                try:
                    updated = apply_contract_patch(candidate, value, [
                        edit["path"] for edit in value["edits"] if isinstance(edit, dict) and "path" in edit])
                except (ValueError, TypeError, KeyError):
                    continue
                if contract_payload_hash(updated) == committed[0].get("candidate_sha256"):
                    candidate = updated
                    committed.pop(0)
            while candidate is not None and committed and committed[0].get("program_patch"):
                expected = committed[0]
                patch = staged_object_syntax_patch(candidate, contract_rule_stage_diagnostics(candidate))
                if patch != expected["program_patch"]:
                    raise ValueError("轨迹中的程序对象修复无法复现")
                candidate = apply_contract_patch(candidate, patch, [edit["path"] for edit in patch["edits"]])
                if contract_payload_hash(candidate) != expected.get("candidate_sha256"):
                    raise ValueError("程序对象修复的候选哈希不一致")
                committed.pop(0)
        if candidate is None or committed:
            raise ValueError("无法从原轨迹完整重建已提交候选")
    source_hash = contract_payload_hash(candidate)
    local_patch = None
    if patch_path is not None:
        local_patch = strict_json_loads(patch_path.read_text(encoding="utf-8-sig"))
        groups = build_repair_groups(candidate)
        if not groups:
            raise ValueError("本地补丁需要已有可定位的诊断")
        updated = apply_contract_patch(candidate, local_patch, groups[0]["paths"])
        guard_contract_patch(candidate, updated)
        validate_group_invariants(candidate, updated, groups[0])
        candidate = updated
    return candidate, {"report": str(report_path.resolve()), "source_policy": manifest["policy"],
                       "source_candidate_sha256": source_hash, "local_patch": local_patch}


def load_reviewed_contract(report_path, task, topology):
    """Load a real review and its exact frozen artifact for smoke."""
    if task.get("context_required") or task.get("required_context_files"):
        raise ValueError("此审查入口未绑定任务上下文，不能用于依赖外部上下文的任务")
    candidate, source = load_candidate(report_path, task, topology)
    report = strict_json_loads(report_path.read_text(encoding="utf-8-sig"))
    manifest = strict_json_loads(report_path.with_name("manifest.json").read_text(encoding="utf-8-sig"))
    current_policy = asdict(load_current_policy())
    # This transition changes execution evidence and delivery routing only.
    # Keep exact task, review, contract version and artifact checks below.
    preceding_execution_policy = {
        **current_policy,
        "tool_policy_version": "3.19",
        "handoff_policy_version": "4.57",
        "delivery_profile_policy_version": "4.1",
    }
    preceding_observation_policy = {
        **current_policy, "tool_policy_version": "3.20", "handoff_policy_version": "4.58",
        "delivery_profile_policy_version": "4.2",
    }
    preceding_ledger_policy = {
        **preceding_observation_policy, "tool_policy_version": "3.21", "handoff_policy_version": "4.59",
    }
    preceding_report_policy = {
        **current_policy, "tool_policy_version": "3.22", "handoff_policy_version": "4.60",
    }
    preceding_import_policy = {**current_policy, "handoff_policy_version": "4.61"}
    preceding_compaction_policy = {**current_policy, "handoff_policy_version": "4.62"}
    preceding_t3_policy = {**current_policy, "handoff_policy_version": "4.63"}
    preceding_t3_review_policy = {**current_policy, "handoff_policy_version": "4.64"}
    preceding_t3_observation_policy = {**current_policy, "handoff_policy_version": "4.65"}
    preceding_t3_replay_policy = {**current_policy, "handoff_policy_version": "4.66"}
    preceding_t3_alias_policy = {**current_policy, "handoff_policy_version": "4.67"}
    preceding_t3_json_review_policy = {**current_policy, "handoff_policy_version": "4.68"}
    preceding_t3_key_guard_policy = {**current_policy, "handoff_policy_version": "4.69"}
    preceding_t3_verdict_policy = {**current_policy, "handoff_policy_version": "4.70"}
    preceding_contract_rebuild_policy = {**current_policy, "handoff_policy_version": "4.71"}
    preceding_contract_budget_policy = {**current_policy, "handoff_policy_version": "4.72"}
    preceding_staged_policy = {**current_policy, "handoff_policy_version": "4.73"}
    preceding_batched_syntax_policy = {**current_policy, "handoff_policy_version": "4.74"}
    preceding_grouped_semantic_policy = {**current_policy, "handoff_policy_version": "4.75"}
    preceding_linked_decisions_policy = {**current_policy, "handoff_policy_version": "4.76"}
    preceding_coverage_evidence_policy = {**current_policy, "handoff_policy_version": "4.77"}
    preceding_conflict_witness_policy = {**current_policy, "handoff_policy_version": "4.78"}
    preceding_shared_condition_policy = {**current_policy, "handoff_policy_version": "4.79"}
    preceding_final_rule_patch_policy = {**current_policy, "handoff_policy_version": "4.80"}
    preceding_field_patch_recovery_policy = {**current_policy, "handoff_policy_version": "4.81"}
    preceding_unresolved_patch_policy = {**current_policy, "handoff_policy_version": "4.82"}
    preceding_object_syntax_policy = {**current_policy, "handoff_policy_version": "4.83"}
    if (source["source_policy"] not in (current_policy, preceding_object_syntax_policy, preceding_unresolved_patch_policy, preceding_field_patch_recovery_policy, preceding_final_rule_patch_policy, preceding_shared_condition_policy, preceding_conflict_witness_policy, preceding_coverage_evidence_policy, preceding_linked_decisions_policy, preceding_grouped_semantic_policy, preceding_batched_syntax_policy, preceding_staged_policy, preceding_contract_budget_policy, preceding_contract_rebuild_policy, preceding_t3_verdict_policy, preceding_t3_key_guard_policy, preceding_t3_json_review_policy, preceding_t3_replay_policy, preceding_t3_alias_policy, preceding_t3_observation_policy, preceding_t3_review_policy, preceding_t3_policy, preceding_compaction_policy, preceding_import_policy, preceding_report_policy, preceding_ledger_policy, preceding_observation_policy, preceding_execution_policy) or
        manifest.get("offline") is not False or report.get("mode") != "paid_candidate_review" or
        report.get("stage_status") != "frozen" or report.get("contract_frozen") is not True):
        raise ValueError("完整 smoke 需要当前策略下真实审查并冻结的候选")
    trace = report.get("trace") or []
    if not trace or trace[-1].get("role") != "reviewer" or not trace[-1].get("model_requests"):
        raise ValueError("缺少真实 Reviewer 的最终审查记录")
    binding = report.get("binding") or {}
    relative_path = f"deliverables/{IMPLEMENTATION_CONTRACT_PATH}"
    if binding.get("path") != relative_path or binding.get("frozen") is not True or binding.get("valid") is not True:
        raise ValueError("冻结产物登记无效")
    artifact = report_path.parent / "workspace" / relative_path
    content = artifact.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != binding.get("sha256") or digest != report.get("review_candidate_sha256"):
        raise ValueError("审查候选、冻结登记和文件哈希不一致")
    frozen = strict_json_loads(content)
    AgentNetworkRunner._validate_contract_review(trace[-1]["content"], frozen)
    return candidate, {"review_report": str(report_path.resolve()), "sha256": digest}


def success_fixture() -> dict:
    """A local protocol fixture, not a proposed Q146 task specification."""
    return {
        "objective": "离线协议基准：按显式格式和版本选择分支",
        "decisions": [{"id": "D1", "subject": "识别", "requirement": "行为见R1和R2", "rationale": "显式版本"}],
        "behavior_rules": [
            {"id": "R1", "decision_ids": ["D1"], "when": {"input.format": "yaml", "input.version": 1, "input.host": {"$type": "string"}},
             "then": {"exit_code": 0, "output.version": 2, "output.host": {"$op": "copy", "path": "input.host"}}, "overrides": []},
            {"id": "R2", "decision_ids": ["D1"], "when": {"input.format": "json", "input.version": 2, "input.host": {"$type": "string"}},
             "then": {"exit_code": 0, "output.version": 2, "output.host": {"$op": "copy", "path": "input.host"}}, "overrides": []},
        ],
        "acceptance_cases": [
            {"id": "AC1", "rule_ids": ["R1"], "given": "合法YAML，version=1", "when": "迁移",
             "fixture": {"input": {"format": "yaml", "version": 1, "host": "db.local"}},
             "checks": [{"op": "same_sha256", "before": "input_before", "after": "input_after"}]},
            {"id": "AC2", "rule_ids": ["R2"], "given": "首步输出JSON，version=2", "when": "再次迁移",
             "fixture": {"input": {"format": "json", "version": 2, "host": "cache.internal"}},
             "checks": [{"op": "same_bytes", "before": "first_output", "after": "second_output"}]},
            {"id": "AC3", "rule_ids": ["R1"], "given": "第二组合法YAML", "when": "迁移",
             "fixture": {"input": {"format": "yaml", "version": 1, "host": "cache.internal"}}},
        ],
        "invariants": ["输入只读"], "unresolved": [],
    }


class FixtureClient:
    def __init__(self, repair: bool = False):
        self.repair = repair

    async def complete_json(self, messages):
        instruction = messages[-1]["content"]
        if "【冻结前契约一致性检查】" in instruction:
            value = {"consistent": True, "conflicts": [], "observations": []}
        elif "【验收夹具阶段】" in instruction:
            value = {"acceptance_cases": success_fixture()["acceptance_cases"]}
        elif "本轮只返回字段补丁" in instruction:
            baseline = self._rules()
            expected = success_fixture()["behavior_rules"]
            value = {"base_sha256": contract_payload_hash(baseline), "edits": [
                {"op": "set", "path": f"/behavior_rules/{index}/{field}", "value": expected[index][field]}
                for index, field in ((0, "when"), (0, "then"), (1, "when"))
            ]}
        elif "【规则草案】" in instruction:
            value = self._rules()
        elif "定向补丁恢复" in instruction:
            baseline = json.loads(instruction.split("原始候选：")[-1])
            value = {"base_sha256": contract_payload_hash(baseline), "edits": [
                {"op": "set", "path": "/behavior_rules/0/decision_ids", "value": ["D1"]}
            ]}
        else:
            value = success_fixture()
            if self.repair:
                value["behavior_rules"][0]["decision_ids"] = ["D404"]
        return ModelReply(content=json.dumps(value, ensure_ascii=False), model_requests=0)

    def _rules(self):
        payload = success_fixture()
        del payload["acceptance_cases"]
        if self.repair:
            payload["behavior_rules"][0]["when"]["input.host"] = {"$type": "present"}
            payload["behavior_rules"][0]["then"] = {"$literal": {"output.version": 2}}
            payload["behavior_rules"][1]["when"]["input.host"] = {"$type": "str"}
        return payload

    complete = complete_json


class LimitedClient:
    def __init__(self, client, limit: int):
        self.client, self.limit, self.calls = client, limit, 0

    async def complete_json(self, messages):
        if self.calls >= self.limit:
            raise RuntimeError(f"契约阶段达到模型调用上限{self.limit}，停止")
        self.calls += 1
        return await self.client.complete_json(messages)

    complete = complete_json


def load_stage_api_config(execute_model: bool, base_url: str | None) -> tuple[str | None, str | None]:
    if not execute_model:
        return None, None
    load_environment()  # Existing project loader; terminal variables take precedence.
    return (base_url or os.environ.get("AI_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
            os.environ.get("AI_API_KEY") or os.environ.get("OPENAI_API_KEY"))


async def validate_stage(task: dict, destination: Path, client, *, topology: str, offline: bool,
                         imported=None, staged: bool = True) -> dict:
    destination = destination.resolve()
    network = create_agent_network(topology, run_id=destination.name)
    plan = resolve_functional_aliases(task["prompt"], network, required=bool(task.get("requires_multi_agent"))).to_dict()
    plan["logical_deliverables"] = list(resolve_logical_deliverables(task, plan))
    (destination / "workspace").mkdir(parents=True, exist_ok=False)
    registry = ToolRegistry(ToolConfig(enabled=True, workspace_root=destination / "workspace",
                                      python_workspace_root=destination / "workspace", output_directory="deliverables"))
    registry.configure_logical_deliverables(plan["logical_deliverables"])
    runner = AgentNetworkRunner(network, client, tool_registry=registry, functional_alias_plan=plan,
                                delivery_profiles=resolve_delivery_profiles(task), max_concurrency=1,
                                staged_contract_generation=staged and imported is None)
    result = {"mode": "offline_fixture" if offline else "paid_contract_stage", "task_id": task["task_id"],
              "topology": topology, "policy": asdict(load_current_policy()), "contract_frozen": False,
              "delivery_passed": False, "judge_evaluated": False,
              "staged_contract_generation": runner.staged_contract_generation}
    try:
        if not runner.implementation_contract_required:
            raise ValueError("任务未声明实现契约，不能使用该验证入口")
        if task.get("context_required") or task.get("required_context_files"):
            raise ValueError("此局部入口暂不支持需预加载上下文的题目")
        task_text = task_execution_prompt(task)
        planner = network.agents_by_role(Role.PLANNER)[0].agent_id
        if runner.staged_contract_generation:
            initial = {planner: await runner._call_agent(planner, task_text, (), 1)}
        elif imported is None:
            initial = await runner._run_batch_with_phase((planner,), task_text, {planner: ()}, 1,
                "只生成本任务候选契约，尚未冻结：" + contract_prompt(json_only=True),
                phase_tool_names=(), phase_json_response=True)
        else:
            payload, source = imported
            result.update(mode="candidate_preflight" if offline else "paid_candidate_review",
                          imported_candidate=payload, candidate_source=source,
                          candidate_sha256=contract_payload_hash(payload), stage_status="static_blocked")
            runner.contract_quality = quality_assessment(contract_quality_findings(payload))
            parsed = runner.preflight_implementation_contract(task_text, payload)
            canonical = runner.implementation_contract_artifact_text(parsed)
            result["review_candidate_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            result["stage_status"] = "ready_for_review"
            if offline:
                return result
            result["stage_status"] = "review_pending"
            initial = {planner: AgentOutput(planner, "planner", 1, json.dumps(payload, ensure_ascii=False), 0, 0)}
        await runner._ensure_implementation_contract(task_text, initial, round_index=2, review_only=imported is not None)
        result.update(contract_frozen=True, stage_status="frozen", binding=runner.implementation_contract_binding)
    except Exception as exc:
        if result.get("stage_status") == "review_pending":
            result["stage_status"] = "review_failed"
        result.update(error_type=type(exc).__name__, error=str(exc))
    finally:
        result["contract_quality"] = runner.contract_quality
        result["repair_history"] = runner.contract_repair_history
        result["contract_static_notes"] = runner.contract_static_notes
        result["trace"] = [asdict(row) for row in runner.trace]
        result["total_tokens"] = sum(r.prompt_tokens + r.completion_tokens for r in runner.trace)
        result["model_requests"] = sum(r.model_requests for r in runner.trace)
        result["stage_calls_attempted"] = getattr(client, "calls", None)
        result["stage_driver_version"] = STAGE_DRIVER_VERSION
        (destination / "stage_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-file", type=Path, default=root / "data/tasks.jsonl")
    parser.add_argument("--task-id", default="Q146")
    parser.add_argument("--topology", choices=("T2", "T3", "T4"), default="T4")
    parser.add_argument("--output-dir", type=Path, default=root / "results")
    parser.add_argument("--execute-model", action="store_true", help="显式启用付费模型；默认使用离线协议夹具")
    parser.add_argument("--fixture-repair", action="store_true", help="离线夹具提交多个语法错误，再用一份限域补丁修复")
    parser.add_argument("--candidate-report", type=Path, help="从既有 stage_report.json 导入候选。默认只做离线预检")
    parser.add_argument("--candidate-patch", type=Path, help="导入时应用显式提供的哈希绑定补丁")
    parser.add_argument("--max-model-calls", type=int, default=8)
    parser.add_argument("--base-url", default=os.environ.get("AI_BASE_URL") or os.environ.get("OPENAI_BASE_URL"))
    args = parser.parse_args()
    if args.max_model_calls < 1:
        parser.error("调用上限必须大于0")
    if args.execute_model and args.fixture_repair:
        parser.error("付费执行不能混入离线夹具")
    if (args.candidate_patch and not args.candidate_report) or (args.candidate_report and args.fixture_repair):
        parser.error("候选补丁只能配合候选导入，导入不能混入离线夹具")
    task = next((json.loads(line) for line in args.tasks_file.read_text(encoding="utf-8").splitlines()
                 if line.strip() and json.loads(line).get("task_id") == args.task_id), None)
    if task is None:
        parser.error("找不到题目")
    if task.get("context_required") or task.get("required_context_files"):
        parser.error("此局部入口暂不支持需预加载上下文的题目")
    imported = None
    if args.candidate_report:
        try:
            imported = load_candidate(args.candidate_report, task, args.topology, args.candidate_patch)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    args.base_url, key = load_stage_api_config(args.execute_model, args.base_url)
    if args.execute_model and (not key or not args.base_url):
        parser.error("真实验证缺少API配置；请在项目.env或终端配置API地址和密钥")
    destination = args.output_dir / ("contract-stage-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8])
    destination.mkdir(parents=True, exist_ok=False)
    manifest = {"task_id": args.task_id, "topology": args.topology, "offline": not args.execute_model,
                "stage_driver_version": STAGE_DRIVER_VERSION,
                "model": "deepseek-flash", "thinking": "disabled", "max_model_calls": args.max_model_calls,
                "judge": False, "policy": asdict(load_current_policy()),
                "task_sha256": task_sha256(task)}
    (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    async def run():
        underlying = OpenAICompatibleClient(model="deepseek-flash", api_key=key or "", base_url=args.base_url,
            thinking_mode="disabled", max_retries=2, timeout=180) if args.execute_model else FixtureClient(args.fixture_repair)
        try:
            return await validate_stage(task, destination, LimitedClient(underlying, args.max_model_calls),
                                        topology=args.topology, offline=not args.execute_model, imported=imported)
        finally:
            if args.execute_model:
                await underlying.client.close()
    result = asyncio.run(run())
    print(destination)
    print("contract_frozen=", result["contract_frozen"], "tokens=", result["total_tokens"], "error=", result.get("error", ""))
    if imported is not None:
        print("stage_status=", result["stage_status"])
    raise SystemExit(0 if result["contract_frozen"] or result.get("stage_status") == "ready_for_review" else 1)


if __name__ == "__main__":
    main()
