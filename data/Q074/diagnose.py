#!/usr/bin/env python3
"""One-shot, offline Python project diagnostics with four rule-based agents.

Does not execute the target project or install dependencies.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Finding:
    agent: str
    issue: str
    evidence: str
    action: str
    score: int


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace")


def environment_agent(project: Path, log: str) -> list[Finding]:
    findings: list[Finding] = []
    venv = (project / ".venv").is_dir() or (project / "venv").is_dir()
    in_venv = sys.prefix != sys.base_prefix
    if venv and not in_venv:
        findings.append(Finding(
            "环境 Agent", "项目存在虚拟环境，但诊断程序运行在系统解释器中",
            f"Python: {sys.executable}; 项目存在 .venv/ 或 venv/",
            "激活项目虚拟环境，并用该环境的 python -m pip 安装依赖、运行程序。", 65))
    if "SyntaxError" in log and ("match " in log or "case " in log):
        findings.append(Finding(
            "环境 Agent", "可能存在 Python 版本与语法不兼容",
            f"当前 Python {platform.python_version()}，日志包含 SyntaxError 和 match/case",
            "核对 pyproject.toml 中 requires-python；match/case 需要 Python 3.10+。", 70))
    if "PermissionError" in log or "[Errno 13]" in log:
        findings.append(Finding(
            "环境 Agent", "运行账户可能缺少文件权限",
            "日志出现 PermissionError / Errno 13",
            "检查路径的读写权限与运行账户，避免直接用管理员权限规避问题。", 75))
    if "No such file or directory" in log or "FileNotFoundError" in log:
        findings.append(Finding(
            "环境 Agent", "工作目录或文件路径可能不正确",
            "日志出现 FileNotFoundError / No such file or directory",
            "确认程序运行目录；使用 pathlib.Path(__file__).resolve().parent 构造资源文件路径。", 78))
    return findings


def dependencies_agent(project: Path, log: str) -> list[Finding]:
    findings: list[Finding] = []
    missing = re.search(r"(?:ModuleNotFoundError|ImportError): No module named ['\"]([^'\"]+)['\"]", log)
    if missing:
        module = missing.group(1)
        top_level = module.split(".")[0]
        try:
            providers = importlib.metadata.packages_distributions().get(top_level, [])
        except Exception:
            providers = []
        hint = providers[0] if providers else top_level
        findings.append(Finding(
            "依赖 Agent", f"无法导入模块 {module}",
            f"日志明确包含 No module named '{module}'；当前诊断环境可能与项目环境不同",
            f"在项目使用的 Python 环境中运行 python -m pip install -r requirements.txt（若存在）；"
            f"若依赖未声明，确认发行包名称后安装（候选：{hint}）并加入依赖配置。", 95))
    if "DistributionNotFound" in log or "ResolutionImpossible" in log:
        findings.append(Finding(
            "依赖 Agent", "可能存在依赖版本冲突或未安装",
            "日志出现 DistributionNotFound / ResolutionImpossible",
            "检查版本约束，运行 python -m pip check，统一锁定兼容版本。", 90))
    if "cannot import name" in log:
        findings.append(Finding(
            "依赖 Agent", "导入符号不存在，可能是 API 变化或循环导入",
            "日志包含 cannot import name",
            "检查实际安装包版本、导出符号与同名本地文件，排查循环导入。", 85))
    if not (project / "requirements.txt").exists() and not (project / "pyproject.toml").exists():
        findings.append(Finding(
            "依赖 Agent", "未发现常见依赖声明文件",
            "项目根目录缺少 requirements.txt 和 pyproject.toml",
            "若项目依赖第三方库，补充 requirements.txt 或 pyproject.toml 以便复现环境。", 40))
    return findings


def code_agent(project: Path, log: str) -> list[Finding]:
    findings: list[Finding] = []
    patterns = [
        ("NameError", "变量或函数名未定义", "检查拼写、作用域和初始化顺序。", 90),
        ("AttributeError", "对象不存在对应属性", "检查变量实际类型、是否为 None 以及第三方库 API。", 85),
        ("TypeError", "函数调用参数或数据类型不匹配", "定位异常所在行，检查参数数量、关键字和输入类型。", 85),
        ("KeyError", "字典缺少指定键", "核对数据字段，必要时使用 dict.get 并明确缺失处理。", 85),
        ("IndexError", "序列下标越界", "核查序列长度、循环边界和空数据。", 85),
        ("ValueError", "输入值或格式不符合预期", "验证输入范围、类型转换与解析格式。", 80),
        ("ZeroDivisionError", "发生除零", "检查除数并定义零值的处理策略。", 95),
    ]
    for token, issue, action, score in patterns:
        if token in log:
            findings.append(Finding("代码 Agent", issue, f"日志包含 {token}", action, score))
    if "SyntaxError" in log:
        findings.append(Finding("代码 Agent", "代码无法通过语法解析",
                                "日志包含 SyntaxError", "检查报错文件对应行和上一行的括号、冒号、缩进及引号。", 88))
    return findings


def coordinator(findings: list[Finding], project: Path, log: str) -> dict:
    findings = sorted(findings, key=lambda x: (-x.score, x.agent, x.issue))
    if not findings:
        findings = [Finding(
            "汇总 Agent", "未匹配到常见错误模式",
            "输入日志不足以定位典型环境、依赖或代码异常",
            "保存完整 Traceback，确认错误发生位置、当前解释器与启动命令。", 30)]
    return {
        "project": str(project.resolve()),
        "diagnostic_python": platform.python_version(),
        "diagnostic_interpreter": sys.executable,
        "note": "规则驱动的独立诊断角色；仅检查文本和项目结构，不执行目标项目。分数是规则优先级，不是概率。",
        "log_excerpt": log[-1200:],
        "top_recommendation": asdict(findings[0]),
        "all_findings": [asdict(f) for f in findings],
    }


def render(report: dict) -> str:
    lines = [
        "Python 项目一次性诊断报告",
        "=" * 30,
        f"项目目录：{report['project']}",
        f"诊断解释器：{report['diagnostic_interpreter']}",
        f"Python 版本：{report['diagnostic_python']}",
        "",
        "最优先建议：",
    ]
    first = report["top_recommendation"]
    lines.extend([f"- {first['issue']}", f"- 依据：{first['evidence']}", f"- 操作：{first['action']}", "", "全部诊断发现："])
    for i, finding in enumerate(report["all_findings"], 1):
        lines.extend([
            f"{i}. [{finding['agent']}] {finding['issue']}（优先级 {finding['score']}）",
            f"   依据：{finding['evidence']}",
            f"   建议：{finding['action']}",
        ])
    lines.extend(["", f"说明：{report['note']}"])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="一次性 Python 项目错误诊断")
    parser.add_argument("--project", type=Path, default=Path("."), help="项目根目录")
    parser.add_argument("--log", type=Path, required=True, help="错误日志文本文件")
    parser.add_argument("--output", type=Path, default=Path("diagnosis.json"), help="JSON 报告路径")
    args = parser.parse_args()

    if not args.project.is_dir():
        parser.error(f"项目目录不存在：{args.project}")
    if not args.log.is_file():
        parser.error(f"错误日志不存在：{args.log}")
    log = read_text(args.log)
    findings = (environment_agent(args.project, log)
                + dependencies_agent(args.project, log)
                + code_agent(args.project, log))
    report = coordinator(findings, args.project, log)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(render(report))
    print(f"\nJSON 报告已保存：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
