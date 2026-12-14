"""把收集到的文本问题集转换为稳定的 JSONL 实验数据集。
本文件只负责“无损转换原始任务”，不会自动猜测正式任务类型。
自动分类错误会直接污染质量阈值和 Router 标签，所以分类字段默认留空并等待人工审核。
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


# 数据格式版本。以后字段发生不兼容变化时要升级这个版本。
TASK_SCHEMA_VERSION = "1.2"

# 任务开始行，例如：Q073｜多 Agent 辅助写代码。
TASK_HEADER_RE = re.compile(r"^Q(?P<number>\d{3})\s*[｜|]\s*(?P<title>.+?)\s*$")

# 一级章节行，用于保留任务在原文中的大类上下文。
SECTION_RE = re.compile(r"^[一二三四五六七八]、.+$")

# 方括号小节通常表示项目组或问题子类，例如【LightAI】。
GROUP_RE = re.compile(r"^【(?P<group>.+)】$")


@dataclass
class TaskSource:
    """记录任务来自哪里，便于分层统计和检查数据泄漏。"""

    # curated 表示整理得到，real 表示真实提问，imitated 表示模仿创作。
    kind: str
    # 原始文件名，而不是绝对路径，避免数据集绑定某一台电脑。
    file: str
    # 原文件中的一级章节。
    section: str
    # 原文件中的项目组或子分组。
    group: str | None = None


@dataclass
class TaskLabels:
    """需要人工确认的实验标签。

    这些字段先保存为空。后续标注工具或人工审核完成后再填入，
    不要把章节标题直接当作模型训练标签。
    """

    # 六种正式质量评价类别之一；为空表示尚未分类。
    task_type: str | None = None
    # simple / medium / complex。
    complexity: str | None = None
    # independent / sequential / coupled / mixed。
    dependency: str | None = None
    # frontend / backend / agent / testing 等项目方向。
    project_direction: str | None = None
    # none / limited / iterative。
    feedback_requirement: str | None = None


@dataclass
class TaskRecord:
    """训练和评测流程使用的统一任务格式。"""

    # schema_version 使读取程序能拒绝不兼容的数据格式。
    schema_version: str
    # task_id 使用原始编号，例如 Q073，保持跨文件稳定。
    task_id: str
    # title 是任务标题，不包含 Q 编号。
    title: str
    # prompt 保存学员问题原文，不做摘要或改写。
    prompt: str
    # source 保存来源信息。
    source: TaskSource
    # split 只能在正式划分数据集后填写 train/dev/test。
    split: str | None = None
    # labels 保存人工标注的任务属性。
    labels: TaskLabels = field(default_factory=TaskLabels)
    # assets 保存代码仓库、附件、参考资料等相对路径。
    assets: list[str] = field(default_factory=list)
    # 每道任务最终会拥有自己的 EvaluationSpec 文件。
    evaluation_spec: str | None = None
    # pending 表示还没有完成人工分类和验收。
    review_status: str = "pending"
    # metadata 只放辅助信息，不作为默认训练特征。
    metadata: dict[str, Any] = field(default_factory=dict)
    # 下列字段由 audit_task_requirements.py 在逐题审核后写入。
    required_answer_elements: list[str] = field(default_factory=list)
    rubric_dimension_mode: str = "dynamic"
    requires_multi_agent: bool = False
    minimum_topology_agents: int = 1
    context_required: bool = False
    context_status: str = "not_required"
    required_context_files: list[str] = field(default_factory=list)

    def validate(self) -> None:
        """尽早拒绝会破坏实验的数据。"""

        # 任务 ID 必须严格为 Q 加三位数字。
        if not re.fullmatch(r"Q\d{3}", self.task_id):
            raise ValueError(f"非法任务 ID：{self.task_id!r}")
        # 空标题会让人工审核难以定位任务。
        if not self.title.strip():
            raise ValueError(f"{self.task_id} 的标题为空")
        # 空问题无法交给任何 Agent 执行。
        if not self.prompt.strip():
            raise ValueError(f"{self.task_id} 的 prompt 为空")
        # 数据集划分只接受三个约定值。
        if self.split not in {None, "train", "dev", "test"}:
            raise ValueError(f"{self.task_id} 的 split 非法：{self.split!r}")
        # 来源类型只接受明确枚举，避免同义词造成统计错误。
        if self.source.kind not in {"curated", "real", "imitated"}:
            raise ValueError(f"{self.task_id} 的 source.kind 非法")

    def to_dict(self) -> dict[str, Any]:
        """转换成可被 json.dumps 处理的普通字典。"""

        # dataclass 嵌套结构由 asdict 递归展开。
        return asdict(self)


def _source_kind(section: str) -> str:
    """只根据文档明确声明确定来源类型。"""

    # 第七章标题明确写着“同学真实提问”。
    if section.startswith("七、"):
        return "real"
    # 第八章标题明确写着“新增模仿提问”。
    if section.startswith("八、"):
        return "imitated"
    # 其他章节是整理后的任务，统一记作 curated。
    return "curated"


def _split_title(title: str, group: str | None) -> tuple[str | None, str]:
    """从“LightAI：调用大模型”中分离项目组和短标题。"""

    # 中文冒号和英文冒号都支持，只分割一次。
    parts = re.split(r"[：:]", title, maxsplit=1)
    # 有前缀时，把前缀作为更精确的 group。
    if len(parts) == 2 and parts[0].strip():
        return parts[0].strip(), parts[1].strip()
    # 没有前缀时保留当前【分组】。
    return group, title.strip()


def parse_question_file(path: str | Path) -> list[TaskRecord]:
    """解析“总问题集.txt”，返回保持原顺序的任务列表。"""

    # 转换为 Path 后读取 UTF-8 原文。
    source_path = Path(path)
    text = source_path.read_text(encoding="utf-8")
    # splitlines 不把换行符混入 prompt。
    lines = text.splitlines()

    # records 保存已经完成解析的任务。
    records: list[TaskRecord] = []
    # current_section 保存最近遇到的一级章节。
    current_section = "未分组"
    # current_group 保存最近遇到的【小节】。
    current_group: str | None = None
    # current_header 保存正在读取的任务头。
    current_header: re.Match[str] | None = None
    # prompt_lines 收集当前任务的多行问题正文。
    prompt_lines: list[str] = []

    def flush_current() -> None:
        """把当前任务写入 records；没有任务时什么也不做。"""

        nonlocal current_header, prompt_lines
        # 文件开头还没遇到 Q 编号时无需保存。
        if current_header is None:
            return

        # 从正则匹配中取出编号和标题。
        number = current_header.group("number")
        raw_title = current_header.group("title").strip()
        # 分离可能写在标题中的项目组前缀。
        task_group, clean_title = _split_title(raw_title, current_group)
        # 去掉任务正文前后的空行，但保留内部换行。
        prompt = "\n".join(prompt_lines).strip()

        # 创建统一的 TaskRecord。
        record = TaskRecord(
            schema_version=TASK_SCHEMA_VERSION,
            task_id=f"Q{number}",
            title=clean_title,
            prompt=prompt,
            source=TaskSource(
                kind=_source_kind(current_section),
                file=source_path.name,
                section=current_section,
                group=task_group,
            ),
            # 为评估规范预留一个稳定的相对路径。
            evaluation_spec=f"evaluation_specs/Q{number}.json",
        )
        # 保存前执行字段校验。
        record.validate()
        # 校验通过后加入结果。
        records.append(record)
        # 清空当前任务状态，准备读取下一题。
        current_header = None
        prompt_lines = []

    # 按原文件顺序逐行扫描。
    for line in lines:
        # strip 后用于识别结构，原始正文仍保存 strip 后的干净文本。
        stripped = line.strip()

        # 一级章节是任务之间的结构边界；先保存上一任务再更新 section。
        # 把这一步放在任务匹配之前，可以避免章节标题被并入上一题正文。
        if SECTION_RE.match(stripped):
            flush_current()
            current_section = stripped
            # 新一级章节开始时清空旧 group。
            current_group = None
            continue

        # 【小节】同样是结构边界；保存上一任务后更新当前 group。
        group_match = GROUP_RE.match(stripped)
        if group_match:
            flush_current()
            current_group = group_match.group("group").strip()
            continue

        # 先检查是否遇到新任务。
        task_match = TASK_HEADER_RE.match(stripped)
        if task_match:
            # 新任务开始前先保存上一任务。
            flush_current()
            # 记录新任务头。
            current_header = task_match
            # 新任务的正文从空列表开始。
            prompt_lines = []
            continue

        # 只有已经进入任务后，普通文本才属于 prompt。
        if current_header is not None:
            prompt_lines.append(stripped)

    # 文件结束后还要保存最后一题。
    flush_current()

    # 检查是否出现重复 ID。
    ids = [record.task_id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("任务集中存在重复 task_id")
    # 返回保持原顺序的任务。
    return records


def write_jsonl(records: Iterable[TaskRecord], output: str | Path) -> None:
    """把任务逐行写成 UTF-8 JSONL。"""

    # 创建输出路径的父目录。
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n" 保证跨平台 diff 稳定。
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        # 每个任务独占一行。
        for record in records:
            # 写入前再次校验，防止调用方修改后写入坏数据。
            record.validate()
            # ensure_ascii=False 让中文保持可读。
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL；质量系统可以用它查找任务。"""

    # result 保存普通字典，避免强迫其他模块依赖本模块 dataclass。
    result: list[dict[str, Any]] = []
    # 逐行读取，适合未来更大的任务集。
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            # 允许文件末尾或人工编辑产生空行。
            if not line.strip():
                continue
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL 第 {line_number} 行格式错误") from exc
    return result


def main() -> None:
    """命令行：python task_dataset.py 原始.txt data/tasks.jsonl。"""

    # 创建参数解析器。
    parser = argparse.ArgumentParser(description="把编号问题集转换为 JSONL")
    # input 是原始总问题集。
    parser.add_argument("input", help="原始问题集 txt 文件")
    # output 是转换后的 JSONL。
    parser.add_argument("output", help="输出 tasks.jsonl")
    # 解析命令行参数。
    args = parser.parse_args()

    # 解析全部任务。
    records = parse_question_file(args.input)
    # 写入 JSONL。
    write_jsonl(records, args.output)
    # 输出摘要，便于人工确认数量。
    print(f"已写入 {len(records)} 个任务：{args.output}")
    print("任务类型保持为空；请人工分类后再构建 EvaluationSpec。")


# 直接运行本文件时进入命令行入口；被 import 时不会自动执行。
if __name__ == "__main__":
    main()
