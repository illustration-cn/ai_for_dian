"""Deterministically freeze and render task context before model execution."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


CONTEXT_PRELOAD_POLICY_VERSION = "1.0"
MAX_CONTEXT_FILE_BYTES = 5_000_000
MAX_CONTEXT_BUNDLE_BYTES = 20_000_000


@dataclass(frozen=True)
class PreloadedContextFile:
    path: str
    size_bytes: int
    sha256: str
    content: str

    def evidence(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "status": "preloaded",
        }


@dataclass(frozen=True)
class PreloadedContextBundle:
    files: tuple[PreloadedContextFile, ...]
    fingerprint: str
    total_bytes: int

    @property
    def status(self) -> str:
        return "passed" if self.files else "not_required"

    def evidence(self) -> dict[str, Any]:
        return {
            "policy_version": CONTEXT_PRELOAD_POLICY_VERSION,
            "status": self.status,
            "fingerprint": self.fingerprint,
            "total_bytes": self.total_bytes,
            "files": [item.evidence() for item in self.files],
        }


def _bundle_fingerprint(files: tuple[PreloadedContextFile, ...]) -> str:
    payload = [
        {"path": item.path, "size_bytes": item.size_bytes, "sha256": item.sha256}
        for item in files
    ]
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def preload_task_context(
    task: Mapping[str, Any],
    *,
    project_root: Path,
) -> PreloadedContextBundle:
    """Read every declared context file once and freeze its exact content."""

    root = project_root.resolve()
    data_root = (root / "data").resolve()
    files: list[PreloadedContextFile] = []
    total_bytes = 0
    seen: set[str] = set()
    task_id = str(task.get("task_id") or "unknown")

    for raw_path in task.get("required_context_files", []):
        declared = str(raw_path).replace("\\", "/")
        if not declared or declared in seen:
            raise ValueError(f"{task_id}: required_context_files contains an empty or duplicate path")
        seen.add(declared)
        relative = Path(declared)
        if relative.is_absolute():
            raise ValueError(f"{task_id}: context path must be relative: {declared}")
        resolved = (root / relative).resolve()
        try:
            resolved.relative_to(data_root)
        except ValueError as exc:
            raise ValueError(
                f"{task_id}: context path must remain inside data/: {declared}"
            ) from exc
        if not resolved.is_file():
            raise ValueError(f"{task_id}: context file does not exist: {declared}")
        content_bytes = resolved.read_bytes()
        if len(content_bytes) > MAX_CONTEXT_FILE_BYTES:
            raise ValueError(
                f"{task_id}: context file exceeds {MAX_CONTEXT_FILE_BYTES} bytes: {declared}"
            )
        total_bytes += len(content_bytes)
        if total_bytes > MAX_CONTEXT_BUNDLE_BYTES:
            raise ValueError(
                f"{task_id}: context bundle exceeds {MAX_CONTEXT_BUNDLE_BYTES} bytes"
            )
        try:
            content = content_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{task_id}: context file is not UTF-8: {declared}") from exc
        files.append(
            PreloadedContextFile(
                path=relative.as_posix(),
                size_bytes=len(content_bytes),
                sha256=hashlib.sha256(content_bytes).hexdigest(),
                content=content,
            )
        )

    frozen = tuple(files)
    return PreloadedContextBundle(
        files=frozen,
        fingerprint=_bundle_fingerprint(frozen),
        total_bytes=total_bytes,
    )


def render_preloaded_context(bundle: PreloadedContextBundle) -> str:
    """Render the frozen bundle as an unambiguous prompt section."""

    if not bundle.files:
        return ""
    sections = [
        "以下是运行器在首个模型请求前确定性预加载的全部必需上下文。",
        "这些内容位于 context:// 只读命名空间；禁止覆盖、修改或把其路径用作输出路径。",
        "不要再次调用工具来证明读取；任何新文件必须写入本次运行指定的输出目录。",
    ]
    for item in bundle.files:
        virtual_path = "context://" + item.path.removeprefix("data/")
        sections.append(
            f'<required_context uri="{virtual_path}" readonly="true" sha256="{item.sha256}" '
            f'size_bytes="{item.size_bytes}">\n{item.content}\n</required_context>'
        )
    return "\n\n".join(sections)
