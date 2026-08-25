"""上下文数据的安全文件系统持久化。"""

import json
import re
import uuid
from pathlib import Path
from typing import Any

from coding_agent.workspace_tools import get_workspace_root

# Tool Call ID 最终会成为文件名，因此只保留安全字符。
UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")


def sanitize_tool_call_id(
    raw_tool_call_id: Any,
    *,
    fallback_index: int,
) -> str:
    """把 Tool Call ID 转换成安全文件名。"""

    if isinstance(raw_tool_call_id, str):
        normalized_id = raw_tool_call_id.strip()
    else:
        normalized_id = ""

    safe_id = UNSAFE_FILENAME_CHARS.sub(
        "_",
        normalized_id,
    )

    # 禁止 "."、".." 或仅由点组成的文件名。
    safe_id = safe_id.strip("._")

    if not safe_id:
        safe_id = f"unknown-tool-result-{fallback_index}"

    # 防止异常长 ID 制造超长 Windows 路径。
    return safe_id[:100]


def persist_tool_result(
    *,
    tool_call_id: Any,
    content: str,
    output_directory: Path,
    fallback_index: int,
) -> tuple[Path, str]:
    """
    把完整工具结果写入磁盘。

    返回：
        绝对文件路径；
        适合交给模型使用的相对工作区路径。
    """

    safe_tool_call_id = sanitize_tool_call_id(
        tool_call_id,
        fallback_index=fallback_index,
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (output_directory / f"{safe_tool_call_id}.txt").resolve()

    resolved_output_directory = output_directory.resolve()

    # 即使文件名清理代码将来发生变化，
    # 仍然不能允许最终路径逃逸。
    if resolved_output_directory not in output_path.parents:
        raise ValueError("工具结果输出路径逃逸出持久化目录")

    # 先写临时文件，再原子替换目标文件，
    # 避免程序中断后留下半个结果文件。
    temporary_path = output_path.with_suffix(".txt.tmp")

    temporary_path.write_text(
        content,
        encoding="utf-8",
    )

    temporary_path.replace(output_path)

    try:
        relative_path = output_path.relative_to(get_workspace_root()).as_posix()
    except ValueError:
        # 主要用于离线测试传入临时目录；
        # 正式运行默认一定在 WORKSPACE_ROOT 下。
        relative_path = output_path.as_posix()

    return output_path, relative_path


def write_transcript(
    *,
    messages: list[dict[str, Any]],
    transcript_directory: Path | None = None,
) -> tuple[Path, str]:
    """
    把完整消息历史写入 JSONL transcript。

    JSONL 每一行都是一个独立的消息对象。
    这种格式适合逐行读取、流式处理和故障恢复。
    """

    active_directory = (
        transcript_directory.resolve()
        if transcript_directory is not None
        else (get_workspace_root() / ".transcripts").resolve()
    )

    active_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # UUID 避免不同压缩批次覆盖同一个归档文件。
    transcript_path = active_directory / f"transcript_{uuid.uuid4().hex}.jsonl"

    # 使用 x 模式创建文件：
    # 如果理论上发生同名冲突，不允许静默覆盖旧归档。
    with transcript_path.open(
        mode="x",
        encoding="utf-8",
        newline="\n",
    ) as transcript_file:
        for message in messages:
            transcript_file.write(
                json.dumps(
                    message,
                    ensure_ascii=False,
                    default=str,
                )
            )
            transcript_file.write("\n")

    try:
        display_path = transcript_path.relative_to(get_workspace_root()).as_posix()
    except ValueError:
        # 离线测试会传入系统临时目录，
        # 因此允许测试环境返回绝对路径。
        display_path = transcript_path.as_posix()

    return transcript_path, display_path
