"""定义 Memory 轻量索引的数据结构和文档格式。"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import UUID

from coding_agent.memory.models import (
    MEMORY_TYPES,
    MemoryRecord,
    MemoryType,
)
from coding_agent.memory.storage import format_memory_datetime

# Memory 的正文文件是主数据。
# MEMORY.md 只是可以重新生成的派生索引。
MEMORY_INDEX_FILENAME = "MEMORY.md"
# Memory Index 中允许出现的全部字段。
#
# 解析时采取严格协议：
# 1. 缺少字段时拒绝；
# 2. 出现额外字段时拒绝；
# 3. 字段类型不正确时拒绝。
MEMORY_INDEX_FIELDS = frozenset(
    {
        "record_id",
        "name",
        "description",
        "type",
        "revision",
        "updated_at",
        "filename",
    }
)


@dataclass(
    frozen=True,
    slots=True,
)
class MemoryIndexEntry:
    """Memory 索引中的一条轻量记录，不包含完整正文。"""

    record_id: str
    name: str
    description: str
    memory_type: MemoryType
    revision: int
    updated_at: datetime
    filename: str


def build_memory_index_entry(
    record: MemoryRecord,
    *,
    filename: str,
) -> MemoryIndexEntry:
    """
    根据完整 MemoryRecord 创建轻量索引项。

    索引只保留选择阶段所需的元数据，
    不把完整 body 放进索引。
    """

    if not isinstance(record, MemoryRecord):
        raise TypeError("record 必须是 MemoryRecord")

    if not isinstance(filename, str):
        raise TypeError("filename 必须是字符串")

    normalized_filename = filename.strip()

    if not normalized_filename:
        raise ValueError("filename 不能为空")

    # 索引中只允许保存文件名，不能保存带目录的路径。
    #
    # 防止未来读取索引时出现路径穿越：
    # ../../outside.md
    if Path(normalized_filename).name != normalized_filename:
        raise ValueError("filename 只能包含文件名，不能包含目录")

    if not normalized_filename.endswith(".md"):
        raise ValueError("Memory filename 必须以 .md 结尾")

    return MemoryIndexEntry(
        record_id=record.record_id,
        name=record.name,
        description=record.description,
        memory_type=record.memory_type,
        revision=record.revision,
        updated_at=record.updated_at,
        filename=normalized_filename,
    )


def render_memory_index(
    entries: Iterable[MemoryIndexEntry],
) -> str:
    """
    把索引项编码为轻量 Markdown 文档。

    每条记录使用一个 JSON 对象：
    1. 便于人类查看；
    2. 避免名称中的冒号、引号、中文造成解析歧义；
    3. 后续 Recall 阶段可以逐行解析。
    """

    normalized_entries = list(entries)

    for entry in normalized_entries:
        if not isinstance(entry, MemoryIndexEntry):
            raise TypeError("entries 中的元素必须是 MemoryIndexEntry")

    # 最近更新的记录排在前面。
    #
    # record_id 作为第二排序键，
    # 保证 updated_at 相同时结果仍然稳定。
    normalized_entries.sort(
        key=lambda item: (
            item.updated_at,
            item.record_id,
        ),
        reverse=True,
    )

    lines = [
        "# Memory Index",
        "",
        "<!-- 此文件由程序自动生成，请勿手动编辑。 -->",
        "<!-- Memory Markdown 文件才是主数据。 -->",
        "",
    ]

    for entry in normalized_entries:
        payload = {
            "record_id": entry.record_id,
            "name": entry.name,
            "description": entry.description,
            "type": entry.memory_type,
            "revision": entry.revision,
            "updated_at": format_memory_datetime(entry.updated_at),
            "filename": entry.filename,
        }

        encoded_payload = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        lines.append(f"- {encoded_payload}")

    return "\n".join(lines) + "\n"


def parse_index_datetime(
    value: object,
) -> datetime:
    """解析 Memory Index 中的 ISO 8601 时间。"""

    if not isinstance(value, str):
        raise TypeError("Memory Index 的 updated_at 必须是字符串")

    normalized_value = value.strip()

    if normalized_value.endswith("Z"):
        normalized_value = normalized_value[:-1] + "+00:00"

    try:
        parsed_value = datetime.fromisoformat(normalized_value)
    except ValueError as error:
        raise ValueError("Memory Index 的 updated_at 不是合法 ISO 8601 时间") from error

    if parsed_value.tzinfo is None or parsed_value.utcoffset() is None:
        raise ValueError("Memory Index 的 updated_at 必须包含时区")

    return parsed_value.astimezone(UTC)


def parse_memory_index_entry(
    payload: object,
) -> MemoryIndexEntry:
    """校验并解析一条 Memory Index 记录。"""

    if not isinstance(payload, dict):
        raise TypeError("Memory Index 条目必须是 JSON 对象")

    actual_fields = set(payload)

    missing_fields = MEMORY_INDEX_FIELDS - actual_fields
    extra_fields = actual_fields - MEMORY_INDEX_FIELDS

    if missing_fields:
        raise ValueError("Memory Index 条目缺少字段：" + ", ".join(sorted(missing_fields)))

    if extra_fields:
        raise ValueError("Memory Index 条目包含未知字段：" + ", ".join(sorted(extra_fields)))

    record_id = payload["record_id"]
    name = payload["name"]
    description = payload["description"]
    memory_type_value = payload["type"]
    revision = payload["revision"]
    updated_at_value = payload["updated_at"]
    filename = payload["filename"]

    string_fields = {
        "record_id": record_id,
        "name": name,
        "description": description,
        "type": memory_type_value,
        "filename": filename,
    }

    for field_name, value in string_fields.items():
        if not isinstance(value, str):
            raise TypeError(f"Memory Index 字段 {field_name} 必须是字符串")

    normalized_record_id = str(UUID(record_id.strip()))
    normalized_name = " ".join(name.split())
    normalized_description = " ".join(description.split())
    normalized_type = memory_type_value.strip()
    normalized_filename = filename.strip()

    if not normalized_name:
        raise ValueError("Memory Index 的 name 不能为空")

    if not normalized_description:
        raise ValueError("Memory Index 的 description 不能为空")

    if normalized_type not in MEMORY_TYPES:
        raise ValueError(f"Memory Index 包含未知 Memory 类型：{normalized_type}")

    # bool 是 int 的子类，因此这里不能使用 isinstance(revision, int)。
    if type(revision) is not int:
        raise TypeError("Memory Index 的 revision 必须是整数")

    if revision < 1:
        raise ValueError("Memory Index 的 revision 必须大于或等于 1")

    if Path(normalized_filename).name != normalized_filename:
        raise ValueError("Memory Index 的 filename 不能包含目录")

    expected_filename_prefix = f"{normalized_record_id}--"

    if not normalized_filename.startswith(expected_filename_prefix):
        raise ValueError("Memory Index 的 filename 与 record_id 不一致")

    if not normalized_filename.endswith(".md"):
        raise ValueError("Memory Index 的 filename 必须以 .md 结尾")

    return MemoryIndexEntry(
        record_id=normalized_record_id,
        name=normalized_name,
        description=normalized_description,
        memory_type=cast(
            MemoryType,
            normalized_type,
        ),
        revision=revision,
        updated_at=parse_index_datetime(updated_at_value),
        filename=normalized_filename,
    )


def parse_memory_index(
    document: str,
) -> list[MemoryIndexEntry]:
    """把 MEMORY.md 解析成结构化的轻量索引。"""

    if not isinstance(document, str):
        raise TypeError("Memory Index 文档必须是字符串")

    entries: list[MemoryIndexEntry] = []
    seen_record_ids: set[str] = set()

    for line_number, line in enumerate(
        document.splitlines(),
        start=1,
    ):
        normalized_line = line.strip()

        # 标题、空行和注释不属于索引项。
        if not normalized_line.startswith("- "):
            continue

        encoded_payload = normalized_line[2:].strip()

        try:
            payload = json.loads(encoded_payload)
        except json.JSONDecodeError as error:
            raise ValueError(f"Memory Index 第 {line_number} 行不是合法 JSON") from error

        entry = parse_memory_index_entry(payload)

        if entry.record_id in seen_record_ids:
            raise ValueError(f"Memory Index 包含重复 record_id：{entry.record_id}")

        seen_record_ids.add(entry.record_id)
        entries.append(entry)

    return entries
