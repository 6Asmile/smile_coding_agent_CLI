"""定义 Memory 文件名和 Markdown 文档协议。"""

import hashlib
import json
import re
import unicodedata
from datetime import UTC, datetime
from typing import cast

from coding_agent.memory.models import (
    MemoryRecord,
    MemoryType,
)

# Memory 文档允许出现的全部 frontmatter 字段。
#
# 这里采取严格协议：
# 1. 缺少字段时拒绝读取；
# 2. 包含未知字段时拒绝读取；
# 3. 包含重复字段时拒绝读取。
#
# 这样可以避免损坏文件被程序静默接受。
MEMORY_FRONTMATTER_FIELDS = frozenset(
    {
        "schema_version",
        "record_id",
        "revision",
        "created_at",
        "updated_at",
        "name",
        "description",
        "type",
    }
)


def memory_slug(
    name: str,
) -> str:
    """
    根据 Memory 名称生成稳定、安全的文件名主体。

    文件名包含：
    1. 人类可读的规范化前缀；
    2. 原始规范化名称的短哈希。

    短哈希用于降低以下名称发生碰撞的风险：
        "coding style"
        "coding-style"
    """

    if not isinstance(name, str):
        raise TypeError("Memory 名称必须是字符串")

    normalized_name = (
        unicodedata.normalize(
            "NFKC",
            name,
        )
        .strip()
        .lower()
    )

    if not normalized_name:
        raise ValueError("Memory 名称不能为空")

    # 保留 Unicode 字母、数字、下划线和连字符。
    # Windows 文件名不允许的标点会被替换为连字符。
    readable_prefix = re.sub(
        r"[^\w-]+",
        "-",
        normalized_name,
        flags=re.UNICODE,
    )

    # 连续分隔符合并，防止生成难读的文件名。
    readable_prefix = re.sub(
        r"[-_]{2,}",
        "-",
        readable_prefix,
    ).strip("._-")

    if not readable_prefix:
        readable_prefix = "memory"

    # 限制可读部分长度，防止路径过长。
    readable_prefix = readable_prefix[:48]

    digest = hashlib.sha256(normalized_name.encode("utf-8")).hexdigest()[:10]

    return f"{readable_prefix}-{digest}"


def format_memory_datetime(
    value: datetime,
) -> str:
    """
    把带时区的 datetime 编码为 UTC ISO 8601 字符串。

    示例：
        2026-08-23T10:20:30.123456Z

    使用 Z 明确表示 UTC，避免文件中的时间语义不清。
    """

    if not isinstance(value, datetime):
        raise TypeError("Memory 时间字段必须是 datetime")

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Memory 时间字段必须包含时区信息")

    return (
        value.astimezone(UTC)
        .isoformat()
        .replace(
            "+00:00",
            "Z",
        )
    )


def render_memory_document(
    record: MemoryRecord,
) -> str:
    """
    把 MemoryRecord 编码为 Markdown 文档。

    frontmatter 中的全部值统一使用 JSON 编码。
    JSON 标量同时属于合法 YAML 标量，能够安全表示：
    1. 字符串中的引号；
    2. 中文和特殊字符；
    3. 整数版本号；
    4. ISO 8601 时间字符串。
    """

    if not isinstance(
        record,
        MemoryRecord,
    ):
        raise TypeError("record 必须是 MemoryRecord")

    # 使用有序元组明确控制文档字段顺序。
    #
    # 虽然解析不依赖字段顺序，
    # 但固定顺序可以让文件更容易阅读和比较。
    metadata_items: tuple[
        tuple[str, object],
        ...,
    ] = (
        (
            "schema_version",
            record.schema_version,
        ),
        (
            "record_id",
            record.record_id,
        ),
        (
            "revision",
            record.revision,
        ),
        (
            "created_at",
            format_memory_datetime(record.created_at),
        ),
        (
            "updated_at",
            format_memory_datetime(record.updated_at),
        ),
        (
            "name",
            record.name,
        ),
        (
            "description",
            record.description,
        ),
        (
            "type",
            record.memory_type,
        ),
    )

    frontmatter_lines = [
        "---",
    ]

    for field_name, value in metadata_items:
        encoded_value = json.dumps(
            value,
            ensure_ascii=False,
        )

        frontmatter_lines.append(f"{field_name}: {encoded_value}")

    frontmatter_lines.extend(
        [
            "---",
            "",
            record.body,
            "",
        ]
    )

    return "\n".join(frontmatter_lines)


def parse_frontmatter_value(
    *,
    field_name: str,
    encoded_value: str,
) -> object:
    """
    解析一个使用 JSON 标量格式编码的元数据值。

    字段的具体类型由后续字段级校验负责。
    """

    try:
        return json.loads(encoded_value)
    except json.JSONDecodeError as error:
        raise ValueError(f"Memory frontmatter 字段 {field_name} 不是有效 JSON 标量") from error


def require_metadata_string(
    metadata: dict[str, object],
    field_name: str,
) -> str:
    """读取并校验一个字符串类型的元数据字段。"""

    value = metadata[field_name]

    if not isinstance(value, str):
        raise TypeError(f"Memory frontmatter 字段 {field_name} 必须是字符串")

    return value


def require_metadata_int(
    metadata: dict[str, object],
    field_name: str,
) -> int:
    """
    读取并校验一个整数类型的元数据字段。

    使用 type(value) is int，
    避免把 JSON 中的 true 错误当成整数 1。
    """

    value = metadata[field_name]

    if type(value) is not int:
        raise TypeError(f"Memory frontmatter 字段 {field_name} 必须是整数")

    return value


def require_metadata_datetime(
    metadata: dict[str, object],
    field_name: str,
) -> datetime:
    """
    读取并解析 ISO 8601 时间字段。

    支持：
        2026-08-23T10:20:30Z
        2026-08-23T18:20:30+08:00

    MemoryRecord 会在最后把时间统一规范化为 UTC。
    """

    encoded_value = require_metadata_string(
        metadata,
        field_name,
    )

    # datetime.fromisoformat 对偏移格式支持很好。
    # 将尾部 Z 显式转换为 +00:00，
    # 也方便理解这是 UTC 偏移。
    normalized_value = encoded_value

    if normalized_value.endswith("Z"):
        normalized_value = normalized_value[:-1] + "+00:00"

    try:
        return datetime.fromisoformat(normalized_value)
    except ValueError as error:
        raise ValueError(f"Memory frontmatter 字段 {field_name} 不是有效 ISO 8601 时间") from error


def parse_memory_document(
    document: str,
) -> MemoryRecord:
    """
    把受控格式的 Markdown 文档解析为 MemoryRecord。

    这里只接受本 Harness 生成的 frontmatter 子集，
    不尝试实现完整 YAML 解析器。
    """

    if not isinstance(
        document,
        str,
    ):
        raise TypeError("Memory 文档必须是字符串")

    lines = document.splitlines()

    if not lines or lines[0].strip() != "---":
        raise ValueError("Memory 文档缺少起始 frontmatter")

    try:
        frontmatter_end = lines.index(
            "---",
            1,
        )
    except ValueError as error:
        raise ValueError("Memory 文档缺少结束 frontmatter") from error

    metadata: dict[
        str,
        object,
    ] = {}

    for line in lines[1:frontmatter_end]:
        field_name, separator, encoded_value = line.partition(":")

        normalized_field_name = field_name.strip()

        if not separator:
            raise ValueError(f"Memory frontmatter 存在非法行：{line}")

        if normalized_field_name not in MEMORY_FRONTMATTER_FIELDS:
            raise ValueError(f"Memory frontmatter 包含未知字段：{normalized_field_name}")

        if normalized_field_name in metadata:
            raise ValueError(f"Memory frontmatter 包含重复字段：{normalized_field_name}")

        metadata[normalized_field_name] = parse_frontmatter_value(
            field_name=(normalized_field_name),
            encoded_value=(encoded_value.strip()),
        )

    missing_fields = MEMORY_FRONTMATTER_FIELDS - metadata.keys()

    if missing_fields:
        raise ValueError("Memory frontmatter 缺少字段：" + ", ".join(sorted(missing_fields)))

    body = "\n".join(lines[frontmatter_end + 1 :]).strip()

    name = require_metadata_string(
        metadata,
        "name",
    )
    description = require_metadata_string(
        metadata,
        "description",
    )
    memory_type_value = require_metadata_string(
        metadata,
        "type",
    )
    record_id = require_metadata_string(
        metadata,
        "record_id",
    )

    schema_version = require_metadata_int(
        metadata,
        "schema_version",
    )
    revision = require_metadata_int(
        metadata,
        "revision",
    )

    created_at = require_metadata_datetime(
        metadata,
        "created_at",
    )
    updated_at = require_metadata_datetime(
        metadata,
        "updated_at",
    )

    # MemoryRecord 负责最终的领域约束：
    # 1. UUID 合法性；
    # 2. schema_version 是否受支持；
    # 3. revision 是否大于等于 1；
    # 4. 时间是否带时区；
    # 5. updated_at 是否不早于 created_at；
    # 6. Memory 类型是否在白名单中。
    return MemoryRecord(
        name=name,
        description=description,
        memory_type=cast(
            MemoryType,
            memory_type_value,
        ),
        body=body,
        record_id=record_id,
        schema_version=schema_version,
        revision=revision,
        created_at=created_at,
        updated_at=updated_at,
    )
