"""定义跨会话 Memory 的领域数据结构。"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, cast
from uuid import UUID, uuid4

# 当前 Memory 文档结构版本。
#
# 它描述的是“文件格式”，不是某条记忆被修改了多少次。
# 将来 frontmatter 字段发生不兼容变化时，才升级这个版本。
CURRENT_MEMORY_SCHEMA_VERSION = 1


# 当前支持的长期记忆类型。
MemoryType = Literal[
    "user",
    "feedback",
    "project",
    "reference",
]


# Literal 只服务于静态类型检查。
# 外部输入、JSON 和模型输出仍然需要运行时白名单校验。
MEMORY_TYPES: frozenset[str] = frozenset(
    {
        "user",
        "feedback",
        "project",
        "reference",
    }
)


def utc_now() -> datetime:
    """返回带时区的 UTC 当前时间。"""

    return datetime.now(UTC)


def normalize_utc_datetime(
    value: datetime,
    *,
    field_name: str,
) -> datetime:
    """
    校验时间字段，并统一转换为 UTC。

    拒绝无时区时间，避免不同机器、时区和夏令时造成歧义。
    """

    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} 必须是 datetime")

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} 必须包含时区信息")

    return value.astimezone(UTC)


@dataclass(
    frozen=True,
    slots=True,
)
class MemoryRecord:
    """一条已经通过校验、可以长期保存的记忆。"""

    # 稳定、简短、可以用于展示和生成文件名的名称。
    name: str

    # 用于 Memory 索引和选择阶段的简短描述。
    description: str

    # 记忆所属类别。
    memory_type: MemoryType

    # 记忆的完整正文。
    body: str

    # 记忆的永久身份。
    #
    # name 和文件路径以后都可能变化，
    # 因此不能用它们充当永久标识。
    record_id: str = field(default_factory=lambda: str(uuid4()))

    # Memory 文档格式版本。
    schema_version: int = CURRENT_MEMORY_SCHEMA_VERSION

    # 当前这条记忆的内容修订号。
    #
    # 新记录从 1 开始；
    # 每次真正更新内容时增加 1。
    revision: int = 1

    # 首次创建时间，后续更新时保持不变。
    created_at: datetime = field(default_factory=utc_now)

    # 最近一次实际修改时间。
    updated_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        """
        在对象创建阶段完成运行时校验和规范化。

        frozen=True 会禁止对象创建后的普通赋值，
        因此初始化规范化需要使用 object.__setattr__。
        """

        # 先保证所有文本字段确实都是字符串。
        string_fields = {
            "name": self.name,
            "description": self.description,
            "memory_type": self.memory_type,
            "body": self.body,
        }

        for field_name, value in string_fields.items():
            if not isinstance(value, str):
                raise TypeError(f"{field_name} 必须是字符串")

        # name 和 description 会进入索引，
        # 因此把连续空白和换行压缩成单个空格。
        normalized_name = " ".join(self.name.split())
        normalized_description = " ".join(self.description.split())

        # 类型只去除首尾空白，不进行模糊纠正。
        normalized_type = self.memory_type.strip()

        # 正文保留内部换行，只去除首尾空白。
        normalized_body = self.body.strip()

        if not normalized_name:
            raise ValueError("name 不能为空")

        if not normalized_description:
            raise ValueError("description 不能为空")

        if not normalized_type:
            raise ValueError("memory_type 不能为空")

        if normalized_type not in MEMORY_TYPES:
            raise ValueError(f"不支持的 Memory 类型：{normalized_type}")

        if not normalized_body:
            raise ValueError("body 不能为空")

        # UUID 先做运行时类型检查，再进行规范化。
        if not isinstance(self.record_id, str):
            raise TypeError("record_id 必须是字符串")

        raw_record_id = self.record_id.strip()

        if not raw_record_id:
            raise ValueError("record_id 不能为空")

        try:
            normalized_record_id = str(UUID(raw_record_id))
        except ValueError as error:
            raise ValueError("record_id 必须是合法 UUID") from error

        # 注意：bool 是 int 的子类。
        #
        # 因此这里使用 type(...) is int，
        # 防止 True 被错误当作版本号 1。
        if type(self.schema_version) is not int:
            raise TypeError("schema_version 必须是整数")

        if self.schema_version != CURRENT_MEMORY_SCHEMA_VERSION:
            raise ValueError(f"不支持的 Memory schema_version：{self.schema_version}")

        if type(self.revision) is not int:
            raise TypeError("revision 必须是整数")

        if self.revision < 1:
            raise ValueError("revision 必须大于或等于 1")

        normalized_created_at = normalize_utc_datetime(
            self.created_at,
            field_name="created_at",
        )

        normalized_updated_at = normalize_utc_datetime(
            self.updated_at,
            field_name="updated_at",
        )

        if normalized_updated_at < normalized_created_at:
            raise ValueError("updated_at 不能早于 created_at")

        # frozen dataclass 的初始化后规范化方式。
        object.__setattr__(
            self,
            "name",
            normalized_name,
        )
        object.__setattr__(
            self,
            "description",
            normalized_description,
        )
        object.__setattr__(
            self,
            "memory_type",
            cast(
                MemoryType,
                normalized_type,
            ),
        )
        object.__setattr__(
            self,
            "body",
            normalized_body,
        )
        object.__setattr__(
            self,
            "record_id",
            normalized_record_id,
        )
        object.__setattr__(
            self,
            "created_at",
            normalized_created_at,
        )
        object.__setattr__(
            self,
            "updated_at",
            normalized_updated_at,
        )
