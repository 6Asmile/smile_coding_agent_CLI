"""基于 croniter 的五段式 Cron 表达式领域封装。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from croniter import CroniterError, croniter

from coding_agent.cron.errors import CronValidationError

# 防止模型传入异常巨大的表达式，
# 撑大日志、工具参数和持久化文件。
MAX_CRON_EXPRESSION_CHARS = 100

# 稀疏表达式向未来寻找下一次触发时间时，
# 最多搜索十年。
#
# 这既覆盖闰日等正常低频计划，
# 又避免异常表达式长时间消耗 CPU。
MAX_CRON_SEARCH_YEARS = 10

# 当前 S12 的工具协议只开放经典五段式 Cron。
# croniter 本身还支持秒和年份字段，
# 但不能把第三方库的全部能力无条件暴露给模型。
CRON_FIELD_COUNT = 5


def _normalize_expression(value: object) -> str:
    """规范化并校验一条五段式 Cron 表达式。"""

    if not isinstance(value, str):
        raise CronValidationError("Cron 表达式必须是字符串")

    normalized = " ".join(value.strip().split())

    if not normalized:
        raise CronValidationError("Cron 表达式不能为空")

    if len(normalized) > MAX_CRON_EXPRESSION_CHARS:
        raise CronValidationError(
            "Cron 表达式不能超过 "
            f"{MAX_CRON_EXPRESSION_CHARS} 个字符"
        )

    fields = normalized.split(" ")

    if len(fields) != CRON_FIELD_COUNT:
        raise CronValidationError(
            "Cron 表达式必须包含五个字段："
            "分钟、小时、月内日期、月份、星期；"
            f"当前为 {len(fields)} 个"
        )

    try:
        is_valid = croniter.is_valid(
            normalized,
            strict=True,
        )
    except CroniterError as error:
        raise CronValidationError(
            f"Cron 表达式非法：{normalized!r}"
        ) from error

    if not is_valid:
        raise CronValidationError(
            f"Cron 表达式非法：{normalized!r}"
        )

    return normalized


def _require_aware_datetime(
    moment: object,
    *,
    field_name: str,
) -> datetime:
    """
    校验时间包含明确时区。

    生产调度不能依赖含义不明确的 naive datetime，
    否则服务器时区调整或夏令时切换后，
    同一条计划可能在不同环境产生不同触发结果。
    """

    if not isinstance(moment, datetime):
        raise TypeError(f"{field_name} 必须是 datetime")

    if moment.tzinfo is None or moment.utcoffset() is None:
        raise CronValidationError(
            f"{field_name} 必须包含明确时区"
        )

    return moment


@dataclass(frozen=True, slots=True)
class CronExpression:
    """
    一条已经通过校验的五段式 Cron 表达式。

    croniter 负责成熟的语法解析、日历计算、
    星期/月内日期语义以及 DST 相关迭代。

    本值对象负责项目自身的边界：

    - 只允许五段式表达式；
    - 统一长度限制和领域异常；
    - 统一采用 day_or=True；
    - 时间计算必须使用带时区 datetime；
    - 限制寻找下一次触发时间的最大年份窗口。
    """

    text: str

    def __post_init__(self) -> None:
        """防止调用者绕过 parse() 创建非法值对象。"""

        normalized = _normalize_expression(self.text)
        object.__setattr__(self, "text", normalized)

    @classmethod
    def parse(cls, value: object) -> CronExpression:
        """解析并返回规范化 Cron 表达式。"""

        if not isinstance(value, str):
            raise CronValidationError("Cron 表达式必须是字符串")

        # 其余校验由 __post_init__ 统一执行，
        # 避免 parse() 对同一表达式重复调用 croniter。
        return cls(text=value)

    @property
    def fields(self) -> tuple[str, str, str, str, str]:
        """返回五个已经规范化的 Cron 字段。"""

        fields = self.text.split(" ")

        # __post_init__ 已经验证恰好五个字段。
        return (
            fields[0],
            fields[1],
            fields[2],
            fields[3],
            fields[4],
        )

    def matches(self, moment: datetime) -> bool:
        """判断带时区时间是否落在当前 Cron 分钟内。"""

        aware_moment = _require_aware_datetime(
            moment,
            field_name="moment",
        )

        try:
            return bool(
                croniter.match(
                    self.text,
                    aware_moment,
                    # 月内日期和星期都受限时，
                    # 遵循经典 Cron 的 OR 语义。
                    day_or=True,
                )
            )
        except CroniterError as error:
            raise CronValidationError(
                "Cron 时间匹配失败："
                f"{self.text!r}"
            ) from error

    def next_after(self, moment: datetime) -> datetime:
        """
        计算严格晚于 moment 的下一次触发时间。

        返回值保留 moment 的时区。
        后续 Scheduler 会持久化这个绝对时间，
        而不是每秒遍历全部表达式进行匹配。
        """

        aware_moment = _require_aware_datetime(
            moment,
            field_name="moment",
        )

        try:
            iterator = croniter(
                self.text,
                start_time=aware_moment,
                ret_type=datetime,
                day_or=True,
                max_years_between_matches=(
                    MAX_CRON_SEARCH_YEARS
                ),
            )
            next_moment = iterator.get_next(datetime)
        except CroniterError as error:
            raise CronValidationError(
                "无法在未来 "
                f"{MAX_CRON_SEARCH_YEARS} 年内"
                "计算下一次触发时间："
                f"{self.text!r}"
            ) from error

        if not isinstance(next_moment, datetime):
            raise TypeError("croniter 未返回 datetime")

        if (
            next_moment.tzinfo is None
            or next_moment.utcoffset() is None
        ):
            raise RuntimeError("croniter 丢失了调度时区")

        return next_moment

    def __str__(self) -> str:
        """返回规范化表达式文本。"""

        return self.text
