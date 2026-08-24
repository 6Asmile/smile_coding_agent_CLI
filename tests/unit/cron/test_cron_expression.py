"""基于 croniter 的 CronExpression 领域契约测试。"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from coding_agent.cron import (
    MAX_CRON_EXPRESSION_CHARS,
    CronExpression,
    CronValidationError,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")


def test_parse_normalizes_whitespace_and_exposes_fields() -> None:
    """表达式应被规范化，并稳定拆成五个字段。"""

    expression = CronExpression.parse(
        "  */5   9-18  *  *  MON-FRI  "
    )

    assert str(expression) == "*/5 9-18 * * MON-FRI"
    assert expression.fields == (
        "*/5",
        "9-18",
        "*",
        "*",
        "MON-FRI",
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        123,
        True,
        [],
    ],
)
def test_parse_rejects_non_string_values(value: object) -> None:
    """Cron 工具边界不能接受隐式字符串转换。"""

    with pytest.raises(
        CronValidationError,
        match="必须是字符串",
    ):
        CronExpression.parse(value)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "* * * *",
        "* * * * * *",
        "@daily",
    ],
)
def test_parse_rejects_empty_or_non_five_field_expression(
    value: str,
) -> None:
    """项目协议只开放经典五段式 Cron。"""

    with pytest.raises(CronValidationError):
        CronExpression.parse(value)


def test_parse_rejects_expression_over_length_limit() -> None:
    """超长模型参数应在进入 croniter 前被拒绝。"""

    value = "1" * (
        MAX_CRON_EXPRESSION_CHARS + 1
    )

    with pytest.raises(
        CronValidationError,
        match="不能超过",
    ):
        CronExpression.parse(value)


@pytest.mark.parametrize(
    "value",
    [
        "60 * * * *",
        "0 24 * * *",
        "0 0 0 * *",
        "0 0 * 13 *",
        "0 0 * * 8",
        "0 0 31 2 *",
    ],
)
def test_parse_rejects_invalid_or_impossible_expression(
    value: str,
) -> None:
    """strict 模式应拒绝越界值和不存在的日历组合。"""

    with pytest.raises(
        CronValidationError,
        match="表达式非法",
    ):
        CronExpression.parse(value)


@pytest.mark.parametrize(
    "value",
    [
        "*/5 * * * *",
        "0 9 * * 1-5",
        "0 0 L * *",
        "0 0 * JAN MON",
        "0 0 1,15 * *",
    ],
)
def test_parse_accepts_supported_croniter_syntax(
    value: str,
) -> None:
    """五段范围内可复用 croniter 的成熟语法。"""

    expression = CronExpression.parse(value)

    assert str(expression) == value


def test_direct_constructor_cannot_bypass_validation() -> None:
    """即使调用者不走 parse，也不能创建非法值对象。"""

    with pytest.raises(CronValidationError):
        CronExpression(text="not a cron")


def test_match_uses_minute_precision() -> None:
    """五段 Cron 在同一分钟的任意秒数都应视为匹配。"""

    expression = CronExpression.parse(
        "*/5 * * * *"
    )

    assert expression.matches(
        datetime(
            2026,
            8,
            24,
            10,
            15,
            59,
            tzinfo=SHANGHAI,
        )
    )
    assert not expression.matches(
        datetime(
            2026,
            8,
            24,
            10,
            16,
            tzinfo=SHANGHAI,
        )
    )


def test_day_of_month_and_weekday_use_or_semantics() -> None:
    """月内日期和星期都受限时，遵循经典 Cron OR 语义。"""

    expression = CronExpression.parse(
        "0 9 1 * MON"
    )

    # 2026-08-01 是星期六，但满足每月 1 日。
    assert expression.matches(
        datetime(
            2026,
            8,
            1,
            9,
            0,
            tzinfo=SHANGHAI,
        )
    )

    # 2026-08-03 是星期一，但不是每月 1 日。
    assert expression.matches(
        datetime(
            2026,
            8,
            3,
            9,
            0,
            tzinfo=SHANGHAI,
        )
    )

    # 2026-08-02 既不是 1 日，也不是星期一。
    assert not expression.matches(
        datetime(
            2026,
            8,
            2,
            9,
            0,
            tzinfo=SHANGHAI,
        )
    )


@pytest.mark.parametrize(
    "method_name",
    ["matches", "next_after"],
)
def test_time_operations_reject_naive_datetime(
    method_name: str,
) -> None:
    """生产调度不能使用缺少时区的 datetime。"""

    expression = CronExpression.parse(
        "0 9 * * *"
    )
    method = getattr(expression, method_name)

    with pytest.raises(
        CronValidationError,
        match="明确时区",
    ):
        naive_moment = datetime(
            2026,
            8,
            24,
            8,
            30,
            tzinfo=SHANGHAI,
        ).replace(tzinfo=None)
        method(naive_moment)


def test_next_after_returns_same_day_future_time() -> None:
    """当天尚未到触发点时，应返回当天时间。"""

    expression = CronExpression.parse(
        "0 9 * * *"
    )
    base = datetime(
        2026,
        8,
        24,
        8,
        30,
        tzinfo=SHANGHAI,
    )

    next_moment = expression.next_after(base)

    assert next_moment == datetime(
        2026,
        8,
        24,
        9,
        0,
        tzinfo=SHANGHAI,
    )
    assert next_moment.tzinfo == SHANGHAI


def test_next_after_is_strictly_later_than_base() -> None:
    """base 已在触发点时，next_after 应返回下一次而非当前次。"""

    expression = CronExpression.parse(
        "0 9 * * *"
    )
    base = datetime(
        2026,
        8,
        24,
        9,
        0,
        tzinfo=SHANGHAI,
    )

    assert expression.next_after(base) == datetime(
        2026,
        8,
        25,
        9,
        0,
        tzinfo=SHANGHAI,
    )


def test_next_after_handles_leap_day() -> None:
    """日历边界交给 croniter 处理，不在本项目重复造轮子。"""

    expression = CronExpression.parse(
        "0 0 29 2 *"
    )
    base = datetime(
        2026,
        3,
        1,
        0,
        0,
        tzinfo=SHANGHAI,
    )

    assert expression.next_after(base) == datetime(
        2028,
        2,
        29,
        0,
        0,
        tzinfo=SHANGHAI,
    )
