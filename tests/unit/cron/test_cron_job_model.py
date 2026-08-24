"""CronJob 领域模型的时间与状态契约测试。"""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest

from coding_agent.cron import (
    MAX_CRON_PROMPT_CHARS,
    CronExpression,
    CronJob,
    CronValidationError,
)


def valid_job_payload(**changes: Any) -> dict[str, Any]:
    """返回一组可被直接构造的合法 CronJob 参数。"""

    payload: dict[str, Any] = {
        "job_id": "cron_1234abcd",
        "expression": CronExpression.parse("0 9 * * *"),
        "prompt": "运行项目测试",
        "timezone": "Asia/Shanghai",
        "recurring": True,
        "durable": True,
        "pending_delivery": False,
        "next_run_at": "2026-08-25T01:00:00+00:00",
        "last_fired_at": None,
        "revision": 1,
        "created_at": "2026-08-24T00:00:00+00:00",
        "updated_at": "2026-08-24T00:00:00+00:00",
    }
    payload.update(changes)
    return payload


def test_create_calculates_next_run_in_business_timezone() -> None:
    """Cron 先按业务时区计算，再以 UTC 保存下一触发点。"""

    job = CronJob.create(
        job_id="cron_1234abcd",
        expression="0 9 * * *",
        prompt="  运行项目测试  ",
        timezone="Asia/Shanghai",
        now=datetime(2026, 8, 24, 0, 0, tzinfo=UTC),
    )

    assert str(job.expression) == "0 9 * * *"
    assert job.prompt == "运行项目测试"
    assert job.timezone == "Asia/Shanghai"
    assert job.next_run_at == "2026-08-24T01:00:00+00:00"
    assert job.created_at == "2026-08-24T00:00:00+00:00"
    assert job.updated_at == job.created_at
    assert job.pending_delivery is False
    assert job.last_fired_at is None
    assert job.revision == 1


def test_create_accepts_preparsed_expression_and_non_utc_now() -> None:
    """调用方可复用表达式对象，输入时区最终统一转换为 UTC。"""

    shanghai_offset = timezone(timedelta(hours=8))
    expression = CronExpression.parse("0 9 * * *")

    job = CronJob.create(
        job_id="cron_abcdef12",
        expression=expression,
        prompt="检查测试状态",
        timezone="Asia/Shanghai",
        now=datetime(2026, 8, 24, 8, 30, tzinfo=shanghai_offset),
        recurring=False,
        durable=False,
    )

    assert job.expression is expression
    assert job.created_at == "2026-08-24T00:30:00+00:00"
    assert job.next_run_at == "2026-08-24T01:00:00+00:00"
    assert job.recurring is False
    assert job.durable is False


@pytest.mark.parametrize(
    "job_id",
    [
        "task_1234abcd",
        "cron_123",
        "cron_1234ABCD",
        "cron_1234abcg",
        "",
    ],
)
def test_create_rejects_invalid_job_id(job_id: str) -> None:
    """Cron Job 必须使用独立且稳定的 ID 空间。"""

    with pytest.raises(CronValidationError, match="ID 非法"):
        CronJob.create(
            job_id=job_id,
            expression="0 9 * * *",
            prompt="运行测试",
            timezone="Asia/Shanghai",
            now=datetime(2026, 8, 24, tzinfo=UTC),
        )


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "   ",
        "x" * (MAX_CRON_PROMPT_CHARS + 1),
    ],
)
def test_create_rejects_invalid_prompt(prompt: str) -> None:
    """空提示词和超长提示词不能进入持久化计划。"""

    with pytest.raises(CronValidationError, match="prompt"):
        CronJob.create(
            job_id="cron_1234abcd",
            expression="0 9 * * *",
            prompt=prompt,
            timezone="Asia/Shanghai",
            now=datetime(2026, 8, 24, tzinfo=UTC),
        )


def test_create_rejects_unknown_timezone() -> None:
    """调度时区必须是 tzdata 中存在的 IANA 名称。"""

    with pytest.raises(CronValidationError, match="未知 IANA 时区"):
        CronJob.create(
            job_id="cron_1234abcd",
            expression="0 9 * * *",
            prompt="运行测试",
            timezone="Mars/Olympus_Mons",
            now=datetime(2026, 8, 24, tzinfo=UTC),
        )


def test_create_rejects_naive_now() -> None:
    """缺少时区的系统时间不能参与生产调度。"""

    naive_now = datetime(2026, 8, 24, tzinfo=UTC).replace(tzinfo=None)

    with pytest.raises(CronValidationError, match="明确时区"):
        CronJob.create(
            job_id="cron_1234abcd",
            expression="0 9 * * *",
            prompt="运行测试",
            timezone="Asia/Shanghai",
            now=naive_now,
        )


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("recurring", 1),
        ("durable", "true"),
        ("pending_delivery", 0),
    ],
)
def test_direct_constructor_rejects_non_boolean_flags(
    field_name: str,
    field_value: object,
) -> None:
    """布尔状态不能接受 Python 的隐式真值转换。"""

    with pytest.raises(TypeError, match="必须是 bool"):
        CronJob(**valid_job_payload(**{field_name: field_value}))


@pytest.mark.parametrize("revision", [0, -1, True, "1"])
def test_direct_constructor_rejects_invalid_revision(
    revision: object,
) -> None:
    """revision 必须是正整数且不能把 bool 当作 int。"""

    with pytest.raises(CronValidationError, match="revision"):
        CronJob(**valid_job_payload(revision=revision))


def test_pending_delivery_requires_last_fired_at() -> None:
    """待投递状态必须能够说明是哪一次触发。"""

    with pytest.raises(CronValidationError, match="last_fired_at"):
        CronJob(**valid_job_payload(pending_delivery=True))


def test_pending_delivery_accepts_timestamped_trigger() -> None:
    """带触发时间的 pending 状态是一条合法恢复快照。"""

    job = CronJob(
        **valid_job_payload(
            pending_delivery=True,
            last_fired_at="2026-08-25T01:00:00+00:00",
            updated_at="2026-08-25T01:00:00+00:00",
        )
    )

    assert job.pending_delivery is True
    assert job.last_fired_at == "2026-08-25T01:00:00+00:00"


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("created_at", "not-a-time"),
        ("updated_at", "2026-08-24T00:00:00"),
        ("next_run_at", 123),
        ("last_fired_at", "2026-08-25T01:00:00"),
    ],
)
def test_direct_constructor_rejects_invalid_timestamps(
    field_name: str,
    field_value: object,
) -> None:
    """全部持久化时间都必须是带时区 ISO 时间。"""

    with pytest.raises(CronValidationError):
        CronJob(**valid_job_payload(**{field_name: field_value}))


def test_updated_at_cannot_precede_created_at() -> None:
    """状态更新时间不允许早于记录创建时间。"""

    with pytest.raises(CronValidationError, match="updated_at"):
        CronJob(
            **valid_job_payload(
                updated_at="2026-08-23T23:59:59+00:00"
            )
        )


def test_next_run_at_must_be_later_than_created_at() -> None:
    """新建计划的下一触发点必须位于未来。"""

    with pytest.raises(CronValidationError, match="next_run_at"):
        CronJob(
            **valid_job_payload(
                next_run_at="2026-08-24T00:00:00+00:00"
            )
        )


def test_direct_constructor_normalizes_timestamps_to_utc() -> None:
    """恢复数据后，领域对象内部仍应统一保存 UTC 文本。"""

    job = CronJob(
        **valid_job_payload(
            created_at="2026-08-24T08:00:00+08:00",
            updated_at="2026-08-24T08:00:00+08:00",
            next_run_at="2026-08-25T09:00:00+08:00",
            last_fired_at="2026-08-24T09:00:00+08:00",
        )
    )

    assert job.created_at == "2026-08-24T00:00:00+00:00"
    assert job.updated_at == "2026-08-24T00:00:00+00:00"
    assert job.next_run_at == "2026-08-25T01:00:00+00:00"
    assert job.last_fired_at == "2026-08-24T01:00:00+00:00"


def test_direct_constructor_rejects_unknown_schema_version() -> None:
    """未知结构版本不能被当前代码静默解释。"""

    with pytest.raises(CronValidationError, match="schema_version"):
        CronJob(**valid_job_payload(schema_version=999))


def test_cron_job_is_immutable() -> None:
    """领域对象是快照，状态变化必须产生新对象。"""

    job = CronJob(**valid_job_payload())

    with pytest.raises(FrozenInstanceError):
        job.prompt = "偷偷修改"  # type: ignore[misc]


def test_to_dict_uses_stable_json_field_names() -> None:
    """持久化协议应显式映射领域字段，而不是暴露内部对象。"""

    job = CronJob(**valid_job_payload())

    payload = job.to_dict()

    assert payload == {
        "schema_version": 1,
        "id": "cron_1234abcd",
        "cron": "0 9 * * *",
        "prompt": "运行项目测试",
        "timezone": "Asia/Shanghai",
        "recurring": True,
        "durable": True,
        "pending_delivery": False,
        "next_run_at": "2026-08-25T01:00:00+00:00",
        "last_fired_at": None,
        "revision": 1,
        "created_at": "2026-08-24T00:00:00+00:00",
        "updated_at": "2026-08-24T00:00:00+00:00",
    }
    assert isinstance(payload["cron"], str)


def test_to_dict_result_can_be_serialized_by_standard_json() -> None:
    """持久化字典只能包含 JSON 原生数据类型。"""

    job = CronJob(**valid_job_payload())

    encoded = json.dumps(
        job.to_dict(),
        ensure_ascii=False,
        sort_keys=True,
    )
    decoded = json.loads(encoded)

    assert decoded["prompt"] == "运行项目测试"
    assert decoded["cron"] == "0 9 * * *"


def test_json_round_trip_preserves_cron_job() -> None:
    """CronJob 应能经过真实 JSON 编解码后完整恢复。"""

    original = CronJob(
        **valid_job_payload(
            pending_delivery=True,
            last_fired_at="2026-08-25T01:00:00+00:00",
            revision=7,
            updated_at="2026-08-25T01:00:00+00:00",
        )
    )

    json_text = json.dumps(
        original.to_dict(),
        ensure_ascii=False,
    )
    restored = CronJob.from_dict(
        json.loads(json_text)
    )

    assert restored == original
    assert restored.revision == 7
    assert restored.pending_delivery is True
    assert restored.last_fired_at == (
        "2026-08-25T01:00:00+00:00"
    )


@pytest.mark.parametrize(
    "payload",
    [None, [], "not-an-object", 123],
)
def test_from_dict_rejects_non_object_payload(
    payload: object,
) -> None:
    """JSON 顶层必须是一条对象记录。"""

    with pytest.raises(
        CronValidationError,
        match="必须是 JSON 对象",
    ):
        CronJob.from_dict(payload)


@pytest.mark.parametrize(
    "missing_field",
    [
        "schema_version",
        "id",
        "cron",
        "prompt",
        "timezone",
        "recurring",
        "durable",
        "pending_delivery",
        "next_run_at",
        "last_fired_at",
        "revision",
        "created_at",
        "updated_at",
    ],
)
def test_from_dict_rejects_every_missing_field(
    missing_field: str,
) -> None:
    """任何持久化字段缺失都不能被默认值静默掩盖。"""

    payload = CronJob(
        **valid_job_payload()
    ).to_dict()
    del payload[missing_field]

    with pytest.raises(
        CronValidationError,
        match="缺少字段",
    ):
        CronJob.from_dict(payload)


def test_from_dict_rejects_unknown_field() -> None:
    """未知字段应由显式版本迁移处理，而不是直接忽略。"""

    payload = CronJob(
        **valid_job_payload()
    ).to_dict()
    payload["future_field"] = "unexpected"

    with pytest.raises(
        CronValidationError,
        match="未知字段",
    ):
        CronJob.from_dict(payload)


@pytest.mark.parametrize(
    ("field_name", "field_value", "error_text"),
    [
        ("schema_version", 999, "schema_version"),
        ("id", "task_1234abcd", "ID 非法"),
        ("cron", "not a cron", "表达式"),
        ("timezone", "Mars/Olympus_Mons", "时区"),
        ("recurring", 1, "必须是 bool"),
        ("durable", "true", "必须是 bool"),
        ("pending_delivery", 0, "必须是 bool"),
        ("revision", 0, "revision"),
        ("next_run_at", "not-a-time", "next_run_at"),
    ],
)
def test_from_dict_delegates_field_validation_to_domain_model(
    field_name: str,
    field_value: object,
    error_text: str,
) -> None:
    """恢复入口不能绕过 CronExpression 和 CronJob 的统一校验。"""

    payload = CronJob(
        **valid_job_payload()
    ).to_dict()
    payload[field_name] = field_value

    with pytest.raises(
        (CronValidationError, TypeError),
        match=error_text,
    ):
        CronJob.from_dict(payload)


def test_from_dict_normalizes_offset_timestamps_to_utc() -> None:
    """来自 JSON 的非 UTC 时间在领域对象中应统一规范化。"""

    payload = CronJob(
        **valid_job_payload()
    ).to_dict()
    payload.update(
        {
            "created_at": "2026-08-24T08:00:00+08:00",
            "updated_at": "2026-08-24T08:00:00+08:00",
            "next_run_at": "2026-08-25T09:00:00+08:00",
        }
    )

    restored = CronJob.from_dict(payload)

    assert restored.created_at == "2026-08-24T00:00:00+00:00"
    assert restored.updated_at == "2026-08-24T00:00:00+00:00"
    assert restored.next_run_at == "2026-08-25T01:00:00+00:00"
