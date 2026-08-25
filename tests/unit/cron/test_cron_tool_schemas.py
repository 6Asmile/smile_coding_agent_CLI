"""暴露给模型的 Cron 工具 JSON Schema 契约测试。"""

from __future__ import annotations

import re
from typing import Any

import pytest

from coding_agent.tool_schemas import TOOLS


def get_tool_schema(name: str) -> dict[str, Any]:
    """按名称取得唯一工具 Schema。"""

    matches = [
        tool
        for tool in TOOLS
        if tool["name"] == name
    ]
    assert len(matches) == 1
    return matches[0]


def test_cron_tool_names_are_registered_once() -> None:
    """三个 Cron 工具都必须以唯一名称暴露给模型。"""

    names = [tool["name"] for tool in TOOLS]

    for name in (
        "schedule_cron",
        "list_crons",
        "cancel_cron",
    ):
        assert names.count(name) == 1


def test_schedule_cron_schema_has_strict_public_contract() -> None:
    """创建工具只暴露用户意图，不暴露服务器时间等内部事实。"""

    schema = get_tool_schema("schedule_cron")["input_schema"]
    properties = schema["properties"]

    assert set(properties) == {
        "cron",
        "prompt",
        "timezone",
        "recurring",
        "durable",
    }
    assert set(schema["required"]) == {
        "cron",
        "prompt",
    }
    assert schema["additionalProperties"] is False
    assert "now" not in properties
    assert properties["timezone"]["default"] == "Asia/Shanghai"
    assert properties["recurring"]["default"] is True
    assert properties["durable"]["default"] is True


@pytest.mark.parametrize(
    ("expression", "matches"),
    [
        ("0 9 * * *", True),
        ("*/5 * * * *", True),
        ("0 9 * *", False),
        ("0 9 * * * *", False),
        ("", False),
    ],
)
def test_schedule_cron_schema_requires_five_fields(
    expression: str,
    matches: bool,
) -> None:
    """Schema 先拦截字段数错误，完整语义仍由 croniter 验证。"""

    schema = get_tool_schema("schedule_cron")["input_schema"]
    pattern = schema["properties"]["cron"]["pattern"]

    assert (re.fullmatch(pattern, expression) is not None) is matches


def test_list_crons_schema_accepts_only_empty_object() -> None:
    """列表工具没有模型可以自行扩展的参数。"""

    schema = get_tool_schema("list_crons")["input_schema"]

    assert schema == {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }


def test_cancel_cron_schema_only_requires_job_id() -> None:
    """取消工具不要求模型知道 durable 等存储实现。"""

    schema = get_tool_schema("cancel_cron")["input_schema"]

    assert set(schema["properties"]) == {"job_id"}
    assert schema["required"] == ["job_id"]
    assert schema["additionalProperties"] is False
    assert "durable" not in schema["properties"]
    assert re.fullmatch(
        schema["properties"]["job_id"]["pattern"],
        "cron_1234abcd",
    )
    assert not re.fullmatch(
        schema["properties"]["job_id"]["pattern"],
        "cron_not-valid",
    )
