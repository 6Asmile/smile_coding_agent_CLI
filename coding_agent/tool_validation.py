"""内建工具的 Host 侧输入校验。

模型提供的 Tool Use JSON 不能视为可信输入。虽然模型侧 Schema 能降低
畸形调用的概率，但模型、兼容 API 或网络转换层仍可能产生缺少参数的调用。
这里在 Permission Hook 内再次校验，保证无效写入绝不会消耗人工审批。
"""

from __future__ import annotations

import re
from typing import Any

from coding_agent.tool_schemas import TOOLS

BUILT_IN_INPUT_SCHEMAS: dict[str, dict[str, Any]] = {
    str(tool["name"]): dict(tool["input_schema"])
    for tool in TOOLS
}


def validate_builtin_tool_input(
    tool_name: str,
    tool_input: dict[str, Any],
) -> str | None:
    """验证内建工具输入；动态 MCP 工具由其 Runtime 单独校验。

    返回 ``None`` 表示输入通过；返回字符串表示可直接展示给模型的稳定错误。
    不抛出异常，避免畸形模型输出演变为 Agent 进程错误。
    """

    schema = BUILT_IN_INPUT_SCHEMAS.get(tool_name)
    if schema is None:
        return None

    error = _validate_value(
        value=tool_input,
        schema=schema,
        location=tool_name,
    )
    if error is None:
        return None

    return f"工具参数校验失败：{error}"


def _validate_value(
    *,
    value: Any,
    schema: dict[str, Any],
    location: str,
) -> str | None:
    """覆盖本项目 JSON Schema 所用约束的轻量递归校验器。"""

    expected_type = schema.get("type")
    if expected_type is not None and not _matches_type(value, expected_type):
        return f"{location} 必须是{_type_label(expected_type)}"

    enum_values = schema.get("enum")
    if enum_values is not None and value not in enum_values:
        return f"{location} 必须是允许值之一：{', '.join(map(str, enum_values))}"

    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            return f"{location} 不能为空"
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            return f"{location} 长度不能超过 {schema['maxLength']}"
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            return f"{location} 格式不符合要求"

    if isinstance(value, bool):
        # bool 是 int 的子类，必须在整数范围判断前单独处理。
        return None

    if isinstance(value, int):
        if "minimum" in schema and value < schema["minimum"]:
            return f"{location} 不能小于 {schema['minimum']}"
        if "maximum" in schema and value > schema["maximum"]:
            return f"{location} 不能大于 {schema['maximum']}"

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            return f"{location} 至少需要 {schema['minItems']} 项"
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            return f"{location} 最多允许 {schema['maxItems']} 项"
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                if error := _validate_value(
                    value=item,
                    schema=item_schema,
                    location=f"{location}[{index}]",
                ):
                    return error

    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            return f"{location} 的 Schema 非法"

        required = schema.get("required", [])
        missing = [field for field in required if field not in value]
        if missing:
            return f"{location} 缺少必填参数：{'、'.join(missing)}"

        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                return f"{location} 包含不允许的参数：{'、'.join(unknown)}"

        for field_name, field_value in value.items():
            property_schema = properties.get(field_name)
            if not isinstance(property_schema, dict):
                continue
            if error := _validate_value(
                value=field_value,
                schema=property_schema,
                location=f"{location}.{field_name}",
            ):
                return error

    return None


def _matches_type(value: Any, expected_type: str) -> bool:
    """实现当前工具 Schema 需要的 JSON 基础类型判断。"""

    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
    }.get(expected_type, True)


def _type_label(expected_type: str) -> str:
    """把 Schema 类型渲染为便于模型修正的中文说明。"""

    return {
        "object": "对象",
        "array": "数组",
        "string": "字符串",
        "integer": "整数",
        "boolean": "布尔值",
    }.get(expected_type, expected_type)
