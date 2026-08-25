"""Workflow 子 Agent 结构化输出的最小 JSON Schema 校验器。"""

from __future__ import annotations

from typing import Any


def validate_json_value(value: Any, schema: dict[str, Any]) -> str | None:
    """校验项目需要的 JSON Schema 子集，成功返回 None。"""

    expected_type = schema.get("type")
    type_error = _validate_type(value, expected_type)
    if type_error:
        return type_error

    if expected_type == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            return "object schema 的 properties/required 无效"
        for key in required:
            if key not in value:
                return f"缺少必填字段：{key}"
        if schema.get("additionalProperties") is False:
            extras = set(value) - set(properties)
            if extras:
                return f"存在额外字段：{sorted(extras)}"
        for key, child_schema in properties.items():
            if key in value:
                if not isinstance(child_schema, dict):
                    return f"字段 {key} 的 schema 不是对象"
                child_error = validate_json_value(value[key], child_schema)
                if child_error:
                    return f"字段 {key}：{child_error}"

        min_properties = schema.get("minProperties")
        if isinstance(min_properties, int) and len(value) < min_properties:
            return f"对象字段数小于 minProperties={min_properties}"

    if expected_type == "array":
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                child_error = validate_json_value(item, item_schema)
                if child_error:
                    return f"数组第 {index} 项：{child_error}"

        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if isinstance(min_items, int) and len(value) < min_items:
            return f"数组长度小于 minItems={min_items}"
        if isinstance(max_items, int) and len(value) > max_items:
            return f"数组长度大于 maxItems={max_items}"

    if expected_type == "string":
        min_length = schema.get("minLength")
        max_length = schema.get("maxLength")
        if isinstance(min_length, int) and len(value) < min_length:
            return f"字符串长度小于 minLength={min_length}"
        if isinstance(max_length, int) and len(value) > max_length:
            return f"字符串长度大于 maxLength={max_length}"

    enum_values = schema.get("enum")
    if enum_values is not None and value not in enum_values:
        return f"值不在 enum 中：{value!r}"

    return None


def _validate_type(value: Any, expected_type: Any) -> str | None:
    if expected_type is None:
        return None
    type_map = {
        "object": dict,
        "array": list,
        "string": str,
        "boolean": bool,
        "number": (int, float),
        "integer": int,
        "null": type(None),
    }
    python_type = type_map.get(expected_type)
    if python_type is None:
        return f"不支持的 schema type：{expected_type}"
    if expected_type in {"number", "integer"} and isinstance(value, bool):
        return f"期望 {expected_type}，实际为 boolean"
    if not isinstance(value, python_type):
        return f"期望 {expected_type}，实际为 {type(value).__name__}"
    return None
