"""S16 可信 Workflow 注册和工具协议测试。"""

from __future__ import annotations

from typing import Any

import pytest

from coding_agent.tool_schemas import WORKFLOW_TOOL
from coding_agent.workflows import (
    WorkflowDefinition,
    WorkflowInputError,
    WorkflowMetadata,
    WorkflowRegistry,
)


async def empty_script(_context: Any, args: dict[str, Any]) -> dict[str, Any]:
    return args


def test_workflow_tool_exposes_only_host_selected_fields() -> None:
    """模型只能选择名称、参数和恢复 ID，不能上传代码或元数据。"""

    schema = WORKFLOW_TOOL["input_schema"]

    assert set(schema["properties"]) == {
        "name",
        "args",
        "resume_from_run_id",
    }
    assert schema["required"] == ["name"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["args"]["type"] == "object"
    assert "script" not in schema["properties"]
    assert "version" not in schema["properties"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"name": "../escape"}, "名称"),
        ({"name": ""}, "名称"),
        ({"version": "bad version"}, "version"),
        ({"description": "   "}, "description"),
        ({"phases": ("valid", "")}, "phases"),
        ({"input_schema": {"type": "array"}}, "input_schema"),
    ],
)
def test_workflow_metadata_rejects_untrusted_shape(
    kwargs: dict[str, Any],
    message: str,
) -> None:
    values: dict[str, Any] = {
        "name": "safe-name",
        "version": "1",
        "description": "可信工作流",
    }
    values.update(kwargs)

    with pytest.raises(WorkflowInputError, match=message):
        WorkflowMetadata(**values)


def test_registry_rejects_duplicate_and_lists_only_registered_definitions() -> None:
    registry = WorkflowRegistry()
    definition = WorkflowDefinition(
        metadata=WorkflowMetadata(
            name="trusted-review",
            description="可信代码审查工作流",
        ),
        script=empty_script,
    )

    registry.register(definition)

    assert registry.names == ("trusted-review",)
    assert "trusted-review" in registry.catalog_text()
    assert registry.get("trusted-review") is definition
    with pytest.raises(WorkflowInputError, match="已注册"):
        registry.register(definition)
    with pytest.raises(WorkflowInputError, match="未知 Workflow"):
        registry.get("model-uploaded-code")
