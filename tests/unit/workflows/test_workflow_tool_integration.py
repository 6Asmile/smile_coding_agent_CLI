"""S16 WorkflowService、Tool Executor 与 Hook 链集成测试。"""

from __future__ import annotations

import json

import pytest

from coding_agent.hooks import HookEvent, HookRegistry
from coding_agent.permissions import PermissionDecision, evaluate_tool_call
from coding_agent.tool_executor import execute_tool_with_hooks
from coding_agent.workflows import (
    WorkflowDefinition,
    WorkflowService,
    WorkflowStatus,
)

from .conftest import SequenceRunner, create_metadata, create_runtime


def test_workflow_tool_uses_safe_internal_permission_policy() -> None:
    permission = evaluate_tool_call("Workflow", {"name": "test-workflow"})

    assert permission.decision is PermissionDecision.ALLOW


def test_workflow_service_and_tool_executor_preserve_hook_chain(workflow_store) -> None:
    async def script(_context, args):
        return {"echo": args["value"]}

    definition = WorkflowDefinition(
        metadata=create_metadata(
            input_schema={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {"echo": {"type": "string"}},
                "required": ["echo"],
                "additionalProperties": False,
            },
        ),
        script=script,
    )
    service = WorkflowService(
        create_runtime(
            definition=definition,
            runner=SequenceRunner([]),
            store=workflow_store,
        )
    )
    events: list[tuple[str, str, bool | None]] = []
    hooks = HookRegistry()
    hooks.register(
        HookEvent.PRE_TOOL_USE,
        lambda context: events.append(("pre", context.tool_name, None)),
    )
    hooks.register(
        HookEvent.POST_TOOL_USE,
        lambda context, outcome: events.append(
            ("post", context.tool_name, outcome.is_error)
        ),
    )

    text, is_error = execute_tool_with_hooks(
        tool_call_id="call_workflow",
        tool_name="Workflow",
        tool_input={"name": "test-workflow", "args": {"value": "hello"}},
        agent_round=1,
        hook_registry=hooks,
        workflow_service=service,
    )
    payload = json.loads(text)

    assert is_error is False
    assert payload["result"] == {"echo": "hello"}
    assert payload["task"]["status"] == WorkflowStatus.COMPLETED.value
    assert events == [
        ("pre", "Workflow", None),
        ("post", "Workflow", False),
    ]


def test_workflow_tool_reports_missing_service_through_post_hook() -> None:
    events: list[bool] = []
    hooks = HookRegistry()
    hooks.register(
        HookEvent.POST_TOOL_USE,
        lambda _context, outcome: events.append(outcome.is_error),
    )

    text, is_error = execute_tool_with_hooks(
        tool_call_id="call_missing_workflow_service",
        tool_name="Workflow",
        tool_input={"name": "test-workflow"},
        agent_round=1,
        hook_registry=hooks,
    )

    assert is_error is True
    assert text == "WorkflowService 尚未初始化"
    assert events == [True]


@pytest.mark.asyncio
async def test_service_marks_failed_workflow_as_tool_error(workflow_store) -> None:
    async def script(_context, _args):
        raise RuntimeError("workflow failed")

    definition = WorkflowDefinition(metadata=create_metadata(), script=script)
    service = WorkflowService(
        create_runtime(
            definition=definition,
            runner=SequenceRunner([]),
            store=workflow_store,
        )
    )

    # 已有 Event Loop 时，Service 会通过独立线程桥接异步 Runtime。
    text, is_error = service.call({"name": "test-workflow"})
    payload = json.loads(text)

    assert is_error is True
    assert payload["task"]["status"] == WorkflowStatus.FAILED.value
    assert "workflow failed" in payload["task"]["error"]
