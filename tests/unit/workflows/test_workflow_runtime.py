"""S16 Workflow Runtime 正常执行、Schema 与资源预算测试。"""

from __future__ import annotations

from typing import Any

import pytest

from coding_agent.workflows import (
    WorkflowAgentResult,
    WorkflowDefinition,
    WorkflowInputError,
    WorkflowLimits,
    WorkflowStatus,
)

from .conftest import (
    SequenceRunner,
    TrackingRunner,
    create_metadata,
    create_runtime,
)

RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


@pytest.mark.asyncio
async def test_args_schema_is_enforced_before_a_run_is_reserved(workflow_store) -> None:
    async def script(_context, args):
        return args

    definition = WorkflowDefinition(
        metadata=create_metadata(
            input_schema={
                "type": "object",
                "properties": {
                    "material": {"type": "string", "minLength": 1},
                },
                "required": ["material"],
                "additionalProperties": False,
            }
        ),
        script=script,
    )
    runtime = create_runtime(
        definition=definition,
        runner=SequenceRunner([]),
        store=workflow_store,
    )

    with pytest.raises(WorkflowInputError, match="缺少必填字段"):
        await runtime.run("test-workflow", args={})
    with pytest.raises(WorkflowInputError, match="额外字段"):
        await runtime.run(
            "test-workflow",
            args={"material": "diff", "script": "print('unsafe')"},
        )

    assert list(workflow_store.root.iterdir()) == []


@pytest.mark.asyncio
async def test_normal_workflow_run_persists_result_and_lifecycle(workflow_store) -> None:
    async def script(context, args):
        context.phase("分析")
        context.log("开始执行可信步骤")
        return await context.agent(
            f"分析：{args['material']}",
            step_id="analyze",
            label="分析变更",
            schema=RESULT_SCHEMA,
        )

    definition = WorkflowDefinition(
        metadata=create_metadata(
            input_schema={
                "type": "object",
                "properties": {"material": {"type": "string"}},
                "required": ["material"],
                "additionalProperties": False,
            },
            output_schema=RESULT_SCHEMA,
        ),
        script=script,
    )
    runner = SequenceRunner(
        [WorkflowAgentResult({"answer": "安全"}, input_tokens=7, output_tokens=3)]
    )
    runtime = create_runtime(
        definition=definition,
        runner=runner,
        store=workflow_store,
    )

    result = await runtime.run("test-workflow", args={"material": "diff"})
    persisted = workflow_store.load_task(result.task.run_id)

    assert result.result == {"answer": "安全"}
    assert result.task.status is WorkflowStatus.COMPLETED
    assert result.task.agent_calls == 1
    assert result.task.total_tokens == 10
    assert persisted.status is WorkflowStatus.COMPLETED
    assert workflow_store.load_output(result.task.run_id) == {"answer": "安全"}
    assert [event["type"] for event in result.task.events][-1] == "task_notification"


@pytest.mark.asyncio
async def test_structured_output_retries_exactly_once_and_counts_both_attempts(
    workflow_store,
) -> None:
    async def script(context, _args):
        return await context.agent(
            "返回结构化答案",
            step_id="structured-answer",
            schema=RESULT_SCHEMA,
        )

    definition = WorkflowDefinition(
        metadata=create_metadata(output_schema=RESULT_SCHEMA),
        script=script,
    )
    runner = SequenceRunner(
        [
            WorkflowAgentResult({"wrong": "shape"}, input_tokens=4, output_tokens=2),
            WorkflowAgentResult({"answer": "已修正"}, input_tokens=6, output_tokens=3),
        ]
    )
    runtime = create_runtime(
        definition=definition,
        runner=runner,
        store=workflow_store,
    )

    result = await runtime.run("test-workflow")

    assert result.task.status is WorkflowStatus.COMPLETED
    assert result.result == {"answer": "已修正"}
    assert len(runner.calls) == 2
    assert result.task.agent_calls == 2
    assert result.task.input_tokens == 10
    assert result.task.output_tokens == 5
    assert "上一次输出不符合 JSON Schema" in runner.calls[1]["prompt"]


@pytest.mark.asyncio
async def test_structured_output_stops_after_one_retry(workflow_store) -> None:
    async def script(context, _args):
        return await context.agent(
            "返回结构化答案",
            step_id="structured-answer",
            schema=RESULT_SCHEMA,
        )

    definition = WorkflowDefinition(
        metadata=create_metadata(output_schema=RESULT_SCHEMA),
        script=script,
    )
    runner = SequenceRunner([{"wrong": 1}, {"still_wrong": 2}, {"answer": "不应调用"}])
    runtime = create_runtime(
        definition=definition,
        runner=runner,
        store=workflow_store,
    )

    result = await runtime.run("test-workflow")

    assert result.task.status is WorkflowStatus.FAILED
    assert result.task.agent_calls == 2
    assert len(runner.calls) == 2
    assert "重试后仍不符合 Schema" in (result.task.error or "")


@pytest.mark.asyncio
async def test_explicit_step_id_prevents_wrong_semantic_deduplication(workflow_store) -> None:
    async def script(context, _args):
        first = await context.agent("相同提示", step_id="first")
        second = await context.agent("相同提示", step_id="second")
        return [first, second]

    definition = WorkflowDefinition(metadata=create_metadata(), script=script)
    runner = SequenceRunner(["第一次结果", "第二次结果"])
    runtime = create_runtime(
        definition=definition,
        runner=runner,
        store=workflow_store,
    )

    result = await runtime.run("test-workflow")
    journal_lines = workflow_store.journal_path(result.task.run_id).read_text(
        encoding="utf-8"
    ).splitlines()

    assert result.result == ["第一次结果", "第二次结果"]
    assert len(runner.calls) == 2
    assert len(journal_lines) == 2


@pytest.mark.asyncio
async def test_concurrency_limit_caps_real_runner_parallelism(workflow_store) -> None:
    async def script(context, _args):
        return await context.parallel(
            [
                lambda index=index: context.agent(
                    f"任务 {index}",
                    step_id=f"parallel-{index}",
                )
                for index in range(6)
            ]
        )

    definition = WorkflowDefinition(metadata=create_metadata(), script=script)
    runner = TrackingRunner()
    runtime = create_runtime(
        definition=definition,
        runner=runner,
        store=workflow_store,
        limits=WorkflowLimits(max_concurrency=2),
    )

    result = await runtime.run("test-workflow")

    assert result.task.status is WorkflowStatus.COMPLETED
    assert runner.calls == 6
    assert runner.max_active == 2


@pytest.mark.asyncio
async def test_agent_call_budget_stops_before_extra_runner_call(workflow_store) -> None:
    async def script(context, _args):
        await context.agent("第一次", step_id="first")
        return await context.agent("第二次", step_id="second")

    definition = WorkflowDefinition(metadata=create_metadata(), script=script)
    runner = SequenceRunner(["first", "must-not-run"])
    runtime = create_runtime(
        definition=definition,
        runner=runner,
        store=workflow_store,
        limits=WorkflowLimits(max_agent_calls=1),
    )

    result = await runtime.run("test-workflow")

    assert result.task.status is WorkflowStatus.FAILED
    assert result.task.agent_calls == 1
    assert len(runner.calls) == 1
    assert "调用次数已经耗尽" in (result.task.error or "")


@pytest.mark.asyncio
async def test_token_budget_counts_result_before_stopping(workflow_store) -> None:
    async def script(context, _args):
        return await context.agent("高 Token 调用", step_id="expensive")

    definition = WorkflowDefinition(metadata=create_metadata(), script=script)
    runner = SequenceRunner(
        [WorkflowAgentResult("oversized", input_tokens=3, output_tokens=3)]
    )
    runtime = create_runtime(
        definition=definition,
        runner=runner,
        store=workflow_store,
        limits=WorkflowLimits(max_total_tokens=5),
    )

    result = await runtime.run("test-workflow")

    assert result.task.status is WorkflowStatus.FAILED
    assert result.task.agent_calls == 1
    assert result.task.total_tokens == 6
    assert "Token 预算已经耗尽" in (result.task.error or "")


@pytest.mark.asyncio
async def test_nested_workflow_depth_is_bounded(workflow_store) -> None:
    async def grandchild(_context, _args):
        return "grandchild"

    async def child(context, _args):
        return await context.workflow("grandchild")

    async def parent(context, _args):
        return await context.workflow("child")

    from coding_agent.workflows import WorkflowRegistry, WorkflowRuntime

    registry = WorkflowRegistry()
    for name, script in (
        ("parent", parent),
        ("child", child),
        ("grandchild", grandchild),
    ):
        registry.register(
            WorkflowDefinition(
                metadata=create_metadata(name=name),
                script=script,
            )
        )
    runtime = WorkflowRuntime(
        registry=registry,
        runner=SequenceRunner([]),
        store=workflow_store,
        limits=WorkflowLimits(max_nested_depth=1),
    )

    result = await runtime.run("parent")

    assert result.task.status is WorkflowStatus.FAILED
    assert "最多允许 1 层嵌套" in (result.task.error or "")
