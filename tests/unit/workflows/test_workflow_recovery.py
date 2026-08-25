"""S16 Workflow Journal 恢复、兼容性和损坏隔离测试。"""

from __future__ import annotations

import json

import pytest

from coding_agent.workflows import (
    WorkflowConflictError,
    WorkflowDefinition,
    WorkflowStatus,
    WorkflowStorageError,
)

from .conftest import SequenceRunner, create_metadata, create_runtime


async def two_step_script(context, _args):
    first = await context.agent("读取事实", step_id="read-fact")
    second = await context.agent("形成结论", step_id="form-conclusion")
    return {"first": first, "second": second}


async def definition_script_v1(_context, _args):
    """恢复兼容性测试使用的第一版可信脚本。"""

    return "v1"


async def definition_script_v2(_context, _args):
    """恢复兼容性测试使用的第二版可信脚本。"""

    return "v2"


@pytest.mark.asyncio
async def test_failed_run_resumes_from_journal_without_repeating_successful_step(
    workflow_store,
) -> None:
    definition = WorkflowDefinition(
        metadata=create_metadata(),
        script=two_step_script,
    )
    first_runner = SequenceRunner(["已缓存事实", RuntimeError("临时失败")])
    first_runtime = create_runtime(
        definition=definition,
        runner=first_runner,
        store=workflow_store,
    )

    failed = await first_runtime.run("test-workflow")
    assert failed.task.status is WorkflowStatus.FAILED

    resume_runner = SequenceRunner(["恢复后的结论"])
    resume_runtime = create_runtime(
        definition=definition,
        runner=resume_runner,
        store=workflow_store,
    )
    resumed = await resume_runtime.run(
        "test-workflow",
        resume_from_run_id=failed.task.run_id,
    )

    assert resumed.task.status is WorkflowStatus.COMPLETED
    assert resumed.result == {
        "first": "已缓存事实",
        "second": "恢复后的结论",
    }
    assert resumed.resumed is True
    assert resumed.task.cache_hits == 1
    assert len(resume_runner.calls) == 1


@pytest.mark.asyncio
async def test_completed_resume_reuses_output_without_running_script(workflow_store) -> None:
    definition = WorkflowDefinition(
        metadata=create_metadata(),
        script=two_step_script,
    )
    initial_runtime = create_runtime(
        definition=definition,
        runner=SequenceRunner(["事实", "结论"]),
        store=workflow_store,
    )
    completed = await initial_runtime.run("test-workflow")

    resume_runner = SequenceRunner([])
    resume_runtime = create_runtime(
        definition=definition,
        runner=resume_runner,
        store=workflow_store,
    )
    resumed = await resume_runtime.run(
        "test-workflow",
        resume_from_run_id=completed.task.run_id,
    )

    assert resumed.result == completed.result
    assert resumed.reused_completed_run is True
    assert resume_runner.calls == []


@pytest.mark.asyncio
async def test_resume_rejects_name_or_args_drift(workflow_store) -> None:
    async def echo_script(_context, args):
        return args

    schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    definition = WorkflowDefinition(
        metadata=create_metadata(input_schema=schema),
        script=echo_script,
    )
    runtime = create_runtime(
        definition=definition,
        runner=SequenceRunner([]),
        store=workflow_store,
    )
    completed = await runtime.run("test-workflow", args={"value": "old"})

    with pytest.raises(WorkflowConflictError, match="name 或 args"):
        await runtime.run(
            "test-workflow",
            args={"value": "new"},
            resume_from_run_id=completed.task.run_id,
        )


@pytest.mark.asyncio
async def test_resume_rejects_version_and_definition_changes(workflow_store) -> None:
    original = WorkflowDefinition(
        metadata=create_metadata(),
        script=definition_script_v1,
    )
    original_runtime = create_runtime(
        definition=original,
        runner=SequenceRunner([]),
        store=workflow_store,
    )
    completed = await original_runtime.run("test-workflow")

    version_changed = WorkflowDefinition(
        metadata=create_metadata(version="2"),
        script=definition_script_v1,
    )
    version_runtime = create_runtime(
        definition=version_changed,
        runner=SequenceRunner([]),
        store=workflow_store,
    )
    with pytest.raises(WorkflowConflictError, match="版本已经变化"):
        await version_runtime.run(
            "test-workflow",
            resume_from_run_id=completed.task.run_id,
        )

    definition_changed = WorkflowDefinition(
        metadata=create_metadata(),
        script=definition_script_v2,
    )
    definition_runtime = create_runtime(
        definition=definition_changed,
        runner=SequenceRunner([]),
        store=workflow_store,
    )
    with pytest.raises(WorkflowConflictError, match="定义已经变化"):
        await definition_runtime.run(
            "test-workflow",
            resume_from_run_id=completed.task.run_id,
        )


@pytest.mark.asyncio
async def test_corrupt_snapshot_is_rejected_instead_of_silently_restarted(
    workflow_store,
) -> None:
    async def script(_context, _args):
        return "done"

    definition = WorkflowDefinition(metadata=create_metadata(), script=script)
    runtime = create_runtime(
        definition=definition,
        runner=SequenceRunner([]),
        store=workflow_store,
    )
    completed = await runtime.run("test-workflow")
    workflow_store.snapshot_path(completed.task.run_id).write_text(
        "{not-json",
        encoding="utf-8",
    )

    with pytest.raises(WorkflowStorageError, match="读取 Workflow 快照失败"):
        await runtime.run(
            "test-workflow",
            resume_from_run_id=completed.task.run_id,
        )


@pytest.mark.asyncio
async def test_corrupt_journal_is_rejected_before_resume_executes(workflow_store) -> None:
    definition = WorkflowDefinition(
        metadata=create_metadata(),
        script=two_step_script,
    )
    first_runtime = create_runtime(
        definition=definition,
        runner=SequenceRunner(["事实", RuntimeError("失败")]),
        store=workflow_store,
    )
    failed = await first_runtime.run("test-workflow")
    workflow_store.journal_path(failed.task.run_id).write_text(
        json.dumps({"wrong": "shape"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    resume_runner = SequenceRunner(["不应执行"])
    resume_runtime = create_runtime(
        definition=definition,
        runner=resume_runner,
        store=workflow_store,
    )

    with pytest.raises(WorkflowStorageError, match="Journal 损坏"):
        await resume_runtime.run(
            "test-workflow",
            resume_from_run_id=failed.task.run_id,
        )
    assert resume_runner.calls == []


@pytest.mark.asyncio
async def test_same_run_lock_conflict_rejects_second_executor(workflow_store) -> None:
    async def script(_context, _args):
        return "done"

    definition = WorkflowDefinition(metadata=create_metadata(), script=script)
    runtime = create_runtime(
        definition=definition,
        runner=SequenceRunner([]),
        store=workflow_store,
    )
    completed = await runtime.run("test-workflow")
    held_lock = workflow_store.acquire(completed.task.run_id)
    try:
        with pytest.raises(WorkflowConflictError, match="正在被其他执行者占用"):
            await runtime.run(
                "test-workflow",
                resume_from_run_id=completed.task.run_id,
            )
    finally:
        held_lock.release()
