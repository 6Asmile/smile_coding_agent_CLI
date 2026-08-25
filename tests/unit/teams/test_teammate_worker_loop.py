"""Teammate 持久 Worker Loop 与 Task/Mailbox 集成测试。"""

import time
from pathlib import Path

from coding_agent.tasks.file_store import FileTaskStore
from coding_agent.tasks.models import TaskStatus
from coding_agent.tasks.service import TaskService
from coding_agent.teams.file_mailbox import FileMessageBus
from coding_agent.teams.models import TeamMessageKind
from coding_agent.teams.registry import TeammateRecord, TeammateStatus, TeamRegistry
from coding_agent.teams.runtime import TeammateRuntime
from coding_agent.teams.worker_loop import TeammateWorkerLoop


def wait_until(predicate: object, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if callable(predicate) and predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待异步测试条件超时")


def test_worker_claims_completes_and_emits_result_separately_from_idle(tmp_path: Path) -> None:
    service = TaskService(FileTaskStore(tmp_path / "tasks"))
    task = service.create(subject="完成确定性队友测试")
    bus = FileMessageBus(tmp_path / "mailboxes")
    registry = TeamRegistry()
    runtime = TeammateRuntime(registry=registry)
    teammate = TeammateRecord.create(name="coder", role="测试", prompt="执行")
    seen_task_ids: list[str] = []

    def executor(work_item: object) -> str:
        current_task = work_item.task
        seen_task_ids.append(current_task.task_id)
        return "真实执行结果"

    worker = TeammateWorkerLoop(
        teammate=teammate,
        message_bus=bus,
        task_service=service,
        executor=executor,
        idle_wait_seconds=0.02,
    )
    runtime.spawn(name="coder", role="测试", prompt="执行", worker=worker)
    runtime.wait_until_started(name="coder")

    wait_until(lambda: service.get(task.task_id).status is TaskStatus.COMPLETED)
    # Task 状态会先于两条 Mailbox 事件写完。
    # 等 Worker 回到 IDLE，才能确定 RESULT 与 IDLE_NOTIFICATION
    # 均已完成持久化，避免把线程调度速度误当作业务失败。
    wait_until(lambda: registry.get("coder").status is TeammateStatus.IDLE)
    messages = bus.read_inbox("lead")

    assert seen_task_ids == [task.task_id]
    assert [message.kind for message in messages] == [
        TeamMessageKind.RESULT,
        TeamMessageKind.IDLE_NOTIFICATION,
    ]
    assert messages[0].content == "真实执行结果"

    runtime.request_stop(name="coder")
    runtime.join(name="coder", timeout_seconds=2.0)
    assert runtime.is_alive(name="coder") is False


def test_worker_failure_releases_assignment_before_member_becomes_failed(tmp_path: Path) -> None:
    service = TaskService(FileTaskStore(tmp_path / "tasks"))
    task = service.create(subject="失败后恢复")
    bus = FileMessageBus(tmp_path / "mailboxes")
    registry = TeamRegistry()
    runtime = TeammateRuntime(registry=registry)
    teammate = TeammateRecord.create(name="coder", role="测试", prompt="执行")

    def failing_executor(_work_item: object) -> str:
        raise RuntimeError("模拟模型供应商失败")

    worker = TeammateWorkerLoop(
        teammate=teammate,
        message_bus=bus,
        task_service=service,
        executor=failing_executor,
        idle_wait_seconds=0.02,
    )
    runtime.spawn(name="coder", role="测试", prompt="执行", worker=worker)
    runtime.wait_until_started(name="coder")

    wait_until(lambda: registry.get("coder").status is TeammateStatus.FAILED)
    recovered = service.get(task.task_id)
    assert recovered.status is TaskStatus.PENDING
    assert recovered.owner is None
    assert runtime.is_alive(name="coder") is False
