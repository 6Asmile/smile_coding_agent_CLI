"""Task Store 跨线程、跨实例和跨进程事务锁测试。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from multiprocessing.context import SpawnContext
from pathlib import Path
from queue import Empty
from threading import Barrier
from typing import Any

import pytest

from coding_agent.tasks.errors import (
    TaskStoreBusyError,
    TaskStoreLockError,
    TaskValidationError,
)
from coding_agent.tasks.file_store import FileTaskStore
from coding_agent.tasks.locking import TaskStoreTransactionLock
from coding_agent.tasks.models import TaskStatus
from coding_agent.tasks.service import TaskService


def _claim_in_spawned_process(
    root_text: str,
    task_id: str,
    owner: str,
    start_event: Any,
    result_queue: Any,
) -> None:
    """供 Windows spawn 进程调用的顶层函数。"""

    service = TaskService(
        FileTaskStore(Path(root_text))
    )
    start_event.wait(timeout=5.0)

    try:
        claimed = service.claim(
            task_id=task_id,
            owner=owner,
        )
    except TaskValidationError as error:
        result_queue.put(
            (
                "rejected",
                owner,
                str(error),
            )
        )
    else:
        result_queue.put(
            (
                "claimed",
                claimed.owner,
                claimed.revision,
            )
        )


def test_lock_is_lazy_and_reentrant(
    tmp_path: Path,
) -> None:
    """构造不创建目录，同一事务可安全嵌套。"""

    root = tmp_path / ".tasks"
    lock = TaskStoreTransactionLock(
        root=root
    )

    assert not root.exists()

    with lock.acquire():
        assert root.is_dir()
        assert lock.lock_path.exists()

        with lock.acquire():
            assert lock.lock_path.exists()


def test_invalid_lock_root_fails_explicitly(
    tmp_path: Path,
) -> None:
    """锁根路径是普通文件时不能伪装成可用。"""

    root = tmp_path / ".tasks"
    root.write_text("not-a-directory", encoding="utf-8")
    lock = TaskStoreTransactionLock(
        root=root
    )

    with pytest.raises(TaskStoreLockError), lock.acquire():
        pytest.fail("非法根路径不应进入事务")


def test_second_lock_instance_times_out(
    tmp_path: Path,
) -> None:
    """不同锁实例不能同时进入同一个 Store 事务。"""

    root = tmp_path / ".tasks"
    first = TaskStoreTransactionLock(
        root=root,
        timeout_seconds=1.0,
    )
    second = TaskStoreTransactionLock(
        root=root,
        timeout_seconds=0.05,
    )

    with first.acquire(), pytest.raises(TaskStoreBusyError), second.acquire():
        pytest.fail("第二个实例不应取得锁")


def test_two_service_instances_have_one_claim_winner(
    tmp_path: Path,
) -> None:
    """不同 Service 实例竞争同一任务时只有一个 owner。"""

    root = tmp_path / ".tasks"
    creator = TaskService(FileTaskStore(root))
    task = creator.create(
        subject="并发认领测试"
    )
    first = TaskService(FileTaskStore(root))
    second = TaskService(FileTaskStore(root))
    barrier = Barrier(2)

    def claim(
        service: TaskService,
        owner: str,
    ) -> tuple[str, str]:
        barrier.wait(timeout=2.0)
        try:
            claimed = service.claim(
                task_id=task.task_id,
                owner=owner,
            )
        except TaskValidationError:
            return "rejected", owner
        return "claimed", str(claimed.owner)

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:
        results = [
            executor.submit(
                claim,
                first,
                "worker-1",
            ),
            executor.submit(
                claim,
                second,
                "worker-2",
            ),
        ]
        outcomes = [
            future.result(timeout=3.0)
            for future in results
        ]

    assert [
        status for status, _ in outcomes
    ].count("claimed") == 1
    assert [
        status for status, _ in outcomes
    ].count("rejected") == 1

    persisted = creator.get(task.task_id)
    assert persisted.status is TaskStatus.IN_PROGRESS
    assert persisted.owner in {
        "worker-1",
        "worker-2",
    }
    assert persisted.revision == 2


def test_dependency_update_and_claim_remain_consistent(
    tmp_path: Path,
) -> None:
    """添加依赖与认领竞争时不能形成非法中间状态。"""

    root = tmp_path / ".tasks"
    creator = TaskService(FileTaskStore(root))
    dependency = creator.create(
        subject="未完成前置任务"
    )
    target = creator.create(
        subject="目标任务"
    )
    dependency_service = TaskService(
        FileTaskStore(root)
    )
    claim_service = TaskService(
        FileTaskStore(root)
    )
    barrier = Barrier(2)

    def add_dependency() -> str:
        barrier.wait(timeout=2.0)
        try:
            dependency_service.add_dependencies(
                task_id=target.task_id,
                dependency_ids=[
                    dependency.task_id
                ],
            )
        except TaskValidationError:
            return "rejected"
        return "updated"

    def claim_target() -> str:
        barrier.wait(timeout=2.0)
        try:
            claim_service.claim(
                task_id=target.task_id,
                owner="worker-1",
            )
        except TaskValidationError:
            return "rejected"
        return "claimed"

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:
        dependency_result = executor.submit(
            add_dependency
        )
        claim_result = executor.submit(
            claim_target
        )
        outcomes = {
            dependency_result.result(
                timeout=3.0
            ),
            claim_result.result(
                timeout=3.0
            ),
        }

    persisted = creator.get(target.task_id)

    assert outcomes in (
        {"updated", "rejected"},
        {"claimed", "rejected"},
    )
    assert not (
        persisted.status
        is TaskStatus.IN_PROGRESS
        and dependency.task_id
        in persisted.blocked_by
    )


def test_two_spawned_processes_have_one_claim_winner(
    tmp_path: Path,
) -> None:
    """两个真实 Python 进程不能同时认领同一任务。"""

    import multiprocessing

    root = tmp_path / ".tasks"
    service = TaskService(FileTaskStore(root))
    task = service.create(
        subject="跨进程认领测试"
    )

    context = multiprocessing.get_context(
        "spawn"
    )
    assert isinstance(context, SpawnContext)
    start_event = context.Event()
    result_queue = context.Queue()
    processes = [
        context.Process(
            target=_claim_in_spawned_process,
            args=(
                str(root),
                task.task_id,
                owner,
                start_event,
                result_queue,
            ),
        )
        for owner in (
            "worker-1",
            "worker-2",
        )
    ]

    for process in processes:
        process.start()

    start_event.set()

    for process in processes:
        process.join(timeout=10.0)
        assert process.exitcode == 0

    results: list[tuple[object, ...]] = []
    for _ in processes:
        try:
            results.append(
                result_queue.get(timeout=2.0)
            )
        except Empty:
            pytest.fail("子进程没有返回认领结果")

    assert [item[0] for item in results].count(
        "claimed"
    ) == 1
    assert [item[0] for item in results].count(
        "rejected"
    ) == 1

    persisted = service.get(task.task_id)
    assert persisted.status is TaskStatus.IN_PROGRESS
    assert persisted.owner in {
        "worker-1",
        "worker-2",
    }
    assert persisted.revision == 2
