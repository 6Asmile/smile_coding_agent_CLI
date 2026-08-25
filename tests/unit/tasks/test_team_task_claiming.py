"""S13 Team Runtime 使用的任务扫描与原子认领测试。"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from coding_agent.tasks.errors import TaskValidationError
from coding_agent.tasks.file_store import FileTaskStore
from coding_agent.tasks.models import TaskStatus
from coding_agent.tasks.service import TaskService


def make_service(root: Path) -> TaskService:
    """为同一个持久化目录创建独立 Service 实例。"""

    return TaskService(FileTaskStore(root))


def test_scan_is_observation_but_claim_decides_ownership(tmp_path: Path) -> None:
    """多个观察者可看到同一候选，但最终只能有一个认领者。"""

    root = tmp_path / ".tasks"
    creator = make_service(root)
    task = creator.create(subject="共享候选任务")
    first = make_service(root)
    second = make_service(root)

    assert [item.task_id for item in first.scan_ready_tasks()] == [task.task_id]
    assert [item.task_id for item in second.scan_ready_tasks()] == [task.task_id]

    claimed = first.claim(task_id=task.task_id, owner="worker-1")

    assert claimed.owner == "worker-1"
    with pytest.raises(TaskValidationError, match="不能认领"):
        second.claim(task_id=task.task_id, owner="worker-2")


def test_owner_must_finish_before_claiming_another_task(tmp_path: Path) -> None:
    """一个 teammate 在任一时刻最多持有一个进行中任务。"""

    service = make_service(tmp_path / ".tasks")
    first = service.create(subject="第一条任务")
    second = service.create(subject="第二条任务")
    service.claim(task_id=first.task_id, owner="worker-1")

    assert service.active_assignment(owner="worker-1").task_id == first.task_id
    with pytest.raises(TaskValidationError, match="必须先完成当前任务"):
        service.claim(task_id=second.task_id, owner="worker-1")

    completed, _ = service.complete(task_id=first.task_id, owner="worker-1")
    claimed = service.claim(task_id=second.task_id, owner="worker-1")

    assert completed.status is TaskStatus.COMPLETED
    assert claimed.task_id == second.task_id


def test_claim_next_skips_blocked_tasks_and_uses_stable_order(
    tmp_path: Path,
) -> None:
    """自动取件应跳过依赖未完成的任务，并按稳定 ID 选择。"""

    service = make_service(tmp_path / ".tasks")
    dependency = service.create(subject="前置任务")
    blocked = service.create(subject="被阻塞任务")
    ready = service.create(subject="可执行任务")
    service.add_dependencies(
        task_id=blocked.task_id,
        dependency_ids=[dependency.task_id],
    )

    claimed = service.claim_next(owner="worker-1")
    expected = min((dependency, ready), key=lambda item: item.task_id)

    assert claimed is not None
    assert claimed.task_id == expected.task_id
    assert claimed.task_id != blocked.task_id


def test_claim_next_returns_none_when_nothing_is_ready(tmp_path: Path) -> None:
    """没有候选任务不是异常，Runtime 可以据此进入 IDLE。"""

    service = make_service(tmp_path / ".tasks")

    assert service.claim_next(owner="worker-1") is None
    assert service.active_assignment(owner="worker-1") is None


def test_schema_v1_task_is_loaded_and_migrated_in_memory(tmp_path: Path) -> None:
    """S13 加入 worktree 字段后仍能恢复 S10/S12 的旧任务文件。"""

    store = FileTaskStore(tmp_path / "tasks")
    task = store.create(subject="旧版任务")
    task_path = store.root / f"{task.task_id}.json"
    payload = task.to_dict()
    payload["schema_version"] = 1
    payload.pop("worktree")
    task_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    loaded = store.load(task.task_id)

    assert loaded.schema_version == 2
    assert loaded.worktree is None


def test_concurrent_owners_receive_distinct_tasks(tmp_path: Path) -> None:
    """多个 teammate 并发取件时不能重复获得同一任务。"""

    root = tmp_path / ".tasks"
    creator = make_service(root)
    created = [creator.create(subject=f"任务 {index}") for index in range(3)]
    owners = [f"worker-{index}" for index in range(8)]
    barrier = Barrier(len(owners))

    def claim_next(owner: str) -> str | None:
        service = make_service(root)
        barrier.wait(timeout=3.0)
        claimed = service.claim_next(owner=owner)
        return None if claimed is None else claimed.task_id

    with ThreadPoolExecutor(max_workers=len(owners)) as executor:
        claimed_ids = list(executor.map(claim_next, owners))

    successful_ids = [task_id for task_id in claimed_ids if task_id is not None]

    assert len(successful_ids) == len(created)
    assert len(set(successful_ids)) == len(created)
    assert set(successful_ids) == {task.task_id for task in created}


def test_duplicate_active_assignments_fail_closed(tmp_path: Path) -> None:
    """存储若已损坏，不能随意挑一个任务掩盖单 owner 约束破坏。"""

    root = tmp_path / ".tasks"
    service = make_service(root)
    first = service.create(subject="第一条任务")
    second = service.create(subject="第二条任务")
    service.store.replace(
        first.evolved(status=TaskStatus.IN_PROGRESS, owner="worker-1"),
        expected_revision=first.revision,
    )
    service.store.replace(
        second.evolved(status=TaskStatus.IN_PROGRESS, owner="worker-1"),
        expected_revision=second.revision,
    )

    with pytest.raises(TaskValidationError, match="违反单 owner 单任务约束"):
        service.active_assignment(owner="worker-1")
