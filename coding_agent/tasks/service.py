"""任务依赖图和状态机服务。"""

from __future__ import annotations

import json
from threading import RLock

from coding_agent.tasks.errors import TaskNotFoundError, TaskValidationError
from coding_agent.tasks.file_store import FileTaskStore
from coding_agent.tasks.models import (
    MAX_TASK_DEPENDENCIES,
    TaskRecord,
    TaskStatus,
    validate_owner,
    validate_task_id,
)


class TaskService:
    """在文件存储之上实现 DAG 依赖与任务生命周期。"""

    def __init__(self, store: FileTaskStore) -> None:
        self.store = store
        self._lock = RLock()

    def create(self, *, subject: str, description: str = "") -> TaskRecord:
        """创建一条无依赖的 pending 任务。"""

        return self.store.create(subject=subject, description=description)

    def get(self, task_id: object) -> TaskRecord:
        """读取单条任务。"""

        return self.store.load(task_id)

    def list_all(self) -> list[TaskRecord]:
        """列出全部任务。"""

        return self.store.list_all()

    def _depends_on(self, start_id: str, target_id: str) -> bool:
        """判断 start 是否直接或间接依赖 target。"""

        pending = [start_id]
        visited: set[str] = set()
        while pending:
            current_id = pending.pop()
            if current_id == target_id:
                return True
            if current_id in visited:
                continue
            visited.add(current_id)
            pending.extend(self.store.load(current_id).blocked_by)
        return False

    def add_dependencies(
        self,
        *,
        task_id: object,
        dependency_ids: object,
    ) -> TaskRecord:
        """整体验证后，为 pending 且未认领的任务追加依赖。"""

        normalized_task_id = validate_task_id(task_id)
        if not isinstance(dependency_ids, list):
            raise TaskValidationError("addBlockedBy 必须是任务 ID 数组")
        if not dependency_ids:
            raise TaskValidationError("addBlockedBy 至少包含一个任务 ID")
        if len(dependency_ids) > MAX_TASK_DEPENDENCIES:
            raise TaskValidationError(
                f"任务依赖不能超过 {MAX_TASK_DEPENDENCIES} 个"
            )

        normalized_dependencies = list(
            dict.fromkeys(validate_task_id(item) for item in dependency_ids)
        )

        with self._lock:
            task = self.store.load(normalized_task_id)
            if task.status != TaskStatus.PENDING or task.owner is not None:
                raise TaskValidationError(
                    "只有 pending 且尚未被认领的任务可以修改依赖"
                )

            for dependency_id in normalized_dependencies:
                if dependency_id == task.task_id:
                    raise TaskValidationError("任务不能依赖自己")
                if not self.store.exists(dependency_id):
                    raise TaskNotFoundError(f"依赖任务不存在：{dependency_id}")
                if (
                    dependency_id not in task.blocked_by
                    and self._depends_on(dependency_id, task.task_id)
                ):
                    raise TaskValidationError(
                        f"任务依赖形成环：{task.task_id} -> {dependency_id}"
                    )

            next_dependencies = tuple(
                dict.fromkeys((*task.blocked_by, *normalized_dependencies))
            )
            if next_dependencies == task.blocked_by:
                return task

            updated = task.evolved(blocked_by=next_dependencies)
            self.store.replace(updated, expected_revision=task.revision)
            return updated

    def incomplete_dependencies(self, task: TaskRecord) -> list[str]:
        """返回尚未完成或已经丢失的前置任务 ID。"""

        incomplete: list[str] = []
        for dependency_id in task.blocked_by:
            try:
                dependency = self.store.load(dependency_id)
            except (TaskNotFoundError, TaskValidationError):
                incomplete.append(dependency_id)
                continue
            if dependency.status != TaskStatus.COMPLETED:
                incomplete.append(dependency_id)
        return incomplete

    def can_start(self, task_id: object) -> bool:
        """判断一条 pending 任务的全部依赖是否已完成。"""

        task = self.store.load(task_id)
        return task.status == TaskStatus.PENDING and not self.incomplete_dependencies(task)

    def list_ready(self) -> list[TaskRecord]:
        """列出当前可以被认领的任务。"""

        return [task for task in self.list_all() if self.can_start(task.task_id)]

    def claim(self, *, task_id: object, owner: object) -> TaskRecord:
        """把一条已就绪任务从 pending 转为 in_progress。"""

        normalized_owner = validate_owner(owner)
        assert normalized_owner is not None

        with self._lock:
            task = self.store.load(task_id)
            if task.status != TaskStatus.PENDING:
                raise TaskValidationError(
                    f"任务 {task.task_id} 当前为 {task.status.value}，不能认领"
                )
            incomplete = self.incomplete_dependencies(task)
            if incomplete:
                raise TaskValidationError(
                    "任务仍被以下前置任务阻塞：" + ", ".join(incomplete)
                )

            updated = task.evolved(
                status=TaskStatus.IN_PROGRESS,
                owner=normalized_owner,
            )
            self.store.replace(updated, expected_revision=task.revision)
            return updated

    def complete(
        self,
        *,
        task_id: object,
        owner: object,
    ) -> tuple[TaskRecord, list[TaskRecord]]:
        """完成自己认领的任务，并返回刚被解锁的下游任务。"""

        normalized_owner = validate_owner(owner)
        assert normalized_owner is not None

        with self._lock:
            task = self.store.load(task_id)
            if task.status != TaskStatus.IN_PROGRESS:
                raise TaskValidationError(
                    f"任务 {task.task_id} 当前为 {task.status.value}，不能完成"
                )
            if task.owner != normalized_owner:
                raise TaskValidationError(
                    f"任务 {task.task_id} 属于 {task.owner}，"
                    f"当前 Agent {normalized_owner} 无权完成"
                )

            ready_before = {candidate.task_id for candidate in self.list_ready()}
            updated = task.evolved(status=TaskStatus.COMPLETED)
            self.store.replace(updated, expected_revision=task.revision)
            newly_ready = [
                candidate
                for candidate in self.list_ready()
                if candidate.task_id not in ready_before
            ]
            return updated, newly_ready

    @staticmethod
    def render_task(task: TaskRecord) -> str:
        """把单条任务转换为模型可核对的 JSON。"""

        return json.dumps(task.to_dict(), ensure_ascii=False, indent=2)

    def render_list(self) -> str:
        """把任务板转换为简洁且稳定的文本。"""

        tasks = self.list_all()
        if not tasks:
            return "当前没有持久化任务"

        marks = {
            TaskStatus.PENDING: "[ ]",
            TaskStatus.IN_PROGRESS: "[>]",
            TaskStatus.COMPLETED: "[x]",
        }
        lines = ["持久化任务板："]
        for task in tasks:
            owner = f" owner={task.owner}" if task.owner else ""
            dependencies = (
                f" blockedBy={','.join(task.blocked_by)}"
                if task.blocked_by
                else ""
            )
            lines.append(
                f"{marks[task.status]} {task.task_id}: {task.subject} "
                f"({task.status.value}){owner}{dependencies}"
            )
        ready_ids = [task.task_id for task in self.list_ready()]
        lines.append("当前可认领：" + (", ".join(ready_ids) or "无"))
        return "\n".join(lines)
