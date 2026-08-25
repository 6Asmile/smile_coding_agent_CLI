"""基于 JSON 文件的持久化任务存储。"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from threading import RLock

from coding_agent.tasks.errors import (
    TaskNotFoundError,
    TaskRevisionConflictError,
    TaskValidationError,
)
from coding_agent.tasks.models import TaskRecord, validate_task_id


class FileTaskStore:
    """把每条任务保存成 `.tasks/task_xxxxxxxx.json`。"""

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()
        self._lock = RLock()

    @property
    def root(self) -> Path:
        """返回任务存储根目录。"""

        return self._root

    def _ensure_root(self) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        if not self._root.is_dir():
            raise TaskValidationError(f"任务存储不是目录：{self._root}")

    def _path_for(self, task_id: object) -> Path:
        normalized_id = validate_task_id(task_id)
        path = (self._root / f"{normalized_id}.json").resolve()
        if not path.is_relative_to(self._root):
            raise TaskValidationError(f"任务路径越界：{normalized_id}")
        return path

    @staticmethod
    def _serialize(task: TaskRecord) -> str:
        return json.dumps(task.to_dict(), ensure_ascii=False, indent=2) + "\n"

    def create(self, *, subject: str, description: str = "") -> TaskRecord:
        """使用排他创建分配唯一任务 ID。"""

        with self._lock:
            self._ensure_root()

            for _ in range(100):
                task = TaskRecord.create(
                    task_id=f"task_{secrets.token_hex(4)}",
                    subject=subject,
                    description=description,
                )
                path = self._path_for(task.task_id)
                try:
                    with path.open("x", encoding="utf-8", newline="\n") as handle:
                        handle.write(self._serialize(task))
                        handle.flush()
                        os.fsync(handle.fileno())
                except FileExistsError:
                    continue
                return task

        raise RuntimeError("连续 100 次都未能分配唯一任务 ID")

    def load(self, task_id: object) -> TaskRecord:
        """读取并严格校验一条任务。"""

        # 同一进程内，replace() 写入和 read_text() 也必须共用这把锁。
        # Windows 对正在替换的文件可能短暂返回 PermissionError；没有读锁时，
        # Team Worker 与 Lead 的状态轮询会把这种瞬时竞争误报为任务失败。
        with self._lock:
            path = self._path_for(task_id)
            try:
                raw_text = path.read_text(encoding="utf-8")
            except FileNotFoundError as error:
                raise TaskNotFoundError(f"任务不存在：{task_id}") from error
            try:
                payload = json.loads(raw_text)
            except json.JSONDecodeError as error:
                raise TaskValidationError(f"任务文件不是合法 JSON：{path.name}") from error

            task = TaskRecord.from_dict(payload)
            if task.task_id != task_id:
                raise TaskValidationError(
                    f"任务文件名与记录 ID 不一致：{path.name}"
                )
            return task

    def exists(self, task_id: object) -> bool:
        """判断合法任务 ID 对应的文件是否存在。"""

        return self._path_for(task_id).is_file()

    def list_all(self) -> list[TaskRecord]:
        """按稳定 ID 顺序列出全部任务。"""

        if not self._root.exists():
            return []
        if not self._root.is_dir():
            raise TaskValidationError(f"任务存储不是目录：{self._root}")

        return [self.load(path.stem) for path in sorted(self._root.glob("task_*.json"))]

    def replace(
        self,
        task: TaskRecord,
        *,
        expected_revision: int,
    ) -> None:
        """使用乐观版本检查原子替换任务文件。"""

        with self._lock:
            current = self.load(task.task_id)
            if current.revision != expected_revision:
                raise TaskRevisionConflictError(
                    f"任务 {task.task_id} 已被更新："
                    f"期望 revision={expected_revision}，"
                    f"实际 revision={current.revision}"
                )
            if task.revision != expected_revision + 1:
                raise TaskValidationError("替换后的任务 revision 必须恰好增加 1")
            if task.created_at != current.created_at:
                raise TaskValidationError("任务 created_at 不允许被修改")

            path = self._path_for(task.task_id)
            temporary_path = path.with_name(
                f".{path.name}.{secrets.token_hex(4)}.tmp"
            )
            try:
                with temporary_path.open("x", encoding="utf-8", newline="\n") as handle:
                    handle.write(self._serialize(task))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary_path, path)
            finally:
                temporary_path.unlink(missing_ok=True)
