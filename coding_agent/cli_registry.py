"""CLI 全局 Workspace / Session 索引。

该 Registry 属于 Coding Agent CLI 的控制平面，不属于任何业务项目。
它只保存可检索的元数据，不保存消息正文、API Key 或工具输出；正文仍由
现有 Session / Memory Store 按各自策略保存。
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from coding_agent.workspace_state import user_state_home, workspace_id_for


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class CliRegistry:
    """保存 CLI 能跨项目检索的 Workspace / Session 元数据。"""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root is not None else user_state_home() / "registry"
        self.path = self.root / "registry.json"
        self._lock = RLock()

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema_version": 1, "workspaces": {}, "sessions": {}, "tasks": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"CLI Registry 读取失败：{self.path}") from error
        if not isinstance(data, dict):
            raise TypeError("CLI Registry 根结构必须是对象")
        data.setdefault("schema_version", 1)
        data.setdefault("workspaces", {})
        data.setdefault("sessions", {})
        data.setdefault("tasks", {})
        if not isinstance(data["workspaces"], dict) or not isinstance(data["sessions"], dict):
            raise TypeError("CLI Registry 的 workspaces/sessions 结构非法")
        if not isinstance(data["tasks"], dict):
            raise TypeError("CLI Registry 的 tasks 结构非法")
        return data

    def _write(self, data: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    def register_workspace(self, root: Path | str, *, state_root: Path | str) -> str:
        """登记项目并返回稳定 workspace_id。"""

        workspace_root = Path(root).expanduser().resolve()
        workspace_id = workspace_id_for(workspace_root)
        now = _utc_now()
        with self._lock:
            data = self._read()
            existing = data["workspaces"].get(workspace_id, {})
            data["workspaces"][workspace_id] = {
                "workspace_id": workspace_id,
                "name": workspace_root.name or str(workspace_root),
                "root": str(workspace_root),
                "state_root": str(Path(state_root).expanduser().resolve()),
                "created_at": existing.get("created_at", now),
                "last_opened_at": now,
            }
            self._write(data)
        return workspace_id

    def sync_sessions(
        self,
        *,
        workspace_root: Path | str,
        sessions: list[dict[str, Any]],
    ) -> None:
        """同步当前工作区的 Session 元数据，不写入消息正文。"""

        root = Path(workspace_root).expanduser().resolve()
        workspace_id = workspace_id_for(root)
        now = _utc_now()
        with self._lock:
            data = self._read()
            for item in sessions:
                name = item.get("name")
                if not isinstance(name, str) or not name:
                    continue
                key = f"{workspace_id}/{name}"
                previous = data["sessions"].get(key, {})
                data["sessions"][key] = {
                    "workspace_id": workspace_id,
                    "workspace_root": str(root),
                    "name": name,
                    "storage_name": item.get("storage_name"),
                    "message_count": int(item.get("message_count", 0)),
                    "has_active_goal": bool(item.get("has_active_goal", False)),
                    "created_at": previous.get("created_at", now),
                    "updated_at": now,
                }
            self._write(data)

    def list_workspaces(self) -> list[dict[str, Any]]:
        with self._lock:
            values = list(self._read()["workspaces"].values())
        return sorted(values, key=lambda item: (str(item.get("name", "")), str(item.get("root", ""))))

    def list_sessions(self, *, workspace_root: Path | str | None = None) -> list[dict[str, Any]]:
        workspace_id = None if workspace_root is None else workspace_id_for(workspace_root)
        with self._lock:
            values = list(self._read()["sessions"].values())
        if workspace_id is not None:
            values = [item for item in values if item.get("workspace_id") == workspace_id]
        return sorted(values, key=lambda item: str(item.get("updated_at", "")), reverse=True)

    def start_task(self, *, workspace_root: Path | str, session_name: str, prompt: str) -> str:
        """创建一次根 Agent Run，只保存安全的任务元数据。"""

        root = Path(workspace_root).expanduser().resolve()
        task_id = f"task-{uuid4().hex[:16]}"
        now = _utc_now()
        with self._lock:
            data = self._read()
            data.setdefault("tasks", {})
            data["tasks"][task_id] = {
                "task_id": task_id,
                "workspace_id": workspace_id_for(root),
                "workspace_root": str(root),
                "session_name": session_name,
                "status": "running",
                "prompt_chars": len(prompt),
                "started_at": now,
                "finished_at": None,
                "answer_chars": 0,
                "error_type": None,
                "error_message": None,
            }
            self._write(data)
        return task_id

    def finish_task(
        self,
        task_id: str,
        *,
        status: str,
        answer: str = "",
        error: Exception | None = None,
    ) -> None:
        """写入任务终态；错误消息只保留截断摘要。"""

        if status not in {"completed", "failed", "cancelled"}:
            raise ValueError(f"非法 Task 终态：{status}")
        with self._lock:
            data = self._read()
            task = data.get("tasks", {}).get(task_id)
            if not isinstance(task, dict):
                raise KeyError(f"Task 不存在：{task_id}")
            task.update(
                {
                    "status": status,
                    "finished_at": _utc_now(),
                    "answer_chars": len(answer),
                    "error_type": type(error).__name__ if error else None,
                    "error_message": (str(error)[:240] if error else None),
                }
            )
            self._write(data)

    def list_tasks(
        self,
        *,
        workspace_root: Path | str | None = None,
        session_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """按最近结束时间倒序返回任务摘要。"""

        workspace_id = None if workspace_root is None else workspace_id_for(workspace_root)
        with self._lock:
            values = list(self._read().get("tasks", {}).values())
        if workspace_id is not None:
            values = [item for item in values if item.get("workspace_id") == workspace_id]
        if session_name is not None:
            values = [item for item in values if item.get("session_name") == session_name]
        return sorted(
            values,
            key=lambda item: str(item.get("finished_at") or item.get("started_at", "")),
            reverse=True,
        )

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        """读取单个 Task 摘要。"""

        with self._lock:
            value = self._read().get("tasks", {}).get(task_id)
        return dict(value) if isinstance(value, dict) else None
