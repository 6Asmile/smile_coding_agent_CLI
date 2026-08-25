"""Workflow Snapshot、Output、Journal 与跨平台排他锁。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from coding_agent.workflows.errors import (
    WorkflowConflictError,
    WorkflowInputError,
    WorkflowStorageError,
)
from coding_agent.workflows.models import WorkflowTask

RUN_ID_PATTERN = re.compile(r"^wf_[0-9a-f]{16}$")
MISSING = object()


def stable_call_key(
    *,
    definition_fingerprint: str,
    step_path: str,
    prompt: str,
    schema: dict[str, Any] | None,
) -> str:
    """根据版本化步骤地址生成与并发完成顺序无关的稳定键。"""

    basis = json.dumps(
        {
            "definition_fingerprint": definition_fingerprint,
            "step_path": step_path,
            "prompt": prompt,
            "schema": schema,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(basis.encode("utf-8")).hexdigest()[:24]
    return f"agent_{digest}"


class WorkflowJournal:
    """每次成功 Agent 调用立即追加一条记录，支持中断后复用。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        line_number: int | str = "?"
        try:
            with self.path.open("r", encoding="utf-8") as stream:
                for line_number, raw_line in enumerate(stream, start=1):
                    if not raw_line.strip():
                        continue
                    payload = json.loads(raw_line)
                    if not isinstance(payload, dict):
                        raise TypeError("记录不是 JSON 对象")
                    if set(payload) != {"key", "value"}:
                        raise ValueError("记录字段必须且只能包含 key、value")
                    key = payload["key"]
                    if not isinstance(key, str) or not key:
                        raise ValueError("key 不是非空字符串")
                    if key in self._cache:
                        raise ValueError(f"重复 key：{key}")
                    self._cache[key] = payload["value"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise WorkflowStorageError(
                f"Workflow Journal 损坏：{self.path}，行 {line_number}：{error}"
            ) from error

    def cached(self, key: str) -> Any:
        return self._cache.get(key, MISSING)

    def record(self, key: str, value: Any) -> None:
        if key in self._cache:
            if self._cache[key] != value:
                raise WorkflowStorageError(f"Journal key 已存在且值不同：{key}")
            return

        try:
            serialized = json.dumps(
                {"key": key, "value": value},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as error:
            raise WorkflowStorageError(f"Workflow 结果不能 JSON 序列化：{error}") from error

        try:
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(serialized + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as error:
            raise WorkflowStorageError(f"写入 Workflow Journal 失败：{error}") from error

        self._cache[key] = value


class WorkflowStore:
    """使用原子 Snapshot 和排他锁管理可恢复 Workflow Run。"""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def new_run_id(self) -> str:
        """排他预留 ID，但不伪造一个空 Snapshot。"""

        for _ in range(20):
            run_id = f"wf_{uuid.uuid4().hex[:16]}"
            reservation_path = self.reservation_path(run_id)
            try:
                with reservation_path.open("x", encoding="utf-8") as stream:
                    stream.write(run_id)
                    stream.flush()
                    os.fsync(stream.fileno())
                return run_id
            except FileExistsError:
                continue
            except OSError as error:
                raise WorkflowStorageError(f"预留 Workflow Run 失败：{error}") from error
        raise WorkflowStorageError("无法生成唯一 Workflow Run ID")

    def validate_run_id(self, run_id: str) -> str:
        if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
            raise WorkflowStorageError("无效 Workflow Run ID")
        return run_id

    def snapshot_path(self, run_id: str) -> Path:
        return self.root / f"{self.validate_run_id(run_id)}.json"

    def output_path(self, run_id: str) -> Path:
        return self.root / f"{self.validate_run_id(run_id)}.output.json"

    def journal_path(self, run_id: str) -> Path:
        return self.root / f"{self.validate_run_id(run_id)}.journal.jsonl"

    def reservation_path(self, run_id: str) -> Path:
        return self.root / f"{self.validate_run_id(run_id)}.reserve"

    def lock(self, run_id: str) -> FileLock:
        return FileLock(str(self.root / f"{self.validate_run_id(run_id)}.lock"))

    def acquire(self, run_id: str) -> FileLock:
        lock = self.lock(run_id)
        try:
            lock.acquire(timeout=0)
        except Timeout as error:
            raise WorkflowConflictError(f"Workflow Run 正在被其他执行者占用：{run_id}") from error
        return lock

    def save_task(self, task: WorkflowTask) -> None:
        self._write_json_atomic(self.snapshot_path(task.run_id), task.to_dict())
        try:
            self.reservation_path(task.run_id).unlink(missing_ok=True)
        except OSError as error:
            raise WorkflowStorageError(f"清理 Workflow Run 预留文件失败：{error}") from error

    def load_task(self, run_id: str) -> WorkflowTask:
        validated_run_id = self.validate_run_id(run_id)
        path = self.snapshot_path(validated_run_id)
        if not path.exists():
            raise WorkflowStorageError(f"Workflow Run 不存在：{validated_run_id}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not payload:
                raise ValueError("快照为空或不是对象")
            task = WorkflowTask.from_dict(payload)
        except (OSError, json.JSONDecodeError, WorkflowInputError, ValueError) as error:
            raise WorkflowStorageError(f"读取 Workflow 快照失败：{error}") from error
        if task.run_id != validated_run_id:
            raise WorkflowStorageError(f"Workflow 快照 run_id 与文件名不一致：{task.run_id}")
        return task

    def save_output(self, run_id: str, value: Any) -> None:
        self._write_json_atomic(self.output_path(run_id), value)

    def load_output(self, run_id: str) -> Any:
        path = self.output_path(run_id)
        if not path.exists():
            raise WorkflowStorageError(f"Workflow Output 不存在：{run_id}")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise WorkflowStorageError(f"读取 Workflow Output 失败：{error}") from error

    @staticmethod
    def _write_json_atomic(path: Path, payload: Any) -> None:
        temporary = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")
        try:
            serialized = json.dumps(payload, ensure_ascii=False, indent=2)
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                stream.write(serialized)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except (OSError, TypeError, ValueError) as error:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise WorkflowStorageError(f"原子写入 Workflow 文件失败：{error}") from error
