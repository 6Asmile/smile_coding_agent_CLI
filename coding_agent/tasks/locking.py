"""Task Store 的进程内与跨进程事务锁。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from filelock import FileLock, Timeout

from coding_agent.tasks.errors import (
    TaskStoreBusyError,
    TaskStoreLockError,
)

DEFAULT_TASK_LOCK_TIMEOUT_SECONDS = 5.0
MAX_TASK_LOCK_TIMEOUT_SECONDS = 60.0
TASK_TRANSACTION_LOCK_FILENAME = (
    ".transaction.lock"
)


def validate_task_lock_timeout(
    timeout_seconds: object,
) -> float:
    """验证任务存储锁等待时间。"""

    if (
        not isinstance(
            timeout_seconds,
            int | float,
        )
        or isinstance(timeout_seconds, bool)
    ):
        raise TypeError(
            "任务锁 timeout_seconds 必须是数字"
        )

    normalized = float(timeout_seconds)

    if not (
        0.01
        <= normalized
        <= MAX_TASK_LOCK_TIMEOUT_SECONDS
    ):
        raise ValueError(
            "任务锁 timeout_seconds 必须位于 "
            f"0.01 到 "
            f"{MAX_TASK_LOCK_TIMEOUT_SECONDS} "
            "秒之间"
        )

    return normalized


class TaskStoreTransactionLock:
    """
    同时提供进程内和跨进程互斥。

    RLock：
        保护同一个 Python 进程中的多个线程。

    FileLock：
        保护使用同一个 Task Store 目录的多个进程。
    """

    def __init__(
        self,
        *,
        root: Path,
        timeout_seconds: float = (
            DEFAULT_TASK_LOCK_TIMEOUT_SECONDS
        ),
    ) -> None:
        """创建惰性 Task Store 事务锁。"""

        if not isinstance(root, Path):
            raise TypeError(
                "Task Store root 必须是 Path"
            )

        self._root = root.resolve()
        self._timeout_seconds = (
            validate_task_lock_timeout(
                timeout_seconds
            )
        )

        # 每个实例独立的线程锁。
        self._thread_lock = RLock()

        # 不在这里创建目录或锁文件，
        # 保持现有 Task Store 的惰性语义。
        self._lock_path = (
            self._root
            / TASK_TRANSACTION_LOCK_FILENAME
        )
        self._file_lock = FileLock(
            str(self._lock_path)
        )

    @property
    def root(self) -> Path:
        """返回被保护的 Task Store 根目录。"""

        return self._root

    @property
    def lock_path(self) -> Path:
        """返回跨进程锁文件路径。"""

        return self._lock_path

    def _ensure_root(self) -> None:
        """创建并验证锁目录。"""

        try:
            self._root.mkdir(
                parents=True,
                exist_ok=True,
            )
        except OSError as error:
            raise TaskStoreLockError(
                "无法创建任务存储锁目录："
                f"{self._root}"
            ) from error

        if not self._root.is_dir():
            raise TaskStoreLockError(
                "任务存储锁根路径不是目录："
                f"{self._root}"
            )

        # 不允许预先使用符号链接把锁文件
        # 重定向到任务目录之外。
        if self._lock_path.is_symlink():
            raise TaskStoreLockError(
                "任务事务锁文件不能是符号链接："
                f"{self._lock_path}"
            )

    @contextmanager
    def acquire(self) -> Iterator[None]:
        """
        取得事务锁，并在 finally 中可靠释放。

        调用方必须把完整的读、校验和写入逻辑
        放在这个上下文管理器内部。
        """

        with self._thread_lock:
            self._ensure_root()

            try:
                self._file_lock.acquire(
                    timeout=(
                        self._timeout_seconds
                    )
                )
            except Timeout as error:
                raise TaskStoreBusyError(
                    "任务存储当前正被其他执行路径"
                    "修改，取得事务锁超时"
                ) from error
            except OSError as error:
                raise TaskStoreLockError(
                    "无法取得任务存储事务锁："
                    f"{self._lock_path}"
                ) from error

            try:
                yield
            finally:
                try:
                    self._file_lock.release()
                except OSError as error:
                    raise TaskStoreLockError(
                        "无法释放任务存储事务锁："
                        f"{self._lock_path}"
                    ) from error