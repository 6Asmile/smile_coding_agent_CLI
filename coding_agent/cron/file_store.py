"""基于独立 JSON 文件的 Cron Job 持久化存储。"""

from __future__ import annotations

import json
import os
import secrets
from datetime import datetime
from pathlib import Path
from threading import RLock

from coding_agent.cron.errors import (
    CronJobNotFoundError,
    CronJobRevisionConflictError,
    CronValidationError,
)
from coding_agent.cron.models import (
    CronJob,
    validate_cron_job_id,
)


class FileCronStore:
    """
    把每条 durable Cron Job 保存成独立 JSON 文件。

    存储目录结构：

    .cron/
    ├── cron_1234abcd.json
    └── cron_5678efab.json

    一条计划对应一个文件，
    避免更新单个计划时重写全部计划。
    """

    def __init__(self, root: Path) -> None:
        """创建文件 Store，但不立即创建目录。"""

        if not isinstance(root, Path):
            raise TypeError(
                "Cron Store root 必须是 Path"
            )

        self._root = root.resolve()

        # 当前阶段的 RLock 只保护单进程内多线程访问。
        #
        # 它不能解决多个 Python 进程同时修改同一文件的问题。
        # 后续迁移 PostgreSQL 时，会改用数据库事务和行锁。
        self._lock = RLock()

    @property
    def root(self) -> Path:
        """返回已经规范化的 Store 根目录。"""

        return self._root

    def _ensure_root(self) -> None:
        """按需创建存储目录，并验证它确实是目录。"""

        try:
            self._root.mkdir(
                parents=True,
                exist_ok=True,
            )
        except FileExistsError as error:
            raise CronValidationError(
                "Cron Store 根路径不是目录："
                f"{self._root}"
            ) from error

        if not self._root.is_dir():
            raise CronValidationError(
                "Cron Store 根路径不是目录："
                f"{self._root}"
            )

    def _path_for(
        self,
        job_id: object,
    ) -> Path:
        """根据合法 Cron Job ID 计算安全文件路径。"""

        normalized_id = validate_cron_job_id(
            job_id
        )

        path = (
            self._root
            / f"{normalized_id}.json"
        ).resolve()

        if not path.is_relative_to(self._root):
            raise CronValidationError(
                "Cron Job 文件路径越界："
                f"{normalized_id}"
            )

        return path

    @staticmethod
    def _serialize(job: CronJob) -> str:
        """把 CronJob 转成稳定 UTF-8 JSON 文本。"""

        return (
            json.dumps(
                job.to_dict(),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )

    @staticmethod
    def _require_durable(
        job: CronJob,
    ) -> None:
        """FileCronStore 只能保存 durable 计划。"""

        if not isinstance(job, CronJob):
            raise TypeError(
                "job 必须是 CronJob"
            )

        if not job.durable:
            raise CronValidationError(
                "FileCronStore 不能保存 "
                "durable=false 的会话级计划"
            )

    def create(
        self,
        *,
        expression: str,
        prompt: str,
        timezone: str,
        now: datetime,
        recurring: bool = True,
    ) -> CronJob:
        """
        创建并持久化一条 durable Cron Job。

        使用排他创建模式 x，
        防止随机 ID 碰撞时覆盖已有文件。
        """

        with self._lock:
            self._ensure_root()

            for _ in range(100):
                job = CronJob.create(
                    job_id=(
                        "cron_"
                        f"{secrets.token_hex(4)}"
                    ),
                    expression=expression,
                    prompt=prompt,
                    timezone=timezone,
                    now=now,
                    recurring=recurring,
                    durable=True,
                )

                path = self._path_for(job.job_id)

                try:
                    with path.open(
                        "x",
                        encoding="utf-8",
                        newline="\n",
                    ) as handle:
                        handle.write(
                            self._serialize(job)
                        )

                        # flush() 把 Python 缓冲区推给操作系统；
                        # fsync() 再要求操作系统把数据同步到磁盘。
                        handle.flush()
                        os.fsync(handle.fileno())

                except FileExistsError:
                    # 极低概率的随机 ID 碰撞。
                    # 不覆盖旧记录，重新分配 ID。
                    continue

                return job

        raise RuntimeError(
            "连续 100 次都未能分配唯一 "
            "Cron Job ID"
        )

    def load(
        self,
        job_id: object,
    ) -> CronJob:
        """读取并严格校验一条 Cron Job。"""

        normalized_id = validate_cron_job_id(
            job_id
        )
        path = self._path_for(normalized_id)

        try:
            raw_text = path.read_text(
                encoding="utf-8"
            )
        except FileNotFoundError as error:
            raise CronJobNotFoundError(
                f"Cron Job 不存在：{normalized_id}"
            ) from error

        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as error:
            raise CronValidationError(
                "Cron Job 文件不是合法 JSON："
                f"{path.name}"
            ) from error

        job = CronJob.from_dict(payload)

        # 文件名和文件内容必须指向同一条记录，
        # 防止复制、重命名或损坏文件造成身份错乱。
        if job.job_id != normalized_id:
            raise CronValidationError(
                "Cron Job 文件名与记录 ID 不一致："
                f"{path.name}"
            )

        if not job.durable:
            raise CronValidationError(
                "持久化文件中不能包含 "
                "durable=false 的会话级计划"
            )

        return job

    def exists(
        self,
        job_id: object,
    ) -> bool:
        """判断合法 ID 对应的 Cron Job 文件是否存在。"""

        return self._path_for(job_id).is_file()

    def list_all(self) -> list[CronJob]:
        """按照稳定的 Cron Job ID 顺序加载全部计划。"""

        if not self._root.exists():
            return []

        if not self._root.is_dir():
            raise CronValidationError(
                "Cron Store 根路径不是目录："
                f"{self._root}"
            )

        jobs: list[CronJob] = []

        for path in sorted(
            self._root.glob("cron_*.json")
        ):
            jobs.append(
                self.load(path.stem)
            )

        return jobs

    def replace(
        self,
        job: CronJob,
        *,
        expected_revision: int,
    ) -> None:
        """
        使用 revision 检查原子替换 Cron Job。

        调用方只能用 revision=N 的旧状态，
        写入 revision=N+1 的新状态。
        """

        self._require_durable(job)

        if (
            not isinstance(expected_revision, int)
            or isinstance(expected_revision, bool)
            or expected_revision < 1
        ):
            raise CronValidationError(
                "expected_revision 必须是 "
                "大于等于 1 的整数"
            )

        with self._lock:
            current = self.load(job.job_id)

            if current.revision != expected_revision:
                raise CronJobRevisionConflictError(
                    f"Cron Job {job.job_id} "
                    "已经被更新："
                    f"期望 revision="
                    f"{expected_revision}，"
                    f"实际 revision="
                    f"{current.revision}"
                )

            if job.revision != expected_revision + 1:
                raise CronValidationError(
                    "替换后的 Cron Job revision "
                    "必须恰好增加 1"
                )

            if job.created_at != current.created_at:
                raise CronValidationError(
                    "Cron Job created_at "
                    "不允许被修改"
                )

            path = self._path_for(job.job_id)

            temporary_path = path.with_name(
                f".{path.name}."
                f"{secrets.token_hex(4)}.tmp"
            )

            try:
                with temporary_path.open(
                    "x",
                    encoding="utf-8",
                    newline="\n",
                ) as handle:
                    handle.write(
                        self._serialize(job)
                    )
                    handle.flush()
                    os.fsync(handle.fileno())

                # 同一文件系统内使用 os.replace，
                # 读者只会看到旧文件或完整新文件，
                # 不会看到写到一半的 JSON。
                os.replace(
                    temporary_path,
                    path,
                )

            finally:
                # replace 成功后临时文件已经不存在；
                # 失败时尽量清理残留文件。
                temporary_path.unlink(
                    missing_ok=True
                )

    def delete(
        self,
        job_id: object,
        *,
        expected_revision: int,
    ) -> CronJob:
        """
        使用 revision 检查删除 durable Cron Job。

        返回被删除前的最终状态，
        便于调用方记录审计信息。
        """

        normalized_id = validate_cron_job_id(
            job_id
        )

        if (
            not isinstance(expected_revision, int)
            or isinstance(expected_revision, bool)
            or expected_revision < 1
        ):
            raise CronValidationError(
                "expected_revision 必须是 "
                "大于等于 1 的整数"
            )

        with self._lock:
            current = self.load(normalized_id)

            if current.revision != expected_revision:
                raise CronJobRevisionConflictError(
                    f"Cron Job {normalized_id} "
                    "已经被更新："
                    f"期望 revision="
                    f"{expected_revision}，"
                    f"实际 revision="
                    f"{current.revision}"
                )

            path = self._path_for(normalized_id)

            try:
                path.unlink()
            except FileNotFoundError as error:
                # load() 与 unlink() 之间仍可能发生文件变化。
                # 当前 RLock 只能约束本进程线程，
                # 不能约束外部进程。
                raise CronJobNotFoundError(
                    f"Cron Job 不存在："
                    f"{normalized_id}"
                ) from error

            return current