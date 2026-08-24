"""Cron Job 的轮询、投递、恢复与确认编排。"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime
from threading import RLock

from coding_agent.cron.errors import (
    CronJobRevisionConflictError,
    CronValidationError,
)
from coding_agent.cron.file_store import (
    FileCronStore,
)
from coding_agent.cron.models import (
    CronJob,
    validate_aware_datetime,
    validate_cron_job_id,
)


@dataclass(frozen=True, slots=True)
class CronDelivery:
    """
    一次准备交给 Agent 主循环的 Cron 投递快照。

    Delivery 不是新的 CronJob，
    它只携带本次投递需要的稳定身份和内容。
    """

    job_id: str
    prompt: str
    scheduled_for: str
    durable: bool
    revision: int

    @classmethod
    def from_pending_job(
        cls,
        job: CronJob,
    ) -> CronDelivery:
        """从 pending CronJob 构造投递快照。"""

        if not isinstance(job, CronJob):
            raise TypeError(
                "job 必须是 CronJob"
            )

        if not job.pending_delivery:
            raise CronValidationError(
                "只有 pending Cron Job "
                "才能创建 CronDelivery"
            )

        if job.last_fired_at is None:
            raise CronValidationError(
                "pending Cron Job "
                "必须包含 last_fired_at"
            )

        return cls(
            job_id=job.job_id,
            prompt=job.prompt,
            scheduled_for=job.last_fired_at,
            durable=job.durable,
            revision=job.revision,
        )

    @property
    def delivery_key(
        self,
    ) -> tuple[str, int]:
        """
        返回本次投递的稳定去重键。

        同一个 job_id 的不同 revision
        表示不同的状态快照，不能互相混淆。
        """

        return (
            self.job_id,
            self.revision,
        )


class CronScheduler:
    """
    单进程 Cron 调度编排器。

    它负责：

    - 管理 durable 和 session-scoped 计划；
    - 查找到期计划；
    - 先持久化 pending，再排队；
    - 防止同一 revision 重复入队；
    - 投递失败后恢复队列；
    - 投递成功后 ACK 或删除单次计划。

    当前阶段不启动独立线程。
    Agent Harness 会显式调用 poll()。
    """

    def __init__(
        self,
        durable_store: FileCronStore,
    ) -> None:
        """创建 Scheduler。"""

        if not isinstance(
            durable_store,
            FileCronStore,
        ):
            raise TypeError(
                "durable_store 必须是 "
                "FileCronStore"
            )

        self._durable_store = durable_store

        # durable=false 的计划只保存在当前进程。
        self._session_jobs: dict[
            str,
            CronJob,
        ] = {}

        # 等待 Agent 主循环取走的投递。
        self._delivery_queue: list[
            CronDelivery
        ] = []

        # 同时包含“仍在队列”和“已取走但未 ACK”的投递键。
        #
        # take_pending() 后不能立刻删除，
        # 否则下一次 poll() 会把同一任务再次加入队列。
        self._tracked_deliveries: set[
            tuple[str, int]
        ] = set()

        self._lock = RLock()

    @property
    def durable_store(
        self,
    ) -> FileCronStore:
        """返回 durable Store。"""

        return self._durable_store

    @property
    def pending_delivery_count(
        self,
    ) -> int:
        """返回当前队列中等待取走的投递数。"""

        with self._lock:
            return len(self._delivery_queue)

    @property
    def tracked_delivery_count(
        self,
    ) -> int:
        """返回排队中或投递中尚未 ACK 的数量。"""

        with self._lock:
            return len(
                self._tracked_deliveries
            )

    def _allocate_session_job_id(
        self,
    ) -> str:
        """为会话级计划分配不与 durable 计划冲突的 ID。"""

        for _ in range(100):
            job_id = (
                "cron_"
                f"{secrets.token_hex(4)}"
            )

            if job_id in self._session_jobs:
                continue

            if self._durable_store.exists(job_id):
                continue

            return job_id

        raise RuntimeError(
            "连续 100 次都未能分配唯一 "
            "会话级 Cron Job ID"
        )

    def create_job(
        self,
        *,
        expression: str,
        prompt: str,
        timezone: str,
        now: datetime,
        recurring: bool = True,
        durable: bool = True,
    ) -> CronJob:
        """创建 durable 或 session-scoped 计划。"""

        validate_aware_datetime(
            now,
            field_name="now",
        )

        if not isinstance(durable, bool):
            raise TypeError(
                "durable 必须是 bool"
            )

        with self._lock:
            if durable:
                return self._durable_store.create(
                    expression=expression,
                    prompt=prompt,
                    timezone=timezone,
                    now=now,
                    recurring=recurring,
                )

            job = CronJob.create(
                job_id=(
                    self._allocate_session_job_id()
                ),
                expression=expression,
                prompt=prompt,
                timezone=timezone,
                now=now,
                recurring=recurring,
                durable=False,
            )
            self._session_jobs[job.job_id] = job

            return job

    def list_jobs(self) -> list[CronJob]:
        """稳定排序列出 durable 和会话级计划。"""

        with self._lock:
            jobs = [
                *self._durable_store.list_all(),
                *self._session_jobs.values(),
            ]

            return sorted(
                jobs,
                key=lambda item: item.job_id,
            )

    def get_job(
        self,
        job_id: object,
        *,
        durable: bool,
    ) -> CronJob:
        """根据存储类型读取一条 Cron Job。"""

        normalized_id = validate_cron_job_id(
            job_id
        )

        if not isinstance(durable, bool):
            raise TypeError(
                "durable 必须是 bool"
            )

        with self._lock:
            if durable:
                return self._durable_store.load(
                    normalized_id
                )

            try:
                return self._session_jobs[
                    normalized_id
                ]
            except KeyError as error:
                raise CronValidationError(
                    "会话级 Cron Job 不存在："
                    f"{normalized_id}"
                ) from error

    def _save_existing_job(
        self,
        job: CronJob,
        *,
        expected_revision: int,
    ) -> None:
        """根据存储类型保存一条已有计划。"""

        if job.durable:
            self._durable_store.replace(
                job,
                expected_revision=(
                    expected_revision
                ),
            )
            return

        current = self._session_jobs.get(
            job.job_id
        )

        if current is None:
            raise CronValidationError(
                "会话级 Cron Job 不存在："
                f"{job.job_id}"
            )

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

        self._session_jobs[
            job.job_id
        ] = job

    def _enqueue_pending_job(
        self,
        job: CronJob,
    ) -> None:
        """把 pending CronJob 幂等地加入投递队列。"""

        delivery = (
            CronDelivery.from_pending_job(job)
        )
        key = delivery.delivery_key

        if key in self._tracked_deliveries:
            return

        self._delivery_queue.append(
            delivery
        )
        self._tracked_deliveries.add(key)

    def poll(
        self,
        *,
        moment: datetime,
    ) -> int:
        """
        扫描计划并把到期任务加入待投递队列。

        返回本次新加入队列的数量。
        """

        validate_aware_datetime(
            moment,
            field_name="moment",
        )

        with self._lock:
            before_count = len(
                self._delivery_queue
            )

            durable_jobs = (
                self._durable_store.list_all()
            )
            session_jobs = list(
                self._session_jobs.values()
            )

            for job in [
                *durable_jobs,
                *session_jobs,
            ]:
                if job.pending_delivery:
                    # 进程重启恢复后，
                    # pending 任务需要重新进入内存队列。
                    self._enqueue_pending_job(job)
                    continue

                if not job.is_due(moment):
                    continue

                pending_job = job.mark_due(
                    moment=moment
                )

                # 必须先保存 pending 状态，
                # 成功后才能产生内存投递。
                self._save_existing_job(
                    pending_job,
                    expected_revision=job.revision,
                )
                self._enqueue_pending_job(
                    pending_job
                )

            return (
                len(self._delivery_queue)
                - before_count
            )

    def take_pending(
        self,
    ) -> list[CronDelivery]:
        """
        取走当前等待投递的快照。

        tracked key 仍然保留，
        表示这些 Delivery 已进入处理中但尚未 ACK。
        """

        with self._lock:
            deliveries = list(
                self._delivery_queue
            )
            self._delivery_queue.clear()

            return deliveries

    def restore_pending(
        self,
        deliveries: list[CronDelivery],
    ) -> None:
        """
        Agent 轮次失败时把未确认投递恢复到队列。

        该方法不会生成新的 delivery key。
        """

        if not isinstance(deliveries, list):
            raise TypeError(
                "deliveries 必须是 list"
            )

        with self._lock:
            queued_keys = {
                delivery.delivery_key
                for delivery
                in self._delivery_queue
            }

            for delivery in deliveries:
                if not isinstance(
                    delivery,
                    CronDelivery,
                ):
                    raise TypeError(
                        "deliveries 中的元素必须是 "
                        "CronDelivery"
                    )

                key = delivery.delivery_key

                if (
                    key
                    not in self._tracked_deliveries
                ):
                    raise CronValidationError(
                        "不能恢复未被当前 Scheduler "
                        "跟踪的 CronDelivery"
                    )

                if key in queued_keys:
                    continue

                self._delivery_queue.append(
                    delivery
                )
                queued_keys.add(key)

    def acknowledge(
        self,
        delivery: CronDelivery,
        *,
        moment: datetime,
    ) -> CronJob | None:
        """
        确认 Delivery 已经进入 Agent 主循环。

        周期计划返回下一状态；
        单次计划返回 None 并从 Store 删除。
        """

        if not isinstance(
            delivery,
            CronDelivery,
        ):
            raise TypeError(
                "delivery 必须是 CronDelivery"
            )

        validate_aware_datetime(
            moment,
            field_name="moment",
        )

        with self._lock:
            key = delivery.delivery_key

            if (
                key
                not in self._tracked_deliveries
            ):
                raise CronValidationError(
                    "CronDelivery 未被当前 "
                    "Scheduler 跟踪"
                )

            current = self.get_job(
                delivery.job_id,
                durable=delivery.durable,
            )

            if current.revision != delivery.revision:
                raise CronJobRevisionConflictError(
                    f"Cron Job {current.job_id} "
                    "投递 revision 已经过期："
                    f"delivery={delivery.revision}，"
                    f"current={current.revision}"
                )

            if not current.pending_delivery:
                raise CronValidationError(
                    "待确认 Cron Job "
                    "已经不处于 pending 状态"
                )

            # delivery_key 只负责高效去重，
            # 不能单独充当完整性校验。
            #
            # 这里从当前持久化状态重新构造标准快照，
            # 防止调用方保留相同 ID/revision，
            # 却篡改 prompt、触发时间等投递内容。
            expected_delivery = (
                CronDelivery.from_pending_job(
                    current
                )
            )

            if delivery != expected_delivery:
                raise CronValidationError(
                    "CronDelivery 与当前 Cron Job "
                    "状态不一致"
                )

            next_job = (
                current.acknowledge_delivery(
                    moment=moment
                )
            )

            if next_job is None:
                if current.durable:
                    self._durable_store.delete(
                        current.job_id,
                        expected_revision=(
                            current.revision
                        ),
                    )
                else:
                    del self._session_jobs[
                        current.job_id
                    ]

            else:
                self._save_existing_job(
                    next_job,
                    expected_revision=(
                        current.revision
                    ),
                )

            # 只有持久化更新或删除成功后，
            # 才允许忘记 tracked key。
            self._tracked_deliveries.remove(
                key
            )

            return next_job

    def cancel_job(
        self,
        job_id: object,
        *,
        durable: bool,
    ) -> CronJob:
        """取消并删除一条 Cron Job。"""

        normalized_id = validate_cron_job_id(
            job_id
        )

        if not isinstance(durable, bool):
            raise TypeError(
                "durable 必须是 bool"
            )

        with self._lock:
            current = self.get_job(
                normalized_id,
                durable=durable,
            )

            if durable:
                removed = (
                    self._durable_store.delete(
                        normalized_id,
                        expected_revision=(
                            current.revision
                        ),
                    )
                )
            else:
                removed = self._session_jobs.pop(
                    normalized_id
                )

            # 取消后清除排队或处理中但未 ACK 的快照。
            self._delivery_queue = [
                delivery
                for delivery
                in self._delivery_queue
                if delivery.job_id
                != normalized_id
            ]
            self._tracked_deliveries = {
                key
                for key
                in self._tracked_deliveries
                if key[0] != normalized_id
            }

            return removed
