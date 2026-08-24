"""暴露给模型工具层的 Cron 操作适配器。"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from coding_agent.cron.models import (
    CronJob,
    utc_now,
)
from coding_agent.cron.scheduler import (
    CronScheduler,
)

# 时钟作为依赖注入，而不是在每个方法中直接调用 datetime.now()。
#
# 生产运行时使用 utc_now；
# 单元测试可以注入固定时间，避免测试结果依赖真实系统时钟。
Clock = Callable[[], datetime]


@dataclass(frozen=True, slots=True)
class CronToolAdapter:
    """
    将模型工具参数转换成 CronScheduler 领域操作。

    Adapter 只负责：

    - 读取模型传入的字典参数；
    - 调用 CronScheduler；
    - 把领域对象格式化成稳定 JSON。

    它不负责：

    - 判断任务是否到期；
    - 启动调度线程；
    - 调用模型；
    - 执行定时任务本身。
    """

    scheduler: CronScheduler
    clock: Clock = utc_now

    def __post_init__(self) -> None:
        """校验 Harness 注入的运行时依赖。"""

        if not isinstance(
            self.scheduler,
            CronScheduler,
        ):
            raise TypeError(
                "scheduler 必须是 CronScheduler"
            )

        if not callable(self.clock):
            raise TypeError(
                "clock 必须是可调用对象"
            )

    @staticmethod
    def _job_payload(
        job: CronJob,
    ) -> dict[str, Any]:
        """
        构造适合返回给模型的任务摘要。

        不直接返回全部持久化 JSON，
        避免把 schema_version 等内部实现细节
        暴露为模型必须依赖的公共协议。
        """

        return {
            "id": job.job_id,
            "cron": str(job.expression),
            "prompt": job.prompt,
            "timezone": job.timezone,
            "recurring": job.recurring,
            "durable": job.durable,
            "pending_delivery": (
                job.pending_delivery
            ),
            "next_run_at": job.next_run_at,
            "last_fired_at": (
                job.last_fired_at
            ),
            "revision": job.revision,
        }

    @staticmethod
    def _render(
        payload: dict[str, Any],
    ) -> str:
        """返回稳定、可读的 UTF-8 JSON 文本。"""

        return json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    def schedule(
        self,
        tool_input: dict[str, Any],
    ) -> str:
        """根据模型工具参数创建 Cron Job。"""

        if not isinstance(tool_input, dict):
            raise TypeError(
                "tool_input 必须是字典"
            )

        # now 只能来自 Harness 注入的时钟，
        # 不能允许模型自行提交或伪造服务器当前时间。
        job = self.scheduler.create_job(
            expression=tool_input["cron"],
            prompt=tool_input["prompt"],
            timezone=tool_input.get(
                "timezone",
                "Asia/Shanghai",
            ),
            recurring=tool_input.get(
                "recurring",
                True,
            ),
            durable=tool_input.get(
                "durable",
                True,
            ),
            now=self.clock(),
        )

        return self._render(
            {
                "status": "scheduled",
                "job": self._job_payload(job),
            }
        )

    def list_jobs(
        self,
        tool_input: dict[str, Any],
    ) -> str:
        """列出当前可见的 durable 和 session Cron Job。"""

        if not isinstance(tool_input, dict):
            raise TypeError(
                "tool_input 必须是字典"
            )

        if tool_input:
            # JSON Schema 会禁止额外参数，
            # 这里仍保留内部调用边界的防御性校验。
            raise ValueError(
                "list_crons 不接受任何参数"
            )

        jobs = self.scheduler.list_jobs()

        return self._render(
            {
                "status": "ok",
                "count": len(jobs),
                "jobs": [
                    self._job_payload(job)
                    for job in jobs
                ],
            }
        )

    def cancel(
        self,
        tool_input: dict[str, Any],
    ) -> str:
        """根据 Job ID 取消一条 Cron Job。"""

        if not isinstance(tool_input, dict):
            raise TypeError(
                "tool_input 必须是字典"
            )

        job_id = tool_input["job_id"]

        # Cron Job ID 在 durable 和 session 空间中保持唯一。
        #
        # Tool 不要求模型额外记住任务的存储类型；
        # Adapter 根据 Store 判断应该从哪里删除。
        durable = (
            self.scheduler.durable_store.exists(
                job_id
            )
        )

        removed = self.scheduler.cancel_job(
            job_id,
            durable=durable,
        )

        return self._render(
            {
                "status": "cancelled",
                "job": self._job_payload(
                    removed
                ),
            }
        )