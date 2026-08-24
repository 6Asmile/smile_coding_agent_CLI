"""Cron 轮询线程、空闲投递和 Agent 独占执行编排。"""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import datetime
from threading import (
    Event,
    Lock,
    RLock,
    Thread,
)
from time import monotonic

from coding_agent.cron.models import (
    utc_now,
)
from coding_agent.cron.scheduler import (
    CronDelivery,
    CronScheduler,
)

# Cron 到期后启动一轮 Agent，并返回该轮最终回答。
AgentTurn = Callable[[str], str]

# Harness 的可信时钟。
Clock = Callable[[], datetime]

# Runtime 内部线程错误上报函数。
ErrorReporter = Callable[
    [
        str,
        Exception,
    ],
    None,
]


DEFAULT_CRON_POLL_INTERVAL_SECONDS = 1.0
DEFAULT_CRON_DELIVERY_INTERVAL_SECONDS = 0.2

MIN_RUNTIME_INTERVAL_SECONDS = 0.01
MAX_RUNTIME_INTERVAL_SECONDS = 60.0

DEFAULT_RUNTIME_STOP_TIMEOUT_SECONDS = 5.0


def default_error_reporter(
    source: str,
    error: Exception,
) -> None:
    """
    默认把 Runtime 错误输出到 stderr。

    Runtime 后台异常不能静默丢失，
    但单次任务异常也不能直接杀死整个轮询线程。
    """

    print(
        "[Cron Runtime Error] "
        f"source={source} "
        f"error={type(error).__name__}: "
        f"{error}",
        file=sys.stderr,
    )


def validate_runtime_interval(
    value: object,
    *,
    field_name: str,
) -> float:
    """验证轮询或投递间隔。"""

    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
    ):
        raise TypeError(
            f"{field_name} 必须是数字"
        )

    normalized = float(value)

    if not (
        MIN_RUNTIME_INTERVAL_SECONDS
        <= normalized
        <= MAX_RUNTIME_INTERVAL_SECONDS
    ):
        raise ValueError(
            f"{field_name} 必须位于 "
            f"{MIN_RUNTIME_INTERVAL_SECONDS} 到 "
            f"{MAX_RUNTIME_INTERVAL_SECONDS} 秒之间"
        )

    return normalized


def format_scheduled_prompt(
    delivery: CronDelivery,
) -> str:
    """
    把 CronDelivery 转成新的 Agent 用户消息。

    scheduled_for、job_id 等字段来自 Harness，
    不允许由模型自行构造。
    """

    if not isinstance(
        delivery,
        CronDelivery,
    ):
        raise TypeError(
            "delivery 必须是 CronDelivery"
        )

    return (
        "<scheduled_task>\n"
        f"job_id: {delivery.job_id}\n"
        f"scheduled_for: "
        f"{delivery.scheduled_for}\n"
        f"durable: "
        f"{str(delivery.durable).lower()}\n"
        f"revision: {delivery.revision}\n"
        "</scheduled_task>\n\n"
        f"{delivery.prompt}"
    )


class CronRuntime:
    """
    驱动 CronScheduler 的长期运行 Harness。

    Runtime 负责：

    - 周期调用 Scheduler.poll()；
    - 等待 Agent 空闲；
    - 将 CronDelivery 转成新的用户轮次；
    - 成功后 ACK；
    - 异常后 restore；
    - 管理线程启动和停止。

    Runtime 不负责：

    - 解析 Cron 表达式；
    - 持久化 CronJob；
    - 直接调用模型 SDK；
    - 决定具体工具权限。
    """

    def __init__(
        self,
        *,
        scheduler: CronScheduler,
        scheduled_turn: AgentTurn,
        clock: Clock = utc_now,
        error_reporter: (
            ErrorReporter
        ) = default_error_reporter,
        poll_interval_seconds: float = (
            DEFAULT_CRON_POLL_INTERVAL_SECONDS
        ),
        delivery_interval_seconds: float = (
            DEFAULT_CRON_DELIVERY_INTERVAL_SECONDS
        ),
    ) -> None:
        """创建尚未启动线程的 Cron Runtime。"""

        if not isinstance(
            scheduler,
            CronScheduler,
        ):
            raise TypeError(
                "scheduler 必须是 CronScheduler"
            )

        if not callable(scheduled_turn):
            raise TypeError(
                "scheduled_turn 必须是可调用对象"
            )

        if not callable(clock):
            raise TypeError(
                "clock 必须是可调用对象"
            )

        if not callable(error_reporter):
            raise TypeError(
                "error_reporter 必须是可调用对象"
            )

        self._scheduler = scheduler
        self._scheduled_turn = (
            scheduled_turn
        )
        self._clock = clock
        self._error_reporter = (
            error_reporter
        )

        self._poll_interval_seconds = (
            validate_runtime_interval(
                poll_interval_seconds,
                field_name=(
                    "poll_interval_seconds"
                ),
            )
        )
        self._delivery_interval_seconds = (
            validate_runtime_interval(
                delivery_interval_seconds,
                field_name=(
                    "delivery_interval_seconds"
                ),
            )
        )

        # 用户主动提交的任务和 Cron 触发的任务
        # 必须互斥运行，避免同时修改同一个会话状态。
        self._agent_lock = Lock()

        # 保护线程启动、停止和引用状态。
        self._lifecycle_lock = RLock()

        self._stop_event = Event()

        self._poll_thread: Thread | None = (
            None
        )
        self._delivery_thread: (
            Thread | None
        ) = None

    @property
    def scheduler(self) -> CronScheduler:
        """返回 Runtime 使用的 Scheduler。"""

        return self._scheduler

    @property
    def is_running(self) -> bool:
        """判断两个 Runtime 线程是否都在运行。"""

        with self._lifecycle_lock:
            return (
                self._poll_thread is not None
                and self._poll_thread.is_alive()
                and self._delivery_thread
                is not None
                and self._delivery_thread.is_alive()
            )

    def run_user_turn(
        self,
        turn: AgentTurn,
        prompt: str,
    ) -> str:
        """
        在 Agent 独占锁内运行用户主动提交的任务。

        Cron 队列处理线程只有获取相同锁后
        才能开始 scheduled turn。
        """

        if not callable(turn):
            raise TypeError(
                "turn 必须是可调用对象"
            )

        if not isinstance(prompt, str):
            raise TypeError(
                "prompt 必须是字符串"
            )

        normalized_prompt = prompt.strip()

        if not normalized_prompt:
            raise ValueError(
                "prompt 不能为空"
            )

        with self._agent_lock:
            return turn(normalized_prompt)

    def poll_once(self) -> int:
        """
        执行一次确定性的到期扫描。

        该方法不创建线程，便于单元测试直接调用。
        """

        return self._scheduler.poll(
            moment=self._clock()
        )

    def deliver_once(self) -> int:
        """
        在 Agent 空闲时投递当前队列中的任务。

        返回本次成功 ACK 的 Delivery 数量。
        如果 Agent 正忙，立即返回 0。
        """

        if (
            self._scheduler
            .pending_delivery_count
            == 0
        ):
            return 0

        # 非阻塞获取：
        #
        # Cron 线程不能因为用户任务运行较久，
        # 长时间阻塞在锁等待上。
        if not self._agent_lock.acquire(
            blocking=False
        ):
            return 0

        try:
            deliveries = (
                self._scheduler.take_pending()
            )

            acknowledged_count = 0

            for index, delivery in enumerate(
                deliveries
            ):
                try:
                    scheduled_prompt = (
                        format_scheduled_prompt(
                            delivery
                        )
                    )

                    # 只有 Runtime 持有的可信回调
                    # 可以启动 scheduled Agent turn。
                    self._scheduled_turn(
                        scheduled_prompt
                    )

                    # Agent 正常返回后再确认投递。
                    #
                    # 如果进程在 Agent 已执行、
                    # ACK 尚未落盘之间崩溃，
                    # 重启后可能重复投递，
                    # 这是 at-least-once 语义。
                    self._scheduler.acknowledge(
                        delivery,
                        moment=self._clock(),
                    )

                except Exception:
                    # 当前 Delivery 和后续尚未执行的
                    # Delivery 全部恢复。
                    #
                    # 已经在前面成功 ACK 的任务不会恢复，
                    # 防止同一个批次全部重放。
                    remaining = deliveries[
                        index:
                    ]

                    try:
                        self._scheduler.restore_pending(
                            remaining
                        )
                    except Exception as restore_error:
                        raise RuntimeError(
                            "Cron Delivery 执行失败，"
                            "且恢复待投递队列也失败"
                        ) from restore_error

                    raise

                acknowledged_count += 1

            return acknowledged_count

        finally:
            self._agent_lock.release()

    def _report_error(
        self,
        source: str,
        error: Exception,
    ) -> None:
        """
        上报后台异常。

        即使自定义 Reporter 自身失败，
        也不能让 Runtime 工作线程退出。
        """

        try:
            self._error_reporter(
                source,
                error,
            )
        # Reporter 是 Runtime 最外层观测边界；
        # 它不能因为第三方回调缺陷终止工作线程。
        except Exception as reporter_error:  # noqa: BLE001
            default_error_reporter(
                "error_reporter",
                reporter_error,
            )

    def _poll_loop(self) -> None:
        """轮询到期任务，直到 Runtime 停止。"""

        while not self._stop_event.is_set():
            try:
                self.poll_once()
            # 线程循环是 supervisor boundary，
            # 单次轮询错误必须被记录后继续服务。
            except Exception as error:  # noqa: BLE001
                self._report_error(
                    "poll",
                    error,
                )

            if self._stop_event.wait(
                self._poll_interval_seconds
            ):
                break

    def _delivery_loop(self) -> None:
        """尝试投递排队任务，直到 Runtime 停止。"""

        while not self._stop_event.is_set():
            try:
                self.deliver_once()
            # 与 poll loop 相同，单次投递失败不应
            # 永久杀死整个 Cron delivery worker。
            except Exception as error:  # noqa: BLE001
                self._report_error(
                    "delivery",
                    error,
                )

            if self._stop_event.wait(
                self._delivery_interval_seconds
            ):
                break

    def start(self) -> None:
        """
        启动轮询和投递线程。

        重复 start() 不会创建第二组线程。
        """

        with self._lifecycle_lock:
            if self.is_running:
                return

            self._stop_event.clear()

            self._poll_thread = Thread(
                target=self._poll_loop,
                name="cron-poller",
                daemon=True,
            )
            self._delivery_thread = Thread(
                target=self._delivery_loop,
                name="cron-delivery",
                daemon=True,
            )

            self._poll_thread.start()
            self._delivery_thread.start()

    def stop(
        self,
        *,
        timeout_seconds: float = (
            DEFAULT_RUNTIME_STOP_TIMEOUT_SECONDS
        ),
    ) -> None:
        """
        请求 Runtime 停止并等待两个线程退出。

        超时后抛出明确错误，
        不伪装成已经完全停止。
        """

        normalized_timeout = (
            validate_runtime_interval(
                timeout_seconds,
                field_name=(
                    "timeout_seconds"
                ),
            )
        )

        with self._lifecycle_lock:
            self._stop_event.set()

            threads = [
                thread
                for thread in (
                    self._poll_thread,
                    self._delivery_thread,
                )
                if thread is not None
            ]

            deadline = (
                monotonic()
                + normalized_timeout
            )

            for thread in threads:
                remaining = (
                    deadline
                    - monotonic()
                )

                if remaining <= 0:
                    break

                thread.join(
                    timeout=remaining
                )

            still_running = [
                thread.name
                for thread in threads
                if thread.is_alive()
            ]

            if still_running:
                names = ", ".join(
                    still_running
                )
                raise RuntimeError(
                    "Cron Runtime 停止超时："
                    f"{names}"
                )

            self._poll_thread = None
            self._delivery_thread = None
