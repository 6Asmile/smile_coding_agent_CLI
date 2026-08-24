"""线程安全的 Background Job 管理器。"""

from __future__ import annotations

import secrets
from collections import deque
from collections.abc import Callable
from threading import Condition, RLock, Thread

from coding_agent.background.models import (
    BackgroundJob,
    BackgroundJobStatus,
)
from coding_agent.background.runner import (
    BackgroundRunner,
    BackgroundRunResult,
)

# 允许测试注入固定 ID 生成器，
# 生产环境则默认使用安全随机 ID。
type BackgroundJobIdFactory = Callable[[], str]


def generate_background_job_id() -> str:
    """生成 bg_ 加八位小写十六进制字符的 Job ID。"""

    return f"bg_{secrets.token_hex(4)}"


class BackgroundManager:
    """
    管理后台 Job 的注册、执行和完成通知。

    当前实现使用：

    - 内存字典保存 Job 最新快照；
    - 后台线程等待同步 Runner；
    - deque 保存已经进入终态但尚未消费的通知；
    - RLock 保护所有共享可变状态。

    当前版本适用于单进程 Coding Agent。
    多进程和分布式执行将在后续引入 PostgreSQL、MQ
    和独立 Worker 时扩展。
    """

    def __init__(
        self,
        *,
        runner: BackgroundRunner,
        job_id_factory: BackgroundJobIdFactory | None = None,
    ) -> None:
        """创建 BackgroundManager。"""

        self._runner = runner

        self._job_id_factory = (
            job_id_factory
            if job_id_factory is not None
            else generate_background_job_id
        )

        # 保存每个 Job 的最新不可变快照。
        self._jobs: dict[str, BackgroundJob] = {}

        # 保存 Job 对应的后台线程，
        # 用于测试、收尾和等待执行完成。
        self._threads: dict[str, Thread] = {}

        # 只存储已经进入终态、等待通知主 Agent 的 Job ID。
        self._notification_job_ids: deque[str] = deque()

        # jobs、threads 和 notification deque
        # 属于同一组共享状态，使用同一把锁保护。
        self._lock = RLock()
        # Condition 复用同一把 RLock。
        #
        # 后台线程发布通知时调用 notify_all()；
        # Agent 结束收尾时可以阻塞等待，
        # 不需要反复 sleep + 查询。
        self._notification_available = Condition(
            self._lock
        )

    def submit(
        self,
        *,
        source_tool_call_id: str,
        agent_name: str,
        program: str,
        arguments: tuple[str, ...],
        timeout_seconds: int,
    ) -> BackgroundJob:
        """
        注册并启动一次后台命令执行。

        返回值通常是 RUNNING Job 快照。
        后台线程可能很快完成，但返回的快照仍然表示：
        Manager 已经成功接受本次执行请求。
        """

        with self._lock:
            job_id = self._allocate_job_id()

            running_job = BackgroundJob.start(
                job_id=job_id,
                source_tool_call_id=source_tool_call_id,
                agent_name=agent_name,
                program=program,
                arguments=arguments,
                timeout_seconds=timeout_seconds,
            )

            thread = Thread(
                target=self._run_job,
                args=(running_job,),
                name=f"background-{job_id}",
                # 当前阶段使用 daemon，防止异常退出时
                # 后台线程永久阻止教学程序结束。
                #
                # S11 收尾阶段仍然会实现显式 wait/shutdown，
                # 不能把 daemon 当成正常资源回收方案。
                daemon=True,
            )

            # 必须先注册 Job 和 Thread，再启动线程。
            #
            # 如果先 start()，线程可能在注册完成前执行结束，
            # 造成完成结果找不到原始 Job 的竞态条件。
            self._jobs[job_id] = running_job
            self._threads[job_id] = thread

        try:
            # 启动线程不需要继续持有 Manager 锁。
            thread.start()
        except Exception as error:  # noqa: BLE001
            # Thread.start() 自身失败时，也要留下可观测的失败终态。
            failed_job = running_job.fail(
                output="",
                exit_code=None,
                error=self._format_worker_error(error),
            )

            self._publish_terminal_job(failed_job)

            with self._lock:
                # 未成功启动的线程不能调用 join()，
                # 因此从线程注册表中移除。
                self._threads.pop(job_id, None)

            return failed_job

        return running_job

    def get(
        self,
        job_id: str,
    ) -> BackgroundJob | None:
        """读取指定 Job 的最新快照。"""

        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> tuple[BackgroundJob, ...]:
        """
        返回当前 Manager 中的全部 Job 快照。

        返回 tuple，避免调用方直接修改 Manager 内部容器。
        BackgroundJob 本身也是不可变对象，因此可以安全共享。
        """

        with self._lock:
            return tuple(self._jobs.values())

    def list_running_jobs(
        self,
    ) -> tuple[BackgroundJob, ...]:
        """返回仍然处于 RUNNING 状态的 Job。"""

        with self._lock:
            return tuple(
                job
                for job in self._jobs.values()
                if job.status == BackgroundJobStatus.RUNNING
            )

    @property
    def has_running_jobs(self) -> bool:
        """返回是否仍有后台 Job 处于 RUNNING。"""

        with self._lock:
            return any(
                job.status
                == BackgroundJobStatus.RUNNING
                for job in self._jobs.values()
            )

    def drain_notifications(
        self,
    ) -> tuple[BackgroundJob, ...]:
        """
        原子取走当前全部完成通知。

        该方法使用“取走”而不是“查看”语义：

        - 第一次调用返回尚未消费的终态 Job；
        - 第二次调用不会重复返回同一批 Job；
        - 后续新完成的 Job 仍然可以进入队列。

        这保证模型不会反复收到相同完成通知。
        """

        with self._lock:
            notifications: list[BackgroundJob] = []

            while self._notification_job_ids:
                job_id = self._notification_job_ids.popleft()
                job = self._jobs.get(job_id)

                if job is None:
                    # 理论上不应该发生；
                    # 防御性处理避免一条坏通知阻塞整个队列。
                    continue

                notifications.append(job)

            return tuple(notifications)

    def wait_for_notification(
        self,
        *,
        timeout_seconds: float | None = None,
    ) -> bool:
        """
        等待至少一条终态通知进入队列。

        返回值：

        - True：通知队列中已经存在至少一条通知；
        - False：等待超时，队列仍为空。

        该方法只负责等待，不会消费通知。
        真正消费仍由 drain_notifications() 完成。
        """

        if (
            timeout_seconds is not None
            and (
                not isinstance(
                    timeout_seconds,
                    int | float,
                )
                or isinstance(
                    timeout_seconds,
                    bool,
                )
                or timeout_seconds < 0
            )
        ):
            raise ValueError(
                "timeout_seconds 必须是大于等于 0 "
                "的数字或 None"
            )

        with self._notification_available:
            return self._notification_available.wait_for(
                predicate=lambda: bool(
                    self._notification_job_ids
                ),
                timeout=timeout_seconds,
            )

    def wait_for_job(
        self,
        job_id: str,
        *,
        timeout_seconds: float | None = None,
    ) -> BackgroundJob | None:
        """
        等待指定后台线程，随后返回最新 Job 快照。

        该方法主要用于：

        - 离线测试；
        - 程序退出前的显式收尾；
        - 调试单个后台 Job。

        正常 Agent Loop 不应在 submit() 后立刻调用它，
        否则“后台执行”会重新退化成同步阻塞。
        """

        if (
            timeout_seconds is not None
            and (
                not isinstance(timeout_seconds, int | float)
                or isinstance(timeout_seconds, bool)
                or timeout_seconds < 0
            )
        ):
            raise ValueError(
                "timeout_seconds 必须是大于等于 0 "
                "的数字或 None"
            )

        with self._lock:
            thread = self._threads.get(job_id)

        if thread is not None:
            thread.join(timeout=timeout_seconds)

        return self.get(job_id)

    def _allocate_job_id(self) -> str:
        """
        分配当前 Manager 中尚未使用的 Job ID。

        调用该方法时必须已经持有 self._lock。
        """

        # 正常随机 ID 几乎不会碰撞；
        # 设置上限是为了防止错误的测试 ID 工厂无限循环。
        for _ in range(100):
            job_id = self._job_id_factory()

            if job_id not in self._jobs:
                return job_id

        raise RuntimeError(
            "连续 100 次生成重复 Background Job ID"
        )

    def _run_job(
        self,
        running_job: BackgroundJob,
    ) -> None:
        """在线程中调用 Runner，并发布 Job 终态。"""

        try:
            result = self._runner.run(
                program=running_job.program,
                arguments=running_job.arguments,
                timeout_seconds=running_job.timeout_seconds,
            )

            terminal_job = self._convert_result_to_job(
                running_job=running_job,
                result=result,
            )
        except Exception as error:  # noqa: BLE001
            # Runner 抛出的未预期异常不能让线程静默死亡。
            #
            # 必须转换为 FAILED Job，使主 Agent 能收到失败通知。
            terminal_job = running_job.fail(
                output="",
                exit_code=None,
                error=self._format_worker_error(error),
            )

        self._publish_terminal_job(terminal_job)
        # Job 最新终态已经保存在 _jobs 中，
        # 完成通知也已经进入队列。
        #
        # 不再长期保存已经结束的 Thread 对象，
        # 避免大量后台任务执行后线程注册表持续增长。
        with self._lock:
            self._threads.pop(
                running_job.job_id,
                None,
            )

    @staticmethod
    def _convert_result_to_job(
        *,
        running_job: BackgroundJob,
        result: BackgroundRunResult,
    ) -> BackgroundJob:
        """把 Runner 结果转换成领域模型终态。"""

        if not isinstance(result, BackgroundRunResult):
            raise TypeError(
                "BackgroundRunner.run() 必须返回 "
                "BackgroundRunResult"
            )

        if result.timed_out:
            return running_job.time_out(
                output=result.output,
                error=(
                    result.error
                    if result.error is not None
                    else "后台命令执行超时"
                ),
            )

        if result.error is not None:
            return running_job.fail(
                output=result.output,
                exit_code=None,
                error=result.error,
            )

        if result.exit_code == 0:
            return running_job.complete(
                output=result.output,
            )

        return running_job.fail(
            output=result.output,
            exit_code=result.exit_code,
        )

    def _publish_terminal_job(
        self,
        terminal_job: BackgroundJob,
    ) -> None:
        """
        原子更新 Job 终态并写入一次完成通知。

        通过检查当前状态，避免异常情况下对同一个 Job
        重复发布多个终态通知。
        """

        if not terminal_job.is_terminal:
            raise ValueError(
                "只能发布已经进入终态的 Background Job"
            )

        with self._lock:
            current_job = self._jobs.get(
                terminal_job.job_id
            )

            if current_job is None:
                raise KeyError(
                    f"后台 Job 不存在："
                    f"{terminal_job.job_id}"
                )

            if current_job.is_terminal:
                # 已经发布过终态，直接忽略重复结果。
                return

            self._jobs[terminal_job.job_id] = terminal_job
            self._notification_job_ids.append(
                terminal_job.job_id
            )
            # 当前代码仍在持有 Condition 使用的同一把 RLock，
            # 因此可以安全唤醒所有等待通知的线程。
            self._notification_available.notify_all()

    @staticmethod
    def _format_worker_error(
        error: Exception,
    ) -> str:
        """把 Worker 异常转换为稳定、非空的错误文本。"""

        detail = str(error).strip()

        if detail:
            return (
                f"{type(error).__name__}: {detail}"
            )

        return type(error).__name__
