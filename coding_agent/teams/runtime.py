"""持久 Teammate 的线程生命周期运行时。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import Event, RLock, Thread

from coding_agent.teams.errors import (
    TeamStateError,
)
from coding_agent.teams.registry import (
    MAX_TEAM_FAILURE_REASON_CHARS,
    TERMINAL_TEAMMATE_STATUSES,
    TeammateRecord,
    TeammateStatus,
    TeamRegistry,
)


@dataclass(frozen=True, slots=True)
class TeammateRuntimeContext:
    """
    Teammate 线程可以使用的最小运行上下文。

    Context 不直接暴露 Thread 对象，
    也不允许 worker 自己把状态修改为
    STOPPED 或 FAILED。
    """

    name: str
    _registry: TeamRegistry
    _stop_event: Event

    @property
    def stop_requested(self) -> bool:
        """判断 Lead 是否已经请求停止当前 Teammate。"""

        return self._stop_event.is_set()

    @property
    def status(self) -> TeammateStatus:
        """返回当前 Registry 状态快照，供 Worker 做协议分支判断。"""

        return self._registry.get(self.name).status

    def wait_for_stop(
        self,
        timeout_seconds: float,
    ) -> bool:
        """
        等待停止信号或等待超时。

        返回 True 表示已经收到停止请求；
        返回 False 表示只是等待超时，
        worker 可以继续执行下一轮循环。
        """

        if (
            not isinstance(
                timeout_seconds,
                int | float,
            )
            or isinstance(
                timeout_seconds,
                bool,
            )
        ):
            raise TypeError(
                "timeout_seconds 必须是数字"
            )

        normalized_timeout = float(
            timeout_seconds
        )

        if normalized_timeout < 0:
            raise ValueError(
                "timeout_seconds 不能小于 0"
            )

        return self._stop_event.wait(
            normalized_timeout
        )

    def _transition_if_running(
        self,
        next_status: TeammateStatus,
    ) -> bool:
        """
        在尚未收到停止请求时修改工作状态。

        返回 False 表示停止流程已经开始，
        worker 不应继续执行新的工作。
        """

        if self.stop_requested:
            return False

        try:
            self._registry.transition(
                name=self.name,
                next_status=next_status,
            )
        except TeamStateError:
            # transition 与 request_stop 之间可能发生线程竞争。
            # 如果状态已经进入停止或终态，
            # 这不是 worker 自身的业务错误。
            current = self._registry.get(
                self.name
            )

            if (
                current.status
                is TeammateStatus.STOPPING
                or current.status
                in TERMINAL_TEAMMATE_STATUSES
            ):
                return False

            raise

        return True

    def mark_working(self) -> bool:
        """把当前 Teammate 标记为正在工作。"""

        return self._transition_if_running(
            TeammateStatus.WORKING
        )

    def mark_idle(self) -> bool:
        """把当前 Teammate 标记为空闲。"""

        return self._transition_if_running(
            TeammateStatus.IDLE
        )


# Worker 是注入到线程中的执行函数。
#
# 现在先使用普通 Python 函数，
# 下一阶段再把 Agent Loop 包装成 Worker。
TeammateWorker = Callable[
    [TeammateRuntimeContext],
    None,
]


@dataclass(slots=True)
class _TeammateHandle:
    """
    Harness 内部保存的线程句柄。

    该对象不进入 TeamRegistry，
    因为 Thread 和 Event 都属于进程内运行资源，
    不能作为领域状态持久化。
    """

    thread: Thread
    stop_event: Event
    started_event: Event


class TeammateRuntime:
    """
    管理多个持久 Teammate 线程。

    TeamRegistry 保存成员状态；
    TeammateRuntime 保存真实 Thread 和 Event。
    """

    def __init__(
        self,
        *,
        registry: TeamRegistry,
    ) -> None:
        if not isinstance(
            registry,
            TeamRegistry,
        ):
            raise TypeError(
                "registry 必须是 TeamRegistry"
            )

        self._registry = registry
        self._lock = RLock()
        self._handles: dict[
            str,
            _TeammateHandle,
        ] = {}

    @property
    def registry(self) -> TeamRegistry:
        """返回 Runtime 使用的状态注册表。"""

        return self._registry

    def spawn(
        self,
        *,
        name: str,
        role: str,
        prompt: str,
        worker: TeammateWorker,
    ) -> TeammateRecord:
        """
        注册并启动一个新的持久 Teammate。

        该方法只负责启动线程，
        不会等待 worker 完成全部工作。
        """

        if not callable(worker):
            raise TypeError(
                "worker 必须是可调用对象"
            )

        record = self._registry.register(
            name=name,
            role=role,
            prompt=prompt,
        )

        stop_event = Event()
        started_event = Event()

        thread = Thread(
            target=self._run_member,
            kwargs={
                "name": record.name,
                "worker": worker,
                "stop_event": stop_event,
                "started_event": started_event,
            },
            name=f"teammate-{record.name}",
            # 使用非 daemon 线程。
            #
            # 非 daemon 线程要求 Harness
            # 明确停止和回收 teammate，
            # 避免主进程退出时静默丢失任务状态。
            daemon=False,
        )

        handle = _TeammateHandle(
            thread=thread,
            stop_event=stop_event,
            started_event=started_event,
        )

        with self._lock:
            self._handles[
                record.name
            ] = handle

            try:
                thread.start()
            except RuntimeError as error:
                self._handles.pop(
                    record.name,
                    None,
                )

                self._registry.transition(
                    name=record.name,
                    next_status=(
                        TeammateStatus.FAILED
                    ),
                    failure_reason=(
                        "Teammate 线程启动失败："
                        f"{error}"
                    ),
                )

                raise TeamStateError(
                    "无法启动 Teammate 线程："
                    f"{record.name}"
                ) from error

        return record

    def _run_member(
        self,
        *,
        name: str,
        worker: TeammateWorker,
        stop_event: Event,
        started_event: Event,
    ) -> None:
        """
        在线程内部驱动一个 Teammate。

        worker 的普通返回代表正常退出；
        worker 抛出异常代表 teammate 失败。
        """

        context = TeammateRuntimeContext(
            name=name,
            _registry=self._registry,
            _stop_event=stop_event,
        )

        failure: Exception | None = None

        try:
            # 初始化也复用 Context 的停止优先转换。
            # request_stop() 可能在线程刚启动时
            # 抢先把 STARTING 改成 STOPPING；
            # 此时不能把正常停止误记为 FAILED。
            entered_runtime = (
                context.mark_idle()
            )

            # started_event 表示线程已经进入运行包装器，
            # 不代表它已经完成业务任务。
            started_event.set()

            if (
                entered_runtime
                and not stop_event.is_set()
            ):
                worker(context)

        except Exception as error:  # noqa: BLE001
            # worker 的业务异常不能让整个 Lead Agent 崩溃。
            # 这里是有意设置的线程隔离边界：
            # 所有普通 Exception 都转换为 FAILED 状态，
            # 但 KeyboardInterrupt、SystemExit 等
            # BaseException 仍然不会被吞掉。
            # 最终由 Registry 暴露 FAILED 状态。
            failure = error

        finally:
            # 即使初始化阶段异常，
            # 等待启动的 Lead 也必须被唤醒。
            started_event.set()

        self._finalize_member(
            name=name,
            failure=failure,
        )

    def _finalize_member(
        self,
        *,
        name: str,
        failure: Exception | None,
    ) -> None:
        """在线程退出前把 Registry 收敛到唯一终态。"""

        current = self._registry.get(name)

        if failure is not None:
            if (
                current.status
                not in TERMINAL_TEAMMATE_STATUSES
            ):
                reason = (
                    f"{type(failure).__name__}: "
                    f"{failure}"
                )

                self._registry.transition(
                    name=name,
                    next_status=(
                        TeammateStatus.FAILED
                    ),
                    failure_reason=reason[
                        :MAX_TEAM_FAILURE_REASON_CHARS
                    ],
                )

            return

        if (
            current.status
            in TERMINAL_TEAMMATE_STATUSES
        ):
            return

        if (
            current.status
            is not TeammateStatus.STOPPING
        ):
            self._registry.transition(
                name=name,
                next_status=(
                    TeammateStatus.STOPPING
                ),
            )

        self._registry.transition(
            name=name,
            next_status=(
                TeammateStatus.STOPPED
            ),
        )

    def wait_until_started(
        self,
        *,
        name: str,
        timeout_seconds: float = 2.0,
    ) -> TeammateRecord:
        """
        等待线程完成最小启动流程。

        该方法只等待线程进入运行包装器，
        不等待 teammate 完成工作。
        """

        if (
            not isinstance(
                timeout_seconds,
                int | float,
            )
            or isinstance(
                timeout_seconds,
                bool,
            )
        ):
            raise TypeError(
                "timeout_seconds 必须是数字"
            )

        normalized_timeout = float(
            timeout_seconds
        )

        if normalized_timeout < 0:
            raise ValueError(
                "timeout_seconds 不能小于 0"
            )

        with self._lock:
            try:
                handle = self._handles[
                    name
                ]
            except KeyError as error:
                raise TeamStateError(
                    "Teammate 没有运行句柄："
                    f"{name}"
                ) from error

        if not handle.started_event.wait(
            normalized_timeout
        ):
            raise TeamStateError(
                "等待 Teammate 启动超时："
                f"{name}"
            )

        return self._registry.get(name)

    def request_stop(
        self,
        *,
        name: str,
    ) -> TeammateRecord:
        """
        请求一个 Teammate 协作式停止。

        本方法不会阻塞等待线程退出；
        调用方随后应使用 join() 回收线程。
        """

        with self._lock:
            try:
                handle = self._handles[
                    name
                ]
            except KeyError as error:
                raise TeamStateError(
                    "Teammate 没有运行句柄："
                    f"{name}"
                ) from error

            # 先设置 Event，阻止 worker 开始新工作。
            handle.stop_event.set()

            current = self._registry.get(
                name
            )

            if (
                current.status
                in TERMINAL_TEAMMATE_STATUSES
            ):
                return current

            if (
                current.status
                is TeammateStatus.STOPPING
            ):
                return current

            try:
                return self._registry.transition(
                    name=name,
                    next_status=(
                        TeammateStatus.STOPPING
                    ),
                )
            except TeamStateError:
                # worker 可能在读取 current 后恰好完成，
                # 此时 STOPPED 是合法竞争结果，
                # 不能再尝试把它改回 STOPPING。
                latest = self._registry.get(
                    name
                )

                if (
                    latest.status
                    is TeammateStatus.STOPPING
                    or latest.status
                    in TERMINAL_TEAMMATE_STATUSES
                ):
                    return latest

                raise

    def join(
        self,
        *,
        name: str,
        timeout_seconds: float | None = None,
    ) -> bool:
        """
        等待 teammate 线程退出。

        返回 True 表示线程已经退出；
        返回 False 表示等待超时后线程仍然存活。
        """

        if timeout_seconds is not None:
            if (
                not isinstance(
                    timeout_seconds,
                    int | float,
                )
                or isinstance(
                    timeout_seconds,
                    bool,
                )
            ):
                raise TypeError(
                    "timeout_seconds 必须是数字或 None"
                )

            if float(timeout_seconds) < 0:
                raise ValueError(
                    "timeout_seconds 不能小于 0"
                )

        with self._lock:
            try:
                handle = self._handles[
                    name
                ]
            except KeyError as error:
                raise TeamStateError(
                    "Teammate 没有运行句柄："
                    f"{name}"
                ) from error

        handle.thread.join(
            None
            if timeout_seconds is None
            else float(timeout_seconds)
        )

        return not handle.thread.is_alive()

    def is_alive(
        self,
        *,
        name: str,
    ) -> bool:
        """判断指定 teammate 的线程是否仍然存活。"""

        with self._lock:
            try:
                handle = self._handles[
                    name
                ]
            except KeyError as error:
                raise TeamStateError(
                    "Teammate 没有运行句柄："
                    f"{name}"
                ) from error

        return handle.thread.is_alive()
