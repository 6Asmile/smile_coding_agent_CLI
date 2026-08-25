"""持久 Teammate 线程生命周期测试。"""

from __future__ import annotations

from threading import Event, current_thread

import pytest

from coding_agent.teams.registry import (
    TeammateStatus,
    TeamRegistry,
)
from coding_agent.teams.runtime import (
    TeammateRuntime,
    TeammateRuntimeContext,
)


def spawn_waiting_teammate(
    runtime: TeammateRuntime,
    *,
    name: str,
) -> None:
    """启动一个只等待协作式停止信号的队友。"""

    def worker(context: TeammateRuntimeContext) -> None:
        while not context.wait_for_stop(0.01):
            pass

    runtime.spawn(
        name=name,
        role="测试队友",
        prompt="等待停止信号",
        worker=worker,
    )
    runtime.wait_until_started(name=name)


def test_teammate_uses_cooperative_stop_and_non_daemon_thread() -> None:
    """停止信号应由 worker 主动观察，线程不能依赖 daemon 强杀。"""

    registry = TeamRegistry()
    runtime = TeammateRuntime(registry=registry)
    entered = Event()
    observed_daemon: list[bool] = []

    def worker(context: TeammateRuntimeContext) -> None:
        observed_daemon.append(current_thread().daemon)
        assert context.mark_working()
        entered.set()
        while not context.wait_for_stop(0.01):
            pass

    runtime.spawn(
        name="worker-1",
        role="实现功能",
        prompt="等待任务",
        worker=worker,
    )
    runtime.wait_until_started(name="worker-1")
    assert entered.wait(1.0)
    assert registry.get("worker-1").status is TeammateStatus.WORKING

    stopping = runtime.request_stop(name="worker-1")

    assert stopping.status in {
        TeammateStatus.STOPPING,
        TeammateStatus.STOPPED,
    }
    assert runtime.join(name="worker-1", timeout_seconds=1.0)
    assert registry.get("worker-1").status is TeammateStatus.STOPPED
    assert observed_daemon == [False]


def test_worker_can_switch_between_working_and_idle() -> None:
    """worker 可以显式报告 WORKING 与 IDLE，而不能伪造终态。"""

    registry = TeamRegistry()
    runtime = TeammateRuntime(registry=registry)
    working = Event()
    allow_idle = Event()
    idle = Event()

    def worker(context: TeammateRuntimeContext) -> None:
        assert context.mark_working()
        working.set()
        assert allow_idle.wait(1.0)
        assert context.mark_idle()
        idle.set()
        while not context.wait_for_stop(0.01):
            pass

    runtime.spawn(
        name="worker-1",
        role="状态测试",
        prompt="切换工作状态",
        worker=worker,
    )
    assert working.wait(1.0)
    assert registry.get("worker-1").status is TeammateStatus.WORKING

    allow_idle.set()
    assert idle.wait(1.0)
    assert registry.get("worker-1").status is TeammateStatus.IDLE

    runtime.request_stop(name="worker-1")
    assert runtime.join(name="worker-1", timeout_seconds=1.0)


def test_worker_failure_is_isolated_from_other_teammates() -> None:
    """一个 worker 的普通异常不能终止同 Team 的其他线程。"""

    registry = TeamRegistry()
    runtime = TeammateRuntime(registry=registry)

    def broken_worker(context: TeammateRuntimeContext) -> None:
        del context
        raise RuntimeError("模拟 worker 失败")

    runtime.spawn(
        name="broken-worker",
        role="失败测试",
        prompt="抛出异常",
        worker=broken_worker,
    )
    spawn_waiting_teammate(runtime, name="healthy-worker")

    assert runtime.join(name="broken-worker", timeout_seconds=1.0)
    failed = registry.get("broken-worker")

    assert failed.status is TeammateStatus.FAILED
    assert failed.failure_reason == "RuntimeError: 模拟 worker 失败"
    assert runtime.is_alive(name="healthy-worker")
    assert registry.get("healthy-worker").status is TeammateStatus.IDLE

    runtime.request_stop(name="healthy-worker")
    assert runtime.join(name="healthy-worker", timeout_seconds=1.0)


def test_join_reports_timeout_without_killing_worker() -> None:
    """join 超时只报告线程仍存活，不能偷偷终止它。"""

    registry = TeamRegistry()
    runtime = TeammateRuntime(registry=registry)
    release = Event()

    def worker(context: TeammateRuntimeContext) -> None:
        del context
        release.wait(1.0)

    runtime.spawn(
        name="worker-1",
        role="超时测试",
        prompt="等待测试释放",
        worker=worker,
    )
    runtime.wait_until_started(name="worker-1")

    assert not runtime.join(name="worker-1", timeout_seconds=0.01)
    assert runtime.is_alive(name="worker-1")

    release.set()
    assert runtime.join(name="worker-1", timeout_seconds=1.0)
    assert registry.get("worker-1").status is TeammateStatus.STOPPED


def test_immediate_and_repeated_stop_is_race_safe() -> None:
    """启动后立即停止不能出现 STOPPED 退回 STOPPING 的竞态。"""

    registry = TeamRegistry()
    runtime = TeammateRuntime(registry=registry)

    def worker(context: TeammateRuntimeContext) -> None:
        while not context.wait_for_stop(0.01):
            pass

    for index in range(30):
        name = f"worker-{index}"
        runtime.spawn(
            name=name,
            role="立即停止测试",
            prompt="等待停止",
            worker=worker,
        )

        # 有意不调用 wait_until_started()，
        # 覆盖 STARTING 与线程初始化之间的真实竞争。
        runtime.request_stop(name=name)
        runtime.request_stop(name=name)

        assert runtime.join(name=name, timeout_seconds=1.0)
        assert registry.get(name).status is TeammateStatus.STOPPED


@pytest.mark.parametrize("timeout", [True, "1", -0.1])
def test_wait_until_started_rejects_invalid_timeout(timeout: object) -> None:
    """等待参数错误应同步暴露，不能在线程内部静默失败。"""

    registry = TeamRegistry()
    runtime = TeammateRuntime(registry=registry)
    spawn_waiting_teammate(runtime, name="worker-1")

    expected_error = ValueError if timeout == -0.1 else TypeError
    with pytest.raises(expected_error):
        runtime.wait_until_started(
            name="worker-1",
            timeout_seconds=timeout,  # type: ignore[arg-type]
        )

    runtime.request_stop(name="worker-1")
    assert runtime.join(name="worker-1", timeout_seconds=1.0)
