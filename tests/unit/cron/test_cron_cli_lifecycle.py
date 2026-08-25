"""Cron Runtime 与交互式 CLI 的最终装配测试。"""

from __future__ import annotations

import builtins
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from coding_agent import agent_loop
from coding_agent.cron.runtime import CronRuntime
from coding_agent.goals import GoalController
from coding_agent.harness import AgentSession
from coding_agent.session_store import InMemorySessionRepository
from coding_agent.tool_executor import execute_tool_with_hooks


@pytest.fixture(autouse=True)
def _isolate_cli_session_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI 生命周期测试不得读写用户真实的本地 Session。"""

    monkeypatch.setattr(
        agent_loop,
        "create_default_session_repository",
        InMemorySessionRepository,
    )


def test_runtime_and_adapter_share_same_scheduler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runtime 必须消费模型通过 Adapter 创建的同一批任务。"""

    monkeypatch.setattr(
        agent_loop,
        "DEFAULT_CRON_ROOT",
        tmp_path / ".cron",
    )

    adapter = agent_loop.create_default_cron_tool_adapter()
    runtime = agent_loop.create_default_cron_runtime(adapter)

    assert isinstance(runtime, CronRuntime)
    assert runtime.scheduler is adapter.scheduler


def test_scheduled_turn_uses_non_interactive_permissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """无人值守轮次遇到写操作时应拒绝，不能读取终端输入。"""

    monkeypatch.setattr(
        agent_loop,
        "DEFAULT_CRON_ROOT",
        tmp_path / ".cron",
    )
    adapter = agent_loop.create_default_cron_tool_adapter()
    captured: dict[str, Any] = {}

    def fake_run_agent(
        prompt: str,
        **kwargs: Any,
    ) -> str:
        captured["prompt"] = prompt
        captured.update(kwargs)
        return "scheduled-result"

    monkeypatch.setattr(
        agent_loop,
        "run_agent",
        fake_run_agent,
    )

    result = agent_loop.run_scheduled_agent_turn(
        "scheduled-prompt",
        cron_tool_adapter=adapter,
    )

    assert result == "scheduled-result"
    assert captured["prompt"] == "scheduled-prompt"
    assert captured["cron_tool_adapter"] is adapter

    tool_result, is_error = execute_tool_with_hooks(
        tool_call_id="scheduled-write",
        tool_name="write_file",
        tool_input={
            "path": "must-not-exist.md",
            "content": "无人审批时禁止写入",
        },
        agent_round=1,
        hook_registry=captured["hook_registry"],
    )

    assert is_error is True
    assert "需要人工审批" in tool_result


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (["/exit"], "/exit"),
        (["/quit"], "/quit"),
        (["第一行", "第二行", "/run"], "第一行\n第二行"),
    ],
)
def test_read_multiline_query_supports_cli_lifecycle(
    lines: list[str],
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI 支持退出命令，同时保留原有多行提交语义。"""

    inputs = iter(lines)
    monkeypatch.setattr(
        builtins,
        "input",
        lambda: next(inputs),
    )

    assert agent_loop.read_multiline_query() == expected


def test_main_starts_runs_and_stops_single_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI 进入时启动 Runtime，退出时必须显式停止。"""

    events: list[object] = []
    adapter = object()
    session = AgentSession(goal_controller=GoalController(evaluator=object()))

    class FakeRuntime:
        def start(self) -> None:
            events.append("start")

        def run_user_turn(
            self,
            turn: Callable[[str], str],
            prompt: str,
        ) -> str:
            events.append(("user", prompt))
            return turn(prompt)

        def stop(self) -> None:
            events.append("stop")

    runtime = FakeRuntime()
    queries = iter(["检查 hello.py", "/exit"])

    monkeypatch.setattr(
        agent_loop,
        "create_default_cron_tool_adapter",
        lambda: adapter,
    )
    monkeypatch.setattr(
        agent_loop,
        "create_default_cron_runtime",
        lambda value: runtime,
    )
    monkeypatch.setattr(
        agent_loop,
        "create_default_agent_session",
        lambda: session,
    )
    monkeypatch.setattr(
        agent_loop,
        "read_multiline_query",
        lambda: next(queries),
    )

    def fake_run_agent(
        prompt: str,
        **kwargs: Any,
    ) -> str:
        events.append(
            (
                "agent",
                prompt,
                kwargs["cron_tool_adapter"],
                kwargs["session"],
            )
        )
        return "answer"

    monkeypatch.setattr(
        agent_loop,
        "run_agent",
        fake_run_agent,
    )

    agent_loop.main()

    assert events == [
        "start",
        ("user", "检查 hello.py"),
        ("agent", "检查 hello.py", adapter, session),
        "stop",
    ]


def test_main_reuses_one_session_for_multiple_normal_user_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """非 /goal 输入也必须继承上一轮短期对话，而不是每轮重置。"""

    adapter = object()
    session = AgentSession(goal_controller=GoalController(evaluator=object()))
    observed: list[tuple[str, int, AgentSession]] = []

    class FakeRuntime:
        def start(self) -> None:
            pass

        def run_user_turn(
            self,
            turn: Callable[[str], str],
            prompt: str,
        ) -> str:
            return turn(prompt)

        def stop(self) -> None:
            pass

    queries = iter(["先读取 hello.py", "基于刚才结果继续解释", "/exit"])
    monkeypatch.setattr(agent_loop, "create_default_cron_tool_adapter", lambda: adapter)
    monkeypatch.setattr(agent_loop, "create_default_cron_runtime", lambda _: FakeRuntime())
    monkeypatch.setattr(agent_loop, "create_default_agent_session", lambda: session)
    monkeypatch.setattr(agent_loop, "read_multiline_query", lambda: next(queries))

    def fake_run_agent(prompt: str, **kwargs: Any) -> str:
        active_session = kwargs["session"]
        observed.append((prompt, len(active_session.messages), active_session))
        active_session.commit(
            [
                *active_session.messages,
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": "模拟回答"},
            ]
        )
        return "模拟回答"

    monkeypatch.setattr(agent_loop, "run_agent", fake_run_agent)

    agent_loop.main()

    assert observed == [
        ("先读取 hello.py", 0, session),
        ("基于刚才结果继续解释", 2, session),
    ]


def test_main_goal_command_creates_session_and_reuses_it_for_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/goal 只管理当前 CLI 会话，并把会话传给后续根任务。"""

    events: list[object] = []
    adapter = object()

    class FakeRuntime:
        def start(self) -> None:
            events.append("start")

        def run_user_turn(
            self,
            turn: Callable[[str], str],
            prompt: str,
        ) -> str:
            return turn(prompt)

        def stop(self) -> None:
            events.append("stop")

    class FakeTeamCoordinator:
        def stop_all(self) -> None:
            events.append("teams-stop")

    session = AgentSession(goal_controller=GoalController(evaluator=object()))
    queries = iter(
        [
            "/goal 读取 hello.py 并确认返回值",
            "/goal status",
            "/goal cancel",
            "/exit",
        ]
    )
    monkeypatch.setattr(agent_loop, "create_default_cron_tool_adapter", lambda: adapter)
    monkeypatch.setattr(agent_loop, "create_default_cron_runtime", lambda _: FakeRuntime())
    monkeypatch.setattr(
        agent_loop,
        "create_default_team_coordinator",
        FakeTeamCoordinator,
    )
    monkeypatch.setattr(agent_loop, "create_default_agent_session", lambda: session)
    monkeypatch.setattr(agent_loop, "read_multiline_query", lambda: next(queries))

    def fake_run_agent(prompt: str, **kwargs: Any) -> str:
        active_session = kwargs["session"]
        events.append(
            (
                "agent",
                prompt,
                active_session,
                active_session.goal_controller.status().condition,
            )
        )
        return "answer"

    monkeypatch.setattr(agent_loop, "run_agent", fake_run_agent)

    agent_loop.main()

    agent_event = next(event for event in events if isinstance(event, tuple))
    assert agent_event[2] is session
    # CLI 只发出通用的执行请求；真实完成条件由 run_agent() 的
    # build_goal_aware_user_query() 作为 Harness 控制事实注入，避免
    # 临时 Goal 文本被误抽取为跨会话长期记忆。
    assert "当前 active Goal" in agent_event[1]
    assert agent_event[3] == "读取 hello.py 并确认返回值"
    assert session.goal_controller.status().condition is None
    assert session.goal_controller.status().active is False
    assert events[0] == "start"
    assert events[-2:] == ["stop", "teams-stop"]
