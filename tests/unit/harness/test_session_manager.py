"""进程内 Session 管理的隔离与 CLI 控制语义。"""

from __future__ import annotations

import pytest

from coding_agent.agent_loop import handle_session_command, render_help
from coding_agent.harness.session import AgentSession, SessionManager
from coding_agent.session_store import InMemorySessionRepository


class FakeGoalController:
    """Session 状态摘要所需的最小 Goal 控制器替身。"""

    active_goal = None


def build_manager() -> SessionManager:
    """创建不触发模型请求的测试 Session Manager。"""

    return SessionManager(
        session_factory=lambda: AgentSession(goal_controller=FakeGoalController())
    )


def test_new_and_use_session_do_not_share_messages() -> None:
    manager = build_manager()
    manager.active.messages.append({"role": "user", "content": "文件任务"})

    manager.create("research")
    assert manager.active_name == "research"
    assert manager.active.messages == []

    manager.active.messages.append({"role": "user", "content": "联网任务"})
    manager.use("default")
    assert [message["content"] for message in manager.active.messages] == ["文件任务"]


def test_session_clear_only_clears_active_session() -> None:
    manager = build_manager()
    manager.active.messages.append({"role": "user", "content": "文件任务"})
    manager.create("research")
    manager.active.messages.append({"role": "user", "content": "联网任务"})

    manager.clear()
    assert manager.active.messages == []
    manager.use("default")
    assert [message["content"] for message in manager.active.messages] == ["文件任务"]


def test_cli_session_commands_are_local_and_do_not_reach_model() -> None:
    manager = build_manager()

    assert "已创建并切换" in handle_session_command(
        "/session new docs",
        session_manager=manager,
    )
    assert manager.active_name == "docs"
    assert "当前 Session：docs" in handle_session_command(
        "/session list",
        session_manager=manager,
    )
    status = handle_session_command("/session", session_manager=manager)
    assert "持久化名：docs" in status
    assert "持久化命名空间：无（旧项目兼容模式）" in status
    assert "已切换到 Session：default" in handle_session_command(
        "/session use default",
        session_manager=manager,
    )
    generated = handle_session_command("/session new", session_manager=manager)
    assert "Session 已创建并切换：session-" in generated


def test_repository_restores_generic_session_messages() -> None:
    repository = InMemorySessionRepository()
    first = SessionManager(
        session_factory=lambda: AgentSession(goal_controller=FakeGoalController()),
        repository=repository,
    )
    first.create("resume-me")
    first.active.messages.append({"role": "user", "content": "可恢复消息"})
    first.active.commit(first.active.messages)

    second = SessionManager(
        session_factory=lambda: AgentSession(goal_controller=FakeGoalController()),
        repository=repository,
    )
    second.use("resume-me")
    assert second.active.messages == [
        {"role": "user", "content": "可恢复消息"}
    ]


def test_help_lists_local_cli_commands() -> None:
    help_text = render_help()
    assert "/session new [name]" in help_text
    assert "/session use <name>" in help_text
    assert "/goal status" in help_text
    assert "/exit" in help_text


@pytest.mark.parametrize("name", ["", "has space", "-bad", "中文"])
def test_session_name_is_restricted_to_stable_cli_identifier(name: str) -> None:
    manager = build_manager()

    with pytest.raises(ValueError):
        manager.create(name)
