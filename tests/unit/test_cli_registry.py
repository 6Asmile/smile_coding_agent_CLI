"""CLI 全局 Registry 的跨项目索引测试。"""

from pathlib import Path

from coding_agent.cli_registry import CliRegistry


def test_registry_indexes_workspaces_and_sessions_without_message_body(tmp_path: Path) -> None:
    registry = CliRegistry(tmp_path / "registry")
    workspace = tmp_path / "coding_agent"
    workspace.mkdir()

    workspace_id = registry.register_workspace(workspace, state_root=tmp_path / "state")
    registry.sync_sessions(
        workspace_root=workspace,
        sessions=[
            {
                "name": "default",
                "storage_name": "workspace-test--default",
                "message_count": 3,
                "has_active_goal": False,
                "messages": [{"role": "user", "content": "secret"}],
            }
        ],
    )

    assert registry.list_workspaces()[0]["workspace_id"] == workspace_id
    sessions = registry.list_sessions()
    assert sessions[0]["name"] == "default"
    assert sessions[0]["message_count"] == 3
    assert "messages" not in sessions[0]
    assert "secret" not in registry.path.read_text(encoding="utf-8")


def test_registry_can_filter_sessions_by_workspace(tmp_path: Path) -> None:
    registry = CliRegistry(tmp_path / "registry")
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    registry.sync_sessions(workspace_root=first, sessions=[{"name": "one"}])
    registry.sync_sessions(workspace_root=second, sessions=[{"name": "two"}])

    assert [item["name"] for item in registry.list_sessions(workspace_root=first)] == ["one"]
    assert {item["name"] for item in registry.list_sessions()} == {"one", "two"}


def test_registry_tracks_task_lifecycle_without_storing_prompt_or_answer(tmp_path: Path) -> None:
    registry = CliRegistry(tmp_path / "registry")
    workspace = tmp_path / "project"
    workspace.mkdir()

    task_id = registry.start_task(
        workspace_root=workspace,
        session_name="default",
        prompt="请执行一个测试任务",
    )
    assert registry.get_task(task_id)["status"] == "running"

    registry.finish_task(task_id, status="completed", answer="执行成功")
    task = registry.get_task(task_id)
    assert task is not None
    assert task["status"] == "completed"
    assert task["answer_chars"] == 4
    raw = registry.path.read_text(encoding="utf-8")
    assert "请执行一个测试任务" not in raw
    assert "执行成功" not in raw
