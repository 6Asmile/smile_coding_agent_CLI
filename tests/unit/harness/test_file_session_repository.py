"""CLI 本地文件 Session Repository 测试。"""

from pathlib import Path

from coding_agent.session_store import FileSessionRepository


def test_file_repository_restores_messages_after_new_instance(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    first = FileSessionRepository(root)
    first.initialize()
    first.create("workspace-a--default")
    first.save_messages(
        "workspace-a--default",
        [{"role": "user", "content": "跨进程恢复测试"}],
    )

    second = FileSessionRepository(root)
    second.initialize()
    assert second.list_names() == ["workspace-a--default"]
    assert second.load_messages("workspace-a--default") == [
        {"role": "user", "content": "跨进程恢复测试"}
    ]


def test_file_repository_uses_hashed_file_name(tmp_path: Path) -> None:
    repository = FileSessionRepository(tmp_path / "sessions")
    repository.initialize()
    repository.create("workspace-secret--default")

    files = [path.name for path in repository.root.glob("session-*.json")]
    assert len(files) == 1
    assert "workspace-secret" not in files[0]
