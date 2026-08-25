"""工作区根目录自动定位测试。"""

from pathlib import Path

import pytest

from coding_agent.workspace_tools import detect_workspace_root


def test_git_root_has_priority_over_nested_project_marker(tmp_path: Path) -> None:
    """Git 仓库中的前端子项目不能把整个仓库错误截断。"""

    repository_root = tmp_path / "ai-interview"
    frontend_root = repository_root / "ai-interview-frontend"
    source_directory = frontend_root / "src" / "components"

    (repository_root / ".git").mkdir(parents=True)
    source_directory.mkdir(parents=True)
    (frontend_root / "package.json").write_text("{}", encoding="utf-8")

    assert detect_workspace_root(source_directory) == repository_root.resolve()


def test_pyproject_root_is_used_when_git_marker_is_absent(tmp_path: Path) -> None:
    """非 Git Python 项目从源码深层目录启动时仍能回到项目根。"""

    project_root = tmp_path / "coding_agent"
    package_directory = project_root / "src" / "coding_agent"

    package_directory.mkdir(parents=True)
    (project_root / "pyproject.toml").write_text(
        "[project]\nname = 'coding-agent'\n",
        encoding="utf-8",
    )

    assert detect_workspace_root(package_directory) == project_root.resolve()


def test_nearest_git_root_is_used_for_nested_repository(tmp_path: Path) -> None:
    """存在嵌套 Git 仓库时，应使用离启动目录最近的仓库。"""

    outer_root = tmp_path / "outer"
    inner_root = outer_root / "vendor" / "inner"
    source_directory = inner_root / "src"

    (outer_root / ".git").mkdir(parents=True)
    (inner_root / ".git").mkdir(parents=True)
    source_directory.mkdir(parents=True)

    assert detect_workspace_root(source_directory) == inner_root.resolve()


def test_start_directory_is_workspace_when_no_marker_exists(tmp_path: Path) -> None:
    """普通目录没有工程标记时，不得擅自扩大到任意父目录。"""

    plain_directory = tmp_path / "plain"
    plain_directory.mkdir()

    assert detect_workspace_root(plain_directory) == plain_directory.resolve()


def test_file_start_path_uses_its_project_root(tmp_path: Path) -> None:
    """未来显式传入文件路径时，从文件所在目录继续定位。"""

    project_root = tmp_path / "project"
    source_file = project_root / "src" / "main.py"

    (project_root / ".git").mkdir(parents=True)
    source_file.parent.mkdir(parents=True)
    source_file.write_text("print('ok')\n", encoding="utf-8")

    assert detect_workspace_root(source_file) == project_root.resolve()


def test_missing_start_path_is_rejected(tmp_path: Path) -> None:
    """错误启动路径应尽早失败，不能静默回退到其他目录。"""

    missing_path = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="工作区启动路径不存在"):
        detect_workspace_root(missing_path)
