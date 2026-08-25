"""ContextVar 工作区隔离测试。"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from coding_agent.workspace_tools import list_files, workspace_root_scope


def test_two_threads_use_independent_workspace_roots(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "first.py").write_text("", encoding="utf-8")
    (second / "second.py").write_text("", encoding="utf-8")

    def inspect(root: Path) -> str:
        with workspace_root_scope(root):
            return list_files()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_result = executor.submit(inspect, first)
        second_result = executor.submit(inspect, second)

    assert first_result.result() == "[文件] first.py"
    assert second_result.result() == "[文件] second.py"
