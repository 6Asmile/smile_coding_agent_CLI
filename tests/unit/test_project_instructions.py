"""根目录 AGENTS.md 加载边界测试。"""

from pathlib import Path

from coding_agent.project_instructions import (
    MAX_PROJECT_INSTRUCTION_CHARS,
    load_project_instructions,
)


def test_missing_agents_file_returns_empty_text(tmp_path: Path) -> None:
    assert load_project_instructions(tmp_path) == ""


def test_root_agents_file_is_loaded_and_bounded(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("优先使用中文注释", encoding="utf-8")
    assert load_project_instructions(tmp_path) == "优先使用中文注释"

    (tmp_path / "AGENTS.md").write_text(
        "x" * (MAX_PROJECT_INSTRUCTION_CHARS + 50),
        encoding="utf-8",
    )
    result = load_project_instructions(tmp_path)
    assert result.startswith("x" * MAX_PROJECT_INSTRUCTION_CHARS)
    assert result.endswith("[AGENTS.md 超出上下文上限，其余内容未加载]")
