"""加载当前工作区根目录的项目级 AGENTS.md。"""

from __future__ import annotations

from pathlib import Path

from coding_agent.workspace_tools import get_workspace_root

MAX_PROJECT_INSTRUCTION_CHARS = 20_000


def load_project_instructions(root: Path | str | None = None) -> str:
    """读取根目录 AGENTS.md；不存在时返回空字符串。

    AGENTS.md 属于项目协作规则，优先级低于宿主安全策略和当前用户请求。
    为防止异常大的说明文件占满上下文，这里实施硬字符上限。
    """

    workspace_root = (
        get_workspace_root() if root is None else Path(root).expanduser().resolve()
    )
    instruction_path = workspace_root / "AGENTS.md"
    if not instruction_path.is_file():
        return ""
    try:
        content = instruction_path.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise RuntimeError(f"项目 AGENTS.md 读取失败：{instruction_path}") from error
    if len(content) <= MAX_PROJECT_INSTRUCTION_CHARS:
        return content
    return (
        content[:MAX_PROJECT_INSTRUCTION_CHARS]
        + "\n\n[AGENTS.md 超出上下文上限，其余内容未加载]"
    )
