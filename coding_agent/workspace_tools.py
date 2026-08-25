"""受工作区边界保护的文件系统工具。"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

# 没有 Git 仓库时，用这些常见文件判断项目根目录。
#
# 注意：Git 根目录的优先级高于这些标记。例如：
#
#   E:\AI_interview\                    <- .git
#   E:\AI_interview\ai-interview-frontend\ <- package.json
#
# 即使 CLI 从前端子目录启动，工作区也应该是整个 Git 项目，而不是只包含
# package.json 的前端目录。
PROJECT_ROOT_MARKERS = frozenset(
    {
        "pyproject.toml",
        "package.json",
        "Cargo.toml",
        "go.mod",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
    }
)


def detect_workspace_root(start: Path | str | None = None) -> Path:
    """从 CLI 启动目录向上定位项目根目录。

    定位顺序：
    1. 最近的 Git 根目录；
    2. 最近的常见项目标记目录；
    3. 启动目录本身。

    ``start`` 主要供测试和未来 ``--workspace`` 参数复用。正式 CLI 不传时，
    使用 ``Path.cwd()``，因此“在哪个项目目录打开终端并启动 Agent”，那个
    项目的根目录就会成为工作区边界。
    """

    start_path = Path.cwd() if start is None else Path(start)
    resolved_start = start_path.expanduser().resolve()

    if not resolved_start.exists():
        raise FileNotFoundError(f"工作区启动路径不存在：{resolved_start}")

    if resolved_start.is_file():
        resolved_start = resolved_start.parent
    elif not resolved_start.is_dir():
        raise NotADirectoryError(f"工作区启动路径不是目录：{resolved_start}")

    candidates = (resolved_start, *resolved_start.parents)

    # 第一轮只查 Git。这样即使仓库内部某个前端目录拥有 package.json，
    # 仍然会选中包含前后端的仓库根目录。
    for candidate in candidates:
        if (candidate / ".git").exists():
            return candidate

    # 非 Git 项目退化为最近的工程标记目录。
    for candidate in candidates:
        if any((candidate / marker).is_file() for marker in PROJECT_ROOT_MARKERS):
            return candidate

    return resolved_start


def validate_explicit_workspace_root(root: Path | str) -> Path:
    """校验用户通过 ``/workspace use`` 明确指定的工作区。

    显式路径和 CLI 启动目录具有不同语义：这里绝不向父目录查找 Git 或
    工程标记。除了存在性检查，还通过一次真实的临时文件写入验证 Windows
    ACL；单独依赖 ``os.access`` 无法可靠反映当前进程是否真的能写入。
    """

    normalized_root = Path(root).expanduser().resolve()
    if not normalized_root.exists():
        raise FileNotFoundError(
            f"创建 Workspace 失败：目录不存在：{normalized_root}"
        )
    if not normalized_root.is_dir():
        raise NotADirectoryError(
            f"创建 Workspace 失败：目标不是目录：{normalized_root}"
        )

    try:
        # 实际枚举一次目录，验证当前进程拥有读取权限。
        next(normalized_root.iterdir(), None)
    except OSError as error:
        raise PermissionError(
            f"创建 Workspace 失败：没有目录读取权限：{normalized_root}"
        ) from error

    probe_path: Path | None = None
    try:
        file_descriptor, raw_probe_path = tempfile.mkstemp(
            prefix=".coding-agent-workspace-probe-",
            suffix=".tmp",
            dir=normalized_root,
        )
        probe_path = Path(raw_probe_path)
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as probe_file:
            probe_file.write("workspace-access-ok")
    except OSError as error:
        raise PermissionError(
            f"创建 Workspace 失败：没有目录写入权限：{normalized_root}"
        ) from error
    finally:
        if probe_path is not None and probe_path.exists():
            try:
                probe_path.unlink()
            except OSError as error:
                raise PermissionError(
                    "创建 Workspace 失败：无法清理权限探测文件："
                    f"{probe_path}"
                ) from error

    return normalized_root


# 工作区在模块加载时根据 CLI 的启动目录确定。后续模型文件工具、命令工具、
# Team 和 Worktree 都复用同一个根目录，不能各自推断出不同边界。
PROJECT_ROOT = detect_workspace_root()
WORKSPACE_ROOT = PROJECT_ROOT


@dataclass(frozen=True, slots=True)
class WorkspaceContext:
    """CLI 当前绑定的项目工作区快照。

    ``initial_root`` 只在进程启动时确定；``current_root`` 可以由受控的
    ``/workspace use`` 切换。文件工具仍允许 Teammate 通过 ContextVar 临时
    绑定 Worktree，这不会改变 CLI 的当前项目。
    """

    initial_root: Path
    current_root: Path


_INITIAL_WORKSPACE_ROOT = PROJECT_ROOT
_PROCESS_WORKSPACE_ROOT = PROJECT_ROOT
_PROCESS_WORKSPACE_LOCK = RLock()

# 主 Agent 默认使用 WORKSPACE_ROOT；每个 Teammate 可以在自己的线程上下文中
# 临时绑定独立 Worktree。ContextVar 能同时隔离线程与 asyncio Task，避免通过
# 修改模块级全局变量造成跨 Agent 串目录。
_ACTIVE_WORKSPACE_ROOT: ContextVar[Path | None] = ContextVar(
    "coding_agent_active_workspace_root",
    default=None,
)

# 单个文本文件允许读取的最大字节数。
MAX_FILE_BYTES = 256 * 1024

# 单次 read_file 最多返回的行数。
MAX_READ_LINES = 200

# 单次搜索最多返回的匹配条数。
MAX_SEARCH_RESULTS = 50
# 单次 Glob 最多返回的文件数量。
MAX_GLOB_RESULTS = 100

# 单次精确编辑允许提交的旧文本或新文本最大字符数。
MAX_EDIT_TEXT_CHARS = 10_000
# Glob 模式的最大字符数，避免模型提交异常复杂或超长的模式。
MAX_GLOB_PATTERN_CHARS = 200
# 单次写入允许的最大字符数。
MAX_WRITE_CHARS = 20_000

# 当前阶段允许作为文本读取、搜索和写入的文件类型。
TEXT_FILE_SUFFIXES = {
    ".py",
    ".txt",
    ".md",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
}


def get_workspace_root() -> Path:
    """返回当前 Agent 调用链实际使用的工作区根目录。"""

    scoped_root = _ACTIVE_WORKSPACE_ROOT.get()
    if scoped_root is not None:
        return scoped_root

    with _PROCESS_WORKSPACE_LOCK:
        process_root = _PROCESS_WORKSPACE_ROOT

    # 早期单元测试通过 monkeypatch 模块常量构造临时工作区。正式 CLI 没有
    # 调用 set_workspace_root() 前，保留这个低风险兼容入口；一旦 CLI 显式
    # 切换过项目，进程级状态拥有更高优先级，不能再被测试式常量替换覆盖。
    if process_root == _INITIAL_WORKSPACE_ROOT and WORKSPACE_ROOT != _INITIAL_WORKSPACE_ROOT:
        return Path(WORKSPACE_ROOT).resolve()

    return process_root


def get_initial_workspace_root() -> Path:
    """返回当前 CLI 进程启动时识别的初始工作区。"""

    return _INITIAL_WORKSPACE_ROOT


def get_workspace_context() -> WorkspaceContext:
    """返回 CLI 级工作区状态，不泄露 Teammate 的临时 Worktree Scope。"""

    with _PROCESS_WORKSPACE_LOCK:
        return WorkspaceContext(
            initial_root=_INITIAL_WORKSPACE_ROOT,
            current_root=_PROCESS_WORKSPACE_ROOT,
        )


def set_workspace_root(start: Path | str) -> Path:
    """把 CLI 默认工作区精确切换到 ``start``。

    该函数只管理进程级默认边界；调用方必须先完成 Session、Cron、Team 等
    生命周期与访问权限检查，不能把它当作无条件的 ``cd``。项目根目录自动
    发现只发生在 CLI 启动阶段；显式切换绝不能擅自扩大到父目录。
    """

    explicit_root = Path(start).expanduser().resolve()
    if not explicit_root.exists():
        raise FileNotFoundError(f"工作区不存在：{explicit_root}")
    if not explicit_root.is_dir():
        raise NotADirectoryError(f"工作区不是目录：{explicit_root}")

    with _PROCESS_WORKSPACE_LOCK:
        global _PROCESS_WORKSPACE_ROOT
        _PROCESS_WORKSPACE_ROOT = explicit_root

    return explicit_root


@contextmanager
def workspace_root_scope(root: Path | str) -> Iterator[Path]:
    """在当前调用上下文临时绑定工作区，并在退出时可靠恢复。"""

    normalized_root = Path(root).resolve()
    if not normalized_root.exists():
        raise FileNotFoundError(f"工作区不存在：{normalized_root}")
    if not normalized_root.is_dir():
        raise NotADirectoryError(f"工作区不是目录：{normalized_root}")

    token = _ACTIVE_WORKSPACE_ROOT.set(normalized_root)
    try:
        yield normalized_root
    finally:
        _ACTIVE_WORKSPACE_ROOT.reset(token)


def resolve_workspace_path(relative_path: str) -> Path:
    """把模型给出的相对路径解析为工作区内的绝对路径。"""

    workspace_root = get_workspace_root()
    candidate = (workspace_root / relative_path).resolve()

    # 合法路径只能是工作区本身，或者工作区的子路径。
    if candidate != workspace_root and workspace_root not in candidate.parents:
        raise ValueError("禁止访问工作区以外的路径")

    return candidate


def list_files(path: str = ".") -> str:
    """列出指定目录中的文件，结果使用相对工作区的路径。"""

    target = resolve_workspace_path(path)
    workspace_root = get_workspace_root()

    if not target.exists():
        raise FileNotFoundError(f"路径不存在：{path}")

    if not target.is_dir():
        raise NotADirectoryError(f"目标不是目录：{path}")

    entries: list[str] = []

    for entry in sorted(target.iterdir(), key=lambda item: item.name.lower()):
        relative_path = entry.relative_to(workspace_root)

        if entry.is_dir():
            entries.append(f"[目录] {relative_path.as_posix()}")
        else:
            entries.append(f"[文件] {relative_path.as_posix()}")

    if not entries:
        return "目录为空"

    return "\n".join(entries)

def glob_files(pattern: str, path: str = ".") -> str:
    """
    按 Glob 模式查找工作区中的文件。

    pattern 示例：
    - *.py：当前目录下的 Python 文件
    - **/*.py：递归查找 Python 文件
    - **/test_*.py：递归查找测试文件
    """

    normalized_pattern = pattern.strip()

    if not normalized_pattern:
        raise ValueError("Glob 模式不能为空")

    if len(normalized_pattern) > MAX_GLOB_PATTERN_CHARS:
        raise ValueError(
            f"Glob 模式不能超过 {MAX_GLOB_PATTERN_CHARS} 个字符"
        )

    pattern_path = Path(normalized_pattern)

    # Glob 只能接收相对模式，不能直接搜索 C:\、E:\ 或 / 等绝对路径。
    if pattern_path.is_absolute():
        raise ValueError("Glob 模式不能是绝对路径")

    # 禁止通过 ../ 尝试匹配工作区外的文件。
    if ".." in pattern_path.parts:
        raise ValueError("Glob 模式不能包含上级目录引用：..")

    target = resolve_workspace_path(path)
    workspace_root = get_workspace_root()

    if not target.exists():
        raise FileNotFoundError(f"Glob 搜索路径不存在：{path}")

    if not target.is_dir():
        raise NotADirectoryError(f"Glob 搜索起点不是目录：{path}")

    matches: list[str] = []
    truncated = False

    try:
        candidates = target.glob(normalized_pattern)

        for candidate in candidates:
            # glob_files 只返回文件，不返回目录。
            if not candidate.is_file():
                continue

            # 即使工作区中存在符号链接，也不能借此访问工作区外部。
            resolved_candidate = candidate.resolve()

            if (
                resolved_candidate != workspace_root
                and workspace_root not in resolved_candidate.parents
            ):
                continue

            relative_path = candidate.relative_to(workspace_root)

            # 不向模型暴露 .git、.idea、.env 等隐藏路径。
            if any(part.startswith(".") for part in relative_path.parts):
                continue

            matches.append(relative_path.as_posix())

            # 多取一条，只用于判断结果是否被截断。
            if len(matches) > MAX_GLOB_RESULTS:
                truncated = True
                break

    except ValueError as error:
        raise ValueError(
            f"Glob 模式不合法：{normalized_pattern}"
        ) from error

    if not matches:
        return f"未找到匹配文件：{normalized_pattern}"

    # 排序让工具结果稳定，减少同一个任务每次返回顺序不同的问题。
    visible_matches = sorted(
        matches,
        key=str.casefold,
    )[:MAX_GLOB_RESULTS]

    result_lines = [
        f"[文件] {relative_path}"
        for relative_path in visible_matches
    ]

    if truncated:
        result_lines.append(
            f"\n结果达到上限：{MAX_GLOB_RESULTS} 个文件"
        )

    return "\n".join(result_lines)

def read_file(
    path: str,
    start_line: int = 1,
    max_lines: int = MAX_READ_LINES,
) -> str:
    """安全读取工作区中的一个 UTF-8 文本文件。"""

    target = resolve_workspace_path(path)
    workspace_root = get_workspace_root()

    if not target.exists():
        raise FileNotFoundError(f"文件不存在：{path}")

    if not target.is_file():
        raise ValueError(f"目标不是文件：{path}")

    if target.suffix.lower() not in TEXT_FILE_SUFFIXES:
        raise ValueError(f"当前不允许读取该文件类型：{target.suffix or '无扩展名'}")

    file_size = target.stat().st_size
    if file_size > MAX_FILE_BYTES:
        raise ValueError(
            f"文件过大：{file_size} 字节，当前上限为 {MAX_FILE_BYTES} 字节"
        )

    if start_line < 1:
        raise ValueError("start_line 必须大于或等于 1")

    if max_lines < 1 or max_lines > MAX_READ_LINES:
        raise ValueError(f"max_lines 必须在 1 到 {MAX_READ_LINES} 之间")

    # 不使用 errors="ignore"，避免静默丢失无法解码的内容。
    content = target.read_text(encoding="utf-8")
    lines = content.splitlines()

    if not lines:
        return "文件为空"

    if start_line > len(lines):
        raise ValueError(f"开始行 {start_line} 超出文件总行数 {len(lines)}")

    end_line = min(start_line + max_lines - 1, len(lines))
    numbered_lines = [
        f"{line_number:>4}: {lines[line_number - 1]}"
        for line_number in range(start_line, end_line + 1)
    ]
    header = (
        f"文件：{target.relative_to(workspace_root).as_posix()}\n"
        f"显示行：{start_line}-{end_line} / 共 {len(lines)} 行\n"
    )

    return header + "\n".join(numbered_lines)


def search_text(query: str, path: str = ".") -> str:
    """在工作区允许的文本文件中搜索普通文本。"""

    normalized_query = query.strip()

    if not normalized_query:
        raise ValueError("搜索内容不能为空")

    if len(normalized_query) > 200:
        raise ValueError("搜索内容不能超过 200 个字符")

    target = resolve_workspace_path(path)
    workspace_root = get_workspace_root()

    if not target.exists():
        raise FileNotFoundError(f"搜索路径不存在：{path}")

    if target.is_file():
        candidate_files = [target]
    else:
        candidate_files = [
            candidate for candidate in target.rglob("*") if candidate.is_file()
        ]

    matches: list[str] = []
    query_for_compare = normalized_query.casefold()

    for candidate in sorted(
        candidate_files,
        key=lambda item: item.as_posix().lower(),
    ):
        relative_path = candidate.relative_to(workspace_root)

        if any(part.startswith(".") for part in relative_path.parts):
            continue

        if candidate.suffix.lower() not in TEXT_FILE_SUFFIXES:
            continue

        if candidate.stat().st_size > MAX_FILE_BYTES:
            continue

        try:
            lines = candidate.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue

        for line_number, line in enumerate(lines, start=1):
            if query_for_compare not in line.casefold():
                continue

            preview = line.strip()
            if len(preview) > 300:
                preview = preview[:300] + "..."

            matches.append(f"{relative_path.as_posix()}:{line_number}: {preview}")

            if len(matches) >= MAX_SEARCH_RESULTS:
                return (
                    "\n".join(matches)
                    + f"\n\n结果达到上限：{MAX_SEARCH_RESULTS} 条"
                )

    if not matches:
        return f"未找到匹配文本：{normalized_query}"

    return "\n".join(matches)


def write_file(path: str, content: str) -> str:
    """在工作区中安全写入一个 UTF-8 文本文件。"""

    target = resolve_workspace_path(path)
    workspace_root = get_workspace_root()

    if target.suffix.lower() not in TEXT_FILE_SUFFIXES:
        raise ValueError(
            f"当前不允许写入该文件类型：{target.suffix or '无扩展名'}"
        )

    if len(content) > MAX_WRITE_CHARS:
        raise ValueError(
            f"写入内容过大：{len(content)} 个字符，"
            f"当前上限为 {MAX_WRITE_CHARS} 个字符"
        )

    if target.exists() and not target.is_file():
        raise ValueError(f"目标路径不是普通文件：{path}")

    target.parent.mkdir(parents=True, exist_ok=True)
    existed_before = target.exists()
    target.write_text(content, encoding="utf-8")

    relative_path = target.relative_to(workspace_root).as_posix()
    action = "覆盖" if existed_before else "创建"

    return f"文件{action}成功：{relative_path}\n写入字符数：{len(content)}"

def edit_file(
    path: str,
    old_text: str,
    new_text: str,
) -> str:
    """
    使用唯一的旧文本片段，对工作区文件进行一次精确替换。

    为避免误修改：
    1. old_text 必须存在；
    2. old_text 必须只出现一次；
    3. old_text 和 new_text 不能相同。
    """

    target = resolve_workspace_path(path)
    workspace_root = get_workspace_root()

    if not target.exists():
        raise FileNotFoundError(f"文件不存在：{path}")

    if not target.is_file():
        raise ValueError(f"目标不是普通文件：{path}")

    if target.suffix.lower() not in TEXT_FILE_SUFFIXES:
        raise ValueError(
            f"当前不允许编辑该文件类型："
            f"{target.suffix or '无扩展名'}"
        )

    if not old_text:
        raise ValueError("old_text 不能为空")

    if old_text == new_text:
        raise ValueError("old_text 和 new_text 不能完全相同")

    if len(old_text) > MAX_EDIT_TEXT_CHARS:
        raise ValueError(
            f"old_text 不能超过 {MAX_EDIT_TEXT_CHARS} 个字符"
        )

    if len(new_text) > MAX_EDIT_TEXT_CHARS:
        raise ValueError(
            f"new_text 不能超过 {MAX_EDIT_TEXT_CHARS} 个字符"
        )

    file_size = target.stat().st_size

    if file_size > MAX_FILE_BYTES:
        raise ValueError(
            f"文件过大：{file_size} 字节，"
            f"当前上限为 {MAX_FILE_BYTES} 字节"
        )

    # 不使用 errors='ignore'，避免遇到非法编码时静默丢失内容。
    content = target.read_text(encoding="utf-8")
    occurrence_count = content.count(old_text)

    if occurrence_count == 0:
        raise ValueError(
            "没有找到完全匹配的 old_text；"
            "文件可能已经发生变化，请重新读取后再编辑"
        )

    if occurrence_count > 1:
        raise ValueError(
            f"old_text 在文件中出现了 {occurrence_count} 次；"
            "请提供包含更多上下文的唯一文本片段"
        )

    updated_content = content.replace(
        old_text,
        new_text,
        1,
    )

    updated_size = len(updated_content.encode("utf-8"))

    if updated_size > MAX_FILE_BYTES:
        raise ValueError(
            f"编辑后的文件过大：{updated_size} 字节，"
            f"当前上限为 {MAX_FILE_BYTES} 字节"
        )

    target.write_text(
        updated_content,
        encoding="utf-8",
    )

    relative_path = target.relative_to(
        workspace_root
    ).as_posix()

    return (
        f"文件修改成功：{relative_path}\n"
        "替换次数：1\n"
        f"修改前字符数：{len(content)}\n"
        f"修改后字符数：{len(updated_content)}"
    )
