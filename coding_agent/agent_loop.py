"""第一版 Coding Agent：模型与只读工具之间的最小执行循环。"""

import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

from anthropic import Anthropic

from coding_agent.config import get_settings
from coding_agent.hooks import (
    ConsoleAuditHook,
    ToolCallContext,
    ToolCallOutcome,
    ToolHook,
)
from coding_agent.permissions import (
    PermissionDecision,
    evaluate_tool_call,
)
from coding_agent.planning import PlanStore

# Agent 本次只允许访问这个练习目录。
# 模型不能看到，也不能操作整个项目仓库。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = (PROJECT_ROOT / "workspaces" / "s01").resolve()

# 防止模型不断调用工具，导致无限循环和 API 费用失控。
MAX_AGENT_ROUNDS = 8

# 单个文本文件允许读取的最大字节数。
# 防止模型误读大型日志、二进制文件或依赖产物，撑爆上下文。
MAX_FILE_BYTES = 256 * 1024

# 单次 read_file 最多返回的行数。
MAX_READ_LINES = 200

# 单次搜索最多返回的匹配条数。
MAX_SEARCH_RESULTS = 50

# 当前阶段允许作为文本读取和搜索的文件类型。
TEXT_FILE_SUFFIXES = {
    ".py",
    ".txt",
    ".md",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
}

# 单次写入允许的最大字符数。
MAX_WRITE_CHARS = 20_000


# 审批函数的类型：
# 工具名、工具参数、审批原因 → 是否批准。
ApprovalCallback = Callable[
    [str, dict[str, Any], str],
    bool,
]
# 当前只注册控制台审计 Hook。
# 后续可以同时注册 WebSocket、指标、数据库审计等 Hook。
TOOL_HOOKS: tuple[ToolHook, ...] = (
    ConsoleAuditHook(),
)

SYSTEM_PROMPT = """
你是一个严谨的 Coding Agent。

你的任务是帮助用户检查和理解指定工作区中的代码。

当前限制：
1. 你只能使用已经提供的工具。
2. 不知道文件位置时，先使用 list_files 或 search_text 定位。
3. 在解释文件具体内容前，必须先使用 read_file 读取真实内容。
4. 不要声称自己读取了尚未读取的文件。
5. 不得尝试访问工作区以外的路径。
6. 工具执行失败时，根据错误信息调整方案，不要重复相同的失败调用。
7. 完成任务后直接给出简洁、准确的中文回答。
8. 写文件前必须请求用户审批，不能自行假设用户已经批准。
9. 如果写操作被用户拒绝，不要重复请求同一个写操作。
10. 写入完成后，使用 read_file 重新读取文件，确认真实写入结果。
10. 只有包含至少两个明确步骤的复杂任务才使用 update_plan，简单查询不要规划。
11. 复杂任务必须先建立有限计划，再执行文件修改。
12. 计划最多八项，步骤必须清晰并且可以验证。
13. 同一时间最多一个计划项为 in_progress。
14. 每完成一个重要步骤后更新计划状态。
15. 已完成的计划项不能退回 pending 或 in_progress。
16. 不要通过反复更新计划代替真正执行任务。
""".strip()


# Anthropic Tool Use 使用 JSON Schema 描述工具参数。
# 模型只能看到工具合同，看不到 Python 函数的具体实现。
TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": "列出 Coding Agent 当前工作区中的文件和目录。",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "相对于工作区根目录的目录路径，默认为当前目录。",
                    "default": ".",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "read_file",
        "description": (
            "读取工作区中的 UTF-8 文本文件，并返回带行号的内容。"
            "在解释文件内容前应先调用此工具，不能凭文件名猜测代码。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "相对于工作区根目录的文件路径。",
                },
                "start_line": {
                    "type": "integer",
                    "description": "开始读取的行号，从 1 开始，默认为 1。",
                    "minimum": 1,
                    "default": 1,
                },
                "max_lines": {
                    "type": "integer",
                    "description": "本次最多读取的行数，默认为 200。",
                    "minimum": 1,
                    "maximum": MAX_READ_LINES,
                    "default": MAX_READ_LINES,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_text",
        "description": (
            "在工作区文本文件中搜索指定文本，返回文件路径、行号和匹配内容。"
            "适合在不知道代码位于哪个文件时先定位文件。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "需要搜索的文本，不支持正则表达式。",
                    "minLength": 1,
                },
                "path": {
                    "type": "string",
                    "description": "搜索起点，可以是文件或目录，默认为当前工作区。",
                    "default": ".",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
{
    "name": "write_file",
    "description": (
        "在工作区中创建或覆盖一个 UTF-8 文本文件。"
        "这是有副作用的操作，执行前需要用户批准。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "相对于工作区根目录的文件路径。",
            },
            "content": {
                "type": "string",
                "description": "需要写入文件的完整文本内容。",
            },
        },
        "required": [
            "path",
            "content",
        ],
        "additionalProperties": False,
    },
},
{
    "name": "update_plan",
    "description": (
        "创建或更新复杂任务的结构化执行计划。"
        "计划最多八项，同一时间最多一个任务处于 in_progress。"
        "简单的一步任务不需要创建计划。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "description": "当前完整计划，而不是局部增量。",
                "minItems": 1,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "稳定且唯一的任务项 ID。",
                            "minLength": 1,
                            "maxLength": 50,
                        },
                        "content": {
                            "type": "string",
                            "description": "清晰、可验证的任务步骤。",
                            "minLength": 1,
                            "maxLength": 200,
                        },
                        "status": {
                            "type": "string",
                            "enum": [
                                "pending",
                                "in_progress",
                                "completed",
                            ],
                        },
                    },
                    "required": [
                        "id",
                        "content",
                        "status",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    },
},
]


def resolve_workspace_path(relative_path: str) -> Path:
    """
    把模型给出的相对路径转换成工作区内的绝对路径。

    这里必须防止 ../../ 等目录穿越操作，否则模型可能越过工作区，
    读取 .env、Git 配置或用户机器上的其他敏感文件。
    """

    candidate = (WORKSPACE_ROOT / relative_path).resolve()

    # 合法路径只能是工作区本身，或者工作区的子路径。
    if candidate != WORKSPACE_ROOT and WORKSPACE_ROOT not in candidate.parents:
        raise ValueError("禁止访问工作区以外的路径")

    return candidate


def list_files(path: str = ".") -> str:
    """列出指定目录中的文件，结果使用相对工作区的路径。"""

    target = resolve_workspace_path(path)

    if not target.exists():
        raise FileNotFoundError(f"路径不存在：{path}")

    if not target.is_dir():
        raise NotADirectoryError(f"目标不是目录：{path}")

    entries: list[str] = []

    # 第一课只列出当前目录，不递归遍历整个工作区。
    for entry in sorted(target.iterdir(), key=lambda item: item.name.lower()):
        relative_path = entry.relative_to(WORKSPACE_ROOT)

        if entry.is_dir():
            entries.append(f"[目录] {relative_path.as_posix()}")
        else:
            entries.append(f"[文件] {relative_path.as_posix()}")

    if not entries:
        return "目录为空"

    return "\n".join(entries)

def read_file(
    path: str,
    start_line: int = 1,
    max_lines: int = MAX_READ_LINES,
) -> str:
    """安全读取工作区中的一个 UTF-8 文本文件。"""

    target = resolve_workspace_path(path)

    if not target.exists():
        raise FileNotFoundError(f"文件不存在：{path}")

    if not target.is_file():
        raise ValueError(f"目标不是文件：{path}")

    if target.suffix.lower() not in TEXT_FILE_SUFFIXES:
        raise ValueError(f"当前不允许读取该文件类型：{target.suffix or '无扩展名'}")

    file_size = target.stat().st_size
    if file_size > MAX_FILE_BYTES:
        raise ValueError(
            f"文件过大：{file_size} 字节，"
            f"当前上限为 {MAX_FILE_BYTES} 字节"
        )

    if start_line < 1:
        raise ValueError("start_line 必须大于或等于 1")

    if max_lines < 1 or max_lines > MAX_READ_LINES:
        raise ValueError(
            f"max_lines 必须在 1 到 {MAX_READ_LINES} 之间"
        )

    # 第一阶段明确只读取 UTF-8。
    # 遇到其他编码时返回错误，不使用 errors='ignore' 静默丢失字符。
    content = target.read_text(encoding="utf-8")
    lines = content.splitlines()

    if not lines:
        return "文件为空"

    if start_line > len(lines):
        raise ValueError(
            f"开始行 {start_line} 超出文件总行数 {len(lines)}"
        )

    end_line = min(
        start_line + max_lines - 1,
        len(lines),
    )

    numbered_lines = [
        f"{line_number:>4}: {lines[line_number - 1]}"
        for line_number in range(start_line, end_line + 1)
    ]

    header = (
        f"文件：{target.relative_to(WORKSPACE_ROOT).as_posix()}\n"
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

    if not target.exists():
        raise FileNotFoundError(f"搜索路径不存在：{path}")

    if target.is_file():
        candidate_files = [target]
    else:
        candidate_files = [
            candidate
            for candidate in target.rglob("*")
            if candidate.is_file()
        ]

    matches: list[str] = []
    query_for_compare = normalized_query.casefold()

    for candidate in sorted(
        candidate_files,
        key=lambda item: item.as_posix().lower(),
    ):
        relative_path = candidate.relative_to(WORKSPACE_ROOT)

        # 跳过 .git、.idea 等隐藏目录或隐藏文件。
        if any(part.startswith(".") for part in relative_path.parts):
            continue

        if candidate.suffix.lower() not in TEXT_FILE_SUFFIXES:
            continue

        if candidate.stat().st_size > MAX_FILE_BYTES:
            continue

        try:
            lines = candidate.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            # 搜索阶段跳过无法按 UTF-8 解码的文件，
            # 不因为单个异常文件导致整个搜索失败。
            continue

        for line_number, line in enumerate(lines, start=1):
            if query_for_compare not in line.casefold():
                continue

            # 防止一条超长代码或压缩 JSON 占用过多上下文。
            preview = line.strip()
            if len(preview) > 300:
                preview = preview[:300] + "..."

            matches.append(
                f"{relative_path.as_posix()}:{line_number}: {preview}"
            )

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

    if target.suffix.lower() not in TEXT_FILE_SUFFIXES:
        raise ValueError(
            f"当前不允许写入该文件类型："
            f"{target.suffix or '无扩展名'}"
        )

    if len(content) > MAX_WRITE_CHARS:
        raise ValueError(
            f"写入内容过大：{len(content)} 个字符，"
            f"当前上限为 {MAX_WRITE_CHARS} 个字符"
        )

    if target.exists() and not target.is_file():
        raise ValueError(f"目标路径不是普通文件：{path}")

    # resolve_workspace_path 已确保目标位于工作区内部。
    # 因此可以为工作区内部的新文件创建父目录。
    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    existed_before = target.exists()

    target.write_text(
        content,
        encoding="utf-8",
    )

    relative_path = target.relative_to(WORKSPACE_ROOT).as_posix()
    action = "覆盖" if existed_before else "创建"

    return (
        f"文件{action}成功：{relative_path}\n"
        f"写入字符数：{len(content)}"
    )

def request_user_approval(
    tool_name: str,
    tool_input: dict[str, Any],
    reason: str,
) -> bool:
    """在执行有副作用的工具前请求用户确认。"""

    print("\n===== 需要人工审批 =====")
    print(f"工具：{tool_name}")
    print(f"原因：{reason}")

    # 不直接打印无限长的 content，避免控制台被模型输出淹没。
    display_input = dict(tool_input)

    content = display_input.get("content")
    if isinstance(content, str) and len(content) > 500:
        display_input["content"] = content[:500] + "...[内容已截断]"

    print(
        "参数："
        + json.dumps(
            display_input,
            ensure_ascii=False,
            indent=2,
        )
    )

    answer = input(
        "是否允许执行？输入 y 批准，其他输入拒绝："
    ).strip().lower()

    return answer in {
        "y",
        "yes",
        "是",
        "允许",
    }

def execute_tool(
        tool_name: str,
        tool_input: dict[str, Any],
        *,
        approval_callback: ApprovalCallback | None = None,
        plan_store: PlanStore | None = None,
) -> tuple[str, bool]:
    """
    根据模型请求执行工具。

    返回：
    - 工具结果字符串；
    - 是否为错误结果。
    """

    permission = evaluate_tool_call(
        tool_name=tool_name,
        tool_input=tool_input,
    )

    if permission.decision == PermissionDecision.DENY:
        return (
            f"工具调用被权限策略拒绝：{permission.reason}",
            True,
        )

    if permission.decision == PermissionDecision.ASK:
        # 没有审批回调时必须拒绝，不能自动放行。
        if approval_callback is None:
            return (
                f"工具调用需要人工审批：{permission.reason}",
                True,
            )

        approved = approval_callback(
            tool_name,
            tool_input,
            permission.reason,
        )

        if not approved:
            return (
                f"用户拒绝执行工具：{tool_name}",
                True,
            )

    try:
        if tool_name == "list_files":
            result = list_files(
                path=tool_input.get("path", "."),
            )
            return result, False

        if tool_name == "read_file":
            result = read_file(
                path=tool_input["path"],
                start_line=tool_input.get("start_line", 1),
                max_lines=tool_input.get("max_lines", MAX_READ_LINES),
            )
            return result, False

        if tool_name == "search_text":
            result = search_text(
                query=tool_input["query"],
                path=tool_input.get("path", "."),
            )
            return result, False

        if tool_name == "write_file":
            result = write_file(
                path=tool_input["path"],
                content=tool_input["content"],
            )
            return result, False

        if tool_name == "update_plan":
            if plan_store is None:
                return "计划工具尚未初始化", True

            result = plan_store.update(
                raw_items=tool_input["items"],
            )
            return result, False
        
        return f"未知工具：{tool_name}", True

    except KeyError as error:
        return f"工具缺少必填参数：{error.args[0]}", True

    except (TypeError, ValueError, OSError) as error:
        return str(error), True

def execute_tool_with_hooks(
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    agent_round: int,
    approval_callback: ApprovalCallback | None = None,
    plan_store: PlanStore | None = None,
    hooks: tuple[ToolHook, ...] = TOOL_HOOKS,
) -> tuple[str, bool]:
    """
    执行工具，并在前后触发 Hooks。

    execute_tool 负责权限与工具执行；
    本函数负责工具生命周期观察。
    """

    context = ToolCallContext(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        tool_input=tool_input,
        agent_round=agent_round,
    )

    for hook in hooks:
        hook.before_tool(context)

    started_at = perf_counter()

    try:
        result, is_error = execute_tool(
            tool_name=tool_name,
            tool_input=tool_input,
            approval_callback=approval_callback,
            plan_store=plan_store,
        )

    # 这里捕获 Exception 只是为了记录未预期异常，
    # 记录完成后仍然重新抛出，不会吞掉错误。
    except Exception as error:
        elapsed_ms = int(
            (perf_counter() - started_at) * 1000
        )

        for hook in hooks:
            hook.on_tool_error(
                context,
                error,
                elapsed_ms,
            )

        raise

    elapsed_ms = int(
        (perf_counter() - started_at) * 1000
    )

    outcome = ToolCallOutcome(
        result=result,
        is_error=is_error,
        elapsed_ms=elapsed_ms,
    )

    for hook in hooks:
        hook.after_tool(
            context,
            outcome,
        )

    return result, is_error

def create_model_client() -> Anthropic:
    """根据本地配置创建 Anthropic 协议客户端。"""

    settings = get_settings()

    return Anthropic(
        api_key=settings.anthropic_api_key,
        base_url=settings.anthropic_base_url,
        timeout=30.0,
        max_retries=0,
    )


def run_agent(user_query: str) -> str:
    """运行模型—工具—观察结果—继续推理的核心循环。"""

    settings = get_settings()
    client = create_model_client()

    # 每次根任务拥有独立计划，禁止跨任务共享可变全局状态。
    plan_store = PlanStore()
    
    # messages 是 Agent 的短期上下文。
    # 每轮的模型输出和工具结果都必须按顺序写回这里。
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": user_query,
        }
    ]

    for round_number in range(1, MAX_AGENT_ROUNDS + 1):
        print(f"\n===== Agent 第 {round_number} 轮 =====")

        response = client.messages.create(
            model=settings.model_id,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=messages,
            tools=TOOLS,

            # 第一课主要学习工具路由，不需要复杂思考模式。
            # 后面进入规划、代码分析和 Critic 时再按节点开启。
            thinking={"type": "disabled"},
        )

        # 非常关键：模型输出必须先加入历史消息。
        # 下一条 tool_result 才能与这次 tool_use 正确对应。
        messages.append(
            {
                "role": "assistant",
                "content": response.content,
            }
        )

        tool_use_blocks = []

        for content_block in response.content:
            if content_block.type == "text":
                print(f"模型输出：{content_block.text}")

            elif content_block.type == "tool_use":
                tool_use_blocks.append(content_block)

                print(
                    "模型请求工具："
                    f"{content_block.name} "
                    f"{json.dumps(content_block.input, ensure_ascii=False)}"
                )

        # 没有工具调用，说明模型已经完成任务。
        if not tool_use_blocks:
            final_text_parts = [
                block.text
                for block in response.content
                if block.type == "text"
            ]

            final_answer = "\n".join(final_text_parts).strip()

            if not final_answer:
                raise RuntimeError("模型结束任务，但没有返回文本答案")

            return final_answer

        tool_results: list[dict[str, Any]] = []
        
        for tool_use in tool_use_blocks:
            result, is_error = execute_tool_with_hooks(
                tool_call_id=tool_use.id,
                tool_name=tool_use.name,
                tool_input=tool_use.input,
                agent_round=round_number,
                approval_callback=request_user_approval,
                plan_store=plan_store,
            )

            print(f"工具执行结果：\n{result}")

            # tool_use_id 是协议关联标识。
            # 没有它，模型不知道这个结果对应哪一次工具请求。
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": result,
                    "is_error": is_error,
                }
            )

        # Anthropic 协议要求工具结果以 user 消息返回。
        messages.append(
            {
                "role": "user",
                "content": tool_results,
            }
        )

    raise RuntimeError(
        f"Agent 超过最大执行轮数：{MAX_AGENT_ROUNDS}"
    )


def read_multiline_query() -> str:
    """读取单行或多行任务，以单独一行 /run 作为提交标记。"""

    print("请输入任务，可输入多行；单独输入 /run 后开始执行：")
    lines: list[str] = []

    while True:
        try:
            line = input()
        except EOFError:
            # 标准输入结束时，也提交此前已经输入的内容。
            break

        if line.strip() == "/run":
            break

        lines.append(line)

    return "\n".join(lines).strip()


def main() -> None:
    """提供一个支持多行任务的交互入口。"""

    print("第一版 Coding Agent 已启动。")
    query = read_multiline_query()

    if not query:
        print("任务不能为空")
        return

    final_answer = run_agent(query)

    print("\n===== 最终答案 =====")
    print(final_answer)


if __name__ == "__main__":
    main()
