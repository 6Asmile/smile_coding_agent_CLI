"""在线验收：自然语言长文档请求能自行形成完整 write_file 参数。

此脚本刻意不把 path/content 交给用户输入，也不会修改 workspaces/s01：
它使用临时工作区，并只在本次受控验收中自动批准模型已经生成的写入参数。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent import agent_loop, workspace_tools

DOCUMENT_NAME = "memgpt_memory_architecture.md"
NATURAL_LANGUAGE_TASK = f"""
请在当前工作区创建一篇中文 Markdown 技术文章，文件名必须是 {DOCUMENT_NAME}。
主题是 MemGPT 的记忆系统架构；文章必须解释核心记忆、召回/归档记忆、
上下文窗口与分页思想，并用 Mermaid 分别可视化：总体架构、上下文压缩、
对话中选取记忆并插入 Prompt 的链路。创建后读取该文件，核对已经真实写入。
不要要求用户提供 JSON、path 或 content；请你自己从这段自然语言中生成工具参数。
""".strip()


def main() -> None:
    """在隔离目录中验证自然语言到 Markdown 写入的完整闭环。"""

    approvals: list[tuple[str, dict[str, Any], str]] = []

    def approve_for_controlled_online_test(
        tool_name: str,
        tool_input: dict[str, Any],
        reason: str,
    ) -> bool:
        """只记录模型实际生成的写入参数，并批准临时工作区动作。"""

        approvals.append((tool_name, dict(tool_input), reason))
        return True

    original_workspace_root = workspace_tools.WORKSPACE_ROOT
    original_roots = {
        "memory": agent_loop.DEFAULT_MEMORY_ROOT,
        "task": agent_loop.DEFAULT_TASK_ROOT,
        "cron": agent_loop.DEFAULT_CRON_ROOT,
        "mailbox": agent_loop.DEFAULT_MAILBOX_ROOT,
        "worktree": agent_loop.DEFAULT_WORKTREES_ROOT,
        "workflow": agent_loop.DEFAULT_WORKFLOW_ROOT,
    }
    original_approval_callback = agent_loop.request_user_approval

    try:
        with tempfile.TemporaryDirectory(
            prefix="coding-agent-natural-document-online-"
        ) as temp_directory:
            temporary_root = Path(temp_directory)
            workspace_tools.WORKSPACE_ROOT = temporary_root
            agent_loop.DEFAULT_MEMORY_ROOT = temporary_root / ".memory"
            agent_loop.DEFAULT_TASK_ROOT = temporary_root / ".tasks"
            agent_loop.DEFAULT_CRON_ROOT = temporary_root / ".cron"
            agent_loop.DEFAULT_MAILBOX_ROOT = temporary_root / ".mailboxes"
            agent_loop.DEFAULT_WORKTREES_ROOT = temporary_root / ".worktrees"
            agent_loop.DEFAULT_WORKFLOW_ROOT = temporary_root / ".workflows"
            agent_loop.request_user_approval = approve_for_controlled_online_test

            answer = agent_loop.run_agent(NATURAL_LANGUAGE_TASK)

            article_path = temporary_root / DOCUMENT_NAME
            if not article_path.is_file():
                raise AssertionError(f"真实模型没有创建 {DOCUMENT_NAME}")

            article = article_path.read_text(encoding="utf-8")
            if "MemGPT" not in article:
                raise AssertionError("生成的文章未包含 MemGPT 主题")
            if article.count("```mermaid") < 3:
                raise AssertionError("生成的文章未包含三张要求的 Mermaid 图")
            if len(article.strip()) < 1_500:
                raise AssertionError("生成的文章过短，不能视为完整技术文章")
    finally:
        workspace_tools.WORKSPACE_ROOT = original_workspace_root
        agent_loop.DEFAULT_MEMORY_ROOT = original_roots["memory"]
        agent_loop.DEFAULT_TASK_ROOT = original_roots["task"]
        agent_loop.DEFAULT_CRON_ROOT = original_roots["cron"]
        agent_loop.DEFAULT_MAILBOX_ROOT = original_roots["mailbox"]
        agent_loop.DEFAULT_WORKTREES_ROOT = original_roots["worktree"]
        agent_loop.DEFAULT_WORKFLOW_ROOT = original_roots["workflow"]
        agent_loop.request_user_approval = original_approval_callback

    write_approvals = [approval for approval in approvals if approval[0] == "write_file"]
    if len(write_approvals) != 1:
        raise AssertionError(f"期望一次 write_file 审批，实际得到 {len(write_approvals)} 次")

    _, tool_input, reason = write_approvals[0]
    if tool_input.get("path") != DOCUMENT_NAME:
        raise AssertionError(f"模型没有自行生成正确文件名：{tool_input.get('path')!r}")
    content = tool_input.get("content")
    if not isinstance(content, str) or len(content.strip()) < 1_500:
        raise AssertionError("模型没有在 write_file 中生成完整文章 content")
    if DOCUMENT_NAME not in reason:
        raise AssertionError("审批预览没有展示模型实际生成的写入路径")

    print("\n===== 自然语言文档创建在线验收 =====")
    print("[PASS] 用户只提供自然语言目标，没有手写工具 JSON")
    print("[PASS] 真实模型自行生成了非空 path 和完整 content")
    print("[PASS] 真实模型只触发一次 write_file 审批")
    print("[PASS] 临时工作区已创建 MemGPT Markdown 文章和三张 Mermaid 图")
    print("[PASS] 创建后闭环读取与最终回答已完成")
    print("临时工作区和 Harness 状态目录将在脚本结束后自动删除")
    print("\n模型最终回答：")
    print(answer)


if __name__ == "__main__":
    main()
