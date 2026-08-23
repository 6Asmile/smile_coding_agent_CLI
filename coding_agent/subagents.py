"""Coding Agent 的受限子 Agent。"""

import json
from typing import Any

from anthropic import APIError

from coding_agent.config import get_settings
from coding_agent.context.metrics import (
    collect_context_stats,
    format_context_stats,
)
from coding_agent.context.protocol import (
    group_message_history,
)
from coding_agent.errors import SubagentExecutionError
from coding_agent.model_client import create_model_client
from coding_agent.tool_executor import execute_tool_with_hooks
from coding_agent.tool_schemas import TOOLS

# 子 Agent 只能使用只读工具。
# 即使主 Agent 后续增加写文件、执行命令等工具，
# Explorer Agent 也不会自动继承这些高风险能力。
EXPLORER_TOOL_NAMES = frozenset(
    {
        "list_files",
        "glob_files",
        "read_file",
        "search_text",
    }
)

# 从公共工具定义中筛选出 Explorer 可以看到的工具。
# 权限隔离首先发生在“模型能看到哪些工具”这一层。
EXPLORER_TOOLS = [
    tool
    for tool in TOOLS
    if tool["name"] in EXPLORER_TOOL_NAMES
]

# 子 Agent 的工作应该足够小，不能无限调查。
MAX_EXPLORER_ROUNDS = 8


EXPLORER_SYSTEM_PROMPT = """
你是一个只读的代码调查子 Agent，名称为 Explorer Agent。

你的职责是针对父 Agent 委派的明确问题，调查当前工作区中的真实代码，
然后返回简洁、可核对的调查报告。

必须遵守以下规则：

1. 只能使用已经提供的只读工具。
2. 不知道文件位置时，根据目标选择 list_files、glob_files 或 search_text：
   已知目录时使用 list_files，按文件名模式定位时使用 glob_files，
   按代码正文定位时使用 search_text。
3. 在说明具体代码前，必须使用 read_file 读取真实内容。
4. 不得写入、创建、覆盖或删除任何文件。
5. 不得请求人工审批。
6. 不得创建计划。
7. 不得继续委派给其他 Agent。
8. 不得访问工作区以外的路径。
9. 工具调用失败后，应根据错误调整方法，不要重复完全相同的失败调用。
10. 达到任务停止条件后必须立即返回报告，不得为了显得全面而继续搜索。
11. 如果精确搜索只得到一个定义位置，并且已经读取该定义的真实代码，通常视为证据充分。
12. 源代码是主要证据；README、说明文档和 Agent 之前生成的总结不能替代源代码，也不要把派生文档作为不必要的二次佐证。
13. 只有存在多个定义、动态注册、继承覆盖或任务明确要求完整调用关系时，才继续扩大搜索范围。
14. 最终报告必须区分“从代码确认的事实”和“基于事实的推断”。
15. 尽可能给出相关文件路径和行号。
""".strip()


def run_explorer_subagent(task: str) -> str:
    """
    运行一个上下文独立、只读、轮数受限的 Explorer 子 Agent。

    参数 task 应该是父 Agent 已经拆分好的调查任务，
    而不是用户完整对话历史。
    """

    normalized_task = task.strip()

    if not normalized_task:
        raise ValueError("Explorer 子 Agent 的任务不能为空")

    settings = get_settings()
    client = create_model_client()

    # 子 Agent 拥有独立上下文。
    # 它看不到 Main Agent 的完整 messages，
    # 只能看到父 Agent 明确传入的调查任务。
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": normalized_task,
        }
    ]

    for round_number in range(1, MAX_EXPLORER_ROUNDS + 1):
        print(
            f"\n===== Explorer Agent 第 {round_number} 轮 ====="
        )
        message_groups = group_message_history(
            messages
        )
        context_stats = collect_context_stats(
            messages=messages,
            system_prompt=EXPLORER_SYSTEM_PROMPT,
            tools=EXPLORER_TOOLS,
        )

        print(
            format_context_stats(
                agent_name="explorer-agent",
                stats=context_stats,
            )
            + " "
            + f"atomic_groups={len(message_groups)}"
        )
        
        try:
            response = client.messages.create(
                model=settings.model_id,
                max_tokens=1024,
                system=EXPLORER_SYSTEM_PROMPT,
                messages=messages,
                tools=EXPLORER_TOOLS,
                # Explorer 当前主要负责工具路由和代码信息提取，
                # 暂时没有必要启用 thinking 模式。
                thinking={"type": "disabled"},
            )
        except APIError as error:
            # 不把完整供应商错误暴露给模型，
            # 避免泄漏 URL、请求信息或其他内部细节。
            raise SubagentExecutionError(
                f"Explorer 模型服务调用失败：{type(error).__name__}"
            ) from error

        # 必须把模型本轮完整响应放入子 Agent 自己的上下文。
        messages.append(
            {
                "role": "assistant",
                "content": response.content,
            }
        )

        tool_use_blocks = []

        for content_block in response.content:
            if content_block.type == "text":
                print(
                    "Explorer 输出："
                    f"{content_block.text}"
                )

            elif content_block.type == "tool_use":
                tool_use_blocks.append(content_block)

                print(
                    "Explorer 请求工具："
                    f"{content_block.name} "
                    f"{json.dumps(content_block.input, ensure_ascii=False)}"
                )

        # 没有工具调用，表示子 Agent 已经形成调查结论。
        if not tool_use_blocks:
            final_text_parts = [
                block.text
                for block in response.content
                if block.type == "text"
            ]

            final_report = "\n".join(
                final_text_parts
            ).strip()

            if not final_report:
                raise SubagentExecutionError(
                    "Explorer 已结束执行，但没有返回调查报告"
                )

            return final_report

        tool_results: list[dict[str, Any]] = []

        for tool_use in tool_use_blocks:
            # Explorer 只拥有只读工具，因此：
            # 1. 不传人工审批回调；
            # 2. 不创建 PlanStore；
            # 3. 权限策略仍然会做第二层校验。
            result, is_error = execute_tool_with_hooks(
                tool_call_id=tool_use.id,
                tool_name=tool_use.name,
                tool_input=tool_use.input,
                agent_round=round_number,
                approval_callback=None,
                plan_store=None,
                agent_name="explorer-agent",
            )

            print(
                f"Explorer 工具执行结果：\n{result}"
            )

            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": result,
                    "is_error": is_error,
                }
            )

        # Anthropic 协议要求工具结果作为 user 消息返回。
        messages.append(
            {
                "role": "user",
                "content": tool_results,
            }
        )

    raise SubagentExecutionError(
        "Explorer 子 Agent 超过最大执行轮数："
        f"{MAX_EXPLORER_ROUNDS}"
    )
