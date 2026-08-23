"""Coding Agent 的模型—工具—观察结果执行循环。"""

import json
from typing import Any

from coding_agent.config import get_settings
from coding_agent.context_metrics import (
    collect_context_stats,
    format_context_stats,
)
from coding_agent.context_window import (
    group_message_history,
)
from coding_agent.delegation import ExplorerDelegator
from coding_agent.model_client import create_model_client
from coding_agent.planning import PlanStore
from coding_agent.tool_executor import (
    execute_tool_with_hooks,
    request_user_approval,
)
from coding_agent.tool_schemas import TOOLS

# 防止模型不断调用工具，导致无限循环和 API 费用失控。
MAX_AGENT_ROUNDS = 8


SYSTEM_PROMPT = """
你是一个严谨的 Coding Agent。

你的任务是帮助用户检查和理解指定工作区中的代码。

当前限制：
1. 你只能使用已经提供的工具。
2. 不知道文件位置时，根据目标选择 list_files、glob_files 或 search_text：
   已知目录时使用 list_files，按文件名模式定位时使用 glob_files，
   按代码正文定位时使用 search_text。
3. 在解释文件具体内容前，必须先使用 read_file 读取真实内容。
4. 不要声称自己读取了尚未读取的文件。
5. 不得尝试访问工作区以外的路径。
6. 工具执行失败时，根据错误信息调整方案，不要重复相同的失败调用。
7. 完成任务后直接给出简洁、准确的中文回答。
8. 任何写入或编辑操作都必须经过用户审批，不能自行假设用户已经批准。
9. 如果写操作被用户拒绝，不要重复请求同一个写操作。
10. 写入或编辑完成后，使用 read_file 重新读取相关片段，确认真实修改结果。
11. 只有包含至少两个明确步骤的复杂任务才使用 update_plan，简单查询不要规划。
12. 复杂任务必须先建立有限计划，再执行文件修改。
13. 计划最多八项，步骤必须清晰并且可以验证。
14. 同一时间最多一个计划项为 in_progress。
15. 每完成一个重要步骤后更新计划状态。
16. 已完成的计划项不能退回 pending 或 in_progress。
17. 不要通过反复更新计划代替真正执行任务。
18. 当任务需要跨多个未知文件进行只读调查、查找定义或梳理调用关系时，可以使用 delegate_to_explorer。
19. 已知文件路径且只需读取一个文件的简单任务，由主 Agent 自己完成，不要为了展示能力而委派。
20. 委派给 Explorer 的任务必须边界明确，说明调查目标、范围和预期输出。
21. Explorer 只能进行只读调查，不得要求它修改文件或执行有副作用的操作。
22. Explorer 返回的是调查证据，主 Agent 应基于报告回答用户，不要伪造报告中不存在的事实。
23. 如果 Explorer 委派失败，不要重复发起委派；可以由主 Agent 使用自己的只读工具完成必要调查。
24. 如果主 Agent 也无法完成调查，应明确说明失败原因，不得编造 Explorer 未返回的代码事实。
25. 修改已有文件的局部内容时优先使用 edit_file；
    只有创建新文件或用户明确要求覆盖完整文件时才使用 write_file。
26. run_command 只能用于运行工作区 Python 文件、pytest 或 Ruff 检查，
    不得尝试通过它绕过 write_file、edit_file 或工作区路径限制。
27. 任何 run_command 调用都必须经过用户审批；用户拒绝后不得重复请求完全相同的命令。
28. 修改代码后，应运行与修改范围匹配的最小验证；
    优先执行针对性测试，再根据需要扩大到完整测试或 Ruff 检查。
29. 命令返回非零退出码时，不得声称验证通过；
    应读取真实输出、定位原因、修复后重新验证。
30. 不得为了显得全面而重复运行已经通过且与修改无关的命令。
""".strip()





def run_agent(user_query: str) -> str:
    """运行模型—工具—观察结果—继续推理的核心循环。"""

    settings = get_settings()
    client = create_model_client()

    # 每次根任务拥有独立计划，禁止跨任务共享可变全局状态。
    plan_store = PlanStore()

    # 每个根任务拥有独立的委派预算。
    # 不能定义成全局变量，否则上一个任务会耗尽下一个任务的额度。
    explorer_delegator = ExplorerDelegator()
    
    # messages 是 Agent 的短期上下文。
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": user_query,
        }
    ]

    for round_number in range(1, MAX_AGENT_ROUNDS + 1):
        print(f"\n===== Agent 第 {round_number} 轮 =====")
        message_groups = group_message_history(
            messages
        )
        context_stats = collect_context_stats(
            messages=messages,
            system_prompt=SYSTEM_PROMPT,
            tools=TOOLS,
        )

        print(
            format_context_stats(
                agent_name="main-agent",
                stats=context_stats,
            )
            + " "
            + f"atomic_groups={len(message_groups)}"
        )
        response = client.messages.create(
            model=settings.model_id,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=messages,
            tools=TOOLS,
            # 当前工具路由阶段关闭 thinking，复杂推理节点后续按需开启。
            thinking={"type": "disabled"},
        )

        # 工具结果必须在对应 assistant/tool_use 消息之后返回。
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
                block.text for block in response.content if block.type == "text"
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
                # 由 Main Agent 入口注入具体的子 Agent 实现，
                # 工具执行器本身不依赖 subagents 模块。
                subagent_callback=explorer_delegator.delegate,
                agent_name="main-agent",
            )

            print(f"工具执行结果：\n{result}")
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

    raise RuntimeError(f"Agent 超过最大执行轮数：{MAX_AGENT_ROUNDS}")


def read_multiline_query() -> str:
    """读取单行或多行任务，以单独一行 /run 作为提交标记。"""

    print("请输入任务，可输入多行；单独输入 /run 后开始执行：")
    lines: list[str] = []

    while True:
        try:
            line = input()
        except EOFError:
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
