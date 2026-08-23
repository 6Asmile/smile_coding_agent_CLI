"""在线验证 Main Agent 到 Explorer Agent 的完整委派链。"""

from coding_agent.agent_loop import run_agent


def main() -> None:
    """要求 Main Agent 显式委派一个只读代码调查任务。"""

    answer = run_agent(
        user_query=(
            "请把下面的代码调查任务委派给 Explorer Agent，"
            "不要由主 Agent 自己调用 read_file："
            "找到 hello 函数的定义，读取真实代码，"
            "并说明文件路径、用途和返回值。"
            "主 Agent 收到 Explorer 报告后，再向我总结结果。"
        )
    )

    print("\n===== Main Agent 最终答案 =====")
    print(answer)


if __name__ == "__main__":
    main()