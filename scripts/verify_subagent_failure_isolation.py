"""离线验证子 Agent 失败隔离。"""

from coding_agent.delegation import ExplorerDelegator
from coding_agent.errors import SubagentExecutionError
from coding_agent.tool_executor import execute_tool_with_hooks


def main() -> None:
    """区分预期子 Agent 失败和未知程序缺陷。"""

    def expected_failure_runner(
        task: str,
    ) -> str:
        """模拟已知的模型服务失败。"""

        raise SubagentExecutionError(
            "模拟模型服务超时"
        )

    delegator = ExplorerDelegator(
        runner=expected_failure_runner,
    )

    result, is_error = execute_tool_with_hooks(
        tool_call_id="expected-failure-1",
        tool_name="delegate_to_explorer",
        tool_input={
            "task": "请调查 hello 函数的定义。",
        },
        agent_round=1,
        subagent_callback=delegator.delegate,
    )

    assert is_error is True
    assert (
        result
        == "Explorer 子 Agent 执行失败："
        "模拟模型服务超时"
    )
    assert delegator.used_calls == 1

    print("[PASS] 已知子 Agent 失败被转换为工具错误")
    print("[PASS] 失败的委派仍然消耗一次预算")

    # 第一次失败已经消耗了唯一一次委派额度。
    second_result, second_is_error = execute_tool_with_hooks(
        tool_call_id="expected-failure-2",
        tool_name="delegate_to_explorer",
        tool_input={
            "task": "请再次调查同一个问题。",
        },
        agent_round=2,
        subagent_callback=delegator.delegate,
    )

    assert second_is_error is True
    assert "委派次数已经耗尽" in second_result

    print("[PASS] 失败后不能无限重复委派")

    def programming_bug_runner(
        task: str,
    ) -> str:
        """模拟子 Agent 内部存在真实程序缺陷。"""

        raise AssertionError(
            "模拟程序缺陷"
        )

    bug_delegator = ExplorerDelegator(
        runner=programming_bug_runner,
    )

    try:
        execute_tool_with_hooks(
            tool_call_id="programming-bug",
            tool_name="delegate_to_explorer",
            tool_input={
                "task": "触发模拟程序缺陷。",
            },
            agent_round=1,
            subagent_callback=bug_delegator.delegate,
        )
    except AssertionError as error:
        assert str(error) == "模拟程序缺陷"
    else:
        raise AssertionError(
            "未知程序缺陷不应该被工具执行器吞掉"
        )

    print("[PASS] 未知程序缺陷继续向上抛出")
    print("[PASS] 子 Agent 失败隔离验证通过")


if __name__ == "__main__":
    main()