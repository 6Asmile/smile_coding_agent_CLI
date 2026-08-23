"""离线验证 Explorer 委派预算。"""

from coding_agent.delegation import (
    MAX_EXPLORER_TASK_CHARS,
    ExplorerDelegator,
)


def main() -> None:
    """不调用模型，验证委派次数和输入边界。"""

    received_tasks: list[str] = []

    def fake_explorer_runner(task: str) -> str:
        """记录任务并返回假的调查报告。"""

        received_tasks.append(task)
        return "Explorer 假调查报告"

    delegator = ExplorerDelegator(
        runner=fake_explorer_runner,
    )

    first_report = delegator.delegate(
        "  请调查 hello 函数的定义和返回值。  "
    )

    assert first_report == "Explorer 假调查报告"
    assert received_tasks == [
        "请调查 hello 函数的定义和返回值。"
    ]
    assert delegator.used_calls == 1

    print("[PASS] 第一次委派成功")
    print("[PASS] 委派任务已经去除首尾空白")
    print("[PASS] 第一次委派正确消耗一次预算")

    try:
        delegator.delegate(
            "请再次调查同一个问题。"
        )
    except ValueError as error:
        assert "委派次数已经耗尽" in str(error)
    else:
        raise AssertionError(
            "第二次委派应该被预算拒绝"
        )

    assert received_tasks == [
        "请调查 hello 函数的定义和返回值。"
    ]

    print("[PASS] 第二次委派被拒绝")
    print("[PASS] 被拒绝的委派没有进入 Explorer Runner")

    empty_delegator = ExplorerDelegator(
        runner=fake_explorer_runner,
    )

    try:
        empty_delegator.delegate("   ")
    except ValueError as error:
        assert "不能为空" in str(error)
    else:
        raise AssertionError(
            "空委派任务应该被拒绝"
        )

    print("[PASS] 空委派任务被拒绝")

    oversized_delegator = ExplorerDelegator(
        runner=fake_explorer_runner,
    )

    oversized_task = "调" * (
        MAX_EXPLORER_TASK_CHARS + 1
    )

    try:
        oversized_delegator.delegate(
            oversized_task
        )
    except ValueError as error:
        assert "任务过长" in str(error)
    else:
        raise AssertionError(
            "超长委派任务应该被拒绝"
        )

    print("[PASS] 超长委派任务被拒绝")
    print("[PASS] Explorer 委派预算离线验证通过")


if __name__ == "__main__":
    main()