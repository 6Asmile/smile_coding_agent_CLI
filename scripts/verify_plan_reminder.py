"""离线验证计划提醒状态机。"""

from coding_agent.planning import (
    PLAN_REMINDER_TEXT,
    PlanReminderTracker,
)


def check(
    condition: bool,
    message: str,
) -> None:
    """输出统一的验证结果。"""

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def verify_initial_state() -> None:
    """验证提醒器的初始状态。"""

    tracker = PlanReminderTracker()

    check(
        tracker.rounds_since_plan_update == 0,
        "初始未更新计划轮次为 0",
    )


def verify_third_round_reminder() -> None:
    """验证连续三轮未更新计划后产生提醒。"""

    tracker = PlanReminderTracker()

    first_result = tracker.observe_tool_round(
        plan_updated=False,
    )

    check(
        first_result is None,
        "第一次未更新计划时不产生提醒",
    )
    check(
        tracker.rounds_since_plan_update == 1,
        "第一次未更新后计数为 1",
    )

    second_result = tracker.observe_tool_round(
        plan_updated=False,
    )

    check(
        second_result is None,
        "第二次未更新计划时不产生提醒",
    )
    check(
        tracker.rounds_since_plan_update == 2,
        "第二次未更新后计数为 2",
    )

    third_result = tracker.observe_tool_round(
        plan_updated=False,
    )

    check(
        third_result == PLAN_REMINDER_TEXT,
        "第三次未更新计划时产生提醒",
    )
    check(
        tracker.rounds_since_plan_update == 0,
        "产生提醒后计数器重新归零",
    )


def verify_successful_plan_update_resets_counter() -> None:
    """验证成功更新计划会立即清零计数。"""

    tracker = PlanReminderTracker()

    tracker.observe_tool_round(
        plan_updated=False,
    )
    tracker.observe_tool_round(
        plan_updated=False,
    )

    check(
        tracker.rounds_since_plan_update == 2,
        "更新计划前已累计两个工具轮次",
    )

    result = tracker.observe_tool_round(
        plan_updated=True,
    )

    check(
        result is None,
        "成功更新计划时不产生提醒",
    )
    check(
        tracker.rounds_since_plan_update == 0,
        "成功更新计划后计数器归零",
    )


def verify_failed_plan_update_does_not_reset() -> None:
    """
    验证失败的计划更新不能清零。

    Agent Loop 会把失败的 update_plan 映射成
    plan_updated=False，所以这里直接验证该状态。
    """

    tracker = PlanReminderTracker()

    tracker.observe_tool_round(
        plan_updated=False,
    )
    tracker.observe_tool_round(
        plan_updated=False,
    )

    # 这一次代表 update_plan 返回了工具错误。
    third_result = tracker.observe_tool_round(
        plan_updated=False,
    )

    check(
        third_result == PLAN_REMINDER_TEXT,
        "失败的 update_plan 不会阻止第三轮提醒",
    )
    check(
        tracker.rounds_since_plan_update == 0,
        "失败更新触发提醒后计数器重新归零",
    )


def verify_new_cycle_after_reminder() -> None:
    """验证提醒之后可以开始新的三轮周期。"""

    tracker = PlanReminderTracker()

    for _ in range(3):
        tracker.observe_tool_round(
            plan_updated=False,
        )

    next_result = tracker.observe_tool_round(
        plan_updated=False,
    )

    check(
        next_result is None,
        "提醒后的下一个工具轮次不会立即再次提醒",
    )
    check(
        tracker.rounds_since_plan_update == 1,
        "提醒后开始新的计数周期",
    )


def verify_invalid_interval_is_rejected() -> None:
    """验证非法提醒间隔会被拒绝。"""

    try:
        PlanReminderTracker(
            reminder_interval=0,
        )
    except ValueError as error:
        check(
            "大于等于 1" in str(error),
            "零提醒间隔已被拒绝",
        )
        return

    raise AssertionError(
        "reminder_interval=0 本应被拒绝"
    )


def main() -> None:
    """执行全部离线验证。"""

    verify_initial_state()
    verify_third_round_reminder()
    verify_successful_plan_update_resets_counter()
    verify_failed_plan_update_does_not_reset()
    verify_new_cycle_after_reminder()
    verify_invalid_interval_is_rejected()

    print()
    print("计划提醒状态机离线验证通过")
    print("本次验证未调用 LLM，也未修改工作区文件")


if __name__ == "__main__":
    main()