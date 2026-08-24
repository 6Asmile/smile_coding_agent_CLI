"""Coding Agent 的结构化任务计划。"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

# 单个任务最多允许八个计划项。
# 计划过长通常说明任务应该被拆分，而不是继续增加 Todo。
MAX_PLAN_ITEMS = 8

# 单个计划项的最大字符数。
MAX_PLAN_ITEM_CHARS = 200

# 存在活动 Plan 时，连续多少个工具调用轮次
# 没有成功更新计划，才向模型注入一次提醒。
PLAN_REMINDER_TOOL_ROUNDS = 3


PLAN_REMINDER_TEXT = """
<plan-reminder>
你已经连续 3 个工具调用轮次没有更新任务计划。

如果当前是包含多个步骤的复杂任务，请：
1. 检查原计划是否仍然正确；
2. 使用 update_plan 更新已完成、进行中和待处理任务；
3. 再继续执行后续操作。

如果当前只是简单任务，可以忽略本提醒并直接完成。
</plan-reminder>
""".strip()


class PlanReminderTracker:
    """
    在 Plan 活动期间，记录模型连续多少个工具调用轮次没有更新计划。

    注意这里统计的是“工具调用轮次”，不是单个工具数量。
    同一轮即使并行调用三个工具，也只计算一个轮次。
    """

    def __init__(
        self,
        reminder_interval: int = PLAN_REMINDER_TOOL_ROUNDS,
    ) -> None:
        if reminder_interval < 1:
            raise ValueError("计划提醒间隔必须大于等于 1")

        self._reminder_interval = reminder_interval
        self._rounds_since_plan_update = 0

    @property
    def rounds_since_plan_update(self) -> int:
        """返回距离上一次成功更新计划经过的工具轮次数。"""

        return self._rounds_since_plan_update

    def observe_tool_round(
        self,
        *,
        plan_updated: bool,
        plan_active: bool,
    ) -> str | None:
        """
        观察一个已经完成的工具调用轮次。

        plan_active 由 PlanStore 的真实状态提供，不能仅根据本轮
        是否出现 update_plan 推断；否则纯 Task System 链路会误报。

        返回 None：
            当前不需要提醒。

        返回字符串：
            应把提醒作为文本块追加到本轮工具结果中。
        """

        if not plan_active:
            # 没有计划，或者计划已经全部完成时，
            # 普通工具轮次不应该触发“计划未更新”提醒。
            # 同时清除旧计数，避免下一份计划继承历史轮次。
            self._rounds_since_plan_update = 0
            return None

        if plan_updated:
            # 只有成功更新计划，才能把计数器清零。
            self._rounds_since_plan_update = 0
            return None

        self._rounds_since_plan_update += 1

        if (
            self._rounds_since_plan_update
            < self._reminder_interval
        ):
            return None

        # 提醒已经产生，重新开始计算下一组连续轮次。
        self._rounds_since_plan_update = 0
        return PLAN_REMINDER_TEXT

class PlanStatus(StrEnum):
    """计划项允许的状态。"""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


@dataclass(frozen=True, slots=True)
class PlanItem:
    """一个不可变的计划项。"""

    item_id: str
    content: str
    status: PlanStatus


class PlanStore:
    """
    保存当前一次 Agent 运行中的计划。

    每次 run_agent 都应创建独立 PlanStore，
    避免不同用户或不同任务共享全局计划。
    """

    def __init__(self) -> None:
        self._items: dict[str, PlanItem] = {}

    @property
    def has_active_plan(self) -> bool:
        """返回当前是否存在至少一个尚未完成的计划项。"""

        return any(
            item.status != PlanStatus.COMPLETED
            for item in self._items.values()
        )

    def update(
        self,
        raw_items: list[dict[str, Any]],
    ) -> str:
        """验证并整体更新当前计划。"""

        if not raw_items:
            raise ValueError("计划至少包含一个任务项")

        if len(raw_items) > MAX_PLAN_ITEMS:
            raise ValueError(
                f"计划最多包含 {MAX_PLAN_ITEMS} 个任务项"
            )

        next_items: list[PlanItem] = []
        seen_ids: set[str] = set()

        allowed_fields = {
            "id",
            "content",
            "status",
        }

        for index, raw_item in enumerate(
            raw_items,
            start=1,
        ):
            if not isinstance(raw_item, dict):
                raise TypeError(
                    f"第 {index} 个计划项必须是对象"
                )

            unknown_fields = (
                set(raw_item) - allowed_fields
            )
            if unknown_fields:
                unknown_names = ", ".join(
                    sorted(unknown_fields)
                )
                raise ValueError(
                    f"第 {index} 个计划项包含未知字段："
                    f"{unknown_names}"
                )

            try:
                raw_id = raw_item["id"]
                raw_content = raw_item["content"]
                raw_status = raw_item["status"]
            except KeyError as error:
                raise ValueError(
                    f"第 {index} 个计划项缺少字段："
                    f"{error.args[0]}"
                ) from error

            if not isinstance(raw_id, str):
                raise TypeError(
                    f"第 {index} 个计划项的 id 必须是字符串"
                )

            item_id = raw_id.strip()

            if not item_id:
                raise ValueError(
                    f"第 {index} 个计划项的 id 不能为空"
                )

            if len(item_id) > 50:
                raise ValueError(
                    f"第 {index} 个计划项的 id 不能超过 50 个字符"
                )

            if item_id in seen_ids:
                raise ValueError(
                    f"计划项 id 重复：{item_id}"
                )

            seen_ids.add(item_id)

            if not isinstance(raw_content, str):
                raise TypeError(
                    f"第 {index} 个计划项的 content 必须是字符串"
                )

            content = raw_content.strip()

            if not content:
                raise ValueError(
                    f"第 {index} 个计划项的 content 不能为空"
                )

            if len(content) > MAX_PLAN_ITEM_CHARS:
                raise ValueError(
                    f"第 {index} 个计划项内容不能超过 "
                    f"{MAX_PLAN_ITEM_CHARS} 个字符"
                )

            try:
                status = PlanStatus(raw_status)
            except (TypeError, ValueError) as error:
                allowed_statuses = ", ".join(
                    status.value
                    for status in PlanStatus
                )

                raise ValueError(
                    f"第 {index} 个计划项状态非法，"
                    f"允许值：{allowed_statuses}"
                ) from error

            previous_item = self._items.get(item_id)

            # 已完成任务不能重新退回处理中或待处理。
            if (
                previous_item is not None
                and previous_item.status
                == PlanStatus.COMPLETED
                and status != PlanStatus.COMPLETED
            ):
                raise ValueError(
                    f"已完成的计划项不能回退：{item_id}"
                )

            next_items.append(
                PlanItem(
                    item_id=item_id,
                    content=content,
                    status=status,
                )
            )

        in_progress_count = sum(
            item.status == PlanStatus.IN_PROGRESS
            for item in next_items
        )

        if in_progress_count > 1:
            raise ValueError(
                "同一时间最多只能有一个 in_progress 计划项"
            )

        self._items = {
            item.item_id: item
            for item in next_items
        }

        return self.render()

    def render(self) -> str:
        """把当前计划转换为适合模型阅读的文本。"""

        if not self._items:
            return "当前没有任务计划"

        status_marks = {
            PlanStatus.PENDING: "[ ]",
            PlanStatus.IN_PROGRESS: "[>]",
            PlanStatus.COMPLETED: "[x]",
        }

        lines = ["当前任务计划："]

        for item in self._items.values():
            lines.append(
                f"{status_marks[item.status]} "
                f"{item.item_id}: {item.content} "
                f"({item.status.value})"
            )

        completed_count = sum(
            item.status == PlanStatus.COMPLETED
            for item in self._items.values()
        )

        lines.append(
            f"进度：{completed_count}/{len(self._items)}"
        )

        return "\n".join(lines)
