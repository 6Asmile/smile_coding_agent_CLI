"""Coding Agent 的结构化任务计划。"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

# 单个任务最多允许八个计划项。
# 计划过长通常说明任务应该被拆分，而不是继续增加 Todo。
MAX_PLAN_ITEMS = 8

# 单个计划项的最大字符数。
MAX_PLAN_ITEM_CHARS = 200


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
