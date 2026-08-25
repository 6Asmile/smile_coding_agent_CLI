"""宿主可信 Workflow Registry。"""

from __future__ import annotations

from coding_agent.workflows.errors import WorkflowInputError
from coding_agent.workflows.models import WorkflowDefinition


class WorkflowRegistry:
    """保存可供模型按名称选择、但不能动态上传的工作流。"""

    def __init__(self) -> None:
        self._definitions: dict[str, WorkflowDefinition] = {}

    def register(self, definition: WorkflowDefinition) -> None:
        name = definition.metadata.name
        if name in self._definitions:
            raise WorkflowInputError(f"Workflow 已注册：{name}")
        self._definitions[name] = definition

    def get(self, name: str) -> WorkflowDefinition:
        definition = self._definitions.get(name)
        if definition is None:
            available = "、".join(sorted(self._definitions)) or "无"
            raise WorkflowInputError(f"未知 Workflow：{name}；可用项：{available}")
        return definition

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._definitions))

    def catalog_text(self) -> str:
        if not self._definitions:
            return "当前没有已注册 Workflow。"
        return "\n".join(
            f"- {item.metadata.name}: {item.metadata.description}"
            for item in sorted(
                self._definitions.values(),
                key=lambda current: current.metadata.name,
            )
        )
