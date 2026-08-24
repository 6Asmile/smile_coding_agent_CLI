"""离线验证 Extraction 与 Consolidation 的 Agent 后处理集成。"""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.agent_loop import run_memory_extraction_safely
from coding_agent.memory.consolidation_pipeline import (
    MemoryConsolidationPipelineResult,
)
from coding_agent.memory.file_store import FileMemoryStore


def check(condition: bool, message: str) -> None:
    """输出统一断言。"""

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


class FakeExtractor:
    """只用于满足安全包装器的调用边界。"""

    def __call__(self, **_: object) -> str:
        return "[]"


class FakeConsolidator:
    """只用于确认对象被正确传给 Pipeline。"""

    def __call__(self, **_: object) -> str:
        return "[]"


def extraction_result(*, stored_count: int) -> SimpleNamespace:
    """构造安全包装器实际读取的 Extraction 结果字段。"""

    return SimpleNamespace(
        status="completed",
        dialogue_chars=100,
        candidates=(),
        catalog_index_rebuilt=False,
        failure_reason=None,
        persistence=SimpleNamespace(
            decisions=tuple(object() for _ in range(stored_count)),
            stored_records=tuple(object() for _ in range(stored_count)),
            index_rebuilt=stored_count > 0,
        ),
    )


def consolidation_result() -> MemoryConsolidationPipelineResult:
    """构造一个低于阈值的合法整理结果。"""

    return MemoryConsolidationPipelineResult(
        status="skipped_below_threshold",
        input_record_count=1,
        output_record_count=1,
        merged_record_count=0,
        updated_record_count=0,
        drafts=(),
        persisted_records=(),
    )


def main() -> None:
    """执行 Agent 后处理集成验证。"""

    with tempfile.TemporaryDirectory(
        prefix="coding-agent-memory-integration-"
    ) as temp_directory:
        store = FileMemoryStore(Path(temp_directory))
        extractor = FakeExtractor()
        consolidator = FakeConsolidator()
        messages = [
            {"role": "user", "content": "测试"},
            {"role": "assistant", "content": "完成"},
        ]

        with (
            patch(
                "coding_agent.agent_loop.extract_and_persist_memories",
                return_value=extraction_result(stored_count=0),
            ),
            patch(
                "coding_agent.agent_loop.consolidate_memories_if_needed"
            ) as consolidate_mock,
        ):
            result = run_memory_extraction_safely(
                store=store,
                messages=messages,
                extractor=extractor,
                consolidator=consolidator,
            )

        check(
            result is not None,
            "没有新增记录时 Extraction 结果正常返回",
        )
        check(
            consolidate_mock.call_count == 0,
            "没有新增持久记忆时不触发 Consolidation",
        )

        with (
            patch(
                "coding_agent.agent_loop.extract_and_persist_memories",
                return_value=extraction_result(stored_count=1),
            ),
            patch(
                "coding_agent.agent_loop.consolidate_memories_if_needed",
                return_value=consolidation_result(),
            ) as consolidate_mock,
        ):
            result = run_memory_extraction_safely(
                store=store,
                messages=messages,
                extractor=extractor,
                consolidator=consolidator,
            )

        check(
            result is not None,
            "新增记录后 Extraction 结果正常返回",
        )
        check(
            consolidate_mock.call_count == 1,
            "本轮新增持久记忆后触发一次 Consolidation",
        )
        check(
            consolidate_mock.call_args.kwargs["consolidator"]
            is consolidator,
            "Agent 后处理把独立 Consolidator 传入 Pipeline",
        )

        with (
            patch(
                "coding_agent.agent_loop.extract_and_persist_memories",
                return_value=extraction_result(stored_count=1),
            ),
            patch(
                "coding_agent.agent_loop.consolidate_memories_if_needed",
                side_effect=OSError("测试 Memory 维护故障"),
            ),
        ):
            result = run_memory_extraction_safely(
                store=store,
                messages=messages,
                extractor=extractor,
                consolidator=consolidator,
            )

        check(
            result is None,
            "主答案生成后的 Memory 维护故障被安全边界隔离",
        )
        check(
            messages
            == [
                {"role": "user", "content": "测试"},
                {"role": "assistant", "content": "完成"},
            ],
            "Memory 后处理不会修改主 Agent messages",
        )

    print("\nMemory Consolidation Agent 集成离线验证通过")
    print("本次验证未调用 LLM，也未修改真实 .memory")


if __name__ == "__main__":
    main()
