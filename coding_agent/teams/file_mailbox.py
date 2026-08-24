"""基于 JSONL 文件的 Agent Team MessageBus。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Condition, RLock

from coding_agent.teams.errors import (
    TeamMailboxError,
    TeamValidationError,
)
from coding_agent.teams.models import (
    TeamMessage,
    TeamMessageKind,
    validate_agent_name,
)

# 单次等待的上限不是业务超时，
# 而是防止调用方因为错误参数永久阻塞。
MAX_MAILBOX_WAIT_SECONDS = 300.0


def validate_wait_timeout(
    timeout_seconds: object,
) -> float:
    """验证等待 Mailbox 消息的超时时间。"""

    if (
        not isinstance(
            timeout_seconds,
            int | float,
        )
        or isinstance(timeout_seconds, bool)
    ):
        raise TeamValidationError(
            "timeout_seconds 必须是数字"
        )

    normalized = float(timeout_seconds)

    if not (
        0.0
        <= normalized
        <= MAX_MAILBOX_WAIT_SECONDS
    ):
        raise TeamValidationError(
            "timeout_seconds 必须位于 "
            f"0 到 {MAX_MAILBOX_WAIT_SECONDS} "
            "秒之间"
        )

    return normalized


class FileMessageBus:
    """
    使用每个 Agent 一个 JSONL 文件传递团队消息。

    该实现适用于：

    - 单个 Coding Agent 进程；
    - 进程内多个 Teammate 线程；
    - 需要观察和恢复尚未消费的本地消息；
    - 教学和本地开发环境。

    它暂时不提供：

    - 多机器消息分发；
    - 消费者组；
    - 消息 ACK 和重试队列；
    - 跨进程 Condition 唤醒；
    - Broker 级监控和死信队列。
    """

    def __init__(
        self,
        root: Path,
    ) -> None:
        """创建惰性初始化的 FileMessageBus。"""

        if not isinstance(root, Path):
            raise TypeError(
                "Mailbox root 必须是 Path"
            )

        self._root = root.resolve()

        # RLock 同时保护：
        #
        # - JSONL 文件追加；
        # - 收件箱读取和删除；
        # - 同一进程内的线程间状态。
        self._lock = RLock()

        # Condition 复用同一个 RLock。
        #
        # send() 写入后调用 notify_all()，
        # 让处于 IDLE 的 Teammate 及时醒来。
        self._condition = Condition(
            self._lock
        )

    @property
    def root(self) -> Path:
        """返回 Mailbox 根目录。"""

        return self._root

    def _ensure_root(self) -> None:
        """按需创建并验证 Mailbox 根目录。"""

        try:
            self._root.mkdir(
                parents=True,
                exist_ok=True,
            )
        except OSError as error:
            raise TeamMailboxError(
                "无法创建 Mailbox 根目录："
                f"{self._root}"
            ) from error

        if not self._root.is_dir():
            raise TeamMailboxError(
                "Mailbox root 不是目录："
                f"{self._root}"
            )

    def _path_for(
        self,
        agent_name: object,
    ) -> Path:
        """
        返回一个 Agent 对应的安全 Mailbox 路径。

        即使上层已经验证名称，
        文件系统边界仍然必须独立校验。
        """

        normalized_name = validate_agent_name(
            agent_name,
            field_name="Mailbox Agent 名称",
        )

        # root 已在 __init__ 中规范化，Agent 名称又禁止
        # 路径分隔符，因此这里只构造一个直接子文件。
        #
        # 不要对尚不存在的子文件调用 Path.resolve()：
        # Windows 下当其他线程恰好创建父目录或文件时，
        # 并发解析可能产生不稳定结果并误报路径越界。
        path = (
            self._root
            / f"{normalized_name}.jsonl"
        )

        if (
            path.parent != self._root
        ):
            raise TeamMailboxError(
                "Mailbox 路径越界："
                f"{normalized_name}"
            )

        # Mailbox 是 Harness 管理的普通文件，
        # 不允许通过预先放置的符号链接把读写重定向
        # 到根目录之外。
        if path.is_symlink():
            raise TeamMailboxError(
                "Mailbox 不能是符号链接："
                f"{path.name}"
            )

        return path

    @staticmethod
    def _serialize(
        message: TeamMessage,
    ) -> str:
        """把消息转换成单行 JSONL 文本。"""

        return json.dumps(
            message.to_dict(),
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def _has_data_unlocked(
        self,
        agent_name: str,
    ) -> bool:
        """
        在已经持有锁时检查 Mailbox 是否有数据。

        这里只检查文件大小，
        完整 JSON 校验由 read_inbox() 负责。
        """

        path = self._path_for(agent_name)

        try:
            return (
                path.is_file()
                and path.stat().st_size > 0
            )
        except OSError as error:
            raise TeamMailboxError(
                "无法检查 Mailbox 状态："
                f"{path.name}"
            ) from error

    def send(
        self,
        *,
        kind: TeamMessageKind | str,
        sender: str,
        recipient: str,
        content: str,
        request_id: str | None = None,
        task_id: str | None = None,
    ) -> TeamMessage:
        """
        创建并持久化一条团队消息。

        写入成功后才返回 TeamMessage；
        写入失败时不能声称消息已经发送。
        """

        message = TeamMessage.create(
            kind=kind,
            sender=sender,
            recipient=recipient,
            content=content,
            request_id=request_id,
            task_id=task_id,
        )

        path = self._path_for(
            message.recipient
        )
        line = self._serialize(message)

        with self._condition:
            self._ensure_root()

            try:
                with path.open(
                    "a",
                    encoding="utf-8",
                    newline="\n",
                ) as handle:
                    handle.write(line)
                    handle.write("\n")

                    # flush 只把 Python 缓冲区交给 OS；
                    # fsync 尝试把数据同步到底层存储。
                    handle.flush()
                    os.fsync(handle.fileno())

            except OSError as error:
                raise TeamMailboxError(
                    "团队消息写入失败："
                    f"{path.name}"
                ) from error

            # 唤醒同一进程中等待该 Mailbox
            # 或其他 Mailbox 的 Teammate。
            #
            # 被唤醒后每个 Teammate 会重新检查
            # 自己的 Mailbox，不会直接假设有消息。
            self._condition.notify_all()

        return message

    def _read_unlocked(
        self,
        agent_name: str,
    ) -> list[TeamMessage]:
        """
        在已经持有锁时读取并严格校验消息。

        只有所有行都解析成功，调用方才能继续消费。
        任何一行损坏都会保留原文件并抛出异常。
        """

        path = self._path_for(agent_name)

        if not path.exists():
            return []

        if not path.is_file():
            raise TeamMailboxError(
                "Mailbox 路径不是文件："
                f"{path.name}"
            )

        try:
            raw_text = path.read_text(
                encoding="utf-8"
            )
        except (
            OSError,
            UnicodeDecodeError,
        ) as error:
            raise TeamMailboxError(
                "无法读取 Mailbox："
                f"{path.name}"
            ) from error

        if not raw_text:
            return []

        messages: list[TeamMessage] = []
        message_ids: set[str] = set()

        for line_number, raw_line in enumerate(
            raw_text.splitlines(),
            start=1,
        ):
            if not raw_line.strip():
                raise TeamMailboxError(
                    "Mailbox 包含空白消息行："
                    f"{path.name}:{line_number}"
                )

            try:
                payload = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise TeamMailboxError(
                    "Mailbox 包含非法 JSON："
                    f"{path.name}:{line_number}"
                ) from error

            try:
                message = (
                    TeamMessage.from_dict(
                        payload
                    )
                )
            except TeamValidationError as error:
                raise TeamMailboxError(
                    "Mailbox 消息不符合契约："
                    f"{path.name}:{line_number}"
                ) from error

            if message.recipient != agent_name:
                raise TeamMailboxError(
                    "Mailbox 消息接收者不匹配："
                    f"{path.name}:{line_number}"
                )

            if (
                message.message_id
                in message_ids
            ):
                raise TeamMailboxError(
                    "Mailbox 包含重复消息 ID："
                    f"{message.message_id}"
                )

            message_ids.add(
                message.message_id
            )
            messages.append(message)

        return messages

    def peek(
        self,
        agent_name: str,
    ) -> bool:
        """
        判断 Agent 是否有未消费消息。

        peek 不删除任何数据。
        """

        with self._condition:
            return self._has_data_unlocked(
                agent_name
            )

    def read_inbox(
        self,
        agent_name: str,
    ) -> list[TeamMessage]:
        """
        读取并消费 Agent 当前 Mailbox。

        采用“先完整解析、再删除文件”：

        - 解析失败：保留文件，抛出异常；
        - 删除失败：不返回消息，抛出异常；
        - 解析和删除都成功：返回消息列表。
        """

        normalized_name = (
            validate_agent_name(
                agent_name,
                field_name=(
                    "Mailbox Agent 名称"
                ),
            )
        )

        with self._condition:
            messages = self._read_unlocked(
                normalized_name
            )

            if not messages:
                return []

            path = self._path_for(
                normalized_name
            )

            try:
                path.unlink()
            except OSError as error:
                raise TeamMailboxError(
                    "Mailbox 已读取，"
                    "但无法完成消费删除："
                    f"{path.name}"
                ) from error

            return messages

    def wait_for_messages(
        self,
        agent_name: str,
        *,
        timeout_seconds: float = 1.0,
    ) -> bool:
        """
        等待 Agent Mailbox 出现消息。

        返回值含义：

        - True：等待结束时 Mailbox 有数据；
        - False：到达超时时间仍然没有数据。

        该方法不会消费消息。
        """

        normalized_name = (
            validate_agent_name(
                agent_name,
                field_name=(
                    "Mailbox Agent 名称"
                ),
            )
        )
        normalized_timeout = (
            validate_wait_timeout(
                timeout_seconds
            )
        )

        with self._condition:
            return self._condition.wait_for(
                lambda: (
                    self._has_data_unlocked(
                        normalized_name
                    )
                ),
                timeout=normalized_timeout,
            )
