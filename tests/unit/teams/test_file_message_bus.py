"""FileMessageBus 的持久化、并发和等待语义测试。"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep

import pytest

from coding_agent.teams.errors import (
    TeamMailboxError,
    TeamValidationError,
)
from coding_agent.teams.file_mailbox import FileMessageBus
from coding_agent.teams.models import TeamMessage


def test_send_persists_utf8_jsonl_and_read_consumes(
    tmp_path: Path,
) -> None:
    """发送保存 UTF-8，完整读取后删除收件箱。"""

    root = tmp_path / ".mailboxes"
    bus = FileMessageBus(root)

    sent = bus.send(
        kind="direct",
        sender="lead",
        recipient="worker-1",
        content="请调查中文配置",
    )

    mailbox = root / "worker-1.jsonl"
    raw_text = mailbox.read_text(encoding="utf-8")

    assert "请调查中文配置" in raw_text
    assert "\\u8bf7" not in raw_text
    assert bus.peek("worker-1") is True

    received = bus.read_inbox("worker-1")

    assert received == [sent]
    assert not mailbox.exists()
    assert bus.peek("worker-1") is False


def test_messages_keep_send_order_in_one_mailbox(
    tmp_path: Path,
) -> None:
    """同一发送序列在 Mailbox 中保持 FIFO 顺序。"""

    bus = FileMessageBus(tmp_path / ".mailboxes")

    for index in range(5):
        bus.send(
            kind="direct",
            sender="lead",
            recipient="worker-1",
            content=f"消息-{index}",
        )

    received = bus.read_inbox("worker-1")

    assert [message.content for message in received] == [
        f"消息-{index}" for index in range(5)
    ]


def test_agents_use_separate_mailboxes(
    tmp_path: Path,
) -> None:
    """一个 Agent 消费消息不能影响另一个 Agent。"""

    root = tmp_path / ".mailboxes"
    bus = FileMessageBus(root)

    bus.send(
        kind="direct",
        sender="lead",
        recipient="worker-1",
        content="给一号",
    )
    bus.send(
        kind="direct",
        sender="lead",
        recipient="worker-2",
        content="给二号",
    )

    first = bus.read_inbox("worker-1")

    assert [item.content for item in first] == ["给一号"]
    assert not (root / "worker-1.jsonl").exists()
    assert (root / "worker-2.jsonl").is_file()


def test_empty_reads_are_lazy(
    tmp_path: Path,
) -> None:
    """只读空 Mailbox 不应提前创建运行目录。"""

    root = tmp_path / ".mailboxes"
    bus = FileMessageBus(root)

    assert bus.peek("worker-1") is False
    assert bus.read_inbox("worker-1") == []
    assert not root.exists()


@pytest.mark.parametrize(
    "agent_name",
    [
        "../worker",
        "worker/one",
        "Worker",
        "worker one",
    ],
)
def test_invalid_agent_names_cannot_escape_root(
    tmp_path: Path,
    agent_name: str,
) -> None:
    """非法 Agent 名称在接触文件系统前被拒绝。"""

    bus = FileMessageBus(tmp_path / ".mailboxes")

    with pytest.raises(TeamValidationError):
        bus.read_inbox(agent_name)


def test_corrupt_json_fails_closed_and_keeps_file(
    tmp_path: Path,
) -> None:
    """损坏行不能被跳过，也不能导致原始证据丢失。"""

    root = tmp_path / ".mailboxes"
    bus = FileMessageBus(root)
    bus.send(
        kind="direct",
        sender="lead",
        recipient="worker-1",
        content="合法消息",
    )
    mailbox = root / "worker-1.jsonl"

    with mailbox.open(
        "a",
        encoding="utf-8",
        newline="\n",
    ) as handle:
        handle.write("{broken-json}\n")

    with pytest.raises(
        TeamMailboxError,
        match="非法 JSON",
    ):
        bus.read_inbox("worker-1")

    assert mailbox.is_file()
    assert "合法消息" in mailbox.read_text(
        encoding="utf-8"
    )


def test_wrong_recipient_fails_closed(
    tmp_path: Path,
) -> None:
    """错误投递到其他文件的消息不能被接收。"""

    root = tmp_path / ".mailboxes"
    root.mkdir()
    message = TeamMessage.create(
        kind="direct",
        sender="lead",
        recipient="worker-2",
        content="只允许二号接收",
    )
    mailbox = root / "worker-1.jsonl"
    mailbox.write_text(
        json.dumps(
            message.to_dict(),
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    bus = FileMessageBus(root)

    with pytest.raises(
        TeamMailboxError,
        match="接收者不匹配",
    ):
        bus.read_inbox("worker-1")

    assert mailbox.is_file()


def test_duplicate_message_id_is_rejected(
    tmp_path: Path,
) -> None:
    """同一批消息内的重复 ID 会破坏去重语义。"""

    root = tmp_path / ".mailboxes"
    root.mkdir()
    message = TeamMessage.create(
        kind="direct",
        sender="lead",
        recipient="worker-1",
        content="不要重复",
    )
    line = json.dumps(
        message.to_dict(),
        ensure_ascii=False,
    )
    mailbox = root / "worker-1.jsonl"
    mailbox.write_text(
        f"{line}\n{line}\n",
        encoding="utf-8",
    )
    bus = FileMessageBus(root)

    with pytest.raises(
        TeamMailboxError,
        match="重复消息 ID",
    ):
        bus.read_inbox("worker-1")

    assert mailbox.is_file()


def test_waiter_is_woken_after_send(
    tmp_path: Path,
) -> None:
    """Condition 通知可以及时唤醒同进程空闲队友。"""

    bus = FileMessageBus(tmp_path / ".mailboxes")

    with ThreadPoolExecutor(
        max_workers=1
    ) as executor:
        future = executor.submit(
            bus.wait_for_messages,
            "worker-1",
            timeout_seconds=2.0,
        )
        sleep(0.05)
        bus.send(
            kind="direct",
            sender="lead",
            recipient="worker-1",
            content="醒来处理消息",
        )

        assert future.result(timeout=1.0) is True


def test_wait_timeout_returns_false_without_busy_loop(
    tmp_path: Path,
) -> None:
    """没有消息时等待会在边界时间后正常返回。"""

    bus = FileMessageBus(tmp_path / ".mailboxes")
    started = monotonic()

    result = bus.wait_for_messages(
        "worker-1",
        timeout_seconds=0.05,
    )

    elapsed = monotonic() - started
    assert result is False
    assert elapsed >= 0.03


def test_concurrent_senders_do_not_lose_messages(
    tmp_path: Path,
) -> None:
    """进程内多线程并发追加不会覆盖或损坏 JSONL。"""

    bus = FileMessageBus(tmp_path / ".mailboxes")
    message_count = 80

    def send(index: int) -> str:
        message = bus.send(
            kind="direct",
            sender=f"worker-{index % 4}",
            recipient="lead",
            content=f"并发消息-{index}",
        )
        return message.message_id

    with ThreadPoolExecutor(
        max_workers=8
    ) as executor:
        message_ids = list(
            executor.map(
                send,
                range(message_count),
            )
        )

    received = bus.read_inbox("lead")

    assert len(received) == message_count
    assert len(set(message_ids)) == message_count
    assert {
        message.content for message in received
    } == {
        f"并发消息-{index}"
        for index in range(message_count)
    }
