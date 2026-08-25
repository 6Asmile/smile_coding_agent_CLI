"""Coding Agent Session 的可持久化存储边界。

Session Store 只负责保存和恢复短期消息快照，不负责模型调用、权限审批或
上下文压缩。这样数据库故障不会被伪装成一次成功的 Agent 任务。
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, Protocol


class SessionRepository(Protocol):
    """SessionManager 所需的最小持久化接口。"""

    def initialize(self) -> None:
        """创建存储所需的表或索引。"""

    def list_names(self) -> list[str]:
        """返回所有 Session 名称。"""

    def load_messages(self, name: str) -> list[dict[str, Any]]:
        """读取一个 Session 的消息快照。"""

    def create(self, name: str) -> None:
        """创建空 Session。"""

    def save_messages(self, name: str, messages: list[dict[str, Any]]) -> None:
        """保存一个 Session 的最新消息快照。"""


class InMemorySessionRepository:
    """测试和未配置数据库时使用的进程内 Repository。"""

    def __init__(self) -> None:
        self._messages: dict[str, list[dict[str, Any]]] = {}

    def initialize(self) -> None:
        """内存存储无需初始化。"""

    def list_names(self) -> list[str]:
        return list(self._messages)

    def load_messages(self, name: str) -> list[dict[str, Any]]:
        return _clone_messages(self._messages.get(name, []))

    def create(self, name: str) -> None:
        if name in self._messages:
            raise ValueError(f"Session 已存在：{name}")
        self._messages[name] = []

    def save_messages(self, name: str, messages: list[dict[str, Any]]) -> None:
        if name not in self._messages:
            raise KeyError(f"Session 不存在：{name}")
        self._messages[name] = _clone_messages(messages)


class PostgresSessionRepository:
    """使用 PostgreSQL JSONB 快照保存 Session。

    连接按操作短暂创建，适合当前同步 CLI；后续 Web 服务化时应替换为
    psycopg connection pool，并在 revision 上增加乐观锁检查。
    """

    def __init__(self, database_url: str) -> None:
        normalized_url = database_url.strip()
        if not normalized_url:
            raise ValueError("PostgreSQL Session 数据库 URL 不能为空")
        self.database_url = normalized_url

    def _connect(self) -> Any:
        try:
            import psycopg
        except ImportError as error:  # pragma: no cover - 由部署依赖负责覆盖
            raise RuntimeError(
                "已配置 SESSION_DATABASE_URL，但未安装 psycopg[binary]"
            ) from error
        return psycopg.connect(self.database_url)

    def initialize(self) -> None:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                    CREATE TABLE IF NOT EXISTS coding_agent_sessions (
                        name TEXT PRIMARY KEY,
                        messages JSONB NOT NULL,
                        revision INTEGER NOT NULL DEFAULT 1,
                        created_at TIMESTAMPTZ NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL
                    )
                    """
            )

    def list_names(self) -> list[str]:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                "SELECT name FROM coding_agent_sessions ORDER BY created_at, name"
            )
            return [str(row[0]) for row in cursor.fetchall()]

    def load_messages(self, name: str) -> list[dict[str, Any]]:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                "SELECT messages FROM coding_agent_sessions WHERE name = %s",
                (name,),
            )
            row = cursor.fetchone()
        if row is None:
            raise KeyError(f"Session 不存在：{name}")
        return _decode_messages(row[0])

    def create(self, name: str) -> None:
        now = datetime.now(UTC)
        with self._connect() as connection, connection.cursor() as cursor:
            try:
                cursor.execute(
                    """
                        INSERT INTO coding_agent_sessions
                            (name, messages, revision, created_at, updated_at)
                        VALUES (%s, %s::jsonb, 1, %s, %s)
                        """,
                    (name, json.dumps([]), now, now),
                )
            except Exception as error:
                # 不在 Repository 层吞掉唯一键、连接或事务错误。
                raise ValueError(f"创建 Session 持久化记录失败：{name}") from error

    def save_messages(self, name: str, messages: list[dict[str, Any]]) -> None:
        now = datetime.now(UTC)
        encoded = json.dumps(_json_safe(messages), ensure_ascii=False)
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                    UPDATE coding_agent_sessions
                    SET messages = %s::jsonb,
                        revision = revision + 1,
                        updated_at = %s
                    WHERE name = %s
                    """,
                (encoded, now, name),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Session 不存在：{name}")


def _clone_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """通过 JSON 复制存储值，避免 Repository 暴露内部可变对象。"""

    return _decode_messages(json.dumps(_json_safe(list(messages)), ensure_ascii=False))


def _decode_messages(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("Session 持久化消息快照格式非法")
    return value


def _json_safe(value: Any) -> Any:
    """把 Anthropic SDK 内容块转换为可放入 JSONB 的普通结构。"""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _json_safe(model_dump(mode="json"))
    return str(value)

