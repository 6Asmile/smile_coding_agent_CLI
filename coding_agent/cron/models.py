"""Cron Job 的领域模型和时间约束。"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from coding_agent.cron.errors import (
    CronValidationError,
)
from coding_agent.cron.expression import (
    CronExpression,
)

# 当前持久化结构的版本。
#
# 未来增加字段或调整语义时，
# 可以根据 schema_version 执行数据迁移，
# 而不是直接假设旧文件就是新结构。
CRON_JOB_SCHEMA_VERSION = 1

# Cron Job 使用独立 ID 空间，
# 避免和 task_xxxxxxxx、bg_xxxxxxxx 混淆。
CRON_JOB_ID_PATTERN = re.compile(r"^cron_[0-9a-f]{8}$")

# 模型传入的执行提示词必须有长度上限，
# 防止持久化文件和后续上下文无限膨胀。
MAX_CRON_PROMPT_CHARS = 8000

# IANA 时区名称一般很短。
# 这里保留适当余量，同时拒绝异常巨大参数。
MAX_TIMEZONE_CHARS = 100


def utc_now() -> datetime:
    """返回带时区的当前 UTC 时间。"""

    return datetime.now(UTC)


def validate_aware_datetime(
    value: object,
    *,
    field_name: str,
) -> datetime:
    """校验并返回带时区的 datetime。"""

    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} 必须是 datetime")

    if value.tzinfo is None or value.utcoffset() is None:
        raise CronValidationError(f"{field_name} 必须包含明确时区")

    return value


def datetime_to_utc_text(
    value: datetime,
    *,
    field_name: str,
) -> str:
    """
    将带时区时间统一转换为 UTC ISO 文本。

    数据库存储和任务比较统一使用 UTC；
    timezone 字段只负责表达用户的业务时区。
    """

    aware_value = validate_aware_datetime(
        value,
        field_name=field_name,
    )

    return aware_value.astimezone(UTC).isoformat()


def parse_utc_text(
    value: object,
    *,
    field_name: str,
) -> datetime:
    """解析持久化时间，并规范化为 UTC datetime。"""

    if not isinstance(value, str):
        raise CronValidationError(f"{field_name} 必须是字符串")

    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise CronValidationError(f"{field_name} 不是合法 ISO 时间") from error

    validate_aware_datetime(
        parsed,
        field_name=field_name,
    )

    return parsed.astimezone(UTC)


def validate_cron_job_id(value: object) -> str:
    """验证 Cron Job ID。"""

    if not isinstance(value, str) or not CRON_JOB_ID_PATTERN.fullmatch(value):
        raise CronValidationError(f"Cron Job ID 非法：{value!r}")

    return value


def validate_cron_prompt(value: object) -> str:
    """验证并规范化定时任务提示词。"""

    if not isinstance(value, str):
        raise CronValidationError("Cron Job prompt 必须是字符串")

    normalized = value.strip()

    if not normalized:
        raise CronValidationError("Cron Job prompt 不能为空")

    if len(normalized) > MAX_CRON_PROMPT_CHARS:
        raise CronValidationError(f"Cron Job prompt 不能超过 {MAX_CRON_PROMPT_CHARS} 个字符")

    return normalized


def validate_timezone(value: object) -> str:
    """验证并返回 IANA 时区名称。"""

    if not isinstance(value, str):
        raise CronValidationError("Cron Job timezone 必须是字符串")

    normalized = value.strip()

    if not normalized:
        raise CronValidationError("Cron Job timezone 不能为空")

    if len(normalized) > MAX_TIMEZONE_CHARS:
        raise CronValidationError(f"Cron Job timezone 不能超过 {MAX_TIMEZONE_CHARS} 个字符")

    try:
        ZoneInfo(normalized)
    except (
        ZoneInfoNotFoundError,
        ValueError,
    ) as error:
        raise CronValidationError(f"未知 IANA 时区：{normalized!r}") from error

    return normalized


@dataclass(frozen=True, slots=True)
class CronJob:
    """
    一条可持久化的定时计划状态快照。

    CronJob 只表达“什么时候触发什么任务”，
    不表示任务已经执行，也不保存命令执行结果。
    """

    # 定时计划的唯一 ID。
    job_id: str

    # 已经通过项目领域约束校验的 Cron 表达式。
    expression: CronExpression

    # 到期后交给主 Agent 的任务描述。
    prompt: str

    # 用户配置的 IANA 业务时区，
    # 例如 Asia/Shanghai。
    timezone: str

    # True 表示每次到期后继续计算下一次时间；
    # False 表示只触发一次。
    recurring: bool

    # True 表示需要写入持久化 Store；
    # False 表示仅在当前进程会话中存在。
    durable: bool

    # True 表示本次到期事件已经进入待投递状态，
    # 但尚未得到 Agent 主循环确认。
    pending_delivery: bool

    # 下一次计划触发的 UTC ISO 时间。
    next_run_at: str

    # 最近一次进入待投递状态的 UTC ISO 时间。
    last_fired_at: str | None

    # 每次状态变化递增，用于乐观并发控制。
    revision: int

    # 创建时间和最后更新时间均使用 UTC。
    created_at: str
    updated_at: str

    schema_version: int = CRON_JOB_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """校验 CronJob 的结构与跨字段不变量。"""

        if (
            not isinstance(self.schema_version, int)
            or isinstance(self.schema_version, bool)
            or self.schema_version != CRON_JOB_SCHEMA_VERSION
        ):
            raise CronValidationError(f"不支持的 Cron Job schema_version：{self.schema_version!r}")

        validate_cron_job_id(self.job_id)

        if not isinstance(
            self.expression,
            CronExpression,
        ):
            raise TypeError("expression 必须是 CronExpression")

        normalized_prompt = validate_cron_prompt(self.prompt)
        normalized_timezone = validate_timezone(self.timezone)

        # frozen=True 禁止普通赋值，
        # 这里仅在初始化校验阶段保存规范化结果。
        object.__setattr__(
            self,
            "prompt",
            normalized_prompt,
        )
        object.__setattr__(
            self,
            "timezone",
            normalized_timezone,
        )

        if not isinstance(self.recurring, bool):
            raise TypeError("recurring 必须是 bool")

        if not isinstance(self.durable, bool):
            raise TypeError("durable 必须是 bool")

        if not isinstance(
            self.pending_delivery,
            bool,
        ):
            raise TypeError("pending_delivery 必须是 bool")

        if (
            not isinstance(self.revision, int)
            or isinstance(self.revision, bool)
            or self.revision < 1
        ):
            raise CronValidationError("revision 必须是大于等于 1 的整数")

        created_at = parse_utc_text(
            self.created_at,
            field_name="created_at",
        )
        updated_at = parse_utc_text(
            self.updated_at,
            field_name="updated_at",
        )
        next_run_at = parse_utc_text(
            self.next_run_at,
            field_name="next_run_at",
        )

        # 不论输入使用什么 UTC offset，
        # 领域对象内部都只保留规范化的 UTC 文本。
        object.__setattr__(
            self,
            "created_at",
            created_at.isoformat(),
        )
        object.__setattr__(
            self,
            "updated_at",
            updated_at.isoformat(),
        )
        object.__setattr__(
            self,
            "next_run_at",
            next_run_at.isoformat(),
        )

        if updated_at < created_at:
            raise CronValidationError("updated_at 不能早于 created_at")

        if next_run_at <= created_at:
            raise CronValidationError("next_run_at 必须晚于 created_at")

        if self.last_fired_at is not None:
            last_fired_at = parse_utc_text(
                self.last_fired_at,
                field_name="last_fired_at",
            )
            object.__setattr__(
                self,
                "last_fired_at",
                last_fired_at.isoformat(),
            )

        if self.pending_delivery and self.last_fired_at is None:
            raise CronValidationError("pending_delivery=true 时必须包含 last_fired_at")

    @classmethod
    def create(
        cls,
        *,
        job_id: str,
        expression: str | CronExpression,
        prompt: str,
        timezone: str,
        now: datetime,
        recurring: bool = True,
        durable: bool = True,
    ) -> CronJob:
        """
        创建一条初始 Cron Job。

        now 由调用方显式传入，
        这样测试不需要依赖真实系统时钟。
        """

        aware_now = validate_aware_datetime(
            now,
            field_name="now",
        )

        cron_expression = (
            expression
            if isinstance(expression, CronExpression)
            else CronExpression.parse(expression)
        )

        timezone_name = validate_timezone(timezone)
        local_now = aware_now.astimezone(ZoneInfo(timezone_name))

        # Cron 规则按业务时区计算，
        # 结果再转换为 UTC 进行持久化和比较。
        next_local_run = cron_expression.next_after(local_now)

        now_text = datetime_to_utc_text(
            aware_now,
            field_name="now",
        )
        next_run_text = datetime_to_utc_text(
            next_local_run,
            field_name="next_run_at",
        )

        return cls(
            job_id=validate_cron_job_id(job_id),
            expression=cron_expression,
            prompt=validate_cron_prompt(prompt),
            timezone=timezone_name,
            recurring=recurring,
            durable=durable,
            pending_delivery=False,
            next_run_at=next_run_text,
            last_fired_at=None,
            revision=1,
            created_at=now_text,
            updated_at=now_text,
        )

    def _validate_transition_time(
        self,
        moment: datetime,
        *,
        action_name: str,
    ) -> datetime:
        """
        校验状态转换时间，并转换成 UTC。

        状态转换时间不能早于当前 updated_at，
        否则会让领域记录的时间倒退。
        """

        aware_moment = validate_aware_datetime(
            moment,
            field_name=action_name,
        )
        utc_moment = aware_moment.astimezone(UTC)
        current_updated_at = parse_utc_text(
            self.updated_at,
            field_name="updated_at",
        )

        if utc_moment < current_updated_at:
            raise CronValidationError(
                f"{action_name} 不能早于 "
                "Cron Job 当前 updated_at"
            )

        return utc_moment

    def is_due(
        self,
        moment: datetime,
    ) -> bool:
        """
        判断当前计划是否已经到期且可以进入待投递状态。

        已经 pending 的任务不再次报告 due，
        防止 Scheduler 重复投递。
        """

        aware_moment = validate_aware_datetime(
            moment,
            field_name="moment",
        )
        utc_moment = aware_moment.astimezone(UTC)
        next_run_at = parse_utc_text(
            self.next_run_at,
            field_name="next_run_at",
        )

        return (
            not self.pending_delivery
            and utc_moment >= next_run_at
        )

    def mark_due(
        self,
        *,
        moment: datetime,
    ) -> CronJob:
        """
        把已经到期的计划转换为等待投递状态。

        last_fired_at 保存计划触发时间，
        而不是 Scheduler 实际发现任务的时间。
        """

        transition_time = (
            self._validate_transition_time(
                moment,
                action_name="mark_due moment",
            )
        )

        if self.pending_delivery:
            raise CronValidationError(
                f"Cron Job {self.job_id} "
                "已经处于等待投递状态"
            )

        scheduled_time = parse_utc_text(
            self.next_run_at,
            field_name="next_run_at",
        )

        if transition_time < scheduled_time:
            raise CronValidationError(
                f"Cron Job {self.job_id} "
                "尚未到达 next_run_at"
            )

        return replace(
            self,
            pending_delivery=True,

            # 这里保存计划触发点，
            # 而不是可能晚几秒甚至几分钟的轮询时间。
            last_fired_at=(
                scheduled_time.isoformat()
            ),

            revision=self.revision + 1,
            updated_at=(
                transition_time.isoformat()
            ),
        )

    def acknowledge_delivery(
        self,
        *,
        moment: datetime,
    ) -> CronJob | None:
        """
        确认待投递任务已经进入 Agent 主循环。

        周期任务返回下一状态快照；
        单次任务返回 None，表示应从 Store 删除。
        """

        transition_time = (
            self._validate_transition_time(
                moment,
                action_name=(
                    "acknowledge_delivery moment"
                ),
            )
        )

        if not self.pending_delivery:
            raise CronValidationError(
                f"Cron Job {self.job_id} "
                "当前没有等待确认的投递"
            )

        if self.last_fired_at is None:
            # 正常情况下 __post_init__ 已经阻止此状态，
            # 这里保留防御性检查，避免未来修改破坏假设。
            raise RuntimeError(
                "等待投递的 Cron Job "
                "缺少 last_fired_at"
            )

        if not self.recurring:
            # 单次任务确认成功后不再存在下一触发点。
            #
            # 真正删除文件由 Service / Store 完成，
            # 领域模型通过 None 表达“没有下一状态”。
            return None

        timezone_info = ZoneInfo(self.timezone)
        local_transition_time = (
            transition_time.astimezone(
                timezone_info
            )
        )

        # 当前采用 skip missed runs 策略：
        # 从实际确认时间之后计算下一次触发点，
        # 不在服务恢复后补发所有错过的历史周期。
        next_local_run = (
            self.expression.next_after(
                local_transition_time
            )
        )
        next_run_at = datetime_to_utc_text(
            next_local_run,
            field_name="next_run_at",
        )

        return replace(
            self,
            pending_delivery=False,
            next_run_at=next_run_at,

            # last_fired_at 保留最近一次计划触发点，
            # 供审计、去重和故障排查使用。
            last_fired_at=self.last_fired_at,

            revision=self.revision + 1,
            updated_at=(
                transition_time.isoformat()
            ),
        )

    @classmethod
    def from_dict(
        cls,
        payload: object,
    ) -> CronJob:
        """
        从严格 JSON 对象恢复 Cron Job。

        外部持久化协议使用 id 和 cron；
        内部领域模型使用 job_id 和 expression。
        """

        if not isinstance(payload, dict):
            raise CronValidationError("Cron Job 记录必须是 JSON 对象")

        expected_fields = {
            "schema_version",
            "id",
            "cron",
            "prompt",
            "timezone",
            "recurring",
            "durable",
            "pending_delivery",
            "next_run_at",
            "last_fired_at",
            "revision",
            "created_at",
            "updated_at",
        }

        actual_fields = set(payload)
        missing_fields = expected_fields - actual_fields
        unknown_fields = actual_fields - expected_fields

        if missing_fields:
            missing_text = ", ".join(sorted(missing_fields))
            raise CronValidationError(f"Cron Job 记录缺少字段：{missing_text}")

        if unknown_fields:
            unknown_text = ", ".join(sorted(str(field) for field in unknown_fields))
            raise CronValidationError(f"Cron Job 记录包含未知字段：{unknown_text}")

        # 不在这里复制所有字段的校验逻辑。
        #
        # CronExpression 和 CronJob 的构造过程
        # 会统一执行表达式、ID、时区、时间戳、
        # 布尔状态和 revision 校验。
        return cls(
            job_id=payload["id"],
            expression=CronExpression.parse(payload["cron"]),
            prompt=payload["prompt"],
            timezone=payload["timezone"],
            recurring=payload["recurring"],
            durable=payload["durable"],
            pending_delivery=payload["pending_delivery"],
            next_run_at=payload["next_run_at"],
            last_fired_at=payload["last_fired_at"],
            revision=payload["revision"],
            created_at=payload["created_at"],
            updated_at=payload["updated_at"],
            schema_version=payload["schema_version"],
        )

    def to_dict(self) -> dict[str, Any]:
        """
        转换为稳定的 JSON 持久化结构。

        返回值只包含 JSON 原生数据类型：
        dict、str、bool、int 和 None。
        """

        return {
            "schema_version": self.schema_version,
            "id": self.job_id,
            "cron": str(self.expression),
            "prompt": self.prompt,
            "timezone": self.timezone,
            "recurring": self.recurring,
            "durable": self.durable,
            "pending_delivery": (self.pending_delivery),
            "next_run_at": self.next_run_at,
            "last_fired_at": self.last_fired_at,
            "revision": self.revision,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
