"""FileCronStore 的持久化、并发版本和故障边界测试。"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from coding_agent.cron import (
    CronJob,
    CronJobNotFoundError,
    CronJobRevisionConflictError,
    CronValidationError,
    FileCronStore,
)

BASE_TIME = datetime(2026, 8, 24, 0, 0, tzinfo=UTC)


def create_job(
    store: FileCronStore,
    *,
    prompt: str = "运行项目测试并生成摘要",
    recurring: bool = True,
) -> CronJob:
    """创建测试使用的 durable Cron Job。"""

    return store.create(
        expression="0 9 * * *",
        prompt=prompt,
        timezone="Asia/Shanghai",
        now=BASE_TIME,
        recurring=recurring,
    )


def test_store_requires_path_root() -> None:
    """Store 根路径不能接受隐式字符串转换。"""

    with pytest.raises(TypeError, match="必须是 Path"):
        FileCronStore(".cron")  # type: ignore[arg-type]


def test_list_all_does_not_create_missing_root(
    tmp_path: Path,
) -> None:
    """只读列表操作不应产生新的文件系统副作用。"""

    root = tmp_path / ".cron"
    store = FileCronStore(root)

    assert store.list_all() == []
    assert not root.exists()


def test_create_persists_and_loads_utf8_job(
    tmp_path: Path,
) -> None:
    """创建操作应写入可恢复的 UTF-8 JSON 文件。"""

    store = FileCronStore(tmp_path / ".cron")

    created = create_job(store)
    loaded = store.load(created.job_id)
    path = store.root / f"{created.job_id}.json"
    raw_text = path.read_text(encoding="utf-8")

    assert loaded == created
    assert store.exists(created.job_id)
    assert raw_text.endswith("\n")
    assert "运行项目测试并生成摘要" in raw_text
    assert json.loads(raw_text) == created.to_dict()


def test_create_can_persist_one_shot_job(
    tmp_path: Path,
) -> None:
    """recurring=false 仍可作为 durable 单次计划恢复。"""

    store = FileCronStore(tmp_path / ".cron")

    job = create_job(store, recurring=False)

    assert store.load(job.job_id).recurring is False


def test_load_missing_job_raises_domain_error(
    tmp_path: Path,
) -> None:
    """不存在记录应与非法 ID、坏 JSON 明确区分。"""

    store = FileCronStore(tmp_path / ".cron")

    with pytest.raises(
        CronJobNotFoundError,
        match="不存在",
    ):
        store.load("cron_1234abcd")


def test_load_rejects_invalid_json(
    tmp_path: Path,
) -> None:
    """半截或损坏 JSON 不能被猜测恢复。"""

    root = tmp_path / ".cron"
    root.mkdir()
    path = root / "cron_1234abcd.json"
    path.write_text('{"broken":', encoding="utf-8")
    store = FileCronStore(root)

    with pytest.raises(
        CronValidationError,
        match="不是合法 JSON",
    ):
        store.load("cron_1234abcd")


def test_load_rejects_filename_record_id_mismatch(
    tmp_path: Path,
) -> None:
    """文件名不能冒充另一条记录的身份。"""

    store = FileCronStore(tmp_path / ".cron")
    created = create_job(store)
    source = store.root / f"{created.job_id}.json"
    mismatch = store.root / "cron_ffffffff.json"
    mismatch.write_text(
        source.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    with pytest.raises(
        CronValidationError,
        match="文件名与记录 ID 不一致",
    ):
        store.load("cron_ffffffff")


def test_load_rejects_session_scoped_job_file(
    tmp_path: Path,
) -> None:
    """durable=false 的计划不能从持久化 Store 恢复。"""

    root = tmp_path / ".cron"
    root.mkdir()
    session_job = CronJob.create(
        job_id="cron_1234abcd",
        expression="0 9 * * *",
        prompt="仅当前会话运行",
        timezone="Asia/Shanghai",
        now=BASE_TIME,
        durable=False,
    )
    path = root / "cron_1234abcd.json"
    path.write_text(
        json.dumps(
            session_job.to_dict(),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    store = FileCronStore(root)

    with pytest.raises(
        CronValidationError,
        match="durable=false",
    ):
        store.load(session_job.job_id)


def test_list_all_returns_jobs_in_stable_id_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """列表结果不能依赖操作系统目录枚举顺序。"""

    tokens = iter(
        ["ffffffff", "11111111", "aaaaaaaa"]
    )
    monkeypatch.setattr(
        "coding_agent.cron.file_store.secrets.token_hex",
        lambda _: next(tokens),
    )
    store = FileCronStore(tmp_path / ".cron")

    create_job(store, prompt="第三条")
    create_job(store, prompt="第一条")
    create_job(store, prompt="第二条")

    assert [job.job_id for job in store.list_all()] == [
        "cron_11111111",
        "cron_aaaaaaaa",
        "cron_ffffffff",
    ]


def test_create_collision_does_not_overwrite_existing_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """随机 ID 碰撞后必须重试，不能覆盖旧计划。"""

    store = FileCronStore(tmp_path / ".cron")
    monkeypatch.setattr(
        "coding_agent.cron.file_store.secrets.token_hex",
        lambda _: "aaaaaaaa",
    )
    first = create_job(store, prompt="旧计划")

    tokens = iter(["aaaaaaaa", "bbbbbbbb"])
    monkeypatch.setattr(
        "coding_agent.cron.file_store.secrets.token_hex",
        lambda _: next(tokens),
    )
    second = create_job(store, prompt="新计划")

    assert first.job_id == "cron_aaaaaaaa"
    assert second.job_id == "cron_bbbbbbbb"
    assert store.load(first.job_id).prompt == "旧计划"
    assert store.load(second.job_id).prompt == "新计划"


def test_replace_atomically_persists_next_revision(
    tmp_path: Path,
) -> None:
    """合法替换应保留身份和创建时间，并写入新 revision。"""

    store = FileCronStore(tmp_path / ".cron")
    current = create_job(store)
    updated = replace(
        current,
        prompt="运行完整回归测试",
        revision=2,
        updated_at="2026-08-24T00:05:00+00:00",
    )

    store.replace(updated, expected_revision=1)

    loaded = store.load(current.job_id)
    assert loaded == updated
    assert loaded.revision == 2
    assert loaded.created_at == current.created_at


def test_replace_rejects_stale_expected_revision(
    tmp_path: Path,
) -> None:
    """旧调用方不能覆盖 Store 中已经更新的状态。"""

    store = FileCronStore(tmp_path / ".cron")
    current = create_job(store)
    updated = replace(
        current,
        revision=2,
        updated_at="2026-08-24T00:05:00+00:00",
    )
    store.replace(updated, expected_revision=1)

    stale_update = replace(
        current,
        revision=2,
        updated_at="2026-08-24T00:06:00+00:00",
    )

    with pytest.raises(
        CronJobRevisionConflictError,
        match="实际 revision=2",
    ):
        store.replace(
            stale_update,
            expected_revision=1,
        )


def test_replace_requires_revision_to_increase_by_exactly_one(
    tmp_path: Path,
) -> None:
    """调用方不能跳过版本或原版本覆盖。"""

    store = FileCronStore(tmp_path / ".cron")
    current = create_job(store)
    invalid = replace(
        current,
        revision=3,
        updated_at="2026-08-24T00:05:00+00:00",
    )

    with pytest.raises(
        CronValidationError,
        match="恰好增加 1",
    ):
        store.replace(invalid, expected_revision=1)


def test_replace_rejects_modified_created_at(
    tmp_path: Path,
) -> None:
    """更新计划不能伪造原始创建时间。"""

    store = FileCronStore(tmp_path / ".cron")
    current = create_job(store)
    invalid = replace(
        current,
        revision=2,
        created_at="2026-08-24T00:01:00+00:00",
        updated_at="2026-08-24T00:05:00+00:00",
    )

    with pytest.raises(
        CronValidationError,
        match="created_at",
    ):
        store.replace(invalid, expected_revision=1)


def test_replace_rejects_session_scoped_job(
    tmp_path: Path,
) -> None:
    """File Store 的更新入口同样不能接收会话级计划。"""

    store = FileCronStore(tmp_path / ".cron")
    current = create_job(store)
    session_update = replace(
        current,
        durable=False,
        revision=2,
        updated_at="2026-08-24T00:05:00+00:00",
    )

    with pytest.raises(
        CronValidationError,
        match="durable=false",
    ):
        store.replace(
            session_update,
            expected_revision=1,
        )


@pytest.mark.parametrize(
    "expected_revision",
    [0, -1, True, "1"],
)
def test_replace_rejects_invalid_expected_revision(
    tmp_path: Path,
    expected_revision: object,
) -> None:
    """乐观锁期望版本必须是正整数。"""

    store = FileCronStore(tmp_path / ".cron")
    current = create_job(store)
    updated = replace(
        current,
        revision=2,
        updated_at="2026-08-24T00:05:00+00:00",
    )

    with pytest.raises(
        CronValidationError,
        match="expected_revision",
    ):
        store.replace(
            updated,
            expected_revision=expected_revision,  # type: ignore[arg-type]
        )


def test_replace_failure_cleans_temporary_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """原子替换失败后不能遗留临时 JSON 文件。"""

    store = FileCronStore(tmp_path / ".cron")
    current = create_job(store)
    updated = replace(
        current,
        revision=2,
        updated_at="2026-08-24T00:05:00+00:00",
    )

    def fail_replace(
        source: Path,
        target: Path,
    ) -> None:
        del source, target
        raise OSError("模拟替换失败")

    monkeypatch.setattr(
        "coding_agent.cron.file_store.os.replace",
        fail_replace,
    )

    with pytest.raises(OSError, match="模拟替换失败"):
        store.replace(updated, expected_revision=1)

    assert list(store.root.glob("*.tmp")) == []
    assert store.load(current.job_id) == current


def test_create_rejects_root_that_is_regular_file(
    tmp_path: Path,
) -> None:
    """Store 根路径已经是普通文件时应返回领域错误。"""

    root = tmp_path / ".cron"
    root.write_text("not a directory", encoding="utf-8")
    store = FileCronStore(root)

    with pytest.raises(
        CronValidationError,
        match="根路径不是目录",
    ):
        create_job(store)


def test_delete_removes_matching_revision(
    tmp_path: Path,
) -> None:
    """删除成功后返回最终快照，文件不再存在。"""

    store = FileCronStore(tmp_path / ".cron")
    current = create_job(store)

    removed = store.delete(
        current.job_id,
        expected_revision=current.revision,
    )

    assert removed == current
    assert not store.exists(current.job_id)


def test_delete_rejects_stale_expected_revision(
    tmp_path: Path,
) -> None:
    """持有旧 revision 的调用方不能删除较新的任务。"""

    store = FileCronStore(tmp_path / ".cron")
    current = create_job(store)
    updated = replace(
        current,
        revision=2,
        updated_at="2026-08-24T00:05:00+00:00",
    )
    store.replace(updated, expected_revision=1)

    with pytest.raises(
        CronJobRevisionConflictError,
        match="实际 revision=2",
    ):
        store.delete(current.job_id, expected_revision=1)

    assert store.load(current.job_id) == updated


@pytest.mark.parametrize(
    "expected_revision",
    [0, -1, True, "1"],
)
def test_delete_rejects_invalid_expected_revision(
    tmp_path: Path,
    expected_revision: object,
) -> None:
    """删除操作同样要求合法的乐观锁版本。"""

    store = FileCronStore(tmp_path / ".cron")
    current = create_job(store)

    with pytest.raises(
        CronValidationError,
        match="expected_revision",
    ):
        store.delete(
            current.job_id,
            expected_revision=expected_revision,  # type: ignore[arg-type]
        )

    assert store.exists(current.job_id)
