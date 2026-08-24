"""Background Job 领域模型单元测试。"""

from dataclasses import replace

import pytest

from coding_agent.background import BackgroundJob, BackgroundJobStatus

TEST_JOB_ID = "bg_1234abcd"
TEST_TOOL_CALL_ID = "call_background_test"
TEST_AGENT_NAME = "main-agent"
TEST_FINISHED_AT = "2026-08-24T08:00:00+00:00"


def create_running_job() -> BackgroundJob:
    """创建一条供测试复用的合法 RUNNING Job。"""

    return BackgroundJob.start(
        job_id=TEST_JOB_ID,
        source_tool_call_id=TEST_TOOL_CALL_ID,
        agent_name=TEST_AGENT_NAME,
        program="python",
        arguments=("-c", "print('hello')"),
        timeout_seconds=30,
    )


def test_start_creates_normalized_running_job() -> None:
    """start() 应创建结构完整、程序名称规范化的 RUNNING Job。"""

    job = BackgroundJob.start(
        job_id=TEST_JOB_ID,
        source_tool_call_id=TEST_TOOL_CALL_ID,
        agent_name=TEST_AGENT_NAME,
        program="  PYTHON  ",
        arguments=("-c", "print('hello')"),
        timeout_seconds=30,
    )

    assert job.program == "python"
    assert job.status == BackgroundJobStatus.RUNNING
    assert job.output == ""
    assert job.exit_code is None
    assert job.error is None
    assert job.finished_at is None
    assert job.is_terminal is False


def test_complete_returns_new_completed_snapshot() -> None:
    """成功转换应返回新快照，不能修改原始 RUNNING Job。"""

    running_job = create_running_job()
    completed_job = running_job.complete(output="hello\n")

    assert running_job.status == BackgroundJobStatus.RUNNING
    assert completed_job is not running_job
    assert completed_job.status == BackgroundJobStatus.COMPLETED
    assert completed_job.output == "hello\n"
    assert completed_job.exit_code == 0
    assert completed_job.error is None
    assert completed_job.finished_at is not None
    assert completed_job.is_terminal is True


def test_fail_records_process_exit_code() -> None:
    """子进程非零退出码应转换为 FAILED。"""

    failed_job = create_running_job().fail(
        output="AssertionError\n",
        exit_code=1,
    )

    assert failed_job.status == BackgroundJobStatus.FAILED
    assert failed_job.exit_code == 1
    assert failed_job.error is None
    assert failed_job.is_terminal is True


def test_fail_records_worker_error() -> None:
    """Worker 异常可以没有退出码，但必须记录错误。"""

    failed_job = create_running_job().fail(
        output="",
        exit_code=None,
        error="无法启动后台子进程",
    )

    assert failed_job.status == BackgroundJobStatus.FAILED
    assert failed_job.exit_code is None
    assert failed_job.error == "无法启动后台子进程"


def test_time_out_creates_timed_out_job() -> None:
    """超过执行期限应转换为 TIMED_OUT。"""

    timed_out_job = create_running_job().time_out(output="部分输出\n")

    assert timed_out_job.status == BackgroundJobStatus.TIMED_OUT
    assert timed_out_job.output == "部分输出\n"
    assert timed_out_job.exit_code is None
    assert timed_out_job.error == "后台命令执行超时"
    assert timed_out_job.is_terminal is True


@pytest.mark.parametrize(
    "terminal_job",
    [
        create_running_job().complete(output="完成"),
        create_running_job().fail(output="失败", exit_code=2),
        create_running_job().time_out(output="超时"),
    ],
    ids=["completed", "failed", "timed-out"],
)
def test_terminal_job_cannot_transition_again(
    terminal_job: BackgroundJob,
) -> None:
    """任意终态都不能再次发生状态转换。"""

    with pytest.raises(ValueError, match="不能再次转换状态"):
        terminal_job.complete(output="重复完成")

    with pytest.raises(ValueError, match="不能再次转换状态"):
        terminal_job.fail(output="重复失败", exit_code=1)

    with pytest.raises(ValueError, match="不能再次转换状态"):
        terminal_job.time_out(output="重复超时")


@pytest.mark.parametrize(
    "invalid_job_id",
    [
        "",
        "bg_123",
        "task_1234abcd",
        "bg_1234ABCD",
        "bg_1234abcg",
        " bg_1234abcd ",
    ],
)
def test_invalid_job_id_is_rejected(invalid_job_id: str) -> None:
    """Job ID 必须满足 bg_ 加八位小写十六进制字符。"""

    with pytest.raises(ValueError, match="后台 Job ID 非法"):
        BackgroundJob.start(
            job_id=invalid_job_id,
            source_tool_call_id=TEST_TOOL_CALL_ID,
            agent_name=TEST_AGENT_NAME,
            program="python",
            arguments=(),
            timeout_seconds=30,
        )


@pytest.mark.parametrize(
    "invalid_timeout",
    [0, -1, True, False, 1.5, "30", None],
)
def test_invalid_timeout_is_rejected(invalid_timeout: object) -> None:
    """timeout_seconds 必须是真正的大于零的整数。"""

    with pytest.raises(ValueError, match="timeout_seconds"):
        BackgroundJob.start(
            job_id=TEST_JOB_ID,
            source_tool_call_id=TEST_TOOL_CALL_ID,
            agent_name=TEST_AGENT_NAME,
            program="python",
            arguments=(),
            timeout_seconds=invalid_timeout,  # type: ignore[arg-type]
        )


def test_arguments_must_be_immutable_string_tuple() -> None:
    """arguments 必须是不可变的纯字符串元组。"""

    with pytest.raises(TypeError, match="字符串元组"):
        BackgroundJob.start(
            job_id=TEST_JOB_ID,
            source_tool_call_id=TEST_TOOL_CALL_ID,
            agent_name=TEST_AGENT_NAME,
            program="python",
            arguments=["-V"],  # type: ignore[arg-type]
            timeout_seconds=30,
        )

    with pytest.raises(TypeError, match="每一项都必须是字符串"):
        BackgroundJob.start(
            job_id=TEST_JOB_ID,
            source_tool_call_id=TEST_TOOL_CALL_ID,
            agent_name=TEST_AGENT_NAME,
            program="python",
            arguments=("--count", 3),  # type: ignore[arg-type]
            timeout_seconds=30,
        )


def test_program_wrong_type_has_stable_domain_error() -> None:
    """程序名称类型错误时应抛出稳定的领域 TypeError。"""

    with pytest.raises(TypeError, match="program 必须是字符串"):
        BackgroundJob.start(
            job_id=TEST_JOB_ID,
            source_tool_call_id=TEST_TOOL_CALL_ID,
            agent_name=TEST_AGENT_NAME,
            program=123,  # type: ignore[arg-type]
            arguments=(),
            timeout_seconds=30,
        )


def test_completed_job_requires_zero_exit_code() -> None:
    """COMPLETED 状态只能携带退出码 0。"""

    with pytest.raises(ValueError, match="exit_code 必须为 0"):
        replace(
            create_running_job(),
            status=BackgroundJobStatus.COMPLETED,
            exit_code=1,
            finished_at=TEST_FINISHED_AT,
        )


def test_failed_job_requires_failure_evidence() -> None:
    """FAILED 状态必须包含非零退出码或 Worker 错误。"""

    with pytest.raises(ValueError, match="exit_code 不能为 0"):
        replace(
            create_running_job(),
            status=BackgroundJobStatus.FAILED,
            exit_code=0,
            finished_at=TEST_FINISHED_AT,
        )

    with pytest.raises(ValueError, match="至少需要非零 exit_code 或 error"):
        replace(
            create_running_job(),
            status=BackgroundJobStatus.FAILED,
            exit_code=None,
            error=None,
            finished_at=TEST_FINISHED_AT,
        )


def test_timed_out_job_requires_timeout_evidence() -> None:
    """TIMED_OUT 状态不能带退出码，并且必须包含错误说明。"""

    with pytest.raises(ValueError, match="exit_code 必须为 None"):
        replace(
            create_running_job(),
            status=BackgroundJobStatus.TIMED_OUT,
            exit_code=124,
            error="后台命令执行超时",
            finished_at=TEST_FINISHED_AT,
        )

    with pytest.raises(ValueError, match="必须包含超时错误说明"):
        replace(
            create_running_job(),
            status=BackgroundJobStatus.TIMED_OUT,
            exit_code=None,
            error=None,
            finished_at=TEST_FINISHED_AT,
        )
