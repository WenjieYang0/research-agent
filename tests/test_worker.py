from types import SimpleNamespace
from uuid import uuid4

from evidence_research_agent.structured_output import StructuredOutputRepairExhausted
from evidence_research_agent.worker import ResearchWorker, is_retryable_run_error
from evidence_research_agent.workflow import RunCancelled, RunLeaseLost


class FakeRepository:
    def __init__(self, run, current=None):
        self.run = run
        self.current = current or run
        self.cancelled = False
        self.failed = None
        self.retry = None

    async def fail_exhausted_expired_runs(self):
        return 0

    async def claim_next_run(self, _worker_id, *, lease_seconds):
        assert lease_seconds == 45
        run, self.run = self.run, None
        return run

    async def heartbeat(self, *_args, **_kwargs):
        return True

    async def lease_is_owned(self, *_args, **_kwargs):
        return True

    async def cancel(self, _run_id):
        self.cancelled = True

    async def get_run(self, _run_id):
        return self.current

    async def schedule_retry(self, _run_id, error, *, delay_seconds):
        self.retry = (error, delay_seconds)

    async def fail(self, _run_id, error):
        self.failed = error


class FakeWorkflow:
    def __init__(self, error=None):
        self.error = error
        self.lease_owner = None

    async def execute_run(self, _run_id, *, lease_owner):
        self.lease_owner = lease_owner
        if self.error:
            raise self.error


def settings():
    return SimpleNamespace(
        worker_lease_seconds=45,
        worker_heartbeat_seconds=10,
        worker_poll_seconds=0.01,
        run_retry_backoff_seconds=10,
    )


async def test_worker_processes_claimed_run() -> None:
    run = SimpleNamespace(id=uuid4(), attempt_count=1, max_attempts=3)
    repository = FakeRepository(run)
    workflow = FakeWorkflow()
    worker = ResearchWorker(settings(), repository, workflow, worker_id="worker-test")

    assert await worker.run_once()
    assert workflow.lease_owner == "worker-test"
    assert repository.failed is None


async def test_worker_schedules_transient_failure_separately() -> None:
    class TemporaryError(RuntimeError):
        status_code = 503

    run = SimpleNamespace(id=uuid4(), attempt_count=1, max_attempts=3)
    repository = FakeRepository(run)
    worker = ResearchWorker(
        settings(), repository, FakeWorkflow(TemporaryError("outage")), worker_id="worker-test"
    )

    await worker.run_once()

    assert repository.retry is not None
    assert repository.retry[1] == 10
    assert repository.failed is None


async def test_worker_does_not_retry_exhausted_structured_output() -> None:
    run = SimpleNamespace(id=uuid4(), attempt_count=1, max_attempts=3)
    repository = FakeRepository(run)
    error = StructuredOutputRepairExhausted("invalid after repair")
    worker = ResearchWorker(settings(), repository, FakeWorkflow(error), worker_id="worker-test")

    await worker.run_once()

    assert repository.retry is None
    assert "StructuredOutputRepairExhausted" in repository.failed


async def test_worker_handles_cancel_and_lost_lease_without_failing() -> None:
    for error, expected_cancelled in (
        (RunCancelled("cancel"), True),
        (RunLeaseLost("lost"), False),
    ):
        run = SimpleNamespace(id=uuid4(), attempt_count=1, max_attempts=3)
        repository = FakeRepository(run)
        worker = ResearchWorker(
            settings(), repository, FakeWorkflow(error), worker_id="worker-test"
        )

        await worker.run_once()

        assert repository.cancelled is expected_cancelled
        assert repository.failed is None


async def test_worker_does_not_mutate_run_after_lease_loss() -> None:
    class TemporaryError(RuntimeError):
        status_code = 503

    run = SimpleNamespace(id=uuid4(), attempt_count=1, max_attempts=3)
    repository = FakeRepository(run)

    async def lease_lost(*_args, **_kwargs):
        return False

    repository.lease_is_owned = lease_lost
    worker = ResearchWorker(
        settings(), repository, FakeWorkflow(TemporaryError("outage")), worker_id="worker-test"
    )

    await worker.run_once()

    assert repository.retry is None
    assert repository.failed is None


def test_retry_classifier_separates_format_and_network_errors() -> None:
    class TemporaryError(RuntimeError):
        status_code = 503

    assert is_retryable_run_error(TemporaryError("outage"))
    assert not is_retryable_run_error(StructuredOutputRepairExhausted("bad JSON"))
