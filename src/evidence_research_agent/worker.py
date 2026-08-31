import asyncio
import contextlib
import socket
import uuid

import httpx

from .config import Settings
from .models import ResearchRun
from .repository import ResearchRepository
from .structured_output import StructuredOutputRepairExhausted, is_transient_model_error
from .workflow import ResearchWorkflow, RunCancelled, RunLeaseLost


def is_retryable_run_error(error: Exception) -> bool:
    if isinstance(error, StructuredOutputRepairExhausted):
        return False
    return is_transient_model_error(error) or isinstance(
        error, (httpx.TransportError, TimeoutError, OSError)
    )


class ResearchWorker:
    def __init__(
        self,
        settings: Settings,
        repository: ResearchRepository,
        workflow: ResearchWorkflow,
        *,
        worker_id: str | None = None,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._workflow = workflow
        self.worker_id = worker_id or f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"

    async def run_forever(self) -> None:
        while True:
            processed = await self.run_once()
            if not processed:
                await asyncio.sleep(self._settings.worker_poll_seconds)

    async def run_once(self) -> bool:
        await self._repository.fail_exhausted_expired_runs()
        run = await self._repository.claim_next_run(
            self.worker_id,
            lease_seconds=self._settings.worker_lease_seconds,
        )
        if run is None:
            return False
        await self._process_claimed_run(run)
        return True

    async def run_target(self, run_id: uuid.UUID) -> bool:
        """Process a specific queued run without consuming unrelated work."""
        await self._repository.fail_exhausted_expired_runs()
        run = await self._repository.claim_run(
            run_id,
            self.worker_id,
            lease_seconds=self._settings.worker_lease_seconds,
        )
        if run is None:
            return False
        await self._process_claimed_run(run)
        return True

    async def _process_claimed_run(self, run: ResearchRun) -> None:
        heartbeat_stop = asyncio.Event()
        heartbeat = asyncio.create_task(self._heartbeat(run.id, heartbeat_stop))
        try:
            await self._workflow.execute_run(run.id, lease_owner=self.worker_id)
        except RunCancelled:
            if await self._repository.lease_is_owned(run.id, self.worker_id):
                await self._repository.cancel(run.id)
        except RunLeaseLost:
            pass
        except Exception as exc:
            if not await self._repository.lease_is_owned(run.id, self.worker_id):
                return True
            current = await self._repository.get_run(run.id)
            if is_retryable_run_error(exc) and current.attempt_count < current.max_attempts:
                delay = self._settings.run_retry_backoff_seconds * (
                    2 ** (current.attempt_count - 1)
                )
                await self._repository.schedule_retry(
                    run.id,
                    f"{type(exc).__name__}: {exc}",
                    delay_seconds=delay,
                )
            else:
                await self._repository.fail(run.id, f"{type(exc).__name__}: {exc}")
        finally:
            heartbeat_stop.set()
            heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat

    async def _heartbeat(self, run_id: uuid.UUID, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._settings.worker_heartbeat_seconds)
            except TimeoutError:
                renewed = await self._repository.heartbeat(
                    run_id,
                    self.worker_id,
                    lease_seconds=self._settings.worker_lease_seconds,
                )
                if not renewed:
                    return
