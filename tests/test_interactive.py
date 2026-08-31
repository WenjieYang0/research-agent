from types import SimpleNamespace
from uuid import uuid4

import evidence_research_agent.interactive as interactive_module
from evidence_research_agent.interactive import InteractiveChat
from evidence_research_agent.schemas import OnDemandAuditResult


class FakeRepository:
    def __init__(self) -> None:
        self.status = SimpleNamespace(status="queued")

    async def get_run_status(self, _run_id):
        return self.status

    async def list_run_events(self, _run_id, _after_id=0):
        return []


class FakeWorkflow:
    def __init__(self, conversation_id, run_id) -> None:
        self.conversation_id = conversation_id
        self.run_id = run_id

    async def enqueue_message(self, _content, _conversation_id, *, mode):
        return SimpleNamespace(
            conversation_id=self.conversation_id,
            run_id=self.run_id,
            requested_mode=mode,
        )


class FakeWorker:
    def __init__(self, repository) -> None:
        self.repository = repository

    async def run_target(self, _run_id):
        self.repository.status = SimpleNamespace(
            status="completed",
            error=None,
            quality_status="verified",
            quality_warning=None,
            response_text="Complete cited response [1].",
            report_path="artifacts/report-v1.md",
            audit_path="artifacts/report-v1.audit.json",
        )
        return True


async def test_interactive_submit_displays_complete_result() -> None:
    conversation_id = uuid4()
    run_id = uuid4()
    repository = FakeRepository()
    output = []
    chat = InteractiveChat(
        SimpleNamespace(worker_poll_seconds=0),
        repository,
        FakeWorkflow(conversation_id, run_id),
        FakeWorker(repository),
        output_fn=output.append,
    )

    await chat._submit("Research this")

    assert chat.conversation_id == conversation_id
    assert any("Complete cited response [1]." in item for item in output)
    assert any("报告文件" in item for item in output)


async def test_interactive_mode_command_is_explicit() -> None:
    output = []
    chat = InteractiveChat(
        SimpleNamespace(),
        SimpleNamespace(),
        SimpleNamespace(),
        SimpleNamespace(),
        output_fn=output.append,
    )

    await chat._handle_command("/mode rewrite")
    await chat._handle_command("/mode unsupported")

    assert chat.mode == "rewrite"
    assert any("可选 mode" in item for item in output)


async def test_audit_is_an_explicit_command_not_a_routed_message(monkeypatch) -> None:
    conversation_id = uuid4()
    output = []

    class FakeAuditService:
        def __init__(self, *_args) -> None:
            pass

        async def audit(self, selected_conversation_id, question):
            return OnDemandAuditResult(
                conversation_id=selected_conversation_id,
                report_version=2,
                question=question,
                warnings=["bounded audit"],
            )

    monkeypatch.setattr(interactive_module, "OnDemandAuditService", FakeAuditService)
    workflow = SimpleNamespace()
    chat = InteractiveChat(
        SimpleNamespace(),
        SimpleNamespace(),
        workflow,
        SimpleNamespace(),
        output_fn=output.append,
    )
    chat.conversation_id = conversation_id

    await chat._handle_command("/audit 为什么支持这个结论？")

    assert any("报告 v2 按需审计" in item for item in output)
    assert any("bounded audit" in item for item in output)
