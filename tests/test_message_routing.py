from types import SimpleNamespace
from uuid import uuid4

from evidence_research_agent.workflow import ResearchWorkflow


class EmptyConversationRepository:
    def __init__(self) -> None:
        self.route = None

    async def set_phase(self, *_args, **_kwargs) -> None:
        pass

    async def cancellation_requested(self, _run_id) -> bool:
        return False

    async def conversation_has_evidence(self, _conversation_id) -> bool:
        return False

    async def set_resolved_mode(self, _run_id, mode, reason, *, automatic, **_kwargs) -> None:
        self.route = (mode, reason, automatic)


async def test_auto_route_uses_research_when_conversation_has_no_evidence() -> None:
    workflow = ResearchWorkflow.__new__(ResearchWorkflow)
    workflow._settings = SimpleNamespace()
    workflow._repository = EmptyConversationRepository()

    mode, contextual_query = await workflow._route_message(
        uuid4(),
        uuid4(),
        "首次调研 Agent 可靠性",
        requested_mode="auto",
        lease_owner=None,
    )

    assert mode == "research"
    assert contextual_query == "首次调研 Agent 可靠性"
    assert workflow._repository.route[0] == "research"
    assert workflow._repository.route[2] is True


class EvidenceConversationRepository(EmptyConversationRepository):
    def __init__(self) -> None:
        super().__init__()
        self.events = []

    async def conversation_has_evidence(self, _conversation_id) -> bool:
        return True

    async def get_conversation_memory(self, _conversation_id):
        return "existing summary", {
            "active_topic": "MCP security",
            "writing_preferences": ["concise"],
        }

    async def cancellation_requested(self, _run_id) -> bool:
        return False

    async def record_event(self, _run_id, kind, _message, *, data=None) -> None:
        self.events.append((kind, data))


async def test_auto_route_bypasses_model_for_clear_follow_up_intents() -> None:
    workflow = ResearchWorkflow.__new__(ResearchWorkflow)
    workflow._settings = SimpleNamespace()
    workflow._repository = EvidenceConversationRepository()

    rewrite, _ = await workflow._route_message(
        uuid4(),
        uuid4(),
        "把当前报告压缩为500字",
        requested_mode="auto",
        lease_owner=None,
    )
    research, _ = await workflow._route_message(
        uuid4(),
        uuid4(),
        "继续搜索OAuth 2.1资料并更新报告",
        requested_mode="auto",
        lease_owner=None,
    )
    answer, _ = await workflow._route_message(
        uuid4(),
        uuid4(),
        "基于当前报告，用三句话告诉我结论",
        requested_mode="auto",
        lease_owner=None,
    )

    assert (rewrite, research, answer) == ("rewrite", "research", "answer")
    assert [item[0] for item in workflow._repository.events] == [
        "fast_path_selected",
        "fast_path_selected",
        "fast_path_selected",
    ]
