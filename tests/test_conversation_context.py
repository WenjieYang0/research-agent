from evidence_research_agent.conversation_context import ConversationContext


def test_conversation_context_keeps_recent_turns_and_current_report_together() -> None:
    context = ConversationContext(
        memory_summary="正在研究 Agent 记忆",
        active_topic="长期记忆",
        writing_preferences=("使用中文",),
        recent_messages=(("user", "缩短第二节"), ("assistant", "已修改")),
        current_report="# 当前报告\n正文",
        evidence=(),
    )

    rendered = context.render(include_report=True, include_evidence=False)

    assert "缩短第二节" in rendered
    assert "# 当前报告" in rendered
    assert "长期记忆" in rendered
