from evidence_research_agent.api import app


def test_research_openapi_example_starts_a_new_conversation() -> None:
    schema = app.openapi()
    request_schema = schema["components"]["schemas"]["ResearchRequest"]

    assert "conversation_id" not in request_schema["examples"][0]
    assert "conversation_id" not in request_schema["required"]
    assert "首次研究留空" in request_schema["properties"]["conversation_id"]["description"]


def test_research_submission_is_async_and_harness_routes_exist() -> None:
    schema = app.openapi()

    assert "202" in schema["paths"]["/research"]["post"]["responses"]
    assert "/runs/{run_id}" in schema["paths"]
    assert "/runs/{run_id}/events" in schema["paths"]
    assert "/runs/{run_id}/cancel" in schema["paths"]


def test_unified_message_endpoint_exposes_explicit_and_auto_modes() -> None:
    schema = app.openapi()
    message_schema = schema["components"]["schemas"]["MessageRequest"]

    assert "202" in schema["paths"]["/messages"]["post"]["responses"]
    assert message_schema["properties"]["mode"]["enum"] == [
        "auto",
        "research",
        "answer",
        "rewrite",
    ]
    assert "/conversations/{conversation_id}/messages" in schema["paths"]
    assert "/conversations/{conversation_id}/audit" in schema["paths"]
    assert "/conversations/{conversation_id}/reports/{version}/export" in schema["paths"]
