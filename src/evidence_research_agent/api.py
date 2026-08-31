import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .config import get_settings
from .conversation_context import estimate_tokens
from .db import check_database, create_engine, create_schema, create_session_factory
from .on_demand_audit import OnDemandAuditService
from .report_export import ReportExportService
from .repository import ResearchRepository
from .schemas import (
    ConversationContextResult,
    ConversationMessageResult,
    OnDemandAuditResult,
    QueuedRun,
    ReportAudit,
    RunEventResult,
    RunStatus,
)
from .workflow import ResearchWorkflow


class ResearchRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "topic": "Agent 在 2026 年的发展趋势是怎样？写一个 100 字以内的报告。",
                }
            ]
        }
    )

    topic: str = Field(min_length=3, max_length=4000)
    conversation_id: uuid.UUID | None = Field(
        default=None,
        description="首次研究留空；继续已有研究时填写接口返回的 conversation_id。",
    )


class RewriteRequest(BaseModel):
    instruction: str = Field(min_length=3, max_length=4000)


class AuditRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class MessageRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "content": "补充最新的 Agent 可靠性技术，再更新报告。",
                    "conversation_id": "e3d99df3-1149-459d-8abe-9527efd6492f",
                    "mode": "auto",
                }
            ]
        }
    )

    content: str = Field(min_length=3, max_length=4000)
    conversation_id: uuid.UUID | None = Field(
        default=None,
        description="首次消息留空；继续会话时填写已有 conversation_id。",
    )
    mode: Literal["auto", "research", "answer", "rewrite"] = Field(
        default="auto",
        description="auto 自动判断；也可强制指定 research、answer 或 rewrite。",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    engine = create_engine(settings)
    await create_schema(engine)
    app.state.settings = settings
    app.state.engine = engine
    factory = create_session_factory(engine)
    app.state.workflow = ResearchWorkflow(settings, factory)
    app.state.repository = ResearchRepository(factory)
    yield
    await engine.dispose()


app = FastAPI(title="Evidence Research Agent", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health(request: Request) -> dict[str, str]:
    await check_database(request.app.state.engine)
    return {"status": "ok"}


@app.post("/research", response_model=QueuedRun, status_code=status.HTTP_202_ACCEPTED)
async def research(payload: ResearchRequest, request: Request) -> QueuedRun:
    try:
        return await request.app.state.workflow.enqueue_research(
            payload.topic, payload.conversation_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/messages", response_model=QueuedRun, status_code=status.HTTP_202_ACCEPTED)
async def message(payload: MessageRequest, request: Request) -> QueuedRun:
    """Queue one turn through explicit or automatic research-conversation routing."""
    try:
        return await request.app.state.workflow.enqueue_message(
            payload.content,
            payload.conversation_id,
            mode=payload.mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post(
    "/conversations/{conversation_id}/rewrite",
    response_model=QueuedRun,
    status_code=status.HTTP_202_ACCEPTED,
)
async def rewrite(
    conversation_id: uuid.UUID, payload: RewriteRequest, request: Request
) -> QueuedRun:
    try:
        return await request.app.state.workflow.enqueue_rewrite(
            conversation_id, payload.instruction
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/runs/{run_id}", response_model=RunStatus)
async def run_status(run_id: uuid.UUID, request: Request) -> RunStatus:
    try:
        return await request.app.state.repository.get_run_status(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/runs/{run_id}/events", response_model=list[RunEventResult])
async def run_events(
    run_id: uuid.UUID,
    request: Request,
    after_id: int = Query(default=0, ge=0),
) -> list[RunEventResult]:
    try:
        return await request.app.state.repository.list_run_events(run_id, after_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get(
    "/conversations/{conversation_id}/messages",
    response_model=list[ConversationMessageResult],
)
async def conversation_messages(
    conversation_id: uuid.UUID, request: Request
) -> list[ConversationMessageResult]:
    try:
        return await request.app.state.repository.list_conversation_messages(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get(
    "/conversations/{conversation_id}/context",
    response_model=ConversationContextResult,
)
async def conversation_context(
    conversation_id: uuid.UUID, request: Request
) -> ConversationContextResult:
    try:
        summary, memory = await request.app.state.repository.get_conversation_memory(
            conversation_id
        )
        snapshot = await request.app.state.repository.get_latest_memory_snapshot(conversation_id)
        messages = await request.app.state.repository.list_conversation_messages(conversation_id)
        history_tokens = sum(estimate_tokens(item.content) for item in messages)
        settings = request.app.state.settings
        trigger = int(settings.context_window_tokens * settings.context_compaction_trigger_ratio)
        return ConversationContextResult(
            conversation_id=conversation_id,
            memory_summary=summary,
            active_topic=str(memory.get("active_topic", "")),
            writing_preferences=list(memory.get("writing_preferences", [])),
            memory_version=snapshot.version if snapshot else 0,
            estimated_history_tokens=history_tokens,
            compaction_trigger_tokens=trigger,
            context_usage_ratio=min(1.0, history_tokens / max(1, trigger)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post(
    "/conversations/{conversation_id}/audit",
    response_model=OnDemandAuditResult,
)
async def audit_claims(
    conversation_id: uuid.UUID,
    payload: AuditRequest,
    request: Request,
) -> OnDemandAuditResult:
    """Explicitly inspect how the latest report is supported by saved evidence."""
    try:
        service = OnDemandAuditService(
            request.app.state.settings,
            request.app.state.repository,
        )
        return await service.audit(conversation_id, payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/runs/{run_id}/cancel", response_model=RunStatus)
async def cancel_run(run_id: uuid.UUID, request: Request) -> RunStatus:
    try:
        return await request.app.state.repository.request_cancel(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/conversations/{conversation_id}/reports/{version}/audit")
def report_audit(conversation_id: uuid.UUID, version: int, request: Request) -> dict[str, object]:
    path: Path = (
        request.app.state.settings.artifacts_dir
        / str(conversation_id)
        / f"report-v{version}.audit.json"
    )
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Report audit not found")
    return ReportAudit.model_validate_json(path.read_text(encoding="utf-8")).model_dump(mode="json")


@app.get("/conversations/{conversation_id}/reports/{version}/export")
async def export_report(
    conversation_id: uuid.UUID,
    version: int,
    request: Request,
    export_format: Literal["md", "docx", "pdf"] = Query(default="md", alias="format"),
) -> FileResponse:
    """Deterministically render one saved report version without invoking an Agent."""
    try:
        result = await ReportExportService(
            request.app.state.settings,
            request.app.state.repository,
        ).export(
            conversation_id,
            version=version,
            export_format=export_format,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    media_types = {
        "md": "text/markdown; charset=utf-8",
        "docx": (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
        "pdf": "application/pdf",
    }
    return FileResponse(
        result.artifact_path,
        media_type=media_types[export_format],
        filename=f"report-v{result.report_version}.{export_format}",
        headers={
            "X-Report-Version": str(result.report_version),
            "X-Export-Template-Version": result.template_version,
            "X-Export-Cache": "hit" if result.cached else "miss",
            "ETag": f'"{result.artifact_hash}"',
        },
    )
