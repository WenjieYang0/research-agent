import asyncio
import sys
import uuid
from collections.abc import Coroutine
from typing import cast

import typer

from .config import get_settings
from .db import create_engine, create_schema, create_session_factory
from .interactive import InteractiveChat, ensure_local_database
from .report_export import ExportFormat, ReportExportService
from .repository import ResearchRepository
from .schemas import ResearchResult
from .worker import ResearchWorker
from .workflow import ResearchWorkflow

app = typer.Typer(
    name="evidence-research",
    help="Evidence-centric deep research commands.",
    no_args_is_help=True,
)


def _configure_windows_console() -> None:
    """Match Python output to modern PowerShell/Windows Terminal UTF-8 consoles."""
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")


_configure_windows_console()


def _print_research_result(result: ResearchResult) -> None:
    typer.echo(f"Conversation: {result.conversation_id}")
    typer.echo(f"Run: {result.run_id}")
    typer.echo(f"Report v{result.report_version}: {result.report_path}")
    if result.audit_path:
        typer.echo(f"Audit: {result.audit_path}")
    typer.echo(f"Quality: {result.quality_status}")
    if result.quality_warning:
        typer.echo(f"Warning: {result.quality_warning}")
    if result.metrics is not None:
        typer.echo(
            "Metrics: "
            f"citation_recall={result.metrics.citation_recall:.2f}, "
            f"citation_support={result.metrics.citation_support_rate:.2f}, "
            f"source_quality={result.metrics.source_quality_average:.2f}, "
            f"primary_ratio={result.metrics.primary_source_ratio:.2f}, "
            f"question_coverage={result.metrics.planned_question_coverage:.2f}"
        )
    typer.echo(
        "Retries: "
        f"network={result.retry_counts.network}, "
        f"structured_output={result.retry_counts.structured_output}, "
        f"writer_citation={result.retry_counts.writer_citation}, "
        f"writer_grounding={result.retry_counts.writer_grounding}"
    )
    typer.echo(
        "Usage: "
        f"requests={result.usage.requests}, "
        f"input_tokens={result.usage.input_tokens}, "
        f"output_tokens={result.usage.output_tokens}, "
        f"total_tokens={result.usage.total_tokens}"
    )


def _run_async[T](coroutine: Coroutine[object, object, T]) -> T:
    """Run an async command from a synchronous CLI entry point."""
    return asyncio.run(coroutine)


@app.command("research")
def research(
    topic: str = typer.Argument(..., help="Research question or brief."),
    conversation: str | None = typer.Option(
        None, "--conversation", help="Continue an existing product-level conversation UUID."
    ),
) -> None:
    """Run web research and write a cited Markdown report."""

    async def run() -> None:
        settings = get_settings()
        engine = create_engine(settings)
        try:
            await create_schema(engine)
            factory = create_session_factory(engine)
            workflow = ResearchWorkflow(settings, factory)
            conversation_id = uuid.UUID(conversation) if conversation else None
            result = await workflow.run(topic, conversation_id)
            _print_research_result(result)
        finally:
            await engine.dispose()

    _run_async(run())


@app.command("rewrite")
def rewrite(
    conversation: str = typer.Argument(..., help="Existing product-level conversation UUID."),
    instruction: str = typer.Argument(..., help="How the report should be rewritten."),
) -> None:
    """Edit the current report without performing another web search."""

    async def run() -> None:
        settings = get_settings()
        engine = create_engine(settings)
        try:
            factory = create_session_factory(engine)
            workflow = ResearchWorkflow(settings, factory)
            result = await workflow.rewrite(uuid.UUID(conversation), instruction)
            _print_research_result(result)
        finally:
            await engine.dispose()

    _run_async(run())


@app.command("message")
def message(
    content: str = typer.Argument(..., help="One research-conversation message."),
    conversation: str | None = typer.Option(
        None, "--conversation", help="Existing conversation UUID; omit for the first turn."
    ),
    mode: str = typer.Option("auto", "--mode", help="auto, research, answer, or rewrite."),
) -> None:
    """Queue a message through the unified multi-turn router."""

    async def run() -> None:
        settings = get_settings()
        engine = create_engine(settings)
        try:
            await create_schema(engine)
            factory = create_session_factory(engine)
            workflow = ResearchWorkflow(settings, factory)
            conversation_id = uuid.UUID(conversation) if conversation else None
            queued = await workflow.enqueue_message(content, conversation_id, mode=mode.lower())
            typer.echo(f"Conversation: {queued.conversation_id}")
            typer.echo(f"Run: {queued.run_id}")
            typer.echo(f"Status: {queued.status}")
            resolved = queued.resolved_mode or "pending"
            typer.echo(f"Route: requested={queued.requested_mode}, resolved={resolved}")
        finally:
            await engine.dispose()

    _run_async(run())


@app.command("chat")
def chat() -> None:
    """Start one-command interactive research conversations."""

    async def run() -> None:
        settings = get_settings()
        engine = create_engine(settings)
        try:
            typer.echo("正在检查本地数据库……")
            await ensure_local_database(engine)
            factory = create_session_factory(engine)
            repository = ResearchRepository(factory)
            workflow = ResearchWorkflow(settings, factory)
            worker = ResearchWorker(settings, repository, workflow)
            await InteractiveChat(
                settings,
                repository,
                workflow,
                worker,
                input_fn=input,
                output_fn=typer.echo,
            ).run()
        finally:
            await engine.dispose()

    try:
        _run_async(run())
    except RuntimeError as exc:
        typer.echo(f"无法启动交互模式：{exc}")
        raise typer.Exit(code=1) from exc


@app.command("export-report")
def export_report(
    conversation: str = typer.Argument(..., help="Conversation UUID."),
    version: int | None = typer.Option(None, min=1, help="Default: latest report version."),
    export_format: str = typer.Option(
        "md",
        "--format",
        help="md, docx, or pdf",
    ),
) -> None:
    """Export one saved report without model or search calls."""
    if export_format not in {"md", "docx", "pdf"}:
        raise typer.BadParameter("format must be md, docx, or pdf")

    async def run() -> None:
        settings = get_settings()
        engine = create_engine(settings)
        try:
            await create_schema(engine)
            repository = ResearchRepository(create_session_factory(engine))
            result = await ReportExportService(settings, repository).export(
                uuid.UUID(conversation),
                version=version,
                export_format=cast(ExportFormat, export_format),
            )
            typer.echo(f"Report: v{result.report_version}")
            typer.echo(f"Format: {result.format}")
            typer.echo(f"Template: {result.template_version}")
            typer.echo(f"Cache: {'hit' if result.cached else 'miss'}")
            typer.echo(f"File: {result.artifact_path}")
        finally:
            await engine.dispose()

    _run_async(run())


@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    """Start the local FastAPI service."""
    import uvicorn

    uvicorn.run("evidence_research_agent.api:app", host=host, port=port, reload=False)


@app.command("worker")
def worker(
    once: bool = typer.Option(False, help="Process at most one queued run and exit."),
) -> None:
    """Run the PostgreSQL-backed research worker."""

    async def run() -> None:
        settings = get_settings()
        engine = create_engine(settings)
        try:
            await create_schema(engine)
            factory = create_session_factory(engine)
            repository = ResearchRepository(factory)
            research_worker = ResearchWorker(
                settings,
                repository,
                ResearchWorkflow(settings, factory),
            )
            typer.echo(f"Worker: {research_worker.worker_id}")
            if once:
                processed = await research_worker.run_once()
                typer.echo("Processed one run" if processed else "No queued run")
            else:
                await research_worker.run_forever()
        finally:
            await engine.dispose()

    try:
        _run_async(run())
    except KeyboardInterrupt:
        typer.echo("Worker stopped")


if __name__ == "__main__":
    app()
