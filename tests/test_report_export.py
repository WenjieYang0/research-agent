import asyncio
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

from evidence_research_agent.config import Settings
from evidence_research_agent.report_export import (
    EXPORT_TEMPLATE_VERSION,
    ReportExportService,
    parse_markdown,
    render_docx,
    render_html,
)

SAMPLE_REPORT = """# Agent 恢复报告

## 结论

租约与 checkpoint 应组合使用 **并保持幂等** [1]。

| 层 | 职责 |
|---|---|
| Lease | 检测失联 Worker |
| Checkpoint | 复用已完成工作 |

## 参考文献

[1] [PostgreSQL documentation](https://www.postgresql.org/docs/current/explicit-locking.html)
"""


class ExportRepository:
    def __init__(self) -> None:
        self.report = SimpleNamespace(id=uuid4(), version=2, markdown=SAMPLE_REPORT)
        self.cached = None

    async def get_report_version(self, _conversation_id, _version):
        return self.report

    async def get_report_export(self, *_args):
        return self.cached

    async def save_report_export(self, report_version_id, **values):
        self.cached = SimpleNamespace(
            report_version_id=report_version_id,
            **values,
        )
        return self.cached


def test_markdown_parser_preserves_headings_tables_citations_and_links() -> None:
    blocks = parse_markdown(SAMPLE_REPORT)
    rendered = render_html(blocks)

    assert [item.level for item in blocks if item.kind == "heading"] == [1, 2, 2]
    assert len([item for item in blocks if item.kind == "table"]) == 1
    assert "[1]" in rendered
    assert 'href="https://www.postgresql.org/docs/current/explicit-locking.html"' in rendered
    assert "<strong>并保持幂等</strong>" in rendered


def test_docx_renderer_is_byte_deterministic_and_contains_required_parts() -> None:
    blocks = parse_markdown(SAMPLE_REPORT)

    first = render_docx(blocks, report_version=2, content_hash="a" * 64)
    second = render_docx(blocks, report_version=2, content_hash="a" * 64)

    assert first == second
    with ZipFile(BytesIO(first)) as archive:
        assert set(archive.namelist()) >= {
            "[Content_Types].xml",
            "word/document.xml",
            "word/styles.xml",
            "word/_rels/document.xml.rels",
        }
        document = archive.read("word/document.xml").decode("utf-8")
        relationships = archive.read("word/_rels/document.xml.rels").decode("utf-8")
    assert "Agent 恢复报告" in document
    assert "Lease" in document
    assert "hyperlink" in relationships


async def test_markdown_export_is_exact_and_reuses_versioned_cache(tmp_path) -> None:
    repository = ExportRepository()
    conversation_id = uuid4()
    service = ReportExportService(
        Settings(artifacts_dir=tmp_path),
        repository,  # type: ignore[arg-type]
    )

    first = await service.export(conversation_id, version=2, export_format="md")
    second = await service.export(conversation_id, version=2, export_format="md")

    assert not first.cached
    assert second.cached
    assert first.template_version == EXPORT_TEMPLATE_VERSION
    assert first.artifact_path == second.artifact_path
    exported = await asyncio.to_thread(
        Path(first.artifact_path).read_text,
        encoding="utf-8",
    )
    assert exported == SAMPLE_REPORT
