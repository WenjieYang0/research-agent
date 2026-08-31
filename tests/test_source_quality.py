from evidence_research_agent.source_quality import assess_source_quality


def test_source_quality_prefers_primary_sources() -> None:
    government = assess_source_quality("https://www.nist.gov/ai/rmf")
    paper = assess_source_quality("https://arxiv.org/abs/2501.00001")
    community = assess_source_quality("https://example.medium.com/agent-opinion")

    assert government.is_primary
    assert paper.is_primary
    assert government.score > community.score
    assert paper.score > community.score


def test_source_quality_marks_official_documentation() -> None:
    result = assess_source_quality("https://docs.python.org/3/library/asyncio.html")

    assert result.category == "official_documentation"
    assert result.is_primary


def test_source_quality_does_not_treat_developer_community_as_vendor_documentation() -> None:
    result = assess_source_quality("https://developer.cloud.tencent.com/article/2546388")

    assert result.category == "community_or_self_published"
    assert not result.is_primary


def test_source_quality_recognizes_browser_vendor_documentation() -> None:
    chrome = assess_source_quality("https://developer.chrome.com/blog/io24-webassembly-webgpu-1")
    web_dev = assess_source_quality("https://web.dev/articles/webassembly-threads")

    assert chrome.is_primary
    assert web_dev.is_primary


def test_source_quality_distinguishes_vendor_articles_from_docs_and_research() -> None:
    vendor_article = assess_source_quality(
        "https://aws.amazon.com/cn/blogs/china/context-engineering/"
    )
    paper = assess_source_quality("https://www.preprints.org/manuscript/202605.2065")
    community_docs = assess_source_quality(
        "https://github.com/datawhalechina/hello-agents/blob/main/docs/chapter9.md"
    )

    assert vendor_article.category == "official_vendor_article"
    assert vendor_article.score < paper.score
    assert paper.category == "scholarly_publication"
    assert community_docs.category == "documentation_site"
    assert not community_docs.is_primary


def test_source_quality_recognizes_official_mcp_documentation() -> None:
    result = assess_source_quality("https://modelcontextprotocol.io/specification/2025-06-18")

    assert result.category == "official_protocol_documentation"
    assert result.score >= 0.9
    assert result.is_primary
