from evidence_research_agent.citation_verification import (
    extract_claims,
    report_body_character_count,
)


def test_extract_claims_tracks_sentence_level_citations() -> None:
    markdown = """# 报告

Agent 可以调用工具[1]。但所有调用都可靠。

## 参考文献
[1] Example
"""

    claims = extract_claims(markdown)

    assert [claim.citations for claim in claims] == [[1], []]
    assert claims[0].text == "Agent 可以调用工具。"


def test_report_body_character_count_excludes_citations_and_bibliography() -> None:
    markdown = "结论共六个字[1]。\n\n## 参考文献\n[1] Example"

    assert report_body_character_count(markdown) == len("结论共六个字。")


def test_citation_after_chinese_period_stays_with_preceding_claim() -> None:
    claims = extract_claims("第一项结论成立。[1]第二项结论不同。[2]")

    assert [claim.citations for claim in claims] == [[1], [2]]
    assert [claim.text for claim in claims] == ["第一项结论成立。", "第二项结论不同。"]
