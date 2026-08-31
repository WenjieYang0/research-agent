from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class SourceQuality:
    category: str
    score: float
    is_primary: bool
    reasons: tuple[str, ...]


_SCHOLARLY_HOSTS = (
    "arxiv.org",
    "preprints.org",
    "openreview.net",
    "aclanthology.org",
    "jmlr.org",
    "proceedings.mlr.press",
    "neurips.cc",
    "dl.acm.org",
    "ieeexplore.ieee.org",
    "nature.com",
    "science.org",
    "springer.com",
    "sciencedirect.com",
)
_INSTITUTIONAL_HOSTS = (
    "who.int",
    "oecd.org",
    "worldbank.org",
    "europa.eu",
    "nist.gov",
    "ietf.org",
    "w3.org",
    "iso.org",
)
_OFFICIAL_TECH_HOSTS = (
    "openai.com",
    "anthropic.com",
    "microsoft.com",
    "google.com",
    "googleblog.com",
    "aws.amazon.com",
    "cloud.google.com",
    "chrome.com",
    "web.dev",
    "python.org",
    "modelcontextprotocol.io",
    "owasp.org",
)
_COMMUNITY_HOSTS = (
    "medium.com",
    "substack.com",
    "reddit.com",
    "quora.com",
    "zhihu.com",
    "cnblogs.com",
    "csdn.net",
    "developer.cloud.tencent.com",
    "163.com",
)
_NEWS_HOSTS = (
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "nytimes.com",
    "ft.com",
)


def _matches(host: str, candidates: tuple[str, ...]) -> bool:
    return any(host == candidate or host.endswith(f".{candidate}") for candidate in candidates)


def assess_source_quality(url: str, title: str = "") -> SourceQuality:
    """Return an inspectable prior, not a factual-correctness judgment."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    path = parts.path.lower()
    normalized_title = title.lower()

    if host == "modelcontextprotocol.io" or (
        host == "github.com" and path.startswith("/modelcontextprotocol/")
    ):
        return SourceQuality(
            "official_protocol_documentation",
            0.94,
            True,
            ("official Model Context Protocol publisher",),
        )

    if host.endswith(".gov") or ".gov." in host or _matches(host, _INSTITUTIONAL_HOSTS):
        return SourceQuality(
            "government_or_intergovernmental", 0.95, True, ("institutional domain",)
        )
    if host.endswith(".edu") or ".edu." in host:
        return SourceQuality("academic_institution", 0.88, True, ("academic institution domain",))
    if _matches(host, _SCHOLARLY_HOSTS):
        category = "research_preprint" if host.endswith("arxiv.org") else "scholarly_publication"
        return SourceQuality(category, 0.86, True, ("scholarly publishing domain",))
    if _matches(host, _OFFICIAL_TECH_HOSTS) and any(
        marker in path for marker in ("/blog", "/articles")
    ):
        return SourceQuality(
            "official_vendor_article",
            0.74,
            True,
            ("first-party vendor article; not equivalent to research or documentation",),
        )
    if _matches(host, _OFFICIAL_TECH_HOSTS) and (
        host.startswith(("docs.", "developer.", "developers."))
        or any(
            marker in path
            for marker in ("/docs", "/documentation", "/research")
        )
    ):
        return SourceQuality("official_documentation", 0.84, True, ("official vendor domain",))
    if _matches(host, _COMMUNITY_HOSTS):
        return SourceQuality(
            "community_or_self_published", 0.32, False, ("community publishing domain",)
        )
    first_host_label = host.split(".", 1)[0]
    if (
        host.startswith(("docs.", "developer.", "developers."))
        or first_host_label.endswith("docs")
        or any(marker in path for marker in ("/docs/", "/documentation/", "/api-reference/"))
    ):
        return SourceQuality(
            "documentation_site",
            0.62,
            False,
            ("documentation-oriented host or path without verified publisher identity",),
        )
    if _matches(host, _NEWS_HOSTS):
        return SourceQuality("established_news", 0.68, False, ("established news domain",))
    if any(marker in normalized_title for marker in ("official documentation", "api reference")):
        return SourceQuality("official_documentation", 0.78, True, ("documentation title signal",))
    return SourceQuality("unclassified_web", 0.5, False, ("no strong authority signal",))
