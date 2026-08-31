from typing import Protocol

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .schemas import SearchResult


class SearchProvider(Protocol):
    async def search(
        self, query: str, max_results: int, *, time_range: str | None = None
    ) -> list[SearchResult]: ...


class TavilySearchProvider:
    """Tavily is used for source discovery; snippets are never stored as evidence."""

    def __init__(self, api_key: str, client: httpx.AsyncClient | None = None) -> None:
        self._api_key = api_key
        self._client = client

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
        reraise=True,
    )
    async def search(
        self, query: str, max_results: int, *, time_range: str | None = None
    ) -> list[SearchResult]:
        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=30.0)
        try:
            response = await client.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "query": query,
                    "search_depth": "basic",
                    "max_results": max_results,
                    "include_answer": False,
                    "include_raw_content": False,
                    **({"time_range": time_range} if time_range else {}),
                },
            )
            response.raise_for_status()
            payload = response.json()
            return [
                SearchResult(
                    title=item.get("title") or item["url"],
                    url=item["url"],
                    snippet=item.get("content", ""),
                    score=item.get("score"),
                    published_date=item.get("published_date"),
                )
                for item in payload.get("results", [])
                if item.get("url")
            ]
        finally:
            if owns_client:
                await client.aclose()


class TavilyContentExtractor:
    """Fetch readable source text when a publisher blocks the direct HTTP fetcher."""

    def __init__(self, api_key: str, client: httpx.AsyncClient | None = None) -> None:
        self._api_key = api_key
        self._client = client

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=2),
        reraise=True,
    )
    async def extract(self, urls: list[str]) -> dict[str, str]:
        if not urls:
            return {}
        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=30.0)
        try:
            response = await client.post(
                "https://api.tavily.com/extract",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"urls": urls, "extract_depth": "basic"},
            )
            response.raise_for_status()
            payload = response.json()
            return {
                str(item["url"]): str(item.get("raw_content") or "").strip()
                for item in payload.get("results", [])
                if item.get("url") and len(str(item.get("raw_content") or "").strip()) >= 200
            }
        finally:
            if owns_client:
                await client.aclose()
