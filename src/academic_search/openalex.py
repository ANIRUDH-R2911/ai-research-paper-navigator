import logging
from datetime import date
from typing import Any
import time

import httpx

from src.schemas.paper import PaperMetadata

logger = logging.getLogger(__name__)

OPENALEX_API_URL = "https://api.openalex.org/works"
DEFAULT_TIMEOUT = 20.0
MAX_RESULTS_PER_REQUEST = 100


class OpenAlexProvider:
    source_provider = "openalex"

    def __init__(self, timeout: float = DEFAULT_TIMEOUT, max_retries: int = 2,
                 retry_backoff_seconds: float = 2.0,) -> None:
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds

    def search(self, query: str, max_results: int = 10) -> list[PaperMetadata]:
        query = query.strip()
        if not query:
            raise ValueError("Search query cannot be empty.")

        if not 1 <= max_results <= MAX_RESULTS_PER_REQUEST:
            raise ValueError(f"max_results must be between 1 and {MAX_RESULTS_PER_REQUEST}.")

        response = self.get_with_retries(
            params={
                "search": query,
                "per_page": max_results,
            }
        )
        payload = response.json()
        response.raise_for_status()
        works = payload.get("results", [])
        papers: list[PaperMetadata] = []
        for work in works:
            try:
                papers.append(self.map_work(work))
            except (TypeError, ValueError, KeyError) as exc:
                logger.warning("Skipping an invalid OpenAlex record: %s", exc)

        return papers

    @staticmethod
    def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
        if not inverted_index:
            return None

        positioned_words: dict[int, str] = {}
        for word, positions in inverted_index.items():
            for position in positions:
                positioned_words[position] = word

        if not positioned_words:
            return None
        return " ".join(positioned_words[position] for position in sorted(positioned_words))

    @staticmethod
    def normalize_doi(doi: str | None) -> str | None:
        if not doi:
            return None

        normalized = doi.strip()
        for prefix in (
            "https://doi.org/",
            "http://doi.org/",
            "https://dx.doi.org/",
            "http://dx.doi.org/",
        ):
            if normalized.lower().startswith(prefix):
                normalized = normalized[len(prefix):]
                break

        return normalized or None

    @staticmethod
    def valid_url(value: Any) -> str | None:
        if not isinstance(value, str):
            return None

        value = value.strip()
        if value.startswith(("https://", "http://")):
            return value

        return None

    def get_with_retries(self, params: dict) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            try:
                response = httpx.get(OPENALEX_API_URL, params=params, timeout=self.timeout)
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in (429, 500, 502, 503, 504):
                    raise
                if attempt == self.max_retries:
                    raise
                retry_after = exc.response.headers.get("Retry-After")
                try:
                    delay = float(retry_after)
                except (TypeError, ValueError):
                    delay = self.retry_backoff_seconds * (2 ** attempt)
                time.sleep(delay)
            except httpx.RequestError:
                if attempt == self.max_retries:
                    raise
                time.sleep(self.retry_backoff_seconds * (2 ** attempt))
        raise RuntimeError("OpenAlex request failed after retries.")

    @classmethod
    def map_work(cls, work: dict[str, Any]) -> PaperMetadata:
        title = work.get("title") or work.get("display_name")
        if not title:
            raise ValueError("OpenAlex record has no title.")

        authors = [
            authorship.get("author", {}).get("display_name")
            for authorship in work.get("authorships", [])
            if isinstance(authorship, dict)
            and isinstance(authorship.get("author"), dict)
            and authorship["author"].get("display_name")
        ]
        abstract = cls.reconstruct_abstract(work.get("abstract_inverted_index"))
        publication_date = None
        raw_date = work.get("publication_date")
        if raw_date:
            try:
                publication_date = date.fromisoformat(raw_date)
            except (TypeError, ValueError):
                logger.warning("Invalid publication date in OpenAlex record: %s", raw_date)

        primary_location = work.get("primary_location") or {}
        best_oa_location = work.get("best_oa_location") or {}
        landing_page_url = (
            cls.valid_url(primary_location.get("landing_page_url"))
            or cls.valid_url(best_oa_location.get("landing_page_url"))
        )
        pdf_url = (
            cls.valid_url(best_oa_location.get("pdf_url"))
            or cls.valid_url(primary_location.get("pdf_url"))
        )
        ids = work.get("ids") or {}
        openalex_id = work.get("id")
        keywords = [
            keyword["display_name"]
            for keyword in work.get("keywords", [])
            if isinstance(keyword, dict)
            and keyword.get("display_name")
        ]
        raw_citation_count = work.get("cited_by_count")
        citation_count = (
            raw_citation_count
            if isinstance(raw_citation_count, int)
            and raw_citation_count >= 0
            else None
        )
        raw_year = work.get("publication_year")
        publication_year = (
            raw_year
            if isinstance(raw_year, int)
            and 1400 <= raw_year <= 2100
            else None
        )
        open_access = work.get("open_access") or {}
        is_open_access = open_access.get("is_oa")
        if not isinstance(is_open_access, bool):
            is_open_access = None

        return PaperMetadata(
            source_provider="openalex",
            source_record_id=openalex_id,
            title=title,
            abstract=abstract,
            authors=authors,
            doi=cls.normalize_doi(ids.get("doi")),
            arxiv_id=ids.get("arxiv"),
            openalex_id=openalex_id,
            publication_date=publication_date,
            publication_year=publication_year,
            paper_type=work.get("type"),
            keywords=keywords,
            landing_page_url=landing_page_url,
            pdf_url=pdf_url,
            is_open_access=is_open_access,
            citation_count=citation_count,
            source_metadata={
                "language": work.get("language"),
                "type_crossref": work.get("type_crossref"),
            },
        )
