import logging
import re
from typing import Any

import arxiv

from src.schemas.paper import PaperMetadata

logger = logging.getLogger(__name__)

DEFAULT_DELAY_SECONDS = 3.0
DEFAULT_MAX_RESULTS = 100


class ArxivProvider:
    source_provider = "arxiv"
    def __init__(self, client: arxiv.Client | None = None) -> None:
        self.client = client or arxiv.Client(delay_seconds=DEFAULT_DELAY_SECONDS, num_retries=3)

    def search(self, query: str, max_results: int = 10) -> list[PaperMetadata]:
        query = query.strip()
        if not query:
            raise ValueError("Search query cannot be empty.")

        if not 1 <= max_results <= DEFAULT_MAX_RESULTS:
            raise ValueError(f"max_results must be between 1 and {DEFAULT_MAX_RESULTS}.")

        search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
        papers: list[PaperMetadata] = []
        for result in self.client.results(search):
            try:
                papers.append(self.map_result(result))
            except (TypeError, ValueError, KeyError) as exc:
                logger.warning("Skipping an invalid arXiv record: %s", exc)

        return papers

    @staticmethod
    def normalize_arxiv_id(entry_id: str) -> str:
        match = re.search(r"/abs/(.+)$", entry_id)
        identifier = (
            match.group(1)
            if match
            else entry_id.rsplit("/", 1)[-1]
        )
        identifier = identifier.removesuffix(".pdf")
        identifier = re.sub(r"v\d+$", "", identifier)
        if not identifier:
            raise ValueError("arXiv record has no valid identifier.")

        return identifier

    @classmethod
    def map_result(cls, result: Any) -> PaperMetadata:
        title = (result.title or "").strip()
        if not title:
            raise ValueError("arXiv record has no title.")

        entry_id = result.entry_id
        arxiv_id = cls.normalize_arxiv_id(entry_id)
        authors = [
            author.name
            for author in result.authors
            if getattr(author, "name", None)
        ]
        published = result.published
        publication_date = (
            published.date()
            if published is not None
            else None
        )
        categories = list(result.categories or [])
        doi = getattr(result, "doi", None)
        doi = doi.strip() if isinstance(doi, str) and doi.strip() else None
        updated = getattr(result, "updated", None)
        return PaperMetadata(
            source_provider="arxiv",
            source_record_id=arxiv_id,
            title=title,
            abstract=(result.summary or "").strip() or None,
            authors=authors,
            doi=doi,
            arxiv_id=arxiv_id,
            publication_date=publication_date,
            publication_year=(
                publication_date.year
                if publication_date
                else None
            ),
            paper_type=None,
            keywords=categories,
            landing_page_url=entry_id,
            pdf_url=result.pdf_url,
            is_open_access=True,
            citation_count=None,
            source_metadata={
                "primary_category": result.primary_category,
                "categories": categories,
                "updated": (
                    updated.isoformat()
                    if updated is not None
                    else None
                ),
                "journal_ref": getattr(result, "journal_ref", None),
                "comment": getattr(result, "comment", None),
            },
        )
