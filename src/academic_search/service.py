import logging
import re

from src.academic_search.arxiv import ArxivProvider
from src.academic_search.base import AcademicSearchProvider
from src.academic_search.openalex import OpenAlexProvider
from src.schemas.paper import PaperMetadata


logger = logging.getLogger(__name__)


class AcademicSearchService:
    def __init__(self, providers: list[AcademicSearchProvider] | None = None) -> None:
        self.providers = providers or [OpenAlexProvider(), ArxivProvider()]

    def search(self, query: str, max_results_per_provider: int = 10) -> list[PaperMetadata]:
        query = query.strip()
        if not query:
            raise ValueError("Search query cannot be empty.")
        if not 1 <= max_results_per_provider <= 100:
            raise ValueError("max_results_per_provider must be between 1 and 100.")

        all_papers: list[PaperMetadata] = []
        provider_errors: list[str] = []
        for provider in self.providers:
            try:
                results = provider.search(query, max_results=max_results_per_provider)
                all_papers.extend(results)

            except Exception as exc:
                logger.exception("Academic search provider %s failed.", provider.source_provider)
                provider_errors.append(provider.source_provider)

        if provider_errors and not all_papers:
            raise RuntimeError("All academic search providers failed: " + ", ".join(provider_errors))
        if provider_errors:
            logger.warning("Returning partial results. Failed providers: %s", ", ".join(provider_errors))

        return self.deduplicate(all_papers)

    @classmethod
    def deduplicate(cls, papers: list[PaperMetadata]) -> list[PaperMetadata]:
        unique_papers: list[PaperMetadata] = []
        seen_identifiers: set[str] = set()

        for paper in papers:
            identifiers = cls.get_identifiers(paper)
            if identifiers.intersection(seen_identifiers):
                continue
            unique_papers.append(paper)
            seen_identifiers.update(identifiers)

        return unique_papers

    @staticmethod
    def get_identifiers(paper: PaperMetadata) -> set[str]:
        identifiers: set[str] = set()
        if paper.doi:
            doi = str(paper.doi).strip().lower()
            doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)
            identifiers.add(f"doi:{doi}")

        if paper.arxiv_id:
            arxiv_id = str(paper.arxiv_id).strip().lower()
            arxiv_id = re.sub(r"v\d+$", "", arxiv_id)
            identifiers.add(f"arxiv:{arxiv_id}")

        if paper.openalex_id:
            identifiers.add(f"openalex:{str(paper.openalex_id).strip().lower()}")

        normalized_title = re.sub(r"\s+", " ", paper.title.strip().lower())
        if normalized_title:
            identifiers.add(f"title:{normalized_title}")

        return identifiers
