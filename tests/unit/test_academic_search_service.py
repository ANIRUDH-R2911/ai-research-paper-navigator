from datetime import date

import pytest

from src.academic_search.service import AcademicSearchService
from src.schemas.paper import PaperMetadata


def make_paper(
    title="Attention Is All You Need",
    doi="10.48550/arXiv.1706.03762",
    arxiv_id="1706.03762",
):
    return PaperMetadata(
        source_provider="arxiv",
        source_record_id=arxiv_id or "test-record",
        title=title,
        authors=["Author One"],
        doi=doi,
        arxiv_id=arxiv_id,
        publication_date=date(2017, 6, 12),
        publication_year=2017,
    )


class FakeProvider:
    source_provider = "fake"

    def __init__(self, papers=None, error=None):
        self.papers = papers or []
        self.error = error
        self.received_query = None
        self.received_limit = None

    def search(self, query, max_results=10):
        self.received_query = query
        self.received_limit = max_results
        if self.error:
            raise self.error

        return self.papers


def test_search_combines_provider_results():
    provider_one = FakeProvider([make_paper()])
    provider_two = FakeProvider(
        [
            make_paper(
                title="A Different Research Paper",
                doi="10.1000/example",
                arxiv_id=None,
            )
        ]
    )

    service = AcademicSearchService(providers=[provider_one, provider_two])
    results = service.search("transformers")
    assert len(results) == 2


def test_search_removes_duplicate_doi():
    provider_one = FakeProvider([make_paper()])
    provider_two = FakeProvider(
        [
            make_paper(
                title="Attention Is All You Need - Duplicate",
                doi="10.48550/arXiv.1706.03762",
                arxiv_id=None,
            )
        ]
    )
    service = AcademicSearchService(providers=[provider_one, provider_two])
    results = service.search("attention")
    assert len(results) == 1


def test_search_removes_duplicate_arxiv_id():
    provider_one = FakeProvider([make_paper()])
    provider_two = FakeProvider(
        [
            make_paper(
                title="Different title",
                doi=None,
                arxiv_id="1706.03762v2",
            )
        ]
    )
    service = AcademicSearchService(providers=[provider_one, provider_two])
    results = service.search("attention")
    assert len(results) == 1


def test_search_removes_duplicate_normalized_title():
    provider_one = FakeProvider(
        [
            make_paper(
                title="Attention Is All You Need",
                doi=None,
                arxiv_id=None,
            )
        ]
    )
    provider_two = FakeProvider(
        [
            make_paper(
                title="  ATTENTION   IS ALL YOU NEED ",
                doi=None,
                arxiv_id=None,
            )
        ]
    )
    service = AcademicSearchService(providers=[provider_one, provider_two])
    results = service.search("attention")
    assert len(results) == 1


def test_search_continues_when_one_provider_fails():
    provider_one = FakeProvider(error=ConnectionError("API unavailable"))
    provider_two = FakeProvider([make_paper()])
    service = AcademicSearchService(providers=[provider_one, provider_two])
    results = service.search("attention")
    assert len(results) == 1


def test_search_raises_when_all_providers_fail():
    provider_one = FakeProvider(error=ConnectionError("OpenAlex failed"))
    provider_two = FakeProvider(error=TimeoutError("arXiv failed"))
    service = AcademicSearchService(providers=[provider_one, provider_two])
    with pytest.raises(RuntimeError, match="All academic search"):
        service.search("attention")


def test_search_rejects_empty_query():
    service = AcademicSearchService(providers=[])
    with pytest.raises(ValueError, match="Search query"):
        service.search("   ")


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_search_rejects_invalid_limit(limit):
    service = AcademicSearchService(providers=[])
    with pytest.raises(ValueError, match="max_results_per_provider"):
        service.search("attention", max_results_per_provider=limit)


def test_search_passes_query_and_limit_to_providers():
    provider = FakeProvider()
    service = AcademicSearchService(providers=[provider])
    service.search("  transformer attention  ", max_results_per_provider=5)
    assert provider.received_query == "transformer attention"
    assert provider.received_limit == 5


def test_empty_provider_results_return_empty_list():
    service = AcademicSearchService(providers=[FakeProvider()])
    assert service.search("attention") == []
