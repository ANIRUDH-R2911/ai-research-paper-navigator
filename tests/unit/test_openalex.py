from datetime import date

import httpx
import pytest

import src.academic_search.openalex as openalex_module
from src.academic_search.openalex import OpenAlexProvider
from src.schemas.paper import PaperMetadata


class MockResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def sample_work():
    return {
        "id": "https://openalex.org/W123456789",
        "title": "Attention Is All You Need",
        "publication_date": "2017-06-12",
        "publication_year": 2017,
        "type": "article",
        "authorships": [
            {"author": {"display_name": "Ashish Vaswani"}},
            {"author": {"display_name": "Noam Shazeer"}},
        ],
        "ids": {"doi": "https://doi.org/10.48550/arXiv.1706.03762"},
        "abstract_inverted_index": {
            "Attention": [0],
            "mechanisms": [1],
            "help": [2],
            "models": [3],
        },
        "open_access": {"is_oa": True},
        "primary_location": {
            "landing_page_url": "https://example.org/paper",
            "pdf_url": None,
        },
        "best_oa_location": {
            "landing_page_url": "https://example.org/open-paper",
            "pdf_url": "https://example.org/paper.pdf",
        },
        "cited_by_count": 150,
        "keywords": [
            {"display_name": "Attention"},
            {"display_name": "Transformers"},
        ],
        "language": "en",
        "type_crossref": "journal-article",
    }


def test_search_returns_paper_metadata(monkeypatch):
    def mock_get(*args, **kwargs):
        return MockResponse({"results": [sample_work()]})

    monkeypatch.setattr(openalex_module.httpx, "get", mock_get)
    provider = OpenAlexProvider()
    papers = provider.search("attention mechanisms")
    assert len(papers) == 1
    assert isinstance(papers[0], PaperMetadata)
    assert papers[0].title == "Attention Is All You Need"
    assert papers[0].source_provider == "openalex"


def test_search_passes_query_and_result_limit(monkeypatch):
    captured = {}

    def mock_get(url, params, timeout):
        captured["url"] = url
        captured["params"] = params
        captured["timeout"] = timeout
        return MockResponse({"results": []})

    monkeypatch.setattr(openalex_module.httpx, "get", mock_get)
    provider = OpenAlexProvider(timeout=15)
    provider.search("machine learning", max_results=5)
    assert captured["params"]["search"] == "machine learning"
    assert captured["params"]["per_page"] == 5
    assert captured["timeout"] == 15


def test_empty_query_is_rejected():
    provider = OpenAlexProvider()
    with pytest.raises(ValueError):
        provider.search("   ")


def test_invalid_result_limit_is_rejected():
    provider = OpenAlexProvider()
    with pytest.raises(ValueError):
        provider.search("AI", max_results=0)
    with pytest.raises(ValueError):
        provider.search("AI", max_results=101)


def test_abstract_is_reconstructed():
    inverted_index = {
        "Attention": [0],
        "mechanisms": [1],
        "help": [2],
        "models": [3],
    }
    result = OpenAlexProvider.reconstruct_abstract(inverted_index)
    assert result == "Attention mechanisms help models"


def test_missing_abstract_returns_none():
    result = OpenAlexProvider.reconstruct_abstract(None)
    assert result is None


def test_doi_prefix_is_normalized():
    result = OpenAlexProvider.normalize_doi("https://doi.org/10.1234/example")
    assert result == "10.1234/example"


def test_work_mapping_preserves_metadata():
    paper = OpenAlexProvider.map_work(sample_work())
    assert paper.openalex_id == "https://openalex.org/W123456789"
    assert paper.source_record_id == "https://openalex.org/W123456789"
    assert paper.authors == ["Ashish Vaswani", "Noam Shazeer"]
    assert paper.publication_date == date(2017, 6, 12)
    assert paper.publication_year == 2017
    assert paper.abstract == "Attention mechanisms help models"
    assert paper.doi == "10.48550/arXiv.1706.03762"
    assert paper.is_open_access is True
    assert paper.citation_count == 150
    assert str(paper.pdf_url) == "https://example.org/paper.pdf"
    assert paper.keywords == ["Attention", "Transformers"]


def test_missing_title_is_rejected():
    with pytest.raises(ValueError):
        OpenAlexProvider.map_work({"id": "https://openalex.org/W123"})


def test_invalid_publication_date_does_not_break_mapping():
    work = sample_work()
    work["publication_date"] = "invalid-date"
    paper = OpenAlexProvider.map_work(work)
    assert paper.publication_date is None
    assert paper.publication_year == 2017


def test_invalid_records_are_skipped(monkeypatch):
    def mock_get(*args, **kwargs):
        return MockResponse(
            {
                "results": [
                    sample_work(),
                    {"id": "https://openalex.org/W999"},
                ]
            }
        )

    monkeypatch.setattr(openalex_module.httpx, "get", mock_get)
    papers = OpenAlexProvider().search("attention")
    assert len(papers) == 1
    assert papers[0].title == "Attention Is All You Need"


def test_retries_after_429_and_succeeds(monkeypatch):
    provider = OpenAlexProvider(max_retries=2)
    responses = [
        httpx.Response(
            429,
            request=httpx.Request("GET", "https://api.openalex.org/works"),
        ),
        httpx.Response(
            200,
            json={"results": []},
            request=httpx.Request("GET", "https://api.openalex.org/works"),
        ),
    ]

    def mock_get(*args, **kwargs):
        return responses.pop(0)

    monkeypatch.setattr(openalex_module.httpx, "get", mock_get)
    monkeypatch.setattr(openalex_module.time, "sleep", lambda _: None)
    response = provider.get_with_retries({"search": "transformers"})
    assert response.status_code == 200
    assert len(responses) == 0


def test_retries_after_503_and_succeeds(monkeypatch):
    provider = OpenAlexProvider(max_retries=2)
    responses = [
        httpx.Response(
            503,
            request=httpx.Request("GET", "https://api.openalex.org/works"),
        ),
        httpx.Response(
            200,
            json={"results": []},
            request=httpx.Request("GET", "https://api.openalex.org/works"),
        ),
    ]

    def mock_get(*args, **kwargs):
        return responses.pop(0)

    monkeypatch.setattr(openalex_module.httpx, "get", mock_get)
    monkeypatch.setattr(openalex_module.time, "sleep", lambda _: None)
    response = provider.get_with_retries({"search": "transformers"})
    assert response.status_code == 200
    assert len(responses) == 0


def test_raises_after_retries_are_exhausted(monkeypatch):
    provider = OpenAlexProvider(max_retries=2)

    def mock_get(*args, **kwargs):
        return httpx.Response(
            429,
            request=httpx.Request("GET", "https://api.openalex.org/works"),
        )

    monkeypatch.setattr(openalex_module.httpx, "get", mock_get)
    monkeypatch.setattr(openalex_module.time, "sleep", lambda _: None)
    with pytest.raises(httpx.HTTPStatusError):
        provider.get_with_retries({"search": "transformers"})


def test_does_not_retry_non_retryable_400(monkeypatch):
    provider = OpenAlexProvider(max_retries=2)
    calls = 0

    def mock_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        return httpx.Response(
            400,
            request=httpx.Request("GET", "https://api.openalex.org/works"),
        )

    monkeypatch.setattr(openalex_module.httpx, "get", mock_get)
    monkeypatch.setattr(openalex_module.time, "sleep", lambda _: None)
    with pytest.raises(httpx.HTTPStatusError):
        provider.get_with_retries({"search": "transformers"})
    assert calls == 1
