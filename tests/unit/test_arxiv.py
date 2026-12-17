from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from src.academic_search.arxiv import ArxivProvider


def make_result(
    title="Attention Is All You Need",
    entry_id="https://arxiv.org/abs/1706.03762v7",
):
    return SimpleNamespace(
        title=title,
        entry_id=entry_id,
        summary="A paper about transformer architectures.",
        authors=[
            SimpleNamespace(name="Author One"),
            SimpleNamespace(name="Author Two"),
        ],
        published=datetime(2017, 6, 12, tzinfo=UTC),
        updated=datetime(2017, 6, 12, tzinfo=UTC),
        pdf_url="https://arxiv.org/pdf/1706.03762",
        doi="10.48550/arXiv.1706.03762",
        primary_category="cs.CL",
        categories=["cs.CL", "cs.AI"],
        journal_ref=None,
        comment=None,
    )


class FakeClient:
    def __init__(self, results):
        self._results = results
        self.received_search = None

    def results(self, search):
        self.received_search = search
        return iter(self._results)


def test_search_returns_normalized_papers():
    client = FakeClient([make_result()])
    provider = ArxivProvider(client=client)
    papers = provider.search("transformer", max_results=5)
    assert len(papers) == 1
    assert papers[0].source_provider == "arxiv"
    assert papers[0].title == "Attention Is All You Need"
    assert papers[0].publication_year == 2017


def test_search_passes_query_and_limit_to_client():
    client = FakeClient([])
    provider = ArxivProvider(client=client)
    provider.search("transformer attention", max_results=7)
    assert client.received_search.query == "transformer attention"
    assert client.received_search.max_results == 7


def test_search_rejects_empty_query():
    provider = ArxivProvider(client=FakeClient([]))
    with pytest.raises(ValueError, match="Search query"):
        provider.search("   ")


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_search_rejects_invalid_result_limit(limit):
    provider = ArxivProvider(client=FakeClient([]))
    with pytest.raises(ValueError, match="max_results"):
        provider.search("transformer", max_results=limit)


def test_normalize_arxiv_id_removes_version():
    identifier = ArxivProvider.normalize_arxiv_id("https://arxiv.org/abs/1706.03762v7")
    assert identifier == "1706.03762"


def test_normalize_old_style_arxiv_id():
    identifier = ArxivProvider.normalize_arxiv_id("https://arxiv.org/abs/hep-th/9901001v2")
    assert identifier == "hep-th/9901001"


def test_mapping_preserves_paper_metadata():
    paper = ArxivProvider.map_result(make_result())
    assert paper.arxiv_id == "1706.03762"
    assert paper.source_record_id == "1706.03762"
    assert paper.authors == ["Author One", "Author Two"]
    assert paper.keywords == ["cs.CL", "cs.AI"]
    assert paper.is_open_access is True
    assert str(paper.pdf_url) == "https://arxiv.org/pdf/1706.03762"


def test_mapping_rejects_missing_title():
    with pytest.raises(ValueError, match="no title"):
        ArxivProvider.map_result(make_result(title=""))


def test_search_skips_invalid_records():
    client = FakeClient(
        [
            make_result(),
            make_result(title=""),
        ]
    )
    provider = ArxivProvider(client=client)
    papers = provider.search("transformer")
    assert len(papers) == 1
