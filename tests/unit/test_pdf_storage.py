from uuid import uuid4

from src.document_processing.storage import PDFStorage


def test_get_paper_directory(tmp_path):
    paper_id = uuid4()
    storage = PDFStorage(tmp_path)
    expected = tmp_path / str(paper_id)
    assert storage.get_paper_directory(paper_id) == expected


def test_get_pdf_path(tmp_path):
    paper_id = uuid4()
    storage = PDFStorage(tmp_path)
    expected = tmp_path / str(paper_id) / "paper.pdf"
    assert storage.get_pdf_path(paper_id) == expected


def test_ensure_paper_directory_creates_directory(tmp_path):
    paper_id = uuid4()
    storage = PDFStorage(tmp_path)
    directory = storage.ensure_paper_directory(paper_id)
    assert directory.exists()
    assert directory.is_dir()


def test_ensure_paper_directory_is_idempotent(tmp_path):
    paper_id = uuid4()
    storage = PDFStorage(tmp_path)
    first = storage.ensure_paper_directory(paper_id)
    second = storage.ensure_paper_directory(paper_id)
    assert first == second
    assert second.is_dir()


def test_pdf_exists_returns_false_when_missing(tmp_path):
    paper_id = uuid4()
    storage = PDFStorage(tmp_path)
    assert storage.pdf_exists(paper_id) is False


def test_pdf_exists_returns_true_when_file_exists(tmp_path):
    paper_id = uuid4()
    storage = PDFStorage(tmp_path)
    pdf_path = storage.get_pdf_path(paper_id)
    pdf_path.parent.mkdir(parents=True)
    pdf_path.write_bytes(b"%PDF-1.4 test")
    assert storage.pdf_exists(paper_id) is True


def test_pdf_exists_returns_false_for_directory_only(tmp_path):
    paper_id = uuid4()
    storage = PDFStorage(tmp_path)
    storage.ensure_paper_directory(paper_id)
    assert storage.pdf_exists(paper_id) is False
