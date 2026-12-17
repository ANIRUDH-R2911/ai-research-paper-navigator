from pathlib import Path
from uuid import UUID


class PDFStorage:
    def __init__(self, storage_root: Path | str = Path("data/papers")) -> None:
        self.storage_root = Path(storage_root)

    def get_paper_directory(self, paper_id: UUID) -> Path:
        return self.storage_root / str(paper_id)

    def get_pdf_path(self, paper_id: UUID) -> Path:
        return self.get_paper_directory(paper_id) / "paper.pdf"

    def ensure_paper_directory(self, paper_id: UUID) -> Path:
        paper_directory = self.get_paper_directory(paper_id)
        paper_directory.mkdir(parents=True, exist_ok=True)
        return paper_directory

    def pdf_exists(self, paper_id: UUID) -> bool:
        return self.get_pdf_path(paper_id).is_file()
