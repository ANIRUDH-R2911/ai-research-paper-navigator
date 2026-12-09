from typing import Literal, Protocol

from src.schemas.paper import PaperMetadata

class AcademicSearchProvider(Protocol):
    source_provider: Literal["openalex", "arxiv"]
    def search(self, query: str, max_results: int = 10) -> list[PaperMetadata]:
        ...
