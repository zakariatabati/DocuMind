from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    """Text and metadata for one source document or page."""

    text: str
    metadata: dict[str, str | int]


PageContent = Document


def load_pdf(pdf_path: str | Path) -> list[Document]:
    """Extract text from a PDF, returning one record per page.

    Returns an empty list for a PDF with no pages. Raises FileNotFoundError
    for a missing path and ValueError for a non-file or unreadable PDF.
    """
    import fitz

    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    if not path.is_file():
        raise ValueError(f"PDF path is not a file: {path}")

    try:
        document = fitz.open(str(path))
    except fitz.FileDataError as error:
        raise ValueError(f"Could not read PDF: {path}") from error

    try:
        filename = path.name
        return [
            Document(
                text=page.get_text("text"),
                metadata={"filename": filename, "page_number": page_number},
            )
            for page_number, page in enumerate(document, start=1)
        ]
    finally:
        document.close()