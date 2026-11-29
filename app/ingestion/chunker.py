from dataclasses import dataclass
from typing import Sequence

from app.ingestion.loader import PageContent


@dataclass(frozen=True)
class TextChunk:
    """A text chunk and its source-page metadata."""

    text: str
    metadata: dict[str, str | int]


def chunk_pages(
    pages: Sequence[PageContent],
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> list[TextChunk]:
    """Split page text into character-based chunks, retaining source metadata."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise ValueError("chunk_overlap must be an integer from 0 to chunk_size - 1")

    chunks: list[TextChunk] = []
    step = chunk_size - chunk_overlap

    for page in pages:
        start = 0
        while start < len(page.text):
            text = page.text[start : start + chunk_size].strip()
            if text:
                chunks.append(TextChunk(text=text, metadata=dict(page.metadata)))
            start += step

    return chunks