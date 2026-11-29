import argparse

from app.ingestion.chunker import chunk_pages
from app.ingestion.loader import load_pdf


def main() -> None:
    """Load a PDF supplied on the command line and print its chunks."""
    parser = argparse.ArgumentParser(description="Demonstrate PDF loading and chunking.")
    parser.add_argument("pdf_path", help="Path to a PDF file")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    args = parser.parse_args()

    try:
        pages = load_pdf(args.pdf_path)
        chunks = chunk_pages(
            pages,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if not chunks:
        print("No extractable text found.")
        return

    for index, chunk in enumerate(chunks, start=1):
        print(
            f"Chunk {index} — {chunk.metadata['filename']}, "
            f"page {chunk.metadata['page_number']}"
        )
        print(chunk.text)
        print()


if __name__ == "__main__":
    main()