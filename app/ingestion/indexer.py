"""Store document embeddings in a FAISS inner-product index."""

import json
from pathlib import Path

import faiss
import numpy as np

from app.ingestion.loader import Document


class VectorIndexer:
    """Index document embeddings and return their source documents in search."""

    def __init__(self, embedding_dimension: int) -> None:
        """Create an empty FAISS index for vectors of the given dimension."""
        if (
            isinstance(embedding_dimension, bool)
            or not isinstance(embedding_dimension, int)
            or embedding_dimension <= 0
        ):
            raise ValueError("embedding_dimension must be a positive integer")

        self.dimension = embedding_dimension
        self.index = faiss.IndexFlatIP(embedding_dimension)
        self.documents: list[Document] = []

    def add_documents(
        self,
        documents: list[Document],
        embeddings: np.ndarray,
    ) -> None:
        """Add vectors and keep each original document at its matching index."""
        if not documents:
            raise ValueError("documents must not be empty")

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.size == 0:
            raise ValueError("embeddings must not be empty")
        if vectors.ndim != 2:
            raise ValueError("embeddings must be a two-dimensional array")
        if vectors.shape[0] != len(documents):
            raise ValueError("the number of embeddings must match the documents")
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"embedding dimension must be {self.dimension}, "
                f"got {vectors.shape[1]}"
            )
        if not np.isfinite(vectors).all():
            raise ValueError("embeddings must contain only finite values")

        # FAISS stores vectors by row number, so extend documents only after add succeeds.
        self.index.add(np.ascontiguousarray(vectors))
        self.documents.extend(documents)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
    ) -> list[tuple[Document, float]]:
        """Return the top matching documents and their inner-product scores."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if self.index.ntotal == 0:
            raise ValueError("cannot search an empty index")
        if top_k > self.index.ntotal:
            raise ValueError("top_k cannot exceed the number of indexed documents")

        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if query.shape != (1, self.dimension):
            raise ValueError(
                f"query_embedding must have shape ({self.dimension},) "
                f"or (1, {self.dimension})"
            )
        if not np.isfinite(query).all():
            raise ValueError("query_embedding must contain only finite values")

        scores, document_indices = self.index.search(
            np.ascontiguousarray(query),
            top_k,
        )
        return [
            (self.documents[int(document_index)], float(score))
            for document_index, score in zip(document_indices[0], scores[0])
        ]

    def save(self, index_path: str | Path) -> None:
        """Save the FAISS index and its ordered documents to disk.

        FAISS stores vectors but not their source documents, so a JSON sidecar
        with the suffix ``.documents.json`` is saved alongside the index.
        """
        path = Path(index_path)
        documents_path = Path(f"{path}.documents.json")

        faiss.write_index(self.index, str(path))
        with documents_path.open("w", encoding="utf-8") as file:
            json.dump(
                [
                    {"text": document.text, "metadata": document.metadata}
                    for document in self.documents
                ],
                file,
                ensure_ascii=False,
            )

    @classmethod
    def load(cls, index_path: str | Path) -> "VectorIndexer":
        """Load a saved index and its ordered documents from disk."""
        path = Path(index_path)
        documents_path = Path(f"{path}.documents.json")

        index = faiss.read_index(str(path))
        with documents_path.open("r", encoding="utf-8") as file:
            document_data = json.load(file)

        if not isinstance(document_data, list):
            raise ValueError("document sidecar must contain a JSON list")
        if len(document_data) != index.ntotal:
            raise ValueError("document sidecar count does not match the FAISS index")

        documents: list[Document] = []
        for item in document_data:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("text"), str)
                or not isinstance(item.get("metadata"), dict)
            ):
                raise ValueError("document sidecar contains an invalid document")
            documents.append(Document(text=item["text"], metadata=item["metadata"]))

        indexer = cls(index.d)
        indexer.index = index
        indexer.documents = documents
        return indexer
