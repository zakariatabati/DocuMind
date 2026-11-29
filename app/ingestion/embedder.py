"""Generate normalized vector embeddings for documents and queries."""

import numpy as np
from sentence_transformers import SentenceTransformer

from app.ingestion.loader import Document


class EmbeddingModel:
    """Load a sentence-transformer model and use it to encode text."""

    def __init__(self) -> None:
        """Load the embedding model once for this instance."""
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def encode_documents(self, documents: list[Document]) -> np.ndarray:
        """Encode documents in input order as normalized float32 vectors.

        An empty list returns an empty two-dimensional array whose second
        dimension matches the model's embedding size.
        """
        if not documents:
            embedding_size = self.model.get_embedding_dimension()
            return np.empty((0, embedding_size), dtype=np.float32)

        texts = [document.text for document in documents]
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode one user query as a normalized float32 vector."""
        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embedding, dtype=np.float32).reshape(-1)
