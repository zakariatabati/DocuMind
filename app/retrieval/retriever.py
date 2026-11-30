"""Coordinate query embedding and document vector search."""

from app.ingestion.embedder import EmbeddingModel
from app.ingestion.indexer import VectorIndexer
from app.ingestion.loader import Document


class Retriever:
    """Connect an embedding model to an existing vector index."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_indexer: VectorIndexer,
    ) -> None:
        """Store the existing components used to retrieve documents."""
        self.embedding_model = embedding_model
        self.vector_indexer = vector_indexer

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[tuple[Document, float]]:
        """Embed a non-empty query and return its most similar documents.

        Validation errors from the embedding model or vector indexer are
        allowed to propagate to the caller.
        """
        if not query.strip():
            raise ValueError("query must not be empty or whitespace")

        query_embedding = self.embedding_model.encode_query(query)
        return self.vector_indexer.search(query_embedding, top_k=top_k)
