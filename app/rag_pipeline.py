"""Orchestrate document indexing, retrieval, and answer generation."""

from pathlib import Path

from app.generation.llm import LLMClient
from app.generation.prompt import build_prompt
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import EmbeddingModel
from app.ingestion.indexer import VectorIndexer
from app.ingestion.loader import Document, load_pdf
from app.retrieval.retriever import Retriever


class RAGPipeline:
    """Connect DocuMind's existing ingestion, retrieval, and generation steps."""

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        vector_indexer: VectorIndexer | None = None,
        llm_client: LLMClient | None = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
    ) -> None:
        """Create the pipeline, optionally using injected components."""
        self.embedding_model = (
            embedding_model if embedding_model is not None else EmbeddingModel()
        )
        self.vector_indexer = (
            vector_indexer
            if vector_indexer is not None
            else VectorIndexer(
                self.embedding_model.model.get_embedding_dimension()
            )
        )
        self.llm_client = llm_client if llm_client is not None else LLMClient()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retriever = Retriever(self.embedding_model, self.vector_indexer)

    def index_pdf(self, file_path: str | Path) -> int:
        """Load a PDF, chunk its pages, and add their vectors to the index.

        Returns the number of chunks added. PDFs with no extractable text
        produce zero chunks and leave the vector index unchanged.
        """
        pages = load_pdf(file_path)
        chunks = chunk_pages(
            pages,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not chunks:
            return 0

        # The chunker returns TextChunk values; wrap them in the indexer's Document type.
        documents = [
            Document(text=chunk.text, metadata=chunk.metadata) for chunk in chunks
        ]
        embeddings = self.embedding_model.encode_documents(documents)
        self.vector_indexer.add_documents(documents, embeddings)
        return len(documents)

    def ask(self, question: str, top_k: int = 3) -> str:
        """Retrieve relevant context and return an answer to a question."""
        if not question.strip():
            raise ValueError("question must not be empty or whitespace")

        retrieved_documents = self.retriever.retrieve(question, top_k=top_k)
        prompt = build_prompt(question, retrieved_documents)
        return self.llm_client.generate_answer(prompt)

    def save_index(self, index_path: str | Path) -> None:
        """Save the current FAISS index and its associated documents."""
        self.vector_indexer.save(index_path)

    def load_index(self, index_path: str | Path) -> None:
        """Load a FAISS index and update the retriever to use it."""
        self.vector_indexer = VectorIndexer.load(index_path)
        self.retriever = Retriever(self.embedding_model, self.vector_indexer)
