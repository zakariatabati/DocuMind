import unittest
from unittest.mock import MagicMock

import numpy as np

from app.ingestion.embedder import EmbeddingModel
from app.ingestion.indexer import VectorIndexer
from app.ingestion.loader import Document
from app.retrieval.retriever import Retriever


class RetrieverTests(unittest.TestCase):
    """Tests the coordination between query embedding and vector search."""

    def setUp(self) -> None:
        self.embedding_model = MagicMock(spec=EmbeddingModel)
        self.vector_indexer = MagicMock(spec=VectorIndexer)
        self.retriever = Retriever(self.embedding_model, self.vector_indexer)

    def test_retrieve_embeds_query_and_passes_embedding_and_top_k(self) -> None:
        query_embedding = np.array([0.6, 0.8], dtype=np.float32)
        document = Document("relevant text", {"page_number": 1})
        expected_results = [(document, 0.9)]
        self.embedding_model.encode_query.return_value = query_embedding
        self.vector_indexer.search.return_value = expected_results

        results = self.retriever.retrieve("What is relevant?", top_k=2)

        self.embedding_model.encode_query.assert_called_once_with("What is relevant?")
        self.vector_indexer.search.assert_called_once_with(query_embedding, top_k=2)
        self.assertIs(results, expected_results)

    def test_retrieve_rejects_empty_or_whitespace_query(self) -> None:
        for query in ("", " \t\n"):
            with self.subTest(query=query):
                with self.assertRaisesRegex(ValueError, "query must not be empty"):
                    self.retriever.retrieve(query)

        self.embedding_model.encode_query.assert_not_called()
        self.vector_indexer.search.assert_not_called()

    def test_retrieve_propagates_index_validation_errors(self) -> None:
        self.embedding_model.encode_query.return_value = np.array(
            [0.6, 0.8],
            dtype=np.float32,
        )
        self.vector_indexer.search.side_effect = ValueError("invalid top_k")

        with self.assertRaisesRegex(ValueError, "invalid top_k"):
            self.retriever.retrieve("A query", top_k=0)


if __name__ == "__main__":
    unittest.main()
