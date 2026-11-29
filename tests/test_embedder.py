import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from app.ingestion.embedder import EmbeddingModel
from app.ingestion.loader import Document


class EmbeddingModelTests(unittest.TestCase):
    """Tests the embedder interface without downloading a model."""

    @patch("app.ingestion.embedder.SentenceTransformer")
    def test_encodes_documents_in_order_as_normalized_float32(
        self,
        sentence_transformer: MagicMock,
    ) -> None:
        model = sentence_transformer.return_value
        model.encode.return_value = np.array(
            [[0.6, 0.8], [0.0, 1.0]],
            dtype=np.float64,
        )
        embedder = EmbeddingModel()
        documents = [
            Document("first", {"page_number": 1}),
            Document("second", {"page_number": 2}),
        ]

        embeddings = embedder.encode_documents(documents)

        sentence_transformer.assert_called_once_with(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        model.encode.assert_called_once_with(
            ["first", "second"],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self.assertEqual(embeddings.dtype, np.float32)
        np.testing.assert_array_equal(
            embeddings,
            np.array([[0.6, 0.8], [0.0, 1.0]], dtype=np.float32),
        )

    @patch("app.ingestion.embedder.SentenceTransformer")
    def test_empty_documents_returns_empty_embedding_matrix(
        self,
        sentence_transformer: MagicMock,
    ) -> None:
        model = sentence_transformer.return_value
        model.get_embedding_dimension.return_value = 384
        embedder = EmbeddingModel()

        embeddings = embedder.encode_documents([])

        self.assertEqual(embeddings.shape, (0, 384))
        self.assertEqual(embeddings.dtype, np.float32)
        model.encode.assert_not_called()

    @patch("app.ingestion.embedder.SentenceTransformer")
    def test_encodes_query_as_normalized_float32_vector(
        self,
        sentence_transformer: MagicMock,
    ) -> None:
        model = sentence_transformer.return_value
        model.encode.return_value = np.array([0.6, 0.8], dtype=np.float64)
        embedder = EmbeddingModel()

        embedding = embedder.encode_query("What is this document about?")

        model.encode.assert_called_once_with(
            "What is this document about?",
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self.assertEqual(embedding.shape, (2,))
        self.assertEqual(embedding.dtype, np.float32)
        np.testing.assert_array_equal(embedding, np.array([0.6, 0.8], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
