import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.ingestion.indexer import VectorIndexer
from app.ingestion.loader import Document


class VectorIndexerTests(unittest.TestCase):
    """Tests the FAISS index and document-to-vector mapping."""

    def setUp(self) -> None:
        self.documents = [
            Document("first", {"page_number": 1}),
            Document("second", {"page_number": 2}),
        ]
        self.embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        self.indexer = VectorIndexer(2)

    def test_add_and_search_preserves_document_mapping(self) -> None:
        self.indexer.add_documents(self.documents, self.embeddings)

        results = self.indexer.search(np.array([0.9, 0.1], dtype=np.float32), top_k=2)

        self.assertIs(results[0][0], self.documents[0])
        self.assertIs(results[1][0], self.documents[1])
        self.assertAlmostEqual(results[0][1], 0.9, places=6)
        self.assertAlmostEqual(results[1][1], 0.1, places=6)

    def test_add_documents_rejects_empty_or_mismatched_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "documents must not be empty"):
            self.indexer.add_documents([], np.empty((0, 2), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "embeddings must not be empty"):
            self.indexer.add_documents(self.documents, np.empty((0, 2), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "must match"):
            self.indexer.add_documents(self.documents[:1], self.embeddings)
        with self.assertRaisesRegex(ValueError, "embedding dimension"):
            self.indexer.add_documents(self.documents, np.ones((2, 3), dtype=np.float32))

        self.assertEqual(self.indexer.index.ntotal, 0)
        self.assertEqual(self.indexer.documents, [])

    def test_search_rejects_empty_index_and_invalid_top_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty index"):
            self.indexer.search(np.array([1.0, 0.0], dtype=np.float32))

        self.indexer.add_documents(self.documents[:1], self.embeddings[:1])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self.indexer.search(np.array([1.0, 0.0], dtype=np.float32), top_k=0)
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            self.indexer.search(np.array([1.0, 0.0], dtype=np.float32), top_k=2)

    def test_save_and_load_restores_searchable_index_and_documents(self) -> None:
        self.indexer.add_documents(self.documents, self.embeddings)

        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "documents.faiss"
            self.indexer.save(index_path)
            loaded = VectorIndexer.load(index_path)

        self.assertEqual(loaded.dimension, 2)
        self.assertEqual(loaded.index.ntotal, 2)
        self.assertEqual(loaded.documents, self.documents)
        results = loaded.search(np.array([0.0, 1.0], dtype=np.float32), top_k=1)
        self.assertEqual(results, [(self.documents[1], 1.0)])


if __name__ == "__main__":
    unittest.main()
