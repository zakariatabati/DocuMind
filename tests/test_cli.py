import unittest
from io import StringIO
from unittest.mock import MagicMock, patch

from rich.console import Console

from app.cli import DocuMindCLI
from app.rag_pipeline import RAGPipeline


class DocuMindCLITests(unittest.TestCase):
    """Tests the menu behavior using a mock pipeline and in-memory console."""

    def setUp(self) -> None:
        self.pipeline = MagicMock(spec=RAGPipeline)
        self.pipeline.vector_indexer = MagicMock()
        self.pipeline.vector_indexer.index = MagicMock()
        self.output = StringIO()
        self.console = Console(file=self.output, force_terminal=False, color_system=None)
        self.cli = DocuMindCLI(self.pipeline, console=self.console)

    @patch("app.cli.Prompt.ask", side_effect=["unexpected", "3"])
    def test_invalid_menu_choice_returns_to_menu(
        self,
        prompt: MagicMock,
    ) -> None:
        self.cli.start()

        self.assertIn("Invalid choice", self.output.getvalue())
        self.assertIn("Goodbye", self.output.getvalue())
        self.assertEqual(prompt.call_count, 2)

    @patch("app.cli.Prompt.ask", side_effect=["1", " example.pdf ", "3"])
    def test_add_pdf_strips_path_and_reports_chunk_count(
        self,
        prompt: MagicMock,
    ) -> None:
        self.pipeline.index_pdf.return_value = 4

        self.cli.start()

        self.pipeline.index_pdf.assert_called_once_with("example.pdf")
        self.assertIn("Indexed 4 chunks", self.output.getvalue())
        self.assertEqual(prompt.call_count, 3)

    @patch("app.cli.Prompt.ask", side_effect=["2", "3"])
    def test_question_is_blocked_when_index_is_empty(
        self,
        prompt: MagicMock,
    ) -> None:
        self.pipeline.vector_indexer.index.ntotal = 0

        self.cli.start()

        self.assertIn("Add a PDF first", self.output.getvalue())
        self.pipeline.ask.assert_not_called()
        self.assertEqual(prompt.call_count, 2)

    @patch("app.cli.Prompt.ask", side_effect=["2", " What is this about? ", "3"])
    def test_ask_displays_answer_with_citations_unchanged(
        self,
        prompt: MagicMock,
    ) -> None:
        self.pipeline.vector_indexer.index.ntotal = 1
        self.pipeline.ask.return_value = "The answer is 42 [notes.pdf, page 2]."

        self.cli.start()

        self.pipeline.ask.assert_called_once_with("What is this about?")
        self.assertIn("The answer is 42 [notes.pdf, page 2].", self.output.getvalue())
        self.assertEqual(prompt.call_count, 3)

    @patch("app.cli.Prompt.ask", side_effect=["1", "", "3"])
    def test_empty_path_is_rejected_without_calling_pipeline(
        self,
        prompt: MagicMock,
    ) -> None:
        self.cli.start()

        self.pipeline.index_pdf.assert_not_called()
        self.assertIn("file path cannot be empty", self.output.getvalue())
        self.assertEqual(prompt.call_count, 3)

    @patch("app.cli.Prompt.ask", side_effect=["1", "missing.pdf", "3"])
    def test_indexing_errors_are_reported_and_menu_continues(
        self,
        prompt: MagicMock,
    ) -> None:
        self.pipeline.index_pdf.side_effect = FileNotFoundError("missing [file].pdf")

        self.cli.start()

        output = self.output.getvalue()
        self.assertIn("Could not index PDF (FileNotFoundError)", output)
        self.assertIn("missing [file].pdf", output)
        self.assertIn("Goodbye", output)
        self.assertEqual(prompt.call_count, 3)

    @patch("app.cli.Prompt.ask", side_effect=["2", "A question", "3"])
    def test_answer_errors_are_reported_and_menu_continues(
        self,
        prompt: MagicMock,
    ) -> None:
        self.pipeline.vector_indexer.index.ntotal = 1
        self.pipeline.ask.side_effect = RuntimeError("Ollama is unavailable")

        self.cli.start()

        self.assertIn("Could not generate an answer (RuntimeError)", self.output.getvalue())
        self.assertIn("Ollama is unavailable", self.output.getvalue())
        self.assertIn("Goodbye", self.output.getvalue())
        self.assertEqual(prompt.call_count, 3)


if __name__ == "__main__":
    unittest.main()
