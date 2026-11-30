import unittest
from unittest.mock import MagicMock, patch

import ollama

from app.generation.llm import LLMClient
from app.generation.prompt import build_prompt
from app.ingestion.loader import Document


class BuildPromptTests(unittest.TestCase):
    """Tests prompt content and source citations."""

    def test_includes_question_context_scores_and_grounding_instructions(self) -> None:
        documents = [
            (
                Document(
                    "The project started in 2024.",
                    {"filename": "project.pdf", "page_number": 3},
                ),
                0.8765,
            ),
            (
                Document(
                    "It was funded by a grant.",
                    {"filename": "funding.pdf", "page_number": 1},
                ),
                0.75,
            ),
        ]

        prompt = build_prompt("When did the project start?", documents)

        self.assertIn("When did the project start?", prompt)
        self.assertIn("The project started in 2024.", prompt)
        self.assertIn("project.pdf, page 3", prompt)
        self.assertIn("funding.pdf, page 1", prompt)
        self.assertIn("0.8765", prompt)
        self.assertIn("using only the supplied context", prompt)
        self.assertIn(
            "The information is not available in the provided documents.",
            prompt,
        )
        self.assertIn("Do not invent facts or sources.", prompt)

    def test_empty_retrieval_context_is_explained(self) -> None:
        prompt = build_prompt("What happened?", [])

        self.assertIn("(No document chunks were retrieved.)", prompt)

    def test_rejects_empty_question(self) -> None:
        with self.assertRaisesRegex(ValueError, "question must not be empty"):
            build_prompt(" \n", [])


class LLMClientTests(unittest.TestCase):
    """Tests Ollama requests without requiring a running local service."""

    @patch("app.generation.llm.Client")
    def test_sends_prompt_to_configured_model_and_returns_response(
        self,
        client_class: MagicMock,
    ) -> None:
        response = MagicMock()
        response.message.content = "Answer [source.pdf, page 1]."
        client_class.return_value.chat.return_value = response

        llm = LLMClient("custom-model")
        answer = llm.generate_answer("Explain the document.")

        client_class.assert_called_once_with()
        client_class.return_value.chat.assert_called_once_with(
            model="custom-model",
            messages=[{"role": "user", "content": "Explain the document."}],
        )
        self.assertEqual(answer, "Answer [source.pdf, page 1].")

    @patch("app.generation.llm.Client")
    def test_uses_default_model_and_rejects_empty_prompt(
        self,
        client_class: MagicMock,
    ) -> None:
        llm = LLMClient()

        self.assertEqual(llm.model_name, "gemma3:4b")
        with self.assertRaisesRegex(ValueError, "prompt must not be empty"):
            llm.generate_answer(" \t")
        client_class.return_value.chat.assert_not_called()

    @patch("app.generation.llm.Client")
    def test_reports_connection_and_missing_model_errors(
        self,
        client_class: MagicMock,
    ) -> None:
        llm = LLMClient()
        client_class.return_value.chat.side_effect = ConnectionError("offline")
        with self.assertRaisesRegex(RuntimeError, "local Ollama service is running"):
            llm.generate_answer("A question")

        client_class.return_value.chat.side_effect = ollama.ResponseError(
            "model not found",
            status_code=404,
        )
        with self.assertRaisesRegex(RuntimeError, "ollama pull gemma3:4b"):
            llm.generate_answer("A question")

    @patch("app.generation.llm.Client")
    def test_reports_other_ollama_errors(
        self,
        client_class: MagicMock,
    ) -> None:
        llm = LLMClient()
        client_class.return_value.chat.side_effect = ollama.RequestError("bad request")

        with self.assertRaisesRegex(RuntimeError, "Ollama request failed: bad request"):
            llm.generate_answer("A question")


if __name__ == "__main__":
    unittest.main()
