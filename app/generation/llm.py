"""Generate answers using a locally running Ollama service."""

import ollama
from ollama import Client


class LLMClient:
    """Send prompts to a configured model on the local Ollama service."""

    def __init__(self, model_name: str = "gemma3:4b") -> None:
        """Create one Ollama client and select the model for future requests."""
        if not model_name.strip():
            raise ValueError("model_name must not be empty or whitespace")

        self.model_name = model_name
        self.client = Client()

    def generate_answer(self, prompt: str) -> str:
        """Send a prompt to Ollama and return the model's response text.

        Raises a clear RuntimeError for service connection problems, missing
        models, and other errors reported by Ollama.
        """
        if not prompt.strip():
            raise ValueError("prompt must not be empty or whitespace")

        try:
            response = self.client.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
            )
        except ConnectionError as error:
            raise RuntimeError(
                "Could not connect to Ollama. Make sure the local Ollama "
                "service is running."
            ) from error
        except ollama.ResponseError as error:
            if error.status_code == 404:
                raise RuntimeError(
                    f"Ollama model '{self.model_name}' was not found. "
                    f"Pull it with `ollama pull {self.model_name}`."
                ) from error
            raise RuntimeError(
                f"Ollama returned an error for model '{self.model_name}': {error}"
            ) from error
        except ollama.RequestError as error:
            raise RuntimeError(f"Ollama request failed: {error}") from error

        return response.message.content
