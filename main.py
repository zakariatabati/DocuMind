"""Start the DocuMind terminal application."""

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from app.cli import DocuMindCLI
from app.rag_pipeline import RAGPipeline


def main() -> int:
    """Initialize DocuMind once and start its terminal interface."""
    console = Console()
    try:
        with console.status("Loading DocuMind...", spinner="dots"):
            pipeline = RAGPipeline()
    except Exception as error:
        console.print(
            Panel(
                Text(f"Could not initialize DocuMind ({type(error).__name__}): {error}"),
                title="Startup error",
                border_style="red",
            )
        )
        return 1

    DocuMindCLI(pipeline, console=console).start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())