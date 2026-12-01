"""Provide a simple terminal interface for DocuMind."""

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from app.rag_pipeline import RAGPipeline


class DocuMindCLI:
    """Run the interactive terminal menu using an existing RAG pipeline."""

    def __init__(
        self,
        pipeline: RAGPipeline,
        console: Console | None = None,
    ) -> None:
        """Store the pipeline and terminal console used by the interface."""
        self.pipeline = pipeline
        self.console = console if console is not None else Console()

    def start(self) -> None:
        """Display the menu until the user chooses to exit."""
        self.console.print(
            Panel(
                "Ask questions about your PDF documents.",
                title="Welcome to DocuMind",
                border_style="blue",
            )
        )

        while True:
            self._show_menu()
            try:
                choice = Prompt.ask("Choose an option", console=self.console).strip()
            except (EOFError, KeyboardInterrupt):
                self._say_goodbye()
                return

            if choice == "1":
                self._add_pdf()
            elif choice == "2":
                self._ask_question()
            elif choice == "3":
                self._say_goodbye()
                return
            else:
                self.console.print(
                    "[red]Invalid choice. Please enter 1, 2, or 3.[/red]"
                )

    def _show_menu(self) -> None:
        """Display the available operations in a readable table."""
        table = Table(title="Main menu")
        table.add_column("Option", style="cyan", justify="right")
        table.add_column("Operation")
        table.add_row("1", "Add a PDF document")
        table.add_row("2", "Ask a question")
        table.add_row("3", "Exit")
        self.console.print(table)

    def _add_pdf(self) -> None:
        """Ask for a PDF path and index it through the RAG pipeline."""
        try:
            file_path = Prompt.ask("PDF file path", console=self.console).strip()
        except (EOFError, KeyboardInterrupt):
            self.console.print("[yellow]PDF indexing cancelled.[/yellow]")
            return

        if not file_path:
            self.console.print("[red]The PDF file path cannot be empty.[/red]")
            return

        try:
            with self.console.status("Indexing PDF...", spinner="dots"):
                chunk_count = self.pipeline.index_pdf(file_path)
        except Exception as error:
            self.console.print(
                Text(
                    f"Could not index PDF ({type(error).__name__}): {error}",
                    style="red",
                )
            )
            return

        if chunk_count == 0:
            self.console.print(
                "[yellow]No extractable text found; 0 chunks were indexed.[/yellow]"
            )
        else:
            self.console.print(f"[green]Indexed {chunk_count} chunks.[/green]")

    def _ask_question(self) -> None:
        """Get a question and show the answer from the RAG pipeline."""
        if self.pipeline.vector_indexer.index.ntotal == 0:
            self.console.print(
                "[yellow]No documents are indexed yet. Add a PDF first.[/yellow]"
            )
            return

        try:
            question = Prompt.ask("Enter your question", console=self.console).strip()
        except (EOFError, KeyboardInterrupt):
            self.console.print("[yellow]Question cancelled.[/yellow]")
            return

        if not question:
            self.console.print("[red]The question cannot be empty.[/red]")
            return

        try:
            with self.console.status("Generating answer...", spinner="dots"):
                answer = self.pipeline.ask(question)
        except Exception as error:
            self.console.print(
                Text(
                    f"Could not generate an answer "
                    f"({type(error).__name__}): {error}",
                    style="red",
                )
            )
            return

        self.console.print(
            Panel(
                Text(answer),
                title="Answer",
                border_style="green",
                expand=False,
            )
        )

    def _say_goodbye(self) -> None:
        """Display a friendly exit message."""
        self.console.print("[cyan]Goodbye! Thanks for using DocuMind.[/cyan]")
