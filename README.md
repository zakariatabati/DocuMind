# DocuMind

DocuMind is a terminal-based Retrieval-Augmented Generation (RAG) assistant.
It indexes text from PDF documents, retrieves relevant passages for a question,
and asks a locally running Ollama model to answer using those passages.

## Project structure

```text
DocuMind/
├── app/
│   ├── cli.py                 # Rich terminal menu and user interaction
│   ├── rag_pipeline.py        # Connects indexing, retrieval, and generation
│   ├── ingestion/
│   │   ├── loader.py          # Extracts PDF text page by page
│   │   ├── chunker.py         # Splits page text into overlapping chunks
│   │   ├── embedder.py        # Creates text and query vectors
│   │   └── indexer.py         # Stores and searches vectors with FAISS
│   ├── retrieval/
│   │   └── retriever.py       # Embeds questions and searches the index
│   ├── generation/
│   │   ├── prompt.py          # Builds a source-grounded prompt
│   │   └── llm.py             # Sends prompts to local Ollama
│   └── utils/
├── data/
│   ├── documents/             # Suggested location for source PDFs
│   └── processed/             # Suggested location for generated data
├── tests/                     # Unit tests and an ingestion demo
├── main.py                    # Application entry point
└── requirements.txt           # Python dependencies
```

## How it works

### Index a PDF

1. Start the app and choose **1 — Add a PDF document**.
2. Enter the PDF path. The app accepts a path directly; PDFs do not need to be
   placed in `data/documents/`.
3. `load_pdf()` extracts text from each page and records the filename and page
   number in its metadata.
4. `chunk_pages()` splits each page into overlapping chunks (default size:
   1,000 characters; default overlap: 100 characters).
5. `EmbeddingModel` turns each chunk into a normalized vector using
   `sentence-transformers/all-MiniLM-L6-v2`.
6. `VectorIndexer` stores each vector in a FAISS inner-product index and keeps
   the corresponding document chunk in the same order.

The CLI reports how many chunks were indexed. A PDF with no extractable text
returns zero chunks.

### Ask a question

1. At the main menu, choose **2 — Ask a question**.
2. Enter the question when prompted. (After an answer, the program returns to
   the main menu; choose **2** again before typing another question.)
3. `Retriever` embeds the question with the same embedding model and asks FAISS
   for the closest chunks (default: 3).
4. `build_prompt()` combines the question and retrieved chunks, including their
   filename and page number, and instructs the model to answer only from the
   supplied context.
5. `LLMClient` sends the prompt to the local Ollama model, `gemma3:4b` by
   default.
6. The CLI displays the generated answer, including any source citations.

```text
PDF → page text → chunks → embeddings → FAISS index
Question → query embedding → relevant chunks → grounded prompt
         → local Ollama model → answer in the terminal
```

The embedding model and Ollama client are initialized once when the pipeline
starts. The pipeline coordinates these components rather than implementing
their work itself.

## Requirements

- Python 3.10 or later.
- Ollama installed and running locally.
- The Ollama model used by the app. The default is `gemma3:4b`.

The Python packages are listed in `requirements.txt`: NumPy, Sentence
Transformers, FAISS CPU, the Ollama Python client, and Rich. Sentence
Transformers may download its embedding model the first time it is used.

## Install and run

From the project directory, create and activate a virtual environment and
install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install Ollama for Ubuntu if it is not already installed. Then download the
default model:

```bash
ollama pull gemma3:4b
```

Ollama may already run as a background service. If it does not, start it in a
separate terminal:

```bash
ollama serve
```

Start DocuMind from the project directory:

```bash
python main.py
```

Use the menu:

```text
1  Add a PDF document
2  Ask a question
3  Exit
```

To ask multiple questions about an indexed PDF, choose option **2** each time
you return to the menu. The index remains available while that app process is
running.

## Index persistence

`RAGPipeline` provides `save_index(path)` and `load_index(path)`. The FAISS
vectors are saved to the requested file, and their source documents and metadata
are saved to a neighboring `.documents.json` file. The current CLI does not
automatically save or load an index, so documents must be indexed again after
restarting the app unless persistence is called by other code.
