# Documind

**A fully local, AI-powered document management system with grounded, citation-backed answers.**

Documind transforms scattered documents into an organized, searchable knowledge vault. Upload files, let AI classify and organize them, and ask questions in natural language — with every answer backed by verifiable references to the original document.

**Privacy first:** LLM inference, embeddings, OCR, search and storage run locally. No cloud APIs or document uploads.

## Key Features

- **Smart Ingestion:** Supports PDF, DOCX, PPTX, images, Markdown, text and source code files.
- **AI-Powered Organization:** Automatically classifies, renames and organizes documents into structured categories.
- **Hybrid Search:** Combines keyword search (BM25) and semantic search to retrieve relevant documents.
- **Grounded Q&A:** Ask questions in natural language and receive answers based on your documents.
- **Citation Verification:** Every answer is checked against actual source excerpts before being displayed.
- **Document Viewer:** Opens cited PDF pages or source-code lines with relevant passages highlighted.
- **File Safety:** SHA-256 duplicate detection, collision-safe naming, operation journaling and undo support.
- **Vault Integrity:** Detects missing, modified and untracked files.
- **Local & Offline:** Runs using locally hosted AI models and local storage.

## Architecture

Documind follows a modular, local-first architecture with separate layers for document processing, AI inference, retrieval, storage and file management.

### 1. System Architecture

```text
                  USER
                   |
             Web Interface
          (Jinja2 + HTMX + JS)
                   |
               FastAPI
                   |
       ┌───────────┼───────────┐
       |           |           |
   Ingestion    Search       Chat
       |           |           |
       |        Retrieval   Context
       |           |           |
       └───────────┼───────────┘
                   |
                AI Layer
                   |
              Local Ollama
              ┌────┴────┐
              |         |
           Qwen 3.5   Nomic Embed
             4B         Text
              |         |
              └────┬────┘
                   |
              Storage Layer
              ┌────┴─────┐
              |          |
           SQLite    File System
           Metadata  Document Vault
           Indexes   Staging / Trash
           Chunks    Page Cache
```

### 2. Document Ingestion Pipeline

```text
Upload Document
      |
SHA-256 Hashing
      |
Duplicate Detection
      |
File Type Detection
      |
Text Extraction / OCR
      |
Page-aware Chunking
      |
AI Classification
      |
Metadata Validation
      |
Safe Renaming & Filing
      |
SQLite Indexing
```

### 3. Question Answering Pipeline (RAG)

```text
User Question
      |
Hybrid Retrieval
      |
 ┌────┴────────┐
 |             |
BM25 Search  Vector Search
 |             |
 └────┬────────┘
      |
Reciprocal Rank Fusion
      |
Relevant Document Chunks
      |
Local Qwen LLM
      |
Structured Answer + Quotes
      |
Citation Verification
      |
Answer with Source References
```

### Architectural Principles

- **Modularity:** Independent modules for ingestion, AI, retrieval, storage, file management and the web interface.
- **Separation of Responsibilities:** AI interprets documents; Python validates metadata, constructs paths and executes filesystem operations.
- **Local Inference:** All model operations use locally hosted Ollama models.
- **Hybrid Retrieval:** Combines lexical and semantic search using Reciprocal Rank Fusion.
- **Verifiability:** Citations must match actual retrieved document excerpts.
- **Data Integrity:** File operations are journaled, reversible and protected against accidental overwrites.

## Tech Stack

| Layer               | Technology                        |
| ------------------- | --------------------------------- |
| Backend             | Python, FastAPI, Uvicorn          |
| Frontend            | Jinja2, HTMX, JavaScript, CSS     |
| LLM                 | Ollama, Qwen 3.5 4B               |
| Embeddings          | nomic-embed-text                  |
| Database            | SQLite, FTS5                      |
| Retrieval           | BM25, NumPy, RRF                  |
| Document Processing | PyMuPDF, python-docx, python-pptx |
| OCR                 | Tesseract                         |
| Testing             | Pytest, pytest-asyncio            |

## Getting Started

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/)
- NVIDIA GPU recommended 
- Tesseract OCR (optional)

### Installation

**1. Clone the repository**

```powershell
git clone https://github.com/Aditi-Kosta/documind.git
cd documind
```

**2. Create environment and install dependencies**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**3. Download local models**

```powershell
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
```

**4. Start the application**

```powershell
.\.venv\Scripts\python.exe run.py
```

Open [**http://127.0.0.1:8000**](http://127.0.0.1:8000) in your browser.

### Optional: Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The project currently includes 66 unit and integration tests covering ingestion, retrieval, file safety, citation verification and document viewing.

## Project Structure

```text
documind/
├── app/
│   ├── api/       # API routes
│   ├── ai/        # LLM integration and classification
│   ├── core/      # Database and utilities
│   ├── ingest/    # Extraction, OCR and chunking
│   ├── index/     # Search and retrieval
│   ├── jobs/      # Background processing
│   ├── vault/     # File management and integrity
│   └── web/       # UI templates and assets
├── data/          # Database and document vault
├── scripts/       # Setup and maintenance scripts
├── tests/         # Unit and integration tests
├── requirements.txt
└── run.py
```

## Data Safety & Privacy

- Documents and metadata remain on the local machine.
- Existing files are never overwritten.
- Duplicate files are detected using SHA-256 hashes.
- File paths are validated to prevent operations outside the vault.
- File moves are journaled and support undo.
- Failed processing preserves the original file in staging.
- Vault integrity checks identify missing or modified files.
- The application binds to localhost and makes no outbound network calls at runtime.

Internet access is only required for initial dependency and model downloads.



## License

No license file is currently included.
