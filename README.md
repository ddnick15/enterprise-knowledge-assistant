# Enterprise Knowledge Assistant — RAG-Based AI Application

A local **Retrieval-Augmented Generation (RAG)** application for asking questions about company PDF and DOCX documents. It extracts document text, creates overlapping chunks, generates embeddings, searches a persistent ChromaDB index, and uses a local Ollama language model to answer questions **with document citations**.

Built with **Python, FastAPI, Streamlit, Sentence Transformers, ChromaDB, SQLite, and Ollama**. The core RAG pipeline uses native Python rather than LangChain.


## 1. Features

- Extracts readable text from PDF and DOCX files with source metadata and PDF page numbers.
- Cleans text and compares fixed-token and sentence-aware chunking, with configurable sizes and overlap.
- Generates local embeddings using `BAAI/bge-small-en-v1.5` (384 dimensions).
- Stores and searches vectors with persistent ChromaDB.
- Supports semantic, simple keyword, and hybrid (Reciprocal Rank Fusion) retrieval in the Python retriever.
- Supports Top-K retrieval, similarity thresholds, and source metadata filtering.
- Generates grounded answers using Ollama (`qwen3:4b-instruct`) with document name, page (where available), and excerpt.
- Includes a command-line chatbot and a Streamlit web interface.
- Provides FastAPI endpoints for chat, multi-file upload, ingestion, listing, and deletion.
- Tracks API-uploaded documents and their processing status using SQLite; detects identical uploads using SHA-256 hashes.
- Removes vectors tagged with an uploaded document's ID when that document is deleted.

**Known limitations:** Chat history is displayed in Streamlit for the current session but is not yet used as conversational context by the backend. Citation IDs are checked against retrieved sources, but individual claims are not automatically fact-checked. The API has no authentication or document-level permissions. Older manually indexed chunks are not managed by the SQLite document registry. See [Limitations and next steps](#12-limitations-and-next-steps).

## 2. How the system works

### A. Document indexing (offline/manual workflow)

```text
PDF / DOCX in data/documents/
          |
          v
process_documents.py
  -> doc_loader.py -> text_cleaner.py
          |
          v
data/processed/*.json
          |
          v
test_chunking.py -> chunking.py
          |
          v
data/chunks/*.json
          |
          v
build_vector_db.py -> embedding_service.py -> vector_store.py
          |
          v
ChromaDB (chroma_db/)
```

### B. API-managed document lifecycle

```text
Streamlit -> POST /documents/upload -> validate / hash / save
                                      -> SQLite: uploaded
          -> POST /documents/ingest -> extract / clean / chunk
                                      -> embed / ChromaDB
                                      -> SQLite: completed
          -> GET /documents        -> list registered uploads
          -> DELETE /documents/{id}-> delete tagged vectors,
                                      stored upload and registry row
```

### C. Question answering

```text
Question -> Streamlit or rag_chatbot.py
         -> FastAPI /chat (for Streamlit)
         -> retriever.py -> query embedding -> ChromaDB search
         -> prompt_builder.py -> llm_service.py (Ollama)
         -> answer + cited document / page / excerpt
```

## 3. Technology stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11+ recommended |
| API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| PDF extraction | PyMuPDF (`pymupdf`) |
| Word extraction | `python-docx` |
| Token counting / chunking | `tiktoken`, native Python |
| Embeddings | Sentence Transformers: `BAAI/bge-small-en-v1.5` |
| Vector storage | ChromaDB (persistent, cosine space) |
| Document registry | SQLite (`sqlite3`) |
| Answer generation | Ollama, `qwen3:4b-instruct` |
| HTTP client | `requests` |

**Internet is needed initially** to download Python packages and model weights. Inference thereafter runs locally if the models are already available.

## 4. Project structure

The main files currently used are:

```text
Enterprise Knowledge Assistant -RAG/
├── backend/
│   ├── main.py                       # FastAPI application entry point
│   ├── api/
│   │   ├── chat.py                    # POST /chat
│   │   └── documents.py               # Upload / ingest / list / delete APIs
│   └── services/
│       ├── doc_loader.py             # PDF / DOCX extraction and validation
│       ├── text_cleaner.py           # Text normalization / cleanup
│       ├── chunking.py               # Fixed and sentence chunking
│       ├── embedding_service.py      # BGE embeddings and query embeddings
│       ├── vector_store.py           # ChromaDB access
│       ├── retriever.py              # Semantic / keyword / hybrid retrieval
│       ├── prompt_builder.py         # Grounded prompt and context
│       └── llm_service.py            # Ollama HTTP integration
├── frontend/
│   └── app.py                         # Streamlit web UI
├── data/
│   ├── documents/                    # Manual source PDF / DOCX documents
│   ├── processed/                    # Extracted and cleaned JSON
│   ├── chunks/                       # Chunking experiment JSON
│   ├── uploads/                      # API-managed uploaded originals
│   └── documents.db                  # SQLite registry (generated)
├── chroma_db/                        # Persistent vector database (generated)
├── evaluation/
│   ├── retrieval_evaluation.py       # Day 6 retrieval evaluation
│   └── day6_retrieval_report.md      # Generated report, if present
├── process_documents.py             # Manual document processing runner
├── test_document_loader.py
├── test_document_validation.py
├── test_text.py
├── test_chunking.py
├── inspect_chunks.py                 # Optional chunk inspection
├── build_vector_db.py               # Manual indexing runner
├── semantic_search.py               # CLI vector retrieval tester
├── rag_chatbot.py                    # CLI RAG chatbot
├── README.md
└── .env.example                      # Recommended configuration template
```

Some generated directories and reports only appear after their corresponding scripts run. Your repository may also contain additional testing or documentation files.

## 5. Prerequisites and installation (Windows / VS Code)

1. Install **Python 3.11+**, **Git**, **VS Code**, and **Ollama for Windows** from <https://ollama.com/download/windows>.
2. Clone the repository and create a virtual environment:

```powershell
git clone <YOUR-REPOSITORY-URL>
cd "<YOUR-REPOSITORY-FOLDER>"
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

If `py -3.11` is unavailable, use a compatible installed Python version, e.g. `python -m venv venv`.

3. Install dependencies. **If your repository includes a maintained `requirements.txt`, prefer:**

```powershell
python -m pip install -r requirements.txt
```

Otherwise, the following packages cover the dependencies used by the described modules:

```powershell
python -m pip install fastapi uvicorn python-multipart streamlit requests `
    pymupdf python-docx tiktoken sentence-transformers chromadb python-dotenv
```

4. Download the local Ollama model:

```powershell
ollama pull qwen3:4b-instruct
ollama list
```

Ensure the Ollama application/service is running. If not, start Ollama, or use `ollama serve` when no Ollama server is already running.

5. The BGE embedding model is downloaded automatically when the embedding service is first used. The first run can take longer and requires internet access.

> Do **not** commit `.env`, personal documents, secrets, or generated vector databases to a public repository.

## 6. Configuration

The current local application uses these settings:

| Setting | Current value | Where used |
| --- | --- | --- |
| Backend URL | `http://127.0.0.1:8000` | Streamlit `frontend/app.py` |
| Frontend URL | `http://localhost:8501` | Streamlit |
| Ollama URL | `http://localhost:11434` | `llm_service.py` |
| Ollama model | `qwen3:4b-instruct` | `llm_service.py` |
| Embedding model | `BAAI/bge-small-en-v1.5` | `embedding_service.py` |
| API ingestion chunk strategy | Sentence-aware | `documents.py` |
| API ingestion chunk size / overlap | 300 / 50 | `documents.py` |
| API max upload size | 10 MiB per file | `documents.py` |
| API default retrieval | Semantic, Top-K 5 | `rag_chatbot.py` / `chat.py` |

Example `.env.example` content:

```dotenv
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:4b-instruct
```

Copy `.env.example` to `.env` if you use it. **Note:** Not every setting above is currently controlled by `.env`; some are constants in the indicated Python files. The retrieval threshold was originally `0.65`, and `0.60` was subsequently proposed based on paraphrase testing; **check the actual default in your local `rag_chatbot.py`** rather than assuming it has been changed.

## 7. Run the full application

Open **two terminals in the project root**, with the virtual environment activated. Ollama must also be running for answer generation.

**Terminal A — FastAPI backend**

```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal B — Streamlit frontend**

```powershell
python -m streamlit run frontend/app.py
```

Open the URLs **manually in your browser**:

- **Frontend:** `http://localhost:8501`
- **Interactive API docs:** `http://127.0.0.1:8000/docs`
- **Backend health response:** `http://127.0.0.1:8000/`

These are **local addresses**, not public links. The frontend and backend must remain running while you use them. For a manager demo, open the URLs directly in the browser; you do not need any tracking parameters such as `?utm_source=chatgpt.com`.

## 8. Upload, ingest, chat, and delete

In the Streamlit **Documents** tab:

1. Select one or more PDF/DOCX files.
2. Click **Upload selected files**; each accepted file receives a `document_id` and `uploaded` status.
3. Expand an uploaded document and click **Ingest**. Its text is cleaned, chunked, embedded, and stored in ChromaDB; status becomes `completed` if successful.
4. Open the **Chat** tab. Ask a question and expand its citation(s) to see the document name, page (for PDF), and excerpt.
5. To remove an API-managed document, select its deletion confirmation and click **Delete document**. Its vectors are deleted using the `document_id` metadata filter.

Alternatively, call the REST API:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Health response |
| `POST` | `/chat` | Answer a question with citations |
| `POST` | `/documents/upload` | Upload one or more PDF/DOCX files (multipart field: `files`) |
| `POST` | `/documents/ingest?document_id=<ID>` | Ingest registered upload |
| `GET` | `/documents` | List registered uploads and statuses |
| `GET` | `/documents/{document_id}` | Get one upload record |
| `DELETE` | `/documents/{document_id}` | Delete an uploaded document and its tagged vectors |

Example PowerShell calls (**FastAPI must be running**):

```powershell
# Upload an actual PDF from your project folder
curl.exe -X POST "http://127.0.0.1:8000/documents/upload" `
    -F "files=@data/documents/leave_policy.pdf"

# Show registered uploads
curl.exe "http://127.0.0.1:8000/documents"

# Replace with document_id returned by upload
curl.exe -X POST "http://127.0.0.1:8000/documents/ingest?document_id=YOUR_DOCUMENT_ID"
```

Use PowerShell's `Invoke-RestMethod` for JSON requests (more reliable on Windows than manually escaping `curl.exe` JSON):

```powershell
$body = @{
    question = "How many annual leave days do employees receive?"
    session_id = "demo_001"
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/chat" `
    -Method POST `
    -ContentType "application/json" `
    -Body $body | ConvertTo-Json -Depth 5
```

Expected **shape** of a successful chat response (actual evidence depends on the indexed documents):

```json
{
  "answer": "Employees receive 18 paid annual leave days. [S1]",
  "sources": [
    {
      "id": "S1",
      "document": "leave_policy.pdf",
      "page": 1,
      "excerpt": "Leave Policy ... Employees receive 18 paid leaves annually ..."
    }
  ],
  "status": "success"
}
```

**Important:** The `POST /documents/ingest` endpoint currently takes `document_id` as a **query parameter**, not a JSON request body.

## 12. Limitations and next steps

This application is a **local learning project**, not an access-controlled production system. Planned work includes:

- Authentication, authorization, document-level access controls, and safe multi-user document separation.
- Stronger upload security (type-signature checks, resource limits, malware scanning, storage policies).
- Robust status transitions, concurrent-ingestion protection, recovery from partial indexing, and consistent document/version lifecycle management.
- Unifying manually indexed documents with the SQLite registry and removing stale duplicate content.
- Conversation-aware retrieval and follow-up question support (the existing Streamlit history is primarily for display).
- Citation groundedness checks, ambiguity handling, conflict detection, prompt-injection tests, and larger evaluation sets.
- Improved configuration management, automated integration testing, logging, Docker/deployment, and reproducible builds.


**Learning goal:** Understand and explain each RAG stage independently—loading, cleaning, chunking, embedding, vector search, prompt construction, generation, citations, API integration, and document lifecycle management.
