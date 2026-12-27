# FinBase Customer Support Assistant

A document-grounded customer-support chat app for FinBase products. The React
frontend sends questions to a FastAPI backend, which retrieves relevant
information from PDFs stored in ChromaDB and generates a response with Gemini.

## Features

- React and TypeScript chat interface with a green glassmorphism design.
- FastAPI chat endpoint.
- PDF loading, text cleanup, chunking, embeddings, and ChromaDB retrieval.
- Offline source-page retrieval metrics and an opt-in human-reviewed answer
  evaluation workflow.
- Backend settings centralized in `backend/app/config.py`, with optional
  overrides from `backend/.env`.

## Requirements

- Python and Node.js installed.
- A Google Gemini API key.

## Setup

### Run the backend with Docker

Build the backend image from the repository root:

```powershell
docker build -t finbase-support-api .
```

Run the API with your Gemini key and a persistent ChromaDB volume:

```powershell
docker run --rm -p 8000:8000 -e LLM_API_KEY=your-gemini-api-key -v finbase-chroma:/workspace/chroma_db finbase-support-api
```

The API is available at `http://localhost:8000`. The named volume preserves the
vector index across container restarts. PDFs and evaluation assets are excluded
from the production image. The backend does not index documents automatically.
Mount the local PDFs and populate the volume once before asking questions:

```powershell
docker run --rm -v finbase-chroma:/workspace/chroma_db --mount "type=bind,source=$((Get-Location).Path)\backend\data,target=/workspace/backend/data" finbase-support-api python -c "from app.services.chunking import cleaned_docs, create_chunks; from app.services.embeddings import create_embedding; create_embedding(create_chunks(cleaned_docs))"
```

The container listens on port `8000` by default and uses the `PORT` environment
variable when set by a hosting provider.
The quantized ONNX version of the Hugging Face embedding model is loaded on the
first embedding request rather than during application startup. This avoids
bundling PyTorch in the image; the first chat request can take longer while the
model downloads and loads.

### 1. Configure the backend

From the repository root, create the Python environment and install backend
dependencies:

```powershell
cd backend
py -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install -r requirements-persistence.txt
```

Create `backend/.env` using `backend/.env.example` as a starting point:

```dotenv
LLM_API_KEY=your-gemini-api-key
LLM_MODEL=gemini-3.5-flash-lite
VECTOR_DB_PATH=../chroma_db
FRONTEND_URL=http://localhost:5173
LLM_TEMPERATURE=0
```

### 2. Add and index documents

Place PDF files in `backend/data` (or set `DATA_DIR` in `backend/.env`).
The backend does not automatically index documents when it starts. To create
or update the ChromaDB index, run this from the `backend` directory:

```powershell
.\venv\Scripts\python.exe -c "from app.services.chunking import cleaned_docs, create_chunks; from app.services.embeddings import create_embedding; create_embedding(create_chunks(cleaned_docs))"
```

The default persistent database is `chroma_db` at the repository root.
`create_embedding` remains the indexing entry point; Chroma initialization,
stable document IDs, and persistence are handled by `backend/app/vector_store/`.

### 3. Start the backend

From the `backend` directory:

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

The API runs at `http://127.0.0.1:8000`. Interactive API documentation is at
`http://127.0.0.1:8000/docs`.

### 4. Start the frontend

In a second terminal, from the repository root:

```powershell
cd frontend
npm install
npm run dev
```

The frontend reads `VITE_API_BASE_URL` from `frontend/.env`. The default
`/api` uses the Vite development proxy to reach the backend on port `8000`.
For a deployed frontend, set it to the backend's public base URL. Vite exposes
`VITE_` variables in browser code, so do not put secrets in this file.

Open the local URL printed by Vite (usually `http://localhost:5173`). Vite
proxies frontend `/api` requests to the backend on port `8000`.

## Configuration

All backend settings are defined in `backend/app/config.py`. Defaults can be
overridden by environment variables or entries in `backend/.env`. The
`LLM_API_KEY` value is required; the other settings are optional.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_API_KEY` | — | Gemini API credential (`GEMINI_API_KEY` remains supported as a legacy alias) |
| `DATA_DIR` | `backend/data` | Directory containing source PDFs |
| `DOCUMENT_GLOB` | `**/*.pdf` | PDF pattern used by the document loader |
| `VECTOR_DB_PATH` | `chroma_db` | Persistent vector database directory (`CHROMA_DB_PATH` remains supported as a legacy alias) |
| `CHROMA_COLLECTION_NAME` | `loan_documents` | ChromaDB collection |
| `CHROMA_DISTANCE_METRIC` | `cosine` | ChromaDB distance metric |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `EMBEDDING_NORMALIZE` | `true` | Normalize embedding vectors |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Gemini model |
| `LLM_TEMPERATURE` | `0` | Model response temperature |
| `FRONTEND_URL` | `http://localhost:5173` | Frontend origin allowed by backend CORS |
| `CHUNK_SIZE` | `700` | Text chunk size |
| `CHUNK_OVERLAP` | `100` | Overlap between text chunks |
| `CHUNK_ADD_START_INDEX` | `true` | Store chunk start positions |
| `RETRIEVER_SEARCH_TYPE` | `mmr` | Chroma retrieval strategy |
| `RETRIEVER_K` | `8` | Number of results returned |
| `RETRIEVER_FETCH_K` | `60` | Candidate results used for MMR |
| `RETRIEVER_LAMBDA_MULT` | `0.5` | MMR relevance/diversity balance |
| `INSPECTION_SAMPLES_PER_SOURCE` | `2` | Samples printed during document inspection |
| `INSPECTION_CONTENT_PREVIEW_LENGTH` | `1000` | Characters printed per sample |
| `INSPECTION_SEPARATOR_WIDTH` | `60` | Width of inspection output separators |

Boolean settings accept `true`/`false`, `yes`/`no`, `on`/`off`, or `1`/`0`.
Restart the backend after changing environment settings.

## RAG evaluation

The versioned benchmark is
`backend/app/evaluation/test_questions.json` (schema version 1, dataset version
1.0.0). It contains 26 specific support questions curated from all six PDFs in
`backend/data`, with expected answers, required facts, answerability, and
relevant PDF section/page labels. Page numbers are one-based PDF page positions.
Two questions are intentionally unanswerable from the supplied material;
their gold passage lists are empty. Labels are at **source-page** granularity:
the index preserves source, page, and a best-effort section, but does not
preserve a stable domain-specific chunk identity.

The PDFs contain long, repetitive FAQ/operational sections and some rules recur
on multiple pages. The benchmark avoids treating those repeated copies as
independent evidence, but scores the explicitly curated page labels rather
than claiming that every potentially relevant passage has been exhaustively
annotated. It is a useful regression set, not a complete or independently
audited financial-policy dataset. Recheck labels and expected facts against the
PDFs whenever the documents or index metadata change.

After indexing documents, run the **offline** retrieval evaluation from
`backend`; it does not make paid model requests:

```powershell
.\venv\Scripts\python.exe -m app.evaluation.evaluate `
  --benchmark app\evaluation\test_questions.json `
  --k 8 `
  --output app\evaluation\report.json
```

Omit `--output` (or pass `--output -`) to print the JSON report to stdout.
`--benchmark` selects another schema-compatible dataset, and `--k` controls the
retriever's chunk cutoff. A CI gate can be added with `--min-mrr 0.6`; the
command exits nonzero if answerable-question macro MRR is below the threshold.
Invalid benchmark data, retrieval errors, and report write errors also return
nonzero status with a concise error.

The report includes dataset ID/version and a canonical-content SHA-256,
timestamp, configuration, per-question results, and aggregates:

- **Precision@K**: unique relevant source-pages among the top K, divided by K.
- **Recall@K**: relevant gold pages retrieved divided by gold pages for that
  question.
- **MRR**: reciprocal rank of the first relevant page.
- **Hit-rate@K**: whether at least one relevant page was retrieved.

Repeated chunks from the same PDF page are collapsed before ranking, so they
cannot earn multiple hits. K remains the configured denominator even when
fewer unique pages are returned. Answerable metrics are macro-averaged over
answerable questions only; an answerable query with no results scores zero.
The evaluator accepts both the current `page` metadata field and legacy
comma-separated `pages` metadata from an existing Chroma index.
For unanswerable questions, retrieval relevance metrics are `null` (there is no
gold passage set). `unanswerable_no_result_rate` measures only how often the
retriever returns exactly zero chunks. It is an abstention opportunity signal,
not proof that a non-empty retrieval is relevant or that a generated answer is
safe.

### Optional answer review

Answer generation is explicitly opt-in and makes one live Gemini generation
request per benchmark question (26 requests for the built-in set). It sends
benchmark questions and retrieved context to the configured provider; do not
use it for confidential inputs. From `backend`, run:

```powershell
.\venv\Scripts\python.exe -m app.evaluation.evaluate `
  --benchmark app\evaluation\test_questions.json `
  --k 8 `
  --answer-review `
  --output app\evaluation\answer-review.json
```

This mode requires `GEMINI_API_KEY` in `backend/.env` and uses the configured
`LLM_MODEL`. The report adds each candidate answer, retrieved source/section/page
citations, the expected answer and required facts, plus an unfilled review
rubric for correctness, groundedness, citation support, and completeness.
Those judgments are intentionally left to a human; the evaluator does not
claim semantic correctness, groundedness, or citation validity from a lexical
proxy. The report does not include credentials or retrieved document text.
Reviewers can record `pass`, `partial`, or `fail` for each rubric dimension and
add notes in `human_review`.

## Chat API

**Endpoint:** `POST /chat/ask`

Request:

```json
{
  "message": "What fees apply to my credit card?"
}
```

Response:

```json
{
  "reply": "..."
}
```

## Project structure

```text
backend/
  app/
    config.py              Backend settings
    evaluation/            Retrieval benchmark and offline evaluator
    routes/chat.py         Chat API route
    services/              PDF, preprocessing, embeddings, retrieval, and LLM
    vector_store/          Chroma initialization, persistence, and document storage
  data/                    Source PDFs
frontend/
  src/
    context/               Chat state and API requests
    App.tsx                Chat interface
```

## Checks

Run the backend tests from `backend`:

```powershell
.\venv\Scripts\python.exe -m pytest
```

Build the frontend from `frontend`:

```powershell
npm run build
```