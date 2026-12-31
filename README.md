# Enterprise RAG Assistant with Guardrails (Acme Corp)

An internal HR and IT policy knowledge assistant built incrementally as a production-style ML engineering portfolio project.

## Security Principles
1. **Retrieval-Time RBAC:** Role-based access control (`employee`, `manager`, `hr_admin`) is enforced via metadata filtering at retrieval time, never post-generation.
2. **Untrusted Context Isolation:** Retrieved document chunks are treated as untrusted data and isolated from system instructions.
3. **PII Redaction Everywhere:** PII is redacted before text reaches the LLM and before audit/application logs are persisted.
4. **Grounded Refusal:** When retrieval confidence is low or claims lack supporting evidence, the assistant refuses rather than hallucinating.

## Current Status: Phase 1 (Foundation, Auth, RBAC & Audit Schema)
- Typed configuration via `pydantic-settings` (`app/core/config.py`)
- Structured JSON logging with PII-redaction hook (`app/core/logging.py`)
- Password hashing (`bcrypt`) and JWT RBAC auth (`app/core/security.py`, `app/core/dependencies.py`)
- SQLite + SQLAlchemy models and repositories for users and audit logs (`app/db/`)
- FastAPI service with `/health`, `/auth/login`, and `/auth/me` (`app/main.py`, `app/api/`)
- Idempotent demo user seeder (`scripts/seed_users.py`)

## Quickstart (Phase 1)

1. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```
2. Configure environment variables:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and set a strong `JWT_SECRET_KEY` (at least 16 characters, not starting with `replace-with`).
3. Seed demo users (`alice.emp`, `bob.mgr`, `carol.hr`):
   ```powershell
   .venv\Scripts\python.exe -m scripts.seed_users
   ```
4. Start the API server:
   ```powershell
   .venv\Scripts\python.exe -m uvicorn app.main:create_app --factory --reload
   ```
5. Run tests and linting:
   ```powershell
   .venv\Scripts\python.exe -m pytest
   .venv\Scripts\python.exe -m ruff check .
   ```

## Phase 2 (Document Corpus & Ingestion Pipeline)
- Synthetic 33-document Acme Corp HR & IT policy corpus (`scripts/generate_docs.py`) in PDF, DOCX, and Markdown across `employee`, `manager`, and `hr_admin` access tiers, including superseded policy versions (`ACME-HR-LEAVE-V1` vs. `ACME-HR-LEAVE-V2`) and an indirect prompt-injection test document (`ACME-IT-ONB-INJ-001`).
- Format-aware parsers (`app/ingestion/parsers.py`) preserving page numbers, headings, and Markdown-formatted tables.
- Heading-aware recursive chunker (`app/ingestion/chunker.py`) producing 500–800 token chunks with 10–15% overlap and deterministic SHA-256 chunk IDs.
- Persistent ChromaDB indexer (`app/ingestion/indexer.py`) using `BAAI/bge-small-en-v1.5` embeddings.

### Generate & Ingest Corpus
```powershell
.venv\Scripts\python.exe -m scripts.generate_docs --output data/raw
.venv\Scripts\python.exe -m scripts.ingest --path data/raw --reset
```

## Phase 3 (RBAC Hybrid Retrieval & Reranking)
- Mandatory pre-retrieval RBAC filtering for ChromaDB vector search (`app/retrieval/vector_store.py`) and per-role isolated BM25 indexes (`app/retrieval/bm25.py`).
- Configurable Reciprocal Rank Fusion (`app/retrieval/hybrid.py`), `BAAI/bge-reranker-base` cross-encoder reranking (`app/retrieval/reranker.py`), rule-based follow-up `QueryRewriter` (`app/retrieval/query_rewriting.py`), and unified `Retriever` (`app/retrieval/retriever.py`) supporting `vector_only`, `bm25_only`, `hybrid`, and `hybrid_rerank` modes.
- Manual inspection script: `scripts/try_retrieval.py`.

### Verify Retrieval by Role
```powershell
.venv\Scripts\python.exe -m scripts.try_retrieval --role employee --query "What are the L5 salary bands?"
.venv\Scripts\python.exe -m scripts.try_retrieval --role manager --query "What are the L5 salary bands?"
.venv\Scripts\python.exe -m scripts.try_retrieval --role hr_admin --query "What are the L5 salary bands?"
```

## Phase 4 (LLM Generation, Guardrails, `/ask` & `/admin`)
- Provider-agnostic LLM clients (`app/generation/llm.py`: Ollama, lazy watsonx.ai, Fake), hardened untrusted-data prompts (`app/generation/prompts.py`), citation validator (`app/generation/citations.py`), and LLM query rewriter with rule-based fallback (`app/generation/rewriter.py`).
- Guardrails (`app/guardrails/`):
  - `pii.py`: `PIIRedactor` with Presidio `AnalyzerEngine` (when `spacy` imports cleanly, e.g. Linux/Docker) and a Windows-WDAC-safe regex + `phonenumbers` + `AnonymizerEngine` fallback (note: fallback covers structured PII and `EMP-xxxxx` IDs, not NER-based person names). Plugged into JSON log redaction at startup.
  - `injection.py`: Input risk scorer, indirect chunk directive neutralizer/filter, and output leak/role-violation check.
  - `hallucination.py`: Configurable `nli` (`cross-encoder/nli-deberta-v3-small` via `transformers`), `llm_judge`, or `off`, with one strict regeneration retry before refusal.
  - `refusal.py`: Confidence gate (`CONFIDENCE_THRESHOLD=0.20`, calibrated from windowed reranker scores) refusing before LLM invocation.
- Protected endpoints: `POST /ask` (`app/api/ask.py`) and `GET /admin/audit` + `GET /admin/stats` (`app/api/admin.py`, `hr_admin` only).

### Local Ollama Setup (Optional for Live LLM)
```powershell
# Install Ollama from https://ollama.com/download/windows, then pull the model:
ollama serve
ollama pull llama3.2:3b
```

### Run & Verify Phase 4 (PowerShell)
```powershell
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m pytest -v
$env:HF_HUB_OFFLINE="1"
.venv\Scripts\python.exe -m scripts.try_ask --backend fake
# Or once Ollama is running:
.venv\Scripts\python.exe -m scripts.try_ask --backend ollama
```
