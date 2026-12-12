# Architecture & Design Decisions

This document captures key architectural decisions and trade-offs made incrementally across phases.

## Phase 1: Project Foundation, Auth, RBAC Model, and Audit Schema

### 1. Workspace Layout & Phased Dependency Groups
- **Decision:** Place the package directly at the repository root (`app/`, `tests/`, `scripts/`, `data/`) and group dependencies in `pyproject.toml` so Phase 1 installs core FastAPI/SQLAlchemy/auth libraries first, adding heavy ML dependencies (`chromadb`, `sentence-transformers`, `presidio-analyzer`, `ragas`) in later phases.
- **Rationale:** Keeps early CI/local test feedback fast while allowing Docker images and full installations to remain reproducible.
- **Python Version:** Targets `>=3.11` in `pyproject.toml` (compatible with local Python 3.12 and `python:3.11-slim` in Docker).

### 2. Password Hashing (`passlib` + `bcrypt==4.0.1`)
- **Decision:** Pin `bcrypt==4.0.1` alongside `passlib[bcrypt]`.
- **Rationale:** `passlib 1.7.4` inspects `bcrypt.__about__.__version__`, which was removed in `bcrypt>=4.1.0`. Pinning `bcrypt==4.0.1` keeps `passlib` cleanly functional without monkey-patching or deprecation breakages.

### 3. Role-Based Access Control (RBAC) Enumeration & Hierarchy
- **Decision:** Model roles as an explicit `Role` string enum (`employee`, `manager`, `hr_admin`) stored on `User.role`, embedded as a claim in signed JWTs, and re-validated against the active database user record via `get_current_user`.
- **Rationale:** Re-checking the user record on authenticated requests ensures deactivated users (`is_active=False`) or role downgrades take effect immediately rather than waiting for token expiry. In Phase 3, `Role` will map to allowed document access tags enforced strictly at retrieval time.

### 4. Structured JSON Logging with PII-Safe Redaction Hook
- **Decision:** Implement a custom `JsonFormatter` plus a `LogRedactionFilter` on the root logger.
- **Rationale:** Emitting single-line JSON logs with `timestamp`, `level`, `logger`, `request_id`, and `message` makes logs machine-parseable for enterprise SIEMs. Having a filter hook in `app/core/logging.py` guarantees a single enforcement point where Presidio PII redaction will plug in before any log record is serialized.

### 5. Audit Log Schema (`audit_logs` table)
- **Decision:** Create `AuditLog` in Phase 1 with `request_id`, `user_id`, `user_role`, `event_type`, `redacted_query`, `outcome`, `citations_json`, `latency_ms`, and `created_at`.
- **Rationale:** Auditing is a first-class security requirement, not an afterthought. Storing only `redacted_query` (never raw user prompts or raw PII) enforces Security Principle #3 at the schema level.


## Phase 2: Document Corpus, Parsing, Chunking, and ChromaDB Indexing

### 6. Multi-Format Parsing with Table & Page Preservation
- **Decision:** Use PyMuPDF (`pymupdf` 2.2) with `page.find_tables()`, `python-docx` walking `doc.element.body` in document order, and a section/page-break-aware Markdown parser, normalizing all tables into Markdown pipe tables.
- **Rationale:** Naive text extraction scrambles multi-column policy tables (such as leave allowances, expense caps, and salary bands) and drops page boundaries needed for verifiable citations. Excluding table bounding boxes from plain text blocks in PyMuPDF prevents duplicate cell fragments.

### 7. Heading-Aware Recursive Chunking with Document Isolation
- **Decision:** Chunk each document independently via `HeadingAwareRecursiveChunker` (`min_tokens=500`, `target_tokens=650`, `max_tokens=800`, `overlap_tokens=80`), backed by LlamaIndex `SentenceSplitter` and `tiktoken` (`cl100k_base`) with a deterministic lossless offline regex tokenizer fallback.
- **Rationale:** Never mixing chunks across document boundaries avoids cross-tenant/cross-role metadata leakage. Rebalancing trailing fragments keeps multi-page policy chunks consistently within 500–800 tokens with 10–15% overlap, while the offline fallback guarantees unit tests run without network access to `openaipublic.blob.core.windows.net`.

### 8. Deterministic Chunk IDs & Indirect Injection Flagging at Ingestion
- **Decision:** Compute `chunk_id = sha256(f"{doc_id}::{chunk_index}::{content}")[:32]`, prune stale ChromaDB IDs not present in the current run, and attach `contains_instruction_like_text` boolean metadata to every chunk.
- **Rationale:** Deterministic IDs make `scripts.ingest` strictly idempotent (zero duplicate vectors) and automatically clean up deleted or modified documents. Flagging instruction-like text at ingestion preserves the malicious document in the corpus for Phase 4 indirect-injection evaluation while exposing a defense-in-depth signal for retrieval and guardrails.

### 9. Windows Application Control & Dependency Pinning
- **Decision:** Pin `sqlalchemy>=2.0.30,<2.1.0`, `chromadb==1.5.9`, `sentence-transformers==6.3.0`, `pymupdf==2.2`, `python-docx==1.2.0`, `llama-index-core==0.14.26`, and `tiktoken==0.14.0` in `pyproject.toml`.
- **Rationale:** Verified all five Phase 2 packages import cleanly without Windows Application Control DLL blocks (unlike SQLAlchemy 2.1's `_cache_key_cy` Cython extension).
