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
