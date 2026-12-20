# DataLens — Target System Architecture

> **Status:** Target Architecture Specification (Stage 2 Documentation)
> **Note:** This document defines the **target architecture** for **DataLens — Agentic Data Intelligence Platform**. Stage 3 repository restructuring into `backend/`, `frontend/`, `evaluation/`, `docs/`, and `db/init/` is complete; the legacy IntelliAsk audit (`INTELLIASK_AUDIT.md`) has been archived externally in `../intelliask-preservation-archive/docs/`.

---

## 1. Architectural Principles

1. **Deterministic Safety Around Probabilistic Models:** LLMs propose SQL queries, tool calls, and syntheses, while deterministic Python validators, read-only database roles, row/timeout limits, and evidence sufficiency gates enforce what is allowed to execute and what claims are supported.
2. **Evidence-Backed Analytics:** Analytical answers combine structured SQL query results, generated charts, and supporting document/schema citations rather than unverified free-form text.
3. **Provider & Retrieval Modularity:** LLM providers (starting with local Ollama) and retrieval backends (legacy FAISS baseline vs `pgvector` vector/hybrid) sit behind clean interfaces so configurations can be swapped and benchmarked fairly.
4. **Standardized Tool Boundaries:** Agent interactions with databases and retrievers pass through MCP tool servers built with the official MCP Python SDK.

---

## 2. Intended Component Architecture

Target layout (to be created in Stage 3):

- **`backend/src/api/`** — FastAPI application, Pydantic v2 request/response schemas, health/readiness probes, and Server-Sent Events (SSE) streaming endpoints.
- **`backend/src/db/`** — PostgreSQL 16 + `pgvector` connection management, schema introspection, and AST/policy-validated read-only SQL execution.
- **`backend/src/rag/`** — Document/schema ingestion, `BAAI/bge-small-en-v1.5` embedding, `pgvector` storage, `rank-bm25` lexical retrieval, Reciprocal Rank Fusion (RRF), and citation/sufficiency gating.
- **`backend/src/baseline/`** — Preserved IntelliAsk `FAISS (IndexFlatIP) + all-MiniLM-L6-v2` retrieval pipeline retained as a selectable evaluation baseline.
- **`backend/src/mcp_servers/`** — Official MCP Python SDK tool servers exposing schema inspection, safe SQL execution, hybrid RAG search, and chart-specification tools.
- **`backend/src/agents/`** — Modular LLM provider abstraction (Ollama initially, external API models later) and specialized analytical/SQL prompts.
- **`backend/src/graph/`** — LangGraph state schema, routing nodes, SQL verification/correction loop, and final synthesis node.
- **`frontend/`** — React + TypeScript + Vite + Tailwind CSS + Recharts + TanStack Query web application.

---

## 3. End-to-End Data Flow *(Planned)*

```mermaid
sequenceDiagram
    actor U as User
    participant FE as React Frontend
    participant API as FastAPI + SSE
    participant LG as LangGraph Workflow
    participant MCP as MCP Tool Servers
    participant DB as PostgreSQL + pgvector
    participant LLM as Modular LLM (Ollama / API)

    U->>FE: Submit analytical question
    FE->>API: POST query (SSE stream)
    API->>LG: Initialize graph state
    LG->>MCP: Retrieve schema & doc context (RAG)
    MCP->>DB: Vector / Hybrid search
    DB-->>MCP: Ranked schema & doc chunks
    LG->>LLM: Generate SQL / analytical plan
    LLM-->>LG: Candidate SQL
    LG->>MCP: Validate & execute SQL (read-only)
    alt SQL invalid or execution error
        MCP-->>LG: Structured validation/DB error
        LG->>LLM: Repair SQL (bounded retries)
    else SQL valid
        MCP->>DB: Execute read-only SELECT (row & timeout limit)
        DB-->>MCP: Result rows
    end
    LG->>LLM: Synthesize answer + chart spec from verified results
    LLM-->>LG: Grounded summary + Recharts config
    LG-->>API: Stream events (metadata, tokens, chart, SQL, citations, final)
    API-->>FE: SSE events -> render table, chart & evidence
```

---

## 4. LangGraph Agent Workflow *(Planned — Stage 9)*

The LangGraph state machine will implement a bounded, inspectable execution flow:

`Question → Intent Routing → Schema/Context Retrieval → SQL Generation → SQL Validation → SQL Execution → Result Verification → Retry if Appropriate → Evidence-backed Synthesis`

Workflow rules and invariants:
1. **Intent & Source Routing:** Classify whether the question requires structured SQL, document/schema RAG, or both.
2. **Schema & Context Retrieval:** Query MCP retrieval tools for relevant table definitions, foreign keys, business definitions, and supporting document passages.
3. **SQL Generation:** Prompt the modular LLM interface with grounded schema context to produce a candidate SQL query.
4. **Mandatory Validation Before Execution:** Every generated **or LLM-repaired** SQL query must pass SQL parsing / AST-based validation before any database call.
5. **Safe Execution:** Execute approved queries under a read-only PostgreSQL role and read-only transaction with configurable row caps and statement timeouts.
6. **Result Verification & Bounded Retry Loop:**
   - Successful SQL execution does **not** automatically mean the answer is correct; the result must be checked against the original user question.
   - **Empty query results are not automatically errors**—they may be legitimate outcomes for the requested filter.
   - Retries are capped at a strict configurable maximum and triggered **only** when there is a genuine validation error, execution error, or identifiable semantic mismatch (with structured error feedback returned to the correction step).
7. **Abstention & Evidence-Backed Synthesis:** Unsupported questions result in an explicit abstention rather than invented answers. Supported results are synthesized with SQL, citation references, and Recharts-compatible chart metadata.

---

## 5. Retrieval Configurations

DataLens supports three **independently selectable** retrieval configurations for schema/document search and empirical comparison:

1. **Configuration 1 — Legacy Baseline (`backend/src/baseline/`):**
   - `FAISS IndexFlatIP` + `all-MiniLM-L6-v2` (384-d) + BM25 (`rank-bm25`) + Reciprocal Rank Fusion (RRF, `k=60`).
   - Retained from IntelliAsk (`src/qa_engine.py`, `src/lexical_retriever.py`) as an **independent retrieval implementation with no PostgreSQL or `pgvector` dependency**.
2. **Configuration 2 — Modern Vector Retrieval (`backend/src/rag/`):**
   - PostgreSQL 16 + `pgvector` + `BAAI/bge-small-en-v1.5` (384-d).
3. **Configuration 3 — Modern Hybrid Retrieval (`backend/src/rag/`):**
   - PostgreSQL 16 + `pgvector` (`BAAI/bge-small-en-v1.5`) + BM25 (`rank-bm25`) + Reciprocal Rank Fusion (RRF).

> [!WARNING]
> **Incompatible 384-d Vector Spaces:** Although both `all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5` output 384-dimensional embeddings, their latent spaces are incompatible. Stored embeddings and vector indices must never be mixed or reused across models.

---

## 6. Document & Vector Storage Model *(Planned — Stages 5, 6)*

DataLens separates document ingestion and retrieval artifacts into five distinct logical layers (without introducing an external object-storage service or a separate database):

1. **Original Uploaded Business Documents:** Raw uploaded files (e.g., PDFs). *Design decision to be finalized during implementation (Stage 5/6):* whether originals are stored on a local/Docker filesystem volume with DB path references or as PostgreSQL records; no external object-storage service is planned.
2. **Extracted Text & Document Metadata:** Normalized per-page/section text and document-level metadata (filename, content hash, ingestion timestamp, page count).
3. **Text Chunks & Chunk Metadata:** Page/section-bounded chunks (`chunk_id`, `document_id`, `page_number` / section reference, character offsets).
4. **Vector Embeddings in `pgvector`:** Dense `BAAI/bge-small-en-v1.5` embeddings stored in PostgreSQL `pgvector` tables (kept strictly separate from Configuration 1's independent FAISS index).
5. **Citation References:** Traceable links connecting retrieved chunks back to their source document and page/section metadata for evidence-backed synthesis.

---

## 7. Database Interaction & MCP Integration *(Implemented — Stages 5, 8; Multi-Database — Stage 13)*

- **PostgreSQL 16 + `pgvector`:** Stores both structured relational datasets and vector embeddings for schemas and supporting business documents. Stage 13 runs **two independent databases in one cluster**: `datalens` (Chinook) and `orbitiq` (space-mission intelligence). Each database gets its own schema introspector, retrieval corpus (`data/corpus/<dataset>/`), retriever, and `TextToSQLPipeline` context — assembled per dataset by `backend/src/mcp_servers/context.py` and keyed by dataset identifier in `backend/src/datasets.py` (`DATASET_PROFILES`).
- **Per-database configuration & engines:** `backend/src/db/config.py` resolves independent admin/reader DSNs per dataset (`{DATASET}_ADMIN_URL`/`{DATASET}_READER_URL` or `{DATASET}_POSTGRES_*` component vars; Chinook additionally honours the legacy unprefixed vars). `backend/src/db/engine.py` pools engines per `(role, DSN)` so datasets can never share a connection.
- **Dataset routing:** REST and SSE endpoints accept an optional `database` parameter (default `chinook`); unknown identifiers → `400 UnknownDatabase`, unconfigured → `503`. `DatasetScopedRetriever` (`backend/src/rag/scoped_retriever.py`) injects a `metadata.dataset` filter so retrieval corpora stay isolated. `SQLValidator`'s public-schema-only rule is unchanged — each dataset is a separate database, not a schema.
- **MCP Tool Boundary (`mcp` Python SDK):** Instead of embedding raw database drivers inside LLM prompt handlers, tools are exposed via MCP servers with typed Pydantic v2 input/output schemas:
  - `list_tables` / `get_table_schema`
  - `validate_sql` / `execute_readonly_sql`
  - `search_knowledge` (supporting selectable retrieval configurations)
  - `build_chart_spec`

---

## 8. Verification and Safety Boundaries

1. **AST-Based Read-Only SQL Validation:** Only a single read-only SQL statement (`SELECT` or safe `WITH ... SELECT`) is permitted. Validation uses **proper SQL parsing / AST-based analysis** (never keyword checks alone) to reject **data-modifying CTEs**, multi-statement payloads, and prohibited operations (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `GRANT`, `COPY`). Every LLM-corrected query is re-validated before execution.
2. **Database-Level Defense in Depth:** Queries execute using a **PostgreSQL read-only database role** inside **read-only transactions** (`READ ONLY`), enforcing configurable row limits (`LIMIT`) and `statement_timeout` bounds.
3. **Evidence Sufficiency & Abstention:** Document-grounded claims pass through calibrated threshold and source-coverage checks (`citation.py` pattern). When neither SQL data nor retrieved documents support a claim, DataLens abstains explicitly rather than fabricating values.
4. **Honest Limitations:** Verification checks mitigate—but do not eliminate—semantic misunderstandings in Text-to-SQL or subtle synthesis errors by small local LLMs.
