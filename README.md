# DataLens — Agentic Data Intelligence Platform

**Category:** Agentic AI | Data Analytics | Text-to-SQL | Retrieval-Augmented Generation | Business Intelligence

> **Rebuild Notice:** This repository is undergoing an in-place transformation from the legacy **IntelliAsk** scientific QA codebase into **DataLens**. The documentation below describes the target DataLens architecture and phased roadmap. **Stages 1–13 are complete** (audit/backup, documentation, restructuring, Docker infrastructure, PostgreSQL + safe SQL engine, retrieval engineering, Text-to-SQL with semantic verification, MCP integration, LangGraph workflow/verifier loop, analytics/visualization specs, FastAPI REST + SSE streaming, the React analytics workspace, and multi-database OrbitIQ integration with CI and deployment verification).

---

## Project Vision

**DataLens** is an agentic data intelligence platform that enables users to ask natural-language questions over **structured relational databases** and **supporting business documents**.

Rather than functioning as a simple chat wrapper or a standalone Text-to-SQL translator, DataLens combines:
- **Natural-language-to-SQL generation** with strict read-only validation and execution.
- **Hybrid Retrieval-Augmented Generation (RAG)** over database schemas, business glossaries, and supporting documents.
- **Standardized tool access** via the official Model Context Protocol (MCP) Python SDK.
- **Stateful multi-step agent orchestration** via LangGraph, including SQL verification and bounded self-correction loops.
- **Automated analytical processing, Recharts visualizations, and evidence-backed summaries** delivered through a React web interface.

The goal is to take a user from a business question to a **verified answer, query result, visualization, and traceable supporting evidence**.

---

## Core Capabilities

### A. Natural-Language Data Querying *(Partially Implemented — Stages 5, 7; Orchestration Planned — Stage 9)*
Users will be able to ask analytical questions such as:
- *Which product category generated the highest revenue?*
- *What was the monthly sales trend?*
- *Which customers have the highest lifetime value?*
- *Which regions have declining performance?*

DataLens will translate natural-language questions into SQL, validate the generated SQL against read-only safety rules, execute approved queries against PostgreSQL, and explain the resulting data.

### B. Agentic Workflow via LangGraph *(Implemented — Stage 9)*
`backend/src/graph/workflow.py` orchestrates a stateful, bounded workflow on the official `langgraph` SDK (`langgraph>=1.2,<2.0`):

`Question → Analysis → Retrieval → SQL Generation → SQL Validation → Semantic Verification → Bounded Correction → Read-only Execution → Structured Response`

Key workflow guarantees:
- **Validation Before Every Execution:** Every generated or LLM-repaired SQL query passes the focused `SQLValidator`, then the Stage 7 semantic verifier — failed verification routes back to correction or terminates; it can never reach the executor.
- **Bounded Retries with Structured Feedback:** Retries are capped by `LLMSettings.max_attempts` (≤ 3); sanitized validation/semantic diagnostics feed the correction prompt.
- **Single Execution Path:** Execution goes only through Stage 5 `execute_query` (AST re-validation, `READ ONLY` transaction, `datalens_reader` role, row cap, statement timeout).
- **Evidence & Abstention:** Retrieved chunks are returned as untrusted evidence metadata (never injected as instructions); unsupported or ambiguous questions produce an explicit abstention without any LLM call.

*Note: post-execution semantic result verification (empty-result handling) remains a documented limitation — execution success currently implies result acceptance.*

### C. Retrieval-Augmented Generation *(Legacy Baseline Preserved; Modern Configurations Planned — Stage 6)*
DataLens will support **three independently selectable retrieval configurations** for schema/knowledge retrieval and empirical benchmarking:

| Configuration | Components | Status |
|---|---|---|
| **Configuration 1 — Legacy Baseline** | FAISS (`IndexFlatIP`) + `all-MiniLM-L6-v2` + BM25 (`rank-bm25`) + Reciprocal Rank Fusion (RRF) | **Implemented in legacy `src/`** (to be relocated to `backend/src/baseline/` in Stage 3; independent of PostgreSQL/`pgvector`) |
| **Configuration 2 — Modern Vector Retrieval** | PostgreSQL 16 + `pgvector` + `BAAI/bge-small-en-v1.5` | **Implemented (Stage 6)** — `backend/src/rag/` |
| **Configuration 3 — Modern Hybrid Retrieval** | PostgreSQL 16 + `pgvector` + `BAAI/bge-small-en-v1.5` + BM25 (`rank-bm25`) + Reciprocal Rank Fusion (RRF) | **Implemented (Stage 6)** — `backend/src/rag/` |

**Why retain the legacy FAISS baseline?**

Preserving the `FAISS + all-MiniLM-L6-v2` pipeline as a **standalone, PostgreSQL-independent** retrieval implementation provides a reproducible reference baseline for evaluating retrieval quality, latency, and grounding improvements in the modern `pgvector + BAAI/bge-small-en-v1.5` architecture.

> [!IMPORTANT]
> **Embedding Space Compatibility Warning:** Both `all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5` produce 384-dimensional vectors, **but their embedding spaces are incompatible**. Their embeddings and vector indices must never be mixed, compared directly across vector stores, or reused interchangeably.

### D. Modular LLM Flexibility *(Partially Implemented — Stage 7; Orchestration Planned — Stage 9)*
DataLens will initially run local inference via **Ollama** behind a modular LLM provider interface (LangChain abstraction), allowing supported API-based models to be substituted later for comparative evaluation without hardcoding a single model provider across the codebase.

### E. Standardized Tool Integration via MCP *(Implemented — Stage 8)*
Using the **official MCP Python SDK v2** (`mcp>=2.2.0,<3.0.0`), DataLens exposes a single `datalens` MCP server (`backend/src/mcp_servers/`) over stdio and streamable-HTTP transports. Eight typed tools delegate to existing services without duplicating logic:

| Tool | Backing service | Purpose |
|---|---|---|
| `db_health` | Stage 5 `probe_admin_connection` | Connectivity probe (no credentials) |
| `list_tables` | Stage 5 `SchemaIntrospector` | Table catalog summary |
| `get_table_schema` | Stage 5 introspected `TableSchema` | Columns, PKs, FKs per table |
| `validate_sql` | Stage 5 `SQLValidator` | AST validation verdict; never executes |
| `execute_readonly_sql` | Stage 5 `execute_query` | Safe read-only execution only |
| `analyze_question` | Stage 7 Wave 1 analyzer | Schema-aware question understanding |
| `generate_sql` | Stage 7 pipeline | SQL generation + bounded correction; never executes |
| `search_knowledge` | Stage 6 `RetrieverService` | Hybrid/vector document retrieval with evidence metadata |

The Stage 5 SQL security boundary is preserved end-to-end: execution flows only through the AST validator, `READ ONLY` transactions, the `datalens_reader` role, and row/timeout caps. The server degrades gracefully — tools return structured `ServiceUnavailable` errors when PostgreSQL, the Text-to-SQL pipeline, or the retriever is not configured. (Chart-specification tools remain scheduled for Stage 10.)

**Stage 8 verification:** `backend/tests/test_mcp_servers.py` — 21 passed; Stage 5–7 + MCP regression suite — 342 passed, 1 skipped. Live MCP client handshake and live retrieval against `pgvector` remain unverified (all tests use injected mocks). A pre-existing collection issue in `backend/tests/test_app_hybrid_gate.py` (legacy `app` import, unrelated to Stage 8) is documented separately.

### F. Analytics & Visualization *(Implemented — Stages 10, 12)*
`backend/src/analytics/` provides deterministic post-execution analytics over verified SQL result sets:

- **Result analytics:** column type inference (numeric/categorical/temporal/boolean/text), numeric statistics, KPI extraction for single-row aggregates, trend direction, distribution summaries, and empty/truncated handling.
- **Result verification (warnings-only):** structural, column-relevance, top-N `ORDER BY`/`LIMIT`, aggregation-presence, `GROUP BY` grain, and truncation diagnostics — never blocks execution, never retries SQL.
- **ChartSpec contract:** Pydantic v2 `ChartSpec` (bar, line, pie, donut, scatter, histogram, kpi, table) with rule-based deterministic selection, field validation, and safe table fallback. The Stage 12 React workspace renders these specs with Recharts — the frontend never guesses chart types.
- **API:** `POST /api/datalens/query` returns status, SQL, rows, analytics, verification diagnostics, chart spec, and a deterministic answer summary. `POST /api/datalens/query/stream` (Stage 11) streams the same workflow over SSE with a sanitized 6-event contract (`query_started`, `stage`, `result_ready`, `completed`, `failed`, `heartbeat`), a UUID `request_id` on every event, ~15s heartbeats, a 300s overall timeout, and disconnect cancellation. TypeScript contracts live in `frontend/src/lib/datalens.ts`.
- **Frontend:** `frontend/src/datalens/` implements the analytics workspace (`/datalens`) — Powder Blue on Pure Black theme (scoped tokens, legacy theme untouched), NL query composer with live SSE stage progress, SQL inspector, results table, Recharts visualizations driven by `ChartSpec`, KPI/trend cards, verification warnings, and local query history. The legacy IntelliAsk pages remain at `/`.

### G. Evidence Grounding & Verification *(Partial Legacy Foundation; Full Verification Planned — Stages 5, 6, 9)*
- **SQL Safety & Validation:** Only a single read-only SQL statement (`SELECT` or safe `WITH ... SELECT`) is permitted. Validation uses **SQL parsing / AST-based analysis** (never keyword checks alone) to reject data-modifying CTEs, DDL/DML (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `GRANT`, `COPY`), and multi-statement payloads. Execution is further bounded by PostgreSQL read-only database permissions, read-only transactions, configurable row limits, and statement timeouts. Every LLM-generated correction is re-validated before execution.
- **Document Grounding:** Reusable citation formatting and evidence-sufficiency gating from the legacy codebase (`src/citation.py`) will be adapted to ground document-backed claims and abstain when evidence is insufficient.
- **Limitations:** Automated verification reduces unsupported claims and SQL errors, but does not guarantee perfect accuracy or completely eliminate LLM hallucinations.

---

## Architecture Overview *(Target Architecture — Planned)*

```mermaid
flowchart LR
    User(["User"]) --> Frontend["React + TypeScript Frontend<br/>(Vite, Tailwind, Recharts, TanStack Query)"]
    Frontend -->|REST + SSE| API["FastAPI Backend"]
    API --> Graph["LangGraph Agent Orchestration"]

    subgraph Tools_and_Data ["Tools, Retrieval & Storage"]
        Graph --> MCP["MCP Tool Servers<br/>(Official MCP Python SDK)"]
        Graph --> LLM["Modular LLM Interface<br/>(Ollama / External API)"]
        MCP --> SQLTools["AST SQL Validation &<br/>Read-Only Execution"]
        MCP --> ModernRAG["Modern RAG (Configs 2 & 3)<br/>(pgvector + BGE / BM25 + RRF)"]
        MCP --> BaselineRAG["Legacy Baseline (Config 1)<br/>(Independent FAISS + MiniLM + BM25)"]
        SQLTools --> PG[("PostgreSQL 16 + pgvector<br/>(Relational Data & Vectors)")]
        ModernRAG --> PG
        BaselineRAG --> FAISS[("Independent FAISS Index<br/>(No PostgreSQL Dependency)")]
    end

    Graph --> Verify["Result Verification &<br/>Evidence-Backed Response"]
    Verify -->|Structured Results, Charts & Evidence| API
```

For component-level design details, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Backend | FastAPI |
| Validation | Pydantic v2 |
| Agent framework | LangChain + LangGraph |
| Tool integration | Official MCP Python SDK |
| Database | PostgreSQL 16 |
| Vector database | pgvector |
| Dense embeddings | `BAAI/bge-small-en-v1.5` |
| Sparse retrieval | BM25 / `rank-bm25` |
| Legacy retrieval | FAISS + `all-MiniLM-L6-v2` |
| LLM runtime | Ollama initially |
| Frontend | React + TypeScript |
| Build tool | Vite |
| Styling | Tailwind CSS |
| Charts | Recharts |
| Server state | TanStack Query |
| Testing | pytest |
| Infrastructure | Docker Compose |
| CI | GitHub Actions |

---

## Repository Structure *(Stage 3 Complete)*

> [!NOTE]
> Stage 3 restructuring is complete: reusable backend code and tests live under `backend/`, `db/init/` is initialized, and the legacy `FAISS + all-MiniLM-L6-v2` baseline is preserved under `backend/src/baseline/`. Stages 4–8 are now implemented (`db/`, `backend/src/rag/`, `backend/src/agents/`, `backend/src/mcp_servers/`, `docker-compose.yml`, `evaluation/`); remaining features for Stages 9–13 (`graph/` workflows, chart specs, SSE endpoints, frontend, OrbitIQ) are scheduled for their respective stages.

```text
DataLens/
├── backend/
│   ├── src/
│   │   ├── api/
│   │   ├── agents/
│   │   ├── graph/
│   │   ├── rag/
│   │   ├── db/
│   │   ├── mcp_servers/
│   │   └── baseline/
│   └── tests/
├── frontend/
│   └── src/
├── db/
│   └── init/
├── evaluation/
├── docs/
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

---

## Datasets

- **Initial Structured Dataset — Chinook *(Completed — Stage 5)*:** DataLens uses the Chinook relational database (customers, invoices, invoice lines, tracks, albums, artists, genres, media types, playlists, and employees) for schema introspection, safe SQL execution, and Text-to-SQL benchmarking.
- **Second Structured Dataset — OrbitIQ *(Completed — Stage 13)*:** OrbitIQ is integrated as an independent second database (`orbitiq`) in the same PostgreSQL cluster — 56 organizations, 137 launch sites, and 4,323 real space-mission records (1957–2020) with a derived per-organization Mission Reliability Index (MRI) table. It validates schema generalization and multi-domain analytical workflows through a fully isolated configuration, corpus, retriever, and pipeline context.

### Multi-Database Operation *(Stage 13)*

DataLens runs **two independent analytical domains** in one deployment:

| Dataset key | Database | Domain | Tables |
|---|---|---|---|
| `chinook` (default) | `datalens` | Music store analytics | 11 Chinook tables |
| `orbitiq` | `orbitiq` | Space mission intelligence | organizations, launch_sites, missions, organization_mri |

- **Configuration:** per-dataset env vars — `CHINOOK_ADMIN_URL`/`CHINOOK_READER_URL` and `ORBITIQ_ADMIN_URL`/`ORBITIQ_READER_URL`, with `{PREFIX}_POSTGRES_*` component-var fallbacks and legacy unprefixed vars for Chinook backward compatibility (`backend/src/db/config.py`).
- **Engine isolation:** SQLAlchemy engines are pooled per `(role, DSN)` — an OrbitIQ config can never reuse the Chinook engine (`backend/src/db/engine.py`).
- **Routing:** `POST /api/datalens/query`, `POST /api/datalens/query/stream`, `GET /api/db/health|schema|query` accept an optional `database` field/param (default `chinook`); unknown identifiers return `400 UnknownDatabase`, unconfigured databases return `503`.
- **Retrieval isolation:** each dataset has its own corpus under `data/corpus/<dataset>/` and its own retriever; chunks are tagged `metadata.dataset` and `DatasetScopedRetriever` injects a hard `dataset` metadata filter so Chinook and OrbitIQ documents can never cross-contaminate.
- **Frontend:** the DataLens workspace includes a dataset selector (Chinook default); the selection is sent on every REST/SSE request, survives retry/question-edit, and is shown in query history and results.

---

## Evaluation Strategy *(Planned — Stages 6, 7, 13)*

DataLens will evaluate both retrieval and Text-to-SQL quality systematically:

- **30-Question Text-to-SQL Benchmark:** Measuring SQL execution correctness (valid, error-free read-only execution) and result-set correctness against gold reference queries.
- **Retrieval Benchmark Across Configurations 1, 2, and 3:** Measuring `Recall@k`, `Precision@k`, Mean Reciprocal Rank (`MRR`), `nDCG@k`, and query latency.
- **Error & Failure Analysis:** Categorizing schema-linking errors, SQL syntax/logic failures, retrieval misses, and abstention behavior.

| Benchmark Suite | Status | Key Metrics |
|---|---|---|
| Retrieval Comparison (Config 1 vs 2 vs 3) | `[Completed — Stage 6]` | Recall@k, Precision@k, MRR, nDCG@k, Latency |
| 30-Question Text-to-SQL (Chinook) | `[Completed — Stage 7]` | Execution Correctness, Result-Set Correctness |
| 20-Question Text-to-SQL (OrbitIQ) | `[Completed — Stage 13]` | Execution Correctness, Result-Set Correctness |
| Final Comparative Evaluation | `[See docs/EVALUATION.md]` | Task Success Rate, SQL Verification Recovery, Latency, Failure Categories |

---

## Preliminary Setup Guidance

> [!IMPORTANT]
> **Setup instructions will be finalised as the corresponding infrastructure and application stages are implemented.**

Planned prerequisites for the full DataLens stack:
- **Python:** 3.11+
- **Node.js:** 20+ (with `npm`) for the React/TypeScript frontend
- **Docker & Docker Compose:** For PostgreSQL 16 + `pgvector` and service orchestration (planned Stage 4)
- **Ollama:** Local LLM runtime running on `http://localhost:11434`

Planned example workflow (available once Stages 3–5 are implemented):
```bash
# Planned example — not yet active in the current repository layout
docker compose up -d postgres
ollama pull llama3.2:1b
```

---

## Project Roadmap (13 Stages)

| Stage | Title | Status |
|---|---|---|
| 1 | Git safeguards, backups and repository audit | Completed |
| 2 | README and project documentation | Completed (`c77316f`) |
| 3 | Repository restructuring | Completed |
| 4 | Docker infrastructure | Completed |
| 5 | PostgreSQL and safe SQL tools | Completed (Waves 1–5) |
| 6 | Retrieval engineering | Completed |
| 7 | Text-to-SQL and 30-question benchmark | Completed (Waves 1–7.1) |
| 8 | MCP integration | Completed |
| 9 | LangGraph workflow and verifier loop | Completed |
| 10 | Analytics and visualisation | Completed |
| 11 | FastAPI endpoints and SSE | Completed |
| 12 | React frontend | Completed |
| 13 | OrbitIQ integration, final evaluation, CI and deployment | Completed |

Detailed deliverables and acceptance criteria for every stage are tracked in [`docs/ROADMAP.md`](docs/ROADMAP.md).
