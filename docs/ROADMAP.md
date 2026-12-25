# DataLens — Rebuild Roadmap (13 Stages)

> **Current Position:** Stages 1–13 Completed
> **Repository Strategy:** In-place transformation directly on `main` (existing IntelliAsk history preserved in Git; data/code/audit backups stored externally).

---

## Stage Overview

| Stage | Name | Status |
|---|---|---|
| 1 | Git safeguards, backups and repository audit | **Completed** |
| 2 | README and project documentation | **Completed** |
| 3 | Repository restructuring | **Completed** |
| 4 | Docker infrastructure | **Completed** |
| 5 | PostgreSQL and safe SQL tools | **Completed** |
| 6 | Retrieval engineering | **Completed** |
| 7 | Text-to-SQL and 30-question benchmark | **Completed** |
| 8 | MCP integration | **Completed** |
| 9 | LangGraph workflow and verifier loop | **Completed** |
| 10 | Analytics and visualisation | **Completed** |
| 11 | FastAPI endpoints and SSE | **Completed** |
| 12 | React frontend | **Completed** |
| 13 | OrbitIQ integration, final evaluation, CI and deployment | **Completed** |

---

## Detailed Stage Breakdown

### Stage 1 — Git Safeguards, Backups and Repository Audit
- **Status:** **Completed**
- **Deliverables:**
  - External IntelliAsk data & reports archive (`../intelliask-preservation-archive/`, 19 files, SHA-256 + SQLite integrity verified).
  - External uncommitted Week 5 source/test/doc backup + unified diff patch (`../intelliask-week5-uncommitted-backup/`, 14 files + patch verified).
  - Comprehensive repository audit and migration plan (`INTELLIASK_AUDIT.md`, archived externally in `../intelliask-preservation-archive/docs/`).
- **Acceptance Criteria:** Branch `main` untouched, zero files lost, all backups checksum-verified.

### Stage 2 — README and Project Documentation
- **Status:** **Completed** (`c77316f`)
- **Deliverables:**
  - [`README.md`](../README.md) rewritten for DataLens.
  - [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) updated for target DataLens architecture.
  - [`docs/ROADMAP.md`](ROADMAP.md) updated with all 13 stages.
- **Acceptance Criteria:** Accurate stack, clear separation of implemented vs planned capabilities, valid Mermaid diagram, zero application code changes.

### Stage 3 — Repository Restructuring
- **Status:** **Completed**
- **Deliverables:**
  - Target `backend/`, `db/init/`, `evaluation/`, `frontend/`, `docs/` structure created on `main`.
  - Reusable modules (`qa_engine.py`, `lexical_retriever.py`, `document_processor.py`, `citation.py`, `api/`, `extraction/`, `rag/`, `agents/`, core tests) relocated with updated `backend.src.*` imports.
  - Obsolete IntelliAsk-only files (`app.py`, `history.json`, matrix modules, scratch/screenshots, legacy docs) removed or archived externally.
  - Clean `.gitignore`, `pyproject.toml`, and `requirements.txt` updated.
- **Acceptance Criteria:** Preserved FAISS + MiniLM baseline, FastAPI startup, targeted backend tests, and frontend lint/test/build pass.

### Stage 4 — Docker Infrastructure
- **Status:** **Completed**
- **Deliverables:**
  - Minimal Docker service scaffolding in `docker-compose.yml` (PostgreSQL 16 + `pgvector` container, plus minimal backend/frontend service definitions to be populated in Stages 5–12 without implying unfinished application services are already implemented).
  - `.env.example` with non-secret defaults; `.gitignore` verified so `.env` files and secrets are never committed.
- **Acceptance Criteria:** `docker compose config` validates cleanly, PostgreSQL + `pgvector` starts and passes health checks, and `.env` / secrets remain excluded from Git.

### Stage 5 — PostgreSQL and Safe SQL Tools
- **Status:** **Completed** (Waves 1–5)
- **Deliverables:**
  - `db/init/` and `scripts/apply_db_scripts.sh` / `scripts/load_chinook_data.py` / `scripts/verify_chinook.py` provisioning `pgvector`, `datalens_reader`, and the 11-table **Chinook** dataset.
  - Read-only database role (`datalens_reader`) and explicit `SET TRANSACTION READ ONLY` + parameterized `statement_timeout` enforcement.
  - `backend/src/db/` connection manager, schema introspector (`SchemaIntrospector`), **SQLGlot AST-validated** read-only SQL validator (`SQLValidator`), safe executor (`execute_query`), and `/api/db/health`, `/api/db/schema`, `/api/db/query` endpoints (`backend/src/api/db_router.py`).
- **Acceptance Criteria:** Automated unit, Hypothesis property-based, and live `@pytest.mark.postgres` integration tests confirm AST validation rejects data-modifying CTEs, DDL/DML (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `GRANT`, `COPY`), and multi-statement payloads; PostgreSQL read-only role rejects writes; valid `SELECT` queries succeed against Chinook.

### Stage 6 — Retrieval Engineering
- **Status:** **Completed** (Waves 1–4)
- **Deliverables:**
  - `pgvector` + `BAAI/bge-small-en-v1.5` vector store (`backend/src/rag/`).
  - Modern hybrid retrieval (`pgvector + BAAI/bge-small-en-v1.5 + rank-bm25 + RRF`).
  - Selectable configuration parity across Config 1 (FAISS baseline), Config 2 (`pgvector`), and Config 3 (`pgvector` hybrid).
  - Retrieval comparison benchmark (Recall@k, Precision@k, MRR, nDCG@k, latency).
- **Acceptance Criteria:** All three configurations run reproducibly without mixing MiniLM and BGE vector spaces.

### Stage 7 — Text-to-SQL and 30-Question Benchmark
- **Status:** **Completed** (Waves 1–7.1)
- **Deliverables:**
  - Modular LLM provider interface (`backend/src/agents/llm/`) supporting Ollama initially and external API swap.
  - Schema-aware question understanding (Wave 1), LLM SQL generation (Wave 2), schema grounding/column+FK validation (Wave 3), bounded correction loop (Wave 4), 30-question Chinook benchmark with semantic result comparison (Wave 5), business-schema scoping and compound table matching (Wave 6), AST-based semantic verification for grain-multiplying joins (Wave 7).
  - Curated 30-question Chinook Text-to-SQL benchmark and evaluation runner (`evaluation/`).
- **Acceptance Criteria:** Reproducible execution-correctness and result-set-correctness metrics recorded with failure analysis. *(Met: Wave 5 baseline 14/30 end-to-end; Wave 6 controlled probe resolved 3/5 targeted failures; offline suites 282+ tests passing.)*

### Stage 8 — MCP Integration
- **Status:** **Completed**
- **Deliverables:**
  - Single `datalens` MCP server (`backend/src/mcp_servers/`) on the official MCP Python SDK v2 (`MCPServer`), stdio + streamable-HTTP transports, dependency-injected via `DataLensMCPContext`.
  - Eight typed tools delegating to existing services: `db_health`, `list_tables`, `get_table_schema`, `validate_sql`, `execute_readonly_sql` (Stage 5), `analyze_question`, `generate_sql` (Stage 7, never executes), `search_knowledge` (Stage 6 retrieval).
- **Acceptance Criteria:** Tools are discoverable and executable via MCP client/server protocol with Pydantic v2 validation. *(Met: `call_tool`/`list_tools` exercised in tests; live client handshake pending.)*

### Stage 9 — LangGraph Workflow and Verifier Loop
- **Status:** **Completed**
- **Deliverables:**
  - Stateful LangGraph workflow (`backend/src/graph/workflow.py`, `langgraph>=1.2,<2.0`) implementing `Question → Analysis → Retrieval → SQL Generation → Validation → Semantic Verification → Bounded Correction → Read-only Execution → Structured Response`.
  - Typed `GraphState`, conditional routing for abstention, validation failure, semantic failure, retry exhaustion, and execution failure; every corrected query re-validated by the existing `SQLValidator` and semantic verifier before the safe executor is reachable.
  - Mandatory AST SQL re-validation after every LLM correction, strict configurable max retries (`LLMSettings.max_attempts`, clamped ≤ 3), structured sanitized error feedback, and explicit abstention on unsupported questions.
- **Acceptance Criteria:** Graph tests verify re-validation before every retry, recovery from induced SQL errors within the retry cap, non-retry on legitimate empty results, and abstention on unsupported queries. *(Met offline: 14 workflow tests; live LLM/DB runs pending.)*

### Stage 10 — Analytics and Visualisation
- **Status:** **Completed**
- **Deliverables:**
  - `backend/src/analytics/` — deterministic result analytics (column type inference, numeric stats, KPI extraction, trend direction, distribution summaries, empty/truncated handling).
  - Warnings-only `ResultVerification` (structural, column relevance, top-N ORDER BY/LIMIT, aggregation presence, GROUP BY grain, truncation) — never blocks execution, never retries SQL.
  - Pydantic v2 `ChartSpec` contract (bar, line, pie, donut, scatter, histogram, kpi, table) with rule-based deterministic selection and spec validation + table fallback.
  - Three new LangGraph nodes (`verify_result` → `analyze_results` → `specify_chart`) between execution and finalize; response extended with analytics, verification, chart_spec, and deterministic answer_summary.
  - `POST /api/datalens/query` endpoint (`backend/src/api/datalens_router.py`) exposing the full workflow contract for Stage 11 SSE / Stage 12 frontend.
- **Acceptance Criteria:** Structured chart payloads validate against Pydantic v2 schemas and match actual query outputs. *(Met offline: 41 Stage 10 tests; live rendering pending Stage 12.)*

### Stage 11 — FastAPI Endpoints and SSE
- **Status:** **Completed**
- **Deliverables:**
  - `POST /api/datalens/query/stream` — SSE streaming over the compiled LangGraph workflow via `astream(stream_mode="updates")` with a curated 6-event contract (`query_started`, `stage`, `result_ready`, `completed`, `failed`, `heartbeat`), UUID request IDs, ~15s heartbeats, 300s overall timeout, disconnect cancellation, and `asyncio.Lock`-guarded lazy initialization.
  - `POST /api/datalens/query` retained unchanged (backward compatible).
  - TypeScript contracts frozen in `frontend/src/lib/datalens.ts` for Stage 12.
- **Acceptance Criteria:** All REST and SSE endpoints pass integration tests with mocked LLM/DB fixtures and live readiness probes. *(Met offline: 12 SSE tests + full regression; live probes pending deployment.)*

### Stage 12 — React Frontend
- **Status:** **Completed**
- **Deliverables:**
  - DataLens analytics workspace (`frontend/src/datalens/`) with the approved Powder Blue on Pure Black design system (scoped `.dl-root` tokens — legacy IntelliAsk theme untouched).
  - Sidebar shell (New Query, Workspace, Query History, Datasets, MCP Tools, Settings), header with live backend health, NL query composer with run/stop controls.
  - SSE integration via `POST /api/datalens/query/stream` — all six event types, AbortController cancellation, live stage timeline, request IDs.
  - Results: SQL inspector, formatted table, Recharts visualizations driven by backend `ChartSpec` (bar/line/pie/donut/scatter/histogram), KPI cards, trend summaries, warnings-only verification panel.
  - TypeScript contracts (`frontend/src/lib/datalens.ts`) and local query history (localStorage).
- **Acceptance Criteria:** Frontend lint, typecheck, unit tests, and production build pass; all DataLens views render cleanly. *(Met: tsc clean, oxlint clean, 62 tests pass, vite build OK; live backend SSE smoke test pending deployment.)*

### Stage 13 — OrbitIQ Integration, Final Evaluation, CI and Deployment
- **Status:** **Completed**
- **Deliverables:**
  - **OrbitIQ** second relational database (`orbitiq`) in the same PostgreSQL cluster — star schema (`organizations`, `launch_sites`, `missions`, derived `organization_mri`), 56 orgs / 137 sites / 4,323 real mission records (1957–2020) loaded from the OrbitIQ project's cleaned CSV.
  - Multi-database foundation: per-dataset `PostgresConfig` (`CHINOOK_*`/`ORBITIQ_*` env families with legacy fallback), per-`(role, DSN)` engine registry, independent `SchemaIntrospector`s, per-dataset pipeline contexts, and `database` routing on REST + SSE endpoints (default `chinook`, unknown → 400, unconfigured → 503).
  - Independent OrbitIQ retrieval corpus (`data/corpus/orbitiq/`) with dataset-tagged chunks and `DatasetScopedRetriever` isolation; Chinook corpus validation unchanged.
  - Dataset-scoped question-understanding vocabularies (no cross-dataset metric leakage).
  - Frontend dataset selector (Chinook default) wired through REST/SSE, retry, question editing, and query history.
  - 20-question OrbitIQ Text-to-SQL benchmark (`evaluation/datasets/orbitiq_benchmark.json`) with executed ground truth; benchmark harness generalized per dataset.
  - GitHub Actions CI (`.github/workflows/ci.yml`): backend pytest + frontend tsc/lint/test/build, no secrets or Ollama required.
  - Docker Compose: OrbitIQ init scripts (`db/init/05_orbitiq_setup.sh` + `db/init/orbitiq/`), `orbitiq-loader` one-shot service, reader permissions for both databases.
  - `docs/EVALUATION.md` with measured benchmark results.
- **Acceptance Criteria:** Chinook remains fully functional; OrbitIQ isolated end-to-end; CI configured; deployment verified; documentation reflects measured results only.

### Stage 14 — Query Reliability & UI Fixes
- **Status:** **Completed** (`787ee7f`)
- **Deliverables:**
  - System-health model: `/api/readiness` probes each configured Postgres dataset via pooled `probe_admin_connection` (4s budget, concurrent); legacy SQLite demoted to informational; frontend offline hysteresis (≥2 consecutive failures) in `DLHeader.tsx`.
  - Semantic verifier hardening: unused-join warning restricted to genuine JOIN targets; new correctable errors `ungrouped_column` (GROUP BY/PK-aware), `extreme_value_subquery`, `missing_order_by`, `nested_aggregate` (query-scope-aware), grain-multiplying join escalation; `context_tables` prompt scoping (≥30% relevance cutoff, bridges kept).
  - Analyzer fixes: superlatives no longer imply aggregation; temporal-series phrasing ("by decade", "per year", "over time") implies COUNT+GROUP BY+ORDER BY.
  - SQL validator: `exp.Case`/`exp.If` excluded from the function allowlist.
  - KPI visualization: empty chart frame suppressed for `kpi` ChartSpecs.
  - 42 regression tests (`backend/tests/test_stage14_issue_fixes.py`); all six reported issues verified end-to-end.
- **Acceptance Criteria:** All six screenshot-reported issues fixed and verified; 1,135 backend tests pass; frontend tsc/lint/62 tests/build clean.

### Stage 15 — Portfolio Readiness & Technical Proof
- **Status:** **Completed**
- **Deliverables:**
  - Live MCP verification over real stdio protocol (handshake `datalens 8.0.0`, tool discovery, all 8 tools + negative cases).
  - OrbitIQ pgvector corpus indexed (29 chunks, `bge_small_384`); live hybrid retrieval verified for both datasets incl. dataset isolation.
  - Runtime BM25 priming fix (`_prime_bm25` in `mcp_servers/context.py`) + `data/corpus/` added to backend image & `.dockerignore` negation — verified live (`chinook`: 43 chunks, `orbitiq`: 29 chunks, RRF-fused results).
  - Fresh Stage-15 benchmarks under Stage-14 code (`llama3.2:latest`): Chinook 30q → **12/30 (40.0%)** end-to-end, 96.6% execution success; OrbitIQ 20q → **3/20 (15.0%)** end-to-end, 90.0% execution success.
  - README rewrite, as-built `docs/ARCHITECTURE.md`, `docs/DEMO.md`, `docs/INTERVIEW.md`.
- **Acceptance Criteria:** Measured (not assumed) verification of MCP, retrieval, and benchmarks; documentation reflects only verified behavior.

### Stage 16 — Retrieval-Grounded Intelligence and Evaluation
- **Status:** Complete (finalization audit passed — `docs/STAGE16_FINALIZATION_AUDIT.md`)
- **Deliverables:**
  - `agents/text_to_sql/evidence_context.py` — rank-based evidence selection (top-K, per-doc diversity, char budgets, rank-1 preservation, untrusted labelling); injected into generation + correction prompts; empty evidence preserves the Stage 15 prompt byte-for-byte.
  - `agents/answer/` — `AnswerComposer` (atomic numerical/documental claims with E-id citations) + `verify_answer` (deterministic verification: figures vs execution results, document claims vs cited chunk lexical support; unsupported claims omitted; explicit uncertainty).
  - `compose_answer` LangGraph node + `verified_answer` API/frontend surface; `DATALENS_ANSWER_COMPOSITION` / `DATALENS_EVIDENCE_INJECTION` ablation flags.
  - `evaluation/run_stage16_eval.py` + `orbitiq_retrieval_benchmark.json` (14 graded queries) — retrieval Recall@K/MRR/nDCG, dataset isolation, routing accuracy, claim grounding, 3-way graph ablation.
  - Security regression suite `test_stage16_security.py` (injection, cross-dataset leakage, unsupported claims, safety controls intact).
- **Results:** retrieval isolation 100% both datasets; graph ablation (150 runs) — OrbitIQ completion 40%→85–90%, matches 2→6; Chinook completion 83%→90%, matches 11→14; verified-answer claim grounding 0.824. Artifacts: `evaluation/results/stage16_final*/`, `docs/EVALUATION.md` §11.
- **Pending:** optional stronger-model comparison (qwen2.5:7b-instruct recommended) — not downloaded.

### Stage 17 — Evaluation Rigor & Accuracy Improvement
- **Phase 17.1 — Reproducible evaluation:** Complete (2 independent repetitions authorized and executed; a third was not approved)
  - `--rep-index` rotation offset + `evaluation/repro_metrics.py` + `evaluation/analyze_stage17_repro.py` + `backend/tests/test_stage17_repro.py` (19 tests).
  - 300 new executions (`stage17_rep1_retry`, `stage17_rep2_retry`) + original Stage 16 run as third observation; artifacts in `evaluation/results/stage17_*/`.
  - Finding: Stage 16 retrieval improvement replicated on both datasets in all runs; OrbitIQ retrieval/verified per-case outcomes identical across reps; A→B paired match delta positive in every run (+3..+5 Chinook, +4..+5 OrbitIQ). n=2 formal CIs are wide — indicative only.
  - Interrupted first attempt preserved at `/tmp/stage17_rep1*` (excluded from statistics).
- **Phase 17.2 — Semantic evidence verification:** Implemented (flag `DATALENS_SEMANTIC_VERIFICATION`, default off)
  - `agents/answer/semantic_verifier.py` — four-way verdicts (SUPPORTED/CONTRADICTED/INSUFFICIENT/UNRESOLVABLE), batched LLM evaluator, strict fail-closed parsing, evidence budgets; lexical overlap demoted to diagnostics; numerical verification unchanged.
  - Labelled benchmark (76 cases) + runner; measured: FAR 0.556→0.067 vs lexical baseline, supported recall 0.542, 24/69 parse-fail UNRESOLVABLE on llama3.2 — not yet default-on. Artifacts: `evaluation/results/stage17_semantic_eval_final/`; `docs/EVALUATION.md` §13.
- **Pending:** Phase 17.3+ SQL-accuracy improvements (not started).
