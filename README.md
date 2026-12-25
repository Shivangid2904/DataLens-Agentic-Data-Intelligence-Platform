# DataLens — Agentic Data Intelligence Platform

**Ask natural-language questions over relational databases and get verified SQL, results, charts, and evidence — safely.**

DataLens is a full-stack agentic analytics platform: a React workspace talks to a FastAPI backend that orchestrates a LangGraph workflow — question analysis → hybrid retrieval → evidence-grounded SQL generation → AST validation → semantic verification → bounded self-correction → read-only execution → analytics & visualization → **claim-level answer verification**. It runs against **two independent PostgreSQL databases** (a Chinook music store and an OrbitIQ space-mission dataset) with per-dataset isolation, an MCP tool server, and a reproducible evaluation harness.

> **Demo:** *(recording in progress — see `docs/DEMO.md` for the script and checklist)*

---

## Key Capabilities

- **Natural-language analytics** — "Which genre generated the most revenue?", "How did launch activity change by decade?" → verified SQL + results + chart + explanation.
- **Two isolated datasets** — Chinook (music store, 11 tables) and OrbitIQ (space missions, 4 tables + derived MRI metrics) behind one UI with a dataset selector.
- **Hybrid RAG** — PostgreSQL `pgvector` + `BAAI/bge-small-en-v1.5` dense retrieval fused with BM25 lexical search via Reciprocal Rank Fusion; per-dataset corpora with hard metadata filtering.
- **Defense-in-depth SQL safety** — SQLGlot AST validation, read-only transactions, a SELECT-only `datalens_reader` role, row caps, statement timeouts, dangerous-function denylist, and re-validation after every LLM correction.
- **Self-correcting generation** — bounded retry loop (≤3 attempts) fed sanitized diagnostics; semantic verifier catches ungrouped columns, grain-multiplying joins, missing ORDER BY, nested aggregates, and ranked-list subquery anti-patterns.
- **Real-time UX** — SSE streaming of workflow stages, Recharts visualizations driven by a typed `ChartSpec`, KPI cards, verification warnings, query history.
- **MCP server** — 8 typed tools (schema inspection, validated SQL execution, Text-to-SQL, knowledge search) over the official MCP Python SDK.
- **Measurable quality** — 50-case Text-to-SQL benchmark suite (30 Chinook + 20 OrbitIQ) with materialized ground truth and published failure analysis.
- **Evidence-grounded answers (Stage 16)** — retrieved corpus chunks are injected into generation/correction prompts as labelled untrusted data; a composer then decomposes the answer into atomic claims that are deterministically verified — numerical claims against SQL results, document claims against cited evidence. Unsupported claims are omitted; insufficient evidence yields an explicit uncertainty response.
- **Evidence Inspection UI (Stage 18.5)** — every query exposes its internals: executed SQL with syntax highlighting and copy, retrieved evidence chunks with scores/metadata, execution stats, verification diagnostics, per-attempt history, and an SSE-event timeline.
- **Pluggable LLM providers (Stage 17.5)** — Ollama (default, offline-capable) or Groq (`openai/gpt-oss-120b`) selected by `LLM_PROVIDER`, with per-call fallback to Ollama on recoverable Groq errors.
- **Request observability (Stage 18.3)** — `X-Request-ID` propagation across REST responses, SSE envelopes, and structured request logs; shared 300 s REST/SSE query deadline (Stage 18.2).

## Architecture

```mermaid
flowchart LR
    User(["User"]) --> FE["React + TypeScript<br/>Vite · Tailwind · Recharts"]
    FE -->|"REST + SSE"| API["FastAPI"]
    API --> LG["LangGraph Workflow<br/>analyze → retrieve → generate →<br/>validate → semantic_verify →<br/>correct ⇄ → execute → verify → chart →<br/>compose → verify-answer"]
    LG --> MCP["MCP Server (stdio)<br/>8 typed tools"]
    LG --> LLM["LLM provider<br/>Ollama (default) · Groq (optional)"]
    LG --> PG[("PostgreSQL 16 + pgvector<br/>datalens · orbitiq")]
    MCP --> PG
```

Component details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

## How DataLens Works

1. **Analyze** — a deterministic, LLM-free analyzer scores tables/columns against the question, detects operations (aggregation, grouping, ordering, temporal series), and decides whether the question is supported. Ambiguous questions abstain before any LLM call.
2. **Retrieve** — the dataset-scoped retriever runs dense (pgvector + BGE embeddings) and lexical (BM25) searches, fuses them with RRF, and returns evidence chunks tagged to the dataset. A budgeted selector picks the top evidence (rank-ordered, per-document diversity cap, character budget) and renders it as a labelled *untrusted data* block.
3. **Generate** — the LLM produces a single PostgreSQL `SELECT` from the schema context (high-confidence tables only) plus the evidence block — schema examples and glossary definitions that ground table/column choices. Empty evidence produces the byte-identical Stage 15 prompt.
4. **Validate** — SQLGlot AST validation rejects non-SELECT statements, dangerous functions, unknown tables/columns, and unsafe patterns — never keyword matching.
5. **Semantic verify** — question-scoped checks catch invalid GROUP BY usage, unnecessary grain-multiplying joins, missing ORDER BY, nested aggregates, and extreme-value subqueries that can't return ranked lists.
6. **Correct (bounded)** — sanitized diagnostics feed back to the LLM, max 3 attempts; every retry re-validates.
7. **Execute** — only through the safe executor: `READ ONLY` transaction, `datalens_reader` role, row cap, statement timeout.
8. **Verify & visualize** — result diagnostics (warnings only), deterministic analytics, rule-based `ChartSpec` → Recharts/KPI cards, and a grounded answer summary.
9. **Compose & verify the answer (Stage 16)** — the composer emits atomic claims (numerical / documental with evidence citations); the verifier checks every figure against execution results and every document claim against the cited chunk's content. Only supported claims reach the user; the rest are reported as unverified or trigger an explicit uncertainty response. Disable with `DATALENS_ANSWER_COMPOSITION=0`; disable evidence injection with `DATALENS_EVIDENCE_INJECTION=0`.

## Multi-Database Support

| Dataset | Database | Domain | Tables |
|---|---|---|---|
| `chinook` (default) | `datalens` | Music store analytics | artist, album, track, genre, invoice, customer, … (11) |
| `orbitiq` | `orbitiq` | Space mission intelligence | organizations, launch_sites, missions, organization_mri |

Isolation is structural: separate databases, separate engine pools per `(role, DSN)`, per-dataset corpora and retrievers, and a `metadata.dataset` filter injected on every search. Unknown dataset → `400`; unconfigured → `503`.

## Security Model

- **AST validation, not keyword checks** — `backend/src/db/sql_validator.py` parses with SQLGlot and enforces a function allowlist/denylist (`pg_sleep`, `pg_read_file`, …), single-statement SELECT/WITH only, schema grounding.
- **Read-only by role *and* transaction** — queries run as `datalens_reader` (SELECT-only grants) inside `READ ONLY` transactions with `statement_timeout`.
- **Bounded results** — `SQL_MAX_RESULT_ROWS` cap with explicit `truncated` flag.
- **Re-validation loop** — LLM corrections are re-validated before every execution attempt.
- **Dataset routing** — the `database` parameter selects a per-dataset `PostgresConfig`; engines are pooled per DSN so datasets cannot share connections.
- **No credential exposure** — env-only config, masked DSNs in logs, sanitized error messages, `.env` git-ignored.

Full control-by-control references: [`docs/ARCHITECTURE.md` §11](docs/ARCHITECTURE.md).

## Technology Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI, Pydantic v2, LangGraph |
| LLM | Ollama (`llama3.2:latest` default; `qwen2.5:3b-instruct` for comparison runs) or Groq `openai/gpt-oss-120b` via `LLM_PROVIDER=groq` with automatic Ollama fallback |
| Database | PostgreSQL 16 + pgvector (HNSW) |
| Embeddings | BAAI/bge-small-en-v1.5 (384-d); all-MiniLM-L6-v2 for the FAISS baseline |
| Lexical search | rank-bm25 + Reciprocal Rank Fusion (k=60) |
| Tool protocol | MCP Python SDK (`mcp>=2.2,<3`) — stdio transport, 8 tools |
| Frontend | React 18, TypeScript, Vite, Tailwind CSS, Recharts, TanStack Query |
| Testing | pytest (backend), node:test (frontend) |
| Infra | Docker Compose, GitHub Actions CI |

## Benchmark Results

Text-to-SQL benchmark: 50 questions (30 Chinook + 20 OrbitIQ) with materialized ground truth, run end-to-end through the live pipeline against local Ollama.

| Run | Model | End-to-end success | Execution success (validated SQL) | Avg latency |
|---|---|---|---|---|
| Chinook — Stage 15 (current) | llama3.2:latest | **12/30 (40%)** | 96.6% | ~47 s |
| Chinook — Stage 13 | llama3.2:latest | 9/30 (30%) | 95.8% | ~64 s |
| Chinook — Stage 13 controlled | qwen2.5:3b-instruct | 16/30 (53%) | 100% | ~45 s |
| OrbitIQ — Stage 15 (current) | llama3.2:latest | **3/20 (15%)** | 90.0% | ~60 s |
| OrbitIQ — Stage 13 | llama3.2:latest | 3/20 (15%) | 81.8% | ~53 s |

Takeaway: pipeline mechanics (routing, validation, execution, isolation) are verified independently of model quality — generation success improved from 80% → 96% after the Stage 14 fixes, and a stronger local model roughly doubles end-to-end accuracy. Full methodology, per-category breakdowns, and failure analysis: [`docs/EVALUATION.md`](docs/EVALUATION.md).

### Stage 16 — retrieval-grounded ablation (graph harness)

Controlled A/B/C comparison through the compiled LangGraph workflow: same 50 questions, same model (`llama3.2:latest`), identical generation settings, one untimed warm-up per dataset, per-case rotated execution order. A = Stage 15 prompts + no composer; B = retrieved evidence injected into prompts; C = B + verified-answer composer.

| Dataset | Configuration | Completion | Exact-result matches | Median latency |
|---|---|---|---|---|
| Chinook | A — Baseline | 25/30 | 11/25 | 16.5 s |
| Chinook | B — Retrieval | 27/30 | 14/27 | 31.5 s |
| Chinook | C — Verified | 26/30 | 14/26 | 74.0 s |
| OrbitIQ | A — Baseline | 8/20 | 2/8 | 45.9 s |
| OrbitIQ | B — Retrieval | 17/20 | 6/17 | 27.2 s |
| OrbitIQ | C — Verified | 18/20 | 6/18 | 107.8 s |

- **Completion** = queries reaching `status=completed`; **exact-result match** = strict ordered comparison against materialized ground truth, measured among completed queries only (denominators shown).
- The Stage 15 rows above come from a different **direct-pipeline** harness and are not denominator-comparable with this graph-harness table.

Evidence injection improved OrbitIQ query completion from 40% to 85%, while exact-result matches increased from 2/20 to 6/20 in the single-run benchmark. Across both datasets, exact-result matches increased from 13/50 (26%) in configuration A to 20/50 (40%) in configuration B.

*Caveat: single run per configuration; llama3.2 is nondeterministic — treat the measured improvement cautiously until repeated-run evaluation is completed. Completion is not SQL accuracy.*

### Stage 17.5 — Groq provider comparison (retrieval config, 50 questions)

Single bounded run, `openai/gpt-oss-120b` on GroqCloud, same prompts/scoring as the Stage 16 retrieval configuration:

| Metric | Groq gpt-oss-120b | Ollama (Stage 16 / Stage 17 mean) |
|---|---|---|
| Exact-result matches | **31/50 (62%)** — Chinook 23/30, OrbitIQ 8/20 | 20/50 (40%) / ~41.3% |
| Completion | 49/50 (98%) | 44/50 / ~47/50 |
| Median / p95 latency | **2.8 s / 38.3 s** | ~25–34 s / ~86–97 s |
| Provider calls | 43 Groq, 6 Ollama-fallback (HTTP 429), 1 failed generation | all Ollama |

Single run — directional, not statistically conclusive. Recommendation recorded: Groq primary + Ollama fallback for hosted deployments; Ollama remains the default. Full report: [`docs/STAGE17_5_GROQ_COMPARISON.md`](docs/STAGE17_5_GROQ_COMPARISON.md).

## Stage 18 — Product Hardening & Verification

- **18.2 API reliability** — REST `/api/datalens/query` now enforces the same 300 s deadline as the SSE stream (HTTP 504, sanitized); `retry_stop_reason` surfaced in responses.
- **18.3 Observability** — request-ID middleware (`X-Request-ID` header ↔ `request.state` ↔ response body ↔ SSE envelopes ↔ structured `datalens.request` logs); no bodies or secrets logged.
- **18.5 Evidence Inspection UI** — tabbed panel (SQL / Evidence / Execution / Verification / Timeline) rendering only real backend payloads; dependency-free SQL highlighting; live `result_ready` updates.
- **18.6 E2E verification** — 7 live queries across both datasets and both API surfaces; controlled DB-cancellation tests confirmed clean `CancelledError` propagation, transaction rollback, and connection-pool health under repeated timeouts.

Verification totals: backend **1,352 passed / 38 skipped** (pre-existing `test_app_hybrid_gate.py` collection error excluded — see Testing), frontend **62 tests + lint + production build** all passing.

## Installation & Setup

Prerequisites: Docker + Docker Compose, Python 3.11+, Node.js 20+, [Ollama](https://ollama.com) with `llama3.2` pulled.

```bash
# 1. Configure environment
cp .env.example .env          # set POSTGRES_* / *_READER_* passwords, OLLAMA_URL

# 2. Start the stack (Postgres+pgvector, backend, frontend, one-shot loaders)
docker compose up -d --build

# 3. Wait for health, then open the app
docker compose ps            # all services healthy
# Frontend: http://localhost:5173/datalens   (DataLens workspace)
# Backend:  http://localhost:8001/docs       (Swagger UI)
```

The compose stack auto-loads Chinook (`datalens` DB) and OrbitIQ (`orbitiq` DB) on fresh volumes, enables pgvector, applies `rag_chunks`, and creates the read-only `datalens_reader` role. To index retrieval corpora into pgvector, run the Stage 6 indexer (`backend/src/rag/indexer.py`) per dataset — see `evaluation/run_pgvector_benchmark.py` for a reference invocation.

### Environment variables

See `.env.example` for the full annotated list. Key settings:

| Variable | Required | Purpose |
|---|---|---|
| `POSTGRES_*`, `*_READER_*` | Yes (compose) | Database credentials; reader role is SELECT-only |
| `OLLAMA_URL`, `OLLAMA_MODEL` | For Ollama | Local LLM endpoint and model (default `llama3.2`) |
| `LLM_PROVIDER` | No | `ollama` (default) or `groq` |
| `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_BASE_URL` | If `LLM_PROVIDER=groq` | Hosted provider credentials — **secret; never commit** |
| `SQL_LLM_TIMEOUT_SECONDS`, `SQL_LLM_MAX_ATTEMPTS` | No | LLM call timeout / correction attempts |
| `SQL_QUERY_TIMEOUT_SECONDS`, `SQL_MAX_RESULT_ROWS` | No | DB statement timeout / result cap |
| `DATALENS_ANSWER_COMPOSITION`, `DATALENS_EVIDENCE_INJECTION` | No | Stage 16 feature toggles (`0` disables) |
| `VITE_API_PROXY_TARGET` | Docker only | Frontend dev-server API proxy target |

## Example Questions

**Chinook**
- `List the longest tracks` → `SELECT name, milliseconds FROM track ORDER BY milliseconds DESC LIMIT 10`
- `Show total revenue by country` → `GROUP BY billingcountry, SUM(total)`
- `Which genre has the most tracks?`

**OrbitIQ**
- `How many missions are recorded?` → `SELECT COUNT(*) FROM missions` (4,323)
- `How did launch activity change by decade?` → `GROUP BY launch_decade ORDER BY launch_decade` — 1950s→2020s, chronological
- `Which organization has the highest MRI?` → RVSN USSR, 0.9136
- `Which organization has launched the most missions?` → RVSN USSR, 1,777

## Testing

```bash
# Backend (1,352 tests; test_app_hybrid_gate.py excluded — pre-existing
# collection error: it imports a non-existent `app` module)
TESTING=true pytest backend/tests --ignore backend/tests/test_app_hybrid_gate.py

# Frontend
cd frontend
npx tsc -b && npx oxlint && npm test && npm run build

# Offline dataset validation (no DB/LLM needed)
python evaluation/run_text_to_sql_benchmark.py --validate-only
python evaluation/run_text_to_sql_benchmark.py --dataset evaluation/datasets/orbitiq_benchmark.json --validate-only
```

## Documentation

| Doc | Contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | As-built component map, query flow, retrieval, MCP, security controls |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | Benchmark methodology, measured results, failure analysis |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Stage-by-stage delivery history |
| [`docs/DEMO.md`](docs/DEMO.md) | 60–90 s demo script + recording checklist |
| [`docs/INTERVIEW.md`](docs/INTERVIEW.md) | Technical interview preparation grounded in the code |
| [`docs/STAGE17_5_GROQ_COMPARISON.md`](docs/STAGE17_5_GROQ_COMPARISON.md) | Groq vs Ollama benchmark report |
| [`docs/STAGE17_5_ORBITIQ_FAILURE_ANALYSIS.md`](docs/STAGE17_5_ORBITIQ_FAILURE_ANALYSIS.md) | Post-benchmark failure analysis |

## Limitations

- **Model-bounded accuracy** — local 3B-class models achieve 15–53% end-to-end on the benchmarks; Groq `gpt-oss-120b` reached 62% exact-match in a single run. Pipeline safety/validation rates are much higher. A stronger model is the single biggest lever.
- **Local Ollama latency** — CPU inference measured 64–282 s per query in Stage 18.6 live E2E tests, close to the shared 300 s REST/SSE deadline; hosted Groq is ~10× faster (median 2.8 s).
- **OrbitIQ join quality** — complex OrbitIQ questions can produce invalid joins on the local model; validation/execution safeguards catch them safely, but the question fails rather than self-corrects (execution-stage failures have no automatic retry — open decision).
- **Zero-child-row semantics** — INNER JOIN excludes parent entities with no child rows (e.g. 71 Chinook artists without albums); a LEFT JOIN preference is an open decision pending explicit evaluation.
- **MCP transport is stdio only** — no HTTP transport; MCP tools serve the default (Chinook) dataset context.
- **Retrieval grounding is lexical, not entailment** — document claims are verified by citation resolution + vocabulary overlap with the cited chunk, not full semantic entailment; numerical claims verify exact/near figures only.
- **No pinned LLM seed** — benchmark runs exhibit a few cases of run-to-run churn.
- **Single-node deployment** — Docker Compose dev topology; no horizontal scaling, auth, or multi-tenancy. Cloud deployment architecture was designed (Stage 18.1) but not yet implemented.

## License

No `LICENSE` file is present in this repository — all rights reserved. Contact the author for licensing terms.

## Future Improvements

- Stronger/pluggable LLM provider (the `agents/llm` interface already abstracts Ollama) — e.g. a 7B-class local model for the CPU-only target.
- Propositional entailment for document claims (current check is lexical grounding).
- MCP streamable-HTTP transport + per-dataset MCP contexts.
- Query-result caching and async benchmark scheduling.
- Expanded benchmark: more datasets, SQL-equivalence metrics beyond strict comparison.
