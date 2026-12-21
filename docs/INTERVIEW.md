# DataLens — Technical Interview Preparation

> Answers below describe **this codebase**, with file references — not generic
> textbook responses. Verify line numbers against the current tree before an
> interview if the code has moved.

---

## Agent orchestration

### Why LangGraph?
The workflow is a state machine with **conditional routing and bounded loops**,
not a linear chain: validation failure or semantic-verification errors must
route *back* to SQL generation with structured feedback, up to a cap. LangGraph
(`backend/src/graph/workflow.py`) gives typed `GraphState`, explicit nodes
(`analyze → retrieve → generate → validate → semantic_verify → execute →
verify_result → analyze_results → specify_chart → compose_answer → finalize`), and conditional
edges (`after_validate`, `after_semantic`, `after_execute`) that encode "never
execute unvalidated SQL" as a graph invariant rather than an `if` buried in a
handler. It also made the pipeline unit-testable node-by-node with mocked LLMs
(1,200+ backend tests).

### How does the correction loop work?
`generate` produces `{sql, explanation}`; `validate` runs `SQLValidator`
(SQLGlot AST); `semantic_verify` runs `verify_semantic_sql`. Any error appends
sanitized diagnostics (`sanitize_user_message` — no stack traces/DSNs) to
`GraphState` and routes back to `generate` with a correction prompt
(`prompts.py`). `LLMSettings.max_attempts` caps retries at 3; exhaustion
returns `semantic_failed`/`validation_failed` — it can never reach `execute`.
Every iteration re-validates from scratch; nothing is trusted from a prior
attempt.

### What happens when retrieval fails?
Retrieval is **best-effort evidence, not a hard dependency**. `retrieve` wraps
`retriever.search` in try/except — failures log and produce empty evidence;
the graph continues to SQL generation (`workflow.py`). `DatasetScopedRetriever`
falls back to an unfiltered search only when the dataset filter yields nothing
(legacy untagged chunks), and corpus loading failures in `_prime_bm25` degrade
to vector-only retrieval with a warning, never a crash
(`mcp_servers/context.py`).

## Retrieval & embeddings

### How does hybrid retrieval work?
`RetrieverService.search` (`rag/retriever.py`) runs two paths in parallel
conceptually: dense = `PgVectorStore.search` (pgvector `<=>` cosine distance
over HNSW, `rag/stores/pgvector_store.py`) and lexical = `BM25Retriever`
(rank-bm25 over content+tables+columns+doc_type+source). Both return ranked
lists; `reciprocal_rank_fusion` (`rag/rrf.py`, k=60) merges them as
`Σ 1/(k+rank)` per chunk. The same `doc_type`/`table_name`/`source` filters go
to both paths; `metadata_filter` is applied to lexical hits as an exact
post-filter so both sides agree on the candidate set.

### Why RRF?
Score scales are incomparable — cosine similarity ∈ [0,1] vs BM25 Okapi scores
unbounded. RRF fuses **ranks**, not scores, so no calibration is needed and a
strong signal in either retriever surfaces. k=60 is the standard smoothing
constant; it's a constructor parameter, so it's tunable per deployment.

### How does pgvector work here?
Chunks are embedded by `BGEProvider` (`rag/embeddings.py`, lazy model load,
384-d, query-side instruction prefix for queries only) and upserted by
`CorpusIndexer` into `rag_chunks` (`db/init/04_rag_pgvector_schema.sql`):
`vector(384)` column, HNSW index, `embedding_space` CHECK constraint
(`bge_small_384`), JSONB metadata GIN index. Search embeds the query with the
same provider and runs parameterized `ORDER BY embedding <=> :vec` — no string
interpolation. `embedding_space` tags prevent mixing incompatible 384-d
spaces (MiniLM vs BGE).

### Embedding-space compatibility?
Both `all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5` emit 384-d vectors but
live in incompatible latent spaces. `ensure_space_compatibility`
(`rag/embeddings.py`) is enforced at provider/store construction
(`rag/factory.py`, `rag/indexer.py`, `rag/retriever.py`) — a MiniLM provider
physically cannot be paired with a BGE store. The FAISS baseline
(`backend/src/baseline/`, `rag/stores/faiss_store.py`) is a fully separate
index with no PostgreSQL dependency, kept for A/B retrieval benchmarks.

## SQL safety

### How does AST validation work?
`SQLValidator` (`db/sql_validator.py`) parses with **SQLGlot**, never regex:
single `SELECT`/`WITH` statement only; CTEs checked for data-modifying
operations; function calls checked against an allowlist with an explicit
denylist (`pg_sleep`, `pg_read_file`, `pg_ls_dir`, `dblink`, …); schema/column/
table grounding against the introspected catalog; public-schema-only rule.
`exp.Case`/`exp.If`/`exp.And`/`exp.Or` are excluded from function classification
because SQLGlot models them as `exp.Func` subclasses — a real bug we hit and
fixed. `validate_result` returns structured outcomes used by both the pipeline
and the MCP `validate_sql` tool.

### How do you prevent destructive SQL?
Four independent layers: (1) AST validator rejects non-SELECT before any DB
call; (2) execution connects as `datalens_reader` — a role with SELECT-only
grants created by `db/init/00_reader_role.sh`/`02_reader_permissions.sql`;
(3) `SET TRANSACTION READ ONLY` + `SET LOCAL statement_timeout` inside
`execute_query` (`db/sql_executor.py`); (4) row cap `SQL_MAX_RESULT_ROWS`
with `truncated` flag. Live-verified: `DELETE FROM missions` →
`DestructiveStatementError` (HTTP 400) without touching data.

### How do you handle hallucinated columns?
Three layers: the validator's catalog grounding rejects unknown
columns/tables (`UnknownColumnError`/`UnknownTableError` → correctable);
`ungrouped_column` semantic check catches SELECT/GROUP BY mismatches that
Postgres would reject; `context_tables` scoping (`question_understanding.py`)
withholds low-relevance tables' column lists from the prompt so the model
can't see columns it might misuse — while keeping them available to the
validator for legitimate joins.

### How does multi-database isolation work?
`load_database_configs()` (`db/config.py`) builds one `PostgresConfig` per
dataset from `{DATASET}_ADMIN_URL`/`{DATASET}_READER_URL` or component vars.
`db/engine.py` pools engines keyed by `(role, DSN)` — OrbitIQ can never reuse
a Chinook connection. `datalens_router._resolve_database` validates the
`database` param against `DATASET_PROFILES` (unknown → 400, unconfigured →
503). Retrieval is isolated twice: physically separate databases *and*
`DatasetScopedRetriever` injecting `metadata.dataset` filters.
Live-verified: `missions` queried against `chinook` → `UnknownTableError`.

## Evaluation

### How do you evaluate Text-to-SQL accuracy?
`evaluation/run_text_to_sql_benchmark.py` runs the **real pipeline** (not
mocks) against live Postgres + Ollama: question understanding metrics
(supported-detection, table/column accuracy), generation/validation success,
correction-loop stats, execution success, and `compare_results` against
materialized `expected_result` ground truth (`text_to_sql_eval.py`,
`evaluation/metrics.py`). Datasets: 30 Chinook + 20 OrbitIQ cases with
`reference_sql` verified via `--emit-expected`. Failure categories are
explicit: result_mismatch, missing_column, incorrect_join,
dangerous_function_rejected, execution_failure, semantic_verification_failure.
Honesty policy in `docs/EVALUATION.md`: unmeasured metrics are labelled, not
invented.

### What are llama3.2's limitations here?
It's a ~3B local model at temperature 0: column-level linking and multi-table
join construction are its weak spots (benchmark: 40% Chinook / improving
OrbitIQ e2e vs 53% with qwen2.5:3b-instruct on identical code). No pinned
`seed` → run-to-run churn of a few cases. Latency ~45–65 s/query on CPU.
The architecture absorbs this: validation/semantic gates convert model
weakness into retries or honest failures rather than wrong answers.

## Operational

### How does readiness work?
`GET /api/readiness` (`api/main.py`) probes each *enabled* dataset's Postgres
via `probe_admin_connection` (pooled admin engine, 4 s budget, concurrent
`asyncio.gather`), probes Ollama `/api/tags` (3 s timeout), and reports the
legacy SQLite `papers_db` as informational only. The frontend
(`DLHeader.tsx`) requires **two consecutive** poll failures before showing
offline — single transient failures degrade to "retrying" instead of
flickering the status.

### How does SSE streaming work?
`POST /api/datalens/query/stream` emits a sanitized 6-event contract
(`query_started`, `stage`, `result_ready`, `completed`, `failed`,
`heartbeat`) with UUID `request_id`, ~15 s heartbeats, 300 s timeout, and
disconnect cancellation. The frontend `StageTimeline` renders live stage
progress; `useDatalensQuery`/`lib/datalens.ts` hold the typed contract.

### How would you scale this for enterprise databases?
Honest answer based on the current design: (1) the per-`(role,DSN)` engine
pool already isolates tenants — add N datasets via env config, no code
changes; (2) move Ollama behind a serving layer (vLLM/TGI) or API provider —
the `agents/llm` interface already abstracts the provider; (3) pgvector HNSW
handles millions of chunks — add partitioning by `metadata.dataset`;
(4) the graph is stateless per request — scale API replicas horizontally,
keep Postgres/pgvector as the shared store; (5) add authN/Z and per-tenant
rate limits at the FastAPI layer; (6) benchmark-driven model routing
(qwen for hard joins, llama for simple selects).
