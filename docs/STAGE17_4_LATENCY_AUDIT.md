# Stage 17.4 — Latency and Workflow Audit

Measurement-first audit of the DataLens query workflow. **No source,
prompt, model, dataset, or benchmark changes were made.** All numbers
below come from either (a) the Stage 17.3 diagnostic artifacts
(`evaluation/results/stage17_3_targeted_*/`, 18 invocations per run,
`llama3.2:latest`, temp 0.0, max_attempts=3, strict comparison) or
(b) one-off read-only micro-benchmarks run inside the backend container
against the live Chinook context (`/tmp/stage17_4_bench.py`, single
process, warm caches).

## 1. Workflow structure (as built)

`build_datalens_graph` (`backend/src/graph/workflow.py`) compiles:

```
analyze → retrieve → generate → validate → semantic_verify
                                              │            │
                                              ▼            ▼
                                          (errors)      execute → verify_result
                                              │            → analyze_results
                                              └──→ generate    → specify_chart
                                                   (retry)    → compose_answer
                                                                 → finalize
```

- `generate`/`validate`/`semantic_verify` form the retry loop, bounded by
  `max_attempts=3` and `is_retryable_validation_error`.
- `compose_answer` runs only in the `verified` ablation (answer composer
  enabled) and only after `completed`.
- Dataset context (schema introspection, retriever, pipeline) is built
  once per dataset and cached on `app.state`
  (`backend/src/api/datalens_router.py` `_get_context`); it is **not**
  rebuilt per query.

## 2. Stage-level cost model (measured)

Micro-benchmark, Chinook dataset, warm process (seconds):

| Stage | Node(s) | Measured cost | Notes |
|---|---|---:|---|
| Question understanding | `analyze` | ~0.001–0.005 s | pure CPU regex/scoring; `retriever=None` in production pipeline, so no hidden search |
| Schema-context build | inside `analyze` | ~0.0002 s | string render only |
| Evidence retrieval | `retrieve` | ~0.023–0.025 s warm; **17.7 s cold once per process** | dense embed + BM25 + RRF via `DatasetScopedRetriever`; first call pays embedding-provider init |
| Evidence hygiene filter | inside `retrieve` | <1 ms | regex over ≤5 items |
| SQL generation | `generate` (per attempt) | **~25–45 s per call, median ~29 s** | synchronous `requests` call to Ollama `llama3.2`; dominant cost by ~3 orders of magnitude. Duration derived from single-attempt invocations in r1 artifacts (n=8, 24.4–42.1 s); a separate bench sample measured 40.0 s — see §9 reconciliation |
| SQL validation | `validate` | ~0.022 s | sqlglot parse; focused validator rebuilt per attempt (cheap) |
| Semantic verification | `semantic_verify` | ~0.001 s | sqlglot AST checks |
| SQL execution | `execute` | ~0.009 s | parameterized read-only query, 1 row result |
| Result verification / analytics / chart | `verify_result`, `analyze_results`, `specify_chart` | sub-ms–ms CPU | deterministic, no LLM |
| Answer composition | `compose_answer` (verified only) | ~1 LLM call ≈ 30–40 s | same Ollama backend |
| Dataset context build | startup/lifespan | 0.21 s once | cached thereafter |

**Conclusion: LLM generation is ~98–99% of end-to-end latency.** Every
non-LLM stage combined is <0.1 s warm. There is no stage-level timing in
the artifacts (events carry no timestamps), so the per-stage split above
is from direct measurement, not inference.

## 3. Existing baseline (canonical: r1 artifacts, current code state)

Sample: the 18 Stage 17.3 targeted invocations (6 cases ×
baseline/retrieval/verified), `llama3.2:latest`, temp 0.0,
max_attempts=3, strict comparison. This is a **targeted diagnostic set,
not the full benchmark** — treat as indicative, not population-level.

| Metric | Value |
|---|---:|
| Mean latency | 60.4 s |
| Median latency | 47.5 s |
| p95 latency | 169.9 s |
| Min / max | 24.4 s / 169.9 s |
| By dataset — chinook (n=12) | mean 47.3 s, median 33.4 s, p95 109.6 s |
| By dataset — orbitiq (n=6) | mean 86.7 s, median 79.4 s, p95 169.9 s |
| By config — baseline (n=6) | mean 60.3 s, median 47.5 s |
| By config — retrieval (n=6) | mean 31.9 s, median 28.2 s |
| By config — verified (n=6) | mean 89.1 s, median 80.4 s |
| Attempts per query | mean 1.33 (dist: 1×13, 2×4, 3×1) |
| SQL-generation LLM calls | 24 total ≈ 1.33/query (matches mean attempts 1.33) |
| Composer LLM calls | 6 (all verified-config completions) |
| Total LLM calls | 30 ≈ 1.67/query |
| Completion rate | 17/18 |
| Exact-result accuracy | 4/18 |
| Multi-attempt invocations | 5/18, mean 74.7 s vs 55.0 s single-attempt |

Cross-check vs all three diagnostic runs (n=54): config means
baseline 71.4 s / retrieval 38.0 s / verified 83.5 s — consistent with
the r1-only figures; the pre-fix run was slightly faster on average only
because more invocations failed early.

## 4. Bottleneck analysis

### B1 — LLM call count is the only meaningful lever (measured)

Each SQL attempt costs ~25–45 s of generation (median ~29 s). Observed waste:

- 11/54 invocations across all runs needed a semantic-failure retry;
  5 burned all 3 attempts on validation failures; 1 hit an LLM timeout
  (`generation_failed`, ~150 s).
- Multi-attempt invocations average ~20 s slower than single-attempt
  ones **per extra call**, consistent with ~1 extra generation each.
- Identical-SQL corrections and unfixable shapes (e.g. CTE with no final
  SELECT, repeated parse errors) still consume full-price retries.

### B2 — Verified config pays one extra full LLM call

`compose_answer` adds ~30–40 s to every completed verified-config query
(verified mean 89.1 s vs retrieval 31.9 s; the gap also includes its
higher retry count). This is intended feature-flag behaviour, not a
defect — but it is the single largest config-level latency difference.

### B3 — Cold-start retrieval warmup (17.7 s, once per process)

First `retriever.search` in a fresh process pays embedding-provider
init. In the diagnostic harness this amortizes over 18 invocations; in
production it hits the first query after each restart (per dataset
retriever). Warm searches are ~25 ms — no per-query cost.

### B4 — Synchronous LLM call blocks the event loop

`generate` calls `llm.generate` (sync `requests`) inside an `async`
node without `run_in_executor`. Per-query latency is unaffected, but
under concurrent requests all generations serialize on the event loop —
a throughput limitation, not a single-query latency one.

### Explicitly checked and cleared

- **Duplicate retrieval**: none. `SchemaAwareQuestionAnalyzer` accepts a
  `retriever` but `build_text_to_sql_pipeline` does not inject one, so
  the analyzer's optional enrichment search is dormant; exactly one
  `retriever.search` runs per query (retrieve node).
- **Repeated schema work**: none per query. Introspection is TTL-cached;
  dataset context is cached on `app.state`; `build_schema_context` is
  ~0.2 ms.
- **Redundant validation**: `validate` uses a focused validator and
  `execute_query` re-validates with the full validator — deliberate
  defense-in-depth, ~30 ms combined. Not worth touching.
- **Unused-work paths**: `verify_result`/`analyze_results`/
  `specify_chart` are sub-ms CPU and feed the composer; `compose_answer`
  is flag-gated. No dead stages found.
- **Caching opportunities**: nothing repeated per query remains to
  cache; the only cacheable cost (retriever/embedding warmup) is a
  startup concern (B3).

## 5. Prioritised optimisation proposals

Ranked by expected impact ÷ risk. **None implemented.**

### P1 — Fail fast on non-progressing retries (highest impact, medium risk)

- **Bottleneck**: B1. Retries that cannot succeed still burn ~40 s each
  (up to 3× per query); identical-SQL corrections and structurally
  unparseable output (e.g. CTE with no final SELECT) are the observed
  cases.
- **Evidence**: r1 `oi-cx-02` baseline burned 3 attempts on
  `SQLParseError`; r2 `oi-cx-02` verified died on `LLMResponseError`
  after ~150 s; 5/18 r1 invocations used >1 attempt.
- **Proposal**: in the `validate`/`semantic_verify` retry decision,
  short-circuit when the new attempt's SQL is byte-identical (normalized)
  to a previously failed attempt, or when the same `error_type` repeats
  consecutively — return the existing failure status instead of another
  generation. Optionally classify "CTE not followed by a statement" as
  non-retryable.
- **Expected reduction**: ~40–80 s on affected invocations; on the r1
  set, up to ~5 invocations × ~40 s ≈ several minutes of diagnostic time;
  per-query p95 could drop ~40–80 s on pathological cases.
- **Risks**: premature termination could reduce completion rate if a
  legitimate correction coincidentally repeats SQL text (mitigate: only
  short-circuit on *identical normalized SQL*, never on same error type
  alone unless consecutive-and-identical). Must not weaken validation —
  this only stops *additional* attempts.
- **Complexity**: low–medium (state already carries `attempts_log` with
  prior SQL; ~30 lines + tests).
- **Measurement**: rerun the 18-invocation diagnostic; compare attempts
  distribution, completion rate, exact matches, and latency vs r1
  baseline (§3).

### P2 — Move blocking `llm.generate` off the event loop (throughput, low per-query gain)

- **Bottleneck**: B4.
- **Proposal**: `await asyncio.to_thread(llm.generate, ...)` (or an
  async provider) in the `generate` node and composer path.
- **Expected reduction**: ~0 s per query; prevents head-of-line blocking
  under concurrency. Worth doing only if concurrent load matters.
- **Risks**: minimal; ordering/state semantics unchanged. `requests`
  Session is shared — `requests.Session` is not guaranteed thread-safe;
  use a per-call session or keep single-threaded executor.
- **Complexity**: low.
- **Measurement**: concurrent-invocation test (2–4 parallel queries);
  compare wall-clock vs sequential baseline.

### P3 — Pre-warm embedding/retrieval provider at startup (small, low risk)

- **Bottleneck**: B3.
- **Proposal**: issue one trivial `retriever.search` (or provider embed)
  per dataset retriever during lifespan/context build, moving the 17.7 s
  cold cost off the first user query.
- **Expected reduction**: up to ~17.7 s on the first query per process
  per dataset; zero effect on warm queries.
- **Risks**: negligible; adds startup time instead. Must respect dataset
  isolation (warm each dataset's own retriever).
- **Complexity**: low.
- **Measurement**: time first `retrieve`-stage call after restart before
  vs after.

### P4 — Parallelise `analyze` ∥ `retrieve` (marginal)

- **Bottleneck**: none measured; `retrieve` depends only on
  `state["question"]`, not on `analyze` output.
- **Proposal**: run both nodes concurrently (LangGraph `Send`/parallel
  branches or asyncio.gather inside one node).
- **Expected reduction**: ~25 ms warm per query — **not worth the graph
  complexity alone**; list only for completeness.
- **Risks**: state-merge ordering; low but nonzero.
- **Complexity**: medium.
- **Measurement**: n/a at this magnitude.

### P5 — Reduce composer cost (flag-gated, informational only)

- Verified config's composer call is required behaviour; any reduction
  (shorter prompt, smaller `max_tokens`) changes answer quality and is
  out of scope without a quality eval. No proposal beyond noting the
  ~30–40 s/config cost is intentional.

## 6. Instrumentation gap and minimal proposal

Stage-level latency is **not** recorded in current artifacts (events
have no timestamps; `attempts_log` has no durations). Two minimal,
safe options — **approval required before implementing either**:

- **Option A (zero code change)**: extend the existing diagnostic
  harness monkeypatching to wrap each graph node and record
  `perf_counter` deltas into the per-invocation JSON. Reuses the proven
  spy pattern; no production code touched; gives exact per-stage
  breakdown on the next diagnostic run.
- **Option B (~15 lines, log-only)**: a `@_timed(node_name)` decorator
  inside `build_datalens_graph` that wraps each node, records
  `time.perf_counter()` deltas into `state["stage_timings"]` and emits
  one `logger.info` line per node. No behaviour change; adds a state
  key (harmless — state is a dict passthrough). Slightly more invasive
  than A but gives production telemetry, not just diagnostic runs.

Recommendation: Option A for the next diagnostic cycle; Option B only if
ongoing production stage metrics are wanted.

## 7. Files inspected

- `backend/src/graph/workflow.py` (all 11 nodes, retry routing, evidence
  filter wiring)
- `backend/src/agents/text_to_sql/sql_generator.py`
  (`_focused_validator`, generation path, existing `perf_counter` use)
- `backend/src/agents/text_to_sql/question_understanding.py`
  (analyzer retriever usage — dormant in production)
- `backend/src/agents/text_to_sql/pipeline.py` (composition; analyzer
  built without retriever)
- `backend/src/agents/text_to_sql/evidence_context.py`,
  `schema_context.py`, `semantic_verifier.py`, `prompts.py`
- `backend/src/rag/retriever.py`, `scoped_retriever.py`, `factory.py`
- `backend/src/agents/llm/ollama.py`, `base.py` (sync `requests` client)
- `backend/src/api/datalens_router.py` (context caching)
- `backend/src/mcp_servers/context.py` (retriever construction/scoping)
- Artifacts: `evaluation/results/stage17_3_targeted_{baseline,
  fixes_r1,fixes_r2}/` (54 invocation JSONs + manifests/summaries)

## 8. Files created

- `docs/STAGE17_4_LATENCY_AUDIT.md` (this document)
- `/tmp/stage17_4_bench.py` inside the backend container (measurement
  script; not part of the repo)

No repository source, test, dataset, prompt, or config files were
modified. No commits or pushes.

## 9. Stage 17.4.1 addendum — measurement reconciliation, instrumentation spec, P1 plan

Audit-only follow-up. No implementation performed.

### 9.1 Latency figure reconciliation

The earlier draft conflated three different quantities. Corrected
accounting from the r1 artifacts (18 invocations):

- **`llm_call` events = 30**, but they are *not* all SQL generation:
  24 are `sql_initial`/`sql_correction` (matching `attempts` total = 24,
  mean 1.33/query) and 6 are `answer_composer` (one per completed
  verified-config invocation). Total LLM calls ≈ 1.67/query.
- **Per-call duration**: the 8 single-attempt, non-composer invocations
  isolate one generation each — latency ≈ that call's duration:
  mean 29.9 s, median 28.8 s, range 24.4–42.1 s. The "~40 s" figure was
  a single bench sample (`tf-date-01` initial prompt, 40.04 s) and sits
  at the upper end of the observed range; call duration varies with
  prompt size and generated length, and with machine load.
- **Composer duration**: inferred as verified-invocation latency minus
  SQL-call time — roughly +35 s typical, up to ~+140 s on the
  row-heavy `oi-cx-02` verified case (140 s total ≈ 30 s SQL + ~110 s
  composer). Composer prompts embed result rows, so cost scales with
  row count.
- **End-to-end wall clock** ≈ Σ LLM-call durations + <1 s of all
  non-LLM stages. Check: `oi-cx-02` baseline 99.5 s ≈ 3 × ~33 s;
  `tf-cx-03` verified 109.6 s ≈ ~28 s SQL + ~80 s composer. Figures
  reconcile without forcing.

**Measurement limitations**: artifacts record no timestamps, so per-call
durations are *inferred* from single-call invocations and subtraction —
not directly measured. Multi-call invocations cannot be split
retrospectively. Ollama-side `eval_duration`/`total_duration` fields are
not captured by the current LLM spy.

### 9.2 Option A instrumentation spec (harness-side, no production changes)

The graph's node functions are closures inside `build_datalens_graph`
and cannot be wrapped individually. The smallest safe approach wraps
the module-level callables the nodes invoke, plus the already-spied LLM
provider:

1. **LLM-call timing** — extend the existing llm spy in the diagnostic
   harness: `t0 = time.perf_counter()` before `generate`, record
   `duration_ms`, `prompt_kind`, and derived `attempt` (count of
   `sql_correction` calls + 1 for SQL calls; `answer_composer` flagged
   separately). Captures exact per-call durations including composer.
2. **Stage timing via callable patching** (all patchable module/bound
   attributes, no closures needed):
   - `backend.src.graph.workflow.execute_query` → `execution_ms`
   - `backend.src.graph.workflow.verify_semantic_sql` → `semantic_ms`
   - `backend.src.graph.workflow.build_schema_context` → `schema_ctx_ms`
   - `backend.src.graph.workflow.filter_evidence_for_question` →
     `evidence_filter_ms`
   - `pipeline.analyzer.analyze` (bound-method wrap on the instance) →
     `analyze_ms`
   - `ctx.retriever.search` (bound-method wrap) → `retrieve_ms`
   - `verify_result` / `analyze_result` / `specify_chart` module attrs →
     sub-ms confirmation
   - focused-validator construction+`validate_result` inside `validate`
     is not separately patchable without touching the closure; its
     measured cost (~22 ms) is covered by the residual.
3. **Residual accounting**: `node_overhead ≈ e2e − Σ(measured)` per
   invocation; expected <0.5 s. Report it explicitly rather than
   claiming per-node precision the harness cannot see.
4. **Artifact format**: additive keys on each per-invocation JSON —
   `"instrumentation": "stage17_4_option_a_v1"`,
   `"llm_calls": [{prompt_kind, duration_ms, attempt}]`,
   `"stage_timings": {name: duration_ms}`. Existing keys/schema
   unchanged; consumers ignoring unknown keys are unaffected.
5. No production file is modified; the harness remains a `/tmp` script.

### 9.3 P1 implementation plan — fail fast on non-progressing retries

**Current retry state** (`workflow.py`): `validate` appends an
`attempts_log` entry (`sql`, `outcome`, `error_type`) then sets
`_route="generate"` when `is_retryable_validation_error(error_type)` and
`attempt < max_attempts`; `semantic_verify` does the same for
`severity=error` diagnostics. `previous_sql`/`previous_error` feed the
next correction prompt. `attempts_log` already retains every failed
SQL — sufficient state for detection; no schema changes needed.

**Design (smallest safe change)**:

- Add module-level helpers in `workflow.py` (unit-testable without the
  graph):
  - `_sql_fingerprint(sql: str) -> str` — canonical key: parse via
    sqlglot when possible and re-serialize (`ast.sql(dialect="postgres")`),
    else whitespace-collapsed lowercase fallback. Reuses the same
    normalization family as `SQLValidator` without depending on
    validation success.
  - `_has_repeated_failure(attempts_log, sql_key, error_type) -> bool` —
    True when an *earlier* log entry has the same fingerprint AND the
    same `error_type` (validation) or `outcome == "semantic_failed"`
    (semantic path).
- In `validate`: after appending the current failure entry and before
  setting `_route="generate"`, compute the fingerprint of the failed
  `state["sql"]`; if `_has_repeated_failure(...)` → set
  `status="validation_failed"`, `error_message` unchanged plus a
  `retry_stop_reason="repeated_sql"` state field, `_route="finalize"`.
- In `semantic_verify`: identical check on the semantic-failure path
  (`retry_stop_reason="repeated_sql_semantic"`).
- **Progress guarantee**: stop only when the *same normalized SQL* has
  already failed with the *same error class*. Changed SQL or changed
  error → retry proceeds exactly as today. Max-attempts bound unchanged.
  Rationale: at temperature 0.0 the correction input
  (question + schema + previous_sql + previous_error) is deterministic;
  a repeated failing output means the next attempt is a guaranteed
  repeat — the check detects the repeat *after* it happens, so it never
  blocks a first-time failure.
- Validation and semantic strictness are untouched; this only removes
  provably-futile extra generations.

**Proposed tests** (`backend/tests/`, new or extended module):

1. Identical SQL fails twice → second failure short-circuits; status
   set, `_route="finalize"`, `retry_stop_reason` recorded, third LLM
   call never made.
2. Changed SQL on retry → normal retry proceeds (no short-circuit).
3. Same error type but different SQL → retry proceeds.
4. Same SQL but different error type → retry proceeds.
5. Semantic-failure path: repeated SQL + semantic error → short-circuit
   with `repeated_sql_semantic`.
6. Max attempts still enforced: short-circuit and max-attempts both
   land on `finalize` with identical status.
7. Fingerprint stability: whitespace/case/alias-irrelevant? — define
   expectation explicitly (canonical sqlglot serialization, so
   formatting-only differences DO match; semantic differences do not).
8. First-time failure never short-circuits (no earlier matching entry).

**Risks**: (a) sqlglot-unparseable SQL falls back to text fingerprint —
byte-identical LLM repeats still caught, formatting variants may slip
(miss = status quo, no regression); (b) a non-deterministic provider
could theoretically produce a different third attempt — the check only
fires after an *observed* repeat, so worst case is losing a lucky break,
never correctness; (c) `attempts_log` entries must carry raw `sql` —
verified they do.
