# DataLens — Evaluation Report (Stage 13)

> **Scope:** Final comparative evaluation across the two analytical datasets —
> **Chinook** (`datalens` database, music store) and **OrbitIQ** (`orbitiq`
> database, space mission intelligence) — plus retrieval, latency, and failure
> analysis.
>
> **Honesty policy:** every number below was produced by the committed
> evaluation scripts against live infrastructure. Anything not run is labelled
> *not run* with the reason. No synthetic or extrapolated metrics are reported.

---

## 1. Test inventory

| Suite | Command | Result |
|---|---|---|
| Backend unit/integration | `pytest backend/tests` | See §6 |
| Frontend typecheck | `npx tsc -b` (in `frontend/`) | Pass |
| Frontend lint | `npm run lint` | Pass |
| Frontend unit tests | `npm test` (Vitest) | 62 passed |
| Frontend build | `npm run build` | Pass |
| Dataset validation (offline) | `run_text_to_sql_benchmark.py --validate-only` | Pass — Chinook 30 cases, OrbitIQ 20 cases |
| OrbitIQ ground truth | `--emit-expected` against live `orbitiq` DB | 20/20 reference queries executed, `expected_result` materialized |
| OrbitIQ live benchmark | `run_text_to_sql_benchmark.py --dataset evaluation/datasets/orbitiq_benchmark.json` | See §4 |
| Chinook live benchmark | `run_text_to_sql_benchmark.py` (Stage 7 baseline + Stage 13 re-runs: llama3.2 and controlled qwen2.5) | See §5 |
| Retrieval benchmark | `evaluation/run_retrieval_benchmark.py` | Stage 6 result (`evaluation/results/retrieval_benchmark.json`); not re-run for Stage 13 — retrieval configs unchanged |
| CI | `.github/workflows/ci.yml` | Configured; not yet executed on GitHub-hosted runners (local equivalents all pass) |

---

## 2. OrbitIQ dataset

Real data only — no synthetic mission records.

| Table | Rows | Notes |
|---|---|---|
| `organizations` | 56 | Launch agencies (SpaceX, NASA, ISRO, …) |
| `launch_sites` | 137 | Launch locations (name + country) |
| `missions` | 4,323 | One row per launch attempt, 1957–2020 |
| `organization_mri` | 56 | Derived per-organization MRI metrics |

Source: `data/orbitiq/space_missions_cleaned.csv` copied verbatim from the
OrbitIQ project's `data/processed/` output. Loader:
`scripts/load_orbitiq_data.py` (single transaction, TRUNCATE+RESTART IDENTITY,
post-load verification of counts, FK integrity, and MRI cardinality).

**Row-count note (4,323 vs 4,324):** the OrbitIQ README advertises
"4,324+ missions" and the raw source `data/raw/Space_Corrected.csv` contains
4,324 data rows. The project's own cleaning pipeline
(`src/data/clean_data.py`) applies `drop_duplicates(keep="first")` and
asserts `len(df) == 4323` — exactly one duplicate record is removed by the
source project's own cleaning step. DataLens loads the cleaned CSV, so
4,323 missions is the correct, source-faithful count; no record was dropped
by DataLens itself.

### Mission Reliability Index (MRI)

**Verified definition** (OrbitIQ project README):

```
MRI = 0.70 × Success Rate
    + 0.20 × Launch Volume Score
    + 0.10 × Operational Longevity Score
```

**Provisional normalization** (the original project does not publish the
sub-score scales — flagged as provisional in `db/init/orbitiq/01_schema.sql`
and the OrbitIQ glossary):

- `success_rate` = successful_launches / total_launches (0–1)
- `launch_volume_score` = total_launches / max(total_launches) (0–1)
- `longevity_score` = operational_years / max(operational_years) (0–1),
  where `operational_years = last_launch_year − first_launch_year + 1`

`organization_mri` stores all inputs and the composite `mri` per organization.

---

## 3. OrbitIQ benchmark dataset

`evaluation/datasets/orbitiq_benchmark.json` — 20 cases, `dataset: "orbitiq"`,
`schema_ddl: db/init/orbitiq/01_schema.sql`.

Category coverage: simple select (3), aggregation/group-by (4), joins (4),
multi-table analysis (3), sorting/ranking/limit (2), date-conditional (2),
complex analytical incl. MRI (2). Every `reference_sql` was executed against
the live database via `--emit-expected`; `expected_result` contains real
columns/rows — nothing hand-fabricated.

---

## 4. OrbitIQ live benchmark — measured results

Run: `evaluation/run_text_to_sql_benchmark.py --dataset evaluation/datasets/orbitiq_benchmark.json`
Provider/model: `ollama / llama3.2:latest` · max attempts 3 · comparison policy strict.
Full artifacts: `evaluation/results/orbitiq/` (`text_to_sql_benchmark.json`,
`text_to_sql_summary.csv`, `text_to_sql_report.md`).

### Effective LLM generation configuration (verified in code + env)

Both benchmark runs and the Stage 13 re-run used identical settings —
the request payload is built in `backend/src/agents/llm/ollama.py` and
settings resolve in `backend/src/agents/llm/settings.py`:

| Parameter | Effective value | Source |
|---|---|---|
| provider / endpoint | `ollama` @ `OLLAMA_URL` (`http://host.docker.internal:11434` in-container) | env |
| model | `SQL_LLM_MODEL` → `OLLAMA_MODEL` → default `llama3.2:1b` | env (`llama3.2:latest` for the runs above; `qwen2.5:3b-instruct` for baseline + controlled re-run) |
| temperature | `0.0` | `SQL_LLM_TEMPERATURE` unset → `_DEFAULT_TEMPERATURE` |
| max tokens (`num_predict`) | `800` | `SQL_LLM_MAX_TOKENS` unset → default |
| request timeout | `180 s` | `SQL_LLM_TIMEOUT_SECONDS=180` in `.env` |
| max attempts | `3` | `SQL_LLM_MAX_ATTEMPTS` unset → default |
| top_p / seed / repeat_penalty / num_ctx | **not sent** — Ollama server defaults apply | payload only sets `temperature` + `num_predict` |

Note: `temperature=0` requests greedy decoding but Ollama does **not**
guarantee bit-identical output across runs (no `seed` is pinned; CPU
floating-point batching can still diverge). Model identity, however, is the
dominant variable — see §5.

| Metric | Value |
|---|---|
| Cases evaluated | 20/20 |
| Supported-question detection | 20/20 (1.0) |
| Relevant-table accuracy | 20/20 (1.0) |
| Relevant-column accuracy | 10/20 (0.5) |
| SQL generation success | 11/20 (0.55) |
| Validation success (of LLM calls) | 11/20 (0.55) |
| Initial generation success | 9/20 (0.45) |
| Correction-loop success | 2/8 needed correction (0.25) |
| Attempts exhausted (max 3) | 6 cases |
| Avg attempts | 1.7 (max 3) |
| Execution success (validated SQL) | 9/11 = 0.818 — all 11 validation-passing queries were executed; 2 raised execution errors (oi-mta-03, oi-date-01) |
| Exact / semantic result accuracy | 3/20 (0.15) |
| **End-to-end task success** | **3/20 (0.15)** |
| Avg generation latency | 52.5 s (p95 116.2 s) |
| Avg end-to-end latency | 52.6 s (p95 116.2 s) |
| Correction overhead | ~59.7 s avg when triggered |

### Failure categories (OrbitIQ)

| Category | Count | Cases |
|---|---|---|
| result_mismatch | 6 | oi-agg-04, oi-join-02, oi-join-03, oi-mta-02, oi-rank-02, oi-date-02 |
| missing_column | 3 | oi-sel-02, oi-agg-02, oi-cx-02 |
| incorrect_join | 3 | oi-sel-03, oi-join-01, oi-cx-01 |
| dangerous_function_rejected | 3 | oi-agg-03, oi-join-04, oi-mta-01 |
| execution_failure | 2 | oi-mta-03, oi-date-01 |
| validation_failed (exhausted) | remainder | — |

Interpretation: question understanding and table selection are perfect;
failures concentrate in column-level linking and join construction for the
small local model (`llama3.2:latest`). `dangerous_function_rejected`
cases indicate the validator rejected function usage the model produced
(e.g. date extraction patterns) — a conservative-safety outcome, not a
silent wrong answer.

---

## 5. Chinook benchmark

### Stage 7 baseline (pre-Stage-13)

`evaluation/results/text_to_sql_benchmark.json` — run 2026-12-19, dataset
`stage7-wave5`, 30/30 cases, `ollama / qwen2.5:3b-instruct` (per-case `model`
fields confirm every case used this model):

- End-to-end success: **14/30 (0.4667)**
- Execution success (validated SQL): 1.0
- Dataset file unchanged: `evaluation/datasets/text_to_sql_benchmark.json`
  (30 cases, all `expected_result` intact).

### Stage 13 regression re-run — INVESTIGATION RESULT

`evaluation/results/stage13_chinook/` — run 2026-12-20, same dataset file
(30 cases, `expected_result` untouched), max attempts 3, strict comparison:

| Metric | Stage 7 baseline | Stage 13 re-run (llama3.2) |
|---|---|---|
| End-to-end success | 14/30 (0.467) | 9/30 (0.30) |
| Execution success (validated SQL) | 27/27 = 1.0 | 23/24 = 0.958 |
| Exact / semantic result accuracy | 0.467 | 0.30 |
| Relevant-table accuracy | 0.90 | 1.00 |
| Relevant-column accuracy | 0.667 | 0.667 |
| Generation success | 0.90 | 0.80 |
| Avg attempts | — | 1.47 |

#### Root cause: the two runs used DIFFERENT MODELS — not a code regression

Per-case `model` fields in the result JSONs show:

- **Baseline (2026-12-19): `qwen2.5:3b-instruct`**
- **Stage 13 re-run (2026-12-20): `llama3.2:latest`** (the model named by
  `OLLAMA_MODEL` in `.env` at run time)

The 14→9 delta is therefore dominated by a model swap, not by Stage 13 code.
Code-path audit confirms the Chinook benchmark executes an **unchanged**
pipeline: the benchmark dataset declares no `dataset` key, so it uses the
legacy `PostgresConfig.from_env()` path, builds the pipeline without
dataset-scoped synonyms (Chinook profile leaves them empty → built-in
defaults), uses the unscoped retriever over unchanged Chinook corpus files
(`data/corpus/` untouched by Stage 13), the same `SQLValidator`, and the same
`compare_results` semantics (`comparison_policy=strict` existed at Stage 7;
`text_to_sql_eval.py` changes are additive dataset-parameterization only).

#### Controlled re-run with the baseline model — RESULT: NO REGRESSION

The identical benchmark was re-executed on 2026-12-20 with
`OLLAMA_MODEL=SQL_LLM_MODEL=qwen2.5:3b-instruct` (the baseline's model)
against the Stage 13 working tree
(`evaluation/results/stage13_chinook_qwen/`):

| Metric | Stage 7 baseline (qwen) | Stage 13 + qwen re-run | Stage 13 + llama3.2 re-run |
|---|---|---|---|
| End-to-end success | 14/30 (0.467) | **16/30 (0.533)** | 9/30 (0.30) |
| Execution success (validated) | 27/27 = 1.0 | 26/26 = 1.0 | 23/24 = 0.958 |
| Relevant-table accuracy | 0.90 | 1.00 | 1.00 |
| Relevant-column accuracy | 0.667 | 0.667 | 0.667 |
| Generation success | 0.90 | 0.867 | 0.80 |
| Avg attempts | — | 1.23 | 1.47 |
| Avg e2e latency | — | 45.0 s | 63.8 s |

Per-case vs baseline: 10 both-pass, **6 gained**, 4 lost, 10 both-fail —
churn in both directions, net **+2** over baseline. With the model held
constant, Stage 13 code **matches and slightly exceeds** the Stage 7
baseline, confirming the earlier 9/30 figure was caused by the model swap
(llama3.2 vs qwen2.5), not by Stage 13 changes. Residual same-model churn
(6 gained / 4 lost) demonstrates ordinary run-to-run variability of the
local LLM even at `temperature=0` (no pinned `seed`).

#### Per-case outcome comparison (baseline qwen vs Stage-13 llama3.2)

| Cases | Count | IDs |
|---|---|---|
| Both passed | 7 | tf-simple-03, tf-agg-01, tf-agg-03, tf-join-02, tf-multi-03, tf-date-02, tf-date-03 |
| Baseline passed → Stage 13 failed | 7 | tf-simple-01, tf-simple-02, tf-simple-04, tf-agg-05, tf-multi-02, tf-multi-04, tf-sort-03 |
| Baseline failed → Stage 13 passed | 2 | tf-simple-05, tf-date-01 |
| Both failed | 14 | tf-agg-02, tf-agg-04, tf-join-01, tf-join-03, tf-join-04, tf-join-05, tf-multi-01, tf-multi-05, tf-sort-01, tf-sort-02, tf-sort-04, tf-cx-01, tf-cx-02, tf-cx-03 |

Changed-case SQL inspection (full generated SQL preserved in
`evaluation/results/*/text_to_sql_benchmark.json`):

- **tf-simple-01** (lost): llama3.2 added an unnecessary `JOIN album`
  producing duplicate rows → result_mismatch. qwen emitted a clean
  single-table SELECT.
- **tf-simple-02** (lost): llama3.2 joined `track`, duplicating albums →
  mismatch; qwen used plain `SELECT title FROM album LIMIT 5`.
- **tf-simple-04** (lost): llama3.2 rewrote the query as an `IN (SELECT …)`
  subquery that failed at execution; qwen used a direct column SELECT.
- **tf-agg-05** (lost): llama3.2 averaged `invoiceline.unitprice` over a
  track↔invoiceline join (wrong denominator — per-sale-line, not per-track);
  qwen used `AVG(unitprice) FROM track`.
- **tf-multi-02** (lost): llama3.2 produced an invalid join
  (`artist.artistid = track.albumid`) and exhausted 3 attempts
  (missing_column); qwen produced the correct 4-table revenue join.
- **tf-multi-04** (lost): llama3.2 returned separate first/last name columns
  instead of the concatenated `customer_name` → mismatch.
- **tf-sort-03** (lost): llama3.2 used `COUNT(DISTINCT track.trackid)`;
  semantically equivalent but produced a comparison mismatch under the
  strict ordered-column policy.
- **tf-simple-05** (gained): qwen hallucinated `rag_chunks` (a real table in
  the DB but wrong domain) → mismatch; llama3.2 correctly queried `mediatype`.
- **tf-date-01** (gained): qwen's `::date` cast was rejected as a
  dangerous-function pattern; llama3.2's `EXTRACT(YEAR FROM invoicedate)`
  passed validation and executed correctly.

Conclusion: the changed outcomes are explained by **different model
behavior** (join selection, column formulation, function choice) — exactly
the failure modes a smaller/different model exhibits — with no evidence of
a Stage 13 code regression. Residual run-to-run variance for a fixed model
is covered by the qwen re-run above.

---

## 6. Backend test suite

`TESTING=true pytest backend/tests --ignore backend/tests/test_app_hybrid_gate.py`
— **1,100 passed, 38 skipped** (Stage-13-era run, kept for history; the
current Stage 16 suite reports **1,201 passed, 38 skipped** — see §11).
Stage 13 adds `backend/tests/test_multidb_stage13.py` (22 tests:
config resolution, engine-registry isolation, dataset routing, corpus
isolation, scoped synonyms).
Known exclusions/notes:

- `backend/tests/test_app_hybrid_gate.py` — **excluded**: collection fails
  with `ModuleNotFoundError: No module named 'app'`. The test imports the
  legacy `app.py` module removed by the Stage 3 restructure and AST-inspects
  a query path (`engine.search_hybrid`, `use_dense_score=True`) that now
  lives in `backend/src/rag/qa_service.py`. Pre-existing breakage unrelated
  to Stage 13. **Restoration path:** rewrite the module import to
  `backend.src.rag.qa_service` and retarget the AST/source assertions at
  `qa_service.py` (the production `search_hybrid` call exists there);
  estimated small, self-contained test-only change — deliberately not done
  here to avoid unrelated legacy rewrites.
- Two `sys.modules` isolation fixes were required for a clean full-suite
  run (both pre-existing test-pollution bugs, assertions untouched):
  `test_api_foundation.py` now evicts `sentence_transformers*` modules
  after its `patch()` (patch target resolution imports the library), and
  `test_provenance.py`'s module-scoped `embedding_model` fixture evicts
  them on teardown after legitimately loading the model.
- `backend/tests/test_postgres_integration.py` and other live-DB tests skip
  automatically when PostgreSQL is unreachable (`TESTING=true` → NullPool).

## 7. Retrieval quality

Stage 6 retrieval benchmark (`evaluation/results/retrieval_benchmark.json`)
remains the authoritative retrieval measurement — the retrieval engine,
embedding model, and fusion logic were **not modified** by Stage 13. Stage 13
adds dataset isolation (per-dataset corpus + `metadata.dataset` filter +
`DatasetScopedRetriever`), covered by `backend/tests/test_multidb_stage13.py`
corpus-isolation tests rather than a new retrieval-quality benchmark.

## 8. Deployment verification (Docker Compose)

Verified on an **isolated Compose project** (`stage13verify`, disposable
volumes, non-default ports) — the development stack was not touched:

- Fresh `docker compose up -d --build`: postgres healthy → `05_orbitiq_setup.sh`
  created `orbitiq` DB + pgvector + `rag_chunks` + OrbitIQ schema + reader
  grants; `chinook-loader` and `orbitiq-loader` populated both datasets
  (Chinook 11 tables / OrbitIQ 4 tables, all count checks passed).
- `GET /api/health` → 200; `/api/db/health?database=chinook|orbitiq` → both
  `connected` with correct per-database DSNs; `?database=bogus` → 400.
- `/api/db/schema?database=orbitiq` returns the OrbitIQ catalog.
- Read-only enforcement: `DELETE FROM missions` on `orbitiq` → 400
  `DestructiveStatementError`; `SELECT count(*)` → 4,323.
- Cross-dataset isolation: `missions` queried against `chinook` →
  `UnknownTableError` (proves per-database routing).
- End-to-end `POST /api/datalens/query` with `"database":"orbitiq"` →
  completed, correct SQL, real result (SpaceX mission count = 100).
- `docker compose restart postgres` → data persists (4,323 missions).
- Frontend served on its mapped port (HTTP 200).

## 9. Known limitations

- OrbitIQ end-to-end accuracy (15% with `llama3.2:latest`) and the Chinook
  llama3.2 re-run (30%) are bounded by small local LLMs; the pipeline
  mechanics (routing, isolation, validation, execution) are verified
  independently of model quality. With `qwen2.5:3b-instruct` the same Stage
  13 code scores 53.3% on Chinook — model choice dominates benchmark scores.
- Benchmark runs do not pin an Ollama `seed`; same-model runs still exhibit
  run-to-run churn (6 gained / 4 lost cases between the two qwen runs), so
  single-run percentages carry sampling noise of roughly ±2–3 cases.
- MRI sub-score normalization is **provisional** (original project publishes
  only the 0.70/0.20/0.10 weights — verified against its README; no SQL
  implementation of MRI exists in that project).
- `test_app_hybrid_gate.py` remains broken (pre-existing, documented above).
- CI workflow is configured but has not yet run on GitHub-hosted runners.
- Live SSE streaming was verified via unit/integration tests; a manual
  browser session against the deployed stack was not performed.

---

## 10. Stage 15 re-benchmarks (under Stage 14 code)

Both datasets were re-run end-to-end against live PostgreSQL + Ollama
(`ollama / llama3.2:latest`, max attempts 3, strict comparison policy) after
the Stage 14 query/verifier/UI fixes (`787ee7f`).

| Dataset | Artifact dir | Cases | Table acc. | Col. acc. | Gen. success | Exec. success | End-to-end | Avg latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Chinook | `evaluation/results/stage15_chinook_llama/` | 30 | 30/30 (100%) | 20/30 (66.7%) | 29/30 (96.7%) | 96.6% | **12/30 (40.0%)** | 47.2 s |
| OrbitIQ | `evaluation/results/stage15_orbitiq_llama/` | 20 | 20/20 (100%) | 10/20 (50.0%) | 10/20 (50.0%) | 90.0% | **3/20 (15.0%)** | 60.1 s |

- **Chinook Stage 15 vs Stage 13 (`llama3.2:latest`):** end-to-end rose from
  9/30 (30.0%) → **12/30 (40.0%)**, generation/validation success from 80.0%
  → **96.7%**, and avg latency dropped from 63.8 s → 47.2 s. Remaining
  failures: `result_mismatch` (16), `dangerous_function_rejected` (1:
  `tf-agg-04`), `execution_failure` (1: `tf-date-01`, where attempt 1 was
  rejected by semantic verification for `missing_order_by`, and attempt 2 added
  `ORDER BY invoicedate`, passed validation, and failed PostgreSQL execution
  because `invoice.invoicedate` was not included in the `GROUP BY` clause,
  yielding 28/29 = 96.55% execution success).
- **OrbitIQ Stage 15 vs Stage 13 (`llama3.2:latest`):** end-to-end remains
  **3/20 (15.0%)**, execution success of validated queries rose from 81.8% →
  **90.0%**, with 10 cases exhausting 3 attempts (`missing_column`: 6,
  `result_mismatch`: 6, `semantic_verification_failure`: 2, `incorrect_join`:
  2, `execution_failure`: 1).

---

## 11. Stage 16 evaluation harness (retrieval grounding & answer verification)

Stage 16 adds `evaluation/run_stage16_eval.py` plus a new OrbitIQ retrieval
benchmark (`evaluation/datasets/orbitiq_retrieval_benchmark.json`, 14 queries
with graded qrels grounded in the 29-chunk OrbitIQ corpus). The original 50
Text-to-SQL cases and their `expected_result` payloads are unchanged.

Modes (all preserve Stage 15 artifacts; output → `evaluation/results/stage16_*`):

| Mode | Measures | LLM needed? |
|---|---|---|
| `--retrieval` | Recall@K, Precision@K, HitRate@K, nDCG@K, MRR, latency, and **dataset isolation rate** (fraction of returned chunk_ids belonging to the dataset corpus) via the live `DatasetScopedRetriever` + `hybrid_pgvector_bge` | Embeddings only |
| `--routing` | Analyzer relevant-table/column accuracy per dataset (same metric definition as Stage 7) + supported-question rate | No |
| `--answer FILE.jsonl` | Claim grounding rate, document-claim support rate, citation resolution rate, uncertainty rate over recorded `verified_answer` payloads | No (scores recorded output) |
| `--graph-bench` | The 50 benchmark cases through the compiled LangGraph workflow under three ablations: `baseline` (Stage 15 prompts, no composer), `retrieval` (evidence injected, no composer), `verified` (evidence + composer/verifier) | Yes — slow |

### 11.1 Measured retrieval & routing results (Stage 16 final verification)

Run inside the backend container (live Postgres + pgvector + local BGE
embeddings), output in `evaluation/results/stage16_retrieval_routing/`
(`stage16_eval.json`, `stage16_eval_report.md`, `retrieval_per_query.csv`).

**Retrieval** (`DatasetScopedRetriever`, `hybrid_pgvector_bge`, K=10):

| Metric | Chinook (n=40) | OrbitIQ (n=14) |
|---|---|---|
| Recall@1 / @3 / @5 / @10 | 0.222 / 0.558 / 0.652 / 0.854 | 0.440 / 0.738 / 0.833 / 0.881 |
| Precision@1 / @3 / @5 / @10 | 0.575 / 0.492 / 0.365 / 0.245 | 0.929 / 0.548 / 0.386 / 0.207 |
| HitRate@1 / @3 / @5 / @10 | 0.575 / 0.875 / 0.900 / 0.975 | 0.929 / 1.000 / 1.000 / 1.000 |
| MRR | 0.728 | 0.964 |
| nDCG@1 / @3 / @5 / @10 | 0.511 / 0.593 / 0.630 / 0.694 | 0.929 / 0.875 / 0.907 / 0.923 |
| Latency median / p95 | 33.8 ms / 77.6 ms | 31.3 ms / 2186.9 ms* |
| **Dataset isolation** | **100% (400/400 chunks)** | **100% (140/140 chunks)** |

\* OrbitIQ p95 is inflated by a single 2.2 s outlier (embedding-model warm-up
on first query); median is representative. Chinook max 9.7 ms→9.7 s is the
same warm-up effect on the first query of the run.

Chinook retrieval queries are the 40 `chinook_retrieval_benchmark.json`
queries graded against the 43-chunk Chinook corpus; OrbitIQ uses the 14-query
benchmark graded against the 29-chunk OrbitIQ corpus. qrels were derived from
actual chunk contents — no labels were altered to improve scores.

**Routing** (analyzer table/column accuracy, Stage 7 definitions):

| Metric | Chinook (n=30) | OrbitIQ (n=20) |
|---|---|---|
| Analyzer reached | 30/30 | 20/20 |
| Supported-question rate | 1.000 | 1.000 |
| Relevant-table accuracy | **1.000** | **1.000** |
| Relevant-column accuracy | 0.667 | 0.500 |

Column accuracy matches the Stage 15 benchmark analyzer numbers exactly
(20/30 and 10/20), confirming the routing harness reproduces the production
analyzer behaviour rather than a separate implementation.

### 11.2 Graph ablation benchmark (Stage 16 final evaluation)

Run inside the backend container through the **compiled LangGraph workflow**
(`graph.ainvoke`), 50 cases × 3 ablations = 150 runs + 1 untimed warm-up per
dataset. Per-case A/B/C order rotated (A-B-C / B-C-A / C-A-B); every case row
records `seq`, `started_at`, `finished_at`. Model `llama3.2:latest` (Ollama),
`max_attempts=3`, `comparison_policy=strict` — identical across ablations.
Artifacts: `evaluation/results/stage16_final/` (`stage16_eval.json`,
`graph_ablation_cases.csv`, `verified_answers.jsonl`, partial checkpoint).

**Important:** this harness differs from the Stage 15 direct-pipeline
benchmark (§7–§10) — the graph adds retrieve/verify_result/analyze_results/
specify_chart nodes (deterministic except retrieval) and the composer. A/B/C
comparisons below are internally controlled; Stage 15 numbers are reference
only, not same-denominator comparisons.

| Metric (denominator noted) | Chinook A→B→C | OrbitIQ A→B→C |
|---|---|---|
| Cases | 30 → 30 → 30 | 20 → 20 → 20 |
| Completed / cases | 25 (83.3%) → 27 (90.0%) → 26 (86.7%) | 8 (40.0%) → 17 (85.0%) → 18 (90.0%) |
| Executed / cases | 27 → 27 → 27 | 9 → 17 → 18 |
| Execution errors | 2 → 0 → 1 | 1 → 0 → 0 |
| Result match / completed (ordered, strict) | 11/25 → 14/27 → 14/26 | 2/8 → 6/17 → 6/18 |
| Semantic match / completed (unordered) | 11 → 14 → 14 | 2 → 6 → 6 |
| Table accuracy / reached-gen | 1.000 → 1.000 → 1.000 | 1.000 → 1.000 → 1.000 |
| Column accuracy / reached-gen | 0.667 → 0.667 → 0.667 | 0.500 → 0.500 → 0.500 |
| Mean attempts | 1.233 → 1.267 → 1.267 | 2.250 → 1.300 → 1.200 |
| Correction cases (attempts>1) | 5 → 5 → 5 | 14 → 3 → 2 |
| Latency median ms | 16 484 → 31 538 → 73 977 | 45 919 → 27 152 → 107 753 |
| Latency p95 ms | 93 546 → 104 757 → 209 896 | 85 252 → 96 762 → 197 752 |

Analyzer accuracy is identical across ablations by construction (analyze runs
before retrieve/generate and sees no Stage 16 inputs).

**Verified-answer scoring** (`--answer` on the 36 config-C payloads;
artifacts `evaluation/results/stage16_final_answer/`):

- 36 of 44 completed config-C cases produced a `verified_answer` payload
  (8 composer fallbacks → Stage 15 `answer_summary`); the exported JSONL
  contains those 36 payloads (`verified_answer_rate` = 1.0 is measured
  over the exported file only).
- Status: verified 24, partial 10, uncertain 2.
- Claim grounding rate: **0.824** (168/204 claims supported).
- Document-claim support rate: **0.829** (58/70 documental claims).
- Citation resolution rate: **1.000** (all supported doc claims carry
  resolved citations — presence ≠ semantic correctness).
- Uncertainty rate: **0.056** (2/36).

**Interpretation (honest):**

- **OrbitIQ: large measured improvement.** Evidence injection raised
  end-to-end completion 40%→85% and result matches 2→6; verified config
  reached 90%/6. Retries dropped (mean attempts 2.25→1.2). Consistent with
  the Stage 15 finding that OrbitIQ's unfamiliar schema caused most
  validation failures — retrieved evidence supplies schema/business context
  the prompt previously lacked.
- **Chinook: modest improvement.** Completion 83%→90%, matches 11→14 under
  retrieval; verified 86.7%/14. Three cases regressed under evidence
  (tf-simple-04, tf-multi-05, tf-sort-01) — prompt noise can hurt an
  already-familiar schema.
- **Verified answers are additive, not corrective:** config C produces the
  same SQL path as B; claim-level verification filters unsupported text
  (82% grounding) but does not change result_match vs B (differences are
  run-to-run LLM variance).
- **Latency cost is real:** median e2e roughly doubles under C
  (composer = +1 LLM call); B is cheaper on OrbitIQ (fewer retries) but
  ~2× baseline median on Chinook (longer prompts → slower CPU generation).
- Single run per configuration; llama3.2 is nondeterministic — per-question
  flips (e.g. tf-join-01) reflect variance as much as treatment effects.

**Not run:** Qwen 2.5 7B comparison (download not approved), repeated-run
variance estimation, semantic-entailment evaluation of document claims.

**Latest regression status (Stage 16 commit `336c868`):**
`TESTING=true pytest backend/tests --ignore backend/tests/test_app_hybrid_gate.py`
→ **1,201 passed, 38 skipped, 0 failed**; frontend `tsc -b`/`oxlint` clean,
62/62 node tests, production build OK. This supersedes the Stage-13-era
1,100-test figure in §6.

## 12. Stage 17 Phase 17.1 — reproducibility runs

**Purpose:** measure run-to-run variance of the Stage 16 A/B/C graph
benchmark before drawing conclusions from the single Stage 16 run.

**Design:** identical harness, model (`llama3.2:latest`, Ollama), settings
(max_attempts=3, strict comparison, 30s query timeout) and 50 cases
(30 Chinook + 20 OrbitIQ). Two new independent repetitions executed with
`--rep-index 1` and `--rep-index 2` (rotation offset per rep; warm-up per
dataset per rep, excluded). The interrupted first attempt (`/tmp/stage17_rep1`)
is preserved but excluded from statistics. The original Stage 16 run
(`stage16_final`, no `rep_index` = offset 0) is reported alongside as the
third observation; its controls are identical.

**Commands:**

```bash
docker compose exec -T backend python evaluation/run_stage16_eval.py \
  --graph-bench --rep-index N --output-dir /tmp/stage17_repN_retry
python evaluation/analyze_stage17_repro.py \
  --rep-dirs evaluation/results/stage17_rep1_retry,evaluation/results/stage17_rep2_retry \
  --output-dir evaluation/results/stage17_reproducibility
```

**Results — exact-result matches / total cases (completed in parens where relevant):**

| Dataset | Config | Stage 16 | Rep 1 | Rep 2 | Mean (3 runs) |
|---|---|---|---|---|---|
| Chinook | A baseline | 11/30 | 10/30 | 11/30 | 10.7 (35.6%) |
| Chinook | B retrieval | 14/30 | 15/30 | 15/30 | 14.7 (48.9%) |
| Chinook | C verified | 14/30 | 15/30 | 14/30 | 14.3 (47.8%) |
| OrbitIQ | A baseline | 2/20 | 1/20 | 1/20 | 1.3 (6.7%) |
| OrbitIQ | B retrieval | 6/20 | 6/20 | 6/20 | 6.0 (30.0%) |
| OrbitIQ | C verified | 6/20 | 6/20 | 6/20 | 6.0 (30.0%) |
| **All** | A / B / C | 13 / 20 / 20 | 11 / 21 / 21 | 12 / 21 / 20 | **12.0 / 21.3 / 20.7** |

**Variability (2 new reps, t-dist 95% CI, n=2 — very wide, indicative only):**

- Chinook match-rate-of-cases: baseline 0.350±0.024, retrieval 0.500±0.000,
  verified 0.483±0.024. Retrieval/verified CIs are degenerate-to-wide;
  n=2 cannot support significance claims.
- OrbitIQ match-rate-of-cases: baseline 0.050±0.000, retrieval 0.300±0.000,
  verified 0.300±0.000 — **identical across both new reps**.
- Completion rate OrbitIQ: baseline 0.35±0.07 vs retrieval 0.875±0.04 —
  the completion gap replicated exactly.

**Paired A→B match deltas (same cases, per rep):** Chinook +3 (S16), +5
(rep1), +4 (rep2); OrbitIQ +4, +5, +5. **Positive in every run.**

**Per-question consistency (2 new reps):** OrbitIQ retrieval and verified
identical outcomes on all 20 cases (6 always-match, 14 never-match, 0
inconsistent). Chinook retrieval: 15 always / 15 never / 0 inconsistent;
baseline 10/19/1; verified 14/15/1 — near-perfect stability.

**Latency (median, ms):** Chinook baseline ~16.0s, retrieval ~31.0s,
verified ~68.6s. OrbitIQ baseline ~48.4s, retrieval ~24.7s (fewer retries),
verified ~84.3s. Verified ≈ 2.5–3.5× baseline median; retrieval is *faster*
than baseline on OrbitIQ.

**Failure categories (2 reps combined):** Chinook — sql_validation_failure
dominant in all configs (baseline 4, retrieval 7, verified 7) + 3
execution failures baseline-only. OrbitIQ — baseline sql_validation 22 +
execution 2 + semantic_verification 2; retrieval sql_validation 4 +
execution 1; verified sql_validation 5 + execution 1. Evidence injection
mostly removes OrbitIQ schema-validation failures.

**Interpretation:**

- The Stage 16 improvement **replicated**: retrieval beat baseline on
  exact-result matches in all 3 observations on both datasets, and the
  OrbitIQ completion gap (35% vs ~88%) reproduced exactly.
- OrbitIQ retrieval/verified outcomes were *case-for-case identical*
  across both new reps — unusually stable for a nondeterministic model.
- Only **2 new repetitions** were run (third not approved); combined with
  the Stage 16 run this gives n=3 descriptive observations but the formal
  CIs in `reproducibility_summary.json` use n=2 only. Treat all
  uncertainty estimates as indicative, not confirmatory.
- Differences of ±1–2 matches between reps are within LLM run-to-run
  variance; the consistent direction and magnitude of the A→B gap is the
  meaningful signal.

**Artifacts:** `evaluation/results/stage17_rep1_retry/`,
`stage17_rep2_retry/` (raw per-case JSON/CSV/JSONL + metadata),
`stage17_reproducibility/` (aggregated JSON, per-case CSV, failure
analysis, Markdown report). Interrupted `/tmp/stage17_rep1*` dirs
preserved in-container, excluded from statistics. Stage 15/16 artifacts
untouched.

## 13. Stage 17.2 — Semantic evidence verification

**What changed:** documentary claims no longer rely on lexical overlap for
support. `verify_answer_semantic` (`backend/src/agents/answer/semantic_verifier.py`)
runs the unchanged deterministic numerical check, then sends **every**
documentary claim with ≥1 valid citation to a batched LLM evaluator
(`LLMSemanticEvaluator`, one `llm.generate` call per answer, batch ≤ claims).
Verdicts: `SUPPORTED | CONTRADICTED | INSUFFICIENT | UNRESOLVABLE`, mapped to
the existing `ClaimStatus` (only SUPPORTED→supported). Lexical overlap is
retained as diagnostics only (`lexical_pass`, `lexical_overlap_score`).

**Controls:** server-generated C/EV ids; strict JSON validation (missing,
duplicate or unexpected claim ids → whole batch UNRESOLVABLE; per-claim bad
evidence refs → that claim UNRESOLVABLE); evidence-budget overflow →
UNRESOLVABLE; evaluator errors → UNRESOLVABLE; claims with no valid
citations → deterministic INSUFFICIENT without an LLM call.

**Flag:** `DATALENS_SEMANTIC_VERIFICATION` (default **0** = disabled →
byte-identical Stage 16 path). Requires `DATALENS_ANSWER_COMPOSITION=1`.

**Labelled benchmark:** `evaluation/datasets/semantic_verification_benchmark.json`
— 76 cases (70 documentary + 6 numerical) across entailed, paraphrase,
high-overlap contradiction, insufficient, irrelevant/invalid citations,
partial support, multi-source support/contradiction, injection and
numerical-boundary categories. Runner:
`evaluation/run_semantic_verification_eval.py` (batches of 4 claims/call,
2 repetitions, llama3.2:latest, temperature 0).

**Measured results (batch=4, 2 reps — identical, temperature=0):**

| Metric | Semantic verifier | Lexical baseline (Stage 16) |
|---|---|---|
| SUPPORTED precision / recall | 0.812 / 0.542 | 0.490 / 1.000 |
| CONTRADICTED precision / recall | 1.000 / 0.333 | n/a (no verdict) |
| INSUFFICIENT accuracy | 0.303 | n/a |
| False acceptance rate | **0.067** | **0.556** |
| False rejection rate | 0.458 | 0.000 |
| Citation grounding (supported preds.) | 1.000 | — |
| Numerical cases | 6/6 correct | 6/6 |
| Verdict flips across reps | 0/76 | — |

Per-class accuracy highlights: injection 0.83, invalid_citation 1.00,
multi_source_support 0.60; weak spots: insufficient 0.00,
irrelevant_citation 0.00, multi_source_contradiction 0.20,
contradicted_overlap 0.40.

**Dominant failure mode:** strict-parser batch failures — 24/69 labelled
documentary claims ended UNRESOLVABLE because llama3.2 omitted/duplicated
claim ids in ~3 of 18 batches (batch=8 was worse: 32/70). Fail-closed worked
as designed; it is the main limiter of measured accuracy, not semantic
judgment. Smaller batches reduce but do not eliminate this on a 3B CPU
model.

**Latency (measured, not the earlier estimate):** ~470–500 s total
semantic-evaluation time per 70-claim rep ≈ **~25 s per 4-claim batch**
(range 8–65 s); numerical-only batches add ~0 s (no LLM call). Per-answer
production overhead ≈ one batched call (~25–65 s typical) **only when
unresolved documentary claims exist and the flag is on**.

**Interpretation (honest):** semantic verification cuts false acceptance
~8× (0.556→0.067) at the cost of false rejection (0.458) driven largely by
parse failures and a conservative evaluator. It correctly rejects
high-overlap contradictions the lexical check would accept, and never
fabricates support. It is **not yet accurate enough to enable by default**;
recommended next step is a larger instruct model or per-claim evaluation
for the residue, plus parser-repair before fail-closed.

**Artifacts:** `evaluation/results/stage17_semantic_eval/` (batch=8 probe),
`stage17_semantic_eval_b4/` (batch=4 probe), `stage17_semantic_eval_final/`
(canonical: batch=4 × 2 reps + per-rep checkpoints + report).

**Limitations:** n=2 reps (deterministic temperature → identical verdicts,
so consistency is trivially perfect and says nothing about stochastic
variance); lexical baseline is binary so four-way metrics are one-sided;
UNRESOLVABLE conflates evaluator-omission, parse failure and genuine
ambiguity; token usage unavailable (LLMCompletion has no usage fields);
numerical proposition-level verification remains deferred.
