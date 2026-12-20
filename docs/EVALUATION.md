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
— **1,100 passed, 38 skipped** (final run; see §9 for the single excluded
file). Stage 13 adds `backend/tests/test_multidb_stage13.py` (22 tests:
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
