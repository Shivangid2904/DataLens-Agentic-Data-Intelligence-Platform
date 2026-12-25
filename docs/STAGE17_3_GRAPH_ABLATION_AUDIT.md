# Stage 17.3 Graph Ablation — Final Audit and Results Analysis

**Audit date:** 2026-12-22  
**Canonical checkpoint:** `/tmp/stage17_3_grounding/graph_ablation_partial.json` inside the `backend` container  
**Scope:** read-only audit and analysis. No benchmark rerun, no artifact modification, no code/config/dataset changes.

---

## 1. Executive summary

| Major check | Verdict |
|---|---|
| Case completeness | **PASS** — all 150 expected case executions are present, unique, and consistent with the benchmark datasets. |
| Artifact consistency | **PASS** — checkpoint, final JSON, CSV, report, and verified-answer JSONL reconcile. |
| Metric reconciliation | **PASS** — independently recomputed metrics match the stored aggregates. |
| Artifact-level benchmark completion | **PASS** — final output files were generated immediately after the last recorded case. |
| Original process exit status | **UNVERIFIABLE** — no exit code, command log, or benchmark stdout was recoverable. |
| Result interpretation | **WARNING** — retrieval improves completion, especially on OrbitIQ, but Verified adds substantial latency without improving exact-result accuracy; Chinook exact accuracy is below all three historical repetitions. |

**Bottom line:** the recorded Stage 17.3 graph-ablation data are complete and internally consistent, but the benchmark should be accepted with caution. Retrieval is the only configuration with a clear completion improvement; answer verification does not improve measured SQL exact-result accuracy and costs roughly 2.7× mean latency versus retrieval. Stage 17.3 changes coincide with better OrbitIQ outcomes and worse Chinook exact-match outcomes relative to prior runs, but this is one repetition and is not statistically conclusive.

---

## 2. Audit scope and methodology

### Sources inspected

- Canonical checkpoint: `/tmp/stage17_3_grounding/graph_ablation_partial.json`
- Final harness output: `/tmp/stage17_3_grounding/stage16_eval.json`
- Human-readable harness report: `/tmp/stage17_3_grounding/stage16_eval_report.md`
- Per-case CSV: `/tmp/stage17_3_grounding/graph_ablation_cases.csv`
- Verified-answer payloads: `/tmp/stage17_3_grounding/verified_answers.jsonl`
- Retrieval CSV: `/tmp/stage17_3_grounding/retrieval_per_query.csv`
- Related non-canonical smoke output: `/tmp/stage17_3_smoke/`
- Benchmark case definitions:
  - `evaluation/datasets/text_to_sql_benchmark.json` — 30 Chinook cases
  - `evaluation/datasets/orbitiq_benchmark.json` — 20 OrbitIQ cases
- Harness implementation: `evaluation/run_stage16_eval.py`
- Historical comparisons:
  - `evaluation/results/stage16_final/stage16_eval.json`
  - `evaluation/results/stage17_rep1_retry/stage16_eval.json`
  - `evaluation/results/stage17_rep2_retry/stage16_eval.json`

### Metric definitions used

- **Completion rate:** `status == "completed"` divided by all expected cases in that dataset/configuration. Failed cases remain in the denominator.
- **Exact-result accuracy:** `result_match == true`, reported both over completed executions and over all expected cases.
- **Semantic match:** `semantic_match == true`; in this run it was identical to `result_match` for every record.
- **SQL generation success:** cases with `attempts > 0` and at least one recorded attempt outcome. All 150 cases reached generation; no `generation_failed` or `provider_error` outcomes were present.
- **SQL validation success:** reported two ways where relevant:
  - *any validated candidate:* at least one attempt outcome of `validated` or `success`;
  - *validation gate passed:* final status was not `generation_failed`, `validation_failed`, or `abstained`.
- **SQL execution success:** `status == "completed"`. `executed == true` means the executor was invoked, including `execution_failed` cases.
- **Answer verification:** only the `verified` configuration produced `verified_answer` payloads. `verified` and `partial` payload statuses are reported separately; completed verified-config cases without payloads are fallbacks.
- **Latency:** `latency_ms` is end-to-end graph invocation time in milliseconds, including analysis, generation/repair attempts, validation, semantic checks, execution, and answer composition when enabled. Warmup runs are excluded by harness design. Median uses the standard median; p95 uses the harness’s nearest-rank method (`ceil(0.95*n)-1`).

---

## 3. Artifact inventory

| Artifact | Size | Last modified UTC | Audit finding |
|---|---:|---|---|
| `graph_ablation_partial.json` | 513,329 B | 2026-12-22T17:15:40.475Z | Canonical checkpoint; contains final case rows and aggregates. |
| `stage16_eval.json` | 513,488 B | 2026-12-22T17:15:40.514Z | Final harness payload; `sections.graph_ablation` is identical to the checkpoint. |
| `stage16_eval_report.md` | 8,115 B | 2026-12-22T17:15:40.539Z | Generated report; embeds the same graph-ablation JSON, truncated per section by the harness. |
| `graph_ablation_cases.csv` | 15,512 B | 2026-12-22T17:15:40.549Z | 150 data rows plus header; key fields match the checkpoint. |
| `verified_answers.jsonl` | 89,426 B | 2026-12-22T17:15:40.478Z | 36 rows; exactly matches the 36 checkpoint cases with `verified_answer`. |
| `retrieval_per_query.csv` | 35 B | 2026-12-22T17:15:40.545Z | Header only; expected because retrieval/routing modes were not run. |
| `/tmp/stage17_3_smoke/` | multiple files | 2026-12-22T15:07:31Z | Non-canonical smoke run: 2 cases per dataset/configuration, 12 total executions. Not mixed into this audit. |

No separate error report, benchmark stdout log, exit-status file, or process log was present in `/tmp/stage17_3_grounding/`.

**Metadata note:** the harness still labels the payload `"stage": "stage16"` and the report title “DataLens Stage 16 — Evaluation” because Stage 17.3 reused the Stage 16 evaluation harness. The run identity is established by the output directory `/tmp/stage17_3_grounding`, `rep_index: 3`, and the implementation report; this is a naming limitation, not a data inconsistency.

---

## 4. Case completeness audit

### Expected distribution

| Dataset | Baseline | Retrieval | Verified | Total |
|---|---:|---:|---:|---:|
| Chinook | 30 | 30 | 30 | 90 executions |
| OrbitIQ | 20 | 20 | 20 | 60 executions |
| **Total** | **50** | **50** | **50** | **150 executions** |

### ID and assignment audit

| Check | Result | Evidence |
|---|---|---|
| Exactly 150 case executions | **PASS** | 30+30+30 Chinook and 20+20+20 OrbitIQ rows. |
| Expected case IDs present | **PASS** | ID sets equal the benchmark JSON case IDs for every dataset/configuration. |
| Missing IDs | **None** | No missing IDs in any cell. |
| Duplicate IDs within a configuration | **None** | Counter check found zero duplicates. |
| Unexpected substituted IDs | **None** | No IDs outside the expected benchmark sets. |
| Correct dataset assignment | **PASS** | Rows are under `chinook`/`orbitiq`; IDs match the corresponding benchmark file and questions/expected schema fields match source cases. |
| Correct configuration assignment | **PASS** | Exactly `baseline`, `retrieval`, `verified` under each dataset; `evidence_injected` is false only for baseline and true for retrieval/verified. |
| Record schema | **PASS** | All records contain the same 31 expected fields; no missing or unexpected fields were found. |
| Malformed/truncated records | **None found** | JSON parsed cleanly; timestamps parse; latency values are finite non-negative numbers; match flags are booleans. |
| Execution-order integrity | **PASS** | Chinook `seq` values are exactly 0–89 across 90 executions; OrbitIQ `seq` values are exactly 0–59 across 60 executions, with no duplicates or gaps. |

### Field-level consistency checks

- `status` values are limited to the harness taxonomy: `completed`, `validation_failed`, `semantic_failed`, `execution_failed`.
- `failure_category` matches the harness mapping for every record.
- `reached_generation == (attempts > 0)` for all records.
- `executed == (status in {completed, execution_failed})` for all records.
- `result_match` and `semantic_match` are identical for every record.
- `result_match` is never true for a non-completed case.
- All `started_at`/`finished_at` timestamps are valid ISO-8601 and finish after start.
- Warmup executions are not present as case rows, consistent with the documented warmup exclusion.
- Analyzer support status is `supported` and `is_ambiguous` is false for all 150 records.
- Relevant-table detection was perfect: `table_ok` is true for all 150 reached-generation records.
- Relevant-column detection was imperfect: `col_ok` is true for 90/150 records overall — 20/30 per Chinook configuration and 10/20 per OrbitIQ configuration.

**Case completeness verdict: PASS.**

---

## 5. Process completion verification

### Evidence supporting artifact-level completion

| Evidence | Finding |
|---|---|
| Last recorded case finished | `2026-12-22T17:15:40.370029Z` |
| Final checkpoint write | `2026-12-22T17:15:40.475288Z` |
| Final `stage16_eval.json` write | `2026-12-22T17:15:40.513909Z` |
| Final report/CSV writes | `2026-12-22T17:15:40.539–0.549Z` |
| Final output consistency | `stage16_eval.json["sections"] == graph_ablation_partial.json["sections"]` |
| Harness behavior | `_write_report()` and CSV writers run only after `_eval_graph_bench()` returns; their existence implies the benchmark function completed. |
| Current process check | No benchmark process remains in the container; only the API service and the audit command were present. |
| Interrupted-run evidence | None found; no partial-tail records, missing final files, or inconsistent aggregates. |

### Evidence not available

- No process exit code.
- No benchmark stdout/stderr log.
- No shell history entry inside the container.
- Backend Docker logs for the run window contain only health-check requests, not the `docker compose exec` benchmark command.
- No separate finalized `evaluation/results/stage17_3_grounding/` directory was present in the audited workspace or container `/app/evaluation/results/` at audit time, despite the implementation report describing such a copy.

### Verdict

- **Artifact-level benchmark completion: PASS.** All expected outputs exist and were written immediately after the last case.
- **Original process exit status: UNVERIFIABLE.** The artifacts prove the harness reached finalization, but they do not prove the outer process exited with status 0.

---

## 6. Independently recalculated metrics

A re-run of the metric calculation used explicit iteration over all six dataset/configuration cells. All six rows are present below; no Chinook baseline or Chinook retrieval rows are absent from the checkpoint or this recalculation. The checkpoint contains six nonempty case lists, and the recalculation iterates every dataset/configuration pair without status filtering, so there is no metric code path that would drop those rows; any earlier four-row appearance was not a data omission.

### 6.1 Main outcomes and correctness

| Dataset | Config | N | Completed | Completion rate | Exact matches / completed | Exact rate / completed | Exact matches / all cases | Exact rate / all cases | Validation failed | Semantic failed | Execution failed | Mean attempts | Median attempts | Median latency ms | p95 latency ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chinook | Baseline | 30 | 24 | 0.8000 | 11/24 | 0.4583 | 11/30 | 0.3667 | 3 | 2 | 1 | 1.367 | 1 | 11,726.1 | 80,163.5 |
| Chinook | Retrieval | 30 | 28 | 0.9333 | 13/28 | 0.4643 | 13/30 | 0.4333 | 2 | 0 | 0 | 1.200 | 1 | 26,277.5 | 87,384.8 |
| Chinook | Verified | 30 | 27 | 0.9000 | 12/27 | 0.4444 | 12/30 | 0.4000 | 2 | 0 | 1 | 1.200 | 1 | 62,251.4 | 161,889.4 |
| OrbitIQ | Baseline | 20 | 12 | 0.6000 | 4/12 | 0.3333 | 4/20 | 0.2000 | 8 | 0 | 0 | 2.200 | 3 | 40,188.5 | 78,237.6 |
| OrbitIQ | Retrieval | 20 | 19 | 0.9500 | 7/19 | 0.3684 | 7/20 | 0.3500 | 1 | 0 | 0 | 1.100 | 1 | 21,170.7 | 38,334.2 |
| OrbitIQ | Verified | 20 | 18 | 0.9000 | 7/18 | 0.3889 | 7/20 | 0.3500 | 2 | 0 | 0 | 1.200 | 1 | 74,140.0 | 154,744.4 |
| **Overall** | Baseline | 50 | 36 | 0.7200 | 15/36 | 0.4167 | 15/50 | 0.3000 | 11 | 2 | 1 | 1.700 | 1 | 14,992.8 | 80,163.5 |
| **Overall** | Retrieval | 50 | 47 | 0.9400 | 20/47 | 0.4255 | 20/50 | 0.4000 | 3 | 0 | 0 | 1.160 | 1 | 23,053.8 | 87,109.1 |
| **Overall** | Verified | 50 | 45 | 0.9000 | 19/45 | 0.4222 | 19/50 | 0.3800 | 4 | 0 | 1 | 1.200 | 1 | 68,713.6 | 161,889.4 |

### 6.2 Pipeline funnel and answer verification

| Dataset | Config | SQL generation reached | Any validated candidate | Validation gate passed | Execution attempted | Execution success | Exact / all | Verified payload | Strict `verified` | `partial` | Completed fallback without payload |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chinook | Baseline | 30/30 | 28/30 | 27/30 | 25/30 | 24/30 | 11/30 | — | — | — | — |
| Chinook | Retrieval | 30/30 | 28/30 | 28/30 | 28/30 | 28/30 | 13/30 | — | — | — | — |
| Chinook | Verified | 30/30 | 28/30 | 28/30 | 28/30 | 27/30 | 12/30 | 23/30 | 15 | 8 | 4 |
| OrbitIQ | Baseline | 20/20 | 12/20 | 12/20 | 12/20 | 12/20 | 4/20 | — | — | — | — |
| OrbitIQ | Retrieval | 20/20 | 19/20 | 19/20 | 19/20 | 19/20 | 7/20 | — | — | — | — |
| OrbitIQ | Verified | 20/20 | 18/20 | 18/20 | 18/20 | 18/20 | 7/20 | 13/20 | 9 | 4 | 5 |
| **Overall** | Baseline | 50/50 | 40/50 | 39/50 | 37/50 | 36/50 | 15/50 | — | — | — | — |
| **Overall** | Retrieval | 50/50 | 47/50 | 47/50 | 47/50 | 47/50 | 20/50 | — | — | — | — |
| **Overall** | Verified | 50/50 | 46/50 | 46/50 | 46/50 | 45/50 | 19/50 | 36/50 | 24 | 12 | 9 |

**Validation nuance:** `any validated candidate` counts cases where at least one SQL candidate passed validation, even if the case later ended `validation_failed`. `Validation gate passed` excludes final `validation_failed` cases. The only difference is Chinook baseline `tf-multi-05`, which had a validated candidate but later attempts failed validation.

### 6.3 Verified-answer reconciliation

| Check | Result |
|---|---|
| `verified_answers.jsonl` rows | 36 |
| Checkpoint cases with `verified_answer` | 36 |
| JSONL ↔ checkpoint payload equality | **PASS** — same `(dataset, id)` keys and identical payloads. |
| Verified-config cases with payload | 36/50 |
| Strict `verified` payload status | 24 |
| `partial` payload status | 12 |
| Completed verified-config cases without payload | 9 |
| Non-completed verified-config cases with payload | 0 |

The 9 completed fallback cases are correctly represented in the checkpoint as `status: "completed"`, `verified_answer: null`, `verified_status: null`, `claims_total: 0`, and `claims_supported: 0`:

- Chinook: `tf-simple-03`, `tf-multi-04`, `tf-sort-04`, `tf-cx-02`
- OrbitIQ: `oi-agg-02`, `oi-agg-04`, `oi-join-02`, `oi-join-04`, `oi-date-02`

Two of these fallbacks (`oi-agg-04`, `oi-join-04`) are exact-result matches, so a missing verified-answer payload does not imply SQL incorrectness.

**Claim-level verification metrics:**

| Dataset | Claims supported / total | Claim grounding rate | Document claims supported / total | Document support rate | Citations | Uncertainty count |
|---|---:|---:|---:|---:|---:|---:|
| Chinook verified | 111/127 | 0.8740 | 34/45 | 0.7556 | 16 | 0 |
| OrbitIQ verified | 70/92 | 0.7609 | 27/29 | 0.9310 | 10 | 0 |
| Overall verified | 181/219 | 0.8265 | 61/74 | 0.8243 | 26 | 0 |

### 6.4 Stored aggregate reconciliation

Independently recomputed status counts, completion rates, exact-match counts/rates, semantic-match counts/rates, analyzer accuracies, correction counts, mean attempts, latency statistics, evidence-injection rates, and verified-answer aggregates all reconcile with the stored `ablation` blocks in `graph_ablation_partial.json` and `stage16_eval.json`.

**Metric reconciliation verdict: PASS.**

---

## 7. Dataset-specific configuration comparison

### 7.1 Chinook

| Comparison | Completed Δ | Exact / all Δ | Exact gains | Exact regressions | Completion gains | Completion regressions | Failure-category changes | Latency Δ median / p95 |
|---|---:|---:|---|---|---|---|---|---:|
| Baseline → Retrieval | 24→28 (+4, +13.3pp) | 11→13 (+2, +6.7pp) | `tf-simple-02`, `tf-join-01`, `tf-join-04`, `tf-multi-02`, `tf-multi-05`, `tf-date-01` | `tf-simple-04`, `tf-agg-04`, `tf-multi-03`, `tf-date-03` | `tf-cx-01`, `tf-cx-02`, `tf-date-01`, `tf-join-04`, `tf-multi-04`, `tf-multi-05` | `tf-join-03`, `tf-simple-04` | Validation failures 3→2; semantic failures 2→0; execution failures 1→0; completed→validation failures +2 | +14,551 ms / +7,221 ms |
| Retrieval → Verified | 28→27 (-1, -3.3pp) | 13→12 (-1, -3.3pp) | — | `tf-date-01` | — | `tf-date-01` | Completed→execution failure +1 | +35,974 ms / +74,505 ms |
| Baseline → Verified | 24→27 (+3, +10.0pp) | 11→12 (+1, +3.3pp) | `tf-simple-02`, `tf-join-01`, `tf-join-04`, `tf-multi-02`, `tf-multi-05` | `tf-simple-04`, `tf-agg-04`, `tf-multi-03`, `tf-date-03` | `tf-cx-01`, `tf-cx-02`, `tf-join-04`, `tf-multi-04`, `tf-multi-05` | `tf-join-03`, `tf-simple-04` | Validation failures 3→2; semantic failures 2→0; execution failures 1→1; completed→validation failures +2 | +50,525 ms / +81,726 ms |

**Chinook interpretation:** retrieval improves completion and exact matches versus baseline, but the gains are offset by four exact-match regressions. Verified does not improve over retrieval; it loses `tf-date-01` to an execution failure and adds about 36 seconds of median latency over retrieval.

### 7.2 OrbitIQ

| Comparison | Completed Δ | Exact / all Δ | Exact gains | Exact regressions | Completion gains | Completion regressions | Failure-category changes | Latency Δ median / p95 |
|---|---:|---:|---|---|---|---|---|---:|
| Baseline → Retrieval | 12→19 (+7, +35.0pp) | 4→7 (+3, +15.0pp) | `oi-agg-04`, `oi-join-01`, `oi-join-02` | — | `oi-sel-02`, `oi-agg-03`, `oi-join-01`, `oi-join-02`, `oi-mta-01`, `oi-rank-02`, `oi-date-02`, `oi-cx-02` | `oi-mta-03` | Validation failures 8→1; completed→validation failures +1 | -19,018 ms / -39,903 ms |
| Retrieval → Verified | 19→18 (-1, -5.0pp) | 7→7 (0, 0.0pp) | `oi-join-04` | `oi-join-02` | — | `oi-cx-02` | Completed→validation failure +1 | +52,969 ms / +116,410 ms |
| Baseline → Verified | 12→18 (+6, +30.0pp) | 4→7 (+3, +15.0pp) | `oi-agg-04`, `oi-join-01`, `oi-join-04` | — | `oi-sel-02`, `oi-agg-03`, `oi-join-01`, `oi-join-02`, `oi-mta-01`, `oi-rank-02`, `oi-date-02` | `oi-mta-03` | Validation failures 8→2; completed→validation failures +1 | +33,951 ms / +76,507 ms |

**OrbitIQ interpretation:** retrieval is the clear winner. It converts eight baseline validation failures into completions, adds three exact matches, introduces no exact-match regressions, and reduces latency because it avoids repeated failed generation/validation attempts. Verified preserves the exact-match count but loses one completion and adds about 53 seconds of median latency over retrieval.

### 7.3 Overall aggregate comparison

| Comparison | Completed Δ | Exact / all Δ | Exact / completed rate Δ | Exact gains | Exact regressions | Completion gains | Completion regressions | Latency Δ median / p95 |
|---|---:|---:|---:|---|---|---|---|---:|
| Baseline → Retrieval | 36→47 (+11, +22.0pp) | 15→20 (+5, +10.0pp) | 0.4167→0.4255 (+0.9pp) | 9 | 4 | 14 | 3 | +8,061 ms / +6,946 ms |
| Retrieval → Verified | 47→45 (-2, -4.0pp) | 20→19 (-1, -2.0pp) | 0.4255→0.4222 (-0.3pp) | 1 | 2 | 0 | 2 | +45,660 ms / +74,780 ms |
| Baseline → Verified | 36→45 (+9, +18.0pp) | 15→19 (+4, +8.0pp) | 0.4167→0.4222 (+0.6pp) | 8 | 4 | 12 | 3 | +53,721 ms / +81,726 ms |

Overall exact-match gains for Baseline → Retrieval are: `tf-simple-02`, `tf-join-01`, `tf-join-04`, `tf-multi-02`, `tf-multi-05`, `tf-date-01`, `oi-agg-04`, `oi-join-01`, `oi-join-02`. Regressions are `tf-simple-04`, `tf-agg-04`, `tf-multi-03`, `tf-date-03`.

---

## 8. Paired question-level analysis

### Cross-configuration consistency within Stage 17.3

| Dataset | Questions exact in all 3 configs | Questions exact in at least 1 config | Questions exact in no config | Questions completed in all 3 configs |
|---|---:|---:|---:|---:|
| Chinook | 7 | 18 | 13 | 22 |
| OrbitIQ | 4 | 8 | 12 | 11 |

Chinook questions exact in all three configurations: `tf-simple-05`, `tf-agg-01`, `tf-agg-03`, `tf-agg-05`, `tf-join-02`, `tf-join-05`, `tf-date-02`.  
OrbitIQ questions exact in all three configurations: `oi-sel-01`, `oi-sel-03`, `oi-agg-01`, `oi-rank-01`.

### Hidden regressions and denominator effects

- **Retrieval → Verified regressions:** `tf-date-01` loses its exact match and completion on Chinook; `oi-join-02` loses its exact match on OrbitIQ; `oi-cx-02` loses completion on OrbitIQ. Verified’s OrbitIQ exact-match count is unchanged only because `oi-join-04` gains while `oi-join-02` regresses.
- **Baseline → Retrieval regressions:** four Chinook questions lose exact matches (`tf-simple-04`, `tf-agg-04`, `tf-multi-03`, `tf-date-03`) and three cases lose completion (`tf-simple-04`, `tf-join-03`, `oi-mta-03`). These are masked in aggregate by larger OrbitIQ gains.
- **Denominator caution:** Verified’s OrbitIQ exact rate over completed cases rises from 0.3684 to 0.3889 even though exact matches stay at 7, because completed cases fall from 19 to 18. This is a denominator effect, not an accuracy improvement.
- **Completion ≠ correctness:** retrieval converts many failures into completed executions, but completed-but-wrong cases remain common. Exact matches improve only modestly overall.

---

## 9. Latency and failure-category analysis

### 9.1 Latency

- Units are milliseconds, measured once per case execution around the full graph invocation.
- Denominator is all recorded case rows for each dataset/configuration, including failed cases; warmup is excluded.
- p95 uses nearest-rank: Chinook n=30 → 29th ordered value; OrbitIQ n=20 → 19th ordered value; overall n=50 → 48th ordered value.

| Scope | Comparison | Mean Δ | Median Δ | p95 Δ | Interpretation |
|---|---|---:|---:|---:|---|
| Overall | Baseline → Retrieval | -126 ms | +8,061 ms | +6,946 ms | Similar mean, higher median/p95; dataset effects differ. |
| Chinook | Baseline → Retrieval | +10,546 ms | +14,551 ms | +7,221 ms | Retrieval is slower on Chinook. |
| OrbitIQ | Baseline → Retrieval | -16,135 ms | -19,018 ms | -39,903 ms | Retrieval is faster on OrbitIQ because it avoids repeated failed attempts. |
| Overall | Retrieval → Verified | +50,229 ms | +45,660 ms | +74,780 ms | Verified is dramatically slower. |
| Chinook | Retrieval → Verified | +42,381 ms | +35,974 ms | +74,505 ms | Verified adds ~36s median latency. |
| OrbitIQ | Retrieval → Verified | +62,002 ms | +52,969 ms | +116,410 ms | Verified adds ~53s median latency. |

### 9.2 Failure categories

| Dataset | Config | Completed | Validation failed | Semantic failed | Execution failed | Dominant non-completed error types |
|---|---|---:|---:|---:|---:|---|
| Chinook | Baseline | 24 | 3 | 2 | 1 | `UnknownColumnError` 2, `SemanticVerificationError` 2, `InvalidRelationshipError` 1, execution failure 1 |
| Chinook | Retrieval | 28 | 2 | 0 | 0 | `InvalidRelationshipError` 1, `AmbiguousColumnError` 1 |
| Chinook | Verified | 27 | 2 | 0 | 1 | `InvalidRelationshipError` 1, `AmbiguousColumnError` 1, execution failure 1 |
| OrbitIQ | Baseline | 12 | 8 | 0 | 0 | `UnknownColumnError` 6, `InvalidRelationshipError` 2 |
| OrbitIQ | Retrieval | 19 | 1 | 0 | 0 | `UnknownColumnError` 1 |
| OrbitIQ | Verified | 18 | 2 | 0 | 0 | `UnknownColumnError` 2 |

### 9.3 Completed-but-wrong residuals

Exact-result failures among completed cases are dominated by result-shape/content mismatches rather than pipeline failures:

- Chinook: ordered-row mismatches are the largest bucket, with row-count and occasional column-count mismatches.
- OrbitIQ: column-count mismatches are the largest bucket, followed by row-count mismatches.
- `semantic_match` did not identify any additional matches beyond strict `result_match` in this run.

---

## 10. Historical comparison

### 10.1 Comparability

The historical runs use the same case IDs, benchmark datasets, three ablation configurations, model (`llama3.2:latest`), `max_attempts=3`, strict comparison policy, and harness structure. However:

- Stage 17.3 includes the new column-grounding and join-path enforcement changes, so this is a before/after comparison rather than a controlled same-code repetition.
- Stage 17.3 is a single repetition (`rep_index=3`); historical Stage 17.1 has two repetitions and Stage 16 has one.
- LLM variance is material; prior analysis already showed small deltas are not significant.
- Metrics are compatible because they were recomputed from raw case records using the same definitions.

### 10.2 Metric comparison

Cells show `completed / exact matches over all cases`.

| Dataset | Config | Stage 16 final | Stage 17.1 Rep 1 | Stage 17.1 Rep 2 | Stage 17.3 | Stage 17.3 vs historical range |
|---|---|---:|---:|---:|---:|---|
| Chinook | Baseline | 25/11 | 26/10 | 27/11 | 24/11 | Completed below range; exact at upper range |
| Chinook | Retrieval | 27/14 | 26/15 | 27/15 | 28/13 | Completed above range; exact below range |
| Chinook | Verified | 26/14 | 27/15 | 26/14 | 27/12 | Completed in range; exact below range |
| OrbitIQ | Baseline | 8/2 | 8/1 | 6/1 | 12/4 | Completed and exact above range |
| OrbitIQ | Retrieval | 17/6 | 17/6 | 18/6 | 19/7 | Completed and exact above range |
| OrbitIQ | Verified | 18/6 | 17/6 | 17/6 | 18/7 | Completed in range; exact above range |

### 10.3 Aggregate historical totals

| Run | Completed /150 | Exact /150 | Chinook exact /90 | OrbitIQ exact /60 |
|---|---:|---:|---:|---:|
| Stage 16 final | 121 | 53 | 39 | 14 |
| Stage 17.1 Rep 1 | 121 | 53 | 40 | 13 |
| Stage 17.1 Rep 2 | 121 | 53 | 40 | 13 |
| **Stage 17.3** | **128** | **54** | **36** | **18** |

This is the clearest historical signal: Stage 17.3 improves OrbitIQ substantially but reduces Chinook exact matches relative to every prior repetition.

### 10.4 Paired deltas versus each prior run

Exact-match gains/regressions below are paired by case ID. Completion deltas are also paired by case ID.

#### Versus Stage 16 final

| Dataset | Config | Completed hist→new | Exact hist→new | Exact gains | Exact regressions |
|---|---|---:|---:|---|---|
| Chinook | Baseline | 25→24 (-1) | 11→11 (0) | `tf-agg-04` | `tf-join-04` |
| Chinook | Retrieval | 27→28 (+1) | 14→13 (-1) | `tf-join-01`, `tf-multi-05` | `tf-cx-03`, `tf-date-03`, `tf-sort-03` |
| Chinook | Verified | 26→27 (+1) | 14→12 (-2) | `tf-multi-05` | `tf-cx-03`, `tf-date-01`, `tf-date-03` |
| OrbitIQ | Baseline | 8→12 (+4) | 2→4 (+2) | `oi-rank-01`, `oi-sel-03` | — |
| OrbitIQ | Retrieval | 17→19 (+2) | 6→7 (+1) | `oi-join-02` | — |
| OrbitIQ | Verified | 18→18 (0) | 6→7 (+1) | `oi-join-04` | — |

#### Versus Stage 17.1 Rep 1

| Dataset | Config | Completed hist→new | Exact hist→new | Exact gains | Exact regressions |
|---|---|---:|---:|---|---|
| Chinook | Baseline | 26→24 (-2) | 10→11 (+1) | `tf-agg-04`, `tf-date-03` | `tf-join-04` |
| Chinook | Retrieval | 26→28 (+2) | 15→13 (-2) | `tf-multi-05` | `tf-cx-03`, `tf-date-03`, `tf-sort-03` |
| Chinook | Verified | 27→27 (0) | 15→12 (-3) | `tf-multi-05` | `tf-cx-03`, `tf-date-01`, `tf-date-03`, `tf-sort-03` |
| OrbitIQ | Baseline | 8→12 (+4) | 1→4 (+3) | `oi-agg-01`, `oi-rank-01`, `oi-sel-03` | — |
| OrbitIQ | Retrieval | 17→19 (+2) | 6→7 (+1) | `oi-join-02` | — |
| OrbitIQ | Verified | 17→18 (+1) | 6→7 (+1) | `oi-join-04` | — |

#### Versus Stage 17.1 Rep 2

| Dataset | Config | Completed hist→new | Exact hist→new | Exact gains | Exact regressions |
|---|---|---:|---:|---|---|
| Chinook | Baseline | 27→24 (-3) | 11→11 (0) | `tf-agg-04` | `tf-join-04` |
| Chinook | Retrieval | 27→28 (+1) | 15→13 (-2) | `tf-multi-05` | `tf-cx-03`, `tf-date-03`, `tf-sort-03` |
| Chinook | Verified | 26→27 (+1) | 14→12 (-2) | `tf-multi-05` | `tf-cx-03`, `tf-date-01`, `tf-date-03` |
| OrbitIQ | Baseline | 6→12 (+6) | 1→4 (+3) | `oi-agg-01`, `oi-rank-01`, `oi-sel-03` | — |
| OrbitIQ | Retrieval | 18→19 (+1) | 6→7 (+1) | `oi-join-02` | — |
| OrbitIQ | Verified | 17→18 (+1) | 6→7 (+1) | `oi-join-04` | — |

**Historical interpretation:** OrbitIQ improvements are consistent across all three prior runs. Chinook retrieval/verified exact matches are below every prior run, while Chinook baseline is mixed. Because there is only one Stage 17.3 repetition, this supports a hypothesis of a Chinook regression or variance, not a proven causal regression.

---

## 11. Findings and limitations

### Findings

1. **Case integrity is strong.** All 150 expected executions are present with correct IDs, datasets, configurations, schema fields, timestamps, and sequence numbers. **PASS**
2. **Artifacts reconcile.** Checkpoint, final JSON, report, CSV, and verified-answer JSONL are consistent. **PASS**
3. **Stored metrics are reproducible.** Independent recalculation matches the stored aggregates. **PASS**
4. **Artifact-level completion is proven.** Final outputs were written immediately after the last case. **PASS**
5. **Process exit status is not recoverable.** **UNVERIFIABLE**
6. **Retrieval improves completion, especially on OrbitIQ.** Overall completion rises from 36/50 to 47/50; OrbitIQ rises from 12/20 to 19/20. **PASS as measured**
7. **Retrieval does not uniformly improve exact correctness.** Overall exact matches rise from 15 to 20, but four Chinook exact-match regressions remain. **WARNING**
8. **Verified does not improve measured answer/SQL accuracy.** Versus retrieval, Verified has fewer completions and one fewer exact match overall, while adding ~46 seconds median latency. **WARNING**
9. **Verified produces useful verification metadata but incomplete coverage.** 36/50 verified-config cases have payloads; 24 are strict `verified`, 12 `partial`, and 9 completed cases are fallbacks. **WARNING**
10. **Stage 17.3 improves OrbitIQ but may regress Chinook exact accuracy.** OrbitIQ exact matches are above all historical runs; Chinook retrieval/verified exact matches are below all historical runs. **WARNING**
11. **Aggregate metrics hide question-level regressions.** Several gains are offset by losses on `tf-date-01`, `tf-date-03`, `tf-cx-03`, `tf-sort-03`, `oi-join-02`, and `oi-cx-02` depending on comparison. **WARNING**

### Limitations

- This audit did not rerun the benchmark or re-query the databases; it validates recorded artifacts only.
- Generated SQL text is not stored in the case records, so failure classification relies on status, error messages, attempt outcomes, and result-match reasons.
- One Stage 17.3 repetition cannot establish statistical significance, especially with an LLM-backed pipeline.
- OrbitIQ cells have only 20 cases each; p95 estimates are coarse despite using the harness’s nearest-rank method.
- Process exit status and original command logs are unavailable.
- The implementation report references a copied `evaluation/results/stage17_3_grounding/` directory, but no such directory was present in the audited workspace/container at audit time; the canonical `/tmp` artifacts remain the available evidence.
- `stage16_eval_report.md` embeds only the first 8,000 characters of the graph-ablation JSON section; the complete data are in the JSON artifacts.

---

## 12. Final acceptance recommendation

### Audit acceptance

- **Case completeness: PASS**
- **Artifact consistency: PASS**
- **Metric reconciliation: PASS**
- **Artifact-level completion: PASS**
- **Process exit verification: UNVERIFIABLE**

### Benchmark acceptance

**ACCEPT WITH WARNINGS.**

The Stage 17.3 graph-ablation run is valid as a benchmark dataset: all 150 cases are present, well-formed, and reconciled across artifacts. The results support the following conclusions:

- Retrieval grounding improves completion and reduces validation failures, with the largest benefit on OrbitIQ.
- Answer verification adds substantial latency and does not improve exact-result accuracy in this run.
- Stage 17.3 changes coincide with improved OrbitIQ outcomes but worse Chinook exact-match outcomes relative to all three prior repetitions.

Before making production or roadmap claims, recommend:

1. Preserve `/tmp/stage17_3_grounding/` artifacts or copy them into a durable results directory.
2. Run at least one additional Stage 17.3 repetition to separate LLM variance from the Chinook exact-match regression.
3. Investigate Chinook regressions on `tf-cx-03`, `tf-date-01`, `tf-date-03`, and `tf-sort-03`, which recur across historical comparisons.
4. Investigate why Verified loses `tf-date-01` and `oi-cx-02` relative to Retrieval.
5. Treat Verified’s claim-grounding metrics as answer-quality evidence only; they do not demonstrate improved SQL exact-result accuracy.
