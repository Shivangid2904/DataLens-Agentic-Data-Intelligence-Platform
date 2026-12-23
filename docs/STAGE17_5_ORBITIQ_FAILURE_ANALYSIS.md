# Stage 17.5 — OrbitIQ Failure Inspection (post-benchmark analysis)

Source: `evaluation/results/stage17_5_groq/per_case.jsonl` +
`evaluation/datasets/orbitiq_benchmark.json`. **No new benchmark was run.**

## Data-availability limitation

The Stage 17.5 eval harness recorded per-case status, match reason,
latency, analyzer fields (`relevant_tables`, `col_ok`, `table_ok`),
attempt outcomes, and per-call provider attribution — but **not** the
generated SQL, result columns/rows, or `attempts_log`. Failure analysis
below is therefore inferred from question + expected result + recorded
metadata, not from inspecting the emitted SQL. Generated-SQL-level
confirmation would require a re-run (out of scope).

## Case-by-case table (12 non-matches of 20)

| Case | Status | Match failure | Likely root cause (inferred) |
|---|---|---|---|
| oi-agg-02 | completed | row count 56 vs 20 | LIMIT truncation — model capped output at 20 rows; also `col_ok=False` |
| oi-agg-03 | completed | cols 3 vs 2 | Under-selection: missing `missions` COUNT alongside decade + success_rate |
| oi-join-03 | completed | cols 3 vs 2 | Under-selection: dropped organization name or site country |
| oi-join-04 | completed | unordered multiset mismatch | Join/grouping cardinality error on org × site counts |
| oi-mta-01 | completed | row count 56 vs 20 | LIMIT truncation (same as oi-agg-02) |
| oi-mta-02 | completed | cols 4 vs 3 | Under-selection: missing launches count or country |
| oi-mta-03 | completed | cols 4 vs 3 | Under-selection on `organization_mri` + `organizations` join output |
| oi-rank-01 | completed | cols 3 vs 2 | Shape mismatch: extra column returned (expected org+launches only) |
| oi-rank-02 | completed | cols 3 vs 2 | Under-selection: missing `launch_year` (or cost/payload col) |
| oi-date-02 | completed | cols 4 vs 1 | Severe under-selection: only 1 of 4 requested columns returned |
| oi-cx-01 | completed | cols 5 vs 2 | Under-selection: MRI + name returned, missing rate/launches/years |
| oi-cx-02 | generation_failed | cols 3 vs 0 | Provider error (`LLMResponseError`), no SQL produced |

## Root-cause grouping

| Category | Cases | Count |
|---|---|---:|
| Output-column under-selection (fewer columns than requested) | agg-03, join-03, mta-02, mta-03, rank-02, date-02, cx-01 | 7 |
| Output-column over-selection / wrong arity | rank-01 | 1 |
| Row-count truncation (model-added LIMIT ~20) | agg-02, mta-01 | 2 |
| Join/grouping cardinality error | join-04 | 1 |
| Provider/generation failure | cx-02 | 1 |

## Recurring patterns

1. **Dominant (7/12): missing requested output columns.** Multi-measure
   questions ("name AND rate AND count", "MRI with name and launches")
   systematically lose columns — the model satisfies the semantic
   verifier (valid, executable SQL) but under-projects the SELECT list.
   All such cases passed `semantic_verify` on attempt 1 (attempts=1.0
   across the whole run — zero retries occurred anywhere).
2. **LIMIT truncation (2/12):** expected 56 organization rows, got 20 —
   consistent with a model-inserted `LIMIT 20`/`LIMIT 100`-style cap on
   unbounded aggregation questions.
3. **Provider failure (1/12):** single non-recoverable Groq response
   error; correctly not masked by fallback.

## Recommended targeted fixes (ranked; NOT implemented)

1. **Output-column coverage check in `semantic_verify`** — compare the
   question's requested output columns (derivable from
   `understanding.relevant_columns` / expected column signals) against
   the SELECT-list arity; emit an error-severity diagnostic when the
   projection is missing requested measures, feeding the existing
   correction loop. *Impact: addresses 7/12 failures. Effort: medium —
   needs a conservative heuristic to avoid false positives.*
2. **LIMIT policy in semantic verification or validator** — flag
   `LIMIT n` where the question requests a full breakdown (no
   top-N/ranking language) as a warning/error diagnostic so the
   correction loop can remove it. *Impact: 2/12. Effort: low-medium.*
3. **Treat `LLMResponseError` as retryable once** — a single retry on
   malformed provider payloads would likely recover `oi-cx-02`-class
   failures. *Impact: 1/12 observed, general resilience. Effort: low.*
