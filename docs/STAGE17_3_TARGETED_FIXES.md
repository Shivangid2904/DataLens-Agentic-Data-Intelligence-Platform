# Stage 17.3 Targeted Fixes — Implementation and Verification

Scope: implement the five evidence-supported fixes from
`STAGE17_3_TARGETED_DIAGNOSTICS.md`, `STAGE17_3_REGRESSION_INVESTIGATION.md`,
and `STAGE17_3_SQL_ACCURACY_ANALYSIS.md`, then re-run the same 18 diagnostic
invocations (6 cases × baseline/retrieval/verified) with
`llama3.2:latest`, temperature `0.0`, `max_attempts=3`, strict comparison.

Artifacts:

- Before (pre-fix reproduction): `evaluation/results/stage17_3_targeted_baseline/`
  (copied from container `/tmp/stage17_3_targeted_diagnostics/`).
- After, round 1 (the five fixes): `evaluation/results/stage17_3_targeted_fixes_r1/`
  (container `/tmp/stage17_3_targeted_fixes_diagnostics/`).
- After, round 2 (supplementary prompt-rule experiment, reverted):
  `evaluation/results/stage17_3_targeted_fixes_r2/`
  (container `/tmp/stage17_3_targeted_fixes_r2_diagnostics/`). See §7.

`evaluation/results/` is gitignored; no historical artifacts were overwritten.

## 1. What was implemented

### Fix 1 — Temporal-series detection

Root cause: `_TEMPORAL_SERIES_RE` treated a single-period phrase such as
"during the year 2011" as a multi-period trend, so
`required_operations.order_by=true` and semantic verification demanded
`ORDER BY` on a scalar `COUNT(*)`. The correction pass then produced
`ORDER BY EXTRACT(YEAR FROM invoicedate)` which PostgreSQL rejects
(`column ... must appear in the GROUP BY clause`), turning a correct query
into `execution_failed`.

Implementation (`question_understanding.py`, `_detect_operations`): the
temporal-series signal now requires genuine multi-period/trend wording
(e.g. "by year", "per decade", "over time", "trend"); a single named period
("during the year 2011", "in 2011") sets `where=true` instead. Scalar
aggregates no longer receive a spurious `order_by` requirement.

### Fix 2 — Column/measure disambiguation

Root cause: questions naming an entity ("tracks", "missions") could be
answered from line-item or organization-level tables
(`invoiceline.unitprice` vs `track.unitprice`,
`organization_mri.success_rate` vs `missions.is_success`), and org-level
schema was exposed for mission-level questions.

Implementation:

- `question_understanding.py`: `_score_tables` now distinguishes anchored
  (non-column-only) term matches; `_detect_operations` prefers rate/ratio
  measures computed from underlying rows (`_RATE_MEASURE_RE` adds `AVG`),
  and context-table scoping keeps org-level tables out of the prompt for
  mission-level questions.
- `schema_context.py`: renders an "Analyzer-selected columns" section so
  the disambiguation signal (e.g. `track.unitprice`) reaches the prompt;
  `Requested shape` now includes `distinct`.
- `prompts.py`: new rules in both generation and correction prompts —
  entity questions compute the measure from the entity's own table; rate
  questions use underlying rows, not pre-aggregated score columns.

### Fix 3 — Evidence hygiene

Root cause: retrieved NL→SQL examples injected qualifiers the question
never stated. Confirmed case: `tf-cx-03` retrieval/verified copied the
"Which customers spent the most during 2013?" example including its
`WHERE invoicedate` 2013 predicate, producing 2013-only totals.

Implementation (`evidence_context.py`, `workflow.py` retrieve node):
`filter_evidence_for_question` drops retrieved example items whose SQL
carries unsupported qualifiers — year literals absent from the question,
quoted entity literals absent from the question, mismatched LIMITs, and
WHERE clauses with no question-side filter signal. Only prompt injection
is filtered; retrieved evidence is still recorded in full. Schema docs,
glossary entries, and non-SQL content are never filtered.

### Fix 4 — Distinct-entity semantics

Root cause: "Which launch site and country was used for missions flown by
SpaceX?" asks for the distinct set of attribute tuples, but the generated
join returned one row per mission (verified config returned 20 rows vs 5
expected).

Implementation:

- `schemas.py`: `RequiredOperations.distinct` flag.
- `question_understanding.py`: `_DISTINCT_ENTITY_RE` detects
  "which X and Y was/were used" phrasing → `distinct=true`.
- `semantic_verifier.py`: new `missing_distinct` error diagnostic when a
  distinct-set question produces no `DISTINCT`/`GROUP BY`, feeding the
  existing correction loop.
- `prompts.py`: rule to use `SELECT DISTINCT`/`GROUP BY` for set-valued
  attribute questions.

### Fix 5 — Operation detection

Root cause: comparative filters ("more than 1.00") and rate/ratio
aggregation were not reliably detected (`where=false` for tf-date-03).

Implementation (`question_understanding.py`, `_detect_operations`):
`_COMPARATIVE_FILTER_RE` sets `where=true` for "more than", "less than",
"above", "below", "over", "under", "at least", "at most"; rate/ratio
questions add `AVG` to `aggregation_functions`.

## 2. Files changed

| File | Change |
|---|---|
| `backend/src/agents/text_to_sql/schemas.py` | `RequiredOperations.distinct` field |
| `backend/src/agents/text_to_sql/question_understanding.py` | temporal-series guard, `_COMPARATIVE_FILTER_RE`, `_RATE_MEASURE_RE`, `_DISTINCT_ENTITY_RE`, anchored table scoring, context-table scoping |
| `backend/src/agents/text_to_sql/schema_context.py` | `distinct` in Requested shape; Analyzer-selected columns section; join-key-only column visibility for withheld tables |
| `backend/src/agents/text_to_sql/prompts.py` | 4 semantic rules × 2 prompts (temporal filter, distinct set, entity-table measure, rate measure, evidence hygiene) |
| `backend/src/agents/text_to_sql/evidence_context.py` | `filter_evidence_for_question` + `_unsupported_example_reason` |
| `backend/src/graph/workflow.py` | retrieve node applies evidence filter before `build_evidence_context` |
| `backend/src/agents/text_to_sql/semantic_verifier.py` | `missing_distinct` diagnostic (check E7) |
| `backend/tests/test_stage17_3_targeted_fixes.py` | new focused test module (26 tests) |

No changes to `.env`, `.kiro/`, benchmark datasets, scoring code, Stage 15
or Stage 16 files, or the frontend.

## 3. Test results

- Focused: `pytest backend/tests/test_stage17_3_targeted_fixes.py` →
  **26 passed**. Covers single-year filter vs temporal trend, catalogue
  vs line-item price, mission-level vs org-level success rate, all-time vs
  year-specific retrieved examples, requested top-N vs example limits,
  distinct entity pairs vs mission rows, and evidence filtering.
- Prompt-adjacent suites: `test_sql_generation.py`,
  `test_sql_correction.py`, `test_stage17_3_grounding.py`,
  `test_wave6_remediation.py` → 140 passed, 1 skipped.
- Full backend suite:
  `TESTING=true pytest backend/tests --ignore backend/tests/test_app_hybrid_gate.py -q`
  → **1310 passed, 38 skipped** (~443 s). (`test_app_hybrid_gate.py` is
  excluded per `docs/EVALUATION.md`; it imports an `app` module that does
  not exist in this tree.)

## 4. Before/after — all 18 invocations

Match = strict `compare_results` (unordered multiset unless noted).
"—" = no executed result.

| Case | Config | Before | After (r1) |
|---|---|---|---|
| tf-cx-03 | baseline | FAIL col count 2v3 | FAIL col count 2v3 |
| tf-cx-03 | retrieval | FAIL wrong rows (2013 filter) | FAIL col count 2v3 (anti-join, 0 rows) |
| tf-cx-03 | verified | FAIL wrong rows (2013 filter) | FAIL col count 2v3 (anti-join, 0 rows) |
| tf-date-01 | baseline | FAIL execution_failed | **MATCH** (83) |
| tf-date-01 | retrieval | **MATCH** (83) | FAIL col count 1v2 (GROUP BY invoiceid) |
| tf-date-01 | verified | FAIL execution_failed | FAIL col count 1v2 (GROUP BY invoiceid) |
| tf-date-03 | baseline | **MATCH** (213) | FAIL 103 (joined COUNT DISTINCT) |
| tf-date-03 | retrieval | FAIL 111 (`il.unitprice`) | FAIL 103 (`t.unitprice`, still joined) |
| tf-date-03 | verified | FAIL 111 (`il.unitprice`) | FAIL 103 (`t.unitprice`, still joined) |
| tf-sort-03 | baseline | FAIL ordered mismatch idx [4] | FAIL ordered mismatch idx [4] |
| tf-sort-03 | retrieval | FAIL ordered mismatch idx [4] | FAIL ordered mismatch idx [4] |
| tf-sort-03 | verified | FAIL ordered mismatch idx [4] | FAIL ordered mismatch idx [4] |
| oi-join-02 | baseline | FAIL validation_failed | **MATCH** (5 rows, DISTINCT) |
| oi-join-02 | retrieval | **MATCH** | **MATCH** |
| oi-join-02 | verified | FAIL 20 rows (no DISTINCT) | **MATCH** (5 rows, DISTINCT) |
| oi-cx-02 | baseline | FAIL validation_failed | FAIL validation_failed (CTE parse) |
| oi-cx-02 | retrieval | FAIL col count 3v4 | FAIL multiset (AVG(is_success) ✓, wrong col order/extra col) |
| oi-cx-02 | verified | FAIL validation_failed | FAIL multiset (AVG(is_success) ✓, wrong col order/extra col) |

### Exact accuracy vs completion

Canonical comparison: the `result_match` field in each run's `summary.json`
(strict policy; ordered comparison where the case defines ordering, else
unordered multiset). Denominator is 18 invocations (6 cases × 3 configs);
non-executed invocations count as non-matches.

**Baseline discrepancy (audit note):** `STAGE17_3_TARGETED_DIAGNOSTICS.md`
§1 reports "2/18 exact matches" for the same pre-fix artifact set, but its
own tf-date-03 case table records baseline as `match | count = 213`, and
the artifact `summary.json`/per-invocation `comparison` blocks show
`result_match=true` for `tf-date-03` baseline (`COUNT(*) FROM track WHERE
unitprice > 1.00` → 213). The 2/18 figure omitted that match; the
canonical before value is **3/18** (tf-date-01 retrieval, tf-date-03
baseline, oi-join-02 retrieval). The after value 4/18 is unaffected.

| Metric | Before | After (r1) |
|---|---:|---:|
| Exact-result matches | 3/18 | 4/18 |
| Completed (executed) | 13/18 | 17/18 |
| Mean latency | 55.6 s | 60.4 s |
| Median latency | 43.0 s | 47.5 s |

Per-config (after): baseline 2/6 match, retrieval 1/6, verified 1/6.
Before: baseline 1/6, retrieval 2/6, verified 0/6.

## 5. What improved

- **tf-date-01 baseline**: `missing_order_by` false positive removed;
  `COUNT(*) ... WHERE invoicedate >= '2011-01-01' AND < '2012-01-01'` → 83. ✓
- **oi-join-02 all configs**: analyzer `distinct` + `missing_distinct`
  semantic check drive the correction loop to `SELECT DISTINCT
  launch_sites.name, launch_sites.country ... WHERE organizations.name =
  'SpaceX'` → exactly the 5 expected rows. Previously baseline failed
  validation and verified returned 20 mission-level rows. ✓
- **tf-date-03 measure**: all configs now filter `t.unitprice > 1.00`
  (catalogue price) instead of `il.unitprice`; the column-disambiguation
  signal reaches the prompt. Join structure is still wrong (below).
- **oi-cx-02 measure**: retrieval/verified now compute
  `AVG(missions.is_success) ... GROUP BY launch_decade` — the correct
  mission-level rate — instead of reading `organization_mri` columns or
  failing column count. Projection order/extras still mismatch.
- **tf-cx-03 evidence hygiene**: the unsupported 2013 `invoicedate`
  predicate is gone in all configs (previously present in retrieval and
  verified). The query still fails on projection shape.
- **Completion rate**: 13/18 → 17/18. `tf-date-01` baseline/verified no
  longer die on the invalid `ORDER BY`; `oi-join-02` baseline validates.

## 6. Regressions and unresolved issues

Exact-match count rose only 3→4, and two previously-matching invocations
regressed — honest assessment: the fixes improved semantic correctness
(measure, grain, distinctness, evidence hygiene) more than they improved
strict exact-match, because `llama3.2` projection/join choices remain the
bottleneck.

- **tf-date-03 baseline regressed** (MATCH → FAIL): the same question now
  produces `COUNT(DISTINCT t.trackid) ... JOIN invoiceline ... JOIN
  invoice` (103) instead of `COUNT(*) FROM track WHERE unitprice > 1.00`
  (213). The measure column is now correct but the model adds gratuitous
  joins and DISTINCT. Analyzer correctly scopes `context_tables=['track']`
  (other tables render as `[join keys only]`), yet the model still joins.
- **tf-date-01 retrieval/verified regressed** (retrieval was MATCH): both
  now emit `i.invoiceid, COUNT(*) ... GROUP BY i.invoiceid` (83 rows of
  `(id, 1)`) instead of a scalar count, despite `group_by=false` in the
  Requested shape. Prompt-rule non-compliance, not a validator change.
- **tf-cx-03 still fails all configs**: model projects
  `firstname, lastname, total_amount` (3 cols) instead of a concatenated
  `customer_name`; retrieval/verified additionally emit a
  `LEFT JOIN ... WHERE i.invoiceid IS NULL` anti-join returning 0 rows.
  The evidence-hygiene filter removed the contaminating 2013 example
  (which had also supplied the `||` concatenation pattern), so the
  projection issue is now uniform across configs.
- **oi-cx-02 still fails all configs**: correct `AVG(is_success)` measure
  and decade grain, but SELECT column order/aliases differ from expected
  (`success_rate, launch_decade, total_missions` vs
  `launch_decade, missions, success_rate`) and `ORDER BY launch_decade`
  vs expected `success_rate DESC`; baseline additionally emits a CTE with
  no final SELECT (sqlglot parse error) on all 3 attempts.
- **tf-sort-03 unchanged**: ordered mismatch at row index [4] only —
  the documented tie-breaking ambiguity; diagnostic-only, benchmark
  definition untouched.

## 7. Round-2 prompt experiment (reverted)

A second diagnostic round added five further general prompt rules
(single-count-no-GROUP-BY, matched-table-only answers, GROUP-BY-column
projection order, name concatenation, best-period ordering). Result:
chinook SQL was byte-identical to round 1 in all 12 invocations
(`llama3.2` ignored the added rules); orbitiq was equal or worse
(`oi-cx-02` failed to execute in all 3 configs vs 2 executing in r1).
Exact matches stayed 4/18; mean latency rose to 76.8 s. The rules were
reverted; round-1 artifacts and code are the verified "after" state.
Conclusion: remaining failures are model-compliance limited — further
prompt wording alone is unlikely to move `llama3.2`; deterministic
post-processing or a stronger generator would be needed, which is beyond
this stage's scope.

## 8. Latency

| Config | Before mean | After mean |
|---|---:|---:|
| baseline | 60.6 s | 60.3 s |
| retrieval | 30.4 s | 31.9 s |
| verified | 75.8 s | 89.1 s |
| overall | 55.6 s | 60.4 s |

Verified is slower because `oi-join-02` now completes the semantic
correction loop (extra generation+validation cycle) instead of failing
early, and `oi-cx-02` burns all 3 attempts. No evidence of systematic
latency regression; per-invocation JSONs have exact figures.

## 9. Regressions summary

- `tf-date-03` baseline: MATCH → FAIL (join/DISTINCT over-generation).
- `tf-date-01` retrieval: MATCH → FAIL (GROUP BY invoiceid projection).
- `tf-cx-03` retrieval/verified: wrong-rows failure → different failure
  mode (anti-join, 0 rows); still FAIL.
- `oi-cx-02`: failure modes changed (validation → execution with correct
  measure but wrong projection); still FAIL.
- No validator, dataset, scoring, or benchmark changes; no Stage 15/16
  changes; no protected files touched; no commit or push.

## 10. Is a larger benchmark justified?

Not yet as a *success* gate. The fixes are verified correct at the
semantic level (right table/column/measure/grain/distinctness in analyzer
output and in generated SQL for the targeted cases), but strict
exact-match on six questions moved only 3→4/18 with two regressions —
the residual error is dominated by `llama3.2` instruction-following on
projection shape and join minimality, not by the diagnosed analyzer or
evidence defects. A larger benchmark would measure the same model-ceiling
noise at higher cost. Recommended next step (out of scope here): either
deterministic SQL post-processing for the identified patterns
(single-table aggregates, name concatenation, DISTINCT-set projection) or
evaluation with a stronger generator model before expanding the benchmark.

## 11. Final audit and closure (Stage 17.3)

Audit performed on the host working tree against the r1 artifacts; no
source, test, dataset, or benchmark changes were made during the audit.

### Audit findings

- All five fixes are present in the working tree: temporal-series guard
  (`_SINGLE_PERIOD_RE`), anchored table scoring + comparative/rate/distinct
  detection (`question_understanding.py`), `distinct` flag
  (`schemas.py`), analyzer-selected columns + join-keys-only rendering +
  `distinct` in Requested shape (`schema_context.py`), semantic prompt
  rules (`prompts.py`), `filter_evidence_for_question`
  (`evidence_context.py`) wired in `workflow.py`, and the `missing_distinct`
  diagnostic (`semantic_verifier.py`).
- The reverted round-2 prompt rules are genuinely absent (verified by
  grep: no "answer from the matched table alone", "do not GROUP BY the
  entity key", "concatenate them into a single name column",
  "performed best or worst", or "Project GROUP BY columns first" in
  `prompts.py` or the test module).
- r1 is the current intended state; container `/app` copies of
  `prompts.py` were re-synced after the revert.
- No unrelated changes introduced by this stage; all other modified and
  untracked files predate it and are preserved.

### Canonical metrics (strict `result_match`, denominator 18)

| Run | Exact matches | Completed | Mean latency |
|---|---:|---:|---:|
| Before (targeted diagnostics) | 3/18 | 13/18 | 55.6 s |
| After r1 (five fixes) | 4/18 | 17/18 | 60.4 s |
| After r2 (reverted prompt experiment) | 4/18 | 15/18 | 76.8 s |

The earlier "2/18" figure in `STAGE17_3_TARGETED_DIAGNOSTICS.md` was an
internal inconsistency in that document (its own case table records the
`tf-date-03` baseline match); 3/18 is canonical per `summary.json`.

### Test evidence (recorded, not rerun in audit)

- Focused: 26/26 passed (`test_stage17_3_targeted_fixes.py`; 26 tests
  collected post-revert).
- Prompt-adjacent: 140 passed, 1 skipped.
- Full suite: `TESTING=true pytest backend/tests --ignore
  backend/tests/test_app_hybrid_gate.py -q` → 1310 passed, 38 skipped
  (316 s), rerun after the prompt revert.
- Limitation: `test_app_hybrid_gate.py` was excluded per
  `docs/EVALUATION.md` (it imports an `app` module absent from this
  tree); it was not run in this stage.

### Successfully improved

- `tf-date-01` baseline: execution_failed → MATCH (temporal false
  positive removed).
- `oi-join-02`: all three configs → MATCH (distinct-set semantics +
  `missing_distinct` correction loop).
- `tf-date-03`: measure column corrected to `track.unitprice` in all
  configs (was `invoiceline.unitprice` in retrieval/verified).
- `oi-cx-02`: correct mission-level `AVG(is_success)` rate with decade
  grain in retrieval/verified (previously wrong grain/columns or
  validation failure).
- `tf-cx-03`: unsupported 2013 evidence predicate eliminated in all
  configs.
- Completion rate 13/18 → 17/18.

### Unresolved / regressions

- `tf-date-03` baseline regressed MATCH → FAIL (gratuitous joins +
  `COUNT(DISTINCT)` → 103 vs 213).
- `tf-date-01` retrieval regressed MATCH → FAIL (`GROUP BY invoiceid`
  projection despite `group_by=false`).
- `tf-cx-03` fails all configs (3-column name projection; retrieval/
  verified emit a `LEFT JOIN ... IS NULL` anti-join returning 0 rows).
- `oi-cx-02` fails all configs (correct measure, wrong SELECT column
  order/aliases and `ORDER BY`; baseline emits a CTE with no final
  SELECT).
- `tf-sort-03` unchanged (documented tie-break ambiguity;
  diagnostic-only).

### Model-compliance limitation

The residual failures are dominated by `llama3.2:latest` instruction
following — projection shape (split vs concatenated names, column
order), join minimality, and GROUP BY discipline — not by the diagnosed
analyzer/evidence defects, which are verifiably corrected in analyzer
output and in the SQL the model does produce. A round-2 prompt-rule
experiment produced byte-identical chinook SQL and equal-or-worse
orbitiq results, confirming prompt wording has hit its ceiling with
this model.

### Benchmark/test limitations

- Six questions × three configs is a targeted diagnostic, not a
  benchmark; strict exact-match is sensitive to column naming/order and
  tie-breaking.
- `tf-sort-03`'s expected result retains an unresolved tie-break
  ambiguity; it is excluded from pass/fail interpretation.
- `test_app_hybrid_gate.py` excluded (missing `app` module) — documented
  limitation, not a regression.
- Diagnostics ran on a shared dev machine; latencies are indicative,
  not controlled benchmarks.

### Closure decision

Another full benchmark is **not justified yet**: the measured delta
(3→4/18 exact, 13→17/18 completion) is within model-variance range and
the known regressions are unresolved. A larger run would quantify the
same `llama3.2` ceiling at higher cost. Recommended precondition for
Stage 17.4+: deterministic SQL post-processing for the identified
patterns (single-table aggregates, name concatenation, distinct-set
projection) or re-evaluation with a stronger generator.

**Stage 17.3 status: IMPLEMENTATION COMPLETE — ACCEPTED WITH KNOWN
LIMITATIONS.**
