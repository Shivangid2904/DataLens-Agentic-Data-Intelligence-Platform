# Stage 17.3 — Evidence Preservation and Regression Investigation

**Type:** investigation and evidence preservation only. No application code,
datasets, expected answers, configuration, `.env`, `.kiro/`, or prior Stage
15/16/17.1/17.2 artifacts were modified. No benchmark was rerun and no LLM or
database write was performed.

---

## 1. Executive summary

- The six canonical Stage 17.3 benchmark artifacts were copied from
  `/tmp/stage17_3_grounding/` into `evaluation/results/stage17_3_grounding/`.
  All copied sizes and SHA-256 hashes match the container sources; the JSON,
  JSONL, and CSV files remain readable. The original `/tmp` artifacts were
  left in place.
- The recurring Chinook failures are **not one root cause**. They split into:
  - deterministic projection-shape failure without evidence (`tf-cx-03`
    baseline: expected 2 columns, got 3 in all four runs);
  - execution-stage failure for date filtering (`tf-date-01` baseline failed
    in all four runs after passing validation/semantic checks);
  - intermittent wrong-result after successful execution (`tf-date-03`
    Stage 17.3 retrieval/verified; verified answer reports 111 tracks instead
    of the expected 213);
  - order/tie sensitivity at the top-N boundary (`tf-sort-03` mismatches are
    isolated to row index 4 with the same count value 25).
- The Verified-mode regressions are **not caused by answer composition**.
  `compose_answer` runs only after a `completed` execution and cannot change
  SQL, status, columns, or rows. `tf-date-01` and `oi-cx-02` Verified failures
  are therefore SQL-generation/execution nondeterminism or evidence/prompt
  variance, not answer-verification effects.
- The strongest confirmed systemic issue is **analyzer over-selection plus
  missing operation signals**: reconstructed analyzer output shows
  `where=false` for the SpaceX entity filter, no DISTINCT signal for
  "which launch site and country was used", COUNT-only aggregation for a
  success-rate trend, and context tables that expose unrelated metric columns
  (`invoiceline.unitprice`, `organization_mri.mri/success_rate`, employee date
  columns) for questions that should be single-table or two-table.
- Recommendation: do **not** run another full 150-case repetition solely to
  chase these regressions. Run a small controlled reproduction for the six
  investigated cases with generated SQL, schema context, evidence block,
  attempts log, and sanitized executor error type captured.

## 2. Artifact preservation results

Source: `/tmp/stage17_3_grounding/` inside the backend container.
Destination: `evaluation/results/stage17_3_grounding/` in the repository.
`evaluation/results/` is gitignored (`.gitignore:54`), so the copied artifacts
are preserved on disk but do not appear as untracked git files.

| File | Bytes | SHA-256 | Result |
|---|---:|---|---|
| `graph_ablation_partial.json` | 513,329 | `fc1f9567fe0ea054866f6e8bf7d3c612fce45abcdff24dda8fa1f9433626202d` | size_ok + hash_ok |
| `stage16_eval.json` | 513,488 | `f10f0695924153df9c50bcd28755c816fa9811f34e4e27827e1e56fdf9947fc1` | size_ok + hash_ok |
| `stage16_eval_report.md` | 8,115 | `ff5ef7514397ab01ef592698de2f2fa21d64d63911f1fbfd4e356171985e00ba` | size_ok + hash_ok |
| `graph_ablation_cases.csv` | 15,512 | `c4d05bda3b8dc256c6ac1523ef8ea8c0bdbb08c090204b51fb998757df87d121` | size_ok + hash_ok; 150 data rows |
| `verified_answers.jsonl` | 89,426 | `972f261d8c87e89c844bbce4302fdbbb917c2dc7176392f30c2f52b1b0190265` | size_ok + hash_ok; 36 rows |
| `retrieval_per_query.csv` | 35 | `98bc0b56a9d124e3260d186f7d94baf3f92b949f0a1ce0cb6c10187869d79666` | size_ok + hash_ok; header-only |

Readability checks:

- `graph_ablation_partial.json` and `stage16_eval.json` parse as JSON.
- `verified_answers.jsonl` parses line-by-line as JSONL.
- `graph_ablation_cases.csv` parses as CSV with 150 case rows.
- `retrieval_per_query.csv` is header-only because the Stage 17.3 graph-bench
  run did not emit retrieval benchmark sections; this matches the audit.

No smoke-test or unrelated temporary artifacts were copied.

## 3. Historical comparison for investigated cases

Runs compared: `stage16_final` (S16), `stage17_rep1_retry` (R1),
`stage17_rep2_retry` (R2), and `stage17_3_grounding` (S17.3). All used
`ollama/llama3.2:latest`, `max_attempts=3`, strict comparison, and the same
A/B/C ablation definitions. `rep_index` differs (S16 absent/0, R1=1, R2=2,
S17.3=3), which changes per-case execution order only.

Status legend: `comp` = completed, `exec` = execution_failed,
`vali` = validation_failed. `E` = strict exact-result match, `X` = no match.

### Chinook `tf-cx-03` — top 5 customers by total invoice amount

| Run | Baseline | Retrieval | Verified |
|---|---|---|---|
| S16 | comp/X col 2, got 3 | comp/E | comp/E |
| R1 | comp/X col 2, got 3 | comp/E | comp/E |
| R2 | comp/X col 2, got 3 | comp/E | comp/E |
| S17.3 | comp/X col 2, got 3 | comp/X ord [0,1,2,3,4] | comp/X ord [0,1,2,3,4] |

Notes:

- Baseline fails identically in all four runs: SQL validates and executes but
  returns 3 columns instead of the expected 2. Generated SQL is not stored;
  the most likely projection is separate first/last name columns plus total,
  but that is inferred, not proven.
- Historical retrieval/verified are exact in all three prior runs.
- Stage 17.3 retrieval/verified complete but mismatch every ordered row.
  Verified answer claims report totals `27.84, 24.75, 24.75, 22.77, 22.77`
  and names `Helena Holý, Diego Gutiérrez, Madalena Sampaio, Camille Bernard,
  Michelle Brooks`, versus expected totals around `49.62 … 45.62` and different
  top customers. This is a wrong-result after successful execution, not a
  validation or answer-verification failure.

### Chinook `tf-date-01` — invoices issued during 2011

| Run | Baseline | Retrieval | Verified |
|---|---|---|---|
| S16 | exec/X col 1, got 0 | comp/E | comp/E |
| R1 | exec/X col 1, got 0 | comp/E | comp/E |
| R2 | exec/X col 1, got 0 | comp/E | comp/E |
| S17.3 | exec/X col 1, got 0 | comp/E | exec/X col 1, got 0 |

Notes:

- Baseline is a consistent execution-stage failure in all four runs. Attempt
  outcomes are `validated, semantic_failed, success`, then
  `Query execution failed.` The `column count expected 1, got 0` reason is a
  consequence of having no result columns, not a real projection mismatch.
- Retrieval is exact in all four runs. Verified was exact in S16/R1/R2 but
  failed once in S17.3 with the same generic execution error.
- Because Verified differs from Retrieval only by the post-execution answer
  composer, the S17.3 Verified regression cannot be attributed to answer
  verification; it is SQL-generation/execution nondeterminism.

### Chinook `tf-date-03` — tracks costing more than 1.00

| Run | Baseline | Retrieval | Verified |
|---|---|---|---|
| S16 | comp/E | comp/E | comp/E |
| R1 | comp/X unordered | comp/E | comp/E |
| R2 | comp/E | comp/E | comp/E |
| S17.3 | comp/E | comp/X unordered | comp/X unordered |

Notes:

- The question is mislabeled `date_conditional`; it is actually a price filter
  on `track.unitprice`.
- Stage 17.3 Verified answer claims report `111` tracks, while the expected
  result is `213`. Retrieval has the same `unordered row multiset mismatch`
  reason, but rows are not stored, so the identical 111 value is inferred for
  retrieval only.
- Reconstructed analyzer context for this question exposes both
  `track.unitprice` and `invoiceline.unitprice` as matched tables. This is a
  plausible mechanism for a grain/column-selection error, but the exact SQL is
  unavailable.

### Chinook `tf-sort-03` — top 5 albums by track count

| Run | Baseline | Retrieval | Verified |
|---|---|---|---|
| S16 | comp/X ord [4] | comp/E | comp/X ord [4] |
| R1 | comp/X ord [4] | comp/E | comp/E |
| R2 | comp/X ord [4] | comp/E | comp/X ord [4] |
| S17.3 | comp/X ord [4] | comp/X ord [4] | comp/X ord [4] |

Notes:

- Every failure is isolated to ordered row index 4. Verified-answer claims in
  all runs report counts `57, 34, 30, 26, 25`; the expected fifth row is
  `The Office, Season 3` with `25`. This strongly indicates a boundary tie at
  25 tracks where a different album title is returned in fifth place.
- `order_sensitive=true` and the reference SQL has `ORDER BY track_count DESC
  LIMIT 5` with no deterministic tiebreak, so exact match is fragile for tied
  boundary rows.

### OrbitIQ `oi-join-02` — launch site and country for SpaceX missions

| Run | Baseline | Retrieval | Verified |
|---|---|---|---|
| S16 | comp/X rows 5, got 20 | comp/X rows 5, got 20 | comp/X rows 5, got 20 |
| R1 | comp/X rows 5, got 20 | comp/X rows 5, got 20 | comp/X rows 5, got 20 |
| R2 | comp/X rows 5, got 20 | comp/X rows 5, got 20 | comp/X rows 5, got 20 |
| S17.3 | vali/X col 2, got 0 | comp/E | comp/X rows 5, got 20 |

Notes:

- Historical runs consistently return 20 rows instead of the expected 5
  distinct SpaceX sites. Rows are not stored, so whether the 20 rows are
  duplicate mission-level rows, a wrong filter, or a LIMIT artifact cannot be
  confirmed.
- Reconstructed analyzer output shows `where=false`, no DISTINCT operation,
  and `organizations` present only as a bridge table; `relevant_columns`
  omit `organizations.name`, `launch_sites.name`, and `missions.organization_id`
  even though the prompt context still renders those tables' columns when they
  are context/bridge tables.
- Stage 17.3 Baseline fails earlier with `UnknownColumnError: Column
  'launch_sites.name' does not reference an in-scope table` on all three
  attempts — consistent with qualifier/alias scope mismatch. Stage 17.3
  Retrieval is exact once; Verified repeats the historical 20-row wrong result.

### OrbitIQ `oi-cx-02` — mission success rate trend by decade

| Run | Baseline | Retrieval | Verified |
|---|---|---|---|
| S16 | vali/X col 3, got 0 | vali/X col 3, got 0 | vali/X col 3, got 0 |
| R1 | vali/X col 3, got 0 | vali/X col 3, got 0 | vali/X col 3, got 0 |
| R2 | vali/X col 3, got 0 | vali/X col 3, got 0 | vali/X col 3, got 0 |
| S17.3 | vali/X col 3, got 0 | comp/X col 3, got 4 | vali/X col 3, got 0 |

Notes:

- Historical failures are consistent validation failures:
  `UnknownColumnError: Column 'mri' does not exist on 'organizations'` in all
  three configs across S16/R1/R2.
- Stage 17.3 changes the failure shape: Baseline reports
  `Column 'launch_decade' does not exist on 'organization_mri'`; Retrieval
  finally executes but returns 4 columns instead of the expected 3; Verified
  returns to the historical `mri` on `organizations` validation failure.
- Reconstructed analyzer output shows `organization_mri` as a matched context
  table with `mri`, `success_rate`, `total_launches`, etc. visible, while the
  required operation is COUNT + GROUP BY + ORDER BY and does **not** include
  AVG for the success-rate measure. This is a confirmed prompt-level
  hallucination surface.

## 4. Chinook regression analysis

### `tf-cx-03`

- **Consistent:** Baseline projection shape is stable across all runs
  (2 expected vs 3 actual columns). This is a generation/projection issue, not
  validation or execution.
- **Configuration-specific:** Retrieval/verified were exact historically and
  wrong only in Stage 17.3. Since evidence injection is identical for
  retrieval and verified, and verified adds only post-execution composition,
  the Stage 17.3 wrong result is best explained by prompt/schema-context
  changes plus LLM variance, not by answer verification.
- **Likely pipeline stage:** SQL generation — aggregate/projection/join
  selection. The analyzer context is broad (`invoice`, `invoiceline`,
  `customer`, `track` all matched; employee join-keys only), exposing
  `invoiceline.unitprice/quantity`, `track.unitprice`, and `invoice.total`.
  The canonical measure should be `SUM(invoice.total)` grouped by customer,
  but the prompt also offers line-level and catalogue-price alternatives.
- **Confirmed vs hypothesis:** Confirmed that baseline returns 3 columns and
  Stage 17.3 retrieval/verified return wrong rows. Hypothesis: baseline emits
  first/last name plus total; Stage 17.3 emits a different aggregate or join
  (AVG, line-level unit price, or extra join). Exact SQL is not stored.

### `tf-date-01`

- **Consistent:** Baseline execution failure is 4/4. Retrieval is 4/4 exact.
  Verified is 3/4 exact with one Stage 17.3 execution failure.
- **Likely pipeline stage:** execution, with upstream cause in generated date
  predicate. The query passes AST validation and semantic verification, then
  PostgreSQL rejects it. The sanitized workflow error (`Query execution
  failed.`) and unavailable container logs prevent identifying the exact DB
  error.
- **Analyzer contribution (confirmed offline):** `year`/`date` synonyms map to
  `invoicedate`, `birthdate`, and `hiredate`, so `employee` becomes a matched
  context table and `customer` a bridge for a simple invoice count. This adds
  irrelevant date columns and join paths to the prompt.
- **Evidence effect:** Retrieval evidence likely supplies the executable
  date-range pattern (`invoicedate >= '2013-01-01' AND < '2014-01-01'` style),
  which explains why retrieval is consistently exact while baseline is not.

### `tf-date-03`

- **Intermittent:** Exact in 8 of 12 observations; wrong in R1 baseline and
  both Stage 17.3 retrieval/verified.
- **Likely pipeline stage:** SQL generation column/grain selection. The
  question needs only `track.unitprice`, but reconstructed context marks
  `invoiceline` as matched and shows `invoiceline.unitprice`, `quantity`, and
  join paths. A count over sold line items or distinct sold tracks can
  plausibly produce 111 instead of 213 catalogue tracks.
- **Confirmed vs hypothesis:** Confirmed that Stage 17.3 Verified returned a
  result whose answer claims say 111. Hypothesis: the SQL used
  `invoiceline.unitprice` or joined `track -> invoiceline`/`invoice`/
  `playlisttrack` instead of filtering `track.unitprice > 1.00` directly.

### `tf-sort-03`

- **Intermittent but patterned:** failures always mismatch only row index 4.
- **Likely pipeline stage:** ordering determinism / benchmark expectation, not
  validation or answer verification. Counts through rank 5 are stable at
  `57, 34, 30, 26, 25`; the fifth album title is the unstable cell.
- **Confirmed vs hypothesis:** Strong inference of a 25-track boundary tie.
  Not fully confirmed because actual rows/SQL are not stored; a controlled
  reproduction should verify whether multiple albums have exactly 25 tracks.

## 5. Verified-mode regression analysis

Architectural fact: in `backend/src/graph/workflow.py`, `compose_answer_node`
runs only when `status == "completed"` and returns `{**state,
"verified_answer": ...}`. It does not modify `execution`, `columns`, `rows`,
`status`, or `normalized_sql`. The benchmark compares `response.columns` and
`response.rows` independently of `verified_answer`. Therefore:

- Verified cannot cause a SQL validation failure, execution failure, or result
  mismatch by itself.
- Any retrieval→verified difference is run-to-run generation variance or
  prompt-order/rotation effects, because retrieval and verified share
  `inject_evidence=true`.

Case-level interpretation:

- `tf-date-01` Verified S17.3 execution failure: stochastic executable-SQL
  failure; same class as baseline but intermittent under evidence.
- `oi-cx-02` Verified validation failure: stochastic column hallucination;
  historical verified failed identically, and Stage 17.3 retrieval shows the
  case can reach execution when the model avoids `organization_mri` columns.
- `oi-join-02` Verified 20-row result: same wrong-result mode as historical
  retrieval/verified; Stage 17.3 retrieval shows the case is solvable when the
  generated SQL applies the SpaceX filter and DISTINCT correctly.

## 6. Pipeline stage responsible or most likely responsible

| Case | Confirmed stage evidence | Most likely responsible stage |
|---|---|---|
| `tf-cx-03` | Baseline completed with wrong column count; S17.3 retrieval/verified completed with ordered row mismatch; VA shows different totals/names | SQL generation: projection shape and aggregate/join selection |
| `tf-date-01` | Baseline/verified `execution_failed` after `validated, semantic_failed, success`; error is generic DB failure | Execution of a bad date predicate generated upstream; exact predicate unknown |
| `tf-date-03` | Completed but unordered multiset mismatch; VA reports 111 vs expected 213 | SQL generation: wrong price column/grain (`track` vs `invoiceline`/joins) |
| `tf-sort-03` | Completed; ordered mismatch only at index 4; VA counts stable incl. 25 | Ordering/tie determinism in SQL generation and benchmark expectation |
| `oi-join-02` | Historical completed with 20 vs 5 rows; S17.3 baseline validation scope error; S17.3 retrieval exact | Analyzer operation detection (`where`/DISTINCT/entity linking) + SQL generation filter/projection |
| `oi-cx-02` | Verbatim `UnknownColumnError` for `mri`/`launch_decade` on wrong tables; S17.3 retrieval executes with 4 cols | Analyzer over-selection of `organization_mri` + SQL generation column grounding |

Not responsible in the investigated cases:

- **Result comparison logic** is behaving as specified: strict order for
  `order_sensitive=true`, multiset for false, column-count/row-count reasons
  are accurate given stored outputs. The only comparison sensitivity is the
  top-N tie case (`tf-sort-03`), which is a benchmark/reference-SQL property.
- **Answer verification/composition** cannot alter SQL results (see §5).
- **Join-path enforcement** did not block the investigated valid paths; it
  correctly rejected invalid column/qualifier references in `oi-join-02`
  baseline and `oi-cx-02` failures.

## 7. Confirmed causes versus hypotheses

### Confirmed

1. Artifact preservation is complete and hash-verified (§2).
2. Case records are complete for all investigated cases across all four runs;
   no missing substitutions were found.
3. Verified-mode regressions cannot be caused by `compose_answer`; they are
   upstream SQL generation/execution variance (§5, workflow code).
4. Analyzer reconstruction reproduces the stored `relevant_tables`,
   `relevant_columns`, `context_tables`, relationships, join paths, and
   `required_operations` for the investigated questions. It shows concrete
   over-selection and missing operation signals (§8).
5. `oi-cx-02` failures include verbatim validator errors proving generated SQL
   referenced non-existent columns on in-scope tables (`organizations.mri`,
   `organization_mri.launch_decade`).
6. `oi-join-02` S17.3 baseline failure is a verbatim scope/qualifier error:
   `Column 'launch_sites.name' does not reference an in-scope table`.
7. `tf-date-03` S17.3 Verified returned a wrong count (111) after successful
   execution.
8. `tf-cx-03` S17.3 retrieval/verified returned different customers/totals
   than expected after successful execution.

### Hypotheses requiring controlled reproduction

1. Exact SQL for every historical run — generated SQL is not stored in case
   records or `attempts_log` payloads exposed to the benchmark.
2. `tf-date-01` execution failure cause — could be a timestamp/year type
   error, invalid date expression, or another runtime DB error; backend logs
   were not recoverable.
3. `tf-cx-03` S17.3 wrong totals — could be AVG instead of SUM, line-level
   `invoiceline.unitprice[*quantity]`, or an unnecessary join changing grain.
4. `tf-date-03` retrieval wrong value — same unordered mismatch as verified,
   but rows are not stored; 111 is confirmed only for verified.
5. `oi-join-02` 20-row composition — duplicates, missing DISTINCT, wrong
   filter, or added LIMIT cannot be distinguished without rows/SQL.
6. Whether Stage 17.3 code changes caused specific regressions versus LLM
   variance — only one Stage 17.3 repetition exists and SQL/prompt snapshots
   were not captured.

## 8. Recommended minimal fixes, ranked by impact and confidence

No fixes were implemented.

1. **Analyzer operation/context scoping for entity filters, measures, and
   DISTINCT** — high impact, high confidence.
   - Evidence: offline reconstruction shows `where=false` for "SpaceX",
     COUNT-only aggregation for a success-rate trend, no DISTINCT signal for
     "which launch site and country was used", and context tables exposing
     `organization_mri` metric columns for a missions-only question.
   - Smallest code area: `backend/src/agents/text_to_sql/question_understanding.py`
     (`_detect_operations`, `_score_tables`/`_select_columns`, temporal-series
     handling) and possibly `schema_context.py` context-table rendering.
   - Expected effect: reduces prompt noise and gives the generator correct
     WHERE/AVG/DISTINCT guidance for `oi-join-02`, `oi-cx-02`, `tf-date-01`,
     and `tf-date-03`.

2. **Deterministic top-N ordering/tie policy** — medium impact, high confidence
   for `tf-sort-03`.
   - Evidence: failures isolated to row index 4 with stable count 25; reference
     SQL lacks a tiebreak and `order_sensitive=true`.
   - Smallest code area: generation prompt top-N rule in
     `backend/src/agents/text_to_sql/prompts.py` (require deterministic
     tiebreak such as title/PK), and/or benchmark reference/expected handling
     in `evaluation/datasets/text_to_sql_benchmark.json` /
     `evaluation/text_to_sql_eval.py` (dataset/comparison changes need explicit
     approval).
   - Note: Stage 17.3 analysis already deferred ordering/window policy as P3;
     this case is the concrete justification to revisit it.

3. **Execution-error observability and date-predicate guidance** — medium
   impact, medium confidence.
   - Evidence: `tf-date-01` baseline fails 4/4 at execution with only generic
     `Query execution failed.`; analyzer pulls employee/customer date columns
     into a simple invoice-year count.
   - Smallest code area: retain sanitized executor error type/sqlstate in
     benchmark case records/logs (`backend/src/db/sql_executor.py`,
     `backend/src/graph/workflow.py`, `evaluation/run_stage16_eval.py`), and
     narrow date synonyms in `question_understanding.py` plus prompt guidance
     for year filters.
   - Do not log raw SQL or literals; only error class/sqlstate and hash.

4. **Aggregate/projection semantic checks for spend/top-N questions** —
   medium impact, medium confidence.
   - Evidence: `tf-cx-03` baseline projection is consistently 3 columns;
     Stage 17.3 wrong totals suggest aggregate/grain drift under a broad
     context.
   - Smallest code area: `backend/src/agents/text_to_sql/semantic_verifier.py`
     could compare AST aggregate functions/projection shape against
     `required_operations` (SUM for "spent/total", single name expression +
     total for this question), with prompt reinforcement in `prompts.py`.
   - Needs SQL capture first to avoid overfitting to a guessed failure.

5. **DISTINCT/set-valued attribute questions** — medium impact, medium
   confidence; can fold into item 1.
   - Evidence: `oi-join-02` asks for the set of sites/countries used; analyzer
     has no DISTINCT operation and `where=false`.
   - Smallest code area: same analyzer operation detection plus a prompt rule
     for "which X and Y was used" → `SELECT DISTINCT`.

## 9. Issues that cannot be resolved without controlled reproduction

- Exact generated SQL for every run/config/case (not stored).
- Exact PostgreSQL error for `execution_failed` cases (sanitized message only;
  no recoverable backend log).
- Actual result rows for completed wrong cases except where Verified-answer
  claims reveal values (`tf-date-03` = 111; `tf-cx-03` totals/names;
  `tf-sort-03` counts).
- Which evidence chunks were injected per run (`selected_evidence_count=3` is
  stored, but chunk IDs/content are not in case records).
- Whether `context_tables` differed across runs — analyzer is deterministic,
  so reconstruction should match, but live schema/retriever state was not
  captured per run.
- Causal attribution of Stage 17.3 regressions to specific code changes vs
  llama3.2 variance.

A minimal controlled reproduction should capture, per case/config:
`schema_context`, `evidence_block`/`selected_evidence`, each attempt's raw SQL
(or privacy-safe hash plus normalized SQL in a local-only debug artifact),
validator diagnostics, semantic diagnostics, executor error type/sqlstate, and
result rows for comparison.

## 10. Recommendation on another benchmark repetition

**Not justified as a full benchmark yet.**

- The investigated failures are mostly structural or stochastic-per-case; more
  repetitions will estimate variance but will not identify SQL-level root
  causes because SQL/rows/evidence snapshots are missing.
- A targeted reproduction of the six cases across baseline/retrieval/verified
  with SQL and prompt capture is higher value and much cheaper.
- If the goal is only Stage 17.3 acceptance confidence, one additional
  `--rep-index 4` run could be run later, but it should not be treated as a
  substitute for the reproduction above.

## 11. Files created/copied and git status

Created in this task:

- `docs/STAGE17_3_REGRESSION_INVESTIGATION.md` (this report)

Copied into `evaluation/results/stage17_3_grounding/` (gitignored):

- `graph_ablation_partial.json`
- `stage16_eval.json`
- `stage16_eval_report.md`
- `graph_ablation_cases.csv`
- `verified_answers.jsonl`
- `retrieval_per_query.csv`

Previously created audit report referenced by this investigation:

- `docs/STAGE17_3_GRAPH_ABLATION_AUDIT.md`

Git working tree:

- Before this task's writes, the repository already had unrelated uncommitted
  modifications and untracked Stage 17.x files; `evaluation/results/` is
  gitignored.
- After copying artifacts and creating this report, the only additional
  repository-visible file is this untracked report. No existing file was
  modified by this task, and no commit/push was performed.
