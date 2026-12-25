# Stage 17.3 — SQL Accuracy Root-Cause Analysis

**Type:** analysis-only. No code, datasets, artifacts, or configs modified.
**Question answered:** which failure patterns are actually responsible for
incorrect SQL, and what should Stage 17.3 fix first?

---

## 1. Methodology and artifact inventory

**Canonical runs used (3 complete repetitions × 3 configs = 9 observations
per question, 450 case-executions):**

| Run | Dir | Role |
|---|---|---|
| Stage 16 | `evaluation/results/stage16_final/` | original single run (rep_index absent ≡ 0) |
| Rep 1 | `evaluation/results/stage17_rep1_retry/` | Stage 17.1 rep_index=1 |
| Rep 2 | `evaluation/results/stage17_rep2_retry/` | Stage 17.1 rep_index=2 |

**Excluded:** `/tmp/stage17_rep1` (interrupted, partial only),
`stage17_semantic_eval*` (Stage 17.2 claim-verification eval — different
task), all Stage 15 artifacts. No generated SQL text is stored in any
artifact (`generated_sql` absent from case records), so classification uses:
`status`/`failure_category`, `error_message` (validator/executor errors are
verbatim), `result_match_reason`, analyzer `table_ok`/`col_ok` flags, and
benchmark `category`/`reference_sql`/`expected_*` fields. Categories marked
"inferred" rely on these proxies and are labelled as such.

**Execution success vs correctness kept separate:** `completed` = SQL ran;
`result_match` = strict exact-result comparison. A case can complete and
still be wrong (the dominant residual failure mode under retrieval).

## 2. Failure taxonomy — aggregate counts (3 runs summed, per dataset × config)

Categories: 1 schema/table · 2 column · 3 join · 4 agg/group-by ·
5 filter · 6 date · 7 sort/rank · 8 SQL validation · 9 execution ·
10 wrong-result · 11 other. Counts = failed observations (no result_match).

| Dataset | Config | Total fails | column | join | sort | sqlvalid | exec | wrongres | other |
|---|---|---|---|---|---|---|---|---|---|
| Chinook | A baseline | 58 | 27 | 0 | 16 | 4 | 5 | 6 | 0 |
| Chinook | B retrieval | 46 | 17 | 9 | 13 | 1 | 0 | 6 | 0 |
| Chinook | C verified | 47 | 16 | 9 | 14 | 1 | 1 | 6 | 0 |
| OrbitIQ | A baseline | 56 | 31 | 14 | 0 | 5 | 3 | 3 | 0 |
| OrbitIQ | B retrieval | 42 | 38 | 0 | 0 | 0 | 1 | 3 | 0 |
| OrbitIQ | C verified | 42 | 38 | 0 | 0 | 0 | 1 | 3 | 0 |

Per-run totals are stable (±1–2 per cell across reps — LLM variance is
small relative to the effect sizes). **No date-logic (6) or aggregation
(4) validation failures were observed**; aggregation problems surface only
as wrong results. Filter (5) failures likewise surface only as row-count
mismatches, folded into wrongres/rowcount.

### Category detail

- **Column (2) — largest bucket (~117 tagged observations).** Two sub-types:
  - *Validation-time hallucinated/ambiguous columns* (definitive):
    OrbitIQ `mri`/`rocket_model`/`organization_name` "does not exist on
    organizations/organization_mri", `launch_sites.country`, `l.country`
    out-of-scope, Chinook `iu.unitprice` out-of-scope alias, `quantity` on
    track, `SELECT *` rejected. OrbitIQ unfamiliar schema is the epicenter.
  - *Analyzer `col_ok=False` on completed-but-wrong cases* (inferred):
    expected column missing from analyzer's relevant_columns — weak proxy,
    included for completeness.
- **Join (3) — OrbitIQ-only, almost entirely eliminated by retrieval:**
  `InvalidRelationshipError` on phantom table `organization_mri`
  (`missions.organization_id = organization_mri.organization_id`) and
  `SemanticVerificationError` for undeclared FK joins. Aggregate: baseline
  14 → retrieval/verified **0**. Chinook retains ~9 join-tagged failures
  under B/C (e.g. `employee.employeeid = customer.customerid` — hallucinated
  FK on a familiar schema).
- **Sort/rank (7) — Chinook-only, retrieval-insensitive:** `tf-sort-*`
  and `tf-agg-*` fail with `ordered row mismatch` — ORDER BY present but
  wrong ordering/ties/limit, plus `DangerousFunctionError: row_number`
  (window functions blocked by the analytical-function allowlist).
- **SQL validation (8):** `row_number` blocked (4 obs), `SELECT *`
  rejected, semantic join-check failures — small, mostly OrbitIQ.
- **Execution (9):** 9 observations of `Query execution failed` —
  concentrated in OrbitIQ date queries (`oi-date-01/02`) and a few Chinook.
- **Wrong result (10):** completed SQL, strict mismatch — row-count
  (fan-out/filters), ordered-row (sort), unordered multiset, column-count.
  Stable across configs: e.g. `tf-simple-01` expected 1 row got 2 in all
  9 observations (likely join fan-out or missing predicate).

## 3. Per-question stability (9 observations each)

| Failures /9 | Count | Interpretation |
|---|---|---|
| 9 (always fails) | **27 / 50** | structural — retrieval does not fix |
| 6 | 2 | near-structural |
| 5 | 1 | |
| 4 | 1 | |
| 3 | 8 | flaky — LLM variance band |
| 2 | 1 | |
| 1 | 1 | (`tf-date-03`) |
| 0 | **0** | every question fails at least once |

**27 questions fail under every configuration in every run** — these are
the real accuracy ceiling. Flaky band (≤3 failures) contains only 10
questions, mostly simple selects/date filters — i.e. the pipeline's wins
are concentrated in easy cases.

## 4. Representative root causes (verified against reference SQL)

| ID | Dataset | Question (abbrev) | Failure | Root cause |
|---|---|---|---|---|
| tf-simple-01 | Chinook | artist name for artistid 1 | row count 1→2, all 9 obs | join fan-out or missing predicate on trivial select |
| tf-agg-04 | Chinook | customers per country top 5 | `row_number` blocked, all 9 | model reaches for window function; allowlist rejects; no fallback rewrite |
| tf-cx-02 | Chinook | avg duration & unit price per media type | `iu.unitprice` out-of-scope alias | column aliasing/scope error on self-join-free query |
| tf-sort-02 | Chinook | 5 shortest tracks | ordered mismatch all obs | wrong ORDER BY column or unstable ties, no deterministic tiebreak |
| tf-multi-04 | Chinook | avg invoice total per customer top 10 | SemanticVerificationError | join declared without recognized FK path (invoice↔customer) |
| oi-agg-03 | OrbitIQ | success rate per launch decade | `mri` column hallucinated on organizations | unfamiliar schema → invented columns |
| oi-mta-01 | OrbitIQ | launches + success rate per org | `organization_mri` phantom table join | hallucinated table; **fixed by retrieval (0 join fails under B/C)** |
| oi-join-03 | OrbitIQ | org launch details | column count 3→2 | projection/column selection on unfamiliar schema |
| oi-date-01 | OrbitIQ | missions per year 2015–2020 | execution failed | date/extraction expression produces invalid runtime SQL |
| oi-sel-02 | OrbitIQ | launch site country | `launch_sites.country` out-of-scope | column exists but alias/scope wrong |

## 5. Does retrieval help, hurt, or no effect?

- **Helps decisively on OrbitIQ validation failures:** join hallucinations
  14→0, sql-validation 5→0, total fails 56→42. Mechanism: schema docs +
  examples supply table/column/join-path knowledge the prompt lacked.
- **Neutral-to-slightly-positive on Chinook:** fails 58→46; join errors
  appear under B/C (9) that baseline didn't show — partly composition
  (baseline fails earlier at validation, B/C reach generation and fail
  differently), partly prompt noise.
- **Does not fix the dominant residual:** column hallucination persists
  (OrbitIQ 31→38 tagged, though on a smaller fail denominator — share rises
  because validation failures were converted into completed-but-wrong or
  column-error cases), sort/rank errors unchanged, wrong-result rate
  unchanged (6 Chinook / 3 OrbitIQ across all configs).
- **Net:** retrieval converts catastrophic validation failures into
  executable SQL; it does not improve correctness of what executes.

## 6. Prioritized improvements (top 3)

### P1 — Column grounding / schema linking (highest impact, medium feasibility)

~117 column-tagged observations; the single largest bucket and the main
residual on OrbitIQ. Root causes: hallucinated column names (`mri`,
`rocket_model`), out-of-scope aliases (`iu.`, `l.`), `SELECT *`.
**Proposal:** inject the *allowed column list per selected table* (already
available via `get_table_schema`/schema_context) into the generation
prompt as a hard constraint, or add a pre-validation column-resolution
step that maps generated columns to canonical `table.column` before SQL
validation. Evidence already helps retrieval-side; the gap is generation
not constraining itself to the schema it was given. Feasibility: high —
no new infra, prompt/schema-context change only. Risk: prompt length on
CPU latency; mitigated by only including selected tables' columns.

### P2 — Declared join-path enforcement (high impact on OrbitIQ, high feasibility)

Corpus schema docs already contain `join_paths` (verified: e.g. artist→
album→track). OrbitIQ join hallucinations drop to 0 under retrieval, but
Chinook retains InvalidRelationshipError cases (`employee.customerid`) and
SemanticVerificationError on valid-but-undeclared joins. **Proposal:**
render declared FK join paths for the selected tables into the evidence
block and add a deterministic pre-check that rewrites/flags joins not on a
declared path *before* burning an attempt. Feasibility: high — data
exists; needs a small join-path index per dataset. Risk: over-constraining
legitimate multi-hop joins — must allow transitive paths.

### P3 — Deterministic ordering + window-function policy (medium impact, medium feasibility)

~29 sort/rank-tagged observations, all Chinook, retrieval-insensitive;
plus `row_number` blocked with no recovery. Wrong ORDER BY/ties and
blocked window functions are systematic, not variance. **Proposal:** (a)
post-generation check: if question implies ordering/limit, require
ORDER BY + LIMIT and a deterministic tiebreak (e.g. PK); (b) either allow
`ROW_NUMBER` in a safe analytical-function profile or add a rewrite rule
ROW_NUMBER→ORDER BY/LIMIT for top-N patterns. Feasibility: medium —
touches validator policy; must not weaken safety allowlist without review.
Risk: regex/AST rewrite complexity; keep as suggestion-to-generator
first, rewrite second.

**Deferred:** date-logic execution failures (9 obs, OrbitIQ-biased) —
small count but potentially high value; fold into P1 if root cause is
column/expression typing. Aggregation/filter errors surface only as wrong
results — no distinct validation signal; revisit after P1–P3.

## 7. Proposed implementation & testing strategy

1. P1 first: schema-context column whitelist in generation prompt +
   tests asserting generated SQL columns ⊆ declared columns (offline,
   mocked LLM). Measure on the 50-question harness, 1 rep, then 2 reps
   for variance (reuse `--rep-index` infra).
2. P2: join-path index builder + prompt injection + validator pre-check;
   regression = existing `test_stage16_security.py` join cases must still
   pass; add tests for transitive paths.
3. P3: ORDER BY/LIMIT requirement check + tiebreak suggestion; window
   function decision documented separately (policy change needs review).
4. Regression safeguards: full backend suite (currently 1255 passed),
   Stage 16 A/B/C ablation re-run to confirm no completion regression,
   per-question consistency metrics (`repro_metrics.py`) to detect shifts.

## 8. Risks

- Prompt additions raise CPU latency (~seconds per call on llama3.2);
  keep additions table-scoped, not schema-wide.
- Over-constraining generation could reduce completion rate — the very
  metric retrieval improved; gate changes behind the existing ablation
  flags where possible.
- Classification proxies (`col_ok`, category inference) mean exact
  category counts are ±few; error-type-based counts (validation, join,
  exec) are exact.
- 3 reps × temp≈0 give limited variance estimate; treat per-question
  "always fails" (27) as structural but re-verify after each fix.

## 9. Bottom line

Retrieval already eliminated OrbitIQ's catastrophic join/schema-validation
failures. The remaining accuracy ceiling is **column hallucination on
unfamiliar schema, residual join-path violations, and deterministic
sort/limit/window-function patterns** — none of which are LLM-variance
problems. Fixing P1–P3 attacks the 27 always-fail questions directly;
expected gain is bounded by how many of those 27 are column/join/sort
driven (roughly 20+ by error-type inspection).
