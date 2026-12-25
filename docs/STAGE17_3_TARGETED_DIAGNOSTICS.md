# Stage 17.3 Targeted SQL Diagnostics

Scope: six previously investigated cases × three graph-ablation configurations, run through the real DataLens graph with Ollama `llama3.2:latest`, temperature `0.0`, `max_attempts=3`, strict comparison. Raw per-invocation JSON, `manifest.json`, and `summary.json` are under `/tmp/stage17_3_targeted_diagnostics/` (container path; a host-side copy used for analysis is under `%TEMP%\stage17_3_targeted_diagnostics_host\`).

## 1. Execution completeness

- Expected invocations: **18** (6 cases × baseline/retrieval/verified).
- Actual invocations: **18/18**. No skipped or failed diagnostic launches.
- Statuses: **13 completed**, **2 execution_failed** (`tf-date-01` baseline/verified), **3 validation_failed** (`oi-join-02` baseline, `oi-cx-02` baseline/verified).
- Exact-result matches in this reproduction: **2/18** — `tf-date-01` retrieval and `oi-join-02` retrieval.
- `schema_context` and analyzer `understanding` hashes are identical across the three configurations for every case; only the evidence block differs for retrieval/verified. Verified-mode answer composition runs only after `completed` and did not change SQL/status/rows.

## 2. Case findings

### `tf-cx-03` — "Which customers have spent the most? ... top 5"

| Config | Status | Attempts | Result | Actual vs expected |
|---|---:|---:|---|---|
| baseline | completed | 1 | column count mismatch expected 2 got 3 | `firstname, lastname, total_amount`; correct all-time totals but name split into two columns |
| retrieval | completed | 1 | ordered row mismatch all 5 rows | `customer, spend`; 2013-only totals (Helena Holý 27.84, …) vs expected all-time (49.62, …) |
| verified | completed | 1 | same as retrieval | same SQL/rows as retrieval; composer claims cite the wrong 2013 totals |

SQL:

- baseline: `SELECT c.firstname, c.lastname, SUM(i.total) AS total_amount FROM invoice i JOIN customer c ON i.customerid = c.customerid GROUP BY c.customerid ORDER BY SUM(i.total) DESC LIMIT 5`
- retrieval/verified: `SELECT c.firstname || ' ' || c.lastname AS customer, SUM(i.total) AS spend FROM customer c JOIN invoice i ON i.customerid = c.customerid WHERE i.invoicedate >= '2013-01-01' AND i.invoicedate < '2014-01-01' GROUP BY c.customerid, c.firstname, c.lastname ORDER BY spend DESC LIMIT 5`

Finding: two separate causes. Baseline chooses a 3-column projection (`firstname`, `lastname`, `total_amount`) instead of one `customer_name` + `total_spent`. Retrieval/verified copy the retrieved SQL example **"Which customers spent the most during 2013?"**, including its `WHERE invoicedate` 2013 filter and `LIMIT 10`→`LIMIT 5`; the question has no year, so all totals are wrong. Evidence contamination is confirmed for retrieval/verified; baseline projection is a separate generator/prompt issue.

### `tf-date-01` — "How many invoices were issued during the year 2011?"

| Config | Status | Attempts | Result | Actual vs expected |
|---|---:|---:|---|---|
| baseline | execution_failed | 2 | expected 1 got 0 | no rows |
| retrieval | completed | 2 | match | `num_invoices = 83` |
| verified | execution_failed | 2 | expected 1 got 0 | no rows |

Attempt history:

- All configs: attempt 1 SQL is a correct `COUNT` with `WHERE EXTRACT(YEAR FROM invoicedate)=2011`, but semantic verification returns `missing_order_by` and forces a retry.
- baseline attempt 2: `... ORDER BY EXTRACT(YEAR FROM invoicedate)` → PostgreSQL error `column "invoice.invoicedate" must appear in the GROUP BY clause or be used in an aggregate function`.
- verified attempt 2: same shape with alias `i` → `column "i.invoicedate" must appear in the GROUP BY clause or be used in an aggregate function`.
- retrieval attempt 2: `SELECT COUNT(*) AS num_invoices FROM invoice i WHERE EXTRACT(YEAR FROM i.invoicedate) = 2011 ORDER BY 1` → valid, returns 83.

Finding: exact DB error confirmed. Root cause is analyzer false-positive: `_TEMPORAL_SERIES_RE` treats "during the year 2011" as a temporal series, sets `required_operations.order_by=true`, and semantic verification then demands `ORDER BY` on a scalar `COUNT`. The correction adds an invalid non-aggregated `ORDER BY` expression; only the `ORDER BY 1` variant survives.

### `tf-date-03` — "How many tracks cost more than 1.00?"

| Config | Status | Attempts | Result | Actual vs expected |
|---|---:|---:|---|---|
| baseline | completed | 1 | match | `count = 213` |
| retrieval | completed | 1 | 213 vs 111 | `track_count = 111` |
| verified | completed | 1 | 213 vs 111 | `track_count = 111` |

SQL:

- baseline: `SELECT COUNT(*) FROM track WHERE unitprice > 1.00` → 213.
- retrieval/verified: `SELECT COUNT(t.trackid) AS track_count FROM track t JOIN invoiceline il ON t.trackid = il.trackid WHERE il.unitprice > 1.00` → 111.

Finding: confirmed wrong grain/column. The question is about catalogue `track.unitprice`; retrieval/verified join `invoiceline` and filter `il.unitprice > 1.00`, counting sales lines rather than tracks. Schema context marks both `track` and `invoiceline` as `[matched]` and exposes `invoiceline.unitprice` plus join paths (`track -> invoiceline`, `track -> invoiceline -> invoice`, `track -> playlisttrack`). Analyzer `required_operations.where=false` (misses "more than") and requested shape is `functions=COUNT` only. Retrieved evidence for this case was generic (revenue by month, tracks per genre, support reps) and did **not** mention `invoiceline`; evidence is not proven causal. Baseline had the identical schema context and chose correctly, so this is analyzer/schema-context ambiguity plus generation variance.

### `tf-sort-03` — "Which 5 albums contain the most tracks?"

| Config | Status | Attempts | Result | Actual vs expected |
|---|---:|---:|---|---|
| baseline | completed | 1 | row index 4 mismatch | fifth row `Lost, Season 1` 25 |
| retrieval | completed | 1 | row index 4 mismatch | same |
| verified | completed | 1 | row index 4 mismatch | same |

SQL (all configs equivalent): `SELECT al.title, COUNT(DISTINCT t.trackid) AS track_count FROM album al JOIN track t ON al.albumid = t.albumid GROUP BY al.title ORDER BY track_count DESC LIMIT 5`

Expected fifth row is `The Office, Season 3` (25); all three runs returned `Lost, Season 1` (25). A read-only check through the existing safe executor confirmed the tie: albums with `track_count = 25` are exactly `Lost, Season 1` (`albumid=230`) and `The Office, Season 3` (`albumid=251`). Finding: confirmed boundary tie with no deterministic `ORDER BY` tiebreak. The benchmark `reference_sql`/`expected_result` also lack a tiebreak, so the case is underdetermined under strict ordered comparison.

### `oi-join-02` — "Which launch site and country was used for missions flown by SpaceX?"

| Config | Status | Attempts | Result | Actual vs expected |
|---|---:|---:|---|---|
| baseline | validation_failed | 3 | expected 2 got 0 | no execution |
| retrieval | completed | 1 | match | 5 distinct `(site,country)` rows |
| verified | completed | 1 | expected 5 got 20* | execution `row_count=100`; response preview capped at 20 |

SQL:

- baseline (all 3 attempts same error): selects `launch_sites.name, launch_sites.country` while aliasing the table as `t2` → `UnknownColumnError: Column 'launch_sites.name' does not reference an in-scope table.` It also joins `organization_mri` unnecessarily and has no `DISTINCT`/`GROUP BY`.
- retrieval: `SELECT s.name AS site, s.country FROM missions m JOIN launch_sites s ... JOIN organizations o ... WHERE o.name = 'SpaceX' GROUP BY s.name, s.country` → 5 rows, correct.
- verified: `SELECT s.name AS site, s.country FROM missions m JOIN launch_sites s ... WHERE m.organization_id = (SELECT organization_id FROM organizations WHERE name = 'SpaceX')` → no `DISTINCT`/`GROUP BY`, returns one row per SpaceX mission (`row_count=100`, repeated sites).

Finding: SpaceX qualifier is enforced in every config. DISTINCT/site-level semantics are enforced only by retrieval (`GROUP BY s.name,s.country`). Verified enforces the filter via subquery but omits deduplication, producing launch-site fan-out. *The benchmark comparison reason says "got 20" because `response.rows` is capped at 20; the executor reported `row_count=100`.

### `oi-cx-02` — "How has the mission success rate trended by decade, and which decade performed best?"

| Config | Status | Attempts | Result | Actual vs expected |
|---|---:|---:|---|---|
| baseline | validation_failed | 3 | expected 3 got 0 | no execution |
| retrieval | completed | 1 | expected 3 got 4 | `launch_decade, missions, successes, failures` |
| verified | validation_failed | 3 | expected 3 got 0 | no execution |

Validation errors:

- baseline: `UnknownColumnError: Column 'launch_decade' does not exist on 'organization_mri'` (repeated all 3 attempts).
- verified: `UnknownColumnError: Column 'mri' does not exist on 'organizations'` (repeated all 3 attempts).

SQL:

- retrieval: `SELECT launch_decade, COUNT(*) AS missions, SUM(CASE WHEN is_success = 1 THEN 1 ELSE 0 END) AS successes, SUM(CASE WHEN is_success = 0 THEN 1 ELSE 0 END) AS failures FROM missions GROUP BY launch_decade ORDER BY launch_decade` → 8 rows; `successes/mission` equals expected `success_rate` numerically, but strict projection expects `success_rate`, not `successes`+`failures`.
- baseline/verified attempt SQL groups/filters through `organization_mri`/`organizations` and references nonexistent `organization_mri.launch_decade` or `organizations.mri`.

Finding: confirmed analyzer/schema-context over-exposure. Schema context marks `organization_mri` `[matched]` and exposes `organization_mri.success_rate`, `mri`, launch-volume columns, plus join path `missions -> organizations -> organization_mri` for a missions-only decade trend. Baseline/verified hallucinate organization-level columns; validator correctly rejects. Retrieval avoids org tables but still misses the requested `success_rate` aggregate/projection (analyzer `aggregation_functions=['COUNT']` only, despite retrieved glossary formula `SUM(is_success)::numeric / COUNT(*)`).

## 3. Baseline vs Retrieval vs Verified

- Retrieval is the only config that produced exact matches here (`tf-date-01`, `oi-join-02`).
- Verified did not improve exact-match accuracy and added large latency (`tf-cx-03` 74.5s, `tf-sort-03` 78.9s, `oi-join-02` 174.6s). For `oi-join-02` verified, the composer produced no draft (`draft_is_none`), so there was no verified answer; the wrong 100-row SQL result stands. For completed wrong cases, composer claims can cite wrong values (`tf-cx-03` claims 27.84 etc.; `tf-date-03` claims 111), i.e., answer verification does not repair SQL.
- `tf-date-01` shows retrieval can luck into a valid correction (`ORDER BY 1`) while baseline/verified add an invalid `ORDER BY EXTRACT(...)`; the difference is correction variance, not evidence quality.

## 4. Confirmed root causes vs unresolved hypotheses

Confirmed by captured SQL/validation/executor output:

1. `tf-date-01`: temporal-series false positive → forced `missing_order_by` → invalid `ORDER BY EXTRACT(YEAR ...)` → PostgreSQL GROUP BY/aggregate error. Retrieval survived via `ORDER BY 1`.
2. `tf-cx-03`: retrieval/verified copied the 2013 SQL example's date predicate; baseline emitted a 3-column name projection.
3. `tf-date-03`: retrieval/verified used `invoiceline.unitprice` join/filter (111) instead of `track.unitprice` (213); schema context exposes both `unitprice` columns.
4. `tf-sort-03`: tied `track_count=25` boundary (`Lost, Season 1` vs `The Office, Season 3`) with no deterministic tiebreak; reference/expected also lack one.
5. `oi-join-02`: verified omits `DISTINCT`/`GROUP BY` → 100 mission-level rows; retrieval uses `GROUP BY` → correct 5.
6. `oi-cx-02`: analyzer exposes `organization_mri`/org join path for a missions-only rate question; baseline/verified hallucinate nonexistent org columns; retrieval emits counts instead of `success_rate`.

Still uncertain:

- Whether retrieval evidence caused `tf-date-03`'s `invoiceline` join (evidence chunks were unrelated; same schema context existed for baseline).
- Whether `tf-cx-03` retrieval/verified would still add the 2013 filter under a different evidence ranking; the copied example is confirmed present, but selection stability is unknown.
- Exact historical SQL remains unknown; diagnostics explain plausible mechanisms consistent with recorded statuses/reasons but cannot prove identical past SQL.

## 5. Smallest justified fixes (ranked)

1. **Analyzer temporal-series guard** — tighten `_TEMPORAL_SERIES_RE`/temporal-series handling so "during the year YYYY" is a filter, not a series. High confidence, high impact for `tf-date-01`.
2. **Ranking tiebreak policy** — define a deterministic secondary `ORDER BY` for top-N questions and align benchmark `reference_sql`/`expected_result` (dataset change needs approval). High confidence for `tf-sort-03`; prompt-only may not match expected without a chosen key.
3. **Column/measure disambiguation** — for `unitprice` prefer `track.unitprice` for "tracks cost"; for OrbitIQ success-rate prefer `missions.is_success`/`AVG` or `SUM/COUNT` and do not expose `organization_mri` unless organization-level is asked. Covers `tf-date-03` and `oi-cx-02`.
4. **WHERE/operation detection gaps** — detect comparatives ("more than") and AVG/rate measures (`success rate`) in `required_operations`. Supports #3.
5. **Evidence hygiene** — prevent SQL examples with extra predicates/limits (e.g., "during 2013", `LIMIT 10`) from being copied when the question lacks those qualifiers; optionally add a semantic check for unsupported `WHERE` date predicates. Covers `tf-cx-03`.
6. **Distinct-entity enforcement** — for "which launch site/country" style questions, require `DISTINCT`/`GROUP BY` on the requested entity and detect "by <Org>" qualifiers as filters. Covers `oi-join-02`.

## 6. Recommended next step

Implement the analyzer/prompt fixes (items 1, 3–6; item 2 needs a benchmark decision), then rerun this same 18-invocation diagnostic to verify before any full benchmark. Do not run another 150-case benchmark yet.

## 7. Limitations

- One invocation per case/config; llama3.2 at temperature 0 is not guaranteed bit-stable across processes, and historical runs show same-config variance.
- Diagnostics ran inside the backend container image. All SQL-path files hash-match the host working tree; only `backend/src/agents/answer/verifier.py` differs (host has uncommitted changes), affecting `verified_answer` payloads, not SQL/status/rows.
- Benchmark comparison uses `response.rows` capped at 20; `oi-join-02` verified actual `row_count` was 100.
