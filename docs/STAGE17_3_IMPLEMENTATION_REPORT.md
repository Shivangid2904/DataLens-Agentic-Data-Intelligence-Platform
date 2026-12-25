# Stage 17.3 — Implementation Report: Column Grounding & Join-Path Enforcement

**Scope:** P1 (column grounding) and P2 (declared join-path enforcement) from
`docs/STAGE17_3_SQL_ACCURACY_ANALYSIS.md`. P3 (ordering/window-function
policy) is explicitly out of scope.

---

## 1. Pre-implementation findings (what already existed)

Inspection showed the pipeline was already partially grounded — the
analysis doc's P1/P2 proposals needed scoping to real gaps:

- `SQLValidator` already accepts `known_columns` + `foreign_keys` and runs
  scope-aware AST checks (`_check_columns`, `_check_join_relationships`)
  using SQLGlot `build_scope` — no regex validation, no new dependency.
- `SQLGenerator._focused_validator` / graph `validate` node already narrow
  the catalog to the question's `relevant_tables`.
- `build_schema_context` already renders every column of *context* tables,
  declared FK lines, and join paths; bridge tables are kept in context.
- Both system prompts already forbid invented tables/columns/relationships.

**Actual gaps found and addressed:**

1. **Implicit joins bypassed FK enforcement.** `_check_join_relationships`
   only inspected `exp.Join` nodes. Comma joins and `WHERE a.x = b.y`
   equijoins — semantically identical joins — were never checked, so a
   hallucinated relationship written in WHERE form passed validation.
2. **Withheld tables hid join keys.** Stage 14 `context_tables` scoping
   withholds all columns of low-score non-bridge tables from the prompt,
   yet the focused validator still permits every declared column on them.
   Join-key column names were only inferable from FK lines.
3. **Join paths lacked column detail.** The "Join paths" section listed
   table chains (`artist -> album -> track`) but not the column pairs
   needed to write each hop.
4. **Prompt did not state the equality constraint precisely.** "Join only
   with the foreign keys listed" did not explicitly cover every
   column-to-column equality or multi-hop chains.

## 2. Changes

### `backend/src/db/sql_validator.py`

- `_check_join_relationships` now also calls
  `_check_implicit_join_predicates`, which scans every `SELECT`'s own
  `WHERE` clause for `exp.EQ` predicates and applies the same
  `allowed_pairs` foreign-key rule used for explicit joins.
- New `_resolve_physical_column` returns `(source_alias, table, column)`;
  `_physical_column` is now a thin wrapper (explicit-join behavior
  unchanged).
- `_predicate_owned_by_select` ensures an equality belongs to the SELECT
  whose WHERE contains it — nested subquery/CTE predicates are checked in
  their own scope.

**Permissive-by-design cases (documented, tested):**

- Same-source comparisons (`c.firstname = c.lastname`) are row-local
  filters, not joins — skipped via source-alias comparison.
- CTE/derived-table columns don't resolve to physical tables — skipped.
- Correlated outer references aren't in inner `scope.sources` — skipped.
- Non-equality predicates, column-vs-literal, and expressions — skipped.
- Self-joins through two aliases of one table are enforced like explicit
  self-joins (consistent with existing `exp.Join` behavior).

### `backend/src/agents/text_to_sql/schema_context.py`

- `_declared_foreign_keys` is now the single source for both the "Foreign
  keys" prompt section and join-key computation (previously the FK
  collection logic lived inside `_foreign_key_lines`).
- `_join_key_columns` maps each table to its declared FK column names.
- Withheld (non-context) tables now render as
  `- <table> [join keys only]` containing **only** their declared join-key
  columns; withheld tables with no FK participation render nothing (same
  as before). Context tables are unchanged.
- "Join paths" lines now append the per-hop equality pairs, e.g.
  `(album.artistid = artist.artistid; track.albumid = album.albumid)`.

### `backend/src/agents/text_to_sql/prompts.py`

- Both `SQL_SYSTEM_PROMPT` and `SQL_CORRECTION_SYSTEM_PROMPT` gained:
  - "Column names must match the schema context exactly; do not
    abbreviate, prefix, or invent column names."
  - Join rule extended: "every column-to-column equality in a JOIN ... ON
    must match one of those declared pairs, including each hop of a
    multi-table join."

### `backend/src/agents/answer/composer.py` (drive-by sync)

The container copy was stale; synced the local citation-normalization
fix (`raw_citations` str→list) so the benchmark container matches the
working tree. No functional change to SQL generation.

## 3. Tests

New file: `backend/tests/test_stage17_3_grounding.py` — **29 tests**:

- **Column grounding (7):** qualified/unqualified/alias columns, fabricated
  column rejection with actionable error, invalid qualifier, CTE/subquery
  scope handling, aggregate expressions, Chinook↔OrbitIQ dataset isolation.
- **Declared joins (7):** explicit FK join, hallucinated join, invalid join
  column, multi-hop pass/fail, dataset-specific relationships, reversed FK
  direction.
- **Implicit joins (8):** comma join with declared FK, hallucinated WHERE
  join → `InvalidRelationshipError`, multi-hop WHERE chain, same-source
  filter allowed, column-vs-literal unaffected, CTE permissive, nested
  subquery scope, explicit-join regression.
- **Prompt visibility (5):** withheld table shows join keys only (no
  `title`), context table shows all columns, no-FK withheld table omitted,
  join-path hop columns rendered, empty `context_tables` preserves full
  columns.
- **Generator integration (2):** implicit bad join fails closed;
  retryable `InvalidRelationshipError` feeds actionable feedback into the
  correction prompt and the second attempt succeeds.

**Results:** 29/29 pass. Full backend regression:
`TESTING=true pytest backend/tests --ignore test_app_hybrid_gate.py` →
**1284 passed, 38 skipped, 0 failed** (baseline was 1255 + 29 new).

## 4. Benchmark

Methodology identical to Stage 16/17.1: `run_stage16_eval.py --graph-bench`
through the LangGraph A/B/C ablation, `llama3.2:latest`, max_attempts=3,
strict comparison, 30 s timeout, 30 Chinook + 20 OrbitIQ cases.

- Run: `--rep-index 3`, output `/tmp/stage17_3_grounding` (container),
  copied to `evaluation/results/stage17_3_grounding/`.
- Baseline for comparison: `stage16_final` + `stage17_rep1_retry` +
  `stage17_rep2_retry` (3 prior observations of the same harness).
- Prior artifacts untouched; new directory only.

<!-- BENCHMARK_RESULTS -->

## 5. Known limitations

- Implicit-join enforcement is permissive for CTE/derived-table columns
  and correlated subquery predicates (unresolvable → skipped). A
  hallucinated join hiding behind a CTE can still pass; the semantic
  verifier's disconnected-join-graph check remains the backstop.
- `NATURAL JOIN` has no ON/USING clause and remains unchecked (rare;
  documented).
- Prompt-side grounding cannot eliminate hallucination entirely — the
  validator remains the enforcement layer; the prompt changes reduce how
  often the model reaches for invalid names.
- One benchmark repetition only; llama3.2 variance means small deltas are
  not significant (per Stage 17.1 findings).
- `composer.py` sync was required for container parity; flagged here for
  reviewer awareness.

## 6. Files modified / created

**Modified:** `backend/src/db/sql_validator.py`,
`backend/src/agents/text_to_sql/schema_context.py`,
`backend/src/agents/text_to_sql/prompts.py`

**Created:** `backend/tests/test_stage17_3_grounding.py`,
`docs/STAGE17_3_IMPLEMENTATION_REPORT.md`,
`evaluation/results/stage17_3_grounding/` (benchmark artifacts)

**Container-only sync (no repo change):** the four files above plus
`backend/src/agents/answer/composer.py` were `docker compose cp`'d into the
running backend container because the image bakes source; the container
filesystem is ephemeral and the image was not rebuilt.

**Untouched:** `.env`, `.kiro/`, all Stage 15/16/17.1/17.2 artifacts,
`docs/STAGE17_3_SQL_ACCURACY_ANALYSIS.md` (original findings stand; this
report records what was implemented).
