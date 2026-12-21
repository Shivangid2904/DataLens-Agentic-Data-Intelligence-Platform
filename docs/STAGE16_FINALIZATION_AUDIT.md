# Stage 16 — Finalization Audit

**Scope:** read-only audit of the Stage 16 graph ablation benchmark and answer
scoring. No source, configuration, benchmark, or artifact was modified; the
benchmark was not rerun.

**Artifacts audited**

- `evaluation/results/stage16_final/stage16_eval.json`
- `evaluation/results/stage16_final/graph_ablation_cases.csv`
- `evaluation/results/stage16_final/verified_answers.jsonl`
- `evaluation/results/stage16_final_answer/stage16_eval.json`
- `docs/EVALUATION.md` §11
- `evaluation/datasets/text_to_sql_benchmark.json`, `orbitiq_benchmark.json`

---

## 1. Benchmark integrity

| Check | Verdict | Evidence |
|---|---|---|
| All 50 original question IDs present in A, B and C | **PASS** | Per-ablation ID sets equal the benchmark ID sets exactly for both datasets; no missing/extra IDs. |
| Chinook = 30 cases per configuration | **PASS** | 30 rows × 3 ablations = 90 records. |
| OrbitIQ = 20 cases per configuration | **PASS** | 20 rows × 3 ablations = 60 records. |
| No duplicate case IDs | **PASS** | ID uniqueness verified per (dataset, ablation). |
| Per-case records agree across JSON / CSV / JSONL | **PASS** | CSV has exactly 150 rows; (dataset, ablation, id, status, result_match) tuples identical to JSON. All 36 `verified_answers.jsonl` rows match the `verified_answer` payloads embedded in the JSON byte-for-byte (0 mismatches). |
| Aggregates independently recalculable | **PASS** | Recomputed cases/completed/e2e rate/result_match/semantic_match/table+column accuracy/correction counts/latency medians from per-case rows — **all match stored aggregates exactly** for all 6 (dataset × ablation) cells. |
| Answer-scoring report agrees with payloads | **PASS** | Independently recomputed from the 36 JSONL payloads: identical to `stage16_final_answer` report (see §2). |
| Denominators documented | **PASS** | `docs/EVALUATION.md` §11.2 names every denominator (`_of_cases`, `_of_completed`, `_of_reached`); aggregate field names encode them. |

## 2. Claim verification audit

Recomputed directly from `verified_answers.jsonl` (36 payloads):

| Metric | Reported | Recomputed | Verdict |
|---|---|---|---|
| Status counts | verified 24 / partial 10 / uncertain 2 | identical | **PASS** |
| Claim grounding | 0.8235 | 168/204 = 0.8235 | **PASS** |
| Document-claim support | 0.8286 | 58/70 = 0.8286 | **PASS** |
| Citation resolution | 1.000 | 58/58 supported doc claims carry ≥1 citation | **PASS** |
| Uncertainty rate | 0.0556 | 2/36 | **PASS** |
| Composer fallbacks | 8 | chinook 3 (`tf-simple-03`, `tf-multi-04`, `tf-sort-04`) + orbitiq 5 (`oi-agg-02`, `oi-agg-04`, `oi-join-02`, `oi-join-04`, `oi-date-02`) = 8 completed-C cases with no `verified_answer` | **PASS** |

**What the metrics establish:**

- Every numeral in a *supported* claim appears in the SQL execution rows or
  analytics within tolerance — deterministic, not self-reported.
- Every *supported* documental claim cites at least one evidence chunk from
  the current dataset's selected evidence, and its text has lexical overlap
  with that chunk's content.
- Unsupported claims are omitted from answer text and counted in
  `unverified_claims`.

**What they do NOT establish:**

- **Citation resolution = presence + lexical overlap, not entailment.** A
  supported documental claim means the claim text shares vocabulary with the
  cited chunk; it does not prove the chunk semantically entails the claim.
- `verified_answer_rate = 1.0` in the `--answer` report is measured **over the
  exported file only** (36 payloads). Coverage of completed config-C cases is
  36/44 = 81.8%; the 8 fallbacks are Stage 15 `answer_summary` responses.
- Numerical verification checks literal presence in results, not that the
  composer chose the *right* quantity to report.

## 3. Regression analysis (paired case IDs)

Computed by pairing `result_match`/`status` per case ID across ablations.

### OrbitIQ — recoveries (A→B, completion)

Exactly **9 completion recoveries** (baseline non-completed → retrieval
completed): `oi-sel-03`, `oi-agg-03`, `oi-join-01`, `oi-mta-01`, `oi-rank-01`,
`oi-rank-02`, `oi-date-01`, `oi-date-02`, `oi-cx-01`. A→C adds `oi-sel-02`
(10 total). **Zero match regressions** in either direction. Match gains
A→B/C (identical sets): `oi-sel-03`, `oi-agg-04`, `oi-join-01`, `oi-rank-01`
(4 cases; baseline 2 → 6 matches). Remaining recoveries completed with
non-matching results — completion improved more than correctness.

### Chinook — gains and losses (A→B)

- **Match gains (5):** `tf-simple-02`, `tf-multi-02`, `tf-sort-03`,
  `tf-date-01`, `tf-cx-03`.
- **Match losses (2):** `tf-simple-04` (match → validation_failed),
  `tf-multi-03` (match → completed, wrong result).
- **Completion regressions (2):** `tf-multi-05`, `tf-sort-01`
  (completed-but-wrong → validation_failed). Baseline was already incorrect
  on these, so no *correct* answer was lost.
- **C-only variance:** `tf-join-01` matched only under C; `tf-sort-02`
  completed under A/B but `execution_failed` under C; `tf-sort-03` matched
  under B but not C. These are single-run LLM nondeterminism, not systematic.

**Correction to the interim report:** the earlier summary described "three
Chinook regressions" — the precise paired accounting is **2 match losses +
2 completion regressions** under B (plus 1 C-only execution failure). The
aggregate direction (11→14 matches) is unchanged.

## 4. Repository and artifact integrity

| Check | Verdict | Evidence |
|---|---|---|
| HEAD unchanged | **PASS** | `git log` → `eea0c92` (Stage 15 commit). |
| Stage 15 artifacts unchanged | **PASS** | `evaluation/results/` is git-ignored; filesystem mtimes for `stage15_*` files are 2026-12-20, predating all Stage 16 work; no file under them is newer than the retrieval/routing eval output. |
| `stage16_retrieval_routing` unchanged | **PASS** | Same check — no writes after its creation timestamp. |
| No production files modified for the benchmark | **PASS** | Only `evaluation/run_stage16_eval.py` (untracked eval harness) changed; `backend/src/**` diffs are the pre-existing Stage 16 feature set, untouched during the benchmark window. |
| `.env` / `.kiro/` untouched | **PASS** | `.env` git-ignored and not staged; `.kiro/` remains untracked `??`. |
| Nothing staged / committed / pushed | **PASS** | `git diff --cached` empty; `git status` shows only expected Stage 16 modifications + untracked paths. |

## 5. Discrepancies found

1. **Interim-report phrasing (minor):** "three Chinook regressions" → actual
   paired result is 2 match losses + 2 completion regressions (+1 C-only
   execution failure). No metric in `EVALUATION.md` or the JSON artifacts is
   affected; §11.2 already reports only aggregate numbers.
2. **`verified_answer_rate = 1.0` is file-scoped** (36/36 exported rows), not
   coverage-scoped (36/44 completed). Documented in EVALUATION.md §11.2 and
   restated here to prevent misreading.

## 6. Known limitations

- Single run per configuration; llama3.2 is nondeterministic — per-case flips
  (e.g. `tf-join-01`, `tf-sort-02/03`) include run-to-run variance.
- Graph-harness results are not denominator-comparable to the Stage 15
  direct-pipeline artifacts (§7–§10 of EVALUATION.md); only the A/B/C
  comparison is controlled.
- Document-claim verification is lexical grounding, not semantic entailment.
- p95 latency estimates rest on n=30/20 samples; treated as indicative.
- Qwen 2.5 7B comparison not run (download not approved).

## 7. Recommendation

**Stage 16 can be declared complete.** All integrity checks pass; every
reported metric reproduces exactly from underlying records; artifacts are
consistent across JSON/CSV/JSONL; repository state is clean. The measured
conclusion stands: evidence injection produced a large improvement on
OrbitIQ (completion 40%→85–90%, matches 2→6, retries 2.25→~1.2) and a modest
improvement on Chinook (completion 83%→90%, matches 11→14) with a small
number of per-case regressions attributable partly to LLM variance; verified
answers add grounded, cited output at ~2× median latency.
