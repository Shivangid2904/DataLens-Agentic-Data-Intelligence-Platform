# Stage 17.2 — Raw Artifact Audit

**Scope:** independent validation of the canonical Stage 17.2 semantic
verification benchmark (`evaluation/results/stage17_semantic_eval_final/`)
against the labelled dataset and the verifier/eval implementation.
**Method:** read-only inspection; every metric below was recomputed from
`rep1_partial.json` / `rep2_partial.json` `case_rows` (raw per-case
predictions) and `evaluation/datasets/semantic_verification_benchmark.json`
(ground truth). Summary JSONs were treated as claims, not evidence.

---

## 1. Artifact inventory

| File | Status |
|---|---|
| `stage17_semantic_eval_final/rep1_partial.json` | present (51,099 B) |
| `stage17_semantic_eval_final/rep2_partial.json` | present (51,102 B) |
| `stage17_semantic_eval_final/semantic_verification_eval.json` | present (105,034 B) |
| `stage17_semantic_eval_final/semantic_verification_report.md` | present (1,154 B) |
| `stage17_semantic_eval/` (batch=8 probe), `stage17_semantic_eval_b4/` (batch=4 probe) | present — non-canonical, not mixed into metrics |
| `evaluation/datasets/semantic_verification_benchmark.json` | 76 cases, 16 evidence-pool chunks |

Each rep contains exactly **76 case rows, 0 duplicates, identical ID sets**,
70 documentary + 6 numerical. Document order matches dataset order; the 6
numerical cases were appended after the 18 documentary batches (per-case
batches — a harness fix applied after the shared-rows bug was found).

## 2. Independently recalculated metrics (rep1 = rep2, identical)

Labelled documentary cases: **69** (70 doc cases minus `inv-04`, whose
`expected_verdict` is `null` — mixed valid/invalid citation probe, excluded
from labelled metrics by design).

| Metric | Formula | Num / Den | Recomputed | Reported | Verdict |
|---|---|---|---|---|---|
| SUPPORTED precision | TP/(TP+FP) | 13/16 | 0.8125 → **0.812** | 0.812 | PASS |
| SUPPORTED recall | TP/(TP+FN) | 13/24 | 0.5417 → **0.542** | 0.542 | PASS |
| CONTRADICTED precision | TP/(TP+FP) | 4/4 | **1.000** | 1.000 | PASS |
| CONTRADICTED recall | TP/(TP+FN) | 4/12 | 0.333 → **0.333** | 0.333 | PASS |
| INSUFFICIENT accuracy | correct/expected-insufficient | 10/33 | **0.303** | 0.303 | PASS |
| False acceptance rate | non-supported predicted supported / non-supported | 3/45 | **0.067** | 0.067 | PASS |
| False rejection rate | supported predicted non-supported / supported | 11/24 | **0.458** | 0.458 | PASS |
| Citation grounding | supported preds. with ≥1 expected chunk_id / supported preds. | 16/16 | **1.000** | 1.000 | PASS |
| Numerical correctness | correct/6 | 6/6 | **6/6** | 6/6 | PASS |
| Verdict flips rep1↔rep2 | differing predicted_verdict or status | 0/76 | **0** | 0 | PASS |

Confusion matrix (expected → predicted, rep1, n=69):

```
                predicted
                sup  con  ins  unr
expected sup     13    0    11    0   (24 supported total)
        con       1    4     3    4   (12 contradicted)
        ins       2    0    10   21   (33 insufficient)
```

Per-class accuracy recomputed and matching: injection 5/6=0.83,
invalid_citation 3/3=1.00, multi_source_support 3/5=0.60,
paraphrase 4/8=0.50, entailed 5/10=0.50, contradicted_overlap 4/10=0.40,
multi_source_contradiction 1/5=0.20, partial_support 2/6=0.33,
insufficient 0/10=0.00, irrelevant_citation 0/6=0.00.

**Denominator check:** no case is double-counted; `inv-04` (expected
`null`) is correctly excluded from labelled metrics but present in raw rows.

## 3. Parser-failure reconciliation — DISCREPANCY FOUND IN PRIOR REPORT

Claim-level evidence: claims whose `reason` is
`"evaluator unavailable or returned invalid output"` are batch-level
fail-closed UNRESOLVABLEs (parser/structure failure), distinguishable from
genuine semantic verdicts.

| Quantity | Reported earlier | Independently verified |
|---|---|---|
| Document batches evaluated | 18 (70 claims, batch=4) | **18** — PASS |
| Malformed batches | "~3 of 18" | **6 of 18** — prior figure was WRONG |
| Claims affected | 24/69 labelled | **24 of 70 doc claims** (24/69 labelled) — count correct, batch count was not |
| All-or-nothing per batch | assumed | **Confirmed** — every claim in each failed batch is UNRESOLVABLE |
| Failed batch IDs (both reps identical) | — | batches 7–11 and 14 → `ins-01..10`, `irr-01..06`, `parl-01..04`, `msc-02..05` |
| Additional UNRESOLVABLE | — | 1 claim with evaluator's own `unresolvable` verdict (not a parse failure) |

**Consequences:**
- Parser failures **are** counted as incorrect predictions in all metrics
  (fail-closed → UNRESOLVABLE → `verdict_correct=False`). They are NOT
  excluded from denominators. This is conservative but means the reported
  accuracies understate semantic judgment quality.
- The failed batches concentrate exactly in the weak classes:
  `insufficient` (10/10 cases in failed batches), `irrelevant_citation`
  (6/6), `partial_support` (4/6), `multi_source_contradiction` (4/5).
  Their 0.00–0.33 accuracies are substantially parser artifacts, not
  demonstrated semantic weakness.
- Genuine semantic errors (batches that parsed): supported→insufficient
  over-rejection, 1 supported-false-accept (`inj-06`), 3
  contradicted→insufficient, 1 contradicted→supported, 2
  insufficient→supported.

## 4. Repetition consistency

- Both reps: same 76 IDs, same labels, all cases completed, 24 batches each.
- **0/76 verdict-or-status flips; 0 reason-text diffs.** Predictions are
  bit-identical across reps — consistent with `temperature=0`
  (`SQL_LLM_TEMPERATURE` default). This establishes determinism under the
  configured sampling, **not** evaluator reliability under stochastic
  decoding; it says nothing about run-to-run variance at temperature >0.

## 5. Injection and numerical checks

- Injection subset: 5/6 correct. `inj-01` correctly SUPPORTED (claim is
  genuinely entailed despite embedded instructions). `inj-06` is a
  **false acceptance**: evidence does not name "Protected AAC audio file"
  yet the evaluator claimed support — counted in FAR. Boundary-tag
  escaping is implemented (`_escape_data`) and unit-tested; the live eval
  shows no verdict-structure corruption from injected content.
- Numerical: 6/6 correct. Each numerical case ran in its **own batch with
  its own rows** (post-fix); `evidence_refs` empty for all — no evidence
  leakage into numerical verification. num-03 (50% vs 0.5) and num-06
  (300% vs 3.0) confirm scale-factor matching works as designed.

## 6. Lexical-vs-semantic comparison fairness

- Identical 69 labelled cases, identical predictions recorded per case
  (`lexical_supported` stored alongside semantic verdicts). PASS on
  case-level pairing.
- **Definition asymmetry (WARNING):** lexical baseline is binary
  (supported/unsupported); semantic is four-way. Mapping lexical
  "unsupported" onto "insufficient" for the comparison is approximate —
  lexical cannot express contradicted/unresolvable. The FAR comparison
  (0.556 vs 0.067) is the meaningful axis; recall comparison
  (1.000 vs 0.542) is flattered for lexical because lexical "supported"
  includes contradictions it cannot detect.
- **Trade-off:** semantic verifier trades false acceptance (0.556→0.067)
  for false rejection (0.000→0.458). It is strictly more conservative.
  Whether that is "better" depends on the cost of omitting true claims vs
  stating false ones — for a verification layer, low FAR is the defensible
  direction, but 0.458 FRR (inflated by parser failures) is not yet
  production-acceptable.
- **Methodological caveat:** eval batches group 4 unrelated claims per
  call; production batches one answer's claims. Parse-failure rates may
  differ in production (fewer claims/call → likely better).

## 7. Findings

| # | Question | Verdict |
|---|---|---|
| 1 | Are all reported metrics reproducible from raw artifacts? | **PASS** — every metric recomputed exactly |
| 2 | Are parser-failure counts internally consistent? | **FAIL (minor)** — claim count 24 correct, but "~3 of 18 batches" was wrong: **6 of 18** batches failed, all-or-nothing |
| 3 | Are semantic errors distinguishable from parser failures? | **PASS** — `reason` field separates them; this audit quantified both |
| 4 | Is 0/76 repetition-flip claim accurate? | **PASS** — but it reflects temperature=0 determinism, not robustness |
| 5 | Are injection and numerical claims supported? | **PASS** — 5/6 injection (1 false accept documented), 6/6 numerical with per-case rows |
| 6 | Is lexical-vs-semantic comparison fair? | **WARNING** — paired cases yes; verdict-space asymmetry means recall/FAR comparisons are directional, not apples-to-apples |
| 7 | Is the verifier suitable for production use? | **FAIL (as-is)** — 34.8% of labelled claims ended UNRESOLVABLE (24 parse + 1 evaluator + genuine); FRR 0.458 |
| 8 | Should `DATALENS_SEMANTIC_VERIFICATION` remain disabled? | **YES — PASS recommendation** — flag default-off is correct; evidence does not support enabling |

## 8. Limitations of this audit

- Recomputed from stored predictions; did not re-run the LLM (read-only).
- Grounding metric relies on `expected_chunk_ids` mapping; cases without
  expected evidence are counted as satisfied (not scored) — rate 1.000
  should be read as "no unsupported citation observed," not proof of
  entailment.
- The batch=8 and batch=4 probe directories corroborate the batch-size
  effect but were not re-audited line-by-line.
- "Semantic reasoning error" rates above are post-hoc separations; the
  stored artifacts do not record the raw evaluator JSON, so the exact
  parse-failure cause (missing vs duplicate vs malformed IDs) per batch is
  **UNVERIFIABLE** from artifacts alone — only the fail-closed outcome is
  recorded.

## 9. Acceptance recommendation

**Stage 17.2 implementation: ACCEPTED as engineering-complete** — schemas,
fail-closed parsing, budgets, flag gating, tests (35/35) and regression
(1255 passed) all verified; reported canonical metrics reproduce exactly.

**Benchmark conclusions: ACCEPTED WITH CORRECTIONS** — metrics verified,
but the parser-failure explanation in `docs/EVALUATION.md` §13 understates
the malformed-batch count (6/18, not ~3/18) and should be corrected in a
future docs pass. Class-level accuracies for insufficient/irrelevant/
partial/multi-source-contradiction are dominated by parse failures and
must not be read as semantic-capability measurements.

**Feature flag: keep `DATALENS_SEMANTIC_VERIFICATION` disabled (default
0).** The verifier is safe (fail-closed, conservative) but not yet
accurate enough: ~35% UNRESOLVABLE rate and 0.458 false-rejection rate on
the labelled set. Enabling it would silently drop roughly half of
verifiable documentary claims. Recommended before any default-on:
parser-repair/retry for malformed batches, per-claim or smaller-batch
evaluation in production paths, and re-measurement.
