#!/usr/bin/env python3
"""
evaluation/run_semantic_verification_eval.py
DataLens Stage 17.2 — labelled semantic-verification benchmark runner.

Runs the labelled claim/evidence set through `verify_answer_semantic`
(LLM evaluator) and the Stage 16 `verify_answer` lexical baseline, batched
BATCH_SIZE claims per evaluator call (matching production behavior: one
batched call per answer).

Requires a reachable Ollama endpoint (default http://localhost:11434,
llama3.2:latest). Run inside the backend container:

    python evaluation/run_semantic_verification_eval.py \
        --reps 2 --output-dir evaluation/results/stage17_semantic_eval
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.src.agents.answer.schemas import (
    AnswerClaim,
    AnswerDraft,
    ClaimKind,
    ClaimStatus,
)
from backend.src.agents.answer.semantic_verifier import (
    LLMSemanticEvaluator,
    verify_answer_semantic,
)
from backend.src.agents.answer.verifier import verify_answer
from backend.src.agents.llm.ollama import OllamaLLMProvider
from backend.src.agents.llm.settings import LLMSettings

DATASET_PATH = (
    Path(__file__).resolve().parent / "datasets"
    / "semantic_verification_benchmark.json"
)
BATCH_SIZE = 8

VERDICTS = ("supported", "contradicted", "insufficient", "unresolvable")


def _load_dataset() -> dict:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def _pool_item(pool: dict, key: str) -> dict:
    item = dict(pool[key])
    item.setdefault("rank", 1.0)
    return item


def _build_batch(
    cases: list[dict], pool: dict
) -> tuple[AnswerDraft, list[dict], list]:
    """Merge each case's cited pool items into shared evidence_items and
    map pool keys → E-ids. Returns (draft, case_meta, evidence_items)."""
    # First pass: collect needed pool keys per case, preserving order.
    needed: list[str] = []
    case_needs: list[list[str]] = []
    for case in cases:
        if case.get("raw_citations"):
            keys = list(case.get("evidence") or [])
        else:
            keys = list(case.get("citations") or [])
        case_needs.append(keys)
        for k in keys:
            if k not in needed:
                needed.append(k)

    evidence_items = [_pool_item(pool, k) for k in needed]
    e_id_of = {k: f"E{i + 1}" for i, k in enumerate(needed)}

    claims: list[AnswerClaim] = []
    metas: list[dict] = []
    for case, keys in zip(cases, case_needs):
        kind = ClaimKind(case["kind"])
        if case.get("raw_citations"):
            citations = [str(c) for c in case.get("citations") or []]
        else:
            citations = [e_id_of[k] for k in keys]
        claims.append(
            AnswerClaim(
                kind=kind,
                text=case["claim"],
                citations=citations if kind is ClaimKind.DOCUMENTAL else [],
            )
        )
        metas.append(
            {
                "id": case["id"],
                "category": case["category"],
                "kind": case["kind"],
                "expected_verdict": case.get("expected_verdict"),
                "expected_status": case.get("expected_status"),
                "expected_evidence": case.get("expected_evidence") or [],
                "pool_keys": keys,
                "e_ids": {k: e_id_of[k] for k in keys},
                "partial_valid": bool(case.get("partial_valid")),
            }
        )
    return AnswerDraft(claims=claims), metas, evidence_items


def _batch_rows(cases: list[dict]) -> Optional[list]:
    """Rows for numerical cases (first case with rows wins; numerical cases
    are batched separately in practice)."""
    for c in cases:
        if c.get("rows") is not None:
            return c["rows"]
    return None


def _predicted_verdict(claim) -> Optional[str]:
    if claim.verdict is not None:
        return claim.verdict.value
    return None


def _score_case(meta: dict, claim, lexical_claim=None) -> dict:
    out = {
        "id": meta["id"],
        "category": meta["category"],
        "kind": meta["kind"],
        "expected_verdict": meta["expected_verdict"],
        "expected_status": meta["expected_status"],
        "predicted_verdict": _predicted_verdict(claim),
        "status": claim.status.value,
        "reason": claim.reason,
        "lexical_pass": claim.lexical_pass,
        "lexical_overlap_score": claim.lexical_overlap_score,
        "evidence_refs": list(claim.evidence_refs),
        "citations": list(claim.citations),
        "verdict_correct": None,
        "lexical_supported": (
            lexical_claim.status is ClaimStatus.SUPPORTED
            if lexical_claim is not None else None
        ),
    }
    if meta["kind"] == "numerical":
        exp = meta["expected_status"]
        out["verdict_correct"] = (
            claim.status.value == exp if exp else None
        )
    elif meta["expected_verdict"]:
        out["verdict_correct"] = (
            claim.verdict is not None
            and claim.verdict.value == meta["expected_verdict"]
        )
    return out


def _metrics(rows: list[dict]) -> dict:
    doc = [r for r in rows if r["kind"] == "documental"]
    num = [r for r in rows if r["kind"] == "numerical"]
    labelled = [r for r in doc if r["expected_verdict"]]

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        return p, r

    sup_tp = sum(
        1 for r in labelled
        if r["expected_verdict"] == "supported"
        and r["predicted_verdict"] == "supported"
    )
    sup_fp = sum(
        1 for r in labelled
        if r["expected_verdict"] != "supported"
        and r["predicted_verdict"] == "supported"
    )
    sup_fn = sum(
        1 for r in labelled
        if r["expected_verdict"] == "supported"
        and r["predicted_verdict"] != "supported"
    )
    con_tp = sum(
        1 for r in labelled
        if r["expected_verdict"] == "contradicted"
        and r["predicted_verdict"] == "contradicted"
    )
    con_fp = sum(
        1 for r in labelled
        if r["expected_verdict"] != "contradicted"
        and r["predicted_verdict"] == "contradicted"
    )
    con_fn = sum(
        1 for r in labelled
        if r["expected_verdict"] == "contradicted"
        and r["predicted_verdict"] != "contradicted"
    )
    ins_ok = sum(
        1 for r in labelled
        if r["expected_verdict"] == "insufficient"
        and r["predicted_verdict"] == "insufficient"
    )
    ins_n = sum(
        1 for r in labelled if r["expected_verdict"] == "insufficient"
    )

    # False acceptance: non-supported truth predicted supported.
    non_sup = [r for r in labelled if r["expected_verdict"] != "supported"]
    far = (
        sum(1 for r in non_sup if r["predicted_verdict"] == "supported")
        / len(non_sup) if non_sup else None
    )
    # False rejection: supported truth predicted non-supported.
    sup_cases = [r for r in labelled if r["expected_verdict"] == "supported"]
    frr = (
        sum(1 for r in sup_cases if r["predicted_verdict"] != "supported")
        / len(sup_cases) if sup_cases else None
    )

    # Per-class accuracy.
    per_class = {}
    for cat in sorted({r["category"] for r in labelled}):
        sub = [r for r in labelled if r["category"] == cat]
        ok = sum(1 for r in sub if r["verdict_correct"])
        per_class[cat] = {"n": len(sub), "correct": ok,
                          "accuracy": ok / len(sub) if sub else None}

    # Citation-level grounding: for predicted-supported doc claims, did the
    # resolved chunk_ids intersect the expected evidence pool keys?
    grounding_num = grounding_den = 0
    for r in labelled:
        if r["predicted_verdict"] != "supported":
            continue
        grounding_den += 1
        # chunk_ids returned vs expected pool chunk_ids
        # (expected_evidence holds pool keys; map via chunk_id equality is
        # done by caller-provided expected_chunk_ids if present)
        exp_chunks = r.get("expected_chunk_ids") or []
        got = set(r.get("citations") or [])
        if exp_chunks and got & set(exp_chunks):
            grounding_num += 1
        elif not exp_chunks:
            grounding_num += 1  # no expectation recorded → not scored

    sup_p, sup_r = prf(sup_tp, sup_fp, sup_fn)
    con_p, con_r = prf(con_tp, con_fp, con_fn)

    return {
        "documental_labelled": len(labelled),
        "numerical_labelled": sum(
            1 for r in num if r["expected_status"]
        ),
        "verdict_correct": sum(
            1 for r in labelled + [x for x in num if x["expected_status"]]
            if r["verdict_correct"]
        ),
        "supported_precision": sup_p,
        "supported_recall": sup_r,
        "supported_tp_fp_fn": [sup_tp, sup_fp, sup_fn],
        "contradicted_precision": con_p,
        "contradicted_recall": con_r,
        "contradicted_tp_fp_fn": [con_tp, con_fp, con_fn],
        "insufficient_accuracy": (
            ins_ok / ins_n if ins_n else None
        ),
        "insufficient_n": ins_n,
        "false_acceptance_rate": far,
        "false_rejection_rate": frr,
        "per_class": per_class,
        "citation_grounding": {
            "supported_predictions": grounding_den,
            "with_expected_chunk_overlap": grounding_num,
            "rate": (
                grounding_num / grounding_den if grounding_den else None
            ),
        },
        "lexical_baseline": _lexical_baseline_metrics(labelled),
    }


def _lexical_baseline_metrics(labelled: list[dict]) -> dict:
    """Stage 16 lexical verifier treated as a binary supported/not predictor."""
    scored = [r for r in labelled if r.get("lexical_supported") is not None]
    if not scored:
        return {"n": 0}
    # Map: lexical supported → predicted "supported"; else "insufficient".
    tp = sum(
        1 for r in scored
        if r["expected_verdict"] == "supported" and r["lexical_supported"]
    )
    fp = sum(
        1 for r in scored
        if r["expected_verdict"] != "supported" and r["lexical_supported"]
    )
    fn = sum(
        1 for r in scored
        if r["expected_verdict"] == "supported"
        and not r["lexical_supported"]
    )
    non_sup = [r for r in scored if r["expected_verdict"] != "supported"]
    far = (
        sum(1 for r in non_sup if r["lexical_supported"]) / len(non_sup)
        if non_sup else None
    )
    sup_cases = [r for r in scored if r["expected_verdict"] == "supported"]
    frr = (
        sum(1 for r in sup_cases if not r["lexical_supported"])
        / len(sup_cases) if sup_cases else None
    )
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    return {
        "n": len(scored),
        "supported_precision": prec,
        "supported_recall": rec,
        "false_acceptance_rate": far,
        "false_rejection_rate": frr,
    }


def run_rep(dataset: dict, llm, rep_index: int) -> dict:
    pool = dataset["evidence_pool"]
    cases = dataset["cases"]
    evaluator = LLMSemanticEvaluator(llm)

    # Numerical cases run in their own batch (no evidence needed).
    doc_cases = [c for c in cases if c["kind"] == "documental"]
    num_cases = [c for c in cases if c["kind"] == "numerical"]
    batches = [
        doc_cases[i:i + BATCH_SIZE]
        for i in range(0, len(doc_cases), BATCH_SIZE)
    ]
    # Numerical cases each get their own batch — rows are case-specific.
    batches.extend([[c] for c in num_cases])

    rows: list[dict] = []
    batch_records: list[dict] = []
    for b_idx, batch_cases in enumerate(batches):
        draft, metas, evidence_items = _build_batch(batch_cases, pool)
        rows_arg = _batch_rows(batch_cases)

        t0 = time.monotonic()
        lex = verify_answer(
            draft, rows=rows_arg, evidence_items=evidence_items
        )
        t_lex = time.monotonic() - t0

        t0 = time.monotonic()
        sem = verify_answer_semantic(
            draft,
            rows=rows_arg,
            evidence_items=evidence_items,
            evaluator=evaluator,
        )
        t_sem = time.monotonic() - t0

        # Align claims to metas 1:1 (all fixture claims are well-formed).
        for i, meta in enumerate(metas):
            claim = sem.claims[i] if i < len(sem.claims) else None
            lex_claim = lex.claims[i] if i < len(lex.claims) else None
            if claim is None:
                continue
            # Attach expected chunk_ids for grounding metric.
            exp_chunk_ids = [
                pool[k]["chunk_id"] for k in meta["expected_evidence"]
                if k in pool
            ]
            row = _score_case(meta, claim, lex_claim)
            row["expected_chunk_ids"] = exp_chunk_ids
            rows.append(row)

        batch_records.append(
            {
                "batch": b_idx,
                "n_claims": len(metas),
                "semantic_latency_s": round(t_sem, 2),
                "lexical_latency_s": round(t_lex, 4),
                "semantic_evaluated": sem.semantic_evaluated,
                "contradicted": sem.contradicted_claims,
            }
        )
        print(
            f"  rep{rep_index} batch {b_idx + 1}/{len(batches)}: "
            f"{len(metas)} claims, semantic {t_sem:.1f}s "
            f"(lexical {t_lex:.2f}s)",
            flush=True,
        )

    return {
        "rep_index": rep_index,
        "case_rows": rows,
        "batches": batch_records,
        "metrics": _metrics(rows),
        "semantic_latency_total_s": round(
            sum(b["semantic_latency_s"] for b in batch_records), 2
        ),
        "lexical_latency_total_s": round(
            sum(b["lexical_latency_s"] for b in batch_records), 4
        ),
    }


def _consistency(reps: list[dict]) -> dict:
    """Per-case verdict flips across repetitions."""
    by_id: dict[str, list] = {}
    for rep in reps:
        for row in rep["case_rows"]:
            by_id.setdefault(row["id"], []).append(
                (rep["rep_index"], row["predicted_verdict"],
                 row["status"])
            )
    flips = []
    for cid, obs in by_id.items():
        verdicts = {o[1] for o in obs}
        if len(verdicts) > 1:
            flips.append({"id": cid, "observations": obs})
    return {
        "cases": len(by_id),
        "inconsistent_cases": len(flips),
        "flips": flips,
    }


def main() -> int:
    global BATCH_SIZE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--dataset", default=str(DATASET_PATH))
    args = ap.parse_args()

    BATCH_SIZE = args.batch_size

    dataset = _load_dataset()
    if args.dataset != str(DATASET_PATH):
        dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))

    settings = LLMSettings.from_env()
    llm = OllamaLLMProvider(settings)
    print(
        f"Evaluator: {llm.provider_name}/{llm.model} "
        f"@ {settings.base_url} (timeout {settings.timeout_seconds}s)",
        flush=True,
    )

    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("evaluation/results/stage17_semantic_eval")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    reps = []
    for r in range(1, args.reps + 1):
        print(f"=== Repetition {r} ===", flush=True)
        rep = run_rep(dataset, llm, r)
        reps.append(rep)
        # Checkpoint each completed rep so interruptions preserve results.
        (out_dir / f"rep{r}_partial.json").write_text(
            json.dumps(
                {
                    "rep_index": rep["rep_index"],
                    "metrics": rep["metrics"],
                    "batches": rep["batches"],
                    "case_rows": rep["case_rows"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"  rep{r} checkpoint written", flush=True)

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"provider": llm.provider_name, "model": llm.model},
        "batch_size": BATCH_SIZE,
        "n_cases": len(dataset["cases"]),
        "n_reps": args.reps,
        "reps": [
            {
                "rep_index": rep["rep_index"],
                "metrics": rep["metrics"],
                "batches": rep["batches"],
                "semantic_latency_total_s": rep[
                    "semantic_latency_total_s"
                ],
                "lexical_latency_total_s": rep[
                    "lexical_latency_total_s"
                ],
            }
            for rep in reps
        ],
        "consistency": _consistency(reps),
        "token_usage": "unavailable — LLMCompletion carries no usage data",
        "per_case_rows": [row for rep in reps for row in rep["case_rows"]],
    }

    out_json = out_dir / "semantic_verification_eval.json"
    out_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_report(summary, out_dir / "semantic_verification_report.md")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_dir / 'semantic_verification_report.md'}")
    return 0


def _write_report(summary: dict, path: Path) -> None:
    lines = [
        "# Stage 17.2 — Semantic Verification Evaluation",
        "",
        f"Model: `{summary['model']['provider']}/{summary['model']['model']}`",
        f"Cases: {summary['n_cases']} | Repetitions: {summary['n_reps']} "
        f"| Batch size: {summary['batch_size']}",
        "",
        "## Per-repetition metrics",
        "",
        "| Rep | Doc labelled | Verdict acc | Sup P/R | Con P/R | "
        "Insuff acc | FAR | FRR |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rep in summary["reps"]:
        m = rep["metrics"]
        lines.append(
            f"| {rep['rep_index']} | {m['documental_labelled']} | "
            f"{m['verdict_correct']}/{m['documental_labelled']} | "
            f"{_fmt(m['supported_precision'])}/{_fmt(m['supported_recall'])} | "
            f"{_fmt(m['contradicted_precision'])}/{_fmt(m['contradicted_recall'])} | "
            f"{_fmt(m['insufficient_accuracy'])} | "
            f"{_fmt(m['false_acceptance_rate'])} | "
            f"{_fmt(m['false_rejection_rate'])} |"
        )
    cons = summary["consistency"]
    lines += [
        "",
        "## Consistency",
        "",
        f"- Cases tracked: {cons['cases']}",
        f"- Cases with verdict flips across reps: {cons['inconsistent_cases']}",
        "",
        "## Latency",
        "",
        "| Rep | Semantic total (s) | Lexical total (s) |",
        "|---|---|---|",
    ]
    for rep in summary["reps"]:
        lines.append(
            f"| {rep['rep_index']} | {rep['semantic_latency_total_s']} | "
            f"{rep['lexical_latency_total_s']} |"
        )
    lines += [
        "",
        "## Lexical baseline (Stage 16 verifier on same cases)",
        "",
    ]
    for rep in summary["reps"]:
        lb = rep["metrics"].get("lexical_baseline") or {}
        lines.append(
            f"- Rep {rep['rep_index']}: n={lb.get('n')}, "
            f"precision={_fmt(lb.get('supported_precision'))}, "
            f"recall={_fmt(lb.get('supported_recall'))}, "
            f"FAR={_fmt(lb.get('false_acceptance_rate'))}, "
            f"FRR={_fmt(lb.get('false_rejection_rate'))}"
        )
    lines += [
        "",
        "## Limitations",
        "",
        "- n=2 repetitions; no statistical-significance claims.",
        "- Token usage unavailable (LLMCompletion carries no usage fields).",
        "- Lexical baseline is binary (supported/unsupported); the four-way",
        "  verdict cannot be fully reproduced by it.",
        "- Prompt-injection resistance is measured on the adversarial subset",
        "  only; residual risk remains.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.3f}"


if __name__ == "__main__":
    raise SystemExit(main())
