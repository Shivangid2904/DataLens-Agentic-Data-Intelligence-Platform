"""
evaluation/analyze_stage17_repro.py
DataLens Stage 17 Phase 17.1 — repeated-run reproducibility analysis.

Reads the per-repetition outputs of
    run_stage16_eval.py --graph-bench --rep-index N --output-dir <dir>
(one directory per repetition) and writes a consolidated artifact set to
--output-dir (default: evaluation/results/stage17_reproducibility/).

Outputs:
    repeated_run_results.json   — flattened per-case rows, rep-tagged
    per_case_results.csv        — same rows in CSV
    reproducibility_summary.json— per dataset/config/rep metrics +
                                  cross-replicate stats + paired deltas
    reproducibility_report.md   — human-readable report
    failure_analysis.csv        — per-case failure categories
    run_metadata.json           — model/settings/commands/timestamps

No LLM or database access — pure offline aggregation. Repetition dirs may
contain stage16_eval.json (complete) or graph_ablation_partial.json
(interrupted); partial data is analysed and flagged, never discarded.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.repro_metrics import (
    ABLATIONS,
    case_metrics,
    consistency_counts,
    failure_category_counts,
    outcome_of,
    paired_config_deltas,
    replicate_stats,
)

DATASETS = ("chinook", "orbitiq")


def _load_rep(path: Path) -> Dict[str, Any]:
    """Load a repetition dir; prefer final JSON, fall back to partial."""
    final = path / "stage16_eval.json"
    partial = path / "graph_ablation_partial.json"
    src = final if final.exists() else partial
    if not src.exists():
        return {"rep_dir": str(path), "error": "no results file"}
    data = json.loads(src.read_text(encoding="utf-8"))
    data["_source_file"] = src.name
    data["_complete"] = src.name == "stage16_eval.json"
    return data


def _flatten_cases(
    rep_label: str, payload: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Flatten graph_ablation cases into rep-tagged rows."""
    rows: List[Dict[str, Any]] = []
    ga = (payload.get("sections") or {}).get("graph_ablation") or {}
    for ds in DATASETS:
        ds_data = ga.get(ds) or {}
        for ab in ABLATIONS:
            for r in (ds_data.get("cases") or {}).get(ab) or []:
                rows.append(
                    {
                        "rep": rep_label,
                        "dataset": ds,
                        "ablation": ab,
                        "id": r.get("id"),
                        "status": r.get("status"),
                        "failure_category": r.get("failure_category"),
                        "attempts": r.get("attempts"),
                        "result_match": bool(r.get("result_match")),
                        "semantic_match": bool(r.get("semantic_match")),
                        "executed": bool(r.get("executed")),
                        "execution_error": r.get("execution_error"),
                        "error_message": r.get("error_message"),
                        "latency_ms": r.get("latency_ms"),
                        "evidence_injected": r.get("evidence_injected"),
                        "verified_status": r.get("verified_status"),
                        "claims_total": r.get("claims_total"),
                        "claims_supported": r.get("claims_supported"),
                        "unverified_claims": r.get("unverified_claims"),
                        "seq": r.get("seq"),
                        "started_at": r.get("started_at"),
                        "finished_at": r.get("finished_at"),
                    }
                )
    return rows


def analyze(rep_dirs: List[Path]) -> Dict[str, Any]:
    reps: Dict[str, Dict[str, Any]] = {}
    flat_rows: List[Dict[str, Any]] = []
    for i, d in enumerate(rep_dirs, 1):
        label = f"rep{i}"
        payload = _load_rep(d)
        reps[label] = {
            "dir": str(d),
            "source": payload.get("_source_file"),
            "complete": payload.get("_complete", False),
            "timestamp": payload.get("timestamp"),
            "error": payload.get("error"),
        }
        if payload.get("error"):
            continue
        flat_rows.extend(_flatten_cases(label, payload))

    # ── Per dataset × config × rep metrics ──────────────────────────────
    per_cell: Dict[str, Any] = {}
    for ds in DATASETS:
        per_cell[ds] = {}
        for ab in ABLATIONS:
            rep_metrics = {}
            for rep in reps:
                rows = [
                    r
                    for r in flat_rows
                    if r["dataset"] == ds
                    and r["ablation"] == ab
                    and r["rep"] == rep
                ]
                rep_metrics[rep] = case_metrics(rows)
            per_cell[ds][ab] = rep_metrics

    # ── Cross-replicate stats on match_rate_of_cases ────────────────────
    cross: Dict[str, Any] = {}
    for ds in DATASETS:
        cross[ds] = {}
        for ab in ABLATIONS:
            vals = [
                per_cell[ds][ab][rep].get("match_rate_of_cases")
                for rep in reps
            ]
            comp_vals = [
                per_cell[ds][ab][rep].get("completion_rate_of_cases")
                for rep in reps
            ]
            match_comp_vals = [
                per_cell[ds][ab][rep].get("match_rate_of_completed")
                for rep in reps
            ]
            med_vals = [
                (per_cell[ds][ab][rep].get("latency") or {}).get("median_ms")
                for rep in reps
            ]
            cross[ds][ab] = {
                "match_rate_of_cases": replicate_stats(vals),
                "completion_rate_of_cases": replicate_stats(comp_vals),
                "match_rate_of_completed": replicate_stats(match_comp_vals),
                "median_latency_ms": replicate_stats(med_vals),
            }

    # ── Per-question consistency (per dataset × config) ─────────────────
    consistency: Dict[str, Any] = {}
    for ds in DATASETS:
        consistency[ds] = {}
        for ab in ABLATIONS:
            per_rep = []
            for rep in reps:
                outcomes = {
                    r["id"]: outcome_of(r)
                    for r in flat_rows
                    if r["dataset"] == ds
                    and r["ablation"] == ab
                    and r["rep"] == rep
                    and r.get("id")
                }
                per_rep.append(outcomes)
            consistency[ds][ab] = consistency_counts(per_rep)

    # ── Paired config deltas per rep (per dataset) ──────────────────────
    paired: Dict[str, Any] = {}
    for ds in DATASETS:
        rep_rows = {
            rep: [
                {**r, "rep": rep}
                for r in flat_rows
                if r["dataset"] == ds and r["rep"] == rep
            ]
            for rep in reps
        }
        paired[ds] = paired_config_deltas(rep_rows)

    # ── Failure categories (pooled across reps, per dataset × config) ───
    failures: Dict[str, Any] = {}
    for ds in DATASETS:
        failures[ds] = {}
        for ab in ABLATIONS:
            rows = [
                r
                for r in flat_rows
                if r["dataset"] == ds and r["ablation"] == ab
            ]
            failures[ds][ab] = failure_category_counts(rows)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repetitions": reps,
        "n_repetitions_loaded": len(
            [r for r in reps.values() if not r.get("error")]
        ),
        "total_case_rows": len(flat_rows),
        "per_cell": per_cell,
        "cross_replicate": cross,
        "consistency": consistency,
        "paired_deltas": paired,
        "failure_categories": failures,
    }


def _write_outputs(out_dir: Path, summary: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    flat = summary.pop("_flat_rows", [])

    (out_dir / "repeated_run_results.json").write_text(
        json.dumps(flat, indent=2, default=str), encoding="utf-8"
    )
    (out_dir / "reproducibility_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    (out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "stage": "stage17_phase17_1",
                "generated_at": summary["generated_at"],
                "repetitions": summary["repetitions"],
                "total_case_rows": summary["total_case_rows"],
                "model": "llama3.2:latest",
                "provider": "ollama",
                "max_attempts": 3,
                "max_result_rows": 1000,
                "query_timeout_seconds": 30,
                "comparison_policy": "strict",
                "command": (
                    "python evaluation/run_stage16_eval.py --graph-bench "
                    "--rep-index N --output-dir <rep_dir>  (per rep); "
                    "python evaluation/analyze_stage17_repro.py "
                    "--rep-dirs <dirs> --output-dir <out>"
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # per_case_results.csv
    cols = [
        "rep", "dataset", "ablation", "id", "status", "failure_category",
        "attempts", "result_match", "semantic_match", "executed",
        "latency_ms", "verified_status", "claims_total", "claims_supported",
        "started_at", "finished_at",
    ]
    with open(out_dir / "per_case_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in flat:
            w.writerow({c: r.get(c) for c in cols})

    # failure_analysis.csv — one row per case×rep with non-none category
    with open(out_dir / "failure_analysis.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rep", "dataset", "ablation", "id", "status", "failure_category", "error_message"])
        for r in flat:
            if r.get("failure_category") not in (None, "none"):
                w.writerow([r["rep"], r["dataset"], r["ablation"], r["id"], r["status"], r["failure_category"], r.get("error_message")])

    # reproducibility_report.md
    lines = ["# Stage 17 Phase 17.1 — Reproducibility Report", ""]
    lines.append(f"- Generated: {summary['generated_at']}")
    lines.append(f"- Repetitions loaded: {summary['n_repetitions_loaded']}")
    lines.append(f"- Case rows: {summary['total_case_rows']}")
    lines.append("")
    for ds in DATASETS:
        lines.append(f"## {ds}")
        lines.append("")
        lines.append("| Config | match/cases per rep | mean±sd | CI95 | completion mean±sd | med.lat mean |")
        lines.append("|---|---|---|---|---|---|")
        for ab in ABLATIONS:
            cell = summary["per_cell"][ds][ab]
            xs = summary["cross_replicate"][ds][ab]
            per_rep = "/".join(
                f"{cell[r].get('matches_all_cases', 0)}/{cell[r].get('cases', 0)}"
                for r in summary["repetitions"]
            )
            ms = xs["match_rate_of_cases"]
            cs = xs["completion_rate_of_cases"]
            ml = xs["median_latency_ms"]
            lines.append(
                f"| {ab} | {per_rep} | {ms.get('mean')}±{ms.get('sd')} | "
                f"[{ms.get('ci95', ['',''])[0]}, {ms.get('ci95', ['',''])[1]}] | "
                f"{cs.get('mean')}±{cs.get('sd')} | {ml.get('mean')} ms |"
            )
        lines.append("")
        lines.append("### Consistency (per question, across reps)")
        lines.append("")
        lines.append("| Config | always match | never match | inconsistent |")
        lines.append("|---|---|---|---|")
        for ab in ABLATIONS:
            c = summary["consistency"][ds][ab]
            lines.append(f"| {ab} | {c['always_match']} | {c['never_match']} | {c['inconsistent']} |")
        lines.append("")
        lines.append("### Paired deltas (matches B−A / C−A per rep)")
        lines.append("")
        for d in summary["paired_deltas"][ds]:
            lines.append(
                f"- rep {d['rep']} {d['pair']}: match_delta={d['match_delta']} "
                f"(shared {d['shared_cases']}), completion_delta={d['completion_delta']}"
            )
        lines.append("")
    (out_dir / "reproducibility_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--rep-dirs",
        required=True,
        help="Comma-separated repetition output dirs (order = rep1..N).",
    )
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    rep_dirs = [Path(p.strip()) for p in args.rep_dirs.split(",") if p.strip()]
    summary = analyze(rep_dirs)
    # Flatten rows for CSV/JSON outputs (analyze kept only aggregates).
    flat_rows: List[Dict[str, Any]] = []
    for i, d in enumerate(rep_dirs, 1):
        payload = _load_rep(d)
        if payload.get("error"):
            continue
        flat_rows.extend(_flatten_cases(f"rep{i}", payload))
    summary["_flat_rows"] = flat_rows

    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else _REPO_ROOT / "evaluation" / "results" / "stage17_reproducibility"
    )
    _write_outputs(out_dir, summary)
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
