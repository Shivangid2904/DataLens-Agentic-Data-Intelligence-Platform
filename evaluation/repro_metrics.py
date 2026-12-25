"""
evaluation/repro_metrics.py
DataLens Stage 17 Phase 17.1 — pure metrics for repeated-run analysis.

All functions are deterministic, side-effect free, and unit-tested in
backend/tests/test_stage17_repro.py. They consume per-case rows produced by
run_stage16_eval.py --graph-bench (one row per question × configuration ×
repetition) and produce replicate-level and cross-replicate statistics.

Conventions:
- "match"        = strict ordered result_match == True (exact-result).
- "completed"    = graph status == "completed".
- Rates are always returned with their denominator recorded alongside.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

ABLATIONS = ("baseline", "retrieval", "verified")

# t-critical values (two-sided 95%) for small replicate counts.
# df = n - 1. Falls back to the normal value 1.96 for df >= 30.
_T_CRIT_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    20: 2.086,
    30: 2.042,
}


def _t_crit(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df < 30:
        # nearest tabulated df above
        for d in sorted(_T_CRIT_95):
            if d > df:
                return _T_CRIT_95[d]
    return 1.96


def outcome_of(row: Mapping[str, Any]) -> str:
    """Classify one case row into a comparable outcome label."""
    if row.get("result_match"):
        return "match"
    status = row.get("status") or "unknown"
    return {
        "completed": "completed_no_match",
        "execution_failed": "execution_failed",
        "validation_failed": "validation_failed",
        "semantic_failed": "semantic_failed",
        "generation_failed": "generation_failed",
        "abstained": "abstained",
    }.get(status, status)


def case_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Per-(dataset, config, rep) metrics with explicit denominators."""
    n = len(rows)
    if not n:
        return {"cases": 0}
    completed = [r for r in rows if r.get("status") == "completed"]
    matches = [r for r in rows if r.get("result_match")]
    match_completed = [
        r for r in completed if r.get("result_match")
    ]
    executed = [r for r in rows if r.get("executed")]
    exec_failed = [
        r for r in rows if r.get("status") == "execution_failed"
    ]
    valid_failed = [
        r for r in rows if r.get("status") == "validation_failed"
    ]
    attempts = [float(r.get("attempts") or 0) for r in rows]
    lat = [float(r["latency_ms"]) for r in rows if r.get("latency_ms")]
    lat_sorted = sorted(lat)

    def _median(xs: Sequence[float]) -> Optional[float]:
        return statistics.median(xs) if xs else None

    def _p95(xs: Sequence[float]) -> Optional[float]:
        if not xs:
            return None
        # Nearest-rank p95 (consistent with retrieval_metrics.latency_stats).
        import math as _m

        idx = max(0, _m.ceil(0.95 * len(xs)) - 1)
        return xs[min(idx, len(xs) - 1)]

    return {
        "cases": n,
        "completed": len(completed),
        "completion_rate_of_cases": round(len(completed) / n, 4),
        "executed": len(executed),
        "execution_failure_rate_of_cases": round(len(exec_failed) / n, 4),
        "validation_failure_rate_of_cases": round(
            len(valid_failed) / n, 4
        ),
        "matches_all_cases": len(matches),
        "match_rate_of_cases": round(len(matches) / n, 4),
        "matches_of_completed": len(match_completed),
        "match_rate_of_completed": round(
            len(match_completed) / len(completed), 4
        )
        if completed
        else None,
        "mean_attempts": round(sum(attempts) / n, 3),
        "correction_cases_attempts_gt1": sum(
            1 for a in attempts if a > 1
        ),
        "latency": {
            "count": len(lat_sorted),
            "mean_ms": round(sum(lat_sorted) / len(lat_sorted), 1)
            if lat_sorted
            else None,
            "median_ms": round(_median(lat_sorted), 1)
            if lat_sorted
            else None,
            "p95_ms": round(_p95(lat_sorted), 1)
            if lat_sorted
            else None,
            "min_ms": round(lat_sorted[0], 1) if lat_sorted else None,
            "max_ms": round(lat_sorted[-1], 1) if lat_sorted else None,
        },
    }


def replicate_stats(values: Sequence[float]) -> Dict[str, Any]:
    """Mean / sample SD / min / max / 95% CI across repetitions.

    CI uses the t-distribution for n < 30 (df = n-1); for n >= 30 the
    normal approximation 1.96 is used. With n=3 the interval is wide —
    that is reported honestly, not hidden.
    """
    xs = [float(v) for v in values if v is not None]
    n = len(xs)
    if n == 0:
        return {"n": 0}
    mean = statistics.fmean(xs)
    sd = statistics.stdev(xs) if n > 1 else 0.0
    t = _t_crit(n - 1)
    half = t * (sd / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "min": round(min(xs), 4),
        "max": round(max(xs), 4),
        "ci95": [round(mean - half, 4), round(mean + half, 4)],
        "ci_method": "t-dist" if n < 30 else "normal",
    }


def consistency_counts(
    per_rep_outcomes: Sequence[Mapping[str, str]],
) -> Dict[str, int]:
    """Per-question outcome consistency across repetitions.

    `per_rep_outcomes` is a list (one per repetition) of {case_id: outcome}
    mappings produced by outcome_of(). Returns counts of questions that
    matched in every rep, failed in every rep, or varied.
    """
    if not per_rep_outcomes:
        return {
            "always_match": 0,
            "never_match": 0,
            "inconsistent": 0,
            "total_cases": 0,
        }
    case_ids = set()
    for m in per_rep_outcomes:
        case_ids.update(m.keys())
    always = never = inconsistent = 0
    for cid in case_ids:
        outs = [m.get(cid) for m in per_rep_outcomes]
        if any(o is None for o in outs):
            # Missing record: treat as inconsistent, never silently drop.
            inconsistent += 1
            continue
        if all(o == "match" for o in outs):
            always += 1
        elif all(o != "match" for o in outs):
            never += 1
        else:
            inconsistent += 1
    return {
        "always_match": always,
        "never_match": never,
        "inconsistent": inconsistent,
        "total_cases": len(case_ids),
    }


def paired_config_deltas(
    rep_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    case_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Paired per-repetition deltas between configurations.

    `rep_rows` maps rep_id -> flat list of case rows tagged with "ablation"
    and "id". For each repetition and each ordered pair (a, b) in
    ABLATIONS, compute matches(b) - matches(a) over the shared case set.
    """
    out: List[Dict[str, Any]] = []
    for rep_id, rows in rep_rows.items():
        by_ab: Dict[str, Dict[str, Mapping[str, Any]]] = {
            ab: {} for ab in ABLATIONS
        }
        for r in rows:
            ab = r.get("ablation")
            cid = r.get("id")
            if ab in by_ab and cid is not None:
                by_ab[ab][cid] = r
        allowed = set(case_ids) if case_ids else None
        for a, b in (("baseline", "retrieval"), ("baseline", "verified"), ("retrieval", "verified")):
            if a not in by_ab or b not in by_ab:
                continue
            shared_ids = set(by_ab[a]) & set(by_ab[b])
            if allowed is not None:
                shared_ids &= allowed
            shared = sorted(shared_ids)
            if not shared:
                continue
            ma = sum(1 for i in shared if by_ab[a][i].get("result_match"))
            mb = sum(1 for i in shared if by_ab[b][i].get("result_match"))
            ca = sum(1 for i in shared if by_ab[a][i].get("status") == "completed")
            cb = sum(1 for i in shared if by_ab[b][i].get("status") == "completed")
            out.append(
                {
                    "rep": rep_id,
                    "pair": f"{a}_vs_{b}",
                    "shared_cases": len(shared),
                    "matches_a": ma,
                    "matches_b": mb,
                    "match_delta": mb - ma,
                    "completed_a": ca,
                    "completed_b": cb,
                    "completion_delta": cb - ca,
                }
            )
    return out


def failure_category_counts(
    rows: Iterable[Mapping[str, Any]],
) -> Dict[str, int]:
    """Count failure_category values; 'none'/'completed' excluded by caller."""
    counts: Dict[str, int] = {}
    for r in rows:
        cat = r.get("failure_category")
        if cat and cat != "none":
            counts[cat] = counts.get(cat, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
