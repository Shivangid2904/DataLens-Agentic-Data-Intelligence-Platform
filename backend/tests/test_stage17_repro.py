"""Stage 17 Phase 17.1 — unit tests for evaluation/repro_metrics.py."""

from __future__ import annotations

import pytest

from evaluation import repro_metrics as rm


def _row(cid, ab, status="completed", match=True, attempts=1, lat=1000.0):
    return {
        "id": cid,
        "ablation": ab,
        "status": status,
        "result_match": match,
        "attempts": attempts,
        "latency_ms": lat,
        "executed": status in ("completed", "execution_failed"),
        "failure_category": "none" if status == "completed" else "x",
    }


class TestCaseMetrics:
    def test_all_completed_all_match(self):
        rows = [_row(f"c{i}", "baseline") for i in range(10)]
        m = rm.case_metrics(rows)
        assert m["cases"] == 10
        assert m["completion_rate_of_cases"] == 1.0
        assert m["match_rate_of_cases"] == 1.0
        assert m["match_rate_of_completed"] == 1.0
        assert m["latency"]["median_ms"] == 1000.0

    def test_mixed_outcomes_and_denominators(self):
        rows = (
            [_row("a", "baseline", match=True)]
            + [_row("b", "baseline", status="validation_failed", match=False)]
            + [_row("c", "baseline", status="completed", match=False)]
        )
        m = rm.case_metrics(rows)
        assert m["cases"] == 3
        assert m["completed"] == 2
        assert m["completion_rate_of_cases"] == pytest.approx(2 / 3, abs=1e-4)
        assert m["matches_all_cases"] == 1
        assert m["match_rate_of_cases"] == pytest.approx(1 / 3, abs=1e-4)
        assert m["matches_of_completed"] == 1
        assert m["match_rate_of_completed"] == 0.5
        assert m["validation_failure_rate_of_cases"] == pytest.approx(1 / 3, abs=1e-4)

    def test_empty_rows(self):
        assert rm.case_metrics([]) == {"cases": 0}

    def test_p95_nearest_rank(self):
        rows = [_row(f"c{i}", "baseline", lat=float(i)) for i in range(1, 21)]
        m = rm.case_metrics(rows)
        # ceil(0.95*20)-1 = 18 (0-based) -> value 19.0
        assert m["latency"]["p95_ms"] == 19.0


class TestReplicateStats:
    def test_basic_stats(self):
        s = rm.replicate_stats([0.2, 0.4, 0.6])
        assert s["n"] == 3
        assert s["mean"] == pytest.approx(0.4)
        assert s["sd"] == pytest.approx(0.2)
        assert s["min"] == 0.2 and s["max"] == 0.6
        # t(2)=4.303, half-width = 4.303*0.2/sqrt(3) ≈ 0.4968
        assert s["ci95"][0] == pytest.approx(-0.0968, abs=1e-3)
        assert s["ci95"][1] == pytest.approx(0.8968, abs=1e-3)
        assert s["ci_method"] == "t-dist"

    def test_single_value(self):
        s = rm.replicate_stats([0.5])
        assert s["n"] == 1 and s["sd"] == 0.0
        assert s["ci95"] == [0.5, 0.5]

    def test_empty(self):
        assert rm.replicate_stats([]) == {"n": 0}

    def test_none_values_filtered(self):
        s = rm.replicate_stats([0.5, None, 0.7])
        assert s["n"] == 2


class TestConsistency:
    def test_always_never_inconsistent(self):
        reps = [
            {"a": "match", "b": "match", "c": "completed_no_match"},
            {"a": "match", "b": "validation_failed", "c": "completed_no_match"},
            {"a": "match", "b": "match", "c": "completed_no_match"},
        ]
        c = rm.consistency_counts(reps)
        assert c["always_match"] == 1   # a
        assert c["never_match"] == 1    # c
        assert c["inconsistent"] == 1   # b
        assert c["total_cases"] == 3

    def test_missing_case_is_inconsistent_not_dropped(self):
        reps = [{"a": "match"}, {}]
        c = rm.consistency_counts(reps)
        assert c["inconsistent"] == 1
        assert c["total_cases"] == 1

    def test_empty(self):
        assert rm.consistency_counts([])["total_cases"] == 0


class TestPairedDeltas:
    def _rep_rows(self, rep, matches):
        # matches: {case_id: {ablation: bool}}
        rows = []
        for cid, per_ab in matches.items():
            for ab in rm.ABLATIONS:
                rows.append(
                    _row(cid, ab, match=per_ab.get(ab, False))
                )
        return rows

    def test_paired_delta_per_rep(self):
        rep_rows = {
            "r1": self._rep_rows(
                "r1",
                {
                    "c1": {"baseline": False, "retrieval": True, "verified": True},
                    "c2": {"baseline": True, "retrieval": True, "verified": False},
                },
            ),
        }
        deltas = rm.paired_config_deltas(rep_rows)
        pairs = {d["pair"]: d for d in deltas}
        # baseline matches: c2 only (1); retrieval: c1+c2 (2) -> delta +1
        assert pairs["baseline_vs_retrieval"]["match_delta"] == 1
        assert pairs["baseline_vs_retrieval"]["shared_cases"] == 2
        # baseline: c2 (1); verified: c1 (1) -> delta 0
        assert pairs["baseline_vs_verified"]["match_delta"] == 0
        # retrieval (2) vs verified (1) -> delta -1
        assert pairs["retrieval_vs_verified"]["match_delta"] == -1

    def test_missing_ablation_skipped(self):
        rows = [_row("c1", "baseline"), _row("c1", "retrieval")]
        deltas = rm.paired_config_deltas({"r1": rows})
        # only baseline_vs_retrieval pair exists
        assert {d["pair"] for d in deltas} == {"baseline_vs_retrieval"}


class TestFailureCounts:
    def test_counts_exclude_none(self):
        rows = [
            {"failure_category": "none"},
            {"failure_category": "sql_validation_failure"},
            {"failure_category": "sql_validation_failure"},
            {"failure_category": "execution_failure"},
            {},
        ]
        c = rm.failure_category_counts(rows)
        assert c == {"sql_validation_failure": 2, "execution_failure": 1}


class TestOutcomeOf:
    @pytest.mark.parametrize(
        "row,expected",
        [
            ({"result_match": True, "status": "completed"}, "match"),
            ({"result_match": False, "status": "completed"}, "completed_no_match"),
            ({"status": "validation_failed"}, "validation_failed"),
            ({"status": "execution_failed"}, "execution_failed"),
            ({"status": "weird"}, "weird"),
        ],
    )
    def test_outcome(self, row, expected):
        assert rm.outcome_of(row) == expected
