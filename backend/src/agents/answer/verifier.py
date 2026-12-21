"""
backend/src/agents/answer/verifier.py
DataLens Stage 16 — Deterministic answer-claim verification.

Separates two claim classes and verifies each against its own ground truth:

- NUMERICAL claims: every numeric literal in the claim text must match a
  value present in the SQL execution rows or analytics output (exact or
  within a small relative tolerance; percent/fraction scale variants are
  normalised). Model self-reported confidence is never consulted.
- DOCUMENTAL claims: must cite at least one evidence id ("E1"…) that resolves
  to a retrieved chunk, and the claim's content terms must lexically overlap
  the cited chunk's content. This is a lexical-grounding check — it
  establishes that the cited passage contains the claim's vocabulary, not
  full propositional entailment (same honesty level as rag/citation.py).

Unsupported claims are reported, never silently trusted. When no claim can
be verified the result is an explicit uncertainty response.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, Optional

from backend.src.agents.answer.schemas import (
    AnswerClaim,
    AnswerDraft,
    ClaimKind,
    ClaimStatus,
    VerifiedAnswer,
    VerifiedClaim,
)

# ── Numeric literal extraction ────────────────────────────────────────────────

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_ORDINAL_RE = re.compile(r"\d+(?:st|nd|rd|th)\b", re.IGNORECASE)
_EID_RE = re.compile(r"\bE\d+\b")
_BRACKET_RE = re.compile(r"\[[^\]]*\]")

#: Relative/absolute tolerance for numeric matches (0.5% or 0.01).
_NUM_REL_TOL = 0.005
_NUM_ABS_TOL = 0.01

#: Scale factors tried for each result value so "50%" matches 0.5 and
#: "0.5" matches 50 — percent/fraction representations of the same quantity.
_SCALE_FACTORS = (1.0, 100.0, 0.01)


def _strip_nondata_numbers(text: str) -> str:
    """Remove ordinals, citation markers and bracketed refs before scanning."""
    text = _ORDINAL_RE.sub(" ", text)
    text = _EID_RE.sub(" ", text)
    text = _BRACKET_RE.sub(" ", text)
    return text


def _numeric_literals(text: str) -> list[float]:
    """Extract numeric literals, ignoring ordinals/citations/bracketed text."""
    cleaned = _strip_nondata_numbers(text)
    values: list[float] = []
    for match in _NUM_RE.finditer(cleaned):
        token = match.group(0).replace(",", "")
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def _approx(a: float, b: float) -> bool:
    return abs(a - b) <= max(_NUM_ABS_TOL, _NUM_REL_TOL * max(abs(a), abs(b)))


def _is_number_like(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    if isinstance(v, str):
        s = v.strip()
        if not s or len(s) > 40:
            return False
        try:
            float(s)
            return True
        except ValueError:
            return False
    return False


def _collect_numbers(obj: Any, out: set, depth: int = 0) -> None:
    """Recursively collect numeric values from rows and analytics dicts."""
    if depth > 8:
        return
    if _is_number_like(obj):
        try:
            out.add(float(obj))
        except (TypeError, ValueError):
            pass
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, out, depth + 1)


def _result_numbers(
    rows: Optional[Iterable], analytics: Optional[dict]
) -> set:
    """All numeric values the SQL execution actually produced."""
    numbers: set = set()
    if rows:
        _collect_numbers(list(rows), numbers)
    if analytics:
        _collect_numbers(analytics, numbers)
    return numbers


def _literal_supported(value: float, result_numbers: set) -> bool:
    if not math.isfinite(value):
        return False
    for rv in result_numbers:
        for scale in _SCALE_FACTORS:
            if _approx(rv * scale, value):
                return True
    return False


# ── Document claim lexical grounding ─────────────────────────────────────────

_TOKEN_RE = re.compile(r"[a-z][a-z0-9_]{3,}")

_STOPWORDS = frozenset(
    "that this with from have been were they them then than when where which "
    "what about into over under more most some such only also very".split()
)


def _content_terms(text: str) -> set:
    return {
        t for t in _TOKEN_RE.findall(text.lower())
        if t not in _STOPWORDS
    }


def _resolve_eid(eid: str, evidence_items: list) -> Optional[int]:
    """Map 'E3' → 0-based index into evidence_items; None if invalid."""
    m = re.fullmatch(r"E(\d+)", str(eid).strip().upper())
    if not m:
        return None
    idx = int(m.group(1)) - 1
    if 0 <= idx < len(evidence_items):
        return idx
    return None


def _document_claim_supported(
    claim_text: str, cited_indexes: list, evidence_items: list
) -> tuple:
    """
    Lexical-grounding check: the claim's content terms must overlap the
    cited chunks' content. Returns (supported, matched_chunk_ids, reason).
    """
    claim_terms = _content_terms(claim_text)
    if not claim_terms:
        return False, [], "claim has no verifiable content terms"

    chunk_terms: set = set()
    matched_ids: list = []
    for idx in cited_indexes:
        item = evidence_items[idx]
        content = str(item.get("content") or "")
        terms = _content_terms(content)
        chunk_terms |= terms
        overlap = claim_terms & terms
        # Per-chunk support: enough shared vocabulary to ground the claim.
        if len(overlap) >= 2 and len(overlap) / len(claim_terms) >= 0.2:
            cid = item.get("chunk_id")
            if cid and cid not in matched_ids:
                matched_ids.append(cid)

    if matched_ids:
        return True, matched_ids, ""
    shared = claim_terms & chunk_terms
    if shared:
        return (
            False,
            [],
            f"cited evidence shares only {len(shared)} term(s) — "
            "insufficient lexical support",
        )
    return False, [], "cited evidence does not contain the claim's terms"


# ── Public API ────────────────────────────────────────────────────────────────

_UNCERTAINTY_MESSAGE = (
    "I could not verify any part of the answer against the query results "
    "or the retrieved evidence, so I am not confident enough to state it."
)


def verify_answer(
    draft: Optional[AnswerDraft],
    *,
    rows: Optional[Iterable] = None,
    analytics: Optional[dict] = None,
    evidence_items: Optional[list] = None,
) -> VerifiedAnswer:
    """
    Verify every claim in `draft` against execution results and evidence.

    - `rows`/`analytics`: the SQL execution payload (columns are irrelevant
      to numeric grounding — values are what matter).
    - `evidence_items`: the same ordered list the composer cited (E1 = index 0).

    Never raises on malformed drafts; an empty/invalid draft yields an
    explicit uncertainty result.
    """
    evidence_items = list(evidence_items or [])
    result_numbers = _result_numbers(rows, analytics)

    claims: list[VerifiedClaim] = []
    unverified: list[str] = []
    citations: list[dict] = []
    supported_count = 0

    raw_claims = getattr(draft, "claims", None) or []
    for raw in raw_claims:
        try:
            claim = (
                raw
                if isinstance(raw, AnswerClaim)
                else AnswerClaim.model_validate(raw)
            )
        except Exception:
            # Malformed claim payloads are dropped, never trusted.
            continue
        text = claim.text.strip()
        verdict = VerifiedClaim(
            kind=claim.kind, text=text, status=ClaimStatus.UNSUPPORTED
        )

        if claim.kind is ClaimKind.NUMERICAL:
            literals = _numeric_literals(text)
            if not literals:
                verdict.reason = "numerical claim contains no verifiable figures"
            else:
                bad = [v for v in literals if not _literal_supported(v, result_numbers)]
                if bad:
                    verdict.reason = (
                        f"{len(bad)} figure(s) do not appear in the query "
                        "results"
                    )
                else:
                    verdict.status = ClaimStatus.SUPPORTED
                    verdict.reason = "all figures verified against results"
        else:
            # DOCUMENTAL (and any unknown kind is treated conservatively).
            eids = [c for c in claim.citations]
            indexes = []
            invalid = []
            for eid in eids:
                idx = _resolve_eid(eid, evidence_items)
                if idx is None:
                    invalid.append(str(eid))
                else:
                    indexes.append(idx)
            verdict.evidence_refs = [str(e) for e in eids]
            if not indexes:
                verdict.reason = (
                    "no valid evidence citation"
                    + (f" (invalid: {', '.join(invalid)})" if invalid else "")
                )
            else:
                ok, chunk_ids, reason = _document_claim_supported(
                    text, indexes, evidence_items
                )
                if ok:
                    verdict.status = ClaimStatus.SUPPORTED
                    verdict.citations = chunk_ids
                    verdict.reason = "supported by cited evidence"
                    for idx in indexes:
                        item = evidence_items[idx]
                        cid = item.get("chunk_id")
                        if cid and not any(
                            c.get("chunk_id") == cid for c in citations
                        ):
                            citations.append(
                                {
                                    "e_id": f"E{idx + 1}",
                                    "chunk_id": cid,
                                    "doc_id": item.get("doc_id"),
                                    "source": item.get("source"),
                                    "rank": item.get("rank"),
                                }
                            )
                else:
                    verdict.reason = reason or "insufficient evidence support"

        if verdict.status is ClaimStatus.SUPPORTED:
            supported_count += 1
        else:
            unverified.append(text)
        claims.append(verdict)

    supported_texts = [c.text for c in claims if c.status is ClaimStatus.SUPPORTED]
    if not supported_texts:
        status = "uncertain"
        text = ""
        uncertainty = _UNCERTAINTY_MESSAGE
    else:
        uncertainty = None
        if unverified:
            status = "partial"
        else:
            status = "verified"
        # Ensure each claim reads as a sentence.
        text = " ".join(
            t if t.rstrip().endswith((".", "!", "?")) else t.rstrip() + "."
            for t in supported_texts
        )

    return VerifiedAnswer(
        status=status,
        text=text,
        claims=claims,
        unverified_claims=unverified,
        citations=citations,
        uncertainty=uncertainty,
    )


__all__ = ["verify_answer"]
