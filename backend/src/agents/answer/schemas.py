"""
backend/src/agents/answer/schemas.py
DataLens Stage 16 — Structured answer draft and verified-answer models.

The composer produces an AnswerDraft: a list of atomic claims, each either
NUMERICAL (asserts a value that must appear in the SQL result set) or
DOCUMENTAL (asserts something that must be supported by a cited evidence
chunk). The verifier never trusts model self-assessment — every claim is
checked deterministically against execution rows/analytics or the retrieved
evidence text.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ClaimKind(str, Enum):
    NUMERICAL = "numerical"
    DOCUMENTAL = "documental"


class AnswerClaim(BaseModel):
    """One atomic claim emitted by the composer."""

    kind: ClaimKind
    text: str = Field(min_length=1, max_length=400)
    #: Evidence ids ("E1", "E2", ...) assigned by the composer prompt.
    citations: list[str] = Field(default_factory=list)


class AnswerDraft(BaseModel):
    """Raw composer output — unverified until passed through verify_answer."""

    claims: list[AnswerClaim] = Field(default_factory=list)


class ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"


class ClaimVerdict(str, Enum):
    """Stage 17.2 — four-way semantic verdict for documentary claims."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT = "insufficient"
    UNRESOLVABLE = "unresolvable"


class VerifiedClaim(BaseModel):
    """A claim plus its deterministic verdict."""

    kind: ClaimKind
    text: str
    status: ClaimStatus
    reason: str = ""
    #: Resolved chunk_ids for documental claims (source attribution).
    citations: list[str] = Field(default_factory=list)
    #: Original E-ids the claim cited.
    evidence_refs: list[str] = Field(default_factory=list)
    #: Stage 17.2 — semantic verdict (documentary claims only; None when
    #: semantic verification is disabled or the claim is numerical).
    verdict: Optional[ClaimVerdict] = None
    #: Stage 17.2 diagnostic — lexical-overlap result. NEVER establishes
    #: semantic support; recorded for comparison only.
    lexical_pass: Optional[bool] = None
    #: Stage 17.2 diagnostic — lexical overlap ratio (0..1), if computed.
    lexical_overlap_score: Optional[float] = None
    #: Which verifier produced `status`/`verdict`: "deterministic",
    #: "llm", or None when no verifier ran.
    evaluator: Optional[str] = None


class VerifiedAnswer(BaseModel):
    """Final evidence-grounded answer payload."""

    #: verified = every claim supported; partial = some; uncertain = none.
    status: str = "uncertain"
    #: Composed solely from supported claims ("" when uncertain).
    text: str = ""
    claims: list[VerifiedClaim] = Field(default_factory=list)
    #: Texts of claims that failed verification (omitted from `text`).
    unverified_claims: list[str] = Field(default_factory=list)
    #: Source attribution for supported documental claims.
    citations: list[dict] = Field(default_factory=list)
    #: Explicit uncertainty message when nothing could be verified.
    uncertainty: Optional[str] = None
    #: Stage 17.2 — number of documentary claims sent to semantic evaluation.
    semantic_evaluated: int = 0
    #: Stage 17.2 — texts of claims the evaluator marked CONTRADICTED.
    contradicted_claims: list[str] = Field(default_factory=list)
