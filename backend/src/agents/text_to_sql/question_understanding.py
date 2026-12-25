"""
backend/src/agents/text_to_sql/question_understanding.py
DataLens Stage 7, Wave 1 — Deterministic Schema-Aware Question Understanding.

Reuses:
  - Stage 5 `DatabaseSchema`, `TableSchema`, `ColumnInfo`, `ForeignKey`
  - Stage 6 `GlossaryTerm`, `TableSchemaDoc`, `RetrieverService` (optional)

Does NOT generate or execute SQL.
"""

from __future__ import annotations

import re
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from backend.src.agents.text_to_sql.schemas import (
    JoinPath,
    QuestionUnderstandingResult,
    RelationshipEdge,
    RelevantColumn,
    RelevantTable,
    RequiredOperations,
    SchemaSupportStatus,
)
from backend.src.db.introspector import ColumnInfo, DatabaseSchema, TableSchema
from backend.src.rag.schemas import GlossaryTerm, TableSchemaDoc

# ── Tokenization & Linguistic Helpers ──────────────────────────────────────────

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "show", "me", "list", "give", "find", "get", "tell", "what", "which",
        "who", "where", "when", "how", "many", "much", "all", "any", "each",
        "per", "for", "of", "in", "on", "at", "to", "from", "by", "with",
        "and", "or", "not", "do", "does", "did", "have", "has", "had",
        "that", "this", "these", "those", "their", "them", "they", "it",
        "most", "top", "best", "worst", "highest", "lowest", "largest",
        "smallest", "longest", "shortest", "average", "avg", "total", "sum",
        "count", "number", "more", "less", "than", "greater", "above", "below",
        "between", "after", "before", "order", "sort", "limit", "first",
        "last", "recent", "popular", "good", "bad",
    }
)

#: Default metric/domain synonym vocabulary — Chinook-flavoured, applied
#: when no dataset-specific vocabulary is supplied (Stage 13: per-dataset
#: vocabularies come from backend/src/datasets.py DatasetProfile).
_METRIC_SYNONYMS: dict[str, set[str]] = {
    "money": {"total", "unitprice", "price", "amount", "revenue", "spend", "spent", "sales"},
    "spend": {"total", "unitprice", "price", "amount", "invoice", "invoiceline"},
    "spent": {"total", "unitprice", "price", "amount", "invoice", "invoiceline"},
    "spending": {"total", "unitprice", "price", "amount", "invoice", "invoiceline"},
    "revenue": {"total", "unitprice", "quantity", "invoiceline", "invoice"},
    "sales": {"total", "unitprice", "quantity", "invoice", "invoiceline"},
    "purchase": {"invoice", "invoiceline", "total", "invoicedate"},
    "purchases": {"invoice", "invoiceline", "total", "invoicedate"},
    "price": {"unitprice", "total"},
    "cost": {"unitprice", "total"},
    "duration": {"milliseconds", "seconds", "length"},
    "length": {"milliseconds", "bytes"},
    "long": {"milliseconds"},
    "longest": {"milliseconds"},
    "shortest": {"milliseconds"},
    "size": {"bytes"},
    "song": {"track"},
    "songs": {"track"},
    "music": {"track", "genre", "album", "artist"},
    "band": {"artist"},
    "bands": {"artist"},
    "singer": {"artist"},
    "client": {"customer"},
    "clients": {"customer"},
    "buyer": {"customer"},
    "buyers": {"customer"},
    "staff": {"employee"},
    "manager": {"reportsto", "employee"},
    "location": {"country", "city", "state", "address", "billingcountry", "billingcity"},
    "region": {"country", "state", "billingcountry", "billingstate"},
    "date": {"invoicedate", "birthdate", "hiredate"},
    "year": {"invoicedate", "birthdate", "hiredate"},
    "month": {"invoicedate"},
}

_AMBIGUOUS_QUALIFIERS: frozenset[str] = frozenset(
    {"best", "worst", "popular", "good", "bad", "valuable", "important", "active", "top"}
)

#: Concrete metric/disambiguator vocabulary — Chinook default, replaceable
#: per dataset via the analyzer constructor.
_CONCRETE_DISAMBIGUATORS: frozenset[str] = frozenset(
    {
        "spent", "spend", "spending", "money", "revenue", "sales", "total",
        "price", "unitprice", "count", "number", "many", "tracks", "track",
        "albums", "album", "invoices", "invoice", "purchases", "purchase",
        "duration", "milliseconds", "bytes", "longest", "shortest", "expensive",
        "cheapest", "highest", "lowest", "average", "avg", "sum", "recent",
        "latest", "oldest", "newest",
    }
)

_NUMERIC_TYPE_TOKENS: frozenset[str] = frozenset(
    {"integer", "int", "bigint", "smallint", "numeric", "decimal", "real", "double", "float"}
)

_TEMPORAL_TYPE_TOKENS: frozenset[str] = frozenset({"date", "timestamp", "timestamptz", "time"})

#: Temporal-series phrasing: "by decade", "per year", "each month",
#: "over the years", "trend over time", "change by quarter". These imply a
#: COUNT (or other measure) grouped by the time bucket and ordered
#: chronologically, even when no aggregate keyword is present.
_TEMPORAL_SERIES_RE = re.compile(
    r"\b(?:by|per|each|every|over|across|during)\s+(?:the\s+)?"
    r"(?:decade|decades|year|years|month|months|week|weeks|quarter|quarters)\b"
    r"|\b(?:decade|decades|year|years|month|months|week|weeks|quarter|quarters)"
    r"\s+(?:over\s+time|trend|trends|change|changes|activity|pattern|growth)\b"
    r"|\bover\s+time\b|\btrend(?:s|ing)?\b"
    r"|\bchange\s+over\b|\bchanges\s+over\b",
    re.IGNORECASE,
)

#: A single concrete period ("during the year 2011", "in 2011", "for Q1 2020")
#: is a row filter, NOT a multi-period series. Without this guard the
#: temporal-series detector treats "during the year 2011" as a trend and the
#: generator is forced into GROUP BY/ORDER BY on a scalar aggregate.
_SINGLE_PERIOD_RE = re.compile(
    r"\b(?:during|in|for|of|from|since|until|through)\s+(?:the\s+)?"
    r"(?:(?:year|month|quarter|week|day)\s+)?"
    r"(?:(?:19|20)\d{2}|q[1-4]\s+(?:of\s+)?(?:(?:19|20)\d{2}))\b"
    r"|\b(?:(?:19|20)\d{2})\s*[-–]\s*(?:(?:19|20)?\d{2})\b",
    re.IGNORECASE,
)

#: Comparative/range filters that imply a WHERE clause even without quotes,
#: a bare year, or an explicit comparison operator ("more than 1.00",
#: "at least 5", "costs over 2").
_COMPARATIVE_FILTER_RE = re.compile(
    r"\b(?:more|less|fewer|greater|higher|lower)\s+than\b"
    r"|\bat\s+(?:least|most)\b"
    r"|\bexceeds?\b"
    r"|\b(?:above|below|over|under)\s+(?:[$€£]?\d|the\s+(?:average|mean|max|maximum|min|minimum))\b",
    re.IGNORECASE,
)

#: Rate/ratio/percentage measures imply AVG (or SUM/COUNT) aggregation.
_RATE_MEASURE_RE = re.compile(r"\b(?:rate|ratio|percentage|percent)\b", re.IGNORECASE)

#: Set-valued attribute questions ("which X and Y was used ...") ask for
#: distinct entity tuples rather than one row per underlying record.
_DISTINCT_ENTITY_RE = re.compile(
    r"\bwhich\b[^?.!]*\b(?:was|were)\s+"
    r"(?:used|served|flown|launched|involved|recorded|utilized|utilised)\b"
    r"|\bwhat\b[^?.!]*\b(?:was|were)\s+"
    r"(?:used|served|flown|launched|involved|recorded|utilized|utilised)\b"
    r"|\bset\s+of\b",
    re.IGNORECASE,
)


def _split_identifier(name: str) -> list[str]:
    """Split snake_case, camelCase, and known compound suffixes like *id/*date/*name."""
    raw_lower = name.strip().lower()
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name.strip())
    spaced = spaced.replace("_", " ").lower()
    raw_tokens = [t for t in spaced.split() if t]
    expanded: list[str] = [raw_lower] if raw_lower else []
    for tok in raw_tokens:
        expanded.append(tok)
        for suffix in ("id", "date", "price", "country", "city", "state", "name", "code"):
            if len(tok) > len(suffix) and tok.endswith(suffix):
                prefix = tok[: -len(suffix)]
                if prefix:
                    expanded.append(prefix)
                expanded.append(suffix)
    return expanded


def _singularize(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _compound_token_forms(tokens: Sequence[str], max_window: int = 4) -> Set[str]:
    """
    Build concatenated forms of consecutive question tokens so multi-word
    concepts can match single-word identifiers ("media type" -> "mediatype",
    "invoice line" -> "invoiceline", "play list" -> "playlist").

    Returns lowercase concatenations (and their singularized variants) of
    windows of 2..max_window tokens.
    """
    forms: set[str] = set()
    n = len(tokens)
    for start in range(n):
        for size in range(2, max_window + 1):
            if start + size > n:
                break
            joined = "".join(tokens[start : start + size])
            if joined:
                forms.add(joined)
                sing = _singularize(joined)
                if sing != joined:
                    forms.add(sing)
    return forms


def _tokenize_question(question: str) -> list[str]:
    cleaned = re.sub(r"[^a-zA-Z0-9_\s]", " ", question.lower())
    tokens: list[str] = []
    for tok in cleaned.split():
        tokens.append(tok)
        sing = _singularize(tok)
        if sing != tok:
            tokens.append(sing)
    return tokens


# ── Analyzer ───────────────────────────────────────────────────────────────────


class SchemaAwareQuestionAnalyzer:
    """
    Deterministic schema-aware analyzer for natural-language analytical questions.

    Uses `DatabaseSchema` from Stage 5 introspection as the primary source of truth,
    optionally enriched with Stage 6 `TableSchemaDoc`, `GlossaryTerm`, and
    `RetrieverService`.
    """

    def __init__(
        self,
        schema: DatabaseSchema,
        *,
        glossary_terms: Optional[Sequence[GlossaryTerm]] = None,
        table_docs: Optional[Dict[str, TableSchemaDoc]] = None,
        retriever: Optional[Any] = None,
        metric_synonyms: Optional[Dict[str, Iterable[str]]] = None,
        concrete_disambiguators: Optional[Iterable[str]] = None,
    ) -> None:
        self.schema = schema
        self.glossary_terms = list(glossary_terms) if glossary_terms else []
        self.table_docs = {k.lower(): v for k, v in (table_docs or {}).items()}
        self.retriever = retriever
        # Dataset-scoped vocabularies (Stage 13). Defaults preserve the
        # original Chinook behaviour; OrbitIQ supplies its own profile.
        self._metric_synonyms: Dict[str, Set[str]] = (
            {k: set(v) for k, v in metric_synonyms.items()}
            if metric_synonyms is not None
            else {k: set(v) for k, v in _METRIC_SYNONYMS.items()}
        )
        self._concrete_disambiguators: frozenset[str] = (
            frozenset(t.lower() for t in concrete_disambiguators)
            if concrete_disambiguators is not None
            else _CONCRETE_DISAMBIGUATORS
        )
        self._table_map: Dict[str, TableSchema] = {
            t.table_name.lower(): t for t in schema.tables
        }

    async def analyze(
        self,
        question: str,
        *,
        conversation_context: Optional[str] = None,
    ) -> QuestionUnderstandingResult:
        """Analyze a natural-language question against the database schema."""
        if not isinstance(question, str) or not question.strip():
            return QuestionUnderstandingResult(
                question=question if isinstance(question, str) else "",
                support_status=SchemaSupportStatus.INVALID,
                reasoning_summary="Question is empty or whitespace-only.",
            )

        q_clean = question.strip()
        raw_tokens = _tokenize_question(q_clean)
        content_tokens = [t for t in raw_tokens if t not in _STOPWORDS]
        if not raw_tokens or not any(ch.isalnum() for ch in q_clean):
            return QuestionUnderstandingResult(
                question=q_clean,
                support_status=SchemaSupportStatus.INVALID,
                reasoning_summary="Question contains no recognizable words or entities.",
            )

        # Optional Stage 6 retrieval enrichment
        retrieved_doc_ids: list[str] = []
        retrieved_table_boosts: dict[str, float] = {}
        retrieved_col_boosts: dict[tuple[str, str], float] = {}
        if self.retriever is not None:
            try:
                hits = await self.retriever.search(q_clean, top_k=5)
                for hit in hits:
                    retrieved_doc_ids.append(hit.chunk.doc_id)
                    boost = max(0.2, 1.0 / max(1, hit.rank))
                    for tname in hit.chunk.tables:
                        tl = tname.lower()
                        if tl in self._table_map:
                            retrieved_table_boosts[tl] = retrieved_table_boosts.get(tl, 0.0) + boost
                    for col_ref in hit.chunk.columns:
                        if "." in col_ref:
                            t_part, c_part = col_ref.lower().split(".", 1)
                            retrieved_col_boosts[(t_part, c_part)] = (
                                retrieved_col_boosts.get((t_part, c_part), 0.0) + boost
                            )
            except Exception:
                # Retrieval enrichment is best-effort; never fail deterministic schema analysis
                pass

        # Expand tokens with metric/domain synonyms
        expanded_tokens: set[str] = set(raw_tokens)
        for tok in list(raw_tokens):
            expanded_tokens.update(self._metric_synonyms.get(tok, ()))
        if conversation_context:
            expanded_tokens.update(_tokenize_question(conversation_context))

        # Compound forms let spaced multi-word concepts match single-word
        # identifiers (e.g. "media type" -> mediatype).
        compound_forms = _compound_token_forms(raw_tokens)

        # Detect required operations & metrics early to guide column selection
        ops, detected_metrics = self._detect_operations(q_clean, raw_tokens)

        # Score tables & columns
        table_scores, table_matches, table_anchors = self._score_tables(
            expanded_tokens,
            content_tokens,
            retrieved_table_boosts,
            compound_forms,
        )

        # Match glossary terms
        for term in self.glossary_terms:
            term_tokens = set(_tokenize_question(term.term + " " + term.definition))
            overlap = term_tokens.intersection(content_tokens)
            if overlap:
                for rel_tbl in term.related_tables:
                    tl = rel_tbl.lower()
                    if tl in self._table_map:
                        table_scores[tl] = table_scores.get(tl, 0.0) + 1.5
                        table_matches.setdefault(tl, set()).update(overlap)

        # Select top relevant tables
        ranked_tables = sorted(
            ((t, sc) for t, sc in table_scores.items() if sc >= 1.0),
            key=lambda item: (-item[1], item[0]),
        )

        if not ranked_tables:
            return QuestionUnderstandingResult(
                question=q_clean,
                required_operations=ops,
                detected_metrics=detected_metrics,
                support_status=SchemaSupportStatus.UNSUPPORTED,
                reasoning_summary=(
                    "No tables or columns in the available database schema matched "
                    "the entities or metrics in the question."
                ),
                retrieved_doc_ids=retrieved_doc_ids,
            )

        selected_table_names = [t for t, _ in ranked_tables[:5]]
        detected_entities = [t for t, _ in ranked_tables[:5]]

        # Prompt-context scoping: tables scoring below ~30% of the leader
        # are usually weak evidence (e.g. organization_mri surfacing for
        # "launch activity by decade" via shared "launch" terms) and their
        # column lists invite the generator to hallucinate unrelated
        # metrics. They REMAIN in relevant_tables — the focused validator
        # and join discovery still see them — but build_schema_context
        # omits their columns from the prompt. The leader always survives.
        #
        # Stage 17.3 targeted fix: a table with NO first-class identity
        # signal (no table-name token, compound, doc, or retrieval match —
        # only shared column tokens such as a second `unitprice`) needs a
        # stronger score (>= 50% of the leader) to keep its columns in the
        # prompt. This keeps catalogue-vs-line-item and entity-vs-org-level
        # measure ambiguities from reaching the generator while preserving
        # genuinely corroborated context tables.
        top_score = ranked_tables[0][1]
        relevance_cutoff = max(1.0, 0.30 * top_score)
        corroboration_cutoff = max(relevance_cutoff, 0.50 * top_score)
        context_table_names = [
            t
            for t, sc in ranked_tables
            if sc >= relevance_cutoff
            and (table_anchors.get(t, False) or sc >= corroboration_cutoff)
        ][:5]

        # Discover foreign-key relationships & shortest join paths (including bridge tables)
        relationships, join_paths, bridge_tables = self._discover_join_paths(
            selected_table_names
        )

        relevant_tables: list[RelevantTable] = []
        seen_tables: set[str] = set()
        for tname in selected_table_names:
            seen_tables.add(tname)
            matches = sorted(table_matches.get(tname, set()))
            relevant_tables.append(
                RelevantTable(
                    table_name=tname,
                    score=round(table_scores[tname], 3),
                    matched_terms=matches,
                    is_bridge_table=False,
                    reason=(
                        f"Matched schema/domain terms: {', '.join(matches)}"
                        if matches
                        else "Matched via retrieval context"
                    ),
                )
            )
        for bname in bridge_tables:
            if bname not in seen_tables:
                seen_tables.add(bname)
                relevant_tables.append(
                    RelevantTable(
                        table_name=bname,
                        score=0.5,
                        matched_terms=[],
                        is_bridge_table=True,
                        reason="Intermediate foreign-key bridge table connecting selected tables.",
                    )
                )

        # Select relevant columns across relevant_tables
        relevant_columns = self._select_columns(
            [rt.table_name for rt in relevant_tables],
            expanded_tokens,
            ops,
            retrieved_col_boosts,
        )

        # Check ambiguity
        is_ambiguous, clar_q, clar_opts = self._detect_ambiguity(
            raw_tokens, relevant_tables, ops
        )

        status = (
            SchemaSupportStatus.AMBIGUOUS
            if is_ambiguous
            else SchemaSupportStatus.SUPPORTED
        )

        tbl_list_str = ", ".join(rt.table_name for rt in relevant_tables)
        if is_ambiguous:
            summary = (
                f"Identified candidate table(s) [{tbl_list_str}], but the ranking "
                f"criterion is underspecified and requires clarification."
            )
        else:
            path_desc = (
                f" via join path ({'; '.join(jp.description for jp in join_paths)})"
                if join_paths
                else ""
            )
            summary = (
                f"Mapped question to table(s) [{tbl_list_str}]{path_desc} "
                f"with {len(relevant_columns)} relevant column(s)."
            )

        # Bridge tables stay in the prompt context: their join keys are
        # needed to write multi-hop joins even though they scored 0.5.
        context_table_set = set(context_table_names) | set(bridge_tables)
        context_table_names = [
            t for t in dict.fromkeys(
                [rt.table_name for rt in relevant_tables]
            )
            if t in context_table_set
        ]

        return QuestionUnderstandingResult(
            question=q_clean,
            relevant_tables=relevant_tables,
            relevant_columns=relevant_columns,
            relationships=relationships,
            join_paths=join_paths,
            required_operations=ops,
            detected_entities=detected_entities,
            detected_metrics=detected_metrics,
            is_ambiguous=is_ambiguous,
            clarification_question=clar_q,
            clarification_options=clar_opts,
            support_status=status,
            reasoning_summary=summary,
            retrieved_doc_ids=retrieved_doc_ids,
            context_tables=context_table_names,
        )

    # ── Scoring & Matching ─────────────────────────────────────────────────────

    def _score_tables(
        self,
        expanded_tokens: Set[str],
        content_tokens: List[str],
        retrieved_boosts: Dict[str, float],
        compound_forms: Optional[Set[str]] = None,
    ) -> Tuple[Dict[str, float], Dict[str, Set[str]], Dict[str, bool]]:
        """
        Returns (scores, matches, anchored).

        `anchored` marks tables with a first-class identity signal — a
        table-name token, a compound multi-word match, a schema-doc
        description overlap, or a retrieval boost. Tables matched ONLY via
        shared column tokens (e.g. `invoiceline` surfacing for a "track
        price" question through its own `unitprice`/`trackid` columns) are
        weak evidence and get a higher bar for prompt-context inclusion.
        """
        scores: Dict[str, float] = {}
        matches: Dict[str, Set[str]] = {}
        anchored: Dict[str, bool] = {}
        compounds = compound_forms or set()

        for tbl in self.schema.tables:
            tname = tbl.table_name.lower()
            score = retrieved_boosts.get(tname, 0.0)
            matched: set[str] = set()
            is_anchored = score > 0.0

            t_tokens = set(_split_identifier(tname)) | {_singularize(tname)}
            direct_t = t_tokens.intersection(expanded_tokens)
            if direct_t:
                score += 3.0 * len(direct_t)
                matched.update(direct_t)
                is_anchored = True

            # Compound match: the table identifier (or one of its tokens)
            # appears as a concatenation of consecutive question tokens.
            compound_hit = (
                tname in compounds
                or _singularize(tname) in compounds
                or bool(t_tokens.intersection(compounds))
            )
            if compound_hit and not direct_t:
                score += 3.0
                matched.add(tname)
                is_anchored = True

            # Column matches contribute to table relevance
            for col in tbl.columns:
                c_tokens = set(_split_identifier(col.name))
                c_match = c_tokens.intersection(expanded_tokens)
                # Ignore generic 'id' alone unless table also matched
                meaningful = {m for m in c_match if m != "id"}
                if meaningful:
                    score += 1.0 * len(meaningful)
                    matched.update(meaningful)

            # Optional Stage 6 TableSchemaDoc description match
            tdoc = self.table_docs.get(tname)
            if tdoc and tdoc.description:
                desc_tokens = set(_tokenize_question(tdoc.description))
                desc_overlap = desc_tokens.intersection(content_tokens)
                if desc_overlap:
                    score += 0.5 * len(desc_overlap)
                    matched.update(desc_overlap)
                    is_anchored = True

            if score > 0:
                scores[tname] = score
                matches[tname] = matched
                anchored[tname] = is_anchored

        return scores, matches, anchored

    def _select_columns(
        self,
        table_names: List[str],
        expanded_tokens: Set[str],
        ops: RequiredOperations,
        retrieved_col_boosts: Dict[Tuple[str, str], float],
    ) -> List[RelevantColumn]:
        selected: list[RelevantColumn] = []
        seen: set[tuple[str, str]] = set()

        for tname in table_names:
            tbl = self._table_map.get(tname)
            if tbl is None:
                continue
            pk_set = {pk.lower() for pk in tbl.primary_keys}
            fk_cols = {fk.column.lower() for fk in tbl.foreign_keys}

            for col in tbl.columns:
                cname = col.name.lower()
                c_tokens = set(_split_identifier(cname))
                meaningful = {m for m in c_tokens.intersection(expanded_tokens) if m != "id"}
                boost = retrieved_col_boosts.get((tname, cname), 0.0)
                is_pk = cname in pk_set
                is_fk = cname in fk_cols
                dtype_lower = (col.data_type or "").lower()
                is_numeric = any(nt in dtype_lower for nt in _NUMERIC_TYPE_TOKENS)

                score = boost + (2.0 * len(meaningful))
                reasons: list[str] = []
                if meaningful:
                    reasons.append(f"matches terms ({', '.join(sorted(meaningful))})")
                if is_pk and (ops.group_by or ops.aggregation):
                    score += 0.8
                    reasons.append("primary key for grouping/joining")
                if is_fk and len(table_names) > 1:
                    score += 0.7
                    reasons.append("foreign key for table join")
                if is_numeric and ops.aggregation and any(
                    fn in ops.aggregation_functions for fn in ("SUM", "AVG", "MAX", "MIN")
                ) and not is_pk and not is_fk:
                    score += 0.8
                    reasons.append("numeric metric column for aggregation")
                if any(n in cname for n in ("name", "title")) and not is_pk:
                    score += 0.6
                    reasons.append("descriptive label column")

                if score >= 0.8 and (tname, cname) not in seen:
                    seen.add((tname, cname))
                    selected.append(
                        RelevantColumn(
                            table_name=tname,
                            column_name=cname,
                            data_type=col.data_type,
                            is_primary_key=is_pk,
                            score=round(score, 3),
                            reason="; ".join(reasons) if reasons else "retrieved context",
                        )
                    )

        selected.sort(key=lambda c: (-c.score, c.table_name, c.column_name))
        return selected[:15]

    # ── Join Path Discovery (BFS over Foreign Keys) ────────────────────────────

    def _discover_join_paths(
        self, selected_tables: List[str]
    ) -> Tuple[List[RelationshipEdge], List[JoinPath], List[str]]:
        if len(selected_tables) < 2:
            # Still expose direct FKs from the single table if useful
            single_edges: list[RelationshipEdge] = []
            if selected_tables:
                tbl = self._table_map.get(selected_tables[0])
                if tbl:
                    for fk in tbl.foreign_keys:
                        single_edges.append(
                            RelationshipEdge(
                                from_table=tbl.table_name.lower(),
                                from_column=fk.column.lower(),
                                to_table=fk.referenced_table.lower(),
                                to_column=fk.referenced_column.lower(),
                                direction="many_to_one",
                            )
                        )
            return single_edges, [], []

        # Build undirected adjacency list for shortest-path discovery
        adj: Dict[str, List[Tuple[str, RelationshipEdge]]] = {}
        for tbl in self.schema.tables:
            src = tbl.table_name.lower()
            for fk in tbl.foreign_keys:
                dst = fk.referenced_table.lower()
                edge_fwd = RelationshipEdge(
                    from_table=src,
                    from_column=fk.column.lower(),
                    to_table=dst,
                    to_column=fk.referenced_column.lower(),
                    direction="many_to_one",
                )
                edge_rev = RelationshipEdge(
                    from_table=dst,
                    from_column=fk.referenced_column.lower(),
                    to_table=src,
                    to_column=fk.column.lower(),
                    direction="one_to_many",
                )
                adj.setdefault(src, []).append((dst, edge_fwd))
                adj.setdefault(dst, []).append((src, edge_rev))

        join_paths: list[JoinPath] = []
        all_edges: list[RelationshipEdge] = []
        seen_edge_keys: set[tuple[str, str, str, str]] = set()
        bridge_tables: list[str] = []
        selected_set = set(selected_tables)

        anchor = selected_tables[0]
        for target in selected_tables[1:]:
            path_result = self._bfs_path(adj, anchor, target)
            if path_result is None:
                continue
            nodes, edges = path_result
            join_paths.append(
                JoinPath(
                    tables=nodes,
                    edges=edges,
                    description=" -> ".join(nodes),
                )
            )
            for node in nodes:
                if node not in selected_set and node not in bridge_tables:
                    bridge_tables.append(node)
            for edge in edges:
                key = (edge.from_table, edge.from_column, edge.to_table, edge.to_column)
                if key not in seen_edge_keys:
                    seen_edge_keys.add(key)
                    all_edges.append(edge)

        return all_edges, join_paths, bridge_tables

    @staticmethod
    def _bfs_path(
        adj: Dict[str, List[Tuple[str, RelationshipEdge]]],
        start: str,
        goal: str,
    ) -> Optional[Tuple[List[str], List[RelationshipEdge]]]:
        if start == goal:
            return [start], []
        queue: deque[Tuple[str, List[str], List[RelationshipEdge]]] = deque(
            [(start, [start], [])]
        )
        visited: set[str] = {start}
        while queue:
            curr, path, edges = queue.popleft()
            for nxt, edge in sorted(adj.get(curr, []), key=lambda x: x[0]):
                if nxt in visited:
                    continue
                new_path = path + [nxt]
                new_edges = edges + [edge]
                if nxt == goal:
                    return new_path, new_edges
                visited.add(nxt)
                queue.append((nxt, new_path, new_edges))
        return None

    # ── Operations & Ambiguity Detection ───────────────────────────────────────

    def _detect_operations(
        self, question: str, raw_tokens: List[str]
    ) -> Tuple[RequiredOperations, List[str]]:
        q_lower = question.lower()
        tok_set = set(raw_tokens)
        agg_funcs: list[str] = []
        metrics: list[str] = []

        if tok_set.intersection({"count", "many", "number"}) or "how many" in q_lower:
            agg_funcs.append("COUNT")
            metrics.append("count")
        if tok_set.intersection({"sum", "total", "revenue", "sales", "spent", "spend", "spending"}):
            agg_funcs.append("SUM")
            metrics.append("sum/total")
        if tok_set.intersection({"average", "avg", "mean"}):
            agg_funcs.append("AVG")
            metrics.append("average")
        # Rate/ratio/percentage measures ("success rate", "conversion
        # ratio") are averages over the underlying rows — AVG of a flag or
        # SUM/COUNT — not lookups of pre-aggregated score columns.
        if _RATE_MEASURE_RE.search(q_lower) and "AVG" not in agg_funcs:
            agg_funcs.append("AVG")
            metrics.append("rate/ratio")
        # Explicit aggregate wording only — ranking superlatives ("longest",
        # "highest", "most") describe ORDER BY ... LIMIT, not GROUP BY
        # aggregates, so they intentionally do not add MAX/MIN here.
        if tok_set.intersection({"max", "maximum"}):
            agg_funcs.append("MAX")
            metrics.append("maximum")
        if tok_set.intersection({"min", "minimum"}):
            agg_funcs.append("MIN")
            metrics.append("minimum")

        # "which X has the most Y" implies COUNT/SUM + GROUP BY + ORDER BY
        if "most" in tok_set and "COUNT" not in agg_funcs and "SUM" not in agg_funcs:
            agg_funcs.append("COUNT")

        aggregation = len(agg_funcs) > 0
        order_by = bool(
            tok_set.intersection(
                {
                    "most", "top", "best", "worst", "highest", "lowest",
                    "largest", "smallest", "longest", "shortest", "sort",
                    "sorted", "order", "rank", "oldest", "newest", "recent",
                }
            )
        )
        # Temporal-series questions ("change by decade", "missions per year",
        # "trend over time") imply COUNT + GROUP BY on the time bucket +
        # chronological ORDER BY even without explicit aggregate wording.
        # A single concrete period ("during the year 2011", "in 2015-2020")
        # is a row filter, not a series — it must not force ordering on a
        # scalar aggregate.
        temporal_series = bool(
            _TEMPORAL_SERIES_RE.search(q_lower)
            and not _SINGLE_PERIOD_RE.search(q_lower)
        )
        if temporal_series:
            if "COUNT" not in agg_funcs and "SUM" not in agg_funcs:
                agg_funcs.append("COUNT")
                metrics.append("count")
            aggregation = True
            order_by = True
        group_by = aggregation and (
            bool(tok_set.intersection({"per", "each", "by", "which"}))
            or order_by and temporal_series
        )

        # WHERE detection: quoted literals, bare years, comparison
        # operators, comparative phrases ("more than 1.00"), range words,
        # and proper-noun entity filters ("flown by SpaceX").
        has_where = bool(
            re.search(r"['\"].*?['\"]", question)
            or re.search(r"\b(19|20)\d{2}\b", q_lower)
            or re.search(r"[><=]", q_lower)
            or _COMPARATIVE_FILTER_RE.search(q_lower)
            or re.search(r"\b(?:by|for|from|of)\s+[A-Z][A-Za-z0-9_]*", question)
            or tok_set.intersection(
                {"where", "from", "after", "before", "between", "greater", "above", "below", "only"}
            )
        )

        # Set-valued attribute questions ("which launch site and country
        # was used ...") return distinct entity tuples, not one row per
        # record — DISTINCT or GROUP BY on the requested attributes.
        distinct = bool(
            _DISTINCT_ENTITY_RE.search(q_lower) or "distinct" in tok_set
        )

        # LIMIT detection (e.g. "top 5", "first 10")
        limit: Optional[int] = None
        m_limit = re.search(r"\b(?:top|first|limit)\s+(\d+)\b", q_lower)
        if m_limit:
            limit = max(1, int(m_limit.group(1)))

        return (
            RequiredOperations(
                select=True,
                where=has_where,
                group_by=group_by,
                order_by=order_by,
                aggregation=aggregation,
                aggregation_functions=agg_funcs,
                limit=limit,
                distinct=distinct,
            ),
            metrics,
        )

    def _detect_ambiguity(
        self,
        raw_tokens: List[str],
        relevant_tables: List[RelevantTable],
        ops: RequiredOperations,
    ) -> Tuple[bool, Optional[str], List[str]]:
        tok_set = set(raw_tokens)
        ambiguous_hits = tok_set.intersection(_AMBIGUOUS_QUALIFIERS)
        if not ambiguous_hits:
            return False, None, []

        # If a concrete metric/disambiguator is present, it is NOT ambiguous
        if tok_set.intersection(self._concrete_disambiguators):
            return False, None, []

        qualifier = sorted(ambiguous_hits)[0]
        primary_table = relevant_tables[0].table_name if relevant_tables else "records"

        # Derive schema-grounded clarification options from actual columns/FKs
        options: list[str] = []
        tbl = self._table_map.get(primary_table)
        if tbl:
            for col in tbl.columns:
                dtype = (col.data_type or "").lower()
                cname = col.name.lower()
                if any(nt in dtype for nt in _NUMERIC_TYPE_TOKENS) and cname not in {
                    pk.lower() for pk in tbl.primary_keys
                }:
                    options.append(f"Highest {primary_table}.{cname}")
                elif any(tt in dtype for tt in _TEMPORAL_TYPE_TOKENS):
                    options.append(f"Most recent {primary_table}.{cname}")

        # Also check tables referencing primary_table via FK
        for other in self.schema.tables:
            for fk in other.foreign_keys:
                if fk.referenced_table.lower() == primary_table:
                    options.append(f"Most {other.table_name} records")
                    for ocol in other.columns:
                        if any(nt in (ocol.data_type or "").lower() for nt in _NUMERIC_TYPE_TOKENS) and ocol.name.lower() not in {
                            pk.lower() for pk in other.primary_keys
                        } and not ocol.name.lower().endswith("id"):
                            options.append(f"Highest total {other.table_name}.{ocol.name}")
                            break

        if not options:
            options = [
                f"Highest total value for {primary_table}",
                f"Most frequent activity for {primary_table}",
            ]

        # Deduplicate while preserving order
        deduped = list(dict.fromkeys(options))[:4]
        clar_q = (
            f"The term '{qualifier}' for '{primary_table}' is ambiguous. "
            f"Which metric should be used: {', '.join(deduped)}?"
        )
        return True, clar_q, deduped
