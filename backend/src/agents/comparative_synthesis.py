"""
IntelliAsk Research — Deterministic Multi-Paper Comparative Synthesis

Provides:
- build_comparative_context_text(): Groups retrieved passages by source document
  with page-level citations for structured multi-paper comparison.
- build_comparative_prompt(): Constructs an evidence-grounded comparative synthesis
  prompt instructing the LLM to contrast papers, attribute claims, separate similarities
  and differences, and explicitly mark missing evidence.
- generate_comparative_answer(): Streaming generator calling Ollama with the comparative
  prompt, compatible with the answer_generator signature in qa_service.py.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from typing import Any, Dict, Generator, List, Optional, Sequence

import requests

from backend.src.rag.citation import format_citation


OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2:1b"


def _extract_source_name(chunk: Any) -> str:
    """Extract normalized basename of source document from a chunk or dict."""
    if isinstance(chunk, dict):
        raw = chunk.get("source_filename") or chunk.get("source") or "Unknown"
    else:
        raw = getattr(chunk, "source_filename", None) or getattr(chunk, "source", None) or "Unknown"
    return os.path.basename(str(raw))


def build_comparative_context_text(
    passages: Sequence[Any],
    max_chars_per_chunk: int = 800,
) -> str:
    """
    Format retrieved passages grouped by source paper for multi-paper synthesis.

    Format:
    === Paper: [filename] ===
    [filename, p. X]
    <passage text>

    Args:
        passages: Sequence of Chunk objects or dicts.
        max_chars_per_chunk: Character budget per passage.

    Returns:
        Structured grounded context string organized paper-by-paper.
    """
    if not passages:
        return ""

    grouped: OrderedDict[str, List[Any]] = OrderedDict()
    for p in passages:
        src = _extract_source_name(p)
        if src not in grouped:
            grouped[src] = []
        grouped[src].append(p)

    sections: List[str] = []
    for src, chunks in grouped.items():
        chunk_lines: List[str] = []
        for c in chunks:
            cite = format_citation(c)
            text = c.get("text", "") if isinstance(c, dict) else getattr(c, "text", "")
            trimmed = text.strip()[:max_chars_per_chunk]
            chunk_lines.append(f"{cite}\n{trimmed}")
        passages_block = "\n\n".join(chunk_lines)
        sections.append(f"=== Paper: {src} ===\n{passages_block}")

    return "\n\n" + "\n\n".join(sections) + "\n"


def build_comparative_prompt(
    question: str,
    passages: Sequence[Any],
    paper_labels: Optional[Sequence[str]] = None,
) -> str:
    """
    Build a comparative synthesis prompt that instructs the LLM to compare
    the selected papers directly and objectively.

    Args:
        question: User's comparative research inquiry.
        passages: Qualifying evidence chunks across the selected papers.
        paper_labels: Optional list of paper filenames for explicit listing.

    Returns:
        Complete LLM prompt string.
    """
    if paper_labels is None:
        seen: OrderedDict[str, None] = OrderedDict()
        for p in passages:
            seen[_extract_source_name(p)] = None
        paper_labels = list(seen.keys())

    papers_list = "\n".join(f"- {p}" for p in paper_labels) if paper_labels else "(None specified)"
    context_text = build_comparative_context_text(passages)

    prompt = f"""You are an expert scientific literature analyst conducting an evidence-grounded comparative synthesis across multiple research papers.

Selected Papers Being Compared:
{papers_list}

Retrieved Evidence (grouped by paper):
{context_text}

Research Question:
{question}

Synthesize a structured, evidence-based comparative response adhering strictly to these rules:
1. EXPLICIT COMPARATIVE FOCUS: Directly compare and contrast the selected papers along the specific dimensions raised by the question (e.g. methodologies, datasets, sensors, performance metrics, limitations).
2. STRICT PAPER ATTRIBUTION: Attribute every substantive assertion, metric, sensor, or method to its specific paper using its citation format, e.g. [paper.pdf, p. 4].
3. SIMILARITIES AND DIFFERENCES: Clearly delineate where the papers align or employ similar techniques, and where their approaches, architectures, or findings diverge.
4. EVIDENCE-BOUNDED & EXPLICIT GAPS: Base comparisons solely on the provided evidence excerpts above. If an excerpt does not state a metric, dataset, sensor, or limitation for a particular paper, explicitly state that this information is not reported in the provided evidence for that paper. Do NOT invent, assume, or extrapolate missing values.
5. NO CROSS-PAPER CONTAMINATION: Never transfer or conflate numbers, methods, hardware, or conclusions from one paper to another.
6. CALIBRATED ABSTENTION: If the retrieved excerpts do not contain enough evidence to make a specific comparison or draw a conclusion, explicitly state that evidence is insufficient.
7. TAILORED STRUCTURE: Present the comparison clearly and logically according to the specific question (e.g. thematic dimensions, side-by-side contrasting, or methodological comparison), rather than forcing an empty generic template.

Comparative Synthesis:"""
    return prompt


def generate_comparative_answer(
    question: str,
    passages: Sequence[Any],
    model: str = DEFAULT_MODEL,
    paper_labels: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> Generator[str, None, None]:
    """
    Generate a streaming comparative answer via Ollama.
    Yields incremental tokens as strings.

    Args:
        question: User's comparative question.
        passages: Qualifying chunks across the selected papers.
        model: Ollama model name.
        paper_labels: Optional list of paper filenames.

    Yields:
        Tokens as strings.
    """
    if not passages:
        yield "I could not find sufficient evidence across the selected papers to synthesize a comparison for this question."
        return

    prompt = build_comparative_prompt(question, passages, paper_labels=paper_labels)

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": True,
            },
            stream=True,
            timeout=60,
        )

        if response.status_code == 404:
            yield f"❌ Model '{model}' not found. Run: ollama pull {model}"
            return
        elif response.status_code != 200:
            yield f"⚠️ Ollama error {response.status_code}: {response.text}"
            return

        for line in response.iter_lines():
            if line:
                try:
                    data = json.loads(line.decode("utf-8"))
                    token = data.get("response", "")
                    if token:
                        yield token
                    if data.get("done", False):
                        break
                except json.JSONDecodeError:
                    continue

    except requests.exceptions.RequestException as e:
        yield f"⚠️ Could not connect to Ollama at {OLLAMA_URL}. Ensure Ollama is running. ({type(e).__name__})"

