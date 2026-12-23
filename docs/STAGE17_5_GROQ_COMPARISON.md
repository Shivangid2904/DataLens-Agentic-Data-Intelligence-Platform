# Stage 17.5 — Groq `openai/gpt-oss-120b` vs Ollama `llama3.2:latest`

Bounded single-run model comparison. Retrieval ablation only, all 50
benchmark cases (chinook 30 + orbitiq 20), one repetition, unchanged
prompts/scoring/methodology (`run_stage16_eval.py` row schema +
`_aggregate_ablation`).

## Implementation

- `backend/src/agents/llm/groq.py` (new): `GroqLLMProvider` — OpenAI-compatible
  `POST {GROQ_BASE_URL}/chat/completions` via `requests` (no new deps),
  `response_format=json_object`, Bearer auth from `GROQ_API_KEY` env only.
  Error mapping: 401/403→`LLMConfigurationError`; 404/429/5xx→
  `LLMUnavailableError` (recoverable); timeout/connection→
  `LLMTimeoutError`/`LLMUnavailableError`; other non-200/empty→
  `LLMResponseError`.
- `backend/src/agents/llm/fallback.py` (new): `FallbackLLMProvider` —
  per-call fallback to a secondary provider on recoverable errors only;
  `fallback_count` metric; non-recoverable errors propagate.
- `backend/src/agents/llm/settings.py`: `LLM_PROVIDER=groq` branch —
  `GROQ_BASE_URL` (default `https://api.groq.com/openai/v1`),
  `GROQ_MODEL` (default `openai/gpt-oss-120b`), `SQL_LLM_MODEL` override;
  `OLLAMA_*` vars do not leak into Groq settings.
- `backend/src/agents/llm/__init__.py`: `create_llm_provider` returns
  `FallbackLLMProvider(Groq, Ollama)` when `provider=groq`; Ollama remains
  the default and is unchanged otherwise.
- `.env.example`: documented `LLM_PROVIDER`/`GROQ_*` vars (no secrets).
- `backend/tests/test_groq_provider.py` (new): 18 tests — payload shape,
  auth header, status→error mapping, timeout, empty content, fallback
  semantics, settings/factory wiring.
- Eval harness: `/tmp/stage17_5_groq_eval.py` (container) — retrieval-only
  runner reusing Stage 16 helpers, plus per-call provider/duration spy.

## Smoke test (measured)

- `/models` auth: HTTP 200, `openai/gpt-oss-120b` available (11 models).
- End-to-end graph run: `completed`, 1 attempt, 11.3 s, provider=groq,
  valid SQL executed (275 rows).
- Fallback live check (`GROQ_MODEL=nonexistent-model-xyz`): Groq 404 →
  `LLMUnavailableError` → per-call Ollama fallback → `completed`,
  `fallback_count=1`. Verified working.

## Benchmark results (measured, single run)

Artifacts: `evaluation/results/stage17_5_groq/`
(`stage17_5_groq.json`, `per_case.jsonl`, `stage17_5_partial.json`,
`eval.log`).

| Metric | Groq gpt-oss-120b | Ollama llama3.2 (Stage 16) | Ollama (Stage 17 reps, ~mean) |
|---|---:|---:|---:|
| Exact matches | **31/50 (62%)** | 20/50 (40%) | ~21/50 (~41.3%) |
| — chinook | 23/30 (76.7%) | 14/30 | 15/30 |
| — orbitiq | 8/20 (40%) | 6/20 | 6/20 |
| Completion | **49/50 (98%)** | 44/50 (88%) | 47/50 (94%) |
| validation_failed | 0 | — | — |
| semantic_failed | 0 | — | — |
| execution_failed | 0 | — | — |
| generation_failed | 1 (`oi-cx-02`, `LLMResponseError`) | — | — |
| Mean latency | 8.8 s | ~39–43 s | ~38–43 s |
| Median latency | **2.8 s** | ~25–34 s | ~25–34 s |
| p95 latency | 38.3 s | ~86–97 s | ~86–97 s |
| Mean attempts | 1.00 (zero retries) | >1 | >1 |
| LLM calls (scored cases) | 50 total: 43 groq, 6 ollama-fallback, 1 error | — | — |
| LLM calls incl. warmup | 52 total (2 untimed warmup calls, both groq) | n/a | n/a |
| Fallback occurrences | 6 calls (~11.5%), all HTTP 429 | n/a | n/a |
| Groq call latency | mean 4.1 s, median 2.3 s, max 11.3 s | n/a | n/a |
| Ollama-fallback call latency | mean 42.3 s, median 40.0 s | — | — |

Per-case provider attribution is recorded in `per_case.jsonl`
(`llm_calls[].provider`); 43 cases were served entirely by Groq.

## Analysis (measured vs inferred)

- **Measured**: +10 exact matches over the best historical Ollama run
  (+52% relative), +2–5 completion, ~10× median latency reduction,
  zero validation/semantic/execution failures, zero correction retries.
- **Measured**: 6/52 calls (11.5%) hit Groq HTTP 429 (free-tier rate
  limit) and were served by Ollama fallback — all 6 still completed.
- **Inferred**: the single `generation_failed` (`oi-cx-02`) was a
  non-recoverable `LLMResponseError` from Groq (HTTP 200 with unusable
  payload, 2.7 s) — fallback correctly did not mask it. One run cannot
  establish statistical significance; the margin (+10 matches) is large
  but should be confirmed with a repetition before production reliance.
- **Inferred**: orbitiq improved less (6→8) than chinook (14→23);
  dataset-specific difficulty, not provider noise, likely explains it.

## Recommendation

**Groq primary + Ollama fallback** for latency-sensitive deployments,
with Ollama retained as default for offline/air-gapped use. Evidence:
62% vs ~41% exact-match, 98% vs 94% completion, ~10× faster median —
with fallback proven live. Caveats: free-tier 429s (~11% of calls),
one non-recoverable provider error, single-run accuracy.

## Hosted-provider privacy note

When `LLM_PROVIDER=groq` is selected, the same prompt payloads used for
Ollama — question text, schema context, and retrieved evidence blocks —
are sent to `api.groq.com` over HTTPS. The API key travels only in the
`Authorization` header and is never placed in request bodies, logs, or
artifacts (verified by unit test). No additional user data is transmitted
beyond what the existing prompts already contain. Deployments handling
sensitive schemas/questions should treat Groq as a third-party processor;
Ollama remains the fully-local option.

## Restrictions

`.env`/`.kiro/` untouched; no secrets written or logged (key injected
via `docker exec -e` only); Stage 15/16 artifacts and all prior Stage 17
results preserved (`evaluation/results/` is gitignored; new dir added
alongside); no commits/pushes; Ollama remains the default provider.
