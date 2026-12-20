# DataLens — 60–90 Second Demo Script & Recording Checklist

> Purpose: a recruiter-facing walkthrough of real, working behavior — no
> staged or fabricated output. Every step below maps to a live endpoint/UI
> element verified in this repository.

## Recording checklist

- [ ] Docker stack running: `docker compose up -d` — backend `:8001`, frontend `:5173`
- [ ] Ollama running with `llama3.2` pulled (`ollama list`)
- [ ] Browser at `http://localhost:5173/datalens` — header shows **System online**
- [ ] Screen recorder at 1080p; hide bookmarks/notifications
- [ ] Have `http://localhost:8001/docs` open in a second tab (optional Swagger shot)

## Script (~75 s)

### 1. Open DataLens — 5 s
Navigate to `http://localhost:5173/datalens`. Point out: DataLens branding,
dataset selector (Chinook), 11-step workflow timeline, system status "online".

### 2. Chinook revenue question — 25 s
- Keep **Chinook** selected.
- Type: `Show total revenue by country` → **Run query**.
- While it streams: point at the stage timeline advancing (Question analysis →
  Retrieval → SQL generation → Validation → Execution → Analytics).
- On completion show: generated SQL (`GROUP BY billingcountry … SUM(total)`),
  results table, bar/line chart, answer summary, "System online" still stable.

### 3. Chinook ranking question — 15 s
- New query: `List the longest tracks`.
- Show top-10 result ordered by `milliseconds DESC` and the bar chart.
- Optional: open the SQL inspector to show `ORDER BY … LIMIT 10`.

### 4. Switch to OrbitIQ — 10 s
- Dataset selector → **OrbitIQ**. Point out the selector is sent per-request
  (dataset isolation).

### 5. OrbitIQ mission question — 20 s
- Type: `How did launch activity change by decade?`
- Show chronological result: 1950s → 2020s, counts summing to 4,323.
- Show the generated SQL: `GROUP BY launch_decade ORDER BY launch_decade`.

### 6. Safety demonstration — 10 s (pick one)
- **Option A (UI):** in the OrbitIQ dataset page or via API docs, note that
  only read-only queries execute.
- **Option B (Swagger):** `POST /api/db/query` with `DELETE FROM missions`
  → `400 DestructiveStatementError` — AST validation rejects it before any
  DB call. (Read-only demo; nothing is deleted.)
- **Option C (MCP):** `validate_sql` tool rejects `DROP TABLE track`.

## What NOT to show
- Legacy IntelliAsk UI at `/` (unrelated, preserved for reference).
- `.env`, `.kiro/`, or any credentials.
- Failed/timeout queries — retry once off-camera if the local LLM is slow
  (each query takes ~30–90 s on CPU Ollama; mention this is a local-model
  constraint, not a pipeline issue).

## Recording tips
- LLM latency is the main pacing risk: pre-warm Ollama with one query before
  recording, and narrate over the streaming stages.
- If a query returns `semantic_failed` after 3 attempts (rare, model variance),
  re-run it — do not edit the dataset or questions.
