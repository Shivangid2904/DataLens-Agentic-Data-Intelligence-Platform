// DataLens Stage 11 — TypeScript contracts for the LangGraph query API.
// Mirrors backend/src/api/datalens_router.py and backend/src/analytics/*.
// Consumed by Stage 12 UI components; no runtime logic here.

// ── Datasets (Stage 13) ─────────────────────────────────────────────────────

/** Canonical dataset identifiers accepted by the backend. */
export type DatasetId = 'chinook' | 'orbitiq'

export const DEFAULT_DATASET: DatasetId = 'chinook'

export interface DatasetInfo {
  id: DatasetId
  name: string
  description: string
}

export const DATASETS: DatasetInfo[] = [
  {
    id: 'chinook',
    name: 'Chinook',
    description: 'Music store analytics — artists, albums, tracks, invoices.',
  },
  {
    id: 'orbitiq',
    name: 'OrbitIQ',
    description: 'Space mission intelligence — organizations, launch sites, missions.',
  },
]

// ── REST response (POST /api/datalens/query) ────────────────────────────────

export interface DataLensQueryRequest {
  question: string
  conversation_context?: string | null
  /** Stage 13 — target dataset. Defaults to 'chinook' server-side. */
  database?: DatasetId | string | null
}

export interface DataLensQueryResponse {
  status: string
  question: string
  /** Stage 13 — dataset the query ran against (backend always sets this). */
  database?: string
  generated_sql?: string | null
  explanation?: string | null
  attempts?: number
  attempts_log?: AttemptLogEntry[]
  semantic_warnings?: string[]
  relevant_tables?: string[]
  retrieved_evidence?: EvidenceItem[]
  /** Stage 16 — evidence selected for prompt injection + rendered block. */
  selected_evidence?: EvidenceItem[]
  evidence_block?: string | null
  /** Stage 16 — verified, evidence-grounded answer (optional). */
  verified_answer?: VerifiedAnswer | null
  columns?: string[]
  rows?: Array<Array<unknown>>
  row_count?: number
  truncated?: boolean
  execution_time_ms?: number | null
  result_verification?: ResultVerification | null
  analytics?: AnalyticsResult | null
  chart_spec?: ChartSpec | null
  answer_summary?: string | null
  error_message?: string | null
  /** Stage 17.4.2 — present when the retry loop stopped before max attempts. */
  retry_stop_reason?: string | null
}

// ── Evidence inspection (Stage 18.5) ────────────────────────────────────────
// Shapes mirror what the graph's finalize node actually places in the
// response. Every field is optional — older/partial payloads must render.

/** One retrieved or prompt-selected evidence chunk. */
export interface EvidenceItem {
  rank?: number
  score?: number
  retriever?: string
  chunk_id?: string
  doc_id?: string
  doc_type?: string
  source?: string
  content?: string
  tables?: string[]
  columns?: string[]
  [key: string]: unknown
}

/** One entry in attempts_log — a single SQL generation attempt outcome. */
export interface AttemptLogEntry {
  attempt?: number
  outcome?: string
  sql?: string
  error_type?: string
  validation_error?: string
  diagnostics?: string[]
  [key: string]: unknown
}

// ── Stage 16: verified answers ───────────────────────────────────────────────

export interface VerifiedClaim {
  kind: 'numerical' | 'documental'
  text: string
  status: 'supported' | 'unsupported'
  reason?: string
  citations?: string[]
  evidence_refs?: string[]
  /** Stage 17.2 — semantic verdict (documentary claims only). */
  verdict?: 'supported' | 'contradicted' | 'insufficient' | 'unresolvable' | null
  /** Stage 17.2 diagnostic — lexical overlap result (never a verdict). */
  lexical_pass?: boolean | null
  lexical_overlap_score?: number | null
  evaluator?: 'deterministic' | 'llm' | string | null
}

export interface VerifiedAnswer {
  /** verified | partial | uncertain */
  status: string
  text: string
  claims?: VerifiedClaim[]
  unverified_claims?: string[]
  citations?: Array<Record<string, unknown>>
  uncertainty?: string | null
  /** Stage 17.2 — documentary claims sent to semantic evaluation. */
  semantic_evaluated?: number
  /** Stage 17.2 — claims the evaluator marked contradicted. */
  contradicted_claims?: string[]
}

// ── Analytics ───────────────────────────────────────────────────────────────

export interface NumericStats {
  min: number
  max: number
  mean: number
  sum: number
  count: number
  distinct_count: number
}

export interface ColumnProfile {
  name: string
  kind: 'numeric' | 'categorical' | 'temporal' | 'boolean' | 'text' | 'empty' | string
  null_count?: number
  numeric?: NumericStats | null
  temporal_min?: string | null
  temporal_max?: string | null
  distinct_count?: number | null
  top_values?: Array<[string, number]>
}

export interface KPI {
  label: string
  column: string
  value: number
  format?: 'number' | 'currency' | 'percent' | string
}

export interface TrendInfo {
  column: string
  temporal_column: string
  direction: 'increasing' | 'decreasing' | 'stable' | 'insufficient' | string
  first_half_mean?: number | null
  second_half_mean?: number | null
}

export interface AnalyticsResult {
  row_count: number
  column_count: number
  truncated?: boolean
  is_empty?: boolean
  columns?: ColumnProfile[]
  kpis?: KPI[]
  trends?: TrendInfo[]
  notes?: string[]
}

// ── Result verification ─────────────────────────────────────────────────────

export interface VerificationDiagnostic {
  code: string
  severity: 'info' | 'warning' | string
  message: string
}

export interface ResultVerification {
  row_count: number
  column_count: number
  is_empty: boolean
  truncated: boolean
  diagnostics?: VerificationDiagnostic[]
}

// ── ChartSpec ───────────────────────────────────────────────────────────────

export type ChartType =
  | 'bar'
  | 'line'
  | 'pie'
  | 'donut'
  | 'scatter'
  | 'histogram'
  | 'kpi'
  | 'table'

export type AxisType = 'category' | 'temporal' | 'numeric'
export type DataFormat = 'number' | 'currency' | 'percent' | 'date' | 'text'

export interface ChartAxis {
  field: string
  label: string
  type?: AxisType
}

export interface YField {
  field: string
  label: string
  aggregate?: string | null
  format?: DataFormat
}

export interface ChartSpec {
  chart_type: ChartType
  title: string
  subtitle?: string | null
  x_axis?: ChartAxis | null
  y_axis?: YField[]
  series_field?: string | null
  data?: Array<Record<string, unknown>>
  max_points?: number
  truncated?: boolean
  confidence?: number
  fallback_reason?: string | null
}

// ── SSE contract (POST /api/datalens/query/stream) ──────────────────────────

export type SSEEventType =
  | 'query_started'
  | 'stage'
  | 'result_ready'
  | 'completed'
  | 'failed'
  | 'heartbeat'

export interface SSEEnvelope<T = unknown> {
  request_id: string
  type: SSEEventType
  payload: T
}

export interface QueryStartedPayload {
  question_len: number
  /** Stage 13 — dataset the stream is executing against. */
  database?: string
}

export interface StagePayload {
  node: string
  /** 'completed' for successful nodes; terminal GraphState status on failure
   *  (generation_failed, validation_failed, semantic_failed,
   *  execution_failed, abstained, completed). */
  status: 'completed' | string
  attempt?: number
  /** Sanitized failure reason, present only on failed stage outcomes. */
  error_message?: string
}

export interface ResultReadyPayload {
  row_count: number
  columns: string[]
  truncated: boolean
}

export interface FailedPayload {
  status: string
  error_message: string
}

export type DataLensSSEEvent =
  | SSEEnvelope<QueryStartedPayload>
  | SSEEnvelope<StagePayload>
  | SSEEnvelope<ResultReadyPayload>
  | SSEEnvelope<DataLensQueryResponse>
  | SSEEnvelope<FailedPayload>
  | SSEEnvelope<Record<string, never>>
