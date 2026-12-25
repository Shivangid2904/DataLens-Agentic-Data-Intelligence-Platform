import { useEffect, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import {
  AlertCircle,
  ArrowUp,
  Database,
  PlusCircle,
  RotateCcw,
  Square,
  Sparkles,
} from 'lucide-react'
import { useDatalensQuery } from '../useDatalensQuery'
import StageTimeline from '../components/StageTimeline'
import EvidencePanel from '../components/EvidencePanel'
import ResultsTable from '../components/ResultsTable'
import ChartRenderer from '../components/ChartRenderer'
import AnalyticsPanel from '../components/AnalyticsPanel'
import DatasetSelect from '../components/DatasetSelect'
import type { QueryRecord } from '../historyStore'
import { recordQuery } from '../historyStore'
import { QUERY_EXAMPLES } from '../constants'
import { getDataset, isDatasetId, setDataset } from '../datasetStore'
import { DATASETS, type DatasetId } from '../../lib/datalens'
import { DL_ROUTES } from '../routes'

export default function WorkspacePage() {
  const { state, run, cancel, reset } = useDatalensQuery()
  const [question, setQuestion] = useState('')
  const [dataset, setDatasetState] = useState<DatasetId>(() => getDataset())
  const [recordedId, setRecordedId] = useState<string | null>(null)
  const taRef = useRef<HTMLTextAreaElement>(null)
  const location = useLocation()
  const navigate = useNavigate()
  const autostartedRef = useRef(false)

  // Auto-run a question handed off from the New Query page. The dataset
  // travels with it; a bare visit keeps the persisted selection.
  useEffect(() => {
    const navState = location.state as
      | { autostart?: string; database?: string }
      | null
    const pending = navState?.autostart
    if (pending && !autostartedRef.current && state.phase === 'idle') {
      autostartedRef.current = true
      const handed = isDatasetId(navState?.database)
        ? (navState!.database as DatasetId)
        : dataset
      setDatasetState(handed)
      setDataset(handed)
      setQuestion(pending)
      run(pending, undefined, handed)
      navigate(location.pathname, { replace: true, state: null })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.state, state.phase])

  const running = state.phase === 'running'
  const result = state.result

  // Record finished queries into history (once per request). Failed
  // workflows that produced a response payload are recorded too so the
  // user can see what failed.
  useEffect(() => {
    if (
      (state.phase === 'completed' || state.phase === 'failed') &&
      result &&
      recordedId !== state.requestId &&
      state.requestId
    ) {
      const rec: QueryRecord = {
        id: state.requestId,
        question: result.question ?? question,
        database: result.database ?? dataset,
        status: result.status,
        rowCount: result.row_count ?? 0,
        chartType: result.chart_spec?.chart_type ?? null,
        answerSummary: result.answer_summary ?? null,
        timestamp: new Date().toISOString(),
      }
      recordQuery(rec)
      setRecordedId(state.requestId)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state.phase, result, state.requestId])

  const selectDataset = (id: DatasetId) => {
    setDatasetState(id)
    setDataset(id)
  }

  const submit = () => {
    const q = question.trim()
    if (!q || running) return
    setRecordedId(null)
    run(q, undefined, dataset)
  }

  // Re-run the preserved question against the same dataset after a failure.
  const retry = () => {
    const q = (result?.question ?? question).trim()
    if (!q || running) return
    setRecordedId(null)
    run(q, undefined, result?.database ?? dataset)
  }

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submit()
    }
  }

  return (
    <div className="max-w-[1200px] mx-auto px-5 py-6 space-y-5">
      {/* Query composer */}
      <div className="dl-card p-4">
        <div className="flex items-start gap-3">
          <div
            className="flex items-center justify-center rounded-lg shrink-0 mt-1"
            style={{
              width: 36,
              height: 36,
              background: 'rgba(167,199,231,0.10)',
              border: '1px solid rgba(167,199,231,0.2)',
            }}
          >
            <Sparkles size={17} color="var(--dl-accent)" />
          </div>
          <div className="flex-1 min-w-0">
            <div className="flex items-center justify-between mb-1.5">
              <label htmlFor="dl-question" className="dl-label">
                Ask a question about your data
              </label>
              <DatasetSelect
                value={dataset}
                onChange={selectDataset}
                disabled={running}
                id="dl-workspace-dataset"
              />
            </div>
            <textarea
              id="dl-question"
              ref={taRef}
              className="dl-input resize-none"
              rows={2}
              placeholder="e.g. Show monthly revenue for the last year…"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={onKeyDown}
              disabled={running}
              aria-label="Natural language question"
            />
            <div className="flex items-center justify-between mt-2.5">
              <span className="text-[0.75rem]" style={{ color: 'var(--dl-text-muted)' }}>
                Read-only analytics · results are verified before display
              </span>
              <div className="flex items-center gap-2">
                {running ? (
                  <button className="dl-btn dl-btn-danger dl-btn-sm" onClick={cancel}>
                    <Square size={13} /> Stop
                  </button>
                ) : (
                  <button className="dl-btn dl-btn-ghost dl-btn-sm" onClick={reset} disabled={state.phase === 'idle'}>
                    Clear
                  </button>
                )}
                <button
                  className="dl-btn dl-btn-primary dl-btn-sm"
                  onClick={submit}
                  disabled={running || !question.trim()}
                  aria-label="Run query"
                >
                  {running ? (
                    <span className="dl-dot dl-dot-info dl-dot-pulse" />
                  ) : (
                    <ArrowUp size={14} />
                  )}
                  {running ? 'Running…' : 'Run'}
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Example prompts */}
      {state.phase === 'idle' && (
        <div className="flex flex-wrap gap-2">
          {QUERY_EXAMPLES[dataset].map((ex) => (
            <button
              key={ex}
              className="dl-badge dl-hover"
              style={{ cursor: 'pointer', padding: '0.4rem 0.8rem' }}
              onClick={() => {
                setQuestion(ex)
                taRef.current?.focus()
              }}
            >
              {ex}
            </button>
          ))}
        </div>
      )}

      {/* Two-column workspace: progress + results */}
      <div className="dl-workspace-grid grid gap-5">
        {/* Left: workflow progress */}
        <div className="space-y-4">
          <StageTimeline
            stages={state.stages}
            running={running}
            errorMessage={state.error}
          />

          {state.requestId && (
            <div className="dl-card-elevated p-3">
              <div className="dl-label mb-1">Request</div>
              <div className="dl-mono text-[0.7rem] break-all" style={{ color: 'var(--dl-text-muted)' }}>
                {state.requestId}
              </div>
            </div>
          )}
        </div>

        {/* Right: results */}
        <div className="space-y-5 min-w-0">
          {/* Error / cancelled states */}
          {state.phase === 'failed' && (
            <div className="dl-card p-5" role="alert">
              <div className="flex items-center gap-2.5">
                <AlertCircle size={18} style={{ color: 'var(--dl-error)' }} />
                <span className="font-semibold" style={{ color: 'var(--dl-error)' }}>
                  Query failed
                </span>
                <span className="dl-badge dl-badge-error ml-auto">
                  {result?.generated_sql ? 'Execution failure' : 'Generation failure'}
                </span>
              </div>
              <p className="text-[0.875rem] mt-2" style={{ color: 'var(--dl-text-secondary)' }}>
                {state.error}
              </p>
              <p className="text-[0.8125rem] mt-1.5" style={{ color: 'var(--dl-text-muted)' }}>
                {result?.generated_sql
                  ? 'SQL was generated but could not be validated or executed. Check the workflow stages for the failing step.'
                  : 'No SQL was produced — this is usually a configuration or model availability issue, not a problem with your question.'}
                {' '}Your question is preserved below; edit it and retry, or adjust the backend configuration.
              </p>
              <div className="flex items-center gap-2 mt-3">
                <button className="dl-btn dl-btn-primary dl-btn-sm" onClick={retry}>
                  <RotateCcw size={13} /> Retry
                </button>
                <button
                  className="dl-btn dl-btn-ghost dl-btn-sm"
                  onClick={() => {
                    setQuestion(result?.question ?? question)
                    taRef.current?.focus()
                  }}
                >
                  Edit question
                </button>
              </div>
            </div>
          )}

          {state.phase === 'cancelled' && (
            <div className="dl-card p-5">
              <span className="font-semibold" style={{ color: 'var(--dl-warning)' }}>
                Query cancelled
              </span>
              <p className="text-[0.875rem] mt-2" style={{ color: 'var(--dl-text-secondary)' }}>
                The request was stopped. Any partial progress above reflects completed stages only.
              </p>
            </div>
          )}

          {/* Answer summary (suppressed on failure — the error card covers it) */}
          {result?.answer_summary && state.phase !== 'failed' && (
            <div className="dl-card p-4">
              <div className="dl-label mb-1.5">Summary</div>
              <p className="text-[0.9rem] leading-relaxed" style={{ color: 'var(--dl-text)' }}>
                {result.answer_summary}
              </p>
            </div>
          )}

          {/* Stage 16 — verified, evidence-grounded answer */}
          {result?.verified_answer && state.phase !== 'failed' && (
            <div className="dl-card p-4">
              <div className="dl-label mb-1.5 flex items-center gap-2">
                Verified answer
                <span
                  className="text-[0.7rem] px-1.5 py-0.5 rounded"
                  style={{
                    color:
                      result.verified_answer.status === 'verified'
                        ? 'var(--dl-success, #7fbf7f)'
                        : 'var(--dl-warning)',
                    border: '1px solid currentColor',
                  }}
                >
                  {result.verified_answer.status}
                </span>
              </div>
              {result.verified_answer.text ? (
                <p className="text-[0.9rem] leading-relaxed" style={{ color: 'var(--dl-text)' }}>
                  {result.verified_answer.text}
                </p>
              ) : (
                <p className="text-[0.9rem] leading-relaxed" style={{ color: 'var(--dl-text-secondary)' }}>
                  {result.verified_answer.uncertainty ??
                    'No claims could be verified against the results or evidence.'}
                </p>
              )}
              {(result.verified_answer.unverified_claims?.length ?? 0) > 0 && (
                <p className="text-[0.78rem] mt-2" style={{ color: 'var(--dl-text-secondary)' }}>
                  {result.verified_answer.unverified_claims!.length} claim(s) omitted — not
                  supported by the query results or retrieved evidence.
                </p>
              )}
            </div>
          )}

          {/* Status banner for non-completed statuses */}
          {result && result.status !== 'completed' && (
            <div
              className="dl-card p-4 flex items-center gap-3"
              style={{ borderColor: 'rgba(232,201,138,0.3)' }}
            >
              <Database size={16} style={{ color: 'var(--dl-warning)' }} />
              <div>
                <div className="text-[0.875rem] font-semibold" style={{ color: 'var(--dl-warning)' }}>
                  {result.status.replace(/_/g, ' ')}
                </div>
                {result.error_message && (
                  <div className="text-[0.8125rem]" style={{ color: 'var(--dl-text-muted)' }}>
                    {result.error_message}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* SQL */}
          {result?.generated_sql && (
            <div className="dl-card p-4">
              <div className="flex items-center justify-between mb-2">
                <div className="dl-label">Generated SQL</div>
                <span className="dl-badge">
                  {result.attempts ?? 1} attempt{(result.attempts ?? 1) === 1 ? '' : 's'}
                </span>
              </div>
              <pre className="dl-code">{result.generated_sql}</pre>
              {result.explanation && (
                <p className="text-[0.8125rem] mt-2.5" style={{ color: 'var(--dl-text-muted)' }}>
                  {result.explanation}
                </p>
              )}
              {(result.semantic_warnings ?? []).length > 0 && (
                <div className="mt-2 space-y-1">
                  {result.semantic_warnings!.map((w, i) => (
                    <div key={i} className="text-[0.75rem]" style={{ color: 'var(--dl-warning)' }}>
                      ⚠ {w}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Chart — KPI specs have no axes; the KPI card in AnalyticsPanel
              is their visualization, so an empty chart frame is suppressed. */}
          {result?.chart_spec &&
            result.chart_spec.chart_type !== 'table' &&
            result.chart_spec.chart_type !== 'kpi' && (
            <div className="dl-card p-4">
              <div className="flex items-center justify-between mb-3">
                <div className="dl-label">Visualization</div>
                <span className="dl-badge dl-badge-info">{result.chart_spec.chart_type}</span>
              </div>
              <ChartRenderer spec={result.chart_spec} />
            </div>
          )}

          {/* Verification + analytics */}
          <AnalyticsPanel
            analytics={result?.analytics ?? null}
            verification={result?.result_verification ?? null}
          />

          {/* Results table */}
          {result && result.status === 'completed' && (result.columns?.length ?? 0) > 0 && (
            <div className="dl-card p-4">
              <div className="flex items-center justify-between mb-3">
                <div className="dl-label flex items-center gap-2">
                  Results
                  <span className="dl-badge">
                    {DATASETS.find((d) => d.id === (result.database ?? dataset))?.name ??
                      result.database ??
                      dataset}
                  </span>
                </div>
                <span className="text-[0.75rem]" style={{ color: 'var(--dl-text-muted)' }}>
                  {result.row_count ?? result.rows?.length ?? 0} rows
                  {result.truncated ? ' · truncated' : ''}
                </span>
              </div>
              <ResultsTable
                columns={result.columns ?? []}
                rows={result.rows ?? []}
                truncated={result.truncated}
                rowCount={result.row_count}
              />
            </div>
          )}

          {/* Stage 18.5 — evidence inspection: real backend payloads only.
              Visible while running (live execution/timeline) and after any
              terminal response, including failures. */}
          {(running || result) && (
            <EvidencePanel
              result={result}
              stages={state.stages}
              running={running}
              requestId={state.requestId}
              liveRowCount={state.rowCount}
              liveColumns={state.columns}
            />
          )}

          {/* Empty state */}
          {state.phase === 'idle' && (
            <div className="dl-card">
              <div className="dl-empty">
                <Database size={32} />
                <div className="dl-empty-title">No query yet</div>
                <div className="dl-empty-desc">
                  Ask a natural-language question above, or use{' '}
                  <button
                    onClick={() => navigate(DL_ROUTES.newQuery)}
                    style={{ color: 'var(--dl-accent)', background: 'none', border: 'none', cursor: 'pointer', padding: 0, textDecoration: 'underline' }}
                  >
                    New Query
                  </button>{' '}
                  for a focused entry experience. DataLens generates verified SQL,
                  executes it read-only, and visualizes the results.
                </div>
                <button
                  className="dl-btn dl-btn-primary dl-btn-sm mt-3"
                  onClick={() => navigate(DL_ROUTES.newQuery)}
                >
                  <PlusCircle size={14} /> Start a new query
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
