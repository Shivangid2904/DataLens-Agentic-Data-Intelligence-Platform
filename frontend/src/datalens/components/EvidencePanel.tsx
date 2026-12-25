// Stage 18.5 — Evidence inspection panel.
// Renders ONLY fields the backend actually returns in
// DataLensQueryResponse / SSE events. Nothing is fabricated: missing
// fields render as explicit "not reported" states.

import { useState } from 'react'
import {
  Check,
  ChevronDown,
  ChevronRight,
  ClipboardCopy,
  Database,
  FileSearch,
  ListChecks,
  Play,
  ShieldCheck,
} from 'lucide-react'
import { cn } from '../../lib/utils'
import { highlightSql } from '../sqlHighlight'
import { stageLabel, type StageEntry } from '../useDatalensQuery'
import { DATASETS, type DataLensQueryResponse, type EvidenceItem } from '../../lib/datalens'

interface EvidencePanelProps {
  result: DataLensQueryResponse | null
  stages: StageEntry[]
  running: boolean
  requestId: string | null
  /** Live values from result_ready while the final response is pending. */
  liveRowCount: number | null
  liveColumns: string[]
}

type TabId = 'sql' | 'evidence' | 'execution' | 'verification' | 'timeline'

const TABS: Array<{ id: TabId; label: string; icon: typeof Database }> = [
  { id: 'sql', label: 'SQL', icon: Database },
  { id: 'evidence', label: 'Evidence', icon: FileSearch },
  { id: 'execution', label: 'Execution', icon: Play },
  { id: 'verification', label: 'Verification', icon: ShieldCheck },
  { id: 'timeline', label: 'Timeline', icon: ListChecks },
]

function datasetName(id?: string | null): string {
  return DATASETS.find((d) => d.id === id)?.name ?? id ?? '—'
}

function fmtMs(ms?: number | null): string {
  if (ms === null || ms === undefined) return '—'
  if (ms < 1000) return `${Math.round(ms)} ms`
  return `${(ms / 1000).toFixed(2)} s`
}

function fmtScore(score?: number): string {
  if (score === null || score === undefined) return '—'
  return score.toFixed(4)
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      // Clipboard unavailable (permissions/insecure context) — no-op.
    }
  }
  return (
    <button className="dl-btn dl-btn-ghost dl-btn-sm" onClick={copy} aria-label="Copy SQL">
      {copied ? <Check size={13} /> : <ClipboardCopy size={13} />}
      {copied ? 'Copied' : 'Copy'}
    </button>
  )
}

function SqlBlock({ sql, small }: { sql: string; small?: boolean }) {
  return (
    <pre className={cn('dl-code', small && 'text-[0.75rem]')}>
      {highlightSql(sql)}
    </pre>
  )
}

function OutcomeBadge({ outcome }: { outcome?: string }) {
  const map: Record<string, string> = {
    success: 'dl-badge-success',
    validated: 'dl-badge-info',
    validation_failed: 'dl-badge-error',
    semantic_failed: 'dl-badge-warning',
  }
  return (
    <span className={cn('dl-badge', map[outcome ?? ''] ?? '')}>
      {outcome ?? 'unknown'}
    </span>
  )
}

// ── Tab: Generated SQL ──────────────────────────────────────────────────────

function SqlTab({ result }: { result: DataLensQueryResponse }) {
  const attempts = result.attempts_log ?? []
  const [showAttempts, setShowAttempts] = useState(false)
  const executedSql = result.generated_sql

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2">
          <span className="dl-badge dl-badge-info">
            <Database size={11} /> {datasetName(result.database)}
          </span>
          <span className="dl-badge">
            {result.attempts ?? attempts.length ?? 1} attempt
            {(result.attempts ?? attempts.length ?? 1) === 1 ? '' : 's'}
          </span>
          {result.retry_stop_reason && (
            <span className="dl-badge dl-badge-warning">
              retry stopped: {result.retry_stop_reason}
            </span>
          )}
        </div>
        {executedSql && <CopyButton text={executedSql} />}
      </div>

      {executedSql ? (
        <>
          <div>
            <div className="dl-label mb-1.5">Executed SQL</div>
            <SqlBlock sql={executedSql} />
            <p className="text-[0.72rem] mt-1.5" style={{ color: 'var(--dl-text-muted)' }}>
              This is the normalized SQL that passed validation and was executed.
            </p>
          </div>
          {result.explanation && (
            <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-secondary)' }}>
              {result.explanation}
            </p>
          )}
        </>
      ) : (
        <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-muted)' }}>
          No SQL was generated for this query.
        </p>
      )}

      {attempts.length > 0 && (
        <div>
          <button
            className="dl-btn dl-btn-ghost dl-btn-sm"
            onClick={() => setShowAttempts(!showAttempts)}
            aria-expanded={showAttempts}
          >
            {showAttempts ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            Attempt history ({attempts.length})
          </button>
          {showAttempts && (
            <div className="mt-2 space-y-2">
              {attempts.map((a, i) => (
                <div key={i} className="dl-card-elevated p-3">
                  <div className="flex items-center gap-2 mb-1.5 flex-wrap">
                    <span className="dl-label">Attempt {a.attempt ?? i + 1}</span>
                    <OutcomeBadge outcome={a.outcome} />
                    {a.error_type && (
                      <span className="dl-badge dl-badge-error">{a.error_type}</span>
                    )}
                  </div>
                  {a.sql && <SqlBlock sql={a.sql} small />}
                  {a.validation_error && (
                    <p className="text-[0.75rem] mt-1.5" style={{ color: 'var(--dl-error)' }}>
                      {a.validation_error}
                    </p>
                  )}
                  {(a.diagnostics ?? []).length > 0 && (
                    <ul className="mt-1.5 space-y-0.5">
                      {a.diagnostics!.map((d, j) => (
                        <li key={j} className="text-[0.72rem]" style={{ color: 'var(--dl-warning)' }}>
                          {d}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// ── Tab: Retrieved evidence ─────────────────────────────────────────────────

function EvidenceItemRow({
  item,
  injected,
}: {
  item: EvidenceItem
  injected?: boolean
}) {
  const [open, setOpen] = useState(false)
  const title =
    item.source ||
    item.doc_id ||
    item.chunk_id ||
    'evidence chunk'
  return (
    <div className="dl-card-elevated">
      <button
        className="w-full text-left p-3 flex items-center gap-2 flex-wrap"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
      >
        {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        {item.rank !== undefined && (
          <span className="dl-badge">#{item.rank}</span>
        )}
        {injected && <span className="dl-badge dl-badge-info">in prompt</span>}
        <span className="text-[0.8125rem] font-medium truncate" style={{ color: 'var(--dl-text)' }}>
          {title}
        </span>
        <span className="ml-auto flex items-center gap-1.5 flex-wrap">
          {item.doc_type && <span className="dl-badge">{item.doc_type}</span>}
          {item.retriever && <span className="dl-badge dl-badge-info">{item.retriever}</span>}
          {item.score !== undefined && (
            <span className="text-[0.72rem] dl-mono" style={{ color: 'var(--dl-text-muted)' }}>
              score {fmtScore(item.score)}
            </span>
          )}
        </span>
      </button>
      {open && (
        <div className="px-3 pb-3 space-y-2">
          {(item.tables?.length ?? 0) > 0 && (
            <div className="flex flex-wrap gap-1">
              {item.tables!.map((t) => (
                <span key={t} className="dl-badge">{t}</span>
              ))}
            </div>
          )}
          {(item.columns?.length ?? 0) > 0 && (
            <div className="flex flex-wrap gap-1">
              {item.columns!.slice(0, 12).map((c) => (
                <span key={c} className="dl-badge" style={{ fontFamily: 'var(--dl-font-mono)' }}>
                  {c}
                </span>
              ))}
              {item.columns!.length > 12 && (
                <span className="text-[0.72rem]" style={{ color: 'var(--dl-text-muted)' }}>
                  +{item.columns!.length - 12} more
                </span>
              )}
            </div>
          )}
          {item.content && (
            <p
              className="text-[0.78rem] leading-relaxed whitespace-pre-wrap"
              style={{ color: 'var(--dl-text-secondary)' }}
            >
              {item.content}
            </p>
          )}
          {item.chunk_id && (
            <div className="text-[0.68rem] dl-mono break-all" style={{ color: 'var(--dl-text-muted)' }}>
              {item.chunk_id}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function EvidenceTab({ result }: { result: DataLensQueryResponse }) {
  const retrieved = result.retrieved_evidence ?? []
  const selected = result.selected_evidence ?? []
  // chunk_id set of prompt-injected evidence — small lists, no memo needed.
  const selectedIds = new Set(
    selected.map((e) => e.chunk_id).filter((id): id is string => !!id),
  )
  const [showBlock, setShowBlock] = useState(false)

  if (retrieved.length === 0 && selected.length === 0 && !result.evidence_block) {
    return (
      <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-muted)' }}>
        No retrieval evidence was recorded for this query.
      </p>
    )
  }

  return (
    <div className="space-y-4">
      {(result.relevant_tables?.length ?? 0) > 0 && (
        <div>
          <div className="dl-label mb-1.5">Relevant tables</div>
          <div className="flex flex-wrap gap-1">
            {result.relevant_tables!.map((t) => (
              <span key={t} className="dl-badge dl-badge-info">{t}</span>
            ))}
          </div>
        </div>
      )}

      <div>
        <div className="dl-label mb-1.5">
          Retrieved evidence ({retrieved.length})
          {selected.length > 0 && ` · ${selected.length} injected into prompt`}
        </div>
        <div className="space-y-1.5">
          {retrieved.map((item, i) => (
            <EvidenceItemRow
              key={item.chunk_id ?? i}
              item={item}
              injected={!!item.chunk_id && selectedIds.has(item.chunk_id)}
            />
          ))}
        </div>
      </div>

      {result.evidence_block && (
        <div>
          <button
            className="dl-btn dl-btn-ghost dl-btn-sm"
            onClick={() => setShowBlock(!showBlock)}
            aria-expanded={showBlock}
          >
            {showBlock ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            Prompt evidence block (raw)
          </button>
          {showBlock && <SqlBlock sql={result.evidence_block} small />}
        </div>
      )}
    </div>
  )
}

// ── Tab: Execution ──────────────────────────────────────────────────────────

function ExecutionTab({
  result,
  liveRowCount,
  liveColumns,
}: {
  result: DataLensQueryResponse | null
  liveRowCount: number | null
  liveColumns: string[]
}) {
  const status = result?.status
  const rowCount = result?.row_count ?? liveRowCount ?? null
  const columns = result?.columns?.length ? result.columns : liveColumns
  const execMs = result?.execution_time_ms

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
        <div className="dl-card-elevated p-3">
          <div className="dl-label mb-1">Status</div>
          <div className="text-[0.85rem] font-medium" style={{ color: 'var(--dl-text)' }}>
            {status ?? 'running…'}
          </div>
        </div>
        <div className="dl-card-elevated p-3">
          <div className="dl-label mb-1">Rows</div>
          <div className="text-[0.85rem] font-medium dl-num" style={{ color: 'var(--dl-text)' }}>
            {rowCount ?? '—'}
            {result?.truncated ? ' (truncated)' : ''}
          </div>
        </div>
        <div className="dl-card-elevated p-3">
          <div className="dl-label mb-1">Execution time</div>
          <div className="text-[0.85rem] font-medium dl-num" style={{ color: 'var(--dl-text)' }}>
            {fmtMs(execMs)}
          </div>
        </div>
        <div className="dl-card-elevated p-3">
          <div className="dl-label mb-1">Columns</div>
          <div className="text-[0.85rem] font-medium dl-num" style={{ color: 'var(--dl-text)' }}>
            {columns.length || '—'}
          </div>
        </div>
        <div className="dl-card-elevated p-3">
          <div className="dl-label mb-1">Dataset</div>
          <div className="text-[0.85rem] font-medium" style={{ color: 'var(--dl-text)' }}>
            {datasetName(result?.database)}
          </div>
        </div>
        <div className="dl-card-elevated p-3">
          <div className="dl-label mb-1">Result preview</div>
          <div className="text-[0.85rem] font-medium" style={{ color: 'var(--dl-text)' }}>
            {result?.rows?.length
              ? `${Math.min(result.rows.length, 5)} of ${result.rows.length} returned rows`
              : '—'}
          </div>
        </div>
      </div>

      {result?.error_message && (
        <div className="dl-card-elevated p-3">
          <div className="dl-label mb-1" style={{ color: 'var(--dl-error)' }}>
            Error
          </div>
          <p className="text-[0.8125rem]" style={{ color: 'var(--dl-error)' }}>
            {result.error_message}
          </p>
        </div>
      )}

      {result?.rows && result.rows.length > 0 && columns.length > 0 && (
        <div>
          <div className="dl-label mb-1.5">Preview (first 5 rows)</div>
          <div className="dl-table-wrap" style={{ maxHeight: 220, overflow: 'auto' }}>
            <table className="dl-table">
              <thead>
                <tr>
                  {columns.slice(0, 8).map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.rows.slice(0, 5).map((row, ri) => (
                  <tr key={ri}>
                    {columns.slice(0, 8).map((c, ci) => (
                      <td key={c} className="dl-num">
                        {row[ci] === null || row[ci] === undefined
                          ? '—'
                          : typeof row[ci] === 'number'
                            ? row[ci].toLocaleString()
                            : String(row[ci])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}

// ── Tab: Verification ───────────────────────────────────────────────────────

function VerificationTab({ result }: { result: DataLensQueryResponse | null }) {
  const rv = result?.result_verification
  const va = result?.verified_answer
  const attempts = result?.attempts_log ?? []
  const warnings = result?.semantic_warnings ?? []

  const hasAnything =
    rv || va || attempts.length > 0 || warnings.length > 0 || result?.retry_stop_reason

  if (!hasAnything) {
    return (
      <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-muted)' }}>
        No verification data was returned for this query.
      </p>
    )
  }

  return (
    <div className="space-y-4">
      {rv && (
        <div>
          <div className="dl-label mb-1.5">Result verification</div>
          <div className="flex flex-wrap gap-1.5 mb-2">
            <span className="dl-badge">{rv.row_count ?? '—'} rows</span>
            <span className="dl-badge">{rv.column_count ?? '—'} columns</span>
            {rv.is_empty && <span className="dl-badge dl-badge-warning">empty result</span>}
            {rv.truncated && <span className="dl-badge dl-badge-warning">truncated</span>}
          </div>
          {(rv.diagnostics ?? []).length > 0 ? (
            <div className="space-y-1">
              {rv.diagnostics!.map((d, i) => (
                <div key={i} className="dl-card-elevated px-3 py-2">
                  <div className="flex items-center gap-2">
                    <span
                      className={cn(
                        'dl-badge',
                        d.severity === 'warning' ? 'dl-badge-warning' : 'dl-badge-info',
                      )}
                    >
                      {d.severity}
                    </span>
                    <span className="dl-mono text-[0.72rem]" style={{ color: 'var(--dl-text-muted)' }}>
                      {d.code}
                    </span>
                  </div>
                  <p className="text-[0.78rem] mt-1" style={{ color: 'var(--dl-text-secondary)' }}>
                    {d.message}
                  </p>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-[0.78rem]" style={{ color: 'var(--dl-text-muted)' }}>
              No diagnostics — result passed structural checks.
            </p>
          )}
        </div>
      )}

      {warnings.length > 0 && (
        <div>
          <div className="dl-label mb-1.5">Semantic warnings</div>
          <div className="space-y-1">
            {warnings.map((w, i) => (
              <div key={i} className="text-[0.78rem]" style={{ color: 'var(--dl-warning)' }}>
                ⚠ {w}
              </div>
            ))}
          </div>
        </div>
      )}

      {va && (
        <div>
          <div className="dl-label mb-1.5">Answer verification</div>
          <div className="flex flex-wrap gap-1.5 mb-2">
            <span
              className={cn(
                'dl-badge',
                va.status === 'verified' ? 'dl-badge-success' : 'dl-badge-warning',
              )}
            >
              {va.status}
            </span>
            {(va.claims ?? []).length > 0 && (
              <span className="dl-badge">
                {(va.claims ?? []).filter((c) => c.status === 'supported').length}/
                {(va.claims ?? []).length} claims supported
              </span>
            )}
            {(va.contradicted_claims?.length ?? 0) > 0 && (
              <span className="dl-badge dl-badge-error">
                {va.contradicted_claims!.length} contradicted
              </span>
            )}
            {(va.unverified_claims?.length ?? 0) > 0 && (
              <span className="dl-badge dl-badge-warning">
                {va.unverified_claims!.length} unverified
              </span>
            )}
          </div>
          {va.uncertainty && (
            <p className="text-[0.78rem]" style={{ color: 'var(--dl-text-muted)' }}>
              {va.uncertainty}
            </p>
          )}
        </div>
      )}

      {attempts.length > 0 && (
        <div>
          <div className="dl-label mb-1.5">Attempt log</div>
          <div className="dl-table-wrap">
            <table className="dl-table">
              <thead>
                <tr>
                  <th>Attempt</th>
                  <th>Outcome</th>
                  <th>Error</th>
                </tr>
              </thead>
              <tbody>
                {attempts.map((a, i) => (
                  <tr key={i}>
                    <td className="dl-num">{a.attempt ?? i + 1}</td>
                    <td><OutcomeBadge outcome={a.outcome} /></td>
                    <td className="text-[0.75rem]" style={{ color: 'var(--dl-text-secondary)' }}>
                      {a.validation_error ?? a.error_type ?? '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {result?.retry_stop_reason && (
        <p className="text-[0.78rem]" style={{ color: 'var(--dl-warning)' }}>
          Retry loop stopped early ({result.retry_stop_reason}) — the same SQL
          failed with the same error class, so further attempts were skipped.
        </p>
      )}
    </div>
  )
}

// ── Tab: Timeline ───────────────────────────────────────────────────────────

function TimelineTab({
  stages,
  running,
  requestId,
}: {
  stages: StageEntry[]
  running: boolean
  requestId: string | null
}) {
  const t0 = stages.length > 0 ? stages[0].at : null
  return (
    <div className="space-y-3">
      <p className="text-[0.72rem]" style={{ color: 'var(--dl-text-muted)' }}>
        Client-observed stage events in arrival order. Timestamps are measured
        on this device when each SSE event arrived — the backend does not emit
        per-stage timestamps.
      </p>
      {requestId && (
        <div className="dl-mono text-[0.7rem] break-all" style={{ color: 'var(--dl-text-muted)' }}>
          request: {requestId}
        </div>
      )}
      {stages.length === 0 ? (
        <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-muted)' }}>
          {running ? 'Waiting for the first workflow event…' : 'No workflow events recorded.'}
        </p>
      ) : (
        <div className="dl-table-wrap">
          <table className="dl-table">
            <thead>
              <tr>
                <th>Stage</th>
                <th>Status</th>
                <th>Attempt</th>
                <th>+ms</th>
              </tr>
            </thead>
            <tbody>
              {stages.map((st, i) => (
                <tr key={i}>
                  <td>{stageLabel(st.node)}</td>
                  <td>
                    <span
                      className={cn(
                        'dl-badge',
                        st.status === 'completed' && 'dl-badge-success',
                        st.status !== 'completed' && st.status !== 'abstained' && 'dl-badge-error',
                      )}
                    >
                      {st.status}
                    </span>
                  </td>
                  <td className="dl-num">{st.attempt ?? '—'}</td>
                  <td className="dl-num">{t0 !== null ? st.at - t0 : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

// ── Panel ───────────────────────────────────────────────────────────────────

export default function EvidencePanel({
  result,
  stages,
  running,
  requestId,
  liveRowCount,
  liveColumns,
}: EvidencePanelProps) {
  const [tab, setTab] = useState<TabId>('sql')

  const evidenceCount = result?.retrieved_evidence?.length ?? 0
  const attemptCount = result?.attempts_log?.length ?? 0

  return (
    <div className="dl-card">
      <div className="px-4 pt-4 pb-0">
        <div className="flex items-center justify-between mb-3 flex-wrap gap-2">
          <div className="dl-label flex items-center gap-2">
            Evidence &amp; execution details
            {running && <span className="dl-dot dl-dot-info dl-dot-pulse" />}
          </div>
          <div className="flex items-center gap-1.5">
            {evidenceCount > 0 && <span className="dl-badge">{evidenceCount} evidence</span>}
            {attemptCount > 0 && <span className="dl-badge">{attemptCount} attempts</span>}
          </div>
        </div>
        <div className="flex gap-1 border-b" style={{ borderColor: 'var(--dl-border)' }} role="tablist">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              role="tab"
              aria-selected={tab === id}
              className={cn('dl-tab', tab === id && 'active')}
              onClick={() => setTab(id)}
            >
              <Icon size={13} />
              {label}
            </button>
          ))}
        </div>
      </div>
      <div className="p-4">
        {tab === 'sql' &&
          (result ? (
            <SqlTab result={result} />
          ) : (
            <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-muted)' }}>
              SQL appears here once generation completes.
            </p>
          ))}
        {tab === 'evidence' &&
          (result ? (
            <EvidenceTab result={result} />
          ) : (
            <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-muted)' }}>
              Retrieved evidence appears here once the query finishes.
            </p>
          ))}
        {tab === 'execution' && (
          <ExecutionTab
            result={result}
            liveRowCount={liveRowCount}
            liveColumns={liveColumns}
          />
        )}
        {tab === 'verification' && <VerificationTab result={result} />}
        {tab === 'timeline' && (
          <TimelineTab stages={stages} running={running} requestId={requestId} />
        )}
      </div>
    </div>
  )
}
