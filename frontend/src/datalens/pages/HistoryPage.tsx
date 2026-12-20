import { useState } from 'react'
import { History, Trash2 } from 'lucide-react'
import { clearHistory, loadHistory, type QueryRecord } from '../historyStore'
import { DATASETS } from '../../lib/datalens'

function datasetLabel(id?: string): string {
  return DATASETS.find((d) => d.id === id)?.name ?? id ?? 'Chinook'
}

export default function HistoryPage() {
  const [records, setRecords] = useState<QueryRecord[]>(() => loadHistory())

  const refresh = () => setRecords(loadHistory())

  return (
    <div className="max-w-[1000px] mx-auto px-5 py-6">
      <div className="flex items-center justify-between mb-5">
        <div>
          <h2 className="dl-title">Query History</h2>
          <p className="dl-subtitle mt-1">
            Questions run in this browser session. Stored locally — no server sync yet.
          </p>
        </div>
        {records.length > 0 && (
          <button
            className="dl-btn dl-btn-ghost dl-btn-sm"
            onClick={() => {
              clearHistory()
              refresh()
            }}
          >
            <Trash2 size={14} /> Clear
          </button>
        )}
      </div>

      {records.length === 0 ? (
        <div className="dl-card">
          <div className="dl-empty">
            <History size={32} />
            <div className="dl-empty-title">No queries yet</div>
            <div className="dl-empty-desc">
              Run a question in the Workspace and it will appear here.
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-2">
          {records.map((r) => (
            <div key={r.id} className="dl-card p-4">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-[0.9rem] font-medium" style={{ color: 'var(--dl-text)' }}>
                    {r.question}
                  </div>
                  {r.answerSummary && (
                    <div className="text-[0.8125rem] mt-1" style={{ color: 'var(--dl-text-muted)' }}>
                      {r.answerSummary}
                    </div>
                  )}
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <span className="dl-badge">{datasetLabel(r.database)}</span>
                  {r.chartType && r.chartType !== 'table' && (
                    <span className="dl-badge dl-badge-info">{r.chartType}</span>
                  )}
                  <span
                    className={
                      'dl-badge ' +
                      (r.status === 'completed'
                        ? 'dl-badge-success'
                        : 'dl-badge-warning')
                    }
                  >
                    {r.status}
                  </span>
                </div>
              </div>
              <div className="flex items-center gap-3 mt-2 text-[0.72rem]" style={{ color: 'var(--dl-text-muted)' }}>
                <span>{r.rowCount} rows</span>
                <span>·</span>
                <span>{new Date(r.timestamp).toLocaleString()}</span>
                <span className="dl-mono ml-auto">{r.id.slice(0, 8)}</span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
