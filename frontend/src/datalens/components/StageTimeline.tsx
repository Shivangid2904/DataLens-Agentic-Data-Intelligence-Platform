import {
  CheckCircle2,
  Circle,
  Loader2,
  MinusCircle,
  XCircle,
} from 'lucide-react'
import { stageLabel, type StageEntry } from '../useDatalensQuery'
import { cn } from '../../lib/utils'

interface StageTimelineProps {
  stages: StageEntry[]
  running: boolean
  /** Failure reason to display under the failed stage, when known. */
  errorMessage?: string | null
}

type NodeVisual = 'pending' | 'running' | 'completed' | 'failed' | 'skipped'

const PIPELINE_ORDER = [
  'analyze',
  'retrieve',
  'generate',
  'validate',
  'semantic_verify',
  'execute',
  'verify_result',
  'analyze_results',
  'specify_chart',
  'finalize',
]

/** Stage payload statuses that mean the node itself failed. */
const NODE_FAILURE_STATUSES = new Set([
  'generation_failed',
  'validation_failed',
  'semantic_failed',
  'execution_failed',
])

export default function StageTimeline({ stages, running, errorMessage }: StageTimelineProps) {
  const latestByNode = new Map<string, StageEntry[]>()
  for (const st of stages) {
    const list = latestByNode.get(st.node) ?? []
    list.push(st)
    latestByNode.set(st.node, list)
  }

  // Latest entry per node (entries are appended in arrival order).
  const lastEntry = new Map<string, StageEntry>()
  for (const st of stages) lastEntry.set(st.node, st)

  // First node (in pipeline order) whose latest outcome is a failure.
  const failedIndex = PIPELINE_ORDER.findIndex((n) => {
    const e = lastEntry.get(n)
    return e !== undefined && NODE_FAILURE_STATUSES.has(e.status)
  })

  // A node that reported 'abstained' also short-circuits the pipeline.
  const abstainedIndex = PIPELINE_ORDER.findIndex((n) => {
    const e = lastEntry.get(n)
    return e !== undefined && e.status === 'abstained'
  })
  const bypassIndex = failedIndex >= 0 ? failedIndex : abstainedIndex

  // Node currently executing = the one after the last node the backend
  // reported. Only meaningful while the workflow is running.
  const lastReportedIdx = (() => {
    for (let i = PIPELINE_ORDER.length - 1; i >= 0; i--) {
      if (lastEntry.has(PIPELINE_ORDER[i])) return i
    }
    return -1
  })()
  const runningNode =
    running && failedIndex < 0 && lastReportedIdx >= 0 && lastReportedIdx < PIPELINE_ORDER.length - 1
      ? PIPELINE_ORDER[lastReportedIdx + 1]
      : null

  const visualFor = (node: string, idx: number): NodeVisual => {
    // Once a stage has failed (or abstained), every later stage is skipped —
    // even nodes like `finalize` that technically ran to package the failure.
    if (bypassIndex >= 0 && idx > bypassIndex) return 'skipped'
    const entry = lastEntry.get(node)
    if (entry) {
      if (NODE_FAILURE_STATUSES.has(entry.status)) return 'failed'
      // 'abstained'/'completed'/legacy 'completed' all mean the node finished.
      return 'completed'
    }
    if (running && node === runningNode) return 'running'
    return 'pending'
  }

  const visible = PIPELINE_ORDER

  return (
    <div className="dl-card p-4" role="log" aria-label="Workflow progress">
      <div className="dl-label mb-3">Workflow</div>
      <ol className="space-y-1">
        {visible.map((node, idx) => {
          const v = visualFor(node, idx)
          const entries = latestByNode.get(node) ?? []
          const attempts = entries.length
          const failedEntry = v === 'failed' ? lastEntry.get(node) : undefined
          return (
            <li key={node}>
              <div className={cn('dl-stage', v === 'completed' ? 'done' : v)}>
                {v === 'running' ? (
                  <Loader2 size={14} className="animate-spin" style={{ color: 'var(--dl-accent)' }} />
                ) : v === 'completed' ? (
                  <CheckCircle2 size={14} style={{ color: 'var(--dl-success)' }} />
                ) : v === 'failed' ? (
                  <XCircle size={14} style={{ color: 'var(--dl-error)' }} />
                ) : v === 'skipped' ? (
                  <MinusCircle size={14} style={{ color: 'var(--dl-text-muted)' }} />
                ) : (
                  <Circle size={14} />
                )}
                <span className="flex-1">{stageLabel(node)}</span>
                {attempts > 1 && v !== 'failed' && (
                  <span className="dl-badge">{attempts} attempts</span>
                )}
              </div>
              {v === 'failed' && (failedEntry?.error ?? errorMessage) && (
                <div
                  className="text-[0.72rem] px-3 pb-1.5 ml-8"
                  style={{ color: 'var(--dl-error)' }}
                >
                  {failedEntry?.error ?? errorMessage}
                </div>
              )}
            </li>
          )
        })}
        {running && stages.length === 0 && (
          <li className="dl-stage active">
            <Loader2 size={14} className="animate-spin" style={{ color: 'var(--dl-accent)' }} />
            <span>Starting workflow…</span>
          </li>
        )}
        {!running && stages.length === 0 && (
          <li className="dl-stage pending">
            <Circle size={14} />
            <span>Awaiting query</span>
          </li>
        )}
      </ol>
    </div>
  )
}
