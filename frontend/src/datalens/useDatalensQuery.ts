// DataLens Stage 12 — query execution hook.
// Drives POST /api/datalens/query/stream, accumulates stage events, and
// exposes the final DataLensQueryResponse. Supports cancellation via abort.
// Falls back to the Stage 10 REST endpoint when the stream cannot be
// established at all (transport failure before the first event).

import { useCallback, useRef, useState } from 'react'
import { queryDatalens, streamDatalensQuery } from './api'
import type {
  DataLensQueryResponse,
  DataLensSSEEvent,
  StagePayload,
} from '../lib/datalens'

export type QueryPhase =
  | 'idle'
  | 'running'
  | 'completed'
  | 'failed'
  | 'cancelled'

export interface StageEntry {
  node: string
  /** Real node outcome reported by the backend: 'completed', a terminal
   *  status (generation_failed, …), or 'abstained'. */
  status: string
  attempt?: number
  error?: string
  at: number
}

export interface QueryState {
  phase: QueryPhase
  requestId: string | null
  stages: StageEntry[]
  rowCount: number | null
  columns: string[]
  result: DataLensQueryResponse | null
  error: string | null
}

const INITIAL: QueryState = {
  phase: 'idle',
  requestId: null,
  stages: [],
  rowCount: null,
  columns: [],
  result: null,
  error: null,
}

/** Response statuses that represent a failed (non-abstained) workflow. */
export const FAILURE_STATUSES = new Set([
  'generation_failed',
  'validation_failed',
  'semantic_failed',
  'execution_failed',
])

/** Response statuses that end the workflow without a failure verdict. */
const NON_FAILURE_TERMINAL = new Set(['completed', 'abstained', 'unknown'])

const NODE_LABELS: Record<string, string> = {
  analyze: 'Question analysis',
  retrieve: 'Knowledge retrieval',
  generate: 'SQL generation',
  validate: 'SQL validation',
  semantic_verify: 'Semantic verification',
  execute: 'Query execution',
  verify_result: 'Result verification',
  analyze_results: 'Analytics',
  specify_chart: 'Chart specification',
  compose_answer: 'Answer verification',
  finalize: 'Finalizing',
}

export function stageLabel(node: string): string {
  return NODE_LABELS[node] ?? node
}

function failureMessage(payload: DataLensQueryResponse): string {
  const detail =
    payload.error_message ||
    payload.answer_summary ||
    `Query ended with status '${payload.status}'.`
  return payload.status === 'timeout'
    ? detail
    : `Query failed (${payload.status}): ${detail}`
}

export function useDatalensQuery() {
  const [state, setState] = useState<QueryState>(INITIAL)
  const abortRef = useRef<AbortController | null>(null)
  // True once the backend has emitted any SSE frame for the current run.
  const sawEventRef = useRef(false)

  const reset = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    sawEventRef.current = false
    setState(INITIAL)
  }, [])

  const cancel = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    setState((s) =>
      s.phase === 'running' ? { ...s, phase: 'cancelled' } : s,
    )
  }, [])

  const applyTerminalResponse = useCallback(
    (payload: DataLensQueryResponse) => {
      const status = payload.status || 'unknown'
      if (FAILURE_STATUSES.has(status)) {
        setState((s) => ({
          ...s,
          phase: 'failed',
          result: payload,
          error: failureMessage(payload),
        }))
      } else {
        setState((s) => ({
          ...s,
          phase: NON_FAILURE_TERMINAL.has(status) ? 'completed' : 'failed',
          result: payload,
          error:
            NON_FAILURE_TERMINAL.has(status)
              ? null
              : `Query ended with unexpected status '${status}'.`,
        }))
      }
    },
    [],
  )

  const run = useCallback(
    (
      question: string,
      conversationContext?: string,
      database?: string | null,
    ) => {
      abortRef.current?.abort()
      sawEventRef.current = false
      const req = {
        question,
        conversation_context: conversationContext ?? null,
        // Stage 13 — dataset selection; omitted values default to Chinook
        // server-side, preserving the Stage 10/11 request contract.
        database: database ?? null,
      }
      const controller = streamDatalensQuery(req, {
        onEvent: (event: DataLensSSEEvent) => {
          sawEventRef.current = true
          // Terminal event — the payload IS the workflow response. Its
          // `status` field decides success vs failure; a non-completed
          // status must not look like a success.
          if (event.type === 'completed') {
            applyTerminalResponse(event.payload as DataLensQueryResponse)
            return
          }
          setState((s) => {
            switch (event.type) {
              case 'query_started':
                return {
                  ...s,
                  phase: 'running',
                  requestId: event.request_id,
                  stages: [],
                  rowCount: null,
                  columns: [],
                  result: null,
                  error: null,
                }
              case 'stage': {
                const p = event.payload as StagePayload
                // Replace prior entry for the same node+attempt so retries
                // show the latest outcome rather than duplicates.
                const filtered = s.stages.filter(
                  (st) => !(st.node === p.node && st.attempt === p.attempt),
                )
                return {
                  ...s,
                  stages: [
                    ...filtered,
                    {
                      node: p.node,
                      status: p.status,
                      attempt: p.attempt,
                      error: p.error_message,
                      at: Date.now(),
                    },
                  ],
                }
              }
              case 'result_ready': {
                const p = event.payload as {
                  row_count: number
                  columns: string[]
                  truncated: boolean
                }
                return {
                  ...s,
                  rowCount: p.row_count,
                  columns: p.columns,
                }
              }
              case 'failed': {
                const p = event.payload as {
                  status: string
                  error_message: string
                }
                return {
                  ...s,
                  phase: 'failed',
                  error:
                    p.status === 'timeout'
                      ? p.error_message
                      : `Query failed (${p.status}): ${p.error_message}`,
                }
              }
              default:
                return s
            }
          })
        },
        onError: (err) => {
          // Stream never delivered an event → transport-level failure.
          // Retry once through the Stage 10 REST contract so the user still
          // gets a real result instead of a dead end.
          if (!sawEventRef.current && !controller.signal.aborted) {
            void queryDatalens(req)
              .then(applyTerminalResponse)
              .catch((restErr) => {
                const msg =
                  restErr instanceof Error
                    ? restErr.message
                    : 'Query request failed.'
                setState((s) => ({ ...s, phase: 'failed', error: msg }))
              })
            return
          }
          const msg =
            err instanceof Error ? err.message : 'Streaming request failed.'
          setState((s) => ({ ...s, phase: 'failed', error: msg }))
        },
      })
      abortRef.current = controller
      setState({ ...INITIAL, phase: 'running' })
    },
    [applyTerminalResponse],
  )

  return { state, run, cancel, reset }
}
