// DataLens Stage 12 — API client for the Stage 10/11 backend contracts.
// REST: POST /api/datalens/query
// SSE:  POST /api/datalens/query/stream (via fetch + readSSEStream)

import { API_BASE_URL, ENDPOINTS } from '../lib/api'
import { readSSEStream, type SSEEvent } from '../lib/sse'
import type {
  DataLensQueryRequest,
  DataLensQueryResponse,
  DataLensSSEEvent,
} from '../lib/datalens'

export const DATALENS_ENDPOINTS = {
  query: `${API_BASE_URL}/api/datalens/query`,
  queryStream: `${API_BASE_URL}/api/datalens/query/stream`,
  health: ENDPOINTS.health,
  readiness: ENDPOINTS.readiness,
} as const

export class DatalensApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'DatalensApiError'
    this.status = status
  }
}

function parseErrorBody(body: unknown, fallback: string): string {
  if (body && typeof body === 'object') {
    const b = body as Record<string, unknown>
    if (typeof b.detail === 'string') return b.detail
    if (typeof b.error === 'string') return b.error
  }
  return fallback
}

/** Non-streaming query (Stage 10 REST contract). */
export async function queryDatalens(
  req: DataLensQueryRequest,
): Promise<DataLensQueryResponse> {
  const res = await fetch(DATALENS_ENDPOINTS.query, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  })
  const body = await res.json().catch(() => null)
  if (!res.ok) {
    throw new DatalensApiError(
      res.status,
      parseErrorBody(body, `Request failed (${res.status})`),
    )
  }
  return body as DataLensQueryResponse
}

export interface StreamHandlers {
  onEvent: (event: DataLensSSEEvent) => void
  onError?: (err: unknown) => void
}

/**
 * Streaming query (Stage 11 SSE contract). Returns an AbortController —
 * call .abort() to cancel; the backend stream closes and the graph task
 * is cancelled server-side.
 */
export function streamDatalensQuery(
  req: DataLensQueryRequest,
  handlers: StreamHandlers,
): AbortController {
  const controller = new AbortController()

  void (async () => {
    try {
      const res = await fetch(DATALENS_ENDPOINTS.queryStream, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req),
        signal: controller.signal,
      })

      if (!res.ok || !res.body) {
        const body = await res.json().catch(() => null)
        throw new DatalensApiError(
          res.status,
          parseErrorBody(body, `Stream request failed (${res.status})`),
        )
      }

      const reader = res.body.getReader()
      await readSSEStream(reader, (sse: SSEEvent) => {
        let parsed: unknown
        try {
          parsed = JSON.parse(sse.data)
        } catch {
          // Malformed payload — skip frame rather than crash the stream.
          return
        }
        handlers.onEvent(parsed as DataLensSSEEvent)
      }, controller.signal)
    } catch (err) {
      if (controller.signal.aborted) return // user cancellation — silent
      handlers.onError?.(err)
    }
  })()

  return controller
}
