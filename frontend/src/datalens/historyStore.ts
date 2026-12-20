// DataLens query history — session-persistent store (localStorage).
// The backend has no history endpoint yet; records live client-side.

import type { ChartType } from '../lib/datalens'

export interface QueryRecord {
  id: string
  question: string
  /** Stage 13 — dataset the query ran against ('chinook' for legacy records). */
  database?: string
  status: string
  rowCount: number
  chartType: ChartType | string | null
  answerSummary: string | null
  timestamp: string
}

const KEY = 'datalens.queryHistory'
const MAX_RECORDS = 50

export function loadHistory(): QueryRecord[] {
  try {
    const raw = localStorage.getItem(KEY)
    return raw ? (JSON.parse(raw) as QueryRecord[]) : []
  } catch {
    return []
  }
}

export function recordQuery(rec: QueryRecord): void {
  const list = loadHistory().filter((r) => r.id !== rec.id)
  list.unshift(rec)
  try {
    localStorage.setItem(KEY, JSON.stringify(list.slice(0, MAX_RECORDS)))
  } catch {
    // storage full or unavailable — ignore
  }
}

export function clearHistory(): void {
  try {
    localStorage.removeItem(KEY)
  } catch {
    // ignore
  }
}
