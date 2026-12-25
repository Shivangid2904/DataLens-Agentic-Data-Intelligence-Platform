// Stage 18.5 — minimal SQL syntax highlighting for the evidence panel.
// Dependency-free tokenizer: comments, strings, numbers, keywords and
// identifiers. Output is plain React text nodes — no HTML injection risk.

import type { ReactNode } from 'react'

const KEYWORDS = new Set([
  'select', 'from', 'where', 'join', 'left', 'right', 'inner', 'outer',
  'full', 'cross', 'on', 'as', 'and', 'or', 'not', 'in', 'is', 'null',
  'like', 'between', 'exists', 'case', 'when', 'then', 'else', 'end',
  'group', 'by', 'order', 'having', 'limit', 'offset', 'union', 'all',
  'distinct', 'asc', 'desc', 'with', 'recursive', 'over', 'partition',
  'count', 'sum', 'avg', 'min', 'max', 'coalesce', 'nullif', 'cast',
  'extract', 'date_trunc', 'interval', 'now', 'current_date',
])

const TOKEN_RE =
  /(\/\*[\s\S]*?\*\/|--[^\n]*)|('(?:''|[^'])*'|"(?:""|[^"])*")|(\b\d+(?:\.\d+)?\b)|([A-Za-z_][A-Za-z0-9_]*)/g

export function highlightSql(sql: string): ReactNode[] {
  const out: ReactNode[] = []
  let last = 0
  let key = 0
  for (const m of sql.matchAll(TOKEN_RE)) {
    const idx = m.index ?? 0
    if (idx > last) out.push(sql.slice(last, idx))
    const [tok, comment, str, num, word] = m
    let cls = ''
    if (comment !== undefined) cls = 'dl-sql-comment'
    else if (str !== undefined) cls = 'dl-sql-string'
    else if (num !== undefined) cls = 'dl-sql-number'
    else if (word !== undefined && KEYWORDS.has(word.toLowerCase()))
      cls = 'dl-sql-keyword'
    out.push(
      cls ? (
        <span key={key++} className={cls}>
          {tok}
        </span>
      ) : (
        tok
      ),
    )
    last = idx + tok.length
  }
  if (last < sql.length) out.push(sql.slice(last))
  return out
}
