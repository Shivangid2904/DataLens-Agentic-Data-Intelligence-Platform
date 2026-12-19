import { useMemo, useState } from 'react'
import { ChevronDown, ChevronUp } from 'lucide-react'
import { cn } from '../../lib/utils'

interface ResultsTableProps {
  columns: string[]
  rows: Array<Array<unknown>>
  truncated?: boolean
  rowCount?: number
}

const PAGE_SIZE = 50

function formatCell(v: unknown): string {
  if (v === null || v === undefined) return '—'
  if (typeof v === 'boolean') return v ? 'true' : 'false'
  if (typeof v === 'number') {
    return Number.isInteger(v)
      ? v.toLocaleString()
      : v.toLocaleString(undefined, { maximumFractionDigits: 4 })
  }
  if (v instanceof Date) return v.toLocaleString()
  return String(v)
}

function isNumericColumn(rows: Array<Array<unknown>>, idx: number): boolean {
  let seen = 0
  for (const r of rows) {
    const v = r[idx]
    if (v === null || v === undefined) continue
    if (typeof v === 'number') seen++
    else if (typeof v === 'string' && v !== '' && !Number.isNaN(Number(v))) seen++
    else return false
    if (seen > 3) return true
  }
  return seen > 0
}

export default function ResultsTable({
  columns,
  rows,
  truncated,
  rowCount,
}: ResultsTableProps) {
  const [expanded, setExpanded] = useState(false)
  const numericCols = useMemo(
    () => columns.map((_, i) => isNumericColumn(rows, i)),
    [columns, rows],
  )
  const visibleRows = expanded ? rows : rows.slice(0, PAGE_SIZE)

  if (columns.length === 0) return null

  return (
    <div>
      <div className="dl-table-wrap" style={{ maxHeight: expanded ? '70vh' : '420px', overflow: 'auto' }}>
        <table className="dl-table">
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c} scope="col">{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {visibleRows.map((row, ri) => (
              <tr key={ri}>
                {columns.map((c, ci) => (
                  <td
                    key={c}
                    className={cn(numericCols[ci] && 'dl-num')}
                  >
                    {formatCell(row[ci])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="flex items-center justify-between mt-2">
        <span className="text-[0.75rem]" style={{ color: 'var(--dl-text-muted)' }}>
          {rowCount ?? rows.length} row{(rowCount ?? rows.length) === 1 ? '' : 's'}
          {truncated ? ' · truncated at row cap' : ''}
          {!expanded && rows.length > PAGE_SIZE
            ? ` · showing ${PAGE_SIZE}`
            : ''}
        </span>
        {rows.length > PAGE_SIZE && (
          <button
            className="dl-btn dl-btn-ghost dl-btn-sm"
            onClick={() => setExpanded(!expanded)}
            aria-expanded={expanded}
          >
            {expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            {expanded ? 'Show less' : `Show all ${rows.length}`}
          </button>
        )}
      </div>
    </div>
  )
}
