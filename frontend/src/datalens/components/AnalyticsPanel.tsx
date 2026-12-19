import { AlertTriangle, Info, CheckCircle2 } from 'lucide-react'
import type { AnalyticsResult, ResultVerification } from '../../lib/datalens'

interface AnalyticsPanelProps {
  analytics: AnalyticsResult | null
  verification: ResultVerification | null
}

function formatMetric(v: number, format?: string): string {
  if (format === 'currency') {
    return v.toLocaleString(undefined, { style: 'currency', currency: 'USD', maximumFractionDigits: 2 })
  }
  if (format === 'percent') return `${(v <= 1 ? v * 100 : v).toFixed(1)}%`
  return v.toLocaleString(undefined, { maximumFractionDigits: 4 })
}

export default function AnalyticsPanel({ analytics, verification }: AnalyticsPanelProps) {
  const kpis = analytics?.kpis ?? []
  const diagnostics = verification?.diagnostics ?? []
  const warnings = diagnostics.filter((d) => d.severity === 'warning')
  const infos = diagnostics.filter((d) => d.severity === 'info')
  const hasContent = kpis.length > 0 || diagnostics.length > 0 || (analytics?.trends?.length ?? 0) > 0

  if (!hasContent) return null

  return (
    <div className="space-y-4">
      {/* KPIs */}
      {kpis.length > 0 && (
        <div className="grid gap-3" style={{ gridTemplateColumns: `repeat(auto-fit, minmax(180px, 1fr))` }}>
          {kpis.map((k) => (
            <div key={k.column} className="dl-card-elevated p-4">
              <div className="dl-kpi-label">{k.label}</div>
              <div className="dl-kpi-value mt-1">{formatMetric(k.value, k.format)}</div>
            </div>
          ))}
        </div>
      )}

      {/* Trends */}
      {(analytics?.trends ?? []).filter((t) => t.direction !== 'insufficient').length > 0 && (
        <div className="dl-card p-4">
          <div className="dl-label mb-2">Trends</div>
          <ul className="space-y-1.5">
            {analytics!.trends!
              .filter((t) => t.direction !== 'insufficient')
              .map((t) => (
                <li key={t.column} className="flex items-center gap-2 text-[0.875rem]" style={{ color: 'var(--dl-text-secondary)' }}>
                  <span
                    className="dl-dot"
                    style={{
                      background:
                        t.direction === 'increasing'
                          ? 'var(--dl-success)'
                          : t.direction === 'decreasing'
                            ? 'var(--dl-error)'
                            : 'var(--dl-text-muted)',
                    }}
                  />
                  <span className="font-medium" style={{ color: 'var(--dl-text)' }}>{t.column}</span>
                  <span>is {t.direction} over {t.temporal_column}</span>
                </li>
              ))}
          </ul>
        </div>
      )}

      {/* Verification diagnostics */}
      {diagnostics.length > 0 && (
        <div className="dl-card p-4">
          <div className="dl-label mb-2">Result verification</div>
          <ul className="space-y-2">
            {warnings.map((d, i) => (
              <li key={`w${i}`} className="flex items-start gap-2.5">
                <AlertTriangle size={15} style={{ color: 'var(--dl-warning)', marginTop: 2, flexShrink: 0 }} />
                <div>
                  <span className="dl-badge dl-badge-warning mr-2">{d.code}</span>
                  <span className="text-[0.8125rem]" style={{ color: 'var(--dl-text-secondary)' }}>{d.message}</span>
                </div>
              </li>
            ))}
            {infos.map((d, i) => (
              <li key={`i${i}`} className="flex items-start gap-2.5">
                <Info size={15} style={{ color: 'var(--dl-info)', marginTop: 2, flexShrink: 0 }} />
                <div>
                  <span className="dl-badge dl-badge-info mr-2">{d.code}</span>
                  <span className="text-[0.8125rem]" style={{ color: 'var(--dl-text-secondary)' }}>{d.message}</span>
                </div>
              </li>
            ))}
            {warnings.length === 0 && infos.length === 0 && diagnostics.length > 0 && (
              <li className="flex items-center gap-2 text-[0.8125rem]" style={{ color: 'var(--dl-success)' }}>
                <CheckCircle2 size={15} /> No issues detected.
              </li>
            )}
          </ul>
        </div>
      )}
    </div>
  )
}
