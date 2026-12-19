import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import type { ChartSpec } from '../../lib/datalens'

const AXIS_COLOR = '#71717A'
const GRID_COLOR = '#262626'
const TOOLTIP_STYLE = {
  backgroundColor: '#171717',
  border: '1px solid #333333',
  borderRadius: 10,
  fontSize: 12,
  color: '#FAFAFA',
}
const PIE_COLORS = ['#A7C7E7', '#789DBF', '#C5DDF0', '#DCEAF5', '#5B84A8', '#86C9A5', '#E8C98A']

function formatValue(v: unknown, format?: string): string {
  if (v === null || v === undefined) return '—'
  const n = typeof v === 'number' ? v : Number(v)
  if (Number.isNaN(n)) return String(v)
  switch (format) {
    case 'currency':
      return n.toLocaleString(undefined, { style: 'currency', currency: 'USD', maximumFractionDigits: 2 })
    case 'percent':
      return `${(n <= 1 ? n * 100 : n).toFixed(1)}%`
    case 'date':
      return String(v)
    default:
      return n.toLocaleString(undefined, { maximumFractionDigits: 4 })
  }
}

interface ChartRendererProps {
  spec: ChartSpec
}

export default function ChartRenderer({ spec }: ChartRendererProps) {
  const data = spec.data ?? []
  const xField = spec.x_axis?.field
  const yFields = spec.y_axis ?? []

  const axisTick = { fill: AXIS_COLOR, fontSize: 11 }
  const tooltipFormatter = (value: unknown, name?: unknown) => {
    const nameStr = String(name ?? '')
    const fmt = yFields.find((y) => y.label === nameStr || y.field === nameStr)?.format
    return formatValue(value, fmt)
  }

  let chart: React.ReactNode = null

  switch (spec.chart_type) {
    case 'bar': {
      if (!xField || yFields.length === 0) break
      chart = (
        <ResponsiveContainer width="100%" height={320}>
          <BarChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 4 }}>
            <CartesianGrid stroke={GRID_COLOR} strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey={xField} tick={axisTick} tickLine={false} axisLine={{ stroke: GRID_COLOR }} interval="preserveStartEnd" />
            <YAxis tick={axisTick} tickLine={false} axisLine={false} width={48} />
            <Tooltip contentStyle={TOOLTIP_STYLE} formatter={tooltipFormatter} />
            {yFields.slice(0, 3).map((y, i) => (
              <Bar key={y.field} dataKey={y.field} name={y.label} fill={PIE_COLORS[i % PIE_COLORS.length]} radius={[4, 4, 0, 0]} maxBarSize={48} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      )
      break
    }
    case 'line': {
      if (!xField || yFields.length === 0) break
      chart = (
        <ResponsiveContainer width="100%" height={320}>
          <LineChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 4 }}>
            <CartesianGrid stroke={GRID_COLOR} strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey={xField} tick={axisTick} tickLine={false} axisLine={{ stroke: GRID_COLOR }} minTickGap={24} />
            <YAxis tick={axisTick} tickLine={false} axisLine={false} width={48} />
            <Tooltip contentStyle={TOOLTIP_STYLE} formatter={tooltipFormatter} />
            {yFields.slice(0, 3).map((y, i) => (
              <Line key={y.field} type="monotone" dataKey={y.field} name={y.label} stroke={PIE_COLORS[i % PIE_COLORS.length]} strokeWidth={2} dot={false} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      )
      break
    }
    case 'pie':
    case 'donut': {
      if (!xField || yFields.length !== 1) break
      const y = yFields[0]
      chart = (
        <ResponsiveContainer width="100%" height={320}>
          <PieChart>
            <Pie
              data={data}
              dataKey={y.field}
              nameKey={xField}
              innerRadius={spec.chart_type === 'donut' ? 55 : 0}
              outerRadius={110}
              paddingAngle={2}
              strokeWidth={0}
            >
              {data.map((_, i) => (
                <Cell key={i} fill={PIE_COLORS[i % PIE_COLORS.length]} />
              ))}
            </Pie>
            <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => formatValue(v, y.format)} />
          </PieChart>
        </ResponsiveContainer>
      )
      break
    }
    case 'scatter': {
      if (!xField || yFields.length === 0) break
      const y = yFields[0]
      chart = (
        <ResponsiveContainer width="100%" height={320}>
          <ScatterChart margin={{ top: 8, right: 12, bottom: 4, left: 4 }}>
            <CartesianGrid stroke={GRID_COLOR} strokeDasharray="3 3" />
            <XAxis dataKey={xField} type="number" tick={axisTick} tickLine={false} axisLine={{ stroke: GRID_COLOR }} name={spec.x_axis?.label} />
            <YAxis dataKey={y.field} type="number" tick={axisTick} tickLine={false} axisLine={false} width={48} name={y.label} />
            <ZAxis range={[40, 40]} />
            <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ strokeDasharray: '3 3' }} formatter={(v) => formatValue(v, y.format)} />
            <Scatter data={data} fill="#A7C7E7" fillOpacity={0.75} />
          </ScatterChart>
        </ResponsiveContainer>
      )
      break
    }
    case 'histogram': {
      if (!xField) break
      // Backend supplies raw values; bucket client-side deterministically.
      const values = data
        .map((d) => Number(d[xField]))
        .filter((n) => Number.isFinite(n))
      const bins = 20
      let binned: Array<Record<string, number | string>> = []
      if (values.length > 0) {
        const min = Math.min(...values)
        const max = Math.max(...values)
        const width = (max - min) / bins || 1
        const counts = new Array(bins).fill(0)
        for (const v of values) {
          const idx = Math.min(bins - 1, Math.floor((v - min) / width))
          counts[idx]++
        }
        binned = counts.map((c, i) => ({
          range: `${(min + i * width).toPrecision(3)}–${(min + (i + 1) * width).toPrecision(3)}`,
          count: c,
        }))
      }
      chart = (
        <ResponsiveContainer width="100%" height={320}>
          <BarChart data={binned} margin={{ top: 8, right: 12, bottom: 4, left: 4 }}>
            <CartesianGrid stroke={GRID_COLOR} strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="range" tick={axisTick} tickLine={false} axisLine={{ stroke: GRID_COLOR }} interval="preserveStartEnd" />
            <YAxis tick={axisTick} tickLine={false} axisLine={false} width={40} allowDecimals={false} />
            <Tooltip contentStyle={TOOLTIP_STYLE} />
            <Bar dataKey="count" name="Count" fill="#A7C7E7" radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      )
      break
    }
    default:
      break
  }

  if (!chart) return null

  return (
    <div>
      {chart}
      {spec.truncated && (
        <p className="text-[0.75rem] mt-1" style={{ color: 'var(--dl-warning)' }}>
          Chart shows first {data.length} of {spec.max_points ?? data.length} points (truncated).
        </p>
      )}
    </div>
  )
}
