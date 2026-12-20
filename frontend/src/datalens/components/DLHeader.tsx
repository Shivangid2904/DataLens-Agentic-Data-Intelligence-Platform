import { useEffect, useState } from 'react'
import { useLocation } from 'react-router-dom'
import { Menu, Wifi, WifiOff, AlertTriangle } from 'lucide-react'
import { DL_ROUTES } from '../routes'
import { DATALENS_ENDPOINTS } from '../api'

const PAGE_TITLES: Record<string, string> = {
  [DL_ROUTES.newQuery]: 'New Query',
  [DL_ROUTES.workspace]: 'Workspace',
  [DL_ROUTES.history]: 'Query History',
  [DL_ROUTES.datasets]: 'Datasets',
  [DL_ROUTES.tools]: 'MCP Tools',
  [DL_ROUTES.settings]: 'Settings',
}

type HealthStatus = 'checking' | 'online' | 'degraded' | 'offline'

interface ComponentStatus {
  status: string
  message?: string
  details?: Record<string, unknown>
}

interface ReadinessResponse {
  status: 'ready' | 'degraded' | 'unready' | string
  components?: Record<string, ComponentStatus>
}

/** Component statuses that do not degrade overall health. */
const HEALTHY_STATUSES = new Set(['ready', 'connected', 'lazy', 'uninitialized'])

/**
 * Derive system health from the actual /api/readiness payload.
 *
 * A reachable API is necessary but not sufficient for "online": the
 * configured Ollama model must actually be present, and the database must
 * not be unavailable. Lazy components (e.g. embedding model) never degrade.
 */
function parseReadiness(data: ReadinessResponse): {
  status: HealthStatus
  tooltip: string
} {
  const problems: string[] = []
  const components = data.components ?? {}

  const db = components.database
  if (db && !HEALTHY_STATUSES.has(db.status)) {
    problems.push(`database: ${db.status}`)
  }

  const ollama = components.ollama
  if (ollama) {
    if (ollama.status !== 'connected' && ollama.status !== 'ready') {
      problems.push(`ollama: ${ollama.status}`)
    } else {
      // Ollama is reachable but the configured chat model may be missing —
      // readiness reports this via details.model_present.
      const modelPresent = ollama.details?.model_present
      if (modelPresent === false) {
        const target =
          typeof ollama.details?.target_model === 'string'
            ? ollama.details.target_model
            : 'configured model'
        problems.push(`model '${target}' not available on Ollama`)
      }
    }
  }

  if (problems.length > 0 || data.status === 'degraded' || data.status === 'unready') {
    const extra =
      problems.length === 0 && data.status !== 'ready'
        ? [`backend status: ${data.status}`]
        : problems
    return { status: 'degraded', tooltip: `Degraded — ${extra.join('; ')}` }
  }

  if (data.status === 'ready') {
    return { status: 'online', tooltip: 'All systems operational' }
  }
  return { status: 'degraded', tooltip: `Backend status: ${data.status}` }
}

interface DLHeaderProps {
  onMobileMenuOpen: () => void
}

export default function DLHeader({ onMobileMenuOpen }: DLHeaderProps) {
  const location = useLocation()
  const title = PAGE_TITLES[location.pathname] ?? 'Workspace'
  const [health, setHealth] = useState<{ status: HealthStatus; tooltip: string }>({
    status: 'checking',
    tooltip: 'Checking backend…',
  })

  useEffect(() => {
    let cancelled = false
    // Hysteresis: a single failed poll (dev-server restart, proxy hiccup,
    // timeout under load) must not flip the indicator to "offline" for a
    // full poll interval. Require two consecutive network failures; any
    // successful response — even a degraded one — resets the counter.
    let consecutiveFailures = 0

    const check = async () => {
      try {
        const res = await fetch(DATALENS_ENDPOINTS.readiness, {
          signal: AbortSignal.timeout(8000),
        })
        if (cancelled) return
        const data: ReadinessResponse | null = await res.json().catch(() => null)
        if (cancelled) return
        consecutiveFailures = 0
        if (!res.ok) {
          // API responded but reported a non-2xx (e.g. 503 unready) — the
          // service is reachable, so this is degraded rather than offline.
          if (data) {
            setHealth(parseReadiness(data))
          } else {
            setHealth({ status: 'degraded', tooltip: `HTTP ${res.status}` })
          }
          return
        }
        if (data) {
          setHealth(parseReadiness(data))
        } else {
          setHealth({ status: 'degraded', tooltip: 'Unreadable readiness response' })
        }
      } catch {
        if (cancelled) return
        consecutiveFailures += 1
        if (consecutiveFailures >= 2) {
          setHealth({ status: 'offline', tooltip: 'Cannot reach backend' })
        } else {
          setHealth({
            status: 'degraded',
            tooltip: 'Backend unreachable — retrying…',
          })
        }
      }
    }

    check()
    const id = setInterval(check, 30_000)
    return () => {
      cancelled = true
      clearInterval(id)
    }
  }, [])

  const { status, tooltip } = health

  const icon =
    status === 'checking' ? null
    : status === 'online'  ? <Wifi size={12} color="var(--dl-success)" />
    : status === 'degraded' ? <AlertTriangle size={12} color="var(--dl-warning)" />
    : <WifiOff size={12} color="var(--dl-error)" />

  const labelColor =
    status === 'online'   ? 'var(--dl-success)'
    : status === 'degraded' ? 'var(--dl-warning)'
    : status === 'offline'  ? 'var(--dl-error)'
    : 'var(--dl-text-muted)'

  const label =
    status === 'checking' ? 'Checking…'
    : status === 'online'  ? 'System online'
    : status === 'degraded' ? 'System degraded'
    : 'System offline'

  return (
    <header
      className="flex items-center gap-3 px-5 shrink-0"
      style={{
        height: 'var(--dl-header-height)',
        background: 'rgba(9,9,9,0.85)',
        backdropFilter: 'blur(10px)',
        borderBottom: '1px solid var(--dl-border)',
      }}
    >
      <button
        className="dl-btn dl-btn-ghost dl-btn-sm md:hidden"
        onClick={onMobileMenuOpen}
        aria-label="Open navigation"
      >
        <Menu size={18} />
      </button>

      <h1 className="dl-title" style={{ fontSize: '1rem' }}>
        {title}
      </h1>

      <div className="ml-auto flex items-center gap-3">
        <span
          className="dl-badge"
          role="status"
          title={tooltip}
          aria-label={tooltip}
        >
          {status === 'checking' ? (
            <span className="dl-dot dl-dot-muted dl-dot-pulse" />
          ) : (
            icon
          )}
          <span style={{ color: labelColor }}>{label}</span>
        </span>
      </div>
    </header>
  )
}
