import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  Layers,
  Loader2,
  RefreshCw,
  Server,
  Sparkles,
  XCircle,
} from 'lucide-react'
import {
  APIError,
  type ComponentStatus,
  type HealthResponse,
  type ReadinessResponse,
  type SystemStatusData,
  fetchSystemStatus,
} from '../lib/api'
import { Badge } from '../components/ui/Badge'
import { Card, CardContent, CardHeader, CardTitle } from '../components/ui/Card'
import { EmptyState } from '../components/ui/EmptyState'

// ── Polling Configuration ───────────────────────────────────────────────────
const STATUS_POLL_INTERVAL_MS = 30_000 // 30 seconds

export default function StatusPage() {
  // ── State ─────────────────────────────────────────────────────────────────
  const [statusData, setStatusData] = useState<SystemStatusData | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [isRefreshing, setIsRefreshing] = useState(false)
  const [lastCheckedTime, setLastCheckedTime] = useState<Date | null>(null)

  // Guard against duplicate in-flight requests
  const inFlightRef = useRef(false)

  // ── Fetch Status ──────────────────────────────────────────────────────────
  const loadStatus = useCallback(async (isManualRefresh = false) => {
    if (inFlightRef.current) return
    inFlightRef.current = true

    if (isManualRefresh) {
      setIsRefreshing(true)
    } else {
      setIsLoading(true)
    }
    setLoadError(null)

    try {
      const data = await fetchSystemStatus()
      setStatusData(data)
      setLastCheckedTime(new Date())
    } catch (err) {
      const msg =
        err instanceof APIError
          ? err.message
          : 'Unable to reach the backend service. Please check that FastAPI is running.'
      setLoadError(msg)
    } finally {
      setIsLoading(false)
      setIsRefreshing(false)
      inFlightRef.current = false
    }
  }, [])

  // Initial fetch and automatic polling interval
  useEffect(() => {
    let isCancelled = false

    async function initialFetch() {
      setIsLoading(true)
      setLoadError(null)

      try {
        const data = await fetchSystemStatus()
        if (!isCancelled) {
          setStatusData(data)
          setLastCheckedTime(new Date())
        }
      } catch (err) {
        if (!isCancelled) {
          const msg =
            err instanceof APIError
              ? err.message
              : 'Unable to reach the backend service. Please check that FastAPI is running.'
          setLoadError(msg)
        }
      } finally {
        if (!isCancelled) {
          setIsLoading(false)
          inFlightRef.current = false
        }
      }
    }

    inFlightRef.current = false
    void initialFetch()

    // 30-second polling interval (cleanly cleared on unmount)
    const intervalId = setInterval(() => {
      if (!inFlightRef.current && !document.hidden) {
        void loadStatus(true)
      }
    }, STATUS_POLL_INTERVAL_MS)

    return () => {
      isCancelled = true
      inFlightRef.current = false
      clearInterval(intervalId)
    }
  }, [loadStatus])

  const health = statusData?.health ?? null
  const readiness = statusData?.readiness ?? null
  const components = readiness?.components ?? {}

  // ── Overall Health Status Resolution ──────────────────────────────────────
  const overallState = resolveOverallStatus(health, readiness, loadError)

  return (
    <div className="page-container flex flex-col gap-6" role="main" aria-label="System Diagnostics">
      {/* ── Page Header ────────────────────────────────────────────────────── */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1 flex-wrap">
            <h1 className="page-title text-2xl">System Status</h1>
            <OverallStatusBadge state={overallState} />
            <Badge variant="lavender" className="text-[11px]">
              Live Diagnostics
            </Badge>
          </div>
          <p className="page-subtitle mb-0">
            Real-time liveness, subsystem readiness, and lazy-loading configuration from FastAPI.
          </p>
        </div>

        {/* Action Controls */}
        <div className="flex items-center gap-2 self-start sm:self-auto">
          <button
            type="button"
            onClick={() => void loadStatus(true)}
            disabled={isLoading || isRefreshing}
            className="btn btn-secondary btn-sm flex items-center gap-1.5"
            title="Refresh diagnostic probes from backend"
            aria-label="Refresh system status"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${isRefreshing ? 'animate-spin' : ''}`}
            />
            <span>{isRefreshing ? 'Refreshing…' : 'Refresh Diagnostics'}</span>
          </button>
        </div>
      </div>

      {/* ── Error Banner (Connection Failure) ────────────────────────────────── */}
      {loadError && (
        <Card className="border-red-200 bg-red-50/50">
          <CardContent className="p-6">
            <EmptyState
              icon={AlertCircle}
              title="Unable to Reach Backend API"
              description={loadError}
              action={
                <button
                  type="button"
                  onClick={() => void loadStatus(false)}
                  className="btn btn-primary btn-sm flex items-center gap-1.5"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>Retry Connection</span>
                </button>
              }
            />
          </CardContent>
        </Card>
      )}

      {/* ── Loading Skeleton ────────────────────────────────────────────────── */}
      {isLoading && !loadError && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4" aria-busy="true" aria-label="Loading system status">
          {[1, 2, 3, 4].map((i) => (
            <Card key={i} className="animate-pulse">
              <CardHeader>
                <div className="h-4 bg-purple-100 rounded w-1/3" />
              </CardHeader>
              <CardContent className="flex flex-col gap-3">
                <div className="h-3 bg-purple-50 rounded w-3/4" />
                <div className="h-3 bg-purple-50 rounded w-1/2" />
                <div className="h-3 bg-purple-50 rounded w-2/3" />
              </CardContent>
            </Card>
          ))}
        </div>
      )}

      {/* ── Operational View ────────────────────────────────────────────────── */}
      {!isLoading && !loadError && health && readiness && (
        <>
          {/* Top Overview Cards: Core Liveness & Overall Readiness */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Liveness Probe Card */}
            <Card>
              <CardHeader>
                <div className="flex items-center justify-between">
                  <CardTitle className="text-sm font-semibold flex items-center gap-2">
                    <Activity className="w-4 h-4" style={{ color: 'var(--color-primary)' }} />
                    <span>Liveness Probe</span>
                  </CardTitle>
                  <Badge variant={health.status === 'ok' ? 'success' : 'error'}>
                    {health.status === 'ok' ? '✓ Online' : 'Offline'}
                  </Badge>
                </div>
              </CardHeader>
              <CardContent className="flex flex-col gap-2.5 text-xs" style={{ color: 'var(--color-text-main)' }}>
                <div className="flex justify-between items-center py-1 border-b" style={{ borderColor: 'var(--color-border)' }}>
                  <span className="text-gray-500">API Service Version:</span>
                  <span className="font-mono font-medium">v{health.version}</span>
                </div>
                <div className="flex justify-between items-center py-1 border-b" style={{ borderColor: 'var(--color-border)' }}>
                  <span className="text-gray-500">Endpoint:</span>
                  <span className="font-mono text-[11px] text-purple-700">/api/health</span>
                </div>
                <div className="flex justify-between items-center py-1 border-b" style={{ borderColor: 'var(--color-border)' }}>
                  <span className="text-gray-500">Models Loaded in Memory:</span>
                  <ModelsLoadedBadge loaded={health.models_loaded} />
                </div>
                <div className="flex justify-between items-center py-1">
                  <span className="text-gray-500">Last Probe Timestamp:</span>
                  <div className="flex items-center gap-1 font-mono text-[11px] text-gray-600">
                    <Clock className="w-3 h-3 text-gray-400" />
                    <span>{formatTimestampSafe(health.timestamp)}</span>
                  </div>
                </div>

                {/* Explanatory note for lazy loading */}
                <div
                  className="mt-2 p-2.5 rounded-lg text-[11px] leading-relaxed border"
                  style={{
                    background: 'var(--color-bg-secondary)',
                    borderColor: 'var(--color-border)',
                    color: 'var(--color-text-muted)',
                  }}
                >
                  <strong className="font-semibold text-purple-900">Lazy Loading Architecture: </strong>
                  {health.models_loaded
                    ? 'Generative models and tokenizers are currently loaded into host memory.'
                    : 'ML models (all-MiniLM-L6-v2) load on-demand when queries or uploads run. Keeping models unloaded during startup ensures rapid startup and zero idle resource consumption.'}
                </div>
              </CardContent>
            </Card>

            {/* Readiness Probe Card */}
            <Card>
              <CardHeader>
                <div className="flex items-center justify-between">
                  <CardTitle className="text-sm font-semibold flex items-center gap-2">
                    <Server className="w-4 h-4" style={{ color: 'var(--color-primary)' }} />
                    <span>Subsystem Readiness</span>
                  </CardTitle>
                  <ReadinessBadge status={readiness.status} />
                </div>
              </CardHeader>
              <CardContent className="flex flex-col gap-2.5 text-xs" style={{ color: 'var(--color-text-main)' }}>
                <div className="flex justify-between items-center py-1 border-b" style={{ borderColor: 'var(--color-border)' }}>
                  <span className="text-gray-500">Overall Readiness:</span>
                  <span className="font-medium capitalize">{readiness.status}</span>
                </div>
                <div className="flex justify-between items-center py-1 border-b" style={{ borderColor: 'var(--color-border)' }}>
                  <span className="text-gray-500">Endpoint:</span>
                  <span className="font-mono text-[11px] text-purple-700">/api/readiness</span>
                </div>
                <div className="flex justify-between items-center py-1 border-b" style={{ borderColor: 'var(--color-border)' }}>
                  <span className="text-gray-500">Subsystem Components:</span>
                  <span className="font-medium">{Object.keys(components).length} evaluated</span>
                </div>
                <div className="flex justify-between items-center py-1">
                  <span className="text-gray-500">Readiness Probe Time:</span>
                  <div className="flex items-center gap-1 font-mono text-[11px] text-gray-600">
                    <Clock className="w-3 h-3 text-gray-400" />
                    <span>{formatTimestampSafe(readiness.timestamp)}</span>
                  </div>
                </div>

                {/* State Guidance */}
                <div
                  className="mt-2 p-2.5 rounded-lg text-[11px] leading-relaxed border"
                  style={{
                    background:
                      readiness.status === 'ready'
                        ? 'var(--color-success-bg)'
                        : readiness.status === 'degraded'
                        ? 'var(--color-warning-bg)'
                        : 'var(--color-error-bg)',
                    borderColor:
                      readiness.status === 'ready'
                        ? 'var(--color-success-border)'
                        : readiness.status === 'degraded'
                        ? 'var(--color-warning-border)'
                        : 'var(--color-error-border)',
                  }}
                >
                  <ReadinessGuidance status={readiness.status} />
                </div>
              </CardContent>
            </Card>
          </div>

          {/* ── Subsystem Diagnostic Breakdown ─────────────────────────────── */}
          <div>
            <h2 className="text-base font-semibold mb-3" style={{ color: 'var(--color-text-heading)' }}>
              Subsystem Health & Dependency Probes
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {/* 1. API Core Component */}
              <ComponentCard
                icon={Server}
                title="FastAPI Application Core"
                badgeText="Core API"
                component={components.api}
                fallbackName="FastAPI Foundation"
              />

              {/* 2. SQLite Database Component */}
              <ComponentCard
                icon={Database}
                title="SQLite Metadata Store"
                badgeText="Storage"
                component={components.database}
                fallbackName="Database Service"
              />

              {/* 3. Ollama LLM Service Component */}
              <ComponentCard
                icon={Cpu}
                title="Ollama Generative LLM"
                badgeText="Generator"
                component={components.ollama}
                fallbackName="Ollama Service"
              />

              {/* 4. Embedding Model Component */}
              <ComponentCard
                icon={Layers}
                title="Sentence Transformer Embeddings"
                badgeText="Vector Model"
                component={components.embedding_model}
                fallbackName="Embedding Subsystem"
              />
            </div>
          </div>

          {/* Footer Diagnostic Note */}
          <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between text-[11px] text-gray-500 pt-2 border-t" style={{ borderColor: 'var(--color-border)' }}>
            <div className="flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-purple-600" />
              <span>Diagnostic probes evaluate genuine runtime services without synthetic metrics.</span>
            </div>
            {lastCheckedTime && (
              <span className="font-mono text-[10px] mt-1 sm:mt-0">
                Last checked: {lastCheckedTime.toLocaleTimeString()} (auto-refresh: 30s)
              </span>
            )}
          </div>
        </>
      )}
    </div>
  )
}

// ── Sub-Component: Component Card ───────────────────────────────────────────

interface ComponentCardProps {
  icon: React.ComponentType<{ className?: string; style?: React.CSSProperties }>
  title: string
  badgeText: string
  component?: ComponentStatus
  fallbackName: string
}

function ComponentCard({
  icon: Icon,
  title,
  badgeText,
  component,
  fallbackName,
}: ComponentCardProps) {
  const status = component?.status ?? 'unknown'
  const message = component?.message ?? `${fallbackName} status report unavailable`
  const details = component?.details ?? null

  return (
    <Card className="flex flex-col justify-between">
      <CardHeader>
        <div className="flex items-center justify-between gap-2">
          <CardTitle className="text-sm font-semibold flex items-center gap-2">
            <Icon className="w-4 h-4" style={{ color: 'var(--color-primary)' }} />
            <span>{title}</span>
          </CardTitle>
          <div className="flex items-center gap-1.5 shrink-0">
            <Badge variant="muted" className="text-[10px]">
              {badgeText}
            </Badge>
            <ComponentStatusBadge status={status} />
          </div>
        </div>
      </CardHeader>

      <CardContent className="flex flex-col gap-2.5 text-xs" style={{ color: 'var(--color-text-main)' }}>
        {/* Status Message */}
        <div className="text-xs leading-relaxed text-gray-700">
          {message}
        </div>

        {/* Structured Details if available from backend */}
        {details && Object.keys(details).length > 0 && (
          <div
            className="p-2.5 rounded-lg font-mono text-[11px] flex flex-col gap-1 border"
            style={{
              background: 'var(--color-bg-main)',
              borderColor: 'var(--color-border)',
            }}
          >
            {Object.entries(details).map(([k, v]) => (
              <div key={k} className="flex justify-between items-center gap-2 overflow-hidden">
                <span className="text-gray-500 shrink-0">{k}:</span>
                <span className="text-purple-900 truncate" title={String(v)}>
                  {formatDetailValue(v)}
                </span>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  )
}

// ── Badge Helpers ───────────────────────────────────────────────────────────

function OverallStatusBadge({ state }: { state: 'healthy' | 'degraded' | 'unready' | 'loading' | 'offline' }) {
  switch (state) {
    case 'healthy':
      return (
        <Badge variant="success" className="text-[11px] flex items-center gap-1">
          <CheckCircle2 className="w-3 h-3" />
          <span>Operational</span>
        </Badge>
      )
    case 'degraded':
      return (
        <Badge variant="warning" className="text-[11px] flex items-center gap-1">
          <AlertTriangle className="w-3 h-3" />
          <span>Degraded Readiness</span>
        </Badge>
      )
    case 'unready':
      return (
        <Badge variant="error" className="text-[11px] flex items-center gap-1">
          <XCircle className="w-3 h-3" />
          <span>Subsystems Unready</span>
        </Badge>
      )
    case 'offline':
      return (
        <Badge variant="error" className="text-[11px] flex items-center gap-1">
          <AlertCircle className="w-3 h-3" />
          <span>Backend Offline</span>
        </Badge>
      )
    default:
      return (
        <Badge variant="lavender" className="text-[11px] flex items-center gap-1">
          <Loader2 className="w-3 h-3 animate-spin" />
          <span>Checking…</span>
        </Badge>
      )
  }
}

function ReadinessBadge({ status }: { status: string }) {
  switch (status.toLowerCase()) {
    case 'ready':
      return <Badge variant="success">✓ Ready</Badge>
    case 'degraded':
      return <Badge variant="warning">⚠ Degraded</Badge>
    case 'unready':
      return <Badge variant="error">✕ Unready</Badge>
    default:
      return <Badge variant="muted">{status}</Badge>
  }
}

function ComponentStatusBadge({ status }: { status: string }) {
  switch (status.toLowerCase()) {
    case 'ready':
    case 'connected':
    case 'available':
      return <Badge variant="success" className="text-[10px]">Connected</Badge>
    case 'lazy':
      return <Badge variant="lavender" className="text-[10px]">Lazy (On-Demand)</Badge>
    case 'uninitialized':
      return <Badge variant="lavender" className="text-[10px]">Uninitialized</Badge>
    case 'unavailable':
      return <Badge variant="warning" className="text-[10px]">Unavailable</Badge>
    default:
      return <Badge variant="muted" className="text-[10px]">{status}</Badge>
  }
}

function ModelsLoadedBadge({ loaded }: { loaded: boolean }) {
  if (loaded) {
    return (
      <Badge variant="success" className="text-[10px]">
        Loaded in Memory
      </Badge>
    )
  }
  return (
    <Badge variant="lavender" className="text-[10px]">
      Lazy (Unloaded)
    </Badge>
  )
}

function ReadinessGuidance({ status }: { status: string }) {
  switch (status.toLowerCase()) {
    case 'ready':
      return (
        <span style={{ color: 'var(--color-success)' }}>
          <strong>System Ready: </strong>All subsystems (API, SQLite, and Ollama generator) are connected and ready for synthesis and QA workflows.
        </span>
      )
    case 'degraded':
      return (
        <span style={{ color: 'var(--color-warning)' }}>
          <strong>Degraded Mode: </strong>API and database are operational. Ollama generative LLM is offline or unreachable; evidence extraction and search operate normally, but generative query answering is restricted.
        </span>
      )
    case 'unready':
      return (
        <span style={{ color: 'var(--color-error)' }}>
          <strong>Unready: </strong>Database accessibility check failed. Actions requiring SQLite persistence will be rejected until database connectivity is restored.
        </span>
      )
    default:
      return <span>Subsystem status: {status}</span>
  }
}

// ── Value Formatting Helpers ────────────────────────────────────────────────

function resolveOverallStatus(
  health: HealthResponse | null,
  readiness: ReadinessResponse | null,
  error: string | null,
): 'healthy' | 'degraded' | 'unready' | 'loading' | 'offline' {
  if (error) return 'offline'
  if (!health || !readiness) return 'loading'
  if (readiness.status === 'unready') return 'unready'
  if (readiness.status === 'degraded') return 'degraded'
  if (health.status === 'ok' && readiness.status === 'ready') return 'healthy'
  return 'healthy'
}

function formatTimestampSafe(ts: unknown): string {
  if (!ts || typeof ts !== 'string') return '—'
  try {
    const d = new Date(ts)
    if (isNaN(d.getTime())) return ts
    return d.toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    })
  } catch {
    return String(ts)
  }
}

function formatDetailValue(v: unknown): string {
  if (v === null || v === undefined) return 'null'
  if (typeof v === 'boolean') return v ? 'true' : 'false'
  if (Array.isArray(v)) return `[${v.join(', ')}]`
  return String(v)
}
