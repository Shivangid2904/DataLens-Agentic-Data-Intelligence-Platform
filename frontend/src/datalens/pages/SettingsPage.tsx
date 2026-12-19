export default function SettingsPage() {
  return (
    <div className="max-w-[720px] mx-auto px-5 py-6">
      <h2 className="dl-title">Settings</h2>
      <p className="dl-subtitle mt-1 mb-5">
        DataLens runs self-hosted; backend configuration is environment-driven.
      </p>

      <div className="dl-card p-5 space-y-4">
        <div>
          <div className="dl-label mb-1">Backend</div>
          <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-secondary)' }}>
            API base URL: <code className="dl-mono">{import.meta.env.VITE_API_BASE_URL ?? '(Vite proxy → :8000)'}</code>
          </p>
        </div>
        <hr className="dl-divider" />
        <div>
          <div className="dl-label mb-1">Query safety (enforced server-side)</div>
          <ul className="text-[0.8125rem] space-y-1" style={{ color: 'var(--dl-text-secondary)' }}>
            <li>· Read-only transactions with row caps and statement timeouts</li>
            <li>· AST SQL validation before every execution</li>
            <li>· Semantic verification with bounded correction retries</li>
            <li>· Warnings-only result verification (never blocks results)</li>
          </ul>
        </div>
        <hr className="dl-divider" />
        <div>
          <div className="dl-label mb-1">Privacy</div>
          <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-muted)' }}>
            Query history is stored in your browser's local storage only.
            Questions are sent to the configured backend for processing.
          </p>
        </div>
      </div>
    </div>
  )
}
