import { Wrench } from 'lucide-react'

// Mirrors the eight tools registered by backend/src/mcp_servers/datalens_server.py
const TOOLS = [
  { name: 'db_health', desc: 'Check PostgreSQL connectivity and version.' },
  { name: 'list_tables', desc: 'List all introspected tables with column/PK/FK counts.' },
  { name: 'get_table_schema', desc: 'Full column, type, nullability, PK and FK detail for one table.' },
  { name: 'validate_sql', desc: 'Validate SQL against the AST validator without executing it.' },
  { name: 'execute_readonly_sql', desc: 'Execute a SELECT through the read-only executor (row/timeout caps).' },
  { name: 'analyze_question', desc: 'Schema-aware question analysis: support status, tables, operations.' },
  { name: 'generate_sql', desc: 'Generate SQL via the Text-to-SQL pipeline (never executes).' },
  { name: 'search_knowledge', desc: 'Hybrid document retrieval with source metadata and scores.' },
]

export default function ToolsPage() {
  return (
    <div className="max-w-[1000px] mx-auto px-5 py-6">
      <h2 className="dl-title">MCP Tools</h2>
      <p className="dl-subtitle mt-1 mb-5">
        Tools exposed by the DataLens MCP server (Stage 8). All execute through the
        existing validated, read-only service layer.
      </p>

      <div className="dl-card divide-y" style={{ borderColor: 'var(--dl-border)' }}>
        {TOOLS.map((t) => (
          <div key={t.name} className="flex items-start gap-3 p-4">
            <div
              className="flex items-center justify-center rounded-md shrink-0 mt-0.5"
              style={{
                width: 30,
                height: 30,
                background: 'rgba(167,199,231,0.08)',
                border: '1px solid rgba(167,199,231,0.18)',
              }}
            >
              <Wrench size={14} color="var(--dl-accent-muted)" />
            </div>
            <div className="min-w-0">
              <code className="dl-mono text-[0.85rem] font-semibold" style={{ color: 'var(--dl-accent)' }}>
                {t.name}
              </code>
              <p className="text-[0.8125rem] mt-0.5" style={{ color: 'var(--dl-text-secondary)' }}>
                {t.desc}
              </p>
            </div>
          </div>
        ))}
      </div>

      <div className="dl-card mt-5 p-4">
        <div className="dl-label mb-1">Access</div>
        <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-muted)' }}>
          The MCP server runs over stdio or streamable HTTP via{' '}
          <code className="dl-mono">backend/src/mcp_servers/datalens_server.py</code>.
          Interactive tool invocation from this UI is not yet implemented.
        </p>
      </div>
    </div>
  )
}
