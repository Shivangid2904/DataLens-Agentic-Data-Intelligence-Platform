import { Database } from 'lucide-react'

const DATASETS = [
  {
    name: 'Chinook',
    id: 'chinook',
    description: 'Sample music store database — artists, albums, tracks, customers, invoices.',
    source: 'PostgreSQL · bundled sample',
  },
  {
    name: 'OrbitIQ',
    id: 'orbitiq',
    description: 'Space mission intelligence — organizations, launch sites, missions, and the Mission Reliability Index (MRI).',
    source: 'PostgreSQL · bundled dataset (4,323 missions, 1957–2020)',
  },
]

export default function DatasetsPage() {
  return (
    <div className="max-w-[1000px] mx-auto px-5 py-6">
      <h2 className="dl-title">Datasets</h2>
      <p className="dl-subtitle mt-1 mb-5">
        Data sources available to the DataLens query engine.
      </p>

      <div className="grid gap-4" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(min(320px, 100%), 1fr))' }}>
        {DATASETS.map((d) => (
          <div key={d.id} className="dl-card p-5">
            <div className="flex items-center gap-3 mb-2">
              <div
                className="flex items-center justify-center rounded-lg"
                style={{
                  width: 38,
                  height: 38,
                  background: 'rgba(167,199,231,0.10)',
                  border: '1px solid rgba(167,199,231,0.2)',
                }}
              >
                <Database size={18} color="var(--dl-accent)" />
              </div>
              <div>
                <div className="font-semibold" style={{ color: 'var(--dl-text)' }}>{d.name}</div>
                <div className="text-[0.75rem]" style={{ color: 'var(--dl-text-muted)' }}>{d.source}</div>
              </div>
            </div>
            <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-secondary)' }}>
              {d.description}
            </p>
            <div className="mt-3 flex gap-2">
              <span className="dl-badge dl-badge-success">Connected</span>
              <span className="dl-badge">Read-only</span>
            </div>
          </div>
        ))}
      </div>

      <div className="dl-card mt-5 p-4">
        <div className="dl-label mb-1">Schema access</div>
        <p className="text-[0.8125rem]" style={{ color: 'var(--dl-text-muted)' }}>
          Table and column metadata is introspected live from PostgreSQL via{' '}
          <code className="dl-mono">/api/db/schema</code>. Dataset upload and management
          UI is planned for a later stage.
        </p>
      </div>
    </div>
  )
}
