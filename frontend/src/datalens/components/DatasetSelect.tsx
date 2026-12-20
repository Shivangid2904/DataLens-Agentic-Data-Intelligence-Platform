import { DATASETS, type DatasetId } from '../../lib/datalens'

interface DatasetSelectProps {
  value: DatasetId
  onChange: (id: DatasetId) => void
  disabled?: boolean
  id?: string
}

/** Stage 13 — dataset picker shared by New Query and Workspace. */
export default function DatasetSelect({
  value,
  onChange,
  disabled,
  id = 'dl-dataset',
}: DatasetSelectProps) {
  return (
    <div className="flex items-center gap-2">
      <label htmlFor={id} className="dl-label" style={{ marginBottom: 0 }}>
        Dataset
      </label>
      <select
        id={id}
        className="dl-input"
        style={{ width: 'auto', padding: '0.4rem 0.6rem', fontSize: '0.85rem' }}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value as DatasetId)}
        aria-label="Select dataset"
      >
        {DATASETS.map((d) => (
          <option key={d.id} value={d.id} title={d.description}>
            {d.name}
          </option>
        ))}
      </select>
    </div>
  )
}
