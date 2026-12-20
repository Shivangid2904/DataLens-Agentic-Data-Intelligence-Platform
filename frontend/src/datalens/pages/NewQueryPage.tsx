import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ArrowRight, Sparkles } from 'lucide-react'
import { DL_ROUTES } from '../routes'
import { QUERY_EXAMPLES } from '../constants'
import DatasetSelect from '../components/DatasetSelect'
import { getDataset, setDataset } from '../datasetStore'
import { DATASETS, type DatasetId } from '../../lib/datalens'

/**
 * New Query — focused entry point. Collects the dataset + question and hands
 * off to the Workspace, which executes it and shows workflow/results.
 */
export default function NewQueryPage() {
  const [question, setQuestion] = useState('')
  const [dataset, setDatasetState] = useState<DatasetId>(() => getDataset())
  const navigate = useNavigate()

  const selectDataset = (id: DatasetId) => {
    setDatasetState(id)
    setDataset(id)
  }

  const submit = (q?: string) => {
    const text = (q ?? question).trim()
    if (!text) return
    navigate(DL_ROUTES.workspace, {
      state: { autostart: text, database: dataset },
    })
  }

  const datasetInfo = DATASETS.find((d) => d.id === dataset)

  return (
    <div className="max-w-[760px] mx-auto px-5 py-10 md:py-16">
      <div className="text-center mb-8">
        <div
          className="inline-flex items-center justify-center rounded-xl mb-4"
          style={{
            width: 52,
            height: 52,
            background: 'rgba(167,199,231,0.10)',
            border: '1px solid rgba(167,199,231,0.22)',
          }}
        >
          <Sparkles size={24} color="var(--dl-accent)" />
        </div>
        <h2 className="dl-title" style={{ fontSize: '1.5rem' }}>
          Ask DataLens anything
        </h2>
        <p className="dl-subtitle mt-2 max-w-[480px] mx-auto">
          Natural-language questions over your PostgreSQL data. SQL is generated,
          validated, and executed read-only — with verification and charts.
        </p>
      </div>

      <div className="dl-card p-5">
        <div className="flex items-center justify-between mb-2">
          <label htmlFor="dl-new-question" className="dl-label">
            Your question
          </label>
          <DatasetSelect value={dataset} onChange={selectDataset} />
        </div>
        {datasetInfo && (
          <p className="text-[0.75rem] mb-2" style={{ color: 'var(--dl-text-muted)' }}>
            {datasetInfo.description}
          </p>
        )}
        <textarea
          id="dl-new-question"
          className="dl-input resize-none"
          rows={3}
          autoFocus
          placeholder={
            dataset === 'orbitiq'
              ? 'e.g. Which organizations have the highest mission reliability index?'
              : 'e.g. Show monthly revenue by genre for 2024…'
          }
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              submit()
            }
          }}
          aria-label="Natural language question"
        />
        <div className="flex items-center justify-between mt-3">
          <span className="text-[0.75rem]" style={{ color: 'var(--dl-text-muted)' }}>
            Enter to continue to the workspace · Shift+Enter for newline
          </span>
          <button
            className="dl-btn dl-btn-primary"
            onClick={() => submit()}
            disabled={!question.trim()}
          >
            Run query <ArrowRight size={15} />
          </button>
        </div>
      </div>

      <div className="mt-6">
        <div className="dl-label mb-2.5">Try an example</div>
        <div className="flex flex-wrap gap-2">
          {QUERY_EXAMPLES[dataset].map((ex) => (
            <button
              key={ex}
              className="dl-badge dl-hover text-left"
              style={{ cursor: 'pointer', padding: '0.45rem 0.85rem' }}
              onClick={() => submit(ex)}
            >
              {ex}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
