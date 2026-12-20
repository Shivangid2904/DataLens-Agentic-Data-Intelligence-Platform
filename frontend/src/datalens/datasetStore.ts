// DataLens Stage 13 — selected-dataset store.
// The choice persists in localStorage so it survives navigation and reloads;
// New Query hands it to the Workspace via router state as well.

import {
  DATASETS,
  DEFAULT_DATASET,
  type DatasetId,
} from '../lib/datalens'

const KEY = 'datalens.dataset'

export function isDatasetId(value: unknown): value is DatasetId {
  return DATASETS.some((d) => d.id === value)
}

export function getDataset(): DatasetId {
  try {
    const raw = localStorage.getItem(KEY)
    if (isDatasetId(raw)) return raw
  } catch {
    // storage unavailable — fall through to default
  }
  return DEFAULT_DATASET
}

export function setDataset(id: DatasetId): void {
  try {
    localStorage.setItem(KEY, id)
  } catch {
    // storage full or unavailable — selection just won't persist
  }
}
