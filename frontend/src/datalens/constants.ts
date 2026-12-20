/** Example queries shown on the New Query and Workspace pages. */
import type { DatasetId } from '../lib/datalens'

export const QUERY_EXAMPLES: Record<DatasetId, readonly string[]> = {
  chinook: [
    'How many artists are in the database?',
    'What are the top 5 albums by track count?',
    'Show total revenue by country',
    'Which genres have the most tracks?',
    'List the longest tracks',
  ],
  orbitiq: [
    'How many missions are recorded?',
    'Which organizations have launched the most missions?',
    'What is the overall mission success rate?',
    'Which organizations have the highest MRI?',
    'How did launch activity change by decade?',
  ],
}

/** Backward-compatible flat list (Chinook examples). */
export const CHINOOK_QUERY_EXAMPLES = QUERY_EXAMPLES.chinook
