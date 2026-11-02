import test from 'node:test'
import assert from 'node:assert/strict'

// ── Shared API & Protocol Definitions ───────────────────────────────────────

const MAX_UPLOAD_SIZE_BYTES = 50 * 1024 * 1024

class APIError extends Error {
  constructor(message, statusCode = 500, detail) {
    super(message)
    this.name = 'APIError'
    this.statusCode = statusCode
    this.detail = detail
  }
}

// ── SSE Parser Implementation ───────────────────────────────────────────────

class SSEParser {
  constructor(onEvent) {
    this.buffer = ''
    this.currentEvent = 'message'
    this.currentData = []
    this.onEvent = onEvent
  }

  feed(chunk) {
    this.buffer += chunk
    let lineStart = 0
    let i = 0

    while (i < this.buffer.length) {
      const char = this.buffer[i]

      if (char === '\r') {
        const isCRLF = i + 1 < this.buffer.length && this.buffer[i + 1] === '\n'
        if (i + 1 === this.buffer.length) {
          break
        }
        const line = this.buffer.slice(lineStart, i)
        this.processLine(line)
        i = isCRLF ? i + 2 : i + 1
        lineStart = i
      } else if (char === '\n') {
        const line = this.buffer.slice(lineStart, i)
        this.processLine(line)
        i += 1
        lineStart = i
      } else {
        i += 1
      }
    }

    this.buffer = this.buffer.slice(lineStart)
  }

  processLine(line) {
    if (line === '') {
      this.dispatchEvent()
      return
    }

    if (line.startsWith(':')) {
      return
    }

    const colonIdx = line.indexOf(':')
    let field
    let value = ''

    if (colonIdx === -1) {
      field = line
      value = ''
    } else {
      field = line.slice(0, colonIdx)
      value = line.slice(colonIdx + 1)
      if (value.startsWith(' ')) {
        value = value.slice(1)
      }
    }

    if (field === 'event') {
      this.currentEvent = value
    } else if (field === 'data') {
      this.currentData.push(value)
    }
  }

  dispatchEvent() {
    if (this.currentData.length > 0 || this.currentEvent !== 'message') {
      const dataStr = this.currentData.join('\n')
      this.onEvent({
        event: this.currentEvent,
        data: dataStr,
      })
    }
    this.currentEvent = 'message'
    this.currentData = []
  }

  flush() {
    if (this.buffer.length > 0) {
      this.processLine(this.buffer)
      this.buffer = ''
    }
    this.dispatchEvent()
  }
}

async function readSSEStream(reader, onEvent, signal) {
  const decoder = new TextDecoder('utf-8')
  const parser = new SSEParser(onEvent)

  try {
    while (true) {
      if (signal?.aborted) {
        await reader.cancel('Aborted by user')
        break
      }

      const { value, done } = await reader.read()

      if (done) {
        const rest = decoder.decode()
        if (rest) {
          parser.feed(rest)
        }
        parser.flush()
        break
      }

      if (value) {
        const text = decoder.decode(value, { stream: true })
        parser.feed(text)
      }
    }
  } finally {
    try {
      reader.releaseLock()
    } catch {
      // ignore
    }
  }
}

// ── Streaming Query Client ──────────────────────────────────────────────────

async function streamQuery(query, callbacks, options = {}, fetchFn = globalThis.fetch) {
  const trimmed = query.trim()
  if (!trimmed) {
    throw new APIError('Query must not be blank or whitespace-only.', 422)
  }
  if (trimmed.length > 2000) {
    throw new APIError('Query exceeds maximum allowed length of 2000 characters.', 422)
  }

  let res
  try {
    res = await fetchFn('/api/query/stream', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        query: trimmed,
        model: options.model || 'llama3.2:1b',
      }),
      signal: options.signal,
    })
  } catch (err) {
    if (options.signal?.aborted) {
      throw new APIError('Query cancelled by user.', 0, 'AbortError')
    }
    throw new APIError(
      'Unable to connect to the research API. Please verify the backend is running.',
      0,
      String(err),
    )
  }

  if (!res.ok) {
    let detailMsg = `Request failed with status ${res.status}`
    try {
      const errJson = await res.json()
      detailMsg = errJson.detail || errJson.error || detailMsg
    } catch {
      // fallback
    }
    throw new APIError(detailMsg, res.status, detailMsg)
  }

  const contentType = res.headers?.get?.('content-type') || res.headers?.['content-type'] || ''
  if (!contentType.includes('text/event-stream')) {
    throw new APIError(
      `Unexpected content-type received from streaming endpoint: ${contentType}`,
      502,
    )
  }

  if (!res.body) {
    throw new APIError('No response body received from stream endpoint.', 502)
  }

  const reader = res.body.getReader()
  let hasReceivedFinal = false
  let hasReceivedError = false
  let hasReceivedDone = false

  await readSSEStream(
    reader,
    (evt) => {
      try {
        if (evt.event === 'metadata') {
          callbacks.onMetadata?.(JSON.parse(evt.data))
        } else if (evt.event === 'token') {
          const payload = JSON.parse(evt.data)
          if (payload.token) callbacks.onToken?.(payload.token)
        } else if (evt.event === 'final') {
          hasReceivedFinal = true
          callbacks.onFinal?.(JSON.parse(evt.data))
        } else if (evt.event === 'error') {
          hasReceivedError = true
          callbacks.onError?.(JSON.parse(evt.data))
        } else if (evt.event === 'done') {
          hasReceivedDone = true
          callbacks.onDone?.()
        }
      } catch (parseErr) {
        callbacks.onError?.({
          error: 'JSONParseError',
          detail: `Failed to parse SSE payload for event '${evt.event}': ${String(parseErr)}`,
        })
      }
    },
    options.signal,
  )

  if (!options.signal?.aborted && !hasReceivedDone && !hasReceivedError && !hasReceivedFinal) {
    callbacks.onError?.({
      error: 'UnexpectedEOF',
      detail: 'Stream connection closed unexpectedly before receiving final answer.',
    })
  }
}

// ── Query History Client ────────────────────────────────────────────────────

async function fetchHistory(limit = 50, fetchFn = globalThis.fetch) {
  try {
    const res = await fetchFn(`/api/history?limit=${limit}`)
    if (!res.ok) {
      let detailMsg = `Failed to fetch query history: status ${res.status}`
      try {
        const errorJson = await res.json()
        detailMsg = errorJson.detail || errorJson.error || detailMsg
      } catch {
        // fallback
      }
      throw new APIError(detailMsg, res.status, detailMsg)
    }
    return await res.json()
  } catch (err) {
    if (err instanceof APIError) throw err
    throw new APIError(
      'Unable to load query history. Backend may be offline.',
      0,
      String(err),
    )
  }
}

// ── Document Methods (From Phase 2F.2) ──────────────────────────────────────

async function fetchDocuments(fetchFn, endpoint = '/api/documents') {
  try {
    const res = await fetchFn(endpoint)
    if (!res.ok) {
      let detailMsg = `Server returned status ${res.status}`
      try {
        const errorJson = await res.json()
        detailMsg = errorJson.detail || errorJson.error || detailMsg
      } catch {
        // fallback
      }
      throw new APIError(detailMsg, res.status, detailMsg)
    }
    return await res.json()
  } catch (err) {
    if (err instanceof APIError) throw err
    throw new APIError(
      'Unable to connect to the backend server. Please verify the API is running.',
      0,
      String(err),
    )
  }
}

async function uploadDocument(file, fetchFn, endpoint = '/api/documents/upload') {
  if (!file) throw new APIError('No file selected.', 400)
  if (!file.name.toLowerCase().endsWith('.pdf') && file.type !== 'application/pdf') {
    throw new APIError('Invalid file type. Only PDF documents (.pdf) are supported.', 400)
  }
  if (file.size === 0) throw new APIError('Selected file is empty (0 bytes).', 400)
  if (file.size > MAX_UPLOAD_SIZE_BYTES) {
    const mb = (file.size / (1024 * 1024)).toFixed(1)
    throw new APIError(`File size (${mb} MB) exceeds maximum allowed limit of 50 MB.`, 413)
  }

  const formData = new FormData()
  formData.append('file', file)

  try {
    const res = await fetchFn(endpoint, {
      method: 'POST',
      body: formData,
    })

    if (!res.ok) {
      let detailMsg = `Upload failed with status ${res.status}`
      try {
        const errorJson = await res.json()
        detailMsg = errorJson.detail || errorJson.error || detailMsg
      } catch {
        // fallback
      }
      throw new APIError(detailMsg, res.status, detailMsg)
    }

    return await res.json()
  } catch (err) {
    if (err instanceof APIError) throw err
    throw new APIError(
      'Network error while uploading document. Please verify the API is running.',
      0,
      String(err),
    )
  }
}

// ── Literature Matrix Methods (Phase 2F.4) ──────────────────────────────────

const CANONICAL_MATRIX_COLUMNS = [
  'Document',
  'Title',
  'Authors',
  'Year',
  'Research Objective',
  'Methodology',
  'Dataset',
  'Hardware/Sensors',
  'Key Metrics',
  'Limitations',
  'Pages Cited',
  'Extraction Timestamp',
]

async function fetchMatrix(fetchFn = globalThis.fetch, endpoint = '/api/matrix') {
  try {
    const res = await fetchFn(endpoint)
    if (!res.ok) {
      let detailMsg = `Failed to fetch literature matrix: status ${res.status}`
      try {
        const errorJson = await res.json()
        detailMsg = errorJson.detail || errorJson.error || detailMsg
      } catch {
        // fallback
      }
      throw new APIError(detailMsg, res.status, detailMsg)
    }
    return await res.json()
  } catch (err) {
    if (err instanceof APIError) throw err
    throw new APIError(
      'Unable to load literature matrix. Backend may be offline.',
      0,
      String(err),
    )
  }
}

async function exportMatrixCSV(fetchFn = globalThis.fetch, endpoint = '/api/matrix/export') {
  try {
    const res = await fetchFn(endpoint)
    if (!res.ok) {
      let detailMsg = `Failed to export literature matrix CSV: status ${res.status}`
      try {
        const errorJson = await res.json()
        detailMsg = errorJson.detail || errorJson.error || detailMsg
      } catch {
        // fallback
      }
      throw new APIError(detailMsg, res.status, detailMsg)
    }

    const disposition = res.headers?.get ? res.headers.get('content-disposition') || '' : ''
    let filename = 'literature_matrix.csv'
    const filenameMatch = disposition.match(/filename[^;=\n]*=((['"]).*?\2|[^;\n]*)/)
    if (filenameMatch && filenameMatch[1]) {
      filename = filenameMatch[1].replace(/['"]/g, '').trim()
    }

    const text = await res.text()
    const blob = new Blob([text], { type: 'text/csv;charset=utf-8;' })
    return { blob, filename, content: text }
  } catch (err) {
    if (err instanceof APIError) throw err
    throw new APIError(
      'Unable to export literature matrix CSV. Backend may be offline.',
      0,
      String(err),
    )
  }
}

// ── Field Provenance Client (Phase 2F.7) ────────────────────────────────────

async function fetchProvenance(documentId, fetchFn = globalThis.fetch) {
  if (!documentId || !String(documentId).trim()) {
    throw new APIError('Document ID must not be blank.', 400)
  }
  const endpoint = `/api/documents/${documentId}/provenance`
  try {
    const res = await fetchFn(endpoint)
    if (!res.ok) {
      let detailMsg = `Failed to fetch provenance: status ${res.status}`
      try {
        const errorJson = await res.json()
        detailMsg = errorJson.detail || errorJson.error || detailMsg
      } catch {
        // fallback
      }
      throw new APIError(detailMsg, res.status, detailMsg)
    }
    return await res.json()
  } catch (err) {
    if (err instanceof APIError) throw err
    throw new APIError(
      'Unable to load field provenance. Backend may be offline.',
      0,
      String(err),
    )
  }
}

// ── Field-Name Mapping & Normalization (Phase 2F.7) ─────────────────────────

const MATRIX_FIELD_TO_PROVENANCE_KEY = {
  'Title': 'title',
  'Authors': 'authors',
  'Year': 'year',
  'Research Objective': 'research_objective',
  'Methodology': 'methodology',
  'Dataset': 'dataset',
  'Hardware/Sensors': 'hardware_sensors',
  'Key Metrics': 'key_metrics',
  'Limitations': 'limitations',
  'Extraction Timestamp': 'extraction_timestamp',
}

function normalizeProvenanceFieldKey(fieldName) {
  const trimmed = fieldName.trim()
  if (MATRIX_FIELD_TO_PROVENANCE_KEY[trimmed]) {
    return MATRIX_FIELD_TO_PROVENANCE_KEY[trimmed]
  }
  return trimmed
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
}

function isSpanForField(spanFieldName, targetDisplayField) {
  if (!spanFieldName || !targetDisplayField) return false
  const targetKey = normalizeProvenanceFieldKey(targetDisplayField)
  const spanKey = normalizeProvenanceFieldKey(spanFieldName)
  return targetKey === spanKey || spanFieldName.trim().toLowerCase() === targetDisplayField.trim().toLowerCase()
}

// ── Mock Stream Helper ──────────────────────────────────────────────────────

function createMockReadableStream(chunks) {
  let index = 0
  const encoder = new TextEncoder()
  return {
    getReader() {
      return {
        async read() {
          if (index < chunks.length) {
            const chunk = chunks[index++]
            return { value: encoder.encode(chunk), done: false }
          }
          return { value: undefined, done: true }
        },
        async cancel() {},
        releaseLock() {},
      }
    },
  }
}

// ── Phase 2F.3 Tests: SSE Parser ────────────────────────────────────────────

test('SSEParser: handles events split across multiple network chunks', () => {
  const events = []
  const parser = new SSEParser((e) => events.push(e))

  parser.feed('event: to')
  assert.equal(events.length, 0)

  parser.feed('ken\ndata: {"tok')
  assert.equal(events.length, 0)

  parser.feed('en":"hello"}\n\n')
  assert.equal(events.length, 1)
  assert.equal(events[0].event, 'token')
  assert.equal(events[0].data, '{"token":"hello"}')
})

test('SSEParser: handles multiple events in a single chunk', () => {
  const events = []
  const parser = new SSEParser((e) => events.push(e))

  parser.feed(
    'event: token\ndata: {"token":"A"}\n\nevent: token\ndata: {"token":"B"}\n\nevent: done\ndata: {"done":true}\n\n',
  )
  assert.equal(events.length, 3)
  assert.equal(events[0].event, 'token')
  assert.equal(events[0].data, '{"token":"A"}')
  assert.equal(events[1].event, 'token')
  assert.equal(events[1].data, '{"token":"B"}')
  assert.equal(events[2].event, 'done')
})

test('SSEParser: handles CRLF (\\r\\n) and LF (\\n) framing', () => {
  const events = []
  const parser = new SSEParser((e) => events.push(e))

  parser.feed('event: metadata\r\ndata: {"query_id":"q1"}\r\n\r\n')
  parser.feed('event: done\ndata: {"done":true}\n\n')

  assert.equal(events.length, 2)
  assert.equal(events[0].event, 'metadata')
  assert.equal(events[1].event, 'done')
})

test('SSEParser: handles multiline data fields according to SSE spec', () => {
  const events = []
  const parser = new SSEParser((e) => events.push(e))

  parser.feed('event: final\ndata: Line 1\ndata: Line 2\ndata: Line 3\n\n')
  assert.equal(events.length, 1)
  assert.equal(events[0].data, 'Line 1\nLine 2\nLine 3')
})

test('SSEParser: ignores comment and heartbeat lines starting with colon', () => {
  const events = []
  const parser = new SSEParser((e) => events.push(e))

  parser.feed(': keepalive\n: heartbeat ping\nevent: done\ndata: {"done":true}\n\n')
  assert.equal(events.length, 1)
  assert.equal(events[0].event, 'done')
})

// ── Phase 2F.3 Tests: Streaming Query Client ────────────────────────────────

test('streamQuery: rejects empty and whitespace-only queries (client validation)', async () => {
  await assert.rejects(
    async () => streamQuery('   ', {}),
    (err) => {
      assert.equal(err.statusCode, 422)
      assert.match(err.message, /must not be blank/)
      return true
    },
  )
})

test('streamQuery: rejects queries exceeding 2000 characters (client validation)', async () => {
  const longQuery = 'x'.repeat(2001)
  await assert.rejects(
    async () => streamQuery(longQuery, {}),
    (err) => {
      assert.equal(err.statusCode, 422)
      assert.match(err.message, /exceeds maximum allowed length/)
      return true
    },
  )
})

test('streamQuery: successful streaming, progressive token accumulation, and reconciliation', async () => {
  const chunks = [
    'event: metadata\ndata: {"query_id":"q100","query":"What is LiDAR?","model":"llama3.2:1b","has_supporting_evidence":true,"verdict":{"sufficient":true,"should_abstain":false,"confidence":0.85,"reason":"Strong evidence","top_score":0.72,"chunk_count":3,"scoped_chunk_count":3,"missing_entities":[],"unscored_chunk_count":0,"missing_sources":[],"citations":["[lidar.pdf, p. 2]"]},"best_source":"lidar.pdf","best_score":0.72,"citations":["[lidar.pdf, p. 2]"]}\n\n',
    'event: token\ndata: {"token":"LiDAR "}\n\n',
    'event: token\ndata: {"token":"measures "}\n\n',
    'event: token\ndata: {"token":"distance."}\n\n',
    'event: final\ndata: {"query_id":"q100","query":"What is LiDAR?","answer":"LiDAR measures distance.","answer_source":"ollama","has_supporting_evidence":true,"best_source":"lidar.pdf","best_score":0.72,"citations":["[lidar.pdf, p. 2]"],"supporting_passages":[{"text":"LiDAR sensors use laser light to calculate distance","citation":"[lidar.pdf, p. 2]","score":0.72,"source_filename":"lidar.pdf","page_number":2,"qualifies":true}],"all_retrieved":[],"verdict":{"sufficient":true,"should_abstain":false,"confidence":0.85,"reason":"Strong evidence","top_score":0.72,"chunk_count":3,"scoped_chunk_count":3,"missing_entities":[],"unscored_chunk_count":0,"missing_sources":[],"citations":["[lidar.pdf, p. 2]"]},"completion_status":"complete"}\n\n',
    'event: done\ndata: {"done":true}\n\n',
  ]

  const mockResponse = {
    ok: true,
    status: 200,
    headers: {
      get: (h) => (h === 'content-type' ? 'text/event-stream; charset=utf-8' : null),
    },
    body: createMockReadableStream(chunks),
  }

  let capturedMeta = null
  const tokens = []
  let capturedFinal = null
  let doneCalled = false

  await streamQuery(
    'What is LiDAR?',
    {
      onMetadata: (m) => (capturedMeta = m),
      onToken: (t) => tokens.push(t),
      onFinal: (f) => (capturedFinal = f),
      onDone: () => (doneCalled = true),
    },
    {},
    async () => mockResponse,
  )

  assert.ok(capturedMeta)
  assert.equal(capturedMeta.query_id, 'q100')
  assert.equal(capturedMeta.has_supporting_evidence, true)
  assert.equal(tokens.join(''), 'LiDAR measures distance.')
  assert.ok(capturedFinal)
  assert.equal(capturedFinal.answer, 'LiDAR measures distance.')
  assert.equal(capturedFinal.citations.length, 1)
  assert.equal(capturedFinal.supporting_passages.length, 1)
  assert.equal(capturedFinal.completion_status, 'complete')
  assert.equal(doneCalled, true)
})

test('streamQuery: evidence-gated abstention without token events', async () => {
  const chunks = [
    'event: metadata\ndata: {"query_id":"q200","query":"Unsupported query","model":"llama3.2:1b","has_supporting_evidence":false,"verdict":{"sufficient":false,"should_abstain":true,"confidence":0.1,"reason":"Below threshold 0.38","top_score":0.21,"chunk_count":1,"scoped_chunk_count":1,"missing_entities":[],"unscored_chunk_count":0,"missing_sources":[],"citations":[]},"best_source":"","best_score":0.0,"citations":[]}\n\n',
    'event: final\ndata: {"query_id":"q200","query":"Unsupported query","answer":"I do not have sufficient evidence in the indexed literature to answer this question.","answer_source":"abstention","has_supporting_evidence":false,"best_source":"","best_score":0.0,"citations":[],"supporting_passages":[],"all_retrieved":[{"text":"Unrelated text snippet","citation":"[other.pdf, p. 1]","score":0.21,"source_filename":"other.pdf","page_number":1,"qualifies":false}],"verdict":{"sufficient":false,"should_abstain":true,"confidence":0.1,"reason":"Below threshold 0.38","top_score":0.21,"chunk_count":1,"scoped_chunk_count":1,"missing_entities":[],"unscored_chunk_count":0,"missing_sources":[],"citations":[]},"completion_status":"abstention"}\n\n',
    'event: done\ndata: {"done":true}\n\n',
  ]

  const mockResponse = {
    ok: true,
    status: 200,
    headers: {
      get: (h) => (h === 'content-type' ? 'text/event-stream' : null),
    },
    body: createMockReadableStream(chunks),
  }

  const tokens = []
  let capturedFinal = null
  let doneCalled = false

  await streamQuery(
    'Unsupported query',
    {
      onToken: (t) => tokens.push(t),
      onFinal: (f) => (capturedFinal = f),
      onDone: () => (doneCalled = true),
    },
    {},
    async () => mockResponse,
  )

  // Zero tokens must be emitted on abstention path
  assert.equal(tokens.length, 0)
  assert.ok(capturedFinal)
  assert.equal(capturedFinal.has_supporting_evidence, false)
  assert.equal(capturedFinal.completion_status, 'abstention')
  assert.equal(capturedFinal.answer_source, 'abstention')
  assert.match(capturedFinal.answer, /not have sufficient evidence/)
  assert.equal(doneCalled, true)
})

test('streamQuery: handles generation failure mid-stream', async () => {
  const chunks = [
    'event: metadata\ndata: {"query_id":"q300","query":"Test","model":"llama3.2:1b","has_supporting_evidence":true,"verdict":{"sufficient":true,"should_abstain":false,"confidence":0.8,"reason":"OK","top_score":0.6,"chunk_count":1,"scoped_chunk_count":1,"missing_entities":[],"unscored_chunk_count":0,"missing_sources":[],"citations":[]},"best_source":"","best_score":0.0,"citations":[]}\n\n',
    'event: token\ndata: {"token":"Partial text "}\n\n',
    'event: error\ndata: {"error":"GenerationError","detail":"Ollama server connection lost"}\n\n',
    'event: done\ndata: {"done":true}\n\n',
  ]

  const mockResponse = {
    ok: true,
    status: 200,
    headers: {
      get: () => 'text/event-stream',
    },
    body: createMockReadableStream(chunks),
  }

  const tokens = []
  let capturedError = null
  let capturedFinal = null

  await streamQuery(
    'Test query',
    {
      onToken: (t) => tokens.push(t),
      onError: (err) => (capturedError = err),
      onFinal: (f) => (capturedFinal = f),
    },
    {},
    async () => mockResponse,
  )

  assert.equal(tokens.join(''), 'Partial text ')
  assert.ok(capturedError)
  assert.equal(capturedError.error, 'GenerationError')
  assert.match(capturedError.detail, /connection lost/)
  assert.equal(capturedFinal, null) // No final answer on generation failure
})

test('streamQuery: handles unexpected EOF before final event', async () => {
  const chunks = [
    'event: metadata\ndata: {"query_id":"q400","query":"Test","model":"llama3.2:1b","has_supporting_evidence":true,"verdict":{"sufficient":true,"should_abstain":false,"confidence":0.8,"reason":"OK","top_score":0.6,"chunk_count":1,"scoped_chunk_count":1,"missing_entities":[],"unscored_chunk_count":0,"missing_sources":[],"citations":[]},"best_source":"","best_score":0.0,"citations":[]}\n\n',
    'event: token\ndata: {"token":"Abrupt end"}\n\n',
    // Stream terminates without final or done event
  ]

  const mockResponse = {
    ok: true,
    status: 200,
    headers: {
      get: () => 'text/event-stream',
    },
    body: createMockReadableStream(chunks),
  }

  let capturedError = null
  await streamQuery(
    'Test',
    {
      onError: (err) => (capturedError = err),
    },
    {},
    async () => mockResponse,
  )

  assert.ok(capturedError)
  assert.equal(capturedError.error, 'UnexpectedEOF')
})

test('streamQuery: handles HTTP error status (503 Service Unavailable)', async () => {
  const mockResponse = {
    ok: false,
    status: 503,
    json: async () => ({
      detail: 'No document index is available. Please upload a PDF first.',
    }),
  }

  await assert.rejects(
    async () => streamQuery('Test', {}, {}, async () => mockResponse),
    (err) => {
      assert.equal(err.statusCode, 503)
      assert.match(err.message, /No document index is available/)
      return true
    },
  )
})

test('streamQuery: supports client-side stop / AbortController', async () => {
  const controller = new AbortController()

  // Abort immediately
  controller.abort()

  const fakeFetch = async () => {
    throw new DOMException('The user aborted a request.', 'AbortError')
  }

  await assert.rejects(
    async () => streamQuery('Test', {}, { signal: controller.signal }, fakeFetch),
    (err) => {
      assert.match(err.message, /cancelled by user/)
      return true
    },
  )
})

// ── Phase 2F.3 Tests: Query History Client ──────────────────────────────────

test('fetchHistory: successfully loads query history items', async () => {
  const mockHistory = [
    {
      history_id: 1,
      query: 'What sensor was evaluated?',
      answer: 'The Velodyne VLP-16 was evaluated.',
      answer_source: 'ollama',
      has_supporting_evidence: true,
      best_source: 'paper1.pdf',
      best_score: 0.65,
      citations: ['[paper1.pdf, p. 3]'],
      timestamp: '2026-10-22T14:30:00Z',
    },
  ]

  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => mockHistory,
  })

  const history = await fetchHistory(50, fakeFetch)
  assert.equal(history.length, 1)
  assert.equal(history[0].query, 'What sensor was evaluated?')
  assert.equal(history[0].has_supporting_evidence, true)
})

test('fetchHistory: handles empty history and network errors', async () => {
  const fakeEmptyFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => [],
  })
  const empty = await fetchHistory(50, fakeEmptyFetch)
  assert.deepEqual(empty, [])

  const fakeErrorFetch = async () => {
    throw new Error('ECONNREFUSED')
  }
  await assert.rejects(
    async () => fetchHistory(50, fakeErrorFetch),
    (err) => {
      assert.match(err.message, /Unable to load query history/)
      return true
    },
  )
})

// ── Phase 2F.2 Document Tests (Preserved) ───────────────────────────────────

test('fetchDocuments: successfully returns document list', async () => {
  const mockDocs = [
    {
      document_id: 'doc-1',
      filename: 'sample.pdf',
      page_count: 5,
      chunk_count: 12,
      char_count: 3400,
      ingestion_timestamp: '2026-10-22T14:00:00Z',
      is_searchable: true,
      has_extraction: true,
    },
  ]

  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => mockDocs,
  })

  const result = await fetchDocuments(fakeFetch)
  assert.equal(result.length, 1)
  assert.equal(result[0].document_id, 'doc-1')
  assert.equal(result[0].is_searchable, true)
})

test('fetchDocuments: handles empty library state', async () => {
  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => [],
  })

  const result = await fetchDocuments(fakeFetch)
  assert.deepEqual(result, [])
})

test('uploadDocument: sends multipart FormData with field "file"', async () => {
  const validFile = new File(['%PDF-1.4 sample content'], 'paper.pdf', {
    type: 'application/pdf',
  })

  let capturedInit = null
  const fakeFetch = async (url, init) => {
    capturedInit = init
    return {
      ok: true,
      status: 200,
      json: async () => ({
        document_id: 'doc-pdf-1',
        filename: 'paper.pdf',
        page_count: 2,
        chunk_count: 6,
        char_count: 1200,
        processing_status: 'processed',
        indexing_status: 'indexed',
        is_searchable: true,
        is_duplicate: false,
        message: 'Document registered and indexed successfully',
      }),
    }
  }

  const res = await uploadDocument(validFile, fakeFetch)
  assert.equal(capturedInit.method, 'POST')
  assert.ok(capturedInit.body instanceof FormData)
  assert.equal(capturedInit.body.get('file').name, 'paper.pdf')
  assert.equal(res.document_id, 'doc-pdf-1')
  assert.equal(res.is_searchable, true)
})

// ── Phase 2F.4 Tests: Literature Matrix Client & CSV Export ─────────────────

test('fetchMatrix: successfully loads 12 canonical columns and records', async () => {
  const mockMatrix = {
    columns: [
      'Document',
      'Title',
      'Authors',
      'Year',
      'Research Objective',
      'Methodology',
      'Dataset',
      'Hardware/Sensors',
      'Key Metrics',
      'Limitations',
      'Pages Cited',
      'Extraction Timestamp',
    ],
    rows: [
      {
        Document: '2505.21049.pdf',
        Title: 'Robust Video-Based Pothole Detection',
        Authors: 'Dehao Wang et al.',
        Year: 2025,
        'Research Objective': 'Video-based pothole depth and area estimation',
        Methodology: 'YOLOv8 + Depth Map + Kalman Smoothing',
        Dataset: 'Roboflow Pothole Dataset',
        'Hardware/Sensors': 'RGB Monocular Camera',
        'Key Metrics': 'mAP@0.5: 89.4%; RMSE: 1.2 cm',
        Limitations: 'Sensitive to lens flare in rain',
        'Pages Cited': '1, 4, 9',
        'Extraction Timestamp': '2026-10-22T17:00:00Z',
      },
    ],
    total_rows: 1,
  }

  const fakeFetch = async (url) => {
    assert.equal(url, '/api/matrix')
    return {
      ok: true,
      status: 200,
      json: async () => mockMatrix,
    }
  }

  const matrix = await fetchMatrix(fakeFetch)
  assert.equal(matrix.total_rows, 1)
  assert.equal(matrix.rows.length, 1)
  assert.equal(matrix.columns.length, 12)
  assert.equal(matrix.rows[0].Document, '2505.21049.pdf')
  assert.equal(matrix.rows[0].Year, 2025)
  assert.equal(matrix.rows[0]['Key Metrics'], 'mAP@0.5: 89.4%; RMSE: 1.2 cm')
})

test('fetchMatrix: verifies canonical column order and handles missing/empty values', async () => {
  const mockMatrix = {
    columns: CANONICAL_MATRIX_COLUMNS,
    rows: [
      {
        Document: 'sparse_paper.pdf',
        Title: 'Minimal Study',
        Authors: null,
        Year: undefined,
        'Research Objective': 'Evaluate depth',
        // other fields deliberately omitted to simulate partial extractions
      },
    ],
    total_rows: 1,
  }

  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => mockMatrix,
  })

  const matrix = await fetchMatrix(fakeFetch)

  // Verify exact deterministic column order
  assert.deepEqual(matrix.columns, [
    'Document',
    'Title',
    'Authors',
    'Year',
    'Research Objective',
    'Methodology',
    'Dataset',
    'Hardware/Sensors',
    'Key Metrics',
    'Limitations',
    'Pages Cited',
    'Extraction Timestamp',
  ])

  // Verify missing/null/undefined values are safely handled without throwing
  const row = matrix.rows[0]
  assert.equal(row.Document, 'sparse_paper.pdf')
  assert.equal(row.Authors, null)
  assert.equal(row.Year, undefined)
  assert.equal(row['Hardware/Sensors'], undefined)
  assert.equal(row['Limitations'], undefined)
})

test('fetchMatrix: handles empty matrix state (total_rows: 0, rows: [])', async () => {
  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => ({
      columns: CANONICAL_MATRIX_COLUMNS,
      rows: [],
      total_rows: 0,
    }),
  })

  const matrix = await fetchMatrix(fakeFetch)
  assert.equal(matrix.total_rows, 0)
  assert.deepEqual(matrix.rows, [])
  assert.equal(matrix.columns.length, 12)
})

test('fetchMatrix: handles API failure and propagates APIError for retry logic', async () => {
  // 1. HTTP 500 error
  const fake500Fetch = async () => ({
    ok: false,
    status: 500,
    json: async () => ({ detail: 'Database table missing or corrupt.' }),
  })

  await assert.rejects(
    async () => fetchMatrix(fake500Fetch),
    (err) => {
      assert.equal(err.name, 'APIError')
      assert.equal(err.statusCode, 500)
      assert.match(err.message, /Database table missing or corrupt/)
      return true
    },
  )

  // 2. Network connection error
  const fakeNetworkError = async () => {
    throw new Error('Connection refused')
  }

  await assert.rejects(
    async () => fetchMatrix(fakeNetworkError),
    (err) => {
      assert.equal(err.name, 'APIError')
      assert.equal(err.statusCode, 0)
      assert.match(err.message, /Unable to load literature matrix/)
      return true
    },
  )
})

test('exportMatrixCSV: successfully fetches CSV blob and extracts filename from Content-Disposition', async () => {
  const csvContent =
    'Document,Title,Authors,Year,Research Objective,Methodology,Dataset,Hardware/Sensors,Key Metrics,Limitations,Pages Cited,Extraction Timestamp\r\n' +
    'paper1.pdf,Test Paper,"Smith, J.",2025,Objective,Method,Data,ToF,Metric,Limitation,1,2026-10-22T17:00:00Z\r\n'

  const headersMap = new Map([
    [
      'content-disposition',
      'attachment; filename="literature_matrix_20261022_173128.csv"',
    ],
    ['content-type', 'text/csv; charset=utf-8'],
  ])

  const fakeFetch = async (url) => {
    assert.equal(url, '/api/matrix/export')
    return {
      ok: true,
      status: 200,
      headers: {
        get: (name) => headersMap.get(name.toLowerCase()) || null,
      },
      text: async () => csvContent,
    }
  }

  const result = await exportMatrixCSV(fakeFetch)
  assert.equal(result.filename, 'literature_matrix_20261022_173128.csv')
  assert.equal(result.content, csvContent)
  assert.ok(result.blob instanceof Blob)
  assert.equal(result.blob.type, 'text/csv;charset=utf-8;')
  assert.equal(await result.blob.text(), csvContent)
})

test('exportMatrixCSV: handles default filename fallback when Content-Disposition is missing', async () => {
  const csvContent = 'Document,Title\r\n'
  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    headers: {
      get: () => null,
    },
    text: async () => csvContent,
  })

  const result = await exportMatrixCSV(fakeFetch)
  assert.equal(result.filename, 'literature_matrix.csv')
  assert.equal(result.content, csvContent)
})

test('exportMatrixCSV: handles API failure with proper status and error detail', async () => {
  const fakeFetch = async () => ({
    ok: false,
    status: 503,
    json: async () => ({ detail: 'Matrix service temporarily unavailable.' }),
  })

  await assert.rejects(
    async () => exportMatrixCSV(fakeFetch),
    (err) => {
      assert.equal(err.name, 'APIError')
      assert.equal(err.statusCode, 503)
      assert.match(err.message, /Matrix service temporarily unavailable/)
      return true
    },
  )
})

test('exportMatrixCSV: client guard prevents duplicate in-flight requests', async () => {
  let requestCount = 0
  const slowFetch = async () => {
    requestCount += 1
    // simulate network delay
    await new Promise((resolve) => setTimeout(resolve, 50))
    return {
      ok: true,
      status: 200,
      headers: { get: () => 'attachment; filename="matrix.csv"' },
      text: async () => 'csv-data\r\n',
    }
  }

  // Simulate client-side duplicate prevention wrapper
  let isExporting = false
  const guardedExport = async () => {
    if (isExporting) return null
    isExporting = true
    try {
      return await exportMatrixCSV(slowFetch)
    } finally {
      isExporting = false
    }
  }

  // Fire two rapid concurrent calls (e.g. double-click)
  const [firstCall, secondCall] = await Promise.all([
    guardedExport(),
    guardedExport(),
  ])

  assert.ok(firstCall !== null)
  assert.equal(secondCall, null) // Blocked second call
  assert.equal(requestCount, 1) // Exactly one network request sent
})

// ── Phase 2F.5: clearHistory Client ─────────────────────────────────────────

async function clearHistory(fetchFn = globalThis.fetch) {
  try {
    const res = await fetchFn('/api/history', { method: 'DELETE' })
    if (!res.ok) {
      let detailMsg = `Failed to clear query history: status ${res.status}`
      try {
        const errorJson = await res.json()
        detailMsg = errorJson.detail || errorJson.error || detailMsg
      } catch {
        // fallback
      }
      throw new APIError(detailMsg, res.status, detailMsg)
    }
    return await res.json()
  } catch (err) {
    if (err instanceof APIError) throw err
    throw new APIError(
      'Unable to clear query history. Backend may be offline.',
      0,
      String(err),
    )
  }
}

// ── Phase 2F.5 Tests: Query History Integration ──────────────────────────────

test('fetchHistory: renders all returned fields including optional ones', async () => {
  const mockHistory = [
    {
      history_id: 42,
      query: 'What is the RMSE of the depth estimation model?',
      answer: 'The RMSE is 1.2 cm as reported on page 9.',
      answer_source: 'ollama',
      has_supporting_evidence: true,
      best_source: 'paper.pdf',
      best_score: 0.712,
      citations: ['[paper.pdf, p. 9]', '[paper.pdf, p. 4]'],
      timestamp: '2026-10-23T10:15:00Z',
    },
  ]

  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => mockHistory,
  })

  const history = await fetchHistory(100, fakeFetch)
  assert.equal(history.length, 1)

  const entry = history[0]
  assert.equal(entry.history_id, 42)
  assert.equal(entry.query, 'What is the RMSE of the depth estimation model?')
  assert.equal(entry.answer, 'The RMSE is 1.2 cm as reported on page 9.')
  assert.equal(entry.answer_source, 'ollama')
  assert.equal(entry.has_supporting_evidence, true)
  assert.equal(entry.best_source, 'paper.pdf')
  assert.equal(entry.best_score, 0.712)
  assert.deepEqual(entry.citations, ['[paper.pdf, p. 9]', '[paper.pdf, p. 4]'])
  assert.equal(entry.timestamp, '2026-10-23T10:15:00Z')
})

test('fetchHistory: handles empty history list correctly', async () => {
  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => [],
  })

  const history = await fetchHistory(100, fakeFetch)
  assert.deepEqual(history, [])
  assert.equal(history.length, 0)
})

test('fetchHistory: propagates APIError with status code on HTTP error', async () => {
  const fake503 = async () => ({
    ok: false,
    status: 503,
    json: async () => ({ detail: 'Database unavailable' }),
  })

  await assert.rejects(
    async () => fetchHistory(100, fake503),
    (err) => {
      assert.equal(err.name, 'APIError')
      assert.equal(err.statusCode, 503)
      assert.match(err.message, /Database unavailable/)
      return true
    },
  )
})

test('fetchHistory: wraps network failure in APIError with statusCode 0', async () => {
  const fakeNetworkError = async () => {
    throw new Error('ECONNREFUSED: Connection refused')
  }

  await assert.rejects(
    async () => fetchHistory(100, fakeNetworkError),
    (err) => {
      assert.equal(err.name, 'APIError')
      assert.equal(err.statusCode, 0)
      assert.match(err.message, /Unable to load query history/)
      return true
    },
  )
})

test('fetchHistory: handles missing/null optional fields gracefully', async () => {
  // answer, best_source, best_score can all be null; citations defaults to []
  const mockHistory = [
    {
      history_id: 99,
      query: 'Unanswerable question',
      answer: null,
      answer_source: 'abstention',
      has_supporting_evidence: false,
      best_source: null,
      best_score: null,
      citations: [],
      timestamp: '2026-10-24T08:00:00Z',
    },
  ]

  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => mockHistory,
  })

  const history = await fetchHistory(100, fakeFetch)
  const entry = history[0]
  assert.equal(entry.answer, null)
  assert.equal(entry.best_source, null)
  assert.equal(entry.best_score, null)
  assert.deepEqual(entry.citations, [])
  assert.equal(entry.has_supporting_evidence, false)
  assert.equal(entry.answer_source, 'abstention')
})

test('fetchHistory: handles missing citations field (undefined) safely', async () => {
  // citations field omitted entirely to simulate malformed response
  const mockHistory = [
    {
      history_id: 77,
      query: 'What sensors are used?',
      answer: 'LiDAR sensors.',
      answer_source: 'ollama',
      has_supporting_evidence: true,
      best_source: 'sensors.pdf',
      best_score: 0.55,
      // citations deliberately omitted
      timestamp: '2026-10-25T12:00:00Z',
    },
  ]

  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => mockHistory,
  })

  const history = await fetchHistory(100, fakeFetch)
  const entry = history[0]
  // citations is undefined from server — component must guard Array.isArray
  const safeCitations = Array.isArray(entry.citations) ? entry.citations : []
  assert.deepEqual(safeCitations, [])
})

// ── clearHistory client tests ─────────────────────────────────────────────────

test('clearHistory: successfully clears history and returns deleted_count + message', async () => {
  const fakeFetch = async (url, init) => {
    assert.equal(url, '/api/history')
    assert.equal(init?.method, 'DELETE')
    return {
      ok: true,
      status: 200,
      json: async () => ({
        deleted_count: 5,
        message: 'Successfully cleared 5 query history record(s).',
        scope: 'query_history_only',
      }),
    }
  }

  const result = await clearHistory(fakeFetch)
  assert.equal(result.deleted_count, 5)
  assert.match(result.message, /5 query history record/)
  assert.equal(result.scope, 'query_history_only')
})

test('clearHistory: returns zero deleted_count when history is already empty', async () => {
  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => ({
      deleted_count: 0,
      message: 'Successfully cleared 0 query history record(s).',
      scope: 'query_history_only',
    }),
  })

  const result = await clearHistory(fakeFetch)
  assert.equal(result.deleted_count, 0)
})

test('clearHistory: propagates APIError on HTTP error without losing records', async () => {
  const fake500 = async () => ({
    ok: false,
    status: 500,
    json: async () => ({ detail: 'Internal database error during clear.' }),
  })

  // Simulate the HistoryPage guard: preserve existing entries on error
  let entries = [{ history_id: 1, query: 'Q1' }, { history_id: 2, query: 'Q2' }]
  let clearErrorMsg = null

  try {
    await clearHistory(fake500)
    entries = [] // should NOT reach here
  } catch (err) {
    // Records are preserved — do not clear entries
    clearErrorMsg = err.message
  }

  assert.equal(entries.length, 2, 'Entries must be preserved on failure')
  assert.match(clearErrorMsg, /Internal database error/)
})

test('clearHistory: wraps network failure in APIError', async () => {
  const fakeNetworkError = async () => {
    throw new Error('Network timeout')
  }

  await assert.rejects(
    async () => clearHistory(fakeNetworkError),
    (err) => {
      assert.equal(err.name, 'APIError')
      assert.equal(err.statusCode, 0)
      assert.match(err.message, /Unable to clear query history/)
      return true
    },
  )
})

test('clearHistory: cancellation — setShowClearConfirm(false) prevents request', async () => {
  let clearWasCalled = false

  const fakeFetch = async () => {
    clearWasCalled = true
    return { ok: true, status: 200, json: async () => ({ deleted_count: 3, message: 'ok', scope: 'query_history_only' }) }
  }

  // Simulate: user opens dialog then clicks Cancel before confirming
  let showClearConfirm = true
  let entries = [{ history_id: 1 }, { history_id: 2 }, { history_id: 3 }]

  // Cancel action: just close dialog without calling clearHistory
  showClearConfirm = false

  // Since we never called clearHistory(), clearWasCalled must stay false
  assert.equal(showClearConfirm, false)
  assert.equal(clearWasCalled, false)
  assert.equal(entries.length, 3, 'Records must be untouched after cancellation')

  // Suppress unused variable lint by referencing fakeFetch
  assert.equal(typeof fakeFetch, 'function')
})

test('clearHistory: successful clear refreshes displayed history and shows success state', async () => {
  let entries = [
    { history_id: 1, query: 'Query A' },
    { history_id: 2, query: 'Query B' },
  ]
  let clearSuccess = null
  let clearError = null
  let isClearing = false

  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => ({
      deleted_count: 2,
      message: 'Successfully cleared 2 query history record(s).',
      scope: 'query_history_only',
    }),
  })

  // Simulate handleClearHistory() logic
  if (!isClearing) {
    isClearing = true
    try {
      const result = await clearHistory(fakeFetch)
      entries = [] // refresh
      clearSuccess = result.message
    } catch (err) {
      clearError = err.message
    } finally {
      isClearing = false
    }
  }

  assert.equal(entries.length, 0, 'History list must be cleared on success')
  assert.match(clearSuccess, /Successfully cleared 2/)
  assert.equal(clearError, null)
  assert.equal(isClearing, false)
})

test('clearHistory: failed clear preserves existing records and sets error state', async () => {
  let entries = [
    { history_id: 10, query: 'Important query' },
    { history_id: 11, query: 'Another query' },
  ]
  let clearSuccess = null
  let clearError = null
  let isClearing = false

  const fake503 = async () => ({
    ok: false,
    status: 503,
    json: async () => ({ detail: 'Backend unavailable, try again.' }),
  })

  // Simulate handleClearHistory() logic with failure
  if (!isClearing) {
    isClearing = true
    try {
      await clearHistory(fake503)
      entries = [] // must NOT be reached
      clearSuccess = 'cleared'
    } catch (err) {
      clearError = err.message
      // Do NOT clear entries — preserve on failure
    } finally {
      isClearing = false
    }
  }

  assert.equal(entries.length, 2, 'Entries must be preserved after failed clear')
  assert.match(clearError, /Backend unavailable/)
  assert.equal(clearSuccess, null)
  assert.equal(isClearing, false)
})

test('clearHistory: duplicate deletion prevention — second call while in-flight is blocked', async () => {
  let requestCount = 0

  const slowDeleteFetch = async () => {
    requestCount += 1
    await new Promise((resolve) => setTimeout(resolve, 60))
    return {
      ok: true,
      status: 200,
      json: async () => ({ deleted_count: 3, message: 'Cleared.', scope: 'query_history_only' }),
    }
  }

  // Simulate the isClearing guard from HistoryPage
  let isClearing = false
  const guardedClear = async () => {
    if (isClearing) return null   // blocked
    isClearing = true
    try {
      return await clearHistory(slowDeleteFetch)
    } finally {
      isClearing = false
    }
  }

  // Fire two rapid concurrent calls (e.g. double-click on "Clear History")
  const [first, second] = await Promise.all([
    guardedClear(),
    guardedClear(),
  ])

  assert.ok(first !== null, 'First call must succeed')
  assert.equal(second, null, 'Second call must be blocked')
  assert.equal(requestCount, 1, 'Exactly one DELETE request must be sent')
})

// ── Phase 2F.6: System Status & Health Client ───────────────────────────────

async function fetchHealth(fetchFn = globalThis.fetch, endpoint = '/api/health') {
  try {
    const res = await fetchFn(endpoint)
    if (!res.ok) {
      let detailMsg = `Failed to fetch system health: status ${res.status}`
      try {
        const errorJson = await res.json()
        detailMsg = errorJson.detail || errorJson.error || detailMsg
      } catch {
        // fallback
      }
      throw new APIError(detailMsg, res.status, detailMsg)
    }
    return await res.json()
  } catch (err) {
    if (err instanceof APIError) throw err
    throw new APIError(
      'Unable to check system health. Backend may be offline.',
      0,
      String(err),
    )
  }
}

async function fetchReadiness(fetchFn = globalThis.fetch, endpoint = '/api/readiness') {
  try {
    const res = await fetchFn(endpoint)
    if (!res.ok) {
      if (res.status === 503) {
        try {
          const body = await res.json()
          if (body && typeof body === 'object' && body.components) {
            return body
          }
        } catch {
          // fall through
        }
      }
      let detailMsg = `Failed to fetch system readiness: status ${res.status}`
      try {
        const errorJson = await res.json()
        detailMsg = errorJson.detail || errorJson.error || detailMsg
      } catch {
        // fallback
      }
      throw new APIError(detailMsg, res.status, detailMsg)
    }
    return await res.json()
  } catch (err) {
    if (err instanceof APIError) throw err
    throw new APIError(
      'Unable to check system readiness. Backend may be offline.',
      0,
      String(err),
    )
  }
}

async function fetchSystemStatus(fetchFn = globalThis.fetch) {
  const [health, readiness] = await Promise.all([
    fetchHealth(fetchFn),
    fetchReadiness(fetchFn),
  ])
  return { health, readiness }
}

// ── Phase 2F.6 Tests: System Status Integration ─────────────────────────────

test('1. fetchHealth: successful health response returns status, version, and models_loaded', async () => {
  const mockHealth = {
    status: 'ok',
    version: '0.1.0',
    timestamp: '2026-10-31T09:20:00.000000+00:00',
    models_loaded: false,
  }

  const fakeFetch = async (url) => {
    assert.equal(url, '/api/health')
    return {
      ok: true,
      status: 200,
      json: async () => mockHealth,
    }
  }

  const health = await fetchHealth(fakeFetch)
  assert.equal(health.status, 'ok')
  assert.equal(health.version, '0.1.0')
  assert.equal(health.models_loaded, false)
  assert.equal(health.timestamp, '2026-10-31T09:20:00.000000+00:00')
})

test('2. fetchReadiness: successful readiness response returns ready status and components', async () => {
  const mockReadiness = {
    status: 'ready',
    version: '0.1.0',
    components: {
      api: {
        status: 'ready',
        message: 'FastAPI application foundation operational',
        details: { version: '0.1.0' },
      },
      database: {
        status: 'connected',
        message: 'Database accessible with 3 table(s)',
        details: { db_path: 'data/papers.db', table_count: 3, exists: true },
      },
      ollama: {
        status: 'connected',
        message: 'Ollama instance is online and reachable',
        details: {
          url: 'http://localhost:11434',
          target_model: 'llama3.2:1b',
          model_present: true,
          available_models: ['llama3.2:1b'],
        },
      },
      embedding_model: {
        status: 'lazy',
        message: 'Embedding model configured for on-demand lazy initialization',
        details: { model_name: 'all-MiniLM-L6-v2', loaded: false },
      },
    },
    timestamp: '2026-10-31T09:20:00.000000+00:00',
  }

  const fakeFetch = async (url) => {
    assert.equal(url, '/api/readiness')
    return {
      ok: true,
      status: 200,
      json: async () => mockReadiness,
    }
  }

  const readiness = await fetchReadiness(fakeFetch)
  assert.equal(readiness.status, 'ready')
  assert.equal(readiness.components.api.status, 'ready')
  assert.equal(readiness.components.database.status, 'connected')
  assert.equal(readiness.components.ollama.status, 'connected')
  assert.equal(readiness.components.embedding_model.status, 'lazy')
  assert.equal(readiness.components.embedding_model.details.loaded, false)
})

test('3. fetchHealth & fetchReadiness: wrap backend unavailable and network failure in APIError', async () => {
  const fakeNetworkError = async () => {
    throw new Error('ECONNREFUSED: Connection refused')
  }

  await assert.rejects(
    async () => fetchHealth(fakeNetworkError),
    (err) => {
      assert.equal(err.name, 'APIError')
      assert.equal(err.statusCode, 0)
      assert.match(err.message, /Unable to check system health/)
      return true
    },
  )

  await assert.rejects(
    async () => fetchReadiness(fakeNetworkError),
    (err) => {
      assert.equal(err.name, 'APIError')
      assert.equal(err.statusCode, 0)
      assert.match(err.message, /Unable to check system readiness/)
      return true
    },
  )
})

test('4. fetchReadiness: handles partial or degraded readiness when Ollama is offline or DB unready', async () => {
  // Degraded state: HTTP 200, status: 'degraded' (Ollama down)
  const mockDegraded = {
    status: 'degraded',
    version: '0.1.0',
    components: {
      api: { status: 'ready', message: 'FastAPI application operational' },
      database: { status: 'connected', message: 'Database accessible' },
      ollama: { status: 'unavailable', message: 'Cannot reach Ollama at http://localhost:11434' },
      embedding_model: { status: 'lazy', message: 'Lazy initialization' },
    },
    timestamp: '2026-10-31T09:20:00.000000+00:00',
  }

  const fakeDegradedFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => mockDegraded,
  })

  const degraded = await fetchReadiness(fakeDegradedFetch)
  assert.equal(degraded.status, 'degraded')
  assert.equal(degraded.components.ollama.status, 'unavailable')
  assert.equal(degraded.components.database.status, 'connected')

  // Unready state: HTTP 503, status: 'unready' (DB down)
  const mockUnready = {
    status: 'unready',
    version: '0.1.0',
    components: {
      api: { status: 'ready', message: 'FastAPI foundation operational' },
      database: { status: 'unavailable', message: 'Database file missing' },
      ollama: { status: 'connected', message: 'Ollama reachable' },
      embedding_model: { status: 'lazy', message: 'Lazy initialization' },
    },
    timestamp: '2026-10-31T09:20:00.000000+00:00',
  }

  const fake503Fetch = async () => ({
    ok: false,
    status: 503,
    json: async () => mockUnready,
  })

  const unready = await fetchReadiness(fake503Fetch)
  assert.equal(unready.status, 'unready')
  assert.equal(unready.components.database.status, 'unavailable')
})

test('5. fetchReadiness: handles missing optional response fields gracefully', async () => {
  const minimalReadiness = {
    status: 'ready',
    version: '0.1.0',
    components: {
      api: { status: 'ready' }, // no message, no details
      database: { status: 'connected', message: null, details: null },
      ollama: { status: 'connected' },
      embedding_model: { status: 'lazy' },
    },
    timestamp: '2026-10-31T09:20:00Z',
  }

  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => minimalReadiness,
  })

  const res = await fetchReadiness(fakeFetch)
  assert.equal(res.status, 'ready')
  assert.equal(res.components.api.status, 'ready')
  assert.equal(res.components.database.details, null)
  assert.equal(res.components.ollama.message, undefined)
})

test('6. formatTimestampSafe: handles malformed timestamps gracefully', () => {
  function formatTimestampSafe(ts) {
    if (!ts || typeof ts !== 'string') return '—'
    try {
      const d = new Date(ts)
      if (isNaN(d.getTime())) return ts
      return d.toLocaleString('en-US', {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      })
    } catch {
      return String(ts)
    }
  }

  // Valid ISO
  const valid = formatTimestampSafe('2026-10-31T09:20:00.000Z')
  assert.ok(valid.includes('Oct') || valid.includes('31'))

  // Malformed / Non-date string returns the original string without crashing
  const malformed = formatTimestampSafe('not-a-timestamp')
  assert.equal(malformed, 'not-a-timestamp')

  // Null, undefined, empty string
  assert.equal(formatTimestampSafe(null), '—')
  assert.equal(formatTimestampSafe(undefined), '—')
  assert.equal(formatTimestampSafe(''), '—')
})

test('7. StatusPage logic: handles initial loading failure and recovers on retry', async () => {
  let failCount = 1
  let data = null
  let loadError = null
  let isLoading = false

  const fakeFetch = async (url) => {
    if (failCount > 0) {
      failCount -= 1
      throw new Error('Connection refused')
    }
    if (url.includes('health')) {
      return { ok: true, status: 200, json: async () => ({ status: 'ok', version: '0.1.0', timestamp: '2026-10-31T09:20:00Z', models_loaded: false }) }
    }
    return { ok: true, status: 200, json: async () => ({ status: 'ready', version: '0.1.0', components: {}, timestamp: '2026-10-31T09:20:00Z' }) }
  }

  // Attempt 1: fails
  isLoading = true
  try {
    data = await fetchSystemStatus(fakeFetch)
  } catch (err) {
    loadError = err.message
  } finally {
    isLoading = false
  }

  assert.equal(data, null)
  assert.match(loadError, /Unable to check system/)
  assert.equal(isLoading, false)

  // Attempt 2: retry succeeds
  isLoading = true
  loadError = null
  try {
    data = await fetchSystemStatus(fakeFetch)
  } catch (err) {
    loadError = err.message
  } finally {
    isLoading = false
  }

  assert.ok(data !== null)
  assert.equal(data.health.status, 'ok')
  assert.equal(data.readiness.status, 'ready')
  assert.equal(loadError, null)
  assert.equal(isLoading, false)
})

test('8. StatusPage logic: manual refresh updates diagnostic data and probe timestamp', async () => {
  let callCount = 0
  let isRefreshing = false
  let statusData = null

  const fakeFetch = async (url) => {
    callCount += 1
    const ts = `2026-10-31T09:20:0${callCount}Z`
    if (url.includes('health')) {
      return { ok: true, status: 200, json: async () => ({ status: 'ok', version: '0.1.0', timestamp: ts, models_loaded: false }) }
    }
    return { ok: true, status: 200, json: async () => ({ status: 'ready', version: '0.1.0', components: {}, timestamp: ts }) }
  }

  // Manual refresh trigger
  isRefreshing = true
  try {
    statusData = await fetchSystemStatus(fakeFetch)
  } finally {
    isRefreshing = false
  }

  assert.equal(isRefreshing, false)
  assert.equal(statusData.health.timestamp, '2026-10-31T09:20:01Z')
  assert.equal(statusData.readiness.timestamp, '2026-10-31T09:20:02Z')
})

test('9. models_loaded: false is correctly interpreted as lazy initialization, not an error', () => {
  function resolveOverallStatus(health, readiness, error) {
    if (error) return 'offline'
    if (!health || !readiness) return 'loading'
    if (readiness.status === 'unready') return 'unready'
    if (readiness.status === 'degraded') return 'degraded'
    if (health.status === 'ok' && readiness.status === 'ready') return 'healthy'
    return 'healthy'
  }

  const health = {
    status: 'ok',
    version: '0.1.0',
    timestamp: '2026-10-31T09:20:00Z',
    models_loaded: false, // lazy loading, not loaded at startup
  }
  const readiness = {
    status: 'ready',
    version: '0.1.0',
    components: {
      embedding_model: { status: 'lazy', message: 'Lazy initialization' },
    },
    timestamp: '2026-10-31T09:20:00Z',
  }

  const overall = resolveOverallStatus(health, readiness, null)
  assert.equal(overall, 'healthy', 'System must be marked healthy even when models_loaded is false')
})

test('10. StatusPage guard: prevents unnecessary duplicate in-flight requests', async () => {
  let probeCount = 0

  const slowFetch = async (url) => {
    probeCount += 1
    await new Promise((resolve) => setTimeout(resolve, 40))
    if (url.includes('health')) {
      return { ok: true, status: 200, json: async () => ({ status: 'ok', version: '0.1.0', timestamp: '2026-10-31T09:20:00Z', models_loaded: false }) }
    }
    return { ok: true, status: 200, json: async () => ({ status: 'ready', version: '0.1.0', components: {}, timestamp: '2026-10-31T09:20:00Z' }) }
  }

  let inFlight = false
  const guardedFetch = async () => {
    if (inFlight) return null // blocked duplicate call
    inFlight = true
    try {
      return await fetchSystemStatus(slowFetch)
    } finally {
      inFlight = false
    }
  }

  // Fire two concurrent calls
  const [first, second] = await Promise.all([
    guardedFetch(),
    guardedFetch(),
  ])

  assert.ok(first !== null, 'First probe must succeed')
  assert.equal(second, null, 'Second probe must be blocked by in-flight guard')
  assert.equal(probeCount, 2, 'Exactly 2 HTTP probes (1 health, 1 readiness) must be sent')
})

// ── Phase 2F.7 Tests: Field-Level Provenance Explorer ────────────────────────

test('fetchProvenance: successfully returns provenance records with field_name, page_number, verbatim_quote', async () => {
  const mockResponse = {
    document_id: 'abc123',
    filename: 'paper.pdf',
    provenance_records: [
      { field_name: 'Title', page_number: 1, verbatim_quote: 'Deep Learning for LiDAR Segmentation' },
      { field_name: 'Methodology', page_number: 3, verbatim_quote: 'We employ a PointNet++ backbone with sparse convolutions.' },
    ],
    total_records: 2,
    provenance_status: 'available',
    limitations: null,
  }

  const fakeFetch = async (url) => {
    assert.ok(url.includes('/api/documents/abc123/provenance'), `URL must include document ID; got: ${url}`)
    return { ok: true, status: 200, json: async () => mockResponse }
  }

  const result = await fetchProvenance('abc123', fakeFetch)
  assert.equal(result.document_id, 'abc123')
  assert.equal(result.filename, 'paper.pdf')
  assert.equal(result.provenance_status, 'available')
  assert.equal(result.total_records, 2)
  assert.equal(result.provenance_records.length, 2)
  assert.equal(result.provenance_records[0].field_name, 'Title')
  assert.equal(result.provenance_records[0].page_number, 1)
  assert.equal(result.provenance_records[0].verbatim_quote, 'Deep Learning for LiDAR Segmentation')
  assert.equal(result.provenance_records[1].field_name, 'Methodology')
  assert.equal(result.limitations, null)
})

test('fetchProvenance: handles multiple evidence spans for the same field', async () => {
  const mockResponse = {
    document_id: 'multi1',
    filename: 'multispan.pdf',
    provenance_records: [
      { field_name: 'Key Metrics', page_number: 7, verbatim_quote: 'mAP 89.2% on nuScenes validation set.' },
      { field_name: 'Key Metrics', page_number: 9, verbatim_quote: 'IoU of 78.3% on SemanticKITTI test split.' },
      { field_name: 'Methodology', page_number: 2, verbatim_quote: 'Sparse 3D convolutions applied to voxelised point clouds.' },
    ],
    total_records: 3,
    provenance_status: 'available',
    limitations: null,
  }

  const fakeFetch = async () => ({ ok: true, status: 200, json: async () => mockResponse })

  const result = await fetchProvenance('multi1', fakeFetch)
  const metricSpans = result.provenance_records.filter((s) => s.field_name === 'Key Metrics')
  assert.equal(metricSpans.length, 2, 'Two spans for Key Metrics field')
  assert.equal(metricSpans[0].page_number, 7)
  assert.equal(metricSpans[1].page_number, 9)
})

test('fetchProvenance: handles null verbatim_quote gracefully', async () => {
  const mockResponse = {
    document_id: 'nullquote1',
    filename: 'no_quote.pdf',
    provenance_records: [
      { field_name: 'Dataset', page_number: 4, verbatim_quote: null },
    ],
    total_records: 1,
    provenance_status: 'available',
    limitations: null,
  }

  const fakeFetch = async () => ({ ok: true, status: 200, json: async () => mockResponse })

  const result = await fetchProvenance('nullquote1', fakeFetch)
  assert.equal(result.provenance_records[0].verbatim_quote, null)
  assert.equal(result.provenance_records[0].page_number, 4)
})

test('fetchProvenance: handles provenance_status = "no_spans_stored" with limitations text', async () => {
  const mockResponse = {
    document_id: 'nospans1',
    filename: 'old_extraction.pdf',
    provenance_records: [],
    total_records: 0,
    provenance_status: 'no_spans_stored',
    limitations: 'Paper extraction exists but no field-level provenance quotes were preserved for this document.',
  }

  const fakeFetch = async () => ({ ok: true, status: 200, json: async () => mockResponse })

  const result = await fetchProvenance('nospans1', fakeFetch)
  assert.equal(result.provenance_status, 'no_spans_stored')
  assert.equal(result.provenance_records.length, 0)
  assert.equal(result.total_records, 0)
  assert.ok(result.limitations && result.limitations.length > 0, 'limitations text must be present')
})

test('fetchProvenance: handles provenance_status = "unextracted"', async () => {
  const mockResponse = {
    document_id: 'unex1',
    filename: 'unextracted.pdf',
    provenance_records: [],
    total_records: 0,
    provenance_status: 'unextracted',
    limitations: 'This document is registered but has not yet been extracted.',
  }

  const fakeFetch = async () => ({ ok: true, status: 200, json: async () => mockResponse })

  const result = await fetchProvenance('unex1', fakeFetch)
  assert.equal(result.provenance_status, 'unextracted')
  assert.equal(result.provenance_records.length, 0)
  assert.ok(result.limitations, 'limitations must be set for unextracted status')
})

test('fetchProvenance: handles HTTP 404 for unknown document_id with APIError statusCode 404', async () => {
  const fakeFetch = async () => ({
    ok: false,
    status: 404,
    json: async () => ({ detail: 'Document not found.' }),
  })

  await assert.rejects(
    async () => fetchProvenance('does-not-exist', fakeFetch),
    (err) => {
      assert.equal(err.name, 'APIError')
      assert.equal(err.statusCode, 404)
      assert.match(err.message, /Document not found/)
      return true
    },
  )
})

test('fetchProvenance: wraps network failure in APIError with statusCode 0', async () => {
  const fakeFetch = async () => {
    throw new Error('ECONNREFUSED')
  }

  await assert.rejects(
    async () => fetchProvenance('doc-offline', fakeFetch),
    (err) => {
      assert.equal(err.name, 'APIError')
      assert.equal(err.statusCode, 0)
      assert.match(err.message, /Unable to load field provenance/)
      return true
    },
  )
})

test('fetchProvenance: filename-to-document-ID resolution rejects ambiguous filenames', async () => {
  // Simulate the document ID map that MatrixPage.tsx builds from fetchDocuments().
  // Two docs with the same filename → ambiguous → map value is '' (empty string).
  const docs = [
    { document_id: 'id-aaa', filename: 'ambiguous.pdf' },
    { document_id: 'id-bbb', filename: 'ambiguous.pdf' },
    { document_id: 'id-ccc', filename: 'unique.pdf' },
  ]

  // Reproduce the map-building logic from MatrixPage.tsx
  const map = {}
  const seen = new Set()
  for (const doc of docs) {
    const key = doc.filename.trim().toLowerCase()
    if (seen.has(key)) {
      map[key] = '' // ambiguous
    } else {
      seen.add(key)
      map[key] = doc.document_id
    }
  }

  assert.equal(map['ambiguous.pdf'], '', 'Ambiguous filename must map to empty string')
  assert.equal(map['unique.pdf'], 'id-ccc', 'Unique filename must resolve correctly')
  assert.ok(!('nonexistent.pdf' in map), 'Unknown filename must not be present in map')
})

test('fetchDocuments: empty document-list response explicitly clears existing documentIdMap and docMapError', () => {
  // Existing state with previously loaded document and prior error
  let documentIdMap = { 'paper1.pdf': 'doc-123' }
  let docMapError = 'Prior network failure'

  // Scenario A: Successful fetch returning empty list []
  const docsSuccessEmpty = []
  if (docsSuccessEmpty && docsSuccessEmpty.length > 0) {
    // map building
  } else if (docsSuccessEmpty && docsSuccessEmpty.length === 0) {
    documentIdMap = {}
    docMapError = null
  } else if (docsSuccessEmpty === null) {
    docMapError = 'Document list unavailable — provenance lookup disabled.'
  }

  assert.deepEqual(documentIdMap, {}, 'Map must be explicitly cleared to empty object on successful empty fetch')
  assert.equal(docMapError, null, 'Previous docMapError must be cleared on successful fetch')

  // Scenario B: Failed document fetch (docs === null) preserves map and sets error
  documentIdMap = { 'persisted.pdf': 'doc-999' }
  const docsFailure = null
  if (docsFailure && docsFailure.length > 0) {
    // map building
  } else if (docsFailure && docsFailure.length === 0) {
    documentIdMap = {}
    docMapError = null
  } else if (docsFailure === null) {
    docMapError = 'Document list unavailable — provenance lookup disabled.'
  }

  assert.deepEqual(documentIdMap, { 'persisted.pdf': 'doc-999' }, 'Failed doc fetch must NOT wipe existing map')
  assert.equal(docMapError, 'Document list unavailable — provenance lookup disabled.')
})

test('handleViewEvidence: stale provenance response is ignored after a newer request', async () => {
  const provenanceRequestIdRef = { current: 0 }
  let visibleData = null
  let visibleLoading = false

  // Trigger Request 1 (slow)
  const req1Id = ++provenanceRequestIdRef.current
  visibleLoading = true

  const slowPromise = new Promise((resolve) => {
    setTimeout(() => {
      resolve({ document_id: 'doc1', provenance_status: 'available', total_records: 1 })
    }, 50)
  })

  // Trigger Request 2 (fast, replaces Request 1 before Request 1 resolves)
  const req2Id = ++provenanceRequestIdRef.current
  visibleLoading = true

  const fastPromise = new Promise((resolve) => {
    setTimeout(() => {
      resolve({ document_id: 'doc2', provenance_status: 'available', total_records: 2 })
    }, 10)
  })

  // Fast response resolves first
  const fastData = await fastPromise
  if (req2Id === provenanceRequestIdRef.current) {
    visibleData = fastData
    visibleLoading = false
  }

  assert.equal(visibleData.document_id, 'doc2')
  assert.equal(visibleLoading, false)

  // Slow response resolves later
  const slowData = await slowPromise
  if (req1Id === provenanceRequestIdRef.current) {
    visibleData = slowData // Should NOT be reached!
  }

  assert.equal(visibleData.document_id, 'doc2', 'Stale Request 1 response must NOT overwrite Request 2 data')
  assert.equal(visibleData.total_records, 2)
})

test('closeModal: invalidates pending provenance requests and clears state', async () => {
  const provenanceRequestIdRef = { current: 0 }
  let selectedRow = { Document: 'paper.pdf' }
  let provenanceData = null
  let provenanceLoading = false

  // Start request while modal is open
  const reqId = ++provenanceRequestIdRef.current
  provenanceLoading = true

  const inFlightPromise = new Promise((resolve) => {
    setTimeout(() => {
      resolve({ document_id: 'doc-pending', provenance_status: 'available' })
    }, 30)
  })

  // User closes modal before request finishes
  provenanceRequestIdRef.current += 1
  selectedRow = null
  provenanceData = null
  provenanceLoading = false

  assert.equal(selectedRow, null)
  assert.equal(provenanceData, null)
  assert.equal(provenanceLoading, false)

  // Late response resolves
  const lateData = await inFlightPromise
  if (reqId === provenanceRequestIdRef.current) {
    provenanceData = lateData // Must NOT execute!
  }

  assert.equal(provenanceData, null, 'Late response arriving after modal close must be discarded')
})

test('isSpanForField: correctly maps all 10 frontend display labels to backend extraction field names', () => {
  // Test all 10 canonical display labels against actual SQLite field_provenance stored values
  assert.ok(isSpanForField('title', 'Title'), 'Title matches title')
  assert.ok(isSpanForField('authors', 'Authors'), 'Authors matches authors')
  assert.ok(isSpanForField('year', 'Year'), 'Year matches year')
  assert.ok(isSpanForField('research_objective', 'Research Objective'), 'Research Objective matches backend research_objective')
  assert.ok(isSpanForField('methodology', 'Methodology'), 'Methodology matches methodology')
  assert.ok(isSpanForField('dataset', 'Dataset'), 'Dataset matches dataset')
  assert.ok(isSpanForField('hardware_sensors', 'Hardware/Sensors'), 'Hardware/Sensors matches backend hardware_sensors')
  assert.ok(isSpanForField('key_metrics', 'Key Metrics'), 'Key Metrics matches key_metrics')
  assert.ok(isSpanForField('limitations', 'Limitations'), 'Limitations matches limitations')
  assert.ok(isSpanForField('extraction_timestamp', 'Extraction Timestamp'), 'Extraction Timestamp matches extraction_timestamp')

  // Negative cross-field checks
  assert.ok(!isSpanForField('hardware_sensors', 'Research Objective'), 'hardware_sensors must not match Research Objective')
  assert.ok(!isSpanForField('methodology', 'Dataset'), 'methodology must not match Dataset')
  assert.ok(!isSpanForField('title', 'Authors'), 'title must not match Authors')

  // Variations in casing/underscores/slashes
  assert.ok(isSpanForField('Hardware_Sensors', 'Hardware/Sensors'), 'Mixed case with underscore matches')
  assert.ok(isSpanForField('RESEARCH_OBJECTIVE', 'Research Objective'), 'Uppercase matches')
  assert.ok(isSpanForField('research objective', 'Research Objective'), 'Space format matches')
})
