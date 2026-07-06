export type RetrievalDocument = {
  rank: number
  file_name: string
  chunk_index: number
  preview: string
  retrieval_sources: string[]
  bm25_rank: number | null
  vector_rank: number | null
  rerank_score: number | null
}

export type WorkflowTraceStep = {
  node_id: string
  title: string
  input: Record<string, unknown>
  output: Record<string, unknown>
}

export type RAGQueryResponse = {
  answer: string
  latency_ms: number
  with_hybrid: boolean
  with_reranker: boolean
  trace_id: string | null
  documents: RetrievalDocument[]
  workflow_trace: WorkflowTraceStep[]
}

export type RAGQueryOptions = {
  question: string
  withHybrid: boolean
  withReranker: boolean
  userId?: string
  sessionId?: string
  signal?: AbortSignal
}

export type RAGStreamMetadataEvent = {
  type: 'metadata'
  with_hybrid: boolean
  with_reranker: boolean
  documents: RetrievalDocument[]
  workflow_trace: WorkflowTraceStep[]
}

export type RAGStreamTokenEvent = {
  type: 'token'
  content: string
}

export type RAGStreamDoneEvent = RAGQueryResponse & {
  type: 'done'
}

export type RAGStreamEvent =
  | RAGStreamMetadataEvent
  | RAGStreamTokenEvent
  | RAGStreamDoneEvent

export class RAGApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'RAGApiError'
    this.status = status
  }
}

export async function queryRag({
  question,
  withHybrid,
  withReranker,
  userId,
  sessionId,
  signal,
}: RAGQueryOptions): Promise<RAGQueryResponse> {
  const response = await fetch('/api/rag/query', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      with_hybrid: withHybrid,
      with_reranker: withReranker,
      user_id: userId,
      session_id: sessionId,
    }),
    signal,
  })

  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as {
      detail?: string
    } | null
    throw new RAGApiError(
      payload?.detail ?? '后端暂时无法完成本次检索。',
      response.status,
    )
  }

  return normalizeQueryResponse((await response.json()) as Record<string, unknown>)
}

export async function* streamRag({
  question,
  withHybrid,
  withReranker,
  userId,
  sessionId,
  signal,
}: RAGQueryOptions): AsyncGenerator<RAGStreamEvent, void> {
  const response = await fetch('/api/rag/query/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      with_hybrid: withHybrid,
      with_reranker: withReranker,
      user_id: userId,
      session_id: sessionId,
    }),
    signal,
  })

  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as {
      detail?: string
    } | null
    throw new RAGApiError(
      payload?.detail ?? '后端暂时无法完成本次检索。',
      response.status,
    )
  }
  if (!response.body) {
    throw new RAGApiError('浏览器没有收到可读取的流式响应。', response.status)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  try {
    while (true) {
      const { done, value } = await reader.read()
      buffer += decoder.decode(value, { stream: !done })

      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''
      for (const line of lines) {
        if (line.trim()) yield parseStreamEvent(line, response.status)
      }

      if (done) break
    }

    if (buffer.trim()) yield parseStreamEvent(buffer, response.status)
  } finally {
    reader.releaseLock()
  }
}

function parseStreamEvent(line: string, status: number): RAGStreamEvent {
  let payload: unknown
  try {
    payload = JSON.parse(line)
  } catch {
    throw new RAGApiError('后端返回了无法解析的流数据。', status)
  }

  if (!isRecord(payload) || typeof payload.type !== 'string') {
    throw new RAGApiError('后端返回了格式不完整的流事件。', status)
  }
  if (payload.type === 'error') {
    const message =
      typeof payload.message === 'string'
        ? payload.message
        : '流式生成意外中断。'
    throw new RAGApiError(message, status)
  }
  if (payload.type === 'token' && typeof payload.content === 'string') {
    return payload as RAGStreamTokenEvent
  }
  if (
    payload.type === 'metadata' &&
    Array.isArray(payload.documents)
  ) {
    return {
      ...payload,
      workflow_trace: normalizeWorkflowTrace(payload),
    } as RAGStreamMetadataEvent
  }
  if (payload.type === 'done' && typeof payload.answer === 'string') {
    return normalizeQueryResponse(payload) as RAGStreamDoneEvent
  }
  throw new RAGApiError(`未知的流事件：${payload.type}`, status)
}

function normalizeQueryResponse(payload: Record<string, unknown>): RAGQueryResponse {
  return {
    ...(payload as RAGQueryResponse),
    trace_id:
      typeof payload.trace_id === 'string' ? payload.trace_id : null,
    workflow_trace: normalizeWorkflowTrace(payload),
  }
}

function normalizeWorkflowTrace(
  payload: Record<string, unknown>,
): WorkflowTraceStep[] {
  return Array.isArray(payload.workflow_trace)
    ? (payload.workflow_trace as WorkflowTraceStep[])
    : []
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

export async function checkHealth(signal?: AbortSignal): Promise<boolean> {
  try {
    const response = await fetch('/api/health', { signal })
    return response.ok
  } catch {
    return false
  }
}
