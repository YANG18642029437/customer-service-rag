import {
  BadgeCheck,
  BookOpenText,
  Database,
  Gauge,
  GitBranch,
  Network,
  SearchCheck,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'

import { checkHealth, type RAGQueryResponse, type WorkflowTraceStep } from './api'
import { RagChat } from './RagChat'
import './App.css'

function Toggle({
  checked,
  label,
  description,
  onChange,
}: {
  checked: boolean
  label: string
  description: string
  onChange: (next: boolean) => void
}) {
  return (
    <label className="setting-row">
      <span>
        <strong>{label}</strong>
        <small>{description}</small>
      </span>
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
      />
      <span className="toggle-track" aria-hidden="true"><span /></span>
    </label>
  )
}

function WorkflowTrace({ steps }: { steps: WorkflowTraceStep[] }) {
  return (
    <section className="workflow-trace">
      <div className="trace-heading">
        <GitBranch size={15} />
        <span>WORKFLOW</span>
      </div>
      {steps.length > 0 ? (
        <div className="trace-list">
          {steps.map((step, index) => (
            <article className="trace-step" key={`${step.node_id}-${index}`}>
              <header>
                <span>{String(index + 1).padStart(2, '0')}</span>
                <strong>{step.title}</strong>
                <code>{step.node_id}</code>
              </header>
              <div className="trace-io-grid">
                <TracePayload label="INPUT" payload={step.input} />
                <TracePayload label="OUTPUT" payload={step.output} />
              </div>
            </article>
          ))}
        </div>
      ) : (
        <p className="trace-empty">暂无节点记录。</p>
      )}
    </section>
  )
}

function TracePayload({
  label,
  payload,
}: {
  label: string
  payload: Record<string, unknown>
}) {
  return (
    <div className="trace-payload">
      <span>{label}</span>
      <pre>{JSON.stringify(payload, null, 2)}</pre>
    </div>
  )
}

function App() {
  const [withHybrid, setWithHybrid] = useState(true)
  const [withReranker, setWithReranker] = useState(true)
  const [latestResult, setLatestResult] = useState<RAGQueryResponse | null>(null)
  const [apiError, setApiError] = useState<string | null>(null)
  const [isHealthy, setIsHealthy] = useState<boolean | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    void checkHealth(controller.signal).then(setIsHealthy)
    return () => controller.abort()
  }, [])

  const handleResult = useCallback((result: RAGQueryResponse) => {
    setLatestResult(result)
    setIsHealthy(true)
  }, [])

  const statusLabel = isHealthy === null ? 'checking' : isHealthy ? 'connected' : 'offline'

  return (
    <main className="workbench-shell">
      <header className="topbar">
        <div className="brand-lockup">
          <div className="brand-mark"><Network size={19} /></div>
          <div>
            <p className="eyebrow">LANGGRAPH / FASTAPI</p>
            <h1>RAG FIELD NOTES</h1>
          </div>
        </div>
        <div className={`connection connection-${statusLabel}`}>
          <span />
          API {statusLabel}
        </div>
      </header>

      <section className="workbench-grid">
        <aside className="controls-panel">
          <div className="panel-title">
            <SlidersHorizontal size={17} />
            <span>RUN CONFIG</span>
          </div>
          <Toggle
            checked={withHybrid}
            label="Hybrid retrieval"
            description="Vector + BM25 via RRF"
            onChange={setWithHybrid}
          />
          <Toggle
            checked={withReranker}
            label="Reranker"
            description="qwen3-rerank final ordering"
            onChange={setWithReranker}
          />

          <div className="stack-card">
            <p className="eyebrow">CURRENT STACK</p>
            <dl>
              <div><dt>Embedding</dt><dd>text-embedding-v4</dd></div>
              <div><dt>Generation</dt><dd>qwen3.7-plus</dd></div>
              <div><dt>Final K</dt><dd>4 passages</dd></div>
            </dl>
          </div>

          <div className="course-note">
            <BookOpenText size={18} />
            <p>当前索引面向客服 FAQ、售后政策、物流规则和账号安全说明。</p>
          </div>
        </aside>

        <section className="conversation-panel">
          <div className="conversation-heading">
            <div>
              <p className="eyebrow">QUERY CONSOLE</p>
              <h2>Search support knowledge</h2>
            </div>
            <div className="mode-pill"><Sparkles size={14} /> single-turn RAG</div>
          </div>
          {apiError && <div className="api-error">{apiError}</div>}
          <RagChat
            withHybrid={withHybrid}
            withReranker={withReranker}
            onResult={handleResult}
            onError={setApiError}
          />
        </section>

        <aside className="evidence-panel">
          <div className="evidence-heading">
            <div>
              <p className="eyebrow">RETRIEVAL TRACE</p>
              <h2>Evidence, not vibes</h2>
            </div>
            <SearchCheck size={20} />
          </div>

          {latestResult ? (
            <>
              <div className="metric-strip">
                <div><Gauge size={15} /><span>RAG latency</span><strong>{latestResult.latency_ms.toFixed(0)} ms</strong></div>
                <div><Database size={15} /><span>Returned</span><strong>{latestResult.documents.length} chunks</strong></div>
              </div>
              <WorkflowTrace steps={latestResult.workflow_trace} />
              <div className="source-list">
                {latestResult.documents.map((document) => (
                  <article className="source-card" key={`${document.file_name}-${document.chunk_index}-${document.rank}`}>
                    <div className="source-card-top">
                      <span className="rank-badge">{String(document.rank).padStart(2, '0')}</span>
                      <div><strong>{document.file_name}</strong><small>片段 {document.chunk_index + 1}</small></div>
                    </div>
                    <p>{document.preview}</p>
                    <footer>
                      <span>{document.retrieval_sources.join(' + ') || 'vector'}</span>
                      {document.rerank_score !== null && <b>rerank {document.rerank_score.toFixed(3)}</b>}
                    </footer>
                  </article>
                ))}
              </div>
            </>
          ) : (
            <div className="empty-evidence">
              <BadgeCheck size={26} />
              <p>发起一次提问后，这里会显示本次真实召回的 Top-K 证据和延迟。</p>
            </div>
          )}
        </aside>
      </section>
    </main>
  )
}

export default App
