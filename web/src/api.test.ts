import { afterEach, describe, expect, it, vi } from 'vitest'

import { queryRag, streamRag } from './api'

const options = {
  question: '时间管理是什么？',
  withHybrid: true,
  withReranker: true,
  userId: 'user-1',
  sessionId: 'session-1',
}

describe('queryRag', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('sends user and session identifiers and preserves trace id', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          answer: '时间管理',
          latency_ms: 100,
          with_hybrid: true,
          with_reranker: true,
          trace_id: 'trace-1',
          documents: [],
          workflow_trace: [],
        }),
        {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        },
      ),
    )
    vi.stubGlobal('fetch', fetchMock)

    const response = await queryRag(options)

    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      question: '时间管理是什么？',
      with_hybrid: true,
      with_reranker: true,
      user_id: 'user-1',
      session_id: 'session-1',
    })
    expect(response.trace_id).toBe('trace-1')
  })
})

describe('streamRag', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('yields a token before the HTTP response is closed', async () => {
    const encoder = new TextEncoder()
    let controller!: ReadableStreamDefaultController<Uint8Array>
    const body = new ReadableStream<Uint8Array>({
      start(streamController) {
        controller = streamController
      },
    })
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(body, {
          status: 200,
          headers: { 'Content-Type': 'application/x-ndjson' },
        }),
      ),
    )

    const iterator = streamRag(options)[Symbol.asyncIterator]()
    const firstEvent = iterator.next()
    controller.enqueue(
      encoder.encode('{"type":"token","content":"时间"}\n'),
    )

    await expect(firstEvent).resolves.toEqual({
      done: false,
      value: { type: 'token', content: '时间' },
    })

    controller.enqueue(
      encoder.encode(
        '{"type":"done","answer":"时间管理","latency_ms":100,' +
          '"with_hybrid":true,"with_reranker":true,"trace_id":"trace-1","documents":[],' +
          '"workflow_trace":[{"node_id":"rewrite_question","title":"改写用户问题",' +
          '"input":{"question":"时间管理是什么？"},"output":{"queries":["时间管理是什么？"]}}]}\n',
      ),
    )
    controller.close()
    await expect(iterator.next()).resolves.toMatchObject({
      done: false,
      value: {
        type: 'done',
        answer: '时间管理',
        trace_id: 'trace-1',
        workflow_trace: [
          {
            node_id: 'rewrite_question',
            title: '改写用户问题',
            input: { question: '时间管理是什么？' },
            output: { queries: ['时间管理是什么？'] },
          },
        ],
      },
    })
    await expect(iterator.next()).resolves.toEqual({
      done: true,
      value: undefined,
    })
  })

  it('parses an event split across transport chunks', async () => {
    const encoder = new TextEncoder()
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode('{"type":"token","content":"知'),
        )
        controller.enqueue(encoder.encode('识库"}\n'))
        controller.close()
      },
    })
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response(body, { status: 200 })),
    )

    const events = []
    for await (const event of streamRag(options)) events.push(event)

    expect(events).toEqual([{ type: 'token', content: '知识库' }])
  })

  it('turns a streamed error event into an API error', async () => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          new TextEncoder().encode(
            '{"type":"error","message":"模型连接中断"}\n',
          ),
        )
        controller.close()
      },
    })
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response(body, { status: 200 })),
    )

    const consume = async () => {
      const iterator = streamRag(options)[Symbol.asyncIterator]()
      while (!(await iterator.next()).done) {
        // 流错误会在读取下一条事件时抛出。
      }
    }

    await expect(consume()).rejects.toThrow('模型连接中断')
  })
})
