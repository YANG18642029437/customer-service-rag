import {
  AssistantRuntimeProvider,
  ComposerPrimitive,
  MessagePrimitive,
  ThreadPrimitive,
  useLocalRuntime,
  type ChatModelAdapter,
  type ThreadMessage,
} from '@assistant-ui/react'
import { MarkdownTextPrimitive } from '@assistant-ui/react-markdown'
import { ArrowUp, ChevronDown } from 'lucide-react'
import { useMemo } from 'react'

import { streamRag, type RAGQueryResponse } from './api'
import { createRagSessionId, resolveRagUserId } from './ragIdentity'

type RagChatProps = {
  withHybrid: boolean
  withReranker: boolean
  onResult: (result: RAGQueryResponse) => void
  onError: (message: string | null) => void
}

function latestQuestion(messages: readonly ThreadMessage[]): string {
  for (const message of [...messages].reverse()) {
    if (message.role !== 'user') continue
    const question = message.content
      .filter((part) => part.type === 'text')
      .map((part) => part.text)
      .join('\n')
      .trim()
    if (question) return question
  }
  return ''
}

function UserMessage() {
  return (
    <MessagePrimitive.Root className="message message-user">
      <MessagePrimitive.Parts />
    </MessagePrimitive.Root>
  )
}

function AssistantMessage() {
  return (
    <MessagePrimitive.Root className="message message-assistant">
      <span className="message-label">KNOWLEDGE BASE</span>
      <MessagePrimitive.Parts
        components={{
          Text: () => <MarkdownTextPrimitive className="assistant-markdown" />,
        }}
      />
    </MessagePrimitive.Root>
  )
}

function Composer() {
  return (
    <ComposerPrimitive.Root className="composer">
      <ComposerPrimitive.Input
        className="composer-input"
        placeholder="输入用户问题，开始检索客服知识库..."
        submitMode="enter"
        aria-label="向知识库提问"
      />
      <ComposerPrimitive.Send className="composer-send" aria-label="发送问题">
        <ArrowUp size={18} strokeWidth={2.4} />
      </ComposerPrimitive.Send>
    </ComposerPrimitive.Root>
  )
}

export function RagChat({
  withHybrid,
  withReranker,
  onResult,
  onError,
}: RagChatProps) {
  const identity = useMemo(
    () => ({
      userId: resolveRagUserId(
        typeof window === 'undefined' ? undefined : window.localStorage,
      ),
      sessionId: createRagSessionId(),
    }),
    [],
  )
  const adapter = useMemo<ChatModelAdapter>(
    () => ({
      run: async function* ({ messages, abortSignal }) {
        const question = latestQuestion(messages)
        if (!question) {
          yield {
            content: [{ type: 'text', text: '请输入一个需要检索的问题。' }],
          }
          return
        }

        try {
          let streamedAnswer = ''
          onError(null)

          for await (const event of streamRag({
            question,
            withHybrid,
            withReranker,
            userId: identity.userId,
            sessionId: identity.sessionId,
            signal: abortSignal,
          })) {
            if (event.type === 'token') {
              streamedAnswer += event.content
              // assistant-ui 会用每次 yield 的完整 content 更新当前消息，
              // 因此这里累积 token，而不是只提交本次增量。
              yield {
                content: [{ type: 'text', text: streamedAnswer }],
              }
              continue
            }

            if (event.type === 'done') {
              onResult(event)
              if (event.answer !== streamedAnswer) {
                streamedAnswer = event.answer
                yield {
                  content: [{ type: 'text', text: streamedAnswer }],
                }
              }
            }
          }
        } catch (error) {
          const message =
            error instanceof Error ? error.message : '本次检索发生未知错误。'
          onError(message)
          throw error
        }
      },
    }),
    [
      identity.sessionId,
      identity.userId,
      onError,
      onResult,
      withHybrid,
      withReranker,
    ],
  )
  const runtime = useLocalRuntime(adapter)

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ThreadPrimitive.Root className="chat-thread">
        <ThreadPrimitive.Viewport className="chat-viewport" autoScroll>
          <ThreadPrimitive.Empty>
            <div className="empty-thread">
              <div className="empty-orbit">R</div>
              <p className="eyebrow">LOCAL RAG WORKBENCH</p>
              <h2>从客服资料里<br />找一个可靠答复。</h2>
              <p>输入用户问题后，右侧会同步显示实际召回的片段和重排信息。</p>
              <div className="suggestion-row">
                <span>试试问：</span>
                <span>签收后发现商品破损怎么办？</span>
              </div>
            </div>
          </ThreadPrimitive.Empty>
          <ThreadPrimitive.Messages
            components={{
              UserMessage,
              AssistantMessage,
            }}
          />
          <ThreadPrimitive.ViewportFooter className="chat-footer">
            <Composer />
            <p className="composer-hint">Enter 发送 · Shift + Enter 换行</p>
          </ThreadPrimitive.ViewportFooter>
          <ThreadPrimitive.ScrollToBottom className="scroll-bottom">
            <ChevronDown size={18} />
          </ThreadPrimitive.ScrollToBottom>
        </ThreadPrimitive.Viewport>
      </ThreadPrimitive.Root>
    </AssistantRuntimeProvider>
  )
}
