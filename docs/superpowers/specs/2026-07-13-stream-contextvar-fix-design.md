# Streaming ContextVar Fix Design

## Goal

Stop the streaming RAG endpoint from emitting a final
`Token ... was created in a different Context` error after it has already sent
the answer, while preserving request-ID correlation in workflow performance
logs.

## Root Cause

`QuestionAnsweringService._stream_workflow()` currently opens one
`rag_request_context()` around the entire generator. The context manager creates
a `ContextVar` token before the first outward `yield` and resets that token only
after the generator completes.

Starlette consumes synchronous `StreamingResponse` iterators through
`iterate_in_threadpool()`. Separate calls to advance the iterator can run in
separate copied Python contexts. The final reset therefore tries to use a token
created in another context and raises `ValueError`. The NDJSON encoder catches
that exception and sends it as a final `error` event, which is why the UI shows
both a successful answer and a red error banner.

## Design

Keep the public synchronous streaming API unchanged. Add a small iterator
adapter inside `question_answering_service.py` that:

1. Advances the underlying LangGraph iterator inside
   `rag_request_context(request_id)`.
2. Exits and resets that context before yielding the returned item outward.
3. Repeats the scope for every call to the underlying iterator.

Remove the generator-wide request context from `_stream_workflow()` and consume
`workflow.stream(...)` through this adapter. LangGraph nodes still execute with
the request ID available, but no `ContextVar` token survives across an outward
yield.

The API route, NDJSON protocol, domain events, tracing interface, and Web client
remain unchanged.

## Regression Test

Add a service test that consumes `service.stream(...)` through Starlette's real
`iterate_in_threadpool()` helper. The fake streaming graph will log a workflow
event before each yield.

The test must demonstrate the following lifecycle:

- Before the fix, consumption raises the same different-Context `ValueError`.
- After the fix, consumption reaches `RAGStreamDone` without an exception.
- Every fake workflow log entry contains the generated request ID rather than
  the default `-` value.

Existing synchronous stream tests continue to cover event content, tracing,
latency, and workflow metadata.

## Runtime Validation

1. Run the focused service and API tests.
2. Run the complete Python suite.
3. Build a new `customer-service-rag-backend:local` image from this branch.
4. Restart only the backend Deployment and wait for readiness.
5. Call `/api/rag/query/stream` through `http://localhost:30080`.
6. Require metadata and done events, and require zero error events.
7. Check backend performance logs to confirm workflow operations retain one
   non-default request ID.

## Scope

- Modify only the backend streaming service and its regression tests.
- Do not change the frontend or `web/package-lock.json`.
- Do not change retrieval, reranking, answer generation, Kubernetes exposure,
  or the NDJSON wire format.
