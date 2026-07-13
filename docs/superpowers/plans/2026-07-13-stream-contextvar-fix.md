# Streaming ContextVar Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the synchronous RAG stream under Starlette's thread-pool iterator without a cross-context token reset error, while preserving request IDs in workflow logs.

**Architecture:** Keep the public service and API synchronous. Advance the underlying LangGraph iterator inside a fresh request context for each item, reset that context before yielding the item to Starlette, and cover the real thread-pool consumption path with a regression test.

**Tech Stack:** Python 3.12, ContextVar, FastAPI/Starlette, AnyIO, pytest, Docker, Docker Desktop Kubernetes

---

### Task 1: Reproduce the thread-pool context failure

**Files:**
- Modify: `tests/services/test_question_answering_service.py`
- Test: `tests/services/test_question_answering_service.py`

- [ ] **Step 1: Add imports for real thread-pool consumption and workflow logging**

```python
import anyio
from starlette.concurrency import iterate_in_threadpool

from src.logging_config import log_performance
```

- [ ] **Step 2: Add a fake graph that logs before every underlying yield**

```python
class LoggingStreamingGraph(FakeStreamingGraph):
    def stream(self, state, *, stream_mode, version):
        for event in super().stream(
            state,
            stream_mode=stream_mode,
            version=version,
        ):
            log_performance("test_workflow_step")
            yield event
```

- [ ] **Step 3: Add the Starlette regression test**

```python
def test_stream_survives_starlette_threadpool_and_keeps_request_id(
    caplog,
) -> None:
    graph = LoggingStreamingGraph(
        [
            (
                "updates",
                {
                    "retrieve": {
                        "chunks": (_chunk(),),
                        "workflow_trace": (_trace()[1],),
                    }
                },
            ),
            (
                "messages",
                (
                    AIMessageChunk(content="时间"),
                    {"langgraph_node": "generate"},
                ),
            ),
            (
                "updates",
                {"generate": {"answer": "时间"}},
            ),
        ]
    )
    clock_values = iter((10.0, 10.1, 10.15, 10.25))
    service = QuestionAnsweringService(
        workflow_factory=lambda **_kwargs: graph,
        clock=lambda: next(clock_values),
        request_id_factory=lambda: "req-threadpool",
    )
    caplog.set_level(logging.INFO, logger="rag.performance")

    async def consume_stream():
        return [
            event
            async for event in iterate_in_threadpool(
                service.stream(
                    question="时间管理是什么？",
                    with_hybrid=True,
                    with_reranker=True,
                )
            )
        ]

    events = anyio.run(consume_stream)

    assert isinstance(events[-1], RAGStreamDone)
    workflow_logs = [
        record.message
        for record in caplog.records
        if "event=test_workflow_step" in record.message
    ]
    assert len(workflow_logs) == 3
    assert all(
        "request_id=req-threadpool" in message
        for message in workflow_logs
    )
```

- [ ] **Step 4: Run the regression test and verify RED**

Run:

```bash
uv run pytest tests/services/test_question_answering_service.py::test_stream_survives_starlette_threadpool_and_keeps_request_id -v
```

Expected: FAIL with `ValueError` containing `was created in a different Context`.

### Task 2: Scope request context to each LangGraph iterator advancement

**Files:**
- Modify: `src/services/question_answering_service.py:153-330`
- Modify: `src/services/question_answering_service.py` helper section
- Test: `tests/services/test_question_answering_service.py`

- [ ] **Step 1: Remove the generator-wide request context**

Dedent the body of `_stream_workflow()` so it no longer begins with:

```python
with rag_request_context(request_id):
```

Keep its tracing, timing, event processing, and return values unchanged.

- [ ] **Step 2: Consume the workflow through the context-scoped adapter**

Replace the current workflow loop with:

```python
        workflow_events = workflow.stream(
            {"question": question},
            stream_mode=["updates", "messages"],
            version="v1",
        )
        for mode, data in _iterate_with_request_context(
            workflow_events,
            request_id=request_id,
        ):
```

- [ ] **Step 3: Add the iterator adapter**

```python
def _iterate_with_request_context(
    events: Iterator[Any],
    *,
    request_id: str,
) -> Iterator[Any]:
    iterator = iter(events)
    while True:
        with rag_request_context(request_id):
            try:
                event = next(iterator)
            except StopIteration:
                return
        yield event
```

- [ ] **Step 4: Run the focused test and verify GREEN**

Run:

```bash
uv run pytest tests/services/test_question_answering_service.py::test_stream_survives_starlette_threadpool_and_keeps_request_id -v
```

Expected: PASS; the stream reaches `RAGStreamDone` and all three workflow logs contain `req-threadpool`.

- [ ] **Step 5: Run service and API regression tests**

Run:

```bash
uv run pytest tests/services/test_question_answering_service.py tests/test_api.py -q
```

Expected: all focused tests pass.

### Task 3: Verify and commit the backend fix

**Files:**
- Modify: `src/services/question_answering_service.py`
- Modify: `tests/services/test_question_answering_service.py`

- [ ] **Step 1: Run the complete Python suite**

Run:

```bash
uv run pytest -q
```

Expected: all Python tests pass.

- [ ] **Step 2: Check scope and whitespace**

Run:

```bash
git diff --check
git diff -- src/services/question_answering_service.py tests/services/test_question_answering_service.py
git status --short
```

Expected: implementation changes are limited to the backend streaming service and its test; the frontend and lock file are unchanged.

- [ ] **Step 3: Commit the fix**

```bash
git add src/services/question_answering_service.py tests/services/test_question_answering_service.py
git commit -m "fix: preserve request context across RAG stream"
```

Expected: one focused backend fix commit.

### Task 4: Deploy and verify the original browser failure path

**Files:**
- Runtime build: `Dockerfile.backend`
- Runtime deployment: `customer-service-rag-backend`

- [ ] **Step 1: Build and import the updated backend image**

Run:

```bash
docker build -f Dockerfile.backend -t customer-service-rag-backend:local .
docker save customer-service-rag-backend:local | \
  docker exec -i desktop-control-plane \
  ctr -n k8s.io images import -
```

Expected: Docker build and containerd import both succeed.

- [ ] **Step 2: Restart only the backend and wait for readiness**

Run:

```bash
kubectl -n customer-service-rag rollout restart deployment/customer-service-rag-backend
kubectl -n customer-service-rag rollout status deployment/customer-service-rag-backend --timeout=180s
```

Expected: the backend rollout succeeds and the Web Deployment remains untouched.

- [ ] **Step 3: Verify the real NDJSON stream has no error event**

Run:

```bash
curl --no-buffer --silent --show-error --max-time 180 \
  -X POST http://localhost:30080/api/rag/query/stream \
  -H 'Content-Type: application/json' \
  -d '{"question":"你好","with_hybrid":true,"with_reranker":true}' \
  | tee /tmp/customer-service-rag-stream.ndjson \
  | jq -Rc 'fromjson? | select(.type == "metadata" or .type == "done" or .type == "error") | {type,message}'
```

Expected: metadata and done events are present and no event has `type: "error"`.

- [ ] **Step 4: Assert event counts and inspect request-ID logs**

Run:

```bash
jq -s '
  {
    metadata: map(select(.type == "metadata")) | length,
    done: map(select(.type == "done")) | length,
    errors: map(select(.type == "error")) | length
  }
' /tmp/customer-service-rag-stream.ndjson
kubectl -n customer-service-rag logs deployment/customer-service-rag-backend --since=5m \
  | rg 'rag_(stream|reranking|generation)|request_id=-'
```

Expected: at least one metadata event, exactly one done event, zero errors, and no reranking or generation log for this request uses `request_id=-`.
