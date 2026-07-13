from __future__ import annotations

import logging

import anyio
from langchain_core.messages import AIMessageChunk
import pytest
from starlette.concurrency import iterate_in_threadpool

from src.domain.answer import RAGStreamDone, RAGStreamMetadata, RAGStreamToken
from src.domain.answer import WorkflowTraceStep
from src.domain.observability import LLMGenerationTrace, LLMTokenUsage
from src.domain.retrieval import RetrievedChunk
from src.logging_config import log_performance
from src.services.question_answering_service import QuestionAnsweringService


class FakeGraph:
    def __init__(self, result):
        self._result = result
        self.questions: list[str] = []

    def invoke(self, state):
        self.questions.append(state["question"])
        return self._result


class FakeStreamingGraph:
    def __init__(self, events):
        self._events = events

    def stream(self, state, *, stream_mode, version):
        assert state == {"question": "时间管理是什么？"}
        assert stream_mode == ["updates", "messages"]
        assert version == "v1"
        yield from self._events


class LoggingStreamingGraph(FakeStreamingGraph):
    def stream(self, state, *, stream_mode, version):
        for event in super().stream(
            state,
            stream_mode=stream_mode,
            version=version,
        ):
            log_performance("test_workflow_step")
            yield event


class CapturingTrace:
    def __init__(self):
        self.finished = None
        self.flushed = False
        self.trace_id = "trace-query"

    def finish(self, **kwargs):
        self.finished = kwargs

    def score(self, **_kwargs):
        raise AssertionError("query tracing should not publish scores")

    def flush(self):
        self.flushed = True


class CapturingTracer:
    def __init__(self):
        self.started = None
        self.trace = CapturingTrace()

    def start_query(self, **kwargs):
        self.started = kwargs
        return self.trace


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chunk-4",
        document_id="/knowledge/时间管理必修课.docx",
        content="  时间管理的课程片段。\n包含核心定义。 ",
        metadata={
            "file_name": "时间管理必修课.docx",
            "chunk_index": 4,
            "retrieval_sources": ("bm25", "vector"),
            "bm25_rank": 1,
            "rerank_score": 0.87,
        },
        score=0.87,
    )


def _trace() -> tuple[WorkflowTraceStep, ...]:
    return (
        WorkflowTraceStep(
            node_id="rewrite_question",
            title="改写用户问题",
            input={"question": "时间管理是什么？"},
            output={
                "queries": [
                    "时间管理是什么？",
                    "时间管理的定义是什么？",
                ]
            },
        ),
        WorkflowTraceStep(
            node_id="retrieve",
            title="多问题检索",
            input={
                "queries": [
                    "时间管理是什么？",
                    "时间管理的定义是什么？",
                ]
            },
            output={"chunk_count": 1},
        ),
    )


def _generation_trace() -> LLMGenerationTrace:
    return LLMGenerationTrace(
        node_id="generate",
        name="generate_answer",
        input={"question": "时间管理是什么？"},
        output="时间管理是管理自己的基本功。",
        model="qwen-plus",
        usage=LLMTokenUsage(
            input_tokens=32,
            output_tokens=12,
            total_tokens=44,
            source="provider",
        ),
    )


def test_question_answering_service_caches_workflow_and_returns_domain_result():
    graph = FakeGraph(
        {
            "answer": "时间管理是管理自己的基本功。",
            "chunks": (_chunk(),),
            "workflow_trace": _trace(),
        }
    )
    factory_calls: list[tuple[bool, bool]] = []
    clock_values = iter((10.0, 10.375, 20.0, 20.2))

    def workflow_factory(*, with_hybrid, with_reranker):
        factory_calls.append((with_hybrid, with_reranker))
        return graph

    service = QuestionAnsweringService(
        workflow_factory=workflow_factory,
        clock=lambda: next(clock_values),
    )

    first = service.query(
        question="时间管理是什么？",
        with_hybrid=True,
        with_reranker=True,
    )
    second = service.query(
        question="它为什么重要？",
        with_hybrid=True,
        with_reranker=True,
    )

    assert factory_calls == [(True, True)]
    assert graph.questions == ["时间管理是什么？", "它为什么重要？"]
    assert first.answer == "时间管理是管理自己的基本功。"
    assert first.latency_ms == 375.0
    assert second.latency_ms == 200.0
    assert first.documents[0].file_name == "时间管理必修课.docx"
    assert first.documents[0].chunk_index == 4
    assert first.documents[0].preview == "时间管理的课程片段。 包含核心定义。"
    assert first.documents[0].retrieval_sources == ("bm25", "vector")
    assert first.chunks == (_chunk(),)
    assert first.workflow_trace == _trace()


def test_question_answering_service_records_rag_trace_for_query() -> None:
    graph = FakeGraph(
        {
            "answer": "时间管理是管理自己的基本功。",
            "chunks": (_chunk(),),
            "workflow_trace": _trace(),
            "generation_traces": (_generation_trace(),),
        }
    )
    tracer = CapturingTracer()
    clock_values = iter((10.0, 10.125))
    service = QuestionAnsweringService(
        workflow_factory=lambda **_kwargs: graph,
        clock=lambda: next(clock_values),
        request_id_factory=lambda: "req-trace",
        rag_tracer=tracer,
    )

    result = service.query(
        question=" 时间管理是什么？ ",
        with_hybrid=True,
        with_reranker=False,
        user_id="user-1",
        session_id="session-1",
    )

    assert tracer.started == {
        "question": "时间管理是什么？",
        "user_id": "user-1",
        "session_id": "session-1",
        "metadata": {
            "request_id": "req-trace",
            "with_hybrid": True,
            "with_reranker": False,
            "user_id": "user-1",
            "session_id": "session-1",
        },
    }
    assert tracer.trace.finished == {
        "answer": result.answer,
        "chunks": result.chunks,
        "latency_ms": 125.0,
        "workflow_trace": result.workflow_trace,
        "generation_traces": (_generation_trace(),),
        "metadata": {
            "request_id": "req-trace",
            "with_hybrid": True,
            "with_reranker": False,
            "user_id": "user-1",
            "session_id": "session-1",
        },
    }
    assert tracer.trace.flushed is True
    assert result.trace_id == "trace-query"


def test_question_answering_service_streams_metadata_tokens_and_done_event():
    graph = FakeStreamingGraph(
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
                "messages",
                (
                    AIMessageChunk(content="管理"),
                    {"langgraph_node": "generate"},
                ),
            ),
            (
                "updates",
                {
                    "generate": {
                        "answer": "时间管理",
                        "workflow_trace": (
                            WorkflowTraceStep(
                                node_id="generate",
                                title="生成回答",
                                input={"chunk_count": 1},
                                output={"answer": "时间管理"},
                            ),
                        ),
                        "generation_traces": (_generation_trace(),),
                    }
                },
            ),
        ]
    )
    clock_values = iter((10.0, 10.1, 10.15, 10.25))
    service = QuestionAnsweringService(
        workflow_factory=lambda **_kwargs: graph,
        clock=lambda: next(clock_values),
        request_id_factory=lambda: "req-stream",
    )

    events = list(
        service.stream(
            question=" 时间管理是什么？ ",
            with_hybrid=True,
            with_reranker=True,
        )
    )

    assert isinstance(events[0], RAGStreamMetadata)
    assert events[0].documents[0].file_name == "时间管理必修课.docx"
    assert events[0].workflow_trace == (_trace()[1],)
    assert [event.content for event in events[1:3]] == ["时间", "管理"]
    assert all(isinstance(event, RAGStreamToken) for event in events[1:3])
    assert isinstance(events[3], RAGStreamDone)
    assert events[3].result.answer == "时间管理"
    assert events[3].result.latency_ms == 250.0
    assert events[3].result.chunks == (_chunk(),)
    assert [step.node_id for step in events[3].result.workflow_trace] == [
        "retrieve",
        "generate",
    ]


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


def test_question_answering_service_records_rag_trace_for_stream() -> None:
    graph = FakeStreamingGraph(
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
                {
                    "generate": {
                        "answer": "时间管理",
                        "workflow_trace": (
                            WorkflowTraceStep(
                                node_id="generate",
                                title="生成回答",
                                input={"chunk_count": 1},
                                output={"answer": "时间管理"},
                            ),
                        ),
                        "generation_traces": (_generation_trace(),),
                    }
                },
            ),
        ]
    )
    tracer = CapturingTracer()
    clock_values = iter((10.0, 10.1, 10.15, 10.25))
    service = QuestionAnsweringService(
        workflow_factory=lambda **_kwargs: graph,
        clock=lambda: next(clock_values),
        request_id_factory=lambda: "req-stream-trace",
        rag_tracer=tracer,
    )

    events = list(
        service.stream(
            question=" 时间管理是什么？ ",
            with_hybrid=True,
            with_reranker=False,
            user_id="user-1",
            session_id="session-1",
        )
    )

    done = events[-1]
    assert isinstance(done, RAGStreamDone)
    assert tracer.started == {
        "question": "时间管理是什么？",
        "user_id": "user-1",
        "session_id": "session-1",
        "metadata": {
            "request_id": "req-stream-trace",
            "with_hybrid": True,
            "with_reranker": False,
            "streaming": True,
            "user_id": "user-1",
            "session_id": "session-1",
        },
    }
    assert tracer.trace.finished == {
        "answer": "时间管理",
        "chunks": (_chunk(),),
        "latency_ms": 250.0,
        "workflow_trace": done.result.workflow_trace,
        "generation_traces": (_generation_trace(),),
        "metadata": {
            "request_id": "req-stream-trace",
            "with_hybrid": True,
            "with_reranker": False,
            "streaming": True,
            "user_id": "user-1",
            "session_id": "session-1",
        },
    }
    assert tracer.trace.flushed is True
    assert done.result.trace_id == "trace-query"


def test_question_answering_service_rejects_blank_question() -> None:
    service = QuestionAnsweringService(
        workflow_factory=lambda **_kwargs: FakeGraph({})
    )

    with pytest.raises(ValueError, match="问题不能为空"):
        service.query(
            question="   ",
            with_hybrid=True,
            with_reranker=True,
        )


def test_question_answering_service_logs_query_input_and_response(caplog):
    graph = FakeGraph(
        {
            "answer": "时间管理是管理自己的基本功。",
            "chunks": (_chunk(),),
        }
    )
    clock_values = iter((30.0, 30.25))
    service = QuestionAnsweringService(
        workflow_factory=lambda **_kwargs: graph,
        clock=lambda: next(clock_values),
        request_id_factory=lambda: "req-query",
    )
    caplog.set_level(logging.INFO, logger="rag.performance")

    service.query(
        question=" 时间管理是什么？ ",
        with_hybrid=False,
        with_reranker=True,
    )

    assert "event=rag_query_started" in caplog.text
    assert "request_id=req-query" in caplog.text
    assert "question_chars=8" in caplog.text
    assert "hybrid=false" in caplog.text
    assert "reranker=true" in caplog.text
    assert "event=rag_query_finished" in caplog.text
    assert "total_ms=250.0" in caplog.text
    assert "documents=1" in caplog.text
    assert "answer_chars=14" in caplog.text


def test_question_answering_service_ignores_tokens_from_other_nodes() -> None:
    graph = FakeStreamingGraph(
        [
            (
                "messages",
                (
                    AIMessageChunk(content="不应输出"),
                    {"langgraph_node": "retrieve"},
                ),
            ),
            ("updates", {"generate": {"answer": "最终回答"}}),
        ]
    )
    clock_values = iter((20.0, 20.1))
    service = QuestionAnsweringService(
        workflow_factory=lambda **_kwargs: graph,
        clock=lambda: next(clock_values),
    )

    events = list(
        service.stream(
            question="时间管理是什么？",
            with_hybrid=False,
            with_reranker=False,
        )
    )

    assert len(events) == 1
    assert isinstance(events[0], RAGStreamDone)
    assert events[0].result.answer == "最终回答"
