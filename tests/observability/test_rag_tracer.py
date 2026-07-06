from src.domain.answer import WorkflowTraceStep
from src.domain.observability import LLMGenerationTrace, LLMTokenUsage
from src.domain.retrieval import RetrievedChunk
from src.observability.rag_tracer import LangfuseRAGTracer, NullRAGTracer


class FakeTrace:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.id = kwargs.get("id", "span-1")
        self.trace_id = kwargs.get("trace_id")
        self.updates = []
        self.scores = []

    def update(self, **kwargs):
        self.updates.append(kwargs)

    def score(self, **kwargs):
        self.scores.append(kwargs)


class FakeLangfuseClient:
    def __init__(self):
        self.traces = []
        self.flushed = False

    def trace(self, **kwargs):
        trace = FakeTrace(**kwargs)
        self.traces.append(trace)
        return trace

    def flush(self):
        self.flushed = True


class FakeObservationClient:
    def __init__(self):
        self.observations = []
        self.scores = []
        self.propagations = []
        self.flushed = False

    def start_observation(self, **kwargs):
        observation = FakeTrace(**kwargs)
        observation.id = f"obs-{len(self.observations) + 1}"
        observation.trace_id = (
            kwargs.get("trace_context", {}).get("trace_id") or "trace-v4"
        )
        observation.ended = False

        def end():
            observation.ended = True

        observation.end = end
        self.observations.append(observation)
        return observation

    def propagate_attributes(self, **kwargs):
        self.propagations.append(kwargs)

        class Propagation:
            def __enter__(self_inner):
                return None

            def __exit__(self_inner, exc_type, exc, traceback):
                return False

        return Propagation()

    def create_score(self, **kwargs):
        self.scores.append(kwargs)

    def flush(self):
        self.flushed = True


def test_null_tracer_ignores_trace_operations() -> None:
    tracer = NullRAGTracer()

    trace = tracer.start_query(
        question="手机号 13812345678",
        metadata={"with_hybrid": True},
    )
    trace.finish(
        answer="请联系客服",
        chunks=(),
        latency_ms=12.5,
        workflow_trace=(),
    )
    trace.score(name="det_hit_at_k", value=1.0)
    trace.flush()


def test_langfuse_tracer_redacts_inputs_and_records_query_trace() -> None:
    client = FakeLangfuseClient()
    tracer = LangfuseRAGTracer(
        client=client,
        redact_inputs=True,
        sample_rate=1.0,
    )
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        content="订单号 ORDER-20260625-0001 可申请退款",
        metadata={"file_name": "faq.md", "chunk_index": 0},
        score=0.82,
    )
    step = WorkflowTraceStep(
        node_id="retrieve",
        title="多问题检索",
        input={"question": "我的手机号 13812345678"},
        output={"chunk_count": 1},
    )

    trace = tracer.start_query(
        question="我的手机号 13812345678，订单号 ORDER-20260625-0001",
        metadata={"with_hybrid": True},
    )
    trace.finish(
        answer="订单 ORDER-20260625-0001 可以退款",
        chunks=(chunk,),
        latency_ms=20.0,
        workflow_trace=(step,),
    )
    trace.score(name="det_hit_at_k", value=1.0, comment="手机号 13812345678")
    trace.flush()

    assert len(client.traces) == 1
    started = client.traces[0].kwargs
    assert started["name"] == "rag.query"
    assert started["input"]["question"] == "我的手机号 [phone]，[order_id]"
    assert client.traces[0].updates[0]["output"]["answer"] == (
        "订单 [order_id] 可以退款"
    )
    assert client.traces[0].updates[0]["metadata"]["chunks"][0]["content"] == (
        "[order_id] 可申请退款"
    )
    assert client.traces[0].updates[0]["metadata"]["workflow_trace"][0][
        "input"
    ] == {"question": "我的手机号 [phone]"}
    assert client.traces[0].scores == [
        {
            "name": "det_hit_at_k",
            "value": 1.0,
            "comment": "手机号 [phone]",
            "metadata": {},
        }
    ]
    assert client.flushed is True


def test_langfuse_tracer_supports_v4_start_observation_client() -> None:
    client = FakeObservationClient()
    tracer = LangfuseRAGTracer(
        client=client,
        redact_inputs=True,
        sample_rate=1.0,
    )

    trace = tracer.start_query(
        question="手机号 13812345678",
        metadata={"kind": "query"},
    )
    trace.finish(
        answer="已处理",
        chunks=(),
        latency_ms=10.0,
        workflow_trace=(),
    )
    trace.score(name="det_hit_at_k", value=1.0)
    trace.flush()

    assert trace.trace_id == "trace-v4"
    assert client.observations[0].kwargs == {
        "name": "rag.query",
        "as_type": "span",
        "input": {"question": "手机号 [phone]"},
        "metadata": {"kind": "query"},
    }
    assert client.observations[0].updates[0]["output"] == {
        "answer": "已处理",
        "latency_ms": 10.0,
    }
    assert client.scores == [
        {
            "trace_id": "trace-v4",
            "name": "det_hit_at_k",
            "value": 1.0,
            "comment": None,
            "metadata": {},
        }
    ]
    assert client.observations[0].ended is True
    assert client.flushed is True


def test_langfuse_tracer_records_user_session_and_generation_usage() -> None:
    client = FakeObservationClient()
    tracer = LangfuseRAGTracer(
        client=client,
        redact_inputs=False,
        sample_rate=1.0,
    )
    generation = LLMGenerationTrace(
        node_id="generate",
        name="generate_answer",
        input={"question": "怎么退货？"},
        output="签收后 7 天内申请。",
        model="qwen-plus",
        usage=LLMTokenUsage(
            input_tokens=30,
            output_tokens=8,
            total_tokens=38,
            source="provider",
        ),
        cost_details={"total": 0.0012},
        metadata={"provider": "dashscope"},
    )

    trace = tracer.start_query(
        question="怎么退货？",
        user_id="user-1",
        session_id="session-1",
        metadata={"request_id": "req-1"},
    )
    trace.finish(
        answer="签收后 7 天内申请。",
        chunks=(),
        latency_ms=25.0,
        workflow_trace=(),
        generation_traces=(generation,),
    )

    assert client.propagations[0] == {
        "user_id": "user-1",
        "session_id": "session-1",
        "metadata": {"request_id": "req-1"},
        "trace_name": "rag.query",
    }
    assert client.observations[1].kwargs == {
        "name": "generate_answer",
        "as_type": "generation",
        "input": {"question": "怎么退货？"},
        "output": "签收后 7 天内申请。",
        "metadata": {
            "node_id": "generate",
            "provider": "dashscope",
            "usage_source": "provider",
        },
        "model": "qwen-plus",
        "usage_details": {
            "input": 30,
            "output": 8,
            "total": 38,
        },
        "cost_details": {"total": 0.0012},
        "trace_context": {
            "trace_id": "trace-v4",
            "parent_span_id": "obs-1",
        },
    }
    assert client.observations[1].ended is True
