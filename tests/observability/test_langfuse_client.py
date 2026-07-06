from types import SimpleNamespace

from src.observability.langfuse_client import (
    LangfuseClientAdapter,
    create_langfuse_client,
    create_rag_tracer,
)
from src.observability.rag_tracer import LangfuseRAGTracer, NullRAGTracer


def _settings(**overrides):
    defaults = {
        "langfuse_enabled": False,
        "langfuse_public_key": "",
        "langfuse_secret_key": "",
        "langfuse_base_url": "http://localhost:3000",
        "langfuse_redact_inputs": True,
        "langfuse_sample_rate": 1.0,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_create_rag_tracer_returns_null_when_langfuse_is_disabled() -> None:
    tracer = create_rag_tracer(_settings(langfuse_enabled=False))

    assert isinstance(tracer, NullRAGTracer)


def test_create_rag_tracer_returns_null_without_credentials() -> None:
    tracer = create_rag_tracer(_settings(langfuse_enabled=True))

    assert isinstance(tracer, NullRAGTracer)


def test_create_rag_tracer_builds_langfuse_tracer_with_client_factory() -> None:
    calls = []

    def client_factory(**kwargs):
        calls.append(kwargs)
        return object()

    tracer = create_rag_tracer(
        _settings(
            langfuse_enabled=True,
            langfuse_public_key="pk-test",
            langfuse_secret_key="sk-test",
            langfuse_base_url="http://langfuse.local",
            langfuse_redact_inputs=False,
            langfuse_sample_rate=0.5,
        ),
        client_factory=client_factory,
    )

    assert isinstance(tracer, LangfuseRAGTracer)
    assert calls == [
        {
            "public_key": "pk-test",
            "secret_key": "sk-test",
            "host": "http://langfuse.local",
        }
    ]


def test_create_langfuse_client_returns_configured_client() -> None:
    calls = []

    def client_factory(**kwargs):
        calls.append(kwargs)
        return "client"

    client = create_langfuse_client(
        _settings(
            langfuse_enabled=True,
            langfuse_public_key="pk-test",
            langfuse_secret_key="sk-test",
            langfuse_base_url="http://langfuse.local",
        ),
        client_factory=client_factory,
    )

    assert client == "client"
    assert calls == [
        {
            "public_key": "pk-test",
            "secret_key": "sk-test",
            "host": "http://langfuse.local",
        }
    ]


def test_create_langfuse_client_returns_none_when_unconfigured() -> None:
    assert create_langfuse_client(_settings(langfuse_enabled=False)) is None
    assert create_langfuse_client(_settings(langfuse_enabled=True)) is None


class FakeSdkClient:
    def __init__(self):
        self.flushed = False

    def start_observation(self, **kwargs):
        return {"observation": kwargs}

    def flush(self):
        self.flushed = True


class FakeScoreResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return b'{"id":"score-1"}'


def test_langfuse_client_adapter_posts_scores_to_public_api() -> None:
    requests = []
    sdk_client = FakeSdkClient()

    def opener(request, *, timeout):
        requests.append((request, timeout))
        return FakeScoreResponse()

    client = LangfuseClientAdapter(
        sdk_client=sdk_client,
        public_key="pk-test",
        secret_key="sk-test",
        host="http://langfuse.local/",
        score_opener=opener,
        score_timeout_seconds=3.0,
    )

    assert client.start_observation(name="rag.query") == {
        "observation": {"name": "rag.query"}
    }
    client.create_score(
        trace_id="trace-1",
        name="ragas_faithfulness",
        value=0.87,
        comment="ok",
        metadata={"case_id": "case-1"},
    )
    client.flush()

    request, timeout = requests[0]
    assert timeout == 3.0
    assert request.full_url == "http://langfuse.local/api/public/scores"
    assert request.method == "POST"
    assert request.headers["Authorization"] == "Basic cGstdGVzdDpzay10ZXN0"
    assert request.headers["Content-type"] == "application/json"
    assert request.data == (
        b'{"name":"ragas_faithfulness","value":0.87,'
        b'"traceId":"trace-1","comment":"ok",'
        b'"metadata":{"case_id":"case-1"}}'
    )
    assert sdk_client.flushed is True
