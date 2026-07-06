from __future__ import annotations

import base64
import json
from collections.abc import Callable
from typing import Any
from urllib.request import Request, urlopen

from src.observability.rag_tracer import LangfuseRAGTracer, NullRAGTracer


ClientFactory = Callable[..., Any]
ScoreOpener = Callable[..., Any]


class LangfuseClientAdapter:
    """Langfuse SDK adapter with synchronous score publishing.

    Langfuse SDK v4 traces work well through OTEL, but local self-hosted score
    ingestion can be easier to verify via the public score endpoint. Keeping the
    endpoint here avoids leaking HTTP details into evaluation code.
    """

    def __init__(
        self,
        *,
        sdk_client: Any,
        public_key: str,
        secret_key: str,
        host: str,
        score_opener: ScoreOpener = urlopen,
        score_timeout_seconds: float = 10.0,
    ):
        self._sdk_client = sdk_client
        self._public_key = public_key
        self._secret_key = secret_key
        self._host = host.rstrip("/")
        self._score_opener = score_opener
        self._score_timeout_seconds = score_timeout_seconds

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sdk_client, name)

    def start_observation(self, **kwargs: Any) -> Any:
        return self._sdk_client.start_observation(**kwargs)

    def propagate_attributes(self, **kwargs: Any) -> Any:
        from langfuse import propagate_attributes

        return propagate_attributes(**kwargs)

    def flush(self) -> None:
        flush = getattr(self._sdk_client, "flush", None)
        if callable(flush):
            flush()

    def create_score(
        self,
        *,
        name: str,
        value: float | str,
        trace_id: str | None = None,
        observation_id: str | None = None,
        comment: str | None = None,
        metadata: dict[str, Any] | None = None,
        **_: Any,
    ) -> None:
        payload: dict[str, Any] = {
            "name": name,
            "value": value,
        }
        if trace_id is not None:
            payload["traceId"] = trace_id
        if observation_id is not None:
            payload["observationId"] = observation_id
        if comment is not None:
            payload["comment"] = comment
        if metadata is not None:
            payload["metadata"] = metadata

        credentials = f"{self._public_key}:{self._secret_key}".encode(
            "utf-8"
        )
        request = Request(
            f"{self._host}/api/public/scores",
            data=json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8"),
            headers={
                "Authorization": (
                    "Basic "
                    + base64.b64encode(credentials).decode("ascii")
                ),
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with self._score_opener(
            request,
            timeout=self._score_timeout_seconds,
        ) as response:
            response.read()


def create_rag_tracer(
    settings: Any,
    *,
    client_factory: ClientFactory | None = None,
) -> LangfuseRAGTracer | NullRAGTracer:
    """Create a Langfuse-backed tracer when fully configured.

    Missing credentials intentionally degrade to a no-op tracer so local app
    startup and tests are not coupled to Langfuse availability.
    """

    client = create_langfuse_client(
        settings,
        client_factory=client_factory,
    )
    if client is None:
        return NullRAGTracer()
    return LangfuseRAGTracer(
        client=client,
        redact_inputs=settings.langfuse_redact_inputs,
        sample_rate=settings.langfuse_sample_rate,
    )


def create_langfuse_client(
    settings: Any,
    *,
    client_factory: ClientFactory | None = None,
) -> Any | None:
    if not settings.langfuse_enabled:
        return None
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None
    factory = client_factory or _default_client_factory
    return factory(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_base_url,
    )


def _default_client_factory(**kwargs: Any) -> Any:
    from langfuse import Langfuse

    sdk_client = Langfuse(**kwargs)
    return LangfuseClientAdapter(
        sdk_client=sdk_client,
        public_key=kwargs["public_key"],
        secret_key=kwargs["secret_key"],
        host=kwargs["host"],
    )
