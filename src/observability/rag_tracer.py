from __future__ import annotations

import random
from contextlib import nullcontext
from dataclasses import asdict, is_dataclass
from typing import Any

from src.domain.answer import WorkflowTraceStep
from src.domain.observability import LLMGenerationTrace
from src.domain.retrieval import RetrievedChunk
from src.observability.redaction import redact_payload


class NullRAGTrace:
    """No-op trace object used when tracing is disabled or unsampled."""

    trace_id: str | None = None

    def finish(
        self,
        *,
        answer: str,
        chunks: tuple[RetrievedChunk, ...],
        latency_ms: float,
        workflow_trace: tuple[WorkflowTraceStep, ...],
        generation_traces: tuple[LLMGenerationTrace, ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> None:
        return None

    def score(
        self,
        *,
        name: str,
        value: float,
        comment: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        return None

    def flush(self) -> None:
        return None


class NullRAGTracer:
    """No-op tracer with the same public API as LangfuseRAGTracer."""

    def start_query(
        self,
        *,
        question: str,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> NullRAGTrace:
        return NullRAGTrace()


class LangfuseRAGTrace:
    def __init__(
        self,
        *,
        client: Any,
        trace: Any,
        redact_inputs: bool,
    ):
        self._client = client
        self._trace = trace
        self._redact_inputs = redact_inputs
        self.trace_id = getattr(trace, "trace_id", None)
        self._observation_id = getattr(trace, "id", None)

    def finish(
        self,
        *,
        answer: str,
        chunks: tuple[RetrievedChunk, ...],
        latency_ms: float,
        workflow_trace: tuple[WorkflowTraceStep, ...],
        generation_traces: tuple[LLMGenerationTrace, ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> None:
        output = self._prepare(
            {
                "answer": answer,
                "latency_ms": latency_ms,
            }
        )
        trace_metadata = {
            **(metadata or {}),
            "chunks": [_chunk_to_metadata(chunk) for chunk in chunks],
            "workflow_trace": [_as_plain(step) for step in workflow_trace],
        }
        self._trace.update(
            output=output,
            metadata=self._prepare(trace_metadata),
        )
        for generation in generation_traces:
            self._record_generation(generation)
        end = getattr(self._trace, "end", None)
        if callable(end):
            end()

    def score(
        self,
        *,
        name: str,
        value: float,
        comment: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        score_factory = getattr(self._client, "create_score", None)
        if callable(score_factory) and self.trace_id:
            score_factory(
                trace_id=self.trace_id,
                name=name,
                value=value,
                comment=self._prepare(comment) if comment is not None else None,
                metadata=self._prepare(metadata or {}),
            )
            return None
        self._trace.score(
            name=name,
            value=value,
            comment=self._prepare(comment) if comment is not None else None,
            metadata=self._prepare(metadata or {}),
        )

    def flush(self) -> None:
        flush = getattr(self._client, "flush", None)
        if callable(flush):
            flush()

    def _prepare(self, payload: Any) -> Any:
        if not self._redact_inputs:
            return payload
        return redact_payload(payload)

    def _record_generation(self, generation: LLMGenerationTrace) -> None:
        observation_factory = getattr(self._client, "start_observation", None)
        if not callable(observation_factory) or not self.trace_id:
            return None

        metadata = {
            "node_id": generation.node_id,
            **dict(generation.metadata),
        }
        if generation.usage is not None:
            metadata["usage_source"] = generation.usage.source

        kwargs: dict[str, Any] = {
            "name": generation.name,
            "as_type": "generation",
            "input": self._prepare(generation.input),
            "output": self._prepare(generation.output),
            "metadata": self._prepare(metadata),
            "trace_context": {
                "trace_id": self.trace_id,
                **(
                    {"parent_span_id": self._observation_id}
                    if self._observation_id
                    else {}
                ),
            },
        }
        if generation.model is not None:
            kwargs["model"] = generation.model
        if generation.usage is not None:
            kwargs["usage_details"] = (
                generation.usage.to_langfuse_usage_details()
            )
        if generation.cost_details is not None:
            kwargs["cost_details"] = dict(generation.cost_details)

        observation = observation_factory(**kwargs)
        end = getattr(observation, "end", None)
        if callable(end):
            end()


class LangfuseRAGTracer:
    """Small adapter around the Langfuse client.

    The adapter keeps Langfuse SDK details out of the RAG service and makes
    tracing safe to disable in tests and local development.
    """

    def __init__(
        self,
        *,
        client: Any,
        redact_inputs: bool,
        sample_rate: float,
        rng: random.Random | None = None,
    ):
        self._client = client
        self._redact_inputs = redact_inputs
        self._sample_rate = max(0.0, min(1.0, sample_rate))
        self._rng = rng or random.Random()

    def start_query(
        self,
        *,
        question: str,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LangfuseRAGTrace | NullRAGTrace:
        if self._sample_rate <= 0.0 or self._rng.random() > self._sample_rate:
            return NullRAGTrace()
        trace_metadata = metadata or {}
        with self._propagate_attributes(
            user_id=user_id,
            session_id=session_id,
            metadata=trace_metadata,
        ):
            trace = self._start_trace(
                question=question,
                metadata=trace_metadata,
                user_id=user_id,
                session_id=session_id,
            )
        return LangfuseRAGTrace(
            client=self._client,
            trace=trace,
            redact_inputs=self._redact_inputs,
        )

    def _start_trace(
        self,
        *,
        question: str,
        metadata: dict[str, Any],
        user_id: str | None,
        session_id: str | None,
    ) -> Any:
        input_payload = self._prepare({"question": question})
        metadata_payload = self._prepare(metadata)
        trace_factory = getattr(self._client, "trace", None)
        if callable(trace_factory):
            kwargs: dict[str, Any] = {
                "name": "rag.query",
                "input": input_payload,
                "metadata": metadata_payload,
            }
            if user_id is not None:
                kwargs["user_id"] = user_id
            if session_id is not None:
                kwargs["session_id"] = session_id
            return trace_factory(**kwargs)
        observation_factory = getattr(self._client, "start_observation")
        return observation_factory(
            name="rag.query",
            as_type="span",
            input=input_payload,
            metadata=metadata_payload,
        )

    def _propagate_attributes(
        self,
        *,
        user_id: str | None,
        session_id: str | None,
        metadata: dict[str, Any],
    ) -> Any:
        if user_id is None and session_id is None:
            return nullcontext()
        propagate = getattr(self._client, "propagate_attributes", None)
        if not callable(propagate):
            return nullcontext()
        kwargs: dict[str, Any] = {
            "metadata": self._prepare(metadata),
            "trace_name": "rag.query",
        }
        if user_id is not None:
            kwargs["user_id"] = user_id
        if session_id is not None:
            kwargs["session_id"] = session_id
        return propagate(**kwargs)

    def _prepare(self, payload: Any) -> Any:
        if not self._redact_inputs:
            return payload
        return redact_payload(payload)


def _chunk_to_metadata(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "content": chunk.content,
        "metadata": dict(chunk.metadata),
        "score": chunk.score,
    }


def _as_plain(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    return value
