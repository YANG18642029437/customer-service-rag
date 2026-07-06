from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import sys
import types
from typing import Any

from src.domain.evaluation import EvaluationItem
from src.domain.retrieval import RetrievedChunk


RagasRunner = Callable[..., Any]


@dataclass(frozen=True)
class RagasMetricScores:
    faithfulness: float | None = None
    response_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    answer_correctness: float | None = None

    def as_prefixed_dict(self) -> dict[str, float | None]:
        return {
            "ragas_faithfulness": self.faithfulness,
            "ragas_response_relevancy": self.response_relevancy,
            "ragas_context_precision": self.context_precision,
            "ragas_context_recall": self.context_recall,
            "ragas_answer_correctness": self.answer_correctness,
        }


def build_ragas_sample(
    *,
    item: EvaluationItem,
    answer: str,
    documents: Sequence[RetrievedChunk],
) -> dict[str, Any]:
    """Convert the project's evaluation case shape into RAGAS fields."""

    return {
        "user_input": item.question,
        "response": answer,
        "retrieved_contexts": [document.content for document in documents],
        "reference": item.reference_answer,
    }


class RagasEvaluator:
    """Runs RAGAS for one evaluated RAG case.

    The actual RAGAS call is injectable so tests can validate project behavior
    without making real LLM calls.
    """

    def __init__(
        self,
        *,
        metrics: tuple[str, ...],
        runner: RagasRunner | None = None,
        llm: Any | None = None,
        embeddings: Any | None = None,
    ):
        self._metrics = metrics
        self._runner = runner or _run_ragas
        self._llm = llm
        self._embeddings = embeddings

    def evaluate(
        self,
        *,
        item: EvaluationItem,
        answer: str,
        documents: Sequence[RetrievedChunk],
    ) -> RagasMetricScores:
        sample = build_ragas_sample(
            item=item,
            answer=answer,
            documents=documents,
        )
        runner_kwargs = {"samples": [sample], "metrics": self._metrics}
        if self._llm is not None:
            runner_kwargs["llm"] = self._llm
        if self._embeddings is not None:
            runner_kwargs["embeddings"] = self._embeddings
        raw_result = self._runner(**runner_kwargs)
        return _scores_from_result(raw_result)


def _scores_from_result(result: Any) -> RagasMetricScores:
    row = _first_result_row(result)
    return RagasMetricScores(
        faithfulness=_optional_float(row.get("faithfulness")),
        response_relevancy=_optional_float(
            _first_present(row, "response_relevancy", "answer_relevancy")
        ),
        context_precision=_optional_float(
            _first_present(
                row,
                "context_precision",
                "llm_context_precision_with_reference",
            )
        ),
        context_recall=_optional_float(row.get("context_recall")),
        answer_correctness=_optional_float(row.get("answer_correctness")),
    )


def _first_result_row(result: Any) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        return result
    if isinstance(result, Sequence) and not isinstance(
        result,
        (str, bytes, bytearray),
    ):
        first = result[0] if result else {}
        return first if isinstance(first, Mapping) else {}
    to_pandas = getattr(result, "to_pandas", None)
    if callable(to_pandas):
        records = to_pandas().to_dict(orient="records")
        first = records[0] if records else {}
        return first if isinstance(first, Mapping) else {}
    return {}


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _first_present(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    return None


def _run_ragas(
    *,
    samples: list[dict[str, Any]],
    metrics: tuple[str, ...],
    llm: Any | None = None,
    embeddings: Any | None = None,
) -> Any:
    """Default RAGAS runner, imported lazily because the feature is optional."""

    _install_vertexai_compat()
    from datasets import Dataset
    from ragas import evaluate

    dataset = Dataset.from_list(samples)
    return evaluate(
        dataset,
        metrics=_metric_objects(metrics),
        llm=llm,
        embeddings=embeddings,
    )


def _metric_objects(metric_names: tuple[str, ...]) -> list[Any]:
    _install_vertexai_compat()
    from ragas.metrics import (
        AnswerCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    metric_map = {
        "faithfulness": Faithfulness,
        "response_relevancy": ResponseRelevancy,
        "context_precision": LLMContextPrecisionWithReference,
        "context_recall": LLMContextRecall,
        "answer_correctness": AnswerCorrectness,
    }
    return [metric_map[name]() for name in metric_names if name in metric_map]


def _install_vertexai_compat() -> None:
    """Bridge a RAGAS 0.4.x import path removed from langchain-community.

    RAGAS imports ``langchain_community.chat_models.vertexai.ChatVertexAI`` at
    module import time. Newer LangChain packages moved this class to
    ``langchain_google_vertexai``. Installing a tiny module alias keeps the
    optional RAGAS path working without downgrading the whole LangChain stack.
    """

    module_name = "langchain_community.chat_models.vertexai"
    if module_name in sys.modules:
        return
    from langchain_google_vertexai import ChatVertexAI

    module = types.ModuleType(module_name)
    module.ChatVertexAI = ChatVertexAI
    sys.modules[module_name] = module
