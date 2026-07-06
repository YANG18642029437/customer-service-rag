from __future__ import annotations

import math
from dataclasses import dataclass, fields
from statistics import fmean
from typing import Iterable


@dataclass(frozen=True)
class RetrievalScores:
    """单条样本的检索与关键点覆盖指标。"""

    hit_at_k: float
    mrr_at_k: float
    context_precision: float
    context_recall: float
    average_precision_at_k: float
    ndcg_at_k: float
    key_point_recall: float


@dataclass(frozen=True)
class CaseScores:
    """单条样本的全部指标；Judge 字段是可选辅助指标。"""

    hit_at_k: float
    mrr_at_k: float
    context_precision: float
    context_recall: float
    average_precision_at_k: float
    ndcg_at_k: float
    key_point_recall: float
    answer_similarity: float
    rouge_l: float
    rag_latency_ms: float
    judge_correctness: float | None
    judge_faithfulness: float | None
    judge_answer_relevancy: float | None
    ragas_faithfulness: float | None = None
    ragas_response_relevancy: float | None = None
    ragas_context_precision: float | None = None
    ragas_context_recall: float | None = None
    ragas_answer_correctness: float | None = None


@dataclass(frozen=True)
class SummaryScores:
    """整个评估数据集各指标的宏平均结果。"""

    case_count: int
    hit_at_k: float
    mrr_at_k: float
    context_precision: float
    context_recall: float
    average_precision_at_k: float
    ndcg_at_k: float
    key_point_recall: float
    answer_similarity: float
    rouge_l: float
    rag_latency_ms: float
    judge_correctness: float | None
    judge_faithfulness: float | None
    judge_answer_relevancy: float | None
    ragas_faithfulness: float | None = None
    ragas_response_relevancy: float | None = None
    ragas_context_precision: float | None = None
    ragas_context_recall: float | None = None
    ragas_answer_correctness: float | None = None


def _average_precision(relevance: list[bool]) -> float:
    """计算当前 Top-K 返回列表内的 Average Precision。

    每遇到一个相关片段，就累计该位置的 Precision，最后对列表中的相关片段数
    取平均。它衡量当前返回列表的排序质量，并不是依赖全库相关文档数的 MAP。
    """

    relevant_count = sum(relevance)
    if relevant_count == 0:
        return 0.0
    precision_sum = 0.0
    seen_relevant = 0
    for rank, relevant in enumerate(relevance, start=1):
        if relevant:
            seen_relevant += 1
            precision_sum += seen_relevant / rank
    return precision_sum / relevant_count


def _ndcg(relevance: list[bool]) -> float:
    """计算二元相关性标签下的 NDCG，越靠前命中的收益越高。"""

    relevant_count = sum(relevance)
    if relevant_count == 0:
        return 0.0

    def discounted_gain(values: list[bool]) -> float:
        return sum(
            float(relevant) / math.log2(rank + 1)
            for rank, relevant in enumerate(values, start=1)
        )

    actual = discounted_gain(relevance)
    ideal = discounted_gain(
        [True] * relevant_count
        + [False] * (len(relevance) - relevant_count)
    )
    return actual / ideal


def calculate_case_metrics(
    *,
    context_relevance: list[bool],
    evidence_coverage: list[bool],
    key_point_coverage: list[bool],
) -> RetrievalScores:
    """把评估中间结果转换为一条样本的数值指标。

    Context Precision = 相关召回片段数 / Top-K 片段数
    Context Recall = 已找回人工证据数 / 全部人工证据数
    MRR = 第一条相关召回片段排名的倒数
    """

    relevant_positions = [
        index
        for index, relevant in enumerate(context_relevance, start=1)
        if relevant
    ]
    first_rank = min(relevant_positions, default=None)
    return RetrievalScores(
        hit_at_k=1.0 if first_rank is not None else 0.0,
        mrr_at_k=1.0 / first_rank if first_rank is not None else 0.0,
        context_precision=(
            sum(context_relevance) / len(context_relevance)
            if context_relevance
            else 0.0
        ),
        context_recall=(
            sum(evidence_coverage) / len(evidence_coverage)
            if evidence_coverage
            else 0.0
        ),
        average_precision_at_k=_average_precision(context_relevance),
        ndcg_at_k=_ndcg(context_relevance),
        key_point_recall=(
            sum(key_point_coverage) / len(key_point_coverage)
            if key_point_coverage
            else 0.0
        ),
    )


def average_scores(scores: Iterable[CaseScores]) -> SummaryScores:
    """对所有样本进行宏平均。

    Judge 是可选模块，因此对应字段会忽略 None；未启用 Judge 时汇总值仍为 None。
    """

    score_list = list(scores)
    if not score_list:
        raise ValueError("至少需要一条评估结果才能计算汇总指标。")

    averages = {}
    for field in fields(CaseScores):
        values = [
            value
            for score in score_list
            if (value := getattr(score, field.name)) is not None
        ]
        averages[field.name] = fmean(values) if values else None
    return SummaryScores(case_count=len(score_list), **averages)
