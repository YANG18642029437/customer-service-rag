from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from src.domain.evaluation import EvaluationItem


TOKEN_PATTERN = re.compile(r"[\u3400-\u9fff]|[A-Za-z0-9]+")
# 先按自然标点拆分，再去除 Markdown 标题和列表前缀，得到可比较的语义片段。
SEGMENT_SEPARATOR = re.compile(r"[。！？!?；;]+|\n+")
MARKDOWN_PREFIX = re.compile(
    r"^\s*(?:#{1,6}\s*|[-*+]\s*|\d+[.)、]\s*)"
)


@dataclass(frozen=True)
class AnswerAssessment:
    """无需裁判模型即可得到的答案质量评估结果。"""

    answer_similarity: float
    rouge_l: float
    key_point_coverage: tuple[bool, ...]
    key_point_similarities: tuple[float, ...]
    key_point_text_coverages: tuple[float, ...]
    key_point_reasons: tuple[str, ...]


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_PATTERN.findall(text)]


def split_answer_segments(answer: str) -> tuple[str, ...]:
    """将答案拆成较小语义片段，供关键点逐项匹配。

    关键点通常只对应答案中的一两句话；若直接和整篇答案比较，其他内容会稀释
    向量相似度。
    """

    segments = []
    for raw_segment in SEGMENT_SEPARATOR.split(answer):
        segment = MARKDOWN_PREFIX.sub("", raw_segment).strip(" \t*_`")
        if segment:
            segments.append(segment)
    return tuple(segments)


def _lcs_length(left: list[str], right: list[str]) -> int:
    """使用动态规划计算两个 token 序列的最长公共子序列长度。"""

    # 仅保留上一行和当前行，将空间复杂度从 O(m*n) 降为 O(n)。
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l_f1(answer: str, reference_answer: str) -> float:
    """计算基于最长公共子序列的 ROUGE-L F1。"""

    answer_tokens = _tokens(answer)
    reference_tokens = _tokens(reference_answer)
    if not answer_tokens or not reference_tokens:
        return 0.0

    lcs_length = _lcs_length(answer_tokens, reference_tokens)
    precision = lcs_length / len(answer_tokens)
    recall = lcs_length / len(reference_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def text_sequence_coverage(answer: str, key_point: str) -> float:
    """计算关键点 token 按原顺序出现在答案中的覆盖比例。"""

    answer_tokens = _tokens(answer)
    key_point_tokens = _tokens(key_point)
    if not answer_tokens or not key_point_tokens:
        return 0.0
    return _lcs_length(answer_tokens, key_point_tokens) / len(
        key_point_tokens
    )


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """计算余弦相似度，并处理零向量边界情况。"""

    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    similarity = sum(
        left_value * right_value
        for left_value, right_value in zip(left, right, strict=True)
    ) / (left_norm * right_norm)
    return max(0.0, min(1.0, similarity))


class EmbeddingAnswerEvaluator:
    """结合向量相似度与文本覆盖率评估生成答案。

    整体答案与 reference_answer 比较，衡量回答方向是否一致；每个 key_point
    则与答案片段逐一比较，判断核心信息是否出现。关键点采用“语义或文本任一
    命中”的双通道规则，兼顾合理改写与数字、术语等精确表达。
    """

    def __init__(
        self,
        embeddings: Any,
        *,
        key_point_similarity_threshold: float = 0.65,
        key_point_text_coverage_threshold: float = 0.75,
    ):
        self._embeddings = embeddings
        self._key_point_similarity_threshold = (
            key_point_similarity_threshold
        )
        self._key_point_text_coverage_threshold = (
            key_point_text_coverage_threshold
        )

    def evaluate(
        self,
        *,
        item: EvaluationItem,
        answer: str,
    ) -> AnswerAssessment:
        # 空答案仍保留一个片段，保证后面的向量矩阵索引和 max 调用稳定。
        answer_segments = split_answer_segments(answer) or (answer,)

        # 一次批量调用嵌入接口，减少网络往返，并保证文本处于同一向量空间。
        texts = [
            answer,
            item.reference_answer,
            *answer_segments,
            *item.key_points,
        ]
        vectors = self._embeddings.embed_documents(texts)

        # 整篇答案与参考答案比较，衡量整体语义方向。
        answer_vector = vectors[0]
        answer_similarity = cosine_similarity(answer_vector, vectors[1])

        segment_end = 2 + len(answer_segments)
        segment_vectors = vectors[2:segment_end]
        key_point_vectors = vectors[segment_end:]

        # 关键点只需在任一答案片段中被清晰表达，因此取最高片段相似度。
        key_point_similarities = tuple(
            max(
                cosine_similarity(segment_vector, key_point_vector)
                for segment_vector in segment_vectors
            )
            for key_point_vector in key_point_vectors
        )

        # LCS 覆盖率补足向量模型对数字、术语和短句可能不够敏感的问题。
        key_point_text_coverages = tuple(
            text_sequence_coverage(answer, key_point)
            for key_point in item.key_points
        )

        # 语义相似或文本覆盖任一达到阈值，即认为该关键点已被回答。
        key_point_coverage = tuple(
            (
                similarity >= self._key_point_similarity_threshold
                or text_coverage
                >= self._key_point_text_coverage_threshold
            )
            for similarity, text_coverage in zip(
                key_point_similarities,
                key_point_text_coverages,
                strict=True,
            )
        )

        key_point_reasons = tuple(
            (
                f"关键点与答案片段的最高向量相似度为 {similarity:.3f}，"
                f"文本顺序覆盖率为 {text_coverage:.3f}；"
                f"对应阈值分别为 "
                f"{self._key_point_similarity_threshold:.3f} 和 "
                f"{self._key_point_text_coverage_threshold:.3f}。"
            )

            for similarity, text_coverage in zip(
                key_point_similarities,
                key_point_text_coverages,
                strict=True,
            )
        )

        return AnswerAssessment(
            answer_similarity=answer_similarity,
            rouge_l=rouge_l_f1(answer, item.reference_answer),
            key_point_coverage=key_point_coverage,
            key_point_similarities=key_point_similarities,
            key_point_text_coverages=key_point_text_coverages,
            key_point_reasons=key_point_reasons,
        )
