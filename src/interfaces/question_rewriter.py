from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.domain.observability import RewrittenQuestions


@runtime_checkable
class QuestionRewriter(Protocol):
    """把用户原始问题改写为多个检索友好的等价问题。"""

    def rewrite(self, question: str) -> tuple[str, ...] | RewrittenQuestions: ...
