from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

from src.domain.evaluation import EvaluationItem, JudgeAssessment
from src.domain.retrieval import RetrievedChunk


class ContextJudgment(BaseModel):
    context_index: int = Field(ge=1)
    relevant: bool
    reason: str


class KeyPointJudgment(BaseModel):
    key_point_index: int = Field(ge=1)
    covered: bool
    reason: str


class EvaluationJudgment(BaseModel):
    contexts: list[ContextJudgment]
    key_points: list[KeyPointJudgment]
    correctness: float = Field(ge=0, le=1)
    faithfulness: float = Field(ge=0, le=1)
    answer_relevancy: float = Field(ge=0, le=1)
    overall_reason: str


JUDGE_SYSTEM_PROMPT = """你是一名严格的 RAG 系统评估员。
请根据问题、参考答案、关键点、RAG 实际答案和检索上下文完成评估。

规则：
1. 上下文相关性：片段包含回答问题所需的直接证据才算相关。
2. 关键点覆盖：实际答案在语义上明确表达该关键点才算覆盖。
3. 正确性：实际答案与参考答案在事实和含义上的一致程度。
4. 忠实度：实际答案中的主张能否被检索上下文支持，不允许用外部常识补分。
5. 答案相关性：实际答案是否直接、完整地回答用户问题。
6. 三个分数均使用 0 到 1，越高越好。
7. 必须逐个返回所有上下文和关键点的判断，并使用给定序号。"""


def _document_content(document: Document | RetrievedChunk) -> str:
    if isinstance(document, RetrievedChunk):
        return document.content
    return document.page_content


def _format_documents(
    documents: Sequence[Document | RetrievedChunk],
) -> str:
    sections = []
    for index, document in enumerate(documents, start=1):
        file_name = document.metadata.get("file_name", "未知来源")
        chunk_index = document.metadata.get("chunk_index", 0)
        sections.append(
            f"上下文 {index}：\n"
            f"来源：{file_name}，片段：{chunk_index + 1}\n"
            f"{_document_content(document)}"
        )
    return "\n\n".join(sections) or "没有检索到上下文。"


class QwenEvaluationJudge:
    """使用通义千问模型评估单条 RAG 问答结果。

    评审模型会同时接收用户问题、人工参考答案、人工关键点、RAG 实际
    答案，以及检索器返回的全部上下文片段。它需要完成两类评估：

    1. 逐个判断检索片段是否相关、实际答案是否覆盖人工关键点；
    2. 给出正确性、忠实度和答案相关性三个 0～1 分数。

    模型结果会先通过 ``EvaluationJudgment`` 做结构校验，再按照输入中
    上下文和关键点的原始顺序转换为 ``JudgeAssessment``。这个类只在
    命令显式启用 ``--with-judge`` 时运行，输出属于辅助语义诊断，不参与
    默认的确定性 Hit@K、MRR、Precision、Recall 和关键点覆盖率计算。

    Args:
        model: 支持 ``with_structured_output`` 和 ``invoke`` 的聊天模型。
            当前项目传入的是通过百炼 OpenAI 兼容接口创建的
            ``ChatOpenAI`` 实例。
    """

    def __init__(self, model: Any):
        # JSON Mode 要求模型返回 JSON，并让 LangChain 尝试将结果转换为
        # EvaluationJudgment，避免业务代码自行解析自由文本评审意见。
        self._structured_model = model.with_structured_output(
            EvaluationJudgment,
            method="json_mode",
        )

        # 某些 OpenAI 兼容模型即使开启 JSON Mode，也可能返回错误字段名
        # 或嵌套结构。因此把 Pydantic 生成的完整格式要求同时放进提示词。
        self._format_instructions = PydanticOutputParser(
            pydantic_object=EvaluationJudgment
        ).get_format_instructions()

    def evaluate(
        self,
        *,
        item: EvaluationItem,
        answer: str,
        documents: Sequence[Document | RetrievedChunk],
    ) -> JudgeAssessment:
        """评估一个问题的 RAG 回答和检索结果。

        Args:
            item: 人工标注的评估题目，包含参考答案和关键点。
            answer: RAG 系统生成的实际答案。
            documents: 检索器按相关性顺序返回的上下文片段。

        Returns:
            与原始上下文、关键点顺序严格对齐的辅助评审结果。布尔数组和
            原因字段用于诊断及报告展示，不参与默认确定性指标计算。

        Raises:
            RuntimeError: 评审模型没有返回结构化结果。
            pydantic.ValidationError: 返回数据不符合评审结构。
        """

        # 为每个人工关键点添加从 1 开始的稳定序号。评审模型需要返回
        # 相同序号，以便将判断准确映射回原始关键点。
        key_points = "\n".join(
            f"关键点 {index}：{key_point}"
            for index, key_point in enumerate(item.key_points, start=1)
        )

        # 系统消息定义全局评分标准；用户消息携带当前样本的动态信息，
        # 包括标准答案、实际答案、检索证据和结构化输出要求。
        messages = [
            SystemMessage(content=JUDGE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"问题：\n{item.question}\n\n"
                    f"参考答案：\n{item.reference_answer}\n\n"
                    f"人工关键点：\n{key_points}\n\n"
                    f"RAG 实际答案：\n{answer}\n\n"
                    f"检索上下文：\n{_format_documents(documents)}\n\n"
                    f"输出格式要求：\n{self._format_instructions}"
                )
            ),
        ]

        # 一次调用同时生成上下文判断、关键点判断和三个质量分数，避免
        # 为每项指标分别请求模型而增加延迟和调用成本。
        raw_result = self._structured_model.invoke(messages)
        if raw_result is None:
            raise RuntimeError("评审模型没有返回结构化评估结果。")

        # LangChain 通常直接返回 EvaluationJudgment；显式校验同时兼容
        # 某些模型适配器返回普通字典的情况。
        result = (
            raw_result
            if isinstance(raw_result, EvaluationJudgment)
            else EvaluationJudgment.model_validate(raw_result)
        )

        # 不依赖模型返回的列表顺序，而是通过显式序号建立映射。同时过滤
        # 越界序号，避免模型生成的无效索引污染最终指标。
        context_map = {
            judgment.context_index: judgment
            for judgment in result.contexts
            if 1 <= judgment.context_index <= len(documents)
        }
        key_point_map = {
            judgment.key_point_index: judgment
            for judgment in result.key_points
            if 1 <= judgment.key_point_index <= len(item.key_points)
        }

        # 输出长度和顺序始终与输入保持一致。模型漏评某个上下文或关键点
        # 时，采用保守策略记为 False，并在原因中写明结果缺失，便于查看
        # 辅助诊断时识别评审模型自身的不完整输出。
        return JudgeAssessment(
            context_relevance=tuple(
                context_map.get(index).relevant
                if index in context_map
                else False
                for index in range(1, len(documents) + 1)
            ),
            key_point_coverage=tuple(
                key_point_map.get(index).covered
                if index in key_point_map
                else False
                for index in range(1, len(item.key_points) + 1)
            ),
            correctness=result.correctness,
            faithfulness=result.faithfulness,
            answer_relevancy=result.answer_relevancy,
            overall_reason=result.overall_reason,
            context_reasons=tuple(
                context_map.get(index).reason
                if index in context_map
                else "评审模型未返回该上下文的判断。"
                for index in range(1, len(documents) + 1)
            ),
            key_point_reasons=tuple(
                key_point_map.get(index).reason
                if index in key_point_map
                else "评审模型未返回该关键点的判断。"
                for index in range(1, len(item.key_points) + 1)
            ),
        )
