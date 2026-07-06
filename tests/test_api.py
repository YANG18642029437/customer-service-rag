from __future__ import annotations

from fastapi.testclient import TestClient

from src.domain.answer import (
    RAGQueryResult,
    RAGStreamDone,
    RAGStreamMetadata,
    RAGStreamToken,
    RetrievedDocument,
    WorkflowTraceStep,
)
from src.domain.document import IndexBuildResult
from src.evaluation.metrics.aggregate import SummaryScores
from src.evaluation.runner import (
    EvaluationArtifacts,
    EvaluationReports,
    EvaluationRun,
)
from pathlib import Path


class FakeRAGService:
    def __init__(self):
        self.requests = []

    def query(
        self,
        *,
        question,
        with_hybrid,
        with_reranker,
        user_id=None,
        session_id=None,
    ):
        self.requests.append(
            {
                "question": question,
                "with_hybrid": with_hybrid,
                "with_reranker": with_reranker,
                "user_id": user_id,
                "session_id": session_id,
            }
        )
        return RAGQueryResult(
            answer="这是知识库给出的回答。",
            latency_ms=128.5,
            documents=(
                RetrievedDocument(
                    rank=1,
                    file_name="时间管理必修课.docx",
                    chunk_index=4,
                    preview="时间管理的课程片段。",
                    retrieval_sources=("bm25", "vector"),
                    bm25_rank=2,
                    vector_rank=None,
                    rerank_score=0.87,
                ),
            ),
            with_hybrid=with_hybrid,
            with_reranker=with_reranker,
            workflow_trace=(
                WorkflowTraceStep(
                    node_id="rewrite_question",
                    title="改写用户问题",
                    input={"question": question},
                    output={
                        "queries": [
                            question,
                            "时间管理课程讲的是什么？",
                        ]
                    },
                ),
                WorkflowTraceStep(
                    node_id="retrieve",
                    title="多问题检索",
                    input={
                        "queries": [
                            question,
                            "时间管理课程讲的是什么？",
                        ]
                    },
                    output={
                        "chunk_count": 1,
                        "chunks": [
                            {
                                "rank": 1,
                                "file_name": "时间管理必修课.docx",
                            }
                        ],
                    },
                ),
            ),
            trace_id="trace-api",
        )

    def stream(
        self,
        *,
        question,
        with_hybrid,
        with_reranker,
        user_id=None,
        session_id=None,
    ):
        result = self.query(
            question=question,
            with_hybrid=with_hybrid,
            with_reranker=with_reranker,
            user_id=user_id,
            session_id=session_id,
        )
        yield RAGStreamMetadata(
            documents=result.documents,
            with_hybrid=with_hybrid,
            with_reranker=with_reranker,
            workflow_trace=result.workflow_trace,
        )
        yield RAGStreamToken(content="这是知识库")
        yield RAGStreamToken(content="给出的回答。")
        yield RAGStreamDone(result=result)


def test_health_endpoint_reports_ready_status():
    from src.api.app import create_app

    client = TestClient(create_app(service=object()))

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_query_endpoint_returns_answer_and_retrieval_details():
    from src.api.app import create_app

    service = FakeRAGService()
    client = TestClient(create_app(service=service))

    response = client.post(
        "/api/rag/query",
        json={
            "question": "时间管理是什么？",
            "with_hybrid": False,
            "with_reranker": True,
            "user_id": "user-1",
            "session_id": "session-1",
        },
    )

    assert response.status_code == 200
    assert service.requests == [
        {
            "question": "时间管理是什么？",
            "with_hybrid": False,
            "with_reranker": True,
            "user_id": "user-1",
            "session_id": "session-1",
        }
    ]
    assert response.json() == {
        "answer": "这是知识库给出的回答。",
        "latency_ms": 128.5,
        "with_hybrid": False,
        "with_reranker": True,
        "trace_id": "trace-api",
        "documents": [
            {
                "rank": 1,
                "file_name": "时间管理必修课.docx",
                "chunk_index": 4,
                "preview": "时间管理的课程片段。",
                "retrieval_sources": ["bm25", "vector"],
                "bm25_rank": 2,
                "vector_rank": None,
                "rerank_score": 0.87,
            }
        ],
        "workflow_trace": [
            {
                "node_id": "rewrite_question",
                "title": "改写用户问题",
                "input": {"question": "时间管理是什么？"},
                "output": {
                    "queries": [
                        "时间管理是什么？",
                        "时间管理课程讲的是什么？",
                    ]
                },
            },
            {
                "node_id": "retrieve",
                "title": "多问题检索",
                "input": {
                    "queries": [
                        "时间管理是什么？",
                        "时间管理课程讲的是什么？",
                    ]
                },
                "output": {
                    "chunk_count": 1,
                    "chunks": [
                        {
                            "rank": 1,
                            "file_name": "时间管理必修课.docx",
                        }
                    ],
                },
            },
        ],
    }


def test_query_endpoint_rejects_blank_question():
    from src.api.app import create_app

    client = TestClient(create_app(service=FakeRAGService()))

    response = client.post("/api/rag/query", json={"question": "   "})

    assert response.status_code == 422


def test_stream_endpoint_returns_ordered_ndjson_events():
    import json

    from src.api.app import create_app

    service = FakeRAGService()
    client = TestClient(create_app(service=service))

    response = client.post(
        "/api/rag/query/stream",
        json={
            "question": "时间管理是什么？",
            "with_hybrid": False,
            "with_reranker": True,
            "user_id": "user-1",
            "session_id": "session-1",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/x-ndjson"
    )
    events = [json.loads(line) for line in response.text.splitlines()]
    assert [event["type"] for event in events] == [
        "metadata",
        "token",
        "token",
        "done",
    ]
    assert events[0]["documents"][0]["file_name"] == (
        "时间管理必修课.docx"
    )
    assert events[0]["workflow_trace"][0]["node_id"] == "rewrite_question"
    assert [events[1]["content"], events[2]["content"]] == [
        "这是知识库",
        "给出的回答。",
    ]
    assert events[3]["answer"] == "这是知识库给出的回答。"
    assert events[3]["latency_ms"] == 128.5
    assert events[3]["trace_id"] == "trace-api"
    assert events[3]["workflow_trace"][1]["node_id"] == "retrieve"


def test_stream_endpoint_serializes_runtime_error_as_final_event():
    import json

    from src.api.app import create_app

    class FailingService:
        def stream(self, **_kwargs):
            yield RAGStreamToken(content="部分回答")
            raise RuntimeError("模型连接中断")

    client = TestClient(create_app(service=FailingService()))

    response = client.post(
        "/api/rag/query/stream",
        json={"question": "时间管理是什么？"},
    )

    events = [json.loads(line) for line in response.text.splitlines()]
    assert events == [
        {"type": "token", "content": "部分回答"},
        {"type": "error", "message": "模型连接中断"},
    ]


def test_knowledge_base_rebuild_endpoint_returns_index_counts():
    from src.api.app import create_app

    class FakeKnowledgeBaseService:
        def __init__(self):
            self.calls = 0

        def rebuild(self):
            self.calls += 1
            return IndexBuildResult(document_count=4, chunk_count=223)

    knowledge_base_service = FakeKnowledgeBaseService()
    client = TestClient(
        create_app(
            service=FakeRAGService(),
            knowledge_base_service=knowledge_base_service,
        )
    )

    response = client.post("/api/knowledge-base/rebuild")

    assert response.status_code == 200
    assert response.json() == {"document_count": 4, "chunk_count": 223}
    assert knowledge_base_service.calls == 1


def test_evaluation_endpoint_returns_summary_and_report_paths():
    from src.api.app import create_app

    class FakeEvaluationService:
        def __init__(self):
            self.requests = []

        def evaluate(self, **kwargs):
            self.requests.append(kwargs)
            summary = SummaryScores(
                case_count=2,
                hit_at_k=1.0,
                mrr_at_k=1.0,
                context_precision=0.5,
                context_recall=1.0,
                average_precision_at_k=1.0,
                ndcg_at_k=1.0,
                key_point_recall=0.8,
                answer_similarity=0.9,
                rouge_l=0.6,
                rag_latency_ms=300.0,
                judge_correctness=None,
                judge_faithfulness=None,
                judge_answer_relevancy=None,
            )
            run = EvaluationRun(
                dataset_name="demo_v1",
                source_document="demo",
                generated_at="2026-06-23T00:00:00+00:00",
                configuration={},
                summary=summary,
                cases=(),
            )
            return EvaluationArtifacts(
                run=run,
                reports=EvaluationReports(
                    detail_json=Path("reports/details.json"),
                    summary_csv=Path("reports/summary.csv"),
                ),
            )

    evaluation_service = FakeEvaluationService()
    client = TestClient(
        create_app(
            service=FakeRAGService(),
            knowledge_base_service=object(),
            evaluation_service=evaluation_service,
        )
    )

    response = client.post(
        "/api/evaluations/run",
        json={
            "dataset_path": "eval/datasets/demo.json",
            "with_judge": False,
            "with_ragas": True,
            "publish_to_langfuse": False,
            "with_hybrid": True,
            "with_reranker": False,
        },
    )

    assert response.status_code == 200
    assert response.json()["dataset_name"] == "demo_v1"
    assert response.json()["summary"]["context_recall"] == 1.0
    assert response.json()["detail_report"] == "reports/details.json"
    assert evaluation_service.requests[0]["with_reranker"] is False
    assert evaluation_service.requests[0]["with_ragas"] is True
    assert evaluation_service.requests[0]["publish_to_langfuse"] is False
