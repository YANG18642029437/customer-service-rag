from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    project_dir: Path
    method_dir: Path
    source_dir: Path
    chroma_dir: Path
    evaluation_dataset_path: Path
    evaluation_reports_dir: Path
    llamaindex_docstore_path: Path
    collection_name: str = "customer-service-rag-demo"
    retrieval_backend: str = "legacy"
    llamaindex_collection_name: str = "customer-service-rag-llamaindex"
    # RAG 主链路模型与切片、召回参数。
    embedding_model: str = "text-embedding-v4"
    chat_model: str = "qwen3.7-plus"
    dashscope_base_url: str = (
        "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_k: int = 4
    hybrid_enabled: bool = True
    bm25_candidate_k: int = 8
    hybrid_candidate_k: int = 12
    hybrid_rrf_k: int = 60
    rerank_enabled: bool = True
    rerank_model: str = "qwen3-rerank"
    rerank_candidate_k: int = 8
    dashscope_rerank_url: str = (
        "https://dashscope.aliyuncs.com/compatible-api/v1/reranks"
    )
    rerank_instruction: str = (
        "Given a web search query, retrieve relevant passages that answer "
        "the query."
    )
    rerank_timeout_seconds: float = 30.0
    # 离线评估中，判断关键点是否被答案覆盖的两个互补阈值。
    key_point_similarity_threshold: float = 0.65
    key_point_text_coverage_threshold: float = 0.75
    # Langfuse 可观测性配置。默认关闭，避免本地测试依赖外部服务。
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "http://localhost:3000"
    langfuse_sample_rate: float = 1.0
    langfuse_redact_inputs: bool = True
    langfuse_input_cost_per_1k: float = 0.0
    langfuse_output_cost_per_1k: float = 0.0
    # RAGAS 语义评估配置。默认关闭，仅在离线评估显式启用。
    ragas_enabled: bool = False
    ragas_metrics: tuple[str, ...] = (
        "faithfulness",
        "response_relevancy",
        "context_precision",
        "context_recall",
    )
    ragas_batch_size: int = 4
    ragas_timeout_seconds: float = 120.0


METHOD_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = METHOD_DIR
load_dotenv(PROJECT_DIR / ".env", override=False)


def _env_bool(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    normalized = raw_value.strip().casefold()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _env_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    try:
        return float(raw_value)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    try:
        return int(raw_value)
    except ValueError:
        return default


def _env_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    values: list[str] = []
    seen: set[str] = set()
    for item in raw_value.split(","):
        value = item.strip()
        if not value or value in seen:
            continue
        seen.add(value)
        values.append(value)
    return tuple(values) or default

settings = Settings(
    project_dir=PROJECT_DIR,
    method_dir=METHOD_DIR,
    source_dir=METHOD_DIR / "source",
    chroma_dir=METHOD_DIR / "data",
    evaluation_dataset_path=(
        METHOD_DIR
        / "eval"
        / "datasets"
        / "customer_service_eval_v1.json"
    ),
    evaluation_reports_dir=METHOD_DIR / "eval" / "reports",
    llamaindex_docstore_path=METHOD_DIR / "data" / "llamaindex-docstore.json",
    retrieval_backend=(
        os.getenv("RAG_RETRIEVAL_BACKEND", "legacy").strip().casefold()
        or "legacy"
    ),
    langfuse_enabled=_env_bool("LANGFUSE_ENABLED", False),
    langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY", "").strip(),
    langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY", "").strip(),
    langfuse_base_url=(
        os.getenv("LANGFUSE_BASE_URL", "http://localhost:3000").strip()
        or "http://localhost:3000"
    ),
    langfuse_sample_rate=max(
        0.0,
        min(1.0, _env_float("LANGFUSE_SAMPLE_RATE", 1.0)),
    ),
    langfuse_redact_inputs=_env_bool("LANGFUSE_REDACT_INPUTS", True),
    langfuse_input_cost_per_1k=max(
        0.0,
        _env_float("LANGFUSE_INPUT_COST_PER_1K", 0.0),
    ),
    langfuse_output_cost_per_1k=max(
        0.0,
        _env_float("LANGFUSE_OUTPUT_COST_PER_1K", 0.0),
    ),
    ragas_enabled=_env_bool("RAGAS_ENABLED", False),
    ragas_metrics=_env_csv(
        "RAGAS_METRICS",
        Settings.ragas_metrics,
    ),
    ragas_batch_size=max(1, _env_int("RAGAS_BATCH_SIZE", 4)),
    ragas_timeout_seconds=max(
        1.0,
        _env_float("RAGAS_TIMEOUT_SECONDS", 120.0),
    ),
)


def require_dashscope_api_key() -> str:
    load_dotenv(settings.project_dir / ".env", override=False)
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "缺少 DASHSCOPE_API_KEY。请在项目根目录 .env 中配置后重试。"
        )
    return api_key
