# Customer Service RAG

这是一个从课程知识库 Demo 抽取出来的客服 RAG 项目骨架。当前入口是 FastAPI 和 Web 调试台，适合把 FAQ、售后政策、物流规则、退款规则、账号安全说明等客服资料放入 `source/` 后，构建本地向量库并进行问答。

## 当前架构

```text
src/api
  -> src/services
  -> src/workflows
  -> src/interfaces
  -> src/domain

src/adapters
  -> Chroma / DashScope / legacy retrieval / LlamaIndex
```

目录职责：

- `src/domain/`：项目自己的数据模型，不依赖 LangChain、LlamaIndex、FastAPI 或 Chroma。
- `src/interfaces/`：抽象能力接口，例如 Retriever、AnswerGenerator、KnowledgeIndexer。
- `src/services/`：知识库构建、问答、评估这些业务服务。
- `src/workflows/`：LangGraph 的 RAG 状态、节点和工作流。
- `src/adapters/`：外部技术实现，包括 Chroma、阿里百炼、legacy 检索和 LlamaIndex。
- `src/api/`：FastAPI 应用、路由和请求响应模型。
- `src/evaluation/`：评估数据加载、指标计算、运行器和报告输出。
- `web/`：本地客服 RAG 调试台页面。

## 环境配置

复制环境变量示例：

```bash
cp .env.example .env
```

在 `.env` 中配置百炼 API Key：

```dotenv
DASHSCOPE_API_KEY=你的百炼APIKey
RAG_RETRIEVAL_BACKEND=legacy
```

如需开启 Langfuse 监控和 RAGAS 离线评估，可以继续配置：

```dotenv
LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=pk-lf-customer-service-rag-local
LANGFUSE_SECRET_KEY=sk-lf-customer-service-rag-local
LANGFUSE_BASE_URL=http://localhost:3001
LANGFUSE_SAMPLE_RATE=1.0
LANGFUSE_REDACT_INPUTS=true
LANGFUSE_INPUT_COST_PER_1K=0
LANGFUSE_OUTPUT_COST_PER_1K=0

RAGAS_ENABLED=true
RAGAS_METRICS=faithfulness,response_relevancy,context_precision,context_recall
RAGAS_BATCH_SIZE=4
RAGAS_TIMEOUT_SECONDS=120
```

可选后端：

- `legacy`：默认，使用向量检索 + BM25 + RRF + reranker 链路。
- `llamaindex`：使用 LlamaIndex IngestionPipeline 与 LlamaIndex Retriever。

同步依赖：

```bash
uv sync
npm install --prefix web
```

## 启动本地 Langfuse

本地 Langfuse 使用独立 Docker Compose 文件：

```bash
docker compose -f docker-compose.langfuse.yml up -d
```

访问地址：

```text
http://localhost:3001
```

本地初始化账号：

```text
admin@example.com
local-langfuse-admin
```

本地项目 SDK Key 已写入 `.env.example`。如需重新生成生产用密钥，请在部署环境中设置：

```bash
LANGFUSE_ENCRYPTION_KEY=$(openssl rand -hex 32)
```

## 准备客服知识库

把客服资料放入：

```text
source/
```

仓库内只提交了一份合成演示素材：

```text
source/customer_service_faq.sample.md
```

当前支持：

```text
.md
.docx
.xlsx
```

建议先准备一份类似这样的 Markdown：

```markdown
# 售后规则

签收后发现商品破损，请在 48 小时内联系客服。
请提供订单号、外包装照片、商品破损照片和快递面单照片。
核验通过后，可为用户安排补发、换货或退款。
```

`source/` 下的真实业务资料默认不提交 Git。

## 启动后端

```bash
uv run python -m uvicorn src.api.app:app --reload --host 127.0.0.1 --port 8000
```

健康检查：

```bash
curl http://127.0.0.1:8000/api/health
```

接口文档：

```text
http://127.0.0.1:8000/docs
```

## 构建知识库

启动 FastAPI 后，通过管理接口重建索引：

```bash
curl -X POST http://127.0.0.1:8000/api/knowledge-base/rebuild
```

Chroma 数据直接写入：

```text
data/
```

`data/` 是运行产物，不提交 Git。

## 问答

非流式接口：

```bash
curl -X POST http://127.0.0.1:8000/api/rag/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "签收后发现商品破损怎么办？",
    "with_hybrid": true,
    "with_reranker": true
  }'
```

流式接口：

```text
POST /api/rag/query/stream
```

## 启动 Web 调试台

```bash
npm run dev --prefix web
```

Vite 会把 `/api` 代理到：

```text
http://127.0.0.1:8000
```

页面支持：

- 流式回答
- Hybrid 检索开关
- Reranker 开关
- Top-K 证据片段查看
- BM25 / vector 来源、rank 和 rerank score 展示

## 部署到本地 Kubernetes

当前部署方式面向 Docker Desktop Kubernetes：后端以单副本运行，Chroma 数据和原始知识资料分别挂载到 PVC，Web 由 Nginx 提供并代理 `/api`。Langfuse 与 RAGAS 默认关闭。

构建本地镜像：

```bash
docker build -f Dockerfile.backend -t customer-service-rag-backend:local .
docker build -f Dockerfile.web -t customer-service-rag-web:local .
```

创建 Namespace 和 Secret。Secret 直接读取被 Git 忽略的 `.env`，不会把 API Key 写入清单：

```bash
kubectl create namespace customer-service-rag \
  --dry-run=client -o yaml | kubectl apply -f -

kubectl -n customer-service-rag create secret generic \
  customer-service-rag-env \
  --from-env-file=.env \
  --dry-run=client -o yaml | kubectl apply -f -
```

部署并等待就绪：

```bash
kubectl apply -f deploy/k8s/local.yaml
kubectl -n customer-service-rag rollout status \
  deployment/customer-service-rag-backend --timeout=180s
kubectl -n customer-service-rag rollout status \
  deployment/customer-service-rag-web --timeout=180s
```

Docker Desktop 通过 `LoadBalancer` 把 Web Service 的固定端口 `30080` 发布到这台 Mac，不需要保持 `kubectl port-forward` 进程运行：

```text
http://localhost:30080
```

检查 Service 的外部地址：

```bash
kubectl -n customer-service-rag get service customer-service-rag-web
```

首次部署后构建知识库：

```bash
backend_pod=$(kubectl -n customer-service-rag get pod \
  -l app=customer-service-rag-backend \
  -o jsonpath='{.items[0].metadata.name}')

kubectl -n customer-service-rag cp \
  /path/to/local/source/. \
  "$backend_pod":/app/source

curl -X POST http://localhost:30080/api/knowledge-base/rebuild
```

`/app/source` 使用独立的 `customer-service-rag-source` PVC，原始资料不会进入镜像或 Git，Pod 重启后仍保留。当前支持 `.md`、`.docx` 和 `.xlsx`。

检查状态和日志：

```bash
kubectl -n customer-service-rag get pods,pvc,services
kubectl -n customer-service-rag logs \
  deployment/customer-service-rag-backend --tail=200
```

如需完整移除本地部署：

```bash
kubectl delete namespace customer-service-rag
```

## 运行评估

项目内置一份客服场景评估样例：

```text
eval/datasets/customer_service_eval_v1.json
```

也可以从 `source/` 下的 Excel 知识库生成评估集：

```bash
uv run python -m src.evaluation.excel_dataset_generator \
  --source source/sample_customer_service_knowledge.xlsx \
  --output eval/datasets/knowledge_excel_eval_v1.json \
  --dataset-name knowledge_excel_eval_v1 \
  --max-items 12
```

通过 FastAPI 运行评估：

```bash
curl -X POST http://127.0.0.1:8000/api/evaluations/run \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_path": "eval/datasets/customer_service_eval_v1.json",
    "with_judge": false,
    "with_ragas": false,
    "publish_to_langfuse": false,
    "with_hybrid": true,
    "with_reranker": true
  }'
```

开启 RAGAS 并把单题分数写回 Langfuse：

```bash
curl -X POST http://127.0.0.1:8000/api/evaluations/run \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_path": "eval/datasets/customer_service_eval_v1.json",
    "with_judge": false,
    "with_ragas": true,
    "publish_to_langfuse": true,
    "with_hybrid": true,
    "with_reranker": true
  }'
```

报告输出到：

```text
eval/reports/
```

Langfuse 页面用于查看 RAG trace、单题 scores、低分样本筛选和趋势分析；`eval/reports/` 中的 JSON/CSV 报告用于本地归档、评审和版本对比。

## 切换 LlamaIndex 后端

启动时设置：

```bash
RAG_RETRIEVAL_BACKEND=llamaindex \
uv run python -m uvicorn src.api.app:app --reload --host 127.0.0.1 --port 8000
```

切换后需要重新构建索引：

```bash
curl -X POST http://127.0.0.1:8000/api/knowledge-base/rebuild
```

LlamaIndex 使用独立 collection：

```text
customer-service-rag-llamaindex
```

默认 legacy collection：

```text
customer-service-rag-demo
```

## 测试

后端：

```bash
uv run pytest -q
```

前端：

```bash
npm run test --prefix web
npm run lint --prefix web
npm run build --prefix web
```

自动化测试使用假模型和临时 Chroma，不会调用真实百炼 API。
