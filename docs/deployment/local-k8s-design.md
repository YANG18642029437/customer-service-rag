# 本地 Kubernetes 完整部署设计

## 目标

在当前 Docker Desktop Kubernetes 集群中运行完整的 Customer Service RAG：浏览器可以打开 Web 调试台，后端可以构建持久化 Chroma 知识库，并使用百炼完成真实检索问答。

## 架构

```text
浏览器 localhost:30080
  -> Web Service / Nginx
      -> / 静态 React 页面
      -> /api 反向代理到 Backend Service
          -> FastAPI Pod
              -> /app/source PVC（本地导入的原始资料）
              -> /app/data PVC（Chroma 持久化索引）
              -> DashScope API（Embedding / Rewrite / Rerank / Generate）
```

## 组件边界

- 后端镜像：Python 3.12、项目依赖、`src/` 和评估样例；启动 `uvicorn src.api.app:app`。知识资料仅通过 `/app/source` PVC 注入，不进入镜像。
- Web 镜像：Node 构建 React，Nginx 提供静态文件并把 `/api` 转发给后端 Service。
- Kubernetes Namespace：`customer-service-rag`，隔离本项目资源。
- Secret：从本机 `.env` 临时创建，清单中不保存明文。
- PVC：使用默认 `standard` StorageClass；`customer-service-rag-source` 挂载 `/app/source`，`customer-service-rag-data` 挂载 `/app/data`。
- Service：后端使用 ClusterIP；Web 使用 LoadBalancer，由 Docker Desktop 把 Service 端口 `30080` 发布到 macOS。

## 运行约束

- 后端保持一个副本，因为当前 Chroma 使用进程内 `PersistentClient` 写同一目录。
- 第一轮关闭 Langfuse 和 RAGAS；它们不参与核心问答。
- 镜像使用本地标签和 `IfNotPresent`，优先复用 Docker Desktop 本地镜像。
- Docker Desktop 为 LoadBalancer Service 提供宿主机代理；无需保持 `kubectl port-forward` 进程运行。
- 健康检查使用 `/api/health`，知识库索引由部署后显式调用 `/api/knowledge-base/rebuild` 创建。

## 错误处理

- Pod 未就绪：通过 readiness/liveness probe、`kubectl describe` 和容器日志定位。
- 镜像不可见：检查 Docker Desktop Kubernetes 的本地镜像共享；必要时把精确标签导入节点 containerd。
- Key 无效：知识库重建或问答会返回百炼鉴权错误；Secret 内容不输出。
- 索引不存在：先调用 rebuild；PVC 保证重启后索引仍存在。

## 验收标准

1. 后端和 Web Deployment 均为 Available。
2. `http://localhost:30080/api/health` 返回 `{"status":"ok"}`。
3. rebuild 接口返回文档数和 chunk 数。
4. 客服问题返回非空答案、证据列表和 workflow trace。
5. 后端 Pod 重启后健康检查仍通过，原始资料和 Chroma 索引均保留。
