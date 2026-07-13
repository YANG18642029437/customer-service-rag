# Local Kubernetes Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run the complete React + FastAPI + persistent Chroma application on the local Docker Desktop Kubernetes cluster.

**Architecture:** Build separate backend and Web/Nginx images. Deploy one backend replica with PVCs at `/app/source` and `/app/data`, keep the backend internal with ClusterIP, and publish the Web Service to macOS with a Docker Desktop LoadBalancer on `30080`; create the DashScope Secret from ignored local `.env`.

**Tech Stack:** Docker, Python 3.12, uv, FastAPI, React, Nginx, Kubernetes, Chroma, DashScope.

---

### Task 1: Define deployable artifact contracts

**Files:**
- Create: `tests/deployment/test_local_k8s_assets.py`
- Create: `.dockerignore`
- Create: `Dockerfile.backend`
- Create: `Dockerfile.web`
- Create: `deploy/nginx.conf`
- Create: `deploy/k8s/local.yaml`

- [ ] **Step 1: Write the failing deployment asset test**

```python
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_local_k8s_assets_define_complete_runtime() -> None:
    backend = (ROOT / "Dockerfile.backend").read_text()
    web = (ROOT / "Dockerfile.web").read_text()
    nginx = (ROOT / "deploy/nginx.conf").read_text()
    resources = list(yaml.safe_load_all((ROOT / "deploy/k8s/local.yaml").read_text()))

    assert "uvicorn" in backend
    assert "npm run build" in web
    assert "proxy_pass http://customer-service-rag-backend:8000" in nginx
    by_kind_name = {(item["kind"], item["metadata"]["name"]): item for item in resources}
    assert ("PersistentVolumeClaim", "customer-service-rag-data") in by_kind_name
    web_service = by_kind_name[("Service", "customer-service-rag-web")]
    assert web_service["spec"]["type"] == "LoadBalancer"
    assert web_service["spec"]["ports"][0]["port"] == 30080
    backend_deployment = by_kind_name[("Deployment", "customer-service-rag-backend")]
    container = backend_deployment["spec"]["template"]["spec"]["containers"][0]
    assert container["envFrom"][0]["secretRef"]["name"] == "customer-service-rag-env"
```

- [ ] **Step 2: Run the test and verify RED**

Run: `uv run pytest tests/deployment/test_local_k8s_assets.py -q`

Expected: FAIL because the deployment asset files do not exist.

- [ ] **Step 3: Add the minimal Docker, Nginx, and Kubernetes assets**

Backend image requirements: copy `pyproject.toml`, `uv.lock`, `src`, and `eval`; exclude `source` from the build context, create an empty `/app/source` mount point, run `uv sync --frozen --no-dev`, and start Uvicorn on `0.0.0.0:8000`.

Web image requirements: build `web` with `npm ci && npm run build`; copy `dist` into Nginx; use `deploy/nginx.conf`.

Kubernetes requirements: Namespace, source/data PVCs, backend Deployment/ClusterIP Service, Web Deployment/LoadBalancer Service on port `30080`, Secret reference, probes, `/app/source` and `/app/data` volume mounts, and one backend replica.

- [ ] **Step 4: Run the test and verify GREEN**

Run: `uv run pytest tests/deployment/test_local_k8s_assets.py -q`

Expected: `1 passed`.

### Task 2: Build and statically validate images/manifests

**Files:**
- Modify only if validation exposes a defect: `Dockerfile.backend`, `Dockerfile.web`, `deploy/nginx.conf`, `deploy/k8s/local.yaml`

- [ ] **Step 1: Build both images**

```bash
docker build -f Dockerfile.backend -t customer-service-rag-backend:local .
docker build -f Dockerfile.web -t customer-service-rag-web:local .
```

Expected: both builds exit 0 on `linux/arm64`.

- [ ] **Step 2: Validate Kubernetes YAML locally**

Run: `kubectl apply --dry-run=client -f deploy/k8s/local.yaml`

Expected: every resource reports configured/created under dry-run.

- [ ] **Step 3: Run full repository tests**

```bash
uv run pytest -q
npm test --prefix web
npm run build --prefix web
```

Expected: all Python and Web tests pass; Web production build succeeds.

### Task 3: Deploy and verify the real runtime

**Files:**
- No tracked file changes; `.env` remains ignored.

- [ ] **Step 1: Create namespace and Secret without printing values**

```bash
kubectl apply -f deploy/k8s/local.yaml
kubectl -n customer-service-rag create secret generic customer-service-rag-env \
  --from-env-file=.env --dry-run=client -o yaml | kubectl apply -f -
kubectl -n customer-service-rag rollout restart deployment/customer-service-rag-backend
```

- [ ] **Step 2: Wait for both deployments**

```bash
kubectl -n customer-service-rag rollout status deployment/customer-service-rag-backend --timeout=180s
kubectl -n customer-service-rag rollout status deployment/customer-service-rag-web --timeout=180s
kubectl -n customer-service-rag get service customer-service-rag-web
```

- [ ] **Step 3: Verify health and build the knowledge base**

```bash
curl --fail http://localhost:30080/api/health
curl --fail -X POST http://localhost:30080/api/knowledge-base/rebuild
```

- [ ] **Step 4: Verify a real RAG query**

```bash
curl --fail -X POST http://localhost:30080/api/rag/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"签收后发现商品破损怎么办？","with_hybrid":true,"with_reranker":true}'
```

Expected: non-empty `answer`, at least one `documents` item, and workflow steps ending in `generate`.

### Task 4: Document operations and learning evidence

**Files:**
- Modify: `README.md`
- Modify: `/Users/yangyongxiang/Desktop/code/my_workspace/learning-labs/customer-service-rag-from-zero/notes.md`

- [ ] **Step 1: Add exact local Kubernetes build, deploy, rebuild, access, log, and cleanup commands to README**

- [ ] **Step 2: Record commands, results, resource names, access URL, and current learning checkpoint in notes**

- [ ] **Step 3: Re-run health and Git scope verification**

Run: `curl --fail http://localhost:30080/api/health && git status --short`

Expected: health succeeds; Git shows only intended deployment and documentation files.
