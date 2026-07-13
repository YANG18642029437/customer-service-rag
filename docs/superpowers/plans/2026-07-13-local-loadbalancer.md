# Local LoadBalancer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish the local Web Service to this Mac at `http://localhost:30080` through Docker Desktop's LoadBalancer support.

**Architecture:** Replace the unsuccessful fixed NodePort exposure with a `LoadBalancer` Service whose external Service port is `30080` and whose target remains Nginx's named `http` port. Keep the backend internal and do not add an Ingress or port-forward process.

**Tech Stack:** Kubernetes Service manifests, Docker Desktop Kubernetes, pytest, PyYAML, curl

---

### Task 1: Lock the LoadBalancer contract with a failing test

**Files:**
- Modify: `tests/deployment/test_local_k8s_assets.py:49-52`
- Test: `tests/deployment/test_local_k8s_assets.py`

- [ ] **Step 1: Replace the NodePort assertions**

```python
    # Docker Desktop 通过 LoadBalancer 把固定端口发布到 macOS。
    web_service = by_kind_name[("Service", "customer-service-rag-web")]
    web_port = web_service["spec"]["ports"][0]
    assert web_service["spec"]["type"] == "LoadBalancer"
    assert web_port["port"] == 30080
    assert web_port["targetPort"] == "http"
    assert "nodePort" not in web_port
```

- [ ] **Step 2: Verify RED**

Run:

```bash
uv run pytest tests/deployment/test_local_k8s_assets.py -v
```

Expected: FAIL because the current manifest reports `NodePort`.

### Task 2: Implement and document LoadBalancer access

**Files:**
- Modify: `deploy/k8s/local.yaml:146-159`
- Modify: `README.md:242-252`
- Test: `tests/deployment/test_local_k8s_assets.py`

- [ ] **Step 1: Replace the Web Service exposure**

```yaml
apiVersion: v1
kind: Service
metadata:
  name: customer-service-rag-web
  namespace: customer-service-rag
spec:
  type: LoadBalancer
  selector:
    app: customer-service-rag-web
  ports:
    - name: http
      port: 30080
      targetPort: http
```

- [ ] **Step 2: Replace the README access paragraph**

````markdown
Docker Desktop 通过 `LoadBalancer` 把 Web Service 的固定端口 `30080` 发布到这台 Mac，不需要保持 `kubectl port-forward` 进程运行：

```text
http://localhost:30080
```

检查 Service 的外部地址：

```bash
kubectl -n customer-service-rag get service customer-service-rag-web
```
````

- [ ] **Step 3: Verify GREEN and documentation consistency**

Run:

```bash
uv run pytest tests/deployment/test_local_k8s_assets.py -v
rg -n "LoadBalancer|NodePort|port-forward|localhost:30080" README.md
git diff --check -- README.md deploy/k8s/local.yaml tests/deployment/test_local_k8s_assets.py
```

Expected: focused test passes, LoadBalancer is the primary documented method, and no whitespace errors appear.

### Task 3: Apply and verify the host boundary

**Files:**
- Runtime apply: `deploy/k8s/local.yaml`

- [ ] **Step 1: Apply and inspect the Service**

Run:

```bash
kubectl apply -f deploy/k8s/local.yaml
kubectl -n customer-service-rag get service customer-service-rag-web -o wide
```

Expected: Service type is `LoadBalancer`, external address is available, and the ports include `30080`.

- [ ] **Step 2: Confirm workload and internal health**

Run:

```bash
kubectl -n customer-service-rag rollout status deployment/customer-service-rag-backend --timeout=180s
kubectl -n customer-service-rag rollout status deployment/customer-service-rag-web --timeout=180s
kubectl -n customer-service-rag run loadbalancer-probe --image=curlimages/curl:8.16.0 --restart=Never --rm -i --quiet -- curl --fail --show-error --max-time 10 http://customer-service-rag-web:30080/api/health
```

Expected: rollouts succeed and internal health returns `{"status":"ok"}`.

- [ ] **Step 3: Confirm host access without port-forward**

Run:

```bash
ps -axo pid=,comm=,args= | awk '$2 ~ /kubectl$/ && $0 ~ /port-forward/ && $0 ~ /customer-service-rag/'
curl --fail --show-error --max-time 10 http://localhost:30080/api/health
curl --fail --show-error --max-time 10 -o /dev/null -w 'page_http=%{http_code}\n' http://localhost:30080/
```

Expected: no project port-forward process, health returns `{"status":"ok"}`, and the page returns HTTP 200. If the LoadBalancer remains unavailable, stop without adding another exposure method.

### Task 4: Run regression checks and commit the coherent deployment

**Files:**
- Verify: `tests/deployment/test_local_k8s_assets.py`
- Verify: `deploy/k8s/local.yaml`
- Verify: `README.md`

- [ ] **Step 1: Run all Python tests**

Run:

```bash
uv run pytest -q
```

Expected: all tests pass.

- [ ] **Step 2: Inspect the final diff**

Run:

```bash
git diff --check
git diff -- README.md deploy/k8s/local.yaml tests/deployment/test_local_k8s_assets.py
```

Expected: no whitespace errors and the external access contract consistently uses LoadBalancer port `30080`.

- [ ] **Step 3: Commit the complete local deployment asset set**

```bash
git add .dockerignore Dockerfile.backend Dockerfile.web README.md \
  deploy docs/deployment tests/deployment/test_local_k8s_assets.py
git commit -m "feat: deploy local RAG service with LoadBalancer"
```

Expected: the branch contains a reproducible local Kubernetes deployment and unrelated files remain untouched.
