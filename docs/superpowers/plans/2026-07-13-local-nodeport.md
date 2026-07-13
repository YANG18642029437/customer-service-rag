# Local NodePort Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose the local Kubernetes Web Service on this Mac at `http://localhost:30080` without a running port-forward process.

**Architecture:** Change only `customer-service-rag-web` from `ClusterIP` to a fixed `NodePort` Service. Nginx remains the sole externally exposed workload and continues proxying `/api` to the internal FastAPI `ClusterIP` Service.

**Tech Stack:** Kubernetes v1 Service manifests, Docker Desktop Kubernetes, pytest, PyYAML, curl

---

### Task 1: Lock the NodePort contract in the deployment test

**Files:**
- Modify: `tests/deployment/test_local_k8s_assets.py:49-53`
- Test: `tests/deployment/test_local_k8s_assets.py`

- [ ] **Step 1: Replace the ClusterIP assertions with the NodePort contract**

```python
    # Web 通过固定 NodePort 暴露到本机，不再依赖长时间运行的 port-forward。
    web_service = by_kind_name[("Service", "customer-service-rag-web")]
    assert web_service["spec"]["type"] == "NodePort"
    assert web_service["spec"]["ports"][0]["nodePort"] == 30080
```

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
uv run pytest tests/deployment/test_local_k8s_assets.py -v
```

Expected: FAIL because the manifest still reports `ClusterIP` instead of `NodePort`.

### Task 2: Implement the Web NodePort Service

**Files:**
- Modify: `deploy/k8s/local.yaml:146-158`
- Test: `tests/deployment/test_local_k8s_assets.py`

- [ ] **Step 1: Change the Web Service to a fixed NodePort**

```yaml
apiVersion: v1
kind: Service
metadata:
  name: customer-service-rag-web
  namespace: customer-service-rag
spec:
  type: NodePort
  selector:
    app: customer-service-rag-web
  ports:
    - name: http
      port: 80
      targetPort: http
      nodePort: 30080
```

- [ ] **Step 2: Run the focused deployment test and verify GREEN**

Run:

```bash
uv run pytest tests/deployment/test_local_k8s_assets.py -v
```

Expected: `1 passed`.

### Task 3: Document the persistent local entry point

**Files:**
- Modify: `README.md:242-254`

- [ ] **Step 1: Replace the port-forward instructions with NodePort access**

Use this text:

````markdown
Web Service 使用固定的 NodePort `30080`，不需要保持 `kubectl port-forward` 进程运行：

```text
http://localhost:30080
```

如果 Docker Desktop 没有把 NodePort 发布到 macOS，请先检查 Service：

```bash
kubectl -n customer-service-rag get service customer-service-rag-web
```
````

- [ ] **Step 2: Check the documentation diff for stale primary instructions**

Run:

```bash
rg -n "NodePort|port-forward|localhost:30080" README.md
git diff --check -- README.md
```

Expected: NodePort is the primary access method, port-forward appears only in troubleshooting context if present, and `git diff --check` emits no errors.

### Task 4: Apply and verify on Docker Desktop Kubernetes

**Files:**
- Runtime apply: `deploy/k8s/local.yaml`

- [ ] **Step 1: Apply the updated manifest**

Run:

```bash
kubectl apply -f deploy/k8s/local.yaml
```

Expected: `service/customer-service-rag-web configured`; existing Deployments and PVCs remain unchanged or configured.

- [ ] **Step 2: Verify the Kubernetes objects remain ready**

Run:

```bash
kubectl -n customer-service-rag rollout status deployment/customer-service-rag-backend --timeout=180s
kubectl -n customer-service-rag rollout status deployment/customer-service-rag-web --timeout=180s
kubectl -n customer-service-rag get service customer-service-rag-web
```

Expected: both rollouts succeed and the Web Service shows `TYPE NodePort` with `80:30080/TCP`.

- [ ] **Step 3: Confirm this project has no port-forward process**

Run:

```bash
ps aux | rg '[k]ubectl.*customer-service-rag.*port-forward' || true
```

Expected: no matching process.

- [ ] **Step 4: Verify host access through NodePort**

Run:

```bash
curl --fail --show-error --max-time 10 http://localhost:30080/api/health
curl --fail --show-error --max-time 10 -o /dev/null http://localhost:30080/
```

Expected: health returns `{"status":"ok"}` and the page request exits successfully. If localhost cannot connect while Kubernetes reports the correct NodePort, stop and report the Docker Desktop host-publishing limitation without silently changing exposure methods.

### Task 5: Run regression checks and record the change

**Files:**
- Verify: `tests/deployment/test_local_k8s_assets.py`
- Verify: `deploy/k8s/local.yaml`
- Verify: `README.md`

- [ ] **Step 1: Run the complete Python test suite**

Run:

```bash
uv run pytest -q
```

Expected: all tests pass.

- [ ] **Step 2: Validate whitespace and inspect the scoped diff**

Run:

```bash
git diff --check
git diff -- tests/deployment/test_local_k8s_assets.py deploy/k8s/local.yaml README.md
```

Expected: no whitespace errors and the behavior change is limited to the Web exposure contract and its documentation.

- [ ] **Step 3: Commit the coherent local Kubernetes deployment asset set**

```bash
git add .dockerignore Dockerfile.backend Dockerfile.web README.md \
  deploy docs/deployment tests/deployment/test_local_k8s_assets.py
git commit -m "feat: expose local web service with NodePort"
```

Expected: one commit containing the complete local deployment baseline together
with the tested NodePort contract. Unrelated files remain untouched.
