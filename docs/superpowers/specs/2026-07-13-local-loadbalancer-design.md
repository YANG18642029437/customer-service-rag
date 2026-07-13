# Local LoadBalancer Design

## Goal

Expose the Web Service to this Mac at `http://localhost:30080` without a
long-running `kubectl port-forward` process. This replaces the attempted
NodePort approach, which works inside Kubernetes but is not published by the
current Docker Desktop control-plane container.

## Design

Change only `customer-service-rag-web` to `type: LoadBalancer`. Set its Service
port to `30080` and keep `targetPort: http`, which routes traffic to Nginx on
container port 80. Do not declare a fixed `nodePort`; Docker Desktop owns the
host-side LoadBalancer publication.

The backend remains an internal `ClusterIP` Service. Nginx remains the only
externally exposed workload and continues proxying `/api` to FastAPI.

```text
Browser on this Mac
  -> http://localhost:30080
  -> Docker Desktop LoadBalancer
  -> customer-service-rag-web Service port 30080
  -> Nginx Web Pod port 80
  -> customer-service-rag-backend ClusterIP port 8000
  -> FastAPI Pod
```

## Validation

1. Change the deployment test first to require `LoadBalancer`, Service port
   `30080`, and target port `http`; verify it fails against the NodePort
   manifest.
2. Update the manifest and verify the focused deployment test passes.
3. Apply the manifest and require the Service to report an external address.
4. Confirm Kubernetes-internal health remains successful.
5. Confirm `http://localhost:30080/api/health` and the Web page respond from
   macOS without a project port-forward process.
6. Run the full Python test suite.

## Failure Handling

If the LoadBalancer remains pending or macOS still cannot connect, stop and
report the Docker Desktop boundary. Do not silently add Ingress, recreate the
cluster, or restore port-forward.

## Documentation

Update the local Kubernetes section in `README.md` so `LoadBalancer` is the
primary access method and the documented URL remains
`http://localhost:30080`.
