# Local NodePort Design

## Goal

Allow this Mac to open the local Kubernetes deployment at
`http://localhost:30080` without keeping a `kubectl port-forward` process
running.

## Scope

- Change only the Web Service exposure method.
- Keep the FastAPI backend as an internal `ClusterIP` Service.
- Keep the existing Web and backend images, Deployments, PVCs, and Secret.
- Do not add an Ingress controller or a background port-forward service.

## Design

Change `customer-service-rag-web` from `ClusterIP` to `NodePort`. Its existing
Service port remains `80`, the target remains the Nginx container's named
`http` port, and the fixed host-facing node port is `30080`.

The resulting request path is:

```text
Browser on this Mac
  -> http://localhost:30080
  -> Kubernetes NodePort 30080
  -> customer-service-rag-web Service port 80
  -> Nginx Web Pod
  -> customer-service-rag-backend ClusterIP Service port 8000
  -> FastAPI Pod
```

## Validation

1. Update the deployment asset test first so it requires `type: NodePort` and
   `nodePort: 30080`; confirm the unchanged manifest makes the test fail.
2. Update the Kubernetes manifest and confirm the deployment test passes.
3. Apply the manifest to the current Docker Desktop Kubernetes context.
4. Confirm both Deployments remain available and the Web Service reports
   `80:30080/TCP`.
5. Confirm there is no `kubectl port-forward` process for this project.
6. Request `http://localhost:30080/api/health` from macOS and require HTTP 200.
7. Open `http://localhost:30080` successfully from this Mac.

## Failure Handling

Docker Desktop may keep the NodePort inside its Kubernetes VM instead of
publishing it to macOS. If the Service is correct but localhost cannot connect,
report that runtime boundary explicitly and do not silently switch to
`LoadBalancer`, Ingress, or port-forward. The manifest change can then be
reconsidered with the user.

## Documentation

Update the local Kubernetes section in `README.md` so `NodePort` is the primary
access method and the documented URL remains `http://localhost:30080`.
