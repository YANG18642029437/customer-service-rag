"""验证本地 Kubernetes 部署资产完整表达了项目的运行边界。

这个测试先于 Dockerfile 和 Kubernetes 清单创建，用来固定以下业务要求：
前端必须代理后端 API，后端必须持久化 Chroma，并且敏感配置只能来自 Secret。
"""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def test_local_k8s_assets_define_complete_runtime() -> None:
    """确保本地部署同时包含后端、Web、PVC、Secret 引用和访问入口。"""

    # 准备阶段：读取即将实现的容器和 Kubernetes 配置。
    backend = (ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
    web = (ROOT / "Dockerfile.web").read_text(encoding="utf-8")
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    nginx = (ROOT / "deploy/nginx.conf").read_text(encoding="utf-8")
    manifest = ROOT / "deploy/k8s/local.yaml"
    resources = list(
        yaml.safe_load_all(manifest.read_text(encoding="utf-8"))
    )

    # 执行阶段：按资源类型和名称建立索引，便于检查关键部署对象。
    by_kind_name = {
        (resource["kind"], resource["metadata"]["name"]): resource
        for resource in resources
        if resource
    }

    # 断言阶段：两个镜像必须分别启动 FastAPI 和构建 React。
    assert "uvicorn" in backend
    assert "npm run build" in web
    assert "proxy_pass http://customer-service-rag-backend:8000" in nginx

    # 私有知识资料只能从 PVC 注入，不能进入 Docker 构建上下文或镜像层。
    assert "source" in dockerignore.splitlines()
    assert "COPY source" not in backend
    assert "mkdir -p /app/data /app/source" in backend

    # Chroma 数据必须落入 PVC，Pod 重启后不能丢失索引。
    assert (
        "PersistentVolumeClaim",
        "customer-service-rag-data",
    ) in by_kind_name
    assert (
        "PersistentVolumeClaim",
        "customer-service-rag-source",
    ) in by_kind_name

    # Docker Desktop 通过 LoadBalancer 把固定端口发布到 macOS。
    web_service = by_kind_name[("Service", "customer-service-rag-web")]
    web_port = web_service["spec"]["ports"][0]
    assert web_service["spec"]["type"] == "LoadBalancer"
    assert web_port["port"] == 30080
    assert web_port["targetPort"] == "http"
    assert "nodePort" not in web_port

    # 后端配置必须引用 Secret，禁止把 API Key 写入清单。
    backend_deployment = by_kind_name[
        ("Deployment", "customer-service-rag-backend")
    ]
    assert backend_deployment["spec"]["replicas"] == 1
    backend_container = backend_deployment["spec"]["template"]["spec"][
        "containers"
    ][0]
    assert backend_container["envFrom"][0]["secretRef"]["name"] == (
        "customer-service-rag-env"
    )
    assert backend_container["volumeMounts"] == [
        {"name": "data", "mountPath": "/app/data"},
        {"name": "source", "mountPath": "/app/source"},
    ]
    assert backend_deployment["spec"]["template"]["spec"]["volumes"] == [
        {
            "name": "data",
            "persistentVolumeClaim": {
                "claimName": "customer-service-rag-data"
            },
        },
        {
            "name": "source",
            "persistentVolumeClaim": {
                "claimName": "customer-service-rag-source"
            },
        },
    ]

    # 两个工作负载都必须显式使用本地镜像标签。
    assert backend_container["image"] == "customer-service-rag-backend:local"
    assert backend_container["imagePullPolicy"] == "IfNotPresent"
    web_deployment = by_kind_name[("Deployment", "customer-service-rag-web")]
    web_container = web_deployment["spec"]["template"]["spec"][
        "containers"
    ][0]
    assert web_container["image"] == "customer-service-rag-web:local"
    assert web_container["imagePullPolicy"] == "IfNotPresent"
