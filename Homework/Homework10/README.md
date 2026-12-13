# ML Zoomcamp 2026 — Homework 10: Kubernetes and Model Serving

**Author:** Esila Nur Demirci  
**Program:** DataTalks.Club — Machine Learning Zoomcamp 2026  
**Execution date:** December 13, 2026

## Overview

This project demonstrates reproducible deployment of the course-provided lead-scoring machine learning API using Docker and a local Kubernetes cluster created with kind. The same model and test record were used in both environments to validate prediction consistency and artifact integrity.

## Technology Stack

- Python 3.13.11 (local client), Python 3.11.15 (container)
- FastAPI, Uvicorn, uv
- Docker 29.1.3
- kind v0.33.0, kubectl v1.34.1, Kubernetes v1.37.0
- Windows, PowerShell, WSL2

## Architecture

```mermaid
flowchart TD
    C[Python test client] --> F[kubectl port-forward localhost:9696]
    F -->|Service port 80 resolves to target port 9696| P
    subgraph K[Local Kubernetes cluster]
        S[ClusterIP Service: subscription] -->|app: subscription| P[Pod: FastAPI / ML model]
        D[Deployment: subscription] --> R[ReplicaSet]
        R --> P
        H[HPA: min 1, max 3] -.-> D
        P --> M[Model pipeline and feature defaults]
    end
```

Port forwarding through the Service resource selects a backing Pod; it does not require an external load balancer.

## Repository Structure

```text
Homework10/
├── 05-deployment/       # Course-provided API, model, Dockerfile and test client
├── 10-kubernetes/       # Deployment, Service and HPA manifests
├── results/             # Recorded validation outputs
└── README.md
```

## Reproduction Steps

Run the following commands from the Homework10 directory in PowerShell. Docker must be running, and kind and kubectl must be available on PATH. For new environments, use a kubectl version within one minor version of the Kubernetes server.

### 1. Build and validate the Docker image

```powershell
cd 05-deployment
docker build -t zoomcamp-model:2026-hw10 .
docker run --rm --name mlzoomcamp-hw10-local -p 127.0.0.1:9696:9696 zoomcamp-model:2026-hw10
```

In another terminal, from `05-deployment`:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:9696/health"
python q6_test.py
```

Stop the local container with Ctrl+C before continuing.

### 2. Create the Kubernetes cluster and load the image

```powershell
cd ../10-kubernetes
kind create cluster --name mlzoomcamp-2026
kubectl cluster-info --context kind-mlzoomcamp-2026
kubectl get nodes --context kind-mlzoomcamp-2026
kind load docker-image zoomcamp-model:2026-hw10 --name mlzoomcamp-2026
docker exec mlzoomcamp-2026-control-plane crictl images
```

### 3. Deploy the model

```powershell
kubectl apply -f deployment.yaml --context kind-mlzoomcamp-2026
kubectl rollout status deployment/subscription --context kind-mlzoomcamp-2026 --timeout=180s
kubectl get pods --context kind-mlzoomcamp-2026
kubectl logs deployment/subscription --context kind-mlzoomcamp-2026
```

The Deployment uses one initial replica, port 9696, a `/health` readiness probe, CPU requests/limits of 100m/500m, and memory requests/limits of 64Mi/256Mi.

### 4. Expose and test the service

```powershell
kubectl apply -f service.yaml --context kind-mlzoomcamp-2026
kubectl get service subscription --context kind-mlzoomcamp-2026
kubectl port-forward service/subscription 9696:80 --context kind-mlzoomcamp-2026
```

Keep port forwarding running. In another terminal from `05-deployment`:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:9696/health"
python q6_test.py
```

### 5. Configure Horizontal Pod Autoscaling

Stop port forwarding with Ctrl+C and run from `10-kubernetes`:

```powershell
kubectl apply -f hpa.yaml --context kind-mlzoomcamp-2026
kubectl get hpa subscription-hpa --context kind-mlzoomcamp-2026
kubectl describe hpa subscription-hpa --context kind-mlzoomcamp-2026
kubectl get all --context kind-mlzoomcamp-2026
```

| HPA parameter | Value |
|---|---|
| API | autoscaling/v2 |
| Target | Deployment/subscription |
| Minimum replicas | 1 |
| Maximum replicas | 3 |
| Target CPU utilization | 20% of CPU request |

## Validation Results

| Check | Local Docker | Kubernetes |
|---|---|---|
| Health status | ok | ok |
| Conversion probability | 0.769799 | 0.769799 |
| Conversion | True | True |
| Model SHA256 | Match | Match |
| Feature defaults SHA256 | Match | Match |

**Absolute prediction difference:** 0.000000 (required tolerance: 0.005).

```json
{"conversion_probability": 0.769799, "conversion": true}
```

Model SHA256:
`1646bbdcd38d4f044da6b630c5b332c93a314245a8c21929011c42de51f629f1`

Feature defaults SHA256:
`5cb9195a7a160fdc91a1b8f57172055e33ced1994870742b937d5273f4021c67`

Kubernetes rollout completed successfully. The Pod was Running and Ready (1/1), with zero restarts during observation. The readiness endpoint returned HTTP 200.

## Execution Evidence

- [Local prediction](results/local_prediction.txt) and [health check](results/local_health_check.json)
- [Cluster information](results/cluster_info.txt), [nodes](results/kubernetes_nodes.txt), [default services](results/kubernetes_services.txt)
- [Deployments](results/deployments.txt), [ReplicaSets](results/replicasets.txt), [Pods](results/pods.txt), [application logs](results/deployment_logs.txt)
- [Subscription Service](results/subscription_service.txt)
- [Kubernetes prediction](results/kubernetes_prediction.txt) and [health check](results/kubernetes_health_check.json)
- [HPA status](results/hpa.txt) and [HPA details](results/hpa_details.txt)
- [Final cluster status](results/kubernetes_final_status.txt)

## Known Limitations

- The HPA resource was created successfully, but the Resource Metrics API was unavailable. CPU utilization appeared as `<unknown>` and `ScalingActive` was False. Actual load-driven autoscaling was not validated. A compatible Metrics Server installation and load test would be required to validate it.
- The observed kubectl v1.34.1 and Kubernetes v1.37.0 versions exceed the supported one-minor-version skew. The commands used in this exercise succeeded, but a supported client/server combination is recommended.
- This is a local educational deployment, not a production-readiness, security, high-availability or performance certification.

## Cleanup

```powershell
kind delete cluster --name mlzoomcamp-2026
kind get clusters
docker ps
docker images zoomcamp-model:2026-hw10
```

Cleanup was completed successfully: no kind clusters remained, the homework Docker image was retained, and five unrelated running Docker containers remained unaffected.

## Key Takeaways

- Package model artifacts and dependencies into a reproducible serving environment.
- Validate readiness and prediction consistency before exposing an ML service.
- Use Kubernetes declarative manifests to manage deployment, service discovery and scaling configuration.
- Distinguish successful autoscaler configuration from demonstrated runtime autoscaling.
- Apply these patterns as a foundation for enterprise and on-premises AI serving, with additional security, monitoring and operational controls.

## Acknowledgments

The API, model artifacts, test client and Kubernetes manifests are based on the official [DataTalks.Club Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) 2026 homework materials. This repository documents my local execution, validation and learning outcomes. Thanks to DataTalks.Club and the course team.
