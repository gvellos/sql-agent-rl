# Quality Inspection Platform

Edge-deployed visual defect detection for production lines, with a self-improving MLOps loop, Kubernetes orchestration, and an AI agent for quality engineers.

> Status: **Phase 1, detector baseline** 🚧

## Architecture

```
 FACTORY EDGE                                      CENTRAL PLATFORM (Kubernetes)
┌──────────────────────────────────┐            ┌─────────────────────────────────────┐
│ Camera simulator                 │            │ Ingestion API ──► Postgres + MinIO  │
│ Defect detector (ONNX, INT8)     │──MQTT────► │ Active-learning selector            │
│ Anomaly model (unknown defects)  │            │ Label Studio (VLM pre-labels)       │
│ PASS / FAIL + alert              │            │ Retraining (HPC) ► MLflow registry  │
└──────────────────────────────────┘            │ Prometheus + Grafana                │
            ▲      OTA model update             │ AI agent for quality engineers      │
            └───────────────────────────────────└─────────────────────────────────────┘
```

## Roadmap

- [ ] **Phase 1** (W1–3): data pipeline, YOLO baseline, anomaly model, inference API
- [ ] **Phase 2** (W4–5): edge inference, INT8 quantisation, line simulator, MQTT
- [ ] **Phase 3** (W6–7): Kubernetes (k3d + Helm), k3s edge nodes, OTA model updates
- [ ] **Phase 4** (W8–9): drift detection, active learning, automated retraining with eval gate
- [ ] **Phase 5** (W10–11): AI agent with tools + agent eval suite
- [ ] **Phase 6** (W12): demo video, results, write-up

## Quickstart

```bash
# Apple Silicon: use a native arm64 Python (e.g. Homebrew), not an x86 Anaconda
python3.12 -m venv .venv && source .venv/bin/activate
make setup          # install dependencies
make data           # download DeepPCB + convert to YOLO format
make train-smoke    # 1-epoch sanity check on Mac (MPS)
make mlflow         # browse experiments at http://localhost:5000
```

Full training on DTU HPC: `bsub < training/hpc/train_detector.lsf`

## Dataset

[DeepPCB](https://github.com/tangsanli5201/DeepPCB): 1,500 PCB image pairs (640×640), 6 defect classes:
open, short, mousebite, spur, copper, pin-hole. Each defective image has a defect-free template, which is used for the anomaly model.

## Repo layout

| Path | Purpose |
|---|---|
| `training/` | data conversion, detector/anomaly training, HPC job scripts |
| `edge/` | edge inference service, camera simulator |
| `services/` | ingestion API, active learning, agent |
| `deploy/` | Helm charts (central), k3s manifests (edge) |
| `monitoring/` | Grafana dashboards, Prometheus config |
| `configs/` | dataset & training configs |
