"""Train the PCB defect detector (YOLO) and log the run to MLflow.

Examples:
    # quick smoke test on a Mac (Apple Silicon GPU)
    python training/train_detector.py --epochs 1 --fraction 0.1 --device mps

    # full run on DTU HPC (see training/hpc/train_detector.lsf)
    python training/train_detector.py --model yolo11s.pt --epochs 100 --device 0
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from ultralytics import YOLO, settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="configs/deeppcb.yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained weights or model yaml")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps", help="'mps' (Mac), '0' (CUDA GPU) or 'cpu'")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of train set to use")
    ap.add_argument("--name", default=None, help="run name")
    ap.add_argument("--experiment", default="pcb-defect-detector")
    args = ap.parse_args()

    # MLflow: local SQLite store by default, override with MLFLOW_TRACKING_URI (e.g. the k8s server later)
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{Path('mlflow.db').resolve()}")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ["MLFLOW_EXPERIMENT_NAME"] = args.experiment
    if args.name:
        os.environ["MLFLOW_RUN"] = args.name
    settings.update({"mlflow": True})

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        fraction=args.fraction,
        project=str(Path("runs/detect").resolve()),  # absolute, else Ultralytics nests it
        name=args.name,
        seed=42,
        deterministic=True,
    )

    metrics = model.val(data=args.data, split="test", device=args.device)
    print(f"TEST mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
