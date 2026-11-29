.PHONY: setup data train-smoke train mlflow test lint

setup:
	pip install -r requirements.txt

data:
	bash scripts/download_deeppcb.sh
	python training/data/convert_deeppcb.py

train-smoke:
	python training/train_detector.py --epochs 1 --fraction 0.1 --device mps --name smoke

train:
	python training/train_detector.py --epochs 50 --device mps

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

test:
	pytest -q

lint:
	ruff check .
