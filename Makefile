.PHONY: setup toy bird test lint eval-local eval-claude eval-hpc report train-report api sandbox k8s-up k8s-check k8s-down

report:         ## compare all evaluation runs (see eval/report.py for more views)
	python -m eval.report

setup:
	pip install -r requirements.txt

toy:            ## build the small local test database
	python scripts/make_toy_db.py

bird:           ## download the BIRD dev benchmark (~1.4 GB unzipped)
	bash scripts/download_bird.sh

test:
	pytest -q

lint:
	ruff check .

eval-local:     ## small model via Ollama on the toy DB
	python -m eval.run_eval --backend openai --model llama3.2 --data toy

eval-claude:    ## optional paid baseline on 100 BIRD questions (needs Anthropic credentials)
	python -m eval.run_eval --backend claude --model claude-opus-5-5 --data bird --limit 100

DATA ?= toy
eval-hpc:       ## model served on DTU HPC through the SSH tunnel (see scripts/hpc.sh)
	@MODEL=$$(curl -sf localhost:8000/v1/models | python -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])") \
		|| { echo "No model at localhost:8000. Is 'bash scripts/hpc.sh tunnel' running?"; exit 1; }; \
	OPENAI_BASE_URL=http://localhost:8000/v1 python -m eval.run_eval --backend openai \
		--model $$MODEL --data $(DATA) $(if $(SAMPLE),--sample $(SAMPLE)) $(if $(RESUME),--resume $(RESUME)) --workers 8

RUN ?= grpo-v1
train-report:   ## fetch a GRPO run from the HPC, print its curves and write docs/training-<run>.svg
	bash scripts/hpc.sh fetch
	python -m eval.report train $(RUN) --svg docs/training-$(RUN).svg

api:            ## agent API + UI on :8080 (models: SQL_AGENT_MODELS; SQL_AGENT_SANDBOX_URL to use the sandbox)
	uvicorn api.app:app --port 8080

sandbox:        ## SQL sandbox service on :8090 (then: SQL_AGENT_SANDBOX_URL=http://localhost:8090 make api)
	uvicorn sandbox.app:app --port 8090

k8s-up:         ## local Kubernetes (kind in Colima): build, load and deploy the API + sandbox on :8080
	bash scripts/k8s.sh up

k8s-check:      ## security checks on the running cluster (network policy, read-only, non-root)
	bash scripts/k8s.sh check

k8s-down:       ## delete the local cluster
	bash scripts/k8s.sh down
