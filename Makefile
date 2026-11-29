.PHONY: setup toy bird test lint eval-local eval-claude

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

eval-claude:    ## frontier baseline on 100 BIRD questions (needs Anthropic credentials)
	python -m eval.run_eval --backend claude --model claude-opus-5-5 --data bird --limit 100
