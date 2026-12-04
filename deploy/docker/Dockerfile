# Two small images from one file (no GPU, no training code, no data):
#   docker build -f deploy/docker/Dockerfile --target sandbox -t sql-agent-sandbox:dev .
#   docker build -f deploy/docker/Dockerfile --target api     -t sql-agent-api:dev .
# The databases and question files are mounted read-only at run time (deploy/k8s), never baked in.

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY deploy/docker/requirements-serve.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt \
 && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY sql_agent/ sql_agent/
USER 10001

# The only service that opens the databases and runs the model's SQL.
FROM base AS sandbox
COPY sandbox/ sandbox/
ENV SANDBOX_DB_ROOTS=/data/databases/bird:/data/databases/toy
EXPOSE 8090
CMD ["uvicorn", "sandbox.app:app", "--host", "0.0.0.0", "--port", "8090"]

# The agent loop, the streaming API and the chat UI; sends all SQL to the sandbox.
FROM base AS api
COPY api/ api/
COPY ui/ ui/
ENV SQL_AGENT_EXAMPLES=/data/questions/bird-dev.json:/data/questions/toy.json
EXPOSE 8080
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8080"]
