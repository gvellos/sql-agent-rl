#!/usr/bin/env bash
# Local Kubernetes (kind inside Colima, all free) for the agent API and the SQL sandbox.
# The model stays on DTU HPC: start it with `LORA=grpo-v3 bash scripts/hpc.sh serve` and
# `bash scripts/hpc.sh tunnel` (Mac port 8000); the cluster reaches it through deploy/k8s/model.yaml.
#
#   bash scripts/k8s.sh up        start Colima, create the cluster, build + load images, deploy
#   bash scripts/k8s.sh deploy    rebuild the images and roll them out (after a code change)
#   bash scripts/k8s.sh status    pods, services, and the API's health
#   bash scripts/k8s.sh check     the security checks: network policy, read-only files, non-root
#   bash scripts/k8s.sh down      delete the cluster (and stop Colima with STOP_VM=1)
#
# Then open http://localhost:8080 (chat UI) or call the API there.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
CLUSTER=sql-agent
NS=sql-agent
CTX="kind-$CLUSTER"
K=(kubectl --context "$CTX" -n "$NS")
TAG="${TAG:-dev}"

need() { command -v "$1" >/dev/null || { echo "Missing '$1'. Install: brew install colima docker docker-buildx kind kubectl"; exit 1; }; }

vm_up() {
  need colima; need docker
  colima status >/dev/null 2>&1 || colima start --cpu 4 --memory 3 --disk 30 --vm-type vz --mount-type virtiofs
}

cluster_up() {
  need kind; need kubectl
  if ! kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
    [ -d "$HERE/data/bird/dev/dev_databases" ] || { echo "No BIRD dev data. Run: make bird"; exit 1; }
    sed "s#__DATA_DIR__#$HERE/data#" "$HERE/deploy/k8s/kind-config.yaml" > "$HERE/.kind-config.yaml"
    kind create cluster --config "$HERE/.kind-config.yaml" --wait 120s
    rm -f "$HERE/.kind-config.yaml"
  fi
}

build() {
  for target in sandbox api; do
    docker build -q -f "$HERE/deploy/docker/Dockerfile" --target "$target" -t "sql-agent-$target:$TAG" "$HERE"
    kind load docker-image --name "$CLUSTER" "sql-agent-$target:$TAG"
  done
}

deploy() {
  kubectl --context "$CTX" apply -k "$HERE/deploy/k8s"
  "${K[@]}" rollout restart deployment/sandbox deployment/agent-api >/dev/null
  "${K[@]}" rollout status deployment/sandbox --timeout=120s
  "${K[@]}" rollout status deployment/agent-api --timeout=120s
}

status() {
  "${K[@]}" get pods,svc -o wide
  echo
  curl -sf localhost:8080/api/health && echo || echo "API not reachable on localhost:8080"
  curl -sf -m 3 localhost:8000/v1/models >/dev/null && echo "Model tunnel (Mac :8000): up" \
    || echo "Model tunnel (Mac :8000): down. Start: bash scripts/hpc.sh serve / tunnel"
}

# Python that tries each connection and prints whether it got through (any HTTP answer counts).
REACH='
import httpx, time
time.sleep(3)   # let the network policy controller see this new pod first
for name, url in [("sandbox:8090", "http://sandbox:8090/health"),
                  ("model (Mac: Ollama :11434)", "http://model:11434/api/version"),
                  ("internet (pypi.org)", "https://pypi.org")]:
    try:
        httpx.get(url, timeout=4)
        print("    REACHABLE ", name)
    except Exception as e:
        print("    blocked   ", name, "(" + type(e).__name__ + ")")
'

# A throwaway pod with the given label (restricted security settings) that runs REACH.
probe() {   # probe <name> <app label>
  "${K[@]}" delete pod "$1" --ignore-not-found --wait >/dev/null
  "${K[@]}" apply -f - >/dev/null <<EOF
apiVersion: v1
kind: Pod
metadata: {name: $1, labels: {app: $2}}
spec:
  restartPolicy: Never
  automountServiceAccountToken: false
  securityContext: {runAsNonRoot: true, runAsUser: 10001, seccompProfile: {type: RuntimeDefault}}
  containers:
    - name: probe
      image: sql-agent-api:$TAG
      imagePullPolicy: IfNotPresent
      command: [python, -c, $(printf '%s' "$REACH" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')]
      securityContext: {allowPrivilegeEscalation: false, capabilities: {drop: [ALL]}}
EOF
  "${K[@]}" wait --for=jsonpath='{.status.phase}'=Succeeded "pod/$1" --timeout=90s >/dev/null
  "${K[@]}" logs "$1"
  "${K[@]}" delete pod "$1" --wait=false >/dev/null
}

check() {
  echo "A pod labelled as the agent API (should reach the sandbox and the model, not the internet):"
  probe np-api agent-api
  echo "Any other pod (should reach nothing):"
  probe np-other intruder
  echo "The sandbox itself (should reach nothing):"
  local sb; sb=$("${K[@]}" get pod -l app=sandbox -o name | head -1)
  "${K[@]}" exec "$sb" -- python -c "$REACH"
  echo "Sandbox: user, and writes to the databases and the image:"
  "${K[@]}" exec "$sb" -- sh -c 'id; touch /data/databases/bird/x 2>&1 | tail -1; touch /app/x 2>&1 | tail -1'
  echo "Sandbox: a write query through the API's path:"
  "${K[@]}" exec "$sb" -- python -c 'import httpx; print("  ", httpx.post("http://localhost:8090/databases/superhero/query", json={"sql": "DELETE FROM superhero"}).json())'
}

case "${1:-}" in
  up)      vm_up; cluster_up; build; deploy; status ;;
  deploy)  build; deploy ;;
  status)  status ;;
  check)   check ;;
  down)    kind delete cluster --name "$CLUSTER"; [ "${STOP_VM:-0}" = 1 ] && colima stop || true ;;
  *)       sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
