#!/usr/bin/env bash
# Supervisor for this project's CPU-only outbound agent.
set -u
repo_dir="$(cd "$(dirname "$0")/../.." && pwd)"
run_dir="$repo_dir/deployment/cloud-agent"
mkdir -p "$run_dir"
exec 9>"$run_dir/supervisor.lock"
flock -n 9 || exit 0
child=""
stop() {
    if [[ -n "$child" ]]; then kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; fi
    exit 0
}
trap stop TERM INT
while true; do
    python3 -u "$repo_dir/integration/cloud/agent.py" --config "$run_dir/config.json" &
    child=$!
    wait "$child" || true
    child=""
    sleep 5 &
    child=$!
    wait "$child" || true
    child=""
done
