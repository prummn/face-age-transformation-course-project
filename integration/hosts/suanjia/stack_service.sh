#!/usr/bin/env bash
# Restore the provisioned services after a container restart. Never rents a GPU.
set -euo pipefail
repo_dir=/root/sj-tmp/face-age-transformation-course-project
stage=/root/sj-tmp/face-age-bootstrap
run_dir="$repo_dir/deployment/cloud-agent"
action="${1:-status}"
owned_supervisor() {
    test -f "$run_dir/supervisor.pid" || return 1
    local pid
    pid="$(cat "$run_dir/supervisor.pid")"
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    test -r "/proc/$pid/cmdline" || return 1
    tr '\0' ' ' < "/proc/$pid/cmdline" | grep -Fq 'integration/cloud/run_agent.sh'
}
case "$action" in
    start)
        test -f "$run_dir/config.json" || { echo 'Missing provisioned worker config.' >&2; exit 1; }
        # Docker regenerates /etc/hosts on restart. A verified, node-local
        # fallback is optional; it only restores this application's hostname.
        if test -f "$stage/cloud-address.json"; then
            if ! "$repo_dir/.venv-age/bin/python" "$repo_dir/integration/hosts/suanjia/restore_cloud_address.py" "$stage/cloud-address.json"; then
                echo 'Gateway address verification failed; hosts unchanged. Starting services so the worker can retry.' >&2
            fi
        fi
        bash "$repo_dir/integration/hosts/suanjia/start_access.sh"
        if ! owned_supervisor; then
            PATH="$repo_dir/.venv-age/bin:$PATH" nohup bash "$repo_dir/integration/cloud/run_agent.sh" >> "$run_dir/agent.log" 2>&1 < /dev/null &
            printf '%s\n' "$!" > "$run_dir/supervisor.pid"
        fi
        bash "$stage/face_age_service.sh" start
        printf 'Model and outbound worker requested. Loading is not readiness; check status and the website.\n'
        ;;
    stop)
        if owned_supervisor; then kill -TERM "$(cat "$run_dir/supervisor.pid")"; fi
        bash "$stage/face_age_service.sh" stop
        printf 'This project worker/model stop requested. Instance billing and admin relay are unchanged.\n'
        ;;
    status)
        bash "$stage/face_age_service.sh" status
        if owned_supervisor; then echo 'Outbound worker supervisor is running.'; else echo 'Outbound worker supervisor is not running.'; fi
        "$repo_dir/.venv-age/bin/python" - "$run_dir/config.json" "$repo_dir" <<'PY'
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[2])/'integration'))
from cloud.agent import exchange
c=json.loads(Path(sys.argv[1]).read_text())
try:
    code,h=exchange(c['backend'],'/api/v1/health',token=c.get('backend_token',''),timeout=5)
    print(json.dumps({'backend_http':code,'ready':h.get('ready',False),'engine':h.get('engine'),'device':h.get('device')},ensure_ascii=False))
except (OSError,ValueError,RuntimeError):
    print('Local model health unavailable; inspect bootstrap/service.log.')
try:
    code,h=exchange(c['url'],'/healthz',timeout=8)
    print(json.dumps({'gateway_http':code,'gateway_reachable':code==200 and h.get('service')=='face-age-cloud' and h.get('status')=='ok'}))
except (OSError,ValueError,RuntimeError):
    print('Cloud gateway unreachable; a running model alone does not mean the website is connected.')
PY
        ;;
    check) bash "$stage/face_age_service.sh" check ;;
    *) printf 'Usage: %s start|stop|status|check\n' "$0" >&2; exit 2 ;;
esac
