#!/usr/bin/env bash
# Manage only this prepared model process; never acquire a cloud GPU.
set -euo pipefail
repo_dir=/root/sj-tmp/face-age-transformation-course-project
stage=/root/sj-tmp/face-age-bootstrap
python="$repo_dir/.venv-age/bin/python"
receipt="$stage/model.pid"
action="${1:-status}"
owned() {
    test -f "$receipt" || return 1
    local model_pid
    model_pid="$(cat "$receipt")"
    test -r "/proc/$model_pid/cmdline" || return 1
    tr '\0' ' ' < "/proc/$model_pid/cmdline" | grep -Fq "$repo_dir/integration/run_current_demo.py"
}
case "$action" in
    check)
        "$python" "$stage/check_host.py"
        ;;
    start)
        if owned; then printf 'This project model process is already running.\n';exit 0;fi
        "$python" "$stage/check_host.py" --require-gpu
        set -a
        . "$stage/server.env"
        set +a
        cd "$repo_dir"
        nohup "$python" -u "$repo_dir/integration/run_current_demo.py" --duration 0 > "$stage/service.log" 2>&1 < /dev/null &
        printf '%s\n' "$!" > "$receipt"
        printf 'Started only this model process. Log: %s/service.log\n' "$stage"
        ;;
    stop)
        if owned;then kill -TERM "$(cat "$receipt")";printf 'Stop requested for this project only.\n';else printf 'No owned model process is running.\n';fi
        ;;
    status)
        if owned;then printf 'Model process is running; readiness must be checked through authenticated API.\n';else printf 'Model process is not running.\n';fi
        ;;
    *) printf 'Usage: %s check|start|stop|status\n' "$0";exit 2;;
esac
