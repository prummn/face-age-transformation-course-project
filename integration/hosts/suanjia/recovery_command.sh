#!/usr/bin/env bash
# Forced command for the Tencent monitor key: no shell or forwarding access.
set -euo pipefail
repo_dir=/root/sj-tmp/face-age-transformation-course-project
case "${SSH_ORIGINAL_COMMAND:-}" in
    probe) exec "$repo_dir/.venv-age/bin/python" "$repo_dir/integration/hosts/suanjia/recovery_probe.py" ;;
    start) exec bash /root/start_face_age.sh start ;;
    *) echo 'Only probe and start are permitted.' >&2; exit 2 ;;
esac
