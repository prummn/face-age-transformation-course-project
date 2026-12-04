#!/usr/bin/env bash
# Re-establish the already-provisioned private admin relay after instance restart.
# Platform account passwords and SSH private keys are not distributed in this repo.
set -euo pipefail
stage=/root/sj-tmp/face-age-bootstrap
if ! test -f "$stage/keep_relay.sh"; then
    printf 'This node has not been provisioned with its private relay identity.\n' >&2
    exit 1
fi
mkdir -p /run/sshd
nohup bash "$stage/keep_relay.sh" >> "$stage/relay-supervisor.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$stage/relay-supervisor.pid"
printf 'Private loopback admin relay requested; duplicate supervisors exit through their lock.\n'
