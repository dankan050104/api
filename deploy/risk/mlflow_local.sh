#!/usr/bin/env bash
set -euo pipefail
[[ "$(stat -f -c %T /dev/shm)" == tmpfs ]] || { echo '/dev/shm がtmpfsではありません' >&2; exit 1; }
umask 077
root=$(mktemp -d /dev/shm/api-learning.XXXXXXXX)
trap 'rm -rf -- "$root"' EXIT
cd "$root"
export MLFLOW_ENABLE_TELEMETRY=false
mlflow server --host 127.0.0.1 --port 5000 --workers 1 \
  --backend-store-uri "sqlite:///$root/mlflow.db" \
  --artifacts-destination "$root/artifacts"
