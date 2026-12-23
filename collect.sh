#!/usr/bin/env bash
set -euo pipefail
COLLECTION_WORKSPACE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$COLLECTION_WORKSPACE${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == run ]]; then
  # ROS setup scripts are not written for nounset.
  set +u
  source /opt/ros/noetic/setup.bash
  if [[ ! -f "$COLLECTION_WORKSPACE/devel/setup.bash" ]]; then
    printf 'Build the existing workspace first: ./nav.sh build\n' >&2
    exit 2
  fi
  source "$COLLECTION_WORKSPACE/devel/setup.bash"
  set -u
fi
cd "$COLLECTION_WORKSPACE"
exec python3 -m data_collection "$@"
