#!/usr/bin/env bash
# User-level CUDA MPS daemon, so that several training processes run their kernels on
# the GPU at the same time instead of time-slicing (an mjlab training step leaves the
# GPU idle ~75% of the time waiting for Python kernel launches).
#
# Only processes started with the same CUDA_MPS_PIPE_DIRECTORY use this daemon; other
# CUDA programs on the machine are not affected (they use the default /tmp/nvidia-mps).
#
#   scripts/mps.sh start | stop | status
#   MPS=1 PARALLEL=3 SEEDS="0 1 2" scripts/run_mjlab_cartpole.sh
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-/tmp/rsdr-mps-$USER/pipe}
export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY:-/tmp/rsdr-mps-$USER/log}
case ${1:-status} in
  start)
    if [ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ] && pgrep -u "$USER" -f nvidia-cuda-mps-control > /dev/null; then
      echo "MPS daemon already running (pipe $CUDA_MPS_PIPE_DIRECTORY)"
      exit 0
    fi
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d
    echo "MPS daemon started (GPU $CUDA_VISIBLE_DEVICES, pipe $CUDA_MPS_PIPE_DIRECTORY)"
    ;;
  stop)
    # Several run scripts may share the daemon: only stop it when no client is left.
    clients=""
    for server in $(echo get_server_list | nvidia-cuda-mps-control 2>/dev/null); do
      clients+=$(echo "get_client_list $server" | nvidia-cuda-mps-control 2>/dev/null | tr '\n' ' ')
    done
    if [ -n "${clients// /}" ]; then
      echo "MPS daemon still has clients ($clients); not stopping"
      exit 0
    fi
    echo quit | nvidia-cuda-mps-control
    echo "MPS daemon stopped"
    ;;
  status)
    if pgrep -u "$USER" -f nvidia-cuda-mps-control > /dev/null; then
      echo "running; servers: $(echo get_server_list | nvidia-cuda-mps-control 2>/dev/null | tr '\n' ' ')"
    else
      echo "not running"
    fi
    ;;
  *) echo "usage: $0 start|stop|status" >&2; exit 1 ;;
esac
