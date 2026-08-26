#!/bin/bash
# Interactive viewer for a trained 3DGS model (use inside VNC :1)
# Example: ./run_gaussian_viewer.sh -m /home/lsh/Data/xwj/gaussian-splatting/eval/tandt/truck
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
export DISPLAY="${DISPLAY:-:1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export CUDA_HOME=/usr/local/cuda-12.2
export PATH=/usr/local/cuda-12.2/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64:$ROOT/SIBR_viewers/install/lib:$ROOT/SIBR_viewers/install/bin:${LD_LIBRARY_PATH:-}
cd "$ROOT/SIBR_viewers/install/bin"
exec vglrun -d egl ./SIBR_gaussianViewer_app "$@"
