#!/bin/bash
# Launch SIBR network viewer inside VNC session with GPU OpenGL via VirtualGL EGL
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
export DISPLAY="${DISPLAY:-:1}"
export LD_LIBRARY_PATH="$ROOT/SIBR_viewers/install/lib:$ROOT/SIBR_viewers/install/bin:${LD_LIBRARY_PATH:-}"
cd "$ROOT/SIBR_viewers/install/bin"
exec vglrun -d egl ./SIBR_remoteGaussian_app --ip 127.0.0.1 --port 6009 "$@"
