#!/bin/bash
# SeekBack live demo on 127.0.0.1:8200. Needs the vLLM server (scripts/serve_vlm.sh).
# Optional passcode: put GPI_KEY=<passcode> in demo/.env.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2
set -a; [ -f demo/.env ] && . demo/.env; set +a
exec python -m uvicorn demo.server:public --host 127.0.0.1 --port ${PORT:-8200}
