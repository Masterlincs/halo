#!/bin/bash
# One-command judge eval interface for Halo Competition (ft-inkling).
# Usage:
#   VLLM_SERVER_URL=http://127.0.0.1:8000/v1 bash minecraft_build/run_eval.sh --model <model> --seed <seed> [--out /tmp/eval_out]
# Launch vLLM with (no reasoning parser; Inkling-2-Mini vLLM image):
#   vllm serve <model_or_merged_dir> --served-model-name <model> --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90 --max-num-seqs 64
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/run_eval.py" "$@"
