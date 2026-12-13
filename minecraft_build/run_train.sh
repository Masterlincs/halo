#!/bin/bash
# One-command reproducible fine-tuning script for Halo 1.3.0 (ft-inkling: Inkling-2-Mini -> Minecraft mcb).
# Runs inside the public Halo 1.3.0 Hopper image (public.ecr.aws/whitecircle/halo:hopper-1.3.0) on 1x H200.
# Downloads the public HuggingFace training dataset if not present locally and applies think_loss.py so
# Inkling-2's <|content_thinking|> segments are unmasked under Halo 1.3.0 SFT.
#
# Usage (from repository root):
#   bash minecraft_build/run_train.sh [config_yaml] [output_dir] [hf_dataset_repo]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

CFG="${1:-$SCRIPT_DIR/pipeline/train/inkling2-mini-mc-v3rft.yaml}"
OUT="${2:-/tmp/halo_mc_checkpoints}"
HF_DATA_REPO="${3:-${TRAIN_HF_REPO:-masterlincs/halo-minecraft-v3rft-train}}"

mkdir -p data/mc-train
if [ ! -f data/mc-train/train.jsonl ]; then
  echo "[run_train.sh] Downloading train.jsonl from HuggingFace dataset: $HF_DATA_REPO"
  python -c "
import shutil
from huggingface_hub import hf_hub_download
p = hf_hub_download(repo_id='${HF_DATA_REPO}', filename='train/train.jsonl', repo_type='dataset')
shutil.copyfile(p, 'data/mc-train/train.jsonl')
print('[run_train.sh] Ready: data/mc-train/train.jsonl')
"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export THINK_WEIGHT="${THINK_WEIGHT:-1.0}"
export THINK_FOCUS_FILL_DOT="${THINK_FOCUS_FILL_DOT:-0}"
exec python "$SCRIPT_DIR/pipeline/train/patches/run_sft.py" "$CFG" \
  --report_to=none \
  --output_dir="$OUT"
