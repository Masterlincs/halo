# `minecraft_build/` — Inkling-2-Mini 3D Minecraft Voxel Post-Training (Halo 1.3.0)

This directory contains the complete, self-contained training, data generation, evaluation, and Halo 1.3.0 patching code for our `ft-inkling` competition submission (**Team lead: @Masterlincs**).

## Directory Layout

- `run_train.sh` — One-command Halo 1.3.0 training entry point (1× H200, downloads public HuggingFace training dataset if absent, applies `think_loss.py`, disables external logging).
- `run_eval.sh` / `run_eval.py` — One-command judge evaluator scoring any OpenAI-compatible vLLM endpoint on the 218 held-out VoxHouse3D builds (109 picture + 109 text), 90 design asks (60 templated + 30 open), and optional `--fresh-items N` unseen synthetic builds.
- `pipeline/train/patches/think_loss.py` + `run_sft.py` — Monkey patch for Halo 1.3.0 unmasking Inkling-2's `<|content_thinking|>...<|end_message|>` segment (with unbiased equal-probability body + `<|end_message|>` subsampling when `THINK_WEIGHT < 1.0`).
- `pipeline/train/inkling2-mini-mc-{v3rft,v41safe,v5d,v5e}.yaml` — Halo 1.3.0 LoRA configs (`r16/alpha16`, text attention only).
- `pipeline/train/modal_app.py` — Modal serverless H200 training, CPU streaming PEFT merge (`merge_peft_adapters.py --streaming`), and dual-H100 vLLM serving (`vllm-0.34.0rc1.dev1133`).
- `pipeline/build_rft.py`, `build_v5.py`, `build_v5e.py`, `repair_syntax.py`, `reword.py`, `rewrite_think.py` — Zero-leakage dataset builders and syntax repairers.
- `pipeline/mcformat.py`, `vbs.py`, `quality.py`, `render.py`, `heldout.py`, `eval.py`, `eval_design.py`, `runs/v5/rooms.py`, `runs/general/check.py` — Strict `mcb` parser/validator, `VBS-2` & `outside-only` visual scorers, walkable interior detector, and 60-item general capability check.
- `mc-probe/` & `synth-probe/` — Procedural synthetic Minecraft build generators (`--fresh-items`).
- `artifacts/results.json` — Canonical frozen metrics across all models, seeds, CIs, blind human evaluation, loophole audits, door-prompt ablation, and training runs.

## Quickstart

### 1. Train (inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, 1× H200)
```bash
bash minecraft_build/run_train.sh
```

### 2. Merge LoRA & Serve with vLLM (no reasoning parser)
```bash
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir /tmp/halo_mc_checkpoints/checkpoint-134 \
  --output_dir /tmp/merged_mc --streaming

vllm serve /tmp/merged_mc --served-model-name tuned \
  --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90 --max-num-seqs 64
```

### 3. Evaluate (3 seeds + unseen fresh items)
```bash
VLLM_SERVER_URL=http://127.0.0.1:8000/v1 bash minecraft_build/run_eval.sh \
  --model tuned --seeds 0,1,2 --fresh-items 20 --out /tmp/eval_tuned
```

### 4. Offline Smoke Test (no GPU required)
```bash
bash minecraft_build/run_eval.sh --fake --limit 2 --fresh-items 4 --seed 0 --out /tmp/eval_smoke
```
