# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, nebius, openrouter, lovable
- Team lead: @Masterlincs
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained `thinkingmachines/Inkling-2-Mini` with Halo 1.3.0 (text-attention LoRA `r16/alpha16`, `lr=2.5e-5`, 134 steps) to generate executable 32×32×32 Minecraft `mcb` voxel builds from front-view screenshots and text descriptions. In Halo 1.3.0, completion-span masking silently masks Inkling-2's `<|content_thinking|>...<|end_message|>` segment; we added a drop-in patch (`minecraft_build/pipeline/train/patches/think_loss.py` + `run_sft.py`) that unmasks thinking cleanly without early-stop length collapse. Alongside training, we built a zero-leakage benchmark (218 held-out VoxHouse3D builds from worlds `w14`/`w25` + 90 design requests + procedural `--fresh-items`), audited and exposed two evaluation loopholes (raw 3D IoU favoring solid boxes and `VBS-2` hidden-interior hollowing), and found a one-sentence prompt bug responsible for 93% of half-door failures.

## Result

Primary metric: **strict `mcb` build validity** (with `VBS-2`, `shape_iou_best`, and design quality reported alongside), evaluated on 1× H100 vLLM (`vllm-0.34.0rc1.dev1133`, no reasoning parser), `thinkingmachines/Inkling-2-Mini` (`fcd43a42...`) vs. `v3-c134`, `reasoning_effort=minimal`, `T=1.0`, `max_tokens=8000`, 3 seeds (`0,1,2`), train seed `42` (1× H200, max_length `3328`, eff. batch `16`):

- **Primary 3-seed builds valid (`n=654`):** `0.8547` → **`0.8670`** (diff `+0.0122`, 95% CI `[-0.0183, +0.0428]`, level)
- **Primary 3-seed builds VBS-2 (`n=654`):** `0.3590` → `0.3547` (diff `-0.0043`, CI `[-0.0206, +0.0117]`; valid-only `0.4200` → `0.4091`, slowdown `-0.0109`)
- **Primary 3-seed builds picture / text VBS-2:** pic `0.3423` → `0.3471`; text `0.3757` → `0.3622`
- **Primary 3-seed builds `shape_iou_best`:** `0.2375` → `0.2444` (diff `+0.0069`)
- **Primary 3-seed design (`n=270`):** valid `0.7926` → `0.8111`; quality `0.7117` → `0.7333` (CI `[-0.040, +0.082]`); props `0.7226` → `0.7623`
- **Secondary `minimal T=0` (seed 0, `n=218`):** valid `0.8670` → **`0.9037`** (`+3.7pp`), VBS-2 `0.3625` → `0.3770`
- **Secondary `effort=low T=1` (seed 0, `n=218`):** valid `0.8349` → **`0.8899`** (`+5.5pp`), VBS-2 `0.3515` → `0.3705`
- **General capability floor check (60 items, `T=0`):** `60/60 (1.000)` → `60/60 (1.000)`
- **Door prompt ablation on base (300 asks, half-door error rate):** `0.0980` → `0.0070` (`-93%`, zero training cost)
- **Final experiment `v5e-c120` dev gate (`105×2`, `prompt_v2.md`):** valid `0.8190` → `0.8429` (`+2.4pp`), thinking `589.5` → `618.0` words (`0%` loops, `60/60` general — confirming our `think_loss.py` fix), but `room_hollow` `0.311` → `0.300` & `outside_valid` `0.533` → `0.522` (`GATE FAIL` → shipped `v3-c134`)

## How to reproduce

```bash
bash minecraft_build/run_train.sh minecraft_build/pipeline/train/inkling2-mini-mc-v3rft.yaml /tmp/halo_mc_v3rft masterlincs/halo-minecraft-v3rft-train
```

Needs **1× H200** inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (~42 minutes). Merge with `scripts/after_training/merge_peft_adapters.py --streaming`, serve on 1× H100 with `vllm-0.34.0rc1.dev1133`, and score 3 seeds + fresh items via `VLLM_SERVER_URL=http://127.0.0.1:8000/v1 bash minecraft_build/run_eval.sh --model <model> --seeds 0,1,2 --fresh-items 20 --out /tmp/halo_eval`.

## What it builds on

- [whitecircle/halo](https://github.com/whitecircle/halo) (Halo 1.3.0, commit `d18283633f241412d888c2d9a3c3858698be38bd`)
- [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0)
- [jenkai-lin/VoxHouse3D](https://github.com/jenkai-lin/VoxHouse3D) (v1.1.0, commit `8ac0113a4c0af9ca1480947ecc205d62575e1d53`, CC-BY-NC-4.0)

## Limits

Primary 3-seed `T=1` metrics for `v3-c134` are statistically level with base (CIs cross zero, valid-only `VBS-2` `-0.011`, blind human rating 6 base / 1 v3 / 20 ties on 27 direct pairs). Single-view images leave hidden geometry under-determined, single-seed `T=1` validity carries ±3–5pp variance, the 60-item general check is a floor check rather than a frontier suite, and online RL was not yet run. Full results across all runs (including failed runs `v1`, `v2.1`, `v2.2`, `v4`, `v4.1`, `v5d`, `v5e`) are in `minecraft_build/artifacts/results.json`.

## Acknowledgment

- Rules read and accepted by: @Masterlincs, 2026-12-09
