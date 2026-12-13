"""Modal jobs for the Inkling-2-Mini Minecraft LoRA: train, export the adapter, serve base + adapter with vLLM.

Follows halo-private/human-docs/modal.md. Training runs Halo 1.3.0 from the public Hopper image (the release
base_commit is on), on one H200. Files live on the Modal Volume `halo-runs` (v2):
    /data/mc-train/train.jsonl     export_train.py output (upload once with `modal volume put`)
    /checkpoints/<run>/            Halo output_dir (adapter checkpoints)
    /merged/<name>/                merge_peft_adapters.py output (served by vLLM), /merged/CURRENT names the tuned one
    /logs/<run>.log                training log (committed every few minutes, so it can be read mid-run)
    /hf                            Hugging Face cache (the 20 GB release downloads once)

    modal volume put halo-runs pipeline/data_full_v3/train/train.jsonl /data/mc-train/train.jsonl
    modal run pipeline/train/modal_app.py::smoke --img-a A.png --img-b B.png    # 10 steps, export, generate
    modal run --detach pipeline/train/modal_app.py::full                        # the real run
    modal run pipeline/train/modal_app.py::merge --run inkling2-mini-mc-lora --name mc-lora
    echo mc-lora > CURRENT && modal volume put halo-runs CURRENT /merged/CURRENT
    modal deploy pipeline/train/modal_app.py   # serve_base + serve_tuned: OpenAI-compatible endpoints for eval.py

No engine serves Inkling-2-Mini LoRA adapters (Halo's export_engine_adapter.py refuses inkling2_loop), so the
tuned model is a merged checkpoint under /merged/<name>. The endpoints need the Modal secret `vllm-key`.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP_NAME = "halo-inkling-mc"
BASE = "thinkingmachines/Inkling-2-Mini"
VOL = "/mnt/halo"
TRAIN_GPU = "H200"
SERVE_GPU = "H100"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

halo_env = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": f"{VOL}/hf",
    "HF_DATASETS_CACHE": f"{VOL}/hf/datasets",
    "TMPDIR": f"{VOL}/tmp",
    "HALO_DATA_ROOT": VOL,
    "HALO_IN_CONTAINER": "1",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
}
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(halo_env)
    .add_local_dir(HERE, "/cfg", ignore=["__pycache__", "*.pyc"])  # all yamls + patches/ (think_loss, run_sft)
)

# Inkling 2's own vLLM build (the 1.3.0-era moving tag; serving only, nothing here trains).
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133")
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{VOL}/hf", "TMPDIR": "/tmp"})
)


def _dirs():
    for sub in ("hf/datasets", "tmp", "checkpoints", "merged", "logs", "configs"):
        Path(VOL, sub).mkdir(parents=True, exist_ok=True)


def _committer(stop: threading.Event, every_s: int = 300):
    while not stop.wait(every_s):
        try:
            volume.commit()
        except Exception as e:  # a failed background commit must not kill the run
            print(f"[modal_app] background commit failed: {e}", flush=True)


def _run_logged(cmd: list[str], log_path: Path, env: dict | None = None, cwd: str = "/workspace") -> int:
    print("[modal_app] $", " ".join(cmd), flush=True)
    stop = threading.Event()
    t = threading.Thread(target=_committer, args=(stop,), daemon=True)
    t.start()
    with open(log_path, "a", buffering=1) as log:
        p = subprocess.Popen(cmd, cwd=cwd, env={**os.environ, **(env or {})},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
        rc = p.wait()
        log.write(f"[modal_app] exit code {rc}\n")
    stop.set()
    volume.commit()
    return rc


def _config(name: str, run: str, data: str = "mc-train") -> Path:
    """The shipped YAML with the dataset pointed at the Volume copy /data/<data>/train.jsonl (dataset cannot be set on
    the command line)."""
    text = Path("/cfg", name).read_text()
    old = "- data/mc-train/train.jsonl"
    assert old in text, f"{name}: dataset line not found"
    out = Path(VOL, "configs", f"{run}.yaml")
    out.write_text(text.replace(old, f"- {VOL}/data/{data}/train.jsonl", 1))
    return out


@app.function(image=halo_image, gpu=TRAIN_GPU, cpu=8, memory=98304, volumes={VOL: volume}, timeout=20 * 3600)
def train(config: str, run: str, extra: list[str] | None = None, data: str = "mc-train", think_loss: bool = False,
          debug_labels: bool = False, think_weight: float = 1.0, focus_fill_dot: bool = False) -> int:
    """think_loss: run sft.py through patches/run_sft.py, which unmasks Inkling's <|content_thinking|> segments
    (Halo 1.3.0 masks them; see patches/think_loss.py). debug_labels: log the first batches' trained spans.
    think_weight: expected loss weight of the thinking body + <|end_message|> (THINK_WEIGHT; v5e = 0.15).
    focus_fill_dot: keep thinking lines containing 'fill .' at weight 1.0 when think_weight < 1.0."""
    _dirs()
    volume.reload()
    path = Path(VOL, "data", data, "train.jsonl")
    assert path.exists(), f"missing {path}: upload it with modal volume put"
    cfg = _config(config, run, data)
    out = Path(VOL, "checkpoints", run)
    entry = ["python", "/cfg/patches/run_sft.py"] if think_loss else ["python", "scripts/training/sft.py"]
    cmd = [*entry, str(cfg), "--report_to=none", f"--output_dir={out}", *(extra or [])]
    env = {"CUDA_VISIBLE_DEVICES": "0", "THINK_WEIGHT": str(think_weight),
           "THINK_FOCUS_FILL_DOT": "1" if focus_fill_dot else "0",
           **({"THINK_LOSS_DEBUG": "3"} if debug_labels else {})}
    return _run_logged(cmd, Path(VOL, "logs", f"{run}.log"), env=env)


def _latest_checkpoint(run: str) -> Path:
    root = Path(VOL, "checkpoints", run)
    cks = sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not cks:
        raise FileNotFoundError(f"no checkpoint-* under {root}")
    return cks[-1]


@app.function(image=halo_image, cpu=8, memory=163840, volumes={VOL: volume}, timeout=3 * 3600)
def merge_adapter(run: str, step: int, name: str, streaming: bool = True) -> str:
    """Fold the LoRA adapter into the base: no engine serves Inkling-2-Mini adapters (agent-docs/infrastructure/
    rollout-servers.md#adapter-sync: inkling2_loop lists no backend; export_engine_adapter.py refuses it), so the
    tuned model is served as a merged checkpoint. --streaming folds shard by shard into the release's own files
    (stored dtypes and key spelling kept: the experts stay quantized as in the base); without it, an in-memory bf16
    merge (52.8 GB)."""
    _dirs()
    volume.reload()
    src = Path(VOL, "checkpoints", run, f"checkpoint-{step}") if step else _latest_checkpoint(run)
    dst = Path(VOL, "merged", name)
    if dst.exists():
        raise FileExistsError(f"{dst} exists; pick another name")
    cmd = ["python", "scripts/after_training/merge_peft_adapters.py", f"--adapter_dir={src}", f"--output_dir={dst}"]
    if streaming:
        cmd.append("--streaming")
    rc = _run_logged(cmd, Path(VOL, "logs", f"merge-{name}.log"))
    if rc:
        raise RuntimeError(f"merge failed ({rc})")
    return str(dst)


def _model_path(model: str) -> str:
    """'base' -> the Hub release; any other name -> /merged/<name> on the Volume."""
    return BASE if model == "base" else f"{VOL}/merged/{model}"


REASONING_PARSER = os.environ.get("REASONING_PARSER", "")  # "" = none: content is the raw reply


def _vllm_cmd(model: str, port: int, api_key: str | None, quantization: str | None,
              reasoning_parser: str = REASONING_PARSER) -> list[str]:
    served = BASE if model == "base" else model
    cmd = ["vllm", "serve", _model_path(model), "--served-model-name", served, "--port", str(port),
           "--max-model-len", "16384", "--gpu-memory-utilization", "0.90", "--max-num-seqs", "64"]
    if reasoning_parser:
        cmd += ["--reasoning-parser", reasoning_parser]
    if quantization:
        cmd += ["--quantization", quantization]
    if api_key:
        cmd += ["--api-key", api_key]
    return cmd


def _wait_health(port: int, proc: subprocess.Popen, limit_s: int = 2400):
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < limit_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError("vllm did not become healthy")


@app.function(image=vllm_image, gpu=SERVE_GPU, cpu=8, memory=65536, volumes={VOL: volume}, timeout=2 * 3600)
def generate_check(model: str, images: dict[str, bytes], text_prompt: str, system: str, max_tokens: int = 1500,
                   quantization: str | None = None, reasoning_parser: str = REASONING_PARSER) -> dict:
    """Start vLLM on one model ('base' or a merged name), generate once per case, return the texts."""
    import base64
    import json
    import urllib.request

    volume.reload()
    Path(VOL, "hf").mkdir(parents=True, exist_ok=True)
    port = 8000
    proc = subprocess.Popen(_vllm_cmd(model, port, None, quantization, reasoning_parser))
    try:
        _wait_health(port, proc)
        served = BASE if model == "base" else model
        cases = {name: [{"type": "image_url",
                         "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}},
                        {"type": "text", "text": "Build this. Reply with one mcb code block only."}]
                 for name, b in images.items()}
        cases["text"] = text_prompt
        out = {"model": model, "results": {}}
        for name, content in cases.items():
            body = {"model": served, "max_tokens": max_tokens, "temperature": 1.0, "seed": 0,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
                    "chat_template_kwargs": {"reasoning_effort": "none"}}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    resp = json.load(r)
                msg = resp["choices"][0]
                out["results"][name] = {"content": msg["message"].get("content"),
                                        "reasoning": msg["message"].get("reasoning_content"),
                                        "finish": msg.get("finish_reason"), "usage": resp.get("usage")}
            except Exception as e:
                out["results"][name] = {"error": repr(e)}
        return out
    finally:
        proc.terminate()


def _serve(model: str, quantization: str | None):
    volume.reload()
    subprocess.Popen(_vllm_cmd(model, 8000, os.environ["VLLM_API_KEY"], quantization))


# Two endpoints so base and tuned run side by side (eval.py --base-url / --base-url-tuned). The tuned one serves
# the merged checkpoint named in the Volume file /merged/CURRENT. Quantization: SERVE_QUANT ("" = vLLM's auto).
SERVE_QUANT = os.environ.get("SERVE_QUANT", "") or None


@app.function(image=vllm_image, gpu=SERVE_GPU, cpu=8, memory=65536, volumes={VOL: volume}, timeout=6 * 3600,
              secrets=[modal.Secret.from_name("vllm-key")], scaledown_window=300, max_containers=1)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8000, startup_timeout=2400)
def serve_base():
    _serve("base", SERVE_QUANT)


@app.function(image=vllm_image, gpu=SERVE_GPU, cpu=8, memory=65536, volumes={VOL: volume}, timeout=6 * 3600,
              secrets=[modal.Secret.from_name("vllm-key")], scaledown_window=300, max_containers=1)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8000, startup_timeout=2400)
def serve_tuned():
    volume.reload()
    _serve(Path(VOL, "merged", "CURRENT").read_text().strip(), SERVE_QUANT)


# ---------------------------------------------------------------- local entrypoints

def _system_text() -> str:
    import sys
    sys.path.insert(0, str(HERE.parent))
    from agent_loop import COMMON_BLOCKS
    return (HERE.parent / "prompt.md").read_text().replace("{BLOCKS}", COMMON_BLOCKS)


@app.local_entrypoint()
def smoke(img_a: str, img_b: str, name: str = "smoke", skip_train: bool = False, skip_merge: bool = False,
          streaming: bool = True, quantization: str = "", max_tokens: int = 6000, reasoning_parser: str = ""):
    """10 training steps -> merge -> vLLM serves base and merged side by side -> outputs differ per picture and
    from the base."""
    import io
    import json
    from PIL import Image

    run = f"inkling2-mini-mc-{name}"
    if not skip_train:
        rc = train.remote("inkling2-mini-mc-smoke.yaml", run)
        if rc:
            raise SystemExit(f"smoke training failed ({rc})")
    if not skip_merge:
        print("merged:", merge_adapter.remote(run, 0, name, streaming))
    black = io.BytesIO()
    Image.new("RGB", (640, 480), (0, 0, 0)).save(black, "PNG")
    images = {"img_a": Path(img_a).read_bytes(), "img_b": Path(img_b).read_bytes(), "black": black.getvalue()}
    args = (images, "Build a small oak cabin with a cobblestone chimney and a door. Reply with one mcb code block "
            "only.", _system_text(), max_tokens, quantization or None, reasoning_parser)
    calls = [generate_check.spawn(m, *args) for m in ("base", name)]
    res = {}
    for c in calls:
        try:
            r = c.get()
            res[r["model"]] = r["results"]
        except Exception as e:
            res[f"error-{len(res)}"] = repr(e)
    Path(HERE / f"smoke_result_{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:8000])


@app.local_entrypoint()
def full(run: str = "inkling2-mini-mc-lora", resume: bool = False):
    extra = ["--resume_from_checkpoint=true"] if resume else []
    rc = train.remote("inkling2-mini-mc-lora.yaml", run, extra)
    print("train exit code", rc)
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def merge(run: str, step: int = 0, name: str = "mc-lora", streaming: bool = True):
    print(merge_adapter.remote(run, step, name, streaming))
