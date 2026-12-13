#!/usr/bin/env python3
"""One-command reproducible evaluator for the Halo Competition (ft-inkling: Inkling-2-Mini -> Minecraft mcb).

Evaluates a single model on the canonical held-out eval set (218 VoxHouse3D w14/w25 builds + 90 design requests)
plus optional freshly generated synthetic builds (`--fresh-items N`), computing strict parser validity, VBS-2,
outside-only exterior fidelity, shape IoU, selective walkable rooms, floating rate, and design quality.

Usage (against a vLLM server serving the base or merged tuned model):
    VLLM_SERVER_URL=http://127.0.0.1:8000/v1 \
      python3 minecraft_build/run_eval.py \
        --model thinkingmachines/Inkling-2-Mini --seed 0 --out /tmp/eval_base_s0

Offline self-test (no network, no GPU):
    python3 minecraft_build/run_eval.py --fake --limit 4 --seed 0 --eval-dir /path/to/eval_bundle --out /tmp/eval_fake
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import statistics as st
import sys
import time
import urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PIPE = ROOT / "pipeline"
sys.path[:0] = [str(PIPE), str(PIPE / "runs" / "v5"), str(PIPE / "runs" / "v2"), str(ROOT / "mc-probe")]

import design as design_mod
import eval as ev
import feedback as fb
import mcformat
import rooms
import vbs
from gate_check import looped

DEFAULT_HF_REPO = "masterlincs/halo-minecraft-eval"


def _ensure_eval_files(eval_dir: str, hf_repo: str) -> tuple[Path, Path]:
    d = Path(eval_dir)
    d.mkdir(parents=True, exist_ok=True)
    bpath, dpath = d / "builds_218.jsonl", d / "design_90.jsonl"
    for fname, dest in (("builds_218.jsonl", bpath), ("design_90.jsonl", dpath)):
        if not dest.exists():
            url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/{fname}"
            print(f"[run_eval] downloading {url} -> {dest}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "halo-mc-eval/1.0"})
            tok = os.environ.get("HF_TOKEN")
            if tok:
                req.add_header("Authorization", f"Bearer {tok}")
            with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as out:
                shutil.copyfileobj(r, out)
    return bpath, dpath


def _normalize_url(url: str) -> str:
    u = url.rstrip("/")
    if not u.endswith("/v1"):
        u += "/v1"
    return u


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def _build_user_content(item):
    if item["kind"] == "picture":
        return [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{item['image_b64']}"}},
            {"type": "text", "text": "Build this. Reply with one mcb code block only."},
        ]
    return [{"type": "text", "text": item["desc"] + " Reply with one mcb code block only."}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fake-model", help="Served model name (Hub ID for base, merged name for tuned)")
    ap.add_argument("--base-url", default="", help="OpenAI-compatible vLLM base URL (defaults to $VLLM_SERVER_URL)")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--seed", type=int, default=None, help="Single eval seed (convenience alias for --seeds)")
    ap.add_argument("--seeds", default="0", help="Comma-separated seeds (e.g. 0,1,2)")
    ap.add_argument("--prompt", default="prompt.md", help="System prompt file inside pipeline/ (prompt.md or prompt_v2.md)")
    ap.add_argument("--reasoning-effort", default="minimal")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--eval-dir", default="/tmp/halo_mc_eval_cache", help="Directory holding builds_218.jsonl & design_90.jsonl")
    ap.add_argument("--hf-eval-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on items per split (for smoke tests)")
    ap.add_argument("--fresh-items", type=int, default=0, help="Add N fresh unseen synthetic builds seeded by --seed")
    ap.add_argument("--textures", default="procedural", help="Textures for --fresh-items renders (procedural or mojang)")
    ap.add_argument("--skip-design", action="store_true")
    ap.add_argument("--fake", action="store_true", help="Run against local fake server (offline self-test)")
    ap.add_argument("--out", default="/tmp/halo_mc_eval_out")
    a = ap.parse_args()

    os.environ["MC_PROMPT"] = a.prompt
    seeds = [a.seed] if a.seed is not None else [int(s) for s in a.seeds.split(",") if s.strip()]

    srv = None
    if a.fake:
        from fake_server import start_fake
        srv, base_url = start_fake()
        api_key = "fake"
    else:
        raw_url = a.base_url or os.environ.get("VLLM_SERVER_URL", "")
        if not raw_url:
            ap.error("--base-url or $VLLM_SERVER_URL is required (or pass --fake)")
        base_url = _normalize_url(raw_url)
        local = base_url.startswith(("http://127.", "http://localhost"))
        api_key = os.environ.get(a.api_key_env, "EMPTY" if local else "")
        if not api_key:
            api_key = "EMPTY"

    bpath, dpath = _ensure_eval_files(a.eval_dir, a.hf_eval_repo)
    builds = [json.loads(l) for l in open(bpath)]
    designs = [] if a.skip_design else [json.loads(l) for l in open(dpath)]
    if a.limit:
        builds = builds[: a.limit]
        designs = designs[: a.limit]

    if a.fresh_items > 0:
        import builds as voxbuilds, heldout
        for k in range(a.fresh_items):
            syn_seed = 900000 + seeds[0] * 1000 + k
            blocks, desc, _raw_props = voxbuilds.generate(syn_seed, split="test")
            blocks = mcformat.crop(blocks)
            builds.append({
                "item_id": f"syn-{syn_seed}#text",
                "id": f"syn-{syn_seed}",
                "world": "synthetic-fresh",
                "source": "synthetic-fresh",
                "kind": "text",
                "desc": desc,
                "props": heldout.derive_props(blocks),
                "target_mcb": mcformat.encode(blocks),
                "target_room_cells": rooms.room(blocks),
                "seen": [],
                "image_b64": None,
            })

    # Pre-parse build targets once
    for it in builds:
        it["_target"] = mcformat.parse(it["target_mcb"], n=32, strict=True)
        sc = it.get("seen")
        if sc:
            arr = np.zeros((32, 32, 32), bool)
            c = np.asarray(sc, dtype=int)
            arr[c[:, 0], c[:, 1], c[:, 2]] = True
            it["_seen"] = arr
        else:
            it["_seen"] = None

    sys_text = ev.system_text()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def eval_build_one(it, sd):
        msgs = [{"role": "system", "content": sys_text}, {"role": "user", "content": _build_user_content(it)}]
        rec = {"item_id": it["item_id"], "id": it["id"], "kind": it["kind"], "source": it.get("source"),
               "seed": sd, "model": a.model, "target_room_cells": it["target_room_cells"]}
        try:
            text, usage = ev.chat(base_url, a.model, api_key, msgs, a.max_tokens, a.temperature,
                                  seed=sd, reasoning_effort=a.reasoning_effort)
            rec["finish_tokens"] = usage.get("completion_tokens")
            rec["reply"] = text
            j = text.find("```")
            rec["think_words"] = len((text[:j] if j >= 0 else text).split())
            rec["bad"] = int(looped(text) or (rec["finish_tokens"] or 0) >= a.max_tokens - 8)
            try:
                inner = mcformat.extract(text)
                pred = mcformat.parse(inner, n=32, strict=True)
                rec["pred_mcb"] = inner
            except mcformat.BuildError as e:
                pred = None
                rec["parse_error"] = str(e)[:300]
            sc = ev.score_one(it["_target"], pred, it["_seen"], it.get("props"))
            rec.update(sc)
            if pred:
                vs = vbs.score2(it["_target"], pred)
                rec["vbs2"] = round(float(vs["vbs2"]), 4)
                rec["outside_only"] = round(float(rooms.ext(vs)), 4)
                rec["pred_room_cells"] = rooms.room(pred)
                rec["has_room"] = int(rec["pred_room_cells"] >= 4)
                rec["lines"] = sum(l.startswith(("fill", "set")) for l in inner.splitlines())
            else:
                rec.update(vbs2=0.0, outside_only=0.0, pred_room_cells=0, has_room=0, lines=0)
        except Exception as e:
            rec.update(error=repr(e)[:300], valid=0, vbs2=0.0, outside_only=0.0, pred_room_cells=0,
                       has_room=0, lines=0, bad=0, think_words=0)
            rec.update(ev.score_one(it["_target"], None, it["_seen"], it.get("props")))
        return rec

    def eval_design_one(ask, sd):
        ask_txt = ask.get("text") or ask.get("prompt") or ""
        msgs = [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": [{"type": "text", "text": ask_txt + " Reply with one mcb code block only."}]},
        ]
        rec = {"id": ask.get("id"), "seed": sd, "model": a.model, "group": ask.get("group", "templated")}
        try:
            text, usage = ev.chat(base_url, a.model, api_key, msgs, a.max_tokens, a.temperature,
                                  seed=sd, reasoning_effort=a.reasoning_effort)
            rec["finish_tokens"] = usage.get("completion_tokens")
            rec["reply"] = text
            j = text.find("```")
            rec["think_words"] = len((text[:j] if j >= 0 else text).split())
            rec["bad"] = int(looped(text) or (rec["finish_tokens"] or 0) >= a.max_tokens - 8)
            try:
                inner = mcformat.extract(text)
                pred = mcformat.parse(inner, n=32, strict=True)
                rec["pred_mcb"] = inner
                k = design_mod.check(pred, ask.get("props") or {})
                rec.update(valid=1, props_frac=round(float(k["props_frac"]), 4),
                           quality=round(float(k["quality"]), 4),
                           pred_room_cells=rooms.room(pred))
            except mcformat.BuildError as e:
                rec.update(valid=0, props_frac=0.0, quality=0.0, pred_room_cells=0, parse_error=str(e)[:300])
        except Exception as e:
            rec.update(valid=0, props_frac=0.0, quality=0.0, pred_room_cells=0, bad=0, think_words=0, error=repr(e)[:300])
        return rec

    build_res, design_res = [], []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as ex:
            bfuts = [ex.submit(eval_build_one, it, sd) for it in builds for sd in seeds]
            for f in concurrent.futures.as_completed(bfuts):
                build_res.append(f.result())
            dfuts = [ex.submit(eval_design_one, ask, sd) for ask in designs for sd in seeds]
            for f in concurrent.futures.as_completed(dfuts):
                design_res.append(f.result())
    finally:
        if srv:
            srv.shutdown()

    build_res.sort(key=lambda r: (r["item_id"], r["seed"]))
    design_res.sort(key=lambda r: (str(r["id"]), r["seed"]))

    vb = [r for r in build_res if r["valid"]]
    hb = [r for r in build_res if r["target_room_cells"] >= 4]
    sb = [r for r in build_res if r["target_room_cells"] < 4]
    pb = [r for r in build_res if r["kind"] == "picture"]
    tb = [r for r in build_res if r["kind"] == "text"]

    rh = _mean([r["has_room"] for r in hb])
    rs = _mean([r["has_room"] for r in sb])
    summary = {
        "model": a.model,
        "prompt": a.prompt,
        "seeds": seeds,
        "reasoning_effort": a.reasoning_effort,
        "temperature": a.temperature,
        "max_tokens": a.max_tokens,
        "wall_seconds": round(time.time() - t0, 1),
        "n_builds": len(build_res),
        "n_design": len(design_res),
        "builds": {
            "valid": _mean([r["valid"] for r in build_res]),
            "picture_valid": _mean([r["valid"] for r in pb]),
            "text_valid": _mean([r["valid"] for r in tb]),
            "vbs2": _mean([r["vbs2"] for r in build_res]),
            "vbs2_picture": _mean([r["vbs2"] for r in pb]),
            "vbs2_text": _mean([r["vbs2"] for r in tb]),
            "vbs2_valid_only": _mean([r["vbs2"] for r in vb]),
            "outside_valid": _mean([r["outside_only"] for r in vb]),
            "shape_iou_best": _mean([r["shape_iou_best"] for r in build_res]),
            "block_iou": _mean([r["block_iou_best"] for r in build_res]),
            "floating_valid": _mean([r["floating_rate"] for r in vb]),
            "room_hollow": rh,
            "room_solid": rs,
            "room_gap": round(rh - rs, 4) if (rh is not None and rs is not None) else None,
            "median_lines_valid": round(st.median([r["lines"] for r in vb]), 1) if vb else 0.0,
            "request_errors": sum(1 for r in build_res if r.get("error")),
        },
        "design": {
            "valid": _mean([r["valid"] for r in design_res]),
            "quality": _mean([r["quality"] for r in design_res]),
            "props_frac": _mean([r["props_frac"] for r in design_res]),
            "request_errors": sum(1 for r in design_res if r.get("error")),
        } if design_res else None,
        "stability": {
            "median_think_words": round(st.median([r["think_words"] for r in build_res + design_res]), 1) if (build_res or design_res) else 0.0,
            "loops_or_caps_rate": _mean([r["bad"] for r in build_res + design_res]),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(out_dir / "builds_results.jsonl", "w") as f:
        for r in build_res:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / "design_results.jsonl", "w") as f:
        for r in design_res:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
