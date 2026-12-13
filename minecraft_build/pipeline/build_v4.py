"""Dataset v4 (PLAN_v2.md Phase 5): v3 rows re-targeted through simplify.py + plan_trace.py, plus base RFT traces.

  python3 build_v4.py --effort low --out data_v4 [--rft rft_rows.jsonl]

Drops: lessons, mod-pack, extra-pack, repair rows; VoxHouse3D dev worlds (simplify.DEV_WORLDS); "hard" rows unless
the simplified answer is <=45 lines; things/drill rows unless <=40 lines. Every kept row: assistant content = the
simplified mcb block, reasoning_content = a programmatic plan (trained via patches/think_loss.py), reasoning_effort
= --effort. Rows over --max-tokens (text tokens + an image allowance) are dropped. Writes train/train.jsonl (same
columns as v3: messages JSON string, images data URIs, reasoning_effort), train/meta.jsonl and report.json.
"""
import argparse
import collections
import glob
import json
import os
import random
import statistics

import mcformat
import plan_trace
import simplify

HERE = os.path.dirname(os.path.abspath(__file__))
DROP_KINDS = {"lessons", "mods", "extra", "repair"}
LINE_CAPS = {"hard": 45, "things": 40, "drill": 40, "gen3": 110, "design": 85}  # advisor 2026-12-10: design <= 85, gen3 <= 110 (option B)
HOUSE_RFT_MIN_IOU = 0.35  # advisor: house RFT rows only as a small on-policy anchor, and only if close to the target
MIN_KEPT_SHARE = 0.5     # simplified build keeps < half the voxels (decor-heavy) -> no longer what the input shows
MAX_COLOUR_SHIFT = 30.0  # mean per-voxel texture-colour distance after the whitelist remap (~p99 of dry build 2)
IMAGE_TOKENS = 300  # allowance per image (conservative); Halo drops over-length rows rather than truncating


def tokenizer():
    from tokenizers import Tokenizer
    for f in glob.glob(os.path.join(HERE, ".inkling-tok", "**", "tokenizer.json"), recursive=True):
        return Tokenizer.from_file(f)
    raise SystemExit("no .inkling-tok tokenizer")


def leakage(out_rows, out_meta, metas):
    """Rows touching test worlds, dev worlds, eval design seeds or the open eval prompts (must be empty)."""
    import design
    import heldout
    open_texts = {t for t, _ in design.OPEN_PROMPTS}
    bad = []
    for k, (r, om) in enumerate(zip(out_rows, out_meta)):
        m = metas[om["meta"]["v3_row"]]["meta"] if om["kind"] == "rft" else om["meta"]
        if m.get("source") == "VoxHouse3D" and m.get("vox_world") in set(heldout.TEST_WORLDS) | set(simplify.DEV_WORLDS):
            bad.append((k, "world", m.get("vox_world")))
        parts = m.get("kind", "").split(":")
        if parts[0] == "design" and parts[-1].isdigit() and design.EVAL_SEED_LO <= int(parts[-1]) < design.EVAL_SEED_HI:
            bad.append((k, "eval_seed", m["kind"]))
        user = json.loads(r["messages"])[1]["content"]
        text = " ".join(p.get("text", "") for p in user if isinstance(p, dict)) if isinstance(user, list) else str(user)
        if any(t in text for t in open_texts):
            bad.append((k, "open_prompt", text[:60]))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "data_full_v3/train"))
    ap.add_argument("--out", default=os.path.join(HERE, "data_v4"))
    ap.add_argument("--effort", required=True)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--rft", default="", help="jsonl of base RFT rows (same columns), appended after filtering")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    tk = tokenizer()
    rng = random.Random(a.seed)
    os.makedirs(os.path.join(a.out, "train"), exist_ok=True)
    rows_in = open(os.path.join(a.src, "train.jsonl"))
    metas = [json.loads(l) for l in open(os.path.join(a.src, "meta.jsonl"))]
    stats = collections.Counter()
    by_kind = collections.Counter()
    by_mod = collections.Counter()
    toks, plan_toks, lines_kept = [], [], []
    out_rows, out_meta = [], []
    rft_in = [json.loads(l) for l in open(a.rft)] if a.rft else []
    rft_design_rows = {r["_meta"]["v3_row"] for r in rft_in if r.get("_modality") == "design"}
    for i, (line, meta) in enumerate(zip(rows_in, metas)):
        if a.limit and i >= a.limit:
            break
        m = meta["meta"]
        kind = m["kind"].split(":")[0]
        if kind in DROP_KINDS:
            stats[f"drop_kind_{kind}"] += 1; continue
        if m.get("source") == "VoxHouse3D" and m.get("vox_world") in simplify.DEV_WORLDS:
            stats["drop_dev_world"] += 1; continue
        if kind == "design" and meta.get("row", i) in rft_design_rows:
            stats["replaced_by_rft_design"] += 1; continue
        r = json.loads(line)
        msgs = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
        try:
            blocks = mcformat.parse(mcformat.extract(msgs[2]["content"]), n=32, strict=True)
            simp, text, st = simplify.simplify(blocks)
        except Exception as e:  # noqa: BLE001 - any failure drops the row, counted
            stats["drop_simplify_" + type(e).__name__] += 1; continue
        if st["kept_share"] < MIN_KEPT_SHARE:
            stats["drop_lost_too_much"] += 1; continue
        if st["colour_shift"] > MAX_COLOUR_SHIFT:
            stats["drop_colour_shift"] += 1; continue
        cap = LINE_CAPS.get(kind)
        if cap and st["lines"] > cap:
            stats[f"drop_lines_{kind}"] += 1; continue
        modality = "design" if kind == "design" else ("picture" if r["images"] else "text")
        user_text = " ".join(p.get("text", "") for p in msgs[1]["content"] if isinstance(p, dict) and p.get("type") == "text") \
            if isinstance(msgs[1]["content"], list) else str(msgs[1]["content"])
        plan = plan_trace.plan(simp, text, modality, rng, request=user_text if modality == "design" else None)
        answer = "```mcb\n" + text + "```"
        n_tok = (len(tk.encode(msgs[0]["content"]).ids) + len(tk.encode(user_text).ids) + len(tk.encode(plan).ids)
                 + len(tk.encode(answer).ids) + int(m.get("image_tokens") or IMAGE_TOKENS * len(r["images"])) + 16)
        if n_tok > a.max_tokens:
            stats["drop_too_long"] += 1; continue
        new = [msgs[0], msgs[1], {"role": "assistant", "content": answer, "reasoning_content": plan}]
        out_rows.append({"messages": json.dumps(new), "images": r["images"], "reasoning_effort": a.effort})
        out_meta.append({"v3_row": meta.get("row", i), "kind": kind, "modality": modality, "meta": m,
                         "simplify": st})
        toks.append(n_tok); plan_toks.append(len(tk.encode(plan).ids)); lines_kept.append(st["lines"])
        by_kind[kind] += 1; by_mod[modality] += 1
    n_prog = len(out_rows)
    rft_n = 0
    rft_think = []
    if a.rft:
        for r in rft_in:
            msgs = json.loads(r["messages"])
            if r.get("_modality") != "design" and r["_meta"]["score"][0] < HOUSE_RFT_MIN_IOU:
                stats["drop_rft_house_low_iou"] += 1; continue
            n_tok = sum(len(tk.encode(x).ids) for x in (msgs[0]["content"], msgs[2]["content"], msgs[2].get("reasoning_content", ""))) \
                + IMAGE_TOKENS * len(r.get("images") or []) + 200
            if n_tok > a.max_tokens:
                stats["drop_rft_too_long"] += 1; continue
            r["reasoning_effort"] = a.effort
            out_rows.append(r); out_meta.append({"kind": "rft", "modality": r.get("_modality", "design"), "meta": r.pop("_meta", {})})
            r.pop("_modality", None)
            rft_think.append(len(tk.encode(msgs[2].get("reasoning_content", "")).ids))
            rft_n += 1; by_mod["rft_" + out_meta[-1]["modality"]] += 1
    leak = leakage(out_rows, out_meta, metas)
    if leak:
        raise SystemExit(f"LEAKAGE: {leak[:5]} ({len(leak)} rows)")
    order = list(range(len(out_rows)))
    rng.shuffle(order)
    with open(os.path.join(a.out, "train", "train.jsonl"), "w") as f, open(os.path.join(a.out, "train", "meta.jsonl"), "w") as g:
        for k in order:
            f.write(json.dumps(out_rows[k]) + "\n"); g.write(json.dumps(out_meta[k]) + "\n")
    think_prog = sum(plan_toks)
    rep = {"rows": len(out_rows), "programmatic_rows": n_prog, "rft_rows": rft_n,
           "rft_share_rows": rft_n / max(1, len(out_rows)),
           "leakage_rows": 0,
           "rft_share_thinking_tokens": sum(rft_think) / max(1, sum(rft_think) + think_prog),
           "by_kind": dict(by_kind), "by_modality": dict(by_mod), "dropped": dict(stats),
           "effort": a.effort, "max_tokens": a.max_tokens,
           "tokens_median": statistics.median(toks) if toks else 0, "tokens_p95": sorted(toks)[int(0.95 * (len(toks) - 1))] if toks else 0,
           "plan_tokens_median": statistics.median(plan_toks) if plan_toks else 0,
           "rft_thinking_tokens_median": statistics.median(rft_think) if rft_think else 0,
           "answer_lines_median": statistics.median(lines_kept) if lines_kept else 0}
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
