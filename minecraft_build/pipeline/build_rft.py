"""v3 on-policy best-of-N RFT dataset (advisor 2026-12-10, after the v2.2 thinking-length collapse).

Every row is ONE verbatim base Inkling-2-Mini rollout at effort minimal: its own thinking + its own code, from the
same sample. Nothing is compressed, rewritten or stapled. Sources:
  * Phase 4 best-of-3 rows (runs/v2/rft_rows.jsonl, uncompressed; design + 138 houses),
  * fresh house samples (runs/v3/rft_samples.jsonl.samples.jsonl from rft_base.py --v3-filters, every valid mcb logged).
Hard requirements per sample: strict-valid (1,212-block parser), floating <= 0.05, row tokens <= --max-tokens,
thinking >= 60 words, no loop (gate_check.looped). Then at most one sample per prompt:
  picture: max (shape IoU, block IoU), kept if IoU >= --pic-iou;  text: same with --txt-iou;
  design: max (props, quality), kept if props >= .85 and quality >= .80; design capped at --design-share of the rows.
Leakage check as build_v4 (test/dev worlds, eval design seeds, open prompts) -> SystemExit on any hit.

  python3 build_rft.py --out data_v3rft
"""
import argparse
import collections
import json
import os
import random
import statistics
import sys

import mcformat
from build_v4 import IMAGE_TOKENS, leakage, tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "runs", "v2"))
from gate_check import looped  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase4", default=os.path.join(HERE, "runs/v2/rft_rows.jsonl"))
    ap.add_argument("--samples", default=os.path.join(HERE, "runs/v3/rft_samples.jsonl.samples.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "data_v3rft"))
    ap.add_argument("--effort", default="minimal")
    ap.add_argument("--max-tokens", type=int, default=3200)
    ap.add_argument("--min-think-words", type=int, default=60)
    ap.add_argument("--pic-iou", type=float, default=0.26)
    ap.add_argument("--txt-iou", type=float, default=0.30)
    ap.add_argument("--design-share", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true", help="report only")
    a = ap.parse_args()
    tk = tokenizer()
    src = os.path.join(HERE, "data_full_v3/train")
    rows = [json.loads(l) for l in open(os.path.join(src, "train.jsonl"))]
    metas = [json.loads(l) for l in open(os.path.join(src, "meta.jsonl"))]
    stats = collections.Counter()
    cands = collections.defaultdict(list)  # (v3_row, modality) -> [(key, think, mcb, score, block, tokens, src)]

    def ntok(i, think, mcb):
        msgs = json.loads(rows[i]["messages"])
        user = msgs[1]["content"]
        utext = " ".join(p.get("text", "") for p in user if isinstance(p, dict)) if isinstance(user, list) else str(user)
        return (len(tk.encode(msgs[0]["content"]).ids) + len(tk.encode(utext).ids) + len(tk.encode(think).ids)
                + len(tk.encode("```mcb\n" + mcb + "```").ids) + IMAGE_TOKENS * len(rows[i]["images"] or []) + 16)

    def consider(i, mod, think, mcb, score, block, n_tok, origin):
        if n_tok > a.max_tokens:
            stats[f"{mod}_too_long"] += 1; return
        if len(think.split()) < a.min_think_words:
            stats[f"{mod}_think_short"] += 1; return
        if looped(think + "\n" + mcb):
            stats[f"{mod}_loop"] += 1; return
        cands[(i, mod)].append({"think": think, "mcb": mcb, "score": score, "block": block, "tokens": n_tok,
                                "origin": origin})

    for r in map(json.loads, open(a.phase4)):
        msgs = json.loads(r["messages"]); i = r["_meta"]["v3_row"]; mod = r["_modality"]
        think = msgs[2].get("reasoning_content", ""); mcb = mcformat.extract(msgs[2]["content"])
        consider(i, mod, think, mcb, tuple(r["_meta"]["score"]), 0.0, ntok(i, think, mcb), "phase4")
    if os.path.exists(a.samples):
        for s in map(json.loads, open(a.samples)):
            if "mcb" not in s or s.get("reject"):
                stats["sample_" + (s.get("reject") or ("error" if "error" in s else "nomcb"))] += 1; continue
            i = int(s["i"])
            n_tok = (s.get("prompt_tokens") or 0) + (s.get("completion_tokens") or 0)
            n_tok = max(n_tok, ntok(i, s["think"], s["mcb"]))
            consider(i, s["modality"], s["think"], s["mcb"], tuple(s["score"]), s.get("block_iou") or 0.0, n_tok,
                     "v3")
    picked = {"picture": [], "text": [], "design": []}
    for (i, mod), cs in cands.items():
        best = max(cs, key=lambda c: (c["score"], c["block"], -c["tokens"]))
        if mod == "design":
            if best["score"][0] < 0.85 or best["score"][1] < 0.80:
                stats["design_below_bar"] += 1; continue
        elif best["score"][0] < (a.pic_iou if mod == "picture" else a.txt_iou):
            stats[f"{mod}_below_iou"] += 1; continue
        picked[mod].append((i, best))
    rng = random.Random(a.seed)
    houses = len(picked["picture"]) + len(picked["text"])
    max_design = int(a.design_share / (1 - a.design_share) * houses)
    if len(picked["design"]) > max_design:
        # random among equal scores: a shortest-first tie-break would bias the set toward short thinking
        picked["design"].sort(key=lambda t: (t[1]["score"], rng.random()), reverse=True)
        stats["design_capped"] = len(picked["design"]) - max_design
        picked["design"] = picked["design"][:max_design]
    out_rows, out_meta = [], []
    for mod, lst in picked.items():
        for i, c in lst:
            msgs = json.loads(rows[i]["messages"])
            new = [msgs[0], msgs[1], {"role": "assistant", "content": "```mcb\n" + c["mcb"].rstrip("\n") + "\n```",
                                      "reasoning_content": c["think"]}]
            out_rows.append({"messages": json.dumps(new), "images": rows[i]["images"], "reasoning_effort": a.effort})
            out_meta.append({"kind": "rft", "modality": mod, "meta": {"v3_row": i, "kind": metas[i]["meta"]["kind"],
                             "score": list(c["score"]), "block": c["block"], "tokens": c["tokens"],
                             "origin": c["origin"]}})
    leak = leakage(out_rows, out_meta, metas)
    if leak:
        raise SystemExit(f"LEAKAGE: {leak[:5]} ({len(leak)} rows)")
    order = list(range(len(out_rows))); rng.shuffle(order)
    rep = {"rows": len(out_rows), "leakage_rows": 0, "filters": dict(stats),
           "by_modality": {m: len(l) for m, l in picked.items()},
           "share": {m: round(len(l) / max(1, len(out_rows)), 3) for m, l in picked.items()},
           "mean_iou": {m: round(statistics.mean(c["score"][0] for _, c in l), 3) for m, l in picked.items() if l},
           "mean_block_iou": {m: round(statistics.mean(c["block"] for _, c in l), 3) for m, l in picked.items()
                              if l and m != "design"},
           "design_mean_quality": round(statistics.mean(c["score"][1] for _, c in picked["design"]), 3)
           if picked["design"] else None,
           "tokens_median": statistics.median(c["tokens"] for l in picked.values() for _, c in l) if out_rows else 0,
           "tokens_max": max(c["tokens"] for l in picked.values() for _, c in l) if out_rows else 0,
           "think_words_median": statistics.median(len(c["think"].split()) for l in picked.values() for _, c in l)
           if out_rows else 0,
           "origin": dict(collections.Counter(c["origin"] for l in picked.values() for _, c in l)),
           "prompts_with_candidates": dict(collections.Counter(m for (_, m) in cands))}
    print(json.dumps(rep, indent=1))
    if a.dry:
        return
    os.makedirs(os.path.join(a.out, "train"), exist_ok=True)
    with open(os.path.join(a.out, "train", "train.jsonl"), "w") as f, \
            open(os.path.join(a.out, "train", "meta.jsonl"), "w") as g:
        for k in order:
            f.write(json.dumps(out_rows[k]) + "\n"); g.write(json.dumps(out_meta[k]) + "\n")
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
