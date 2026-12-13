"""v4-distill dataset (advisor Q15-Q17).

Stage 1, select (CPU, $0): score every candidate (Kimi teacher rows + on-policy v4/v3 rows) and apply the
detail/hollow filters. Writes runs/teacher/selected_teacher.jsonl (to GLM-rewrite) and selected_onpolicy.jsonl
(kept verbatim: their own Inkling thinking).
  common: strict-valid, floating <= .03, no loop
  picture: lines >= 20 (>= 14 if target < 250 voxels); tgt_fill - .20 <= pred_fill <= tgt_fill + .15;
           hollow >= .45 if tgt_fill < .55; VBS-2 >= --min-vbs2
  text:    lines >= 20 (>= 14 small); pred_fill <= min(.55, tgt_fill + .20); hollow >= .40 if tgt_fill < .55; VBS-2 >= min
  design/trap: lines >= 22; bbox fill <= .50 (unless a solid kind: statue/rock/hill); >= 4 base materials; props >= .85
Stage 2, build: rewritten teacher rows (rewrite_think.py output, checks passed) + on-policy rows -> data_v4distill/,
one row per prompt (teacher preferred; anchors from prompts without a teacher row first), all labelled effort minimal,
thinking >= 60 words, total <= 4,096 Inkling tokens, leakage check.

  python3 build_v4distill.py select
  python3 rewrite_think.py --in runs/teacher/selected_teacher.jsonl --out runs/teacher/rewritten.jsonl
  python3 build_v4distill.py build --anchors 480
"""
import argparse
import collections
import glob
import json
import multiprocessing as mp
import os
import random
import statistics
import sys

import numpy as np

import design
import feedback as fb
import mcformat
import vbs
from build_v4 import IMAGE_TOKENS, leakage, tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "runs", "v2"))
from gate_check import looped  # noqa: E402

SOLID_KINDS = {"statue", "rock", "hill"}
A = None


def nlines(m):
    return sum(1 for l in m.splitlines() if l.strip().startswith(("fill", "set")))


def fill_ratio(b):
    a = np.asarray(list(b))
    return len(b) / float(np.prod(a.max(0) - a.min(0) + 1))


def syntax_heavy(mcb, max_mats=10, max_palette=16, max_set_nums=30):
    """advisor Q19 B: > 10 distinct base materials, > 16 palette entries (option variants count), or a set line
    with > 30 numbers."""
    pal, mats, worst = 0, set(), 0
    for line in mcb.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "set":
            worst = max(worst, len(t) - 2)
        elif t[0] != "fill" and len(t) == 2:
            pal += 1; mats.add(mcformat.base(t[1]))
    return len(mats) > max_mats or pal > max_palette or worst > max_set_nums


def init(a):
    global A
    A = a


def judge(c):
    """c: {i, mod, mcb, think, origin, tgt_mcb | props, ...} -> c + metrics + 'drop' reason if rejected."""
    try:
        pred = mcformat.parse(c["mcb"], n=32, strict=True)
    except Exception:  # noqa: BLE001
        c["drop"] = "invalid"; return c
    if not pred:
        c["drop"] = "empty"; return c
    info, _ = fb.analyze(pred)
    c["floating"] = info.get("floating_blocks", 0) / len(pred)
    if c["floating"] > 0.03:
        c["drop"] = "floating"; return c
    if looped(c["think"] + "\n" + c["mcb"]):
        c["drop"] = "loop"; return c
    c["lines"] = nlines(c["mcb"])
    c["pred_fill"] = round(fill_ratio(pred), 3)
    mats = {mcformat.base(s) for s in pred.values()}
    if c["mod"] == "design":
        if c["lines"] < A.design_min_lines:
            c["drop"] = "lines"; return c
        if c["pred_fill"] > 0.50 and c["props"].get("kind") not in SOLID_KINDS:
            c["drop"] = "fill"; return c
        if len(mats) < 4:
            c["drop"] = "materials"; return c
        chk = design.check(pred, c["props"])
        c["props_frac"], c["quality"] = chk["props_frac"], chk["quality"]
        if chk["props_frac"] < 0.85:
            c["drop"] = "props"; return c
        c["key"] = (chk["props_frac"], chk["quality"], c["lines"])
        return c
    tgt = mcformat.parse(c["tgt_mcb"], n=32, strict=True)
    tf = fill_ratio(tgt)
    c["tgt_fill"] = round(tf, 3)
    min_lines = 14 if len(tgt) < 250 else A.house_min_lines
    if c["lines"] < min_lines:
        c["drop"] = "lines"; return c
    pf = c["pred_fill"]
    if c["mod"] == "picture" and not (tf - 0.20 <= pf <= tf + A.fill_hi_picture):
        c["drop"] = "fill"; return c
    if c["mod"] == "text" and pf > min(0.55, tf + A.fill_hi_text):
        c["drop"] = "fill"; return c
    s2 = vbs.score2(tgt, pred)
    c["vbs2"], c["hollow"] = s2["vbs2"], s2["hollow_density"]
    if tf < 0.55 and c["hollow"] < (0.45 if c["mod"] == "picture" else 0.40):
        c["drop"] = "hollow"; return c
    if c["vbs2"] < A.min_vbs2:
        c["drop"] = "vbs2"; return c
    c["key"] = (c["vbs2"], c["lines"])
    return c


def load_rows():
    src = os.path.join(HERE, "data_full_v3/train")
    rows = [json.loads(l) for l in open(os.path.join(src, "train.jsonl"))]
    metas = [json.loads(l) for l in open(os.path.join(src, "meta.jsonl"))]
    base_n = len(rows)
    ex = os.path.join(HERE, "data_traps/train")
    rows += [json.loads(l) for l in open(os.path.join(ex, "train.jsonl"))]
    metas += [json.loads(l) for l in open(os.path.join(ex, "meta.jsonl"))]
    return rows, metas, base_n


def select(a):
    rows, metas, base_n = load_rows()
    cands = []
    for pattern, origin in ((a.teacher, "teacher"), (a.v4, "v4"), (a.v3, "v3")):
        if origin not in a.origins.split(","):
            continue
        for path in sorted(glob.glob(pattern)):
            for s in map(json.loads, open(path)):
                if "mcb" not in s:
                    continue
                c = {k: s[k] for k in ("i", "k", "modality", "think", "mcb", "prompt_tokens", "completion_tokens",
                                       "think_tokens") if k in s}
                c.update({"mod": s["modality"], "origin": origin, "src_file": os.path.basename(path)})
                if c["mod"] == "design":
                    c["props"] = metas[c["i"]]["meta"]["design_props"]
                else:
                    c["tgt_mcb"] = mcformat.extract(json.loads(rows[c["i"]]["messages"])[2]["content"])
                cands.append(c)
    print(f"{len(cands)} candidates", file=sys.stderr, flush=True)
    with mp.Pool(a.workers, initializer=init, initargs=(a,)) as pool:
        out = pool.map(judge, cands, chunksize=16)
    stats = collections.Counter()
    best = {}
    for c in out:
        if "drop" in c:
            stats[f"{c['origin']}_{c['mod']}_{c['drop']}"] += 1
            continue
        stats[f"{c['origin']}_{c['mod']}_pass"] += 1
        k = (c["origin"] == "teacher", c["i"])
        if k not in best or c["key"] > best[k]["key"]:
            best[k] = c
    teacher = [c for (t, _), c in best.items() if t]
    onpol = [c for (t, _), c in best.items() if not t]
    for name, lst in ((f"selected_teacher{a.tag}.jsonl", teacher), (f"selected_onpolicy{a.tag}.jsonl", onpol)):
        if not lst:
            continue
        with open(os.path.join(HERE, "runs/teacher", name), "w") as f:
            for c in lst:
                c.pop("tgt_mcb", None)
                f.write(json.dumps(c) + "\n")

    def summ(lst, mod):
        g = [c for c in lst if c["mod"] == mod]
        if not g:
            return {}
        d = {"n": len(g), "lines_med": statistics.median(c["lines"] for c in g),
             "pred_fill_med": round(statistics.median(c["pred_fill"] for c in g), 3)}
        if mod != "design":
            d.update({"vbs2_med": round(statistics.median(c["vbs2"] for c in g), 3),
                      "tgt_fill_med": round(statistics.median(c["tgt_fill"] for c in g), 3)})
        return d
    print(json.dumps({"filters": dict(sorted(stats.items())),
                      "teacher": {m: summ(teacher, m) for m in ("picture", "text", "design")},
                      "onpolicy": {m: summ(onpol, m) for m in ("picture", "text", "design")}}, indent=1))


def build(a):
    rows, metas, base_n = load_rows()
    tk = tokenizer()
    rng = random.Random(a.seed)

    def total_tokens(i, think, mcb):
        m = json.loads(rows[i]["messages"])
        u = m[1]["content"]
        ut = " ".join(p.get("text", "") for p in u if isinstance(p, dict)) if isinstance(u, list) else str(u)
        return (len(tk.encode(m[0]["content"]).ids) + len(tk.encode(ut).ids) + len(tk.encode(think).ids)
                + len(tk.encode("```mcb\n" + mcb + "```").ids) + IMAGE_TOKENS * len(rows[i]["images"] or []) + 16)

    stats = collections.Counter()
    teacher = []
    for c in map(json.loads, open(a.rewritten)):
        if c.get("rewrite_fails"):
            stats["teacher_rewrite_fail"] += 1; continue
        if a.prune and syntax_heavy(c["mcb"]):
            stats["teacher_syntax_heavy"] += 1; continue
        teacher.append(c)
    onpol = [json.loads(l) for l in open(a.onpolicy)]
    picked, seen = [], set()
    for c in teacher:
        if c["i"] in seen:
            continue
        n = total_tokens(c["i"], c["think"], c["mcb"])
        if n > a.max_tokens or len(c["think"].split()) < 60:
            stats["teacher_len"] += 1; continue
        c["tokens"] = n; picked.append(c); seen.add(c["i"])
    rng.shuffle(onpol)
    onpol.sort(key=lambda c: c["i"] in seen)  # prompts without a teacher row first (stable after shuffle)
    anchor_seen = set()
    want = {"house": int(a.anchors * a.anchor_house_share), "design": a.anchors - int(a.anchors * a.anchor_house_share)}
    for c in onpol:
        g = "design" if c["mod"] == "design" else "house"
        if want[g] <= 0 or (c["i"] in seen and not a.anchor_allow_dup) or c["i"] in anchor_seen:
            continue
        n = total_tokens(c["i"], c["think"], c["mcb"])
        if n > a.max_tokens or len(c["think"].split()) < 60:
            stats["anchor_len"] += 1; continue
        c["tokens"] = n; picked.append(c); seen.add(c["i"]); anchor_seen.add(c["i"]); want[g] -= 1
    out_rows, out_meta = [], []
    for c in picked:
        m = json.loads(rows[c["i"]]["messages"])
        new = [m[0], m[1], {"role": "assistant", "content": "```mcb\n" + c["mcb"].rstrip("\n") + "\n```",
                            "reasoning_content": c["think"]}]
        out_rows.append({"messages": json.dumps(new), "images": rows[c["i"]]["images"], "reasoning_effort": a.effort})
        meta = {k: c.get(k) for k in ("origin", "lines", "pred_fill", "tgt_fill", "vbs2", "hollow", "props_frac",
                                      "quality", "tokens", "src_file", "think_tokens")}
        meta.update({"v3_row": c["i"], "kind": metas[c["i"]]["meta"]["kind"]})
        out_meta.append({"kind": "rft", "modality": c["mod"], "meta": meta})
    leak = leakage(out_rows, out_meta, metas)
    if leak:
        raise SystemExit(f"LEAKAGE: {leak[:5]} ({len(leak)} rows)")
    med = lambda xs: round(statistics.median(xs), 3) if xs else None  # noqa: E731
    houses = [c for c in picked if c["mod"] != "design"]
    rep = {"rows": len(picked), "by_origin": dict(collections.Counter(c["origin"] for c in picked)),
           "by_origin_mod": dict(collections.Counter(f"{c['origin']}_{c['mod']}" for c in picked)),
           "teacher_share": round(sum(c["origin"] == "teacher" for c in picked) / max(1, len(picked)), 3),
           "lines_median": med([c["lines"] for c in picked]),
           "house_pred_fill_median": med([c["pred_fill"] for c in houses]),
           "house_tgt_fill_median": med([c["tgt_fill"] for c in houses]),
           "house_vbs2_median": med([c["vbs2"] for c in houses]),
           "think_tokens_median": med([len(tk.encode(c["think"]).ids) for c in picked]),
           "tokens_median": med([c["tokens"] for c in picked]), "tokens_max": max(c["tokens"] for c in picked),
           "filters": dict(stats), "leakage_rows": 0}
    print(json.dumps(rep, indent=1))
    if a.dry:
        return
    order = list(range(len(out_rows))); rng.shuffle(order)
    os.makedirs(os.path.join(a.out, "train"), exist_ok=True)
    with open(os.path.join(a.out, "train", "train.jsonl"), "w") as f, \
            open(os.path.join(a.out, "train", "meta.jsonl"), "w") as g:
        for k in order:
            f.write(json.dumps(out_rows[k]) + "\n"); g.write(json.dumps(out_meta[k]) + "\n")
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("select", "build"))
    ap.add_argument("--teacher", default=os.path.join(HERE, "runs/teacher/gen_*.jsonl.samples.jsonl"))
    ap.add_argument("--v4", default=os.path.join(HERE, "runs/v4/samples*.jsonl.samples.jsonl"))
    ap.add_argument("--v3", default=os.path.join(HERE, "runs/v3/rft_samples.jsonl.samples.jsonl"))
    ap.add_argument("--min-vbs2", type=float, default=0.40)
    ap.add_argument("--origins", default="teacher,v4,v3")
    ap.add_argument("--tag", default="", help="suffix for the select output files")
    ap.add_argument("--house-min-lines", type=int, default=20)
    ap.add_argument("--design-min-lines", type=int, default=22)
    ap.add_argument("--fill-hi-picture", type=float, default=0.15)
    ap.add_argument("--fill-hi-text", type=float, default=0.20)
    ap.add_argument("--onpolicy", default=os.path.join(HERE, "runs/teacher/selected_onpolicy.jsonl"))
    ap.add_argument("--prune", action="store_true", help="drop syntax-heavy teacher rows (advisor Q19 B)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--rewritten", default=os.path.join(HERE, "runs/teacher/rewritten.jsonl"))
    ap.add_argument("--anchors", type=int, default=480)
    ap.add_argument("--anchor-allow-dup", action="store_true",
                    help="anchors may reuse a prompt that also has a teacher row (different answer, own thinking)")
    ap.add_argument("--anchor-house-share", type=float, default=0.55)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--effort", default="minimal")
    ap.add_argument("--out", default=os.path.join(HERE, "data_v4distill"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    (select if a.stage == "select" else build)(a)


if __name__ == "__main__":
    main()
