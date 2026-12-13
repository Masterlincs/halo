"""v5 dataset (advisor Q24): ~50% surgically repaired own rollouts + ~50% clean on-policy anchors ranked by OUTSIDE-ONLY score.
  python3 build_v5.py --out data_v5b            (Goal B: valid first time)
  python3 build_v5.py --out data_v5c --carve    (Goal C: B + real interiors on buildings whose target has room)
All rows: effort minimal, prompts from the training split only (leakage check -> SystemExit), <= --max-tokens."""
import argparse, collections, glob, json, multiprocessing as mp, os, random, re, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "runs/v2")); sys.path.insert(0, os.path.join(HERE, "runs/v5"))
import numpy as np
import design, feedback as fb, mcformat, repair_syntax, vbs
from build_v4 import IMAGE_TOKENS, leakage, tokenizer
from gate_check import looped
from rooms import ext, room
NOTES = ["Carve interior room with fill .", "Hollow inside using fill .", "Then carve the inside out with fill . so it is a room.",
         "Interior: fill . to leave a room.", "Inside should be hollow: fill . at the end.", "Finally clear interior with fill .",
         "Leave room inside, carve with fill .", "Need hollow interior: use fill . last."]
TGT = {}; PROPS = {}; CARVE = False


def fill(b):
    a = np.array(list(b)); return len(b) / float(np.prod(a.max(0) - a.min(0) + 1))


def maxbox(H):
    best = (0, None); nx, ny, nz = H.shape
    for y0 in range(ny):
        C = np.ones((nx, nz), bool)
        for y1 in range(y0, ny):
            C &= H[:, y1]
            if not C.any(): break
            h = y1 - y0 + 1
            if h < 2: continue
            ht = np.zeros(nz, int)
            for x in range(nx):
                ht = np.where(C[x], ht + 1, 0); s = []
                for z in range(nz + 1):
                    cur = ht[z] if z < nz else 0; z0 = z
                    while s and s[-1][1] >= cur:
                        zs, hh = s.pop()
                        if hh >= 2 and z - zs >= 2 and hh * (z - zs) * h > best[0]: best = (int(hh * (z - zs) * h), tuple(map(int, (x - hh + 1, y0, zs, x, y1, z - 1))))
                        z0 = zs
                    s.append((z0, cur))
    return best


def carve(mcb, p):
    G = np.zeros((34, 34, 34), bool); a = np.array(list(p)) + 1; G[a[:, 0], a[:, 1], a[:, 2]] = True
    H = G.copy()
    for ax in range(3):
        for d in (1, -1): H &= np.roll(G, d, ax)
    H0 = H[1:33, 1:33, 1:33].copy()
    for q, sp in p.items():
        if mcformat.kind(sp) == "door": H0[q] = False
    H = H0.copy(); L = []; cut = set()
    for _ in range(3):
        v, b = maxbox(H)
        if v < 8: break
        L.append("fill . " + " ".join(map(str, b))); H[b[0]:b[3] + 1, b[1]:b[4] + 1, b[2]:b[5] + 1] = False
        cut |= {(x, y, z) for x in range(b[0], b[3] + 1) for y in range(b[1], b[4] + 1) for z in range(b[2], b[5] + 1)}
    if L:  # clear the two cells right behind an existing door when they lead into the carved room
        for (x, y, z), s in p.items():
            if mcformat.kind(s) != "door" or p.get((x, y + 1, z)) != s: continue
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                c = [(x + dx, y + k, z + dz) for k in (0, 1)]
                if all(min(q) >= 0 and max(q) < 32 and H0[q] and q not in cut for q in c) and any((q[0] + ex, q[1], q[2] + ez) in cut for q in c for ex, ez in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                    L.append("fill . " + " ".join(map(str, c[0] + c[1]))); cut |= set(c)
    return mcb.rstrip("\n") + "\n" + "\n".join(L) + "\n" if L else mcb, L


NOHOLLOW = re.compile(r"(avoid|no need (?:to|for)|don'?t|do not|not|without|skip|no)\s+(?:\w+\s+){0,2}(hollow|carv|interior)|(interior|inside)\s+(?:is |stays |be |can be |remains? |as )?(solid|invisible|filled|hidden)|solid (inside|interior|fill ok)|(keep|leave|make)\s+(?:it |body |house |them )?solid", re.I)


def door_runs_bad(p):
    """any vertical run of one door spec whose height is odd (e.g. 3-tall stacks)."""
    for (x, y, z), s in p.items():
        if mcformat.kind(s) == "door" and p.get((x, y - 1, z)) != s:
            h = 1
            while p.get((x, y + h, z)) == s: h += 1
            if h % 2: return True
    return False


SAYS_ONE = re.compile(r"[^.\n;]*\b(auto\w*[^.\n;]{0,25}(2|two)[ -]?(tall|high|cells?)|(only|just) (the )?(bottom|lower) (half|cell)|one set (covers|places|can be)|single[- ]cell|occup\w+ 2 cells each|shorthand 2 cells|implicitly|renderer (likely|will|should|may) (handle|add|extend))[^.\n;]*", re.I)


def stale_door(think):
    """reasoning that quotes or leans on the old, unclear door sentence."""
    return bool(re.search(r"doors? face a side, 2 cells|door shorthand|2 cells tall\W+(so|maybe|probably|likely)", think, re.I)) or any("door" in m[0].lower() for m in SAYS_ONE.finditer(think))


def fix_door_thinking(think, mcb):
    """one-cell door placements drafted in the thinking get their second cell, unless the thinking places it separately.
    -> thinking, or None when it states in words that one cell is enough."""
    pal = {t[0]: t[1] for t in (l.split() for l in mcb.splitlines()) if len(t) == 2}; D = [k for k, b in pal.items() if mcformat.kind(b) == "door"]
    if any("door" in m[0].lower() or re.search(rf"set ({'|'.join(map(re.escape, D))}) ", m[0]) for m in SAYS_ONE.finditer(think)) if D else False: return None
    final = {q for q, s in mcformat.parse(mcb, n=32, strict=True).items() if mcformat.kind(s) == "door"}
    for k in D:
        pat = re.compile(rf"(?<![\w:]){re.escape(k)}((?: \d+ \d+ \d+)+)(?!\s*\d)")
        cells = set()
        for m in pat.finditer(think):
            v = list(map(int, m[1].split())); cells |= {tuple(v[q:q + 3]) for q in range(0, len(v) - len(v) % 3, 3)}
        def sub(m):
            x, y, z = map(int, m.groups()[1:])
            if (x, y + 1, z) in cells or (x, y - 1, z) in cells: return m[0]
            ny = y - 1 if (x, y - 1, z) in final and (x, y + 1, z) not in final else y + 1
            return f"{m[0]} {x} {ny} {z}"
        think = re.sub(rf"(set {re.escape(k)}) (\d+) (\d+) (\d+)(?!\s*\d)", sub, think)
    return think


def work(c):
    if c["src"] == "repair":
        t, m, e = repair_syntax.repair(c["think"], c["mcb"])
        if not m: c["drop"] = "unrepairable"; return c
        c.update(think=t, mcb=m, edits=sorted(set(e)))
    try: p = mcformat.parse(c["mcb"], n=32, strict=True)
    except Exception: c["drop"] = "invalid"; return c
    if door_runs_bad(p): c["drop"] = "door_not_2_tall"; return c
    if c["src"] == "repair" and "door" in c["edits"]:
        t = fix_door_thinking(c["think"], c["mcb"])
        if t is None: c["drop"] = "think_contradicts_door"; return c
        c["think"] = t
    c["floating"] = fb.analyze(p)[0].get("floating_blocks", 0) / len(p); c["outside"] = None
    if c["floating"] > .03: c["drop"] = "floating"; return c
    if len(c["think"].split()) < 60: c["drop"] = "think_short"; return c
    if looped(c["think"] + "\n" + c["mcb"]): c["drop"] = "loop"; return c
    if c["mod"] == "design":
        k = design.check(p, PROPS[c["i"]]); c.update(props=k["props_frac"], quality=k["quality"], key=k["props_frac"] + k["quality"])
        if c["src"] == "anchor" and (c["props"] < .85 or c["quality"] < .9): c["drop"] = "design_below_bar"
    else:
        t = mcformat.parse(TGT[c["i"]], n=32, strict=True); c["troom"], c["room0"] = room(t), room(p); tf = fill(t)
        if CARVE and c["troom"] >= 4 and c["room0"] < 4 and tf < .60:
            m, L = carve(c["mcb"], p)
            if L and NOHOLLOW.search(c["think"]): c["drop"] = "think_contradicts_carve"; return c
            if L:
                q = mcformat.parse(m, n=32, strict=True)
                if room(q) >= 4 and fb.analyze(q)[0].get("floating_blocks", 0) / len(q) <= .03:
                    c["mcb"], c["carved"], p = m, len(L), q; c["think"] = c["think"].rstrip() + "\n" + NOTES[(c["i"] * 7 + int(c["k"])) % len(NOTES)]
        if CARVE and c["troom"] == 0 and room(p) >= 4: c["drop"] = "hollow_on_solid_target"; return c
        s = vbs.score2(t, p); c.update(room=room(p), vbs2=float(s["vbs2"]), outside=float(ext(s)), key=float(ext(s)), pfill=fill(p), tfill=tf)
        lim = .30 if c["src"] == "repair" else .25
        if c["pfill"] > tf + lim and (c["src"] == "anchor" or tf < .65): c["drop"] = "too_solid"
    c["lines"] = sum(l.startswith(("fill", "set")) for l in c["mcb"].splitlines())
    return c


def main():
    global CARVE
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--carve", action="store_true"); ap.add_argument("--prompt", default="", help="system prompt file for every row (prompt_v2.md: clear door sentence); also drops door repairs and old-door-sentence reasoning")
    ap.add_argument("--max-tokens", type=int, default=3950); ap.add_argument("--anchors", type=int, default=720); ap.add_argument("--design-share", type=float, default=.30)
    ap.add_argument("--repair-floor", type=float, default=.15); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); CARVE = a.carve; tk = tokenizer(); rng = random.Random(a.seed); stats = collections.Counter(); C = []
    src = os.path.join(HERE, "data_full_v3/train"); metas = [json.loads(l) for l in open(f"{src}/meta.jsonl")]; n0 = len(metas)
    metas += [json.loads(l) for l in open(os.path.join(HERE, "data_traps/train/meta.jsonl"))]
    for pool, fs in (("base", ["runs/v3/rft_samples.jsonl.samples.jsonl", "runs/v2/rft_rows.jsonl.samples.jsonl"]), ("v3", sorted(glob.glob(os.path.join(HERE, "runs/v4/samples*.jsonl.samples.jsonl"))))):
        for f in fs:
            for s in map(json.loads, open(os.path.join(HERE, f))):
                d = {"i": int(s["i"]), "k": s["k"], "mod": s["modality"], "pool": pool, "think": s.get("think") or ""}
                if s.get("reject") == "invalid":
                    ans = s.get("answer") or (s["answer_tail"] if "```" in s["answer_tail"][:20] else None)
                    if ans: C.append({**d, "src": "repair", "mcb": mcformat.extract(ans)})
                elif s.get("mcb") and not s.get("reject"): C.append({**d, "src": "anchor", "mcb": s["mcb"]})
    for r in map(json.loads, open(os.path.join(HERE, "runs/v2/rft_rows.jsonl"))):
        m = json.loads(r["messages"])[2]; C.append({"i": r["_meta"]["v3_row"], "k": 99, "mod": r["_modality"], "pool": "base", "src": "anchor", "think": m.get("reasoning_content", ""), "mcb": mcformat.extract(m["content"])})
    need = {c["i"] for c in C}; rows = {}
    for off, f in ((0, f"{src}/train.jsonl"), (n0, os.path.join(HERE, "data_traps/train/train.jsonl"))):
        for n, l in enumerate(open(f), off):
            if n in need: r = json.loads(l); rows[n] = r; TGT[n] = mcformat.extract(json.loads(r["messages"])[2]["content"])
    for i in need:
        if "design_props" in metas[i]["meta"]: PROPS[i] = metas[i]["meta"]["design_props"]
    print("candidates", collections.Counter((c["src"], c["mod"]) for c in C), flush=True)
    if a.prompt:
        os.environ["MC_PROMPT"] = a.prompt; import eval as ev; sysnew = ev.system_text()
        for r in rows.values():
            ms = json.loads(r["messages"]); ms[0]["content"] = sysnew; r["messages"] = json.dumps(ms)
    with mp.get_context("fork").Pool(4) as pool: C = pool.map(work, C, chunksize=16)
    ok = []
    for c in C:
        if "drop" in c: stats[f"{c['src']}:{c['drop']}"] += 1; continue
        if a.prompt and c["src"] == "repair" and "door" in c["edits"]: stats["repair:door_fixed_by_prompt"] += 1; continue
        if a.prompt and stale_door(c["think"]): stats[f"{c['src']}:stale_door_reasoning"] += 1; continue
        ms = json.loads(rows[c["i"]]["messages"]); u = ms[1]["content"]; u = " ".join(p.get("text", "") for p in u if isinstance(p, dict)) if isinstance(u, list) else u
        c["tokens"] = sum(len(tk.encode(x).ids) for x in (ms[0]["content"], u, c["think"], "```mcb\n" + c["mcb"] + "```")) + IMAGE_TOKENS * len(rows[c["i"]]["images"] or []) + 16
        if c["tokens"] > a.max_tokens: stats[f"{c['src']}:too_long"] += 1; continue
        ok.append(c)
    R = []
    for g in (lambda c: c["mod"] == "design", lambda c: c["mod"] != "design"):  # quality floor: drop the worst 15% of repairs
        x = sorted((c for c in ok if c["src"] == "repair" and g(c)), key=lambda c: c["key"]); cut = int(a.repair_floor * len(x)); stats["repair:quality_floor"] += cut; R += x[cut:]
    cnt = collections.Counter(); R2 = []
    for c in sorted(R, key=lambda c: -c["key"]):
        if cnt[c["i"], c["mod"]] < 2: cnt[c["i"], c["mod"]] += 1; R2.append(c)
        else: stats["repair:3rd_for_prompt"] += 1
    R = R2; best = {}
    for c in ok:
        k = (c["i"], c["mod"])
        if c["src"] == "anchor" and (k not in best or (c["key"], -c["tokens"]) > (best[k]["key"], -best[k]["tokens"])): best[k] = c
    total = len(R) + a.anchors; nd = max(0, int(a.design_share * total) - sum(c["mod"] == "design" for c in R))
    D = sorted((c for c in best.values() if c["mod"] == "design"), key=lambda c: (-c["key"], rng.random()))[:nd]
    Hs = [c for c in best.values() if c["mod"] != "design"]
    if CARVE:  # keep solid-target builds as explicit negatives
        neg = sorted((c for c in Hs if c["troom"] == 0), key=lambda c: -c["key"])[:int(.2 * a.anchors)]
    else: neg = []
    nid = {id(c) for c in neg}; nt = int(.3 * (a.anchors - len(D)))
    Tx = sorted((c for c in Hs if c["mod"] == "text" and id(c) not in nid), key=lambda c: -c["key"])[:max(0, nt - sum(c["mod"] == "text" for c in neg))]
    Px = sorted((c for c in Hs if c["mod"] == "picture" and id(c) not in nid), key=lambda c: -c["key"])[:a.anchors - len(D) - len(Tx) - len(neg)]
    sel = R + D + neg + Tx + Px; rng.shuffle(sel); out, om = [], []
    for c in sel:
        ms = json.loads(rows[c["i"]]["messages"])
        out.append({"messages": json.dumps([ms[0], ms[1], {"role": "assistant", "content": "```mcb\n" + c["mcb"].rstrip("\n") + "\n```", "reasoning_content": c["think"]}]), "images": rows[c["i"]]["images"], "reasoning_effort": "minimal"})
        om.append({"kind": "rft", "modality": c["mod"], "meta": {"v3_row": c["i"], "kind": metas[c["i"]]["meta"]["kind"], **{k: c.get(k) for k in ("src", "pool", "k", "edits", "carved", "tokens", "outside", "vbs2", "pfill", "tfill", "troom", "room0", "room", "props", "quality", "lines", "floating")}}})
        assert mcformat.parse(c["mcb"], n=32, strict=True)
    bad = leakage(out, om, metas)
    if bad: raise SystemExit(f"LEAKAGE {bad[:5]} ({len(bad)})")
    md = lambda xs: round(st.median(xs), 3) if xs else None; H = [c for c in sel if c["mod"] != "design"]
    rep = {"rows": len(sel), "by": {" ".join(k): v for k, v in sorted(collections.Counter((c["src"], c["pool"], c["mod"]) for c in sel).items())}, "repair_edits": dict(collections.Counter(e for c in sel for e in c.get("edits", []))),
           "design_share": round(sum(c["mod"] == "design" for c in sel) / len(sel), 3), "carved": sum(bool(c.get("carved")) for c in sel), "house_target_has_room": sum(c["troom"] >= 4 for c in H), "of_those_row_has_room": sum(c["troom"] >= 4 and c["room"] >= 4 for c in H),
           "solid_targets": sum(c["troom"] == 0 for c in H), "outside_median": {s: md([c["outside"] for c in H if c["src"] == s]) for s in ("repair", "anchor")}, "vbs2_median": {s: md([c["vbs2"] for c in H if c["src"] == s]) for s in ("repair", "anchor")},
           "pred_fill": md([c["pfill"] for c in H]), "tgt_fill": md([c["tfill"] for c in H]), "lines": md([c["lines"] for c in sel]), "tokens": [md([c["tokens"] for c in sel]), max(c["tokens"] for c in sel)], "think_words": md([len(c["think"].split()) for c in sel]), "prompts": len({(c["i"], c["mod"]) for c in sel}), "dropped": dict(stats), "leakage": 0}
    os.makedirs(os.path.join(HERE, a.out, "train"), exist_ok=True)
    with open(os.path.join(HERE, a.out, "train/train.jsonl"), "w") as f, open(os.path.join(HERE, a.out, "train/meta.jsonl"), "w") as g:
        for r, m in zip(out, om): f.write(json.dumps(r) + "\n"); g.write(json.dumps(m) + "\n")
    json.dump(rep, open(os.path.join(HERE, a.out, "report.json"), "w"), indent=1); print(json.dumps(rep, indent=1))


if __name__ == "__main__": main()
