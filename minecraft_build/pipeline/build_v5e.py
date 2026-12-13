"""v5e hybrid dataset: Exterior Visual Detail + Prompt Fidelity + Selective Playable Interiors on prompt_v2.md.

Combines three strictly filtered pillars (0 leakage, all prompt_v2.md, strict 1-char symbols, 0 invented think names):
  1. Clean Kimi-K3.1-Pro teacher HOUSE builds (from data_v41safe, pruned for low syntax complexity + strict 1-char
     symbols + no stale_door + no invented_in_think + 16<=lines<=60 + exact hollow/solid match): teaches rich
     exterior detail (med ~37 lines), high prompt fidelity (outside-only ~0.73), and large organic rooms (~100 cells).
     Teacher DESIGN rows are excluded so design validity/quality stay 100% on-policy.
  2. Clean on-policy hollow + coordinate-planned carved HOUSE & DESIGN builds (100% native Inkling voice), plus
     surgical syntax repairs (block_name, 1-char symbol, option).
  3. Clean on-policy + teacher SOLID-target negatives (troom == 0, room == 0, zero 'fill .', zero positive hollow/carve
     thinking) at ~20-25% of the dataset so solid structures stay solid.

  python3 build_v5e.py --out data_v5e --prompt prompt_v2.md --teacher-src data_v41safe --anchors 800
"""
import argparse, collections, glob, json, multiprocessing as mp, os, random, re, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "runs/v2"))
sys.path.insert(0, os.path.join(HERE, "runs/v5"))
import numpy as np
import design, feedback as fb, mcformat, repair_syntax, vbs
from build_v4 import IMAGE_TOKENS, leakage, tokenizer
from gate_check import looped
from rooms import ext, room

CARVE_TEMPLATES = [
    "Carve interior room: {cmds}.",
    "Hollow inside room: {cmds}.",
    "Clear hidden interior: {cmds}.",
    "Interior room carve: {cmds}.",
    "Leave walkable room inside: {cmds}.",
    "Hollow interior last: {cmds}.",
]

TGT = {}
PROPS = {}

NOHOLLOW = re.compile(
    r"(avoid|no need (?:to|for)|don'?t|do not|not|without|skip|no)\s+(?:\w+\s+){0,2}(hollow|carv|interior)"
    r"|(interior|inside)\s*(?:\?\s*no\b|(?:is |stays |be |can be |remains? |as )?(?:solid|invisible|filled|hidden|not needed))"
    r"|solid\s+(?:inside|interior|fill ok|walls means|is\s+fine|ok\b|fine\b|body\b|works\b|enough\b)"
    r"|\bjust\s+solid\b"
    r"|(?:keep|leave|make)\s+(?:it |body |house |them |interior |inside )?solid"
    r"|add inside\?\s*no\b",
    re.I,
)

SOLID_CONTRADICT = re.compile(
    r"(?<!not\s)(?<!no\s)(?<!don't\s)(?<!do not\s)(?<!skip\s)(?<!without\s)(?<!avoid\s)\b(carv(?:e|ed|ing)?|fill\s+\.|walk[- ]?in\s+(?:room|interior)|hollow\s+(?:out|inside|interior|room))\b",
    re.I,
)

CLOSING_LINE = re.compile(
    r"^\s*(?:final|need\s+(?:one|final|only|exact)|output\s+(?:only|code)|reply\s+with|only\s+(?:one\s+)?(?:mcb\s+)?code|ensure\s+no\s+extra|no\s+extra|just\s+(?:one\s+)?code|now\s+(?:output|write)|write\s+(?:it|only|the|final|concise|mcb|code)|let'?s\s+(?:write|output|finalize)|done\.?\s*$|good\.?\s*final|ok,?\s*final|ready\s+to\s+write|code\s+block\s+only)",
    re.I,
)

SAYS_ONE = re.compile(
    r"[^.\n;]*\b(auto\w*[^.\n;]{0,25}(2|two)[ -]?(tall|high|cells?)|(only|just) (the )?(bottom|lower) (half|cell)|one set (covers|places|can be)|single[- ]cell|occup\w+ 2 cells each|shorthand 2 cells|implicitly|renderer (likely|will|should|may) (handle|add|extend))[^.\n;]*",
    re.I,
)

# Regex matching known invented block names in thinking
_ALL_COLORS = {"white", "black", "red", "orange", "yellow", "lime", "green", "cyan", "light_blue",
               "gray", "light_gray", "brown", "purple", "blue", "magenta", "pink"} | set(repair_syntax.COLOR)
_INVENTED_WORDS = sorted(
    set(repair_syntax.ALIAS.keys())
    | {f"{c}_{s}" for c in repair_syntax.COLOR for s in repair_syntax.SUFFIX}
    | {f"{c}_glass" for c in _ALL_COLORS}
    | {f"{c}_glass_pane" for c in _ALL_COLORS},
    key=len,
    reverse=True,
)
_V_CACHE = None


def _invented_re():
    global _V_CACHE
    if _V_CACHE is None:
        V = mcformat.vocab()
        bad = [w for w in _INVENTED_WORDS if w not in V and w not in mcformat.ALIASES and "_" in w]
        _V_CACHE = re.compile(r"(?<![a-z_])(?:" + "|".join(map(re.escape, bad)) + r")(?![a-z_])")
    return _V_CACHE


def fill(b):
    a = np.array(list(b))
    return len(b) / float(np.prod(a.max(0) - a.min(0) + 1))


def maxbox(H):
    best = (0, None)
    nx, ny, nz = H.shape
    for y0 in range(ny):
        C = np.ones((nx, nz), bool)
        for y1 in range(y0, ny):
            C &= H[:, y1]
            if not C.any():
                break
            h = y1 - y0 + 1
            if h < 2:
                continue
            ht = np.zeros(nz, int)
            for x in range(nx):
                ht = np.where(C[x], ht + 1, 0)
                s = []
                for z in range(nz + 1):
                    cur = ht[z] if z < nz else 0
                    z0 = z
                    while s and s[-1][1] >= cur:
                        zs, hh = s.pop()
                        if hh >= 2 and z - zs >= 2 and hh * (z - zs) * h > best[0]:
                            best = (int(hh * (z - zs) * h), tuple(map(int, (x - hh + 1, y0, zs, x, y1, z - 1))))
                        z0 = zs
                    s.append((z0, cur))
    return best


def carve(mcb, p):
    G = np.zeros((34, 34, 34), bool)
    a = np.array(list(p)) + 1
    G[a[:, 0], a[:, 1], a[:, 2]] = True
    H = G.copy()
    for ax in range(3):
        for d in (1, -1):
            H &= np.roll(G, d, ax)
    H0 = H[1:33, 1:33, 1:33].copy()
    for q, sp in p.items():
        if mcformat.kind(sp) == "door":
            H0[q] = False
    H = H0.copy()
    L = []
    cut = set()
    for _ in range(3):
        v, b = maxbox(H)
        if v < 8:
            break
        L.append("fill . " + " ".join(map(str, b)))
        H[b[0]:b[3] + 1, b[1]:b[4] + 1, b[2]:b[5] + 1] = False
        cut |= {(x, y, z) for x in range(b[0], b[3] + 1) for y in range(b[1], b[4] + 1) for z in range(b[2], b[5] + 1)}
    if L:
        for (x, y, z), s in p.items():
            if mcformat.kind(s) != "door" or p.get((x, y + 1, z)) != s:
                continue
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                c = [(x + dx, y + k, z + dz) for k in (0, 1)]
                if all(min(q) >= 0 and max(q) < 32 and H0[q] and q not in cut for q in c) and any(
                    (q[0] + ex, q[1], q[2] + ez) in cut for q in c for ex, ez in ((1, 0), (-1, 0), (0, 1), (0, -1))
                ):
                    L.append("fill . " + " ".join(map(str, c[0] + c[1])))
                    cut |= set(c)
    return mcb.rstrip("\n") + "\n" + "\n".join(L) + "\n" if L else mcb, L


def insert_carve_thought(think, L, seed_idx):
    """Insert a coordinate-specific carve plan right BEFORE trailing closing/format lines."""
    cmds = "; ".join(L)
    note = CARVE_TEMPLATES[seed_idx % len(CARVE_TEMPLATES)].format(cmds=cmds)
    lines = think.rstrip().splitlines()
    # Walk backwards over trailing empty or closing-boilerplate lines (within last 4 lines / 260 chars)
    ins = len(lines)
    tail_chars = 0
    for idx in range(len(lines) - 1, max(-1, len(lines) - 8), -1):
        ln = lines[idx].strip()
        tail_chars += len(ln)
        if tail_chars > 380:
            break
        if not ln:
            continue
        if CLOSING_LINE.search(ln) or (len(ln) < 180 and re.search(r"final.*(?:code|mcb)|only.*code block|one mcb code|need exactly code|write (?:mcb|code|it)\b|code block only|let'?s finalize", ln, re.I)):
            ins = idx
        else:
            break
    if ins < len(lines):
        # Insert before the closing block with clean spacing
        return "\n".join(lines[:ins] + [note, ""] + lines[ins:]).rstrip()
    return think.rstrip() + "\n" + note


def door_runs_bad(p):
    for (x, y, z), s in p.items():
        if mcformat.kind(s) == "door" and p.get((x, y - 1, z)) != s:
            h = 1
            while p.get((x, y + h, z)) == s:
                h += 1
            if h % 2:
                return True
    return False


def stale_door(think):
    return bool(re.search(r"doors? face a side, 2 cells|door shorthand|2 cells tall\W+(so|maybe|probably|likely)", think, re.I)) or any(
        "door" in m[0].lower() for m in SAYS_ONE.finditer(think)
    )


def has_long_symbol(mcb):
    for l in mcb.splitlines():
        t = l.split()
        if len(t) == 2 and t[0].lower() not in mcformat.KEYWORDS and t[0] != ".":
            if len(t[0]) > 1:
                return True
    return False


def work(c):
    if c["src"] == "repair":
        t, m, e = repair_syntax.repair(c["think"], c["mcb"])
        if not m:
            c["drop"] = "unrepairable"
            return c
        c.update(think=t, mcb=m, edits=sorted(set(e)))
    try:
        p = mcformat.parse(c["mcb"], n=32, strict=True)
    except Exception:
        c["drop"] = "invalid"
        return c
    if has_long_symbol(c["mcb"]):
        c["drop"] = "multi_char_symbol"
        return c
    if door_runs_bad(p):
        c["drop"] = "door_not_2_tall"
        return c
    if _invented_re().search(c["think"]):
        c["drop"] = "invented_in_think"
        return c
    c["floating"] = fb.analyze(p)[0].get("floating_blocks", 0) / len(p)
    c["outside"] = None
    if c["floating"] > 0.03:
        c["drop"] = "floating"
        return c
    if len(c["think"].split()) < 60:
        c["drop"] = "think_short"
        return c
    if looped(c["think"] + "\n" + c["mcb"]):
        c["drop"] = "loop"
        return c

    t = mcformat.parse(TGT[c["i"]], n=32, strict=True)
    troom = room(t)
    room0 = room(p)
    tf = fill(t)
    c["troom"], c["room0"] = troom, room0

    if c["mod"] == "design":
        k = design.check(p, PROPS[c["i"]])
        c.update(props=k["props_frac"], quality=k["quality"], key=k["props_frac"] + k["quality"])
        if c["src"] == "anchor" and (c["props"] < 0.85 or c["quality"] < 0.90):
            c["drop"] = "design_below_bar"
            return c
        if 0 < troom < 4:
            c["drop"] = "ambiguous_troom"
            return c
        if troom >= 4 and room0 < 4 and tf < 0.65:
            m, L = carve(c["mcb"], p)
            if L and NOHOLLOW.search(c["think"]):
                c["drop"] = "think_contradicts_carve"
                return c
            if L:
                q = mcformat.parse(m, n=32, strict=True)
                kq = design.check(q, PROPS[c["i"]])
                if (
                    room(q) >= 4
                    and fb.analyze(q)[0].get("floating_blocks", 0) / len(q) <= 0.03
                    and kq["props_frac"] >= max(0.85, c["props"] - 1e-6)
                    and kq["quality"] >= (0.90 if c["src"] == "anchor" else c["quality"] - 0.02)
                ):
                    c["mcb"], c["carved"], p = m, len(L), q
                    c["think"] = insert_carve_thought(c["think"], L, c["i"] * 7 + int(c["k"]))
                    c.update(props=kq["props_frac"], quality=kq["quality"], key=kq["props_frac"] + kq["quality"])
        if troom >= 4 and room(p) < 4:
            c["drop"] = "design_hollow_uncarvable"
            return c
        if troom == 0 and (room(p) >= 4 or "fill ." in c["mcb"] or SOLID_CONTRADICT.search(c["think"])):
            c["drop"] = "design_solid_contradict"
            return c
        c["room"] = room(p)
        c["pfill"], c["tfill"] = fill(p), tf
    else:
        if 0 < troom < 4:
            c["drop"] = "ambiguous_troom"
            return c
        if troom >= 4 and room0 < 4 and tf < 0.60:
            m, L = carve(c["mcb"], p)
            if L and NOHOLLOW.search(c["think"]):
                c["drop"] = "think_contradicts_carve"
                return c
            if L:
                q = mcformat.parse(m, n=32, strict=True)
                if room(q) >= 4 and fb.analyze(q)[0].get("floating_blocks", 0) / len(q) <= 0.03:
                    c["mcb"], c["carved"], p = m, len(L), q
                    c["think"] = insert_carve_thought(c["think"], L, c["i"] * 7 + int(c["k"]))
        if troom >= 4 and room(p) < 4:
            c["drop"] = "hollow_uncarvable"
            return c
        if troom == 0 and (room(p) >= 4 or "fill ." in c["mcb"] or SOLID_CONTRADICT.search(c["think"])):
            c["drop"] = "solid_contradict"
            return c
        s = vbs.score2(t, p)
        c.update(room=room(p), vbs2=float(s["vbs2"]), outside=float(ext(s)), key=float(ext(s)), pfill=fill(p), tfill=tf)
        lim = 0.30 if c["src"] == "repair" else 0.25
        if c["pfill"] > tf + lim and (c["src"] == "anchor" or tf < 0.65):
            c["drop"] = "too_solid"
            return c

    c["lines"] = sum(l.startswith(("fill", "set")) for l in c["mcb"].splitlines())
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="prompt_v2.md")
    ap.add_argument("--teacher-src", default="data_v41safe", help="clean pruned teacher dataset dir (house rows only; '' to disable)")
    ap.add_argument("--max-teacher", type=int, default=120, help="cap teacher rows so teacher stays <= ~25 pct of code tokens (Opus B3)")
    ap.add_argument("--max-tokens", type=int, default=3950)
    ap.add_argument("--anchors", type=int, default=800, help="number of on-policy anchor rows added alongside teacher + repairs")
    ap.add_argument("--design-share", type=float, default=0.22)
    ap.add_argument("--solid-share", type=float, default=0.28, help="target overall solid-target share across the whole dataset (Opus review: >=25 pct overall, >=30 pct builds)")
    ap.add_argument("--max-solid-per-prompt", type=int, default=3, help="allow up to K distinct clean solid rollouts per prompt to reach solid-share")
    ap.add_argument("--repair-floor", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    tk = tokenizer()
    rng = random.Random(a.seed)
    stats = collections.Counter()
    C = []
    src = os.path.join(HERE, "data_full_v3/train")
    metas = [json.loads(l) for l in open(f"{src}/meta.jsonl")]
    n0 = len(metas)
    metas += [json.loads(l) for l in open(os.path.join(HERE, "data_traps/train/meta.jsonl"))]

    for pool, fs in (
        ("base", ["runs/v3/rft_samples.jsonl.samples.jsonl", "runs/v2/rft_rows.jsonl.samples.jsonl"]),
        ("v3", sorted(glob.glob(os.path.join(HERE, "runs/v4/samples*.jsonl.samples.jsonl")))),
    ):
        for f in fs:
            for s in map(json.loads, open(os.path.join(HERE, f))):
                d = {"i": int(s["i"]), "k": s["k"], "mod": s["modality"], "pool": pool, "think": s.get("think") or ""}
                if s.get("reject") == "invalid":
                    ans = s.get("answer") or (s["answer_tail"] if "```" in (s.get("answer_tail") or "")[:20] else None)
                    if ans:
                        C.append({**d, "src": "repair", "mcb": mcformat.extract(ans)})
                elif s.get("mcb") and not s.get("reject"):
                    C.append({**d, "src": "anchor", "mcb": s["mcb"]})

    for r in map(json.loads, open(os.path.join(HERE, "runs/v2/rft_rows.jsonl"))):
        m = json.loads(r["messages"])[2]
        C.append({
            "i": r["_meta"]["v3_row"], "k": 99, "mod": r["_modality"], "pool": "base", "src": "anchor",
            "think": m.get("reasoning_content", ""), "mcb": mcformat.extract(m["content"]),
        })

    # Load clean pruned Kimi teacher HOUSE candidates (excluding design so design stays 100% on-policy)
    T_raw = []
    if a.teacher_src:
        t_rows = [json.loads(l) for l in open(os.path.join(HERE, a.teacher_src, "train/train.jsonl"))]
        t_metas = [json.loads(l) for l in open(os.path.join(HERE, a.teacher_src, "train/meta.jsonl"))]
        for tr_row, tm in zip(t_rows, t_metas):
            mm = tm["meta"]
            if mm.get("origin") != "teacher" or tm["modality"] == "design":
                continue
            ms = json.loads(tr_row["messages"])
            T_raw.append({
                "i": int(mm["v3_row"]), "k": 0, "mod": tm["modality"], "pool": "kimi", "src": "teacher",
                "think": ms[2].get("reasoning_content", ""), "mcb": mcformat.extract(ms[2]["content"]),
            })

    need = {c["i"] for c in C} | {c["i"] for c in T_raw}
    rows = {}
    for off, f in ((0, f"{src}/train.jsonl"), (n0, os.path.join(HERE, "data_traps/train/train.jsonl"))):
        for n, l in enumerate(open(f), off):
            if n in need:
                r = json.loads(l)
                rows[n] = r
                TGT[n] = mcformat.extract(json.loads(r["messages"])[2]["content"])
    for i in need:
        if "design_props" in metas[i]["meta"]:
            PROPS[i] = metas[i]["meta"]["design_props"]

    print("candidates on-policy:", collections.Counter((c["src"], c["mod"]) for c in C), "teacher_house:", len(T_raw), flush=True)

    os.environ["MC_PROMPT"] = a.prompt
    import eval as ev
    sysnew = ev.system_text()
    for r in rows.values():
        ms = json.loads(r["messages"])
        ms[0]["content"] = sysnew
        r["messages"] = json.dumps(ms)

    _invented_re()  # warm cache before fork

    # Filter teacher house candidates strictly (no synthetic carving on teacher: must already match hollow/solid + detail)
    T_ok = []
    inv_re = _invented_re()
    for c in T_raw:
        if has_long_symbol(c["mcb"]):
            stats["teacher:multi_char_symbol"] += 1; continue
        if stale_door(c["think"]):
            stats["teacher:stale_door"] += 1; continue
        if inv_re.search(c["think"]):
            stats["teacher:invented_in_think"] += 1; continue
        try:
            p = mcformat.parse(c["mcb"], n=32, strict=True)
        except Exception:
            stats["teacher:invalid"] += 1; continue
        if door_runs_bad(p):
            stats["teacher:door_not_2_tall"] += 1; continue
        lines = sum(l.startswith(("fill", "set")) for l in c["mcb"].splitlines())
        pal_n = sum(1 for l in c["mcb"].splitlines() if len(l.split()) == 2 and l.split()[0].lower() not in mcformat.KEYWORDS and l.split()[0] != ".")
        if lines < 16 or lines > 40 or pal_n > 10:
            stats["teacher:lines_or_pal_range"] += 1; continue
        t = mcformat.parse(TGT[c["i"]], n=32, strict=True)
        troom, proom = room(t), room(p)
        if 0 < troom < 4:
            stats["teacher:ambiguous_troom"] += 1; continue
        if troom >= 4 and proom < 4:
            stats["teacher:hollow_no_room"] += 1; continue
        if troom == 0 and (proom >= 4 or "fill ." in c["mcb"] or SOLID_CONTRADICT.search(c["think"])):
            stats["teacher:solid_contradict"] += 1; continue
        fl = fb.analyze(p)[0].get("floating_blocks", 0) / len(p)
        if fl > 0.03:
            stats["teacher:floating"] += 1; continue
        ms = json.loads(rows[c["i"]]["messages"])
        u = ms[1]["content"]
        u = " ".join(x.get("text", "") for x in u if isinstance(x, dict)) if isinstance(u, list) else u
        toks = (
            sum(len(tk.encode(x).ids) for x in (ms[0]["content"], u, c["think"], "```mcb\n" + c["mcb"] + "```"))
            + IMAGE_TOKENS * len(rows[c["i"]]["images"] or [])
            + 16
        )
        if toks > a.max_tokens:
            stats["teacher:too_long"] += 1; continue
        s = vbs.score2(t, p)
        c.update(
            troom=troom, room0=proom, room=proom, floating=fl, lines=lines, tokens=toks,
            vbs2=float(s["vbs2"]), outside=float(ext(s)), key=float(ext(s)), pfill=fill(p), tfill=fill(t),
        )
        T_ok.append(c)

    # Deduplicate teacher by (prompt, modality), cap at --max-teacher preferring compact high-outside-only rows (Opus B3)
    t_best = {}
    for c in T_ok:
        k = (c["i"], c["mod"])
        if k not in t_best or (c["key"], c["vbs2"]) > (t_best[k]["key"], t_best[k]["vbs2"]):
            t_best[k] = c
    t_solid = sorted((c for c in t_best.values() if c["troom"] == 0), key=lambda c: (-c["key"], c["lines"]))
    t_hollow = sorted((c for c in t_best.values() if c["troom"] >= 4), key=lambda c: (-c["key"], c["lines"]))
    T_sel = (t_solid + t_hollow)[:a.max_teacher]
    teacher_keys = {(c["i"], c["mod"]) for c in T_sel}

    with mp.get_context("fork").Pool(4) as pool:
        C = pool.map(work, C, chunksize=16)

    ok = []
    for c in C:
        if "drop" in c:
            stats[f"{c['src']}:{c['drop']}"] += 1
            continue
        if c["src"] == "repair" and "door" in c["edits"]:
            stats["repair:door_fixed_by_prompt"] += 1
            continue
        if c["src"] == "repair" and "long_symbol" in c["edits"]:
            stats["repair:long_symbol_think_mismatch"] += 1
            continue
        if stale_door(c["think"]):
            stats[f"{c['src']}:stale_door_reasoning"] += 1
            continue
        ms = json.loads(rows[c["i"]]["messages"])
        u = ms[1]["content"]
        u = " ".join(p.get("text", "") for p in u if isinstance(p, dict)) if isinstance(u, list) else u
        c["tokens"] = (
            sum(len(tk.encode(x).ids) for x in (ms[0]["content"], u, c["think"], "```mcb\n" + c["mcb"] + "```"))
            + IMAGE_TOKENS * len(rows[c["i"]]["images"] or [])
            + 16
        )
        if c["tokens"] > a.max_tokens:
            stats[f"{c['src']}:too_long"] += 1
            continue
        ok.append(c)

    # Repairs: keep top (1 - repair_floor), max 2 per prompt (skip prompts already covered by teacher)
    R = []
    for g in (lambda c: c["mod"] == "design", lambda c: c["mod"] != "design"):
        x = sorted((c for c in ok if c["src"] == "repair" and g(c) and (c["i"], c["mod"]) not in teacher_keys), key=lambda c: c["key"])
        cut = int(a.repair_floor * len(x))
        stats["repair:quality_floor"] += cut
        R += x[cut:]
    cnt = collections.Counter()
    R2 = []
    for c in sorted(R, key=lambda c: -c["key"]):
        if cnt[c["i"], c["mod"]] < 2:
            cnt[c["i"], c["mod"]] += 1
            R2.append(c)
        else:
            stats["repair:3rd_for_prompt"] += 1
    R = R2
    repair_keys = {(c["i"], c["mod"]) for c in R}

    # On-policy anchors: best per (prompt, modality) for hollow; up to --max-solid-per-prompt distinct rollouts for solid
    best = {}
    solid_pool = collections.defaultdict(list)
    for c in ok:
        if c["src"] != "anchor":
            continue
        k = (c["i"], c["mod"])
        if k in teacher_keys or k in repair_keys:
            continue
        if c["troom"] == 0:
            solid_pool[k].append(c)
        else:
            score_key = (c["key"], -c["tokens"])
            if k not in best or score_key > (best[k]["key"], -best[k]["tokens"]):
                best[k] = c

    # Deduplicate solid rollouts per prompt by mcb text and keep up to --max-solid-per-prompt best per prompt
    solid_house_cands, solid_design_cands = [], []
    for k, cs in solid_pool.items():
        cs_sorted = sorted(cs, key=lambda c: (-c["key"], c["tokens"]))
        seen_mcb = set()
        kept_k = []
        for c in cs_sorted:
            if c["mcb"] in seen_mcb:
                continue
            seen_mcb.add(c["mcb"])
            kept_k.append(c)
            if len(kept_k) >= a.max_solid_per_prompt:
                break
        if k[1] == "design":
            solid_design_cands.extend(kept_k)
        else:
            solid_house_cands.extend(kept_k)

    total_est = len(T_sel) + len(R) + a.anchors
    nd = max(0, int(a.design_share * total_est) - sum(c["mod"] == "design" for c in R))
    des_hollow = sorted((c for c in best.values() if c["mod"] == "design" and c["troom"] >= 4), key=lambda c: (-c["key"], rng.random()))
    des_solid = sorted(solid_design_cands, key=lambda c: (-c["key"], rng.random()))[:max(40, int(0.25 * nd))]
    D = (des_solid + des_hollow)[:nd]

    already_solid = sum(c["troom"] == 0 for c in T_sel + R + D)
    neg_needed = max(0, int(a.solid_share * total_est) - already_solid)
    neg = sorted(solid_house_cands, key=lambda c: (-c["key"], c["tokens"]))[:neg_needed]

    Hs_hollow = [c for c in best.values() if c["mod"] != "design" and c["troom"] >= 4]
    rem = max(0, a.anchors - len(D) - len(neg))
    nt = int(0.32 * rem)
    Tx = sorted((c for c in Hs_hollow if c["mod"] == "text"), key=lambda c: -c["key"])[:nt]
    Px = sorted((c for c in Hs_hollow if c["mod"] == "picture"), key=lambda c: -c["key"])[:max(0, rem - len(Tx))]

    sel = T_sel + R + D + neg + Tx + Px
    rng.shuffle(sel)
    out, om = [], []
    for c in sel:
        ms = json.loads(rows[c["i"]]["messages"])
        out.append({
            "messages": json.dumps([
                ms[0], ms[1],
                {"role": "assistant", "content": "```mcb\n" + c["mcb"].rstrip("\n") + "\n```", "reasoning_content": c["think"]},
            ]),
            "images": rows[c["i"]]["images"],
            "reasoning_effort": "minimal",
        })
        om.append({
            "kind": "rft", "modality": c["mod"],
            "meta": {
                "v3_row": c["i"], "kind": metas[c["i"]]["meta"]["kind"],
                **{k: c.get(k) for k in ("src", "pool", "k", "edits", "carved", "tokens", "outside", "vbs2",
                                         "pfill", "tfill", "troom", "room0", "room", "props", "quality", "lines", "floating")},
            },
        })
        assert mcformat.parse(c["mcb"], n=32, strict=True)

    bad = leakage(out, om, metas)
    if bad:
        raise SystemExit(f"LEAKAGE {bad[:5]} ({len(bad)})")

    md = lambda xs: round(st.median(xs), 3) if xs else None
    H = [c for c in sel if c["mod"] != "design"]
    Des = [c for c in sel if c["mod"] == "design"]
    rep = {
        "rows": len(sel),
        "by": {" ".join(k): v for k, v in sorted(collections.Counter((c["src"], c["pool"], c["mod"]) for c in sel).items())},
        "teacher_share": round(len(T_sel) / len(sel), 3),
        "repair_edits": dict(collections.Counter(e for c in sel for e in c.get("edits", []))),
        "design_share": round(len(Des) / len(sel), 3),
        "solid_share": round(sum(c["troom"] == 0 for c in sel) / len(sel), 3),
        "carved_total": sum(bool(c.get("carved")) for c in sel),
        "carved_house": sum(bool(c.get("carved")) for c in H),
        "carved_design": sum(bool(c.get("carved")) for c in Des),
        "house_target_has_room": sum(c["troom"] >= 4 for c in H),
        "house_of_those_row_has_room": sum(c["troom"] >= 4 and c["room"] >= 4 for c in H),
        "design_target_has_room": sum(c["troom"] >= 4 for c in Des),
        "design_of_those_row_has_room": sum(c["troom"] >= 4 and c["room"] >= 4 for c in Des),
        "solid_targets_house": sum(c["troom"] == 0 for c in H),
        "solid_targets_design": sum(c["troom"] == 0 for c in Des),
        "solid_with_fill_dot": sum(c["troom"] == 0 and "fill ." in c["mcb"] for c in sel),
        "hollow_with_fill_dot": sum(c["troom"] >= 4 and "fill ." in c["mcb"] for c in sel),
        "hollow_total": sum(c["troom"] >= 4 for c in sel),
        "hollow_room_cells_median": md([c["room"] for c in sel if c["troom"] >= 4]),
        "outside_median": {s: md([c["outside"] for c in H if c["src"] == s]) for s in ("teacher", "repair", "anchor")},
        "vbs2_median": {s: md([c["vbs2"] for c in H if c["src"] == s]) for s in ("teacher", "repair", "anchor")},
        "lines_median": {s: md([c["lines"] for c in sel if c["src"] == s]) for s in ("teacher", "repair", "anchor")},
        "lines_overall_median": md([c["lines"] for c in sel]),
        "pred_fill": md([c["pfill"] for c in H]),
        "tgt_fill": md([c["tfill"] for c in H]),
        "tokens": [md([c["tokens"] for c in sel]), max(c["tokens"] for c in sel)],
        "think_words": md([len(c["think"].split()) for c in sel]),
        "prompts": len({(c["i"], c["mod"]) for c in sel}),
        "dropped": dict(stats),
        "leakage": 0,
    }
    os.makedirs(os.path.join(HERE, a.out, "train"), exist_ok=True)
    with open(os.path.join(HERE, a.out, "train/train.jsonl"), "w") as f, open(os.path.join(HERE, a.out, "train/meta.jsonl"), "w") as g:
        for r, m in zip(out, om):
            f.write(json.dumps(r) + "\n")
            g.write(json.dumps(m) + "\n")
    json.dump(rep, open(os.path.join(HERE, a.out, "report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
