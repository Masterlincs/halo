"""Surgical repair of the model's own invalid rollouts (advisor Q24, v5). Only unambiguous local edits; everything else is dropped:
  half door -> its second half is added; invented block name -> verified alias; 3+ char or 's X block' symbols -> clean short symbol;
  option on a block that takes none -> stripped. Never guesses coordinates. The same edits are applied to the thinking.
  repair(think, mcb) -> (think, mcb, [edit kinds]) or (None, None, [reason])"""
import re
import mcformat as mf

COLOR = {"teal": "cyan", "aqua": "cyan", "turquoise": "cyan", "dark_gray": "gray", "dark_grey": "gray", "grey": "gray", "light_grey": "light_gray",
         "dark_blue": "blue", "dark_green": "green", "dark_red": "red", "dark_purple": "purple", "light_purple": "magenta", "indigo": "purple",
         "lavender": "magenta", "light_green": "lime", "dark_teal": "cyan", "maroon": "red", "medium_purple": "purple", "light_yellow": "yellow"}
ALIAS = {"nether_brick": "nether_bricks", "stone_brick": "stone_bricks", "red_brick": "bricks", "red_bricks": "bricks", "red_nether_brick": "red_nether_bricks",
         "nether_brick_block": "nether_bricks", "red_flower": "poppy", "yellow_flower": "dandelion", "blackstone_block": "blackstone",
         "prismarine_block": "prismarine", "granite_block": "granite", "diorite_block": "diorite", "calcite_block": "calcite",
         "dark_prismarine_block": "dark_prismarine", "red_sandstone_block": "red_sandstone", "sandstone_block": "sandstone",
         "sandstone_bricks": "cut_sandstone", "blackstone_bricks": "polished_blackstone_bricks", "smooth_quartz_block": "smooth_quartz",
         "deepslate_cobblestone": "cobbled_deepslate", "melon_block": "melon", "lapis_lazuli": "lapis_block", "lapis": "lapis_block", "quartz": "quartz_block",
         "terracotta_stairs": None, "red_brick_slab": "brick_slab", "red_brick_stairs": "brick_stairs", "bricks_slab": "brick_slab",
         "blackstone_brick_stairs": "polished_blackstone_brick_stairs", "redstone_dust": "redstone_wire", "redstone": None, "brown_planks": "dark_oak_planks",
         "stripped_oak_planks": "oak_planks", "stripped_spruce_planks": "spruce_planks", "glass_block": "glass", "oak_chest": "chest",
         "oak_ladder": "ladder", "sand_block": "sand", "gold": "gold_block", "iron": "iron_block", "diamond": "diamond_block", "coal": "coal_block",
         "slime": "slime_block", "purpur": "purpur_block", "prismarine_dark": "dark_prismarine", "concrete_white": "white_concrete",
         "yellow_concrete_block": "yellow_concrete", "gray_concrete_block": "gray_concrete", "sponge_block": "sponge", "cracked_stone": "cracked_stone_bricks"}
SUFFIX = ("concrete", "wool", "terracotta", "stained_glass", "stained_glass_pane", "carpet", "planks")


def canonical(name, V):
    """verified alias of an invented block name, or None when the intent is ambiguous."""
    if name in ALIAS: return ALIAS[name] if ALIAS[name] in V else None
    m = re.fullmatch(r"([a-z_]+?)_(glass_pane|glass)", name)
    if m and m[2] == "glass" and f"{m[1]}_stained_glass" in V: return f"{m[1]}_stained_glass"
    if m and m[2] == "glass_pane" and f"{m[1]}_stained_glass_pane" in V: return f"{m[1]}_stained_glass_pane"
    for c in sorted(COLOR, key=len, reverse=True):
        if name.startswith(c + "_"):
            rest = name[len(c) + 1:]
            rest = {"glass": "stained_glass", "glass_pane": "stained_glass_pane"}.get(rest, rest)
            if rest in SUFFIX and f"{COLOR[c]}_{rest}" in V: return f"{COLOR[c]}_{rest}"
    return None


def repair(think, mcb):
    V = mf.vocab(); edits = []; lines = [l.rstrip() for l in mcb.strip("\n").splitlines()]
    if any(len(l) > 1500 for l in lines): return None, None, ["long line"]
    # (1) 's X block' palette lines: the literal word 's' copied in front of every definition
    pre = [i for i, l in enumerate(lines) if re.fullmatch(r"s \S{1,8} [a-z_]+(:[a-z:]+)?", l)]
    if pre:
        for i in pre: lines[i] = lines[i][2:]
        edits.append("palette_prefix")
    # (2) palette: invented names, bad options, long and duplicate symbols
    seen, ren, swaps = {}, {}, {}
    pal_idx = [i for i, l in enumerate(lines) if len(l.split()) == 2 and l.split()[0].lower() not in mf.KEYWORDS and l.split()[0] != "."]
    used = {lines[i].split()[0] for i in pal_idx}
    free = [c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in used]
    drop = set()
    for i in pal_idx:
        sym, spec = lines[i].split(); name, *opts = spec.split(":")
        if name not in V or name == "__walls__":
            if name in mf.ALIASES: pass
            else:
                new = canonical(name, V)
                if not new: return None, None, ["ambiguous block"]
                swaps[name] = new; name = new; edits.append("block_name")
        allowed = V.get(mf.ALIASES.get(name, name), set())
        bad = [o for o in opts if o and o not in allowed]
        if bad:
            if any(o not in mf.ORDER for o in bad): return None, None, ["odd option"]
            opts = [o for o in opts if o not in bad]; edits.append("option")
        spec = ":".join([name] + opts)
        if sym in seen:
            if seen[sym] == spec: drop.add(i); edits.append("dup_symbol"); continue
            return None, None, ["symbol reused for another block"]
        seen[sym] = spec
        if len(sym) > 1:
            if not free: return None, None, ["no free symbol"]
            ren[sym] = free.pop(next((k for k, c in enumerate(free) if c == sym[0]), 0)); edits.append("long_symbol")
        lines[i] = f"{ren.get(sym, sym)} {spec}"
    out = []
    for i, l in enumerate(lines):
        if i in drop: continue
        t = l.split()
        if t and t[0] in ("fill", "set") and len(t) > 1:
            b, _, o = t[1].partition(":")
            if b in ren: t[1] = ren[b] + (":" + o if o else ""); l = " ".join(t)
            elif b in swaps or (b not in seen and b not in V and b not in mf.ALIASES and b != "."):
                new = swaps.get(b) or canonical(b, V)
                if not new: return None, None, ["undefined symbol"]
                swaps[b] = new; t[1] = new + (":" + o if o else ""); l = " ".join(t); edits.append("block_name")
        out.append(l)
    lines = out
    for a, b in sorted(swaps.items(), key=lambda kv: -len(kv[0])):
        think = re.sub(rf"(?<![a-z_]){re.escape(a)}(?![a-z_])", b, think)
    for a, b in ren.items():
        think = re.sub(rf"(?m)^(\s*(?:fill |set )?){re.escape(a)}(?=[ :])", rf"\g<1>{b}", think)
    # (3) half doors
    for _ in range(12):
        try: mf.parse("\n".join(lines), n=32, strict=True); break
        except mf.BuildError as e: err = str(e)
        hits = re.findall(r"^Door at (\d+) (\d+) (\d+):", err, re.M)
        if not hits or len(hits) != len(err.splitlines()): return None, None, ["other: " + re.sub(r"\d+", "#", err.splitlines()[0])[:60]]
        x, y, z = map(int, hits[0])
        try: B = mf.parse("\n".join(lines), n=32, strict=False)
        except mf.BuildError: return None, None, ["door parse"]
        cur = _raw(lines)
        roof = lambda p: p in cur and mf.kind(cur[p]) in ("stairs", "slab")
        if y + 1 <= 31 and not roof((x, y + 1, z)): ny = y + 1
        elif y >= 1 and (x, y - 1, z) not in cur: ny = y - 1
        else: return None, None, ["door blocked"]
        spec = cur[(x, y, z)]; done = False
        for i in range(len(lines) - 1, -1, -1):
            t = lines[i].split()
            if len(t) < 5 or t[0] not in ("set", "fill") or not all(v.isdigit() for v in t[2:]): continue
            s = t[1]; b, _, o = s.partition(":"); sp = seen.get(next((k for k, v in ren.items() if v == b), b), b)
            if mf.kind(sp) != "door": continue
            c = list(map(int, t[2:]))
            if t[0] == "set":
                tri = [tuple(c[j:j + 3]) for j in range(0, len(c), 3)]
                if (x, y, z) not in tri: continue
                j = tri.index((x, y, z)); tri.insert(j + 1, (x, ny, z)); new = "set " + s + " " + " ".join(str(v) for p in tri for v in p)
            else:
                lo, hi = [min(c[k], c[k + 3]) for k in range(3)], [max(c[k], c[k + 3]) for k in range(3)]
                if not (lo[0] <= x <= hi[0] and lo[1] == hi[1] == y and lo[2] <= z <= hi[2]): continue
                lo[1], hi[1] = min(y, ny), max(y, ny); new = "fill " + s + " " + " ".join(map(str, lo + hi))
            old = lines[i]; trial = lines[:i] + [new] + lines[i + 1:]
            if _raw(trial).get((x, ny, z)) == spec:
                lines = trial
            else:  # a later line overwrites it: put the missing half last
                lines = lines + [f"set {s} {x} {ny} {z}"]; new = None
            if new: think = think.replace(old, new)
            think = re.sub(rf"(set {re.escape(s)} {x} {y} {z})(?!\s*\d)", rf"\1 {x} {ny} {z}", think)  # the same one-cell placement drafted in the thinking
            done = True; break
        if not done: return None, None, ["door source not found"]
        edits.append("door")
    else:
        return None, None, ["door loop"]
    return think, "\n".join(lines) + "\n", edits


def _raw(lines):
    """strict parse without the final door check: {cell: spec}."""
    orig = mf.kind
    try:
        mf.kind = lambda b: "block" if orig(b) == "door" and _raw.off else orig(b)
        _raw.off = False
        out = {}; pal = {}
        for l in lines:
            t = l.split()
            if not t: continue
            if len(t) == 2: pal[t[0]] = mf._canon(t[1].split(":")[0], t[1].split(":")[1:], 0, False, []); continue
            b, _, o = t[1].partition(":"); s = None
            if t[1] != ".":
                base = pal.get(b) or mf._canon(b, [], 0, False, [])
                if o: base = mf._canon(base.split(":")[0], [q for q in base.split(":")[1:] if q not in mf.DIRS and q not in "xyz"] + o.split(":"), 0, False, [])
                s = base
            c = list(map(int, t[2:]))
            if t[0] == "fill":
                r = [range(min(c[k], c[k + 3]), max(c[k], c[k + 3]) + 1) for k in range(3)]; cells = [(a, b2, d) for a in r[0] for b2 in r[1] for d in r[2]]
            else: cells = [tuple(c[j:j + 3]) for j in range(0, len(c), 3)]
            for p in cells:
                if s is None: out.pop(p, None)
                else: out[p] = s
        return out
    finally:
        mf.kind = orig
