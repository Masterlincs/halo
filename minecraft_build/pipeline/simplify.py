"""Simplified training targets for v2 (PLAN_v2.md Phase 2).

Turns a build's voxels into a cleaner, shorter target the model can plausibly learn:
  1. drop non-structural blocks (torches, signs, rails, redstone, beds, carpets, flowers, ladders, trapdoors...);
  2. remap every remaining block to a ~75-block whitelist of common architectural blocks, keeping its shape kind
     (stairs->stairs, slab->slab, log->log, fence/wall/pane->same, door->door, full->full) and the nearest texture
     colour; options are kept where the new block takes them;
  3. cap distinct materials (base block names) at MAX_MATERIALS by merging rare ones into the most common kept
     neighbour of the same kind;
  4. drop 6-connected components under MIN_COMPONENT voxels and anything not connected to the ground layer;
  5. encode with mcformat.encode (palette + greedy maximal boxes, bottom-up), then drop leftover single voxels
     (not doors) while that costs little, so at most MAX_SETS `set` lines remain;
  6. round-trip check: strict parse == the simplified voxels, and no floating voxels.

CLI: python3 simplify.py oracle [--worlds w11,w20,...] [--limit N]   -> oracle report vs the ORIGINAL builds
     python3 simplify.py whitelist                                   -> (re)build whitelist.json from training houses
"""
import argparse
import collections
import functools
import json
import os
import statistics
import sys

import mcformat

HERE = os.path.dirname(os.path.abspath(__file__))
WHITELIST_PATH = os.path.join(HERE, "whitelist.json")
DEV_WORLDS = ("w11", "w20", "w22", "w23", "w24", "w28")
MAX_MATERIALS = 8
MIN_COMPONENT = 4
MAX_SETS = 4
WHITELIST_SIZE = 75

# Non-structural: dropped outright (substring or exact match on the base name).
DROP_SUBSTR = ("torch", "sign", "rail", "redstone_wire", "repeater", "comparator", "piston", "button", "lever",
               "pressure_plate", "carpet", "_bed", "banner", "flower_pot", "potted_", "ladder", "trapdoor", "vine",
               "lantern", "chain", "cobweb", "tripwire", "hopper", "skull", "head", "candle", "item_frame", "rod",
               "scaffolding", "bell", "lectern", "grindstone", "stonecutter", "campfire", "cake", "sapling", "kelp",
               "coral", "seagrass", "fern", "bush", "flower", "_tulip", "lily", "mushroom", "torchflower")
DROP_EXACT = {"poppy", "dandelion", "allium", "azure_bluet", "oxeye_daisy", "cornflower", "blue_orchid", "short_grass",
              "tall_grass", "grass", "dead_bush", "sugar_cane", "wheat", "carrots", "potatoes", "beetroots", "snow",
              "fire", "water", "lava", "chest", "trapped_chest", "ender_chest", "furnace", "blast_furnace", "smoker",
              "crafting_table", "cauldron", "brewing_stand", "anvil", "enchanting_table", "jukebox", "note_block",
              "dispenser", "dropper", "observer", "barrel", "composter", "beacon", "conduit", "spawner", "end_rod",
              "iron_bars_unused", "tnt", "cactus", "bamboo", "sweet_berry_bush", "nether_wart", "flower_pot",
              "redstone_lamp_unused"}
STRUCT_KINDS = ("stairs", "slab", "door", "connect")


def is_log(b):
    return mcformat.vocab().get(b, set()) >= {"x", "z"}


LEAVES = ("oak_leaves", "spruce_leaves", "birch_leaves", "jungle_leaves", "dark_oak_leaves", "azalea_leaves")
COLOURS = ("white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray", "light_gray", "cyan", "purple",
           "blue", "brown", "green", "red", "black")
# Spot check 2026-12-10: the frequency whitelist had no leaves (trees became bare poles) and too few colours (teal /
# orange / pink / black builds changed colour). These regular, common names are always allowed.
EXTRA_WHITELIST = LEAVES + tuple(f"{c}_concrete" for c in COLOURS) + tuple(f"{c}_terracotta" for c in COLOURS) + (
    "terracotta", "prismarine", "prismarine_bricks", "dark_prismarine", "smooth_sandstone", "red_sandstone",
    "andesite", "granite", "diorite", "polished_granite", "polished_diorite", "deepslate_bricks", "blackstone",
    "polished_blackstone_bricks", "mud_bricks", "packed_ice", "hay_block", "coal_block", "redstone_block",
    "orange_wool", "yellow_wool", "pink_wool", "magenta_wool", "cyan_wool", "brick_slab", "stone_brick_wall",
    "jungle_log", "jungle_stairs", "jungle_slab", "acacia_planks", "acacia_log", "acacia_stairs", "acacia_slab",
    "smooth_sandstone_stairs", "red_sandstone_stairs", "prismarine_stairs", "deepslate_brick_stairs")


def shape_kind(b):
    if b.endswith("_leaves"):
        return "leaves"
    k = mcformat.kind(b)
    if k == "trapdoor":
        return None
    if k == "block" and is_log(b):
        return "log"
    if k == "connect":
        if b.endswith("_pane") or b == "iron_bars":
            return "pane"
        if b.endswith("_wall"):
            return "wall"
        return "fence"
    return k


def droppable(b):
    if b.endswith("_leaves"):
        return False
    if b in DROP_EXACT:
        return True
    return any(s in b for s in DROP_SUBSTR)


# ---------------------------------------------------------------- colours (mean texture colour)
@functools.lru_cache(None)
def colour(b):
    import render
    try:
        tex, _ = render.model(b)
        ref = None
        for key in ("side", "all", "texture", "end", "particle", "top"):
            if key in tex:
                ref = render.resolve_tex(tex, "#" + key); break
        if ref is None and tex:
            ref = render.resolve_tex(tex, next(iter(tex.values())))
        name = ref.split("/")[-1]
        path = os.path.join(render._find_assets(), "textures", "block", name + ".png")
        a = render._load_png_array(path)
        w = a[..., 3:4]
        if float(w.sum()) < 1e-6:
            raise ValueError
        return tuple(float(x) for x in ((a[..., :3] * w).sum((0, 1)) / w.sum()) * 255)
    except (Exception, SystemExit):
        c, _ = render._fallback_colour(b)
        return tuple(float(x) for x in c)


def _cdist(a, b):
    ca, cb = colour(a), colour(b)
    return sum((x - y) ** 2 for x, y in zip(ca, cb)) ** 0.5


# ---------------------------------------------------------------- whitelist
def build_whitelist(size=WHITELIST_SIZE):
    """Most frequent structural block names (by voxel count) in the training VoxHouse3D answers (dev worlds and
    test worlds excluded), guaranteeing at least a few of each shape kind."""
    metas = [json.loads(l)["meta"] for l in open(os.path.join(HERE, "data_full_v3/train/meta.jsonl"))]
    cnt = collections.Counter()
    for l, m in zip(open(os.path.join(HERE, "data_full_v3/train/train.jsonl")), metas):
        if m.get("source") != "VoxHouse3D" or m.get("vox_world") in DEV_WORLDS:
            continue
        a = json.loads(json.loads(l)["messages"])[2]["content"]
        for s in mcformat.parse(mcformat.extract(a), n=32, strict=True).values():
            b = mcformat.base(s)
            if not droppable(b) and shape_kind(b):
                cnt[b] += 1
    ranked = [b for b, _ in cnt.most_common()]
    wl = ranked[:size]
    for k, need in (("door", 3), ("pane", 2), ("fence", 3), ("wall", 2), ("log", 4), ("stairs", 8), ("slab", 8)):
        have = [b for b in wl if shape_kind(b) == k]
        for b in ranked[size:]:
            if len(have) >= need:
                break
            if shape_kind(b) == k and b not in wl:
                wl.append(b); have.append(b)
    wl += [b for b in EXTRA_WHITELIST if b not in wl and b in mcformat.vocab()]
    json.dump({"blocks": wl, "size": len(wl),
               "source": "training VoxHouse3D answers (dev/test worlds excluded) + EXTRA_WHITELIST (leaves, colours)"},
              open(WHITELIST_PATH, "w"), indent=1)
    return wl


@functools.lru_cache(None)
def whitelist():
    if not os.path.exists(WHITELIST_PATH):
        return tuple(build_whitelist())
    return tuple(json.load(open(WHITELIST_PATH))["blocks"])


@functools.lru_cache(None)
def remap_base(b):
    """Nearest whitelist block of the same shape kind (by texture colour); None = drop."""
    if droppable(b):
        return None
    k = shape_kind(b)
    if k is None:
        return None
    wl = whitelist()
    if b in wl:
        return b
    if k == "leaves":  # leaf textures are grey (biome-tinted in game), so colour distance is meaningless here
        return "oak_leaves"
    same = [w for w in wl if shape_kind(w) == k]
    if not same:
        return None
    return min(same, key=lambda w: _cdist(b, w))


def respec(spec, new_base):
    parts = spec.split(":")
    allowed = mcformat.vocab().get(new_base, set())
    opts = [o for o in parts[1:] if o in allowed]
    return mcformat._canon(new_base, opts, 0, strict=False)


# ---------------------------------------------------------------- geometry helpers
NB6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
NB26 = tuple((a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0))


def components(cells, nb=None):
    nb = nb or NB26
    left, out = set(cells), []
    while left:
        st = [left.pop()]; comp = set(st)
        while st:
            x, y, z = st.pop()
            for dx, dy, dz in nb:
                q = (x + dx, y + dy, z + dz)
                if q in left:
                    left.remove(q); comp.add(q); st.append(q)
        out.append(comp)
    return out


def _flood(blocks):
    """The eval's notion (feedback.analyze): 26-neighbour flood from the lowest occupied layer."""
    if not blocks:
        return set()
    y0 = min(p[1] for p in blocks)
    seen = {p for p in blocks if p[1] == y0}
    st = list(seen)
    while st:
        x, y, z = st.pop()
        for dx, dy, dz in NB26:
            q = (x + dx, y + dy, z + dz)
            if q in blocks and q not in seen:
                seen.add(q); st.append(q)
    return seen


def grounded(blocks):
    """Anchor on the largest 26-connected piece; keep other pieces >=10% of it that stand on the same ground
    level; drop the rest; then drop anything the eval's flood would call floating."""
    if not blocks:
        return {}
    comps = sorted(components(blocks), key=len, reverse=True)
    main = comps[0]
    y0 = min(p[1] for p in main)
    keep = set(main)
    for c in comps[1:]:
        if len(c) >= 0.1 * len(main) and min(p[1] for p in c) == y0:
            keep |= c
    kept = {p: s for p, s in blocks.items() if p in keep}
    seen = _flood(kept)
    return {p: s for p, s in kept.items() if p in seen}


def floating_count(blocks):
    return len(blocks) - len(_flood(blocks))


def cap_materials(blocks, max_materials=MAX_MATERIALS):
    counts = collections.Counter(mcformat.base(s) for s in blocks.values())
    if len(counts) <= max_materials:
        return blocks
    # keep the most frequent materials, but at least one door/pane/glass if present (they drive text props)
    keep = [b for b, _ in counts.most_common()]
    must = [b for b in keep if shape_kind(b) == "door" or "glass" in b][:2]
    kept = list(dict.fromkeys(must + keep))[:max_materials]
    kept = list(dict.fromkeys(must + [b for b in keep if b not in must]))[:max_materials]
    keptset = set(kept)
    out = dict(blocks)
    for p, s in blocks.items():
        b = mcformat.base(s)
        if b in keptset:
            continue
        k = shape_kind(b)
        nbr = collections.Counter()
        for dx, dy, dz in NB6 + tuple((dx, dy, dz) for dx in (-1, 1) for dy in (-1, 1) for dz in (0,)):
            q = (p[0] + dx, p[1] + dy, p[2] + dz)
            if q in blocks and mcformat.base(blocks[q]) in keptset:
                nbr[mcformat.base(blocks[q])] += 1
        same = [w for w, _ in nbr.most_common() if shape_kind(w) == k]
        if same:
            nb = same[0]
        else:
            cands = [w for w in kept if shape_kind(w) == k] or [w for w in kept if shape_kind(w) == "block"] or kept
            nb = min(cands, key=lambda w: _cdist(b, w))
        out[p] = respec(s, nb) if shape_kind(nb) == k else nb
    return out


def fix_doors(blocks):
    """Doors must be 2 tall with the same spec; drop door voxels without a matching half (repeat until stable)."""
    out = dict(blocks)
    while True:
        bad = [p for p, sp in out.items() if mcformat.kind(sp) == "door"
               and out.get((p[0], p[1] + 1, p[2])) != sp and out.get((p[0], p[1] - 1, p[2])) != sp]
        if not bad:
            return out
        for p in bad:
            out.pop(p)


def set_lines(text):
    return [l for l in text.splitlines() if l.startswith("set ")]


def single_cells(text):
    cells = set()
    for l in set_lines(text):
        t = l.split()[2:]
        cells.update(tuple(int(v) for v in t[i:i + 3]) for i in range(0, len(t), 3))
    return cells


def simplify(blocks, max_materials=MAX_MATERIALS, max_sets=MAX_SETS):
    """-> (simplified blocks, mcb text without fences, stats). Raises ValueError if nothing structural remains."""
    out = {}
    for p, s in blocks.items():
        nb = remap_base(mcformat.base(s))
        if nb is None:
            continue
        out[p] = respec(s, nb) if nb != mcformat.base(s) else s
    out = cap_materials(out, max_materials)
    for comp in components(out):
        if len(comp) < MIN_COMPONENT:
            for p in comp:
                out.pop(p, None)
    out = grounded(fix_doors(out))
    if not out:
        raise ValueError("nothing structural left")
    shift = sum(_cdist(mcformat.base(blocks[p]), mcformat.base(sp)) for p, sp in out.items()) / len(out)
    out = mcformat.crop(out)
    text = mcformat.encode(out)
    for _ in range(3):
        if len(set_lines(text)) <= max_sets:
            break
        singles = {p for p in single_cells(text) if shape_kind(mcformat.base(out[p])) != "door"}
        if not singles:
            break
        out = {p: s for p, s in out.items() if p not in singles}
        out = grounded(fix_doors(out))
        for comp in components(out):
            if len(comp) < MIN_COMPONENT:
                for p in comp:
                    out.pop(p, None)
        out = mcformat.crop(out)
        text = mcformat.encode(out)
    back = mcformat.parse(text, n=32, strict=True)
    assert back == out, "round-trip mismatch"
    assert floating_count(out) == 0, "floating voxels left"
    stats = {"lines": len([l for l in text.splitlines() if l.strip()]),
             "fills": sum(l.startswith("fill ") for l in text.splitlines()),
             "sets": len(set_lines(text)),
             "palette": len(set(out.values())),
             "materials": len({mcformat.base(s) for s in out.values()}),
             "voxels": len(out), "colour_shift": round(shift, 1), "orig_voxels": len(blocks),
             "kept_share": round(len(out) / max(1, len(blocks)), 3)}
    return out, text, stats


def material_family_agreement(orig, simp):
    """Voxel-weighted: over the best small alignment (simplify re-crops), the share of overlapping voxels whose
    simplified block is what the whitelist remap alone would give. Losses = the material cap + merges."""
    best = (0, 0)
    sx, sy, sz = (min(p[i] for p in simp) for i in range(3))
    ox, oy, oz = (min(p[i] for p in orig) for i in range(3))
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                shift = (ox - sx + dx, oy - sy + dy, oz - sz + dz)
                both = ok = 0
                for p, sp in simp.items():
                    q = (p[0] + shift[0], p[1] + shift[1], p[2] + shift[2])
                    if q in orig:
                        both += 1
                        ok += mcformat.base(sp) == (remap_base(mcformat.base(orig[q])) or "")
                if both > best[0]:
                    best = (both, ok)
    return best[1] / best[0] if best[0] else 0.0


# ---------------------------------------------------------------- dev pool + oracle report
def load_dev_pool(worlds=DEV_WORLDS, limit=0):
    import glob
    import voxload
    import heldout
    out = []
    for f in sorted(glob.glob(heldout.GEOMETRY_GLOB)):
        pid = os.path.basename(f)[:-4]
        bid = pid[len("VH3D-"):]
        if bid.split("-")[0] not in worlds:
            continue
        try:
            blocks, _ = voxload.load_vox(pid)
        except Exception:
            continue
        if not blocks or len(blocks) <= 30:
            continue
        blocks = mcformat.crop(blocks)
        if max(heldout.dims_of(blocks)) > 32 or max(max(p) for p in blocks) >= 32:
            continue
        out.append({"id": bid, "blocks": blocks})
        if limit and len(out) >= limit:
            break
    return out


def oracle(worlds=DEV_WORLDS, limit=0, max_materials=MAX_MATERIALS, max_sets=MAX_SETS):
    import feedback as fb
    pool = load_dev_pool(worlds, limit)
    rows = []
    for e in pool:
        orig = e["blocks"]
        try:
            simp, text, st = simplify(orig, max_materials, max_sets)
        except (ValueError, AssertionError, mcformat.BuildError) as ex:
            rows.append({"id": e["id"], "error": str(ex)}); continue
        sc = mcformat.score(orig, simp, n=32)
        tb = {mcformat.base(s) for s in orig.values()}; pb = {mcformat.base(s) for s in simp.values()}
        info, _ = fb.analyze(simp)
        orig_text = mcformat.encode(orig)
        rows.append({"id": e["id"], **st, "shape_iou": sc["iou"] or 0.0, "block_iou": sc["tiou"] or 0.0,
                     "material_match_strict": len(tb & pb) / max(1, len(tb)),
                     "material_family": material_family_agreement(orig, simp),
                     "floating_rate": info.get("floating_blocks", 0) / max(1, len(simp)),
                     "orig_lines": len(orig_text.splitlines()), "orig_palette": len(set(orig.values())),
                     "chars": len(text), "orig_chars": len(orig_text)})
    ok = [r for r in rows if "error" not in r]
    med = lambda k: statistics.median(r[k] for r in ok)
    mean = lambda k: statistics.mean(r[k] for r in ok)
    rep = {"builds": len(rows), "errors": len(rows) - len(ok), "worlds": list(worlds),
           "max_materials": max_materials, "max_sets": max_sets, "whitelist_size": len(whitelist()),
           "median_lines": med("lines"), "p90_lines": sorted(r["lines"] for r in ok)[int(0.9 * (len(ok) - 1))],
           "median_orig_lines": med("orig_lines"), "median_palette": med("palette"), "max_palette": max(r["palette"] for r in ok),
           "median_materials": med("materials"), "mean_sets": mean("sets"),
           "shape_iou_mean": mean("shape_iou"), "shape_iou_median": med("shape_iou"),
           "block_iou_mean": mean("block_iou"), "material_match_strict_mean": mean("material_match_strict"),
           "material_family_mean": mean("material_family"), "floating_rate_mean": mean("floating_rate"),
           "chars_ratio_median": statistics.median(r["chars"] / max(1, r["orig_chars"]) for r in ok)}
    return rep, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["oracle", "whitelist"])
    ap.add_argument("--worlds", default=",".join(DEV_WORLDS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-materials", type=int, default=MAX_MATERIALS)
    ap.add_argument("--max-sets", type=int, default=MAX_SETS)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cmd == "whitelist":
        wl = build_whitelist()
        print(len(wl), wl)
        return
    rep, rows = oracle(tuple(a.worlds.split(",")), a.limit, a.max_materials, a.max_sets)
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump({"report": rep, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
