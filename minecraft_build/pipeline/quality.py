#!/usr/bin/env python3
"""Checkable build-quality rules (from research_notes/.../building_principles.md).

Used two ways:
  * junk filter for real builds (VoxHouse3D / mods / extra) in make_dataset.py:
    `assess(blocks)["junk"]` drops a build, a low `score` down-weights it;
  * quality part of the design eval (eval_design.py): flat walls, overhang,
    palette size, floating blocks.

Blocks are {(x, y, z): "block[:opt...]"} with y up, as everywhere in pipeline/.
Everything here is pure Python + numpy and cheap (one pass per face).
"""
import collections

import numpy as np

try:
    from mcformat import base as _base
except Exception:  # standalone use
    def _base(spec):
        return spec.split(":")[0]

# Natural ground / rock / fluid blocks: a build made mostly of these is a terrain
# chunk or a stone pile, not a structure.
TERRAIN = {
    "stone", "dirt", "grass_block", "coarse_dirt", "podzol", "rooted_dirt", "mycelium",
    "sand", "red_sand", "gravel", "clay", "mud", "water", "lava", "bedrock",
    "andesite", "diorite", "granite", "deepslate", "tuff", "calcite", "netherrack",
    "end_stone", "snow", "moss_block",
    "coal_ore", "iron_ore", "gold_ore", "copper_ore", "redstone_ore", "lapis_ore",
    "diamond_ore", "emerald_ore", "dirt_path", "farmland", "soul_sand", "soul_soil",
    "magma_block",
}  # snow_block / ice / packed_ice / terracotta / obsidian are building blocks too (igloos, portals)
PLANTS_SUFFIX = ("_leaves", "_sapling", "_flower", "grass", "fern", "bush", "_tulip", "vine",
                 "_mushroom", "dandelion", "poppy", "_orchid", "allium", "bluet", "daisy",
                 "cornflower", "lily_of_the_valley", "seagrass", "kelp", "dead_bush")


def _is_terrain(b):
    return b in TERRAIN


def _is_plant(b):
    return b.endswith(PLANTS_SUFFIX) or b in ("short_grass", "tall_grass", "large_fern")


def _grid(blocks):
    xs, ys, zs = zip(*blocks)
    lo = (min(xs), min(ys), min(zs))
    dims = (max(xs) - lo[0] + 1, max(ys) - lo[1] + 1, max(zs) - lo[2] + 1)
    occ = np.zeros(dims, bool)
    ids = np.full(dims, -1, np.int32)
    names = {}
    for (x, y, z), s in blocks.items():
        b = _base(s)
        i = names.setdefault(b, len(names))
        p = (x - lo[0], y - lo[1], z - lo[2])
        occ[p] = True
        ids[p] = i
    return occ, ids, names, dims


def _face_maps(occ, ids):
    """Depth + block id seen from the 4 horizontal sides: list of (depth[u,y], id[u,y]),
    depth -1 where the ray hits nothing."""
    out = []
    W, H, D = occ.shape
    # view along +z (front, z=0 first), -z (back), +x (left), -x (right)
    for axis, rev in ((2, False), (2, True), (0, False), (0, True)):
        o = occ if not rev else np.flip(occ, axis)
        idv = ids if not rev else np.flip(ids, axis)
        hit = o.any(axis=axis)
        first = np.argmax(o, axis=axis)
        if axis == 2:
            idmap = np.take_along_axis(idv, first[:, :, None], axis=2)[:, :, 0]
        else:
            idmap = np.take_along_axis(idv, first[None, :, :], axis=0)[0]
        depth = np.where(hit, first, -1)
        idmap = np.where(hit, idmap, -1)
        out.append((depth, idmap))
    return out


def flat_wall_share(occ, ids):
    """Share of fully-covered 3x3 facade patches (4 sides) that are completely flat:
    same depth and same block. building_principles.md §2 'flat-area tripwire'."""
    flat = total = 0
    for depth, idm in _face_maps(occ, ids):
        U, Y = depth.shape
        if U < 3 or Y < 3:
            continue
        for u in range(U - 2):
            for y in range(Y - 2):
                d = depth[u:u + 3, y:y + 3]
                if (d < 0).any():
                    continue
                total += 1
                i = idm[u:u + 3, y:y + 3]
                if (d == d[0, 0]).all() and (i == i[0, 0]).all():
                    flat += 1
    return (flat / total) if total else 0.0, total


def floating_share(blocks):
    """Share of blocks in 26-connected parts (stair roofs touch only along edges) that neither
    reach within 2 layers of the build's bottom nor are the largest part (a house beside a
    lower path ring is not floating; a platform hovering over it is)."""
    if not blocks:
        return 0.0
    ymin = min(y for _, y, _ in blocks)
    seen = set()
    comps = []
    for start in blocks:
        if start in seen:
            continue
        seen.add(start)
        todo, comp = [start], [start]
        while todo:
            x, y, z = todo.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        q = (x + dx, y + dy, z + dz)
                        if q in blocks and q not in seen:
                            seen.add(q)
                            todo.append(q)
                            comp.append(q)
        comps.append(comp)
    biggest = max(len(c) for c in comps)
    loose = sum(len(c) for c in comps
                if len(c) != biggest and min(p[1] for p in c) > ymin + 2)
    return loose / len(blocks)


def assess(blocks):
    """-> dict with features, `junk` (bool), `reasons` (list) and `score` in [0, 1]."""
    n = len(blocks)
    if n == 0:
        return {"n": 0, "junk": True, "reasons": ["empty"], "score": 0.0}
    occ, ids, names, (W, H, D) = _grid(blocks)
    counts = collections.Counter(_base(s) for s in blocks.values())
    n_types = len(counts)
    terrain = sum(c for b, c in counts.items() if _is_terrain(b)) / n
    plants = sum(c for b, c in counts.items() if _is_plant(b)) / n
    # roof coverage: share of footprint columns whose top block is in the upper half
    top = occ[:, ::-1, :].argmax(axis=1)          # distance from the top
    colocc = occ.any(axis=1)
    top_y = (H - 1) - top
    foot = int(colocc.sum())
    roof_cov = float(((top_y >= 0.5 * (H - 1)) & colocc).sum() / foot) if foot and H > 2 else 0.0
    # overhang: columns occupied above the base footprint (lowest two layers) but not in it
    basefp = occ[:, :min(2, H), :].any(axis=1)
    over = float(((colocc & ~basefp).sum()) / foot) if foot else 0.0
    flat, patches = flat_wall_share(occ, ids)
    floating = floating_share(blocks)
    elong = max(W, D) / max(1, min(W, D))
    fill = n / float(W * H * D)

    reasons = []
    if n < 30:
        reasons.append("tiny")
    if H <= 2:
        reasons.append("flat (height<=2)")
    if min(W, D) <= 1:
        reasons.append("one block thick")
    if terrain >= 0.85:
        reasons.append("terrain pile")
    if terrain + plants >= 0.92:
        reasons.append("mostly terrain/plants")
    if n_types <= 1:
        reasons.append("single block type")
    if floating >= 0.30:
        reasons.append("floating >=30%")
    if elong >= 8 and H <= 6:
        reasons.append("long thin low (train/rail)")
    junk = bool(reasons)

    score = 1.0
    soft = []
    if flat > 0.55:
        score -= min(0.35, (flat - 0.55) * 1.2); soft.append(f"flat walls {flat:.2f}")
    if roof_cov < 0.35 and H >= 4:
        score -= 0.1; soft.append(f"low roof cover {roof_cov:.2f}")
    if n_types > 50:  # detailed builds use many blocks; only very large palettes read as noise
        score -= min(0.1, (n_types - 50) * 0.005); soft.append(f"{n_types} block types")
    if n_types <= 2:
        score -= 0.2; soft.append(f"{n_types} block types")
    if terrain > 0.5:
        score -= (terrain - 0.5) * 0.6; soft.append(f"terrain {terrain:.2f}")
    if floating > 0.05:
        score -= min(0.3, floating); soft.append(f"floating {floating:.2f}")
    if elong >= 5 and H <= 6:
        score -= 0.2; soft.append(f"elongated {elong:.1f}")
    if fill > 0.85 and flat > 0.4:
        score -= 0.2; soft.append("solid box")
    return {"n": n, "dims": (W, H, D), "types": n_types, "terrain": round(terrain, 3),
            "plants": round(plants, 3), "roof_cov": round(roof_cov, 3), "overhang": round(over, 3),
            "flat_walls": round(flat, 3), "patches": patches, "floating": round(floating, 3),
            "elong": round(elong, 2), "fill": round(fill, 3),
            "junk": junk, "reasons": reasons, "soft": soft, "score": round(max(0.0, score), 3)}


def keep_probability(q):
    """Down-weighting for real builds: junk 0, otherwise ramps from 0.25 at score 0.4 to 1 at 0.8."""
    if q["junk"]:
        return 0.0
    s = q["score"]
    if s >= 0.8:
        return 1.0
    if s <= 0.4:
        return 0.25
    return 0.25 + (s - 0.4) / 0.4 * 0.75
