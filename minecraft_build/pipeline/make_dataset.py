#!/usr/bin/env python3
"""Build the training dataset (one canonical plain fill/set format).

Default mix (weights, renormalised over available/non-excluded sources):
  vox 32 | mods 20 | extra 6 | gen3 12 | things 6 | drills 3 | hard 6 |
  repair 4 | lessons 11
Real builds (VoxHouse3D + mod structures + extra real sources) are 58%
before renormalisation -- a larger share than generator/synthetic data
(gen3/things/drills/hard/repair/lessons).  If the extra-sources folder is
absent/empty its share is redistributed proportionally (real builds stay
55%+).  Override with --mix vox=30,mods=25,gen3=10,...
Modalities independent of source: ~55% picture+text, 35% text-only,
10% picture with minimal text (hard rows may carry 2 views).

Row schema (per inkling.md): messages / images / reasoning_effort="none",
plus a `meta` provenance column (source, licence, licence_url,
version_or_commit, original_path, download_url, republish, pack,
build_id, sha256, kind, modality, token estimates) so any source or pack
can be dropped without touching messages.  Assistant text is ALWAYS
mcformat.encode() canonical fill/set.

Rules enforced here:
  * VoxHouse3D worlds w14/w25 are NEVER used for training.  Every row
    (including mod/extra rows) is screened against the full held-out pool
    in heldout.py (225 distinct w14/w25 builds): exact duplicates under
    rotation/mirror, occupancy IoU >= 0.9 at equal dims, and occupancy IoU
    >= 0.8 at the best translation for similar-size builds are rejected.
  * VoxHouse3D builds load through voxload.py, which also decodes the 1,710
    legacy (pre-1.13 numeric id) builds that mc-probe's loader returned empty.
    Descriptions follow the dataset's class label (house / other_structure).
  * Mod/extra picture variety comes from rotating the build, never from
    other camera presets: the answer frame must match the front view the
    system prompt describes.  Assistant answers are canonical fill/set inside
    one ```mcb block, as every prompt asks.
  * Mod packs (mods-probe/filtered, five packs only) and extra sources
    (extra-sources/*.jsonl when present) pass through modsources.py:
    jigsaw/structure marker blocks stripped, whole-building filter,
    factual descriptions computed from the blocks (no invented claims).
    A build may repeat only with a different modality/view/description
    and at most --max-per-build times (default 2).
  * Rows whose source has republish="pointer" are FULL rows in the local
    dataset.jsonl but pointer rows (source pointer + sha256, no build
    data) in dataset.publishable.jsonl; see REBUILD.md / rebuild_pointers.py.
    Structory/Stardust Labs is HARD-BLOCKED (modsources.HARD_BLOCKLIST):
    never used in any form, not even as pointer rows.
  * Token budget: real Inkling-2-Mini token count of the rendered chat
    template plus 40px image patches (tokcount.py); rows over --max-tokens
    (default 7000) are rejected before rendering and counted.
  * gen3/things descriptions are checked with synth-probe/verify when
    available; a description with a false claim falls back to a factual
    auto-description computed from the blocks (counted in the report).

Exclusions: --exclude-source support: vox,gen3,things,drills,hard,repair,
lessons,mods,extra, any mod pack name (immersive, morechinesestructures,
mo-structures, qraftyfied, bloxys) and any extra-source name.
--exclude-pack is an alias aimed at the mod packs.

    python3 make_dataset.py --rows 300 --out data_sample
    python3 make_dataset.py --rows 10000 --out data_full
"""
import traceback
import argparse, collections, importlib.util, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
HALO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HALO, "mc-probe"))
sys.path.insert(0, HERE)  # HERE first: `render` must be pipeline/render.py, not mc-probe's
import mcformat
import render as pipeline_render
import builds as voxbuilds  # mc-probe loader (read-only import)
import heldout
import modsources as MS
import tokcount
import voxload  # VoxHouse3D loader that also decodes the 1,710 legacy (pre-1.13) builds
import quality  # junk filter / down-weighting for real builds (building_principles.md rules)
import design   # loose design requests from the generators' own choices

VOX_VERSION = "1.1.0 (hf jenkai-lin/VoxHouse3D@8ac0113a4c0af9ca1480947ecc205d62575e1d53)"
VOX_LICENCE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
VOX_ATTRIBUTION = "https://huggingface.co/datasets/jenkai-lin/VoxHouse3D/blob/main/ATTRIBUTION.md"
VIEW_ROTATION = {"front": 0, "right": 1, "back": 2, "left": 3}

TEST_WORLDS = {"w14", "w25"}
# Default weights (percent). Real = vox+mods+extra = 58.
DEFAULT_MIX = {"vox": 32, "mods": 20, "extra": 6, "gen3": 12, "things": 6,
               "drills": 3, "hard": 6, "repair": 4, "lessons": 11}
SOURCE_ALIASES = {
    "vox": "vox", "voxhouse3d": "vox", "voxhouse": "vox",
    "gen3": "gen3", "things": "things", "drills": "drills", "drill": "drills",
    "hard": "hard", "repair": "repair", "design": "design",
    "lessons": "lessons", "lesson": "lessons", "block-lessons": "lessons",
    "blocks-lessons": "lessons",
    "mods": "mods", "mod": "mods", "modstructures": "mods", "mod-structures": "mods",
    "mod_structures": "mods", "extra": "extra", "extra-sources": "extra",
    "extrasources": "extra", "extra_sources": "extra",
}
PICTURE_VIEWS = ("front", "back", "left", "right")


def load_by_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def common_blocks_text():
    return ("Any vanilla Minecraft block id (no minecraft: prefix). Common ones: "
            "oak_planks spruce_planks birch_planks dark_oak_planks jungle_planks acacia_planks "
            "cobblestone stone stone_bricks bricks sandstone smooth_stone polished_andesite quartz_block "
            "white_concrete terracotta orange_terracotta white_wool glass glass_pane oak_log spruce_log "
            "stripped_oak_log oak_leaves spruce_leaves dirt grass_block sand gravel oak_stairs "
            "spruce_stairs stone_brick_stairs cobblestone_stairs oak_slab spruce_slab smooth_stone_slab "
            "oak_fence spruce_fence cobblestone_wall oak_door spruce_door oak_trapdoor torch lantern "
            "bookshelf hay_block chest water lava. Replies use plain fill/set lines.")


def system_text():
    return open(os.path.join(HERE, "prompt.md")).read().replace("{BLOCKS}", common_blocks_text())


def occupancy_hashes(blocks):
    import hashlib
    hs = set()
    for rot, mirx in ((r, m) for r in range(4) for m in (False, True)):
        b = mcformat._transformed(blocks, rot, mirx, False)
        occ = ";".join(f"{x},{y},{z}" for (x, y, z) in sorted(b))
        hs.add(hashlib.sha256(occ.encode()).hexdigest())
    return hs


def dims_of(blocks):
    xs, ys, zs = zip(*blocks)
    return tuple(sorted((max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, max(zs) - min(zs) + 1)))


class Reject(Exception):
    pass


def check_not_test(blocks, pool):
    """Screen against the full held-out pool (heldout.check_not_heldout):
    exact rot/mirror duplicates and IoU>=0.9 near-dups under any transform."""
    c = mcformat.crop(blocks)
    if max(max(p) for p in c) >= 32:
        raise Reject("too-big")
    if heldout.check_not_heldout(blocks, pool):
        raise Reject("heldout-duplicate")
    cropped = mcformat.crop(blocks)
    return mcformat.canonical_hashes(cropped), occupancy_hashes(cropped)


def factual_desc(blocks, kind_word):
    xs, ys, zs = zip(*blocks)
    w, h, d = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, max(zs) - min(zs) + 1
    cnt = collections.Counter(mcformat.base(s) for s in blocks.values())
    mats = " and ".join(b.replace("_", " ") for b, _ in cnt.most_common(3))
    return (f"A {kind_word} about {w} blocks wide, {d} deep and {h} tall, "
            f"built mainly from {mats}, with {len(blocks)} blocks in {len(cnt)} different types.")


_HOUSE_ONLY_VERIFY_TYPES = frozenset({"lanterns", "path", "fence_run"})


def verified_desc(verify_mod, blocks, spec, descs, kind_word, rng, stats, is_house=True):
    """Use a generator description only if verify finds no false claim.
    For non-house builds (things), skip house-only verifier checks (lanterns near
    a house doorway, paths to a house front gate, fence_run on a lone gate)."""
    if verify_mod is not None and descs:
        try:
            claims = verify_mod.verify(blocks, {"descriptions": descs})
            false = [c for c in claims if isinstance(c, dict) and c.get("status") == "false"
                     and (is_house or c.get("type") not in _HOUSE_ONLY_VERIFY_TYPES)]
        except Exception:
            false = [1]
        if false:
            stats["desc_fallback_factual"] += 1
            return factual_desc(blocks, kind_word)
    stats["desc_generator"] += 1
    return rng.choice(descs) if descs else factual_desc(blocks, kind_word)


# ------------------------------------------------------------------ drills

def _fill(b, s, x1, y1, z1, x2, y2, z2):
    for x in range(min(x1, x2), max(x1, x2) + 1):
        for y in range(min(y1, y2), max(y1, y2) + 1):
            for z in range(min(z1, z2), max(z1, z2) + 1):
                if s is None:
                    b.pop((x, y, z), None)
                else:
                    b[(x, y, z)] = s
    return b


def drill(seed):
    """Small single-part builds with sizes drawn per seed (so drills rarely
    repeat exactly) and descriptions that state only what is built.
    Axes: x left->right, y up, z front->back (z=0 is the front)."""
    rng = random.Random(seed)
    wall = rng.choice(["oak_planks", "spruce_planks", "birch_planks", "cobblestone", "stone_bricks",
                       "bricks", "sandstone", "mud_bricks", "white_terracotta"])
    roofm = rng.choice(["oak_stairs", "spruce_stairs", "dark_oak_stairs", "stone_brick_stairs",
                        "cobblestone_stairs", "brick_stairs"])
    nice = lambda b: b.replace("_", " ")
    b = {}
    kind = rng.choice(["wall", "gable_roof", "stairs", "window_wall", "chimney", "flat_roof"])
    L, Hh = rng.randint(5, 11), rng.randint(3, 5)
    if kind == "wall":
        _fill(b, "cobblestone", 0, 0, 0, L - 1, 0, 0)
        _fill(b, wall, 0, 1, 0, L - 1, Hh, 0)
        dx = L // 2
        _fill(b, "oak_door:front", dx, 1, 0, dx, 2, 0)
        desc = (f"A straight {nice(wall)} wall {L} blocks long and {Hh} tall standing on a one-block "
                f"cobblestone base row, with an oak door in the middle facing the front.")
    elif kind == "gable_roof":
        D = rng.choice([4, 6])
        _fill(b, wall, 0, 0, 0, L - 1, Hh - 1, 0)
        _fill(b, wall, 0, 0, D - 1, L - 1, Hh - 1, D - 1)
        for i in range(D // 2):
            _fill(b, f"{roofm}:front", 0, Hh + i, i, L - 1, Hh + i, i)
            _fill(b, f"{roofm}:back", 0, Hh + i, D - 1 - i, L - 1, Hh + i, D - 1 - i)
        desc = (f"A roof section {L} blocks long: two parallel {nice(wall)} walls {D} blocks apart "
                f"under a gable roof of {nice(roofm)} sloping down to the front and back.")
    elif kind == "stairs":
        n = rng.randint(4, 7)
        wid = rng.randint(1, 3)
        for i in range(n):
            _fill(b, wall, 0, 0, i, wid - 1, i, i)  # step i: y 0..i at z=i (solid)
        desc = (f"A solid {nice(wall)} staircase, {wid} block{'s' if wid > 1 else ''} wide, "
                f"{n} steps rising one block at a time from the front toward the back.")
    elif kind == "window_wall":
        _fill(b, wall, 0, 0, 0, L - 1, Hh - 1, 0)
        nwin = max(1, (L - 1) // 3)
        xs = [1 + 3 * k for k in range(nwin) if 2 + 3 * k <= L - 2]
        for x in xs:
            _fill(b, "glass_pane", x, 1, 0, x + 1, min(2, Hh - 2), 0)
        nwin = len(xs)
        desc = (f"A flat {nice(wall)} wall {L} blocks long and {Hh} tall with {nwin} glass pane "
                f"window{'s' if nwin != 1 else ''} in a row.")
    elif kind == "chimney":
        top = rng.randint(4, 7)
        _fill(b, wall, 0, 0, 0, 5, 0, 5)
        _fill(b, "bricks", 2, 1, 2, 3, top, 3)
        _fill(b, "stone_bricks", 2, top + 1, 2, 3, top + 1, 3)
        desc = (f"A brick chimney two blocks square and {top} blocks tall, capped with stone bricks, "
                f"standing in the middle of a 6 by 6 {nice(wall)} floor.")
    else:
        D = rng.randint(4, 8)
        slab = (wall.rsplit("_planks", 1)[0] + "_slab") if wall.endswith("planks") else "smooth_stone_slab"
        _fill(b, wall, 0, 0, 0, L - 1, Hh - 1, D - 1)
        _fill(b, slab, 0, Hh, 0, L - 1, Hh, D - 1)
        desc = (f"A solid {nice(wall)} block {L} wide, {D} deep and {Hh} tall, topped with a flat "
                f"roof of {nice(slab)}.")
    return b, desc, f"drill:{kind}"


def lessons_batch(rng, count):
    """Rows whose builds are small labelled rows/walls of distinct accepted blocks,
    walking the whole vocabulary in a seeded shuffle (full runs cover all blocks)."""
    vocab = mcformat.vocab()
    # marker blocks (jigsaw/structure/command/barrier/light) are not build
    # material: never taught as palette samples either (stripped from mods).
    blocks_all = sorted(b for b in vocab if b != "__walls__" and b not in mcformat.NO_GEOMETRY
                        and b not in MS.MARKERS)
    rng.shuffle(blocks_all)
    out = []
    idx = 0
    per_row = 12
    while len(out) < count:
        chunk = []
        for _ in range(per_row):
            if idx >= len(blocks_all):
                idx = 0
                rng.shuffle(blocks_all)
            chunk.append(blocks_all[idx]); idx += 1
        b = {}
        # a 4-wide x 3-tall palette wall segment + floor strip; doors 2 tall
        for j, blk in enumerate(chunk):
            x, z = j % 4, j // 4
            spec = blk
            opts = sorted(vocab.get(blk, []))
            dirs = [o for o in opts if o in mcformat.DIRS]
            if mcformat.kind(blk) in ("stairs", "door") and dirs:
                spec = blk + ":front"
            elif dirs and blk.endswith(("_sign", "_button")):
                spec = blk + ":front"
            _fill(b, "stone_bricks", 0, 0, 0, 3, 0, 2)
            _fill(b, spec, x, 1, z, x, 2 if mcformat.kind(blk) == "door" else 1, z)
        desc = _fill_desc(chunk)
        out.append((b, desc, "lessons:palette_wall"))
    return out


def _fill_desc(chunk):
    """Blocks sit at x = j % 4 (left->right), z = j // 4 (front row first)."""
    rows = [", ".join(c.replace("_", " ") for c in chunk[k:k + 4]) for k in range(0, len(chunk), 4)]
    names = ["Front row", "Middle row", "Back row"] if len(rows) == 3 else [f"Row {k + 1} from the front" for k in range(len(rows))]
    return ("A stone brick platform displaying blocks in three rows of four, each row listed left to right. "
            + " ".join(f"{n}: {r}." for n, r in zip(names, rows)))


def parse_mix(spec):
    if not spec:
        return dict(DEFAULT_MIX)
    out = {}
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        k, _, v = part.partition("=")
        k = SOURCE_ALIASES.get(k.strip().lower(), k.strip().lower())
        out[k] = float(v)
    return out


def resolve_exclusions(exclude_source, exclude_pack):
    """-> (excluded_sources:set, excluded_packs:set, excluded_tokens:set)"""
    tokens = MS.normalize_exclude(exclude_source) | MS.normalize_exclude(exclude_pack)
    sources, packs = set(), set()
    for t in tokens:
        if t in SOURCE_ALIASES:
            sources.add(SOURCE_ALIASES[t])
        slug = MS.pack_slug(t)
        if slug:
            packs.add(slug)
        # unknown tokens may name an extra source: keep them as raw tokens
        if t not in SOURCE_ALIASES and not slug:
            packs.add(t)  # extra-source names are matched in load_extra_pool
    if "mods" in sources:
        packs |= set(MS.MOD_PACKS)
    return sources, packs, tokens


def plan_counts(weights, rows, available):
    """Largest-remainder allocation of rows over available sources."""
    avail = {k: weights.get(k, 0) for k in available if weights.get(k, 0) > 0}
    total = sum(avail.values())
    if not avail or total <= 0:
        return {}
    exact = {k: rows * v / total for k, v in avail.items()}
    counts = {k: int(v) for k, v in exact.items()}
    rem = rows - sum(counts.values())
    for k in sorted(exact, key=lambda k: -(exact[k] - counts[k])):
        if rem <= 0:
            break
        counts[k] += 1
        rem -= 1
    return {k: v for k, v in counts.items() if v > 0}


def make_publishable_row(row):
    """Full row -> publishable row. Pointer sources lose all build data."""
    meta = row.get("meta", {})
    if meta.get("republish") != "pointer":
        return row
    return {
        "pointer": True,
        "source_pointer": {
            "source": meta.get("source"), "pack": meta.get("pack"),
            "download_url": meta.get("download_url"),
            "original_path": meta.get("original_path"),
            "sha256": meta.get("sha256"),
        },
        "sha256": meta.get("sha256"),
        "images": [],
        "reasoning_effort": "none",
        "meta": {k: meta.get(k) for k in (
            "source", "pack", "licence", "licence_url", "version_or_commit",
            "original_path", "download_url", "republish", "build_id", "sha256",
            "kind", "modality", "rotation", "views", "seed")},
        "rebuild": "See REBUILD.md and rebuild_pointers.py in the pipeline folder.",
    }


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=7000)
    ap.add_argument("--image-size", default="640x480")
    ap.add_argument("--textures", default="mojang", help="render texture source (default mojang; procedural is opt-in)")
    ap.add_argument("--mix", default="", help='e.g. "vox=30,mods=25,gen3=10,lessons=10"')
    ap.add_argument("--exclude-source", default="", help="comma list: vox,gen3,things,drills,hard,repair,lessons,mods,extra, a mod pack, or an extra source")
    ap.add_argument("--exclude-pack", default="", help="comma list of mod pack names (alias of --exclude-source for packs)")
    ap.add_argument("--max-per-build", type=int, default=2, help="max rows per mod/extra build (each repeat needs a new modality/view/description)")
    ap.add_argument("--mods-dir", default=os.path.join(HALO, "mods-probe", "filtered"))
    ap.add_argument("--extra-dir", default=os.path.join(HALO, "extra-sources"))
    ap.add_argument("--no-mods-sheet", action="store_true", help="skip the kept-mods contact sheet")
    ap.add_argument("--no-quality-filter", action="store_true",
                    help="keep junk real builds (flat slabs, terrain piles, rails, pixel art) and skip down-weighting")
    a = ap.parse_args()
    W, H = (int(v) for v in a.image_size.split("x"))
    rng = random.Random(a.seed)
    os.makedirs(os.path.join(a.out, "renders"), exist_ok=True)
    stats = collections.Counter()
    rows = []

    excluded_sources, excluded_packs, excluded_tokens = resolve_exclusions(a.exclude_source, a.exclude_pack)

    gen3 = load_by_path(os.path.join(HALO, "synth-probe", "gen3", "gen.py"), "ds_gen3")
    things = load_by_path(os.path.join(HALO, "synth-probe", "things", "gen.py"), "ds_things")
    verify_mod = None
    try:
        verify_mod = load_by_path(os.path.join(HALO, "synth-probe", "verify", "verify.py"), "ds_verify")
    except Exception as e:
        print(f"verify unavailable ({e}); using factual fallbacks only")

    print("loading held-out pool (w14/w25) for screening...")
    pool = heldout.load_pool()
    pool_stats = heldout.pool_stats()
    print(f"  {len(pool)} distinct held-out builds "
          f"({pool_stats['distinct_by_world']}); 200 distinct builds: "
          f"{pool_stats['can_supply_200_distinct_builds']}")
    test_index = pool

    # vox pool (never w14/w25)
    import glob as _glob
    vox_files = sorted(_glob.glob(os.path.join(HALO, "mc-probe", ".voxhouse", "geometry", "*.npz")))
    vox_pool = []
    for f in vox_files:
        pid = os.path.basename(f)[:-4]
        world = pid.split("-")[1]
        if world in TEST_WORLDS:
            continue
        vox_pool.append(pid)
    rng.shuffle(vox_pool)
    vox_iter = iter(vox_pool)
    vox_recycle = []  # small vox builds skipped by `hard` (dim < 14) are recycled to `vox`
    vox_meta = {}
    try:
        vox_meta = voxbuilds.vox_meta()
    except Exception:
        pass

    # mod + extra pools (whole-building filtered, marker-free)
    mods_pool = MS.load_mod_pool(a.mods_dir, excluded_packs=excluded_packs, stats=stats)
    extra_pool = MS.load_extra_pool(a.extra_dir, excluded_sources=excluded_tokens, stats=stats)
    print(f"mods pool: {len(mods_pool)} kept whole buildings from "
          f"{len({p['pack'] for p in mods_pool})} packs; "
          f"extra pool: {len(extra_pool)} kept "
          f"({collections.Counter(p['republish'] for p in extra_pool)} republish)")
    pool_cap = {}  # build_id -> per-build row cap (low-quality builds get 1 row instead of max_per_build)
    if not a.no_quality_filter:
        for name, pl in (("mods", mods_pool), ("extra", extra_pool)):
            kept = []
            for rec in pl:
                qa = quality.assess(mcformat.crop(rec["blocks"]))
                if qa["junk"]:
                    stats[f"{name}_junk"] += 1
                    continue
                if quality.keep_probability(qa) < 0.6:
                    pool_cap[rec["build_id"]] = 1
                    stats[f"{name}_downweighted"] += 1
                kept.append(rec)
            pl[:] = kept
    rng.shuffle(mods_pool)
    rng.shuffle(extra_pool)
    pool_state = {"mods": {"pool": mods_pool, "i": 0, "used": {}, "variants": {}},
                  "extra": {"pool": extra_pool, "i": 0, "used": {}, "variants": {}}}

    weights = parse_mix(a.mix)
    available = set()
    for src in weights:
        if src in excluded_sources:
            continue
        if src == "vox" and not vox_pool:
            continue
        if src == "mods" and not mods_pool:
            continue
        if src == "extra" and not extra_pool:
            continue
        if src == "hard" and (("vox" in excluded_sources or not vox_pool) and "gen3" in excluded_sources):
            continue
        if src == "repair" and ("gen3" in excluded_sources and "things" in excluded_sources):
            continue
        if src == "design" and ("gen3" in excluded_sources and "things" in excluded_sources):
            continue
        available.add(src)
    # ordered list (mix order), not the set: set order of str changes per process
    # (hash randomisation), which changed the rng stream and the dataset per run
    want = plan_counts(weights, a.rows, [k for k in weights if k in available])
    print("want:", want, "excluded:", sorted(excluded_sources | excluded_packs))
    sys_text = system_text()

    def base_meta(source_name, licence, kind, extra_meta=None):
        m = {"source": source_name, "licence": licence, "kind": kind,
             "pack": "", "version_or_commit": "", "licence_url": "",
             "original_path": "", "download_url": "", "republish": "yes",
             "build_id": kind, "sha256": ""}
        if extra_meta:
            m.update(extra_meta)
        return m

    def next_build(source, use_recycle=True):
        """-> dict(blocks, desc, kind, meta) or None"""
        if source == "vox":
            if use_recycle and vox_recycle:
                return vox_recycle.pop(0)
            for pid in vox_iter:
                try:
                    blocks, _info = voxload.load_vox(pid)
                except Exception:
                    stats["vox_load_fail"] += 1
                    continue
                if not blocks or len(blocks) <= 30:
                    stats["vox_empty_or_tiny"] += 1
                    continue
                if max(max(q) for q in mcformat.crop(blocks)) >= 32:
                    # would be rejected by check_not_test anyway; skip before the
                    # costly description/sha256 work (same count, same stat)
                    stats["reject_too_big"] += 1
                    continue
                qa = None
                if not a.no_quality_filter:
                    qa = quality.assess(mcformat.crop(blocks))
                    if qa["junk"]:
                        stats["vox_junk"] += 1
                        stats["vox_junk:" + qa["reasons"][0]] += 1
                        continue
                    if rng.random() > quality.keep_probability(qa):
                        stats["vox_downweighted"] += 1
                        continue
                if _info.get("legacy"):
                    stats["vox_legacy_decoded"] += 1
                meta = vox_meta.get(pid, {})
                cls = meta.get("class", "house")
                descs = heldout.describe_vox(blocks, random.Random(rng.randrange(1 << 30)), cls)
                return {"blocks": blocks, "desc": rng.choice(descs), "kind": f"vox:{pid}",
                        "meta": base_meta("VoxHouse3D", meta.get("license_spdx", "CC-BY-NC-4.0"),
                                          f"vox:{pid}",
                                          {"pack": "VoxHouse3D",
                                           "version_or_commit": VOX_VERSION,
                                           "licence_url": VOX_LICENCE_URL,
                                           "attribution": VOX_ATTRIBUTION,
                                           "vox_class": cls,
                                           "vox_world": meta.get("world_code", pid.split("-")[1]),
                                           "legacy_decoded": bool(_info.get("legacy")),
                                           "original_path": f"mc-probe/.voxhouse/geometry/{pid}.npz",
                                           "build_id": f"vox:{pid}",
                                           "quality": qa["score"] if qa else None,
                                           "sha256": MS.sha256_build(blocks)})}
            return None
        if source == "gen3":
            for _try in range(30):
                s = rng.randrange(0, 800000)
                blocks, spec = gen3.generate(s)
                desc = verified_desc(verify_mod, blocks, spec, spec.get("descriptions"),
                                     spec.get("building_type", "house"), rng, stats)
                return {"blocks": blocks, "desc": desc, "kind": f"gen3:{s}",
                        "meta": base_meta("synth-probe/gen3", "original synthetic (this repo)",
                                          f"gen3:{s}", {"build_id": f"gen3:{s}"})}
            return None
        if source == "things":
            for _try in range(30):
                s = rng.randrange(0, 800000)
                blocks, spec = things.generate(s)
                desc = verified_desc(verify_mod, blocks, spec, spec.get("descriptions"),
                                     str(spec.get("kind", "structure")), rng, stats, is_house=False)
                return {"blocks": blocks, "desc": desc, "kind": f"things:{s}",
                        "meta": base_meta("synth-probe/things", "original synthetic (this repo)",
                                          f"things:{s}", {"build_id": f"things:{s}"})}
            return None
        if source == "design":
            use_things = "things" not in excluded_sources and (rng.random() < 0.4 or "gen3" in excluded_sources)
            s = rng.randrange(0, design.DESIGN_SEED_MAX)
            if use_things:
                blocks, spec = things.generate(s)
                text, props = design.thing_request(blocks, spec, rng,
                                                   label=things._clean_label(spec["kind"], spec["style"])[0])
                src_name, kind = "synth-probe/things", f"design:things:{s}"
            else:
                blocks, spec = gen3.generate(s)
                text, props = design.house_request(blocks, spec, rng)
                src_name, kind = "synth-probe/gen3", f"design:gen3:{s}"
            return {"blocks": blocks, "desc": text, "kind": kind, "_modality": "design",
                    "meta": base_meta(src_name, "original synthetic (this repo)", kind,
                                      {"build_id": kind.split(":", 1)[1], "design_props": props})}
        if source == "drills":
            blocks, desc, kind = drill(rng.randrange(0, 800000))
            return {"blocks": blocks, "desc": desc, "kind": kind,
                    "meta": base_meta("pipeline drills", "original synthetic (pipeline)", kind,
                                      {"build_id": kind})}
        if source == "lessons":
            if not hasattr(next_build, "_lessons"):
                next_build._lessons = iter(lessons_batch(rng, 4000))
            try:
                chunk = next(next_build._lessons)
            except StopIteration:
                chunk = lessons_batch(rng, 1)[0]
            return {"blocks": chunk[0], "desc": chunk[1], "kind": chunk[2],
                    "meta": base_meta("pipeline lessons", "original synthetic (pipeline)", chunk[2],
                                      {"build_id": chunk[2]})}
        if source in ("mods", "extra"):
            st = pool_state[source]
            for _try in range(len(st["pool"]) * 2 + 10):
                if st["i"] >= len(st["pool"]):
                    rng.shuffle(st["pool"]); st["i"] = 0
                if not st["pool"]:
                    return None
                rec = st["pool"][st["i"]]; st["i"] += 1
                bid = rec["build_id"]
                if st["used"].get(bid, 0) >= pool_cap.get(bid, a.max_per_build):
                    continue
                descs = MS.factual_descriptions(rec["blocks"])
                # fresh modality/view/description for every repeat of a build
                used = st["variants"].setdefault(bid, set())
                got = None
                for _v in range(12):
                    r = rng.random()
                    mod = "picture_text" if r < 0.55 else ("text_only" if r < 0.90 else "picture_minimal")
                    view = rng.choice(PICTURE_VIEWS) if mod != "text_only" else ""
                    didx = rng.randrange(len(descs)) if mod != "picture_minimal" else -1
                    key = (mod, view, didx)
                    if key not in used:
                        used.add(key); got = (mod, view, didx); break
                if got is None:
                    continue
                st["used"][bid] = st["used"].get(bid, 0) + 1
                mod, view, didx = got
                desc = descs[didx] if didx >= 0 else descs[0]
                kind = rec["kind"]
                meta = base_meta(rec["source"], rec["licence"], kind, {
                    "pack": rec["pack_display"], "version_or_commit": rec["version_or_commit"],
                    "licence_url": rec["licence_url"], "original_path": rec["original_path"],
                    "download_url": rec["download_url"], "republish": rec["republish"],
                    "build_id": bid, "sha256": MS.sha256_build(rec["blocks"])})
                return {"blocks": rec["blocks"], "desc": desc, "kind": kind, "meta": meta,
                        "_modality": mod, "_views": [view] if view else [], "_build_key": bid,
                        "_desc_idx": max(didx, 0),
                        "_pool_source": source}
            return None
        raise ValueError(source)

    def fenced(blocks):
        """Assistant answer: canonical fill/set inside one ```mcb block (what every prompt asks for)."""
        ans = "```mcb\n" + mcformat.encode(blocks, n=32) + "```"
        inner = mcformat.extract(ans)
        assert mcformat.parse(inner, n=32, strict=True) == blocks
        assert mcformat.is_canonical(inner)
        return ans

    def make_row(blocks, desc, meta, modality, views):
        blocks = mcformat.crop(blocks)
        assistant = fenced(blocks)
        n_img = len(views) if modality in ("picture_text", "picture_minimal") else 0
        if modality == "picture_text":
            text = desc + " Rebuild it exactly. Reply with one mcb code block only."
        elif modality == "picture_minimal":
            text = "Build this. Reply with one mcb code block only."
        elif modality == "design":
            text = desc + " Reply with one mcb code block only."  # loose request: no "rebuild exactly"
        else:
            text = desc + " Reply with one mcb code block only."
        if n_img == 2:
            text = ("Two pictures: the front view (front, right and top) and the back view "
                    "(back, left and top). ") + text
        user_parts = [{"type": "image"} for _ in range(n_img)] + [{"type": "text", "text": text}]
        messages = [{"role": "system", "content": sys_text},
                    {"role": "user", "content": user_parts},
                    {"role": "assistant", "content": assistant}]
        est = tokcount.count(messages, [(W, H)] * n_img)
        if est > a.max_tokens:  # checked before rendering: no wasted renders
            raise Reject(f"token budget {est}>{a.max_tokens}")
        images = []
        for vi, view in enumerate(views[:n_img]):
            fname = f"r{len(rows):05d}_{vi}_{view}.png"
            img = pipeline_render.render(blocks, view, n=32, size=(W, H), ss=1,
                                         textures=a.textures, seed=a.seed + len(rows))
            img.save(os.path.join(a.out, "renders", fname))
            images.append(f"renders/{fname}")
        meta = dict(meta)
        meta.update({"modality": modality, "views": views[:n_img],
                     "blocks": len(blocks), "tokens": est, "image_tokens": n_img * tokcount.image_tokens(W, H),
                     "token_counter": "inkling" if tokcount.available() else "fallback",
                     "seed": a.seed})
        if not meta.get("sha256"):
            meta["sha256"] = MS.sha256_build(blocks)
        return {"messages": messages, "images": images, "reasoning_effort": "none", "meta": meta}

    def modality_for(source):
        r = rng.random()
        if r < 0.55:
            return "picture_text"
        if r < 0.90:
            return "text_only"
        return "picture_minimal"

    # within-dataset dedup by hash owner (a build may repeat, another may not)
    typed_owner, occ_owner = {}, {}

    def dedup_ok(typed, occ, build_key, source):
        for h in typed:
            if h in typed_owner and typed_owner[h] != build_key:
                return False
        if source not in ("drills", "lessons"):
            for h in occ:
                if h in occ_owner and occ_owner[h] != build_key:
                    return False
        return True

    def record_hashes(typed, occ, build_key, source):
        for h in typed:
            typed_owner[h] = build_key
        if source not in ("drills", "lessons"):
            for h in occ:
                occ_owner[h] = build_key

    # Run `hard` before `vox` so `hard` gets real large VoxHouse3D builds (incl. 2-view)
    # before `vox` drains `vox_iter`; small builds (<14) are recycled to `vox`.
    source_order = list(want.items())
    if "hard" in want and "vox" in want:
        hard_pair = ("hard", want["hard"])
        source_order = [hard_pair] + [(s, c) for s, c in source_order if s != "hard"]

    for source, count in source_order:
        made = 0
        guard = 0
        while made < count and guard < count * 8 + 50:
            guard += 1
            try:
                if source == "repair":
                    base = next_build(rng.choice([s for s in ("gen3", "things") if s not in excluded_sources]))
                    if base is None:
                        continue
                    blocks, desc, kind = base["blocks"], base["desc"], base["kind"]
                    blocks = mcformat.crop(blocks)
                    damaged = dict(blocks)
                    cells = list(damaged)
                    rng.shuffle(cells)
                    for p in cells[:max(1, len(cells) // 8)]:
                        damaged.pop(p, None)
                    if not damaged:
                        continue
                    try:
                        typed, occ = check_not_test(blocks, test_index)
                    except Reject as e:
                        stats["reject_too_big" if str(e) == "too-big" else "reject_heldout"] += 1
                        continue
                    if not dedup_ok(typed, occ, f"repair:{kind}:{made}", source):
                        stats["reject_dup"] += 1
                        continue
                    dtext = mcformat.encode(damaged, n=32)
                    assistant = fenced(blocks)
                    mod = "picture_text" if rng.random() < 0.6 else "text_only"
                    text = ("This build is damaged (about 1/8 of its blocks are missing). Repair it:\n"
                            "```mcb\n" + dtext + "```\nReply with the complete repaired build in one mcb code block only.")
                    n_img = 1 if mod == "picture_text" else 0
                    msgs = [{"role": "system", "content": sys_text},
                            {"role": "user", "content": [{"type": "image"}] * n_img + [{"type": "text", "text": text}]},
                            {"role": "assistant", "content": assistant}]
                    est = tokcount.count(msgs, [(W, H)] * n_img)
                    image_tokens = n_img * tokcount.image_tokens(W, H)
                    if est > a.max_tokens:
                        stats["reject_token"] += 1
                        continue
                    images = []
                    if n_img:
                        fname = f"r{len(rows):05d}_0_front.png"
                        img = pipeline_render.render(damaged, "front", n=32, size=(W, H),
                                                     ss=1, textures=a.textures, seed=a.seed + len(rows))
                        img.save(os.path.join(a.out, "renders", fname))
                        images = [f"renders/{fname}"]
                    meta = base_meta(base["meta"]["source"], base["meta"]["licence"], f"repair:{kind}",
                                     {"pack": base["meta"].get("pack", ""),
                                      "build_id": base["meta"].get("build_id", kind),
                                      "sha256": MS.sha256_build(blocks)})
                    meta.update({"modality": mod, "views": ["front"] if images else [],
                                 "blocks": len(blocks), "tokens": est, "image_tokens": image_tokens,
                                 "token_counter": "inkling" if tokcount.available() else "fallback",
                                 "seed": a.seed})
                    row = {"messages": msgs, "images": images, "reasoning_effort": "none", "meta": meta}
                    record_hashes(typed, occ, f"repair:{kind}:{made}", source)
                    rows.append(row); made += 1
                    continue
                if source == "hard":
                    want_vox = ("vox" not in excluded_sources and bool(vox_pool)) and (
                        rng.random() < 0.5 or "gen3" in excluded_sources)
                    got = next_build("vox", use_recycle=False) if want_vox else next_build("gen3")
                    if got is None and want_vox and "gen3" not in excluded_sources:
                        got = next_build("gen3")
                    if got is None:
                        continue
                    blocks, desc, kind, meta0 = got["blocks"], got["desc"], got["kind"], got["meta"]
                    blocks = mcformat.crop(blocks)
                    xs, ys, zs = zip(*blocks)
                    if max(max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, max(zs) - min(zs) + 1) < 14:
                        if kind.startswith("vox:"):
                            vox_recycle.append(got)
                        continue  # keep only long builds for hard
                    views = ["front", "back"] if rng.random() < 0.5 else ["front"]
                    mod = "picture_text"
                    meta0 = dict(meta0); meta0["kind"] = "hard:" + kind; meta0["build_id"] = meta0.get("build_id", kind)
                    build_key = meta0["build_id"]
                else:
                    got = next_build(source)
                    if got is None:
                        continue
                    blocks, desc, kind, meta0 = got["blocks"], got["desc"], got["kind"], got["meta"]
                    if source in ("mods", "extra"):
                        mod = got.get("_modality") or modality_for(source)
                        views = got.get("_views") or ["front"]
                        build_key = got.get("_build_key") or meta0.get("build_id", kind)
                    else:
                        views = ["front"]
                        mod = modality_for(source)
                        if source == "lessons":
                            mod = "picture_text"
                        if source == "design":
                            mod, views = "design", []
                        build_key = meta0.get("build_id", kind)
                if source in ("mods", "extra") and VIEW_ROTATION.get(views[0], 0):
                    # vary the build's orientation, never the camera: the answer frame must match
                    # the front view the system prompt describes (other camera presets show
                    # back/side faces while the answer stays in front-frame coordinates)
                    meta0 = dict(meta0); meta0["rotation"] = VIEW_ROTATION[views[0]]
                    blocks = mcformat._transformed(blocks, VIEW_ROTATION[views[0]], False, False)
                    views = ["front"]
                    # width/depth swap under a quarter turn: describe the rotated build
                    desc = MS.factual_descriptions(blocks)[got["_desc_idx"]]
                try:
                    typed, occ = check_not_test(blocks, test_index)
                except Reject as e:
                    stats["reject_too_big" if str(e) == "too-big" else "reject_heldout"] += 1
                    continue
                if source in ("mods", "extra"):
                    # repeats of the same build are allowed (cap + variant already
                    # enforced in next_build); a different build may not collide
                    if not dedup_ok(typed, occ, build_key, source):
                        stats["reject_dup"] += 1
                        # refund the per-build slot for this rejected candidate
                        st = pool_state[source]
                        st["used"][build_key] = max(0, st["used"].get(build_key, 1) - 1)
                        continue
                elif not dedup_ok(typed, occ, build_key, source):
                    stats["reject_dup"] += 1
                    continue
                try:
                    row = make_row(blocks, desc, meta0, mod, views)
                except Reject:
                    stats["reject_token"] += 1
                    if source in ("mods", "extra"):
                        st = pool_state[source]
                        st["used"][build_key] = max(0, st["used"].get(build_key, 1) - 1)
                    continue
                record_hashes(typed, occ, build_key, source)
                rows.append(row); made += 1
            except Exception:
                # one bad candidate must not kill a multi-hour build (rows are only
                # written at the end); count it, log it, and check report.json
                stats[f"error_{source}"] += 1
                if stats[f"error_{source}"] <= 5:
                    traceback.print_exc()
                if sum(v for k, v in stats.items() if k.startswith("error_")) > 200:
                    raise
        stats[f"made_{source}"] = made
        print(f"{source}: {made}/{count}")

    rng.shuffle(rows)
    with open(os.path.join(a.out, "dataset.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # publishable export: pointer rows carry no build data
    publishable = [make_publishable_row(r) for r in rows]
    n_pointer = sum(1 for r in publishable if r.get("pointer"))
    with open(os.path.join(a.out, "dataset.publishable.jsonl"), "w") as f:
        for r in publishable:
            f.write(json.dumps(r) + "\n")

    with open(os.path.join(a.out, "REBUILD.md"), "w") as f:
        f.write(REBUILD_MD.format(n_pointer=n_pointer))

    report = {
        "rows": len(rows), "want": want, "mix_weights": weights,
        "available_sources": sorted(available),
        "excluded_sources": sorted(excluded_sources), "excluded_packs": sorted(excluded_packs),
        "max_tokens": a.max_tokens, "max_per_build": a.max_per_build,
        "stats": dict(stats),
        "by_source": dict(collections.Counter(r["meta"]["source"] for r in rows)),
        "by_pack": dict(collections.Counter(r["meta"].get("pack", "") for r in rows)),
        "by_modality": dict(collections.Counter(r["meta"]["modality"] for r in rows)),
        "licences": dict(collections.Counter(r["meta"]["licence"] for r in rows)),
        "pointer_rows_in_publishable": n_pointer,
        "test_builds_checked": len(test_index),
        "heldout_pool": pool_stats,
        "test_worlds_never_used": sorted(TEST_WORLDS),
        "mods_pool_kept": dict(collections.Counter(p["pack"] for p in mods_pool)),
        "mods_pool_total": len(mods_pool),
        "extra_pool_kept": dict(collections.Counter(p["source"] for p in extra_pool)),
        "extra_pool_total": len(extra_pool),
        "distinct_mod_builds_used": len({r["meta"].get("build_id") for r in rows
                                         if r["meta"].get("source") in
                                         list(MS.MOD_PACKS.values())}),
        "blocks_total": sum(r["meta"]["blocks"] for r in rows),
        "distinct_blocks_seen": len({mcformat.base(s) for r in rows
                                      for s in mcformat.parse(mcformat.extract(r["messages"][2]["content"]), n=32).values()}),
        "accepted_blocks_total": len([b for b in mcformat.vocab() if b != "__walls__"]),
        "token_counter": tokcount.describe(),
        "tokens_max": max((r["meta"]["tokens"] for r in rows), default=0),
        "tokens_median": sorted(r["meta"]["tokens"] for r in rows)[len(rows) // 2] if rows else 0,
    }
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))
    write_attribution(a.out, rows, report)
    make_contact_sheet(a.out, rows)
    if not a.no_mods_sheet:
        make_mods_sheet(a.out, mods_pool + extra_pool, textures=a.textures)


REBUILD_MD = """# Rebuilding pointer rows

`dataset.publishable.jsonl` in this folder contains {n_pointer} pointer row(s)
from sources whose licence does not permit republishing the build data
(`republish="pointer"` in the row meta).  A pointer row carries only the
source pointer (`download_url` + `original_path`) and `sha256`, the sha256
of the build's canonical mcformat encoding (`mcformat.encode(blocks)`).

The local `dataset.jsonl` next to it contains the full rows for local
training.  To rebuild the builds behind the pointer rows:

1. Obtain the source file at each pointer row's `download_url` (the
   organiser's responsibility; this pipeline performs no downloads).
2. Run, from the pipeline folder:

       python3 rebuild_pointers.py dataset.publishable.jsonl \\
           --extra-dir ../extra-sources --out rebuilt_builds.jsonl

   `rebuild_pointers.py` matches each pointer by sha256 against the
   `*.jsonl` files in `--extra-dir` and writes the recovered blocks.
   Match failures are reported, never silently substituted.
"""


def write_attribution(outdir, rows, report):
    by_src = collections.defaultdict(list)
    for r in rows:
        by_src[r["meta"]["source"]].append(r["meta"])
    lines = [
        "# Dataset attribution (generated by make_dataset.py)",
        "",
        "Generated from the rows actually used.  See `ATTRIBUTION.md` in the",
        "pipeline folder for the standing licence notes per source; this file",
        "is the per-dataset record (counts, versions, licence URLs).",
        "",
    ]
    for src in sorted(by_src):
        metas = by_src[src]
        lines.append(f"## {src} — {len(metas)} rows")
        seen = {}
        for m in metas:
            key = (m.get("pack", ""), m.get("licence", ""), m.get("licence_url", ""),
                   m.get("version_or_commit", ""), m.get("republish", "yes"))
            seen[key] = seen.get(key, 0) + 1
        for (pack, lic, url, ver, repub), n in sorted(seen.items()):
            lines.append(f"- pack={pack or '-'} rows={n} licence={lic or '-'} "
                         f"version_or_commit={ver or '-'} republish={repub}")
            if url:
                lines.append(f"  licence_url: {url}")
        paths = sorted({m.get("original_path", "") for m in metas if m.get("original_path")})
        if paths:
            lines.append(f"- original files: {len(paths)} distinct, e.g. {paths[0]}")
        lines.append("")
    lines.append(f"Held-out screening pool: {report.get('heldout_pool', {})}")
    lines.append(f"Pointer rows in publishable file: {report.get('pointer_rows_in_publishable', 0)} "
                 "(see REBUILD.md).")
    open(os.path.join(outdir, "attribution.md"), "w").write("\n".join(lines) + "\n")


def make_contact_sheet(outdir, rows, max_n=24):
    from PIL import Image, ImageDraw
    pics = [r for r in rows if r["images"]][:max_n]
    if not pics:
        return
    tw, th, lh, cols = 320, 240, 20, 4
    nrows = (len(pics) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, nrows * (th + lh)), (25, 25, 25))
    dr = ImageDraw.Draw(sheet)
    for i, r in enumerate(pics):
        im = Image.open(os.path.join(outdir, r["images"][0])).convert("RGB").resize((tw, th))
        x, y = (i % cols) * tw, (i // cols) * (th + lh)
        sheet.paste(im, (x, y))
        dr.text((x + 6, y + th + 4), f"{r['meta']['source']} | {r['meta']['kind']}", fill=(255, 255, 255))
    sheet.save(os.path.join(outdir, "contact_sheet.png"))
    print(f"wrote contact_sheet.png ({len(pics)} rows)")


def make_mods_sheet(outdir, pool, textures="mojang", tile=(240, 180)):
    """Contact sheet of EVERY kept mod/extra build (the whole-building audit)."""
    if not pool:
        return
    from PIL import Image, ImageDraw
    tw, th = tile
    lh, cols = 28, 6
    pool = sorted(pool, key=lambda p: (p["pack"], p["original_path"]))
    nrows = (len(pool) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, nrows * (th + lh)), (235, 235, 235))
    dr = ImageDraw.Draw(sheet)
    for i, rec in enumerate(pool):
        try:
            img = pipeline_render.render(rec["blocks"], "front", n=32, size=(320, 240),
                                         ss=1, textures=textures)
        except Exception:
            img = Image.new("RGB", (320, 240), (255, 0, 255))
        img = img.convert("RGB").resize((tw, th))
        x, y = (i % cols) * tw, (i // cols) * (th + lh)
        sheet.paste(img, (x, y))
        dr.rectangle([x, y + th, x + tw, y + th + lh], fill=(25, 25, 25))
        label = f"#{i} {rec['pack']} {os.path.basename(rec['original_path'])}"
        dr.text((x + 4, y + th + 4), label[:48], fill=(255, 255, 255))
        dr.text((x + 4, y + th + 16), f"n={len(rec['blocks'])} republish={rec['republish']}", fill=(200, 200, 200))
    sheet.save(os.path.join(outdir, "mods_kept_contact_sheet.png"))
    print(f"wrote mods_kept_contact_sheet.png ({len(pool)} kept builds)")


if __name__ == "__main__":
    main()
