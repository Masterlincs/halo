#!/usr/bin/env python3
"""Shared held-out pool: VoxHouse3D worlds w14/w25 ONLY.

make_dataset.py screens every training row against this pool and eval.py
draws its items from it, so the two can never drift apart.

Counts (measured, see pool_stats()): w14 has 142 geometry files and w25
139 -- 281 files, 225 distinct builds after dropping builds that do not
fit 32^3 or have <= 30 blocks and exact/near duplicates within the pool
(113 from w14, 112 from w25).  Screening uses all 225.  Eval items are the
218 of them whose exact answer fits the eval's output budget
(MAX_ANSWER_EST), one item per build, half picture and half text.

Near-duplicate screen (check_not_heldout): exact typed match under any
rotation/mirror; occupancy IoU >= 0.9 at equal dims; and occupancy IoU >=
0.8 at the best translation, any rotation/mirror, for similar-size builds.

Determinism: pool order is sorted by build id; item selection shuffles a
copy with random.Random(seed).  Fresh items (fresh_items) draw, from the
same seed, a build + rotation/mirror + description variant (front view,
the camera training and the system prompt use), so organisers can draw new
items that are not in the canonical set without touching training worlds.

Synthetic fresh items (synthetic_items) are a separate, opt-in generator:
mc-probe's builds.generate(seed, split="test") (seeds >= 900000).  They are
labelled source="synthetic-test" and are NOT part of the w14/w25 pool.
"""
import base64, collections, functools, glob, hashlib, io, os, random, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HALO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HALO, "mc-probe"))
sys.path.insert(0, HERE)
import mcformat
import builds as voxbuilds
import voxload

TEST_WORLDS = ("w14", "w25")
GEOMETRY_GLOB = os.path.join(HALO, "mc-probe", ".voxhouse", "geometry", "VH3D-*.npz")
# Fresh items vary the build (rotation/mirror), not the camera: only the "front"
# preset matches the system prompt ("front camera shows front+right+top"), and
# training pictures are front views; other presets would make the answer frame
# ambiguous.
VIEWS = ("front",)
NEAR_DUP_IOU = 0.9
# Translation-aware near-dup screen (added 2026-12-09 review): occupancy IoU at the
# best shift, any rotation/mirror, for builds of similar size.  Measured over all
# 3,749 training-world builds vs all 281 w14/w25 files: 6 pairs score >= 0.8
# (beacon pyramids rebuilt by several players, one of them pool build
# w25-f003e160, at 0.84-1.0); the next pair is 0.799 and visibly unrelated.
SHIFT_DUP_IOU = 0.8
# Eval items whose exact canonical answer cannot fit the eval's 6,000 output
# tokens (and is longer than any training answer, rows <= 7,000 tokens) would
# score 0 for every model.  Rule on the machine-independent regex count:
# <= 3,300 maps to <= 5,910 real Inkling tokens on this pool; it drops 7 of
# 225 builds (real lengths 6,042-13,675).  The pool itself (screening) is unchanged.
MAX_ANSWER_EST = 3300
SIZE_SLACK = 3          # per-axis dims difference considered "similar size"
COUNT_RATIO = 1.43      # block-count ratio considered "similar size"
# (IoU <= min(n1,n2)/max(n1,n2), so a pair can only reach SHIFT_DUP_IOU within a
# 1/SHIFT_DUP_IOU = 1.25 count ratio; _layer_bound prunes further, exactly.)

_pool_cache = None


def dims_of(blocks):
    xs, ys, zs = zip(*blocks)
    return (max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, max(zs) - min(zs) + 1)


def occupancy_transforms(blocks):
    """Occupancy sets under all 8 rotations/mirrors (cropped)."""
    out = []
    for rot in range(4):
        for mirx in (False, True):
            out.append(set(mcformat._transformed(blocks, rot, mirx, False)))
    return out


def list_pool_files():
    out = []
    for f in sorted(glob.glob(GEOMETRY_GLOB)):
        pid = os.path.basename(f)[:-4]  # VH3D-w14-xxxxxxxx
        bid = pid[len("VH3D-"):]
        if bid.split("-")[0] not in TEST_WORLDS:
            continue
        out.append((bid, pid))
    return out


def load_pool():
    """All distinct fitting w14/w25 builds, deduped (exact rot/mirror + near-dup).

    Returns list of dicts: id (w14-xxxxxxxx), pid, world, blocks (cropped),
    dims, typed_hashes, occ_sets (list of occupancy sets per transform),
    sorted_dims.  Sorted by id.  Cached.
    """
    global _pool_cache
    if _pool_cache is not None:
        return _pool_cache
    pool = []
    kept_hashes = []  # (bid, typed_hashes, occ_transforms, sorted_dims)
    for bid, pid in list_pool_files():
        try:
            blocks, _info = voxload.load_vox(pid)
        except Exception:
            continue
        if not blocks or len(blocks) <= 30:
            continue
        blocks = mcformat.crop(blocks)
        if max(dims_of(blocks)) > 32 or max(max(p) for p in blocks) >= 32:
            continue
        typed = mcformat.canonical_hashes(blocks)
        occs = occupancy_transforms(blocks)
        sdims = tuple(sorted(dims_of(blocks)))
        dup = False
        for _bid, th, tocc, tsdims in kept_hashes:
            if typed & th:
                dup = True
                break
            if sdims == tsdims:
                occ = set(blocks)
                for tset in tocc:
                    if len(occ & tset) / max(1, len(occ | tset)) >= NEAR_DUP_IOU:
                        dup = True
                        break
                if dup:
                    break
        if dup:
            continue
        kept_hashes.append((bid, typed, occs, sdims))
        pool.append({"id": bid, "pid": pid, "world": bid.split("-")[0],
                     "blocks": blocks, "dims": dims_of(blocks),
                     "typed_hashes": typed, "occ_sets": occs, "sorted_dims": sdims})
    pool.sort(key=lambda e: e["id"])
    _pool_cache = pool
    return pool


def pool_stats():
    files = list_pool_files()
    pool = load_pool()
    by_world = collections.Counter(e["world"] for e in pool)
    files_by_world = collections.Counter(b.split("-")[0] for b, _ in files)
    return {"files_by_world": dict(files_by_world), "files_total": len(files),
            "distinct_fitting_builds": len(pool), "distinct_by_world": dict(by_world),
            "can_supply_200_distinct_builds": len(pool) >= 200,
            "items_from_both_modalities": 2 * len(pool)}


def _occ_array(cells):
    a = np.zeros(tuple(max(p[i] for p in cells) + 1 for i in range(3)), np.float32)
    a[tuple(np.array(sorted(cells)).T)] = 1
    return a


def _best_shift_iou(A, B):
    """Occupancy IoU of two 0/1 arrays at their best relative translation (FFT)."""
    P = [x + y for x, y in zip(A.shape, B.shape)]
    ax = (0, 1, 2)
    inter = np.fft.irfftn(np.fft.rfftn(A, P, axes=ax) * np.conj(np.fft.rfftn(B, P, axes=ax)), P, axes=ax).max()
    inter = round(float(inter))
    return inter / float(A.sum() + B.sum() - inter)


def _layers(cells):
    ys = collections.Counter(p[1] for p in cells)
    return [ys.get(y, 0) for y in range(max(ys) + 1)]


def _layer_bound(la, lb, na, nb):
    """Exact upper bound on occupancy IoU at any translation and any rotation or
    mirror about y: those keep each y-layer's block count, so the overlap at a
    vertical shift s is at most sum_y min(la[y], lb[y+s])."""
    best = 0.0
    for s in range(-(len(la) - 1), len(lb)):
        inter = sum(min(la[y], lb[y + s]) for y in range(max(0, -s), min(len(la), len(lb) - s)))
        best = max(best, inter / float(na + nb - inter))
    return best


def _similar_size(n1, d1, n2, d2):
    """d = (w, h, d); compares height and the sorted footprint (rotation-invariant)."""
    if not (1 / COUNT_RATIO <= n1 / n2 <= COUNT_RATIO) or abs(d1[1] - d2[1]) > SIZE_SLACK:
        return False
    f1, f2 = sorted((d1[0], d1[2])), sorted((d2[0], d2[2]))
    return abs(f1[0] - f2[0]) <= SIZE_SLACK and abs(f1[1] - f2[1]) <= SIZE_SLACK


def check_not_heldout(blocks, pool=None):
    """True if blocks is an exact (rot/mirror) or near-dup copy of any pool
    build: IoU>=0.9 under any rotation/mirror at equal dims, or IoU>=0.8 at
    the best translation under any rotation/mirror for similar-size builds.
    Used by make_dataset."""
    if not blocks:
        return True
    if max(max(p) for p in blocks) >= 32:
        return True
    if pool is None:
        pool = load_pool()
    cropped = mcformat.crop(blocks)
    typed = mcformat.canonical_hashes(cropped)
    occs = occupancy_transforms(cropped)
    sdims = tuple(sorted(dims_of(cropped)))
    mine = mylayers = None
    for e in pool:
        if typed & e["typed_hashes"]:
            return True
        if sdims == e["sorted_dims"]:
            for tset in occs:
                for pset in e["occ_sets"]:
                    u = len(tset | pset)
                    if u and len(tset & pset) / u >= NEAR_DUP_IOU:
                        return True
        n1, n2 = len(cropped), len(e["blocks"])
        if _similar_size(n1, dims_of(cropped), n2, e["dims"]) \
                and min(n1, n2) / max(n1, n2) >= SHIFT_DUP_IOU:
            if mylayers is None:
                mylayers = _layers(cropped)
            if "layers" not in e:
                e["layers"] = _layers(e["blocks"])
            if _layer_bound(mylayers, e["layers"], n1, n2) < SHIFT_DUP_IOU:
                continue  # cannot reach the threshold: skip the FFT
            if "occ_array" not in e:
                e["occ_array"] = _occ_array(set(e["blocks"]))
            if mine is None:
                mine = [_occ_array(t) for t in occs]
            if max(_best_shift_iou(e["occ_array"], m) for m in mine) >= SHIFT_DUP_IOU:
                return True
    return False


def _door_count(blocks):
    return sum(1 for (x, y, z), s in blocks.items()
               if mcformat.kind(s) == "door" and blocks.get((x, y - 1, z)) != s)


def _window_components(blocks):
    glass = {q for q, s in blocks.items() if "glass" in mcformat.base(s)}
    comps = 0
    seen = set()
    for q in glass:
        if q in seen:
            continue
        comps += 1
        stack = [q]; seen.add(q)
        while stack:
            x, y, z = stack.pop()
            for nb in ((x+1,y,z),(x-1,y,z),(x,y+1,z),(x,y-1,z),(x,y,z+1),(x,y,z-1)):
                if nb in glass and nb not in seen:
                    seen.add(nb); stack.append(nb)
    return comps


def derive_props(blocks, house=True):
    """check_props-shaped props derived from the target itself (target passes).
    Materials and roof shape are restricted to what the auto description
    actually states (two main full blocks + roof stairs/slab for houses; 'flat'
    roof only when auto_describe literally says 'flat blocks'), so a text item
    never grades a material or roof shape the prompt did not ask for."""
    w, h, d = dims_of(blocks)
    cnt = collections.Counter(mcformat.base(s) for s in blocks.values())
    full = [b for b, _ in cnt.most_common() if mcformat.kind(b) == "block" and "glass" not in b
            and b not in ("torch", "lantern")][:2]
    roofm = [b for b, _ in cnt.most_common() if mcformat.kind(b) in ("stairs", "slab")][:1] if house else []
    mats = {b: min(cnt[b], 10) for b in full + roofm}
    ys = [p[1] for p in blocks]
    top = [s for p, s in blocks.items() if p[1] == max(ys)]
    if house and not roofm and not any(mcformat.kind(s) == "stairs" for s in top):
        roof = "flat"
    else:
        roof = None
    return {"size": (w, h, d), "materials": mats, "doors": _door_count(blocks),
            "windows": _window_components(blocks), "roof": roof}


@functools.lru_cache(None)
def vox_classes():
    """public_id -> VoxHouse3D class label ("house" | "other_structure")."""
    try:
        return {k: v.get("class", "") for k, v in voxbuilds.vox_meta().items()}
    except Exception:
        return {}


def describe_vox(blocks, rng, cls="house"):
    """Three factual descriptions (mc-probe auto_describe wording).  VoxHouse3D
    labels about half its builds "other_structure"; auto_describe calls every
    build "a house"/"home" and its stairs "a roof", which is false for those,
    so they get neutral wording without the roof claim."""
    descs = voxbuilds.auto_describe(blocks, rng)
    if cls == "house":
        return descs
    w, h, d = dims_of(blocks)
    # reuse auto_describe's computed phrases: "... built mostly from {mats}, with a roof of {roofs}, {dd} and {ww}."
    m = re.match(r"A house about \d+ blocks wide, \d+ deep and \d+ tall, built mostly from (.*), "
                 r"with a roof of (.*), (no door|one door|\d+ doors) and (.*)\.$", descs[0])
    if not m or not m.group(1).strip():
        return [f"A structure about {w} blocks wide, {d} deep and {h} tall."] * 3
    mats, _roof, dd, ww = m.groups()
    return [
        f"A structure about {w} blocks wide, {d} deep and {h} tall, built mostly from {mats}, with {dd} and {ww}.",
        f"{mats[0].upper() + mats[1:]} structure, {w}x{d} footprint, {h} blocks high. It has {dd} and {ww}.",
        f"Build a {h}-block-tall structure on a {w} by {d} plot using {mats}, with {dd} and {ww}.",
    ]


def text_desc_for(entry, rng):
    """Hand-written TEXT_TESTS description if one exists, else an auto variant."""
    if entry["id"] in voxbuilds.TEXT_TESTS:
        desc, props = voxbuilds.TEXT_TESTS[entry["id"]]
        return desc, props
    house = vox_classes().get(entry["pid"], "house") == "house"
    descs = describe_vox(entry["blocks"], rng, "house" if house else "other_structure")
    props = derive_props(entry["blocks"], house=house)
    if not house:
        props["roof"] = None  # no roof claim in the neutral wording
    return descs[rng.randrange(len(descs))], props


def eval_entries():
    """Pool builds usable as eval items (answer fits the output budget)."""
    return [e for e in load_pool()
            if mcformat.token_estimate("```mcb\n" + mcformat.encode(e["blocks"], n=32) + "```") <= MAX_ANSWER_EST]


def plan_items(seed=0, count=None):
    """Deterministic item plan (no rendering): one item per DISTINCT build,
    half picture and half text.  count=None uses every eval build (218 of the
    225 pool builds; see MAX_ANSWER_EST).
    Builds with a hand-written TEXT_TESTS description are text items; the
    rest are assigned in seeded order so picture and text differ by <= 1.
    (The old plan put picture items first, so once the pool grew past 200
    builds the default 200-item eval had no text items at all.)"""
    pool = eval_entries()
    rng = random.Random(seed)
    order = list(pool)
    rng.shuffle(order)
    if count is not None:
        if count > len(order):
            raise ValueError(f"{count} items requested but the pool has {len(order)} distinct builds")
        order = order[:count]
    n_text = len(order) // 2
    fixed = [e for e in order if e["id"] in voxbuilds.TEXT_TESTS][:n_text]
    fixed_ids = {e["id"] for e in fixed}
    rest = [e for e in order if e["id"] not in fixed_ids]
    text_ids = fixed_ids | {e["id"] for e in rest[:n_text - len(fixed)]}
    # interleave picture/text so a --limit prefix samples both kinds
    pics = [e for e in order if e["id"] not in text_ids]
    texts = [e for e in order if e["id"] in text_ids]
    order = [e for pair in zip(pics, texts) for e in pair] + pics[len(texts):] + texts[len(pics):]
    plan = []
    for e in order:
        kind = "text" if e["id"] in text_ids else "picture"
        plan.append({"id": e["id"], "item_id": f"{e['id']}#{kind}", "kind": kind,
                     "entry_id": e["id"], "view": "front",
                     "desc_variant": rng.randrange(3), "world": e["world"]})
    return plan


def _render_item(entry, kind, target, view, textures, desc, props):
    import render as pipeline_render
    img, meta = pipeline_render.render(target, view, n=32, size=(640, 480), ss=1,
                                       textures=textures, with_info=True)
    buf = io.BytesIO(); img.save(buf, format="PNG")
    item = {"id": entry["id"], "item_id": f"{entry['id']}#{kind}", "kind": kind,
            "target": target, "image": img, "seen": meta["seen"], "props": props,
            "world": entry["world"], "source": "VoxHouse3D-heldout", "view": view}
    if kind == "picture":
        item["image_b64"] = base64.b64encode(buf.getvalue()).decode()
        item["desc"] = None
    else:
        item["desc"] = desc
    return item


def make_items(seed=0, count=None, textures="mojang", limit=0):
    """Canonical eval items (rendered): one per distinct pool build, half
    picture / half text (see plan_items)."""
    pool = {e["id"]: e for e in load_pool()}
    plan = plan_items(seed=seed, count=count)
    if limit:
        plan = plan[:limit]
    items = []
    rng = random.Random(seed)
    for p in plan:
        e = pool[p["entry_id"]]
        # consume rng in a fixed order so descriptions are reproducible
        desc, props = (None, None)
        if p["kind"] == "text":
            desc, props = text_desc_for(e, rng)
        items.append(_render_item(e, p["kind"], e["blocks"], p["view"], textures, desc, props))
    return items


def fresh_plan(seed, count):
    """Fresh-item plan: seeded build + rotation/mirror + view + modality.
    Same build may repeat across a large draw; within one draw builds are
    cycled without replacement until the pool is exhausted."""
    pool = eval_entries()
    rng = random.Random(seed)
    plan = []
    order = list(pool)
    rng.shuffle(order)
    i = 0
    while len(plan) < count:
        if i >= len(order):
            rng.shuffle(order)
            i = 0
        e = order[i]; i += 1
        kind = rng.choice(("picture", "text"))
        plan.append({"id": e["id"], "item_id": f"{e['id']}#fresh{len(plan)}:{kind}",
                     "kind": kind, "entry_id": e["id"],
                     "rot": rng.randrange(4), "mirx": rng.random() < 0.5,
                     "view": rng.choice(VIEWS), "world": e["world"],
                     "desc_variant": rng.randrange(3)})
    return plan


def fresh_items(seed=0, count=20, textures="mojang"):
    """New items drawn from the pool under a seed: rotated/mirrored target,
    seeded camera view for picture items, seeded description for text."""
    pool = {e["id"]: e for e in load_pool()}
    rng = random.Random(seed)
    items = []
    for p in fresh_plan(seed, count):
        e = pool[p["entry_id"]]
        target = mcformat.crop(mcformat._transformed(e["blocks"], p["rot"], p["mirx"], False))
        # entry shim so _render_item labels use the fresh item_id scheme
        shim = dict(e); shim["id"] = p["item_id"].split("#")[0]
        desc, props = (None, None)
        if p["kind"] == "text":
            # describe the target actually shown (auto wording, derived props)
            cls = vox_classes().get(e["pid"], "house")
            descs = describe_vox(target, rng, cls)
            desc = descs[p["desc_variant"] % len(descs)]
            props = derive_props(target, house=(cls == "house"))
            if cls != "house":
                props["roof"] = None
        it = _render_item(shim, p["kind"], target, p["view"], textures, desc, props)
        it["item_id"] = p["item_id"]; it["id"] = shim["id"]
        it["source"] = "VoxHouse3D-heldout-fresh"
        it["rot"] = p["rot"]; it["mirx"] = p["mirx"]
        items.append(it)
    return items


def synthetic_items(seed_start=900000, count=10, textures="mojang"):
    """Opt-in synthetic test-split items (builds.generate, seeds >= 900000).
    NOT VoxHouse w14/w25 builds; labelled source='synthetic-test'."""
    items = []
    for k in range(count):
        seed = seed_start + k
        blocks, desc, props = voxbuilds.generate(seed, split="test")
        blocks = mcformat.crop(blocks)
        entry = {"id": f"syn-{seed}", "world": "synthetic"}
        for kind in ("text",):
            it = _render_item(entry, kind, blocks, "front", textures, desc, props)
            it["source"] = "synthetic-test"; it["item_id"] = f"syn-{seed}#text"
            items.append(it)
    return items


def estimate_run(items, n_models=2, seeds=(0,), out_tokens_per_gen=None,
                 prompt_tokens_per_gen=None, rates=(300, 1500, 5000)):
    """Token/time estimate for one eval run on a vLLM endpoint.

    Output tokens from each target's canonical answer, counted with the real
    Inkling tokenizer when tokcount finds it (else a conservative factor);
    prompt tokens from system +
    image (640x480 -> 16x12=192 image tokens per picture item) + user text.  Times are aggregate decode rates.
    """
    import tokcount
    real = tokcount.available()
    enc_lens = []
    text_lens = []
    for it in items:
        ans = "```mcb\n" + mcformat.encode(it["target"], n=32) + "```"
        if real:  # real Inkling tokenizer (regex x 1.3 undercounts build code by ~40%)
            enc_lens.append(len(tokcount._state["tok"].encode(ans, add_special_tokens=False).ids))
        else:
            enc_lens.append(mcformat.token_estimate(ans) * tokcount.FALLBACK_FACTOR)
        text_lens.append(len(it.get("desc") or ""))
    gens = len(items) * n_models * len(seeds)
    if out_tokens_per_gen is None:
        out_per = (sum(enc_lens) / len(enc_lens)) if enc_lens else 2500
    else:
        out_per = out_tokens_per_gen
    if prompt_tokens_per_gen is None:
        # rough: ~600 system/user text tokens + 192 image tokens (640x480 = 16x12 40px patches) if picture
        prompt_per = 600 + 192 * (sum(1 for i in items if i["kind"] == "picture") / max(1, len(items)))
    else:
        prompt_per = prompt_tokens_per_gen
    out_total = gens * out_per
    worst = gens * 6000  # every generation runs to the --max-tokens cap
    est = {"items": len(items), "generations": gens, "models": n_models,
           "seeds": list(seeds), "est_out_tokens_per_gen": round(out_per),
           "est_prompt_tokens_per_gen": round(prompt_per),
           "est_total_out_tokens": round(out_total),
           "est_total_prompt_tokens": round(gens * prompt_per),
           "seconds_at_decode_rates": {str(r): round(out_total / r) for r in rates},
           "minutes_at_decode_rates": {str(r): round(out_total / r / 60, 1) for r in rates},
           "worst_case_out_tokens_at_6000_cap": worst,
           "worst_case_minutes_at_decode_rates": {str(r): round(worst / r / 60, 1) for r in rates},
           "token_counter": "inkling" if real else "fallback",
           "min_decode_rate_for_2h_worst_case": round(worst / 7200),
           # with the 30% prefill/API overhead from the note (decode-only time is above)
           "fits_2h_at_300tok_s": out_total / 300 * 1.3 <= 7200,
           "fits_2h_at_1500tok_s": out_total / 1500 * 1.3 <= 7200,
           "note": "decode-bound estimate; add prefill/API overhead (~10-30%). "
                   "Rates are aggregate vLLM tokens/s across concurrent requests. "
                   "Worst case assumes every generation hits the 6000-token cap."}
    return est
