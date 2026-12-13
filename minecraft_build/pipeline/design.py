#!/usr/bin/env python3
"""Loose "design" requests from the generators' own choices, and automatic checks for them.

Training rows (make_dataset source `design`): a short, vague request ("Build me a cosy
two-storey medieval house with a steep spruce roof.") whose answer is the generator's build.
The generators follow research_notes/.../building_principles.md, so these rows teach the
model to *design* a decent build from a loose request instead of only copying a picture.
Every fact a request states is taken from the generator spec or measured from the blocks,
so the answer never contradicts the request.

Eval (eval_design.py): the same request writer on reserved seeds (800000-899999; training
draws seeds below 800000) plus hand-written open prompts.  `check(blocks, props)` scores the
reply: asked-for size, materials, storeys and parts, plus quality.assess (floating blocks,
flat walls, roof cover, palette size).
"""
import collections
import random
import re

import quality

try:
    from mcformat import base as _base
except Exception:  # pragma: no cover
    def _base(spec):
        return spec.split(":")[0]

DESIGN_SEED_MAX = 800_000      # training design rows draw seeds below this
EVAL_SEED_LO, EVAL_SEED_HI = 800_000, 900_000   # eval-only generator seeds (900000+ refused by the generators)

MASONRY = {"bricks", "stone_bricks", "cobblestone", "mossy_cobblestone", "mud_bricks", "deepslate_bricks",
           "sandstone", "smooth_stone", "polished_andesite", "andesite", "stone", "nether_bricks",
           "red_sandstone", "cut_sandstone", "polished_deepslate", "tuff_bricks", "blackstone",
           "polished_blackstone_bricks", "quartz_block", "terracotta"}
FLOWERS = ("poppy", "dandelion", "blue_orchid", "allium", "azure_bluet", "oxeye_daisy", "cornflower",
           "lily_of_the_valley", "rose_bush", "peony", "lilac", "sunflower", "torchflower", "pink_petals",
           "_tulip", "flowering_azalea", "azalea", "potted_")
CROPS = ("wheat", "carrots", "potatoes", "beetroots", "melon_stem", "pumpkin_stem")


def nice(b):
    return _base(b).replace("_", " ")


def size_word(blocks):
    xs, _, zs = zip(*blocks)
    area = (max(xs) - min(xs) + 1) * (max(zs) - min(zs) + 1)
    if area <= 90:
        return "small"
    if area <= 200:
        return "medium-sized"
    return "large"


def main_materials(blocks, k=3, skip=("water", "air")):
    c = collections.Counter(_base(s) for s in blocks.values())
    for s in skip:
        c.pop(s, None)
    return [b for b, _ in c.most_common(k)]


# ---------------------------------------------------------------- parts
def _parts_from_text(text):
    """Checkable parts named in a feature phrase / request."""
    t = text.lower()
    parts = set()
    rules = [(r"\bsails?\b", "sails"), (r"\blanterns?\b", "light"), (r"\btorch", "light"),
             (r"\bwater\b", "water"), (r"\bpools?\b", "water"), (r"\bfountain", "water"), (r"\bwells?\b", "water"),
             (r"\bglass\b", "windows"), (r"\bwindows?\b", "windows"), (r"\bflowers?\b(?! box)", "flowers"), (r"\bflower box(es)?\b", "flower_box"),
             (r"\brailings?\b", "railing"), (r"\bfenced?\b(?! gate)", "railing"), (r"\bdoors?\b", "door"),
             (r"\bchimneys?\b", "chimney"), (r"\bportcullis\b", "iron_bars"), (r"\biron bars\b", "iron_bars"),
             (r"\b(wheat|carrots|potatoes|beetroots|crops)\b", "crops"), (r"\bhay\b", "hay"),
             (r"\btrees?\b", "tree"), (r"\bbench(es)?\b", "seat"), (r"\bbanners?\b", "banner"),
             (r"\bchests?\b", "chest"), (r"\bbarrels?\b", "barrel"), (r"\bgates?\b", "gate")]
    for rx, part in rules:
        if re.search(rx, t):
            parts.add(part)
    if re.search(r"\bno (glass )?windows?\b|\bwithout windows\b", t):
        parts.discard("windows")
    if re.search(r"\bno doors?\b|\bwithout a door\b", t):
        parts.discard("door")
    return parts


def has_part(blocks, part, q=None):
    bases = collections.Counter(_base(s) for s in blocks.values())
    names = set(bases)
    if part == "door":
        return any(b.endswith("_door") for b in names)
    if part == "windows":
        return any("glass" in b for b in names)
    if part == "water":
        return "water" in names or "water_cauldron" in names
    if part == "light":
        return any(b in ("lantern", "soul_lantern", "torch", "wall_torch", "glowstone", "sea_lantern",
                         "redstone_lamp", "campfire", "soul_campfire", "shroomlight", "end_rod") for b in names)
    if part == "sails":
        return sum(c for b, c in bases.items() if b.endswith("_wool")) >= 10
    if part == "flowers":
        return any(b.startswith(FLOWERS) or b.endswith(FLOWERS) or any(f in b for f in FLOWERS) for b in names)
    if part == "railing":
        return any(b.endswith(("_fence", "_wall")) or b == "iron_bars" for b in names)
    if part == "flower_box":
        return any(b.endswith("_leaves") or b.startswith(FLOWERS) or any(f in b for f in FLOWERS) for b in names)
    if part == "gate":
        return any(b.endswith(("_fence_gate", "_door")) for b in names)
    if part == "iron_bars":
        return "iron_bars" in names
    if part == "crops":
        return any(b in CROPS for b in names)
    if part == "hay":
        return "hay_block" in names
    if part == "tree":
        return any(b.endswith("_leaves") for b in names) and any(b.endswith(("_log", "_wood")) for b in names)
    if part == "seat":
        return any(b.endswith(("_stairs", "_slab")) for b in names)
    if part == "banner":
        return sum(c for b, c in bases.items() if b.endswith(("_wool", "_banner"))) >= 2
    if part == "chest":
        return "chest" in names
    if part == "barrel":
        return "barrel" in names
    if part == "roof":
        q = q or quality.assess(blocks)
        top_names = _top_names(blocks)
        return q["roof_cov"] >= 0.4 and bool(top_names)
    if part == "chimney":
        return _has_chimney(blocks)
    return True  # unknown parts are not graded


def _top_names(blocks):
    ys = [p[1] for p in blocks]
    H = max(ys) - min(ys) + 1
    cut = min(ys) + 0.5 * H
    return {_base(s) for p, s in blocks.items() if p[1] >= cut}


def _has_chimney(blocks):
    ys = [p[1] for p in blocks]
    y0, H = min(ys), max(ys) - min(ys) + 1
    top = {}
    for (x, y, z) in blocks:
        if y > top.get((x, z), -99):
            top[(x, z)] = y
    for (x, z), ty in top.items():
        if ty - y0 < 0.55 * H:
            continue
        stack = [_base(blocks.get((x, ty - k, z), "")) for k in range(3)]
        if not (stack[0] in MASONRY or stack[0].endswith(("_slab", "_wall", "_trapdoor", "campfire"))):
            continue  # chimneys may wear a slab / wall / campfire cap
        body = stack[1:] if stack[0] not in MASONRY else stack[:2]
        if all(b in MASONRY for b in body):
            return True
    return False


# ---------------------------------------------------------------- request writers
_ADJ = ["cosy", "nice", "charming", "simple", "pretty", "sturdy", "small-ish", "lovely", "neat", ""]
_STOREY_WORD = {1: "single-storey", 2: "two-storey", 3: "three-storey"}


def fix_articles(s):
    """'a oak canopy' -> 'an oak canopy' (feature phrases come from generator captions)."""
    return re.sub(r"\b([Aa]) (?=[aeioAEIO])", lambda m: m.group(1) + "n ", s)


def _cap(s):
    s = fix_articles(s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.?!])", r"\1", s)
    return s[:1].upper() + s[1:]


def _article(word):
    return "an" if re.match(r"[aeiou]", word, re.I) else "a"


def house_request(blocks, spec, rng):
    """-> (text, props) for a gen3 house."""
    style = spec.get("style", "house")
    if not re.search(r"(house|cabin|cottage|treehouse|farmhouse|turret)", style):
        style = style + " house"
    storeys = int(spec.get("storeys") or spec.get("floors") or 1)
    wall = (spec.get("dominant_materials") or [None])[0]
    wall_b = wall.replace(" ", "_") if wall else None
    roof_mats = spec.get("roof_materials") or []
    roof_m = roof_mats[0] if roof_mats else None
    roof_shape = spec.get("roof_shape", "")
    feats = [f for f in (spec.get("features") or []) if f]
    size = size_word(blocks)
    adj = rng.choice(_ADJ)
    props = {"kind": "house", "size": size.replace("-sized", ""), "parts": {"door"}, "materials": [], "storeys": None}
    bits = []
    use_storey = rng.random() < 0.5
    if use_storey:
        props["storeys"] = storeys
    use_wall = wall_b and rng.random() < 0.55
    if use_wall:
        props["materials"].append(wall_b)
    use_roof = roof_m and rng.random() < 0.5 and "flat" not in roof_shape
    if use_roof:
        props["roof_material"] = roof_m.replace(" ", "_")
        props["parts"].add("roof")
    nf = rng.choice([0, 1, 1, 2])
    chosen = _verified_features(blocks, feats, nf, rng)
    for f in chosen:
        props["parts"] |= _parts_from_text(f)
    noun = style
    pre = " ".join(w for w in [adj if rng.random() < 0.6 else "",
                               size if rng.random() < 0.5 else "",
                               _STOREY_WORD.get(storeys, f"{storeys}-storey") if use_storey else ""] if w)
    if not (size in pre):
        props["size"] = None
    head = f"{pre} {noun}".strip()
    head = f"{_article(head)} {head}"
    if use_wall:
        bits.append(f"walls of {wall}")
    if use_roof:
        bits.append(rng.choice([f"a {roof_shape.replace(' roof', '')} {roof_m} roof",
                                f"a roof of {roof_m}", f"a {roof_m} roof"]))
    elif "flat" in roof_shape and rng.random() < 0.4:
        bits.append("a flat roof")
        props["flat_roof"] = True
    bits += [f.rstrip(".") for f in chosen]
    tmpl = rng.choice([
        "Build {head}{with}.", "Build me {head}{with}.", "I'd like {head}{with}.", "Can you build {head}{with}?",
        "Design {head}{with}.", "Make {head}{with}.", "{Head}{with}, please.", "Put together {head}{with}.",
    ])
    with_txt = ""
    if bits:
        with_txt = " with " + (", ".join(bits[:-1]) + " and " + bits[-1] if len(bits) > 1 else bits[0])
    text = tmpl.replace("{head}", head).replace("{Head}", head[:1].upper() + head[1:]).replace("{with}", with_txt)
    props["parts"] = sorted(props["parts"])
    return _cap(text), props


def _verified_features(blocks, feats, n, rng):
    """Pick up to n feature phrases whose checkable parts are really in the build
    (generator captions are mostly right, but a request must never promise what is missing)."""
    q = quality.assess(blocks)
    ok = [f for f in feats if all(has_part(blocks, p, q) for p in _parts_from_text(f))]
    return rng.sample(ok, min(n, len(ok)))


def thing_request(blocks, spec, rng, label=None):
    """-> (text, props) for a synth-probe/things build. `label` = things._clean_label(kind, style)[0]."""
    kind = str(spec.get("kind", "structure"))
    label = label or spec.get("label") or _thing_label(spec)
    feats = [f for f in (spec.get("features") or []) if f]
    size = size_word(blocks)
    mats = main_materials(blocks, 2)
    props = {"kind": kind, "size": None, "parts": set(), "materials": [], "storeys": None}
    bits = []
    if rng.random() < 0.35:
        props["size"] = size.replace("-sized", "")
        label_full = f"{size} {label}"
    else:
        label_full = label
    if mats and rng.random() < 0.4:
        props["materials"].append(mats[0])
        bits.append(f"mostly {nice(mats[0])}")
    nf = rng.choice([0, 1, 1, 2])
    chosen = _verified_features(blocks, feats, nf, rng)
    for f in chosen:
        props["parts"] |= _parts_from_text(f)
    bits += [f.rstrip(".") for f in chosen]
    head = f"{_article(label_full)} {label_full}"
    with_txt = ""
    if bits:
        lead = " that is " if bits[0].startswith("mostly") else " with "
        rest = bits[1:] if bits[0].startswith("mostly") else bits
        if bits[0].startswith("mostly"):
            with_txt = lead + bits[0] + ((" with " + " and ".join(rest)) if rest else "")
        else:
            with_txt = lead + (", ".join(rest[:-1]) + " and " + rest[-1] if len(rest) > 1 else rest[0])
    tmpl = rng.choice(["Build {head}{with}.", "Build me {head}{with}.", "I want {head}{with}.",
                       "Can you make {head}{with}?", "Design {head}{with}.", "Make {head}{with}.",
                       "{Head}{with}, please."])
    text = tmpl.replace("{head}", head).replace("{Head}", head[:1].upper() + head[1:]).replace("{with}", with_txt)
    props["parts"] = sorted(props["parts"])
    return _cap(text), props


def _thing_label(spec):
    style = str(spec.get("style", "")).replace("_", " ").strip()
    kind = str(spec.get("kind", "")).replace("_", " ")
    if not style:
        return kind
    if kind and kind not in style:
        return f"{style} {kind}"
    return style


# ---------------------------------------------------------------- checks
def _footprint_ok(blocks, size):
    xs, _, zs = zip(*blocks)
    area = (max(xs) - min(xs) + 1) * (max(zs) - min(zs) + 1)
    return {"small": area <= 140, "medium": 50 <= area <= 320, "large": area >= 130}.get(size, True)


def check(blocks, props):
    """-> dict: per-check booleans, `props_frac` (share of asked-for things present),
    `quality` (quality.assess score) and the raw assessment."""
    q = quality.assess(blocks)
    checks = {}
    if props.get("size"):
        checks["size"] = _footprint_ok(blocks, props["size"])
    counts = collections.Counter(_base(s) for s in blocks.values())
    top = [b for b, _ in counts.most_common(6)]
    for m in props.get("materials") or []:
        checks[f"material:{m}"] = m in top or counts.get(m, 0) >= 0.08 * len(blocks)
    if props.get("roof_material"):
        checks["roof_material"] = props["roof_material"] in _top_names(blocks)
    if props.get("storeys"):
        ys = [p[1] for p in blocks]
        H = max(ys) - min(ys) + 1
        lo = {1: 3, 2: 7, 3: 10}.get(props["storeys"], 4 * props["storeys"] - 1)
        hi = 4 * props["storeys"] + 12  # roofs, turrets and chimneys add height
        checks["storeys"] = lo <= H <= hi
    if props.get("flat_roof"):
        checks["flat_roof"] = not any(b.endswith("_stairs") for b in _top_names(blocks))
    for part in props.get("parts") or []:
        checks[f"part:{part}"] = has_part(blocks, part, q)
    checks["not_floating"] = q["floating"] <= 0.02
    frac = sum(checks.values()) / len(checks) if checks else 1.0
    return {"checks": checks, "props_frac": round(frac, 4), "quality": q["score"],
            "flat_walls": q["flat_walls"], "overhang": q["overhang"], "types": q["types"],
            "floating": q["floating"], "junk": q["junk"]}


# ---------------------------------------------------------------- hand-written open prompts (eval only)
OPEN_PROMPTS = [
    ("Build a cosy cottage with a chimney.", {"kind": "house", "parts": ["door", "windows", "roof", "chimney"]}),
    ("Build me a small oak cabin in the woods.", {"kind": "house", "size": "small", "materials": ["oak_planks"], "parts": ["door", "roof"]}),
    ("Make a stone watchtower.", {"kind": "tower", "materials": ["stone_bricks"], "parts": []}),
    ("I want a little fountain for a town square.", {"kind": "fountain", "size": "small", "parts": ["water"]}),
    ("Build a windmill with white sails.", {"kind": "windmill", "parts": ["sails"]}),
    ("Can you make a lighthouse on a rocky island?", {"kind": "lighthouse", "parts": ["light", "water"]}),
    ("Build a wooden bridge over a stream.", {"kind": "bridge", "parts": ["water", "railing"]}),
    ("A small sailing boat, please.", {"kind": "boat", "size": "small", "parts": ["water", "sails"]}),
    ("Build a two-storey brick house with glass windows.", {"kind": "house", "storeys": 2, "materials": ["bricks"], "parts": ["door", "windows"]}),
    ("Design a modern white house with a flat roof.", {"kind": "house", "materials": ["white_concrete"], "flat_roof": True, "parts": ["door", "windows"]}),
    ("Make a market stall with a striped canopy.", {"kind": "stall", "parts": ["banner"]}),
    ("Build a village well.", {"kind": "well", "parts": ["water"]}),
    ("I'd like a glass greenhouse full of crops.", {"kind": "greenhouse", "parts": ["windows", "crops"]}),
    ("Build a castle gatehouse with two towers.", {"kind": "gatehouse", "parts": []}),
    ("Make a garden gazebo with a lantern inside.", {"kind": "gazebo", "parts": ["roof", "light"]}),
    ("Build a desert house out of sandstone.", {"kind": "house", "materials": ["sandstone"], "parts": ["door"]}),
    ("A Japanese-style house with a dark roof.", {"kind": "house", "parts": ["door", "roof"]}),
    ("Build a big oak tree.", {"kind": "tree", "parts": ["tree"]}),
    ("Make a campfire with some seats around it.", {"kind": "campfire", "parts": ["light", "seat"]}),
    ("Build a ruined stone temple.", {"kind": "ruin", "parts": []}),
    ("Build a farmhouse with a fenced yard.", {"kind": "house", "parts": ["door", "railing"]}),
    ("Make a pirate ship with two masts.", {"kind": "ship", "parts": ["sails", "water"]}),
    ("Build a small wooden dock on a lake.", {"kind": "dock", "size": "small", "parts": ["water"]}),
    ("Build a medieval house with a timber frame and a steep roof.", {"kind": "house", "parts": ["door", "roof"]}),
    ("Make a tall spruce log cabin.", {"kind": "house", "materials": ["spruce_log"], "parts": ["door"]}),
    ("Build a garden with flowers and a path.", {"kind": "garden", "parts": ["flowers"]}),
    ("Build a statue on a stone pedestal.", {"kind": "statue", "parts": []}),
    ("Make a street lamp.", {"kind": "lamp", "parts": ["light"]}),
    ("Build a fantasy house with a turret.", {"kind": "house", "parts": ["door", "roof"]}),
    ("Build a stone wall with a gate in it.", {"kind": "wall", "parts": ["gate"]}),
]
