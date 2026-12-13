"""Builds for mc-probe.

load_vox()   real player builds from VoxHouse3D (benchmark test builds come from TEST_WORLDS only).
generate()   parametric generator (houses, towers) with descriptions that are accurate by
             construction and varied in wording; emits training rows later. Seeds >= TEST_SEED0
             are reserved for the text -> build benchmark and refused for training.
check()      checkable properties for text -> build scoring (no single right answer).
"""
import json, os, random
import numpy as np
import mc


class B:
    """Tiny build helper. Coordinates: x right, y up, z front->back; z = 0 is the front."""

    def __init__(self):
        self.b = {}

    def fill(self, s, x1, y1, z1, x2, y2, z2):
        for x in range(min(x1, x2), max(x1, x2) + 1):
            for y in range(min(y1, y2), max(y1, y2) + 1):
                for z in range(min(z1, z2), max(z1, z2) + 1):
                    if s is None: self.b.pop((x, y, z), None)
                    else: self.b[(x, y, z)] = s
        return self

    def set(self, s, *pts):
        for i in range(0, len(pts), 3):
            self.fill(s, *pts[i:i + 3], *pts[i:i + 3])
        return self

    def walls(self, s, x1, y1, z1, x2, y2, z2):
        self.fill(s, x1, y1, z1, x2, y2, z1).fill(s, x1, y1, z2, x2, y2, z2)
        return self.fill(s, x1, y1, z1, x1, y2, z2).fill(s, x2, y1, z1, x2, y2, z2)

    def door(self, s, x, y, z):
        return self.fill(s, x, y, z, x, y + 1, z)

    def gable(self, stair, x1, x2, z1, z2, y, along="x", fill=None, ridge=None, oh=0):
        """Gable roof over walls spanning x1..x2, z1..z2 whose top is y-1. along = ridge direction.
        fill: block for the triangular gable ends; ridge: block for an odd-width ridge; oh: overhang."""
        if along == "x":
            a1, a2, b1, b2, f, k = z1 - oh, z2 + oh, x1 - oh, x2 + oh, "front", "back"
        else:
            a1, a2, b1, b2, f, k = x1 - oh, x2 + oh, z1 - oh, z2 + oh, "left", "right"
        i = 0
        while a1 + i <= a2 - i:
            yy = y + i
            lo, hi = a1 + i, a2 - i
            for c in range(b1, b2 + 1):
                P = (lambda a: (c, yy, a)) if along == "x" else (lambda a: (a, yy, c))
                if lo == hi:
                    self.set(ridge or stair.split(":")[0].replace("stairs", "slab"), *P(lo))
                else:
                    self.set(f"{stair}:{f}", *P(lo)); self.set(f"{stair}:{k}", *P(hi))
            if fill:  # gable ends between the two slopes
                lo_w, hi_w = (z1, z2) if along == "x" else (x1, x2)
                for e in ((x1, x2) if along == "x" else (z1, z2)):
                    for a in range(max(lo + 1, lo_w), min(hi - 1, hi_w) + 1):
                        self.set(fill, *((e, yy, a) if along == "x" else (a, yy, e)))
            i += 1
        return self


def _house(walls="oak_planks", base="cobblestone", corner="oak_log", w=7, d=5, h=3, x0=0, z0=0,
           roof="spruce_stairs", door="oak_door"):
    b = B()
    x1, x2, z1, z2 = x0, x0 + w - 1, z0, z0 + d - 1
    b.fill(base, x1, 0, z1, x2, 0, z2)
    b.walls(walls, x1, 1, z1, x2, h, z2)
    if corner:
        for x in (x1, x2):
            for z in (z1, z2):
                b.fill(corner, x, 1, z, x, h, z)
    b.door(f"{door}:front", (x1 + x2) // 2, 1, z1)
    return b, (x1, x2, z1, z2)


# ---------------------------------------------------------------- VoxHouse3D (real player builds)
# https://huggingface.co/datasets/jenkai-lin/VoxHouse3D  CC BY-NC 4.0. Files live in .voxhouse/ (gitignored).
VOX = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".voxhouse")
TEST_WORLDS = {"w14", "w25"}  # held out by world: never use these worlds for training
RENAME = {"grass": "short_grass", "grass_path": "dirt_path", "chain": "iron_chain", "sign": "oak_sign", "wall_sign": "oak_wall_sign"}
TERRAIN = set("""grass_block dirt coarse_dirt podzol mycelium rooted_dirt mud bedrock water lava short_grass tall_grass
fern large_fern snow sand red_sand gravel clay seagrass tall_seagrass kelp kelp_plant dirt_path farmland dandelion poppy
azure_bluet oxeye_daisy cornflower allium blue_orchid lily_of_the_valley red_tulip orange_tulip white_tulip pink_tulip
sunflower lilac rose_bush peony dead_bush sugar_cane bubble_column""".split())
INV = {"south": "front", "north": "back", "east": "right", "west": "left"}
OPPD = {"north": "south", "south": "north", "east": "west", "west": "east"}
ROT = {"front": "right", "right": "back", "back": "left", "left": "front", "x": "z", "z": "x"}


def convert(state):
    """Modern block-state string -> our spec, or None if it has no geometry / no equivalent."""
    name, _, rest = state.removeprefix("minecraft:").partition("[")
    props = dict(kv.split("=") for kv in rest.rstrip("]").split(",") if "=" in kv)
    name = RENAME.get(name, name)
    V = mc.vocab()
    walls_inv = {v: k for k, v in V["__walls__"].items()}
    b = walls_inv.get(name, name)
    if b not in V or b == "__walls__":
        return None
    opts, f = [], props.get("facing")
    if f in INV and "front" in V[b]:
        opts.append(INV[OPPD[f]] if mc.kind(b) in ("stairs", "door") else INV[f])
    if props.get("axis") in ("x", "z"): opts.append(props["axis"])
    if props.get("half") == "top" and "top" in V[b]: opts.append("top")
    if props.get("type") in ("top", "double") and props["type"] in V[b]: opts.append(props["type"])
    if props.get("open") == "true" and "open" in V[b]: opts.append("open")
    if props.get("hanging") == "true" and "hanging" in V[b]: opts.append("hanging")
    try:
        return mc._canon(b, opts, 0)
    except mc.BuildError:
        return b


def rotate(blocks, k):
    """Turn a build k quarter-turns so that its front becomes its right side each turn."""
    for _ in range(k % 4):
        zmax = max(p[2] for p in blocks)
        blocks = {(zmax - z, y, x): ":".join([s.split(":")[0]] + [ROT.get(o, o) for o in s.split(":")[1:]])
                  for (x, y, z), s in blocks.items()}
    return blocks


def crop(blocks):
    xs, ys, zs = zip(*blocks)
    mx, my, mz = min(xs), min(ys), min(zs)  # once, not per block
    return {(x - mx, y - my, z - mz): s for (x, y, z), s in blocks.items()}


def load_vox(public_id):
    """Load a VoxHouse3D build -> (blocks, info). Strips terrain connected to the bottom layer,
    drops blocks without geometry (chests, water, banners...), keeps the main structure,
    turns it so the main door faces the front, and crops it."""
    d = np.load(os.path.join(VOX, "geometry", public_id + ".npz"))
    vocab, bs = d["vocab"], d["blockstates"]
    names = [str(v).removeprefix("minecraft:").split("[")[0] for v in vocab]
    X, Y, Z = bs.shape
    terrain = np.vectorize(lambda i: RENAME.get(names[i], names[i]) in TERRAIN)(bs) & (bs > 0)
    # flood from the bottom layer through terrain cells
    reach = np.zeros_like(terrain); reach[:, 0, :] = terrain[:, 0, :]
    while True:
        grow = reach.copy()
        grow[1:] |= reach[:-1]; grow[:-1] |= reach[1:]; grow[:, 1:] |= reach[:, :-1]
        grow[:, :-1] |= reach[:, 1:]; grow[:, :, 1:] |= reach[:, :, :-1]; grow[:, :, :-1] |= reach[:, :, 1:]
        grow &= terrain
        if (grow == reach).all(): break
        reach = grow
    conv = [None] + [convert(str(v)) for v in vocab[1:]]
    blocks, dropped = {}, {}
    for x, y, z in zip(*np.nonzero((bs > 0) & ~reach)):
        s = conv[bs[x, y, z]]
        if s is None:
            dropped[names[bs[x, y, z]]] = dropped.get(names[bs[x, y, z]], 0) + 1
        else:
            blocks[(int(x), int(y), int(Z - 1 - z))] = s  # world z (south) -> build z (front->back)
    if not blocks:
        return {}, {"dropped": dropped, "kept": 0}
    # keep the biggest 26-connected part plus any part at least 10% of its size
    left, parts = set(blocks), []
    while left:
        stack = [left.pop()]; part = set(stack)
        while stack:
            x, y, z = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        q = (x + dx, y + dy, z + dz)
                        if q in left:
                            left.remove(q); part.add(q); stack.append(q)
        parts.append(part)
    big = max(map(len, parts))
    keep = set().union(*[p for p in parts if len(p) >= 0.1 * big])
    removed = len(blocks) - len(keep)
    blocks = {p: s for p, s in blocks.items() if p in keep}
    doors = [(p[1], s.split(":")[1]) for p, s in blocks.items() if mc.kind(s) == "door" and len(s.split(":")) > 1]
    k = 0
    if doors:
        d0 = min(doors)[1]
        k = (4 - ["front", "right", "back", "left"].index(d0)) % 4
    blocks = crop(rotate(blocks, k))
    return blocks, {"dropped": dropped, "detached_removed": removed, "kept": len(blocks), "turns": k}


def vox_meta():
    return {r["public_id"]: r for r in map(json.loads, open(os.path.join(VOX, "metadata", "builds.jsonl")))}


# ---------------------------------------------------------------- generator + descriptions

TEST_SEED0 = 900_000  # seeds >= this are the text-benchmark test set
WALLS = ["oak_planks", "spruce_planks", "birch_planks", "cobblestone", "stone_bricks", "bricks", "sandstone", "white_terracotta", "mud_bricks"]
BASES = ["cobblestone", "stone_bricks", "smooth_stone", "polished_andesite", "mossy_cobblestone"]
ROOFS = ["oak_stairs", "spruce_stairs", "dark_oak_stairs", "stone_brick_stairs", "brick_stairs", "cobblestone_stairs"]
FLATS = ["oak_slab", "spruce_slab", "smooth_stone_slab", "stone_brick_slab"]
CORNERS = [None, None, "oak_log", "spruce_log", "dark_oak_log", "stripped_oak_log"]
NUM = "zero one two three four five six seven eight nine ten eleven twelve".split()


def nice(block):
    return block.replace("_", " ")


def generate(seed, split="train"):
    """-> (blocks, description, props). split='train' refuses reserved test seeds."""
    if (split == "train") != (seed < TEST_SEED0):
        raise ValueError(f"seed {seed} is reserved for the {'test' if seed >= TEST_SEED0 else 'train'} split")
    r = random.Random(seed)
    if r.random() < 0.25:
        return _tower(r)
    return _gen_house(r)


def _gen_house(r):
    w, d = r.randint(5, 11), r.randint(5, 9)
    floors = 1 if r.random() < 0.7 or w < 6 else 2
    walls, base = r.choice(WALLS), r.choice(BASES)
    corner = r.choice(CORNERS) if walls not in ("cobblestone", "stone_bricks") else None
    gable = r.random() < 0.7
    roof = r.choice(ROOFS) if gable else r.choice(FLATS)
    door = r.choice(["oak_door", "spruce_door"])
    chimney = gable and r.random() < 0.4
    chim_mat = r.choice(["bricks", "cobblestone"])
    wh = 3 * floors + (floors - 1)  # wall height incl. floor band
    b, (x1, x2, z1, z2) = _house(walls, base, corner, w, d, wh, 0, 0, roof, door)
    if floors == 2:
        b.walls(corner or base, x1, 4, z1, x2, 4, z2)
    # windows: pick slots on the four walls at y=2 (and y=6 for the second floor)
    slots = [(x, 0) for x in range(x1 + 1, x2) if abs(x - (x1 + x2) // 2) > 1] + \
            [(x, z2) for x in range(x1 + 1, x2, 2)] + [(x1, z) for z in range(z1 + 2, z2 - 1, 2)] + \
            [(x2, z) for z in range(z1 + 2, z2 - 1, 2)]
    ys = [2] if floors == 1 else [2, 6]
    nwin = min(len(slots) * len(ys), r.randint(2, 6))
    picks = r.sample([(x, y, z) for (x, z) in slots for y in ys], nwin)
    # keep windows from touching each other so each pane is one window
    chosen = []
    for p in picks:
        if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) + abs(p[2] - q[2]) > 1 for q in chosen):
            chosen.append(p)
    for p in chosen:
        b.set("glass_pane", *p)
    top = wh + 1
    if gable:
        along = "x" if w >= d else "z"
        fillm = walls
        b.gable(roof, x1, x2, z1, z2, top, along, fill=fillm)
        roof_top = max(y for (_, y, _) in b.b)
    else:
        b.fill(roof, x1, top, z1, x2, top, z2)
        roof_top = top
    if chimney:
        cx = x2 - 1 if w > 5 else x2
        b.fill(chim_mat, cx, 1, z2 + 1, cx, roof_top + 1, z2 + 1)
    blocks = b.b
    xs, ys_, zs = zip(*blocks)
    props = {"family": "house", "width": w, "depth": d, "floors": floors, "walls": walls, "base": base,
             "corner": corner, "roof": "gable" if gable else "flat", "roof_block": roof, "door": door,
             "doors": 1, "windows": len(chosen), "chimney": chim_mat if chimney else None,
             "height": max(ys_) + 1}
    return blocks, describe(props, r), props


def _tower(r):
    w = r.choice([3, 5, 5, 7])
    h = r.randint(6, 12)
    mat = r.choice(["cobblestone", "stone_bricks", "bricks", "sandstone", "mossy_stone_bricks"])
    cren = r.random() < 0.6
    b = B().walls(mat, 0, 0, 0, w - 1, h - 1, w - 1)
    door = r.choice(["oak_door", "spruce_door"])
    b.door(f"{door}:front", w // 2, 0, 0)
    n = 0
    for y in range(3, h - 1, 3):
        for p in ((w // 2, y, w - 1), (0, y, w // 2), (w - 1, y, w // 2)):
            if r.random() < 0.6:
                b.set("glass_pane", *p); n += 1
    if cren:
        for x in range(w):
            for z in range(w):
                if (x in (0, w - 1) or z in (0, w - 1)) and (x + z) % 2 == 0:
                    b.set(mat, x, h, z)
    props = {"family": "tower", "width": w, "depth": w, "height": h + (1 if cren else 0), "walls": mat,
             "crenellations": cren, "doors": 1, "door": door, "windows": n}
    return b.b, describe(props, r), props


def _n(r, k):
    return NUM[k] if k < len(NUM) and r.random() < 0.6 else str(k)


def describe(p, r):
    """Accurate-by-construction description with varied wording."""
    if p["family"] == "tower":
        opener = r.choice(["A square {m} tower", "A {h}-block-tall tower of {m}", "Build a lookout tower out of {m}",
                           "Tall {m} tower", "A hollow {m} tower"])
        bits = [opener.format(m=nice(p["walls"]), h=p["height"]),
                r.choice(["{w} by {w} blocks at the base", "with a {w}x{w} footprint", "{w} blocks on each side"]).format(w=p["width"]),
                r.choice(["about {h} blocks high", "roughly {h} blocks tall", "{h} blocks in height"]).format(h=p["height"])]
        extra = [r.choice(["an {d} at the front", "one {d} in the front wall", "a single {d} facing front"]).format(d=nice(p["door"])),
                 (r.choice(["{n} glass-pane windows", "{n} small windows of glass panes", "glass pane windows ({n} in total)"]).format(n=_n(r, p["windows"]))
                  if p["windows"] else r.choice(["no windows", "no windows at all"]))]
        extra.append(r.choice(["crenellations on top", "a crenellated top", "battlements around the top edge"]) if p["crenellations"]
                     else r.choice(["a flat open top", "no battlements"]))
        r.shuffle(extra)
        return f"{bits[0]}, {bits[1]}, {bits[2]}, with " + ", ".join(extra[:-1]) + " and " + extra[-1] + "."
    size = r.choice(["{w} blocks wide and {d} deep", "{w} wide by {d} deep", "with a {w}x{d} footprint (width x depth)",
                     "{w} blocks across the front and {d} blocks front to back"]).format(w=p["width"], d=p["depth"])
    kindw = r.choice(["house", "cottage", "small house", "home"]) if p["floors"] == 1 else r.choice(["two-storey house", "two-floor house", "house with two floors"])
    opener = r.choice([f"A {kindw}, {size}.", f"Build a {kindw} {size}.", f"{kindw.capitalize()} {size}."])
    s = []
    s.append(r.choice(["Walls of {w}", "The walls are {w}", "{W} walls"]).format(w=nice(p["walls"]), W=nice(p["walls"]).capitalize()) +
             r.choice([" on a {b} foundation.", " standing on a {b} base.", " over a floor of {b}."]).format(b=nice(p["base"])))
    if p["corner"]:
        s.append(r.choice(["{c} pillars at the corners.", "Corner posts are {c}.", "Each corner has a {c} column."]).format(c=nice(p["corner"])))
    if p["roof"] == "gable":
        s.append(r.choice(["A gable roof of {r}.", "The roof is a pitched {r} roof.", "Pitched roof made of {r}."]).format(r=nice(p["roof_block"])))
    else:
        s.append(r.choice(["A flat roof of {r}.", "The roof is flat, made of {r}.", "Flat {r} roof."]).format(r=nice(p["roof_block"])))
    s.append(r.choice(["One {d} in the middle of the front wall.", "The entrance is a {d} at the front.", "A single {d} at the front."]).format(d=nice(p["door"])))
    s.append(r.choice(["It has {n} glass pane windows.", "{N} windows made of glass panes.", "There are {n} windows (glass panes)."]).format(
        n=_n(r, p["windows"]), N=_n(r, p["windows"]).capitalize()))
    if p["chimney"]:
        s.append(r.choice(["A {c} chimney at the back rises above the roof.", "There is a {c} chimney behind the house, taller than the roof.",
                           "Add a {c} chimney on the back side."]).format(c=nice(p["chimney"])))
    first, rest = s[0], s[1:]
    r.shuffle(rest)
    return " ".join([opener, first] + rest)


# ---------------------------------------------------------------- checkable properties (text -> build)

def _components(cells):
    cells, comps = set(cells), 0
    while cells:
        stack = [cells.pop()]; comps += 1
        while stack:
            x, y, z = stack.pop()
            for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                q = (x + d[0], y + d[1], z + d[2])
                if q in cells:
                    cells.remove(q); stack.append(q)
    return comps


def check_props(blocks, p):
    """Checkable properties of a text -> build answer: {check: bool}. Many builds satisfy one
    description, so there is no single-answer IoU here."""
    xs, ys, zs = zip(*blocks)
    bases = [mc.base(s) for s in blocks.values()]
    count = lambda b: sum(x == b for x in bases)
    w, h, d = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, max(zs) - min(zs) + 1
    c = {"width±2": abs(w - p["size"][0]) <= 2, "height±2": abs(h - p["size"][1]) <= 2, "depth±2": abs(d - p["size"][2]) <= 2}
    for b, k in p["materials"].items():
        c[f"has {b}"] = count(b) >= k
    c["doors"] = sum(1 for (x, y, z), s in blocks.items() if mc.kind(s) == "door" and blocks.get((x, y - 1, z)) != s) == p["doors"]
    if p.get("windows") is not None:
        glass = [q for q, s in blocks.items() if "glass" in mc.base(s)]
        c["windows±1"] = abs(_components(glass) - p["windows"]) <= 1
    if p.get("roof") == "pitched":
        facings = {o for s in blocks.values() if mc.kind(s) == "stairs" for o in s.split(":")[1:] if o in mc.DIRS}
        c["pitched roof"] = {"front", "back"} <= facings or {"left", "right"} <= facings
    if p.get("roof") == "flat":  # top layer is flat: slabs or full blocks, no stairs up there
        top = [s for q, s in blocks.items() if q[1] == max(ys)]
        c["flat roof"] = not any(mc.kind(s) == "stairs" for s in top)
    cells, y0 = set(blocks), min(ys)  # every block joined to the ground layer (diagonals count)
    seen = {q for q in cells if q[1] == y0}; stack = list(seen)
    nbrs = [(a, b, e) for a in (-1, 0, 1) for b in (-1, 0, 1) for e in (-1, 0, 1) if (a, b, e) != (0, 0, 0)]
    while stack:
        x, y, z = stack.pop()
        for dd in nbrs:
            q = (x + dd[0], y + dd[1], z + dd[2])
            if q in cells and q not in seen:
                seen.add(q); stack.append(q)
    c["no floating"] = len(seen) == len(cells)
    return c


def box_from_props(p):
    """Text baseline: a solid box of the described size in the first named material."""
    w, h, d = p["size"]
    m = mc._canon(next(iter(p["materials"])), [], 0)
    return {(x, y, z): m for x in range(w) for y in range(h) for z in range(d)}


# 10 text -> build tests: real houses from the test worlds, described by hand from their block
# data and renders. size = (width x, height y, depth z) of the converted, cropped build.
TEXT_TESTS = {
    "w14-3c53266c": ("A one-storey house about 15 blocks wide, 12 deep and 9 tall. Spruce plank walls with cobblestone "
                     "corner pillars and a cobblestone footing, a flat roof of spruce slabs that overhangs the walls, "
                     "with a thin layer of snow on top. Two spruce doors, the front one reached by cobblestone steps, "
                     "and big glass-pane windows: six window groups around the house.",
                     {"size": (15, 9, 12), "materials": {"spruce_planks": 20, "cobblestone": 20, "spruce_slab": 20},
                      "doors": 2, "windows": 6, "roof": "flat"}),
    "w14-842c6907": ("A timber-framed spruce house about 15 wide, 12 deep and 11 tall. Spruce log posts and beams with "
                     "cobblestone filling the lower walls, a layered roof built from many overlapping spruce slab "
                     "eaves, spruce fence railings, stone brick stairs as steps and trim, and lots of torches. "
                     "One door and no glass windows.",
                     {"size": (15, 11, 12), "materials": {"spruce_slab": 30, "spruce_log": 20, "cobblestone": 10, "spruce_fence": 5},
                      "doors": 1, "windows": 0}),
    "w14-d4b9a051": ("A long house about 15 wide, 14 deep and 11 tall under one big steep gable roof of dark oak stairs, "
                     "with dark oak slabs along the ridge and stone brick stairs edging the roof. Oak plank walls on a "
                     "cobblestone base, spruce log posts, open doorways (no door blocks) and no glass.",
                     {"size": (15, 11, 14), "materials": {"dark_oak_stairs": 20, "oak_planks": 20, "stone_brick_stairs": 10, "cobblestone": 10},
                      "doors": 0, "windows": 0, "roof": "pitched"}),
    "w14-d13fae35": ("A modern two-level house about 15 wide, 10 deep and 8 tall. The upper floor is a white concrete box "
                     "that overhangs a ground floor of polished andesite; black stained glass windows, a roof terrace "
                     "with a black glass-pane railing, low oak-leaf hedges around the base and two dark oak doors. Flat roof.",
                     {"size": (15, 8, 10), "materials": {"white_concrete": 40, "polished_andesite": 20, "oak_leaves": 5},
                      "doors": 2, "windows": 6, "roof": "flat"}),
    "w25-6149179e": ("A cottage about 12 wide, 12 deep and 8 tall with a large oak-stair roof that slopes down on every side "
                     "and comes low over the walls. Oak plank walls with oak log corners on a stone and cobblestone base, "
                     "a long band of glass windows along the front, lanterns by the entrance, and an open doorway "
                     "with no door block.",
                     {"size": (12, 8, 12), "materials": {"oak_stairs": 30, "oak_planks": 30, "stone": 10, "oak_log": 5},
                      "doors": 0, "windows": 4, "roof": "pitched"}),
    "w25-d3039da0": ("A cobblestone cottage about 13 wide, 13 deep and 9 tall with spruce log corners and a jungle-wood "
                     "roof: jungle stairs on the slopes and jungle and spruce slabs, with eaves that flare out at the "
                     "corners. Four glass-pane windows and three doors.",
                     {"size": (13, 9, 13), "materials": {"cobblestone": 30, "jungle_stairs": 10, "jungle_slab": 20, "spruce_log": 5},
                      "doors": 3, "windows": 4, "roof": "pitched"}),
    "w25-3055e3f1": ("A plain box house about 13 wide, 11 deep and 7 tall: oak plank walls, thick spruce log posts at the "
                     "corners, a flat spruce plank roof set slightly inside the walls, and small window openings barred "
                     "with spruce fences instead of glass. No door block.",
                     {"size": (13, 7, 11), "materials": {"oak_planks": 50, "spruce_planks": 20, "spruce_log": 8, "spruce_fence": 4},
                      "doors": 0, "windows": 0, "roof": "flat"}),
    "w25-f7b44cd2": ("A glass pavilion about 12 wide, 9 deep and 6 tall: oak log pillars at the corners and along the "
                     "sides, walls made of glass panes between them, a flat roof of smooth stone slabs, a ring of stone "
                     "brick stairs around the base and torches on the pillars. No door.",
                     {"size": (12, 6, 9), "materials": {"glass_pane": 20, "oak_log": 8, "smooth_stone_slab": 30, "stone_brick_stairs": 10},
                      "doors": 0, "windows": 6, "roof": "flat"}),
    "w14-5a8df732": ("A modern white concrete house about 12 wide, 13 deep and 7 tall: a closed white box at the back and "
                     "an open frame at the front with a band of glass windows, dark oak plank floors, a few oak-leaf "
                     "bushes, stone slab steps and one door. Flat roof.",
                     {"size": (12, 7, 13), "materials": {"white_concrete": 50, "dark_oak_planks": 20, "glass": 5},
                      "doors": 1, "windows": 5, "roof": "flat"}),
    "w25-45c668b2": ("A small, tall wooden hut about 9 wide, 8 deep and 10 tall. Its steep roof of spruce stairs comes down "
                     "on all sides almost to the ground, with a few hay bales on the peak. Oak log frame, spruce plank "
                     "walls, two spruce doors and lanterns; no glass.",
                     {"size": (9, 10, 8), "materials": {"spruce_stairs": 30, "oak_log": 8, "hay_block": 4, "spruce_planks": 10},
                      "doors": 2, "windows": 0, "roof": "pitched"}),
}


def auto_describe(blocks, r):
    """Three differently worded, factual descriptions computed from the block data (for training-world builds)."""
    import collections
    xs, ys, zs = zip(*blocks)
    w, h, d = max(xs) + 1, max(ys) + 1, max(zs) + 1
    cnt = collections.Counter(mc.base(s) for s in blocks.values())
    full = [b for b, _ in cnt.most_common() if mc.kind(b) == "block" and "glass" not in b and b not in ("torch", "lantern")][:2]
    roof = [b for b, _ in cnt.most_common() if mc.kind(b) in ("stairs", "slab")][:1]
    doors = sum(1 for (x, y, z), s in blocks.items() if mc.kind(s) == "door" and blocks.get((x, y - 1, z)) != s)
    wins = _components([q for q, s in blocks.items() if "glass" in mc.base(s)])
    mats = " and ".join(nice(m) for m in full)
    roofs = f"{nice(roof[0])}" if roof else "flat blocks"
    dd = {0: "no door", 1: "one door"}.get(doors, f"{doors} doors")
    ww = "no glass windows" if not wins else (f"{wins} glass windows" if wins > 1 else "one glass window")
    return [
        f"A house about {w} blocks wide, {d} deep and {h} tall, built mostly from {mats}, with a roof of {roofs}, {dd} and {ww}.",
        f"{mats.capitalize()} house, {w}x{d} footprint, {h} blocks high. Roof: {roofs}. It has {dd} and {ww}.",
        f"Build a {h}-block-tall home on a {w} by {d} plot using {mats}; top it with {roofs} and give it {dd} and {ww}.",
    ]
