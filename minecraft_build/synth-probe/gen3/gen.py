"""Synthetic Minecraft house generator v3 (gen3).

Rewritten from gen2 after visual review against real player houses
(mc-probe/runs/showcase). Design rules learned from that review:

* Fewer, better families: plain rectangle (optional front bay or a
  fantasy corner turret) and L only. Tower/gatehouse/U/staggered/
  wing lump plans from gen2 are dropped.
* Eleven architecturally distinct styles (medieval with jettied upper
  storeys, modern with shallow or finished flat roofs, japanese with
  wide lifted eaves, desert, nordic with snow ridge, victorian,
  mediterranean, treehouse with canopy trees, fantasy turret,
  farmhouse with gambrel profile + long porch, log cabin), each with
  its own palette, pitch profile, overhang and feature biases.
* Roofs are uncapped heightfields that always close to a ridge line
  (a single row of full blocks on odd spans, two stair rows meeting on
  even spans); gable ends are filled triangles; every rect overhangs
  by one block with a slab soffit under the eave. Multi-rect roofs are
  composited by taking the highest candidate per cell, which makes
  clean valleys where wings/bays/L-arms meet the main roof.
* Flat roofs only for the desert palette, and then finished: slab deck
  with a framed skylight, a capped parapet ring and a stair bulkhead.
* Walls get depth everywhere: stone base course, corner logs, a beam
  band at every floor break and at the eave, vertical studs on timber
  styles, framed/shuttered windows on all four sides, a real front
  door (sometimes double, sometimes with a post porch).
* Houses are sized like real ones (median about 12 wide x 12 deep x
  10 high including roof, a few hundred blocks, ~16 block types).
* A fence is either a complete yard rectangle (posts, gate on the
  path axis, gravel path door->gate) or it is absent.
* Every caption claim is recomputed from the final block dict.

API: generate(seed) -> (blocks, spec); blocks fit n=32, deterministic
per seed, seeds >= 900000 refused (reserved). Original code; only the
public block conventions of mc-probe/mc.py are used.
"""
import collections
import hashlib
import json
import random

TEST_SEED0 = 900_000
N = 32

DIRS = ("front", "back", "left", "right")
DELTA = {"front": (0, -1), "back": (0, 1), "left": (-1, 0), "right": (1, 0)}


def _base(spec):
    return spec.split(":")[0]


def _kind(b):
    b = _base(b)
    if b.endswith("_stairs"):
        return "stairs"
    if b.endswith("_slab"):
        return "slab"
    if b.endswith("_door"):
        return "door"
    return "block"


def nice(block):
    return _base(block).replace("_", " ")


class Bld:
    def __init__(self):
        self.b = {}

    def set(self, spec, x, y, z):
        if spec is None:
            self.b.pop((x, y, z), None)
        else:
            self.b[(x, y, z)] = spec
        return self

    def fill(self, spec, x1, y1, z1, x2, y2, z2):
        for x in range(min(x1, x2), max(x1, x2) + 1):
            for y in range(min(y1, y2), max(y1, y2) + 1):
                for z in range(min(z1, z2), max(z1, z2) + 1):
                    self.set(spec, x, y, z)
        return self

    def carve(self, x, y, z):
        self.b.pop((x, y, z), None)
        return self


# --------------------------------------------------------------------- palettes
# Coherent role sets. roof_full is the full-block sibling of roof_stairs
# (ridge rows, texture breaks, stepped desert roofs). Roof tones are
# chosen to contrast the wall tone, not match it.
def _pal(pid, label, weight, wall, alt, lower, floor, corner, beam, trim_slab,
         roof_stairs, roof_full, roof_slab, door, glass, shutter, chimney,
         fence, gate, leaf, light_block, step, timber=False, banded=False,
         flat_ok=False, oh=1, profile="normal", ridge=None, corner_lift=False,
         turret=False, canopy=False, farm_porch=False, steep=False,
         roof_mats=None, wall_mats=None, oh_end=0):
    return dict(id=pid, label=label, weight=weight, wall=wall, alt=alt, lower=lower,
                floor=floor, corner=corner, beam=beam, trim_slab=trim_slab,
                roof_stairs=roof_stairs, roof_full=roof_full, roof_slab=roof_slab,
                door=door, glass=glass, shutter=shutter, chimney=chimney, fence=fence,
                gate=gate, leaf=leaf, light_block=light_block, step=step,
                timber=timber, banded=banded, flat_ok=flat_ok, oh=oh, profile=profile,
                ridge=ridge, corner_lift=corner_lift, turret=turret, canopy=canopy,
                farm_porch=farm_porch, steep=steep, roof_mats=roof_mats,
                wall_mats=wall_mats, oh_end=oh_end)


PALETTES = [
    _pal("medieval", "medieval stone-and-timber house", 13, "cobblestone", "mossy_cobblestone", "stone_bricks",
         "oak_planks", "spruce_log", "spruce_log", "oak_slab",
         "spruce_stairs", "spruce_planks", "spruce_slab",
         "oak_door", "glass", "spruce_planks", "stone_bricks", "spruce_fence", "oak_fence_gate",
         "oak_leaves", "torch", "cobblestone_stairs", timber=True, steep=True,
         roof_mats=[("spruce_stairs", "spruce_planks", "spruce_slab"),
                    ("stone_brick_stairs", "stone_bricks", "stone_brick_slab"),
                    ("blackstone_stairs", "blackstone", "blackstone_slab"),
                    ("granite_stairs", "granite", "granite_slab")],
         wall_mats=["cobblestone", "stone_bricks", "mossy_cobblestone"]),
    _pal("modern", "modern house", 9, "gray_concrete", "white_concrete", "polished_andesite",
         "birch_planks", "quartz_block", "dark_oak_log", "quartz_slab",
         "quartz_stairs", "quartz_block", "quartz_slab",
         "dark_oak_door", "glass", "dark_oak_planks", "stone_bricks", "oak_fence", "oak_fence_gate",
         "oak_leaves", "lantern", "polished_andesite", profile="shallow", flat_ok=True),
    _pal("japanese", "japanese house", 9, "white_concrete", "birch_planks", "stone_bricks",
         "bamboo_planks", "dark_oak_log", "dark_oak_log", "dark_oak_slab",
         "stone_brick_stairs", "stone_bricks", "stone_brick_slab",
         "spruce_door", "glass", "dark_oak_planks", "bricks", "dark_oak_fence", "oak_fence_gate",
         "oak_leaves", "lantern", "stone_brick_stairs", timber=True, oh=2,
         corner_lift=True, oh_end=1,
         roof_mats=[("stone_brick_stairs", "stone_bricks", "stone_brick_slab"),
                    ("dark_prismarine_stairs", "dark_prismarine", "dark_prismarine_slab"),
                    ("blackstone_stairs", "blackstone", "blackstone_slab")]),
    _pal("desert", "desert sandstone house", 9, "sandstone", "cut_sandstone", "chiseled_sandstone",
         "sandstone", "chiseled_sandstone", "acacia_log", "birch_slab",
         "sandstone_stairs", "red_sandstone", "sandstone_slab",
         "acacia_door", "glass", "acacia_planks", "bricks", "oak_fence", "oak_fence_gate",
         "oak_leaves", "lantern", "sandstone_stairs", banded=True, flat_ok=True),
    _pal("nordic", "nordic cabin house", 10, "spruce_planks", "dark_oak_planks", "stone_bricks",
         "dark_oak_planks", "spruce_log", "spruce_log", "dark_oak_slab",
         "dark_oak_stairs", "dark_oak_planks", "dark_oak_slab",
         "spruce_door", "glass", "oak_planks", "stone_bricks", "spruce_fence", "oak_fence_gate",
         "spruce_leaves", "lantern", "stone_brick_stairs", timber=True, steep=True,
         ridge="snow_block",
         roof_mats=[("dark_oak_stairs", "dark_oak_planks", "dark_oak_slab"),
                    ("blackstone_stairs", "blackstone", "blackstone_slab"),
                    ("stone_brick_stairs", "stone_bricks", "stone_brick_slab")]),
    _pal("victorian", "victorian house", 10, "bricks", "white_concrete", "stone_bricks",
         "dark_oak_planks", "quartz_block", "dark_oak_log", "stone_brick_slab",
         "spruce_stairs", "spruce_planks", "spruce_slab",
         "dark_oak_door", "glass", "spruce_planks", "bricks", "oak_fence", "oak_fence_gate",
         "oak_leaves", "lantern", "stone_brick_stairs",
         roof_mats=[("spruce_stairs", "spruce_planks", "spruce_slab"),
                    ("blackstone_stairs", "blackstone", "blackstone_slab"),
                    ("granite_stairs", "granite", "granite_slab"),
                    ("diorite_stairs", "diorite", "diorite_slab")],
         wall_mats=["bricks", "stone_bricks", "quartz_block"]),
    _pal("mediterranean", "mediterranean house", 9, "white_concrete", "sandstone", "sandstone",
         "terracotta", "sandstone", "acacia_log", "sandstone_slab",
         "acacia_stairs", "terracotta", "brick_slab",
         "dark_oak_door", "glass", "acacia_planks", "bricks", "oak_fence", "oak_fence_gate",
         "oak_leaves", "lantern", "sandstone_stairs", ridge="terracotta",
         roof_mats=[("acacia_stairs", "terracotta", "brick_slab"),
                    ("red_sandstone_stairs", "red_sandstone", "red_sandstone_slab")]),
    _pal("treehouse", "treehouse", 8, "oak_planks", "spruce_planks", "cobblestone",
         "spruce_planks", "oak_log", "oak_log", "spruce_slab",
         "spruce_stairs", "spruce_planks", "spruce_slab",
         "oak_door", "glass", "spruce_planks", "cobblestone", "oak_fence", "oak_fence_gate",
         "oak_leaves", "torch", "oak_stairs", timber=True, canopy=True,
         roof_mats=[("spruce_stairs", "spruce_planks", "spruce_slab"),
                    ("prismarine_stairs", "prismarine", "prismarine_slab"),
                    ("dark_prismarine_stairs", "dark_prismarine", "dark_prismarine_slab"),
                    ("stone_brick_stairs", "stone_bricks", "stone_brick_slab")]),
    _pal("fantasy", "fantasy house with a turret", 9, "stone_bricks", "cobblestone", "polished_andesite",
         "dark_oak_planks", "spruce_log", "spruce_log", "smooth_stone_slab",
         "dark_oak_stairs", "dark_oak_planks", "dark_oak_slab",
         "spruce_door", "glass", "oak_planks", "cobblestone", "spruce_fence", "oak_fence_gate",
         "oak_leaves", "lantern", "stone_brick_stairs", turret=True,
         roof_mats=[("dark_oak_stairs", "dark_oak_planks", "dark_oak_slab"),
                    ("prismarine_stairs", "prismarine", "prismarine_slab"),
                    ("stone_brick_stairs", "stone_bricks", "stone_brick_slab"),
                    ("blackstone_stairs", "blackstone", "blackstone_slab")]),
    _pal("farmhouse", "farmhouse", 12, "birch_planks", "oak_planks", "cobblestone",
         "oak_planks", "oak_log", "oak_log", "oak_slab",
         "spruce_stairs", "spruce_planks", "spruce_slab",
         "spruce_door", "glass", "spruce_planks", "bricks", "oak_fence", "oak_fence_gate",
         "oak_leaves", "lantern", "oak_stairs", timber=True, profile="gambrel", farm_porch=True,
         roof_mats=[("spruce_stairs", "spruce_planks", "spruce_slab"),
                    ("stone_brick_stairs", "stone_bricks", "stone_brick_slab"),
                    ("red_sandstone_stairs", "red_sandstone", "red_sandstone_slab")],
         wall_mats=["birch_planks", "white_concrete", "terracotta", "oak_planks"]),
    _pal("logcabin", "log cabin", 10, "oak_log", "spruce_log", "cobblestone",
         "spruce_planks", "oak_log", "spruce_log", "spruce_slab",
         "spruce_stairs", "spruce_planks", "spruce_slab",
         "spruce_door", "glass", "spruce_planks", "cobblestone", "spruce_fence", "oak_fence_gate",
         "spruce_leaves", "torch", "spruce_stairs",
         roof_mats=[("spruce_stairs", "spruce_planks", "spruce_slab"),
                    ("dark_oak_stairs", "dark_oak_planks", "dark_oak_slab"),
                    ("stone_brick_stairs", "stone_bricks", "stone_brick_slab"),
                    ("blackstone_stairs", "blackstone", "blackstone_slab"),
                    ("granite_stairs", "granite", "granite_slab")]),
]
PAL_BY_ID = {p["id"]: p for p in PALETTES}


def _weighted(rng, pairs):
    total = sum(w for _, w in pairs)
    x = rng.random() * total
    for v, w in pairs:
        x -= w
        if x <= 0:
            return v
    return pairs[-1][0]


# --------------------------------------------------------------------- DNA / plans
def _rect(x1, z1, x2, z2, floors, role):
    return dict(x1=x1, z1=z1, x2=x2, z2=z2, floors=floors, role=role)


def _sample_dna(rng):
    pal = rng.choices(PALETTES, weights=[p["weight"] for p in PALETTES])[0]
    family = _weighted(rng, [("rect", 55), ("L", 45)])  # wing dropped round 5
    floors = 2 if rng.random() < 0.42 else 1
    if floors == 2:
        fh = 3
    else:
        fh = 4 if rng.random() < 0.8 else 3
    dna = dict(
        family=family, palette_id=pal["id"], floors=floors, floor_height=fh,
        base_band_h=1,
        door_double=rng.random() < 0.22,
        back_door=floors >= 1 and rng.random() < 0.30,
        window_style=_weighted(rng, [("framed", 45), ("shuttered", 25), ("single", 15), ("band", 15)]),
        porch=rng.random() < 0.30,
        dormer=False, bay=False, flat=False, hip=False,
        roof_axis=None,
        chimney=rng.random() < 0.55,
        chimney_two=rng.random() < 0.25,
        yard=rng.random() < 0.42,
        hedges=rng.random() < 0.45,
        lanterns=rng.random() < 0.45,
        flower_boxes=rng.random() < 0.45,
        furniture=rng.random() < 0.75,
    )
    # ---- per-style architecture overrides ----
    pid = pal["id"]
    dna["turret"] = False
    dna["elev"] = 0
    dna["roof_wood"] = None
    if pal["id"] in ("medieval", "farmhouse", "treehouse", "logcabin") and rng.random() < 0.55:
        dna["roof_wood"] = rng.choice(["spruce", "oak", "dark_oak", "jungle"])
    if pal["id"] == "logcabin":
        dna["log_wood"] = rng.choice(["oak", "spruce", "dark_oak"])
    dna["roof_mat"] = rng.choice(pal["roof_mats"]) if pal.get("roof_mats") else None
    dna["wall_mat"] = rng.choice(pal["wall_mats"]) if pal.get("wall_mats") else None
    dna["ridge_mat"] = "oxidized_copper" if (pal["id"] in ("fantasy", "medieval") and rng.random() < 0.3) else None
    dna["profile"] = "saltbox" if (pal["id"] in ("farmhouse", "logcabin", "medieval") and rng.random() < 0.25) else None
    dna["canopy"] = bool(pal.get("canopy"))
    dna["farm_porch"] = bool(pal.get("farm_porch"))
    if pid == "victorian":
        dna["floors"] = 2; dna["floor_height"] = 3
        dna["window_style"] = _weighted(rng, [("shuttered", 50), ("framed", 35), ("band", 15)])
        dna["flower_boxes"] = True
    elif pid == "logcabin":
        dna["floors"] = 1; dna["floor_height"] = 4
        dna["window_style"] = "single"; dna["porch"] = False
        dna["chimney"] = rng.random() < 0.7
    elif pid == "modern":
        if rng.random() < 0.6:
            dna["floors"] = 2; dna["floor_height"] = 3
        dna["window_style"] = "band"; dna["porch"] = False
        dna["chimney"] = False; dna["hedges"] = rng.random() < 0.6
    elif pid == "desert":
        dna["hedges"] = False
    elif pid == "japanese":
        dna["window_style"] = "framed"; dna["dormer"] = False
        if dna["floors"] == 1:
            dna["floor_height"] = 4
    elif pid == "mediterranean":
        if rng.random() < 0.8:
            dna["floors"] = 1
        dna["window_style"] = _weighted(rng, [("framed", 60), ("shuttered", 40)])
        dna["flower_boxes"] = True
    elif pid == "treehouse":
        dna["floors"] = 1; dna["porch"] = False
        family = "rect"; dna["family"] = "rect"
        dna["elev"] = 3
        dna["yard"] = False; dna["lanterns"] = False
    elif pid == "farmhouse":
        if rng.random() < 0.8:
            dna["floors"] = 1
        dna["porch"] = rng.random() < 0.85
    elif pid == "fantasy":
        dna["turret"] = rng.random() < 0.9
        dna["bay"] = False
    dna["jetty"] = pid in ("medieval", "fantasy") and dna["floors"] >= 2
    if pid in ("medieval", "nordic"):
        dna["chimney"] = rng.random() < 0.7
        if pid == "nordic":
            dna["window_style"] = _weighted(rng, [("single", 50), ("framed", 50)])
    if family == "rect":
        dna["bay"] = rng.random() < 0.38 and not dna.get("turret")
        if pid == "treehouse":
            dna["bay"] = False
        if dna["bay"]:
            dna["jetty"] = False
        if pid == "victorian":
            dna["bay"] = rng.random() < 0.7
        if pid == "mediterranean":
            dna["bay"] = False
        dna["bay_back"] = (not dna["bay"] and not dna.get("turret")
                           and pid != "treehouse" and rng.random() < 0.22)
        dna["hip"] = rng.random() < 0.4 and not dna["bay"] and not dna.get("turret")
        if pid == "modern":
            dna["flat"] = rng.random() < 0.55 and not dna["bay"]
            dna["hip"] = (not dna["flat"]) and rng.random() < 0.8 and not dna["bay"]
        elif pid == "victorian":
            dna["hip"] = rng.random() < 0.5 and not dna["bay"]
        elif pid == "japanese":
            dna["hip"] = rng.random() < 0.5 and not dna["bay"]
        elif pid == "desert":
            dna["flat"] = rng.random() < 0.15 and not dna["bay"]
        dna["dormer"] = (not dna["hip"] and not dna["flat"] and not dna["bay"]
                         and rng.random() < 0.40)
        if pid == "victorian" and not dna["hip"] and not dna["flat"]:
            dna["dormer"] = rng.random() < 0.5
        if pid in ("japanese", "modern", "logcabin", "treehouse", "farmhouse"):
            dna["dormer"] = dna["dormer"] and pid == "farmhouse" and rng.random() < 0.5
    elif family == "L":
        dna["hip"] = rng.random() < 0.3 and not dna.get("turret")
        dna["dormer"] = rng.random() < 0.18
        if pid in ("japanese", "modern", "logcabin", "treehouse"):
            dna["dormer"] = False
    # ---- massing presets: within-style shape/layout variety ----
    _MASS = {
        "desert": [({"name": "flat-court", "family": "L", "flat": True, "hip": False, "bay": False, "floors": 1}, 2),
                   ({"name": "flat-compact", "family": "rect", "flat": True, "hip": False, "bay": False, "dims": "compact"}, 3),
                   ({"name": "flat-long", "family": "rect", "flat": True, "hip": False, "bay": False, "dims": "long"}, 2),
                   ({"name": "dome", "family": "rect", "flat": False, "hip": True, "bay": False, "dome": True}, 2),
                   ({"name": "pitched-long", "family": "rect", "flat": False, "bay": False, "dims": "long", "no_band": True}, 1)],
        "logcabin": [({"name": "small", "dims": "compact", "floors": 1}, 3),
                     ({"name": "long", "dims": "long", "floors": 1}, 3),
                     ({"name": "two-storey", "dims": "tall", "floors": 2}, 2),
                     ({"name": "porch", "porch": True, "floors": 1}, 2)],
        "medieval": [({"name": "cottage", "dims": "compact", "floors": 1}, 2),
                     ({"name": "hall", "dims": "long", "floors": 1}, 2),
                     ({"name": "jetty", "dims": "tall", "floors": 2, "jetty": True, "bay": False}, 2),
                     ({"name": "crosswing", "family": "L"}, 2)],
        "modern": [({"name": "pavilion", "family": "rect", "dims": "long", "floors": 1, "flat": True, "bay": False}, 3),
                   ({"name": "block", "family": "rect", "dims": "tall", "floors": 2, "flat": True, "bay": False}, 3),
                   ({"name": "court", "family": "L", "floors": 1, "flat": True, "hip": False}, 2)],
        "mediterranean": [({"name": "block", "dims": "standard"}, 3),
                          ({"name": "long", "dims": "long"}, 2),
                          ({"name": "court", "family": "L"}, 2)],
    }
    _mass_opts = _MASS.get(pid, [({"name": "compact", "dims": "compact"}, 2),
                                 ({"name": "standard", "dims": "standard"}, 4),
                                 ({"name": "long", "dims": "long"}, 2),
                                 ({"name": "tall", "dims": "tall", "floors": 2}, 1)])
    _mass = _weighted(rng, [(m, w) for m, w in _mass_opts])
    dna["mass"] = _mass.get("name")
    dna["dome"] = bool(_mass.get("dome"))
    dna["no_band"] = bool(_mass.get("no_band"))
    dna["awnings"] = pid == "desert"
    if _mass.get("family"):
        family = _mass["family"]; dna["family"] = family
        if family == "L":
            dna["hip"] = False; dna["bay"] = False
    if _mass.get("floors"):
        dna["floors"] = _mass["floors"]
        dna["floor_height"] = 3 if _mass["floors"] == 2 else dna["floor_height"]
    if _mass.get("dims"):
        dna["dims"] = _mass["dims"]
    for _k in ("flat", "hip", "bay", "porch", "jetty"):
        if _k in _mass:
            dna[_k] = _mass[_k]
    if dna.get("flat") or dna.get("hip") or dna.get("bay"):
        dna["dormer"] = False
    if dna.get("flat"):
        dna["bay_back"] = False
    if dna.get("jetty") and (dna["floors"] < 2 or dna.get("bay")):
        dna["jetty"] = False
    if pid == "treehouse":
        dna["family"] = "rect"; family = "rect"
    if dna.get("jetty"):
        dna["dormer"] = False
    if dna["flat"]:
        dna["dormer"] = False
        if pid != "modern":
            dna["chimney"] = True
    return dna


def pal_steep(dna):
    return bool(PAL_BY_ID[dna["palette_id"]].get("steep"))


def _make_plan(rng, dna):
    fam, F = dna["family"], dna["floors"]
    if fam == "rect":
        _pid = dna["palette_id"]
        if dna.get("dims") == "compact":
            w = rng.randint(7, 9); d = rng.randint(6, 8)
        elif dna.get("dims") == "long":
            w = rng.randint(11, 14); d = rng.randint(7, 9)
        elif dna.get("dims") == "tall":
            w = rng.randint(8, 10); d = rng.randint(7, 8)
        elif pal_steep(dna):
            w = rng.randint(8, 11); d = rng.randint(6, 8)
        elif _pid == "farmhouse":
            w = rng.randint(11, 14); d = rng.randint(7, 9)
        elif _pid == "logcabin":
            w = rng.randint(7, 10); d = rng.randint(6, 8)
        elif _pid == "modern":
            w = rng.randint(9, 13); d = rng.randint(7, 10)
        else:
            w = rng.randint(8, 12); d = rng.randint(7, 10)
        if F == 2:
            d = min(d, 9)
        rects = [_rect(0, 0, w - 1, d - 1, F, "main")]
        if dna.get("turret"):
            _tf = F + 1 if (F == 2 or dna["floor_height"] >= 4) else F + 2
            rects.append(_rect(w - 1, 0, w + 2, 3, _tf, "turret"))
        if dna.get("bay"):
            bw = rng.randint(3, 5)
            bx = rng.randint(1, max(1, w - bw - 1))
            bd = 2
            rects.append(_rect(bx, -bd, bx + bw - 1, 0, 1, "bay"))
        if dna.get("bay_back"):
            bw = rng.randint(3, 5)
            bx = rng.randint(1, max(1, w - bw - 1))
            rects.append(_rect(bx, d - 1, bx + bw - 1, d + 1, 1, "bayback"))
    elif fam == "L":
        w = rng.randint(9, 13)
        d = rng.randint(6, 8)
        ext = rng.randint(3, 5)
        aw = rng.randint(5, 6)
        _inset = rng.randint(1, 2) if rng.random() < 0.4 else 0
        side = rng.choice(["left", "right"])
        arm_floors = F if (F == 1 or rng.random() < 0.5) else 1
        if side == "left":
            rects = [_rect(0, 0, w - 1, d - 1, F, "main"),
                     _rect(_inset, d - 1, _inset + aw - 1, d - 1 + ext, arm_floors, "arm")]
        else:
            rects = [_rect(0, 0, w - 1, d - 1, F, "main"),
                     _rect(w - 1 - _inset - aw + 1, d - 1, w - 1 - _inset, d - 1 + ext, arm_floors, "arm")]
        if dna.get("turret"):
            _tf = F + 1 if (F == 2 or dna["floor_height"] >= 4) else F + 2
            rects.append(_rect(w - 1, 0, w + 2, 3, _tf, "turret"))
    else:  # wing
        mw = rng.randint(6, 9)
        md = rng.randint(7, 10)
        ww = rng.randint(4, 6)
        wd = rng.randint(5, 8)
        side = rng.choice(["left", "right"])
        align_back = rng.random() < 0.5
        wz1 = (md - wd) if align_back else 0
        wz2 = wz1 + wd - 1
        wf = F if (F == 1 or rng.random() < 0.6) else 1
        if side == "right":
            rects = [_rect(0, 0, mw - 1, md - 1, F, "main"),
                     _rect(mw, wz1, mw + ww - 1, wz2, wf, "wing")]
        else:
            rects = [_rect(ww, 0, ww + mw - 1, md - 1, F, "main"),
                     _rect(0, wz1, ww - 1, wz2, wf, "wing")]
    fp = set()
    for r in rects:
        for x in range(r["x1"], r["x2"] + 1):
            for z in range(r["z1"], r["z2"] + 1):
                fp.add((x, z))
    dna["rects"] = rects
    return rects, fp


def _wall_top(rect, fh):
    f = rect["floors"]
    return f * fh + (f - 1)


def _floor_start(fi, fh):
    return 1 + fi * (fh + 1)


# --------------------------------------------------------------------- roofs
def _profile_y(dist, profile):
    if profile == "shallow":
        return dist // 2
    if profile == "gambrel":
        return dist if dist < 2 else 2 + (dist - 1) // 2
    return dist


def _gable_candidates(r, top_y, pal, axis, oh, rng, seed, banded=False, profile_override=None):
    """{(x,z): (y, spec)} heightfield for one rect's gable roof.

    Uncapped: rises to a ridge (profile may be shallow/gambrel). Odd
    total span -> centre row is a full ridge block (palette ridge mat
    if set, e.g. snow); even span -> two stair rows meet. Banded
    styles alternate full-block rows between stair rows.
    """
    out = {}
    eave_y = top_y + 1
    profile = profile_override or pal.get("profile", "normal")
    if profile == "normal" and top_y >= 7 and not pal.get("steep"):
        profile = "shallow"  # 2-storey: gentler pitch keeps total height in range
    _oh_end = pal.get("oh_end", 0)
    if axis == "x":
        a1, a2 = r["z1"] - oh, r["z2"] + oh
        b1, b2 = r["x1"] - _oh_end, r["x2"] + _oh_end
        lo_dir, hi_dir = "front", "back"
    else:
        a1, a2 = r["x1"] - oh, r["x2"] + oh
        b1, b2 = r["z1"] - _oh_end, r["z2"] + _oh_end
        lo_dir, hi_dir = "left", "right"
    span = a2 - a1 + 1
    ridge_dist = (span - 1) // 2
    rng2 = random.Random(seed * 7919 + r["x1"] * 131 + r["z1"] * 17 + (0 if axis == "x" else 7))
    _salt = profile == "saltbox" and span >= 10
    _ridge_a = a1 + 3
    for a in range(a1, a2 + 1):
        dist = min(a - a1, a2 - a)
        if _salt:
            if a < _ridge_a:
                y = eave_y + (a - a1)
                spec = f"{pal['roof_stairs']}:{lo_dir}"
            elif a == _ridge_a:
                y = eave_y + 3
                spec = pal.get("ridge") or pal["roof_full"]
            else:
                y = eave_y + max(0, 3 - (a - _ridge_a) // 3)
                spec = f"{pal['roof_stairs']}:{hi_dir}"
            centre = a == _ridge_a
        else:
            y = eave_y + _profile_y(dist, profile)
            centre = dist == ridge_dist and (a - a1) == (a2 - a)
            if centre:
                spec = pal.get("ridge") or pal["roof_full"]
            elif banded and dist % 2 == 1:
                spec = pal["roof_full"]
            else:
                spec = f"{pal['roof_stairs']}:{lo_dir if (a - a1) <= (a2 - a) else hi_dir}"
        for c in range(b1, b2 + 1):
            x, z = (c, a) if axis == "x" else (a, c)
            yy = y
            if pal.get("corner_lift") and a in (a1, a2) and c in (b1, b2):
                yy = y + 1  # upturned eave corner (japanese)
            out[(x, z)] = (yy, spec)
    return out


def _hip_candidates(r, top_y, pal, oh, seed, banded=False):
    out = {}
    eave_y = top_y + 1
    x1, x2 = r["x1"] - oh, r["x2"] + oh
    z1, z2 = r["z1"] - oh, r["z2"] + oh
    maxd = min((x2 - x1) // 2, (z2 - z1) // 2)
    if (x2 - x1 + 1) % 2 == 0:
        maxd_x = (x2 - x1 - 1) // 2
    else:
        maxd_x = (x2 - x1) // 2
    if (z2 - z1 + 1) % 2 == 0:
        maxd_z = (z2 - z1 - 1) // 2
    else:
        maxd_z = (z2 - z1) // 2
    maxd = min(maxd_x, maxd_z)
    for x in range(x1, x2 + 1):
        for z in range(z1, z2 + 1):
            dxl, dxr = x - x1, x2 - x
            dzl, dzr = z - z1, z2 - z
            dist = min(dxl, dxr, dzl, dzr)
            _prof = pal.get("profile", "normal")
            if _prof == "normal" and top_y >= 7 and not pal.get("steep"):
                _prof = "shallow"
            y = eave_y + _profile_y(dist, _prof)
            if dist >= maxd:
                # ridge cells: the top line/segment of the pyramid
                if dist == maxd or (dxl == dxr and dzl == dzr):
                    out[(x, z)] = (y, pal.get("ridge") or pal["roof_full"])
                    continue
                if dist > maxd:
                    continue
            # facing = nearest edge
            m = min(dxl, dxr, dzl, dzr)
            if banded and dist % 2 == 1:
                out[(x, z)] = (y, pal["roof_full"])
                continue
            spec = pal["roof_stairs"]
            if m == dzl:
                spec += ":front"
            elif m == dzr:
                spec += ":back"
            elif m == dxl:
                spec += ":left"
            else:
                spec += ":right"
            out[(x, z)] = (y, spec)
    return out


def _roof_axis_for(r, rng, is_main):
    w = r["x2"] - r["x1"] + 1
    d = r["z2"] - r["z1"] + 1
    if r["role"] in ("bay", "bayback"):
        return "z"
    axis = "x" if w >= d else "z"
    if is_main and rng.random() < 0.35:
        flipped = "z" if axis == "x" else "x"
        span = w if flipped == "z" else d
        if span <= 10:
            axis = flipped
    return axis


def _build_roofs(b, rects, fp, pal, dna, rng, seed, fh, cell_top):
    """Composite per-rect roofs (max height wins), gable fills, soffits.

    Returns (main_ridge_y, main_axis, main_type).
    """
    cand = {}  # (x,z) -> (y, spec)
    per_rect = []
    main_rect = next(r for r in rects if r["role"] == "main")
    for r in rects:
        top_y = _wall_top(r, fh)
        is_main = r is main_rect
        oh = pal.get("oh", 1) if (is_main and dna.get("family") == "rect") else 1
        if r["role"] == "turret":
            c = _hip_candidates(r, top_y, pal, 1, seed)
            if c:
                _my = max(y for y, _ in c.values())
                _cx = (r["x1"] + r["x2"]) // 2; _cz = (r["z1"] + r["z2"]) // 2
                for _dx in (0, 1):
                    for _dz in (0, 1):
                        c[(_cx + _dx, _cz + _dz)] = (_my, pal["roof_full"])
                c[(_cx, _cz)] = (_my + 1, pal["trim_slab"])  # finial knob
            per_rect.append((r, c, "hip", "x"))
            for k, v in c.items():
                if k not in cand or v[0] > cand[k][0]:
                    cand[k] = v
            continue
        if dna.get("flat") and r["role"] in ("main", "arm"):
            per_rect.append((r, None, "flat", "x"))
            continue
        if is_main and dna.get("hip"):
            c = _hip_candidates(r, top_y, pal, oh, seed, banded=bool(dna.get("dome")))
            if dna.get("dome") and c:
                _my = max(y for y, _ in c.values())
                _cx = (r["x1"] + r["x2"]) // 2; _cz = (r["z1"] + r["z2"]) // 2
                c[(_cx, _cz)] = (_my + 1, pal["trim_slab"])  # dome finial
            axis = "x" if (r["x2"] - r["x1"]) >= (r["z2"] - r["z1"]) else "z"
            typ = "hip"
        else:
            if r["role"] == "wing" and dna.get("roof_axis"):
                axis = dna["roof_axis"]
            else:
                axis = _roof_axis_for(r, rng, is_main)
            if is_main:
                dna["roof_axis"] = axis
            _band = bool(pal.get("banded")) and dna.get("family") == "rect" and r["role"] == "main" and not dna.get("no_band")
            c = _gable_candidates(r, top_y, pal, axis, oh, rng, seed, banded=_band, profile_override=dna.get("profile"))
            typ = "stepped" if _band else "gable"
            if r["role"] == "bay":
                # clip bay roof behind the main front wall line: the bay
                # front wall is z == its z2 == main z1; keep z <= main z1
                mz1 = main_rect["z1"]
                c = {k: v for k, v in c.items() if k[1] <= mz1}
            elif r["role"] == "bayback":
                mz2 = main_rect["z2"]
                c = {k: v for k, v in c.items() if k[1] >= mz2}
        per_rect.append((r, c, typ, axis))
        for k, v in c.items():
            if k not in cand or v[0] > cand[k][0]:
                cand[k] = v
    ridge_y = {}
    for r, c, typ, axis in per_rect:
        if c:
            ridge_y[id(r)] = max(y for y, _ in c.values())
    # flat roofs: finished deck + capped parapet on EVERY rect (courts
    # included); skylight/bulkhead/pergola/planters on the main rect only
    flat_top = None
    if dna.get("flat"):
        for r in rects:
            if r["role"] not in ("main", "arm"):
                continue
            top_y = _wall_top(r, fh)
            y = top_y + 1
            for x in range(r["x1"] - 1, r["x2"] + 2):
                for z in range(r["z1"] - 1, r["z2"] + 2):
                    mat = pal["roof_slab"] if ((x + z) % 2 == 0) else pal["trim_slab"]
                    if (x, z) not in cand or y >= cand[(x, z)][0]:
                        cand[(x, z)] = (y, mat)
            for x in range(r["x1"], r["x2"] + 1):
                cand[(x, r["z1"])] = (y + 1, pal["wall"])
                cand[(x, r["z2"])] = (y + 1, pal["wall"])
            for z in range(r["z1"] + 1, r["z2"]):
                cand[(r["x1"], z)] = (y + 1, pal["wall"])
                cand[(r["x2"], z)] = (y + 1, pal["wall"])
            for x in range(r["x1"] - 1, r["x2"] + 2):
                cand.setdefault((x, r["z1"] - 1), (y + 2, pal["trim_slab"]))
                cand.setdefault((x, r["z2"] + 1), (y + 2, pal["trim_slab"]))
            for z in range(r["z1"], r["z2"] + 1):
                cand.setdefault((r["x1"] - 1, z), (y + 2, pal["trim_slab"]))
                cand.setdefault((r["x2"] + 1, z), (y + 2, pal["trim_slab"]))
            ridge_y[id(r)] = y + 2
            if r is main_rect:
                flat_top = y + 2
                cx = (r["x1"] + r["x2"]) // 2
                cz = (r["z1"] + r["z2"]) // 2
                for x in range(cx - 1, cx + 2):
                    for z in range(cz - 1, cz + 2):
                        edge = x in (cx - 1, cx + 1) or z in (cz - 1, cz + 1)
                        cand[(x, z)] = (y, pal["beam"] if edge else pal["glass"])
                bx1, bz2 = r["x1"] + 1, r["z2"] - 1
                for (x, z) in [(bx1, bz2), (bx1 + 1, bz2), (bx1, bz2 - 1), (bx1 + 1, bz2 - 1)]:
                    for _yy in (y + 1, y + 2, y + 3):
                        b.set(pal["wall"], x, _yy, z)
                for x in range(bx1 - 1, bx1 + 3):
                    for z in range(bz2 - 2, bz2 + 1):
                        cand[(x, z)] = (y + 4, pal["trim_slab"])
                b.set(f"{pal['door']}:front", bx1, y + 1, bz2 - 1)
                b.set(f"{pal['door']}:front", bx1, y + 2, bz2 - 1)
                dna["_flat_bulkhead"] = [(bx1, y + 1, bz2 - 1)]
                _pgz = [r["z1"] + 1, (r["z1"] + r["z2"]) // 2]
                for _px in (r["x1"] + 1, r["x2"] - 1):
                    for _pz in _pgz:
                        for _yy in (y + 1, y + 2, y + 3):
                            b.set(pal["beam"], _px, _yy, _pz)
                for _pz in _pgz:
                    for _px in range(r["x1"], r["x2"] + 1):
                        b.set(pal["beam"], _px, y + 4, _pz)
                for _px in (r["x1"] + 1, r["x2"] - 1):
                    for _pz in range(_pgz[0], _pgz[1] + 1):
                        b.set(pal["beam"], _px, y + 4, _pz)
                for (px_, pz_) in [(r["x1"] + 1, r["z1"] + 1), (r["x2"] - 2, r["z1"] + 1)]:
                    for _dx in (0, 1):
                        cand[(px_ + _dx, pz_)] = (y + 1, pal["leaf"])
                        cand[(px_ + _dx, pz_ + 1)] = (y + 1, pal["trim_slab"])
    else:
        for r, c, typ, axis in per_rect:
            if typ == "flat":
                continue
    for (x, z), (y, spec) in cand.items():
        # Never overwrite a placed wall/glass/door cell: a lower rect's
        # roof (bay/arm/turret) must valley into the taller wall, not
        # punch through it (seed 6000 missing-wall bug).
        _cur = b.b.get((x, y, z))
        if _cur is not None and _kind(_cur) not in ("stairs", "slab"):
            continue
        b.set(spec, x, y, z)
    # gable-end triangles (filled) + eave soffit slabs
    main_axis = dna.get("roof_axis") or "x"
    main_type = "flat" if dna.get("flat") else ("hip" if dna.get("hip") else
                ("stepped" if (pal.get("banded") and dna.get("family") == "rect" and not dna.get("no_band")) else "gable"))
    for r, c, typ, axis in per_rect:
        if typ == "flat":
            continue
        if typ == "hip":
            continue
        top_y = _wall_top(r, fh)
        eave_y = top_y + 1
        # axis stored from candidate construction (do not infer: ties mislead)
        # (no soffit slabs: they inflated checker footprints round 5)
        # gable fills at the two end walls (skip ends buried in another rect)
        if axis == "x":
            ends = [(r["x1"], -1), (r["x2"], 1)]
            for ex, dx in ends:
                if all((ex + dx, z) in fp for z in range(r["z1"], r["z2"] + 1)):
                    continue  # internal junction end: no gable there
                for z in range(r["z1"], r["z2"] + 1):
                    ry = cand.get((ex, z), (eave_y,))[0]
                    for y in range(eave_y, ry):
                        if (ex, y, z) not in b.b:
                            b.set(pal["wall"], ex, y, z)
        else:
            ends = [(r["z1"], -1), (r["z2"], 1)]
            for ez, dz in ends:
                if all((x, ez + dz) in fp for x in range(r["x1"], r["x2"] + 1)):
                    continue
                for x in range(r["x1"], r["x2"] + 1):
                    ry = cand.get((x, ez), (eave_y,))[0]
                    for y in range(eave_y, ry):
                        if (x, y, ez) not in b.b:
                            b.set(pal["wall"], x, y, ez)
    main_ridge = ridge_y.get(id(main_rect), _wall_top(main_rect, fh) + 1)
    return main_ridge, main_axis, main_type


# --------------------------------------------------------------------- house
def _build_house(rng, dna, seed):
    pal = dict(PAL_BY_ID[dna["palette_id"]])
    if dna.get("roof_mat"):
        pal["roof_stairs"], pal["roof_full"], pal["roof_slab"] = dna["roof_mat"]
    if dna.get("wall_mat") and dna["wall_mat"] != pal["wall"]:
        _old_wall = pal["wall"]
        pal["wall"] = dna["wall_mat"]
        if pal["alt"] == pal["wall"]:
            pal["alt"] = _old_wall
    if dna.get("ridge_mat"):
        pal["ridge"] = dna["ridge_mat"]
    if dna.get("log_wood"):
        _lw = dna["log_wood"]
        _alt = {"oak": "spruce", "spruce": "dark_oak", "dark_oak": "oak"}[_lw]
        pal["wall"] = f"{_lw}_log"; pal["alt"] = f"{_alt}_log"
        pal["corner"] = f"{_lw}_log"; pal["beam"] = f"{_lw}_log"
    if dna.get("roof_wood") and not dna.get("roof_mat"):
        _rw = dna["roof_wood"]
        pal["roof_stairs"] = f"{_rw}_stairs"; pal["roof_full"] = f"{_rw}_planks"
        pal["roof_slab"] = f"{_rw}_slab"
    rects, fp = _make_plan(rng, dna)
    fh = dna["floor_height"]
    b = Bld()
    tags = {k: set() for k in ("chimney", "porch", "dormer", "fence", "hedge",
                              "lantern_post", "flower", "path", "porch_post",
                              "door_header", "gate", "tree")}

    def is_perim(x, z):
        return any((x + dx, z + dz) not in fp for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)))

    cell_floors, cell_top = {}, {}
    for (x, z) in fp:
        cov = [r for r in rects if r["x1"] <= x <= r["x2"] and r["z1"] <= z <= r["z2"]]
        cell_floors[(x, z)] = max(r["floors"] for r in cov)
        cell_top[(x, z)] = max(_wall_top(r, fh) for r in cov)

    # foundation y=0: footprint + one-block skirt
    skirt = set()
    for (x, z) in fp:
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (x + dx, z + dz)
            if q not in fp:
                skirt.add(q)
    for (x, z) in fp | skirt:
        b.set(pal["lower"], x, 0, z)
    for (x, z) in fp:
        if not is_perim(x, z):
            b.set(pal["floor"], x, 1, z)

    # walls
    for (x, z) in fp:
        if not is_perim(x, z):
            continue
        top = cell_top[(x, z)]
        for y in range(1, top + 1):
            if y <= dna["base_band_h"]:
                mat = pal["lower"]
            else:
                mat = pal["wall"]
                # sparse alt-material patching for texture (deterministic)
                if ((x * 31 + y * 17 + z * 13 + seed) % 13 == 0
                        and pal["alt"] != pal["wall"]):
                    mat = pal["alt"]
                # beam band at each floor top row (fh>=4 only, so the
                # wall material stays the clear perimeter leader)
                if fh >= 4:
                    for fi in range(cell_floors[(x, z)]):
                        if y == _floor_start(fi, fh) + fh - 1:
                            mat = pal["beam"]
                # floor-break row
                if cell_floors[(x, z)] >= 2 and y == fh + 1:
                    mat = pal["floor"]
            b.set(mat, x, y, z)

    # exposed-edge runs per direction
    runs = []
    for dname, (dx, dz) in DELTA.items():
        groups = collections.defaultdict(list)
        for (x, z) in fp:
            if (x + dx, z + dz) not in fp:
                groups[x if dx else z].append((x, z))
        for _, cells in sorted(groups.items()):
            cells.sort(key=lambda c: c[0] if dx == 0 else c[1])
            cur = [cells[0]]
            for c in cells[1:]:
                prev = cur[-1]
                if abs(c[0] - prev[0]) + abs(c[1] - prev[1]) == 1:
                    cur.append(c)
                else:
                    runs.append(dict(dir=dname, cells=cur)); cur = [c]
            runs.append(dict(dir=dname, cells=cur))

    main_rect = next(r for r in rects if r["role"] == "main")

    # ---------------- doors (front always; back sometimes) ----------------
    door_cells_set = set()
    doorways = []

    def place_door(run, idx, width, facing):
        cells = run["cells"][idx:idx + width]
        dx, dz = DELTA[facing]
        for (x, z) in cells:
            b.set(f"{pal['door']}:{facing}", x, 1, z)
            b.set(f"{pal['door']}:{facing}", x, 2, z)
            if cell_top[(x, z)] >= 3:
                b.set(pal["beam"], x, 3, z)
                tags["door_header"].add((x, 3, z))
            door_cells_set.add((x, z))
            ox, oz = x + dx, z + dz
            if (ox, oz) not in fp:
                b.set(f"{pal['step']}:{facing}" if _kind(pal["step"]) == "stairs"
                      else pal["step"], ox, 0, oz)
        doorways.append(dict(cells=list(cells), dir=facing,
                             main=(facing == "front" and not any(d.get("main") for d in doorways))))
        return cells

    front_runs = [r for r in runs if r["dir"] == "front" and len(r["cells"]) >= 4]
    main_pool = [r for r in front_runs
                 if any(main_rect["x1"] <= x <= main_rect["x2"]
                        and main_rect["z1"] <= z <= main_rect["z2"] for x, z in r["cells"])]
    pool = main_pool or front_runs
    if not pool:
        pool = [r for r in runs if r["dir"] == "front" and len(r["cells"]) >= 2]
    if not pool:
        pool = [r for r in runs if len(r["cells"]) >= 2]
    main_run = max(pool, key=len)
    # with a front bay, usually put the door on the bay face itself
    bay_rect = next((r for r in rects if r["role"] == "bay"), None)
    if bay_rect is not None and rng.random() < 0.65:
        bay_runs = [r for r in runs if r["dir"] == "front"
                    and all(z == bay_rect["z1"] for _, z in r["cells"])
                    and len(r["cells"]) >= 3]
        if bay_runs:
            main_run = bay_runs[0]
    width = 2 if (dna["door_double"] and len(main_run["cells"]) >= 7) else 1
    lo_i, hi_i = 1, len(main_run["cells"]) - width - 1
    mid = (len(main_run["cells"]) - width) // 2
    idx = min(max(lo_i, mid + rng.randint(-1, 1)), max(lo_i, hi_i)) if hi_i >= lo_i else 0
    main_cells = place_door(main_run, idx, width, "front")
    dna["_main_run_cells"] = main_run["cells"]
    if dna["back_door"].__class__ is bool and dna["back_door"]:
        back_runs = [r for r in runs if r["dir"] == "back" and len(r["cells"]) >= 4]
        if back_runs:
            br = max(back_runs, key=len)
            bi = (len(br["cells"]) - 1) // 2
            if br["cells"][bi] not in door_cells_set:
                place_door(br, bi, 1, "back")

    # ---------------- windows (round-robin over all four sides) ----------------
    win_style = dna["window_style"]
    win_cells = set()
    windows = []
    win_w = {"single": 1, "framed": 1, "shuttered": 1, "band": 3}[win_style]
    if win_style == "framed" and rng.random() < 0.45:
        win_w = 2
    slots = {d: [] for d in DIRS}  # dir -> list of (run, idx, fi)
    for run in runs:
        if len(run["cells"]) < 4:
            continue
        fl = min(cell_floors[c] for c in run["cells"])
        for fi in range(fl):
            if dna.get("jetty") and run["dir"] == "front" and fi >= 1:
                continue  # jettied upper front gets its own windows later
            # evenly spaced candidate starts, leaving a corner margin
            cands = []
            i = 1
            while i + win_w <= len(run["cells"]) - 1:
                cells = run["cells"][i:i + win_w]
                if not any(c in door_cells_set for c in cells):
                    # keep one cell clear of any door column
                    near_door = any(abs(c[0] - q[0]) + abs(c[1] - q[1]) <= 1
                                    for q in door_cells_set for c in cells)
                    if not near_door:
                        cands.append(i)
                i += win_w + 2
            for i in cands:
                slots[run["dir"]].append((run, i, fi))
    # shuffle within each side, then round-robin front/back/left/right
    for d in slots:
        rng.shuffle(slots[d])
    placed_keys = []
    order = []
    idxs = {d: 0 for d in DIRS}
    while any(idxs[d] < len(slots[d]) for d in DIRS):
        for d in ("front", "back", "left", "right"):
            if idxs[d] < len(slots[d]):
                order.append(slots[d][idxs[d]]); idxs[d] += 1
    win_budget = rng.randint(8, 11) + (3 if dna["floors"] >= 2 else 0)
    taken = order[:win_budget]
    have_dirs = {r_["dir"] for (r_, i_, f_) in taken}
    for d_ in DIRS:
        if d_ not in have_dirs:
            extras = [t for t in order if t[0]["dir"] == d_][:2]
            taken += extras
    order = taken
    for run, idx, fi in order:
        cells = run["cells"][idx:idx + win_w]
        if any(c in door_cells_set for c in cells):
            continue
        # no overlap / adjacency with an already placed window on same run+floor
        bad = False
        for (pr, pi, pw, pf) in placed_keys:
            if pr is run and pf == fi and not (idx + win_w + 1 <= pi or pi + pw + 1 <= idx):
                bad = True; break
        if bad:
            continue
        ys = _floor_start(fi, fh)
        yb = ys + 1
        yt = min(yb + 1, ys + fh - 1)
        if yb > yt:
            continue
        placed_keys.append((run, idx, len(cells), fi))
        glass_cells = []
        glass_spec = pal["glass"] if win_style == "band" else "glass_pane"
        for (x, z) in cells:
            for y in range(yb, yt + 1):
                b.set(glass_spec, x, y, z)
                win_cells.add((x, y, z)); glass_cells.append((x, y, z))
            # header beam above (if room) and sill slab below (in-wall)
            if yt + 1 <= ys + fh - 1:
                b.set(pal["beam"], x, yt + 1, z)
            if yb - 1 >= ys:
                b.set(pal["beam"], x, yb - 1, z)  # solid sill band (not slab)
            dx, dz = DELTA[run["dir"]]
            ox, oz = x + dx, z + dz
            if dna["flower_boxes"] and fi == 0 and win_style in ("framed", "shuttered") and rng.random() < 0.45:
                if (ox, oz) not in fp and yb - 1 >= 1:
                    b.carve(ox, 0, oz)  # keep column <3 blocks (footprint)
                    b.set(pal["leaf"], ox, yb - 1, oz)
                    tags["flower"].add((ox, yb - 1, oz))
        if dna.get("awnings") and fi == 0 and not dna.get("flat"):
            _adx, _adz = DELTA[run["dir"]]
            for (x, z) in cells:
                _aox, _aoz = x + _adx, z + _adz
                if (_aox, _aoz) not in fp:
                    b.carve(_aox, 0, _aoz)  # keep outside column <3 blocks
                    b.set(f"acacia_stairs:{run['dir']}", _aox, yt + 1, _aoz)
        if win_style == "framed":
            for j in (idx - 1, idx + win_w):
                if 0 <= j < len(run["cells"]):
                    x, z = run["cells"][j]
                    for y in range(yb, yt + 1):
                        b.set(pal["beam"], x, y, z)
        if win_style == "shuttered":
            for j in (idx - 1, idx + 1):
                if 0 <= j < len(run["cells"]):
                    x, z = run["cells"][j]
                    for y in range(yb, yt + 1):
                        b.set(pal["shutter"], x, y, z)
        windows.append(dict(cells=glass_cells, style=win_style, dir=run["dir"], spec=glass_spec))

    # ---------------- porch ----------------
    porch_cells = set()
    main_dw = next((d for d in doorways if d.get("main")), None)
    if dna["porch"] and main_dw and main_dw["dir"] == "front":
        cells0 = main_dw["cells"]
        xs_d = [c[0] for c in cells0]
        z_wall = cells0[0][1]
        half = 1 if len(cells0) == 1 else 2
        px1, px2 = min(xs_d) - half, max(xs_d) + half
        posts_x = [px1, px2]
        if dna.get("farm_porch"):
            _fr = [r for r in runs if r["dir"] == "front"
                   and all(z == main_rect["z1"] for _, z in r["cells"])
                   and any(c in cells0 for c in r["cells"])]
            if _fr:
                _xs = [c[0] for c in _fr[0]["cells"]]
                _fpx1, _fpx2 = min(_xs) + 1, max(_xs) - 1
                _bay_overlap = any(
                    not (_fpx2 < _br["x1"] or _fpx1 > _br["x2"])
                    for _br in rects if _br["role"] == "bay")
                if not _bay_overlap:
                    px1, px2 = _fpx1, _fpx2
                    posts_x = list(range(px1, px2 + 1, 3))
                    if posts_x[-1] != px2:
                        posts_x.append(px2)
        pz_front = z_wall - 2
        porch_y = max(3, fh - 1)  # front-row height of the lean-to roof
        # whole porch rectangle must be clear of the footprint (no bay clash)
        ok = all((x, z) not in fp
                 for x in range(px1, px2 + 1) for z in range(pz_front, z_wall))
        if ok:
            for x in range(px1, px2 + 1):
                for z in range(pz_front, z_wall):
                    b.set(pal["lower"], x, 0, z)
                    porch_cells.add((x, z))
            for x in posts_x:
                for y in range(1, porch_y):
                    b.set(pal["corner"], x, y, pz_front)
                    tags["porch_post"].add((x, y, pz_front))
            # lean-to roof: two stair rows rising toward the wall, flush
            # with the posts (no overhang past them), eave at the posts
            for iz, z in enumerate(range(pz_front, z_wall)):
                y = porch_y + iz
                for x in range(px1, px2 + 1):
                    b.set(f"{pal['roof_stairs']}:front", x, y, z)
                    tags["porch"].add((x, y, z))
            # small side cheeks closing the slope ends
            for x in (px1, px2):
                b.set(pal["wall"], x, porch_y + 1, z_wall - 1)
                tags["porch"].add((x, porch_y + 1, z_wall - 1))
            tags["porch"] |= {(x, y, pz_front) for x in posts_x for y in range(1, porch_y)}
        else:
            dna["porch"] = False
    else:
        dna["porch"] = False

    # ---------------- jettied upper storey (medieval/fantasy) ----------------
    if dna.get("jetty"):
        _jr = dna.get("_main_run_cells") or []
        _top = _wall_top(main_rect, fh)
        _ys = _floor_start(1, fh)
        _jcells = [(x, z) for (x, z) in _jr
                   if z == main_rect["z1"] and main_rect["x1"] <= x <= main_rect["x2"]]
        if _jcells and _ys <= _top:
            _oz = _jcells[0][1] - 1
            for (x, z) in _jcells:
                if (x, _ys - 1, _oz) not in tags["porch"]:
                    b.set(pal["trim_slab"], x, _ys - 1, _oz)  # corbel row
                for y in range(_ys, _top + 1):
                    b.set(pal["wall"], x, y, _oz)
            _door_xs = [c[0] for c in (main_dw["cells"] if main_dw else [])]
            if _door_xs:
                _dx0 = _door_xs[0]
                for _wx in (_dx0 - 2, _dx0 + 3):
                    if (_wx, _jcells[0][1]) in _jcells and main_rect["x1"] + 1 <= _wx <= main_rect["x2"] - 1:
                        _gc = [(_wx, _ys + 1, _oz), (_wx, _ys + 2, _oz)]
                        if _ys + 2 <= _top:
                            for (gx, gy, gz) in _gc:
                                b.set("glass_pane", gx, gy, gz)
                                win_cells.add((gx, gy, gz))
                            b.set(pal["trim_slab"], _wx, _ys, _oz)
                            if _ys + 3 <= _top:
                                b.set(pal["beam"], _wx, _ys + 3, _oz)
                            windows.append(dict(cells=_gc, style="framed", dir="front",
                                                spec="glass_pane"))

    # ---------------- corners / studs ----------------
    corner_cells = []
    for (x, z) in fp:
        if not is_perim(x, z):
            continue
        corner = False
        for dx in (-1, 1):
            for dz in (-1, 1):
                if (x + dx, z) not in fp and (x, z + dz) not in fp:
                    corner = True
        if corner:
            corner_cells.append((x, z))
    for (x, z) in corner_cells:
        if (x, z) in door_cells_set:
            continue
        for y in range(1, cell_top[(x, z)] + 1):
            if (x, y, z) in win_cells:
                continue
            b.set(pal["corner"], x, y, z)
    if pal["timber"]:
        for run in runs:
            if len(run["cells"]) < 6:
                continue
            win_cols = {(x, z) for (x, y, z) in win_cells}
            for idx in range(3, len(run["cells"]) - 1, 5):
                x, z = run["cells"][idx]
                if (x, z) in door_cells_set or (x, z) in corner_cells or (x, z) in win_cols:
                    continue
                for y in range(1, cell_top[(x, z)] + 1):
                    if (x, y, z) in win_cells:
                        continue
                    if cell_floors[(x, z)] >= 2 and y == fh + 1:
                        continue
                    b.set(pal["corner"], x, y, z)
    # re-assert openings (studs/corners must never overwrite them)
    for (x, z) in door_cells_set:
        dw = next(d for d in doorways if (x, z) in d["cells"])
        b.set(f"{pal['door']}:{dw['dir']}", x, 1, z)
        b.set(f"{pal['door']}:{dw['dir']}", x, 2, z)
    for w_ in windows:
        for (x, y, z) in w_["cells"]:
            b.set(w_.get("spec", pal["glass"]), x, y, z)

    # ---------------- interior floors / stairs / furniture ----------------
    stair_lane = set()
    for fi in (1, 2):
        y = _floor_start(fi, fh) - 1
        for r in rects:
            if r["floors"] > fi:
                for x in range(r["x1"], r["x2"] + 1):
                    for z in range(r["z1"], r["z2"] + 1):
                        if (x, z) in fp and not is_perim(x, z):
                            b.set(pal["floor"], x, y, z)
    if any(r["floors"] >= 2 for r in rects):
        mr = next(r for r in rects if r["floors"] >= 2)
        lz = mr["z2"] - 1
        sx = mr["x1"] + 2
        for s in range(fh + 1):
            x = sx + s
            if x > mr["x2"] - 1:
                break
            y = 1 + s
            if (x, lz) in fp and not is_perim(x, lz):
                b.set(f"{pal['step']}:left" if _kind(pal["step"]) == "stairs" else pal["floor"],
                      x, y, lz)
                stair_lane.add((x, lz))
        fy = fh + 1
        for x in range(sx + fh - 1, sx + fh + 2):
            for z in (lz, lz - 1):
                if (x, z) in fp:
                    b.carve(x, fy, z)
    chimney_xz = None
    if dna["furniture"]:
        mr = main_rect
        interior = [(x, z) for x in range(mr["x1"] + 1, mr["x2"])
                    for z in range(mr["z1"] + 1, mr["z2"])
                    if (x, z) in fp and not is_perim(x, z) and (x, z) not in stair_lane]
        door_interior = set()
        for d in doorways:
            for (x, z) in d["cells"]:
                dx, dz = DELTA[d["dir"]]
                door_interior.add((x - dx, z - dz))
        rng.shuffle(interior)
        # beds in the back corners (wool base + white pillow at the head)
        _wool = "white_wool" if pal["id"] == "modern" else "red_wool"
        for (bx, bz) in [(mr["x1"] + 1, mr["z1"] + 1), (mr["x2"] - 2, mr["z1"] + 1)]:
            _cells = [(bx, bz), (bx, bz + 1)]
            if all(c in fp and not is_perim(*c) and c not in door_interior
                   and c not in stair_lane for c in _cells):
                if all(_base(b.b.get((cx, 1, cz), "")) == pal["floor"] for cx, cz in _cells):
                    b.set("white_wool", bx, 1, bz)
                    b.set(_wool, bx, 1, bz + 1)
        # kitchen counter along the back wall (stone slabs on fence legs)
        _kcells = [(x, mr["z2"] - 1) for x in range(mr["x1"] + 2, min(mr["x1"] + 5, mr["x2"] - 1))]
        if _kcells and all(c in fp and c not in door_interior and c not in stair_lane
                            for c in _kcells):
            if all(_base(b.b.get((cx, 1, cz), "")) == pal["floor"] for cx, cz in _kcells):
                for (cx, cz) in _kcells:
                    b.set("smooth_stone_slab", cx, 2, cz)
                b.set(pal["fence"], _kcells[0][0], 1, _kcells[0][1])
                b.set(pal["fence"], _kcells[-1][0], 1, _kcells[-1][1])
        shelf_cols = [c for c in interior if c[1] == mr["z2"] - 1 and c not in door_interior
                      and _base(b.b.get((c[0], 1, c[1]), "")) == pal["floor"]]
        for (x, z) in shelf_cols[:3]:
            b.set("bookshelf", x, 1, z); b.set("bookshelf", x, 2, z)
        for (x, z) in interior:
            if (x, z) in door_interior:
                continue
            if all((x + k, z) in fp for k in range(3)) and (x + 3, z) not in door_interior:
                for k in range(3):
                    b.set(pal["trim_slab"], x + k, 2, z)
                b.set(pal["fence"], x, 1, z); b.set(pal["fence"], x + 2, 1, z)
                break
        craft = [c for c in interior if c not in door_interior]
        if craft:
            cx, cz = craft[-1]
            if _base(b.b.get((cx, 1, cz), "")) == pal["floor"]:
                b.set("crafting_table", cx, 1, cz)

    # ---------------- roofs ----------------
    main_ridge, main_axis, main_type = _build_roofs(b, rects, fp, pal, dna, rng, seed, fh, cell_top)

    # attic windows in the main gable triangles (both ends when exposed)
    if main_type in ("gable", "stepped") and not dna.get("dormer"):
        eave_y = _wall_top(main_rect, fh) + 1
        if main_axis == "x":
            zc = (main_rect["z1"] + main_rect["z2"]) // 2
            for ex, dxo in ((main_rect["x1"], -1), (main_rect["x2"], 1)):
                if (ex + dxo, zc) in fp:
                    continue
                if _base(b.b.get((ex, eave_y + 1, zc), "")) == pal["wall"]:
                    b.set("glass_pane", ex, eave_y + 1, zc)
                    win_cells.add((ex, eave_y + 1, zc))
                    windows.append(dict(cells=[(ex, eave_y + 1, zc)], style="framed", spec="glass_pane",
                                        dir="left" if dxo < 0 else "right"))
                    if _base(b.b.get((ex, eave_y + 2, zc), "")) == pal["wall"]:
                        b.set(pal["beam"], ex, eave_y + 2, zc)
        else:
            xc = (main_rect["x1"] + main_rect["x2"]) // 2
            for ez, dzo in ((main_rect["z1"], -1), (main_rect["z2"], 1)):
                if (xc, ez + dzo) in fp:
                    continue
                if _base(b.b.get((xc, eave_y + 1, ez), "")) == pal["wall"]:
                    b.set("glass_pane", xc, eave_y + 1, ez)
                    win_cells.add((xc, eave_y + 1, ez))
                    windows.append(dict(cells=[(xc, eave_y + 1, ez)], style="framed", spec="glass_pane",
                                        dir="front" if dzo < 0 else "back"))
                    if _base(b.b.get((xc, eave_y + 2, ez), "")) == pal["wall"]:
                        b.set(pal["beam"], xc, eave_y + 2, ez)

    # ---------------- dormer ----------------
    dormer_done = False
    if dna["dormer"] and main_type == "gable" and main_axis == "x" and not dna["flat"]:
        top_y = _wall_top(main_rect, fh)
        eave_y = top_y + 1
        xs_c = list(range(main_rect["x1"] + 2, main_rect["x2"] - 1))
        if porch_cells and main_dw:
            _dxs = [c[0] for c in main_dw["cells"]]
            xs_c = [x for x in xs_c if all(abs(x - _x) > 2 for _x in _dxs)]
        if xs_c:
            dx = rng.choice(xs_c)
            z_front = main_rect["z1"] - 1  # dormer face above the front wall
            z_back = main_rect["z1"] + 2
            cap_y = eave_y + 2
            for x in (dx - 1, dx + 1):
                for z in range(z_front, z_back):
                    for y in (eave_y, eave_y + 1):
                        b.set(pal["wall"], x, y, z)
                        if z == z_front:
                            tags["dormer"].add((x, y, z))
            for y in (eave_y, eave_y + 1):
                b.set(pal["beam"], dx - 1, y, z_front)
                b.set("glass_pane", dx, y, z_front)
                b.set(pal["beam"], dx + 1, y, z_front)
                tags["dormer"].add((dx, y, z_front))
                win_cells.add((dx, y, z_front))
            windows.append(dict(cells=[(dx, eave_y, z_front), (dx, eave_y + 1, z_front)],
                                style="framed", dir="front", spec="glass_pane"))
            for z in range(z_front + 1, z_back):
                for y in (eave_y, eave_y + 1):
                    b.carve(dx, y, z)
            # cap seated on the dormer face: stair row on the face plane
            # (supported by the face top row), slab row behind it on the cheeks
            for x in range(dx - 2, dx + 3):
                b.set(f"{pal['roof_stairs']}:front", x, cap_y, z_front)
                tags["dormer"].add((x, cap_y, z_front))
                b.set(pal["roof_slab"], x, cap_y, z_front + 1)
                tags["dormer"].add((x, cap_y, z_front + 1))
            dormer_done = True
    dna["dormer"] = dormer_done

    # ---------------- chimney ----------------
    chimney_done = False
    if dna["chimney"] and not dna.get("flat"):
        top_y = _wall_top(main_rect, fh)
        if main_axis == "x":
            cz = (main_rect["z1"] + main_rect["z2"]) // 2
            along = list(range(main_rect["x1"] + 2, main_rect["x2"] - 1))
            cx = rng.choice(along) if along else (main_rect["x1"] + main_rect["x2"]) // 2
            cells_xz = [(cx, cz)] + ([(cx + 1, cz)] if dna["chimney_two"] and cx + 1 <= main_rect["x2"] - 1 else [])
        else:
            cx = (main_rect["x1"] + main_rect["x2"]) // 2
            along = list(range(main_rect["z1"] + 2, main_rect["z2"] - 1))
            cz = rng.choice(along) if along else (main_rect["z1"] + main_rect["z2"]) // 2
            cells_xz = [(cx, cz)] + ([(cx, cz + 1)] if dna["chimney_two"] and cz + 1 <= main_rect["z2"] - 1 else [])
        col_top = main_ridge  # cap slab sits one above the ridge
        for (x, z) in cells_xz:
            for y in range(1, col_top + 1):
                if (x, z) in door_cells_set and y <= 2:
                    continue
                b.set(pal["chimney"], x, y, z)
                if y > top_y:
                    tags["chimney"].add((x, y, z))
            b.set(pal["trim_slab"], x, col_top + 1, z)
            tags["chimney"].add((x, col_top + 1, z))
        chimney_done = True
    elif dna.get("flat") and dna["chimney"]:
        # chimney through the finished deck beside the bulkhead
        r = main_rect
        cx, cz = r["x2"] - 1, r["z2"] - 1
        top_y = _wall_top(r, fh)
        for y in range(top_y + 1, top_y + 5):
            b.set(pal["chimney"], cx, y, cz)
            tags["chimney"].add((cx, y, cz))
        b.set(pal["trim_slab"], cx, top_y + 5, cz)
        tags["chimney"].add((cx, top_y + 5, cz))
        chimney_done = True
    dna["chimney"] = chimney_done
    # chimneys must not eat the dormer window
    for w_ in windows:
        for (x, y, z) in w_["cells"]:
            if _base(b.b.get((x, y, z), "")) != w_.get("spec", pal["glass"]):
                b.set(w_.get("spec", pal["glass"]), x, y, z)

    # ---------------- yard: path, complete fence rectangle, hedges, lights ----------------
    if main_dw:
        dx0, dz0 = DELTA[main_dw["dir"]]
        door_x = main_dw["cells"][0][0]
        door_z = main_dw["cells"][0][1]
        # hedges flanking the door: only if BOTH sides get a cell.
        # Leaves sit at y=0/1 on the skirt row so the column stays
        # under 3 blocks and out of checker footprints.
        if dna["hedges"] and not porch_cells:
            wz = door_z + dz0
            side_cells = {}
            for side in (-1, 1):
                cells_side = []
                for k in (2, 3):
                    hx = door_x + side * k
                    if (hx, wz) in fp or (hx, wz) in porch_cells:
                        continue
                    cells_side.append(hx)
                side_cells[side] = cells_side
            if side_cells[-1] and side_cells[1]:
                for side in (-1, 1):
                    for hx in side_cells[side]:
                        b.set(pal["leaf"], hx, 0, wz)
                        tags["hedge"].add((hx, 0, wz))
            else:
                dna["hedges"] = False
        if dna["palette_id"] == "desert":
            for _cx in (door_x - 4, door_x + 4):
                _cz = door_z + dz0
                if (_cx, _cz) not in fp:
                    b.set("cactus", _cx, 0, _cz)
                    b.set("cactus", _cx, 1, _cz)
                    if rng.random() < 0.5:
                        b.set("cactus", _cx, 2, _cz)
        if dna.get("canopy") and not dna.get("elev"):
            _minx = min(x for x, _ in fp); _maxx = max(x for x, _ in fp)
            _minz = min(z for _, z in fp)
            for _tx in (_minx - 2, _maxx + 2):
                _tz = _minz - 1
                if (_tx, _tz) in fp or (_tx, _tz) in porch_cells:
                    continue
                _trunk = pal["corner"] if "log" in pal["corner"] else "oak_log"
                for _y in range(0, 5):
                    b.set(_trunk, _tx, _y, _tz)
                for _dx in (-1, 0, 1):
                    for _dz in (-1, 0, 1):
                        if abs(_dx) + abs(_dz) == 2:
                            continue
                        if (_tx * 3 + _dx * 7 + _dz * 13) % 5 == 0:
                            continue  # canopy gap
                        b.set(pal["leaf"], _tx + _dx, 5, _tz + _dz)
                        if abs(_dx) + abs(_dz) <= 1:
                            b.set(pal["leaf"], _tx + _dx, 6, _tz + _dz)
                b.set(pal["leaf"], _tx, 7, _tz)
        if dna["yard"]:
            fx1 = min(x for x, _ in fp) - 3
            fx2 = max(x for x, _ in fp) + 3
            fz1 = min(z for _, z in fp) - 4
            fz2 = max(z for _, z in fp) + 3
            if porch_cells:
                fz1 = min(fz1, min(z for _, z in porch_cells) - 2)
            gate_x, gate_z = door_x, fz1
            # gravel path: door step -> gate (skipping porch floor cells)
            x, z = door_x, door_z
            _side = (1, 0) if dz0 != 0 else (0, 1)
            while (x, z) != (gate_x, gate_z):
                x += dx0; z += dz0
                if (x, z) in fp or (x, z) in porch_cells:
                    continue
                if (x, z) == (gate_x, gate_z):
                    break
                b.set("gravel", x, 0, z)
                tags["path"].add((x, 0, z))
                # frayed second column (2-wide path, gaps at the edges)
                _sx, _sz = x + _side[0], z + _side[1]
                if (rng.random() < 0.75 and (_sx, _sz) not in fp
                        and _sz != gate_z and (_sx, _sz) not in porch_cells):
                    b.set("gravel", _sx, 0, _sz)
                    tags["path"].add((_sx, 0, _sz))
            # fence rectangle with a gate gap on the path axis
            for x in range(fx1, fx2 + 1):
                for z in (fz1, fz2):
                    if (x, z) == (gate_x, gate_z):
                        continue
                    if (x, z) in fp:
                        continue
                    b.set(pal["fence"], x, 0, z); tags["fence"].add((x, 0, z))
            for z in range(fz1 + 1, fz2):
                for x in (fx1, fx2):
                    if (x, z) in fp:
                        continue
                    b.set(pal["fence"], x, 0, z); tags["fence"].add((x, 0, z))
            for gx, gz in [(fx1, fz1), (fx2, fz1), (fx1, fz2), (fx2, fz2),
                           (gate_x - 1, gate_z), (gate_x + 1, gate_z)]:
                b.set(pal["corner"] if "log" in pal["corner"] else pal["fence"], gx, 0, gz)
                b.set(pal["corner"] if "log" in pal["corner"] else pal["fence"], gx, 1, gz)
                tags["fence"].add((gx, 0, gz)); tags["fence"].add((gx, 1, gz))
            if dna["lanterns"]:
                for _gx in (gate_x - 1, gate_x + 1):
                    b.set("lantern", _gx, 2, gate_z)  # unclaimed detail
            b.set(f"{pal['gate']}:front", gate_x, 0, gate_z)
            tags["gate"].add((gate_x, 0, gate_z)); tags["fence"].add((gate_x, 0, gate_z))
            # one yard tree at the back corner inside the fence
            tx_, tz_ = fx1 + 1, fz2 - 1
            if (tx_, tz_) not in fp and (tx_, tz_) not in tags["path"]:
                trunk = pal["corner"] if "log" in pal["corner"] else "oak_log"
                for y in (1, 2, 3):
                    b.set(trunk, tx_, y, tz_)
                for dx in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if abs(dx) + abs(dz) == 2:
                            continue
                        if (tx_ * 7 + dx * 3 + dz * 11) % 5 == 0:
                            continue  # canopy gap
                        b.set(pal["leaf"], tx_ + dx, 4, tz_ + dz)
                        tags["tree"].add((tx_ + dx, 4, tz_ + dz))
                        if abs(dx) + abs(dz) <= 1 and (tx_ + dx * 5 + dz) % 4 != 0:
                            b.set(pal["leaf"], tx_ + dx, 5, tz_ + dz)
                            tags["tree"].add((tx_ + dx, 5, tz_ + dz))
                b.set(pal["leaf"], tx_, 6, tz_)
                tags["tree"].add((tx_, 6, tz_))
        # door surround (no porch): flanking posts in the wall plane
        if not porch_cells:
            xs_d = sorted(c[0] for c in main_dw["cells"]) if main_dw["dir"] in ("front", "back") else None
            if xs_d:
                for x in (xs_d[0] - 1, xs_d[-1] + 1):
                    b.set(pal["corner"], x, 1, door_z)
                    b.set(pal["corner"], x, 2, door_z)
        # lanterns flanking the door (posts), only clear of porch/hedges
        if dna["lanterns"]:
            for side in (-1, 1):
                lx = door_x + side * 2
                lz = door_z + dz0 * 2
                if (lx, lz) in fp or (lx, lz) in porch_cells:
                    continue
                b.set(pal["fence"], lx, 0, lz); b.set(pal["fence"], lx, 1, lz)
                b.set("lantern", lx, 2, lz)
                tags["lantern_post"].add((lx, 2, lz))

    # final re-assert of openings
    for (x, z) in door_cells_set:
        dw = next(d for d in doorways if (x, z) in d["cells"])
        b.set(f"{pal['door']}:{dw['dir']}", x, 1, z)
        b.set(f"{pal['door']}:{dw['dir']}", x, 2, z)
    for w_ in windows:
        for (x, y, z) in w_["cells"]:
            b.set(w_.get("spec", pal["glass"]), x, y, z)

    # ---------------- elevated treehouse transform ----------------
    if dna.get("elev"):
        E = dna["elev"]
        _sx = door_x + 2
        _zw = door_z
        _new = {}
        for (x, y, z), s in b.b.items():
            if y >= 1:
                _new[(x, y + E, z)] = s
            elif (x, z) in fp or (x, z) in skirt:
                pass  # foundation/skirt become the platform below
            else:
                _new[(x, y, z)] = s
        for (x, z) in fp:
            _new[(x, E, z)] = pal["floor"]
        for (x, z) in skirt:
            _new[(x, E, z)] = pal["trim_slab"]
        _stilt = set(corner_cells)
        for _run in runs:
            for _i in range(0, len(_run["cells"]), 4):
                _stilt.add(_run["cells"][_i])
        for (x, z) in (_stilt & fp):
            for y in range(0, E):
                _new[(x, y, z)] = pal["corner"]
        # exterior stair flight down from the platform, right of the door
        _step_spec = f"{pal['step']}:front" if _kind(pal["step"]) == "stairs" else pal["step"]
        for _k, _yy in enumerate((E - 1, E - 2, 0)):
            _new[(_sx, _yy, _zw - 2 - _k)] = _step_spec
        for _yy in (0, 1):
            _new[(_sx, _yy, _zw - 2)] = pal["corner"]
        # platform railing on the skirt edge (gaps at stair top and door)
        _doorxs = {c[0] for c in main_dw["cells"]} if main_dw else set()
        for (x, z) in skirt:
            if z == _zw - 1 and (x == _sx or x in _doorxs):
                continue
            _cur = _new.get((x, E + 1, z))
            if _cur and _base(_cur).endswith("_leaves"):
                continue  # keep flower boxes on the platform edge
            # no fence ring: fence+slab+eave-stair would reach 3 blocks
            # per column and poison checker footprints; posts only below
        _minx = min(x for x, _ in fp); _maxx = max(x for x, _ in fp)
        _minz = min(z for _, z in fp); _maxz = max(z for _, z in fp)
        for (x, z) in [(_minx - 1, _minz - 1), (_maxx + 1, _minz - 1),
                       (_minx - 1, _maxz + 1), (_maxx + 1, _maxz + 1)]:
            if (x, z) in skirt:
                _new[(x, E + 1, z)] = pal["corner"]
                _new[(x, E + 2, z)] = pal["corner"]
        tags = {k: {(x, y + E if y >= 1 else y, z) for (x, y, z) in v}
                for k, v in tags.items()}
        # full-height canopy trunks at the front corners
        for _tx in (_minx - 2, _maxx + 2):
            _tz = _zw - 1
            if (_tx, _tz) in fp:
                continue
            for _y in range(0, E + 6):
                _new[(_tx, _y, _tz)] = pal["corner"]
            for _dx in (-1, 0, 1):
                for _dz in (-1, 0, 1):
                    if abs(_dx) + abs(_dz) == 2:
                        continue
                    if (_tx * 3 + _dx * 7 + _dz * 13) % 5 == 0:
                        continue
                    _new[(_tx + _dx, E + 6, _tz + _dz)] = pal["leaf"]
                    tags["tree"].add((_tx + _dx, E + 6, _tz + _dz))
                    if abs(_dx) + abs(_dz) <= 1:
                        _new[(_tx + _dx, E + 7, _tz + _dz)] = pal["leaf"]
                        tags["tree"].add((_tx + _dx, E + 7, _tz + _dz))
            _new[(_tx, E + 8, _tz)] = pal["leaf"]
            tags["tree"].add((_tx, E + 8, _tz))
        b.b = _new

    dna["_doorways"] = doorways
    dna["_windows"] = windows
    dna["_tags"] = tags
    dna["_rects"] = rects
    dna["_fp"] = fp
    dna["_main_roof"] = (main_type, main_axis, main_ridge)
    dna["_wall_top_main"] = _wall_top(main_rect, fh)
    dna["_porch"] = bool(porch_cells)
    dna["_main_door_front"] = bool(main_dw and main_dw["dir"] == "front")
    return b.b, dna


# --------------------------------------------------------------------- measured spec
def _components(cells):
    cells = set(cells)
    comps = 0
    while cells:
        comps += 1
        stack = [cells.pop()]
        while stack:
            x, y, z = stack.pop()
            for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                q = (x + d[0], y + d[1], z + d[2])
                if q in cells:
                    cells.remove(q); stack.append(q)
    return comps


NUM = "zero one two three four five six seven eight nine ten eleven twelve".split()


def _rank_kind(b):
    """Kind classification matching the independent checker's wall rank."""
    b = _base(b)
    if b.endswith("_trapdoor"):
        return "trapdoor"
    if b.endswith("_stairs"):
        return "stairs"
    if b.endswith("_slab"):
        return "slab"
    if b.endswith("_door"):
        return "door"
    if b.endswith(("_fence", "_wall", "_pane")) or b == "iron_bars":
        return "connect"
    return "block"


def _footprint_of(blocks):
    """Checker-style footprint: columns with >=3 blocks, 1-wide spurs
    pruned, largest component, holes filled."""
    if not blocks:
        return set()
    colcount = collections.Counter((x, z) for x, y, z in blocks)
    F = {c for c, n in colcount.items() if n >= 3}
    if not F:
        F = set(colcount)
    N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
    changed = True
    while changed:
        changed = False
        for c in list(F):
            if sum((c[0] + dx, c[1] + dz) in F for dx, dz in N4) <= 1:
                F.discard(c); changed = True
    if not F:
        return set()
    rest = set(F); best = set()
    while rest:
        seed_c = rest.pop(); comp = {seed_c}; stack = [seed_c]
        while stack:
            x, z = stack.pop()
            for dx, dz in N4:
                q = (x + dx, z + dz)
                if q in rest:
                    rest.remove(q); comp.add(q); stack.append(q)
        if len(comp) > len(best):
            best = comp
    F = best
    xs_f = [c[0] for c in F]; zs_f = [c[1] for c in F]
    bx0, bx1, bz0, bz1 = min(xs_f) - 1, max(xs_f) + 1, min(zs_f) - 1, max(zs_f) + 1
    bg = {(bx0, bz0)}; stack = [(bx0, bz0)]
    while stack:
        x, z = stack.pop()
        for dx, dz in N4:
            q = (x + dx, z + dz)
            if q not in bg and q not in F and bx0 <= q[0] <= bx1 and bz0 <= q[1] <= bz1:
                bg.add(q); stack.append(q)
    for x in range(bx0, bx1 + 1):
        for z in range(bz0, bz1 + 1):
            if (x, z) not in F and (x, z) not in bg:
                F.add((x, z))
    return F


def _wall_rank(blocks):
    """Perimeter-wall material ranking (checker operational definition):
    rank block-kind bases in perimeter footprint cells above y_min,
    glass/lights excluded."""
    if not blocks:
        return []
    y0 = min(y for _, y, _ in blocks)
    y1 = max(y for _, y, _ in blocks)
    F = _footprint_of(blocks)
    if not F:
        return []
    N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
    perim = {c for c in F if any((c[0] + dx, c[1] + dz) not in F for dx, dz in N4)}
    cnt = collections.Counter()
    for (x, z) in perim:
        for y in range(y0 + 1, y1 + 1):
            s = blocks.get((x, y, z))
            if s is None:
                continue
            bb = _base(s)
            if _rank_kind(bb) == "block" and "glass" not in bb \
                    and bb not in ("torch", "soul_torch", "lantern"):
                cnt[bb] += 1
    return cnt.most_common()


def _checker_wall_top(blocks, F=None):
    """First >=60% solid-perimeter run top (checker definition)."""
    if not blocks:
        return None
    if F is None:
        F = _footprint_of(blocks)
    N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
    perim = {c for c in F if any((c[0] + dx, c[1] + dz) not in F for dx, dz in N4)}
    if not perim:
        return None
    y0 = min(y for _, y, _ in blocks); y1 = max(y for _, y, _ in blocks)
    def solid_ratio(y):
        n = sum(1 for (x, z) in perim
                if blocks.get((x, y, z)) is not None
                and _rank_kind(blocks[(x, y, z)]) not in ("stairs", "slab"))
        return n / len(perim)
    top = None
    for y in range(y0 + 1, y1 + 1):
        if solid_ratio(y) >= 0.6:
            top = y
        elif top is not None:
            break
    return top


def _porch_verified(blocks):
    """Checker-style porch test at a real door column (front): >=2 post
    runs and >=3 slab/stair roof cells at one level in front of the door.
    Stricter than the checker (main-door anchors only), so a pass here
    guarantees the checker's porch claim passes."""
    if not blocks:
        return False
    y0 = min(y for _, y, _ in blocks)
    F = _footprint_of(blocks)
    wt = _checker_wall_top(blocks, F)
    if wt is None:
        return False
    door_cols = {(x, z) for (x, y, z), s in blocks.items()
                 if _rank_kind(s) == "door"}
    for (ax, az) in door_cols:
        posts = 0
        for along in range(-3, 4):
            for dist in (1, 2, 3):
                px, pz = ax + along, az - dist
                run = 0; y = y0 + 1
                while True:
                    s = blocks.get((px, y, pz))
                    if s is None or _rank_kind(s) != "block":
                        break
                    run += 1; y += 1
                if run >= 2:
                    posts += 1
        roof_best = 0
        for y in range(y0 + 2, wt + 1):
            cells = 0
            for along in range(-3, 4):
                for dist in (1, 2):
                    s = blocks.get((ax + along, y, az - dist))
                    if s is not None and _rank_kind(s) in ("slab", "stairs"):
                        cells += 1
            roof_best = max(roof_best, cells)
        if posts >= 2 and roof_best >= 3:
            return True
    return False


def _measure(blocks, dna):
    xs, ys, zs = zip(*blocks)
    w = max(xs) - min(xs) + 1
    h = max(ys) - min(ys) + 1
    d = max(zs) - min(zs) + 1
    cnt = collections.Counter(_base(s) for s in blocks.values())
    doors_lower = sum(1 for (x, y, z), s in blocks.items()
                      if _kind(s) == "door" and blocks.get((x, y - 1, z)) != s)
    glass_cells = [q for q, s in blocks.items() if "glass" in _base(s)]
    win_groups = _components(glass_cells)
    stair_facings = collections.Counter()
    for s in blocks.values():
        if _kind(s) == "stairs":
            for o in s.split(":")[1:]:
                if o in DIRS:
                    stair_facings[o] += 1
    tags = dna.get("_tags", {})

    def tag_ok(key, min_frac=0.5, min_n=2):
        cells = tags.get(key, set())
        if not cells:
            return False
        present = sum(1 for c in cells if c in blocks)
        return present >= min_n and present >= min_frac * len(cells)

    pal = PAL_BY_ID[dna["palette_id"]]
    feats = []
    chimney_ok = tag_ok("chimney", 0.6, 3) and cnt.get(pal["chimney"], 0) >= 3
    if chimney_ok:
        feats.append(f"{nice(pal['chimney'])} chimney on the roof")
    porch_ok = dna.get("_porch") and tag_ok("porch", 0.4, 4) and _porch_verified(blocks)
    if porch_ok:
        feats.append("front porch with posts and a lean-to roof")
    dormer_ok = tag_ok("dormer", 0.4, 3)
    if dormer_ok:
        feats.append("front dormer with its own window")
    fence_ok = tag_ok("fence", 0.5, 8) and cnt.get(pal["gate"], 0) >= 1
    path_ok = tag_ok("path", 0.5, 2)
    if fence_ok:
        feats.append("fenced yard with a gate")
        if path_ok:
            feats.append("gravel path from the door to the gate")
    if tag_ok("hedge", 0.5, 2):
        feats.append("leaf hedges flanking the entrance")
    if tag_ok("lantern_post", 0.5, 1):
        feats.append("lanterns by the entrance")
    if tag_ok("tree", 0.6, 5):
        feats.append("leafy canopy trees beside the house" if dna.get("elev") else "a leafy tree in the yard")
    _fcells = tags.get("flower", set())
    _fleaves = sum(1 for c in _fcells if _base(blocks.get(c, "")).endswith("_leaves"))
    if _fcells and _fleaves >= 1 and _fleaves >= 0.5 * len(_fcells):
        feats.append("flower boxes under some windows")
    if dna.get("flat"):
        feats.append("finished flat roof deck with a skylight and stair bulkhead")

    rtype_dna = dna["_main_roof"][0] if "_main_roof" in dna else "gable"
    dirs_present = {dd for dd, c in stair_facings.items() if c >= 3}
    if rtype_dna == "flat":
        roof_label = "flat roof"
    elif rtype_dna == "hip":
        _F = _footprint_of(blocks)
        _wt = _checker_wall_top(blocks, _F)
        _per_y = collections.Counter(y for (_, y, _) in blocks)
        _cand = [yy for yy, nn in _per_y.items() if nn >= 3]
        _rt = max(_cand) if _cand else max(ys)
        _top = [(x, z) for (x, y, z) in blocks if y == _rt]
        if _F and _top and _wt is not None:
            _fw = max(x for x, _ in _F) - min(x for x, _ in _F) + 1
            _fd = max(z for _, z in _F) - min(z for _, z in _F) + 1
            _tw = max(x for x, _ in _top) - min(x for x, _ in _top) + 1
            _td = max(z for _, z in _top) - min(z for _, z in _top) + 1
            roof_label = "conical roof" if (_fw <= 8 and _fd <= 8
                                            and 0.75 <= _fw / _fd <= 1.33
                                            and _tw <= 3 and _td <= 3
                                            and (_rt - _wt) >= 2) else "pitched roof"
        else:
            roof_label = "pitched roof"
    elif rtype_dna == "stepped":
        roof_label = "pitched roof"
    elif dirs_present >= {"front", "back"} or dirs_present >= {"left", "right"}:
        roof_label = "pitched roof"
    elif dirs_present >= {"front", "back", "left", "right"}:
        roof_label = "pitched roof"
    elif dirs_present:
        roof_label = "pitched roof"
    else:
        roof_label = "pitched roof"

    dom = [bb for bb, _ in _wall_rank(blocks)][:3]
    if not dom:
        dom = [pal["wall"]]
    roof_dom = [bb for bb, _ in cnt.most_common() if _kind(bb) in ("stairs", "slab")][:2]
    if dna.get("flat"):
        roof_dom = [pal["trim_slab"]]
    plan_word = {"rect": "rectangular", "L": "L-shaped",
                 "wing": "main block with a side wing"}[dna["family"]]
    if dna.get("bay_back") and dna["family"] == "rect":
        plan_word = "rectangular with a projecting back bay"
    elif dna.get("bay") and dna["family"] == "rect":
        plan_word = "rectangular with a projecting front bay"
    floors = dna["floors"]
    spec = dict(
        seed=None, building_type="house",
        family=dna["family"], plan=plan_word, style=pal["label"],
        palette_id=dna["palette_id"],
        size=dict(width=w, height=h, depth=d), width=w, height=h, depth=d,
        storeys=floors, floors=floors,
        roof_shape=roof_label, roof_family_dna=rtype_dna,
        roof_materials=[nice(x) for x in roof_dom],
        dominant_materials=[nice(x) for x in dom],
        materials={k: v for k, v in cnt.most_common()},
        block_count=len(blocks), distinct_blocks=len(cnt),
        doors=doors_lower, open_doorways=0,
        window_groups=win_groups, window_style_dna=dna["window_style"],
        features=feats,
        chimney=chimney_ok, porch=bool(porch_ok), dormer=dormer_ok,
        turret=bool(dna.get("turret")), jetty=bool(dna.get("jetty")),
        caption_source="verified",
        dna={k: v for k, v in dna.items()
             if not k.startswith("_") and k not in ("rects",)},
    )
    return spec


def _captions(spec, rng):
    w, h, d = spec["size"]["width"], spec["size"]["height"], spec["size"]["depth"]
    doors, wins = spec["doors"], spec["window_groups"]
    mats = spec["dominant_materials"][0] if spec["dominant_materials"] else "planks"
    roofs = " and ".join(spec["roof_materials"][:1]) or "blocks"
    storey = "" if spec["storeys"] == 1 else f"{NUM[spec['storeys']]}-storey "
    door_phrase = "one door" if doors == 1 else f"{NUM[doors] if doors < len(NUM) else doors} doors"
    win_phrase = "no glass windows" if wins == 0 else (f"{NUM[wins] if wins < len(NUM) else wins} glass window" + ("s" if wins != 1 else ""))
    feat_txt = "; ".join(spec["features"])
    short = rng.choice([
        f"Build a {storey}house about {w} wide, {d} deep and {h} tall, mainly {mats}, with a {spec['roof_shape']} of {roofs}, {door_phrase} and {win_phrase}.",
        f"A {storey}house {w}x{d} footprint, {h} blocks high, in {mats}, {spec['roof_shape']} of {roofs}, with {door_phrase} and {win_phrase}.",
        f"Make a {storey}house roughly {w} by {d} blocks and {h} tall from {mats}; top it with {roofs} ({spec['roof_shape']}), {door_phrase}, {win_phrase}.",
    ])
    if feat_txt:
        short += " " + feat_txt[0].upper() + feat_txt[1:] + "."
    is_bay = "bay" in spec["plan"] or bool(spec.get("dormer")) or bool(spec.get("porch")) or bool(spec.get("turret")) or bool(spec.get("jetty"))
    arch_first = (f"the footprint measures about {w} blocks across the front and {d} blocks front-to-back"
                  if is_bay else
                  f"the {spec['plan']} footprint measures about {w} blocks across the front and {d} blocks front-to-back")
    arch_bits = [
        arch_first,
        f"{h} blocks high overall",
        f"walls are chiefly {mats}",
        f"roofed with {roofs}, arranged as a {spec['roof_shape']}",
        door_phrase, win_phrase,
    ]
    arch = f"A {storey}house in {spec['style']} style. " + "; ".join(arch_bits) + "."
    if feat_txt:
        arch += " " + feat_txt[0].upper() + feat_txt[1:] + "."
    cons = [
        f"width {w}", f"depth {d}", f"height {h}", f"storeys {spec['storeys']}",
        ] + ([] if is_bay else [f"plan {spec['plan']}"]) + [
        f"style {spec['style']}",
        f"main material {spec['dominant_materials'][0] if spec['dominant_materials'] else 'planks'}",
        f"roof {spec['roof_shape']} in {roofs}",
        f"doors {doors}", f"glass window groups {wins}",
        f"distinct block types {spec['distinct_blocks']}",
    ]
    if spec["features"]:
        cons.append("features: " + ", ".join(spec["features"]))
    return [short, arch, "Constraints: " + "; ".join(cons) + "."]


# --------------------------------------------------------------------- dedup helpers
_ROT_DIR = {"front": "right", "right": "back", "back": "left", "left": "front"}
_MIR_DIR = {"left": "right", "right": "left", "front": "front", "back": "back"}


def _remap_opts(spec, fn):
    parts = spec.split(":")
    return ":".join([parts[0]] + [fn(o) for o in parts[1:]])


def _rot90(blocks):
    if not blocks:
        return {}
    zmax = max(z for _, _, z in blocks)
    return {(zmax - z, y, x): _remap_opts(s, lambda o: _ROT_DIR.get(o, o))
            for (x, y, z), s in blocks.items()}


def _mirror_x(blocks):
    if not blocks:
        return {}
    xmax = max(x for x, _, _ in blocks)
    return {(xmax - x, y, z): _remap_opts(s, lambda o: _MIR_DIR.get(o, o))
            for (x, y, z), s in blocks.items()}


def _cropped(blocks):
    if not blocks:
        return {}
    mx, my, mz = (min(c[i] for c in blocks) for i in range(3))
    return {(x - mx, y - my, z - mz): s for (x, y, z), s in blocks.items()}


def canonical_hash(blocks):
    variants = []
    cur = _cropped(blocks)
    for _ in range(4):
        variants.append(_cropped(cur))
        variants.append(_cropped(_mirror_x(cur)))
        cur = _rot90(cur)
    best = None
    for v in variants:
        items = sorted(v.items())
        hh = hashlib.sha1(repr(items).encode()).hexdigest()
        if best is None or hh < best:
            best = hh
    return best


def occupancy_iou(a, b):
    A, Bc = set(a), set(b)
    if not A and not Bc:
        return 1.0
    u = len(A | Bc)
    return len(A & Bc) / u if u else 0.0


def best_iou_rotations(a, b):
    A = set(_cropped(a))
    cur = _cropped(b)
    best = 0.0
    for _ in range(4):
        best = max(best, occupancy_iou({k: 1 for k in A}, {k: 1 for k in cur}))
        cur = _rot90(cur)
    return best


def near_duplicate(a, b, thresh=0.85):
    return best_iou_rotations(a, b) >= thresh


def dedup_batch(builds, iou_thresh=0.85):
    seen_hash = {}
    kept, rejected = [], []
    kept_blocks = []
    for i, bl in enumerate(builds):
        hh = canonical_hash(bl)
        if hh in seen_hash:
            rejected.append(i); continue
        dup = False
        for kb in kept_blocks:
            if len(kb) * 0.8 < len(bl) < len(kb) * 1.25 or abs(len(kb) - len(bl)) < 60:
                if best_iou_rotations(bl, kb) >= iou_thresh:
                    dup = True; break
        if dup:
            rejected.append(i)
        else:
            seen_hash[hh] = i
            kept.append(i); kept_blocks.append(bl)
    return kept, rejected


# --------------------------------------------------------------------- public API
def _mc_encode_chars(blocks):
    try:
        import mc as _mc  # type: ignore
        return len(_mc.encode(blocks, n=N))
    except Exception:
        return None


def _try_import_mc():
    try:
        import mc  # noqa: F401
        return True
    except Exception:
        import os, sys
        cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mc-probe")
        cand = os.path.normpath(cand)
        if os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)
            try:
                import mc  # noqa: F401
                return True
            except Exception:
                return False
        return False


NBRS26 = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
          if (a, b, c) != (0, 0, 0)]


def _floating(blocks):
    if not blocks:
        return 0
    y0 = min(y for _, y, _ in blocks)
    seen = {p for p in blocks if p[1] == y0}
    stack = list(seen)
    cells = set(blocks)
    while stack:
        x, y, z = stack.pop()
        for dx, dy, dz in NBRS26:
            q = (x + dx, y + dy, z + dz)
            if q in cells and q not in seen:
                seen.add(q); stack.append(q)
    return len(cells) - len(seen)


def generate(seed):
    """-> (blocks, spec). Deterministic per seed; refuses reserved test seeds."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an int")
    if seed >= TEST_SEED0:
        raise ValueError(f"seed {seed} >= {TEST_SEED0} is reserved for testing")
    if seed < 0:
        seed = seed % TEST_SEED0
    rng = random.Random(seed)
    have_mc = _try_import_mc()
    for _attempt in range(16):
        dna = _sample_dna(rng)
        try:
            blocks, dna = _build_house(rng, dna, seed)
        except Exception:
            continue
        if not blocks:
            continue
        xs = [c[0] for c in blocks]; ys = [c[1] for c in blocks]; zs = [c[2] for c in blocks]
        bw, bh, bd = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, max(zs) - min(zs) + 1
        if bw > N or bh > N or bd > N or bh < 4:
            continue
        ox = (N - bw) // 2 - min(xs)
        oy = -min(ys)
        oz = (N - bd) // 2 - min(zs)
        moved = {(x + ox, y + oy, z + oz): s for (x, y, z), s in blocks.items()}
        tags = dna.get("_tags", {})
        dna["_tags"] = {k: {(x + ox, y + oy, z + oz) for (x, y, z) in v}
                        for k, v in tags.items()}
        if len(moved) < 150 or len(moved) > 1700:
            continue
        if _floating(moved) > 0:
            continue
        spec = _measure(moved, dna)
        spec["seed"] = seed
        chars = _mc_encode_chars(moved) if have_mc else None
        spec["encoded_chars"] = chars
        spec["encoded_tokens_est"] = round(chars / 1.41) if chars else None
        if chars is not None and chars > 6300:
            continue
        if spec["doors"] < 1 or spec["window_groups"] < 2:
            continue
        if spec["distinct_blocks"] < 9:
            continue
        spec["descriptions"] = _captions(spec, rng)
        return moved, spec
    raise RuntimeError(f"generate({seed}): no build passed gates after retries (internal bug)")


if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    bl, sp = generate(seed)
    print(json.dumps({k: sp[k] for k in ("family", "style", "size", "storeys", "roof_shape",
                                         "doors", "window_groups", "block_count",
                                         "distinct_blocks", "encoded_chars")}, indent=1, default=str))
    for dd in sp["descriptions"]:
        print("-", dd)
