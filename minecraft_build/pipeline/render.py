"""Fast Minecraft-style renderer for mc-probe builds (numpy + Pillow, no browser/GPU).

Drop-in replacement for mc-probe/render.py: same `render(blocks, view, n=...)`,
`render_views`, `W/H/SS` globals (mutating them still works, as hard.py does),
`camera(blocks, view, n)` and `with_info` visibility contract. Adds:
  * caching everywhere (JSON/models/blockstates, a global texture bank, and a
    per-(spec,neighbours) quad *template* cache) plus vectorised projection
    and a two-pass rasteriser -> several times faster than the original;
  * proper translucency: opaque/cutout pass, then back-to-front translucent
    pass with alpha blending (tinted/stained glass, ice now look right);
  * robustness: a texture ref without '#' (heavy_core's "all") and any missing
    texture no longer crash the whole render (missingno fallback);
  * fallback cubes for blocks with no model geometry (chest, water, ...) so
    they never silently vanish if a caller bypasses mc.parse;
  * camera variety + metadata for training: `render_meta(...)`, arbitrary
    yaw/pitch/dist/fov cameras, lighting/background/ground choices, sizes
    snapped to multiples of 40px (<=1024), and `render_batch` (multiprocessing)
    / `make_dataset` for thousands of pictures;
  * swappable textures: `textures="mojang"` (default, real .mcassets),
    `"procedural"` (our original generated set in textures_procedural/, no
    Mojang pixels), or a folder of `<name>.png` replacements.

     python3 render.py build.mcb out.png [front|back|top|left|all]
     python3 render.py --batch ...          (see README)

World mapping: build x -> Minecraft east, build y -> up, build z (front->back) -> north.
So the front of a build faces south and the default camera stands south-east of it.
"""
import colorsys
import functools
import hashlib
import json
import math
import os
import random
import sys
import time
import zlib
import numpy as np
from PIL import Image
import mcformat as mc

ROOT = os.path.dirname(os.path.abspath(__file__))


def _find_assets():
    for cand in (os.environ.get("MC_ASSETS"), os.path.join(ROOT, ".mcassets"),
                 os.path.join(ROOT, "..", "mc-probe", ".mcassets")):
        if cand and os.path.isdir(os.path.join(cand, "blockstates")):
            return cand
    return os.path.join(ROOT, ".mcassets")


ASSETS = _find_assets()
W, H, SS = 640, 480, 2            # legacy defaults (callers may mutate W/H/SS; honoured when size/ss not passed)
FOV = 55.0                        # vertical FOV for the legacy presets (Minecraft default 70; less distortion)
VIEWS = {                         # yaw: degrees from the front toward the right side; pitch: degrees down
    "front": (35, 28), "back": (215, 28), "top": (35, 62), "left": (-35, 28),
    "right": (125, 28), "iso": (45, 35), "low": (25, 10), "high": (35, 75),
}
GRASS = (0x91, 0xBD, 0x59)      # plains biome tints
FOLIAGE = (0x77, 0xAB, 0x2F)
TINTS = {"grass_block": GRASS, "oak_leaves": FOLIAGE, "spruce_leaves": (0x61, 0x99, 0x61),
         "birch_leaves": (0x80, 0xA7, 0x55), "ground": GRASS}
SKY_TOP, SKY_HORIZON = np.array([121, 166, 255]) / 255, np.array([196, 218, 255]) / 255
LIGHTING = {  # name -> (sky_top, sky_horizon, exposure, fog_density_scale)
    "day": ((121, 166, 255), (196, 218, 255), 1.0, 1.0),
    "overcast": ((148, 158, 168), (192, 196, 200), 0.88, 1.8),
    "dusk": ((72, 84, 146), (250, 172, 108), 0.92, 1.15),
    "night": ((8, 12, 30), (32, 42, 72), 0.55, 1.3),
    "sunset": ((96, 90, 170), (248, 150, 92), 0.95, 1.1),
}
DIR_VEC = {"north": (0, 0, -1), "south": (0, 0, 1), "east": (1, 0, 0), "west": (-1, 0, 0),
           "up": (0, 1, 0), "down": (0, -1, 0)}
VEC_DIR = {v: k for k, v in DIR_VEC.items()}
MC_DIR = {"front": "south", "back": "north", "left": "west", "right": "east"}
OPP = {"north": "south", "south": "north", "east": "west", "west": "east"}
CCW = {"north": "west", "west": "south", "south": "east", "east": "north"}
# face corners as seen from outside: TL, TR, BR, BL (f = from, t = to)
CORNERS = {
    "north": lambda f, t: [(t[0], t[1], f[2]), (f[0], t[1], f[2]), (f[0], f[1], f[2]), (t[0], f[1], f[2])],
    "south": lambda f, t: [(f[0], t[1], t[2]), (t[0], t[1], t[2]), (t[0], f[1], t[2]), (f[0], f[1], t[2])],
    "west": lambda f, t: [(f[0], t[1], f[2]), (f[0], t[1], t[2]), (f[0], f[1], t[2]), (f[0], f[1], f[2])],
    "east": lambda f, t: [(t[0], t[1], t[2]), (t[0], t[1], f[2]), (t[0], f[1], f[2]), (t[0], f[1], t[2])],
    "up": lambda f, t: [(f[0], t[1], f[2]), (t[0], t[1], f[2]), (t[0], t[1], t[2]), (f[0], t[1], t[2])],
    "down": lambda f, t: [(f[0], f[1], t[2]), (t[0], f[1], t[2]), (t[0], f[1], f[2]), (f[0], f[1], f[2])],
}


def default_uv(face, f, t):
    return {"down": [f[0], 16 - t[2], t[0], 16 - f[2]], "up": [f[0], f[2], t[0], t[2]],
            "north": [16 - t[0], 16 - t[1], 16 - f[0], 16 - f[1]], "south": [f[0], 16 - t[1], t[0], 16 - f[1]],
            "west": [f[2], 16 - t[1], t[2], 16 - f[1]], "east": [16 - t[2], 16 - t[1], 16 - f[2], 16 - f[1]]}[face]


# ------------------------------------------------------------------ assets (cached)

@functools.lru_cache(maxsize=None)
def _json_cached(*p):
    path = os.path.join(ASSETS, *p)
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: run `python3 fetch_assets.py` first")
    with open(path) as fh:
        return json.load(fh)


def _json(*p):
    return _json_cached(*p)


def _strip(name):
    return name.removeprefix("minecraft:").removeprefix("block/")


@functools.lru_cache(maxsize=None)
def model(name):
    """Resolve a block model: merged textures + elements (with parent inheritance)."""
    d = _json("models", "block", _strip(name) + ".json")
    tex, elems = {}, None
    if "parent" in d and _strip(d["parent"]) not in ("block", "thin_block"):
        ptex, elems = model(d["parent"])
        tex.update(ptex)
    tex.update(d.get("textures", {}))
    if "elements" in d:
        elems = d["elements"]
    return tex, elems


def resolve_tex(tex, ref):
    """Resolve a texture ref to a plain name. Handles '#key', dict sprites, and
    bare keys used without '#' (Mojang's heavy_core faces say "all", not "#all")."""
    for _ in range(10):
        if isinstance(ref, dict):
            ref = ref.get("sprite", "missingno")
        if ref.startswith("#"):
            ref = tex.get(ref[1:], "missingno")
        elif ref in tex and tex[ref] != ref:
            ref = tex[ref]
        else:
            return _strip(str(ref))
    return _strip(str(ref))


def _force_translucent(tex, ref):
    seen = set()
    for _ in range(10):
        if isinstance(ref, dict):
            if ref.get("force_translucent"):
                return True
            ref = ref.get("sprite", "missingno")
        if ref.startswith("#"):
            if ref[1:] in seen:
                break
            seen.add(ref[1:]); ref = tex.get(ref[1:], "missingno")
        elif ref in tex and tex[ref] != ref:
            ref = tex[ref]
        else:
            return False
    return False


# ------------------------------------------------------------------ texture banks

def _load_png_array(path):
    im = Image.open(path).convert("RGBA")
    w, h = im.size
    if h > w:
        im = im.crop((0, 0, w, w))  # animated strip: first frame
    if im.size != (16, 16):
        im = im.resize((16, 16), Image.NEAREST)
    return np.asarray(im, np.float32) / 255.0


def _missingno_array():
    a = np.zeros((16, 16, 4), np.float32)
    yy, xx = np.mgrid[0:16, 0:16]
    a[(xx // 4 + yy // 4) % 2 == 0] = (1, 0, 1, 1); a[(xx // 4 + yy // 4) % 2 == 1] = (0.1, 0.1, 0.1, 1)
    return a


class TextureBank:
    """All textures for one source, loaded once and kept as a stacked array.

    source: "mojang" (.mcassets textures), "procedural" (textures_procedural/
    pack generated by procedural.py, generated in-memory if a name is absent),
    or a folder path of `<name>.png` replacements (missing names fall back to
    the procedural generator; record them in .missing).
    """

    def __init__(self, source="mojang"):
        self.source = source
        key = source if source in ("mojang", "procedural") else os.path.abspath(source)
        self.key = key
        self.index, self.tex, self.kind, self.missing = {}, [], [], []
        self._load_one("missingno", force_missingno=True)
        self._load_one("white", arr=np.ones((16, 16, 4), np.float32))

    def _classify(self, a):
        al = a[..., 3]
        if (al >= 0.999).all():
            return "opaque"
        if ((al > 0.001) & (al < 0.999)).any():
            return "translucent"
        return "cutout"

    def _load_one(self, name, arr=None, force_missingno=False):
        name = _strip(name)
        if name in self.index:
            return self.index[name]
        if arr is None:
            arr = None
            if self.source == "mojang":
                p = os.path.join(ASSETS, "textures", "block", name + ".png")
                if os.path.exists(p):
                    arr = _load_png_array(p)
                else:
                    self.missing.append(name)
            elif self.source == "procedural":
                p = os.path.join(ROOT, "textures_procedural", name + ".png")
                if os.path.exists(p):
                    arr = _load_png_array(p)
                else:
                    try:
                        import procedural
                        arr = _load_png_array_from_image(procedural.generate(name))
                    except Exception:
                        self.missing.append(name + " (procedural.py not found)")
            else:  # folder of replacements
                p = os.path.join(os.path.abspath(self.source), name + ".png")
                if os.path.exists(p):
                    arr = _load_png_array(p)
                else:
                    self.missing.append(name)
                    try:
                        import procedural
                        arr = _load_png_array_from_image(procedural.generate(name))
                    except Exception:
                        pass  # arr stays None -> missingno below
            if arr is None or force_missingno:
                arr = _missingno_array()
        self.index[name] = len(self.tex)
        self.tex.append(arr)
        self.kind.append(self._classify(arr))
        return self.index[name]

    def get(self, name):
        return self._load_one(_strip(name))

    def stack(self):
        if not hasattr(self, "_stack") or len(self._stack) != len(self.tex):
            self._stack = np.stack(self.tex) if self.tex else np.zeros((0, 16, 16, 4), np.float32)
        return self._stack


def _load_png_array_from_image(im):
    if im.size != (16, 16):
        im = im.resize((16, 16), Image.NEAREST)
    return np.asarray(im.convert("RGBA"), np.float32) / 255.0


_BANKS = {}


def get_bank(source=None):
    if source is None:
        source = os.environ.get("MC_TEXTURES", "mojang")
    key = source if source in ("mojang", "procedural") else os.path.abspath(source)
    if key not in _BANKS:
        _BANKS[key] = TextureBank(source)
    return _BANKS[key]


class Atlas:  # legacy name; wraps the (cached, global) bank for the mojang source by default
    def __init__(self, source=None):
        self.bank = get_bank(source)
        self.index, self.tex = self.bank.index, self.bank.tex

    def get(self, name):
        return self.bank.get(name)

    def stack(self):
        return self.bank.stack()


# ------------------------------------------------------------------ blockstates

def _blockstate(file):
    return _json("blockstates", file + ".json")


@functools.lru_cache(maxsize=None)
def _default_model_cached(file):
    d = _blockstate(file)
    vs = list(d["variants"].values()) if "variants" in d else [p["apply"] for p in d["multipart"]]
    v = vs[0]
    return (v[0] if isinstance(v, list) else v)["model"]


def _default_model(file):
    return _default_model_cached(file)


@functools.lru_cache(maxsize=None)
def has_geometry(file):
    try:
        return bool(model(_default_model_cached(file))[1])
    except (SystemExit, KeyError, FileNotFoundError, OSError):
        return False


@functools.lru_cache(maxsize=None)
def _base_cached(spec):
    return spec.split(":")[0]


@functools.lru_cache(maxsize=None)
def _kind_cached(spec):
    return mc.kind(spec)


def base_of(spec):
    return _base_cached(spec)


def kind_of(spec):
    return _kind_cached(spec)


@functools.lru_cache(maxsize=None)
def full_opaque(b, source_key="mojang"):
    """True for blocks that are one opaque full cube (they hide neighbour faces and cast AO)."""
    bank = _BANKS.get(source_key)
    if bank is None:
        bank = get_bank(source_key)
    try:
        tex, elems = model(_default_model_cached(b))
    except Exception:
        return False
    if not elems or not all(e["from"] == [0, 0, 0] and e["to"] == [16, 16, 16] for e in elems):
        return False
    for e in elems[:1]:  # base element must be fully opaque (overlays like grass sides may be cutout)
        if len(e["faces"]) < 6:
            return False
        for fd in e["faces"].values():
            tid = bank.get(resolve_tex(tex, fd["texture"]))
            if bank.kind[tid] != "opaque":
                return False
    return True


def is_opaque_full(spec, source_key="mojang"):
    return spec is not None and kind_of(spec) == "block" and full_opaque(base_of(spec), source_key)


def occludes_ao(spec, source_key="mojang"):
    return spec is not None and (full_opaque(base_of(spec), source_key) or base_of(spec).endswith("_leaves"))


def state_props(blocks, pos, n):
    """Map a build cell to (blockstate file, {property: value}). (Same rules as the original.)"""
    spec = blocks[pos]
    b, opts = base_of(spec), spec.split(":")[1:]
    k = kind_of(spec)
    x, y, z = pos
    nb = {"north": (x, y, z + 1), "south": (x, y, z - 1), "east": (x + 1, y, z), "west": (x - 1, y, z)}
    dirs = [MC_DIR[o] for o in opts if o in MC_DIR]
    props = {}
    if k == "connect":
        for d, p in nb.items():
            s = blocks.get(p)
            sk = s is not None and kind_of(s) == "connect"
            same = sk and (("fence" in b) == ("fence" in s)) and (("_wall" in b) == ("_wall" in s))
            pane = sk and b.endswith(("_pane", "iron_bars")) and base_of(s).endswith(("_pane", "iron_bars"))
            ok = same or pane or is_opaque_full(s) or (b.endswith("_pane") and s is not None and base_of(s).endswith("glass"))
            props[d] = ("low" if ok else "none") if b.endswith("_wall") else ("true" if ok else "false")
        if b.endswith("_wall"):
            ns = props["north"] != "none" and props["south"] != "none"
            ew = props["east"] != "none" and props["west"] != "none"
            straight = (ns and props["east"] == props["west"] == "none") or (ew and props["north"] == props["south"] == "none")
            props["up"] = "false" if straight and blocks.get((x, y + 1, z)) is None else "true"
        return b, props
    if k == "stairs":
        f, half = OPP[dirs[0]], "top" if "top" in opts else "bottom"  # steps face dirs[0]; MC facing = tall side

        def st(p):
            s = blocks.get(p)
            if s is None or kind_of(s) != "stairs" or ("top" in s.split(":")) != (half == "top"):
                return None
            return OPP[MC_DIR[[o for o in s.split(":")[1:] if o in MC_DIR][0]]]

        def step(p, d):
            return {"north": (p[0], p[1], p[2] + 1), "south": (p[0], p[1], p[2] - 1),
                    "east": (p[0] + 1, p[1], p[2]), "west": (p[0] - 1, p[1], p[2])}[d]

        horiz = lambda d: d in ("east", "west")
        shape = "straight"
        bf = st(step(pos, f))
        if bf and horiz(bf) != horiz(f) and st(step(pos, OPP[bf])) != f:
            shape = "outer_left" if bf == CCW[f] else "outer_right"
        else:
            ff = st(step(pos, OPP[f]))
            if ff and horiz(ff) != horiz(f) and st(step(pos, ff)) != f:
                shape = "inner_left" if ff == CCW[f] else "inner_right"
        return b, {"facing": f, "half": half, "shape": shape}
    if k == "door":
        lower = blocks.get((x, y - 1, z)) != spec
        return b, {"facing": OPP[dirs[0]], "half": "lower" if lower else "upper", "hinge": "left",
                   "open": "true" if "open" in opts else "false"}
    file = b
    if dirs and mc.wall_variant(b):
        file = mc.wall_variant(b)
    if dirs:
        props["facing"] = dirs[0]
    ax = next((o for o in opts if o in ("x", "z")), "y")
    props["axis"] = ax
    if k == "slab":
        props["type"] = "double" if "double" in opts else ("top" if "top" in opts else "bottom")
    else:
        below = blocks.get((x, y - 1, z))  # two-cell plants: upper half if the same block is below
        props["half"] = "top" if "top" in opts else ("bottom" if k == "trapdoor" else
                                                      ("upper" if below and base_of(below) == b else "lower"))
    props["open"] = "true" if "open" in opts else "false"
    props["hanging"] = "true" if "hanging" in opts else "false"
    if b in ("campfire", "soul_campfire"):
        props["lit"] = "true"  # our format has no unlit option; lit=true picks the flame model
    _CROPS = {"wheat": 7, "carrots": 7, "potatoes": 7, "beetroots": 3,
              "melon_stem": 7, "pumpkin_stem": 7, "nether_wart": 3,
              "cocoa": 2, "sweet_berry_bush": 3,
              "torchflower_crop": 1, "pitcher_crop": 4}
    if b in _CROPS:
        props["age"] = str(_CROPS[b])  # format has no age: always draw fully grown
    if b in ("fire", "soul_fire"):
        # isolated flame: all neighbouring-face conditions false, so the
        # multipart floor+side parts apply instead of the all-parts fallback
        props.update({"north": "false", "south": "false", "east": "false",
                      "west": "false", "up": "false", "down": "false"})
    return file, props


def pick_models(file, props, pos):
    try:
        d = _blockstate(file)
    except (SystemExit, KeyError, FileNotFoundError, OSError):
        return []
    out = []
    if "variants" in d:
        for key, v in d["variants"].items():
            kv = dict(p.split("=") for p in key.split(",") if p)
            # properties we don't model (snowy, waterlogged, ...) must be at their default/false value
            if all(props.get(a, "false" if val in ("true", "false") else val) == val for a, val in kv.items()):
                if isinstance(v, list):  # weighted random variants: deterministic per position
                    h = zlib.crc32(repr(pos).encode())
                    v = v[h % len(v)]
                out.append(v)
                break
    else:
        for part in d["multipart"]:
            w = part.get("when")
            if w is None or _when(w, props):
                v = part["apply"]
                out.append(v[0] if isinstance(v, list) else v)
    return out


def _when(w, props):
    if "OR" in w:
        return any(_when(c, props) for c in w["OR"])
    if "AND" in w:
        return all(_when(c, props) for c in w["AND"])
    return all(props.get(k) in str(v).split("|") for k, v in w.items())


# ------------------------------------------------------------------ geometry templates

def rot_matrix(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x": return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y": return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


_TEMPLATE_CACHE = {}


def _props_key(props):
    return tuple(sorted(props.items()))


def _fallback_colour(base):
    if base == "water":
        return (52, 95, 220), 0.75
    if base == "lava":
        return (225, 110, 30), 1.0
    if "chest" in base:
        return (150, 104, 52), 1.0
    if "_" in base:
        col = base.split("_")[0]
        try:
            import procedural
            if col in procedural.COLOURS:
                return procedural.COLOURS[col], 1.0
        except Exception:
            pass
    h = int(hashlib.md5(base.encode()).hexdigest()[:6], 16)
    r, g, b = colorsys.hsv_to_rgb((h % 360) / 360.0, 0.45, 0.62)
    return (int(r * 255), int(g * 255), int(b * 255)), 1.0


def _flush_of(cv, normal):
    axm = int(np.argmax(np.abs(normal)))
    if abs(normal[axm]) > 0.99:
        side = 16.0 if normal[axm] > 0 else 0.0
        if np.allclose(cv[:, axm], side):
            ta = [a for a in range(3) if a != axm]
            signs = tuple(tuple(1 if cv[i, a] > 8 else -1 for a in ta) for i in range(4))
            return (axm, int(np.sign(normal[axm])), ta, signs)
    return None


def _fb_texture(bank, cand, proc_name=None):
    """Texture id for a fallback block: the bank's own texture if the source has
    one, else our procedural texture registered under the same name (Mojang ships
    no block texture for chests/banners/heads/shulkers - they are entity-drawn)."""
    if cand in bank.index:
        return bank.index[cand]
    if bank.source == "mojang":
        exists = os.path.exists(os.path.join(ASSETS, "textures", "block", cand + ".png"))
    elif bank.source == "procedural":
        exists = os.path.exists(os.path.join(ROOT, "textures_procedural", cand + ".png"))
    else:
        exists = os.path.exists(os.path.join(os.path.abspath(bank.source), cand + ".png"))
    if exists:
        return bank.get(cand)
    try:
        import procedural
        arr = _load_png_array_from_image(procedural.generate(proc_name or cand))
        return bank._load_one(cand, arr=arr)
    except Exception:
        return bank.get("white")


def _box_quads(src, dst, tex_by_face, tint=None, shade_all=None, rot_y_deg=0.0, trans=False, amul=1.0):
    quads = []
    c = np.array([8.0, 8.0, 8.0])
    th = math.radians(rot_y_deg)
    Rm = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
    for face in ("north", "south", "east", "west", "up", "down"):
        cv = np.array(CORNERS[face](src, dst), float)
        normal = np.cross(cv[3] - cv[0], cv[1] - cv[0]); normal = normal / np.linalg.norm(normal)
        if rot_y_deg:
            cv = (cv - c) @ Rm.T + c
            normal = Rm @ normal
        shade = shade_all if shade_all is not None else (
            0.8 if face in ("north", "south") else (0.6 if face in ("east", "west") else (1.0 if face == "up" else 0.5)))
        quads.append(dict(verts=cv, uvs=np.array([(0, 0), (16, 0), (16, 16), (0, 16)], float),
                          shade=float(shade), tid=tex_by_face[face], tint=tint,
                          cull=face if face in ("north", "south", "east", "west") else None,
                          normal=normal, amul=amul, trans=trans, flush=_flush_of(cv, normal)))
    return quads


# Chests, banners and mob heads have no block texture: the game draws them from
# textures/entity/. Cut the real faces out of those sheets (mojang mode only).
_DYES = {"white": 0xF9FFFE, "orange": 0xF9801D, "magenta": 0xC74EBD, "light_blue": 0x3AB3DA,
         "yellow": 0xFED83D, "lime": 0x80C71F, "pink": 0xF38BAA, "gray": 0x474F52,
         "light_gray": 0x9D9D97, "cyan": 0x169C9C, "purple": 0x8932B8, "blue": 0x3C44AA,
         "brown": 0x835432, "green": 0x5E7C16, "red": 0xB02E26, "black": 0x1D1D21}
_HEADS = {"zombie": ("zombie/zombie", 0, 0, 8, 8, 8), "skeleton": ("skeleton/skeleton", 0, 0, 8, 8, 8),
          "wither_skeleton": ("skeleton/wither_skeleton", 0, 0, 8, 8, 8),
          "creeper": ("creeper/creeper", 0, 0, 8, 8, 8), "piglin": ("piglin/piglin", 0, 0, 10, 8, 8),
          "player": ("player/wide/steve", 0, 0, 8, 8, 8), "dragon": ("enderdragon/dragon", 112, 30, 16, 16, 16)}


def _sheet(name):
    path = os.path.join(ASSETS, "textures", "entity", name + ".png")
    return Image.open(path).convert("RGBA") if os.path.exists(path) else None


def _cut(im, x, y, w, h):
    return im.crop((x, y, x + w, y + h))


def _reg(bank, key, im):
    return bank._load_one(key, arr=_load_png_array_from_image(im))


def _entity_template(base, rot, bank):
    faces = ("north", "south", "east", "west", "up", "down")
    if base.endswith("chest"):
        kind = base.replace("waxed_", "")
        kind = {"chest": "normal", "trapped_chest": "trapped", "ender_chest": "ender",
                "copper_chest": "copper"}.get(kind, "copper_" + kind.replace("_copper_chest", ""))
        im = _sheet("chest/" + kind)
        if im is None:
            return None
        flip = Image.FLIP_TOP_BOTTOM
        def side(x):  # 5 rows of lid over 9 rows of body (side strips are stored upside down)
            out = Image.new("RGBA", (14, 14))
            out.paste(_cut(im, x, 33, 14, 10).transpose(flip), (0, 4))
            out.paste(_cut(im, x, 14, 14, 5).transpose(flip), (0, 0))
            return out
        front = _reg(bank, "entity:" + kind + ":front", side(42))
        flank = _reg(bank, "entity:" + kind + ":side", side(0))
        back = _reg(bank, "entity:" + kind + ":back", side(14))
        top = _reg(bank, "entity:" + kind + ":top", _cut(im, 28, 0, 14, 14))
        bottom = _reg(bank, "entity:" + kind + ":bottom", _cut(im, 14, 19, 14, 14))
        knob = _reg(bank, "entity:" + kind + ":knob", _cut(im, 1, 1, 2, 4))
        return (_box_quads([1, 0, 1], [15, 14, 15], {"south": front, "north": back, "east": flank,
                           "west": flank, "up": top, "down": bottom}, rot_y_deg=rot)
                + _box_quads([7, 7, 15], [9, 11, 16], {f: knob for f in faces}, rot_y_deg=rot))
    if base.endswith("banner"):
        wall = base.endswith("_wall_banner")
        colour = base.replace("_wall_banner", "").replace("_banner", "")
        cloth_im, wood_im = _sheet("banner/base"), _sheet("banner/banner_base")
        if cloth_im is None or wood_im is None or colour not in _DYES:
            return None
        cloth = _reg(bank, "entity:banner:cloth", _cut(cloth_im, 1, 1, 20, 40))
        wood = _reg(bank, "entity:banner:wood", _cut(wood_im, 46, 2, 2, 42))
        rgb = _DYES[colour]
        tint = np.array((rgb >> 16, (rgb >> 8) & 255, rgb & 255), np.float32) / 255.0
        w = {f: wood for f in faces}
        c = {f: cloth for f in faces}
        if wall:
            return (_box_quads([1.3, 13, 0], [14.7, 14.4, 1.4], w, rot_y_deg=rot)
                    + _box_quads([1.3, -13, 1.4], [14.7, 13.6, 2.1], c, tint=tint, rot_y_deg=rot))
        return (_box_quads([7.3, 0, 7.3], [8.7, 28, 8.7], w, rot_y_deg=rot)
                + _box_quads([1.3, 28, 7.3], [14.7, 29.4, 8.7], w, rot_y_deg=rot)
                + _box_quads([1.3, 2, 8.7], [14.7, 28.6, 9.4], c, tint=tint, rot_y_deg=rot))
    if base.endswith("_head") or base.endswith("_skull"):
        wall = "_wall_" in base
        mob = base.replace("_wall", "").replace("_head", "").replace("_skull", "")
        if mob not in _HEADS:
            return None
        sheet, u, v, w, h, d = _HEADS[mob]
        im = _sheet(sheet)
        if im is None:
            return None
        cuts = {"south": (u + d, v + d, w, h), "north": (u + 2 * d + w, v + d, w, h),
                "east": (u, v + d, d, h), "west": (u + d + w, v + d, d, h),
                "up": (u + d, v, w, d), "down": (u + d + w, v, w, d)}
        tex = {f: _reg(bank, "entity:" + mob + ":" + f, _cut(im, *c)) for f, c in cuts.items()}
        size = 12 if mob == "dragon" else 8
        lo, hi = 8 - size / 2, 8 + size / 2
        if wall:
            return _box_quads([lo, 4, 0], [hi, 4 + size, size], tex, rot_y_deg=rot)
        return _box_quads([lo, 0, lo], [hi, size, hi], tex, rot_y_deg=rot)
    return None


def _fallback_template(spec, bank):
    """Recognisable geometry for blocks with no model elements (the tool2
    EXTRA_BLOCKS set): textured chest (body + lid, latch toward the facing),
    lowered translucent water, bright lava, coloured cubes for the rest -
    instead of silently vanishing."""
    base = base_of(spec)
    opts = spec.split(":")[1:]
    dirs = [MC_DIR[o] for o in opts if o in MC_DIR]
    face_dir = DIR_VEC[dirs[0]] if dirs else (0, 0, 1)  # default: latch/front faces south
    rot = math.degrees(math.atan2(face_dir[0], face_dir[2]))
    if bank.source == "mojang":
        quads = _entity_template(base, rot, bank)
        if quads:
            return quads
    if "chest" in base:
        front = _fb_texture(bank, base)
        side = _fb_texture(bank, base + "_side", proc_name=base + "_side")
        top = _fb_texture(bank, base + "_top", proc_name=base + "_top")
        tex = {"south": front, "north": side, "east": side, "west": side, "up": top, "down": side}
        lid_tex = {"south": side, "north": side, "east": side, "west": side, "up": top, "down": side}
        body = _box_quads([0, 0, 0], [16, 14, 16], tex, rot_y_deg=rot)
        lid = _box_quads([0, 14, 0], [16, 16, 16], lid_tex,
                         tint=np.full(3, 0.82, np.float32), rot_y_deg=rot)
        return body + lid
    if base == "water":
        # The real texture (water_still) is grey; the game tints it blue at
        # runtime (default water colour #3F76E4). Procedural mode has its own.
        tint = None
        if bank.source == "mojang":
            tid = bank.get("water_still")
            tint = np.array((0x3F, 0x76, 0xE4), np.float32) / 255.0
        else:
            tid = _fb_texture(bank, "water", proc_name="water")
        tex = {f: tid for f in ("north", "south", "east", "west", "up", "down")}
        return _box_quads([0, 0, 0], [16, 14, 16], tex, tint=tint, trans=True, amul=1.0)
    if base == "lava":
        tid = _fb_texture(bank, "lava_still", proc_name="lava")
        tex = {f: tid for f in ("north", "south", "east", "west", "up", "down")}
        return _box_quads([0, 0, 0], [16, 16, 16], tex, shade_all=1.0)
    tid = _fb_texture(bank, base)
    tex = {f: tid for f in ("north", "south", "east", "west", "up", "down")}
    tint = None
    if tid == bank.index.get("white"):
        rgb, _am = _fallback_colour(base)
        tint = np.array(rgb, np.float32) / 255.0
    return _box_quads([0, 0, 0], [16, 16, 16], tex, tint=tint,
                      trans=bank.kind[tid] == "translucent")


def _build_template(spec, file, props, models, bank):
    """Local (0..16) quads for one cell, before neighbour culling/AO/translation."""
    quads = []
    b = base_of(spec)
    tint = TINTS.get(b) or (tuple(FOLIAGE) if ("leaves" in b or "vine" in b) else None)
    # (original tinted grass/leaves/vine faces; everything else untinted)
    orig_tint = TINTS.get(b) or (FOLIAGE if ("leaves" in b or "vine" in b) else GRASS)
    for var in models:
        try:
            tex, elems = model(var["model"])
        except (KeyError, FileNotFoundError, OSError):
            continue
        R = rot_matrix("y", -var.get("y", 0)) @ rot_matrix("x", -var.get("x", 0))
        rotated = bool(var.get("x") or var.get("y"))
        for el in elems or []:
            f, t = el["from"], el["to"]
            er = el.get("rotation")
            if er and er.get("angle", 0):
                ER = rot_matrix(er["axis"], er["angle"])
                if er.get("rescale"):
                    sc = 1 / math.cos(math.radians(abs(er["angle"])))
                    ER = ER @ np.diag([1 if er["axis"] == a else sc for a in "xyz"])
                eo = np.array(er["origin"], float)
            else:
                ER = None
            for face, fd in el["faces"].items():
                cv = np.array(CORNERS[face](f, t), float)
                if ER is not None:
                    cv = (cv - eo) @ ER.T + eo
                cv = (cv - 8) @ R.T + 8
                normal = np.cross(cv[3] - cv[0], cv[1] - cv[0])
                nn = np.linalg.norm(normal)
                if nn < 1e-9:
                    continue
                normal /= nn
                cull = fd.get("cullface")
                if cull:
                    cvec = tuple(int(round(v)) for v in R @ np.array(DIR_VEC[cull]))
                    cull = VEC_DIR.get(cvec)
                uv = fd.get("uv")
                if uv is None or (var.get("uvlock") and rotated):
                    mn, mx = cv.min(0), cv.max(0)
                    axis_face = VEC_DIR.get(tuple(int(round(v)) for v in normal))
                    uv = default_uv(axis_face or face, mn, mx) if axis_face else default_uv(face, f, t)
                u1, v1, u2, v2 = uv
                uvs = [(u1, v1), (u2, v1), (u2, v2), (u1, v2)]
                r = (fd.get("rotation", 0) // 90) % 4
                uvs = [uvs[(i - r) % 4] for i in range(4)]
                # Minecraft face shading
                if el.get("shade", True):
                    nx, ny, nz = normal
                    sh = nx * nx * 0.6 + nz * nz * 0.8 + ny * ny * (1.0 if ny > 0 else 0.5)
                else:
                    sh = 1.0
                ref = fd["texture"]
                tname = resolve_tex(tex, ref)
                tid = bank.get(tname)
                trans = bank.kind[tid] == "translucent" or _force_translucent(tex, ref)
                ftint = None
                if "tintindex" in fd:
                    ftint = np.array(orig_tint, np.float32) / 255.0 if orig_tint else None
                # flush-with-boundary flag + AO corner signs, computed once per template
                flush = None
                axm = int(np.argmax(np.abs(normal)))
                if abs(normal[axm]) > 0.99:
                    side = 16.0 if normal[axm] > 0 else 0.0
                    if np.allclose(cv[:, axm], side):
                        ta = [a for a in range(3) if a != axm]
                        signs = tuple(tuple(1 if cv[i, a] > 8 else -1 for a in ta) for i in range(4))
                        flush = (axm, int(np.sign(normal[axm])), ta, signs)
                quads.append(dict(verts=cv, uvs=np.array(uvs, float), shade=float(sh),
                                  tid=tid, tint=ftint, cull=cull, normal=normal,
                                  amul=1.0, trans=bool(trans), flush=flush))
    return quads


_SOLID_FALLBACK = ("chest", "shulker_box", "banner", "_head", "_skull", "conduit",
                   "decorated_pot", "golem_statue", "bubble_column", "end_portal", "end_gateway")


def _template_for(spec, file, props, models, bank):
    sig = tuple(m.get("model", "") for m in models)
    key = (bank.key, spec, file, _props_key(props), sig)
    tpl = _TEMPLATE_CACHE.get(key)
    if tpl is None:
        tpl = _build_template(spec, file, props, models, bank)
        if not tpl:
            # No matching parts: multipart blocks whose faces we cannot know from the
            # format (vine, glow_lichen, ...) render all their parts - overdrawn but
            # recognisable, and far better than a solid cube or nothing.
            try:
                bs = _blockstate(file)
            except Exception:
                bs = {}
            if "multipart" in bs:
                all_models = []
                for part in bs["multipart"]:
                    v = part["apply"]
                    all_models.append(v[0] if isinstance(v, list) else v)
                if all_models and tuple(m.get("model", "") for m in all_models) != sig:
                    return _template_for(spec, file, props, all_models, bank)
            b = base_of(spec)
            if b in ("water", "lava") or any(s in b for s in _SOLID_FALLBACK):
                tpl = _fallback_template(spec, bank)
            # otherwise: genuinely nothing to draw (e.g. context we cannot infer) - skip cell
        _TEMPLATE_CACHE[key] = tpl
    return tpl


def block_quads(blocks, atlas, n, bank=None, source_key=None):
    """Legacy entry point: list of (world verts, uv, shade, texid, tint, cell id)."""
    bank = bank or (atlas.bank if isinstance(atlas, Atlas) else get_bank())
    return _collect_quads(blocks, n, bank)[0:2]


def _collect_quads(blocks, n, bank):
    """Build world-space quads for all cells. Returns (quads, keys) in the legacy
    tuple format internally converted to arrays by the rasteriser."""
    n = n or mc.N
    mx = max(max(p) for p in blocks) + 1 if blocks else 0
    n_eff = max(n, mx)
    keys = list(blocks)
    # AO occlusion grid in build coords (padded by 1)
    occ = np.zeros((n_eff + 3, n_eff + 3, n_eff + 3), bool)
    for (x, y, z), s in blocks.items():
        if 0 <= x < n_eff and 0 <= y < n_eff and 0 <= z < n_eff and occludes_ao(s, bank.key):
            occ[x + 1, y + 1, z + 1] = True

    def occluded_build(bx, by, bz):
        if by < 0:
            return True
        if 0 <= bx < n_eff and 0 <= by < n_eff and 0 <= bz < n_eff:
            return occ[bx + 1, by + 1, bz + 1]
        return False

    quads = []
    for cid, pos in enumerate(keys):
        spec = blocks[pos]
        x, y, z = pos
        X, Y, Z = x, y, (n_eff - 1) - z
        try:
            file, props = state_props(blocks, pos, n_eff)
        except Exception:
            continue
        models = pick_models(file, props, pos)
        tpl = _template_for(spec, file, props, models, bank)
        for q in tpl:
            cull = q["cull"]
            if cull:
                d = DIR_VEC[cull]
                qp = (x + d[0], y + d[1], z - d[2])
                nbs = blocks.get(qp)
                if is_opaque_full(nbs, bank.key) or qp[1] < 0 or (nbs == spec and base_of(spec).endswith("glass")):
                    continue
            shade = np.full(4, q["shade"], np.float64)
            fl = q.get("flush")
            if fl is not None:  # ambient occlusion on faces flush with the block boundary
                ax, sgn, ta, signs = fl
                dvec = [0, 0, 0]; dvec[ax] = sgn
                # world cell in front of the face, converted to build coords
                fb = (X + dvec[0], Y + dvec[1], (n_eff - 1) - (Z + dvec[2]))
                for i in range(4):
                    # world tangential offsets -> build offsets (world z flips sign)
                    o1 = [0, 0, 0]; o1[ta[0]] = -signs[i][0] if ta[0] == 2 else signs[i][0]
                    o2 = [0, 0, 0]; o2[ta[1]] = -signs[i][1] if ta[1] == 2 else signs[i][1]
                    a1 = occluded_build(fb[0] + o1[0], fb[1] + o1[1], fb[2] + o1[2])
                    a2 = occluded_build(fb[0] + o2[0], fb[1] + o2[1], fb[2] + o2[2])
                    c = occluded_build(fb[0] + o1[0] + o2[0], fb[1] + o1[1] + o2[1], fb[2] + o1[2] + o2[2])
                    lvl = 0 if (a1 and a2) else 3 - (a1 + a2 + c)
                    shade[i] *= (0.5, 0.65, 0.8, 1.0)[lvl]
            world = q["verts"] / 16 + np.array([X, Y, Z])
            quads.append((world, q["uvs"], shade, q["tid"], q["tint"], cid, q["trans"], q["amul"]))
    return quads, keys, n_eff


# ------------------------------------------------------------------ camera

def _parse_view(view):
    """view: preset name | (yaw,pitch) | dict spec -> camera dict (without fit)."""
    if isinstance(view, dict):
        spec = dict(view)
    elif isinstance(view, (tuple, list)):
        spec = {"yaw": view[0], "pitch": view[1] if len(view) > 1 else 28}
        if len(view) > 2:
            spec["dist_scale"] = view[2]
        if len(view) > 3:
            spec["fov"] = view[3]
        return spec
    elif view in VIEWS:
        yaw, pitch = VIEWS[view]
        return {"yaw": yaw, "pitch": pitch, "fov": FOV}
    else:
        raise ValueError(f"unknown view {view!r}; presets: {sorted(VIEWS)} or pass (yaw,pitch) / dict")
    return spec


def camera(blocks, view="front", n=mc.N, *, size=None, ss=None, dist_scale=1.0, fov=None,
           fit=0.8, roll=0.0, target_offset=(0, 0, 0)):
    """Camera fitting the build bbox (original behaviour) + optional dist/fov/roll."""
    spec = _parse_view(view) if not isinstance(view, dict) else view
    yaw = float(spec.get("yaw", 35)); pitch = float(spec.get("pitch", 28))
    pitch = max(-89.0, min(89.0, pitch))
    dist_scale = float(spec.get("dist_scale", dist_scale))
    fov = float(spec.get("fov", FOV if fov is None else fov))
    roll = float(spec.get("roll", roll))
    fit = float(spec.get("fit", fit))
    target_offset = spec.get("target_offset", target_offset)
    w_out, h_out = size if size else (W, H)
    ss = int(spec.get("ss", SS if ss is None else ss))
    wss, hss = w_out * ss, h_out * ss
    yr, pr = math.radians(yaw), math.radians(pitch)
    to_cam = np.array([math.sin(yr) * math.cos(pr), math.sin(pr), math.cos(yr) * math.cos(pr)])
    fwd = -to_cam
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    if roll:
        rr = math.radians(roll)
        r2 = right * math.cos(rr) + up * math.sin(rr)
        up2 = -right * math.sin(rr) + up * math.cos(rr)
        right, up = r2, up2
    xs, ys, zs = zip(*blocks)
    n_eff = max(n or mc.N, max(max(p) for p in blocks) + 1)
    lo = np.array([min(xs), 0, (n_eff - 1) - max(zs)], float)
    hi = np.array([max(xs) + 1, max(ys) + 1, (n_eff - 1) - min(zs) + 1], float)
    corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
    target = (lo + hi) / 2 + np.array(target_offset, float)
    focal = (hss / 2) / math.tan(math.radians(fov / 2))

    def proj(d):
        pos = target + to_cam * d
        rel = corners - pos
        cz = rel @ fwd
        return pos, (rel @ right) / cz * focal, (rel @ up) / cz * focal

    lo_d, hi_d = 0.1, 500.0
    for _ in range(50):
        d = (lo_d + hi_d) / 2
        _, px, py = proj(d)
        ok = (px.max() - px.min()) <= fit * wss and (py.max() - py.min()) <= fit * hss
        lo_d, hi_d = (lo_d, d) if ok else (d, hi_d)
    pos, px, py = proj(hi_d * dist_scale)
    off = np.array([(px.max() + px.min()) / 2, (py.max() + py.min()) / 2])
    return dict(pos=pos, fwd=fwd, right=right, up=up, focal=focal, off=off,
                w_ss=wss, h_ss=hss, W=w_out, H=h_out, SS=ss, fov=fov,
                yaw=yaw, pitch=pitch, dist=float(hi_d * dist_scale), dist_scale=dist_scale,
                roll=roll, fit=fit, n_eff=n_eff, target=target)


def random_camera(rng=None, *, front_bias=False):
    """A random natural training camera (dict for render_meta). rng: random.Random."""
    rng = rng or random
    yaw = (rng.uniform(-60, 60) + 35) if front_bias else rng.uniform(-180, 180)
    pitch = rng.choice([rng.uniform(4, 20), rng.uniform(18, 42), rng.uniform(40, 68)])
    return {"yaw": round(yaw, 2), "pitch": round(pitch, 2),
            "dist_scale": round(math.exp(rng.uniform(math.log(0.62), math.log(2.1))), 3),
            "fov": round(rng.uniform(48, 74), 1)}


def snap_size(size):
    """Snap (w,h) to multiples of 40px, clamped to [80,1024] each side."""
    if isinstance(size, int):
        size = (size, size)
    w, h = size
    def s(v):
        v = int(round(v / 40.0) * 40)
        return max(80, min(1024, v if v >= 80 else 80))
    return (s(w), s(h))


# ------------------------------------------------------------------ rasteriser

def _tri(sx, sy, iw, uv, sh, tex, tint, cid, color, zbuf, ids, gmask, gw, trans, amul, covered=None, bright=1.0):
    """Rasterise one triangle (numpy bbox test, as the original) with optional
    alpha blending for translucent quads (no depth write)."""
    h, w = zbuf.shape
    x0, x1 = max(int(math.floor(float(sx.min()))), 0), min(int(math.ceil(float(sx.max()))), w - 1)
    y0, y1 = max(int(math.floor(float(sy.min()))), 0), min(int(math.ceil(float(sy.max()))), h - 1)
    if x0 > x1 or y0 > y1:
        return
    area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0])
    if abs(area) < 1e-12:
        return
    px = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5
    py = (np.arange(y0, y1 + 1, dtype=np.float32) + 0.5)[:, None]
    w0 = ((sx[1] - px) * (sy[2] - py) - (sx[2] - px) * (sy[1] - py)) / area
    w1 = ((sx[2] - px) * (sy[0] - py) - (sx[0] - px) * (sy[2] - py)) / area
    w2 = 1 - w0 - w1
    m = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
    if not m.any():
        return
    z = w0 * iw[0] + w1 * iw[1] + w2 * iw[2]
    zb = zbuf[y0:y1 + 1, x0:x1 + 1]
    m &= z >= zb * (1 - 2e-6)
    if not m.any():
        return
    zm = z[m]
    iz = 1.0 / np.maximum(zm, 1e-12)
    b0, b1, b2 = w0[m] * iz * iw[0], w1[m] * iz * iw[1], w2[m] * iz * iw[2]
    u = b0 * uv[0, 0] + b1 * uv[1, 0] + b2 * uv[2, 0]
    v = b0 * uv[0, 1] + b1 * uv[1, 1] + b2 * uv[2, 1]
    s = b0 * sh[0] + b1 * sh[1] + b2 * sh[2]
    ui = np.floor(u).astype(int) % 16
    vi = np.floor(v).astype(int) % 16
    texel = tex[vi, ui]
    alpha = texel[:, 3] * amul
    if trans:
        keep = alpha > 0.003
        if not keep.any():
            return
        rgb = texel[keep, :3]
        if tint is not None:
            rgb = rgb * tint
        rgb = rgb * s[keep, None] * bright
        a = alpha[keep][:, None]
        yy, xx = np.nonzero(m)
        yy, xx = yy[keep] + y0, xx[keep] + x0
        color[yy, xx] = rgb * a + color[yy, xx] * (1 - a)
        ids[yy, xx] = cid
        if covered is not None:
            covered[yy, xx] = True
        return
    keep = alpha >= 0.5
    if not keep.any():
        return
    rgb = texel[keep, :3]
    if tint is not None:
        rgb = rgb * tint
    rgb = rgb * s[keep, None] * bright
    yy, xx = np.nonzero(m)
    yy, xx = yy[keep] + y0, xx[keep] + x0
    color[yy, xx] = rgb
    zbuf[yy, xx] = zm[keep]
    ids[yy, xx] = cid
    if covered is not None:
        covered[yy, xx] = True
    if gmask is not None:
        gmask[yy, xx] = True
        gw[0][yy, xx] = u[keep] / 16
        gw[1][yy, xx] = v[keep] / 16


def _clip(poly, near):
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ina, inb = a[2] >= near, b[2] >= near
        if ina: out.append(a)
        if ina != inb:
            t = (near - a[2]) / (b[2] - a[2])
            out.append(a + (b - a) * t)
    return np.array(out)


def _draw_quad(idx_poly, tex, tint, cid, color, zbuf, ids, gmask, gw, trans, amul, w, h, focal, off, covered=None, bright=1.0):
    sx = idx_poly[:, 0] / idx_poly[:, 2] * focal - off[0] + w / 2
    sy = -(idx_poly[:, 1] / idx_poly[:, 2] * focal - off[1]) + h / 2
    iw = 1 / idx_poly[:, 2]
    for k in range(1, len(idx_poly) - 1):
        ii = [0, k, k + 1]
        _tri(sx[ii], sy[ii], iw[ii], idx_poly[ii, 3:5], idx_poly[ii, 5], tex, tint, cid,
             color, zbuf, ids, gmask, gw, trans, amul, covered, bright)


# ------------------------------------------------------------------ main render

def render_meta(blocks, view="front", n=mc.N, *, size=None, ss=None, camera_spec=None,
                lighting="day", background="sky", ground="grass", fog=True,
                textures=None, seed=None, fit=None, visibility=False):
    """Render and return (PIL.Image, metadata dict). See README for options.

    view/camera_spec: preset name, (yaw, pitch[, dist_scale[, fov]]), or camera dict.
    size: (w,h) snapped to multiples of 40 (<=1024) when passed explicitly;
          None keeps the legacy module globals W,H (mutating render.W works).
    """
    t0 = time.time()
    if not blocks:
        raise ValueError("render: empty build")
    bank = get_bank(textures)
    merged_view = view
    if camera_spec is not None:
        merged_view = camera_spec
    if isinstance(merged_view, dict):
        camkw = dict(merged_view)
    else:
        camkw = {}
        if isinstance(merged_view, (tuple, list)):
            p = _parse_view(merged_view)
            camkw.update(p)
    legacy_size = size is None
    if legacy_size:
        out_size = (int(W), int(H))
    else:
        out_size = snap_size(size)
    ss_eff = int(SS if ss is None else ss)
    if ss_eff < 1:
        ss_eff = 1
    quads, keys, n_eff = _collect_quads(blocks, n, bank)
    cam = camera(blocks, merged_view, n_eff, size=out_size, ss=ss_eff,
                 **({k: camkw[k] for k in ("dist_scale", "fov", "fit", "roll", "target_offset") if k in camkw}))
    n_eff = cam["n_eff"]
    w, h = out_size[0] * ss_eff, out_size[1] * ss_eff
    color = np.zeros((h, w, 3), np.float32)
    zbuf = np.zeros((h, w), np.float64)
    ids = np.full((h, w), -2, np.int32)  # -2 = nothing drawn, -1 = ground, >=0 = block cell index
    covered = np.zeros((h, w), bool)     # any fragment (opaque, cutout kept, or translucent)
    gwx = np.zeros((h, w), np.float32); gwz = np.zeros((h, w), np.float32)
    gmask = np.zeros((h, w), bool)
    n_ground = 0
    ground_meta = ground
    if ground:
        xs, ys, zs = zip(*blocks)
        cx = (min(xs) + max(xs) + 1) / 2
        cz = (n_eff - 1) - (min(zs) + max(zs) + 1) / 2 + 1
        Rg = 64 * max(1, n_eff / 16)
        gv = np.array([[cx - Rg, 0, cz - Rg], [cx + Rg, 0, cz - Rg], [cx + Rg, 0, cz + Rg], [cx - Rg, 0, cz + Rg]])
        if ground == "grass" or ground is True:
            gtid = bank.get("grass_block_top"); gtint = np.array(GRASS, np.float32) / 255
        elif isinstance(ground, (tuple, list)):
            gtid = bank.get("white"); gtint = np.array(ground, np.float32) / 255
        elif ground == "stone":
            gtid = bank.get("stone"); gtint = None
        elif ground == "sand":
            gtid = bank.get("sand"); gtint = None
        else:
            gtid = bank.get(str(ground)); gtint = None
        quads.insert(0, (gv, gv[:, [0, 2]] * 16, np.ones(4), gtid, gtint, -1, False, 1.0))
        n_ground = 1
    T = bank.stack()
    pos, fwd, right, up, focal, off = cam["pos"], cam["fwd"], cam["right"], cam["up"], cam["focal"], cam["off"]
    near = 0.05
    # vectorised projection of all quads
    V = np.stack([q[0] for q in quads])                       # (Q,4,3)
    UV = np.stack([q[1] for q in quads])                      # (Q,4,2)
    SH = np.stack([np.asarray(q[2], np.float32) for q in quads])
    UV = UV.astype(np.float32)
    rel = V - pos
    CX = (rel @ right).astype(np.float32); CY = (rel @ up).astype(np.float32); CZ = (rel @ fwd).astype(np.float32)
    # back-face cull
    nrm = np.cross(V[:, 3] - V[:, 0], V[:, 1] - V[:, 0])
    facing = np.einsum("qi,qi->q", nrm, pos - V[:, 0])
    trans_flags = np.array([bool(q[6]) for q in quads])
    # centroid depth for translucent sorting (painter far->near = descending depth)
    cent_depth = CZ.mean(axis=1)
    order_opaque = [i for i in range(len(quads)) if facing[i] > 0 and not trans_flags[i]]
    order_trans = sorted((i for i in range(len(quads)) if facing[i] > 0 and trans_flags[i]),
                          key=lambda i: -cent_depth[i])
    near_cross = [i for i in range(len(quads)) if facing[i] > 0 and (CZ[i] < near).any()]

    if lighting not in LIGHTING:
        raise ValueError(f"unknown lighting {lighting!r}: {sorted(LIGHTING)}")
    sky_top_l, sky_hor_l, exposure, fog_scale = LIGHTING[lighting]
    sky_top = np.array(sky_top_l, np.float32) / 255; sky_hor = np.array(sky_hor_l, np.float32) / 255
    transparent = background == "transparent"

    def draw(i):
        _, _, _, tid, tint, cid, trans, amul = quads[i]
        tex = T[tid]
        tcol = tint
        if (CZ[i] < near).any():
            poly = np.column_stack([CX[i], CY[i], CZ[i], UV[i], SH[i]])
            poly = _clip(poly, near)
            if len(poly) < 3:
                return
            _draw_quad(poly, tex, tcol, cid, color, zbuf, ids,
                       gmask if cid == -1 else None, (gwx, gwz) if cid == -1 else None,
                       trans, amul, w, h, focal, off, covered, exposure)
            return
        sx = CX[i] / CZ[i] * focal - off[0] + w / 2
        sy = -(CY[i] / CZ[i] * focal - off[1]) + h / 2
        if sx.min() >= w or sx.max() < 0 or sy.min() >= h or sy.max() < 0:
            return
        iw = 1.0 / CZ[i]
        for ii in ((0, 1, 2), (0, 2, 3)):
            _tri(sx[list(ii)], sy[list(ii)], iw[list(ii)], UV[i][list(ii)], SH[i][list(ii)], tex, tcol, cid,
                 color, zbuf, ids,
                 gmask if cid == -1 else None, (gwx, gwz) if cid == -1 else None, trans, amul, covered, exposure)

    for i in order_opaque:
        draw(i)
    # background first, so translucent fragments blend over sky/solid correctly
    bg_empty = ~covered
    if background == "sky":
        if bg_empty.any():
            yy, xx = np.nonzero(bg_empty)
            # (right, up, fwd) is orthonormal, so |dir|^2 = P^2 + Q^2 + focal^2
            P = (xx - w / 2 + off[0]).astype(np.float32); Q = (-(yy - h / 2) + off[1]).astype(np.float32)
            elev = (P * right[1] + Q * up[1] + focal * fwd[1]) / np.sqrt(P * P + Q * Q + focal * focal)
            tsky = (np.clip(elev / 0.5, 0, 1) ** 0.7)[:, None]
            color[yy, xx] = sky_hor * (1 - tsky) + sky_top * tsky
    elif transparent:
        pass
    elif background is None or background == "none":
        pass
    else:
        if isinstance(background, str):
            raise ValueError("background colour must be an (r,g,b) tuple, 'sky' or 'transparent'")
        bg = np.array(background, np.float32) / 255
        color[bg_empty] = bg
    for i in order_trans:
        draw(i)
    empty = ~covered
    # ground ambient occlusion (next to bottom-layer blocks), as the original
    ground_mask = ids == -1
    if ground_mask.any() and ground:
        occ = np.zeros((n_eff + 2, n_eff + 2))
        for (x, y, z), s in blocks.items():
            if y == 0 and occludes_ao(s, bank.key):
                occ[x + 1, (n_eff - 1 - z) + 1] = 1
        vx = np.zeros((n_eff + 3, n_eff + 3))
        vx[1:, 1:] += occ; vx[:-1, 1:] += occ; vx[1:, :-1] += occ; vx[:-1, :-1] += occ
        lvl = np.array([1.0, 0.8, 0.65, 0.5, 0.5])[np.clip(vx, 0, 4).astype(int)]
        gx, gz = gwx[ground_mask] + 1, gwz[ground_mask] + 1
        ix = np.clip(np.floor(gx).astype(int), 0, n_eff + 1); iz = np.clip(np.floor(gz).astype(int), 0, n_eff + 1)
        fx, fz = np.clip(gx - ix, 0, 1), np.clip(gz - iz, 0, 1)
        inside = (gx >= 0) & (gx < n_eff + 2) & (gz >= 0) & (gz < n_eff + 2)
        a = (lvl[ix, iz] * (1 - fx) * (1 - fz) + lvl[ix + 1, iz] * fx * (1 - fz) +
             lvl[ix, iz + 1] * (1 - fx) * fz + lvl[ix + 1, iz + 1] * fx * fz)
        color[ground_mask] *= np.where(inside, a, 1.0)[:, None]
    if fog and not transparent:
        dist0 = float(np.linalg.norm(pos - np.array([cam["target"][0], 4, cam["target"][2]])))
        # keep the original fog curve/window in build units, scaled by lighting density
        s = max(1, n_eff / 16)
        yy, xx = np.nonzero(covered & (zbuf > 0))
        if len(yy):
            depth = 1.0 / zbuf[yy, xx]
            f = (np.clip((depth - dist0 - 14 * s) / (40 * s), 0, 1) * fog_scale)[:, None]
            color[yy, xx] = color[yy, xx] * (1 - f) + sky_hor * f
    img_arr = (np.clip(color, 0, 1) * 255).astype(np.uint8)
    if transparent:
        alpha = np.where(empty, 0, 255).astype(np.uint8)
        img_ss = Image.fromarray(np.dstack([img_arr, alpha]), "RGBA")
    else:
        img_ss = Image.fromarray(img_arr, "RGB")
    img = img_ss.resize(out_size, Image.LANCZOS) if ss_eff > 1 else img_ss
    meta = {
        "yaw_deg": cam["yaw"], "pitch_deg": cam["pitch"], "fov_deg": cam["fov"],
        "dist_scale": cam["dist_scale"], "dist": round(cam["dist"], 3), "roll_deg": cam["roll"],
        "size": list(out_size), "ss": ss_eff, "lighting": lighting,
        "background": (list(background) if isinstance(background, (tuple, list)) else background),
        "ground": (list(ground) if isinstance(ground, (tuple, list)) else ground),
        "fog": bool(fog), "textures": bank.source if bank.source in ("mojang", "procedural") else bank.key,
        "seed": seed, "n": n_eff, "blocks": len(blocks), "quads": len(quads) - n_ground,
        "translucent_quads": int(trans_flags.sum()) if len(quads) else 0,
        "missing_textures": sorted(set(bank.missing))[:50],
        "render_sec": round(time.time() - t0, 4),
    }
    if visibility:
        vis = globals()["visibility"](blocks, keys, ids, zbuf, cam, n_eff)
        merged = dict(meta); merged.update({k: v for k, v in vis.items()})
        return img, merged
    return img, meta


def render(blocks, view="front", n=mc.N, with_info=False, **kw):
    """Legacy-compatible render. Extra kwargs (size, ss, lighting, background,
    ground, fog, textures, camera_spec, seed) are documented in render_meta.
    with_info=True returns (image, {"seen":..., "visible_blocks":..., **metadata})."""
    if "visibility" in kw:
        kw.pop("visibility")
    img, meta = render_meta(blocks, view, n, visibility=with_info, **kw)
    return (img, meta) if with_info else img


def visibility(blocks, keys, ids, zbuf, cam, n):
    """seen[x,y,z] (build coords): the cell is a visible block, or empty space the camera sees
    through (in front of the surface) or outside the frame. Everything else is hidden."""
    h, w = zbuf.shape
    # ids: -2 empty, -1 ground, >=0 block index (translucent fragments also set ids)
    counts = np.bincount(ids[ids >= 0].ravel(), minlength=len(keys))
    seen = np.zeros((n, n, n), bool)
    thresh = 4 * cam.get("SS", SS) * cam.get("SS", SS)
    for cid, p in enumerate(keys):
        if counts[cid] >= thresh:
            seen[p] = True
    g = np.argwhere(np.ones((n, n, n), bool))
    centers = np.column_stack([g[:, 0] + 0.5, g[:, 1] + 0.5, (n - 1 - g[:, 2]) + 0.5])
    rel = centers - cam["pos"]
    cz = rel @ cam["fwd"]
    sx = (rel @ cam["right"]) / cz * cam["focal"] - cam["off"][0] + w / 2
    sy = -((rel @ cam["up"]) / cz * cam["focal"] - cam["off"][1]) + h / 2
    inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h) & (cz > 0)
    xi, yi = np.clip(sx.astype(int), 0, w - 1), np.clip(sy.astype(int), 0, h - 1)
    surf = zbuf[yi, xi]
    in_front = (surf == 0) | (1 / np.maximum(surf, 1e-12) > cz + 0.5)
    filled = np.array([tuple(p) in blocks for p in g])
    empty_seen = ~filled & (~inside | in_front)
    seen[tuple(g[empty_seen].T)] = True
    return {"seen": seen, "visible_blocks": int(sum(counts >= thresh))}


def render_views(blocks, views, n=mc.N):
    """"cut" is the top camera with everything above y=3 removed (shows interiors). 4 views make a 2x2 sheet."""
    if isinstance(views, str):
        views = views.split(",") if "," in views else [views]
    def _img(v):
        r = render({p: s for p, s in blocks.items() if p[1] <= 3} or blocks, "top", n) if v == "cut" \
            else render(blocks, v, n)
        return r[0] if isinstance(r, tuple) else r  # defensive: never a tuple
    ims = [_img(v) for v in views]
    if len(ims) == 1:
        return ims[0]
    cols = 2 if len(ims) == 4 else len(ims)
    out = Image.new("RGB", (W * cols, H * (len(ims) // cols)))
    for i, im in enumerate(ims):
        out.paste(im, (W * (i % cols), H * (i // cols)))
    return out


# ------------------------------------------------------------------ batch / dataset

def _batch_worker(job):
    blocks = job["blocks"]
    kw = {k: job[k] for k in ("size", "ss", "lighting", "background", "ground", "fog", "textures", "seed", "fit") if k in job}
    view = job.get("view", "front")
    cam_spec = job.get("camera") or job.get("camera_spec")
    img, meta = render_meta(blocks, view, job.get("n", mc.N), camera_spec=cam_spec, **kw)
    out = job.get("out")
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        img.save(out)
        meta["out"] = out
    if "name" in job:
        meta["name"] = job["name"]
    return meta


def render_batch(jobs, workers=2, chunksize=1):
    """Render many jobs in parallel processes. Each job is a dict:
    {blocks, view|camera, n, size, ss, lighting, background, ground, fog,
     textures, seed, out, name}. Returns the metadata list (in order)."""
    jobs = list(jobs)
    if workers and workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=workers) as pool:
            return pool.map(_batch_worker, jobs, chunksize=chunksize)
    return [_batch_worker(j) for j in jobs]


def make_dataset(builds, outdir, *, views_per_build=4, seed=0, workers=2, size=(640, 640),
                 lighting_mix=("day", "day", "overcast", "dusk"), textures="mojang",
                 background="sky", ground="grass", front_bias=True):
    """Generate a training set: for each (name, blocks) in `builds`, render
    `views_per_build` varied cameras to outdir/<name>_<k>.png + write
    outdir/manifest.jsonl (one metadata record per image). Deterministic in seed."""
    os.makedirs(outdir, exist_ok=True)
    rng = random.Random(seed)
    jobs = []
    for name, blocks in builds:
        for k in range(views_per_build):
            lite = lighting_mix[rng.randrange(len(lighting_mix))]
            cam_spec = random_camera(rng, front_bias=front_bias)
            jobs.append({"blocks": blocks, "name": f"{name}_{k}", "camera": cam_spec,
                         "size": size, "lighting": lite, "background": background,
                         "ground": ground, "textures": textures, "seed": seed + k * 7919 + len(jobs),
                         "out": os.path.join(outdir, f"{name}_{k}.png")})
    metas = render_batch(jobs, workers=workers)
    with open(os.path.join(outdir, "manifest.jsonl"), "w") as fh:
        for m in metas:
            fh.write(json.dumps(m, default=str) + "\n")
    return metas


if __name__ == "__main__":
    if sys.argv[1] == "--tool":  # used by the Pi tool: validate, render, print JSON
        src, dst, views = sys.argv[2], sys.argv[3], sys.argv[4].split(",")
        try:
            blocks = mc.parse(mc.extract(open(src).read()))
        except mc.BuildError as e:
            print(json.dumps({"ok": False, "errors": str(e)})); sys.exit(0)
        render_views(blocks, views).save(dst)
        print(json.dumps({"ok": True, "png": dst, "blocks": len(blocks)})); sys.exit(0)
    src, dst = sys.argv[1], sys.argv[2]
    view = sys.argv[3] if len(sys.argv) > 3 else "front"
    blocks = mc.parse(mc.extract(open(src).read()))
    views = ["front", "back", "top", "left"] if view == "all" else view.split(",")
    render_views(blocks, views).save(dst)
    print(dst)
