"""Core of mc-probe: block vocabulary, the compact build format (parse / validate / encode)
and scoring. Depends on numpy; the block vocabulary is read from .mcassets (fetch_assets.py).

BUILD FORMAT (what the model writes)
    # comment
    p oak_planks              palette line: symbol (1-2 characters), block[:option...]
    fill p 0 0 0 6 3 4        box, both corners inclusive
    set g 2 2 0 4 2 0         one or more single blocks (x y z triples)
Axes: x = left->right as seen from the front, y = up, z = front->back.
Origin (0,0,0) = front-left-bottom corner. Coordinates are 0..n-1 (n = 16 by default).
The symbol '.' is air (carves). Later lines overwrite earlier ones.
"""
import difflib, functools, json, os, re
import numpy as np

N = int(os.environ.get("MC_N", 16))  # default grid size per axis (parse/score take n= for bigger builds)
ROOT = os.path.dirname(os.path.abspath(__file__))
DIRS = ("front", "back", "left", "right")
ORDER = DIRS + ("x", "y", "z", "top", "double", "open", "hanging")
OPTION_HELP = {
    "stairs": "stairs take front|back|left|right (the side their steps face) and optional top (upside down)",
    "slab": "slabs take optional top (upper half) or double (full block)",
    "door": "doors take front|back|left|right (the side they face), optional open, and fill 2 cells, one above the other",
}


def base(spec):
    return spec.split(":")[0]


def kind(b):
    b = base(b)
    if b.endswith("_stairs"): return "stairs"
    if b.endswith("_slab"): return "slab"
    if b.endswith("_trapdoor"): return "trapdoor"
    if b.endswith("_door"): return "door"
    if b.endswith(("_fence", "_wall", "_pane")) or b == "iron_bars": return "connect"
    return "block"


@functools.lru_cache(None)
def vocab():
    """{block: set of allowed option words} for every vanilla block that has geometry, read from
    the blockstates in .mcassets (cached in .mcassets/vocab.json). Wall-mounted variants
    (wall_torch, oak_wall_sign, ...) are written as their base block plus a direction."""
    cache = os.path.join(ROOT, ".mcassets", "vocab.json")
    if os.path.exists(cache):
        return {k: (v if k == "__walls__" else set(v)) for k, v in json.load(open(cache)).items()}
    import render  # lazy: needs the extracted assets
    bs_dir = os.path.join(ROOT, ".mcassets", "blockstates")
    if not os.path.isdir(bs_dir):
        raise SystemExit("missing .mcassets: run `python3 fetch_assets.py` first")
    names = sorted(f[:-5] for f in os.listdir(bs_dir))
    out, walls = {}, {}
    for n in names:
        d = json.load(open(os.path.join(bs_dir, n + ".json")))
        props = {}
        for key in d.get("variants", {}):
            for kv in filter(None, key.split(",")):
                k, v = kv.split("="); props.setdefault(k, set()).add(v)
        for part in d.get("multipart", []):
            for k, v in (part.get("when") or {}).items():
                if k not in ("OR", "AND"): props.setdefault(k, set()).update(str(v).split("|"))
        if not render.has_geometry(n):
            continue
        opts = set()
        if props.get("facing", set()) & {"north", "south", "east", "west"}: opts |= set(DIRS)
        if "axis" in props: opts |= {"x", "y", "z"}
        if "top" in props.get("half", set()) or "top" in props.get("type", set()): opts.add("top")
        if "double" in props.get("type", set()): opts.add("double")
        if "open" in props: opts.add("open")
        if "hanging" in props: opts.add("hanging")
        out[n] = opts
    for n in list(out):  # fold wall variants into their base block
        b = n.replace("_wall_", "_") if "_wall_" in n else (n[5:] if n.startswith("wall_") else None)
        if b and b in out:
            out[b] |= set(DIRS); walls[b] = n; del out[n]
    out["__walls__"] = walls
    json.dump({k: sorted(v) if isinstance(v, set) else v for k, v in out.items()}, open(cache, "w"))
    return vocab()


def wall_variant(b):
    return vocab()["__walls__"].get(b)


class BuildError(Exception):
    pass


class _Skip(Exception):
    pass


BAD = object()


def extract(text):
    """Return the build text: the last ``` fenced block if there is one, else everything."""
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text


def _canon(block, opts, lineno):
    V = vocab()
    if block not in V or block == "__walls__":
        close = difflib.get_close_matches(block, [b for b in V if b != "__walls__"], n=3)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise BuildError(f"line {lineno}: unknown block '{block}'.{hint}")
    allowed = V[block]
    for o in opts:
        if o not in allowed:
            why = OPTION_HELP.get(kind(block), f"{block} takes " + ("|".join(sorted(allowed, key=ORDER.index)) if allowed else "no options"))
            raise BuildError(f"line {lineno}: bad option '{o}' for {block}: {why}")
    dirs = [o for o in opts if o in DIRS]
    axes = [o for o in opts if o in ("x", "y", "z")]
    if len(dirs) > 1 or len(axes) > 1 or len(set(opts)) != len(opts) or {"top", "double"} <= set(opts):
        raise BuildError(f"line {lineno}: conflicting options {':'.join(opts)} for {block}")
    if not dirs and kind(block) in ("stairs", "door"):
        opts = ["front"] + list(opts)
    opts = [o for o in opts if o != "y"]
    return ":".join([block] + sorted(opts, key=ORDER.index))


def parse(text, max_errors=6, n=N):
    """Parse build text -> {(x, y, z): spec}. Raises BuildError with short, actionable messages."""
    pal, blocks, errors = {}, {}, []

    def coord(tok, axis, lineno):
        if not re.fullmatch(r"-?\d+", tok):
            raise BuildError(f"line {lineno}: '{tok}' is not an integer coordinate")
        v = int(tok)
        if not 0 <= v < n:
            raise BuildError(f"line {lineno}: {axis}={v} out of bounds (0-{n - 1})")
        return v

    def sym(tok, lineno):
        if tok == ".":
            return None
        if tok not in pal:
            raise BuildError(f"line {lineno}: symbol '{tok}' is not in the palette (add a line like '{tok} stone' first)")
        if pal[tok] is BAD:
            raise _Skip()
        return pal[tok]

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        t = line.split()
        try:
            if t[0] == "fill":
                if len(t) != 8:
                    raise BuildError(f"line {lineno}: fill needs: fill <symbol> x1 y1 z1 x2 y2 z2 (got {len(t) - 1} values)")
                s = sym(t[1], lineno)
                c = [coord(v, "xyz"[i % 3], lineno) for i, v in enumerate(t[2:])]
                xs, ys, zs = sorted((c[0], c[3])), sorted((c[1], c[4])), sorted((c[2], c[5]))
                for x in range(xs[0], xs[1] + 1):
                    for y in range(ys[0], ys[1] + 1):
                        for z in range(zs[0], zs[1] + 1):
                            if s is None: blocks.pop((x, y, z), None)
                            else: blocks[(x, y, z)] = s
            elif t[0] == "set":
                if len(t) < 5 or (len(t) - 2) % 3:
                    raise BuildError(f"line {lineno}: set needs: set <symbol> x y z [x y z ...] (got {len(t) - 2} numbers)")
                s = sym(t[1], lineno)
                c = [coord(v, "xyz"[i % 3], lineno) for i, v in enumerate(t[2:])]
                for i in range(0, len(c), 3):
                    if s is None: blocks.pop(tuple(c[i:i + 3]), None)
                    else: blocks[tuple(c[i:i + 3])] = s
            elif len(t) == 2 and len(t[0]) <= 2 and t[0] != "." and "#" not in t[0]:
                if t[0] in pal:
                    raise BuildError(f"line {lineno}: symbol '{t[0]}' defined twice")
                parts = t[1].split(":")
                pal[t[0]] = BAD  # if the block is bad, report it once, not on every line using it
                pal[t[0]] = _canon(parts[0].removeprefix("minecraft:"), parts[1:], lineno)
            else:
                raise BuildError(f"line {lineno}: can't read '{line[:40]}'. Lines are '<symbol> <block>', 'fill ...' or 'set ...'")
        except _Skip:
            continue
        except BuildError as e:
            errors.append(str(e))
            if len(errors) >= max_errors:
                break
    if not errors:
        for (x, y, z), s in blocks.items():
            if kind(s) == "door" and blocks.get((x, y + 1, z)) != s and blocks.get((x, y - 1, z)) != s:
                errors.append(f"door at {x} {y} {z} needs the same door directly above or below (doors are 2 blocks tall)")
                if len(errors) >= max_errors: break
    if not errors and not blocks:
        errors.append("the build is empty: add fill/set lines")
    if errors:
        raise BuildError("\n".join(errors))
    return blocks


# ---------------------------------------------------------------- encoder

def encode(blocks, n=N):
    """Encode {(x,y,z): spec} into compact build text (greedy boxes, then set lines)."""
    specs = sorted(set(blocks.values()), key=lambda s: -sum(v == s for v in blocks.values()))
    pal, used = {}, set()
    for s in specs:
        name = base(s)
        alnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        cands = [name[0], name[0].upper()] + [c for c in name.replace("_", "") if c.isalpha()] + \
                [c.upper() for c in name if c.isalpha()] + list(alnum) + [a + b for a in alnum[:26] for b in alnum]
        sym = next(c for c in cands if c not in used)
        used.add(sym); pal[s] = sym
    lines = [f"{pal[s]} {s}" for s in specs]
    todo = set(blocks)
    fills, singles = [], {}
    for p in sorted(blocks, key=lambda p: (p[1], p[2], p[0])):
        if p not in todo:
            continue
        s = blocks[p]
        best = None
        for order in ((0, 2, 1), (2, 0, 1), (0, 1, 2), (1, 0, 2)):
            lo, hi = list(p), list(p)
            for ax in order:
                while True:
                    hi[ax] += 1
                    if hi[ax] >= n or not all(blocks.get(q) == s for q in _box(lo, hi) if q[ax] == hi[ax]):
                        hi[ax] -= 1; break
            box = list(_box(lo, hi))
            gain = sum(q in todo for q in box)
            if best is None or gain > best[0]:
                best = (gain, lo[:], hi[:], box)
        gain, lo, hi, box = best
        todo -= set(box)
        if len(box) == 1:
            singles.setdefault(s, []).append(p)
        else:
            fills.append(f"fill {pal[s]} {lo[0]} {lo[1]} {lo[2]} {hi[0]} {hi[1]} {hi[2]}")
    lines += fills
    for s, ps in singles.items():
        for i in range(0, len(ps), 8):
            lines.append(f"set {pal[s]} " + " ".join(f"{x} {y} {z}" for x, y, z in ps[i:i + 8]))
    return "\n".join(lines) + "\n"


def _box(lo, hi):
    for x in range(lo[0], hi[0] + 1):
        for y in range(lo[1], hi[1] + 1):
            for z in range(lo[2], hi[2] + 1):
                yield (x, y, z)


def to_json_fills(text):
    """The same build as a JSON fill list (the format we compare token counts against)."""
    import json
    pal, out = {}, []
    for line in text.splitlines():
        t = line.split()
        if not t: continue
        if t[0] == "fill":
            out.append({"block": pal[t[1]], "from": [int(v) for v in t[2:5]], "to": [int(v) for v in t[5:8]]})
        elif t[0] == "set":
            c = [int(v) for v in t[2:]]
            out += [{"block": pal[t[1]], "from": c[i:i + 3], "to": c[i:i + 3]} for i in range(0, len(c), 3)]
        else:
            pal[t[0]] = t[1]
    return json.dumps(out)


# ---------------------------------------------------------------- scoring

def _arrays(blocks, names, N):
    occ = np.zeros((N, N, N), bool)
    ids = np.zeros((N, N, N), np.int32)
    for (x, y, z), s in blocks.items():
        occ[x, y, z] = True
        ids[x, y, z] = names.setdefault(base(s), len(names) + 1)
    return occ, ids


def score(target, pred, seen=None, n=None):
    """Compare two builds, allowing any translation of `pred`.
    seen: optional bool (16,16,16) mask of cells the camera could see (filled-visible or empty-in-front);
    the rest count as hidden. Returns IoU (shape) and typed IoU (same base block) overall, visible, hidden."""
    N = n or max(16, 1 + max(max(p) for p in list(target) + list(pred or {})))
    names = {}
    A, Ai = _arrays(target, names, N)
    if not pred:
        return {"iou": 0.0, "tiou": 0.0, "iou_vis": 0.0, "tiou_vis": 0.0, "iou_hid": 0.0, "tiou_hid": 0.0, "shift": None}
    B, Bi = _arrays(pred, names, N)
    P = 2 * N
    fa = np.fft.rfftn(A.astype(float), (P, P, P))
    fb = np.fft.rfftn(B.astype(float), (P, P, P))
    inter = np.rint(np.fft.irfftn(fa * np.conj(fb), (P, P, P))).astype(int)  # inter[t] = sum A(x) B(x - t)
    iou = inter / (A.sum() + B.sum() - inter)
    cand = np.argwhere(iou >= iou.max() - 1e-9)
    shifts = [tuple(((c + N) % P) - N) for c in cand]
    shifts.sort(key=lambda t: sum(abs(v) for v in t))
    # work in a padded 3N frame, target at offset N; outside the target window counts as "seen"
    M = 3 * N
    TA = np.zeros((M, M, M), bool); TI = np.zeros((M, M, M), np.int32)
    TA[N:2 * N, N:2 * N, N:2 * N] = A; TI[N:2 * N, N:2 * N, N:2 * N] = Ai
    S = np.ones((M, M, M), bool)
    if seen is not None:
        k = seen.shape[0]
        S[N:N + k, N:N + k, N:N + k] = seen
    best = None
    for t in shifts[:8]:
        PB = np.zeros((M, M, M), bool); PI = np.zeros((M, M, M), np.int32)
        sl = tuple(slice(N + d, 2 * N + d) for d in t)
        PB[sl] = B; PI[sl] = Bi
        typed = int((TA & PB & (TI == PI)).sum())
        if best is None or typed > best[0]:
            best = (typed, t, PB, PI)
    _, t, PB, PI = best
    out = {"shift": [int(v) for v in t]}
    for name, R in (("", np.ones_like(S)), ("_vis", S), ("_hid", ~S)):
        u = ((TA | PB) & R).sum()
        if u == 0:
            out["iou" + name] = out["tiou" + name] = None  # nothing to score in this region
            continue
        out["iou" + name] = float((TA & PB & R).sum() / u)
        out["tiou" + name] = float((TA & PB & R & (TI == PI)).sum() / u)
    return out


def box_baseline(target):
    """Dumb baseline: a solid box over the target's bounding box, all of its most common block."""
    xs, ys, zs = zip(*target)
    common = max(set(map(base, target.values())), key=lambda b: sum(base(v) == b for v in target.values()))
    return {(x, y, z): common for x in range(min(xs), max(xs) + 1)
            for y in range(min(ys), max(ys) + 1) for z in range(min(zs), max(zs) + 1)}
