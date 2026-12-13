"""ONE build format for the pipeline (reconciles mc-probe/mc.py + tool2/mc2.py).

CANONICAL / TRAINING encoding -- plain and simple, only these lines:
    <sym> <block>[:opts]        palette line (canonical symbols are 1 char)
    fill  s x1 y1 z1 x2 y2 z2   solid box, corners inclusive
    set   s x y z [...]         single blocks
`encode(blocks)` emits ONLY fill/set (see `encode_extended` for the old tool2
form). Training rows, eval scoring and renders all use this one encoding.

TOLERATED INPUT (parser accepts, canonical encoder never emits):
    hollow/walls/line/repeat/gable/gablez  shorthand commands (tool2)
    copy/flipx/flipz                       agent-tool-only (stateful)
    box=fill, place=set aliases; 1-8 char symbols; inline block names;
    'sym:front' option overrides; commas; curated block aliases;
    auto-completed doors; in-grid shifting; skipped stray lines.
Default parse is TOLERANT and reports every fix in warnings
(parse_with_warnings). strict=True is the old strict behaviour for scoring.
Every tolerated command expands to the same block dict as fill/set.

Axes: x left->right from the front, y up, z front->back. 0..n-1 (default 32).
'.' is air (carves). Later lines overwrite earlier ones.
"""
import difflib, functools, json, math, os, re
import numpy as np

N = int(os.environ.get("MC_N", 32))
ROOT = os.path.dirname(os.path.abspath(__file__))
DIRS = ("front", "back", "left", "right")
ORDER = DIRS + ("x", "y", "z", "top", "double", "open", "hanging")
OPTION_HELP = {
    "stairs": "stairs take front|back|left|right (side steps face) + optional top",
    "slab": "slabs take optional top (upper half) or double (full block)",
    "door": "doors take front|back|left|right (side faced), optional open; 2 cells tall",
}
KEYWORDS = {"fill", "box", "hollow", "walls", "set", "place", "line", "repeat", "copy",
            "flipx", "flipz", "gable", "gablez"}

# Blocks with no cube-model geometry (entity/block-entity models). mc-probe's
# vocab() drops them via render.has_geometry; render2 already draws fallback
# cubes for them but its mc.py copy still rejects them at parse time.
_EXTRA_DIRS = ["chest", "trapped_chest", "ender_chest", "copper_chest",
               "exposed_copper_chest", "weathered_copper_chest",
               "oxidized_copper_chest", "waxed_copper_chest",
               "waxed_exposed_copper_chest", "waxed_weathered_copper_chest",
               "waxed_oxidized_copper_chest", "shulker_box",
               "player_head", "player_wall_head", "zombie_head", "zombie_wall_head",
               "creeper_head", "creeper_wall_head", "dragon_head", "dragon_wall_head",
               "piglin_head", "piglin_wall_head", "skeleton_skull", "skeleton_wall_skull",
               "wither_skeleton_skull", "wither_skeleton_wall_skull"]
_EXTRA_NONE = ["water", "lava"]
_COLORS = ("white black red orange yellow lime green cyan light_blue gray "
           "light_gray brown purple blue magenta pink").split()
EXTRA_BLOCKS = {b: list(DIRS) for b in _EXTRA_DIRS + [f"{c}_banner" for c in _COLORS]
                + [f"{c}_wall_banner" for c in _COLORS]}
EXTRA_BLOCKS.update({b: [] for b in _EXTRA_NONE})
NO_GEOMETRY = frozenset(EXTRA_BLOCKS)

# Unambiguous model spellings -> canonical name (tools warn when used).
ALIASES = {
    "brick": "bricks", "chain": "iron_chain", "grass": "grass_block",
    "sign": "oak_sign", "wall_sign": "oak_sign",
    "deepslate_tile": "deepslate_tiles",
    "copper_stairs": "cut_copper_stairs", "copper_slab": "cut_copper_slab",
    "exposed_copper_stairs": "exposed_cut_copper_stairs",
    "exposed_copper_slab": "exposed_cut_copper_slab",
    "weathered_copper_stairs": "weathered_cut_copper_stairs",
    "weathered_copper_slab": "weathered_cut_copper_slab",
    "oxidized_copper_stairs": "oxidized_cut_copper_stairs",
    "oxidized_copper_slab": "oxidized_cut_copper_slab",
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


def _vocab_path():
    for cand in (os.environ.get("MC_VOCAB", ""),
                 os.path.join(ROOT, ".mcassets", "vocab.json"),
                 os.path.join(ROOT, "..", "mc-probe", ".mcassets", "vocab.json"),
                 os.path.join(ROOT, "..", "tool2", ".mcassets", "vocab.json")):
        if cand and os.path.exists(cand):
            return cand
    return None


@functools.lru_cache(None)
def vocab():
    """{block: set(options)} + '__walls__'. Same source as mc-probe, plus EXTRA_BLOCKS.
    If vocab.json has not been generated yet on a fresh clone (after fetch_assets.py),
    builds it automatically via mc-probe/mc.py."""
    path = _vocab_path()
    if path is None:
        mc_dir = os.path.join(ROOT, "..", "mc-probe")
        if os.path.isdir(os.path.join(mc_dir, ".mcassets", "blockstates")):
            import importlib.util, sys
            if mc_dir not in sys.path:
                sys.path.append(mc_dir)
            spec = importlib.util.spec_from_file_location("_mcprobe_mc", os.path.join(mc_dir, "mc.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.vocab()
            path = _vocab_path()
    if path is None:
        raise SystemExit("missing vocab.json: run `python3 ../mc-probe/fetch_assets.py --all` first")
    with open(path) as f:
        out = {k: (v if k == "__walls__" else set(v)) for k, v in json.load(f).items()}
    for b, opts in EXTRA_BLOCKS.items():
        out.setdefault(b, set(opts))
    return out


def wall_variant(b):
    return vocab()["__walls__"].get(b)


class BuildError(Exception):
    pass


class _Skip(Exception):
    pass


BAD = object()
AIR = object()


def extract(text):
    """Last ``` fenced block; an unclosed fence (truncated output) runs to EOF."""
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.S)
    if blocks:
        return blocks[-1]
    m = re.search(r"```[^\n]*\n(.*)", text, re.S)
    return m.group(1) if m else text


def _close_block(block, strict):
    """Unique close spelling of an unknown block, or None (tolerant mode only additions)."""
    V = [b for b in vocab() if b != "__walls__"]
    for cand in (block + "s", block[:-1] if block.endswith("s") else None):
        if cand in V:
            return cand
    close = difflib.get_close_matches(block, V, n=3)
    if not close:
        return None
    sm = difflib.SequenceMatcher(None, block, close[0]).ratio()
    second = difflib.SequenceMatcher(None, block, close[1]).ratio() if len(close) > 1 else 0.0
    return close[0] if sm >= 0.87 and sm - second >= 0.04 else None


def _canon(block, opts, lineno, strict=False, warns=None):
    V = vocab()
    orig = block
    if block in ALIASES and ALIASES[block] in V:
        block = ALIASES[block]
        if not strict and warns is not None and orig != block:
            warns.append(f"L{lineno}: '{orig}' read as '{block}'")
    if block not in V or block == "__walls__":
        close = _close_block(block, strict) if not strict else None
        if close:
            if warns is not None:
                warns.append(f"L{lineno}: '{block}' read as '{close}' (check spelling)")
            block = close
        else:
            sugg = difflib.get_close_matches(block, [b for b in V if b != "__walls__"], n=3)
            hint = f" Did you mean: {', '.join(sugg)}?" if sugg else ""
            raise BuildError(f"L{lineno}: unknown block '{block}'.{hint} Fix the spelling.")
    allowed = V[block]
    kept = []
    for o in opts:
        if o == "": continue
        if o not in allowed:
            if not strict and o in ORDER:
                if warns is not None:
                    warns.append(f"L{lineno}: dropped option ':{o}' -- {block} does not take it")
                continue
            why = OPTION_HELP.get(kind(block), f"{block} takes " +
                                  ("|".join(sorted(allowed, key=ORDER.index)) if allowed else "no options"))
            raise BuildError(f"L{lineno}: bad option ':{o}' for {block}: {why}.")
        if o not in kept:
            kept.append(o)
    opts = kept
    dirs = [o for o in opts if o in DIRS]
    axes = [o for o in opts if o in ("x", "y", "z")]
    conflict = len(dirs) > 1 or len(axes) > 1 or {"top", "double"} <= set(opts)
    if conflict:
        if strict:
            raise BuildError(f"L{lineno}: conflicting options {':'.join(opts)} for {block}: use one direction only.")
        keep = []
        seen_dir = seen_ax = False
        for o in opts:
            if o in DIRS and seen_dir: continue
            if o in ("x", "y", "z") and seen_ax: continue
            if o == "double" and "top" in keep: continue
            if o == "top" and "double" in keep: continue
            keep.append(o); seen_dir = seen_dir or o in DIRS; seen_ax = seen_ax or o in ("x", "y", "z")
        if warns is not None and opts != keep:
            warns.append(f"L{lineno}: conflicting options for {block} -- kept {':'.join(keep) or '(none)'}")
        opts = keep
    if not [o for o in opts if o in DIRS] and kind(block) in ("stairs", "door"):
        opts = ["front"] + list(opts)
    opts = [o for o in opts if o != "y"]
    return ":".join([block] + sorted(opts, key=ORDER.index))


def _flip_spec(spec, axis):
    swap = {"front": "back", "back": "front"} if axis == "z" else {"left": "right", "right": "left"}
    p = spec.split(":")
    return ":".join([p[0]] + [swap.get(o, o) for o in p[1:]])


def parse_with_warnings(text, n=N, strict=False, max_errors=6):
    """Parse -> (blocks, warnings). Raises BuildError (short, fix-it messages)."""
    pal, blocks, errors, warns = {}, {}, [], []

    def warn(msg):
        warns.append(msg)

    def coord(tok, axis, lineno):
        if not re.fullmatch(r"[+-]?\d+", tok):
            raise BuildError(f"L{lineno}: '{tok}' is not a number -- coordinates are integers like '3'.")
        v = int(tok)
        if strict:
            if not 0 <= v < n:
                raise BuildError(f"L{lineno}: {axis}={v} is outside 0-{n - 1}. Move it inside the grid.")
        elif not -64 <= v < n + 64:
            raise BuildError(f"L{lineno}: {axis}={v} is far outside the grid (0-{n - 1}).")
        return v

    def num(tok, lineno, what="number"):
        if not re.fullmatch(r"[+-]?\d+", tok):
            raise BuildError(f"L{lineno}: '{tok}' is not a {what} -- use an integer.")
        return int(tok)

    def resolve(tok, lineno):
        """Symbol token -> spec string, None for air. Accepts sym, sym:opts, or a block name."""
        if tok == ".":
            return None
        base_tok, _, optstr = tok.partition(":")
        extra = optstr.split(":") if optstr else []
        if base_tok in pal:  # palette symbol, optionally with overriding options
            s = pal[base_tok]
            if s is BAD:
                raise _Skip()
            if s is AIR:
                return None
            if extra:
                blk, old = s.split(":")[0], s.split(":")[1:]
                merged = [o for o in old if o not in DIRS and o not in ("x", "y", "z")] + extra
                return _canon(blk, merged, lineno, strict, warns)
            return s
        if tok in vocab() or base_tok in vocab() or base_tok in ALIASES:
            return _canon(base_tok, extra, lineno, strict, warns)
        raise BuildError(f"L{lineno}: '{tok}' is not defined. Add a palette line '{tok.split(':')[0]} <block>' "
                         f"at the top, or use the block name itself.")

    def put(p, s):
        if s is None: blocks.pop(p, None)
        else: blocks[p] = s

    def coords(toks, lineno):
        return [coord(v, "xyz"[i % 3], lineno) for i, v in enumerate(toks)]

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if not strict:
            line = line.replace(",", " ").replace(";", " ")
            line = line.replace("(", " ").replace(")", " ").replace("[", " ").replace("]", " ")
        t = line.split()
        if not t:
            continue
        kw = t[0].lower().rstrip(":")
        try:
            if kw in ("fill", "box", "hollow", "walls"):
                if len(t) != 8:
                    raise BuildError(f"L{lineno}: {kw} needs a symbol + 6 numbers "
                                     f"(x1 y1 z1 x2 y2 z2), got {len(t) - 1} values: '{line[:48]}'.")
                s = resolve(t[1], lineno)
                c = coords(t[2:], lineno)
                xs, ys, zs = sorted((c[0], c[3])), sorted((c[1], c[4])), sorted((c[2], c[5]))
                for x in range(xs[0], xs[1] + 1):
                    for y in range(ys[0], ys[1] + 1):
                        for z in range(zs[0], zs[1] + 1):
                            if kw == "hollow" and not (x in xs or y in ys or z in zs):
                                continue
                            if kw == "walls" and not (x in xs or z in zs):
                                continue
                            put((x, y, z), s)
            elif kw in ("set", "place"):
                if len(t) < 5:
                    raise BuildError(f"L{lineno}: set needs a symbol + x y z triples, e.g. 'set p 1 2 3'.")
                s = resolve(t[1], lineno)
                nums = t[2:]
                if len(nums) % 3 and not strict:
                    warn(f"L{lineno}: set has {len(nums)} numbers (not x3) -- dropped the incomplete last block.")
                    nums = nums[:len(nums) - len(nums) % 3]
                elif len(nums) % 3:
                    raise BuildError(f"L{lineno}: set needs x y z triples, got {len(nums)} numbers.")
                c = coords(nums, lineno)
                for i in range(0, len(c), 3):
                    put(tuple(c[i:i + 3]), s)
            elif kw == "line":
                if len(t) != 8:
                    raise BuildError(f"L{lineno}: line needs a symbol + 2 endpoints (6 numbers), got {len(t) - 1} values.")
                s = resolve(t[1], lineno)
                c = coords(t[2:], lineno)
                a, b = c[:3], c[3:]
                steps = max(abs(b[i] - a[i]) for i in range(3))
                if steps == 0:
                    put(tuple(a), s)
                else:
                    for i in range(steps + 1):
                        put(tuple(int(math.floor(a[j] + (b[j] - a[j]) * i / steps + 0.5)) for j in range(3)), s)
            elif kw == "repeat":
                if len(t) != 9:
                    raise BuildError(f"L{lineno}: repeat needs: repeat <symbol> x y z dx dy dz count.")
                s = resolve(t[1], lineno)
                c = coords(t[2:5], lineno)
                d = [num(v, lineno) for v in t[5:8]]
                cnt = num(t[8], lineno, "count")
                if cnt < 1 or cnt > 512 or d == [0, 0, 0]:
                    raise BuildError(f"L{lineno}: repeat needs count 1-512 and a non-zero step.")
                for i in range(cnt):
                    put(tuple(c[j] + i * d[j] for j in range(3)), s)
            elif kw in ("copy", "flipx", "flipz"):
                need = 10 if kw == "copy" else 8
                if len(t) != need:
                    raise BuildError(f"L{lineno}: {kw} needs a box (6 numbers) + "
                                     f"{'dx dy dz' if kw == 'copy' else 'plane*2'}, got {len(t) - 1} values.")
                c = coords(t[1:7], lineno)
                xs, ys, zs = sorted((c[0], c[3])), sorted((c[1], c[4])), sorted((c[2], c[5]))
                src = [(p, s) for p, s in list(blocks.items())
                       if xs[0] <= p[0] <= xs[1] and ys[0] <= p[1] <= ys[1] and zs[0] <= p[2] <= zs[1]]
                if kw == "copy":
                    d = [num(v, lineno) for v in t[7:10]]
                    for p, s in src:
                        put(tuple(p[j] + d[j] for j in range(3)), s)
                else:
                    plane2 = num(t[7], lineno, "plane*2")
                    ax = 0 if kw == "flipx" else 2
                    for p, s in src:
                        q = list(p); q[ax] = plane2 - p[ax]
                        put(tuple(q), _flip_spec(s, "x" if ax == 0 else "z"))
            elif kw in ("gable", "gablez"):
                if len(t) != 10:
                    raise BuildError(f"L{lineno}: {kw} needs: {kw} <slope1> <slope2> <ridge> x1 y1 z1 x2 y2 z2.")
                fs, bs = resolve(t[1], lineno), resolve(t[2], lineno)
                rs = None if t[3] in ("-", ".") else resolve(t[3], lineno)
                c = coords(t[4:], lineno)
                x1, x2 = sorted((c[0], c[3])); z1, z2 = sorted((c[2], c[5])); y1 = c[1]
                span = (z2 - z1) if kw == "gable" else (x2 - x1)
                if span < 2:
                    raise BuildError(f"L{lineno}: {kw} needs slope span >= 3 "
                                     f"({'z' if kw == 'gable' else 'x'}), got {span + 1}.")
                i = 0
                while i < span - i:
                    for k in range(x1, x2 + 1) if kw == "gable" else range(z1, z2 + 1):
                        if kw == "gable":
                            put((k, y1 + i, z1 + i), fs); put((k, y1 + i, z2 - i), bs)
                        else:
                            put((x1 + i, y1 + i, k), fs); put((x2 - i, y1 + i, k), bs)
                    i += 1
                if i == span - i and rs is not None:
                    for k in range(x1, x2 + 1) if kw == "gable" else range(z1, z2 + 1):
                        put((k, y1 + i, z1 + i), rs) if kw == "gable" else put((x1 + i, y1 + i, k), rs)
            elif len(t) == 2 and kw not in KEYWORDS and len(t[0]) <= (2 if strict else 8):
                sym, spec_tok = t[0], t[1]
                if sym == ".":
                    if spec_tok == "air":
                        continue
                    if strict:
                        raise BuildError(f"L{lineno}: '.' is air -- it needs no palette line. Delete this line.")
                    warn(f"L{lineno}: ignored '{line}' ('.' already means air).")
                    continue
                if spec_tok in ("air", "."):
                    if sym in pal and not strict:
                        warn(f"L{lineno}: '{sym}' redefined as air.")
                    pal[sym] = AIR
                    continue
                if sym in pal and pal[sym] is not BAD:
                    if strict:
                        raise BuildError(f"L{lineno}: symbol '{sym}' defined twice -- delete one line.")
                    parts = spec_tok.split(":")
                    try:
                        new = _canon(parts[0].removeprefix("minecraft:"), parts[1:], lineno, strict, warns)
                    except BuildError:
                        pal[sym] = BAD
                        raise
                    if new != pal[sym]:
                        warn(f"L{lineno}: '{sym}' redefined ({pal[sym]} -> {new}); later lines use the new one.")
                    pal[sym] = new
                    continue
                parts = spec_tok.split(":")
                pal[sym] = BAD  # report a bad palette block once, not per use
                pal[sym] = _canon(parts[0].removeprefix("minecraft:"), parts[1:], lineno, strict, warns)
            else:
                if strict or len(t) > 40:
                    raise BuildError(f"L{lineno}: can't read '{line[:40]}'. "
                                     f"Lines are '<symbol> <block>', 'fill ...' or 'set ...'.")
                warn(f"L{lineno}: skipped unreadable line '{line[:40]}'.")
        except _Skip:
            continue
        except BuildError as e:
            errors.append(str(e))
            if len(errors) >= max_errors:
                break
    if not errors and not blocks:
        errors.append("Empty build: add at least one fill/set line.")
    if errors:
        raise BuildError("\n".join(errors))
    if not strict:
        # Shift a slightly out-of-grid build into the grid (shape preserved).
        xs, ys, zs = zip(*blocks)
        mins, maxs = [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]
        sizes = [maxs[i] - mins[i] + 1 for i in range(3)]
        big = [f"{'xyz'[i]} is {sizes[i]} wide" for i in range(3) if sizes[i] > n]
        if big:
            raise BuildError(f"Build too big for a {n}x{n}x{n} grid: {', '.join(big)}. "
                             f"Shrink it, or rebuild on a bigger grid.")
        shift = tuple(-mins[i] if mins[i] < 0 else (n - 1 - maxs[i] if maxs[i] >= n else 0)
                      for i in range(3))
        if any(shift):
            blocks = {(x + shift[0], y + shift[1], z + shift[2]): s for (x, y, z), s in blocks.items()}
            warn(f"Shifted the whole build by {shift} so it fits 0-{n - 1}. "
                 f"Keep coordinates inside the grid to avoid this.")
        # Doors are 2 cells tall: complete a lone half directly above (else below).
        added = 0
        for (x, y, z), s in list(blocks.items()):
            if kind(s) != "door":
                continue
            if blocks.get((x, y + 1, z)) == s or blocks.get((x, y - 1, z)) == s:
                continue
            if y + 1 < n and (x, y + 1, z) not in blocks:
                blocks[(x, y + 1, z)] = s; added += 1
            elif y > 0 and (x, y - 1, z) not in blocks:
                blocks[(x, y - 1, z)] = s; added += 1
            else:
                warn(f"Door at {x} {y} {z} has no room for its other half -- "
                     f"move it away from walls/floor/ceiling.")
        if added:
            warn(f"Added the missing top half of {added} door(s) (doors are 2 blocks tall).")
    else:
        for (x, y, z), s in blocks.items():
            if kind(s) == "door" and blocks.get((x, y + 1, z)) != s and blocks.get((x, y - 1, z)) != s:
                errors.append(f"Door at {x} {y} {z}: place the same door directly above or below it (2 tall).")
                if len(errors) >= max_errors: break
        if errors:
            raise BuildError("\n".join(errors))
    if not blocks:
        raise BuildError("Empty build: add at least one fill/set line.")
    return blocks, warns


def parse(text, max_errors=6, n=N, strict=False):
    """Parse build text -> {(x,y,z): spec}. Tolerant by default; strict=True = old behaviour."""
    blocks, _ = parse_with_warnings(text, n=n, strict=strict, max_errors=max_errors)
    return blocks


# ---------------------------------------------------------------- encoder

def _palette(blocks):
    specs = sorted(set(blocks.values()),
                   key=lambda s: (-sum(v == s for v in blocks.values()), s))
    pal, used = {}, set()
    alnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    for s in specs:
        name = base(s)
        cands = [name[0], name[0].upper()] + [c for c in name.replace("_", "") if c.isalpha()] + \
                [c.upper() for c in name if c.isalpha()] + list(alnum) + [a + b for a in alnum[:26] for b in alnum]
        sym = next(c for c in cands if c not in used)
        used.add(sym); pal[s] = sym
    return pal, specs


def _best_box(blocks, todo, p, n):
    s = blocks[p]
    best = None
    for order in ((0, 2, 1), (2, 0, 1), (0, 1, 2), (1, 0, 2)):
        lo, hi = list(p), list(p)
        for ax in order:
            while True:
                hi[ax] += 1
                if hi[ax] >= n or not all(blocks.get(q) == s for q in _box(lo, hi) if q[ax] == hi[ax]):
                    hi[ax] -= 1; break
        gain = sum(q in todo for q in _box(lo, hi))
        if best is None or gain > best[0]:
            best = (gain, lo[:], hi[:])
    return best


def _shell(lo, hi):
    for p in _box(lo, hi):
        if any(p[i] in (lo[i], hi[i]) for i in range(3)):
            yield p


def _walls_cells(lo, hi):
    for p in _box(lo, hi):
        if p[0] in (lo[0], hi[0]) or p[2] in (lo[2], hi[2]):
            yield p


def _run_hi(blocks, lo, ax, n):
    """Contiguous present-cell run from lo along +ax (candidate hi values)."""
    hi = lo[ax]
    while hi + 1 < n:
        q = list(lo); q[ax] = hi + 1
        if tuple(q) not in blocks:
            break
        hi += 1
    return hi


def _best_walls(blocks, todo, p, n):
    """Largest 4-sided wall box (same spec) with lo corner p, or None.

    Candidate hi corners: every combination of the three edge-run lengths from
    p -- each candidate is validated as a whole, so holes (windows/doors,
    overwritten by later lines) are fine as long as >=75% of wall cells are s
    and no already-placed cell would be clobbered."""
    s = blocks[p]
    lo = list(p)
    runs = [_run_hi(blocks, lo, ax, n) for ax in range(3)]
    best = None
    combos = ((hx, hy, hz) for hx in range(lo[0], runs[0] + 1)
              for hz in range(lo[2], runs[2] + 1) for hy in range(lo[1], runs[1] + 1))
    if (runs[0] - lo[0] + 1) * (runs[1] - lo[1] + 1) * (runs[2] - lo[2] + 1) > 20000:
        combos = [(runs[0], runs[1], runs[2])]  # huge builds: only the maximal box
    for hx, hy, hz in combos:
                hi = [hx, hy, hz]
                if hi[0] <= lo[0] or hi[2] <= lo[2]:
                    continue
                allcells = list(_walls_cells(lo, hi))
                scells = [q for q in allcells if blocks.get(q) == s]
                if len(scells) < 0.75 * len(allcells):
                    continue
                if any(q not in todo and blocks.get(q) != s for q in allcells):
                    continue
                gain = sum(q in todo for q in scells)
                if gain >= 4 and (best is None or gain > best[0]):
                    best = (gain, lo[:], hi[:])
    return best


def _gable_at(blocks, todo, p, n, pal):
    """Best gable/gablez candidate anchored at p (an eave cell), or None.

    Cells: slope rows of same-base stairs facing each other + a uniform ridge
    row for odd spans. Emitted only if every cell matches exactly."""
    spec = blocks[p]
    parts = spec.split(":")
    if kind(spec) != "stairs":
        return None
    if "front" in parts[1:]:
        other_dir, orient = "back", "gable"
    elif "left" in parts[1:]:
        other_dir, orient = "right", "gablez"
    else:
        return None
    opp = ":".join([parts[0]] + [other_dir if o in DIRS else o for o in parts[1:]])
    x1, y1, z1 = p
    if opp not in pal:
        return None
    # run length along the ridge axis
    if orient == "gable":
        x2 = x1
        while x2 + 1 < n and blocks.get((x2 + 1, y1, z1)) == spec:
            x2 += 1
        ridge_len = x2 - x1 + 1
    else:
        x2 = x1
        z2run = z1
        while z2run + 1 < n and blocks.get((x1, y1, z2run + 1)) == spec:
            z2run += 1
        ridge_len = z2run - z1 + 1
    if ridge_len < 2:
        return None
    best = None
    for span in range(3, 17):
        if orient == "gable" and z1 + span - 1 >= n:
            break
        if orient == "gablez" and x1 + span - 1 >= n:
            break
        cells, ok, ridge = [], True, None
        for i in range(span // 2):
            for k in range(ridge_len):
                a = (x1 + k, y1 + i, z1 + i) if orient == "gable" else (x1 + i, y1 + i, z1 + k)
                b = (x1 + k, y1 + i, z1 + span - 1 - i) if orient == "gable" else (x1 + span - 1 - i, y1 + i, z1 + k)
                if blocks.get(a) != spec or blocks.get(b) != opp:
                    ok = False; break
                cells += [a, b]
            if not ok:
                break
        if ok and span % 2 == 1:
            mid = span // 2
            row = [((x1 + k, y1 + mid, z1 + mid) if orient == "gable"
                    else (x1 + mid, y1 + mid, z1 + k)) for k in range(ridge_len)]
            specs = {blocks.get(q) for q in row}
            if len(specs) == 1 and None not in specs:
                ridge = specs.pop(); cells += row
            else:
                ok = False
        if ok:
            gain = sum(q in todo for q in cells)
            if orient == "gable":
                line = f"gable {pal[spec]} {pal[opp]} {pal[ridge] if ridge else '-'} " \
                       f"{x1} {y1} {z1} {x2} {y1} {z1 + span - 1}"
            else:
                line = f"gablez {pal[spec]} {pal[opp]} {pal[ridge] if ridge else '-'} " \
                       f"{x1} {y1} {z1} {x2 + span - 1} {y1} {z2run}"
            score = gain / len(line)
            if best is None or score > best[0]:
                best = (score, line, cells)
    return best


def _best_hollow(blocks, todo, p, n):
    """Largest shell of spec blocks with lo corner p, or None. Interior is left for later lines.
    Same candidate enumeration/validation as _best_walls (>=75% shell cells are s)."""
    s = blocks[p]
    lo = list(p)
    runs = [_run_hi(blocks, lo, ax, n) for ax in range(3)]
    best = None
    combos = ((hx, hy, hz) for hx in range(lo[0], runs[0] + 1)
              for hz in range(lo[2], runs[2] + 1) for hy in range(lo[1], runs[1] + 1))
    if (runs[0] - lo[0] + 1) * (runs[1] - lo[1] + 1) * (runs[2] - lo[2] + 1) > 20000:
        combos = [(runs[0], runs[1], runs[2])]
    for hx, hy, hz in combos:
                hi = [hx, hy, hz]
                interior = 1
                for i in range(3):
                    interior *= max(0, hi[i] - lo[i] - 1)
                if interior < 1 or sum(hi[i] > lo[i] for i in range(3)) < 2:
                    continue
                allcells = list(_shell(lo, hi))
                scells = [q for q in allcells if blocks.get(q) == s]
                if len(scells) < 0.75 * len(allcells):
                    continue
                if any(q not in todo and blocks.get(q) != s for q in allcells):
                    continue
                gain = sum(q in todo for q in scells)
                if gain >= 4 and (best is None or gain > best[0]):
                    best = (gain, lo[:], hi[:])
    return best


_DIRS13 = []
for _dx in (-1, 0, 1):
    for _dy in (-1, 0, 1):
        for _dz in (-1, 0, 1):
            if (_dx, _dy, _dz) != (0, 0, 0) and \
               next(v for v in (_dx, _dy, _dz) if v) > 0:
                _DIRS13.append((_dx, _dy, _dz))


def _runs(pts):
    """Candidate (step_kind, first, last, step, pts) runs of >=3 along 13 directions."""
    out = []
    pts = set(pts)
    for d in _DIRS13:
        groups = {}
        for p in pts:
            key = (p[1] * d[2] - p[2] * d[1], p[2] * d[0] - p[0] * d[2], p[0] * d[1] - p[1] * d[0])
            groups.setdefault(key, []).append(p)
        for g in groups.values():
            if len(g) < 3:
                continue
            g.sort(key=lambda p: sum(p[i] * d[i] for i in range(3)))
            # consecutive unit steps -> line; constant wider steps -> repeat
            run = [g[0]]
            for prev, cur in zip(g, g[1:]):
                step = tuple(cur[i] - prev[i] for i in range(3))
                if run[-1] is g[0] and len(run) == 1:
                    run.append(cur); last_step = step; continue
                if step == last_step:
                    run.append(cur)
                else:
                    if len(run) >= 3:
                        out.append(tuple(run))
                    run = [prev, cur]; last_step = step
            if len(run) >= 3:
                out.append(tuple(run))
    return out


def encode(blocks, n=N, extended=False, classic=None):
    """Canonical build text: palette + fill/set ONLY (the training format).

    extended=True (old tool2 v2) may additionally use hollow/walls/line/
    repeat/gable where shorter -- accepted input, never canonical output.
    classic= is the old alias (classic=True == extended=False).
    parse(encode(b)) == b always (tested)."""
    if classic is not None:
        extended = not classic
    classic = not extended
    pal, specs = _palette(blocks)
    lines = [f"{pal[s]} {s}" for s in specs]
    todo = set(blocks)
    fills, singles = [], {}
    # next start = min(todo) by (y, z, x); todo only shrinks, so walk one sorted
    # list instead of rescanning todo each time (same choice, O(n log n))
    order = sorted(todo, key=lambda p: (p[1], p[2], p[0]))
    oi = 0
    while todo:
        while order[oi] not in todo:
            oi += 1
        p = order[oi]
        s = blocks[p]
        gain, lo, hi = _best_box(blocks, todo, p, n)
        fill_line = f"fill {pal[s]} {lo[0]} {lo[1]} {lo[2]} {hi[0]} {hi[1]} {hi[2]}"
        # (score, preference rank, line, cells); ties prefer fill > walls > hollow > gable
        cands = [(gain / max(1, len(fill_line)), 3, fill_line, list(_box(lo, hi)))]
        if not classic:
            w = _best_walls(blocks, todo, p, n)
            if w:
                wg, wlo, whi = w
                wl = f"walls {pal[s]} {wlo[0]} {wlo[1]} {wlo[2]} {whi[0]} {whi[1]} {whi[2]}"
                wcells = [q for q in _walls_cells(wlo, whi) if blocks.get(q) == s]
                cands.append((sum(q in todo for q in wcells) / len(wl), 2, wl, wcells))
            h = _best_hollow(blocks, todo, p, n)
            if h:
                hg, hlo, hhi = h
                hl = f"hollow {pal[s]} {hlo[0]} {hlo[1]} {hlo[2]} {hhi[0]} {hhi[1]} {hhi[2]}"
                hcells = [q for q in _shell(hlo, hhi) if blocks.get(q) == s]
                cands.append((sum(q in todo for q in hcells) / len(hl), 1, hl, hcells))
            g = _gable_at(blocks, todo, p, n, pal)
            if g:
                cands.append((g[0], 0, g[1], g[2]))
        _, _, line, cells = max(cands, key=lambda c: (c[0], c[1]))
        todo -= set(cells)
        if len(cells) == 1:
            singles.setdefault(s, []).append(p)
        else:
            fills.append(line)
    lines += fills
    extra = []
    for s, ps in singles.items():
        rest = list(ps)
        if not classic:
            cands = []
            for run in _runs(rest):
                step = tuple(run[1][i] - run[0][i] for i in range(3))
                if any(tuple(run[k + 1][i] - run[k][i] for i in range(3)) != step
                       for k in range(len(run) - 1)):
                    continue
                unit = max(abs(v) for v in step) == 1 and sum(v != 0 for v in step) >= 1
                if unit:
                    txt = f"line {pal[s]} " + " ".join(map(str, run[0] + run[-1]))
                else:
                    txt = f"repeat {pal[s]} " + " ".join(map(str, run[0])) + " " + \
                          " ".join(map(str, step)) + f" {len(run)}"
                marginal = sum(len(" ".join(map(str, q))) + 1 for q in run)
                if len(txt) < marginal:
                    cands.append((-len(run), run[0], txt, run))
            cands.sort(key=lambda c: (c[0], c[1]))
            used = set()
            for _, _, txt, run in cands:
                if any(q in used for q in run):
                    continue
                used.update(run); extra.append(txt)
            rest = [q for q in rest if q not in used]
        for i in range(0, len(rest), 8):
            extra.append(f"set {pal[s]} " + " ".join(f"{x} {y} {z}" for x, y, z in rest[i:i + 8]))
    lines += sorted(extra)
    return "\n".join(lines) + "\n"


def _box(lo, hi):
    for x in range(lo[0], hi[0] + 1):
        for y in range(lo[1], hi[1] + 1):
            for z in range(lo[2], hi[2] + 1):
                yield (x, y, z)


def to_json_fills(text):
    """Same build as a JSON list (one entry per block; legacy token comparison only)."""
    blocks = parse(text)
    return json.dumps([{"block": s, "from": list(p), "to": list(p)}
                       for p, s in sorted(blocks.items())])


# ---------------------------------------------------------------- scoring (unchanged from mc-probe)

def _arrays(blocks, names, N):
    occ = np.zeros((N, N, N), bool)
    ids = np.zeros((N, N, N), np.int32)
    for (x, y, z), s in blocks.items():
        occ[x, y, z] = True
        ids[x, y, z] = names.setdefault(base(s), len(names) + 1)
    return occ, ids


def score(target, pred, seen=None, n=None):
    """Voxel IoU at best translation (see mc-probe/mc.py: identical algorithm)."""
    N = n or max(16, 1 + max(max(p) for p in list(target) + list(pred or {})))
    names = {}
    A, Ai = _arrays(target, names, N)
    if not pred:
        return {"iou": 0.0, "tiou": 0.0, "iou_shift_le2": 0.0, "iou_vis": 0.0, "tiou_vis": 0.0,
                "iou_hid": 0.0, "tiou_hid": 0.0, "shift": None}
    B, Bi = _arrays(pred, names, N)
    P = 2 * N
    fa = np.fft.rfftn(A.astype(float), (P, P, P))
    fb = np.fft.rfftn(B.astype(float), (P, P, P))
    inter = np.rint(np.fft.irfftn(fa * np.conj(fb), (P, P, P))).astype(int)
    iou = inter / (A.sum() + B.sum() - inter)
    idx2 = [d % P for d in range(-2, 3)]
    iou_le2 = float(iou[np.ix_(idx2, idx2, idx2)].max())
    cand = np.argwhere(iou >= iou.max() - 1e-9)
    shifts = [tuple(((c + N) % P) - N) for c in cand]
    shifts.sort(key=lambda t: sum(abs(v) for v in t))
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
    out = {"shift": [int(v) for v in t], "iou_shift_le2": iou_le2}
    for name, R in (("", np.ones_like(S)), ("_vis", S), ("_hid", ~S)):
        u = ((TA | PB) & R).sum()
        if u == 0:
            out["iou" + name] = out["tiou" + name] = None
            continue
        out["iou" + name] = float((TA & PB & R).sum() / u)
        out["tiou" + name] = float((TA & PB & R & (TI == PI)).sum() / u)
    return out


def box_baseline(target):
    xs, ys, zs = zip(*target)
    common = max(set(map(base, target.values())), key=lambda b: sum(base(v) == b for v in target.values()))
    return {(x, y, z): common for x in range(min(xs), max(xs) + 1)
            for y in range(min(ys), max(ys) + 1) for z in range(min(zs), max(zs) + 1)}


# ---------------------------------------------------------------- pipeline helpers

_CANON_KW = ("fill", "set")
_TOK = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z0-9]")


def is_canonical(text):
    """True if every non-palette line is fill/set (no shorthand/tool commands)."""
    for raw in text.splitlines():
        t = raw.split("#", 1)[0].split()
        if not t:
            continue
        kw = t[0].lower()
        if kw in KEYWORDS and kw not in _CANON_KW:
            return False
    return True


def token_estimate(text):
    """Rough text-token count (regex words/numbers/punct; no tokenizer offline).
    Multiply by ~1.3 safety factor when budgeting against a real limit."""
    return len(_TOK.findall(text))


def _transformed(blocks, rot, mirx, mirz):
    """Rotate (quarter turns about y, options remapped) + optional mirrors, cropped to origin."""
    out = dict(blocks)
    swap = {"front": "right", "right": "back", "back": "left", "left": "front",
            "x": "z", "z": "x"}
    for _ in range(rot % 4):
        zmax = max(p[2] for p in out)
        nxt = {}
        for (x, y, z), s in out.items():
            parts = s.split(":")
            nxt[(zmax - z, y, x)] = ":".join([parts[0]] + [swap.get(o, o) for o in parts[1:]])
        out = nxt
    if mirx or mirz:
        xmax = max(p[0] for p in out); zmax = max(p[2] for p in out)
        nxt = {}
        for (x, y, z), s in out.items():
            parts = s.split(":"); opts = parts[1:]
            if mirx:
                x = xmax - x
                opts = [{"left": "right", "right": "left"}.get(o, o) for o in opts]
            if mirz:
                z = zmax - z
                opts = [{"front": "back", "back": "front"}.get(o, o) for o in opts]
            nxt[(x, y, z)] = ":".join([parts[0]] + opts)
        out = nxt
    xs, ys, zs = zip(*out)
    mx, my, mz = min(xs), min(ys), min(zs)  # once, not per block
    return {(x - mx, y - my, z - mz): s for (x, y, z), s in out.items()}


def canonical_hashes(blocks):
    """Hashes of the build under all rotations/mirrors (crop-normalised) --
    for duplicate / near-duplicate rejection incl. rotated and mirrored copies.
    Exact-match only; near-duplicates are caught in make_dataset by IoU >= 0.9
    against test builds on the shape-occupancy hash set."""
    import hashlib
    hs = set()
    for rot in range(4):
        for mirx in (False, True):
            for mirz in (False,):
                b = _transformed(blocks, rot, mirx, mirz)
                payload = ";".join(f"{x},{y},{z}={s}" for (x, y, z), s in sorted(b.items()))
                hs.add(hashlib.sha256(payload.encode()).hexdigest())
    return hs


def crop(blocks):
    xs, ys, zs = zip(*blocks)
    mx, my, mz = min(xs), min(ys), min(zs)  # once, not per block
    return {(x - mx, y - my, z - mz): s for (x, y, z), s in blocks.items()}
