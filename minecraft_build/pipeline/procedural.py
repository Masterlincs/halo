"""Original procedural 16x16 texture generator (no Mojang pixels, no downloads).

Every texture is synthesised from the texture *name* with simple invented patterns
(planks, brick courses, bark stripes, log rings, glass frames, speckled leaves, ...)
using only numpy/Pillow. Deterministic: same name -> same pixels (md5-seeded).

COLOUR FIX (pipeline): the old generator fell through to a *random-hue* fallback
for unhandled names (quartz_block_side etc. rendered pink/green). Now:
  * quartz and a few other named families get explicit correct bases, and the
    generic fallback is neutral grey (never a random hue);
  * PLAINLY: if the local game texture `.mcassets/textures/block/<name>.png`
    exists, we take its AVERAGE COLOUR (mean RGB over non-transparent pixels)
    and multiplicatively rescale our invented pattern so its mean matches.
    No Mojang pixels are copied -- only the average colour is borrowed, so
    every block keeps its real colour family. Alpha/cutouts stay ours.
`python3 texture_audit.py` verifies mean-colour match for every texture.
Textures with no local file (chest/water extras) keep their hand-set colours.

Used only when render's texture source is "procedural" (opt-in via
MC_TEXTURES=procedural or textures="procedural"; the default source is
"mojang"), and as the fallback for missing textures in custom folders.
Run `python3 procedural.py` to (re)generate the textures_procedural/ pack: it
collects every texture name referenced by the vocab block models in .mcassets.
"""
import hashlib, os, re
import numpy as np
from PIL import Image, ImageDraw

COLOURS = {  # 16 dye colours as plain RGB (our own choices)
    "white": (232, 232, 230), "light_gray": (160, 160, 160), "gray": (110, 110, 112),
    "black": (38, 38, 42), "brown": (118, 78, 48), "red": (176, 44, 38),
    "orange": (222, 125, 32), "yellow": (232, 196, 38), "lime": (128, 190, 52),
    "green": (62, 128, 44), "cyan": (52, 168, 180), "light_blue": (118, 172, 220),
    "blue": (52, 74, 184), "purple": (128, 52, 168), "magenta": (190, 74, 178),
    "pink": (232, 150, 178),
}
WOODS = {  # wood type -> (plank rgb, log rgb)
    "oak": ((176, 142, 90), (128, 104, 64)), "spruce": ((116, 86, 54), (88, 66, 42)),
    "birch": ((206, 188, 150), (196, 188, 172)), "jungle": ((166, 124, 78), (130, 102, 66)),
    "acacia": ((186, 112, 62), (104, 78, 52)), "dark_oak": ((96, 74, 46), (74, 58, 38)),
    "mangrove": ((150, 92, 70), (112, 72, 56)), "cherry": ((196, 144, 140), (146, 104, 96)),
    "bamboo": ((206, 190, 122), (190, 176, 112)), "crimson": ((140, 58, 74), (96, 44, 58)),
    "warped": ((66, 128, 128), (48, 96, 100)), "pale_oak": ((178, 170, 150), (140, 132, 114)),
    "poplar": ((198, 176, 128), (156, 138, 102)),
}


def _rng(name):
    return np.random.RandomState(int(hashlib.md5(name.encode()).hexdigest()[:8], 16))


def _img(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def _noise(rng, base, var=18, speckle=0.08, dark=0.6):
    a = np.zeros((16, 16, 4), np.float32)
    n = rng.normal(0, var, (16, 16, 1))
    a[..., :3] = np.array(base, np.float32) + n
    m = rng.random((16, 16))
    a[..., :3][m < speckle] *= dark
    a[..., :3][m > 1 - speckle] *= 1.25
    a[..., 3] = 255
    return a


def _wood_of(name):
    for w in WOODS:
        if name.startswith(w + "_") or name == w:
            return w
    return None


def _colour_of(name):
    for c in sorted(COLOURS, key=len, reverse=True):
        if name.startswith(c + "_") or name == c:
            return c
    return None


def _planks(rng, base):
    a = _noise(rng, base, 10, 0.03)
    for y in range(16):
        band = y // 4
        if y % 4 == 3:
            a[y, :, :3] *= 0.72  # board seam
        seam_x = (band * 5 + 3) % 16
        a[y, seam_x, :3] *= 0.85
        a[y, (seam_x + 1) % 16, :3] *= 0.88
    # grain streaks
    for _ in range(10):
        y, x = rng.randint(0, 16), rng.randint(0, 12)
        a[y, x:x + rng.randint(2, 5), :3] *= 0.88
    return a


def _log_side(rng, base):
    a = _noise(rng, base, 14, 0.04)
    for x in range(16):
        a[:, x, :3] *= 0.8 + 0.35 * ((x * 7) % 5) / 4
    return a


def _log_top(rng, base, bark):
    a = _noise(rng, base, 8, 0.02)
    yy, xx = np.mgrid[0:16, 0:16]
    ring = np.maximum(np.abs(xx - 7.5), np.abs(yy - 7.5)).astype(int)
    a[..., :3][ring % 2 == 0] *= 0.82
    edge = ring >= 7
    a[..., :3][edge] = np.array(bark) * rng.uniform(0.85, 1.05, (edge.sum(), 1))
    return a


def _bricks(rng, brick, mortar, bh=4):
    a = _noise(rng, brick, 12, 0.05)
    for y in range(16):
        if y % bh == bh - 1:
            a[y, :, :3] = np.array(mortar) * rng.uniform(0.9, 1.1, (16, 1))
        off = (y // bh) % 2 * 4
        for x in range(16):
            if (x + off) % 8 == 7:
                a[y, x, :3] = np.array(mortar)
    return a


def _cobble(rng, base):
    a = np.zeros((16, 16, 4), np.float32)
    a[..., :3] = np.array(base, np.float32)
    cells = rng.uniform(0.65, 1.2, (4, 4))
    for cy in range(4):
        for cx in range(4):
            blk = a[cy * 4:(cy + 1) * 4, cx * 4:(cx + 1) * 4, :3] * cells[cy, cx]
            blk += rng.normal(0, 12, blk.shape)
            a[cy * 4:(cy + 1) * 4, cx * 4:(cx + 1) * 4, :3] = blk
    for i in (3, 7, 11, 15):
        a[i, :, :3] *= 0.55; a[:, i, :3] *= 0.55
    a[..., 3] = 255
    return a


def _glass(rng, tint=None, centre_alpha=0, centre_rgb=None):
    a = np.zeros((16, 16, 4), np.float32)
    if centre_alpha:
        a[..., :3] = centre_rgb or tint or (200, 230, 235); a[..., 3] = centre_alpha
    edge = tint or (210, 235, 240)
    a[0, :, :3] = edge; a[15, :, :3] = edge; a[:, 0, :3] = edge; a[:, 15, :3] = edge
    a[0, :, 3] = a[15, :, 3] = a[:, 0, 3] = a[:, 15, 3] = 255
    for i in (4, 5, 9):  # shine streak
        if 0 < i < 15:
            a[i, 3, :3] = edge; a[i, 3, 3] = max(a[i, 3, 3], 200)
    return a


def _plant(rng, petal=(220, 90, 90), stem=(70, 130, 60), kind="flower"):
    a = np.zeros((16, 16, 4), np.float32)
    im = Image.fromarray(a.astype(np.uint8), "RGBA"); d = ImageDraw.Draw(im)
    d.line([(8, 15), (8, 7)], fill=stem + (255,), width=2)
    if kind == "flower":
        for dx, dy in ((-3, -3), (3, -3), (-3, 2), (3, 2), (0, -4), (0, 3)):
            d.ellipse([8 + dx - 2, 4 + dy - 2, 8 + dx + 2, 4 + dy + 2], fill=petal + (255,))
        d.ellipse([6, 3, 10, 7], fill=(240, 210, 80, 255))
    elif kind == "sapling":
        for cx, cy, r in ((5, 5, 3), (11, 4, 3), (8, 2, 3)):
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(90, 150, 70, 255))
    else:  # grass / crop blades
        for x in (3, 6, 9, 12):
            d.line([(x, 15), (x + rng.randint(-1, 2), rng.randint(4, 9))], fill=stem + (255,), width=2)
    return np.asarray(im, np.float32)


def _metal(rng, base):
    a = _noise(rng, base, 6, 0.02)
    a[:2, :, :3] *= 1.18; a[-1:, :, :3] *= 0.8; a[:, :2, :3] *= 1.1; a[:, -2:, :3] *= 0.85
    return a


def _flame(rng, deep, mid, tip):
    """Flame-shaped texture: transparent gaps, tongues tapering to the top,
    colour gradient deep->mid->tip upward. Row 15 = bottom of the flame."""
    a = np.zeros((16, 16, 4), np.float32)
    tongues = [(3, 12, 4.5), (8, 16, 5.0), (13, 13, 4.5)]  # (x centre, height, half-width)
    for x in range(16):
        prof = 0.0
        for cx, ch, w in tongues:
            d = abs(x - cx)
            if d < w:
                prof = max(prof, ch * (1.0 - (d / w) ** 2))
        if 2 <= x <= 13:
            prof = max(prof, 7.0)  # solid flame body, jagged top
        elif x in (1, 14):
            prof = max(prof, 4.0)
        h = int(round(prof)) + int(rng.randint(-1, 2))
        for row in range(16):
            up = 15 - row  # 0 at bottom edge
            if up < h:
                f = up / max(1, h)
                col = deep if f < 0.45 else (mid if f < 0.8 else tip)
                jitter = rng.normal(0, 10)
                a[row, x, :3] = np.clip(np.array(col, np.float32) + jitter, 0, 255)
                a[row, x, 3] = 255
    return a


def _generate_raw(name):
    """Return a PIL RGBA 16x16 original procedural texture for texture `name`."""
    n = name.removeprefix("block/")
    rng = _rng(n)
    wood, col = _wood_of(n), _colour_of(n)

    if n == "missingno":
        a = np.zeros((16, 16, 4), np.float32)
        yy, xx = np.mgrid[0:16, 0:16]
        a[(xx // 4 + yy // 4) % 2 == 0] = (255, 0, 255, 255); a[(xx // 4 + yy // 4) % 2 == 1] = (20, 20, 20, 255)
        return _img(a)
    if n in ("white", "__white__", "__solid__"):
        return _img(np.full((16, 16, 4), 255, np.float32))
    # glass family
    if n == "tinted_glass":
        return _img(_glass(rng, tint=(45, 45, 52), centre_alpha=175, centre_rgb=(38, 36, 42)))
    if n.endswith("stained_glass") and not n.endswith("pane"):  # *_stained_glass
        c = COLOURS.get(col or "", (200, 200, 200))
        return _img(_glass(rng, tint=c, centre_alpha=115, centre_rgb=c))
    if n in ("glass", "glass_pane_top") or n.endswith("_glass_pane_top"):
        return _img(_glass(rng))
    if n == "ice" or "_glass_pane" in n and col is None:
        a = _noise(rng, (150, 195, 245), 10, 0.03); a[..., 3] = 190
        a[:3, :3, :3] *= 1.15
        return _img(a)
    if n == "packed_ice":
        return _img(_noise(rng, (130, 170, 235), 14, 0.1))
    if n == "blue_ice":
        return _img(_noise(rng, (96, 140, 225), 10, 0.06))
    if n == "frosted_ice_1" or n.startswith("frosted_ice"):
        a = _noise(rng, (170, 210, 250), 16, 0.08); a[..., 3] = 205
        return _img(a)
    if n == "water":
        a = _noise(rng, (52, 95, 220), 14, 0.05); a[..., 3] = 185
        return _img(a)
    if n == "lava":
        a = _noise(rng, (225, 110, 30), 22, 0.12, 1.15); a[::5, :, :3] *= 0.7
        return _img(a)
    # flames: fire = orange/yellow, soul = blue/cyan. Alpha shape is essential
    # (renderer cutout): an opaque fill renders as a solid box.
    if n in ("fire_0", "fire_1", "campfire_fire"):
        return _img(_flame(rng, (198, 74, 18), (240, 140, 26), (252, 214, 96)))
    if n in ("soul_fire_0", "soul_fire_1", "soul_campfire_fire"):
        return _img(_flame(rng, (22, 110, 170), (40, 180, 210), (170, 240, 250)))
    if n == "campfire_log":  # brown bark (mean-match skipped for this one, see generate())
        return _img(_log_side(rng, (112, 82, 50)))
    if n == "campfire_log_lit":
        return _img(_log_side(rng, (128, 92, 50)))
    if n == "soul_campfire_log_lit":
        return _img(_log_side(rng, (92, 110, 96)))
    # leaves / vine: greyscale speckle (renderer tint multiplies, like biome tint)
    if "leaves" in n:
        a = np.zeros((16, 16, 4), np.float32)
        g = rng.uniform(95, 175, (16, 16))
        m = rng.random((16, 16))
        a[..., 0] = a[..., 1] = a[..., 2] = g; a[..., 3] = 255
        a[m < 0.33, 3] = 0; a[m > 0.9, :3] *= 0.55
        if "flowering" in n:
            pink = (rng.random((16, 16)) > 0.93)
            a[pink, :3] = (235, 150, 180); a[pink, 3] = 255
        return _img(a)
    if n == "vine" or "weeping_vines" in n or "twisting_vines" in n:
        a = np.zeros((16, 16, 4), np.float32)
        for x in range(1, 15, 3):
            a[:, x, :3] = 140; a[:, x, 3] = 255
            a[:, x + 1, :3] = 100; a[:, x + 1, 3] = 255
        a[rng.random((16, 16)) > 0.75] = (0, 0, 0, 0)
        return _img(a)
    if n in ("grass_block_top",) or n.endswith("_grass_top"):
        a = np.zeros((16, 16, 4), np.float32)
        g = rng.uniform(115, 175, (16, 16)); a[..., 0] = a[..., 1] = a[..., 2] = g; a[..., 3] = 255
        return _img(a)
    if n == "grass_block_side":
        a = _noise(rng, (134, 96, 67), 16, 0.08)
        a[:3, :, :3] = np.array((150, 150, 150)) * rng.uniform(0.85, 1.1, (3, 16, 1))
        return _img(a)
    if n == "dirt" or n.startswith("dirt"):
        return _img(_noise(rng, (134, 96, 67), 18, 0.12))
    if n == "coarse_dirt":
        return _img(_noise(rng, (128, 102, 78), 22, 0.18))
    if n == "gravel":
        a = _noise(rng, (136, 126, 124), 24, 0.15); return _img(a)
    if n in ("sand", "red_sand"):
        return _img(_noise(rng, (220, 205, 160) if n == "sand" else (190, 120, 84), 12, 0.06))
    if n == "clay":
        return _img(_noise(rng, (162, 168, 190), 8, 0.03))
    if n in ("soul_sand",):
        a = _noise(rng, (110, 88, 70), 16, 0.08); a[5:7, 4:6, :3] *= 0.5; a[10:12, 10:12, :3] *= 0.5
        return _img(a)
    # doors / trapdoors: plank field with a darker frame (and window on door tops)
    if "door" in n and not n.startswith(("iron",)) or "trapdoor" in n:
        base = WOODS[wood][0] if wood else (150, 110, 70)
        if n.startswith("iron_door") or n.startswith("iron_trapdoor"):
            base = (205, 205, 205)
        elif "copper" in n:
            base = (184, 116, 78)
        a = _planks(rng, base)
        a[:2, :, :3] *= 0.8; a[-2:, :, :3] *= 0.8; a[:, :2, :3] *= 0.85; a[:, -2:, :3] *= 0.85
        if "_top" in n and "trapdoor" not in n:
            a[3:8, 4:12, :3] *= 0.45  # window panes
            a[3:8, 4:12, 3] = 255
        return _img(a)
    if "door" in n:  # iron door (reached when wood is None and not trapdoor)
        return _img(_noise(rng, (205, 205, 205), 8, 0.03))
    # furnace-like fronts: stone casing with a dark opening
    if ("furnace" in n or "dispenser" in n or "dropper" in n or "smoker" in n or "blast_furnace" in n) and ("front" in n or "side" in n):
        a = _noise(rng, (138, 138, 138), 12, 0.05)
        a[5:11, 4:12, :3] = (18, 18, 20)
        return _img(a)
    if "barrel" in n and "_top" in n:
        return _img(_log_top(rng, (170, 140, 100), (130, 104, 70)))
    if "bee_nest" in n or "beehive" in n:
        a = _planks(rng, (196, 164, 96))
        for (yy, xx) in ((4, 5), (6, 10), (11, 7)):
            a[yy:yy + 2, xx:xx + 2, :3] = (30, 24, 16)
        return _img(a)
    # woods
    if wood:
        planks, log = WOODS[wood]
        if "planks" in n or "shelf" in n or "sign" in n:
            return _img(_planks(rng, planks))
        if "_top" in n or n.endswith("_block_top") or "stem_top" in n or "hyphae_top" in n:
            return _img(_log_top(rng, planks, log))
        if "log" in n or "wood" in n or "stem" in n or "hyphae" in n:
            return _img(_log_side(rng, log))
    if "planks" in n:
        return _img(_planks(rng, (176, 142, 90)))
    if "bamboo" in n:
        a = _log_side(rng, (196, 182, 116))
        if "stalk" in n:
            a[::4, :, :3] *= 0.75
        return _img(a)
    # stone family
    if "cobblestone" in n or "cobbled" in n:
        return _img(_cobble(rng, (128, 128, 128)))
    if "bricks" in n or n == "bricks":
        brick, mort = ((168, 84, 72), (188, 182, 172)) if n.startswith("bricks") or n == "bricks" else ((128, 128, 128), (170, 170, 170))
        if "nether" in n: brick, mort = (92, 52, 56), (60, 36, 40)
        if "deepslate" in n: brick, mort = (86, 84, 92), (60, 58, 66)
        if "resin" in n: brick, mort = (218, 178, 120), (170, 140, 100)
        if "sulfur" in n: brick, mort = (210, 190, 90), (160, 145, 70)
        if "cinnabar" in n: brick, mort = (182, 74, 60), (140, 58, 48)
        if "mud" in n: brick, mort = (150, 118, 92), (118, 92, 72)
        return _img(_bricks(rng, brick, mort))
    if "deepslate" in n:
        a = _noise(rng, (92, 90, 100), 12, 0.06); a[::3, :, :3] *= 0.82
        return _img(a)
    if "sandstone" in n:
        a = _noise(rng, (216, 206, 168), 10, 0.04)
        if "_top" in n: a[6:10, 6:10, :3] *= 0.92
        return _img(a)
    if "quartz" in n:  # off-white with a faint warm cast (was: random-hue fallback -> pink/green)
        a = _noise(rng, (236, 232, 220), 8, 0.04)
        if "pillar" in n or "_side" in n:
            a[:, ::4, :3] *= 0.92
        return _img(a)
    if "glowstone" in n:  # golden (must precede the generic "stone" branch below)
        return _img(_noise(rng, (205, 165, 95), 22, 0.05, 1.35))
    if "stone" in n or n in ("granite", "diorite", "andesite", "tuff", "calcite", "basalt", "blackstone"):
        base = {"granite": (172, 128, 116), "diorite": (196, 196, 196), "andesite": (138, 138, 138),
                "tuff": (170, 160, 140), "calcite": (226, 224, 218), "basalt": (86, 84, 92),
                "blackstone": (58, 52, 56)}.get(n.split("_")[0], (138, 138, 138))
        if "polished" in n or "smooth" in n or "chiseled" in n: base = tuple(min(235, c + 14) for c in base)
        return _img(_noise(rng, base, 13, 0.06))
    if "purpur" in n:
        return _img(_noise(rng, (176, 150, 182), 14, 0.08))
    if "end_stone" in n:
        return _img(_noise(rng, (216, 218, 168), 18, 0.1))
    if "prismarine" in n:
        a = _noise(rng, (104, 178, 168), 16, 0.08); a[::2, ::2, :3] *= 0.8
        return _img(a)
    if "magma" in n:
        a = _noise(rng, (168, 70, 36), 18, 0.14, 1.3); return _img(a)
    if "netherrack" in n:
        return _img(_noise(rng, (122, 54, 50), 20, 0.12))
    if "glowstone" in n:
        a = _noise(rng, (196, 160, 100), 22, 0.05, 1.35); return _img(a)
    if "sponge" in n:
        a = _noise(rng, (200, 196, 108), 18, 0.14, 0.6); return _img(a)
    if "hay" in n or "wheat" in n and "crop" in n:
        a = _noise(rng, (210, 178, 84), 12, 0.06); a[:, ::2, :3] *= 0.85
        return _img(a)
    if n == "melon" or "melon_side" in n:
        a = _noise(rng, (186, 176, 66), 10, 0.03); a[:, ::3, :3] *= 0.72
        return _img(a)
    if "pumpkin" in n:
        if "_top" in n or n.endswith("_top"):
            a = _noise(rng, (214, 138, 38), 10, 0.03); a[6:10, 6:10, :3] = (96, 80, 40)
            return _img(a)
        a = _noise(rng, (214, 138, 38), 10, 0.03); a[:, ::2, :3] *= 0.85
        if "carved" in n:
            a[5:7, 3:6, :3] = 30; a[5:7, 10:13, :3] = 30; a[10:12, 6:10, :3] = 30
        return _img(a)
    # ores
    if "_ore" in n or n.endswith("ore"):
        base = (138, 138, 138)
        if "deepslate" in n: base = (92, 90, 100)
        if "nether" in n: base = (122, 54, 50)
        ore = {"coal": (40, 40, 40), "iron": (216, 175, 147), "gold": (252, 220, 75), "diamond": (110, 230, 230),
               "emerald": (64, 210, 110), "redstone": (240, 40, 30), "lapis": (52, 84, 200),
               "copper": (196, 120, 84), "quartz": (236, 232, 220)}.get(next((k for k in ("coal", "iron", "gold", "diamond", "emerald", "redstone", "lapis", "copper", "quartz") if k in n), ""), (180, 180, 180))
        a = _noise(rng, base, 13, 0.06)
        for _ in range(6):
            y, x = rng.randint(1, 13), rng.randint(1, 13)
            a[y:y + 2, x:x + 2, :3] = ore
        return _img(a)
    # solid colour families
    if col:
        c = COLOURS[col]
        if "wool" in n or "carpet" in n:
            a = _noise(rng, c, 10, 0.05); a[:, ::3, :3] *= 0.92
            return _img(a)
        if "terracotta" in n:
            return _img(_noise(rng, c, 12, 0.06))
        if "concrete" in n and "powder" not in n:
            return _img(_noise(rng, c, 6, 0.03))
        if "powder" in n:
            return _img(_noise(rng, c, 14, 0.08))
        if "stained_glass_pane" in n or "pane" in n and "glass" in n:
            return _img(_glass(rng, tint=c, centre_alpha=105, centre_rgb=c))
        if "bed" in n:
            a = _noise(rng, c, 8, 0.03); a[:3, :, :3] = (235, 235, 235); return _img(a)
        if "candle" in n:
            a = np.zeros((16, 16, 4), np.float32)
            a[6:, 7:10, :3] = c; a[6:, 7:10, 3] = 255; a[2:6, 8, :3] = (240, 200, 90); a[2:6, 8, 3] = 255
            return _img(a)
        if "shulker" in n:
            a = _noise(rng, tuple(min(255, v + 30) for v in c), 10, 0.04); a[:2, :, :3] *= 0.7
            return _img(a)
    if "concrete" in n:
        return _img(_noise(rng, (190, 190, 190), 8, 0.03))
    # metals
    metal = {"gold": (248, 214, 84), "iron": (216, 216, 216), "diamond": (110, 230, 230), "emerald": (64, 210, 110),
             "copper": (196, 120, 84), "netherite": (72, 64, 70), "lapis": (52, 84, 200), "redstone": (200, 40, 32)}
    for k, v in metal.items():
        if k in n and ("block" in n or "ore" not in n):
            return _img(_metal(rng, v))
    if "obsidian" in n:
        return _img(_noise(rng, (28, 20, 44), 10, 0.08, 1.6))
    if "tnt" in n:
        if "_top" in n or "_bottom" in n:
            a = _noise(rng, (196, 60, 32), 8, 0.03); a[6:10, 6:10, :3] = (60, 50, 44)
            return _img(a)
        a = _noise(rng, (196, 60, 32), 8, 0.03); a[6:10, :, :3] = (238, 232, 220)
        return _img(a)
    if "lantern" in n or "shroomlight" in n or "sea_lantern" in n:
        if "sea" in n:
            a = _noise(rng, (210, 226, 222), 10, 0.05); a[::5, :, :3] *= 0.8; return _img(a)
        a = _noise(rng, (110, 84, 52), 12, 0.05); a[4:12, 4:12, :3] = (248, 190, 100)
        return _img(a)
    if "bookshelf" in n:
        a = _planks(rng, WOODS["oak"][0])
        for x in range(1, 15, 2):
            a[3:13, x, :3] = tuple(rng.uniform(80, 220, 3))
        return _img(a)
    if "crafting_table" in n:
        a = _planks(rng, WOODS["oak"][0]); a[2:6, 2:6, :3] *= 0.8; a[2:6, 10:14, :3] *= 0.8
        return _img(a)
    if "amethyst" in n:
        return _img(_noise(rng, (168, 120, 220), 18, 0.1, 1.25))
    if "sculk" in n:
        a = _noise(rng, (24, 28, 36), 14, 0.1, 1.5); return _img(a)
    if "snow" in n:
        return _img(_noise(rng, (240, 248, 250), 5, 0.02))
    # plants
    if "flower" in n or n in ("poppy", "dandelion", "blue_orchid", "allium", "azure_bluet", "oxeye_daisy", "cornflower", "lily_of_the_valley"):
        petal = COLOURS.get(col or "", (220, 200, 60))
        return _img(_plant(rng, petal=petal))
    if "sapling" in n or n.endswith("_bush") or "azalea" == n:
        return _img(_plant(rng, kind="sapling"))
    if "seagrass" in n or "kelp" in n or "fern" in n or "bush" in n or n in ("short_grass", "tall_grass", "wheat", "carrots", "potatoes", "beetroots", "melon_stem"):
        return _img(_plant(rng, kind="grass", stem=(80, 150, 70) if "wheat" not in n else (205, 180, 90)))
    if "coral" in n:
        c = COLOURS.get(col or "", (220, 120, 140))
        a = np.zeros((16, 16, 4), np.float32); a[..., :3] = c; a[..., 3] = 255
        a[rng.random((16, 16)) > 0.6] *= 0.7
        return _img(a)
    if "mushroom" in n:
        a = np.zeros((16, 16, 4), np.float32); a[10:, 7:9, :3] = (230, 220, 200); a[10:, 7:9, 3] = 255
        a[3:11, 2:14, :3] = (200, 60, 50) if "red" in n else (170, 150, 120); a[3:11, 2:14, 3] = 255
        return _img(a)
    if "bedrock" in n:
        a = _noise(rng, (90, 90, 90), 26, 0.16); return _img(a)
    if "barrel" in n:
        return _img(_planks(rng, (150, 112, 70)))
    if "shulker" in n:
        base = COLOURS.get(col or "", (156, 128, 172))
        a = _noise(rng, base, 10, 0.04)
        a[:3, :, :3] *= 0.72; a[3, :, :3] *= 0.55  # lid rim
        if n.endswith("_top"):
            a[6:10, 6:10, :3] *= 0.8
        return _img(a)
    if "banner" in n:
        base = COLOURS.get(col or "", (200, 200, 200))
        a = _noise(rng, base, 6, 0.02)
        a[:2, :, :3] *= 0.8  # hanging rod shadow
        return _img(a)
    if "_head" in n or "_skull" in n:
        skin = {"player": (198, 152, 116), "zombie": (96, 140, 88), "creeper": (84, 170, 84),
                "dragon": (52, 52, 60), "piglin": (198, 130, 110), "skeleton": (196, 196, 196),
                "wither": (44, 44, 48)}.get(n.split("_")[0], (180, 160, 140))
        a = _noise(rng, skin, 8, 0.03)
        a[6:8, 4:6, :3] = (24, 24, 28); a[6:8, 10:12, :3] = (24, 24, 28)  # eyes
        a[11:13, 6:10, :3] = (24, 24, 28)                                   # mouth
        return _img(a)
    if "chest" in n:
        if n == "ender_chest":
            base, latch = (46, 38, 60), (110, 220, 230)
        elif "copper" in n:
            base, latch = (184, 116, 78), (90, 70, 60)
        elif "trapped" in n:
            base, latch = (150, 104, 52), (190, 50, 40)
        else:
            base, latch = (150, 104, 52), (70, 58, 48)
        a = _noise(rng, base, 10, 0.04)
        if n.endswith("_side"):
            a[4, :, :3] *= 0.7  # lid seam
            return _img(a)
        if n.endswith("_top"):
            return _img(a)
        a[4, :, :3] *= 0.7          # lid seam
        a[5:10, 7:9, :3] = latch    # front latch
        return _img(a)
    # generic fallback: NEUTRAL grey noise (never a random hue -- that was the
    # pink-quartz / green-stone bug). generate() below recolours this to the
    # local texture's average colour when one exists.
    h = int(hashlib.md5(n.encode()).hexdigest()[:6], 16)
    lvl = 110 + (h % 80)
    return _img(_noise(rng, (lvl, lvl, lvl), 16, 0.08))


# ---------------------------------------------------------------- average-colour match
_HERE = os.path.dirname(os.path.abspath(__file__))
_MEAN_CACHE = {}


def _assets_dirs():
    out = []
    for cand in (os.environ.get("MC_ASSETS", ""), os.path.join(_HERE, ".mcassets"),
                 os.path.join(_HERE, "..", "mc-probe", ".mcassets")):
        if cand and cand not in out:
            out.append(cand)
    return out


def mojang_mean(name):
    """Mean RGB (0-255) over alpha>16 pixels of the LOCAL game texture, or None.

    PLAINLY: we borrow only this average colour from the local Mojang assets
    (in ../mc-probe/.mcassets, never shipped) to fix colour families; the
    pattern pixels themselves are invented above."""
    n = name.removeprefix("block/")
    if n in _MEAN_CACHE:
        return _MEAN_CACHE[n]
    val = None
    for d in _assets_dirs():
        p = os.path.join(d, "textures", "block", n + ".png")
        if os.path.exists(p):
            a = np.asarray(Image.open(p).convert("RGBA"), np.float32)
            m = a[..., 3] > 16
            if m.sum() >= 4:
                val = tuple(float(v) for v in a[..., :3][m].mean(axis=0))
            break
    _MEAN_CACHE[n] = val
    return val


def generate(name):
    """Procedural texture, mean-colour matched to the local game texture if present."""
    n = name.removeprefix("block/")
    img = _generate_raw(name)
    if n in ("missingno", "white", "campfire_log"):
        # campfire_log's real mean (79,74,67) is near-grey; keeping our brown
        # bark pattern unshifted reads as the brown logs it is.
        return img
    target = mojang_mean(n)
    if target is None:
        return img
    a = np.asarray(img, np.float32)
    m = a[..., 3] > 16
    if m.sum() < 4:
        return img
    cur = a[..., :3][m].mean(axis=0)
    # affine mean match: keep our pattern's variation, move its mean exactly
    # onto the real average colour (multiplicative scaling can't lift a
    # near-black pattern like sculk_shrieker_top to its pale real mean).
    contrast = 0.65 if max(target) > 210 else 0.9  # avoid clipping bright means
    a[..., :3] = np.clip((a[..., :3] - cur) * contrast + np.array(target, np.float32), 0, 255)
    return _img(a)


def all_texture_names(assets_dir):
    """Every texture name referenced (transitively cleaned) by block models under assets."""
    names = set()
    models_dir = os.path.join(assets_dir, "models", "block")
    for f in os.listdir(models_dir):
        if not f.endswith(".json"):
            continue
        try:
            d = open(os.path.join(models_dir, f)).read()
        except OSError:
            continue
        for m in re.finditer(r'"(?:minecraft:)?(?:block/)?([a-z0-9_]+)"\s*[,}]', d):
            names.add(m.group(1))
        for m in re.finditer(r'"minecraft:block/([a-z0-9_]+)"', d):
            names.add(m.group(1))
        for m in re.finditer(r'"block/([a-z0-9_]+)"', d):
            names.add(m.group(1))
    # keep only names that exist as Mojang texture files (plus our extras)
    tex_dir = os.path.join(assets_dir, "textures", "block")
    keep = {n for n in names if os.path.exists(os.path.join(tex_dir, n + ".png"))}
    keep |= {"water", "lava", "chest", "missingno"}
    return sorted(keep)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    assets = os.path.join(here, ".mcassets")
    if not os.path.isdir(assets):
        assets = os.path.join(here, "..", "mc-probe", ".mcassets")
    out = os.path.join(here, "textures_procedural")
    os.makedirs(out, exist_ok=True)
    names = all_texture_names(assets)
    for n in names:
        generate(n).save(os.path.join(out, n + ".png"))
    # a few names referenced only via fallback cubes
    for n in ("water", "lava", "chest", "chest_side", "chest_top", "white",
              "trapped_chest", "trapped_chest_side", "trapped_chest_top",
              "ender_chest", "ender_chest_side", "ender_chest_top", "shulker_box"):
        generate(n).save(os.path.join(out, n + ".png"))
    print(f"wrote {len(names)} procedural textures to {out}")
