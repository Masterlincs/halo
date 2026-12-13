#!/usr/bin/env python3
"""VoxHouse3D loader with legacy (pre-1.13) block decoding.

VoxHouse3D 1.1.0 stores 1,710 of its 4,030 builds (worlds w01-w06 and two
w11 builds) as legacy numeric pairs ("legacy:53:2" = 1.12 id 53, data 2).
mc-probe's builds.load_vox() only understands modern block-state strings,
so it returned an EMPTY build for every legacy file and the pipeline
silently used only ~2,040 of the ~3,750 training-world builds.

This module translates each legacy pair to the modern block-state string
the 1.13 "flattening" would produce (written here from the documented 1.12
id/data layout; VoxHouse3D's own decode script is not run), then runs the
same steps as builds.load_vox (terrain flood, convert(), main part,
door-to-front rotation, crop).  Modern files load exactly as before.
Pairs with no mapping are dropped like modern blocks without geometry and
counted in info["dropped"].  None of the test worlds (w14/w25) is legacy.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(os.path.dirname(HERE), "mc-probe"))  # append: never shadow pipeline/render.py
import builds as voxbuilds  # read-only import (convert, rotate, crop, TERRAIN, ...)
import mc

WOOD = ["oak", "spruce", "birch", "jungle", "acacia", "dark_oak"]
COLORS = ["white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
          "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black"]
F4 = {2: "north", 3: "south", 4: "west", 5: "east"}          # chest/furnace/ladder/wall sign
STAIR = {0: "east", 1: "west", 2: "south", 3: "north"}       # stairs data & 3
DOOR = {0: "east", 1: "south", 2: "west", 3: "north"}        # lower door half data & 3
SWNE = {0: "south", 1: "west", 2: "north", 3: "east"}        # fence gate / pumpkin / bed
TRAP = {0: "north", 1: "south", 2: "west", 3: "east"}        # trapdoor data & 3
TORCH = {1: "east", 2: "west", 3: "south", 4: "north"}       # wall torch data (5 = floor)
SLAB = ["smooth_stone", "sandstone", "oak", "cobblestone", "brick", "stone_brick",
        "nether_brick", "quartz"]                             # ids 43/44 data & 7

SIMPLE = {
    2: "grass_block", 4: "cobblestone", 7: "bedrock", 8: "water", 9: "water", 10: "lava",
    11: "lava", 13: "gravel", 14: "gold_ore", 15: "iron_ore", 16: "coal_ore", 19: "sponge",
    20: "glass", 21: "lapis_ore", 22: "lapis_block", 25: "note_block", 30: "cobweb",
    32: "dead_bush", 37: "dandelion", 39: "brown_mushroom", 40: "red_mushroom",
    41: "gold_block", 42: "iron_block", 45: "bricks", 46: "tnt", 47: "bookshelf",
    48: "mossy_cobblestone", 49: "obsidian", 51: "fire", 52: "spawner", 55: "redstone_wire",
    56: "diamond_ore", 57: "diamond_block", 58: "crafting_table", 59: "wheat", 60: "farmland",
    66: "rail", 70: "stone_pressure_plate", 72: "oak_pressure_plate", 73: "redstone_ore",
    74: "redstone_ore", 78: "snow", 79: "ice", 80: "snow_block", 81: "cactus", 82: "clay",
    83: "sugar_cane", 84: "jukebox", 85: "oak_fence", 87: "netherrack", 88: "soul_sand",
    89: "glowstone", 92: "cake", 101: "iron_bars", 102: "glass_pane", 103: "melon",
    106: "vine", 110: "mycelium", 111: "lily_pad", 112: "nether_bricks",
    113: "nether_brick_fence", 115: "nether_wart", 116: "enchanting_table",
    117: "brewing_stand", 118: "cauldron", 121: "end_stone", 122: "dragon_egg",
    123: "redstone_lamp", 124: "redstone_lamp", 129: "emerald_ore", 133: "emerald_block",
    138: "beacon", 140: "flower_pot", 141: "carrots", 142: "potatoes",
    147: "light_weighted_pressure_plate", 148: "heavy_weighted_pressure_plate",
    151: "daylight_detector", 152: "redstone_block", 153: "nether_quartz_ore",
    165: "slime_block", 169: "sea_lantern", 172: "terracotta", 173: "coal_block",
    174: "packed_ice", 178: "daylight_detector", 188: "spruce_fence", 189: "birch_fence",
    190: "jungle_fence", 191: "dark_oak_fence", 192: "acacia_fence", 201: "purpur_block",
    206: "end_stone_bricks", 207: "beetroots", 208: "dirt_path", 213: "magma_block",
    214: "nether_wart_block", 215: "red_nether_bricks",
}
NOFACE = {27: "powered_rail", 28: "detector_rail", 157: "activator_rail", 29: "sticky_piston",
          33: "piston", 69: "lever", 77: "stone_button", 143: "oak_button", 93: "repeater",
          94: "repeater", 149: "comparator", 150: "comparator", 145: "anvil", 131: "tripwire_hook",
          154: "hopper", 23: "dispenser", 158: "dropper", 218: "observer", 198: "end_rod"}
STAIRS_IDS = {53: "oak", 67: "cobblestone", 108: "brick", 109: "stone_brick", 114: "nether_brick",
              128: "sandstone", 134: "spruce", 135: "birch", 136: "jungle", 156: "quartz",
              163: "acacia", 164: "dark_oak", 180: "red_sandstone", 203: "purpur"}
DOOR_IDS = {64: "oak_door", 71: "iron_door", 193: "spruce_door", 194: "birch_door",
            195: "jungle_door", 196: "acacia_door", 197: "dark_oak_door"}
GATE_IDS = {107: "oak", 183: "spruce", 184: "birch", 185: "jungle", 186: "dark_oak", 187: "acacia"}
COLOR_IDS = {35: "wool", 95: "stained_glass", 159: "terracotta", 160: "stained_glass_pane",
             171: "carpet", 251: "concrete", 252: "concrete_powder"}


def _axis(d):
    return {0: "y", 1: "x", 2: "z"}.get(d >> 2)


def legacy_to_modern(i, d):
    """1.12 (id, data) -> modern block-state string, or None if unmapped."""
    if i in SIMPLE:
        return "minecraft:" + SIMPLE[i]
    if i in COLOR_IDS:
        return f"minecraft:{COLORS[d & 15]}_{COLOR_IDS[i]}"
    if i in STAIRS_IDS:
        half = "top" if d & 4 else "bottom"
        return f"minecraft:{STAIRS_IDS[i]}_stairs[facing={STAIR[d & 3]},half={half}]"
    if i in DOOR_IDS:  # upper halves are resolved from the cell below in translate()
        if d & 8:
            return None
        return f"minecraft:{DOOR_IDS[i]}[facing={DOOR[d & 3]},half=lower" + \
               (",open=true]" if d & 4 else "]")
    if i in GATE_IDS:
        return f"minecraft:{GATE_IDS[i]}_fence_gate[facing={SWNE[d & 3]}" + (",open=true]" if d & 4 else "]")
    if i == 1:
        return "minecraft:" + ["stone", "granite", "polished_granite", "diorite", "polished_diorite",
                               "andesite", "polished_andesite"][d] if d < 7 else None
    if i == 3:
        return "minecraft:" + ["dirt", "coarse_dirt", "podzol"][d] if d < 3 else "minecraft:dirt"
    if i == 5:
        return f"minecraft:{WOOD[d]}_planks" if d < 6 else None
    if i == 6:
        return f"minecraft:{WOOD[d & 7]}_sapling" if (d & 7) < 6 else None
    if i == 12:
        return "minecraft:red_sand" if d == 1 else "minecraft:sand"
    if i in (17, 162):
        kind = (WOOD[:4] if i == 17 else WOOD[4:])[d & 3] if (i == 17 or (d & 3) < 2) else None
        if kind is None:
            return None
        ax = _axis(d)
        return f"minecraft:{kind}_wood" if ax is None else f"minecraft:{kind}_log[axis={ax}]"
    if i in (18, 161):
        kind = (WOOD[:4] if i == 18 else WOOD[4:])[d & 3] if (i == 18 or (d & 3) < 2) else None
        return f"minecraft:{kind}_leaves" if kind else None
    if i == 24:
        return "minecraft:" + ["sandstone", "chiseled_sandstone", "cut_sandstone"][d] if d < 3 else None
    if i == 179:
        return "minecraft:" + ["red_sandstone", "chiseled_red_sandstone", "cut_red_sandstone"][d] if d < 3 else None
    if i == 26:
        return f"minecraft:red_bed[facing={SWNE[d & 3]}]"
    if i == 31:
        return "minecraft:" + ["dead_bush", "short_grass", "fern"][d] if d < 3 else None
    if i == 38:
        return "minecraft:" + ["poppy", "blue_orchid", "allium", "azure_bluet", "red_tulip",
                               "orange_tulip", "white_tulip", "pink_tulip", "oxeye_daisy"][d] if d < 9 else None
    if i == 43:
        if d == 8:
            return "minecraft:smooth_stone"
        if d == 9:
            return "minecraft:smooth_sandstone"
        return f"minecraft:{SLAB[d & 7]}_slab[type=double]"
    if i == 44:
        return f"minecraft:{SLAB[d & 7]}_slab[type={'top' if d & 8 else 'bottom'}]"
    if i == 125:
        return f"minecraft:{WOOD[d & 7]}_slab[type=double]" if (d & 7) < 6 else None
    if i == 126:
        return f"minecraft:{WOOD[d & 7]}_slab[type={'top' if d & 8 else 'bottom'}]" if (d & 7) < 6 else None
    if i in (181, 182):
        return ("minecraft:red_sandstone_slab[type=double]" if i == 181 else
                f"minecraft:red_sandstone_slab[type={'top' if d & 8 else 'bottom'}]")
    if i in (204, 205):
        return ("minecraft:purpur_slab[type=double]" if i == 204 else
                f"minecraft:purpur_slab[type={'top' if d & 8 else 'bottom'}]")
    if i in (50, 75, 76):
        name = "torch" if i == 50 else "redstone_torch"
        if d in TORCH:
            return f"minecraft:{name.replace('torch', 'wall_torch')}[facing={TORCH[d]}]"
        return f"minecraft:{name}"
    if i in (54, 61, 62, 65, 68, 130, 146):
        name = {54: "chest", 61: "furnace", 62: "furnace", 65: "ladder", 68: "oak_wall_sign",
                130: "ender_chest", 146: "trapped_chest"}[i]
        return f"minecraft:{name}[facing={F4.get(d & 7, 'north')}]"
    if i == 63:
        return "minecraft:oak_sign"
    if i in NOFACE:  # small redstone/utility blocks: facing not decoded (bare block)
        return "minecraft:" + NOFACE[i]
    if i in (86, 91):
        return f"minecraft:{'carved_pumpkin' if i == 86 else 'jack_o_lantern'}[facing={SWNE[d & 3]}]"
    if i in (96, 167):
        name = "oak_trapdoor" if i == 96 else "iron_trapdoor"
        return (f"minecraft:{name}[facing={TRAP[d & 3]},half={'top' if d & 8 else 'bottom'}"
                + (",open=true]" if d & 4 else "]"))
    if i == 97:  # infested blocks look like their base block
        return "minecraft:" + ["stone", "cobblestone", "stone_bricks", "mossy_stone_bricks",
                               "cracked_stone_bricks", "chiseled_stone_bricks"][d] if d < 6 else None
    if i == 98:
        return "minecraft:" + ["stone_bricks", "mossy_stone_bricks", "cracked_stone_bricks",
                               "chiseled_stone_bricks"][d] if d < 4 else None
    if i in (99, 100):
        if d in (10, 15):
            return "minecraft:mushroom_stem"
        return "minecraft:" + ("brown_mushroom_block" if i == 99 else "red_mushroom_block")
    if i == 139:
        return "minecraft:mossy_cobblestone_wall" if d == 1 else "minecraft:cobblestone_wall"
    if i == 155:
        if d == 1:
            return "minecraft:chiseled_quartz_block"
        if d in (2, 3, 4):
            return f"minecraft:quartz_pillar[axis={ {2: 'y', 3: 'x', 4: 'z'}[d]}]"
        return "minecraft:quartz_block"
    if i == 168:
        return "minecraft:" + ["prismarine", "prismarine_bricks", "dark_prismarine"][d] if d < 3 else None
    if i in (170, 202, 216):
        name = {170: "hay_block", 202: "purpur_pillar", 216: "bone_block"}[i]
        return f"minecraft:{name}[axis={_axis(d) or 'y'}]"
    if i == 175:
        return "minecraft:" + ["sunflower", "lilac", "tall_grass", "large_fern", "rose_bush",
                               "peony"][d & 7] if (d & 7) < 6 else None
    return None


def is_legacy(vocab):
    return any(str(v).startswith("legacy:") for v in vocab)


def translate(vocab, bs):
    """Legacy vocab/blockstates -> modern vocab, with upper door halves copied
    from the lower half below them (1.12 keeps door facing on the lower half only)."""
    vocab = [str(v) for v in vocab]
    pairs = {}
    for k, v in enumerate(vocab):
        if v.startswith("legacy:"):
            _, a, b = v.split(":")
            pairs[k] = (int(a), int(b))
    bs = bs.copy()
    for k, (i, d) in pairs.items():
        if i in DOOR_IDS and d & 8:
            xs, ys, zs = np.nonzero(bs == k)
            for x, y, z in zip(xs, ys, zs):
                if y > 0 and pairs.get(int(bs[x, y - 1, z]), (None, 8))[0] == i \
                        and not pairs[int(bs[x, y - 1, z])][1] & 8:
                    bs[x, y, z] = bs[x, y - 1, z]
    modern = []
    for k, v in enumerate(vocab):
        if k in pairs:
            m = legacy_to_modern(*pairs[k])
            modern.append(m if m else v)  # unmapped stays "legacy:..": convert() drops it
        else:
            modern.append(v)
    return np.array(modern), bs


_MARKERS = frozenset({"jigsaw", "structure_block", "structure_void", "command_block",
                      "chain_command_block", "repeating_command_block", "barrier", "light"})


def load_vox(public_id):
    """Same contract and steps as mc-probe builds.load_vox, plus legacy decoding."""
    d = np.load(os.path.join(voxbuilds.VOX, "geometry", public_id + ".npz"))
    vocab, bs = d["vocab"], d["blockstates"]
    legacy = is_legacy(vocab)
    if legacy:
        vocab, bs = translate(vocab, bs)
    RENAME, TERRAIN = voxbuilds.RENAME, voxbuilds.TERRAIN
    names = [str(v).removeprefix("minecraft:").split("[")[0] for v in vocab]
    Z = bs.shape[2]
    terrain = np.vectorize(lambda i: RENAME.get(names[i], names[i]) in TERRAIN)(bs) & (bs > 0)
    reach = np.zeros_like(terrain); reach[:, 0, :] = terrain[:, 0, :]
    while True:
        grow = reach.copy()
        grow[1:] |= reach[:-1]; grow[:-1] |= reach[1:]; grow[:, 1:] |= reach[:, :-1]
        grow[:, :-1] |= reach[:, 1:]; grow[:, :, 1:] |= reach[:, :, :-1]; grow[:, :, :-1] |= reach[:, :, 1:]
        grow &= terrain
        if (grow == reach).all():
            break
        reach = grow
    conv = [None] + [None if (str(v).startswith("legacy:") or names[idx] in _MARKERS) else voxbuilds.convert(str(v))
                     for idx, v in enumerate(vocab[1:], 1)]
    blocks, dropped = {}, {}
    for x, y, z in zip(*np.nonzero((bs > 0) & ~reach)):
        s = conv[bs[x, y, z]]
        if s is None:
            dropped[names[bs[x, y, z]]] = dropped.get(names[bs[x, y, z]], 0) + 1
        else:
            blocks[(int(x), int(y), int(Z - 1 - z))] = s
    if not blocks:
        return {}, {"dropped": dropped, "kept": 0, "legacy": legacy}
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
    blocks = voxbuilds.crop(voxbuilds.rotate(blocks, k))
    return blocks, {"dropped": dropped, "detached_removed": removed, "kept": len(blocks),
                    "turns": k, "legacy": legacy}
