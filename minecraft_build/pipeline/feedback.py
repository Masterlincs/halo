"""Non-picture feedback for a parsed build: size, counts, floating parts, symmetry.

A model in the render loop often cannot see *which* blocks float or how big
the build is from one camera. analyze() returns a short text block (a few
lines) plus the same facts as a dict for logging. Grounding uses the same
26-neighbour flood from the lowest layer as mc-probe's check_props.
"""
import collections

import mcformat as mc2


def _components(cells):
    cells = set(cells)
    comps = []
    while cells:
        stack = [cells.pop()]; part = set(stack)
        for x, y, z in stack:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        q = (x + dx, y + dy, z + dz)
                        if q in cells:
                            cells.discard(q); part.add(q); stack.append(q)
        comps.append(part)
    return comps


def analyze(blocks):
    if not blocks:
        return {"blocks": 0}, "Empty build."
    xs, ys, zs = zip(*blocks)
    lo = (min(xs), min(ys), min(zs)); hi = (max(xs), max(ys), max(zs))
    size = tuple(hi[i] - lo[i] + 1 for i in range(3))
    counts = collections.Counter(mc2.base(s) for s in blocks.values())
    # grounded: 26-neighbour flood from the lowest occupied layer
    seen = {q for q in blocks if q[1] == lo[1]}
    stack = list(seen)
    nbrs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
            if (a, b, c) != (0, 0, 0)]
    while stack:
        x, y, z = stack.pop()
        for dx, dy, dz in nbrs:
            q = (x + dx, y + dy, z + dz)
            if q in blocks and q not in seen:
                seen.add(q); stack.append(q)
    floating = [q for q in blocks if q not in seen]
    fcomps = sorted(_components(floating), key=len, reverse=True)
    doors = sum(1 for (x, y, z), s in blocks.items()
                if mc2.kind(s) == "door" and blocks.get((x, y - 1, z)) != s)
    nogeo = collections.Counter(mc2.base(s) for s in blocks.values()
                                if mc2.base(s) in mc2.NO_GEOMETRY)

    def sym(axis):
        if size[axis] < 2:
            return 1.0
        hit = tot = 0
        for p, s in blocks.items():
            q = list(p); q[axis] = lo[axis] + hi[axis] - p[axis]
            tot += 1; hit += blocks.get(tuple(q)) == s
        return hit / tot if tot else 1.0

    info = {
        "blocks": len(blocks), "size": list(size), "lo": list(lo), "hi": list(hi),
        "top_blocks": counts.most_common(5),
        "floating_blocks": len(floating), "floating_groups": len(fcomps),
        "floating_largest": len(fcomps[0]) if fcomps else 0,
        "doors": doors, "sym_x": round(sym(0), 3), "sym_z": round(sym(2), 3),
        "no_geometry": dict(nogeo),
    }
    lines = [f"Size {size[0]}x{size[1]}x{size[2]} (x {lo[0]}-{hi[0]}, y {lo[1]}-{hi[1]}, "
             f"z {lo[2]}-{hi[2]}), {len(blocks)} blocks. "
             f"Main: " + ", ".join(f"{b} x{c}" for b, c in counts.most_common(3)) + "."]
    if floating:
        ex = sorted(fcomps[0])[0]
        lines.append(f"FLOATING: {len(floating)} blocks in {len(fcomps)} group(s) do not touch the "
                     f"ground (largest {len(fcomps[0])} at {ex}). Add support below them or remove them.")
    else:
        lines.append("No floating blocks.")
    if doors:
        lines.append(f"{doors} door(s).")
    sx, sz = info["sym_x"], info["sym_z"]
    if sx < 0.999 or sz < 0.999:
        lines.append(f"Symmetry: x {sx:.0%}, z {sz:.0%} (100% = perfectly mirrored).")
    if nogeo:
        lines.append("No 3D model yet (parsed, may not draw): " +
                     ", ".join(f"{b} x{c}" for b, c in nogeo.most_common()) + ".")
    return info, "\n".join(lines)
