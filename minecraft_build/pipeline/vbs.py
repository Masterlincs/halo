"""VisualBuildScore (VBS), advisor Q13 spec. CPU only, deterministic.

  VBS = .40 color_f1_1 + .30 multiview + .15 hollow_density + .15 material_f1      (0 if invalid)

Step 0, alignment: the best 3D translation of P via FFT cross-correlation against the 3x3x3-dilated T. Ties on that
plateau are broken by the exact overlap, then by the smallest |shift|.
color_f1_1: cardinality-capped colour-aware F1 at Chebyshev tolerance 1, where c(a, b) = exp(-dE76^2 / (2*35^2)) on the
  mean rendered CIELAB colour of each base block (block_rgb.json).
  TP_eff = min(sum_t r(t), sum_p q(p)), and color_f1_1 = 2 TP_eff / (|P| + |T|).
multiview: 5 orthographic views (+z, -z, +x, -x, top). Per view, .30 silhouette IoU + .35 depth match + .35 visible
  colour match, all averaged over the silhouette union.
hollow_density: .5 exp(-((fill_P - fill_T)/.25)^2) + .5 air IoU inside the target bbox (air IoU = the fill term if the
  target bbox is < 10% air).
material_f1: .5 exact F1 + .5 colour-soft F1 over the base block types, ignoring types under 1% of a build's voxels.

  import vbs; vbs.score(target_blocks, pred_blocks) -> dict(vbs=..., color_f1_1=..., multiview=..., ...)
"""
import functools
import json
import math
import os

import numpy as np

import mcformat

HERE = os.path.dirname(os.path.abspath(__file__))
SIGMA = 35.0
N = 32
PAD = 34          # coords after shifting may leave the grid; arrays live in [-PAD, N+PAD)
M = N + 2 * PAD
OFFS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]


def _srgb_to_lab(rgb):
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    X = (0.4124 * c[0] + 0.3576 * c[1] + 0.1805 * c[2]) / 0.95047
    Y = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 1.0
    Z = (0.0193 * c[0] + 0.1192 * c[1] + 0.9505 * c[2]) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116  # noqa: E731
    fx, fy, fz = f(X), f(Y), f(Z)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


@functools.lru_cache(None)
def _rgb_table():
    return json.load(open(os.path.join(HERE, "block_rgb.json")))


@functools.lru_cache(None)
def lab(base):
    rgb = _rgb_table().get(base)
    if rgb is None:
        import render
        rgb = render._fallback_colour(base)[0]
    return _srgb_to_lab(rgb)


@functools.lru_cache(None)
def sim(a, b):
    if a == b:
        return 1.0
    la, lb = lab(a), lab(b)
    de2 = sum((x - y) ** 2 for x, y in zip(la, lb))
    return math.exp(-de2 / (2 * SIGMA ** 2))


def _bases(blocks):
    return {p: mcformat.base(s) for p, s in blocks.items()}


def _occ(coords):
    A = np.zeros((M, M, M), bool)
    c = np.asarray(coords, int) + PAD
    A[c[:, 0], c[:, 1], c[:, 2]] = True
    return A


def _dilate(A):
    D = A.copy()
    for dx, dy, dz in OFFS:
        D |= np.roll(A, (dx, dy, dz), axis=(0, 1, 2))
    return D


def align(T, P):
    """-> integer shift t such that P + t best overlaps the dilated T."""
    tc, pc = list(T), list(P)
    A = np.zeros((N, N, N), float)
    B = np.zeros((N, N, N), float)
    for x, y, z in tc:
        A[x, y, z] = 1
    for x, y, z in pc:
        B[x, y, z] = 1
    Ad = np.zeros_like(A)
    for dx, dy, dz in OFFS:  # dilation inside the N grid (edge spill is irrelevant to the argmax)
        Ad = np.maximum(Ad, np.roll(A, (dx, dy, dz), axis=(0, 1, 2)) * _no_wrap(dx, dy, dz))
    Ad = np.maximum(Ad, A)
    Pf = 2 * N
    fa = np.fft.rfftn(Ad, (Pf, Pf, Pf))
    fe = np.fft.rfftn(A, (Pf, Pf, Pf))
    fb = np.fft.rfftn(B, (Pf, Pf, Pf))
    dil = np.rint(np.fft.irfftn(fa * np.conj(fb), (Pf, Pf, Pf))).astype(int)
    exact = np.rint(np.fft.irfftn(fe * np.conj(fb), (Pf, Pf, Pf))).astype(int)
    cand = np.argwhere(dil == dil.max())
    best = None
    for c in cand:
        t = tuple(int(((v + N) % Pf) - N) for v in c)
        key = (int(exact[tuple(c)]), -sum(abs(v) for v in t))
        if best is None or key > best[0]:
            best = (key, t)
    return best[1]


@functools.lru_cache(None)
def _no_wrap_cached(dx, dy, dz):
    m = np.ones((N, N, N), float)
    for ax, d in enumerate((dx, dy, dz)):
        sl = [slice(None)] * 3
        if d == 1:
            sl[ax] = 0
            m[tuple(sl)] = 0
        elif d == -1:
            sl[ax] = N - 1
            m[tuple(sl)] = 0
    return m


def _no_wrap(dx, dy, dz):
    return _no_wrap_cached(dx, dy, dz)


def _color_f1(Tb, Pb, names, S):
    """Tb, Pb: {coord: base} (P already shifted). S: similarity matrix over names (index 0 = empty)."""
    idx = {n: k + 1 for k, n in enumerate(names)}
    TI = np.zeros((M, M, M), np.int32)
    PI = np.zeros((M, M, M), np.int32)
    tc = np.asarray(list(Tb), int) + PAD
    pc = np.asarray(list(Pb), int) + PAD
    TI[tc[:, 0], tc[:, 1], tc[:, 2]] = [idx[b] for b in Tb.values()]
    PI[pc[:, 0], pc[:, 1], pc[:, 2]] = [idx[b] for b in Pb.values()]
    t_ids = TI[tc[:, 0], tc[:, 1], tc[:, 2]]
    p_ids = PI[pc[:, 0], pc[:, 1], pc[:, 2]]
    r = np.zeros(len(tc))
    q = np.zeros(len(pc))
    for dx, dy, dz in OFFS:
        nb = PI[tc[:, 0] + dx, tc[:, 1] + dy, tc[:, 2] + dz]
        r = np.maximum(r, S[t_ids, nb])
        nb = TI[pc[:, 0] + dx, pc[:, 1] + dy, pc[:, 2] + dz]
        q = np.maximum(q, S[p_ids, nb])
    tp = min(r.sum(), q.sum())
    return 2 * tp / (len(tc) + len(pc)), float(r.mean()), float(q.mean())


# view = (ray axis, direction): +1 = camera at -inf looking toward +axis (first hit = min coord)
VIEWS = [(2, 1), (2, -1), (0, 1), (0, -1), (1, -1)]  # front(+z), back(-z), left(+x), right(-x), top (looking down)


def _project(I, axis, direction):
    """I: id grid (0 empty). -> (hit mask 2D, depth 2D, id 2D) along the ray axis."""
    occ = I > 0
    hit = occ.any(axis=axis)
    L = I.shape[axis]
    if direction == 1:
        d = np.argmax(occ, axis=axis)
    else:
        d = L - 1 - np.argmax(np.flip(occ, axis=axis), axis=axis)
    ids = np.take_along_axis(I, np.expand_dims(d, axis), axis=axis).squeeze(axis)
    return hit, d, ids


def _multiview(Tb, Pb, names, S):
    idx = {n: k + 1 for k, n in enumerate(names)}
    pts = list(Tb) + list(Pb)
    lo = np.min(np.asarray(pts), 0)
    hi = np.max(np.asarray(pts), 0)
    shape = tuple(int(v) for v in hi - lo + 1)
    TI = np.zeros(shape, np.int32)
    PI = np.zeros(shape, np.int32)
    for (x, y, z), b in Tb.items():
        TI[x - lo[0], y - lo[1], z - lo[2]] = idx[b]
    for (x, y, z), b in Pb.items():
        PI[x - lo[0], y - lo[1], z - lo[2]] = idx[b]
    tarr = np.asarray(list(Tb))
    span = tarr.max(0) - tarr.min(0) + 1
    per = []
    for axis, direction in VIEWS:
        th, td, ti = _project(TI, axis, direction)
        ph, pd, pi = _project(PI, axis, direction)
        U = th | ph
        I = th & ph
        nU = max(1, int(U.sum()))
        Sv = I.sum() / nU
        Lv = max(4, int(span[axis]))
        Dv = np.where(I, np.maximum(0.0, 1 - np.abs(pd - td) / Lv), 0.0).sum() / nU
        Cv = np.where(I, S[ti, pi], 0.0).sum() / nU
        per.append(0.30 * Sv + 0.35 * Dv + 0.35 * Cv)
    return float(np.mean(per)), per


def _bbox(coords):
    a = np.asarray(coords)
    return a.min(0), a.max(0)


def _fill(coords):
    lo, hi = _bbox(coords)
    return len(coords) / float(np.prod(hi - lo + 1))


def _hollow(Tb, Pb):
    fT, fP = _fill(list(Tb)), _fill(list(Pb))
    f_fill = math.exp(-((fP - fT) / 0.25) ** 2)
    lo, hi = _bbox(list(Tb))
    vol = int(np.prod(hi - lo + 1))
    air_T = vol - len(Tb)
    if air_T / vol < 0.10:
        air_iou = f_fill
    else:
        inside = [p for p in Pb if all(lo[i] <= p[i] <= hi[i] for i in range(3))]
        Tset = set(Tb)
        # air cells = bbox minus blocks; |A_T & A_P| = vol - |T u P_in|, |A_T u A_P| = vol - |T & P_in|
        P_in = set(inside)
        both = len(Tset & P_in)
        union = len(Tset | P_in)
        air_iou = (vol - union) / max(1, vol - both)
    return 0.5 * f_fill + 0.5 * air_iou, fT, fP, air_iou


def _material_f1(Tb, Pb):
    def types(B):
        n = len(B)
        cnt = {}
        for b in B.values():
            cnt[b] = cnt.get(b, 0) + 1
        keep = {b for b, c in cnt.items() if c >= 0.01 * n}
        return keep or set(cnt)
    MT, MP = types(Tb), types(Pb)
    inter = len(MT & MP)
    ep, er = inter / len(MP), inter / len(MT)
    exact = 2 * ep * er / (ep + er) if inter else 0.0
    sr = sum(max(sim(a, b) for b in MP) for a in MT) / len(MT)
    sp = sum(max(sim(b, a) for a in MT) for b in MP) / len(MP)
    soft = 2 * sp * sr / (sp + sr) if sp + sr else 0.0
    return 0.5 * exact + 0.5 * soft, exact, soft, len(MT), len(MP)


def score(target, pred):
    """target, pred: {(x, y, z): spec}. pred None/empty -> vbs 0."""
    if not pred or not target:
        return {"vbs": 0.0, "color_f1_1": 0.0, "multiview": 0.0, "hollow_density": 0.0, "material_f1": 0.0,
                "fill_pred": None, "fill_tgt": _fill(list(target)) if target else None}
    t = align(target, pred)
    Tb = _bases(target)
    Pb = {(x + t[0], y + t[1], z + t[2]): b for (x, y, z), b in _bases(pred).items()}
    names = sorted(set(Tb.values()) | set(Pb.values()))
    k = len(names)
    S = np.zeros((k + 1, k + 1))
    for i, a in enumerate(names, 1):
        for j, b in enumerate(names, 1):
            S[i, j] = sim(a, b)
    cf1, rmean, qmean = _color_f1(Tb, Pb, names, S)
    mv, per = _multiview(Tb, Pb, names, S)
    hd, fT, fP, air = _hollow(Tb, Pb)
    mf1, mexact, msoft, nT, nP = _material_f1(Tb, Pb)
    v = 0.40 * cf1 + 0.30 * mv + 0.15 * hd + 0.15 * mf1
    return {"vbs": round(v, 4), "color_f1_1": round(cf1, 4), "multiview": round(mv, 4),
            "hollow_density": round(hd, 4), "material_f1": round(mf1, 4), "shift": list(t),
            "fill_pred": round(fP, 4), "fill_tgt": round(fT, 4), "air_iou": round(air, 4),
            "recall_soft": round(rmean, 4), "precision_soft": round(qmean, 4),
            "material_exact_f1": round(mexact, 4), "material_soft_f1": round(msoft, 4),
            "n_types_tgt": nT, "n_types_pred": nP}


# =============================================================================================== VBS-2 (advisor Q14)
# (.40 color_f1@tau + .30 multiview + .20 surf_palette + .10 size_match) x hollow_density^0.4, on isotropically
# scale-aligned grids (nearest-neighbour upsampling of the smaller build; s clipped to [0.5, 2]), CIELAB sigma 22.
SIGMA2 = 22.0


@functools.lru_cache(None)
def sim2(a, b):
    if a == b:
        return 1.0
    la, lb = lab(a), lab(b)
    return math.exp(-sum((x - y) ** 2 for x, y in zip(la, lb)) / (2 * SIGMA2 ** 2))


def _local(B):
    """{coord: base} -> same, translated so the bbox min is the origin."""
    a = np.asarray(list(B))
    lo = a.min(0)
    return {(x - lo[0], y - lo[1], z - lo[2]): b for (x, y, z), b in B.items()}


def _upsample(B, f):
    """Nearest-neighbour isotropic upsampling of a local-coordinate build by factor f >= 1."""
    if abs(f - 1) < 1e-9:
        return dict(B)
    d = np.asarray(list(B)).max(0) + 1
    nd = [max(1, int(round(v * f))) for v in d]
    src = [np.minimum((np.arange(n) / f).astype(int), dv - 1) for n, dv in zip(nd, d)]
    out = {}
    for i in range(nd[0]):
        for j in range(nd[1]):
            for k in range(nd[2]):
                b = B.get((int(src[0][i]), int(src[1][j]), int(src[2][k])))
                if b is not None:
                    out[(i, j, k)] = b
    return out


def _grid(B, shape, off=(0, 0, 0)):
    G = np.zeros(shape, bool)
    c = np.asarray(list(B), int) + np.asarray(off)
    G[c[:, 0], c[:, 1], c[:, 2]] = True
    return G


def _align2(T, P, tau):
    """T, P local coords. -> shift t so P + t best overlaps tau-dilated T (ties: exact overlap, then smallest |t|)."""
    dT = np.asarray(list(T)).max(0) + 1
    dP = np.asarray(list(P)).max(0) + 1
    S = int(max(dT.max(), dP.max())) + 2 * tau + 2
    A = _grid(T, (S, S, S), (tau, tau, tau)).astype(float)
    Ad = A.copy()
    rng_ = range(-tau, tau + 1)
    for dx in rng_:
        for dy in rng_:
            for dz in rng_:
                Ad = np.maximum(Ad, np.roll(A, (dx, dy, dz), axis=(0, 1, 2)))
    B = _grid(P, (S, S, S)).astype(float)
    F = 2 * S
    fb = np.conj(np.fft.rfftn(B, (F, F, F)))
    dil = np.rint(np.fft.irfftn(np.fft.rfftn(Ad, (F, F, F)) * fb, (F, F, F))).astype(int)
    ex = np.rint(np.fft.irfftn(np.fft.rfftn(A, (F, F, F)) * fb, (F, F, F))).astype(int)
    best = None
    for c in np.argwhere(dil == dil.max()):
        t = tuple(int(((v + S) % F) - S) - tau for v in c)  # undo the tau padding of T
        key = (int(ex[tuple(c)]), -sum(abs(v) for v in t))
        if best is None or key > best[0]:
            best = (key, t)
    return best[1]


def _color_f1_tau(Tb, Pb, names, S, tau):
    idx = {n: k + 1 for k, n in enumerate(names)}
    pts = np.asarray(list(Tb) + list(Pb), int)
    lo = pts.min(0) - tau - 1
    shape = tuple(int(v) for v in pts.max(0) - lo + tau + 2)
    TI = np.zeros(shape, np.int32)
    PI = np.zeros(shape, np.int32)
    tc = np.asarray(list(Tb), int) - lo
    pc = np.asarray(list(Pb), int) - lo
    TI[tc[:, 0], tc[:, 1], tc[:, 2]] = [idx[b] for b in Tb.values()]
    PI[pc[:, 0], pc[:, 1], pc[:, 2]] = [idx[b] for b in Pb.values()]
    t_ids = TI[tc[:, 0], tc[:, 1], tc[:, 2]]
    p_ids = PI[pc[:, 0], pc[:, 1], pc[:, 2]]
    r = np.zeros(len(tc))
    q = np.zeros(len(pc))
    rr = range(-tau, tau + 1)
    for dx in rr:
        for dy in rr:
            for dz in rr:
                r = np.maximum(r, S[t_ids, PI[tc[:, 0] + dx, tc[:, 1] + dy, tc[:, 2] + dz]])
                q = np.maximum(q, S[p_ids, TI[pc[:, 0] + dx, pc[:, 1] + dy, pc[:, 2] + dz]])
    return 2 * min(r.sum(), q.sum()) / (len(tc) + len(pc))


def _surface_fracs(B):
    """block-type volume fractions over the exposed 6-neighbour surface; types < 1% of the surface dropped."""
    cnt = {}
    for (x, y, z), b in B.items():
        if any((x + dx, y + dy, z + dz) not in B for dx, dy, dz in
               ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))):
            cnt[b] = cnt.get(b, 0) + 1
    tot = sum(cnt.values())
    keep = {b: c for b, c in cnt.items() if c >= 0.01 * tot} or cnt
    s = sum(keep.values())
    return {b: c / s for b, c in keep.items()}


def _surf_palette(Tb, Pb):
    from scipy.optimize import linprog
    w, u = _surface_fracs(Tb), _surface_fracs(Pb)
    A_, B_ = sorted(w), sorted(u)
    inter = len(set(A_) & set(B_))
    ep, er = inter / len(B_), inter / len(A_)
    exact = 2 * ep * er / (ep + er) if inter else 0.0
    na, nb = len(A_), len(B_)
    c = np.array([[sim2(a, b) for b in B_] for a in A_])
    Aeq = np.zeros((na + nb, na * nb))
    for i in range(na):
        Aeq[i, i * nb:(i + 1) * nb] = 1
    for j in range(nb):
        Aeq[na + j, j::nb] = 1
    beq = np.array([w[a] for a in A_] + [u[b] for b in B_])
    res = linprog(-c.ravel(), A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
    ot = float(-res.fun) if res.success else 0.0
    return 0.5 * exact + 0.5 * ot, exact, ot


def score2(target, pred):
    """VBS-2. target, pred: {(x, y, z): spec}. pred None/empty -> 0."""
    if not pred or not target:
        return {"vbs2": 0.0}
    T0, P0 = _local(_bases(target)), _local(_bases(pred))
    vT = float(np.prod(np.asarray(list(T0)).max(0) + 1))
    vP = float(np.prod(np.asarray(list(P0)).max(0) + 1))
    s_raw = (vT / vP) ** (1 / 3)
    s = min(2.0, max(0.5, s_raw))
    if s < 1:
        T, P, tau = _upsample(T0, 1 / s), P0, max(1, int(round(1 / s)))
    else:
        T, P, tau = T0, _upsample(P0, s), 1
    t = _align2(T, P, tau)
    Pb = {(x + t[0], y + t[1], z + t[2]): b for (x, y, z), b in P.items()}
    names = sorted(set(T.values()) | set(Pb.values()))
    k = len(names)
    S = np.zeros((k + 1, k + 1))
    for i, a in enumerate(names, 1):
        for j, b in enumerate(names, 1):
            S[i, j] = sim2(a, b)
    cf = _color_f1_tau(T, Pb, names, S, tau)
    mv, _ = _multiview(T, Pb, names, S)
    sp, sp_exact, sp_ot = _surf_palette(T, Pb)
    size = math.exp(-(math.log(s_raw) / 0.65) ** 2)
    hd, fT, fP, air = _hollow(T, Pb)
    v = (0.40 * cf + 0.30 * mv + 0.20 * sp + 0.10 * size) * hd ** 0.4
    return {"vbs2": round(float(v), 4), "color_f1_s": round(float(cf), 4), "multiview_s": round(mv, 4), "surf_palette": round(sp, 4),
            "size_match": round(size, 4), "hollow_density": round(hd, 4), "scale": round(s_raw, 3), "tau": tau,
            "fill_pred": round(fP, 4), "fill_tgt": round(fT, 4)}
