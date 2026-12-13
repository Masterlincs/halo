"""Shared dev metrics for v5: validity, room share (hollow / solid targets), outside-only, VBS-2, floating, design. room() as in runs/v5check/carve.py."""
import json, statistics as st, sys
from pathlib import Path
PIPE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PIPE))
import numpy as np
P = PIPE / "runs"
def room(b):
    """standing cells: 2-high air on a solid floor, with something solid above and in all 4 horizontal directions."""
    a = np.array(list(b)); G = np.zeros(tuple(np.maximum(a.max(0) + 1, 32)), bool); G[a[:, 0], a[:, 1], a[:, 2]] = True
    X = ~G
    def seen(ax, rev):
        g = np.flip(G, ax) if rev else G; c = np.cumsum(g, ax) > 0; return np.flip(c, ax) if rev else c
    enc = seen(0, 0) & seen(0, 1) & seen(2, 0) & seen(2, 1) & seen(1, 1)
    below = np.zeros_like(G); below[:, 1:] = G[:, :-1]; below[:, 0] = True
    up = np.zeros_like(G); up[:, :-1] = X[:, 1:]
    return int((X & up & below & enc).sum())
def ext(s): return (.3 * s["multiview_s"] + .2 * s["surf_palette"] + .1 * s["size_match"]) / .6 if "multiview_s" in s else 0.0
def dev_items():
    import heldout, simplify
    heldout.TEST_WORLDS = simplify.DEV_WORLDS; heldout._pool_cache = None
    import eval as ev
    I = {i["item_id"]: i for i in ev.load_items(seed=0)}; I.update({i["item_id"]: i for i in ev.load_items(seed=0, count=50)}); return I
def builds(dirs, items, label=None):
    import mcformat, vbs
    out = {}
    for d in dirs:
        for r in map(json.loads, open(P / d / "results.jsonl")):
            if label and r["model_label"] != label: continue
            t = items[r["item_id"]]["target"]
            p = mcformat.parse(r["pred_mcb"], n=32, strict=True) if int(r.get("valid") or 0) and r.get("pred_mcb") else None
            s = vbs.score2(t, p) if p else {"vbs2": 0.0}
            out[r["item_id"]] = {"valid": int(bool(p)), "vbs2": s["vbs2"], "ext": ext(s), "troom": room(t), "room": room(p) if p else 0,
                                 "floating": r.get("floating_rate") if p else None}
    return out
def table(b):
    m = lambda x: round(st.mean(x), 3) if x else None
    v = list(b.values()); H = [x for x in v if x["troom"] >= 4]; S = [x for x in v if x["troom"] < 4]; V = [x for x in v if x["valid"]]
    return {"n": len(v), "valid": m([x["valid"] for x in v]), "vbs2": m([x["vbs2"] for x in v]), "outside": m([x["ext"] for x in v]),
            "outside_valid_only": m([x["ext"] for x in V]), "floating_valid": m([x["floating"] for x in V]), "n_hollow": len(H),
            "room_hollow": m([x["room"] >= 4 for x in H]), "room_hollow_valid": m([x["room"] >= 4 for x in H if x["valid"]]),
            "n_solid": len(S), "room_solid": m([x["room"] >= 4 for x in S])}
def design(d):
    r = [json.loads(l) for l in open(P / d / "results.jsonl")]; m = lambda k: round(st.mean(float(x[k] or 0) for x in r), 3)
    return {"n": len(r), "valid": m("valid"), "quality": m("quality"), "props": m("props_frac")}
