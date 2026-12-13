"""v2.2 step-100 kill rule (advisor 2026-12-10), from a gate.sh run:
  dev_valid < 0.72, dev_floating > 0.15 (floating rate among VALID builds; invalid builds score floating=1.0 in
  eval.py and are already counted by valid), design_valid < 0.60, loops_or_cap_hits > 3/40.
A reply counts as loop_or_cap if it hit the token cap, has no code block, or loops: the same non-empty line >= 3 times
in a row anywhere, or a single line over 1,000 words (a runaway set/fill or thinking paragraph; long valid one-paragraph plans run 300-450 words). (v1 of this metric counted repeated 6-grams,
which flags ordinary code like "fill r 0 1 0 ..." spanning line breaks: 5/6 hits at v22-c100 were valid builds.)
  python3 gate_check.py <dev_dir> <design_dir> [rule 100|200]   -> prints the table; exit 1 if any rule fires."""
import json
import sys
from pathlib import Path


def looped(reply, k=3, long_words=1000):
    lines = [l.strip() for l in reply.splitlines() if l.strip()]
    if any(len(l.split()) > long_words for l in lines):
        return True
    run = 1
    for a, b in zip(lines, lines[1:]):
        run = run + 1 if a == b else 1
        if run >= k:
            return True
    return False


def main(dev, design, rule="100", max_tokens=8000):
    rs = [json.loads(l) for l in open(Path(dev, "results.jsonl"))]
    valid = [r for r in rs if r["valid"]]
    cap = sum(1 for r in rs if (r.get("finish_tokens") or 0) >= max_tokens - 8)
    if not all("reply" in r and "has_code_block" in r for r in rs):
        raise SystemExit(f"{dev}: results lack reply/has_code_block (pre-2026-12-10 eval.py); cannot score loops")
    nocode = sum(1 for r in rs if not r["has_code_block"])
    loops = sum(1 for r in rs if looped(r["reply"]))
    bad = sum(1 for r in rs if (r.get("finish_tokens") or 0) >= max_tokens - 8 or not r["has_code_block"]
              or looped(r["reply"]))
    dsum = json.load(open(Path(design, "summary.json")))
    dm = next(iter(dsum["models"].values()))
    s = json.load(open(Path(dev, "summary.json")))
    allm = next(v for k, v in s.items() if k.endswith("_all") and not k.startswith("box"))
    out = {"n": len(rs), "dev_valid": round(len(valid) / len(rs), 3),
           "dev_floating_valid": round(sum(r["floating_rate"] for r in valid) / max(1, len(valid)), 3),
           "design_valid": dm["valid"], "loops_or_cap_hits": bad, "cap": cap, "no_code": nocode, "loops": loops,
           "iou_best": allm["shape_iou_best"], "block_iou": allm["block_iou"],
           "picture_valid": next(v for k, v in s.items() if k.endswith("_picture") and not k.startswith("box"))["valid_rate"],
           "text_valid": next(v for k, v in s.items() if k.endswith("_text") and not k.startswith("box"))["valid_rate"],
           "design_quality": dm["quality"], "design_props": dm["props_frac"]}
    pic = next(v for k, v in s.items() if k.endswith("_picture") and not k.startswith("box"))
    out["picture_iou"] = pic["shape_iou_best"]
    tw = []
    for r in rs:
        t = r["reply"]; i = t.find("```")
        tw.append(len((t[:i] if i >= 0 else t).split()))
    out["think_words_median"] = sorted(tw)[len(tw) // 2]
    if rule == "ship":  # advisor Q9: v3-rft Phase 8 selection bar
        fired = [name for name, hit in (("dev_valid<0.80", out["dev_valid"] < 0.80),
                                         ("picture_valid<0.70", out["picture_valid"] < 0.70),
                                         ("picture_iou<=0.171", out["picture_iou"] <= 0.171),
                                         ("floating>0.05", out["dev_floating_valid"] > 0.05),
                                         ("design_valid<0.70", out["design_valid"] < 0.70)) if hit]
        out["selectable"] = out["dev_valid"] >= 0.75 and out["dev_floating_valid"] <= 0.05
    elif rule == "200":  # advisor Q7: continue only if all hold; picture_valid < .50 -> cancel and pivot to v2.3
        fired = [name for name, hit in (("picture_valid<0.55", out["picture_valid"] < 0.55),
                                         ("dev_valid<0.72", out["dev_valid"] < 0.72),
                                         ("design_valid<0.70", out["design_valid"] < 0.70),
                                         ("floating>0.05", out["dev_floating_valid"] > 0.05),
                                         ("loops_or_cap>2", bad > 2)) if hit]
        out["pivot_v23"] = out["picture_valid"] < 0.50
    else:
        fired = [name for name, hit in (("dev_valid<0.72", out["dev_valid"] < 0.72),
                                         ("floating>0.15", out["dev_floating_valid"] > 0.15),
                                         ("design_valid<0.60", out["design_valid"] < 0.60),
                                         ("loops_or_cap>3", bad > 3)) if hit]
    out["rule"] = rule
    out["kill_rules_fired"] = fired
    print(json.dumps(out, indent=1))
    return 1 if fired else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], *(sys.argv[3:4])))
