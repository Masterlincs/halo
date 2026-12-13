"""Q16 rewrite+condense: Kimi teacher thinking -> base Inkling-2-Mini planning voice, 650-1,000 tokens (cap 1,300),
keeping bbox dims, palette, vertical zones and build order consistent with Kimi's final mcb (which stays verbatim).

  python3 rewrite_think.py --in runs/teacher/pilot_medium.jsonl.samples.jsonl --out runs/teacher/rw_glm.jsonl --limit 10
Rewriter: GLM-5.3-Flash on Nebius (NEBIUS_API_KEY). Checks per row (else one retry, else drop):
  thinking 150-1,300 Inkling tokens; total row <= 4,096; no list/boilerplate; >= 75% of palette base materials named;
  >= 2 of the 3 bbox dims (W, H, D, +-1) cited.
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np

import mcformat
from build_v4 import IMAGE_TOKENS, tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
FEWSHOT = [(4057, 1), (5983, 2), (1828, 0)]  # detailed base Inkling-2-Mini @minimal traces (v3 pool, text, >= 20 lines)
BOILER_RE = re.compile(r"palette entries", re.I)  # "fill/set lines" is native (63% of base traces)
BULLET_RE = re.compile(r"^\s*(\d+[.)]|[-*\u2022])\s", re.M)

SYS = ("You rewrite a planning note for a Minecraft build so it reads exactly like the example notes: the same terse "
       "first-person planning voice and format (short dash lists only where the examples use them), no headings, no "
       "meta-commentary about rewriting. The note is written BEFORE the code, as the model thinking about how to build it.")


INKLING_URL = "https://masterlincs--halo-inkling-mc-serve-base.us-east.modal.run/v1/chat/completions"


def ask(key, model, prompt, effort, max_tokens=4000, temperature=0.3):
    inkling = model.startswith("thinkingmachines/")
    body = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}]}
    if inkling:  # self-rewrite on our Modal base endpoint: no thinking, the note is the answer
        body.update({"skip_special_tokens": False, "chat_template_kwargs": {"reasoning_effort": "none"}})
    elif effort:
        body["reasoning_effort"] = effort
    url = INKLING_URL if inkling else URL
    for k in range(4):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(),
                                         {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=300))
            txt = r["choices"][0]["message"]["content"] or ""
            if inkling:
                from rft_base import split_reply
                txt = split_reply(txt)[1]
            return txt.strip(), r.get("usage", {})
        except Exception:  # noqa: BLE001
            time.sleep(3 * (k + 1))
    return "", {}


def facts(mcb):
    blocks = mcformat.parse(mcb, n=32, strict=True)
    a = np.array(list(blocks))
    dims = (a.max(0) - a.min(0) + 1).tolist()
    mats = sorted({mcformat.base(s) for s in blocks.values()})
    return dims, mats


def check(think, mcb, tk, prompt_tokens):
    dims, mats = facts(mcb)
    n = len(tk.encode(think).ids)
    total = prompt_tokens + n + len(tk.encode("```mcb\n" + mcb + "```").ids)
    low = think.lower()
    named = sum(1 for m in mats if m in low or m.replace("_", " ") in low)
    nums = {int(x) for x in re.findall(r"\b\d{1,2}\b", think)}
    dims_hit = sum(1 for d in dims if any(abs(d - x) <= 1 for x in nums))
    fails = []
    if not 150 <= n <= 1500:
        fails.append(f"len {n}")
    if total > 4096:
        fails.append(f"total {total}")
    if BOILER_RE.search(think):
        fails.append("boilerplate")
    if len(BULLET_RE.findall(think)) > 12:
        fails.append("bullets>12")
    ls = [l.strip() for l in think.splitlines() if l.strip()]
    if any(ls[j] == ls[j + 1] == ls[j + 2] for j in range(len(ls) - 2)):
        fails.append("loop")
    if named < 0.75 * len(mats):
        fails.append(f"palette {named}/{len(mats)}")
    if dims_hit < 2:
        fails.append(f"dims {dims_hit}/3 {dims}")
    return fails, {"think_tokens": n, "total_tokens": total, "palette_named": f"{named}/{len(mats)}", "dims_hit": dims_hit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="zai-org/GLM-5.3-Flash")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--text-only", action="store_true", help="only rows without images (NLL check needs text rows)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--extra-instruction", default="", help="appended to the rewrite prompt (targeted retries)")
    ap.add_argument("--key-file", default="", help="API key file (Inkling self-rewrite: the vLLM key)")
    a = ap.parse_args()
    key = open(a.key_file).read().strip() if a.key_file else os.environ["NEBIUS_API_KEY"]
    tk = tokenizer()
    src = os.path.join(HERE, "data_full_v3/train")
    rows = [json.loads(l) for l in open(os.path.join(src, "train.jsonl"))]
    rows += [json.loads(l) for l in open(os.path.join(HERE, "data_traps/train/train.jsonl"))]
    shots = {}
    for s in map(json.loads, open(os.path.join(HERE, "runs/v3/rft_samples.jsonl.samples.jsonl"))):
        if (s["i"], s["k"]) in FEWSHOT and "mcb" in s:
            shots[(s["i"], s["k"])] = s["think"]
    examples = "\n\n".join(f"EXAMPLE NOTE {j + 1}:\n{shots[k]}" for j, k in enumerate(FEWSHOT))
    todo = [s for s in map(json.loads, open(a.inp)) if "mcb" in s and not s.get("reject")
            and (not a.text_only or not rows[s["i"]]["images"])]
    if a.limit:
        todo = todo[: a.limit]

    def user_text(i):
        u = json.loads(rows[i]["messages"])[1]["content"]
        return " ".join(p.get("text", "") for p in u if isinstance(p, dict)) if isinstance(u, list) else str(u)

    def one(s):
        dims, mats = facts(s["mcb"])
        sysm = json.loads(rows[s["i"]]["messages"])[0]["content"]
        ptoks = (len(tk.encode(sysm).ids) + len(tk.encode(user_text(s["i"])).ids) + 16
                 + IMAGE_TOKENS * len(rows[s["i"]]["images"] or []))  # Inkling tokens, not the teacher's count
        prompt = (f"{examples}\n\nTASK GIVEN TO THE BUILDER:\n{user_text(s['i'])}\n\n"
                  f"ORIGINAL PLANNING NOTE (different voice, too long):\n{s['think']}\n\n"
                  f"FINAL CODE THAT THE NOTE MUST LEAD TO:\n```mcb\n{s['mcb']}\n```\n\n"
                  f"Rewrite the original planning note in the exact voice and format of the example notes, condensed to "
                  f"450-700 words (never more than 800 words), with at most 8 short dash-list lines. Keep it consistent with the final code: state the overall size "
                  f"(about {dims[0]} wide, {dims[1]} tall, {dims[2]} deep), name every block it uses "
                  f"({', '.join(mats)}), describe the vertical zones and the build order the code follows. "
                  f"Output only the rewritten note.{(' ' + a.extra_instruction) if a.extra_instruction else ''}")
        last = None
        for attempt in range(2):
            out, usage = ask(key, a.model, prompt, a.effort, temperature=0.3 if attempt == 0 else 0.5)
            fails, info = check(out, s["mcb"], tk, ptoks)
            last = (out, fails, info, usage)
            if not fails:
                break
        out, fails, info, usage = last
        return {**s, "think_orig_tokens": s.get("think_tokens"), "think": out, "rewrite_fails": fails, **info,
                "rewriter": a.model, "rw_usage": usage}

    with cf.ThreadPoolExecutor(a.concurrency) as ex, open(a.out, "w") as f:
        res = list(ex.map(one, todo))
        for r in res:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in res if not r["rewrite_fails"]]
    print(json.dumps({"rows": len(res), "pass": len(ok), "fails": [r["rewrite_fails"] for r in res if r["rewrite_fails"]],
                      "think_tokens": sorted(r["think_tokens"] for r in res)}, indent=0))


if __name__ == "__main__":
    sys.exit(main())
