#!/usr/bin/env python3
"""Reword dataset descriptions with GLM-5.3-Flash so the model sees varied, natural wording.

The generated descriptions all read alike ("A structure of 166 blocks (17 types), mainly ...").
People will not write like that, so part of the rows get a rewrite in one of three styles:
  faithful  same facts, natural wording (every number and block name kept)
  short     a shorter request keeping only some facts
  loose     a vague, casual request (a few facts at most, no counts)
Design rows (already loose) get a `casual` rewrite that keeps their facts.

Every rewrite is checked by script before it is used, else the row keeps its original text:
  * numbers: subset of the original's (faithful/casual: all of them kept)
  * block names: only blocks that are really in the build (generic words such as "stone" or
    "wood" only when some block in the build contains them); faithful keeps every named block
  * no contradicted negatives ("no door", "no windows") and no invented roof shape or kind
  * one line, no code, length limits, token budget still met
About --use-share of the rows that pass get the rewrite; the original stays in meta.orig_text.
Not reworded: lessons (exact block lists), repair rows (their text is code), picture_minimal.

Licence: GLM-5.3-Flash weights are MIT; Nebius Token Factory terms give the customer ownership
of outputs (see PLAN_DESIGN.md).  Default sampling (no temperature/top_p set).
The API key is read from $NEBIUS_API_KEY only; it is never written anywhere.

    NEBIUS_API_KEY=... python3 reword.py data_full_v3 --limit 50 --cap-usd 0.5     # trial
    NEBIUS_API_KEY=... python3 reword.py data_full_v3 --cap-usd 10 --apply           # full run + write
Results are cached in <dir>/reword_cache.jsonl, so a rerun never pays twice.
"""
import argparse, collections, concurrent.futures, hashlib, json, os, random, re, sys, threading, time
import urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mcformat
import tokcount

MODEL = "zai-org/GLM-5.3-Flash"
BASE_URL = "https://api.tokenfactory.nebius.com/v1"
PRICE_IN, PRICE_OUT = 0.15e-6, 0.50e-6

SUFFIXES = [" Rebuild it exactly. Reply with one mcb code block only.", " Reply with one mcb code block only."]
TWO_VIEW = ("Two pictures: the front view (front, right and top) and the back view "
            "(back, left and top). ")
NUMWORDS = {"zero": 0, "no": None, "one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
            "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
            "twenty": 20, "a pair of": 2, "double": 2, "twin": 2}
GENERIC = {"stone", "wood", "wooden", "glass", "brick", "bricks", "concrete", "wool", "plank", "planks", "log", "logs",
           "terracotta", "quartz", "copper", "iron", "gold", "sand", "sandstone", "dirt", "grass", "leaves", "water",
           "cobblestone", "slab", "slabs", "stairs", "fence", "door", "lantern", "torch", "snow", "ice", "clay", "mud"}
ROOF_WORDS = ["flat roof", "flat-roofed", "pitched", "gable", "gabled", "hip roof", "hipped", "conical", "cone", "dome",
              "domed", "steep", "a-frame", "mansard", "thatched"]
KIND_WORDS = ["house", "home", "cottage", "cabin", "mansion", "castle", "tower", "bridge", "ship", "boat", "fountain",
              "well", "windmill", "lighthouse", "temple", "church", "statue", "tree", "wall", "garden", "farm", "barn",
              "shop", "tavern", "stall", "ruin", "dock", "pier", "gazebo", "greenhouse", "gatehouse", "hut", "shed",
              "villa", "palace", "fort", "keep", "chapel", "inn", "lamp", "campfire", "path", "rock", "hill", "igloo",
              "shrine", "pyramid", "treehouse", "farmhouse", "station", "factory", "train", "car", "rocket"]
KIND_SYN = {"home": {"house", "cottage", "cabin", "farmhouse", "villa", "treehouse"}, "cottage": {"house"},
            "cabin": {"house", "cottage"}, "hut": {"house", "cabin", "cottage", "shack"}, "pier": {"dock"},
            "dock": {"pier"}, "boat": {"ship"}, "ship": {"boat"}, "farmhouse": {"house"}}

SYSTEM = """You rewrite short requests that ask someone to build a Minecraft structure.
For each item you get a style and the original text. Return ONLY a JSON array of objects {"id": ..., "text": ...}, one per item, same ids, no other text.
Styles:
- faithful: say the same thing in natural, varied wording. Keep EVERY number (as digits) and EVERY block name exactly as given. Do not add facts.
- short: a shorter, natural request that keeps the most important 2-4 facts (kind of build, main material, maybe size). Keep numbers as digits if you keep them. Do not add facts.
- loose: a vague, casual request like a player would type, naming the kind of build and at most one or two facts. Do not add facts. No block counts.
- casual: rephrase casually, keep every fact and block name, add nothing.
Rules for all styles: block names must be copied exactly as written in the original (e.g. "stone brick slab", not "stone slabs"); never mention a block, part, roof shape, colour or size that the original does not mention; keep negatives ("no door", "no glass windows") if you mention that part at all; one line; no markdown; do not start every item the same way; vary sentence shapes (questions, imperatives, "I'd like...", "can you...")."""


def split_text(text):
    pre = ""
    if text.startswith(TWO_VIEW):
        pre, text = TWO_VIEW, text[len(TWO_VIEW):]
    for suf in SUFFIXES:
        if text.endswith(suf):
            return pre, text[:-len(suf)], suf
    return pre, text, ""


_VOCAB = None


def vocab_phrases():
    global _VOCAB
    if _VOCAB is None:
        names = [b for b in mcformat.vocab() if b != "__walls__"]
        _VOCAB = sorted({n.replace("_", " ") for n in names}, key=lambda s: -len(s))
    return _VOCAB


def block_mentions(text):
    """Block names named in text, longest match first (plural 's' allowed)."""
    t = " " + re.sub(r"[^a-z0-9 ]+", " ", text.lower()) + " "
    found = []
    for ph in vocab_phrases():
        pat = re.compile(r"(?<= )" + re.escape(ph) + r"(?:s|es)?(?= )")
        if pat.search(t):
            found.append(ph)
            t = pat.sub(" # ", t)
    return found


def numbers(text):
    t = text.lower()
    out = collections.Counter(int(n) for n in re.findall(r"(?<![\w.])(\d+)(?![\w.])", t))
    for w, v in NUMWORDS.items():
        if v is None:
            continue
        for _ in re.finditer(r"\b" + re.escape(w) + r"\b", t):
            out[v] += 1
    return set(out)


def _neg(text, part):
    t = text.lower()
    if part == "door":
        return bool(re.search(r"\b(no|without( a)?|zero) doors?\b|\bdoorless\b", t))
    return bool(re.search(r"\b(no|without( any)?|zero) (glass )?windows?\b|\bwindowless\b", t))


def _mentions(text, part):
    t = text.lower()
    return bool(re.search(r"\bdoors?\b" if part == "door" else r"\bwindows?\b", t))


def check_rewrite(orig, new, style, palette):
    """-> (ok, reason). palette = set of base block names in the build (with spaces)."""
    if not new or "\n" in new.strip() or "```" in new or len(new) > 420 or len(new) < 8:
        return False, "format"
    if style in ("faithful", "casual") and len(new) > 1.8 * len(orig) + 40:
        return False, "too long"
    n_o, n_n = numbers(orig), numbers(new)
    # a word like "one" in "one door" is fine; numbers must be a subset of the original's
    if not n_n <= n_o | {1}:
        return False, f"new numbers {sorted(n_n - n_o)}"
    if style in ("faithful", "casual"):
        digits_o = {int(n) for n in re.findall(r"(?<![\w.])(\d+)(?![\w.])", orig)}
        if not digits_o <= n_n:
            return False, f"dropped numbers {sorted(digits_o - n_n)}"
    b_o = set(block_mentions(orig))
    b_n = block_mentions(new)
    for ph in b_n:
        if ph in palette or ph in b_o:
            continue
        if ph in GENERIC and any(ph.rstrip("s") in p.split() or ph in p.split() for p in palette | b_o):
            continue
        return False, f"block not in build: {ph}"
    if style in ("faithful", "casual"):
        missing = [ph for ph in b_o if ph not in b_n and ph not in GENERIC]
        if missing:
            return False, f"dropped blocks {missing[:3]}"
    for part in ("door", "window"):
        if _neg(orig, part) and _mentions(new, part) and not _neg(new, part):
            return False, f"contradicts no {part}"
        if not _neg(orig, part) and _neg(new, part):
            return False, f"invents no {part}"
    lo, ln = orig.lower(), new.lower()
    for w in ROOF_WORDS:
        if re.search(r"\b" + re.escape(w) + r"\b", ln) and not re.search(r"\b" + re.escape(w) + r"\b", lo):
            return False, f"new roof word {w}"
    kinds_o = {k for k in KIND_WORDS if re.search(r"\b" + k + r"s?\b", lo)}
    for k in KIND_WORDS:
        if re.search(r"\b" + k + r"s?\b", ln) and k not in kinds_o:
            if not (KIND_SYN.get(k, set()) & kinds_o):
                return False, f"new kind word {k}"
    return True, ""


def palette_of(row):
    blocks = mcformat.parse(mcformat.extract(row["messages"][2]["content"]), n=32)
    return {mcformat.base(s).replace("_", " ") for s in blocks.values()}


def eligible(row):
    m = row["meta"]
    if m.get("modality") not in ("picture_text", "text_only", "design"):
        return False
    kind = str(m.get("kind", ""))
    if kind.startswith(("lessons", "repair")) or m.get("source") == "pipeline lessons":
        return False
    return True


def call_glm(items, api_key, max_tokens):
    body = {"model": MODEL, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": json.dumps(items, ensure_ascii=False)}]}
    req = urllib.request.Request(BASE_URL + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    delay = 5
    for attempt in range(7):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                resp = json.load(r)
            text = resp["choices"][0]["message"].get("content") or ""
            return text, resp.get("usage") or {}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504, 529) and attempt < 6:
                time.sleep(delay); delay = min(delay * 2, 120); continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < 6:
                time.sleep(delay); delay = min(delay * 2, 120); continue
            raise


def parse_out(text):
    m = re.search(r"\[\s*\{.*\}\s*\]", text, re.S)
    if not m:
        return {}
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return {str(o.get("id")): str(o.get("text", "")).strip() for o in arr if isinstance(o, dict)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--limit", type=int, default=0, help="only the first N eligible rows (trial)")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--cap-usd", type=float, default=1.0)
    ap.add_argument("--use-share", type=float, default=0.6, help="share of passing rewrites actually used")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-row-tokens", type=int, default=7000)
    ap.add_argument("--apply", action="store_true", help="write dataset.jsonl (original kept as dataset.orig.jsonl)")
    ap.add_argument("--no-api", action="store_true", help="use the cache only (no calls)")
    a = ap.parse_args()
    api_key = os.environ.get("NEBIUS_API_KEY", "")
    if not api_key and not a.no_api:
        sys.exit("NEBIUS_API_KEY not set")
    src = os.path.join(a.dir, "dataset.orig.jsonl")
    if not os.path.exists(src):
        src = os.path.join(a.dir, "dataset.jsonl")
    rows = [json.loads(l) for l in open(src)]
    rng = random.Random(a.seed)
    todo = []
    for i, r in enumerate(rows):
        if not eligible(r):
            continue
        text = r["messages"][1]["content"][-1]["text"]
        pre, desc, suf = split_text(text)
        if r["meta"]["modality"] == "design":
            style = "casual"
        else:
            src_name = r["meta"].get("source", "")
            x = rng.random()
            style = "faithful" if src_name == "pipeline drills" else ("faithful" if x < 0.45 else "short" if x < 0.8 else "loose")
        key = hashlib.sha256(f"{style}|{desc}".encode()).hexdigest()[:16]
        todo.append({"i": i, "id": key, "style": style, "desc": desc, "pre": pre, "suf": suf})
    if a.limit:
        todo = todo[:a.limit]
    cache_path = os.path.join(a.dir, "reword_cache.jsonl")
    cache = {}
    if os.path.exists(cache_path):
        for l in open(cache_path):
            c = json.loads(l)
            cache[c["id"]] = c["text"]
    need = [t for t in todo if t["id"] not in cache]
    print(f"{len(rows)} rows, {len(todo)} eligible, {len(need)} not cached; styles "
          f"{dict(collections.Counter(t['style'] for t in todo))}")
    spent = [0.0]
    lock = threading.Lock()
    stop = threading.Event()
    stats = collections.Counter()
    cache_f = open(cache_path, "a")

    def work(batch):
        if stop.is_set():
            return
        items = [{"id": t["id"], "style": t["style"], "text": t["desc"]} for t in batch]
        try:
            text, usage = call_glm(items, api_key, a.max_tokens)
        except Exception as e:
            with lock:
                stats["api_error"] += 1
            print("api error", repr(e)[:200], flush=True)
            return
        cost = (usage.get("prompt_tokens") or 0) * PRICE_IN + (usage.get("completion_tokens") or 0) * PRICE_OUT
        got = parse_out(text)
        with lock:
            spent[0] += cost
            stats["calls"] += 1
            stats["completion_tokens"] += usage.get("completion_tokens") or 0
            stats["prompt_tokens"] += usage.get("prompt_tokens") or 0
            if not got:
                stats["unparsed_batches"] += 1
            for t in batch:
                if t["id"] in got and got[t["id"]]:
                    cache[t["id"]] = got[t["id"]]
                    cache_f.write(json.dumps({"id": t["id"], "style": t["style"], "orig": t["desc"],
                                              "text": got[t["id"]]}, ensure_ascii=False) + "\n")
            cache_f.flush()
            if a.cap_usd and spent[0] >= a.cap_usd:
                stop.set()

    if need and not a.no_api:
        batches = [need[k:k + a.batch] for k in range(0, len(need), a.batch)]
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            futs = [ex.submit(work, b) for b in batches]
            for k, f in enumerate(concurrent.futures.as_completed(futs), 1):
                f.result()
                if k % 10 == 0 or k == len(futs):
                    print(f"{k}/{len(futs)} batches, {time.time() - t0:.0f}s, ${spent[0]:.4f}", flush=True)
    cache_f.close()

    # check + choose
    W, H = 640, 480
    out_rows = [dict(r) for r in rows]
    report = collections.Counter()
    reasons = collections.Counter()
    examples = []
    for t in todo:
        new = cache.get(t["id"])
        if not new:
            report["no_rewrite"] += 1
            continue
        row = rows[t["i"]]
        ok, why = check_rewrite(t["desc"], new, t["style"], palette_of(row))
        if not ok:
            report["rejected"] += 1
            reasons[why.split(":")[0].split(" [")[0]] += 1
            continue
        report["passed"] += 1
        if len(examples) < 40:
            examples.append({"style": t["style"], "orig": t["desc"], "new": new})
        if rng.random() >= a.use_share:
            report["passed_not_used"] += 1
            continue
        msgs = json.loads(json.dumps(row["messages"]))
        msgs[1]["content"][-1]["text"] = t["pre"] + new + t["suf"]
        n_img = len(row.get("images") or [])
        est = tokcount.count(msgs, [(W, H)] * n_img)
        if est > a.max_row_tokens:
            report["over_tokens"] += 1
            continue
        nr = dict(row)
        nr["messages"] = msgs
        nr["meta"] = dict(row["meta"], tokens=est, orig_text=row["messages"][1]["content"][-1]["text"],
                          reworded={"style": t["style"], "model": MODEL})
        out_rows[t["i"]] = nr
        report["used"] += 1
    summary = {"eligible": len(todo), **report, "reject_reasons": dict(reasons.most_common()),
               "spent_usd_this_run": round(spent[0], 4), "api": dict(stats),
               "styles_used": dict(collections.Counter(r["meta"]["reworded"]["style"] for r in out_rows
                                                       if r["meta"].get("reworded")))}
    print(json.dumps(summary, indent=1))
    json.dump({"summary": summary, "examples": examples}, open(os.path.join(a.dir, "reword_report.json"), "w"),
              indent=1, ensure_ascii=False)
    if a.apply:
        orig = os.path.join(a.dir, "dataset.orig.jsonl")
        if not os.path.exists(orig):
            os.rename(os.path.join(a.dir, "dataset.jsonl"), orig)
        with open(os.path.join(a.dir, "dataset.jsonl"), "w") as f:
            for r in out_rows:
                f.write(json.dumps(r) + "\n")
        from make_dataset import make_publishable_row
        with open(os.path.join(a.dir, "dataset.publishable.jsonl"), "w") as f:
            for r in out_rows:
                f.write(json.dumps(make_publishable_row(r)) + "\n")
        print(f"wrote {a.dir}/dataset.jsonl ({report['used']} reworded rows); original in dataset.orig.jsonl")


if __name__ == "__main__":
    main()
