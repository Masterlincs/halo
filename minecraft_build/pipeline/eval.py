#!/usr/bin/env python3
"""One-command eval: base vs tuned, same held-out items, same settings.

Items: held-out VoxHouse3D worlds w14/w25 ONLY (heldout.py, shared with
make_dataset.py screening).  The pool is 225 distinct builds (281 files,
deduped under rotation/mirror); 7 whose exact answer exceeds the 6,000
output tokens are not used as items (heldout.MAX_ANSWER_EST), so by default
every one of the other 218 builds is one item, 109 picture + 109 text
(builds with a hand-written description are text items).  Selection is deterministic per --seed.  --fresh-items N draws N
additional fresh items (seeded build, rotation/mirror, description) so
organisers can draw new items that are not in the canonical set;
--synthetic-items N adds opt-in mc-probe test-split synthetic builds.

One generation per item per model per seed, NO retries.  Invalid output
(strict mcformat parse) and request errors score 0 (errors are counted in
summary.json).  Generation settings match training: the same system prompt
and user wording as the dataset rows, reasoning_effort="none" (sent as
chat_template_kwargs; Inkling's template otherwise defaults to 0.9 and
thinks), temperature 1.0, the eval seed passed to the server.

Metrics per generation: valid, shape IoU strict / best-shift / shift<=2,
block-type IoU, hidden-part IoU (seen mask from the target render),
material-set match, floating-block rate, and for text items the mc-probe
check_props fraction.  Solid-box baseline scored too.  Side-by-side renders
written for inspection.  Requests run --concurrency at a time (default 32)
so one seed (2 models x 218 items) fits the organisers' 2-hour limit on a
vLLM server; see --estimate-only.

    # offline self-test against the local fake server (free):
    python3 eval.py --fake --limit 4 --seeds 0 --out eval_fake
    python3 eval.py --estimate-only --seeds 0 --out eval_estimate   # tokens/time, no calls
    # real run against an OpenAI-compatible server (e.g. vLLM serving the merged model):
    python3 eval.py --base-url http://127.0.0.1:8000/v1 \
        --model-base thinkingmachines/Inkling-2-Mini --model-tuned /models/merged --seeds 0,1,2 --out eval_run
"""
import argparse, base64, concurrent.futures, io, json, os, re, sys, threading, time, urllib.request, urllib.error
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
HALO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HALO, "mc-probe"))
sys.path.insert(0, HERE)
import mcformat
import render as pipeline_render
import builds as voxbuilds
import feedback as fb
import heldout

TEST_WORLDS = {"w14", "w25"}


def system_text():
    from agent_loop import COMMON_BLOCKS
    return open(os.path.join(HERE, os.environ.get("MC_PROMPT", "prompt.md"))).read().replace("{BLOCKS}", COMMON_BLOCKS)


def load_items(limit=0, textures="mojang", seed=0, count=None, fresh_items=0,
               synthetic_items=0, synthetic_seed=900000):
    """Canonical held-out items (+ optional fresh/synthetic additions).

    Canonical: one item per distinct eval build (count=None: all 218, half
    picture / half text; see heldout.plan_items).  Deterministic in seed.
    `limit` caps the canonical list (back-compatible with --limit 4).
    Fresh items are appended after the canonical ones when requested."""
    items = heldout.make_items(seed=seed, count=count, textures=textures, limit=limit)
    if fresh_items:
        items = items + heldout.fresh_items(seed=seed, count=fresh_items, textures=textures)
    if synthetic_items:
        items = items + heldout.synthetic_items(seed_start=synthetic_seed,
                                                count=synthetic_items, textures=textures)
    return items


RETRIES = 5
RETRY_CODES = {408, 429, 500, 502, 503, 504, 529}  # 408: Modal cold-start timeout, no reply produced
PREFILL = ""  # --prefill-answer: the assistant turn is started with this text (continue_final_message), so the model
#               cannot think first; it is prepended to the returned reply before scoring.
EXTRA_BODY = {}  # --extra-body: provider-specific request fields (e.g. OpenRouter {"reasoning": {"effort": "low"}})


def chat(base_url, model, api_key, messages, max_tokens, temperature, seed=None,
         reasoning_effort="none"):
    if PREFILL:
        messages = list(messages) + [{"role": "assistant", "content": PREFILL}]
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, **EXTRA_BODY}
    if PREFILL:
        body.update(continue_final_message=True, add_generation_prompt=False)
    if seed is not None:
        body["seed"] = seed
    if reasoning_effort:
        body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {api_key}",
                                          "Content-Type": "application/json"})
    # Transport retries only (rate limit / overloaded / gateway errors, before any reply): a reply is never
    # resampled, so an invalid build still scores 0.
    for attempt in range(RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=1200) as r:
                resp = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_CODES or attempt == RETRIES:
                raise
            time.sleep(min(120, 10 * 2 ** attempt))
    ch = resp["choices"][0]
    return PREFILL + (ch["message"].get("content") or ""), resp.get("usage") or {}


def strict_iou(target, pred):
    """No-shift shape IoU and typed IoU on cropped-at-origin sets... but pred and
    target may sit at different origins; strict = as-placed cell equality."""
    a, b = set(target), set(pred or {})
    if not a and not b:
        return 1.0, 1.0
    shape = len(a & b) / max(1, len(a | b))
    typed_cells = sum(1 for p in a & b if target[p] == pred.get(p))
    return shape, typed_cells / max(1, len(a | b))


def score_one(target, pred, seen, props):
    out = {"valid": 0, "shape_iou_strict": 0.0, "shape_iou_best": 0.0,
           "shape_iou_shift_le2": 0.0, "block_iou_best": 0.0, "hidden_iou": 0.0,
           "material_match": 0.0, "floating_rate": 1.0,
           "text_props": 0.0 if props else None}
    if not pred:
        return out
    out["valid"] = 1
    s_strict, _ = strict_iou(target, pred)
    sc = mcformat.score(target, pred, seen=seen, n=32)
    shift = sc.get("shift") or [99, 99, 99]
    out["shape_iou_strict"] = s_strict
    out["shape_iou_best"] = sc["iou"] or 0.0
    out["shape_iou_shift_le2"] = sc.get("iou_shift_le2", s_strict)
    out["block_iou_best"] = sc["tiou"] or 0.0
    out["hidden_iou"] = sc["iou_hid"]  # None if target+pred have 0 hidden voxels
    tb = {mcformat.base(s) for s in target.values()}
    pb = {mcformat.base(s) for s in pred.values()}
    out["material_match"] = len(tb & pb) / max(1, len(tb))
    info, _t = fb.analyze(pred)
    out["floating_rate"] = info.get("floating_blocks", 0) / max(1, len(pred))
    out["shift"] = shift
    if props:
        checks = voxbuilds.check_props(pred, props)
        out["text_props"] = sum(1 for v in checks.values() if v) / max(1, len(checks))
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def paired_bootstrap_ci(base_rows, tuned_rows, key, n_boot=1000, seed=0):
    """Paired bootstrap 95% CI on (tuned - base) over matched (item_id, seed) pairs."""
    bmap = {(r["item_id"], r["seed"]): r.get(key) for r in base_rows}
    diffs = []
    for r in tuned_rows:
        k = (r["item_id"], r["seed"])
        bv, tv = bmap.get(k), r.get(key)
        if bv is not None and tv is not None:
            diffs.append(float(tv) - float(bv))
    if not diffs:
        return None
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": round(float(arr.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "n_pairs": len(diffs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="")
    ap.add_argument("--base-url-tuned", default="", help="optional separate endpoint for --model-tuned (defaults to --base-url)")
    ap.add_argument("--model-base", default="fake-model")
    ap.add_argument("--model-tuned", default="")
    ap.add_argument("--only", choices=("both", "base", "tuned"), default="both",
                    help="run one side only (for 1-GPU sequential serving: base first, then tuned with --merge-from)")
    ap.add_argument("--merge-from", default="", help="merge prior results.jsonl from an earlier --only run")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--extra-body", default="", help="JSON merged into every request body (baselines only)")
    ap.add_argument("--pool", choices=("test", "dev"), default="test",
                    help="dev = held-out VoxHouse3D worlds removed from v2 training (simplify.DEV_WORLDS), for tuning")
    ap.add_argument("--prefill-answer", default="", help='e.g. "```mcb\\n": start the reply so the model cannot think')
    ap.add_argument("--mcb-grammar", action="store_true",
                    help="grammar-constrained decoding (vLLM structured_outputs, mcb_grammar.py): valid block names/options, "
                         "coordinates 0-31, fill/set arity. Applied to both models. Reply must start with the code block.")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--seed", type=int, default=0, help="item-selection seed (deterministic held-out draw)")
    ap.add_argument("--items", type=int, default=None, help="canonical held-out items, one per distinct build (default: all 218 eval builds, half picture / half text)")
    ap.add_argument("--concurrency", type=int, default=32, help="parallel requests (vLLM batches them)")
    ap.add_argument("--reasoning-effort", default="none", help='sent as chat_template_kwargs.reasoning_effort ("" to omit)')
    ap.add_argument("--fresh-items", type=int, default=0, help="extra fresh items drawn from --seed (rotated/view variants)")
    ap.add_argument("--synthetic-items", type=int, default=0, help="extra opt-in synthetic test-split items (not w14/w25)")
    ap.add_argument("--synthetic-seed", type=int, default=900000)
    ap.add_argument("--estimate-only", action="store_true", help="print token/time estimate and exit (renders items, no API calls)")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--cap-usd", type=float, default=0.0)
    ap.add_argument("--price-in", type=float, default=0.0)
    ap.add_argument("--price-out", type=float, default=0.0)
    ap.add_argument("--textures", default="mojang")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.extra_body:
        EXTRA_BODY.update(json.loads(a.extra_body))
    if a.pool == "dev":
        import importlib
        _ho, _simp = importlib.import_module("heldout"), importlib.import_module("simplify")
        _ho.TEST_WORLDS = _simp.DEV_WORLDS
        _ho._pool_cache = None
    global PREFILL
    PREFILL = a.prefill_answer.encode().decode("unicode_escape") if a.prefill_answer else ""
    grammar_id = None
    if a.mcb_grammar:
        import mcb_grammar
        g = mcb_grammar.grammar(preamble=False)
        grammar_id = mcb_grammar.grammar_id(g)
        EXTRA_BODY["structured_outputs"] = {"grammar": g}
    srv = None
    if a.fake:
        from fake_server import start_fake
        srv, a.base_url = start_fake()
        a.model_tuned = a.model_tuned or "fake-model"
        print(f"fake server at {a.base_url}")
    if not a.estimate_only and not a.base_url:
        ap.error("--base-url required (or --fake)")
    if not a.estimate_only and a.only in ("both", "tuned") and not a.model_tuned:
        ap.error("--model-tuned required (or --fake, or --only base)")
    tuned_url = a.base_url_tuned or a.base_url
    local = a.fake or (a.base_url.startswith(("http://127.", "http://localhost"))
                       and tuned_url.startswith(("http://127.", "http://localhost")))
    api_key = "fake" if local else os.environ.get(a.api_key_env, "")
    if not a.estimate_only and not local and not api_key:
        ap.error(f"{a.api_key_env} not set (keys never go in files)")
    if a.cap_usd > 0 and a.price_in == 0 and a.price_out == 0 and not local:
        ap.error("--cap-usd needs --price-in/--price-out per token")
    os.makedirs(a.out, exist_ok=True)
    items = load_items(a.limit, a.textures, seed=a.seed, count=a.items,
                       fresh_items=a.fresh_items, synthetic_items=a.synthetic_items,
                       synthetic_seed=a.synthetic_seed)
    n_pic = sum(1 for i in items if i["kind"] == "picture")
    print(f"{len(items)} held-out items ({n_pic} picture + {len(items) - n_pic} text, "
          f"w14/w25 pool {heldout.pool_stats()['distinct_fitting_builds']} distinct builds, seed={a.seed})")
    seeds = [int(s) for s in a.seeds.split(",") if s.strip() != ""]
    n_run_models = 2 if a.only == "both" else 1
    estimate = heldout.estimate_run(items, n_models=n_run_models, seeds=seeds)
    print(json.dumps(estimate, indent=1))
    if a.estimate_only:
        with open(os.path.join(a.out, "estimate.json"), "w") as f:
            json.dump({"estimate": estimate, "heldout_pool": heldout.pool_stats(),
                       "items": len(items), "seed": a.seed}, f, indent=1)
        print(f"wrote {a.out}/estimate.json (no API calls made)")
        return
    sys_text = system_text()
    run_models = []
    if a.only in ("both", "base"):
        run_models.append(("base", a.model_base, a.base_url))
    if a.only in ("both", "tuned"):
        run_models.append(("tuned", a.model_tuned, tuned_url))
    results = []
    spent = [0.0]
    lock = threading.Lock()
    stop = threading.Event()

    def user_content(item):
        # same wording as the training rows (make_dataset.make_row)
        if item["kind"] == "picture":
            return [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{item['image_b64']}"}},
                    {"type": "text", "text": "Build this. Reply with one mcb code block only."}]
        return [{"type": "text", "text": item["desc"] + " Reply with one mcb code block only."}]

    def run_one(label, model, url, item, seed):
        rec = {"model_label": label, "model": model, "id": item["id"],
               "item_id": item.get("item_id", item["id"]), "kind": item["kind"], "seed": seed}
        if stop.is_set():
            rec.update(error="skipped: spend cap hit")
            rec.update(score_one(item["target"], None, item["seen"], item["props"]))
            return rec
        msgs = [{"role": "system", "content": sys_text}, {"role": "user", "content": user_content(item)}]
        t0 = time.time()
        try:
            text, usage = chat(url, model, api_key, msgs, a.max_tokens, a.temperature,
                               seed=seed, reasoning_effort=a.reasoning_effort)
            cost = ((usage.get("prompt_tokens") or 0) * a.price_in
                    + (usage.get("completion_tokens") or 0) * a.price_out)
            if usage.get("cost") is not None and not local:
                cost = float(usage["cost"])
            with lock:
                spent[0] += cost
                over = a.cap_usd > 0 and spent[0] > a.cap_usd
            if over:
                stop.set()
            rec.update(cost_usd=round(cost, 6), usage=usage, seconds=round(time.time() - t0, 1),
                       finish_tokens=usage.get("completion_tokens"))
            try:
                inner = mcformat.extract(text)
                pred = mcformat.parse(inner, n=32, strict=True)
                rec["pred_mcb"] = inner
            except mcformat.BuildError as e:
                pred = None
                rec["parse_error"] = str(e)[:300]
            rec.update(score_one(item["target"], pred, item["seen"], item["props"]))
            rec["_pred"] = pred
            rec["_text"] = text
            rec["reply"] = text  # kept for the writeup analysis (thinking/code tokens, error taxonomy)
            rec["has_code_block"] = "```" in text
        except Exception as e:  # no retries: a failed request scores 0 and is counted
            rec.update(error=repr(e)[:300])
            rec.update(score_one(item["target"], None, item["seen"], item["props"]))
        return rec

    jobs = [(label, model, url, item, seed) for label, model, url in run_models for item in items for seed in seeds]
    t_start = time.time()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as ex:
            futs = [ex.submit(run_one, *j) for j in jobs]
            for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                rec = fut.result()
                results.append(rec)
                if k % 20 == 0 or k == len(futs):
                    print(f"{k}/{len(futs)} done, {time.time() - t_start:.0f}s, spent ${spent[0]:.4f}", flush=True)
    finally:
        if srv:
            srv.shutdown()
    if a.merge_from:
        src = a.merge_from if a.merge_from.endswith(".jsonl") else os.path.join(a.merge_from, "results.jsonl")
        run_labels = {label for label, _, _ in run_models}
        with open(src) as mf:
            for line in mf:
                if not line.strip():
                    continue
                prior = json.loads(line)
                if prior.get("model_label") not in run_labels:
                    if prior.get("pred_mcb"):
                        try:
                            prior["_pred"] = mcformat.parse(prior["pred_mcb"], n=32, strict=True)
                        except mcformat.BuildError:
                            prior["_pred"] = None
                    results.append(prior)
    results.sort(key=lambda r: (r["model_label"], r["item_id"], r["seed"]))
    if stop.is_set():
        print(f"hard spend cap hit: ${spent[0]:.4f} > ${a.cap_usd}; remaining requests skipped (scored 0)")
    spent = spent[0]

    # solid-box baseline per item (no generation)
    baseline = []
    for item in items:
        sc = score_one(item["target"], mcformat.box_baseline(item["target"]), item["seen"], item["props"])
        baseline.append({"id": item["id"], "kind": item["kind"], **sc})

    def agg(group):
        return {"n": len(group), "valid_rate": mean([r["valid"] for r in group]),
                "shape_iou_strict": mean([r["shape_iou_strict"] for r in group]),
                "shape_iou_best": mean([r["shape_iou_best"] for r in group]),
                "shape_iou_shift_le2": mean([r.get("shape_iou_shift_le2") for r in group]),
                "block_iou": mean([r["block_iou_best"] for r in group]),
                "hidden_iou": mean([r["hidden_iou"] for r in group]),
                "material_match": mean([r["material_match"] for r in group]),
                "floating_rate": mean([r["floating_rate"] for r in group]),
                "text_props": mean([r["text_props"] for r in group if r["kind"] == "text"]),
                "request_errors": sum(1 for r in group if r.get("error"))}

    present_labels = sorted({r["model_label"] for r in results}, key=lambda x: (x != "base", x))
    models_map = {}
    for label in present_labels:
        models_map[label] = next(r["model"] for r in results if r["model_label"] == label)
    summary = {"items": len(items), "seeds": seeds, "spent_usd": round(spent, 4),
               "wall_seconds": round(time.time() - t_start, 1), "concurrency": a.concurrency,
               "reasoning_effort": a.reasoning_effort, "temperature": a.temperature,
               "max_tokens": a.max_tokens,
               "cap_usd": a.cap_usd, "extra_body": a.extra_body, "mcb_grammar": grammar_id, "pool": a.pool, "prefill": PREFILL, "models": models_map,
               "item_seed": a.seed, "distinct_builds": len({i["id"] for i in items}),
               "heldout_pool": heldout.pool_stats(), "estimate": estimate}
    for label in present_labels:
        for kind in ("picture", "text", "all"):
            g = [r for r in results if r["model_label"] == label and (kind == "all" or r["kind"] == kind)]
            summary[f"{label}_{kind}"] = agg(g)
    for label in present_labels:  # per-seed headline numbers (organisers run 3 seeds)
        for sd in seeds:
            for kind in ("picture", "text", "all"):
                g = [r for r in results if r["model_label"] == label and r["seed"] == sd
                     and (kind == "all" or r["kind"] == kind)]
                summary.setdefault("per_seed", {}).setdefault(f"{label}_seed{sd}", {})[kind] = {
                    k: agg(g)[k] for k in ("n", "valid_rate", "shape_iou_best", "block_iou", "text_props")}
    if "base" in present_labels and "tuned" in present_labels:
        deltas = {}
        for kind in ("picture", "text", "all"):
            bg = [r for r in results if r["model_label"] == "base" and (kind == "all" or r["kind"] == kind)]
            tg = [r for r in results if r["model_label"] == "tuned" and (kind == "all" or r["kind"] == kind)]
            keys = ("valid", "shape_iou_best", "shape_iou_shift_le2", "block_iou_best", "hidden_iou",
                    "material_match", "floating_rate") + (("text_props",) if kind != "picture" else ())
            deltas[kind] = {k: paired_bootstrap_ci(bg, tg, k) for k in keys}
        summary["deltas_tuned_minus_base"] = deltas
    for kind in ("picture", "text", "all"):
        g = [r for r in baseline if kind == "all" or r["kind"] == kind]
        summary[f"box_baseline_{kind}"] = agg(g)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(a.out, "results.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}) + "\n")
    print(json.dumps(summary, indent=1))

    # side-by-side sheet: target | base | tuned (first items)
    sheet_items = items[:6]
    tw, th, lh = 320, 240, 18
    sheet = Image.new("RGB", (3 * tw, len(sheet_items) * (th + lh)), (25, 25, 25))
    dr = ImageDraw.Draw(sheet)
    for i, item in enumerate(sheet_items):
        y = i * (th + lh)
        sheet.paste(item["image"].convert("RGB").resize((tw, th)), (0, y))
        dr.text((6, y + th + 3), f"target {item['id']}", fill=(255, 255, 255))
        for j, label in enumerate(("base", "tuned"), start=1):
            rec = next((r for r in results if r["model_label"] == label
                        and r["item_id"] == item.get("item_id", item["id"])), None)
            pred = rec.get("_pred") if rec else None
            if pred:
                im = pipeline_render.render(pred, "front", n=32, size=(640, 480), ss=1, textures=a.textures)
                sheet.paste(im.convert("RGB").resize((tw, th)), (j * tw, y))
                dr.text((j * tw + 6, y + th + 3), f"{label} valid", fill=(255, 255, 255))
            else:
                dr.text((j * tw + 6, y + th // 2), f"{label}: invalid/0", fill=(255, 120, 120))
    sheet.save(os.path.join(a.out, "side_by_side.png"))
    print(f"wrote {a.out}/summary.json, results.jsonl, side_by_side.png; spent ${spent:.4f}")


if __name__ == "__main__":
    main()
