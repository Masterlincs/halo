#!/usr/bin/env python3
"""Design eval: can the model build something sensible from a loose text request?

Items (text only, no pictures):
  * templated: loose requests written by design.py from generator builds on RESERVED seeds
    (800000-899999; training rows only use seeds below 800000), half houses, half other things;
  * open: 30 hand-written requests (design.OPEN_PROMPTS) in plain wording no training row uses.

There is no single right answer, so each reply is scored automatically on what was asked:
  props_frac  share of asked-for checks met: size, named materials, storeys, roof material,
              parts (door, windows, chimney, water, sails, lantern...), and no floating blocks
  quality     quality.assess score (building_principles.md rules: flat walls, roof cover,
              palette size, floating, terrain share, elongation); invalid output scores 0
plus flat-wall share, overhang share and block-type count for the writeup.
`reference` in summary.json scores the generator's own builds on the templated items (the
ceiling for that half).  Same server flags and settings as eval.py (reasoning_effort none,
temperature 1.0, one generation per item per seed, no retries).

    python3 eval_design.py --fake --seeds 0 --out eval_design_fake          # offline plumbing test
    python3 eval_design.py --base-url http://127.0.0.1:8000/v1 --model-base thinkingmachines/Inkling-2-Mini \\
        --only base --seeds 0 --out eval_design_run                          # then swap the server:
    python3 eval_design.py --base-url http://127.0.0.1:8000/v1 --model-tuned /models/merged \\
        --only tuned --merge-from eval_design_run --seeds 0 --out eval_design_run
"""
import argparse, concurrent.futures, importlib.util, json, os, random, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
HALO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import mcformat
import design
import quality
from eval import chat, system_text, paired_bootstrap_ci, mean


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_items(n_templated=60, item_seed=0, include_open=True):
    gen3 = _load(os.path.join(HALO, "synth-probe", "gen3", "gen.py"), "ed_gen3")
    things = _load(os.path.join(HALO, "synth-probe", "things", "gen.py"), "ed_things")
    rng = random.Random(1000 + item_seed)
    items = []
    used = set()
    while len(items) < n_templated:
        s = rng.randrange(design.EVAL_SEED_LO, design.EVAL_SEED_HI)
        if s in used:
            continue
        used.add(s)
        if len(items) % 2 == 0:
            blocks, spec = gen3.generate(s)
            text, props = design.house_request(blocks, spec, rng)
            src = "gen3"
        else:
            blocks, spec = things.generate(s)
            text, props = design.thing_request(blocks, spec, rng,
                                               label=things._clean_label(spec["kind"], spec["style"])[0])
            src = "things"
        items.append({"id": f"tmpl-{src}-{s}", "group": "templated", "text": text, "props": props,
                      "reference": mcformat.crop(blocks)})
    if include_open:
        for i, (text, props) in enumerate(design.OPEN_PROMPTS):
            items.append({"id": f"open-{i:02d}", "group": "open", "text": text, "props": props, "reference": None})
    return items


def score(pred, props):
    if pred is None or not pred:
        return {"valid": 0, "props_frac": 0.0, "quality": 0.0, "flat_walls": None, "overhang": None,
                "types": None, "floating": None, "checks": {}}
    c = design.check(pred, props)
    return {"valid": 1, "props_frac": c["props_frac"], "quality": c["quality"], "flat_walls": c["flat_walls"],
            "overhang": c["overhang"], "types": c["types"], "floating": c["floating"], "checks": c["checks"]}


def agg(rows):
    out = {"n": len(rows), "valid": mean([r["valid"] for r in rows]),
           "props_frac": mean([r["props_frac"] for r in rows]),
           "quality": mean([r["quality"] for r in rows]),
           "flat_walls_valid": mean([r["flat_walls"] for r in rows]),
           "overhang_share_valid": mean([1 if (r["overhang"] or 0) > 0 else 0 for r in rows if r["valid"]]),
           "types_valid": mean([r["types"] for r in rows])}
    for g in ("templated", "open"):
        sub = [r for r in rows if r["group"] == g]
        if sub:
            out[g] = {"n": len(sub), "valid": mean([r["valid"] for r in sub]),
                      "props_frac": mean([r["props_frac"] for r in sub]), "quality": mean([r["quality"] for r in sub])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="")
    ap.add_argument("--base-url-tuned", default="")
    ap.add_argument("--model-base", default="fake-model")
    ap.add_argument("--model-tuned", default="")
    ap.add_argument("--only", choices=("both", "base", "tuned"), default="both")
    ap.add_argument("--merge-from", default="")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--extra-body", default="", help="JSON merged into every request body (baselines only)")
    ap.add_argument("--mcb-grammar", action="store_true", help="grammar-constrained decoding (see eval.py)")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--items", type=int, default=60, help="templated items (the 30 open prompts are added)")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--item-seed", type=int, default=0)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--cap-usd", type=float, default=0.0, help="hard spend cap (needs --price-in/--price-out)")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per prompt token")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per completion token")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.extra_body:
        import eval as _eval
        _eval.EXTRA_BODY.update(json.loads(a.extra_body))
    grammar_id = None
    if a.mcb_grammar:
        import eval as _eval, mcb_grammar
        g = mcb_grammar.grammar(preamble=False)
        grammar_id = mcb_grammar.grammar_id(g)
        _eval.EXTRA_BODY["structured_outputs"] = {"grammar": g}
    srv = None
    if a.fake:
        from fake_server import start_fake
        srv, a.base_url = start_fake()
        a.model_tuned = a.model_tuned or "fake-model"
    if not a.base_url:
        ap.error("--base-url required (or --fake)")
    if a.only in ("both", "tuned") and not a.model_tuned:
        ap.error("--model-tuned required (or --only base)")
    tuned_url = a.base_url_tuned or a.base_url
    local = a.fake or (a.base_url.startswith(("http://127.", "http://localhost"))
                       and tuned_url.startswith(("http://127.", "http://localhost")))
    api_key = "fake" if local else os.environ.get(a.api_key_env, "")
    if not local and not api_key:
        ap.error(f"{a.api_key_env} not set (keys never go in files)")
    if a.cap_usd > 0 and a.price_in == 0 and a.price_out == 0 and not local:
        ap.error("--cap-usd needs --price-in/--price-out")
    spent = [0.0]
    spend_lock = threading.Lock()
    os.makedirs(a.out, exist_ok=True)
    items = load_items(a.items, a.item_seed, not a.no_open)
    print(f"{len(items)} design items ({sum(i['group'] == 'templated' for i in items)} templated, "
          f"{sum(i['group'] == 'open' for i in items)} open)")
    reference = agg([dict(score(i["reference"], i["props"]), group=i["group"])
                     for i in items if i["reference"] is not None])
    sys_text = system_text()
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    runs = []
    if a.only in ("both", "base"):
        runs.append(("base", a.model_base, a.base_url))
    if a.only in ("both", "tuned"):
        runs.append(("tuned", a.model_tuned, tuned_url))

    def run_one(label, model, url, item, seed):
        rec = {"model_label": label, "model": model, "item_id": item["id"], "group": item["group"],
               "seed": seed, "request": item["text"]}
        msgs = [{"role": "system", "content": sys_text},
                {"role": "user", "content": [{"type": "text", "text": item["text"] + " Reply with one mcb code block only."}]}]
        t0 = time.time()
        pred = None
        with spend_lock:
            over = a.cap_usd > 0 and spent[0] > a.cap_usd
        if over:
            rec["error"] = "spend cap hit; not sent"
            rec.update(score(None, item["props"]))
            return rec
        try:
            text, usage = chat(url, model, api_key, msgs, a.max_tokens, a.temperature, seed=seed,
                               reasoning_effort=a.reasoning_effort)
            rec.update(seconds=round(time.time() - t0, 1), finish_tokens=usage.get("completion_tokens"),
                       reply=text, has_code_block="```" in text)
            with spend_lock:
                spent[0] += ((usage.get("prompt_tokens") or 0) * a.price_in
                             + (usage.get("completion_tokens") or 0) * a.price_out)
            try:
                inner = mcformat.extract(text)
                pred = mcformat.parse(inner, n=32, strict=True)
                rec["pred_mcb"] = inner
            except mcformat.BuildError as e:
                rec["parse_error"] = str(e)[:300]
        except Exception as e:  # no retries; counts as invalid
            rec["error"] = repr(e)[:300]
        rec.update(score(pred, item["props"]))
        return rec

    results = []
    jobs = [(l, m, u, it, s) for l, m, u in runs for it in items for s in seeds]
    t_start = time.time()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as ex:
            for k, fut in enumerate(concurrent.futures.as_completed([ex.submit(run_one, *j) for j in jobs]), 1):
                results.append(fut.result())
                if k % 20 == 0 or k == len(jobs):
                    print(f"{k}/{len(jobs)} done, {time.time() - t_start:.0f}s", flush=True)
    finally:
        if srv:
            srv.shutdown()
    if a.merge_from:
        src = a.merge_from if a.merge_from.endswith(".jsonl") else os.path.join(a.merge_from, "results.jsonl")
        mine = {l for l, _, _ in runs}
        with open(src) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("model_label") not in mine:
                        results.append(r)
    results.sort(key=lambda r: (r["model_label"], r["item_id"], r["seed"]))
    with open(os.path.join(a.out, "results.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    summary = {"items": len(items), "seeds": seeds, "reference_generator_builds": reference,
               "settings": {"reasoning_effort": a.reasoning_effort, "extra_body": a.extra_body, "mcb_grammar": grammar_id, "temperature": a.temperature,
                            "max_tokens": a.max_tokens},
               "models": {}}
    by = {}
    for r in results:
        by.setdefault(r["model_label"], []).append(r)
    for label, rows in by.items():
        summary["models"][label] = dict(agg(rows), model=rows[0]["model"])
    if "base" in by and "tuned" in by:
        summary["deltas_tuned_minus_base"] = {k: paired_bootstrap_ci(by["base"], by["tuned"], k)
                                              for k in ("valid", "props_frac", "quality")}
    summary["spent_usd"] = round(spent[0], 4)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
