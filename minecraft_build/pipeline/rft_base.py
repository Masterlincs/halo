"""Base-model rejection-sampled traces for v2 (PLAN_v2.md Phase 4).

Samples base Inkling-2-Mini N times per training prompt at thinking effort E (T=1.0), splits each reply on the
model's own markers (<|content_thinking|> ... <|end_message|>, then <|content_text|> ... ; skip_special_tokens off),
and keeps the best sample per prompt that passes: strict-valid, floating rate < 0.05, <= 12 palette entries,
<= 2 blocks outside the v2 whitelist, thinking <= --max-think-tokens. Thinking is kept verbatim; the code is never
rewritten (only re-fenced as ```mcb). Best = design: text-property fraction then quality; houses: shape IoU vs the
training target; ties -> shortest thinking.

  OPENAI_API_KEY=... python3 rft_base.py --effort low --design 900 --houses 300 --n 3 --out rft_rows.jsonl

v3 on-policy RFT (advisor 2026-12-10): --pictures/--texts pick house prompts by modality, --house-offset skips the
prompts Phase 4 already used (same seed-0 shuffle), --v3-filters drops the palette / whitelist / thinking-length
filters (strict 1,212-block parser + floating only; selection happens later in build_rft.py), and the samples log
keeps every valid sample's mcb + block IoU so selection can be redone for $0.
  OPENAI_API_KEY=... python3 rft_base.py --effort minimal --design 0 --pictures 700 --texts 250 --house-offset 200 \
      --n 4 --v3-filters --out runs/v3/rft_samples.jsonl
"""
import argparse
import collections
import concurrent.futures
import json
import os
import random
import sys
import threading
import time
import urllib.request

import design
import feedback as fb
import mcformat
import simplify

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://masterlincs--halo-inkling-mc-serve-base.us-east.modal.run/v1"
MODEL = "thinkingmachines/Inkling-2-Mini"


def split_reply(raw):
    think, answer = "", raw
    if "<|content_thinking|>" in raw:
        t = raw.split("<|content_thinking|>", 1)[1]
        think = t.split("<|end_message|>", 1)[0].strip()
        answer = t.split("<|end_message|>", 1)[1] if "<|end_message|>" in t else ""
    if "<|content_text|>" in answer:
        answer = answer.split("<|content_text|>", 1)[1]
    answer = answer.split("<|end_message|>", 1)[0]
    return think, answer


def to_api_messages(msgs, images):
    sys_m, user = msgs[0], msgs[1]
    content = user["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    it = iter(images or [])
    parts = []
    for p in content:
        if isinstance(p, dict) and p.get("type") == "image":
            parts.append({"type": "image_url", "image_url": {"url": next(it)}})
        else:
            parts.append(p)
    return [{"role": "system", "content": sys_m["content"]}, {"role": "user", "content": parts}]


def post(key, body, retries=6, url=URL):
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    for a in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=1200) as r:
                return json.load(r)
        except Exception:
            if a == retries:
                raise
            time.sleep(min(120, 10 * 2 ** a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--effort", required=True)
    ap.add_argument("--design", type=int, default=900)
    ap.add_argument("--houses", type=int, default=300)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--max-think-tokens", type=int, default=1000, help="house rows (kept verbatim)")
    ap.add_argument("--design-max-think", type=int, default=3000,
                    help="design rows: longer than --max-think-tokens is allowed here; compress_traces.py condenses them")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pictures", type=int, default=-1, help="picture house prompts (default: houses // 2)")
    ap.add_argument("--texts", type=int, default=-1, help="text house prompts (default: houses - pictures)")
    ap.add_argument("--house-offset", type=int, default=0, help="skip the first N picture and N text prompts")
    ap.add_argument("--v3-filters", action="store_true", help="only strict-valid + floating; log every valid mcb")
    ap.add_argument("--url", default=URL, help="OpenAI-compatible endpoint (v4: the tuned endpoint serving v3-c134)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--design-offset", type=int, default=0, help="skip the first N design prompts")
    ap.add_argument("--text-offset", type=int, default=-1, help="text prompt offset (default: --house-offset)")
    ap.add_argument("--extra-src", default="", help="extra rows dir (e.g. data_traps/train), indexed after data_full_v3")
    ap.add_argument("--traps", type=int, default=0, help="design asks drawn from --extra-src, in file order")
    ap.add_argument("--teacher", action="store_true",
                    help="external OpenAI-style teacher (Nebius): top-level reasoning_effort, thinking from reasoning_content")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--cap-usd", type=float, default=0.0, help="stop calling once estimated spend exceeds this")
    ap.add_argument("--price-in", type=float, default=0.0)
    ap.add_argument("--price-out", type=float, default=0.0)
    ap.add_argument("--ids", default="", help="file of row ids (one per line): keep only these prompts")
    ap.add_argument("--skip-done", default="", help="samples.jsonl of an earlier run: skip (i, k) jobs already there")
    a = ap.parse_args()
    key = os.environ[a.api_key_env]
    from build_v4 import tokenizer
    tk = tokenizer()
    wl = set(simplify.whitelist())
    src = os.path.join(HERE, "data_full_v3/train")
    rows = [json.loads(l) for l in open(os.path.join(src, "train.jsonl"))]
    metas = [json.loads(l)["meta"] for l in open(os.path.join(src, "meta.jsonl"))]
    base_n = len(rows)
    if a.extra_src:
        rows += [json.loads(l) for l in open(os.path.join(a.extra_src, "train.jsonl"))]
        metas += [json.loads(l)["meta"] for l in open(os.path.join(a.extra_src, "meta.jsonl"))]
    rng = random.Random(a.seed)
    des = [i for i, m in enumerate(metas[:base_n]) if m["kind"].startswith("design:")]
    hou = [i for i, m in enumerate(metas[:base_n]) if m.get("source") == "VoxHouse3D" and m.get("vox_world") not in simplify.DEV_WORLDS]
    rng.shuffle(des); rng.shuffle(hou)
    npic = a.pictures if a.pictures >= 0 else a.houses // 2
    ntxt = a.texts if a.texts >= 0 else a.houses - npic
    o = a.house_offset
    pics = [i for i in hou if rows[i]["images"]][o: o + npic]
    ot = a.text_offset if a.text_offset >= 0 else o
    txts = [i for i in hou if not rows[i]["images"]][ot: ot + ntxt]
    prompts = [(i, "design") for i in des[a.design_offset: a.design_offset + a.design]] + [(i, "picture") for i in pics] + [(i, "text") for i in txts]
    prompts += [(i, "design") for i in range(base_n, len(rows))[: a.traps]]
    if a.ids:
        keep = {int(x) for x in open(a.ids).read().split()}
        prompts = [(i, m) for i, m in prompts if i in keep]
    print(f"{len(prompts)} prompts x {a.n} samples at effort {a.effort}", flush=True)
    lock = threading.Lock()
    done = [0]
    stats = collections.Counter()
    t0 = time.time()

    spent = [0.0]

    def one(i, modality, k):
        if a.cap_usd and spent[0] > a.cap_usd:
            return {"i": i, "k": k, "error": "cap"}
        msgs = json.loads(rows[i]["messages"])
        body = {"model": a.model, "messages": to_api_messages(msgs, rows[i]["images"]), "max_tokens": a.max_tokens,
                "temperature": 1.0, "seed": 1000 * k + i, "skip_special_tokens": False,
                "chat_template_kwargs": {"reasoning_effort": a.effort}}
        if a.teacher:
            body = {"model": a.model, "messages": to_api_messages(msgs, rows[i]["images"]), "max_tokens": a.max_tokens,
                    "temperature": 1.0, "seed": 1000 * k + i, "reasoning_effort": a.effort}
        try:
            r = post(key, body, url=a.url)
        except Exception as e:
            return {"i": i, "k": k, "error": repr(e)[:200]}
        u_ = r.get("usage") or {}
        with lock:
            spent[0] += (u_.get("prompt_tokens") or 0) * a.price_in + (u_.get("completion_tokens") or 0) * a.price_out
        raw = r["choices"][0]["message"]["content"] or ""
        if a.teacher:
            msg = r["choices"][0]["message"]
            think, answer = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip(), raw
        else:
            think, answer = split_reply(raw)
        rec = {"i": i, "k": k, "modality": modality, "finish": r["choices"][0]["finish_reason"],
               "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
               "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"), "think": think}
        try:
            mcb = mcformat.extract(answer)
            pred = mcformat.parse(mcb, n=32, strict=True)
        except Exception as e:
            rec["reject"] = "invalid"; rec["err"] = repr(e)[:300]; rec["answer_tail"] = answer[-300:]
            if a.v3_filters:
                rec["answer"] = answer  # full invalid answer, for possible (chosen, rejected) preference pairs
            return rec
        info, _ = fb.analyze(pred)
        rec["floating"] = info.get("floating_blocks", 0) / max(1, len(pred))
        rec["palette"] = len(set(pred.values()))
        rec["off_wl"] = len({mcformat.base(s) for s in pred.values()} - wl)
        rec["think_tokens"] = len(tk.encode(think).ids)
        rec["mcb"] = mcb
        if modality == "design":
            c = design.check(pred, metas[i]["design_props"])
            rec["score"] = (c["props_frac"], c["quality"])
        else:
            tgt = mcformat.parse(mcformat.extract(msgs[2]["content"]), n=32, strict=True)
            sc = mcformat.score(tgt, pred, n=32)
            rec["score"] = (sc["iou"] or 0.0, 0.0)
            rec["block_iou"] = sc.get("tiou")
        rec["raw_tail_ok"] = "<|content_text|>" in raw or "```" in answer
        if a.v3_filters:
            if rec["floating"] > 0.05:
                rec["reject"] = "floating"
            return rec
        if rec["floating"] >= 0.05:
            rec["reject"] = "floating"
        elif rec["palette"] > 12:
            rec["reject"] = "palette"
        elif rec["off_wl"] > 2:
            rec["reject"] = "off_whitelist"
        elif rec["think_tokens"] > (a.design_max_think if modality == "design" else a.max_think_tokens):
            rec["reject"] = "think_too_long"
        return rec

    jobs = [(i, mod, k) for i, mod in prompts for k in range(a.n)]
    if a.skip_done:
        done_jobs = {(int(r["i"]), int(r["k"])) for f in a.skip_done.split(",") for r in map(json.loads, open(f))
                     if "error" not in r}
        jobs = [j for j in jobs if (j[0], j[2]) not in done_jobs]
        print(f"--skip-done: {len(jobs)} jobs left", flush=True)
    results = collections.defaultdict(list)
    raw_log = open(a.out + ".samples.jsonl", "w")
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(one, *j) for j in jobs]):
            rec = fut.result()
            with lock:
                done[0] += 1
                stats[rec.get("reject") or ("error" if "error" in rec else "ok")] += 1
                results[rec["i"]].append(rec)
                raw_log.write(json.dumps({k: v for k, v in rec.items() if a.v3_filters or k != "mcb"}) + "\n")
                if done[0] % 100 == 0:
                    el = time.time() - t0
                    print(f"{done[0]}/{len(jobs)} {el / 60:.1f} min, {dict(stats)} spent ${spent[0]:.2f}", flush=True)
    kept = 0
    with open(a.out, "w") as f:
        for i, mod in prompts:
            ok = [r for r in results[i] if "mcb" in r and "reject" not in r]
            if not ok:
                continue
            best = max(ok, key=lambda r: (r["score"], -r["think_tokens"]))
            msgs = json.loads(rows[i]["messages"])
            new = [msgs[0], msgs[1], {"role": "assistant", "content": "```mcb\n" + best["mcb"].rstrip("\n") + "\n```",
                                      "reasoning_content": best["think"]}]
            f.write(json.dumps({"messages": json.dumps(new), "images": rows[i]["images"], "_modality": mod,
                                "_meta": {"v3_row": i, "kind": metas[i]["kind"], "score": best["score"],
                                          "think_tokens": best["think_tokens"]}}) + "\n")
            kept += 1
    tt = sorted(r["think_tokens"] for rs in results.values() for r in rs if "think_tokens" in r)
    print(json.dumps({"prompts": len(prompts), "samples": len(jobs), "kept_prompts": kept, "outcomes": dict(stats),
                      "think_tokens_median": tt[len(tt) // 2] if tt else None,
                      "think_tokens_p90": tt[int(0.9 * (len(tt) - 1))] if tt else None,
                      "minutes": round((time.time() - t0) / 60, 1)}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
