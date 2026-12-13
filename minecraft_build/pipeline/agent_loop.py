#!/usr/bin/env python3
"""Pi render-and-fix agent loop for the pipeline (ONE format, ONE renderer).

Runs Pi with the pipeline `render_build` tool (pi_tool.ts -> patch_session.py
-> mcformat/feedback -> render.py) against ANY OpenAI-compatible endpoint:
you give --base-url and --model (and the key via env --api-key-env, never a
file value). Hard caps enforced in the tool hook AND checked here:
  * spend: --cap-usd total over the shared ledger; every request reserves its
    worst case (prices --price-in/--price-out USD per token) before sending.
    Refuses to start a non-local run with cap>0 and no prices.
  * context: --context-tokens estimates prompt tokens per request; over -> stop.
  * renders/requests/max-tokens caps passed to the tool.
Full trace per run in <out>/trace.json + pi_stdout.jsonl + renders.jsonl +
session/ + spend ledger. No API is called unless you point it at a real one.

    # offline proof against the local fake server (free, no network):
    python3 agent_loop.py random --fake --n-traces 2 --out runs/fake-proof
    # one real run (key in env only):
    OPENAI_API_KEY=... python3 agent_loop.py run --base-url https://HOST/v1 --model MODEL_ID \
        --prompt "Build a small stone cottage with a pitched roof" \
        --cap-usd 1.00 --price-in 0.0000003 --price-out 0.0000012 --out runs/one
    # N random traces (houses + other things, never w14/w25):
    python3 agent_loop.py random --n-traces 3 --seed 7 --base-url ... --model ... --out runs/rand
"""
import argparse, importlib.util, json, os, random, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mcformat

COMMON_BLOCKS = ("Any vanilla Minecraft block id (no minecraft: prefix). Common ones: "
                 "oak_planks spruce_planks birch_planks dark_oak_planks jungle_planks acacia_planks "
                 "cobblestone stone stone_bricks bricks sandstone smooth_stone polished_andesite quartz_block "
                 "white_concrete terracotta orange_terracotta white_wool glass glass_pane oak_log spruce_log "
                 "stripped_oak_log oak_leaves spruce_leaves dirt grass_block sand gravel oak_stairs "
                 "spruce_stairs stone_brick_stairs cobblestone_stairs oak_slab spruce_slab smooth_stone_slab "
                 "oak_fence spruce_fence cobblestone_wall oak_door spruce_door oak_trapdoor torch lantern "
                 "bookshelf hay_block chest water lava. Replies use plain fill/set lines.")


def system_prompt():
    return open(os.path.join(HERE, "prompt.md")).read().replace("{BLOCKS}", COMMON_BLOCKS)


def spent(ledger):
    if not ledger or not os.path.exists(ledger):
        return 0.0
    costs, reserves = {}, {}
    for line in open(ledger):
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("kind") == "cost":
            costs[e["id"]] = costs.get(e["id"], 0) + float(e.get("usd") or 0)
        elif e.get("kind") == "reserve":
            reserves[e["id"]] = float(e.get("usd") or 0)
    return sum(costs.values()) + sum(v for k, v in reserves.items() if k not in costs)


def load_by_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def run_one(*, base_url, model, api_key_env, prompt, image, outdir, cap_usd,
            price_in, price_out, max_renders, max_tokens, context_tokens,
            n=32, ledger=None, tag="agent", timeout=900, is_fake=False, textures="mojang"):
    outdir = os.path.abspath(outdir)
    if image:
        image = os.path.abspath(image)
    if ledger:
        ledger = os.path.abspath(ledger)
    os.makedirs(outdir, exist_ok=True)
    ledger = ledger or os.path.join(outdir, "spend.jsonl")
    local = is_fake or base_url.startswith(("http://127.", "http://localhost"))
    if cap_usd > 0 and price_in == 0 and price_out == 0 and not local:
        raise SystemExit("refusing: --cap-usd needs --price-in/--price-out (per-token USD), "
                         "otherwise the cap cannot reserve worst-case cost per request")
    before = spent(ledger)
    if cap_usd > 0 and before >= cap_usd:
        raise SystemExit(f"refusing: already spent ${before:.4f} >= cap ${cap_usd} (ledger {ledger})")
    agentdir = os.path.join(HERE, "runs", "_pi-agent")
    os.makedirs(agentdir, exist_ok=True)
    key_ref = "fake" if local else f"${api_key_env}"
    if not local and not os.environ.get(api_key_env):
        raise SystemExit(f"{api_key_env} is not set in the environment (keys never go in files)")
    ctx_window = max(int(context_tokens), 32000)
    json.dump({"providers": {"endpoint": {
        "baseUrl": base_url, "api": "openai-completions", "apiKey": key_ref,
        "models": [{"id": model, "name": model, "input": ["text", "image"],
                    "contextWindow": ctx_window, "maxTokens": int(max_tokens),
                    "reasoning": False,
                    "cost": {"input": price_in * 1e6, "output": price_out * 1e6,
                             "cacheRead": 0, "cacheWrite": 0}}]}}},
        open(os.path.join(agentdir, "models.json"), "w"), indent=1)
    json.dump({"providers": {}}, open(os.path.join(agentdir, "auth.json"), "w"))
    # hosted endpoints answer 529 "overloaded" at busy times: back off for minutes, not seconds
    json.dump({"retry": {"enabled": True, "maxRetries": 7, "baseDelayMs": 5000}},
              open(os.path.join(agentdir, "settings.json"), "w"))
    sysfile = os.path.join(outdir, "system_prompt.md")
    open(sysfile, "w").write(system_prompt())
    log = os.path.join(outdir, "renders.jsonl")
    if os.path.exists(log):
        os.remove(log)
    if image:
        shutil.copy(image, os.path.join(outdir, "target.png"))
    env = dict(os.environ,
               PI_CODING_AGENT_DIR=agentdir, PI_OFFLINE="1", PI_SKIP_VERSION_CHECK="1",
               PI_TELEMETRY="0", MC_ROOT=HERE, MC_TOOL_ROOT=HERE, MC_RENDER_ROOT=HERE,
               MC_WORKDIR=outdir, MC_LOG=log, MC_VIEWS="front",
               MC_MAX_RENDERS=str(max_renders), MC_MAX_REQUESTS=str(max_renders + 3),
               MC_CONTEXT_TOKENS=str(context_tokens),
               MC_MAX_TOKENS=str(max_tokens), MC_LEDGER=ledger,
               MC_CAP=str(cap_usd), MC_PRICE_IN=str(price_in), MC_PRICE_OUT=str(price_out),
               MC_TAG=tag, MC_IMG_TOKENS="1200", MC_N=str(n), MC_TEXTURES=textures)
    if not local:
        env[api_key_env] = os.environ[api_key_env]
    user = prompt
    cmd = ["pi", "--mode", "json", "--session-dir", os.path.join(outdir, "session"),
           "-ne", "-e", os.path.join(HERE, "pi_tool.ts"), "--tools", "render_build",
           "-nc", "-ns", "-np", "--no-mcp", "--no-themes", "-na",
           "--model", f"endpoint/{model}", "--system-prompt", sysfile]
    if image:
        cmd += ["@target.png"]
    cmd += [user]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=outdir, env=env, capture_output=True, text=True, timeout=timeout)
    open(os.path.join(outdir, "pi_stdout.jsonl"), "w").write(p.stdout)
    open(os.path.join(outdir, "pi_stderr.txt"), "w").write(p.stderr)
    final, turns, errors, tool_calls = "", 0, [], 0
    for line in p.stdout.splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "message_end" and (ev.get("message") or {}).get("role") == "assistant":
            turns += 1
            m = ev["message"]
            if m.get("tool_calls"):
                tool_calls += len(m["tool_calls"])
            tool_calls += sum(1 for c in m.get("content", []) if isinstance(c, dict) and c.get("type") == "toolCall")
            txt = "".join(c.get("text", "") for c in m.get("content", []) if isinstance(c, dict) and c.get("type") == "text")
            if txt.strip():
                final = txt
            if m.get("errorMessage"):
                errors.append(m["errorMessage"])
    renders = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
    final_build, valid, from_render = None, False, False
    try:
        final_build = mcformat.extract(final)
        mcformat.parse(final_build, n=n, strict=True)
        valid = True
    except mcformat.BuildError:
        good = [r for r in renders if r.get("ok") and r.get("build")]
        if good:  # last valid current build the tool validated
            cand = os.path.join(outdir, "current.mcb")
            if os.path.exists(cand):
                final_build = open(cand).read()
                try:
                    mcformat.parse(final_build, n=n, strict=True)
                    valid, from_render = True, True
                except mcformat.BuildError:
                    pass
    if final_build:
        open(os.path.join(outdir, "final.mcb"), "w").write(final_build)
    after = spent(ledger)
    trace = {
        "tag": tag, "model": model, "base_url": base_url, "fake": bool(is_fake),
        "prompt": prompt, "image": os.path.basename(image) if image else None,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(time.time() - t0, 1),
        "pi_exit": p.returncode, "turns": turns, "tool_calls": tool_calls,
        "renders": len(renders), "valid_renders": sum(1 for r in renders if r.get("ok")),
        "errors": errors[:5], "final_valid_strict": valid, "final_from_last_render": from_render,
        "final_blocks": len(mcformat.parse(final_build, n=n)) if (final_build and valid) else 0,
        "cap_usd": cap_usd, "price_in": price_in, "price_out": price_out,
        "spent_before_usd": round(before, 6), "spent_after_usd": round(after, 6),
        "spent_this_run_usd": round(after - before, 6),
        "max_renders": max_renders, "max_tokens": max_tokens, "context_tokens": context_tokens, "n": n,
        "textures": textures,
        "final_text": final,
        "render_log": [{"n": r.get("n"), "mode": r.get("mode"), "ok": r.get("ok")} for r in renders if isinstance(r, dict)],
    }
    json.dump(trace, open(os.path.join(outdir, "trace.json"), "w"), indent=1)
    return trace


def random_requests(count, seed):
    """Random build requests: houses (gen3) + other things (things), via paths.
    Half picture+text (rendered target), half text-only descriptions.
    Never uses seeds >= 900000, never w14/w25."""
    import render as _render  # pipeline renderer (mojang textures by default)
    gen3 = load_by_path(os.path.join(HERE, "..", "synth-probe", "gen3", "gen.py"), "pipe_gen3")
    things = load_by_path(os.path.join(HERE, "..", "synth-probe", "things", "gen.py"), "pipe_things")
    rng = random.Random(seed)
    out = []
    for i in range(count):
        s = rng.randrange(0, 800000)
        picture = rng.random() < 0.5
        if rng.random() < 0.5:
            blocks, spec = gen3.generate(s)
            desc = spec["descriptions"][0]
            kind = f"gen3:{spec.get('building_type', 'house')}"
        else:
            blocks, spec = things.generate(s)
            descs = spec.get("descriptions") or ["Build: " + str(spec.get("kind"))]
            desc = descs[0]
            kind = f"things:{spec.get('kind')}"
        out.append({"index": i, "seed": s, "kind": kind, "description": desc,
                    "blocks": blocks, "picture": picture})
    return out, _render


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "random"):
        sp = sub.add_parser(name)
        sp.add_argument("--out", required=True)
        sp.add_argument("--base-url", default="")
        sp.add_argument("--model", default="fake-model")
        sp.add_argument("--api-key-env", default="OPENAI_API_KEY")
        sp.add_argument("--fake", action="store_true", help="start the local fake server (free, offline)")
        sp.add_argument("--cap-usd", type=float, default=1.0)
        sp.add_argument("--price-in", type=float, default=0.0, help="USD per input token")
        sp.add_argument("--price-out", type=float, default=0.0, help="USD per output token")
        sp.add_argument("--max-renders", type=int, default=4)
        sp.add_argument("--max-tokens", type=int, default=4000)
        sp.add_argument("--context-tokens", type=int, default=100000)
        sp.add_argument("--n", type=int, default=32, help="grid size (NOT the trace count: use --n-traces)")
        sp.add_argument("--timeout", type=int, default=900)
        sp.add_argument("--textures", default="mojang")
        if name == "run":
            sp.add_argument("--prompt", required=True)
            sp.add_argument("--image", default="")
        else:
            sp.add_argument("--n-traces", type=int, default=3)
            sp.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    srv = None
    if a.fake:
        from fake_server import start_fake
        srv, a.base_url = start_fake()
        print(f"fake server at {a.base_url}")
    if not a.base_url:
        ap.error("--base-url required (or --fake)")
    os.makedirs(a.out, exist_ok=True)
    ledger = os.path.join(a.out, "spend.jsonl")
    kw = dict(base_url=a.base_url, model=a.model, api_key_env=a.api_key_env,
              cap_usd=a.cap_usd, price_in=a.price_in, price_out=a.price_out,
              max_renders=a.max_renders, max_tokens=a.max_tokens,
              context_tokens=a.context_tokens, n=a.n, ledger=ledger,
              timeout=a.timeout, is_fake=bool(a.fake), textures=a.textures)
    try:
        if a.cmd == "run":
            tr = run_one(prompt=a.prompt, image=a.image or None,
                         outdir=os.path.join(a.out, "run"), tag="run", **kw)
            print(json.dumps({k: tr[k] for k in ("final_valid_strict", "final_blocks", "renders", "valid_renders", "spent_this_run_usd")}))
        else:
            reqs, _render = random_requests(a.n_traces, a.seed)
            traces = []
            for r in reqs:
                tdir = os.path.join(a.out, f"trace_{r['index']:02d}")
                os.makedirs(tdir, exist_ok=True)
                image = None
                prompt = r["description"]
                if r["picture"]:
                    image = os.path.join(tdir, "target_src.png")
                    img = _render.render(r["blocks"], "front", n=a.n,
                                         size=(640, 480), ss=1, textures=a.textures)
                    img.save(image)
                    prompt = ("Rebuild the structure in this screenshot (front camera). "
                              "Call render_build to see your build and fix differences. "
                              "Description: " + r["description"])
                else:
                    prompt = ("Build this structure, then call render_build to check it and fix "
                              "differences before your final answer: " + r["description"])
                tr = run_one(prompt=prompt, image=image, outdir=tdir,
                             tag=f"random{r['index']}", **kw)
                tr.update(request_seed=r["seed"], request_kind=r["kind"], picture=r["picture"])
                json.dump(tr, open(os.path.join(tdir, "trace.json"), "w"), indent=1)
                traces.append(tr)
                print(f"trace {r['index']} kind={r['kind']} picture={r['picture']} "
                      f"valid={tr['final_valid_strict']} blocks={tr['final_blocks']} "
                      f"renders={tr['valid_renders']}/{tr['renders']} spent=${tr['spent_this_run_usd']:.4f} exit={tr['pi_exit']}")
            json.dump(traces, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
            print(f"total spent (ledger): ${spent(ledger):.4f} of cap ${a.cap_usd}")
    finally:
        if srv:
            srv.shutdown()


if __name__ == "__main__":
    main()
