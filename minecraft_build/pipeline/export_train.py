#!/usr/bin/env python3
"""dataset.jsonl (+ renders/) -> Halo SFT training export + HuggingFace Dataset Card.

Two output formats (--format):
  * jsonl (default): one self-contained `train.jsonl`: `{"type": "image"}`
    placeholders in `messages` and an `images` column of base64 data URIs,
    paired by order (Halo config `images_field: images`). An images column is
    what makes Halo 1.3.0 route the run to its VLM path for every row order.
  * parquet: sharded `data/train-00000-of-NNNNN.parquet` (~200 MB shards) with
    native HF `Sequence(Image())` binary PNG bytes in an `images` column and
    `{"type": "image"}` placeholders in `messages`. Smaller (~25% less than
    base64 JSONL), renders images natively in the HuggingFace Dataset Viewer,
    avoids PyArrow's 2.14 GB 32-bit string offset limit, and loads directly in
    Halo SFT via `dataset: [<user>/<repo>]` or local `.parquet` path(s).

In both formats:
  * `messages` is stored as a JSON string by default (Halo parses JSON-string
    conversations cleanly and avoids Arrow struct clashes between str and list
    `content` values).
  * `meta` provenance is written to `meta/meta.jsonl` (or `meta.jsonl` for
    jsonl mode, outside the Parquet `data/` split so `load_dataset` never mixes
    schemas).
  * A HuggingFace-ready Dataset Card (`README.md`) with YAML `configs:` pinning
    only the training split, White Circle Halo Competition notice, full
    attribution/licences/versions, Mojang disclaimer, and contamination summary
    is written alongside the export.

Checks every row: image parts == images, assistant answer is canonical fill/set
in one mcb block that parses strictly, reasoning_effort == "none", no
reasoning_content keys, token count <= --max-tokens.

    python3 export_train.py data_full_v3 --out data_full_v3/train --format parquet
    python3 export_train.py data_full_v2 --out data_full_v2/train --format jsonl
"""
import argparse, base64, collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mcformat


def _write_dataset_card(out_dir, fmt, data_files_glob, rep, meta_rows, src_report):
    by_src = collections.defaultdict(list)
    for m in meta_rows:
        by_src[m.get("source", "unknown")].append(m)
    mod_counts = collections.Counter(m.get("modality", "unknown") for m in meta_rows)
    n_pointer = src_report.get("pointer_rows_in_publishable", 0)
    pool = src_report.get("heldout_pool", {})

    lines = [
        "---",
        "license: other",
        "license_name: mixed-third-party-and-apache-2.0",
        "task_categories:",
        "- image-to-text",
        "- text-generation",
        "tags:",
        "- white-circle-halo-competition",
        "- ft-inkling",
        "- minecraft",
        "- voxel",
        "- 3d",
        "configs:",
        "- config_name: default",
        "  data_files:",
        "  - split: train",
        f"    path: {data_files_glob}",
        "---",
        "",
        "# Minecraft Build SFT Dataset (White Circle Halo Competition — `ft-inkling`)",
        "",
        "This dataset was created for the **White Circle Halo Competition** (`ft-inkling` track,",
        "post-training `thinkingmachines/Inkling-2-Mini` to turn screenshots and/or text",
        "descriptions into 32x32x32 Minecraft builds in canonical `mcb` `fill`/`set` format).",
        "",
        "> **Disclaimer:** NOT AN OFFICIAL MINECRAFT PRODUCT. NOT APPROVED BY OR ASSOCIATED",
        "> WITH MOJANG OR MICROSOFT.",
        "",
        "## Summary",
        "",
        f"- **Rows:** {rep['rows']:,} ({rep['rows_with_images']:,} with image(s), "
        f"{rep['rows'] - rep['rows_with_images']:,} text-only)",
        f"- **Modalities:** picture+text {mod_counts.get('picture_text', 0):,}, "
        f"text-only {mod_counts.get('text_only', 0):,}, "
        f"picture-minimal {mod_counts.get('picture_minimal', 0):,}, "
        f"design (loose text request) {mod_counts.get('design', 0):,}",
        f"- **Token length (real Inkling-2-Mini tokenizer + 40px image patches):** "
        f"max {rep['max_tokens_seen']:,} (limit {rep['max_tokens_allowed']:,})",
        f"- **Export format:** `{fmt}` (`{data_files_glob}`)",
        "- **Reasoning effort:** every row sets `reasoning_effort = \"none\"` with no `reasoning_content`.",
        "- **Answer validity:** 100% strictly parsed, canonical `fill`/`set` inside one ```` ```mcb ```` block.",
        "",
        "## How the rows were made",
        "",
        "- **Real builds** (VoxHouse3D, mod structures, public schematics) are rendered with the vanilla game textures and",
        "  described from measured facts (size, main blocks, doors, windows). A junk filter (`pipeline/quality.py`, rules from",
        "  common building guides) drops flat slabs, terrain piles, rails, 1-block-thick pixel art and floating fragments,",
        "  and gives plain boxes / roofless pens fewer rows.",
        "- **Generated builds** come from our own rule-based generators (`synth-probe/gen3` houses, `synth-probe/things`:",
        "  walls, trees, bridges, statues, wells, fountains, towers, boats, windmills, lighthouses, gazebos, gatehouses,",
        "  greenhouses, ships and more). The generator code was written with AI coding assistants; no model output is a",
        "  training answer.",
        "- **Design rows** pair a loose request built from the generator's own choices (\"Build me a cosy two-storey",
        "  medieval house with a stone brick stairs roof.\") with that build; every stated fact is checked against the blocks.",
        f"- **Reworded descriptions:** {sum(1 for m in meta_rows if m.get('reworded')):,} rows carry a description rewritten by",
        "  `zai-org/GLM-5.3-Flash` (MIT weights, via Nebius Token Factory) for natural, varied wording. Each rewrite was",
        "  checked by script against the build (numbers, block names, negatives, roof shape, kind) and the original text is",
        "  kept in `meta.orig_text`. Only the request wording is model-written; answers are always exact builds.",
        "",
        "## Contamination Screening & Held-Out Split",
        "",
        "- **Held-out eval worlds:** VoxHouse3D worlds `w14` and `w25` are NEVER included in training.",
        f"- **Held-out pool screened against:** {pool.get('files_total', 281)} files "
        f"({pool.get('distinct_fitting_builds', 225)} distinct fitting builds).",
        "- **Screening rules (all sources):** exact typed match under all 8 rotations/mirrors; "
        "occupancy IoU >= 0.9 at equal dimensions; translation-aware FFT occupancy IoU >= 0.8 "
        "under all 8 rotations/mirrors for similar-size builds.",
        "- **Hard blocklist:** Structory / Stardust Labs is hard-blocked in all forms (licence forbids AI training).",
        "",
        "## Sources, Licences, and Attribution",
        "",
        "Our own pipeline, generators, scripts, and original synthetic rows are **Apache-2.0**.",
        "Third-party builds remain under their respective licences below (recorded per row in `meta.jsonl`).",
        "VoxHouse3D per-world builder credits are listed in VoxHouse3D's",
        "[ATTRIBUTION.md](https://huggingface.co/datasets/jenkai-lin/VoxHouse3D/blob/main/ATTRIBUTION.md).",
        "",
        "| Source | Rows | Licence | Version / Commit | Licence / Source URL |",
        "|---|---:|---|---|---|",
    ]
    for src in sorted(by_src):
        metas = by_src[src]
        lics = sorted({m.get("licence", "") or "-" for m in metas})
        vers = sorted({m.get("version_or_commit", "") or "-" for m in metas})
        urls = sorted({m.get("licence_url", "") for m in metas if m.get("licence_url")})
        ver_str = vers[0] if len(vers) == 1 else f"{vers[0]} (+{len(vers)-1} more)"
        url_str = urls[0] if urls else "-"
        lines.append(f"| {src} | {len(metas):,} | {', '.join(lics)} | `{ver_str}` | {url_str} |")
    if n_pointer:
        ptr_line = f"Pointer rows requiring external rebuild: **{n_pointer}** (see `REBUILD.md` and `pipeline/rebuild_pointers.py`)."
    else:
        ptr_line = "Pointer rows requiring external rebuild: **0** (all rows are self-contained; see `pipeline/rebuild_pointers.py` for pointer-row rebuild support)."
    lines += [
        "",
        ptr_line,
        "",
        "## Rebuilding",
        "",
        "See `pipeline/README.md` in the submission repository for exact asset fetch (`mc-probe/fetch_assets.py --all`),",
        "dataset generation (`pipeline/make_dataset.py`), and training export (`pipeline/export_train.py`) commands.",
        "",
    ]
    with open(os.path.join(out_dir, "README.md"), "w") as f:
        f.write("\n".join(lines))


def _parquet_schema():
    import pyarrow as pa
    img_struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    hf_meta = {
        "info": {
            "features": {
                "messages": {"dtype": "string", "_type": "Value"},
                "images": {"feature": {"_type": "Image"}, "_type": "Sequence"},
                "reasoning_effort": {"dtype": "string", "_type": "Value"},
            }
        }
    }
    return pa.schema(
        [
            ("messages", pa.large_string()),
            ("images", pa.list_(img_struct)),
            ("reasoning_effort", pa.string()),
        ],
        metadata={b"huggingface": json.dumps(hf_meta).encode()},
    )


def _flush_parquet_shard(data_dir, idx, buf, schema):
    import pyarrow as pa
    import pyarrow.parquet as pq
    fname = f"train-{idx:05d}.tmp.parquet"
    fpath = os.path.join(data_dir, fname)
    tbl = pa.Table.from_pylist(buf, schema=schema)
    pq.write_table(tbl, fpath, compression="zstd")
    return fpath


def _finalize_parquet_shards(tmp_paths, data_dir):
    total = max(1, len(tmp_paths))
    written = []
    for i, tmp in enumerate(tmp_paths):
        fname = f"train-{i:05d}-of-{total:05d}.parquet"
        dst = os.path.join(data_dir, fname)
        os.replace(tmp, dst)
        written.append(f"data/{fname}")
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--format", choices=("jsonl", "parquet"), default="jsonl",
                    help="jsonl = self-contained data-URI train.jsonl; parquet = sharded HF Sequence(Image()) Parquet")
    ap.add_argument("--shard-mb", type=int, default=200,
                    help="target shard size in MB for --format parquet (0 = single parquet file)")
    ap.add_argument("--max-tokens", type=int, default=7000)
    ap.add_argument("--messages-as-list", action="store_true",
                    help="jsonl only: write messages as a JSON list instead of a JSON string (Halo reads both)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    src = os.path.join(a.dataset_dir, "dataset.jsonl")
    src_report = {}
    rep_path = os.path.join(a.dataset_dir, "report.json")
    if os.path.exists(rep_path):
        with open(rep_path) as rf:
            src_report = json.load(rf)

    n = n_img_rows = 0
    max_tok = 0
    meta_rows = []
    pq_buf = []
    pq_bytes = 0
    pq_tmp_paths = []
    pq_schema = _parquet_schema() if a.format == "parquet" else None
    pq_data_dir = os.path.join(a.out, "data")
    if a.format == "parquet":
        os.makedirs(pq_data_dir, exist_ok=True)
    shard_limit = a.shard_mb * 1024 * 1024
    meta_dir = os.path.join(a.out, "meta") if a.format == "parquet" else a.out
    os.makedirs(meta_dir, exist_ok=True)
    meta_path = os.path.join(meta_dir, "meta.jsonl")
    tf = open(os.path.join(a.out, "train.jsonl"), "w") if a.format == "jsonl" else None
    try:
        with open(src) as f, open(meta_path, "w") as mf:
            for line in f:
                r = json.loads(line)
                msgs = r["messages"]
                assert [m["role"] for m in msgs] == ["system", "user", "assistant"], msgs
                assert r.get("reasoning_effort") == "none"
                assert not any("reasoning_content" in m for m in msgs)
                ans = msgs[2]["content"]
                assert ans.startswith("```mcb\n") and ans.endswith("```"), ans[:40]
                inner = mcformat.extract(ans)
                assert mcformat.is_canonical(inner)
                mcformat.parse(inner, n=32, strict=True)
                parts = msgs[1]["content"]
                img_parts = [p for p in parts if p.get("type") == "image"]
                assert len(img_parts) == len(r["images"]), (len(img_parts), r["images"])
                tok = r["meta"].get("tokens", 0)
                assert tok <= a.max_tokens, tok
                max_tok = max(max_tok, tok)

                if a.format == "jsonl":
                    # {"type": "image"} placeholders + an `images` column of data URIs, paired by order
                    # (config images_field: images). Halo 1.3.0 decides "image run" from an images column, or else
                    # from the FIRST row's messages only, so images embedded in messages could land a run on the
                    # text pipeline whenever a text-only row came first (seen in the Modal smoke test).
                    uris = []
                    for rel in r["images"]:
                        with open(os.path.join(a.dataset_dir, rel), "rb") as im:
                            uris.append("data:image/png;base64," + base64.b64encode(im.read()).decode())
                    clean_parts = [{"type": "image"} if p.get("type") == "image" else p for p in parts]
                    out_msgs = [msgs[0], {"role": "user", "content": clean_parts}, msgs[2]]
                    msg_field = out_msgs if a.messages_as_list else json.dumps(out_msgs)  # JSON string: no Arrow clash
                    tf.write(json.dumps({"messages": msg_field, "images": uris, "reasoning_effort": "none"}) + "\n")
                else:
                    # Parquet: keep {"type": "image"} placeholders + native Image bytes column
                    img_structs = []
                    for rel in r["images"]:
                        with open(os.path.join(a.dataset_dir, rel), "rb") as im:
                            img_structs.append({"bytes": im.read(), "path": os.path.basename(rel)})
                    clean_parts = [{"type": "image"} if p.get("type") == "image" else p for p in parts]
                    out_msgs = [msgs[0], {"role": "user", "content": clean_parts}, msgs[2]]
                    rec = {
                        "messages": json.dumps(out_msgs),
                        "images": img_structs,
                        "reasoning_effort": "none",
                    }
                    sz = len(rec["messages"]) + sum(len(im["bytes"]) for im in img_structs)
                    if pq_buf and shard_limit > 0 and pq_bytes + sz > shard_limit:
                        pq_tmp_paths.append(_flush_parquet_shard(pq_data_dir, len(pq_tmp_paths), pq_buf, pq_schema))
                        pq_buf = []
                        pq_bytes = 0
                    pq_buf.append(rec)
                    pq_bytes += sz

                mf.write(json.dumps({"row": n, "images": r["images"], "meta": r["meta"]}) + "\n")
                meta_rows.append(r["meta"])
                n += 1
                n_img_rows += bool(r["images"])
    finally:
        if tf is not None:
            tf.close()

    shards = []
    if a.format == "parquet":
        if pq_buf:
            pq_tmp_paths.append(_flush_parquet_shard(pq_data_dir, len(pq_tmp_paths), pq_buf, pq_schema))
        shards = _finalize_parquet_shards(pq_tmp_paths, pq_data_dir)
        data_glob = "data/train-*.parquet"
    else:
        data_glob = "train.jsonl"

    rep = {"format": a.format, "rows": n, "rows_with_images": n_img_rows,
           "max_tokens_seen": max_tok, "max_tokens_allowed": a.max_tokens}
    if shards:
        rep["parquet_shards"] = shards
    rep_out = os.path.join(meta_dir, "export_report.json")
    with open(rep_out, "w") as f:
        json.dump(rep, f, indent=1)
    if a.format == "jsonl":
        pass  # meta_dir == a.out, already wrote a.out/export_report.json
    _write_dataset_card(a.out, a.format, data_glob, rep, meta_rows, src_report)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
