"""Offline unit tests for the pipeline. Run: python3 -m unittest discover -s tests"""
import json, os, sys, tempfile, unittest, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import mcformat
import procedural
import patch_session
import feedback
import heldout
import modsources as MS


HOUSE = {(x, y, z): "oak_planks" for x in range(4) for y in range(3) for z in range(3)
         if x in (0, 3) or z in (0, 2) or y == 0}
HOUSE[(1, 1, 0)] = "oak_door:front"
HOUSE[(1, 2, 0)] = "oak_door:front"


class TestFormat(unittest.TestCase):
    def test_canonical_roundtrip_fill_set_only(self):
        text = mcformat.encode(HOUSE, n=32)
        self.assertTrue(mcformat.is_canonical(text), text)
        for line in text.splitlines():
            kw = line.split()[0]
            if kw in mcformat.KEYWORDS:
                self.assertIn(kw, ("fill", "set"))
        self.assertEqual(mcformat.parse(text, n=32, strict=True), HOUSE)

    def test_extended_never_in_canonical_but_parses(self):
        ext = mcformat.encode(HOUSE, n=32, extended=True)
        self.assertEqual(mcformat.parse(ext, n=32), HOUSE)

    def test_tolerant_shorthand_expands_to_fill(self):
        a = mcformat.parse("p oak_planks\nwalls p 0 1 0 3 2 2\nfill p 0 0 0 3 0 2\n", n=32)
        b = mcformat.parse("p oak_planks\nfill p 0 0 0 3 0 2\nfill p 0 1 0 3 2 0\nfill p 0 1 2 3 2 2\n"
                           "fill p 0 1 1 0 2 1\nfill p 3 1 1 3 2 1\n", n=32)
        self.assertEqual(a, b)

    def test_strict_rejects_unknown_block(self):
        with self.assertRaises(mcformat.BuildError):
            mcformat.parse("p mithril_block\nfill p 0 0 0 1 1 1\n", n=32, strict=True)

    def test_hashes_rotation_invariant(self):
        rot = mcformat._transformed(HOUSE, 1, False, False)
        self.assertTrue(mcformat.canonical_hashes(HOUSE) & mcformat.canonical_hashes(rot))


class TestPatchSession(unittest.TestCase):
    def test_init_patch_undo(self):
        with tempfile.TemporaryDirectory() as d:
            s = patch_session.Session(d, n=32)
            out = s.apply_text(mcformat.encode(HOUSE, n=32), snapshot=False)
            self.assertTrue(out["ok"], out)
            out = s.apply_patch("set oak_planks 1 1 1")  # inline block name (palette sym may not be 'p')
            self.assertTrue(out["ok"], out)
            blocks, _ = mcformat.parse_with_warnings(open(os.path.join(d, "current.mcb")).read(), n=32)
            self.assertEqual(blocks[(1, 1, 1)], "oak_planks")
            out = s.undo()
            self.assertTrue(out["ok"], out)
            blocks, _ = mcformat.parse_with_warnings(open(os.path.join(d, "current.mcb")).read(), n=32)
            self.assertNotIn((1, 1, 1), blocks)

    def test_bad_patch_changes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            s = patch_session.Session(d, n=32)
            s.apply_text(mcformat.encode(HOUSE, n=32), snapshot=False)
            before = open(os.path.join(d, "current.mcb")).read()
            out = s.apply_patch("fill p 0 0 0 3 3")
            self.assertFalse(out["ok"])
            self.assertEqual(open(os.path.join(d, "current.mcb")).read(), before)

    def test_feedback_floating(self):
        info, text = feedback.analyze({(0, 0, 0): "stone", (3, 5, 3): "stone"})
        self.assertEqual(info["floating_blocks"], 1)
        self.assertIn("FLOATING", text)


class TestTextures(unittest.TestCase):
    def mean(self, name):
        import numpy as np
        a = np.asarray(procedural.generate(name).convert("RGBA"), np.float32)
        m = a[..., 3] > 16
        return a[..., :3][m].mean(axis=0), float(m.mean())

    def test_quartz_is_offwhite_not_pink(self):
        for n in ("quartz_block_side", "quartz_block_top"):
            rgb, _frac = self.mean(n)
            self.assertGreater(rgb.mean(), 190, (n, rgb))
            self.assertLess(abs(rgb[0] - rgb[2]), 45, (n, rgb))  # not pink/green saturated

    def test_stones_are_neutral_grey_brown(self):
        for n in ("stone_bricks", "cobblestone", "andesite", "deepslate"):
            rgb, _ = self.mean(n)
            self.assertLess(max(rgb) - min(rgb), 45, (n, rgb))

    def test_flames_have_alpha_shape(self):
        for n in ("fire_0", "soul_fire_0", "campfire_fire", "soul_campfire_fire"):
            import numpy as np
            a = np.asarray(procedural.generate(n).convert("RGBA"), np.float32)
            frac = float((a[..., 3] > 16).mean())
            self.assertTrue(0.15 < frac < 0.85, (n, frac))  # transparent gaps, not a solid box

    def test_flame_colours(self):
        r, _ = self.mean("fire_0")
        self.assertGreater(r[0], r[2] + 60)  # orange: red >> blue
        s, _ = self.mean("soul_fire_0")
        self.assertGreater(s[1], s[0] + 60)  # cyan/blue: green >> red

    def test_campfire_log_is_brown(self):
        rgb, _ = self.mean("campfire_log")
        self.assertGreater(rgb[0] - rgb[2], 25, rgb)  # warm brown, not grey


class TestRendererFire(unittest.TestCase):
    def test_campfire_lit_and_fire_parts(self):
        import render
        blocks = {(0, 0, 0): "campfire", (2, 0, 0): "soul_campfire",
                  (4, 0, 0): "fire", (6, 0, 0): "soul_fire"}
        for pos, expect in (((0, 0, 0), "campfire"), ((2, 0, 0), "soul_campfire"),
                            ((4, 0, 0), "fire_floor0"), ((6, 0, 0), "soul_fire_floor0")):
            f, props = render.state_props(blocks, pos, 16)
            models = [m.get("model", "") for m in render.pick_models(f, props, pos)]
            self.assertTrue(any(expect in m for m in models), (pos, models))
            self.assertFalse(any(m.endswith("campfire_off") for m in models), models)


class TestFakeServer(unittest.TestCase):
    def test_chat_roundtrip(self):
        from fake_server import start_fake
        srv, url = start_fake()
        try:
            body = {"model": "fake-model", "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 100}
            req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            resp = json.load(urllib.request.urlopen(req, timeout=10))
            text = resp["choices"][0]["message"]["content"]
            pred = mcformat.parse(mcformat.extract(text), n=32, strict=True)
            self.assertGreater(len(pred), 50)
        finally:
            srv.shutdown()


class TestHeldoutPool(unittest.TestCase):
    def test_pool_is_225_distinct_w14_w25_only(self):
        stats = heldout.pool_stats()
        self.assertEqual(stats["files_total"], 281)
        self.assertEqual(stats["distinct_fitting_builds"], 225)
        self.assertTrue(stats["can_supply_200_distinct_builds"])
        for e in heldout.load_pool():
            self.assertIn(e["world"], ("w14", "w25"))
            self.assertLessEqual(max(e["dims"]), 32)

    def test_plan_one_item_per_build_half_picture_half_text(self):
        p1 = heldout.plan_items(seed=0)
        self.assertEqual(p1, heldout.plan_items(seed=0))
        self.assertEqual(len(p1), 218)  # 225 pool builds minus 7 whose answer exceeds the output budget
        self.assertEqual(len({p["id"] for p in p1}), 218)  # every item a distinct build
        n_pic = sum(1 for p in p1 if p["kind"] == "picture")
        self.assertEqual((n_pic, len(p1) - n_pic), (109, 109))
        for p in p1:  # hand-written descriptions are always used as text items
            if p["id"] in heldout.voxbuilds.TEXT_TESTS:
                self.assertEqual(p["kind"], "text")
        p200 = heldout.plan_items(seed=0, count=200)
        self.assertEqual(sum(1 for p in p200 if p["kind"] == "text"), 100)
        self.assertNotEqual(p1, heldout.plan_items(seed=7))

    def test_text_props_name_only_described_materials(self):
        import random
        for e in heldout.load_pool()[:40]:
            desc, props = heldout.text_desc_for(e, random.Random(0))
            for m in props["materials"]:
                if e["id"] not in heldout.voxbuilds.TEXT_TESTS:
                    self.assertIn(m.replace("_", " "), desc.lower(), (desc, props))

    def test_other_structure_not_called_house(self):
        import random
        cls = heldout.vox_classes()
        e = next(e for e in heldout.load_pool() if cls.get(e["pid"]) == "other_structure")
        for d in heldout.describe_vox(e["blocks"], random.Random(0), "other_structure"):
            self.assertNotIn("house", d.lower()); self.assertNotIn("roof", d.lower())

    def test_fresh_plan_differs_by_seed(self):
        self.assertNotEqual(heldout.fresh_plan(1, 10), heldout.fresh_plan(2, 10))
        for p in heldout.fresh_plan(3, 20):
            self.assertIn(p["world"], ("w14", "w25"))

    def test_screening_catches_shifted_material_swapped_near_copy(self):
        e = next(e for e in heldout.load_pool() if len(e["blocks"]) > 150)
        b = {(x + 1, y, z): "stone" for (x, y, z) in e["blocks"]}  # new material, shifted
        for k in list(b)[:len(b) // 20]:  # and 5% of blocks removed
            b.pop(k)
        self.assertTrue(heldout.check_not_heldout(b))

    def test_screening_catches_pool_build_and_rotation(self):
        e = heldout.load_pool()[0]
        self.assertTrue(heldout.check_not_heldout(e["blocks"]))
        rot = mcformat._transformed(e["blocks"], 1, True, False)
        self.assertTrue(heldout.check_not_heldout(rot))
        self.assertFalse(heldout.check_not_heldout({(0, 0, 0): "stone", (1, 0, 0): "stone"}))

    def test_estimate_shape(self):
        items = [{"target": HOUSE, "kind": "picture", "desc": None},
                 {"target": HOUSE, "kind": "text", "desc": "a house"}]
        est = heldout.estimate_run(items, n_models=2, seeds=(0,))
        self.assertEqual(est["generations"], 4)
        self.assertIn("300", est["seconds_at_decode_rates"])


class TestModSources(unittest.TestCase):
    def house(self):
        b = {}
        for x in range(6):
            for z in range(6):
                b[(x, 0, z)] = "oak_planks"
                if x in (0, 5) or z in (0, 5):
                    for y in (1, 2, 3):
                        b[(x, y, z)] = "oak_planks"
        b[(2, 1, 0)] = "oak_door:front"; b[(2, 2, 0)] = "oak_door:front"
        b[(3, 2, 0)] = "glass_pane"
        for x in range(6):
            b[(x, 4, 0)] = "oak_stairs:front"; b[(x, 4, 5)] = "oak_stairs:back"
        b[(1, 1, 1)] = "jigsaw"
        return b

    def test_marker_blocks_stripped(self):
        row = {"blocks": {f"{x},{y},{z}": s for (x, y, z), s in self.house().items()}}
        b = MS.blocks_from_row(row)
        self.assertNotIn("jigsaw", {mcformat.base(s) for s in b.values()})

    def test_whole_house_kept_flat_street_rejected(self):
        ok, why, _m = MS.whole_building(MS.strip_markers(self.house()), "houses/cottage.nbt", True)
        self.assertTrue(ok, why)
        flat = {(x, 0, z): "cobblestone" for x in range(20) for z in range(3)}
        ok, why, _m = MS.whole_building(flat, "streets/corner.nbt", True)
        self.assertFalse(ok)
        ok, why, _m = MS.whole_building(MS.strip_markers(self.house()), "village/room/room_1.nbt", True)
        self.assertFalse(ok)

    def test_descriptions_are_factual(self):
        b = MS.strip_markers(self.house())
        for d in MS.factual_descriptions(b):
            self.assertTrue("6 blocks wide" in d or "6 by 6" in d or "about 6 wide" in d, d)
            self.assertTrue("5 tall" in d or "5 blocks high" in d or "5 blocks tall" in d, d)

    def test_extra_pool_missing_dir_and_pointer_fields(self):
        self.assertEqual(MS.load_extra_pool("/nonexistent-extra-dir-xyz"), [])
        with tempfile.TemporaryDirectory() as d:
            b = MS.strip_markers(self.house())
            row = {"source": "ptr-source", "version_or_commit": "v1",
                   "licence": "Custom", "licence_url": "https://example.invalid/lic",
                   "original_path": "x/cottage.nbt", "download_url": "https://example.invalid/src",
                   "republish": "pointer",
                   "blocks": {f"{x},{y},{z}": s for (x, y, z), s in b.items()}}
            open(os.path.join(d, "ptr-source.jsonl"), "w").write(json.dumps(row) + "\n")
            pool = MS.load_extra_pool(d)
            self.assertEqual(len(pool), 1)
            self.assertEqual(pool[0]["republish"], "pointer")
            self.assertEqual(MS.load_extra_pool(d, excluded_sources=["ptr-source"]), [])
            # sha round-trip used by pointer rows / rebuild_pointers
            self.assertEqual(MS.sha256_build(b), MS.sha256_build(MS.blocks_from_row(row)))

    def test_structory_hard_blocked(self):
        self.assertTrue(MS.hard_blocked("structory"))
        self.assertTrue(MS.hard_blocked("x", "Stardust Labs custom licence"))
        self.assertFalse(MS.hard_blocked("shrines", "MPL-2.0"))
        with tempfile.TemporaryDirectory() as d:
            b = MS.strip_markers(self.house())
            row = {"source": "structory", "version_or_commit": "v1",
                   "licence": "Stardust Labs custom", "licence_url": "https://x",
                   "original_path": "data/structory/x.nbt", "download_url": "https://dl",
                   "republish": "pointer",
                   "blocks": {f"{x},{y},{z}": s for (x, y, z), s in b.items()}}
            open(os.path.join(d, "structory.jsonl"), "w").write(json.dumps(row) + "\n")
            self.assertEqual(MS.load_extra_pool(d), [])

    def test_publishable_pointer_drops_build_data(self):
        import make_dataset as MD
        full = {"messages": [{"role": "assistant", "content": "```mcb\n...secret..."}],
                "images": ["renders/x.png"], "reasoning_effort": "none",
                "meta": {"source": "ptr-source", "republish": "pointer",
                         "licence": "Custom", "licence_url": "https://x",
                         "version_or_commit": "v1", "original_path": "x.nbt",
                         "download_url": "https://dl", "pack": "ptr-source",
                         "build_id": "extra:ptr-source:x.nbt", "sha256": "abc123",
                         "kind": "k", "modality": "text_only", "seed": 0}}
        pub = MD.make_publishable_row(full)
        self.assertTrue(pub["pointer"])
        self.assertNotIn("messages", pub)
        self.assertEqual(pub["sha256"], "abc123")
        other = {"messages": [], "meta": {"republish": "yes"}}
        self.assertIs(MD.make_publishable_row(other), other)

    def test_exclude_and_mix_parsing(self):
        import make_dataset as MD
        srcs, packs, _t = MD.resolve_exclusions("mods,qraftyfied,extra", "bloxy")
        self.assertIn("mods", srcs)
        self.assertIn("qraftyfied", packs)
        self.assertIn("bloxys-structures", packs)
        counts = MD.plan_counts({"vox": 32, "mods": 20, "extra": 6, "gen3": 12}, 100,
                                {"vox", "mods", "gen3"})
        self.assertEqual(sum(counts.values()), 100)
        self.assertNotIn("extra", counts)



class TestReviewFixes(unittest.TestCase):
    """Fixes from the 2026-12-09 review (OPUS_REVIEW.md)."""

    def test_legacy_decoding(self):
        import voxload
        self.assertEqual(voxload.legacy_to_modern(53, 2), "minecraft:oak_stairs[facing=south,half=bottom]")
        self.assertEqual(voxload.legacy_to_modern(53, 7), "minecraft:oak_stairs[facing=north,half=top]")
        self.assertEqual(voxload.legacy_to_modern(35, 14), "minecraft:red_wool")
        self.assertEqual(voxload.legacy_to_modern(17, 5), "minecraft:spruce_log[axis=x]")
        self.assertEqual(voxload.legacy_to_modern(44, 13), "minecraft:stone_brick_slab[type=top]")
        self.assertEqual(voxload.legacy_to_modern(50, 5), "minecraft:torch")
        self.assertIsNone(voxload.legacy_to_modern(64, 8))  # upper door half: resolved from below

    def test_legacy_file_loads_nonempty_modern_unchanged(self):
        import glob, numpy as np, voxload
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mc-probe"))
        import builds
        files = sorted(glob.glob(os.path.join(os.path.dirname(HERE), "mc-probe", ".voxhouse", "geometry", "VH3D-w0[13]-*.npz")))[:20]
        if not files:
            self.skipTest("VoxHouse3D not present")
        legacy = [f for f in files if voxload.is_legacy(np.load(f)["vocab"])]
        self.assertTrue(legacy)
        b, info = voxload.load_vox(os.path.basename(legacy[0])[:-4])
        self.assertTrue(info["legacy"]); self.assertGreater(len(b), 30)
        doors = [s for s in b.values() if mcformat.kind(s) == "door"]
        self.assertTrue(all(":" in s for s in doors), doors)  # both halves carry a facing
        modern = sorted(glob.glob(os.path.join(os.path.dirname(HERE), "mc-probe", ".voxhouse", "geometry", "VH3D-w14-*.npz")))[0]
        pid = os.path.basename(modern)[:-4]
        self.assertEqual(voxload.load_vox(pid)[0], builds.load_vox(pid)[0])

    def test_drill_descriptions_match_builds(self):
        import make_dataset as M
        for seed in range(300):
            b, desc, kind = M.drill(seed)
            xs, ys, zs = zip(*b)
            if kind == "drill:stairs":  # rises toward the back: height grows with z
                self.assertIn("toward the back", desc)
                self.assertEqual(max(ys), max(zs))
                self.assertEqual(len(set(xs)), int(desc.split(" block")[0].split(", ")[-1]))
            if kind == "drill:window_wall":
                n = int(desc.split(" with ")[1].split()[0])
                glass = {(x, z) for (x, y, z), s in b.items() if s == "glass_pane"}
                comps = len({x for x, z in glass if (x - 1, z) not in glass})
                self.assertEqual(comps, n)
            mcformat.parse(mcformat.encode(b, n=32), n=32, strict=True)

    def test_lesson_description_order(self):
        import make_dataset as M, random
        b, desc, _ = M.lessons_batch(random.Random(1), 1)[0]
        front = desc.split("Front row: ")[1].split(".")[0].split(", ")
        names = [b[(x, 1, 0)].split(":")[0].replace("_", " ") for x in range(4)]
        self.assertEqual(front, names)

    def test_token_counter(self):
        import tokcount
        msgs = [{"role": "system", "content": "s"},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "build"}]},
                {"role": "assistant", "content": "```mcb\ns stone\nfill s 0 0 0 31 31 31\n```"}]
        n = tokcount.count(msgs, [(640, 480)])
        self.assertGreaterEqual(n, 192 + 10)  # 16x12 image patches + text
        self.assertEqual(tokcount.image_tokens(640, 480), 192)


class TestGeminiReviewFixes(unittest.TestCase):
    """Fixes from the 2026-12-09 Gemini review (GEMINI_REVIEW.md)."""

    def test_eval_invalid_scores_zero_not_none(self):
        import eval as ev
        props = {"size": (4, 3, 3), "materials": {"oak_planks": 5}, "doors": 1, "windows": 0}
        pic_inv = ev.score_one(HOUSE, None, None, None)
        txt_inv = ev.score_one(HOUSE, None, None, props)
        self.assertEqual(pic_inv["shape_iou_shift_le2"], 0.0)
        self.assertIsNone(pic_inv["text_props"])
        self.assertEqual(txt_inv["shape_iou_shift_le2"], 0.0)
        self.assertEqual(txt_inv["text_props"], 0.0)

    def test_score_exact_shift_le2(self):
        # Target at x=0..1, pred identical shifted by +1 on x (shift <= 2 -> IoU 1.0)
        t = {(x, 0, 0): "stone" for x in range(4)}
        p = {(x + 1, 0, 0): "stone" for x in range(4)}
        sc = mcformat.score(t, p, n=16)
        self.assertAlmostEqual(sc["iou_shift_le2"], 1.0, places=5)
        # Pred shifted by +5 on x: global best IoU is 1.0, shift<=2 best IoU is 1/7 (at shift +2)
        p5 = {(x + 5, 0, 0): "stone" for x in range(4)}
        sc5 = mcformat.score(t, p5, n=16)
        self.assertAlmostEqual(sc5["iou"], 1.0, places=5)
        self.assertAlmostEqual(sc5["iou_shift_le2"], 1.0 / 7.0, places=5)

    def test_derive_props_never_contradicts_auto_describe(self):
        import random
        pool = {e["id"]: e for e in heldout.load_pool()}
        rng = random.Random(0)
        for p in heldout.plan_items(seed=0):
            if p["kind"] != "text" or p["id"] in heldout.voxbuilds.TEXT_TESTS:
                continue
            desc, props = heldout.text_desc_for(pool[p["entry_id"]], rng)
            if props.get("roof") == "flat":
                self.assertIn("flat", desc.lower(), (p["id"], desc, props))
            self.assertNotEqual(props.get("roof"), "pitched", (p["id"], desc, props))

    def test_things_descriptions_clean_and_verified(self):
        import importlib.util, re
        import make_dataset as MD
        halo = os.path.dirname(HERE)
        things = MD.load_by_path(os.path.join(halo, "synth-probe", "things", "gen.py"), "t_test")
        verify = MD.load_by_path(os.path.join(halo, "synth-probe", "verify", "verify.py"), "v_test")
        import collections, random
        stats = collections.Counter()
        rng = random.Random(0)
        for seed in range(60):
            b, spec = things.generate(seed)
            for d in spec["descriptions"]:
                self.assertNotRegex(d, r"\b(stall|tree|ruin|statue|tower|well|dock|fountain|garden|lamp)\s+\1\b")
                self.assertNotIn("_", d)
                self.assertNotRegex(d, r"\bA a frame\b")
            MD.verified_desc(verify, b, spec, spec["descriptions"], spec["kind"], rng, stats, is_house=False)
        self.assertLessEqual(stats["desc_fallback_factual"], 5, stats)

    def test_train_yaml_dataset_is_local_not_hf_hub(self):
        import yaml
        halo_root = os.path.dirname(HERE)
        paths_mod_path = os.path.join(halo_root, "halo-private", "halo", "data", "sources", "paths.py")
        import importlib.util
        spec = importlib.util.spec_from_file_location("_halo_paths", paths_mod_path)
        hp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hp)
        for fname in ("inkling2-mini-mc-lora.yaml", "inkling2-mini-mc-smoke.yaml"):
            cfg = yaml.safe_load(open(os.path.join(HERE, "train", fname)))
            for ds_entry in cfg["dataset"]:
                src_type, _, key = hp.parse_dataset_source(ds_entry)
                self.assertEqual(src_type, "local", (fname, ds_entry, src_type))
                self.assertIsNotNone(hp.data_file_builder(key), (fname, ds_entry))

    def test_export_train_parquet_and_card(self):
        import subprocess, pyarrow.parquet as pq
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "renders"))
            Image.new("RGB", (640, 480), (100, 140, 180)).save(os.path.join(d, "renders", "r0.png"))
            ans = "```mcb\n" + mcformat.encode(HOUSE, n=32) + "```"
            row1 = {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Build this."}]},
                    {"role": "assistant", "content": ans},
                ],
                "images": ["renders/r0.png"],
                "reasoning_effort": "none",
                "meta": {"source": "test-src", "licence": "Apache-2.0", "modality": "picture_text", "tokens": 500},
            }
            row2 = {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": [{"type": "text", "text": "Build a house."}]},
                    {"role": "assistant", "content": ans},
                ],
                "images": [],
                "reasoning_effort": "none",
                "meta": {"source": "test-src", "licence": "Apache-2.0", "modality": "text_only", "tokens": 300},
            }
            with open(os.path.join(d, "dataset.jsonl"), "w") as f:
                f.write(json.dumps(row1) + "\n" + json.dumps(row2) + "\n")
            out = os.path.join(d, "out_pq")
            subprocess.check_call([sys.executable, os.path.join(HERE, "export_train.py"),
                                   d, "--out", out, "--format", "parquet"])
            tbl = pq.read_table(os.path.join(out, "data", "train-00000-of-00001.parquet"))
            self.assertEqual(tbl.num_rows, 2)
            self.assertEqual(tbl.column_names, ["messages", "images", "reasoning_effort"])
            hf_meta = json.loads(tbl.schema.metadata[b"huggingface"].decode())
            self.assertEqual(hf_meta["info"]["features"]["images"]["feature"]["_type"], "Image")
            self.assertEqual(len(tbl.to_pylist()[0]["images"]), 1)
            self.assertEqual(len(tbl.to_pylist()[1]["images"]), 0)
            readme = open(os.path.join(out, "README.md")).read()
            self.assertIn("White Circle Halo Competition", readme)
            self.assertIn("data/train-*.parquet", readme)

            # jsonl: placeholders in messages + an images column of data URIs (Halo 1.3.0 routes to its VLM
            # path off that column; images embedded in messages were only detected from the first row)
            out_j = os.path.join(d, "out_jsonl")
            subprocess.check_call([sys.executable, os.path.join(HERE, "export_train.py"), d, "--out", out_j])
            rows = [json.loads(l) for l in open(os.path.join(out_j, "train.jsonl"))]
            self.assertEqual([sorted(r) for r in rows], [["images", "messages", "reasoning_effort"]] * 2)
            self.assertEqual(len(rows[0]["images"]), 1)
            self.assertTrue(rows[0]["images"][0].startswith("data:image/png;base64,"))
            self.assertEqual(rows[1]["images"], [])
            user0 = json.loads(rows[0]["messages"])[1]["content"]
            self.assertEqual(user0[0], {"type": "image"})

    def test_rebuild_pointers_rotation_and_hash(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            extra_dir = os.path.join(d, "extra")
            os.makedirs(extra_dir)
            sha = MS.sha256_build(HOUSE)
            src_row = {"source": "ptr-src", "original_path": "x/h.nbt", "republish": "pointer",
                       "blocks": {f"{x},{y},{z}": s for (x, y, z), s in HOUSE.items()}}
            with open(os.path.join(extra_dir, "ptr-src.jsonl"), "w") as f:
                f.write(json.dumps(src_row) + "\n")
            pub = os.path.join(d, "pub.jsonl")
            with open(pub, "w") as f:
                f.write(json.dumps({"pointer": True, "sha256": sha,
                                    "meta": {"source": "ptr-src", "rotation": 1}}) + "\n")
            rebuilt = os.path.join(d, "rebuilt.jsonl")
            subprocess.check_call([sys.executable, os.path.join(HERE, "rebuild_pointers.py"),
                                   pub, "--extra-dir", extra_dir, "--out", rebuilt])
            rec = json.loads(open(rebuilt).readline())
            self.assertEqual(rec["sha256"], sha)
            self.assertEqual(rec["rotation"], 1)
            got = {tuple(int(v) for v in k.split(",")): s for k, s in rec["blocks"].items()}
            self.assertEqual(got, mcformat._transformed(HOUSE, 1, False, False))

    def test_eval_sequential_merge_and_bootstrap_ci(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            d_base = os.path.join(d, "base")
            d_tuned = os.path.join(d, "tuned")
            subprocess.check_call([sys.executable, os.path.join(HERE, "eval.py"),
                                   "--fake", "--limit", "4", "--seeds", "0", "--only", "base", "--out", d_base])
            subprocess.check_call([sys.executable, os.path.join(HERE, "eval.py"),
                                   "--fake", "--limit", "4", "--seeds", "0", "--only", "tuned",
                                   "--merge-from", d_base, "--out", d_tuned])
            s = json.load(open(os.path.join(d_tuned, "summary.json")))
            self.assertIn("base_all", s)
            self.assertIn("tuned_all", s)
            self.assertIn("deltas_tuned_minus_base", s)
            self.assertEqual(s["deltas_tuned_minus_base"]["all"]["valid"]["delta"], 0.0)


def _load_gen(rel, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(HERE), rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class TestDesignAndQuality(unittest.TestCase):
    """Junk filter, design requests/checks, new thing kinds and the rewording checker."""

    def test_quality_junk_rules(self):
        import quality
        slab = {(x, 0, z): "stone" for x in range(10) for z in range(10)}
        self.assertTrue(quality.assess(slab)["junk"])                     # flat slab
        pile = {(x, y, z): "stone" for x in range(6) for y in range(4) for z in range(6)}
        self.assertTrue(quality.assess(pile)["junk"])                     # terrain pile / one type
        rail = {(x, y, z): "iron_block" for x in range(30) for y in range(2) for z in range(2)}
        rail.update({(x, 2, 0): "rail" for x in range(30)})
        self.assertTrue(quality.assess(rail)["junk"])                     # long thin low
        q = quality.assess(HOUSE)
        self.assertFalse(q["junk"], q)
        self.assertGreater(quality.keep_probability(q), 0)

    def test_quality_stair_roof_is_not_floating(self):
        import quality
        b = dict(HOUSE)
        # gable roof rows touch only along edges (26-connected, not face-connected)
        for x in range(-1, 5):
            b[(x, 3, -1)] = "oak_stairs:front"; b[(x, 4, 0)] = "oak_stairs:front"
            b[(x, 4, 2)] = "oak_stairs:back"; b[(x, 3, 3)] = "oak_stairs:back"
            b[(x, 5, 1)] = "oak_slab"
        self.assertEqual(quality.floating_share(b), 0.0)
        b[(1, 9, 1)] = "glowstone"  # a block hovering far above
        self.assertGreater(quality.floating_share(b), 0.0)

    def test_new_thing_kinds_valid_and_grounded(self):
        things = _load_gen("synth-probe/things/gen.py", "t_things")
        new = ["windmill", "lighthouse", "gazebo", "gatehouse", "greenhouse", "ship"]
        for kind in new:
            k = things.KINDS.index(kind)
            for j in range(2):
                blocks, spec = things.generate(k + len(things.KINDS) * j)
                self.assertEqual(spec["kind"], kind)
                cb = mcformat.crop(blocks)
                self.assertEqual(mcformat.parse(mcformat.encode(cb, n=32), n=32, strict=True), cb)  # strict vocab
                ys = [p[1] for p in blocks]
                self.assertLess(max(ys) - min(ys), 32)
                import quality
                self.assertEqual(quality.floating_share(blocks), 0.0, (kind, j))

    def test_design_requests_true_of_their_builds(self):
        import random, design
        gen3 = _load_gen("synth-probe/gen3/gen.py", "t_gen3")
        things = _load_gen("synth-probe/things/gen.py", "t_things2")
        rng = random.Random(3)
        for s in range(5, 4000, 400):
            b, sp = gen3.generate(s)
            text, props = design.house_request(b, sp, rng)
            self.assertNotIn("exactly", text)
            self.assertEqual(design.check(b, props)["props_frac"], 1.0, (text, design.check(b, props)["checks"]))
            b, sp = things.generate(s)
            text, props = design.thing_request(b, sp, rng, label=things._clean_label(sp["kind"], sp["style"])[0])
            self.assertEqual(design.check(b, props)["props_frac"], 1.0, (text, design.check(b, props)["checks"]))

    def test_design_check_catches_missing_parts(self):
        import design
        props = {"kind": "house", "parts": ["door", "windows", "water"], "materials": ["bricks"], "size": "large"}
        c = design.check(HOUSE, props)
        self.assertFalse(c["checks"]["part:windows"])
        self.assertFalse(c["checks"]["part:water"])
        self.assertFalse(c["checks"]["material:bricks"])
        self.assertTrue(c["checks"]["part:door"])
        self.assertLess(c["props_frac"], 0.5)

    def test_reword_checker(self):
        import reword
        pal = {"oak planks", "stone bricks", "oak door", "glass pane"}
        orig = "A house about 9 blocks wide, 7 deep and 6 tall, built mainly from oak planks and stone bricks, with one door and no glass windows."
        ok = "Can you build a house roughly 9 wide, 7 deep and 6 tall, mostly oak planks and stone bricks, with one door and no glass windows?"
        self.assertTrue(reword.check_rewrite(orig, ok, "faithful", pal)[0])
        self.assertTrue(reword.check_rewrite(orig, "build me a small oak planks house", "loose", pal)[0])
        self.assertFalse(reword.check_rewrite(orig, "A house 12 wide made of oak planks.", "short", pal)[0])      # new number
        self.assertFalse(reword.check_rewrite(orig, "A spruce planks house, 9 wide.", "short", pal)[0])           # block not in build
        self.assertFalse(reword.check_rewrite(orig, "An oak house with big windows.", "loose", pal)[0])           # contradicts no windows
        self.assertFalse(reword.check_rewrite(orig, "An oak planks castle.", "loose", pal)[0])                    # new kind
        self.assertFalse(reword.check_rewrite(orig, "A house with a steep gabled roof.", "loose", pal)[0])        # new roof shape
        self.assertFalse(reword.check_rewrite(orig, "A house 9 wide of oak planks.", "faithful", pal)[0])         # faithful drops facts

    def test_design_eval_fake_runs(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            subprocess.check_call([sys.executable, os.path.join(HERE, "eval_design.py"), "--fake", "--items", "6",
                                   "--seeds", "0", "--out", d], stdout=subprocess.DEVNULL)
            s = json.load(open(os.path.join(d, "summary.json")))
            self.assertEqual(s["reference_generator_builds"]["props_frac"], 1.0)
            self.assertIn("deltas_tuned_minus_base", s)
            self.assertEqual(s["models"]["base"]["n"], 36)


if __name__ == "__main__":
    unittest.main()
