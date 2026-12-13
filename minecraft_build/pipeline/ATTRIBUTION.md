# Licence and attribution notes for the dataset card

Standing notes per source.  Per-dataset generated records (rows actually
used, versions, licence URLs, original file paths) are written by
`make_dataset.py` to `<out>/attribution.md` alongside `report.json`, and
every training row carries `source`, `licence`, `licence_url`,
`version_or_commit`, `original_path`, `download_url` and `republish` in
its `meta`, so any source or pack can be excluded after the fact with
`make_dataset.py --exclude-source ...` (also `--exclude-pack ...`).

## Sources in the default mix

| meta source | content | licence as recorded in row meta | notes |
|---|---|---|---|
| VoxHouse3D | converted VoxHouse3D builds, worlds other than w14/w25 | CC-BY-NC-4.0 (`licence_url` https://creativecommons.org/licenses/by-nc/4.0/) | Version 1.1.0, HF `jenkai-lin/VoxHouse3D` @ `8ac0113a4c0af9ca1480947ecc205d62575e1d53`. Per-world builder attribution is in the dataset's `ATTRIBUTION.md`, linked from every row's `meta.attribution`; the dataset card must carry it. Non-commercial. w14/w25 are held out for eval and never trained on. The 1,710 builds stored as 1.12 `legacy:id:data` strings are decoded to modern block states by `voxload.py` (`meta.legacy_decoded`). |
| Immersive Structures | mod `.nbt` structures via `mods-probe/filtered` | CC-BY-NC-SA-4.0 (Modrinth-only) | Version recorded per row (e.g. 2.4.0). Licence is Modrinth-metadata only (no licence file in jar/repo, per mods-probe audit). NC + ShareAlike: do not publish a derivative dataset commercially or under incompatible terms without checking. |
| MoreChineseStructures | GitHub repo structures via `mods-probe/filtered` | MIT | Version = commit sha (3da53915… in the audited snapshot). Cleanest licence of the five packs. |
| Mo' Structures | mod `.nbt` structures via `mods-probe/filtered` | LGPL-3.0 | Repo licence file, no asset-specific clause found in the mods-probe audit. |
| Qraftyfied | mod `.nbt` structures via `mods-probe/filtered` | CC-BY-NC-4.0 (Modrinth-only) | NC. Licence is Modrinth-metadata only. |
| Bloxy's Structures | mod `.nbt` structures via `mods-probe/filtered` | MIT (Modrinth-only) | Only 2 of the 23 filtered builds pass the whole-building filter. |
| extra sources (`extra-sources/*.jsonl`, when present) | per-file `licence`/`licence_url`/`version_or_commit`/`download_url` in meta | varies per source | `republish="pointer"` sources appear in the publishable file only as pointer rows (source pointer + sha256); see `REBUILD.md` output and `rebuild_pointers.py`. Other sources are recorded as `republish="yes"` by their suppliers. **Structory / Stardust Labs is hard-blocked** (`modsources.HARD_BLOCKLIST`): its licence expressly forbids use in AI training datasets, so it is used in no form, not even as pointer rows, and `extra-sources/excluded/` is never read. |
| synth-probe/gen3, synth-probe/things, pipeline drills/lessons/hard/repair | generated in this repository | original synthetic | Descriptions verified/factualised in `make_dataset.py`. |

## Held-out data (not training data)

The eval pool is the VoxHouse3D builds from worlds w14 and w25: 281
files, 225 distinct builds after deduplication (113 + 112; the earlier
102 figure came from a loader that silently dropped the legacy-format
files).  The eval uses one item per distinct build, half picture and
half text; 7 builds whose answers need more than ~6,000 tokens are left
out, giving 218 items.  Training rows are screened against all 225
builds: exact duplicates under rotation and mirroring, IoU >= 0.9 under
any transform, and IoU >= 0.8 at the best translation for builds of
similar size.
Those builds are eval targets only; they are not redistributed as
training rows.  Publishing eval renders with Mojang textures has its own
licence question (see README.md) — procedural textures remain opt-in.

## Mods kept (whole-building filter)

`mods-probe/filtered` holds 418 criteria-usable files across the five
packs.  Only whole buildings are kept: jigsaw/corridor/street pieces,
room/gang fragments, tops/bottoms/floors/shafts of multi-part builds and
scenery/statues/trees/ponds are dropped (see `modsources.py` and the
contact sheets in `renders/mods_audit/`).  104 builds are kept (Immersive
43, MoreChineseStructures 29, Mo' Structures 18, Qraftyfied 12, Bloxy's
2; counts depend on the snapshot).  Marker blocks (jigsaw, structure
blocks/voids, command blocks, barriers, light) are stripped everywhere.
Each kept build is rendered on the generated
`mods_kept_contact_sheet.png` for inspection.

## Renders

Renders use the default `"mojang"` textures unless `--textures
procedural` is passed.  Publishing renders made with Mojang textures is
a separate licence question (see the README licence blockers); the
procedural pack is the opt-in fallback.
