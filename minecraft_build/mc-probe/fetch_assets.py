"""Fetch what mc-probe needs, locally and gitignored (never commit or share these files):
1. the official Minecraft client jar from Mojang -> block blockstates/models/textures in .mcassets/
2. VoxHouse3D metadata + the geometry of the builds the benchmark and showcase use -> .voxhouse/
   (CC BY-NC 4.0, https://huggingface.co/datasets/jenkai-lin/VoxHouse3D; checksums verified)

    python3 fetch_assets.py          # benchmark/showcase builds only
    python3 fetch_assets.py --all    # all 4,030 builds (needed by pipeline/make_dataset.py and pipeline/eval.py)
"""
import hashlib, io, json, os, sys, urllib.request, zipfile

VERSION = "26.3"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mcassets")
KEEP = ("assets/minecraft/blockstates/", "assets/minecraft/models/block/",
        "assets/minecraft/textures/block/",
        "assets/minecraft/textures/entity/")


def get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


VOX = os.path.join(os.path.dirname(OUT), ".voxhouse")
HF = "https://huggingface.co/datasets/jenkai-lin/VoxHouse3D/resolve/main/"


def fetch_voxhouse(ids):
    for f in ["metadata/builds.jsonl", "metadata/worlds.csv", "ATTRIBUTION.md", "LICENSE.txt", "CHECKSUMS.sha256"]:
        dst = os.path.join(VOX, f)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(get(HF + f))
    sums = dict((l.split()[1].lstrip("*"), l.split()[0]) for l in open(os.path.join(VOX, "CHECKSUMS.sha256")) if l.strip())
    for i in ids:
        f = f"geometry/VH3D-{i}.npz"
        dst = os.path.join(VOX, f)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            data = get(HF + f)
            if hashlib.sha256(data).hexdigest() != sums[f]:
                sys.exit(f"checksum mismatch for {f}")
            open(dst, "wb").write(data)
    print(f"VoxHouse3D: {len(ids)} builds in {VOX}")


def main():
    sys.path.insert(0, os.path.dirname(OUT))
    if os.path.exists(os.path.join(OUT, "VERSION")):
        print("assets already present in", OUT)
    else:
        fetch_client()
    import bench, builds, mc
    if not os.path.exists(os.path.join(OUT, "vocab.json")):
        mc.vocab()  # build vocab.json immediately so pipeline/ works on a fresh clone
    if "--all" in sys.argv:  # every build (pipeline/make_dataset.py and the w14/w25 eval pool need all 4,030)
        fetch_voxhouse([])  # metadata + checksums first
        ids = [json.loads(l)["public_id"][len("VH3D-"):]
               for l in open(os.path.join(VOX, "metadata", "builds.jsonl")) if l.strip()]
        fetch_voxhouse(ids)
        return
    fetch_voxhouse(bench.IMAGE_TESTS + list(builds.TEXT_TESTS) + bench.SHOWCASE)


def fetch_client():
    manifest = json.loads(get("https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"))
    ver = next(v for v in manifest["versions"] if v["id"] == VERSION)
    client = json.loads(get(ver["url"]))["downloads"]["client"]
    print(f"downloading client {VERSION} ({client['size'] / 1e6:.0f} MB)...")
    jar = get(client["url"])
    if hashlib.sha1(jar).hexdigest() != client["sha1"]:
        sys.exit("sha1 mismatch, aborting")
    n = 0
    with zipfile.ZipFile(io.BytesIO(jar)) as z:
        for name in z.namelist():
            if name.startswith(KEEP) and not name.endswith("/") and ".." not in name:
                dst = os.path.join(OUT, name[len("assets/minecraft/"):])
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(z.read(name))
                n += 1
    open(os.path.join(OUT, "VERSION"), "w").write(VERSION + "\n")
    print(f"extracted {n} files to {OUT}")


if __name__ == "__main__":
    main()
