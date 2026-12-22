"""Download the training scenes into data/raw/, keeping 32 evenly spaced frames per scene.

    python download_data.py co3d                    # Co3D v2, first image archive of each category -> data/raw/co3d_full
    python download_data.py co3d --categories apple,bowl
    python download_data.py dl3dv --num_scenes 3000 # DL3DV-ALL-480P (gated: accept the terms on HF, then `hf auth login`)
    python download_data.py blendedmvs              # BlendedMVS (processed release, 512x384) -> data/raw/blendedmvs

Each scene ends up as data/raw/<dataset>/<scene>/images/*.jpg. Finished scenes are skipped, so an
interrupted download can simply be restarted. The same logic runs on Modal in modal_app.py.
"""
import argparse
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
FRAMES_KEPT = 32
CO3D_LINKS = "https://raw.githubusercontent.com/facebookresearch/co3d/main/co3d/links.json"
DL3DV_REPO = "DL3DV/DL3DV-ALL-480P"
BMVS_REPO = "vctvct123/BlendedMVS_processed"


def evenly(names, k=FRAMES_KEPT):
    names = sorted(names)
    return [names[i] for i in sorted({round(j * (len(names) - 1) / max(1, k - 1)) for j in range(k)})]


def done(out: Path) -> bool:
    return out.exists() and len(list(out.iterdir())) >= 2


# ----------------------------------------------------------------------------- Co3D
def co3d_chunk(category: str, url: str, tmp: str) -> str:
    """One Co3D zip: <category>/<sequence>/images/frameXXXXXX.jpg. Keeps 32 frames per sequence."""
    marker = RAW / "co3d_full" / "_done" / (url.split("/")[-1] + ".txt")
    if marker.exists():
        return f"{category}: already done"
    zpath = Path(tmp, url.split("/")[-1])
    with urllib.request.urlopen(url, timeout=120) as r, open(zpath, "wb") as f:
        shutil.copyfileobj(r, f, length=16 << 20)
    seqs = {}
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            parts = name.split("/")
            if len(parts) == 4 and parts[2] == "images" and parts[3].lower().endswith((".jpg", ".png")):
                seqs.setdefault(parts[1], []).append(name)
        for seq, names in seqs.items():
            if len(names) < 2:
                continue
            out = RAW / "co3d_full" / category / seq / "images"
            out.mkdir(parents=True, exist_ok=True)
            for n in evenly(names):
                with z.open(n) as src, open(out / Path(n).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    zpath.unlink()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"{len(seqs)} sequences\n")
    return f"{category}: {len(seqs)} sequences"


def download_co3d(args, tmp):
    links = json.load(urllib.request.urlopen(CO3D_LINKS))["full"]
    wanted = set(args.categories.split(",")) if args.categories else None
    # archive _000 holds annotations only; _001 is the first image archive
    jobs = [(c, us[1]) for c, us in sorted(links.items())
            if len(us) > 1 and c != "METADATA" and (wanted is None or c in wanted)]
    print(f"{len(jobs)} Co3D archives (about 2-5 GB each, deleted after extraction)")
    with ThreadPoolExecutor(args.workers) as ex:
        for msg in ex.map(lambda j: co3d_chunk(*j, tmp), jobs):
            print(msg, flush=True)


# ----------------------------------------------------------------------------- DL3DV
def dl3dv_scene(f: str, tmp: str) -> str:
    from huggingface_hub import hf_hub_download
    from PIL import Image
    out = RAW / "dl3dv" / Path(f).stem / "images"
    if done(out):
        return f"{Path(f).stem}: already done"
    zpath = hf_hub_download(DL3DV_REPO, f, repo_type="dataset", local_dir=tmp)
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if "/images_8/" in n and n.endswith(".png")]
        if len(names) >= 2:
            out.mkdir(parents=True, exist_ok=True)
            for n in evenly(names):
                with z.open(n) as src:
                    Image.open(src).convert("RGB").save(out / (Path(n).stem + ".jpg"), quality=95)
    Path(zpath).unlink()
    return f"{Path(f).stem}: {len(names)} frames"


def download_dl3dv(args, tmp):
    from huggingface_hub import HfApi
    files = sorted(f for f in HfApi().list_repo_files(DL3DV_REPO, repo_type="dataset") if f.endswith(".zip"))
    n = min(args.num_scenes, len(files))
    files = [files[round(i * (len(files) - 1) / max(1, n - 1))] for i in range(n)]  # spread over the release
    print(f"{len(files)} DL3DV scenes (about 78 MB each, deleted after extraction)")
    with ThreadPoolExecutor(args.workers) as ex:
        for msg in ex.map(lambda f: dl3dv_scene(f, tmp), files):
            print(msg, flush=True)


# ----------------------------------------------------------------------------- BlendedMVS
def bmvs_scene(scene: str, names: list, tmp: str) -> str:
    from huggingface_hub import hf_hub_download
    out = RAW / "blendedmvs" / scene / "images"
    if done(out):
        return f"{scene}: already done"
    out.mkdir(parents=True, exist_ok=True)
    for n in evenly(names):
        shutil.copy(hf_hub_download(BMVS_REPO, n, repo_type="dataset", local_dir=tmp), out / Path(n).name)
    return f"{scene}: {len(names)} views"


def download_blendedmvs(args, tmp):
    from huggingface_hub import HfApi
    groups = {}
    for f in HfApi().list_repo_files(BMVS_REPO, repo_type="dataset"):
        if f.endswith(".jpg") and f.count("/") == 1:
            groups.setdefault(f.split("/")[0], []).append(f)
    scenes = sorted((k, v) for k, v in groups.items() if len(v) >= 8)[:args.num_scenes]
    print(f"{len(scenes)} BlendedMVS scenes (about 1.5 MB each)")
    with ThreadPoolExecutor(args.workers) as ex:
        for msg in ex.map(lambda kv: bmvs_scene(*kv, tmp), scenes):
            print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["co3d", "dl3dv", "blendedmvs"])
    ap.add_argument("--categories", default="", help="co3d: comma-separated categories (default: all 51)")
    ap.add_argument("--num_scenes", type=int, default=None, help="dl3dv: default 3000; blendedmvs: default all")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    args = ap.parse_args()
    if args.num_scenes is None:
        args.num_scenes = 3000 if args.dataset == "dl3dv" else 10**9
    with tempfile.TemporaryDirectory() as tmp:
        {"co3d": download_co3d, "dl3dv": download_dl3dv, "blendedmvs": download_blendedmvs}[args.dataset](args, tmp)
    n = sum(1 for _ in (RAW / ("co3d_full" if args.dataset == "co3d" else args.dataset)).glob("**/images"))
    print(f"scenes on disk: {n}")


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    main()
