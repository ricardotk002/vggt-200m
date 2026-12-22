"""Run the project on Modal (https://modal.com).

One-time setup:
    pip install modal && modal setup

1. Download Co3D into the data volume (CPU only). Either:
   a) the full dataset, one image chunk (~20 GB, ~90-200 sequences) per category, 51 categories,
      keeping only 32 evenly spaced frames per sequence (~6,500 sequences, ~35 GB kept):
    modal run modal_app.py::download_co3d_full
    modal run modal_app.py::download_co3d_full --categories apple,hydrant   # only some
      Chunks run in parallel and each zip is deleted after extraction. Finished chunks are
      skipped, so rerun the same command if anything fails. Then label and train with:
    modal run --detach modal_app.py::gpu --cmd "make_teacher_labels.py --dataset co3d_full --max_frames 32"
    modal run --detach modal_app.py::gpu --cmd "train.py --out runs/stageA_full --num_val_scenes 20 --preset s512x24 --img_size 224 --min_frames 2 --max_frames 8 --max_images 64 --steps 20000"
   b) DL3DV (indoor/outdoor videos, much more varied than Co3D). Needs the Hugging Face terms of
      DL3DV/DL3DV-ALL-480P accepted and a Modal secret named "huggingface" with HF_TOKEN.
      3,000 scenes (~230 GB download, 32 frames kept each); rerun the same command if anything fails:
    modal run --detach modal_app.py::download_dl3dv
    modal run --detach modal_app.py::gpu --cmd "make_teacher_labels.py --dataset dl3dv --max_frames 32"
      Training on teacher/train then uses both datasets; validation is reported per dataset
      (val_co3d_full, val_dl3dv), 20 held-out scenes each with --num_val_scenes 20.
   c) the single-sequence subset (~8.9 GB, 88 sequences):
    modal run modal_app.py::download_co3d

2. Run any project script on a GPU. Pass the script and its arguments exactly as in the README:
    modal run modal_app.py::gpu --cmd "make_teacher_labels.py --dataset co3d --max_frames 32"
    modal run --detach modal_app.py::gpu --cmd "train.py --out runs/stageA --preset s512x24 --img_size 224 --min_frames 2 --max_frames 8 --max_images 64 --steps 20000"
    modal run modal_app.py::gpu --cmd "evaluate.py --ckpt runs/stageA/ckpt_last.pt --frames 8"
   --detach keeps training running after you close the terminal. Training auto-resumes, so
   if a run hits the 24 h limit, run the same command again.

3. Get results onto your machine:
    modal volume get vggt-200m-runs stageA/metrics.csv .
    modal volume get vggt-200m-runs stageA/ckpt_last.pt .
    modal volume ls vggt-200m-data-v2 teacher/train

data/ and runs/ live on Modal volumes, so they persist between runs. The VGGT-1B and DINOv2
weights are cached in data/.cache, so they download only once.
data/ is the v2 volume "vggt-200m-data-v2" (no file-count limit; v1 volumes stop at 500k files).
The old v1 volume "vggt-200m-data" (single-sequence subset and its labels) is left untouched.
"""
import json
import shlex
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import modal

GPU = "A100"  # 40 GB. Other options: "A100-80GB", "H100", "L40S" (cheaper, 48 GB)
APP_DIR = "/root/app"
LOCAL_DIR = Path(__file__).parent

data_vol = modal.Volume.from_name("vggt-200m-data-v2", create_if_missing=True, version=2)
runs_vol = modal.Volume.from_name("vggt-200m-runs", create_if_missing=True)
volumes = {f"{APP_DIR}/data": data_vol, f"{APP_DIR}/runs": runs_vol}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install_from_requirements(str(LOCAL_DIR / "requirements.txt"))
    .pip_install("requests", "huggingface_hub")  # Co3D and DL3DV downloaders
    .run_commands("git clone --depth 1 https://github.com/facebookresearch/co3d /opt/co3d")
    .env({"PYTHONUNBUFFERED": "1", "HF_HOME": f"{APP_DIR}/data/.cache/hf", "TORCH_HOME": f"{APP_DIR}/data/.cache/torch"})
    .add_local_dir(LOCAL_DIR, APP_DIR,
                   ignore=["data", "runs", "out", "vggt", ".venv", "**/__pycache__", "modal_app.py",
                           "hf_upload", "report", "*.ply", "*.mp4", "*.pdf"])
)

app = modal.App("vggt-200m", image=image)


def run(args):
    print("$", " ".join(args), flush=True)
    try:
        subprocess.run(args, cwd=APP_DIR, check=True)
    finally:
        data_vol.commit()
        runs_vol.commit()


@app.function(volumes=volumes, timeout=24 * 3600)
def download_co3d(categories: str = ""):
    args = ["python", "/opt/co3d/co3d/download_dataset.py", "--download_folder", "data/raw/co3d",
            "--single_sequence_subset", "--clear_archives_after_unpacking"]
    if categories:
        args += ["--download_categories", categories]
    Path(APP_DIR, "data/raw/co3d").mkdir(parents=True, exist_ok=True)
    run(args)


FRAMES_KEPT = 32  # per sequence; make_teacher_labels.py uses at most --max_frames 32 anyway
FULL_DIR = f"{APP_DIR}/data/raw/co3d_full"


@app.function(volumes=volumes, timeout=4 * 3600, max_containers=12)
def fetch_chunk(category: str, url: str):
    """Download one Co3D zip to local disk, keep FRAMES_KEPT evenly spaced frames per sequence, delete the zip."""
    done = Path(FULL_DIR, "_done", url.split("/")[-1] + ".txt")
    if done.exists():
        return f"{category}: already done"
    zpath = Path("/tmp", url.split("/")[-1])
    with urllib.request.urlopen(url, timeout=120) as r, open(zpath, "wb") as f:
        shutil.copyfileobj(r, f, length=16 << 20)
    n_seq = 0
    with zipfile.ZipFile(zpath) as z:
        seqs = {}
        for name in z.namelist():  # <category>/<sequence>/images/frameXXXXXX.jpg
            parts = name.split("/")
            if len(parts) == 4 and parts[2] == "images" and parts[3].lower().endswith((".jpg", ".png")):
                seqs.setdefault(parts[1], []).append(name)
        for seq, names in seqs.items():
            names.sort()
            if len(names) < 2:
                continue
            idx = sorted({round(i * (len(names) - 1) / max(1, FRAMES_KEPT - 1)) for i in range(FRAMES_KEPT)})
            out = Path(FULL_DIR, category, seq, "images")
            out.mkdir(parents=True, exist_ok=True)
            for i in idx:
                with z.open(names[i]) as src, open(out / Path(names[i]).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            n_seq += 1
    zpath.unlink()
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(f"{n_seq} sequences\n")
    data_vol.commit()
    return f"{category}: {n_seq} sequences"


@app.function(volumes=volumes, timeout=24 * 3600)
def download_co3d_full(categories: str = ""):
    links = json.load(open("/opt/co3d/co3d/links.json"))["full"]
    wanted = set(categories.split(",")) if categories else None
    # chunk _000 holds annotations only; _001 is the first image chunk
    jobs = [(c, us[1]) for c, us in sorted(links.items())
            if len(us) > 1 and c != "METADATA" and (wanted is None or c in wanted)]
    print(f"{len(jobs)} chunks", flush=True)
    for msg in fetch_chunk.starmap(jobs, return_exceptions=True, wrap_returned_exceptions=False):
        print(msg, flush=True)
    data_vol.reload()
    n = sum(1 for _ in Path(FULL_DIR).glob("*/*/images"))
    print(f"total sequences in data/raw/co3d_full: {n}")


DL3DV_REPO = "DL3DV/DL3DV-ALL-480P"  # gated: accept the terms on Hugging Face, then
DL3DV_DIR = f"{APP_DIR}/data/raw/dl3dv"  # `modal secret create huggingface HF_TOKEN=hf_...`


@app.function(volumes=volumes, timeout=4 * 3600, max_containers=12,
              secrets=[modal.Secret.from_name("huggingface")])
def fetch_dl3dv_batch(files: list):
    """Download DL3DV scene zips one at a time (<hash>/images_8/frame_XXXXX.png, ~330 frames),
    keep FRAMES_KEPT evenly spaced frames as data/raw/dl3dv/<hash>/images/*.jpg, delete each zip."""
    from huggingface_hub import hf_hub_download
    from PIL import Image
    done = 0
    for f in files:
        scene = Path(f).stem
        out = Path(DL3DV_DIR, scene, "images")
        if out.exists() and len(list(out.iterdir())) >= 2:
            continue
        zpath = hf_hub_download(DL3DV_REPO, f, repo_type="dataset", local_dir="/tmp/dl3dv")
        with zipfile.ZipFile(zpath) as z:
            names = sorted(n for n in z.namelist() if "/images_8/" in n and n.endswith(".png"))
            if len(names) >= 2:
                idx = sorted({round(i * (len(names) - 1) / max(1, FRAMES_KEPT - 1)) for i in range(FRAMES_KEPT)})
                out.mkdir(parents=True, exist_ok=True)
                for i in idx:
                    with z.open(names[i]) as src:
                        Image.open(src).convert("RGB").save(out / (Path(names[i]).stem + ".jpg"), quality=95)
                done += 1
        Path(zpath).unlink()
    data_vol.commit()
    return f"{len(files)} zips, {done} new scenes"


@app.function(volumes=volumes, timeout=24 * 3600, secrets=[modal.Secret.from_name("huggingface")])
def download_dl3dv(num_scenes: int = 3000):
    """num_scenes DL3DV scenes spread evenly over the whole dataset (10,581 scenes, ~78 MB zip each)."""
    from huggingface_hub import HfApi
    files = sorted(f for f in HfApi().list_repo_files(DL3DV_REPO, repo_type="dataset") if f.endswith(".zip"))
    files = [files[round(i * (len(files) - 1) / max(1, num_scenes - 1))] for i in range(min(num_scenes, len(files)))]
    batches = [files[i:i + 50] for i in range(0, len(files), 50)]
    print(f"{len(files)} scenes in {len(batches)} batches", flush=True)
    for msg in fetch_dl3dv_batch.map(batches, return_exceptions=True, wrap_returned_exceptions=False):
        print(msg, flush=True)
    data_vol.reload()
    print(f"total scenes in data/raw/dl3dv: {sum(1 for _ in Path(DL3DV_DIR).glob('*/images'))}")


BMVS_REPO = "vctvct123/BlendedMVS_processed"  # BlendedMVS (aerial + object scenes), 512x384, ~50 views each
BMVS_DIR = f"{APP_DIR}/data/raw/blendedmvs"


@app.function(volumes=volumes, timeout=4 * 3600, max_containers=12,
              secrets=[modal.Secret.from_name("huggingface")])
def fetch_bmvs_batch(scenes: dict):
    """{scene: [jpg paths in the repo]} -> FRAMES_KEPT evenly spaced views in data/raw/blendedmvs/<scene>/images/."""
    from huggingface_hub import hf_hub_download
    done = 0
    for scene, names in scenes.items():
        out = Path(BMVS_DIR, scene, "images")
        if out.exists() and len(list(out.iterdir())) >= 2:
            continue
        names = sorted(names)
        idx = sorted({round(i * (len(names) - 1) / max(1, FRAMES_KEPT - 1)) for i in range(FRAMES_KEPT)})
        out.mkdir(parents=True, exist_ok=True)
        for i in idx:
            p = hf_hub_download(BMVS_REPO, names[i], repo_type="dataset", local_dir="/tmp/bmvs")
            shutil.copy(p, out / Path(names[i]).name)
        done += 1
    data_vol.commit()
    return f"{len(scenes)} scenes, {done} new"


@app.function(volumes=volumes, timeout=4 * 3600, secrets=[modal.Secret.from_name("huggingface")])
def download_blendedmvs():
    from huggingface_hub import HfApi
    groups = {}
    for f in HfApi().list_repo_files(BMVS_REPO, repo_type="dataset"):
        if f.endswith(".jpg") and f.count("/") == 1:
            groups.setdefault(f.split("/")[0], []).append(f)
    groups = {k: v for k, v in sorted(groups.items()) if len(v) >= 8}
    keys = list(groups)
    batches = [{k: groups[k] for k in keys[i:i + 40]} for i in range(0, len(keys), 40)]
    print(f"{len(keys)} scenes in {len(batches)} batches", flush=True)
    for msg in fetch_bmvs_batch.map(batches, return_exceptions=True, wrap_returned_exceptions=False):
        print(msg, flush=True)
    data_vol.reload()
    print(f"total scenes in data/raw/blendedmvs: {sum(1 for _ in Path(BMVS_DIR).glob('*/images'))}")


# cpu/memory: without them Modal reserves a fraction of a core, and the data-loading workers and
# the training loop compete for it (Stage C ran at ~9 img/s instead of ~15).
@app.function(gpu=GPU, volumes=volumes, timeout=24 * 3600, cpu=8, memory=32768)
def gpu(cmd: str):
    run(["python", *shlex.split(cmd)])
