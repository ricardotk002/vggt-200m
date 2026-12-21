"""Run the VGGT-1B teacher over multi-view scenes and store its outputs as distillation targets.

Input: a folder of scenes, by default data/raw/<dataset>. A scene is any folder with >= 2 images
(directly or in an `images/` subfolder):
    data/raw/<dataset>/
        kitchen/images/00.png ...
        room/images/...
Output, by default data/teacher/<split>/<dataset>/ (one folder per scene):
    <scene>/images/000.jpg ...   frames resized exactly as the teacher saw them
    <scene>/labels.npz           extrinsics (S,3,4) f32, intrinsics (S,3,3) f32,
                                 depth (S,H,W) f16, depth_conf (S,H,W) f16
    <scene>/meta.json

All S frames of a scene go through ONE teacher forward pass, so all labels share one coordinate
frame (camera of the first stored frame). Training samples subsets and re-normalizes them.

Usage:
    python make_teacher_labels.py --dataset co3d                 # data/raw/co3d -> data/teacher/train/co3d
    python make_teacher_labels.py --dataset co3d_heldout --split eval   # -> data/teacher/eval/co3d_heldout
    python make_teacher_labels.py --scenes_root /elsewhere/scenes --dataset mine   # raw images elsewhere
    # pipeline test without downloading the 5 GB teacher (labels are garbage) -> data/teacher/debug/<dataset>:
    python make_teacher_labels.py --dataset co3d --teacher debug
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from PIL import Image

from dataset import RAW_DIR, TEACHER_DIR
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

IMG_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG", ".webp")


def find_scenes(root):
    scenes = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if "images" in dirnames:  # Co3D-style scene: use images/, skip masks/, depths/, ...
            dirnames[:] = ["images"]
        imgs = [f for f in filenames if f.endswith(IMG_EXTS)]
        if len(imgs) >= 2:
            scenes.append(dirpath)
        dirnames.sort()
    return sorted(scenes)


def scene_name(root, scene_dir):
    rel = os.path.relpath(scene_dir, root)
    if rel == ".":
        return os.path.basename(os.path.abspath(root))
    if os.path.basename(rel) == "images":
        rel = os.path.dirname(rel) or os.path.basename(os.path.abspath(root))
    return rel.replace(os.sep, "__")


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_teacher(name, device):
    if name == "debug":
        from model import build_student
        return build_student("debug", pretrained_tokenizer=False).to(device).eval()
    from vggt.models.vggt import VGGT
    model = VGGT.from_pretrained(name)  # e.g. facebook/VGGT-1B or facebook/VGGT-1B-Commercial
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, help="name under data/raw/ (also names the output folder)")
    ap.add_argument("--scenes_root", default=None, help="default: data/raw/<dataset>")
    ap.add_argument("--split", default="train", choices=["train", "eval"])
    ap.add_argument("--out", default=None,
                    help="default: data/teacher/<split>/<dataset> (data/teacher/debug/<dataset> with --teacher debug)")
    ap.add_argument("--teacher", default="facebook/VGGT-1B",
                    help="HF repo id (facebook/VGGT-1B, facebook/VGGT-1B-Commercial) or 'debug'")
    ap.add_argument("--max_frames", type=int, default=32,
                    help="frames per scene (evenly subsampled); all go through one forward pass")
    ap.add_argument("--min_frames", type=int, default=2)
    ap.add_argument("--mode", default="crop", choices=["crop", "pad"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.scenes_root is None and args.dataset is None:
        ap.error("give --dataset (looked up in data/raw/) or --scenes_root")
    args.scenes_root = args.scenes_root or os.path.join(RAW_DIR, args.dataset)
    dataset = args.dataset or os.path.basename(os.path.normpath(args.scenes_root))
    if args.out is None:
        args.out = os.path.join(TEACHER_DIR, "debug" if args.teacher == "debug" else args.split, dataset)
    print(f"{args.scenes_root} -> {args.out}")

    device = args.device or pick_device()
    if device == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        amp_dtype = None  # fp32 on mps/cpu
    teacher = load_teacher(args.teacher, device)

    scenes = find_scenes(args.scenes_root)
    print(f"found {len(scenes)} scenes under {args.scenes_root}; device={device}")
    os.makedirs(args.out, exist_ok=True)

    for si, sdir in enumerate(scenes):
        name = scene_name(args.scenes_root, sdir)
        odir = os.path.join(args.out, name)
        if os.path.exists(os.path.join(odir, "labels.npz")) and not args.overwrite:
            continue
        paths = sorted(p for p in glob.glob(os.path.join(sdir, "*")) if p.endswith(IMG_EXTS))
        if len(paths) < args.min_frames:
            continue
        if len(paths) > args.max_frames:
            keep = np.linspace(0, len(paths) - 1, args.max_frames).round().astype(int)
            paths = [paths[i] for i in keep]

        images = load_and_preprocess_images(paths, mode=args.mode)  # (S,3,H,W) in [0,1]
        S, _, H, W = images.shape
        t0 = time.time()
        with torch.no_grad():
            x = images.to(device)
            if amp_dtype is not None:
                with torch.autocast("cuda", dtype=amp_dtype):
                    preds = teacher(x)
            else:
                preds = teacher(x)
        extr, intr = pose_encoding_to_extri_intri(preds["pose_enc"].float(), (H, W))

        os.makedirs(os.path.join(odir, "images"), exist_ok=True)
        for i in range(S):
            arr = (images[i].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(odir, "images", f"{i:03d}.jpg"), quality=95)
        np.savez(
            os.path.join(odir, "labels.npz"),
            extrinsics=extr[0].cpu().numpy().astype(np.float32),
            intrinsics=intr[0].cpu().numpy().astype(np.float32),
            depth=preds["depth"][0, ..., 0].float().cpu().numpy().astype(np.float16),
            # conf = 1 + exp(x) can exceed fp16 max (65504): clip before casting
            depth_conf=preds["depth_conf"][0].float().clamp(max=1e4).cpu().numpy().astype(np.float16),
        )
        with open(os.path.join(odir, "meta.json"), "w") as f:
            json.dump({"teacher": args.teacher, "source_images": paths, "H": H, "W": W, "S": S,
                       "mode": args.mode}, f, indent=1)
        print(f"[{si+1}/{len(scenes)}] {name}: S={S} {H}x{W}  {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
