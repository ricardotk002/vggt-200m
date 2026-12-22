"""Evaluate a student checkpoint against teacher labels (agreement with VGGT-1B).

    python evaluate.py --ckpt runs/stageA/ckpt_last.pt --frames 8      # data: data/teacher/eval
Prints pose AUC@30/@10, median rotation / translation-direction errors, FoV error, depth AbsRel / delta1.

Per-scene scores on the training run's own split (e.g. to pick qualitative examples by score):
    python evaluate.py --ckpt runs/stageC/ckpt_last.pt --split val --dataset co3d_full --per_scene out.csv
    python evaluate.py --ckpt runs/stageC/ckpt_last.pt --split train --num_train_scenes 40 --dataset co3d_full --per_scene out.csv
--split val/train reproduces train.py's split (split_scenes, seed 0) of data/teacher/train.
"""
import argparse
import csv
import os
import random

import torch

from dataset import TEACHER_DIR, TeacherLabelDataset, collate, fixed_eval_keys, list_scenes, split_scenes
from metrics import clip_metrics, mean_dicts
from model import load_student_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=None,
                    help="held-out teacher-labeled scenes (searched recursively); default data/teacher/eval, "
                         "or data/teacher/train with --split")
    ap.add_argument("--split", choices=["val", "train"], default=None,
                    help="use train.py's validation or training scenes of --data")
    ap.add_argument("--dataset", default=None, help="with --split: only this dataset folder (e.g. co3d_full)")
    ap.add_argument("--num_val_scenes", type=int, default=20, help="with --split: as passed to train.py")
    ap.add_argument("--num_train_scenes", type=int, default=40, help="with --split train: random subset size")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--clips_per_scene", type=int, default=3)
    ap.add_argument("--img_size", type=int, default=None, help="default: the training img_size")
    ap.add_argument("--aspect", type=float, default=None)
    ap.add_argument("--per_scene", default=None, help="write per-scene mean metrics to this CSV")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.split:
        root = args.data or os.path.join(TEACHER_DIR, "train")
        train, val = split_scenes(root, args.num_val_scenes, seed=0)
        if args.split == "val":
            scenes = val[args.dataset] if args.dataset else sorted(s for v in val.values() for s in v)
        else:
            if args.dataset:
                train = [s for s in train if os.path.relpath(s, root).split(os.sep)[0] == args.dataset]
            scenes = sorted(random.Random(0).sample(train, min(args.num_train_scenes, len(train))))
    else:
        scenes = list_scenes(args.data or os.path.join(TEACHER_DIR, "eval"))

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = ck.get("args", {})
    model = load_student_checkpoint(args.ckpt).to(device).eval()
    ds = TeacherLabelDataset(scenes, img_size=args.img_size or targs.get("img_size", 224),
                             aspect=args.aspect or targs.get("aspect", 0.75), conf_drop_quantile=0.0)
    print(f"{len(ds)} scenes, {args.frames} frames/clip, {ds.H}x{ds.W}, step {ck.get('step')}")
    amp = torch.bfloat16 if device == "cuda" else None
    results, per_scene = [], {}
    with torch.no_grad():
        for key in fixed_eval_keys(len(ds), args.frames, args.clips_per_scene):
            batch = collate([ds[key]])
            with torch.autocast(device, dtype=amp, enabled=amp is not None):
                preds = model(batch["images"].to(device))
            m = clip_metrics(preds, batch)
            results.append(m)
            per_scene.setdefault(key[0], []).append(m)
    for k, v in mean_dicts(results).items():
        print(f"  {k:<22s} {v:.4f}")

    if args.per_scene:
        rows = [{"scene": os.path.basename(scenes[i]), "path": scenes[i], **mean_dicts(ms)} for i, ms in per_scene.items()]
        rows.sort(key=lambda r: -r.get("auc30", 0))
        os.makedirs(os.path.dirname(os.path.abspath(args.per_scene)), exist_ok=True)
        with open(args.per_scene, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.per_scene}")
        for r in rows:
            print(f"  {r['auc30']:.3f}  {r['scene']}")


if __name__ == "__main__":
    main()
