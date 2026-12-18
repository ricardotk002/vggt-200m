"""Evaluate a student checkpoint against teacher labels (agreement with VGGT-1B).

    python evaluate.py --ckpt runs/stageA/ckpt_last.pt --frames 8      # data: data/teacher/eval
Prints pose AUC@30/@10, median rotation / translation-direction errors, FoV error, depth AbsRel / delta1.
"""
import argparse
import os

import torch

from dataset import TEACHER_DIR, TeacherLabelDataset, collate, fixed_eval_keys, list_scenes
from metrics import clip_metrics, mean_dicts
from model import load_student_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=os.path.join(TEACHER_DIR, "eval"),
                    help="held-out teacher-labeled scenes (searched recursively)")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--clips_per_scene", type=int, default=3)
    ap.add_argument("--img_size", type=int, default=None, help="default: the training img_size")
    ap.add_argument("--aspect", type=float, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = ck.get("args", {})
    model = load_student_checkpoint(args.ckpt).to(device).eval()
    ds = TeacherLabelDataset(list_scenes(args.data), img_size=args.img_size or targs.get("img_size", 224),
                             aspect=args.aspect or targs.get("aspect", 0.75), conf_drop_quantile=0.0)
    print(f"{len(ds)} scenes, {args.frames} frames/clip, {ds.H}x{ds.W}, step {ck.get('step')}")
    amp = torch.bfloat16 if device == "cuda" else None
    results = []
    with torch.no_grad():
        for key in fixed_eval_keys(len(ds), args.frames, args.clips_per_scene):
            batch = collate([ds[key]])
            with torch.autocast(device, dtype=amp, enabled=amp is not None):
                preds = model(batch["images"].to(device))
            results.append(clip_metrics(preds, batch))
    for k, v in mean_dicts(results).items():
        print(f"  {k:<22s} {v:.4f}")


if __name__ == "__main__":
    main()
