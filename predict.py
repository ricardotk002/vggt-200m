"""Run a student checkpoint on a folder of images; save predictions and a colored point cloud (.ply).

    python predict.py --ckpt runs/stageA/ckpt_last.pt --images vggt/examples/kitchen/images --out out/kitchen
Open out/kitchen/points.ply in MeshLab / CloudCompare / Blender to inspect it.
Points come from unproject(predicted depth, predicted cameras), not from the point head.
"""
import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

from model import load_student_checkpoint
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def write_ply(path, xyz, rgb):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = xyz, rgb
        f.write(rec.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--img_size", type=int, default=None, help="input width; default: the training img_size")
    ap.add_argument("--max_frames", type=int, default=32)
    ap.add_argument("--conf_percentile", type=float, default=30, help="drop points below this confidence percentile")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = load_student_checkpoint(args.ckpt).to(device).eval()
    width = args.img_size or ck.get("args", {}).get("img_size", 518)

    paths = sorted(p for p in glob.glob(os.path.join(args.images, "*")) if p.lower().endswith((".png", ".jpg", ".jpeg")))
    if len(paths) > args.max_frames:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, args.max_frames).round().astype(int)]
    images = load_and_preprocess_images(paths)  # (S,3,H,518)
    if width != images.shape[-1]:
        H = max(14, round(images.shape[-2] * width / images.shape[-1] / 14) * 14)
        images = F.interpolate(images, (H, width), mode="bilinear", antialias=True, align_corners=False)
    S, _, H, W = images.shape

    with torch.no_grad():
        preds = model(images.to(device))
    extr, intr = pose_encoding_to_extri_intri(preds["pose_enc"].float().cpu(), (H, W))
    depth = preds["depth"][0].float().cpu().numpy()          # (S,H,W,1)
    conf = preds["depth_conf"][0].float().cpu().numpy()      # (S,H,W)
    pts = unproject_depth_map_to_point_map(depth, extr[0].numpy(), intr[0].numpy())  # (S,H,W,3)

    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "predictions.npz"), extrinsics=extr[0].numpy(), intrinsics=intr[0].numpy(),
             depth=depth[..., 0], depth_conf=conf, image_paths=np.array(paths))
    keep = conf >= np.percentile(conf, args.conf_percentile)
    rgb = (images.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    write_ply(os.path.join(args.out, "points.ply"), pts[keep].astype(np.float32), rgb[keep])
    print(f"{S} frames {H}x{W} -> {keep.sum()} points; wrote {args.out}/points.ply and predictions.npz")


if __name__ == "__main__":
    main()
