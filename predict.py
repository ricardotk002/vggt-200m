"""Run a student checkpoint on a folder of images; save predictions and a colored point cloud (.ply).

    python predict.py --ckpt runs/stageA/ckpt_last.pt --images vggt/examples/kitchen/images --out out/kitchen
Open out/kitchen/points.ply in MeshLab / CloudCompare / Blender to inspect it.
Add --teacher to also run VGGT-1B on the same frames (at its native 518 px) and write
teacher_points.ply next to it, for a side-by-side comparison.
Both clouds come from unproject(predicted depth, predicted cameras) ("Depthmap and Camera Branch"
in VGGT's demo, which the VGGT paper reports as more accurate than the point-map head).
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

from dataset import target_hw
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def write_ply(path, xyz, rgb):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = xyz, rgb
        f.write(rec.tobytes())


def depth_edges(depth, rel_jump):
    """(S,H,W) mask of pixels next to a depth jump > rel_jump (relative). These "flying pixels"
    unproject to points floating between the foreground and the background."""
    d = np.maximum(depth, 1e-6)
    jump = np.zeros_like(d, dtype=bool)
    for axis in (1, 2):
        r = np.abs(np.diff(d, axis=axis)) / np.minimum(np.delete(d, -1, axis), np.delete(d, 0, axis))
        e = r > rel_jump
        pad = [(0, 0)] * 3
        pad[axis] = (0, 1); jump |= np.pad(e, pad)
        pad[axis] = (1, 0); jump |= np.pad(e, pad)
    return jump


def to_cloud(preds, images, conf_percentile, edge_jump=0.02):
    """Unproject predicted depth with predicted cameras -> (xyz, rgb, arrays to save)."""
    S, _, H, W = images.shape
    extr, intr = pose_encoding_to_extri_intri(preds["pose_enc"].float().cpu(), (H, W))
    depth = preds["depth"][0].float().cpu().numpy()          # (S,H,W,1)
    conf = preds["depth_conf"][0].float().cpu().numpy()      # (S,H,W)
    pts = unproject_depth_map_to_point_map(depth, extr[0].numpy(), intr[0].numpy())  # (S,H,W,3)
    keep = conf >= np.percentile(conf, conf_percentile)
    if edge_jump > 0:
        keep &= ~depth_edges(depth[..., 0], edge_jump)
    rgb = (images.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    arrays = dict(extrinsics=extr[0].numpy(), intrinsics=intr[0].numpy(), depth=depth[..., 0], depth_conf=conf)
    return pts[keep].astype(np.float32), rgb[keep], arrays


def center_crop_resize(images: torch.Tensor, hw) -> torch.Tensor:
    """(S,3,H0,W0) -> (S,3,H,W): center-crop to the target aspect, then resize (as in training)."""
    H, W = hw
    _, _, H0, W0 = images.shape
    a = H / W
    if H0 / W0 > a:
        Hc, Wc = int(round(W0 * a)), W0
    else:
        Hc, Wc = H0, int(round(H0 / a))
    y0, x0 = (H0 - Hc) // 2, (W0 - Wc) // 2
    images = images[:, :, y0:y0 + Hc, x0:x0 + Wc]
    if (Hc, Wc) != (H, W):
        images = F.interpolate(images, (H, W), mode="bilinear", antialias=True, align_corners=False)
    return images.clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--img_size", type=int, default=None, help="input width; default: the training img_size")
    ap.add_argument("--aspect", type=float, default=None,
                    help="center-crop to this height/width ratio, exactly like training does "
                         "(default: the training aspect, 0.75); 0 = no crop (VGGT's own preprocessing)")
    ap.add_argument("--max_frames", type=int, default=32)
    ap.add_argument("--conf_percentile", type=float, default=30,
                    help="drop points below this confidence percentile (50 cuts object bottoms and "
                         "highlights, 10 keeps edge noise)")
    ap.add_argument("--edge_jump", type=float, default=0.02,
                    help="drop pixels at a relative depth jump above this (flying pixels); 0 = off")
    ap.add_argument("--device", default=None)
    ap.add_argument("--teacher", nargs="?", const="facebook/VGGT-1B", default=None,
                    help="also run the teacher (default facebook/VGGT-1B) and write teacher_points.ply")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = load_student_checkpoint(args.ckpt).to(device).eval()
    width = args.img_size or ck.get("args", {}).get("img_size", 518)

    paths = sorted(p for p in glob.glob(os.path.join(args.images, "*")) if p.lower().endswith((".png", ".jpg", ".jpeg")))
    if len(paths) > args.max_frames:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, args.max_frames).round().astype(int)]
    images_518 = load_and_preprocess_images(paths)  # (S,3,H,518)
    aspect = args.aspect if args.aspect is not None else ck.get("args", {}).get("aspect", 0.75)
    if aspect > 0:
        # The student only ever saw center crops of this shape (dataset.TeacherLabelDataset._crop_resize).
        # Without this, portrait/square frames arrive as 518x518 and the cameras get much worse.
        images_518 = center_crop_resize(images_518, target_hw(518, aspect))
        images = center_crop_resize(images_518, target_hw(width, aspect))
    else:
        images = images_518
        if width != images.shape[-1]:
            H = max(14, round(images.shape[-2] * width / images.shape[-1] / 14) * 14)
            images = F.interpolate(images, (H, width), mode="bilinear", antialias=True, align_corners=False)
    S, _, H, W = images.shape

    with torch.no_grad():
        preds = model(images.to(device))
    xyz, rgb, arrays = to_cloud(preds, images, args.conf_percentile, args.edge_jump)
    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "predictions.npz"), **arrays, image_paths=np.array(paths))
    write_ply(os.path.join(args.out, "points.ply"), xyz, rgb)
    print(f"student: {S} frames {H}x{W} -> {len(xyz)} points; wrote {args.out}/points.ply and predictions.npz")

    if args.teacher:
        from vggt.models.vggt import VGGT
        del model
        teacher = VGGT.from_pretrained(args.teacher).to(device).eval()
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=device == "cuda"):
            tpreds = teacher(images_518.to(device))
        xyz, rgb, _ = to_cloud(tpreds, images_518, args.conf_percentile, args.edge_jump)
        write_ply(os.path.join(args.out, "teacher_points.ply"), xyz, rgb)
        print(f"teacher: {S} frames {images_518.shape[-2]}x{images_518.shape[-1]} -> {len(xyz)} points; "
              f"wrote {args.out}/teacher_points.ply")


if __name__ == "__main__":
    main()
