"""Distillation dataset: samples multi-frame clips from teacher-labeled scenes.

Each batch item is a dict in the same format the upstream VGGT loss expects:
    images       (S,3,H,W) float in [0,1]
    extrinsics   (S,3,4)   camera-from-world, OpenCV convention
    intrinsics   (S,3,3)
    depths       (S,H,W)
    cam_points   (S,H,W,3)
    world_points (S,H,W,3)
    point_masks  (S,H,W) bool
`collate` stacks items and applies the upstream normalization: re-express everything in the
first sampled frame's camera and scale so the mean point distance is 1.
"""
from __future__ import annotations

import math
import os
import random
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, Sampler

from vggt.utils.geometry import closed_form_inverse_se3
from losses import normalize_camera_extrinsics_and_points_batch


# Default data layout (relative to this file, not the working directory):
#   data/raw/<dataset>/<scene>/...           input images
#   data/teacher/train/<dataset>/<scene>/    teacher labels for training
#   data/teacher/eval/<dataset>/<scene>/     teacher labels for held-out evaluation
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
TEACHER_DIR = os.path.join(DATA_DIR, "teacher")


def list_scenes(root: str) -> List[str]:
    """All scene folders (containing labels.npz) anywhere below root.
    Doesn't descend into a scene once labels.npz is found (or into images/ folders): on network
    volumes every directory listing is slow, and a recursive glob visits all ~7k images/ folders."""
    scenes = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if "labels.npz" in filenames:
            scenes.append(dirpath)
            dirnames[:] = []
        else:
            dirnames[:] = [d for d in dirnames if d != "images"]
    return sorted(scenes)


def split_scenes(root: str, num_val: int, seed: int = 0) -> Tuple[List[str], Dict[str, List[str]]]:
    """Split each dataset folder under root (co3d_full/, dl3dv/, ...) separately, num_val scenes each.
    Adding a dataset therefore never changes another dataset's validation scenes.
    Returns (train scenes, {dataset name: val scenes})."""
    groups: Dict[str, List[str]] = {}
    for s in list_scenes(root):
        rel = os.path.relpath(s, root).split(os.sep)
        groups.setdefault(rel[0] if len(rel) > 1 else "", []).append(s)
    train, val = [], {}
    for name, scenes in sorted(groups.items()):
        rng = random.Random(seed)
        shuffled = scenes[:]
        rng.shuffle(shuffled)
        n = min(num_val, max(0, len(scenes) - 1))
        train += shuffled[n:]
        if n:
            val[name or "all"] = sorted(shuffled[:n])
    return sorted(train), val


def target_hw(img_size: int, aspect: float, patch: int = 14) -> Tuple[int, int]:
    """Width = img_size, height = img_size * aspect, both multiples of the patch size."""
    W = int(round(img_size / patch)) * patch
    H = max(patch, int(round(img_size * aspect / patch)) * patch)
    return H, W


class TeacherLabelDataset(Dataset):
    """Indexed by (scene_idx, num_frames, seed) tuples produced by ClipBatchSampler."""

    def __init__(self, scene_dirs: List[str], img_size: int = 224, aspect: float = 0.75,
                 conf_drop_quantile: float = 0.2, cache_labels: bool = True):
        if not scene_dirs:
            raise ValueError("no scenes given (did you run make_teacher_labels.py?)")
        self.scene_dirs = scene_dirs
        self.H, self.W = target_hw(img_size, aspect)
        self.conf_drop_quantile = conf_drop_quantile
        self.cache_labels = cache_labels
        self._cache = {}

    def __len__(self):
        return len(self.scene_dirs)

    def _labels(self, i):
        if i in self._cache:
            return self._cache[i]
        z = np.load(os.path.join(self.scene_dirs[i], "labels.npz"))
        lab = {k: z[k] for k in z.files}
        if self.cache_labels:
            self._cache[i] = lab
        return lab

    def _crop_resize(self, img: torch.Tensor, depth: torch.Tensor, conf: torch.Tensor, K: np.ndarray):
        """Center-crop to the target aspect, then resize to (self.H, self.W). Adjusts K accordingly."""
        _, H0, W0 = img.shape
        a = self.H / self.W
        if H0 / W0 > a:  # too tall -> crop height
            Hc, Wc = int(round(W0 * a)), W0
        else:            # too wide -> crop width
            Hc, Wc = H0, int(round(H0 / a))
        y0, x0 = (H0 - Hc) // 2, (W0 - Wc) // 2
        img = img[:, y0:y0 + Hc, x0:x0 + Wc]
        depth = depth[y0:y0 + Hc, x0:x0 + Wc]
        conf = conf[y0:y0 + Hc, x0:x0 + Wc]

        sx, sy = self.W / Wc, self.H / Hc
        K = K.copy()
        K[0, 2] -= x0
        K[1, 2] -= y0
        K[0, :] *= sx
        K[1, :] *= sy

        img = F.interpolate(img[None], (self.H, self.W), mode="bilinear", antialias=True, align_corners=False)[0]
        # nearest for depth: never invent depth values between a foreground and background pixel
        depth = F.interpolate(depth[None, None], (self.H, self.W), mode="nearest")[0, 0]
        conf = F.interpolate(conf[None, None], (self.H, self.W), mode="nearest")[0, 0]
        return img.clamp(0, 1), depth, conf, K

    def __getitem__(self, key):
        scene_idx, S, seed = key
        rng = np.random.default_rng(seed)
        lab = self._labels(scene_idx)
        n = lab["extrinsics"].shape[0]  # frames in this scene (images/000.jpg ...)
        # All items in a batch must have the same S; if a scene is too short, repeat frames.
        frames = rng.choice(n, size=S, replace=n < S)  # frames[0] becomes the reference camera

        imgs, depths, confs, Ks = [], [], [], []
        for f in frames:
            path = os.path.join(self.scene_dirs[scene_idx], "images", f"{f:03d}.jpg")
            img = torch.from_numpy(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
            d = torch.from_numpy(lab["depth"][f].astype(np.float32))
            c = torch.from_numpy(lab["depth_conf"][f].astype(np.float32))
            img, d, c, K = self._crop_resize(img, d, c, lab["intrinsics"][f])
            imgs.append(img); depths.append(d); confs.append(c); Ks.append(K)

        images = torch.stack(imgs)
        depth = torch.stack(depths)
        conf = torch.stack(confs)
        intrinsics = torch.from_numpy(np.stack(Ks)).float()
        extrinsics = torch.from_numpy(lab["extrinsics"][frames]).float()

        # Mask: valid depth AND teacher reasonably confident (drop the least-confident fraction).
        valid = torch.isfinite(depth) & (depth > 1e-6)
        mask = valid.clone()
        if self.conf_drop_quantile > 0 and valid.any():
            vals = conf[valid].float()
            vals = vals[:: max(1, vals.numel() // 1_000_000)]  # torch.quantile has an input-size limit
            thr = torch.quantile(vals, self.conf_drop_quantile)
            mask &= conf >= thr

        cam_points = depth_to_cam_points(depth, intrinsics)
        world_points = cam_to_world(cam_points, extrinsics)
        return {
            "images": images,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "depths": depth,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": mask,
            "seq_name": os.path.basename(self.scene_dirs[scene_idx]),
        }


def depth_to_cam_points(depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """depth (S,H,W), K (S,3,3) -> camera-frame points (S,H,W,3)."""
    S, H, W = depth.shape
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    fx, fy = K[:, 0, 0].view(S, 1, 1), K[:, 1, 1].view(S, 1, 1)
    cx, cy = K[:, 0, 2].view(S, 1, 1), K[:, 1, 2].view(S, 1, 1)
    x = (u[None] - cx) * depth / fx
    y = (v[None] - cy) * depth / fy
    return torch.stack([x, y, depth], dim=-1)


def cam_to_world(cam_points: torch.Tensor, extrinsics: torch.Tensor) -> torch.Tensor:
    """cam_points (S,H,W,3), extrinsics cam-from-world (S,3,4) -> world points (S,H,W,3)."""
    c2w = closed_form_inverse_se3(extrinsics)  # (S,4,4)
    R, t = c2w[:, :3, :3], c2w[:, :3, 3]
    return torch.einsum("sij,shwj->shwi", R, cam_points) + t[:, None, None, :]


def collate(items: List[dict]) -> dict:
    batch = {k: torch.stack([it[k] for it in items]) for k in items[0] if k != "seq_name"}
    batch["seq_name"] = [it["seq_name"] for it in items]
    ext, camp, wp, dep = normalize_camera_extrinsics_and_points_batch(
        extrinsics=batch["extrinsics"], cam_points=batch["cam_points"], world_points=batch["world_points"],
        depths=batch["depths"], point_masks=batch["point_masks"],
    )
    batch.update(extrinsics=ext, cam_points=camp, world_points=wp, depths=dep)
    return batch


class ClipBatchSampler(Sampler):
    """Infinite sampler. Every batch uses one frame count S ~ U[min_frames, max_frames] and
    batch size max(1, max_images // S), so the number of images per batch stays roughly constant.
    (Like upstream's dynamic batching, simplified.)"""

    def __init__(self, num_scenes: int, min_frames: int, max_frames: int, max_images: int,
                 seed: int = 0, long_clip_prob: float = 0.0, long_clip_frames: int = 24):
        self.num_scenes = num_scenes
        self.min_frames, self.max_frames = min_frames, max_frames
        self.max_images = max_images
        self.long_clip_prob, self.long_clip_frames = long_clip_prob, long_clip_frames
        self.rng = random.Random(seed)

    def __iter__(self) -> Iterator[list]:
        while True:
            if self.long_clip_prob > 0 and self.rng.random() < self.long_clip_prob:
                S = self.long_clip_frames
            else:
                S = self.rng.randint(self.min_frames, self.max_frames)
            B = max(1, self.max_images // S)
            yield [(self.rng.randrange(self.num_scenes), S, self.rng.randrange(2**31)) for _ in range(B)]

    def __len__(self):
        return 2**31


def fixed_eval_keys(num_scenes: int, num_frames: int, clips_per_scene: int = 1, seed: int = 123):
    rng = random.Random(seed)
    return [(i, num_frames, rng.randrange(2**31)) for i in range(num_scenes) for _ in range(clips_per_scene)]
