"""Render point clouds (.ply from predict.py) as an orbiting video, side by side, like the VGGT teaser.

    python render_video.py points.ply teacher_points.ply --labels student teacher --out compare.mp4
Needs ffmpeg on PATH (and scipy for the point-spacing estimate).
Each panel is framed on its own cloud. Points are drawn as squares sized from the cloud's point
spacing and their depth, with a z-buffer, at 2x resolution and then downsampled.
"""
import argparse
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree


def read_ply(path):
    b = open(path, "rb").read()
    i = b.index(b"end_header\n") + len(b"end_header\n")
    r = np.frombuffer(b[i:], dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    return r["p"].astype(np.float32), r["c"]


def rot(yaw, pitch):
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    return Rx @ Ry


class Panel:
    def __init__(self, p, c, W, H, ss, max_points):
        if len(p) > max_points:  # keep rendering time bounded
            keep = np.random.default_rng(0).choice(len(p), max_points, replace=False)
            p, c = p[keep], c[keep]
        self.center = np.median(p, 0)
        d = np.linalg.norm(p - self.center, axis=1)
        inside = d <= np.percentile(d, 99.5)  # drop the farthest stray points
        self.p, self.c = p[inside], c[inside]
        self.radius = np.percentile(d[inside], 95)
        self.dist = self.radius * 2.6
        self.W, self.H, self.ss = W * ss, H * ss, ss
        self.focal = 0.5 * min(self.W, self.H) * self.dist / self.radius
        sample = self.p[np.random.default_rng(1).choice(len(self.p), min(20000, len(self.p)), replace=False)]
        self.spacing = float(np.median(cKDTree(self.p).query(sample, k=2)[0][:, 1]))

    def render(self, R):
        W, H = self.W, self.H
        q = (self.p - self.center) @ R.T
        z = q[:, 2] + self.dist
        ok = z > 1e-3
        q, z, col = q[ok], z[ok], self.c[ok]
        u = np.round(self.focal * q[:, 0] / z + W / 2).astype(np.int64)
        v = np.round(self.focal * q[:, 1] / z + H / 2).astype(np.int64)
        size = np.clip(np.ceil(1.5 * self.focal * self.spacing / z), 1, 4 * self.ss).astype(np.int64)
        order = np.argsort(-z)  # far first: within a pass, later (nearer) writes win
        u, v, z, col, size = u[order], v[order], z[order], col[order], size[order]
        zbuf = np.full(H * W, np.inf, np.float32)
        img = np.full((H * W, 3), 255, np.uint8)
        for du in range(size.max()):
            for dv in range(size.max()):
                m = (size > max(du, dv)) & (u + du >= 0) & (u + du < W) & (v + dv >= 0) & (v + dv < H)
                idx = (v[m] + dv) * W + (u[m] + du)
                zp = np.full(H * W, np.inf, np.float32)
                cp = np.empty((H * W, 3), np.uint8)
                zp[idx], cp[idx] = z[m], col[m]
                win = zp < zbuf
                zbuf[win], img[win] = zp[win], cp[win]
        img = Image.fromarray(img.reshape(H, W, 3)).resize((W // self.ss, H // self.ss), Image.BOX)
        return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plys", nargs="+")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--out", default="compare.mp4")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", type=int, nargs=2, default=[640, 480], help="W H of each panel")
    ap.add_argument("--yaw", type=float, default=35, help="orbit swing, degrees left/right")
    ap.add_argument("--max_points", type=int, default=1_500_000)
    args = ap.parse_args()
    W, H = args.size
    labels = args.labels or args.plys
    panels = [Panel(*read_ply(f), W, H, ss=2, max_points=args.max_points) for f in args.plys]

    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W * len(panels)}x{H}", "-r", str(args.fps), "-i", "-",
                           "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "18", args.out],
                          stdin=subprocess.PIPE)
    for t in range(args.frames):
        a = 2 * np.pi * t / args.frames
        R = rot(np.radians(args.yaw) * np.sin(a), np.radians(-25 + 10 * np.cos(a)))
        row = []
        for panel, name in zip(panels, labels):
            im = panel.render(R)
            ImageDraw.Draw(im).text((12, 10), name, fill=(0, 0, 0))
            row.append(np.asarray(im))
        ff.stdin.write(np.concatenate(row, 1).tobytes())
        if t % 30 == 0:
            print(f"frame {t}/{args.frames}", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
