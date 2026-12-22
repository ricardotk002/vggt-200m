"""Train VGGT-Small by distilling VGGT-1B outputs (precomputed by make_teacher_labels.py).

Single device:
    python train.py --out runs/stageA --img_size 224 --steps 20000   # data: data/teacher/train
Stage B (high-res fine-tune from stage A weights):
    python train.py --data ... --out runs/stageB --init_from runs/stageA/ckpt_last.pt \
        --img_size 518 --max_frames 24 --lr 5e-5 --freeze_tokenizer_steps 0 --steps 5000
Sanity check (should drive the loss down on a single batch):
    python train.py --data ... --out runs/overfit --overfit_one_batch --steps 300
"""
import argparse
import csv
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader

from dataset import (TEACHER_DIR, ClipBatchSampler, TeacherLabelDataset, collate, fixed_eval_keys, split_scenes)

TEACHER_TRAIN = os.path.join(TEACHER_DIR, "train")
from metrics import clip_metrics, mean_dicts
from model import STUDENT_PRESETS, VGGTSmall, build_student
from losses import MultitaskLoss


def parse_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--data", default=TEACHER_TRAIN, help="teacher-labeled scenes (searched recursively)")
    g.add_argument("--num_val_scenes", type=int, default=2)
    g.add_argument("--oversample", nargs="*", default=[], metavar="NAME=K",
                   help="repeat the training scenes of data folder NAME K times (e.g. blendedmvs=8)")
    g.add_argument("--img_size", type=int, default=224, help="image width (height = width * aspect)")
    g.add_argument("--aspect", type=float, default=0.75)
    g.add_argument("--min_frames", type=int, default=2)
    g.add_argument("--max_frames", type=int, default=8)
    g.add_argument("--long_clip_prob", type=float, default=0.0, help="prob. of a long clip (--long_clip_frames)")
    g.add_argument("--long_clip_frames", type=int, default=24)
    g.add_argument("--max_images", type=int, default=32, help="images per step per device (B = max_images // S)")
    g.add_argument("--conf_drop_quantile", type=float, default=0.2, help="ignore the least-confident teacher pixels")
    g.add_argument("--num_workers", type=int, default=4)
    g = ap.add_argument_group("model")
    g.add_argument("--preset", default="s512x24", choices=list(STUDENT_PRESETS))
    g.add_argument("--no_pretrained_tokenizer", action="store_true")
    g.add_argument("--point_head", action="store_true", help="train the auxiliary point-map head")
    g.add_argument("--init_from", default=None, help="load model weights only (e.g. stage A -> stage B)")
    g = ap.add_argument_group("optim")
    g.add_argument("--steps", type=int, default=20000)
    g.add_argument("--lr", type=float, default=2e-4)
    g.add_argument("--min_lr_ratio", type=float, default=0.01)
    g.add_argument("--warmup_steps", type=int, default=1000)
    g.add_argument("--weight_decay", type=float, default=0.05)
    g.add_argument("--tokenizer_lr_mult", type=float, default=0.1)
    g.add_argument("--freeze_tokenizer_steps", type=int, default=2000, help="tokenizer lr = 0 for these steps")
    g.add_argument("--grad_clip", type=float, default=1.0)
    g.add_argument("--accum", type=int, default=1)
    g.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    g = ap.add_argument_group("loss")
    g.add_argument("--camera_weight", type=float, default=5.0)
    g.add_argument("--depth_weight", type=float, default=1.0)
    g.add_argument("--point_weight", type=float, default=1.0)
    g = ap.add_argument_group("run")
    g.add_argument("--out", required=True)
    g.add_argument("--log_every", type=int, default=20)
    g.add_argument("--val_every", type=int, default=1000)
    g.add_argument("--val_frames", type=int, default=8)
    g.add_argument("--save_every", type=int, default=1000)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--device", default=None)
    g.add_argument("--overfit_one_batch", action="store_true")
    return ap.parse_args()


# ----------------------------------------------------------------------------- setup helpers
def pick_device(arg):
    if arg:
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def amp_dtype(mode, device):
    dev = device.split(":")[0]
    if mode == "none" or (mode == "auto" and dev != "cuda"):
        return None
    if mode == "fp16":
        return torch.float16
    if mode == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def lr_factor(step, args):
    if step < args.warmup_steps:
        return (step + 1) / args.warmup_steps
    p = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
    return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def build_optimizer(model, args):
    tok_ids = {id(p) for p in model.tokenizer_parameters()}
    groups = {"tok_decay": [], "tok_no_decay": [], "decay": [], "no_decay": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim < 2 or "token" in name or "pos_embed" in name
        key = ("tok_" if id(p) in tok_ids else "") + ("no_decay" if no_decay else "decay")
        groups[key].append(p)
    param_groups = []
    for key, ps in groups.items():
        if ps:
            param_groups.append({"params": ps, "weight_decay": 0.0 if "no_decay" in key else args.weight_decay,
                                 "is_tokenizer": key.startswith("tok_"), "lr": args.lr})
    return torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))


def set_lr(opt, step, args):
    f = lr_factor(step, args)
    for g in opt.param_groups:
        mult = 1.0
        if g["is_tokenizer"]:
            mult = 0.0 if step < args.freeze_tokenizer_steps else args.tokenizer_lr_mult
        g["lr"] = args.lr * f * mult
    return args.lr * f


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def save_ckpt(path, model, opt, step, args):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "model_config": model.config, "optimizer": opt.state_dict(),
                "step": step, "args": vars(args)}, tmp)
    os.replace(tmp, path)


class Logger:
    def __init__(self, out):
        self.f = open(os.path.join(out, "metrics.csv"), "a", newline="")
        self.w = csv.writer(self.f)
        if self.f.tell() == 0:
            self.w.writerow(["step", "split", "key", "value"])

    def log(self, step, split, d):
        for k, v in d.items():
            self.w.writerow([step, split, k, f"{v:.6g}"])
        self.f.flush()


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    # ---- data
    train_dirs, val_dirs = split_scenes(args.data, args.num_val_scenes, seed=0)
    if not train_dirs:
        raise SystemExit(f"no teacher-labeled scenes under {args.data} (run make_teacher_labels.py first)")
    for spec in args.oversample:
        name, k = spec.split("=")
        group = [d for d in train_dirs if os.path.relpath(d, args.data).split(os.sep)[0] == name]
        if not group:
            raise SystemExit(f"--oversample: no training scenes under {args.data}/{name}")
        train_dirs = train_dirs + group * (int(k) - 1)
        print(f"oversample {name}: {len(group)} scenes x{k}")
    print(f"scenes: {len(train_dirs)} train / " + ", ".join(f"{len(v)} val {k}" for k, v in val_dirs.items()))
    ds_kw = dict(img_size=args.img_size, aspect=args.aspect, conf_drop_quantile=args.conf_drop_quantile)
    train_ds = TeacherLabelDataset(train_dirs, **ds_kw)
    sampler = ClipBatchSampler(len(train_ds), args.min_frames, args.max_frames, args.max_images,
                               seed=args.seed, long_clip_prob=args.long_clip_prob,
                               long_clip_frames=args.long_clip_frames)
    loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate, num_workers=args.num_workers,
                        pin_memory=device.startswith("cuda"), persistent_workers=args.num_workers > 0)
    val_sets = {name: TeacherLabelDataset(dirs, **ds_kw) for name, dirs in val_dirs.items()}

    # ---- model
    model = build_student(args.preset, pretrained_tokenizer=not args.no_pretrained_tokenizer and not args.init_from,
                          enable_point=args.point_head)
    if args.init_from:
        sd = torch.load(args.init_from, map_location="cpu", weights_only=False)["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"init_from {args.init_from}: missing={len(missing)} unexpected={len(unexpected)}")
    model.to(device)
    print(f"student {args.preset}: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params on {device}")

    opt = build_optimizer(model, args)
    start_step = 0
    last = os.path.join(args.out, "ckpt_last.pt")
    if os.path.exists(last):  # auto-resume
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = ck["step"]
        print(f"resumed from {last} at step {start_step}")

    loss_fn = MultitaskLoss(
        camera=dict(weight=args.camera_weight, loss_type="l1"),
        depth=dict(weight=args.depth_weight, gradient_loss_fn="grad", valid_range=0.98),
        point=dict(weight=args.point_weight, gradient_loss_fn="normal", valid_range=0.98) if args.point_head else None,
    )
    adtype = amp_dtype(args.amp, device)
    scaler = torch.amp.GradScaler("cuda", enabled=adtype == torch.float16)
    logger = Logger(args.out)
    print(f"amp={adtype} accum={args.accum}")

    # ---- loop
    it = iter(loader)
    fixed_batch = next(it) if args.overfit_one_batch else None
    model.train()
    t0, n_img, meter = time.time(), 0, {}
    for step in range(start_step, args.steps):
        lr = set_lr(opt, step, args)
        for micro in range(args.accum):
            batch = fixed_batch if fixed_batch is not None else next(it)
            batch = to_device(batch, device)
            with torch.autocast(device.split(":")[0], dtype=adtype, enabled=adtype is not None):
                preds = model(batch["images"])
            losses = loss_fn(preds, batch)
            scaler.scale(losses["objective"] / args.accum).backward()
            n_img += batch["images"].shape[0] * batch["images"].shape[1]
            for k, v in losses.items():
                if torch.is_tensor(v):
                    meter[k] = meter.get(k, 0.0) + v.item() / args.accum

        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        if (step + 1) % args.log_every == 0:
            dt = time.time() - t0
            avg = {k: v / args.log_every for k, v in meter.items()}
            avg.update(lr=lr, grad_norm=float(gnorm), img_per_s=n_img / dt)
            logger.log(step + 1, "train", avg)
            print(f"step {step+1:6d} | loss {avg['objective']:.4f} | cam {avg.get('loss_camera', 0):.4f} "
                  f"| depth {avg.get('loss_reg_depth', 0):.4f} | gnorm {float(gnorm):.2f} | lr {lr:.2e} "
                  f"| {avg['img_per_s']:.1f} img/s", flush=True)
            t0, n_img, meter = time.time(), 0, {}

        if val_sets and ((step + 1) % args.val_every == 0 or step + 1 == args.steps):
            for name, val_ds in val_sets.items():  # logged as val_co3d_full, val_dl3dv, ...
                vm = validate(model, val_ds, loss_fn, device, adtype, args)
                logger.log(step + 1, f"val_{name}", vm)
                print(f"  val_{name} | " + " | ".join(f"{k} {v:.4f}" for k, v in vm.items()), flush=True)
            model.train()

        if ((step + 1) % args.save_every == 0 or step + 1 == args.steps):
            save_ckpt(last, model, opt, step + 1, args)


@torch.no_grad()
def validate(model, val_ds, loss_fn, device, adtype, args):
    model.eval()
    results = []
    for key in fixed_eval_keys(len(val_ds), args.val_frames, clips_per_scene=2):
        batch = to_device(collate([val_ds[key]]), device)
        with torch.autocast(device.split(":")[0], dtype=adtype, enabled=adtype is not None):
            preds = model(batch["images"])
        losses = loss_fn(preds, batch)
        m = {f"loss_{k}" if not k.startswith("loss") else k: v.item() for k, v in losses.items() if torch.is_tensor(v)}
        m.update(clip_metrics(preds, batch))
        results.append(m)
    return mean_dicts(results)


if __name__ == "__main__":
    main()
