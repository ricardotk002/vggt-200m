"""Evaluation metrics: relative camera pose accuracy (AUC@30, like VGGT/Co3D) and depth accuracy.

When targets are teacher labels, these measure agreement with VGGT-1B, not accuracy against ground truth.
"""
from __future__ import annotations

import math

import torch

from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def _rel_poses(ext: torch.Tensor):
    """ext: (S,3,4) cam-from-world. Returns R_rel (P,3,3), t_rel (P,3) for all pairs i<j (cam_i -> cam_j)."""
    S = ext.shape[0]
    i, j = torch.triu_indices(S, S, offset=1)
    R, t = ext[:, :3, :3], ext[:, :3, 3]
    R_rel = R[j] @ R[i].transpose(-1, -2)
    t_rel = t[j] - (R_rel @ t[i][..., None])[..., 0]
    return R_rel, t_rel


def rotation_angle_deg(R_pred, R_gt):
    cos = ((R_pred.transpose(-1, -2) @ R_gt).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))


def translation_angle_deg(t_pred, t_gt, ambiguity=True, eps=1e-12):
    cos = (t_pred * t_gt).sum(-1) / (t_pred.norm(dim=-1) * t_gt.norm(dim=-1) + eps)
    ang = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))
    return torch.minimum(ang, 180 - ang) if ambiguity else ang


def pose_errors(pred_ext: torch.Tensor, gt_ext: torch.Tensor):
    """Per-pair relative rotation error and relative translation-direction error, in degrees."""
    Rp, tp = _rel_poses(pred_ext.double())
    Rg, tg = _rel_poses(gt_ext.double())
    return rotation_angle_deg(Rp, Rg), translation_angle_deg(tp, tg)


def auc(errors: torch.Tensor, max_threshold: int = 30) -> float:
    """Mean over integer thresholds 1..max of the fraction of pairs with error < threshold."""
    if errors.numel() == 0:
        return float("nan")
    th = torch.arange(1, max_threshold + 1, dtype=errors.dtype, device=errors.device)
    return (errors[None, :] < th[:, None]).float().mean().item()


def depth_metrics(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> dict:
    """pred/gt (S,H,W), mask (S,H,W) bool. Raw metrics plus metrics after median scale alignment."""
    p, g = pred[mask].double(), gt[mask].double()
    if g.numel() == 0:
        return {}
    p = p.clamp(min=1e-6)
    out = {}
    for tag, pp in (("", p), ("_aligned", p * torch.median(g / p))):
        out[f"depth_absrel{tag}"] = ((pp - g).abs() / g).mean().item()
        out[f"depth_delta1{tag}"] = (torch.maximum(pp / g, g / pp) < 1.25).double().mean().item()
    return out


@torch.no_grad()
def clip_metrics(preds: dict, batch: dict, b: int = 0) -> dict:
    """Metrics for batch element b. preds from the model; batch from data.collate (normalized)."""
    out = {}
    H, W = batch["images"].shape[-2:]
    if "pose_enc" in preds:
        pred_ext, _ = pose_encoding_to_extri_intri(preds["pose_enc"][b:b + 1].float().cpu(), (H, W))
        rre, rta = pose_errors(pred_ext[0], batch["extrinsics"][b].cpu())
        err = torch.maximum(rre, rta)
        out.update(auc30=auc(err, 30), auc10=auc(err, 10), rre_med=rre.median().item(), rta_med=rta.median().item())
        pred_fov = preds["pose_enc"][b, :, 7:].float().cpu()
        from vggt.utils.pose_enc import extri_intri_to_pose_encoding
        gt_fov = extri_intri_to_pose_encoding(batch["extrinsics"][b:b + 1].cpu(), batch["intrinsics"][b:b + 1].cpu(), (H, W))[0, :, 7:]
        out["fov_err_deg"] = torch.rad2deg((pred_fov - gt_fov).abs()).mean().item()
    if "depth" in preds:
        out.update(depth_metrics(preds["depth"][b, ..., 0].float().cpu(), batch["depths"][b].cpu(),
                                 batch["point_masks"][b].cpu()))
    return out


def mean_dicts(ds):
    keys = sorted({k for d in ds for k in d})
    return {k: sum(d[k] for d in ds if k in d and not math.isnan(d[k])) / max(1, sum(1 for d in ds if k in d and not math.isnan(d[k]))) for k in keys}
