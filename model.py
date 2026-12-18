"""VGGT-Small: a ~200M-parameter student version of VGGT.

Reuses the upstream building blocks (Aggregator, CameraHead, DPTHead) and changes only:
  * the tokenizer: a smaller DINOv2 (ViT-S/B), plus a linear projection to the aggregator width
  * the aggregator: width (embed_dim), number of alternating rounds (depth) and heads
  * the camera head: projects the 2*embed_dim camera token down before its trunk. Without this,
    the trunk runs at 2*embed_dim, and 4 blocks at 1024 already cost ~50M params.
  * the DPT heads: narrower feature channels
  * no tracking head
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn

from vggt.models.aggregator import Aggregator
from vggt.heads.camera_head import CameraHead
from vggt.heads.dpt_head import DPTHead

DINO_DIMS = {
    "dinov2_vits14_reg": 384,
    "dinov2_vitb14_reg": 768,
    "dinov2_vitl14_reg": 1024,
}
DINO_URLS = {
    "dinov2_vits14_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth",
    "dinov2_vitb14_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
    "dinov2_vitl14_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
}

# Named configurations (params: s512x24 192.2M, s640x15 188.9M, b512x15 200.1M; +~4.5M with point head).
STUDENT_PRESETS = {
    # Main plan: same depth as VGGT (24 alternating rounds = 48 blocks), half the width.
    "s512x24": dict(tokenizer="dinov2_vits14_reg", embed_dim=512, depth=24, num_heads=8,
                    cam_dim=512, cam_depth=4, cam_heads=8,
                    dpt_features=128, dpt_out_channels=(64, 128, 256, 256)),
    # Same-param alternative: wider and shallower. Cheaper global attention (fewer layers x d).
    "s640x15": dict(tokenizer="dinov2_vits14_reg", embed_dim=640, depth=15, num_heads=10,
                    cam_dim=512, cam_depth=4, cam_heads=8,
                    dpt_features=128, dpt_out_channels=(64, 128, 256, 256)),
    # Bigger tokenizer, smaller aggregator.
    "b512x15": dict(tokenizer="dinov2_vitb14_reg", embed_dim=512, depth=15, num_heads=8,
                    cam_dim=512, cam_depth=4, cam_heads=8,
                    dpt_features=128, dpt_out_channels=(64, 128, 256, 256)),
    # Tiny config for smoke tests / debugging on a laptop (no pretrained download).
    "debug": dict(tokenizer="conv", embed_dim=128, depth=2, num_heads=2,
                  cam_dim=128, cam_depth=1, cam_heads=2,
                  dpt_features=32, dpt_out_channels=(16, 32, 64, 64)),
}


def scaled_layer_indices(depth: int) -> List[int]:
    """VGGT-1B reads DPT features from rounds (4, 11, 17, 23) of 24. Keep the same relative positions."""
    if depth == 24:
        return [4, 11, 17, 23]
    idx = [round(i * (depth - 1) / 23) for i in (4, 11, 17, 23)]
    # make strictly increasing (matters only for very shallow debug models)
    for k in range(1, 4):
        idx[k] = max(idx[k], idx[k - 1] + 1) if depth >= 4 else idx[k]
    return [min(i, depth - 1) for i in idx]


class ProjectedTokenizer(nn.Module):
    """DINOv2 ViT -> patch tokens -> Linear(vit_dim -> embed_dim)."""

    def __init__(self, vit: nn.Module, out_dim: int):
        super().__init__()
        self.vit = vit
        self.proj = nn.Linear(vit.embed_dim, out_dim) if vit.embed_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.vit(x)  # dict, see DinoVisionTransformer.forward_features
        return self.proj(out["x_norm_patchtokens"])


class SmallAggregator(Aggregator):
    """Upstream Aggregator, but allows tokenizer width != embed_dim."""

    def __build_patch_embed__(self, patch_embed, img_size, patch_size, num_register_tokens, embed_dim=1024, **kw):
        super().__build_patch_embed__(patch_embed, img_size, patch_size, num_register_tokens,
                                      embed_dim=embed_dim, **kw)
        if "conv" not in patch_embed:
            self.patch_embed = ProjectedTokenizer(self.patch_embed, embed_dim)


class ProjectedCameraHead(CameraHead):
    """Upstream CameraHead with a Linear(dim_in -> dim) in front, so the trunk runs at a smaller width."""

    def __init__(self, dim_in: int, dim: int, trunk_depth: int = 4, num_heads: int = 8):
        super().__init__(dim_in=dim, trunk_depth=trunk_depth, num_heads=num_heads)
        self.in_proj = nn.Linear(dim_in, dim) if dim_in != dim else nn.Identity()

    def forward(self, aggregated_tokens_list: list, num_iterations: int = 4) -> list:
        tokens = aggregated_tokens_list[-1]
        pose_tokens = self.token_norm(self.in_proj(tokens[:, :, 0]))
        return self.trunk_fn(pose_tokens, num_iterations)


class VGGTSmall(nn.Module):
    def __init__(
        self,
        tokenizer: str = "dinov2_vits14_reg",
        embed_dim: int = 512,
        depth: int = 24,
        num_heads: int = 8,
        cam_dim: int = 512,
        cam_depth: int = 4,
        cam_heads: int = 8,
        dpt_features: int = 128,
        dpt_out_channels: Sequence[int] = (64, 128, 256, 256),
        enable_camera: bool = True,
        enable_depth: bool = True,
        enable_point: bool = False,
        img_size: int = 518,
        patch_size: int = 14,
    ):
        super().__init__()
        self.config = dict(tokenizer=tokenizer, embed_dim=embed_dim, depth=depth, num_heads=num_heads,
                           cam_dim=cam_dim, cam_depth=cam_depth, cam_heads=cam_heads,
                           dpt_features=dpt_features, dpt_out_channels=list(dpt_out_channels),
                           enable_camera=enable_camera, enable_depth=enable_depth, enable_point=enable_point,
                           img_size=img_size, patch_size=patch_size)
        self.tokenizer_name = tokenizer
        layer_idx = scaled_layer_indices(depth)

        self.aggregator = SmallAggregator(
            img_size=img_size, patch_size=patch_size, embed_dim=embed_dim, depth=depth,
            num_heads=num_heads, patch_embed=tokenizer, cached_layer_indices=tuple(layer_idx),
        )
        dim2 = 2 * embed_dim  # heads see concat(frame tokens, global tokens)
        dpt_kw = dict(dim_in=dim2, patch_size=patch_size, features=dpt_features,
                      out_channels=list(dpt_out_channels), intermediate_layer_idx=layer_idx)

        self.camera_head = ProjectedCameraHead(dim2, cam_dim, cam_depth, cam_heads) if enable_camera else None
        self.depth_head = DPTHead(output_dim=2, activation="exp", conf_activation="expp1", **dpt_kw) if enable_depth else None
        # Point-map head: auxiliary training target only. At inference use unproject(depth, camera).
        self.point_head = DPTHead(output_dim=4, activation="inv_log", conf_activation="expp1", **dpt_kw) if enable_point else None

    # ------------------------------------------------------------------ helpers
    def tokenizer_parameters(self):
        return self.aggregator.patch_embed.vit.parameters() if hasattr(self.aggregator.patch_embed, "vit") else iter(())

    def load_pretrained_tokenizer(self, verbose: bool = True) -> None:
        """Load DINOv2 (with registers) weights into the tokenizer ViT."""
        if self.tokenizer_name not in DINO_URLS:
            if verbose:
                print(f"[tokenizer] '{self.tokenizer_name}' has no pretrained weights; training from scratch")
            return
        sd = torch.hub.load_state_dict_from_url(DINO_URLS[self.tokenizer_name], map_location="cpu")
        missing, unexpected = self.aggregator.patch_embed.vit.load_state_dict(sd, strict=False)
        missing = [k for k in missing if k != "mask_token"]
        if verbose:
            print(f"[tokenizer] loaded {self.tokenizer_name}: missing={missing} unexpected={unexpected}")
        if missing:
            raise RuntimeError(f"DINOv2 weights did not match the tokenizer: missing {missing}")

    # ------------------------------------------------------------------ forward
    def forward(self, images: torch.Tensor) -> dict:
        """images: [S,3,H,W] or [B,S,3,H,W] in [0,1]; H, W multiples of 14.

        Returns the same keys as upstream VGGT (pose_enc, pose_enc_list, depth, depth_conf,
        and world_points / world_points_conf if the point head is enabled).
        """
        if images.dim() == 4:
            images = images.unsqueeze(0)

        tokens_list, patch_start_idx = self.aggregator(images)
        preds = {}
        # Heads run in fp32, as in upstream.
        with torch.autocast(device_type=images.device.type, enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(tokens_list)
                preds["pose_enc"] = pose_enc_list[-1]
                preds["pose_enc_list"] = pose_enc_list
            if self.depth_head is not None:
                preds["depth"], preds["depth_conf"] = self.depth_head(
                    tokens_list, images=images, patch_start_idx=patch_start_idx)
            if self.point_head is not None:
                preds["world_points"], preds["world_points_conf"] = self.point_head(
                    tokens_list, images=images, patch_start_idx=patch_start_idx)
        return preds


def build_student(preset: str = "s512x24", pretrained_tokenizer: bool = True, **overrides) -> VGGTSmall:
    cfg = dict(STUDENT_PRESETS[preset])
    cfg.update(overrides)
    model = VGGTSmall(**cfg)
    if pretrained_tokenizer:
        model.load_pretrained_tokenizer()
    return model


def load_student_checkpoint(path: str, map_location="cpu") -> VGGTSmall:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = VGGTSmall(**ckpt["model_config"])
    model.load_state_dict(ckpt["model"])
    return model
