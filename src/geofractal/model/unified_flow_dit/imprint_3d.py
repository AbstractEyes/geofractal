"""
Core 3D Imprint Organ, Looseness-Tapered Injectors & Permanent Geometric Spine Head
===================================================================================

Permanent first-class peer to `LuciaSceneDocumentEncoder` / `ZeroBornSceneConditioningBlock`
inside `UnifiedFlowDiT`, designed from Stage 0 empirical diagnostics:

  1. Muon-Native 2D Shared Encoder (`CoreImprint3DEncoder`):
     - Patchifies the 16-channel deterministic 3D structural undertone `[B, 16, H_lat, W_lat]`
       in canonical `(C, p, p)` order (`64` dims/patch) once per forward pass.
     - Uses genuine 2D `Linear` channel-mixing blocks paired with lightweight depthwise 3x3
       spatial convolutions so >90% of interior parameters ride `torch.optim.Muon` (eliminating
       the 4D-Conv2d Adam fallback & `erank = 3.6` low-rank collapse observed in the prototype).
  2. Looseness-Aware Multi-Depth Zero-Born Injectors (`Imprint3DInjector`):
     - Injects shared 3D geometry at `early` (post-`patch_in`), `mid` (`L // 2`, right *after*
       the geometric spine head reads `h_mid`), and `late` (`3L // 4`).
     - Conditioned on `(t_emb, looseness_emb)` where `looseness in [0, 1]` controls both feature
       modulation and a smooth cosine noise-band taper (`looseness_sigma_gate`):
         * `looseness = 0.00`: full 3D lock down to `t = 0.20`, tapering cleanly to `0` at `t = 0.05`.
         * `looseness = 0.40`: coarse silhouette lock for `t >= 0.42`, releasing by `t = 0.25`.
         * `looseness = 0.75`: high-noise blob volume anchor (`t >= 0.61`), stepping completely out
           of the way by `t = 0.42` so text/scene control freely morphs blobs into real shapes!
     - Strict zero-born, bias-free `out_proj` (Adam `wd = 0.0`) + literal `scale == 0.0` exact skip.
  3. Permanent Geometric Spine Head (`CoreSubPredictor3DHead`, strict `fp32`):
     - Reads `h_mid` before mid-layer injection to predict `(depth_inv, normals_cam, fg_mask_logit)`
       via Muon-native 2D projections + `PixelShuffle(2)` (no transposed-conv checkerboarding).
     - Anchors the main DiT trunk against flow-only low-rank drift and provides zero-extra-model
       blind RGB 3D perception at runtime.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rotary_find import RMSNorm, fp32_guard


UNDERTONE_CHANNELS = 16


@dataclass
class CoreImprint3DConfig:
    """Configuration for the permanent Core 3D Imprint organ inside `UnifiedFlowDiT`."""

    in_channels: int = UNDERTONE_CHANNELS
    inner_dim: int = 384
    patch_size: int = 2
    encoder_layers: int = 2
    mlp_ratio: float = 2.0
    inject_early: bool = True
    mid_layer_idx: Optional[int] = None
    late_layer_idx: Optional[int] = None
    with_subpredictor: bool = True
    use_looseness_taper: bool = True
    # Empirically calibrated from Sheet G1 Gate Probe + Apache-2.0 feeler:
    # l=0.00 -> [0.05, 0.20] amp=1.00 (exact 3D lock); l=0.75 -> [0.59, 0.77] amp=0.825 (creative morph)
    taper_lo_base: float = 0.05
    taper_lo_slope: float = 0.72
    taper_hi_base: float = 0.20
    taper_hi_slope: float = 0.76
    taper_amp_min: float = 0.70
    auto_attenuate_edges: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def patchify_undertone_4d(u: torch.Tensor, patch_size: int) -> Tuple[torch.Tensor, int, int]:
    """Canonical `(C, p, p)` patchify matching `UnifiedFlowDiT` C007 token ordering."""
    B, C, H, W = u.shape
    p = int(patch_size)
    if H % p != 0 or W % p != 0:
        raise ValueError(f"Undertone spatial size {(H, W)} must be divisible by patch_size={p}")
    gh, gw = H // p, W // p
    tok = u.reshape(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(B, gh * gw, C * p * p)
    return tok, gh, gw


def looseness_sigma_gate(
    t: torch.Tensor,
    looseness: torch.Tensor | float,
    *,
    lo_base: float = 0.05,
    lo_slope: float = 0.72,
    hi_base: float = 0.20,
    hi_slope: float = 0.76,
    amp_min: float = 0.70,
) -> torch.Tensor:
    """Smooth cosine noise-band gate `[B, 1, 1]` in `[0, 1]` driven by `(t, looseness)`.

    Calibrated from Stage 0 + Sheet G1 Gate Probe:
      - `looseness = 0.00`: full 1.0 down to `t = 0.20`, tapering smoothly to `0.0` at `t = 0.05`.
      - `looseness = 0.40`: coarse silhouette lock for `t >= 0.50`, releasing by `t = 0.34`.
      - `looseness = 0.75`: high-noise blob volume anchor (`t >= 0.77`, amp `0.825`), stepping out
        by `t = 0.59` so text/scene control freely morphs blobs into real shapes!
    """
    tf = t.float().reshape(-1)
    if isinstance(looseness, torch.Tensor):
        lf = looseness.to(device=tf.device, dtype=torch.float32).reshape(-1)
        if lf.numel() == 1 and tf.numel() > 1:
            lf = lf.expand_as(tf)
    else:
        lf = torch.full_like(tf, float(looseness))
    lf = lf.clamp(0.0, 1.0)
    t_lo = float(lo_base) + float(lo_slope) * lf
    t_hi = float(hi_base) + float(hi_slope) * lf
    span = (t_hi - t_lo).clamp_min(1e-4)
    u = ((tf - t_lo) / span).clamp(0.0, 1.0)
    gate = 0.5 * (1.0 - torch.cos(math.pi * u))
    # Smooth amplitude release for high looseness (l > 0.40 -> linearly down to amp_min at l = 1.0)
    amp_drop = (1.0 - float(amp_min)) * ((lf - 0.40) / 0.60).clamp(0.0, 1.0)
    amp = (1.0 - amp_drop).clamp(0.0, 1.0)
    return (gate * amp)[:, None, None]


class LoosenessEmbedder(nn.Module):
    """Sinusoidal continuous embedder for `looseness in [0, 1]` -> `time_dim`."""

    def __init__(self, out_dim: int, freq_dim: int = 64):
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.out_dim = int(out_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, self.out_dim, bias=True),
            nn.SiLU(),
            nn.Linear(self.out_dim, self.out_dim, bias=True),
        )
        # Zero-born output so looseness=0 starts smoothly synchronized with time_embed
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, looseness: torch.Tensor | float, batch_size: int, device: torch.device) -> torch.Tensor:
        if isinstance(looseness, torch.Tensor):
            lf = looseness.to(device=device, dtype=torch.float32).reshape(-1)
            if lf.numel() == 1 and batch_size > 1:
                lf = lf.expand(batch_size)
        else:
            lf = torch.full((batch_size,), float(looseness), device=device, dtype=torch.float32)
        lf = lf.clamp(0.0, 1.0)
        half = self.freq_dim // 2
        with fp32_guard(device):
            freqs = torch.exp(
                -math.log(1000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half - 1, 1)
            )
            args = lf[:, None] * 100.0 * freqs[None, :]
            emb = torch.cat((args.cos(), args.sin()), dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class _MuonSpatialTokenBlock(nn.Module):
    """Depthwise 3x3 local spatial context + Muon-native 2D Squared-ReLU channel-mixing block."""

    def __init__(self, dim: int, mlp_ratio: float = 2.0):
        super().__init__()
        self.dim = int(dim)
        hid = int(round(self.dim * float(mlp_ratio)))
        self.norm_sp = RMSNorm(self.dim)
        self.dw_conv = nn.Conv2d(self.dim, self.dim, kernel_size=3, padding=1, groups=self.dim, bias=True)
        self.norm_ch = RMSNorm(self.dim)
        # Genuine 2D linear matrices -> stepped by torch.optim.Muon!
        self.w1 = nn.Linear(self.dim, hid, bias=False)
        self.w2 = nn.Linear(hid, self.dim, bias=False)

    def forward(self, x: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        B, N, D = x.shape
        h_sp = self.norm_sp(x).transpose(1, 2).reshape(B, D, gh, gw)
        h_sp = self.dw_conv(h_sp).flatten(2).transpose(1, 2)
        x = x + h_sp
        x = x + self.w2(F.relu(self.w1(self.norm_ch(x))).square())
        return x


class CoreImprint3DEncoder(nn.Module):
    """Shared Muon-native 2D spatial encoder converting 16-ch 3D undertone -> `[B, gh*gw, inner_dim]`."""

    def __init__(self, config: CoreImprint3DConfig):
        super().__init__()
        self.config = config
        self.in_channels = int(config.in_channels)
        self.inner_dim = int(config.inner_dim)
        self.patch_size = int(config.patch_size)
        patch_in_dim = self.in_channels * self.patch_size * self.patch_size

        self.in_norm = RMSNorm(patch_in_dim)
        # Genuine 2D matrix -> stepped by torch.optim.Muon (keeps all 16 channels alive!)
        self.in_proj = nn.Linear(patch_in_dim, self.inner_dim, bias=False)
        self.blocks = nn.ModuleList(
            [_MuonSpatialTokenBlock(self.inner_dim, mlp_ratio=config.mlp_ratio) for _ in range(int(config.encoder_layers))]
        )
        self.out_norm = RMSNorm(self.inner_dim)

    def forward(
        self,
        undertone: torch.Tensor,
        gh: int,
        gw: int,
        looseness: Optional[torch.Tensor | float] = None,
    ) -> torch.Tensor:
        """Encode `[B, 16, H_lat, W_lat]` -> `[B, gh*gw, inner_dim]` once per forward pass.

        When `config.auto_attenuate_edges` is enabled and `looseness > 0.35`, smoothly attenuates
        sharp silhouette channels (`grad_depth` ch 4:6 and `clay_luma` ch 15:16) down to `0.0` by
        `looseness = 0.80` (empirically proven on Sheet G1 to unlock clean blob-to-shape morphing).
        """
        u = undertone.to(device=self.in_proj.weight.device, dtype=self.in_proj.weight.dtype)
        if u.ndim == 3:
            u = u.unsqueeze(0)
        exp_h, exp_w = int(gh) * self.patch_size, int(gw) * self.patch_size
        if u.shape[-2:] != (exp_h, exp_w):
            u = F.interpolate(u, size=(exp_h, exp_w), mode="area")
        if bool(getattr(self.config, "auto_attenuate_edges", False)) and looseness is not None and u.shape[1] >= 16:
            B = u.shape[0]
            if isinstance(looseness, torch.Tensor):
                lf = looseness.to(device=u.device, dtype=torch.float32).reshape(-1)
                if lf.numel() == 1 and B > 1:
                    lf = lf.expand(B)
            else:
                lf = torch.full((B,), float(looseness), device=u.device, dtype=torch.float32)
            edge_keep = (1.0 - ((lf.clamp(0.0, 1.0) - 0.35) / 0.45).clamp(0.0, 1.0)).to(u.dtype)
            ch_mult = torch.ones((B, u.shape[1], 1, 1), device=u.device, dtype=u.dtype)
            ch_mult[:, 4:6] = edge_keep[:, None, None, None]
            ch_mult[:, 15:16] = edge_keep[:, None, None, None]
            u = u * ch_mult
        tok, _, _ = patchify_undertone_4d(u, self.patch_size)
        h = self.in_proj(self.in_norm(tok))
        for blk in self.blocks:
            h = blk(h, int(gh), int(gw))
        return self.out_norm(h)

    @staticmethod
    def pool_cluster_slots(
        feat_tok: torch.Tensor,
        token_cluster_map: torch.Tensor,
        max_clusters: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool spatial 3D features into `max_clusters` depth-ordered object slot tokens `[B, K, D]` + valid mask.

        Fully branchless and vectorized (zero GPU->CPU syncs, `torch.compile`-clean).
        """
        B, N, D = feat_tok.shape
        K = int(max_clusters)
        cm = token_cluster_map.to(device=feat_tok.device, dtype=torch.long).reshape(B, N)
        in_range = (cm >= 1) & (cm <= K)
        idx = (cm - 1).clamp(0, max(0, K - 1))
        one_hot = F.one_hot(idx, num_classes=K).to(dtype=torch.float32) * in_range.to(dtype=torch.float32).unsqueeze(-1)
        counts = one_hot.sum(dim=1)  # [B, K]
        valid = counts > 0.5
        denom = counts.clamp_min(1.0).unsqueeze(-1)
        feat_sum = torch.einsum("bnk,bnd->bkd", one_hot, feat_tok.float())
        slots = (feat_sum / denom).to(dtype=feat_tok.dtype)
        slots = slots * valid.unsqueeze(-1).to(dtype=feat_tok.dtype)
        return slots, valid


class Imprint3DInjector(nn.Module):
    """Per-depth zero-born 3D residual injector with Muon-native 2D adapter + `(t, looseness)` modulation."""

    def __init__(
        self,
        inner_dim: int,
        hidden_dim: int,
        time_dim: int,
    ):
        super().__init__()
        self.inner_dim = int(inner_dim)
        self.hidden_dim = int(hidden_dim)
        self.time_dim = int(time_dim)

        self.in_norm = RMSNorm(self.inner_dim)
        # Genuine 2D interior matrix -> stepped by Muon so early/mid/late specialize independently!
        self.proj_in = nn.Linear(self.inner_dim, self.inner_dim, bias=False)
        # Zero-born modulation & residual write-back -> strictly stepped by Adam (wd=0)!
        self.time_looseness_mod = nn.Linear(self.time_dim, 2 * self.inner_dim, bias=True)
        nn.init.zeros_(self.time_looseness_mod.weight)
        nn.init.zeros_(self.time_looseness_mod.bias)

        self.out_proj = nn.Linear(self.inner_dim, self.hidden_dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(
        self,
        h: torch.Tensor,
        feat_3d: Optional[torch.Tensor],
        *,
        cond_time_emb: Optional[torch.Tensor] = None,
        sigma_gate: Optional[torch.Tensor] = None,
        scale: float = 1.0,
        return_delta: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if feat_3d is None or float(scale) == 0.0:
            return (h, None) if return_delta else h

        tok = F.silu(self.proj_in(self.in_norm(feat_3d.to(self.proj_in.weight.dtype))))
        if cond_time_emb is not None:
            shift, mod_s = self.time_looseness_mod(F.silu(cond_time_emb.to(tok.dtype))).chunk(2, dim=-1)
            tok = tok * (1.0 + mod_s[:, None, :]) + shift[:, None, :]
        delta = self.out_proj(tok).to(dtype=h.dtype)
        if sigma_gate is not None:
            delta = delta * sigma_gate.to(device=delta.device, dtype=delta.dtype)
        if float(scale) != 1.0:
            delta = delta * float(scale)
        out = h + delta
        if return_delta:
            return out, delta
        return out


class CoreSubPredictor3DHead(nn.Module):
    """Permanent mid-layer geometric spine organ predicting `(depth_inv, normals_cam, fg_mask_logit)` in strict `fp32`.

    Uses Muon-native 2D projections + `PixelShuffle(patch_size)` (no transposed-conv checkerboarding).
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        inner_dim: int = 384,
        patch_size: int = 2,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.inner_dim = int(inner_dim)
        self.patch_size = int(patch_size)
        p2 = self.patch_size * self.patch_size
        # Ensure up_channels is divisible by patch_size^2 cleanly
        self.up_out_ch = max(32, (self.inner_dim // 4))
        self.pre_shuffle_ch = self.up_out_ch * p2

        self.in_norm = RMSNorm(self.hidden_dim)
        # Interior 2D projections -> Muon!
        self.in_proj = nn.Linear(self.hidden_dim, self.inner_dim, bias=False)
        self.mid_norm = RMSNorm(self.inner_dim)
        self.mid_proj = nn.Linear(self.inner_dim, self.pre_shuffle_ch, bias=False)
        self.pixel_shuffle = nn.PixelShuffle(self.patch_size)
        self.dw_refine = nn.Conv2d(self.up_out_ch, self.up_out_ch, kernel_size=3, padding=1, groups=self.up_out_ch, bias=True)
        # Final 5-channel readout -> Adam (wd=0): [depth_logit(1), normal_xyz(3), fg_mask_logit(1)]
        self.head = nn.Conv2d(self.up_out_ch, 5, kernel_size=1, bias=True)

    def forward(self, h_mid: torch.Tensor, gh: int, gw: int) -> Dict[str, torch.Tensor]:
        B, N, D = h_mid.shape
        ctx = torch.autocast("cuda", enabled=False) if h_mid.device.type == "cuda" else nullcontext()
        with ctx:
            w_dt = self.in_proj.weight.dtype
            x = F.silu(self.in_proj(self.in_norm(h_mid.to(w_dt))))
            x = F.silu(self.mid_proj(self.mid_norm(x)))
            feat = x.transpose(1, 2).reshape(B, self.pre_shuffle_ch, int(gh), int(gw))
            up = self.pixel_shuffle(feat)
            up = up + F.silu(self.dw_refine(up))
            raw = self.head(up).float()  # strict fp32 outputs
            depth_inv = torch.sigmoid(raw[:, 0:1])
            normals = F.normalize(raw[:, 1:4], dim=1, eps=1e-6)
            fg_logit = raw[:, 4:5]
            return {
                "depth_inv": depth_inv,
                "normals_cam": normals,
                "fg_mask_logit": fg_logit,
                "fg_mask_prob": torch.sigmoid(fg_logit),
            }


def compute_subpredictor_3d_loss(
    pred: Dict[str, torch.Tensor],
    undertone_gt: torch.Tensor,
    *,
    depth_weight: float = 1.0,
    normal_weight: float = 0.5,
    mask_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Supervise `CoreSubPredictor3DHead` from the ground-truth 16-ch exact 3D undertone."""
    gt = undertone_gt.float()
    if gt.shape[-2:] != pred["depth_inv"].shape[-2:]:
        gt = F.interpolate(gt, size=pred["depth_inv"].shape[-2:], mode="area")
    gt_depth = ((gt[:, 0:1] + 1.0) * 0.5).clamp(0.0, 1.0)
    gt_norm = F.normalize(gt[:, 1:4], dim=1, eps=1e-6)
    gt_fg = gt[:, 6:7].clamp(0.0, 1.0)

    l_depth = F.l1_loss(pred["depth_inv"], gt_depth)
    cos_sim = (pred["normals_cam"] * gt_norm).sum(dim=1).clamp(-1.0, 1.0)
    l_norm = (1.0 - cos_sim).mean()
    l_bce = F.binary_cross_entropy_with_logits(pred["fg_mask_logit"], gt_fg)
    p_fg = pred["fg_mask_prob"]
    inter = (p_fg * gt_fg).sum(dim=(1, 2, 3))
    denom = p_fg.sum(dim=(1, 2, 3)) + gt_fg.sum(dim=(1, 2, 3)) + 1e-5
    l_dice = (1.0 - (2.0 * inter + 1e-5) / denom).mean()
    l_mask = 0.5 * l_bce + 0.5 * l_dice

    total = float(depth_weight) * l_depth + float(normal_weight) * l_norm + float(mask_weight) * l_mask
    return {
        "loss_3d": total,
        "loss_depth": l_depth,
        "loss_normal": l_norm,
        "loss_mask": l_mask,
    }


def is_imprint3d_readout_or_scalar(name: str, param: torch.Tensor) -> bool:
    """True for write-backs, modulation gates, 1D/4D conv/norm/bias params that MUST stay on Adam (`wd=0`)."""
    if param.ndim != 2:
        return True
    low = name.lower()
    if (
        low.endswith(".out_proj.weight")
        or low.endswith(".s2b_out_proj.weight")
        or low.endswith(".b2s_out_proj.weight")
        or low.endswith(".b2s_global_proj.weight")
        or low.endswith(".s2b_film.weight")
        or low.endswith(".global_ada.weight")
        or low.endswith(".head.weight")
    ):
        return True
    if any(
        k in low
        for k in (
            "time_looseness_mod",
            "looseness_embed",
            "slot_geom_proj",
            "slot_id_emb",
            "role_emb",
            "facet_emb",
            "prov_emb",
            "facet_query_emb",
            "level_emb",
            "level_facet_gate",
            "norm",
            "bias",
            "dw_conv",
            "dw_refine",
        )
    ):
        return True
    return False


def build_core_imprint3d_param_groups(
    model: nn.Module,
    *,
    trunk_lr: float = 0.0,
    imprint3d_lr: float = 2e-4,
    scene_lr: float = 0.0,
    coop_lr: float = 0.0,
    train_find_gain: bool = False,
    muon_lr_ratio: float = 3.0,
    trunk_muon_lr: Optional[float] = None,
    imprint3d_muon_lr: Optional[float] = None,
    scene_muon_lr: Optional[float] = None,
    coop_muon_lr: Optional[float] = None,
    weight_decay: float = 0.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build differential `muon_adam_readout` parameter groups for Stage A (frozen trunk) or Stage B (unfrozen trunk).

    Routes interior 2D matrices of `imprint3d_*`, `scene_*`, `scene_blob_bridge`, and `trunk` to Muon at
    independent learning rates (e.g. `trunk_muon = 0.25x`, `imprint3d/scene/coop_muon = 1.0x`), while keeping
    every residual write-back (`out_proj`, `s2b_out_proj`, `b2s_out_proj`, `b2s_global_proj`, `s2b_film`,
    `global_ada`, `patch_out`, `final_ada`, `time_looseness_mod`, `head`), norm, bias, embedding, and
    depthwise conv strictly on Adam (`wd = 0.0`).
    """
    imprint_prefixes = (
        "imprint3d_encoder.",
        "imprint3d_encoder_p1.",
        "imprint3d_injectors.",
        "imprint3d_subpredictor.",
        "imprint3d_subpredictor_p1.",
        "imprint3d_looseness_embed.",
    )
    coop_prefixes = ("scene_blob_bridge.",)
    scene_prefixes = ("scene_encoder.", "scene_conditioners.", "cond_bridge.scene_fusers.")
    no_muon_kw = ("emb", "codebook", "norm", "bias", "gain", "scale", "gate", "alpha", "phase", "carrier", "chord")

    buckets: Dict[Tuple[str, float, float, bool], List[nn.Parameter]] = {}
    manifest: Dict[str, List[str]] = {
        "imprint3d_muon": [],
        "imprint3d_adam": [],
        "scene_muon": [],
        "scene_adam": [],
        "coop_muon": [],
        "coop_adam": [],
        "trunk_muon": [],
        "trunk_adam": [],
    }
    param_counts = {k: 0 for k in manifest}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        low = name.lower()
        if ".find_gain" in low:
            if not train_find_gain:
                continue
            lr_fg = float(coop_lr) if float(coop_lr) > 0.0 else float(imprint3d_lr)
            if lr_fg <= 0.0:
                continue
            key_m = "coop_adam" if float(coop_lr) > 0.0 else "imprint3d_adam"
            manifest[key_m].append(name)
            param_counts[key_m] += int(p.numel())
            buckets.setdefault((key_m, lr_fg, 0.0, False), []).append(p)
            continue
        if ".scene_fusion." in low and float(scene_lr) <= 0.0:
            continue

        if low.startswith(imprint_prefixes):
            if float(imprint3d_lr) <= 0.0:
                continue
            use_muon = not is_imprint3d_readout_or_scalar(name, p)
            if use_muon:
                lr_val = float(imprint3d_muon_lr) if imprint3d_muon_lr is not None else float(imprint3d_lr) * float(muon_lr_ratio)
                key_m = "imprint3d_muon"
            else:
                lr_val = float(imprint3d_lr)
                key_m = "imprint3d_adam"
            wd_val = 0.0
        elif low.startswith(coop_prefixes):
            if float(coop_lr) <= 0.0:
                continue
            use_muon = not is_imprint3d_readout_or_scalar(name, p)
            if use_muon:
                lr_val = float(coop_muon_lr) if coop_muon_lr is not None else float(coop_lr) * float(muon_lr_ratio)
                key_m = "coop_muon"
            else:
                lr_val = float(coop_lr)
                key_m = "coop_adam"
            wd_val = 0.0
        elif low.startswith(scene_prefixes) or ".scene_fusers." in low:
            if float(scene_lr) <= 0.0:
                continue
            use_muon = not is_imprint3d_readout_or_scalar(name, p)
            if use_muon:
                lr_val = float(scene_muon_lr) if scene_muon_lr is not None else float(scene_lr) * float(muon_lr_ratio)
                key_m = "scene_muon"
            else:
                lr_val = float(scene_lr)
                key_m = "scene_adam"
            wd_val = 0.0
        else:
            if float(trunk_lr) <= 0.0:
                continue
            is_trunk_readout = (
                low.endswith(".out_proj.weight")
                or low.startswith("patch_out.")
                or low.startswith("patch_out_p1.")
                or low.startswith("final_ada.")
                or low.startswith("patch_in.")
                or low.startswith("patch_in_p1.")
                or ".time_embed." in low
            )
            use_muon = (p.ndim == 2) and (not is_trunk_readout) and (not any(k in low for k in no_muon_kw))
            if use_muon:
                lr_val = float(trunk_muon_lr) if trunk_muon_lr is not None else float(trunk_lr) * float(muon_lr_ratio)
                key_m = "trunk_muon"
                wd_val = float(weight_decay)
            else:
                lr_val = float(trunk_lr)
                key_m = "trunk_adam"
                wd_val = 0.0

        manifest[key_m].append(name)
        param_counts[key_m] += int(p.numel())
        buckets.setdefault((key_m, lr_val, wd_val, use_muon), []).append(p)

    groups: List[Dict[str, Any]] = []
    for (tag, lr_val, wd_val, use_muon), plist in buckets.items():
        groups.append(
            {
                "name": tag,
                "params": plist,
                "lr": lr_val,
                "weight_decay": wd_val,
                "muon": use_muon,
            }
        )

    i3d_total = param_counts["imprint3d_muon"] + param_counts["imprint3d_adam"]
    coop_total = param_counts["coop_muon"] + param_counts["coop_adam"]
    stats = {
        "param_counts": param_counts,
        "imprint3d_muon_fraction": round(param_counts["imprint3d_muon"] / max(1, i3d_total), 4),
        "coop_muon_fraction": round(param_counts["coop_muon"] / max(1, coop_total), 4),
        "manifest": manifest,
    }
    return groups, stats


def build_core_imprint3d_normuon_optimizer(
    model: nn.Module,
    *,
    trunk_lr: float = 0.0,
    imprint3d_lr: float = 2e-4,
    scene_lr: float = 0.0,
    coop_lr: float = 0.0,
    train_find_gain: bool = False,
    muon_lr_ratio: float = 3.0,
    trunk_muon_lr: Optional[float] = None,
    imprint3d_muon_lr: Optional[float] = None,
    scene_muon_lr: Optional[float] = None,
    coop_muon_lr: Optional[float] = None,
    weight_decay: float = 0.0,
    ns_steps: int = 8,
    normuon_beta2: float = 0.95,
    samuon: bool = False,
    samuon_gamma: float = 2.0,
    samuon_rank: int = 16,
    samuon_warmup_steps: int = 400,
    compute_dtype: str = "bf16",
    **optim_kwargs: Any,
) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
    """Construct a drop-in `geolip_svd_triton.NorMuonNS8` optimizer on differential `muon_adam_readout` groups.

    Preserves every audited routing and zero-weight-decay guarantee of `build_core_imprint3d_param_groups`
    (interior 2D transport matrices ride NorMuon NS_8; zero-born readouts, norms, biases, embeddings,
    and gates ride decoupled AdamW with `wd = 0.0`).
    """
    try:
        from geolip_svd_triton import NorMuonNS8
    except ImportError as exc:
        raise ImportError(
            "build_core_imprint3d_normuon_optimizer requires geolip-svd-triton. "
            "Install with: pip install 'geofractal[triton-svd]' or "
            "pip install git+https://github.com/AbstractEyes/geolip-svd-triton.git"
        ) from exc

    groups, stats = build_core_imprint3d_param_groups(
        model,
        trunk_lr=trunk_lr,
        imprint3d_lr=imprint3d_lr,
        scene_lr=scene_lr,
        coop_lr=coop_lr,
        train_find_gain=train_find_gain,
        muon_lr_ratio=muon_lr_ratio,
        trunk_muon_lr=trunk_muon_lr,
        imprint3d_muon_lr=imprint3d_muon_lr,
        scene_muon_lr=scene_muon_lr,
        coop_muon_lr=coop_muon_lr,
        weight_decay=weight_decay,
    )
    opt = NorMuonNS8(
        groups,
        ns_steps=ns_steps,
        normuon_beta2=normuon_beta2,
        samuon=samuon,
        samuon_gamma=samuon_gamma,
        samuon_rank=samuon_rank,
        samuon_warmup_steps=samuon_warmup_steps,
        compute_dtype=compute_dtype,
        **optim_kwargs,
    )
    return opt, stats

