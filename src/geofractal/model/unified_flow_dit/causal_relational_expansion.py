"""
Causal Relational Multirotary SVD Expansion (CRME-v1) for UnifiedFlowDiT
========================================================================

Zero-born, snap-in / snap-out in-trunk expansion unifying:
  1. `geofractal` `feat/svd-attention` (`SVDAttentionComponent` + `DecoupledMultiRotary`):
     - Exact `(-u_k, -v_k)` odd sign-preserving linear `spectral_chordal` (`r = 32`)
       alternating with unit-sphere `polar_chordal` (output-side fused Triton Polar,
       ALWAYS ending the stack on `polar_chordal` per `SVD096` Law 3 & `SVD099` Law W5-1).
     - 4-band `DecoupledMultiRotary` (`head_dim = 64` = `32` pairs):
       `axial2d (16p, golden_irrational) | content (6p) | address (6p, 3-level simplex) | key (4p, FHRR)`.
     - Exact `fp64` non-comparative hyperbolic `aleph_candidate_weights(u)` yielding
       bit-exact `0.0` off-domain write leakage at any roster size.
  2. `geolip-svd-triton v0.2.2`:
     - Singularity-free Triton thin-SVD / Polar (`N <= 32`, `1/(s_i + s_j)` backward).
     - `NorMuonNS8` + Norm-Matched `Triton-SAMuon-16` (`beta2 = 0.95`) on interior 2D
       transport weights + strict `FP32 Adam` (`wd = 0.0`) on zero-born readouts/gates.
     - `OnlineWhitenedBlockProcrustesLoss` for Oracle-3D-to-Blind Relational Distillation
       inside the shared `1024`-dim trunk stream (honoring `Task 19` Boundaries A & B).
  3. `chicken-run-v2.1` Autopsy & Grounding Discipline:
     - Attaches at mid/late depths `[12, 14, 16, 18, 20, 23]` (skipping `L00..L09` niche
       collision locus; `L00..L11` have zero upstream gradient when trunk is frozen!).
     - Direct `scene_cond` K/V cross-attention bypasses `v2.1-r3`'s AdamW-starved `global_ada`
       and inert `scene_fusers` without mutating a single trunk weight.
     - Smooth raised-cosine crossfaded domain noise windows (`xfade = 0.06`, `E4b`).
     - Bit-exact `scale = 0.0` snap-out, fail-closed `trunk_fingerprint` + `parent_ckpt_sha256`
       admission, and built-in causal falsification toggles (`wrong_mask`, `disable_band`,
       `swap_entity_keys`).

Copyright 2026 AbstractPhil / Abstract Powered Research
Licensed under the Apache License, Version 2.0
"""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from geofractal.router.components.multirotary_component import (
    DecoupledMultiRotary,
    RotaryBandSpec,
    aleph_candidate_weights,
)
from geofractal.router.components.svd_attention_component import (
    _safe_polar,
    _topk_thin_svd,
)

from .mask_experts import apply_mask_control_mode, expand_tiny_mask_halo
from .rotary_find import RMSNorm, fp32_guard


DEFAULT_CAUSAL_DOMAINS: Tuple[str, ...] = (
    "hands",
    "pose_limbs",
    "multi_entity",
    "niche_contact",
)

DEFAULT_DOMAIN_NOISE_WINDOWS: Dict[str, Tuple[float, float]] = {
    "hands": (0.00, 0.78),
    "pose_limbs": (0.25, 1.00),
    "multi_entity": (0.30, 1.00),
    "niche_contact": (0.12, 0.92),
}

DOMAIN_TO_SIMPLEX_DIGIT: Dict[str, int] = {
    "hands": 0,
    "pose_limbs": 1,
    "niche_contact": 2,
    "multi_entity": 3,
    "general": 4,
}


def smooth_noise_window(
    t: torch.Tensor,
    lo: float,
    hi: float,
    xfade: float = 0.06,
) -> torch.Tensor:
    """Raised-cosine crossfaded noise window in `[0, 1]` for rectified-flow timestep `t`.

    - When `lo <= 0.0`, stays flat `1.0` all the way down to `t = 0.0`.
    - When `hi >= 1.0`, stays flat `1.0` all the way up to `t = 1.0`.
    - Otherwise crossfades smoothly over width `xfade` centered at `lo` / `hi`.
    """
    tf = t.float()
    half = max(1e-4, 0.5 * float(xfade))
    if float(lo) <= 0.0:
        w_lo = torch.ones_like(tf)
    else:
        u_lo = ((tf - (float(lo) - half)) / (2.0 * half)).clamp(0.0, 1.0)
        w_lo = 0.5 - 0.5 * torch.cos(math.pi * u_lo)
    if float(hi) >= 1.0:
        w_hi = torch.ones_like(tf)
    else:
        u_hi = (((float(hi) + half) - tf) / (2.0 * half)).clamp(0.0, 1.0)
        w_hi = 0.5 - 0.5 * torch.cos(math.pi * u_hi)
    return (w_lo * w_hi).clamp(0.0, 1.0)


def noise_stage_bucket(t: torch.Tensor) -> torch.Tensor:
    """Map continuous timestep `t in [0, 1]` to simplex Level-1 digit (`0=HIGH, 1=MID, 2=LOW`)."""
    tf = t.float()
    out = torch.full(tf.shape, 2, dtype=torch.long, device=tf.device)
    out = torch.where(tf >= 0.35, torch.ones_like(out), out)
    out = torch.where(tf >= 0.75, torch.zeros_like(out), out)
    return out


def build_crme_multirotary(
    head_dim: int = 64,
    *,
    key_vocab: int = 32,
    rel_kind: str = "golden_irrational",
    name: str = "crme_multirotary",
) -> DecoupledMultiRotary:
    """Construct the exact 4-band `DecoupledMultiRotary` for `CRME-v1` (`head_dim = 64 -> 32` pairs):

      - `axial2d`: 16 pairs (`8` row + `8` col, `golden_irrational` matching `chicken-run-v2`)
      - `content`:  6 pairs (unturned `omega = 0` semantic/anatomy matching)
      - `address`:  6 pairs (`3` simplex levels x `2` pairs -> exact radix-5 `5^3 = 125` compartments)
      - `key`:      4 pairs (FHRR `key_same`, content-free entity/instance binding)

    Scales gracefully to smaller even `head_dim >= 32` for fast CPU unit tests.
    """
    P = int(head_dim) // 2
    if head_dim % 2 != 0 or P < 16:
        raise ValueError(f"build_crme_multirotary requires even head_dim >= 32, got {head_dim}")
    if P == 32:
        p_ax, p_cont, p_addr, p_key = 16, 6, 6, 4
        levels = 3
    else:
        # Proportional scaling for smaller test head_dims (e.g. head_dim=32 -> P=16)
        p_ax = max(4, (P // 2 // 2) * 2)
        p_key = max(2, P // 8)
        p_addr = max(4, ((P // 5) // 2) * 2)
        levels = 3 if (p_addr >= 6 and p_addr % 3 == 0) else 2
        if p_addr % levels != 0:
            p_addr = levels * max(2, p_addr // levels)
        p_cont = P - p_ax - p_addr - p_key
        if p_cont < 2:
            diff = 2 - p_cont
            p_ax = max(4, p_ax - ((diff + 1) // 2) * 2)
            p_cont = P - p_ax - p_addr - p_key
    bands = [
        RotaryBandSpec("axial2d", "relative_2d", p_ax, role="context", freq_kind=rel_kind),
        RotaryBandSpec("content", "content", p_cont, role="content"),
        RotaryBandSpec("address", "address", p_addr, role="routing", levels=levels),
        RotaryBandSpec("key", "key_same", p_key, role="routing", vocab_size=int(key_vocab), key_reach=1),
    ]
    return DecoupledMultiRotary(name, head_dim=int(head_dim), bands=bands)


@dataclass
class CausalRelationalExpansionConfig:
    """Serializable configuration for one snappable `CRME-v1` expansion bundle."""

    name: str = "crme_v1"
    domains: Tuple[str, ...] = DEFAULT_CAUSAL_DOMAINS
    layer_indices: Tuple[int, ...] = (12, 14, 16, 18, 20, 23)
    layer_modes: Tuple[str, ...] = (
        "spectral_chordal",
        "polar_chordal",
        "spectral_chordal",
        "polar_chordal",
        "spectral_chordal",
        "polar_chordal",
    )
    gate_layer_idx: int = 11
    dim: int = 1024
    attn_dim: int = 512
    num_heads: int = 8
    cond_dim: Optional[int] = 2048
    scene_dim: Optional[int] = 1024
    time_dim: int = 1024
    ffn_mult: float = 2.0
    gate_hidden_dim: int = 256
    svd_rank: int = 32
    polar_block_size: int = 32
    noise_xfade: float = 0.06
    domain_noise_windows: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_DOMAIN_NOISE_WINDOWS)
    )
    num_entity_slots: int = 8
    halo_min_tokens: int = 2
    halo_radius: int = 1
    gate_init_tau: float = 0.5
    use_triton: bool = True
    fast_sdpa: bool = True
    enforce_polar_last: bool = True

    def __post_init__(self) -> None:
        self.domains = tuple(str(d).strip().lower() for d in self.domains)
        if not self.domains:
            raise ValueError("CausalRelationalExpansionConfig.domains must be non-empty")
        self.layer_indices = tuple(int(i) for i in self.layer_indices)
        self.layer_modes = tuple(str(m).strip().lower() for m in self.layer_modes)
        if len(self.layer_indices) != len(self.layer_modes):
            raise ValueError("layer_indices and layer_modes must have identical length")
        if not self.layer_indices:
            raise ValueError("layer_indices must be non-empty")
        if self.gate_layer_idx >= min(self.layer_indices):
            raise ValueError(
                f"gate_layer_idx ({self.gate_layer_idx}) must be < min(layer_indices) ({min(self.layer_indices)})"
            )
        valid_modes = {"spectral_chordal", "polar_chordal"}
        for m in self.layer_modes:
            if m not in valid_modes:
                raise ValueError(f"Unsupported CRME layer mode {m!r}; expected one of {sorted(valid_modes)}")
        if self.enforce_polar_last and self.layer_modes[-1] != "polar_chordal":
            raise ValueError(
                f"SVD096 Law 3 violation: hybrid stack must end on 'polar_chordal', got {self.layer_modes[-1]!r}"
            )
        if self.attn_dim % self.num_heads != 0:
            raise ValueError(f"attn_dim ({self.attn_dim}) must be divisible by num_heads ({self.num_heads})")
        hd = self.attn_dim // self.num_heads
        if hd < 32 or hd % 2 != 0:
            raise ValueError(f"head_dim ({hd}) must be even and >= 32 for 4-band DecoupledMultiRotary")
        norm_win: Dict[str, Tuple[float, float]] = {}
        for dom in self.domains:
            lo, hi = self.domain_noise_windows.get(dom, DEFAULT_DOMAIN_NOISE_WINDOWS.get(dom, (0.0, 1.0)))
            norm_win[dom] = (float(lo), float(hi))
        self.domain_noise_windows = norm_win

    @property
    def head_dim(self) -> int:
        return self.attn_dim // self.num_heads

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["domains"] = list(self.domains)
        d["layer_indices"] = list(self.layer_indices)
        d["layer_modes"] = list(self.layer_modes)
        d["domain_noise_windows"] = {k: [float(v[0]), float(v[1])] for k, v in self.domain_noise_windows.items()}
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CausalRelationalExpansionConfig":
        d = dict(data)
        d["domains"] = tuple(d.get("domains", DEFAULT_CAUSAL_DOMAINS))
        d["layer_indices"] = tuple(int(i) for i in d.get("layer_indices", (12, 14, 16, 18, 20, 23)))
        d["layer_modes"] = tuple(str(m) for m in d.get("layer_modes", ("spectral_chordal", "polar_chordal") * 3))
        if "domain_noise_windows" in d and isinstance(d["domain_noise_windows"], Mapping):
            d["domain_noise_windows"] = {
                str(k): (float(v[0]), float(v[1])) for k, v in d["domain_noise_windows"].items()
            }
        return cls(**d)


@dataclass
class CausalRoutingState:
    """Per-forward routing state emitted once at `gate_layer_idx` and shared across all expansion layers."""

    write_gate: torch.Tensor              # [B, N] effective write gate in [0, 1] (bit-exact 0.0 off-domain)
    domain_weights: torch.Tensor          # [B, N, K] fp32 Aleph weights (or GT weights during teacher-forcing)
    aleph_weights: torch.Tensor           # [B, N, K] pure predicted fp32 Aleph weights (for BCE/Dice supervision)
    aleph_base: torch.Tensor              # [B, N] pure predicted fp32 Aleph rest/base weight
    domain_logits: torch.Tensor           # [B, N, K] fp32 raw gate logits (for stable BCEWithLogits supervision)
    entity_logits: torch.Tensor           # [B, N, E] fp32 entity-slot logits (for CE supervision)
    entity_ids: torch.Tensor              # [B, N] long entity slot IDs in [0, E-1]
    addr_digits: torch.Tensor             # [B, N, L_addr] long simplex address digits
    noise_weights: torch.Tensor           # [B, K] fp32 crossfaded noise window weights
    grid_hw: Tuple[int, int]              # (gh, gw) spatial token grid


class AlephCausalGateHead(nn.Module):
    """Shared mid-layer (`L11 -> L12`) self-addressed Hyperbolic Aleph gate & entity-slot predictor.

    Reads frozen trunk `h_mid` (`[B, N, D]`), `t_emb` (`[B, T]`), and pooled text `cond` (`[B, L, C]`)
    to predict:
      1. Non-comparative `fp64` Hyperbolic Aleph domain weights `w_k(x, y)` (bit-exact `0.0` where
         `logit_k <= tau_k`, exact `tanh(u_k)` for a single active domain at any roster size `K`).
      2. Entity-slot IDs (`0..E-1`) for mask-free FHRR `key_same` causal relational binding.
    """

    def __init__(
        self,
        dim: int,
        num_domains: int,
        num_entity_slots: int = 8,
        *,
        cond_dim: Optional[int] = 2048,
        time_dim: int = 1024,
        hidden_dim: int = 256,
        init_tau: float = 0.5,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_domains = int(num_domains)
        self.num_entity_slots = int(num_entity_slots)
        self.cond_dim = int(cond_dim) if cond_dim is not None else None
        self.hidden_dim = int(hidden_dim)

        self.norm_h = RMSNorm(self.dim)
        self.h_proj = nn.Linear(self.dim, self.hidden_dim, bias=True)
        self.t_proj = nn.Linear(int(time_dim), self.hidden_dim, bias=True)
        if self.cond_dim is not None:
            self.cond_norm = RMSNorm(self.cond_dim)
            self.cond_proj = nn.Linear(self.cond_dim, self.hidden_dim, bias=False)
        else:
            self.cond_norm = None
            self.cond_proj = None

        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim, bias=True),
            nn.SiLU(),
        )
        self.domain_head = nn.Linear(self.hidden_dim, self.num_domains, bias=True)
        # Initialize bias slightly negative so resting tokens start cleanly below tau (exact 0.0 Aleph write)
        nn.init.zeros_(self.domain_head.weight)
        nn.init.constant_(self.domain_head.bias, -0.25)

        self.entity_head = nn.Linear(self.hidden_dim, self.num_entity_slots, bias=True)
        nn.init.zeros_(self.entity_head.weight)
        nn.init.zeros_(self.entity_head.bias)

        self.tau = nn.Parameter(torch.full((self.num_domains,), float(init_tau), dtype=torch.float32))
        self.beta_raw = nn.Parameter(torch.zeros((self.num_domains,), dtype=torch.float32))

    def forward(
        self,
        h_mid: torch.Tensor,
        t_emb: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(domain_logits, aleph_w, aleph_base, entity_logits)` all in fp32."""
        with fp32_guard(h_mid.device):
            hf = self.norm_h(h_mid.float())
            z = self.h_proj(hf) + self.t_proj(F.silu(t_emb.float()))[:, None, :]
            if self.cond_proj is not None and cond is not None and cond.shape[1] > 0:
                cf = self.cond_norm(cond.float())
                if cond_valid_mask is not None:
                    m = cond_valid_mask.to(device=cf.device, dtype=torch.float32).unsqueeze(-1)
                    pooled = (cf * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
                else:
                    pooled = cf.mean(dim=1)
                z = z + self.cond_proj(pooled)[:, None, :]
            feat = self.mlp(z)
            domain_logits = self.domain_head(feat)  # [B, N, K]
            entity_logits = self.entity_head(feat)  # [B, N, E]

            tau_pos = self.tau.float().clamp(min=0.05)
            beta_pos = F.softplus(self.beta_raw.float()) + 0.5
            u = F.relu(domain_logits - tau_pos.view(1, 1, -1)) * beta_pos.view(1, 1, -1)
            w_f64, base_f64 = aleph_candidate_weights(u, check=False)
            return domain_logits, w_f64.float(), base_f64.float(), entity_logits


class CausalRelationalExpansionLayer(nn.Module):
    """Single in-trunk zero-born Hybrid SVD-Attention + Causal Key-Bound Conditioning layer.

    Implements:
      - Compact `attn_dim` (`512`, `H = 8`, `head_dim = 64 = 32` rotary pairs) reading full `D = 1024`.
      - Spatial self-attention with 4-band `DecoupledMultiRotary` (`axial2d | content | address | key`):
          * `"spectral_chordal"`: linear `O(S * r)` exact odd sign-invariant SVD chordal attention (`r = 32`).
          * `"polar_chordal"`: unit-sphere chordal SDPA + ONE output-side RMS-matched Triton Polar (`b = 32`).
      - Causal cross-attention over `[cond, scene_cond]` using un-axial-rotated `q` + FHRR `key` band only
        (zero 2D spatial coordinate pollution against text/SceneDoc tokens; directly bypasses collapsed
        `scene_conditioners.global_ada`!).
      - Local SquaredReLU FFN + strict zero-born `bias=False` `out_proj` gated by `torch.where(g > 0, delta, 0) * g`.
    """

    def __init__(
        self,
        *,
        dim: int = 1024,
        attn_dim: int = 512,
        num_heads: int = 8,
        mode: str = "polar_chordal",
        cond_dim: Optional[int] = 2048,
        scene_dim: Optional[int] = 1024,
        time_dim: int = 1024,
        ffn_mult: float = 2.0,
        svd_rank: int = 32,
        polar_block_size: int = 32,
        use_triton: bool = True,
        fast_sdpa: bool = True,
    ):
        super().__init__()
        self.dim = int(dim)
        self.attn_dim = int(attn_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.attn_dim // self.num_heads
        self.mode = str(mode).strip().lower()
        if self.mode not in ("spectral_chordal", "polar_chordal"):
            raise ValueError(f"Unsupported layer mode: {self.mode!r}")
        self.cond_dim = int(cond_dim) if cond_dim is not None else None
        self.scene_dim = int(scene_dim) if scene_dim is not None else None
        self.svd_rank = min(int(svd_rank), self.head_dim)
        self.polar_block_size = min(int(polar_block_size), self.head_dim)
        self.use_triton = bool(use_triton)
        self.fast_sdpa = bool(fast_sdpa)

        # 1. Pre-norm & timestep modulation on compact attn_dim
        self.norm_q = RMSNorm(self.dim)
        self.norm_kv = RMSNorm(self.dim)
        self.time_mod = nn.Linear(int(time_dim), 2 * self.attn_dim, bias=True)
        nn.init.zeros_(self.time_mod.weight)
        nn.init.zeros_(self.time_mod.bias)

        # Spatial QKV projections (interior 2D -> NorMuonNS8 + SAMuon-16)
        self.q_proj = nn.Linear(self.dim, self.attn_dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.attn_dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.attn_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        # SVD / Chordal scalar parameters (FP32 Adam, wd=0)
        self.chord_alpha = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 0.5, dtype=torch.float32))
        if self.mode == "polar_chordal":
            self.svd_gate = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 0.25, dtype=torch.float32))
            self.spec_temp = None
        else:
            self.svd_gate = None
            self.spec_temp = nn.Parameter(torch.ones((1, self.num_heads, 1, 1), dtype=torch.float32))

        # 2. Causal Text + Direct SceneDoc Cross-Attention (interior 2D -> NorMuonNS8)
        if self.cond_dim is not None:
            self.cond_norm = RMSNorm(self.cond_dim)
            self.cond_k_proj = nn.Linear(self.cond_dim, self.attn_dim, bias=False)
            self.cond_v_proj = nn.Linear(self.cond_dim, self.attn_dim, bias=False)
            self.cond_k_norm = RMSNorm(self.head_dim)
        else:
            self.cond_norm = None
            self.cond_k_proj = None
            self.cond_v_proj = None
            self.cond_k_norm = None

        if self.scene_dim is not None:
            self.scene_norm = RMSNorm(self.scene_dim)
            self.scene_k_proj = nn.Linear(self.scene_dim, self.attn_dim, bias=False)
            self.scene_v_proj = nn.Linear(self.scene_dim, self.attn_dim, bias=False)
            self.scene_k_norm = RMSNorm(self.head_dim)
        else:
            self.scene_norm = None
            self.scene_k_proj = None
            self.scene_v_proj = None
            self.scene_k_norm = None

        self.cond_gate = nn.Parameter(torch.full((1, 1, self.attn_dim), 0.5, dtype=torch.float32))

        # 3. Local SquaredReLU FFN (interior 2D -> NorMuonNS8)
        inner = max(64, int(round(self.attn_dim * float(ffn_mult))))
        self.ffn_norm = RMSNorm(self.attn_dim)
        self.ffn_w1 = nn.Linear(self.attn_dim, inner, bias=False)
        self.ffn_w2 = nn.Linear(inner, self.attn_dim, bias=False)

        # 4. Strict zero-born bias-free write-back projection (FP32 Adam, wd=0)
        self.out_proj = nn.Linear(self.attn_dim, self.dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def _zero_touch(self, x: torch.Tensor) -> torch.Tensor:
        acc = x.new_zeros((), dtype=x.dtype)
        for p in self.parameters():
            if p.requires_grad:
                acc = acc + p.sum().to(x.dtype) * 0.0
        return x + acc

    def _apply_polar_block(self, xf: torch.Tensor) -> torch.Tensor:
        """RMS-matched output-side singularity-free Triton Polar on `(B, H, S, Hd)`."""
        B, H, S, Hd = xf.shape
        b = min(self.polar_block_size, Hd, S)
        if Hd % b == 0 and b >= 2:
            n_blk = Hd // b
            mat = xf.reshape(B * H, S, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, S, b)
            rms = mat.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12).sqrt()
            pol = _safe_polar(mat, use_triton=self.use_triton, compute_dtype="fp32")
            pol_rms = pol.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12).sqrt()
            pol_scaled = pol * (rms / pol_rms)
            return pol_scaled.view(B, H, n_blk, S, b).transpose(2, 3).reshape(B, H, S, Hd)
        return xf

    def _spatial_polar_chordal(
        self,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor,
        v_sp: torch.Tensor,
    ) -> torch.Tensor:
        """Unit-sphere chordal differential + ONE output-side fused Triton Polar (`SVD096` Law 2 / `SVD099` W5-1)."""
        with fp32_guard(q_rot.device):
            v_hat = F.normalize(v_sp.float(), dim=-1, eps=1e-6)
            if self.fast_sdpa and q_rot.is_cuda and q_rot.dtype in (torch.bfloat16, torch.float16):
                u_bar = F.scaled_dot_product_attention(q_rot, k_rot.to(q_rot.dtype), v_hat.to(q_rot.dtype)).float()
            else:
                u_bar = F.scaled_dot_product_attention(q_rot.float(), k_rot.float(), v_hat)
            chord = u_bar - self.chord_alpha.float() * v_hat
            pol_out = self._apply_polar_block(chord)
            gate = torch.tanh(self.svd_gate.float())
            out = chord + gate * (pol_out - chord)
        return out.to(q_rot.dtype)

    def _spatial_spectral_chordal(
        self,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor,
        v_sp: torch.Tensor,
    ) -> torch.Tensor:
        """Linear `O(S * r)` exact `(-u_k, -v_k)` odd sign-invariant SVD spectral-chordal attention (`SVD096` Law 1)."""
        B, H, S, Hd = q_rot.shape
        r = min(self.svd_rank, Hd, S)
        with fp32_guard(q_rot.device):
            qf = q_rot.float()
            kf = k_rot.float()
            v_hat = F.normalize(v_sp.float(), dim=-1, eps=1e-6)
            # Per-head thin SVD of Keys: K [B*H, S, Hd] ~= U [B*H, S, r] diag(sig) Vt [B*H, r, Hd]
            U, sig, Vt = _topk_thin_svd(
                kf.reshape(B * H, S, Hd),
                rank=r,
                power_iters=1,
                use_triton=self.use_triton,
                compute_dtype="fp32",
            )
            U = U.view(B, H, S, r)
            sig = sig.view(B, H, 1, r)
            Vt = Vt.view(B, H, r, Hd)

            # Query projection onto orthonormal right-singular basis: z = (Q @ V_r) * (sig / sqrt(Hd))
            temp = F.softplus(self.spec_temp.float()) + 0.1
            z = torch.matmul(qf, Vt.transpose(-2, -1)) * (sig / math.sqrt(float(Hd))) * temp  # [B, H, S, r]
            # Exact odd sign-preserving spectral competition: w(-z) = -w(z) -> cancels (-u_k, -v_k) flips exactly!
            mag = torch.sqrt(z * z + 1e-2)
            w = torch.tanh(z) * F.softmax(mag, dim=-1)  # [B, H, S, r]
            # Compress unit-sphere values into U^T v_hat [B, H, r, Hd] and reconstruct u_bar [B, H, S, Hd]
            uv = torch.matmul(U.transpose(-2, -1), v_hat)  # [B, H, r, Hd]
            u_bar = torch.matmul(w, uv)
            chord = u_bar - self.chord_alpha.float() * v_hat
        return chord.to(q_rot.dtype)

    def _causal_cond_cross_attn(
        self,
        q_raw: torch.Tensor,
        rotary: DecoupledMultiRotary,
        routing: CausalRoutingState,
        cond: Optional[torch.Tensor],
        cond_valid_mask: Optional[torch.Tensor],
        scene_cond: Optional[torch.Tensor],
        scene_valid_mask: Optional[torch.Tensor],
        key_band_enabled: bool,
    ) -> Optional[torch.Tensor]:
        """Causal conditioning read over text (`cond`) + direct SceneDoc (`scene_cond`).

        Uses UN-AXIAL-ROTATED `q_raw` (rotated ONLY on the 4-pair FHRR `key` band when active)
        so spatial patches bind to matching entity conditioning with zero 2D coordinate bias.
        """
        B, H, N, Dh = q_raw.shape
        k_parts: List[torch.Tensor] = []
        v_parts: List[torch.Tensor] = []
        m_parts: List[torch.Tensor] = []

        if self.cond_k_proj is not None and cond is not None and cond.shape[1] > 0:
            cn = self.cond_norm(cond.to(q_raw.dtype))
            Lc = cn.shape[1]
            kc = self.cond_k_norm(self.cond_k_proj(cn).view(B, Lc, H, Dh)).transpose(1, 2)
            vc = self.cond_v_proj(cn).view(B, Lc, H, Dh).transpose(1, 2)
            k_parts.append(kc)
            v_parts.append(vc)
            if cond_valid_mask is not None:
                m_parts.append(cond_valid_mask.to(device=q_raw.device, dtype=torch.bool))
            else:
                m_parts.append(torch.ones((B, Lc), device=q_raw.device, dtype=torch.bool))

        if self.scene_k_proj is not None and scene_cond is not None and scene_cond.shape[1] > 0:
            B_sc, Ls = scene_cond.shape[0], scene_cond.shape[1]
            sn = self.scene_norm(scene_cond.to(q_raw.dtype))
            ks = self.scene_k_norm(self.scene_k_proj(sn).view(B_sc, Ls, H, Dh)).transpose(1, 2)
            vs = self.scene_v_proj(sn).view(B_sc, Ls, H, Dh).transpose(1, 2)
            if scene_valid_mask is not None:
                sm = scene_valid_mask.to(device=q_raw.device, dtype=torch.bool)
            else:
                sm = torch.ones((B_sc, Ls), device=q_raw.device, dtype=torch.bool)
            # Support prefix-sliced CFG batches where scene_cond only covers leading conditional branches
            if B_sc < B:
                pad_b = B - B_sc
                ks = torch.cat([ks, torch.zeros((pad_b, H, Ls, Dh), device=ks.device, dtype=ks.dtype)], dim=0)
                vs = torch.cat([vs, torch.zeros((pad_b, H, Ls, Dh), device=vs.device, dtype=vs.dtype)], dim=0)
                sm = torch.cat([sm, torch.zeros((pad_b, Ls), device=sm.device, dtype=torch.bool)], dim=0)
            k_parts.append(ks)
            v_parts.append(vs)
            m_parts.append(sm)

        if not k_parts:
            return None

        k_cat = torch.cat(k_parts, dim=2).to(q_raw.dtype)
        v_cat = torch.cat(v_parts, dim=2).to(q_raw.dtype)
        mask_cat = torch.cat(m_parts, dim=1)  # [B, L_tot]

        # Rotate ONLY the FHRR key band on spatial queries & SceneDoc tokens (leaving axial2d/address untouched)
        q_c = q_raw
        key_span = next(((s0, s1) for bname, s0, s1, _ in rotary.band_pair_spans() if bname == "key"), None)
        table = getattr(rotary, "fhrr_key", None)
        if key_band_enabled and key_span is not None and table is not None:
            sl_start, sl_end = key_span
            # Spatial query FHRR key phases from entity_ids [B, N]
            e_q = routing.entity_ids.clamp(0, table.shape[-1] - 1)  # [B, N]
            # Scene tokens bind to entity slots 1..min(Ls, E-1); text tokens stay neutral (slot 0)
            L_tot = k_cat.shape[2]
            e_k = torch.zeros((B, L_tot), device=q_raw.device, dtype=torch.long)
            if self.scene_k_proj is not None and scene_cond is not None and scene_cond.shape[1] > 0:
                Ls = scene_cond.shape[1]
                L_text = L_tot - Ls
                # Assign deterministic slot IDs 1..(num_entity_slots-1) cyclically across scene sections
                slot_seq = (torch.arange(Ls, device=q_raw.device, dtype=torch.long) % max(1, routing.entity_logits.shape[-1] - 1)) + 1
                e_k[:, L_text:] = slot_seq.unsqueeze(0)

            with fp32_guard(q_raw.device):
                ph_q = table[:, 0, :][:, e_q].permute(1, 2, 0).unsqueeze(1)  # [B, 1, N, P_key]
                ph_k = table[:, 0, :][:, e_k].permute(1, 2, 0).unsqueeze(1)  # [B, 1, L_tot, P_key]
                cq, sq = ph_q.cos(), ph_q.sin()
                ck, sk = ph_k.cos(), ph_k.sin()
                # Rotate only the key slice [2*sl_start : 2*sl_end]
                d0, d1 = 2 * sl_start, 2 * sl_end
                q_c = q_raw.clone()
                k_cat = k_cat.clone()
                q_sub = q_c[..., d0:d1].float()
                q_even, q_odd = q_sub[..., 0::2], q_sub[..., 1::2]
                q_rot_sub = torch.stack([q_even * cq - q_odd * sq, q_even * sq + q_odd * cq], dim=-1).flatten(-2)
                q_c[..., d0:d1] = q_rot_sub.to(q_raw.dtype)

                k_sub = k_cat[..., d0:d1].float()
                k_even, k_odd = k_sub[..., 0::2], k_sub[..., 1::2]
                k_rot_sub = torch.stack([k_even * ck - k_odd * sk, k_even * sk + k_odd * ck], dim=-1).flatten(-2)
                k_cat[..., d0:d1] = k_rot_sub.to(k_cat.dtype)

        # Guard against all-False rows (e.g. uncond branch with no text/scene valid tokens)
        row_has_any = mask_cat.any(dim=1)  # [B]
        safe_mask = mask_cat.clone()
        if not bool(row_has_any.all()):
            safe_mask[~row_has_any, 0] = True
        attn_mask = safe_mask[:, None, None, :]  # [B, 1, 1, L_tot]

        if self.fast_sdpa and q_c.is_cuda and q_c.dtype in (torch.bfloat16, torch.float16):
            ctx_c = F.scaled_dot_product_attention(q_c, k_cat.to(q_c.dtype), v_cat.to(q_c.dtype), attn_mask=attn_mask)
        else:
            with fp32_guard(q_c.device):
                am = torch.where(attn_mask, 0.0, -1e9).to(torch.float32)
                ctx_c = F.scaled_dot_product_attention(q_c.float(), k_cat.float(), v_cat.float(), attn_mask=am).to(q_c.dtype)

        if not bool(row_has_any.all()):
            ctx_c = torch.where(row_has_any.view(B, 1, 1, 1), ctx_c, torch.zeros_like(ctx_c))
        return ctx_c

    def forward(
        self,
        x: torch.Tensor,
        *,
        rotary: DecoupledMultiRotary,
        routing: CausalRoutingState,
        t_emb: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        scene_cond: Optional[torch.Tensor] = None,
        scene_valid_mask: Optional[torch.Tensor] = None,
        scale: float = 1.0,
        key_band_enabled: bool = True,
    ) -> torch.Tensor:
        if float(scale) == 0.0:
            return x
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        g = routing.write_gate.to(device=x.device, dtype=x.dtype)  # [B, N]
        if not bool((g > 0).any()):
            return self._zero_touch(x) if self.training else x

        # 1. Timestep-modulated QKV projections on compact attn_dim
        hq = self.norm_q(x)
        hkv = self.norm_kv(x)
        shift, mod_scale = self.time_mod(F.silu(t_emb.to(hq.dtype))).chunk(2, dim=-1)  # [B, A]
        q_lin = self.q_proj(hq) * (1.0 + mod_scale[:, None, :]) + shift[:, None, :]
        q_raw = self.q_norm(q_lin.view(B, N, H, Dh)).transpose(1, 2)  # [B, H, N, Dh]
        k_sp = self.k_norm(self.k_proj(hkv).view(B, N, H, Dh)).transpose(1, 2)
        v_sp = self.v_proj(hkv).view(B, N, H, Dh).transpose(1, 2)

        # 2. 4-Band DecoupledMultiRotary Spatial Read (axial2d | content | address | key)
        q_rot, k_rot = rotary.rotate(
            q_raw,
            k_sp,
            seq_len=N,
            dq={"address": routing.addr_digits},
            dk={"address": routing.addr_digits},
            key_q={"key": routing.entity_ids},
            key_k={"key": routing.entity_ids},
            grid_hw=routing.grid_hw,
        )
        if self.mode == "spectral_chordal":
            sp_ctx = self._spatial_spectral_chordal(q_rot, k_rot, v_sp)
        else:
            sp_ctx = self._spatial_polar_chordal(q_rot, k_rot, v_sp)

        sp_ctx = sp_ctx.transpose(1, 2).contiguous().view(B, N, self.attn_dim)

        # 3. Causal Key-Bound Text + Direct SceneDoc Cross-Attention
        cond_ctx = self._causal_cond_cross_attn(
            q_raw,
            rotary=rotary,
            routing=routing,
            cond=cond,
            cond_valid_mask=cond_valid_mask,
            scene_cond=scene_cond,
            scene_valid_mask=scene_valid_mask,
            key_band_enabled=key_band_enabled,
        )
        if cond_ctx is not None:
            cond_ctx = cond_ctx.transpose(1, 2).contiguous().view(B, N, self.attn_dim)
            ctx = sp_ctx + torch.tanh(self.cond_gate.to(sp_ctx.dtype)) * cond_ctx.to(sp_ctx.dtype)
        else:
            ctx = sp_ctx

        # 4. Local SquaredReLU FFN + strict zero-born bias-free write-back
        refined = ctx + self.ffn_w2(F.relu(self.ffn_w1(self.ffn_norm(ctx))).square())
        delta = self.out_proj(refined)

        g_view = g.to(dtype=delta.dtype).unsqueeze(-1)  # [B, N, 1]
        zero = torch.zeros_like(delta)
        delta = torch.where(g_view > 0, delta, zero) * g_view
        return x + (float(scale) * delta).to(x.dtype)


class CausalRelationalMultirotaryExpansion(nn.Module):
    """Full snap-in / snap-out `CRME-v1` expansion module attached to `UnifiedFlowDiT`.

    Lifecycle during one DiT forward pass:
      1. At `idx == config.gate_layer_idx` (`L11`, right before `L12`), `compute_routing(...)`
         computes the shared `CausalRoutingState` (Aleph domain gates, crossfaded noise windows,
         3-level simplex address digits, and FHRR entity IDs).
      2. At each attached depth `idx in config.layer_indices` (`[12, 14, 16, 18, 20, 23]`),
         `forward_layer(str(idx), h, ...)` executes the Hybrid SVD-Attention + Causal Conditioning
         residual write.
      3. Optionally captures post-final-layer hidden states `last_h_final` (`[B, N, 1024]`) for
         Oracle-3D-to-Blind Relational Procrustes Distillation without altering DiT return types.
    """

    def __init__(self, config: CausalRelationalExpansionConfig):
        super().__init__()
        self.config = config
        self.enabled: bool = True

        self.gate_head = AlephCausalGateHead(
            dim=config.dim,
            num_domains=len(config.domains),
            num_entity_slots=config.num_entity_slots,
            cond_dim=config.cond_dim,
            time_dim=config.time_dim,
            hidden_dim=config.gate_hidden_dim,
            init_tau=config.gate_init_tau,
        )
        self.rotary = build_crme_multirotary(
            head_dim=config.head_dim,
            key_vocab=max(32, config.num_entity_slots * 4),
            rel_kind="golden_irrational",
            name=f"{config.name}_multirotary",
        )
        self.layers = nn.ModuleDict()
        for idx, mode in zip(config.layer_indices, config.layer_modes):
            self.layers[str(idx)] = CausalRelationalExpansionLayer(
                dim=config.dim,
                attn_dim=config.attn_dim,
                num_heads=config.num_heads,
                mode=mode,
                cond_dim=config.cond_dim,
                scene_dim=config.scene_dim,
                time_dim=config.time_dim,
                ffn_mult=config.ffn_mult,
                svd_rank=config.svd_rank,
                polar_block_size=config.polar_block_size,
                use_triton=config.use_triton,
                fast_sdpa=config.fast_sdpa,
            )

        # Runtime causal falsification & per-step training context (non-persistent)
        self._gate_override_mode: str = "auto"  # "auto" | "aleph_only" | "gt" | "wrong_mask" | "unmasked"
        self._swap_entity_keys: bool = False
        self._key_band_enabled: bool = True
        self._step_ctx: Dict[str, Any] = {}
        self.last_routing: Optional[CausalRoutingState] = None
        self.last_h_final: Optional[torch.Tensor] = None

    def set_fast_sdpa(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.config.fast_sdpa = flag
        for layer in self.layers.values():
            layer.fast_sdpa = flag

    def disable_band(self, band_name: str) -> None:
        """Causal falsification toggle: disable any rotary band (`axial2d`, `address`, `key`)."""
        self.rotary.set_band_enabled(band_name, False)
        if band_name == "key":
            self._key_band_enabled = False

    def enable_band(self, band_name: str) -> None:
        self.rotary.set_band_enabled(band_name, True)
        if band_name == "key":
            self._key_band_enabled = True

    def set_swap_entity_keys(self, enabled: bool) -> None:
        """Causal falsification toggle: cyclically permute non-zero entity IDs `1..E-1`."""
        self._swap_entity_keys = bool(enabled)

    def set_gate_override_mode(self, mode: str) -> None:
        m = str(mode or "auto").strip().lower()
        if m not in ("auto", "aleph_only", "gt", "wrong_mask", "unmasked"):
            raise ValueError(f"Unknown gate_override_mode={mode!r}")
        self._gate_override_mode = m

    @contextmanager
    def step_context(
        self,
        *,
        gt_domain_masks: Optional[Mapping[str, torch.Tensor]] = None,
        gt_entity_cluster_map: Optional[torch.Tensor] = None,
        gt_mix_prob: float = 0.0,
        capture_h_final: bool = False,
        gate_override_mode: Optional[str] = None,
    ):
        """Attach per-step training masks, entity cluster maps, or causal controls cleanly."""
        prev_ctx = self._step_ctx
        prev_mode = self._gate_override_mode
        self._step_ctx = {
            "gt_domain_masks": gt_domain_masks,
            "gt_entity_cluster_map": gt_entity_cluster_map,
            "gt_mix_prob": float(gt_mix_prob),
            "capture_h_final": bool(capture_h_final),
        }
        if gate_override_mode is not None:
            self.set_gate_override_mode(gate_override_mode)
        self.last_routing = None
        self.last_h_final = None
        try:
            yield self
        finally:
            self._step_ctx = prev_ctx
            self._gate_override_mode = prev_mode

    def _prepare_gt_domain_tensor(
        self,
        gt_masks: Mapping[str, torch.Tensor],
        B: int,
        gh: int,
        gw: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Stack per-domain GT masks into `[B, gh*gw, K]` float32 with tiny-mask 1-token halo."""
        N = gh * gw
        K = len(self.config.domains)
        out = torch.zeros((B, N, K), device=device, dtype=torch.float32)
        for k, dom in enumerate(self.config.domains):
            raw = gt_masks.get(dom)
            if raw is None:
                continue
            m = raw.to(device=device, dtype=torch.float32)
            if m.ndim == 2:
                # Already flattened [B, N]
                m2 = m.reshape(B, gh, gw)
            elif m.ndim == 4:
                m2 = m.squeeze(1)
            else:
                m2 = m
            if m2.shape[-2:] != (gh, gw):
                m2 = F.interpolate(m2.unsqueeze(1), size=(gh, gw), mode="area").squeeze(1)
            m2 = expand_tiny_mask_halo(
                m2.clamp(0.0, 1.0),
                min_tokens=self.config.halo_min_tokens,
                halo_radius=self.config.halo_radius,
            )
            out[:, :, k] = m2.reshape(B, N)
        return out

    def compute_routing(
        self,
        h_mid: torch.Tensor,
        t: torch.Tensor,
        t_emb: torch.Tensor,
        height: int,
        width: int,
        *,
        cond: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        domain_masks: Optional[Mapping[str, torch.Tensor]] = None,
        entity_cluster_map: Optional[torch.Tensor] = None,
    ) -> CausalRoutingState:
        """Compute shared Aleph write gates, noise windows, simplex addresses & FHRR entity keys."""
        B, N, _ = h_mid.shape
        device = h_mid.device
        K = len(self.config.domains)

        # 1. Self-addressed Hyperbolic Aleph prediction (always runs so gate_head stays in autograd)
        domain_logits, aleph_w, aleph_base, entity_logits = self.gate_head(
            h_mid, t_emb, cond=cond, cond_valid_mask=cond_valid_mask
        )

        # 2. Crossfaded per-domain noise windows w_noise(t) [B, K]
        t_b = t.to(device=device, dtype=torch.float32).reshape(-1)
        if t_b.numel() == 1 and B > 1:
            t_b = t_b.expand(B)
        nw_cols = []
        for dom in self.config.domains:
            lo, hi = self.config.domain_noise_windows[dom]
            nw_cols.append(smooth_noise_window(t_b, lo, hi, xfade=self.config.noise_xfade))
        noise_w = torch.stack(nw_cols, dim=-1)  # [B, K]

        # 3. Resolve effective spatial gate according to curriculum / causal falsification override
        ctx_masks = self._step_ctx.get("gt_domain_masks") or domain_masks
        gt_mix = float(self._step_ctx.get("gt_mix_prob", 0.0))
        mode = self._gate_override_mode

        gt_tensor: Optional[torch.Tensor] = None
        if ctx_masks:
            gt_tensor = self._prepare_gt_domain_tensor(ctx_masks, B, height, width, device)

        if mode == "unmasked":
            eff_dom_w = torch.ones((B, N, K), device=device, dtype=torch.float32) / float(K)
        elif mode == "wrong_mask":
            src_w = gt_tensor if gt_tensor is not None else aleph_w
            rolled = apply_mask_control_mode(src_w.reshape(B, height, width, K).permute(0, 3, 1, 2), mode="wrong_mask")
            assert rolled is not None
            eff_dom_w = rolled.permute(0, 2, 3, 1).reshape(B, N, K)
        elif mode == "gt" and gt_tensor is not None:
            eff_dom_w = gt_tensor
        elif mode == "aleph_only" or gt_tensor is None:
            eff_dom_w = aleph_w
        else:
            # Auto curriculum: blend GT mask and self-addressed Aleph cleanly per sample!
            if gt_mix >= 1.0:
                eff_dom_w = gt_tensor
            elif gt_mix <= 0.0:
                eff_dom_w = aleph_w
            else:
                use_gt = (torch.rand((B, 1, 1), device=device) < gt_mix).float()
                eff_dom_w = use_gt * gt_tensor + (1.0 - use_gt) * aleph_w

        # Combine per-domain spatial gate with per-domain noise window -> scalar write gate [B, N]
        weighted_dom = eff_dom_w * noise_w[:, None, :]  # [B, N, K]
        write_gate = weighted_dom.sum(dim=-1).clamp(0.0, 1.0)  # [B, N]

        # 4. Build 3-level simplex address digits [B, N, L_addr]
        # Level 0: dominant active domain digit (or 4=general when resting)
        dom_digits_lut = torch.tensor(
            [DOMAIN_TO_SIMPLEX_DIGIT.get(d, 4) for d in self.config.domains],
            device=device,
            dtype=torch.long,
        )
        max_w, arg_k = weighted_dom.max(dim=-1)  # [B, N]
        d_dom = torch.where(max_w > 0.0, dom_digits_lut[arg_k], torch.full_like(arg_k, 4))
        # Level 1: noise stage bucket (0=HIGH, 1=MID, 2=LOW)
        d_stage = noise_stage_bucket(t_b).view(B, 1).expand(B, N)
        # Level 2: relational role (1=extremity_hand, 2=contact/niche, 3=multi_entity, 0=subject_core/bg)
        role_lut = torch.tensor(
            [1 if d == "hands" else (2 if d == "niche_contact" else (3 if d == "multi_entity" else 0)) for d in self.config.domains],
            device=device,
            dtype=torch.long,
        )
        d_role = torch.where(max_w > 0.0, role_lut[arg_k], torch.zeros_like(arg_k))

        addr_spec = next(b for b in self.rotary.bands if b.name == "address")
        n_addr_levels = int(addr_spec.levels)
        if n_addr_levels >= 3:
            addr_digits = torch.stack([d_dom, d_stage, d_role], dim=-1)
        elif n_addr_levels == 2:
            addr_digits = torch.stack([d_dom, d_stage], dim=-1)
        else:
            addr_digits = d_dom.unsqueeze(-1)

        # 5. Resolve FHRR entity slot IDs [B, N] (GT cluster map during training, predicted entity_head at inference)
        ctx_ent = self._step_ctx.get("gt_entity_cluster_map")
        if ctx_ent is None:
            ctx_ent = entity_cluster_map
        if ctx_ent is not None and (mode == "gt" or (mode == "auto" and gt_mix > 0.5)):
            e_raw = ctx_ent.to(device=device, dtype=torch.long)
            if e_raw.ndim == 3:
                if e_raw.shape[-2:] != (height, width):
                    e_raw = F.interpolate(e_raw.unsqueeze(1).float(), size=(height, width), mode="nearest").squeeze(1).long()
                entity_ids = e_raw.reshape(B, N)
            else:
                entity_ids = e_raw.reshape(B, N)
            entity_ids = entity_ids.clamp(0, self.config.num_entity_slots - 1)
        else:
            entity_ids = entity_logits.detach().argmax(dim=-1)

        if self._swap_entity_keys:
            # Cyclically swap non-zero entity IDs 1..(E-1) while keeping 0 (background) fixed
            max_ent = max(2, self.config.num_entity_slots - 1)
            swapped = torch.where(entity_ids > 0, ((entity_ids) % max_ent) + 1, entity_ids)
            entity_ids = swapped

        state = CausalRoutingState(
            write_gate=write_gate,
            domain_weights=eff_dom_w,
            aleph_weights=aleph_w,
            aleph_base=aleph_base,
            domain_logits=domain_logits,
            entity_logits=entity_logits,
            entity_ids=entity_ids,
            addr_digits=addr_digits,
            noise_weights=noise_w,
            grid_hw=(int(height), int(width)),
        )
        self.last_routing = state
        return state

    def forward_layer(
        self,
        layer_key: str,
        x: torch.Tensor,
        *,
        routing: CausalRoutingState,
        t_emb: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        scene_cond: Optional[torch.Tensor] = None,
        scene_valid_mask: Optional[torch.Tensor] = None,
        scale: float = 1.0,
    ) -> torch.Tensor:
        if (not self.enabled) or float(scale) == 0.0 or layer_key not in self.layers:
            return x
        out = self.layers[layer_key](
            x,
            rotary=self.rotary,
            routing=routing,
            t_emb=t_emb,
            cond=cond,
            cond_valid_mask=cond_valid_mask,
            scene_cond=scene_cond,
            scene_valid_mask=scene_valid_mask,
            scale=float(scale),
            key_band_enabled=self._key_band_enabled,
        )
        if self._step_ctx.get("capture_h_final") and int(layer_key) == self.config.layer_indices[-1]:
            self.last_h_final = out
        return out


# =============================================================================
# ORACLE-3D-TO-BLIND RELATIONAL SVD / PROCRUSTES DISTILLATION LOSS (v0.2.2)
# =============================================================================


class Oracle3DRelationalProcrustesLoss(nn.Module):
    """Distill frozen `v2.1-r3`'s Oracle-3D geometric manifold into blind `CRME-v1` hidden states.

    Strictly honors `SVD099` `Task 19` Boundaries A & B:
      - Boundary A (Rank Identifiability): only activates when active ROI token count `N_roi >= block_dim`.
      - Boundary B (Pre-Mixing Equivariance): operates directly in the shared `1024`-dim trunk
        residual stream (`L23`), never across unconstrained dense cross-head projections.
    Uses `geolip_svd_triton.procrustes_distill.OnlineWhitenedBlockProcrustesLoss` (singularity-free
    Triton block-Polar) when installed, with an exact pure-PyTorch singularity-free fallback.
    """

    def __init__(
        self,
        dim: int = 1024,
        block_dim: int = 32,
        lam: float = 0.10,
        alpha: float = 0.50,
        max_roi_tokens: int = 512,
        differentiable_r: bool = True,
    ):
        super().__init__()
        self.dim = int(dim)
        self.block_dim = int(block_dim)
        self.max_roi_tokens = int(max_roi_tokens)
        self.differentiable_r = bool(differentiable_r)
        try:
            from geolip_svd_triton.procrustes_distill import OnlineWhitenedBlockProcrustesLoss

            self._inner: Optional[nn.Module] = OnlineWhitenedBlockProcrustesLoss(
                dim=self.dim,
                block_dim=self.block_dim,
                lam=float(lam),
                alpha=float(alpha),
                differentiable_r=self.differentiable_r,
                compute_dtype="fp32",
                refresh_every=8,
            )
        except Exception:
            self._inner = None

    def forward(
        self,
        h_blind: torch.Tensor,
        h_oracle_3d: torch.Tensor,
        roi_mask: torch.Tensor,
        valid_3d_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute whitened block-Procrustes alignment loss over active masked ROI tokens.

        Args:
            h_blind: `[B, N, D]` post-expansion blind (`3D_OFF`) hidden states.
            h_oracle_3d: `[B, N, D]` frozen teacher hidden states with Oracle `3D_ON`.
            roi_mask: `[B, N]` float/bool mask selecting active trait ROI tokens.
            valid_3d_rows: optional `[B]` bool mask of rows with valid GT 3D undertones.
        """
        B, N, D = h_blind.shape
        m = roi_mask.reshape(B, N) > 0.25
        if valid_3d_rows is not None:
            m = m & valid_3d_rows.to(device=h_blind.device, dtype=torch.bool).view(B, 1)
        idx = m.reshape(B * N).nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() < self.block_dim:
            return h_blind.new_zeros((), dtype=torch.float32)

        if idx.numel() > self.max_roi_tokens:
            step = max(1, int(idx.numel()) // self.max_roi_tokens)
            idx = idx[::step][: self.max_roi_tokens]

        zs = h_blind.reshape(B * N, D)[idx].float()
        zt = h_oracle_3d.detach().reshape(B * N, D)[idx].float()

        with fp32_guard(h_blind.device):
            if self._inner is not None:
                return self._inner(zs, zt)
            # Pure-PyTorch singularity-free block-Polar fallback (exact parity with v0.2.2)
            zs_n = F.normalize(zs - zs.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
            zt_n = F.normalize(zt - zt.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
            n_blk = D // self.block_dim
            S_blk = zs_n.reshape(-1, n_blk, self.block_dim).permute(1, 0, 2).contiguous()
            T_blk = zt_n.reshape(-1, n_blk, self.block_dim).permute(1, 0, 2).contiguous()
            C = torch.bmm(S_blk.transpose(1, 2), T_blk)
            R = _safe_polar(C, use_triton=False, compute_dtype="fp32")
            if not self.differentiable_r:
                R = R.detach()
            return F.mse_loss(torch.bmm(S_blk, R), T_blk)


# =============================================================================
# OPTIMIZER ROUTING & FAIL-CLOSED STANDALONE PERSISTENCE
# =============================================================================


def compute_crme_trunk_fingerprint(dit: nn.Module) -> str:
    """Deterministic blake2b-128 fingerprint of frozen trunk (excludes `mask_experts.*` & `causal_expansions.*`)."""
    h = hashlib.blake2b(digest_size=16)
    items = [
        (name, p)
        for name, p in dit.named_parameters()
        if (not name.startswith("mask_experts.")) and (not name.startswith("causal_expansions."))
    ]
    items.sort(key=lambda kv: kv[0])
    for name, p in items:
        h.update(name.encode("utf-8"))
        h.update(p.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def partition_crme_param_groups(
    expansion: CausalRelationalMultirotaryExpansion,
    *,
    lr_muon: float = 8.0e-4,
    lr_adam: float = 2.5e-4,
    muon_weight_decay: float = 0.02,
    adam_weight_decay: float = 0.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    """Partition `CRME-v1` parameters per `SVD090 / SVD091 / SVD100`:

      - Interior 2D transport matrices (`q_proj`, `k_proj`, `v_proj`, `cond_k/v`, `scene_k/v`,
        `ffn_w1`, `ffn_w2`) -> `NorMuonNS8` + Norm-Matched `Triton-SAMuon-16` (`wd = 0.02`).
      - Zero-born `out_proj`, `svd_gate`, `chord_alpha`, `cond_gate`, `spec_temp`, `time_mod`,
        `gate_head.*`, norms & biases -> strict `FP32 Adam` (`wd = 0.0`).
    """
    muon_params: List[nn.Parameter] = []
    adam_params: List[nn.Parameter] = []
    manifest: Dict[str, List[str]] = {"muon_2d": [], "adam_readout_gate": []}

    for pname, p in expansion.named_parameters():
        if not p.requires_grad:
            continue
        low = pname.lower()
        is_readout_or_gate = (
            low.startswith("gate_head.")
            or low.endswith(".out_proj.weight")
            or ".time_mod." in low
            or any(k in low for k in ("norm", "bias", "gate", "alpha", "temp", "tau", "beta"))
        )
        if p.ndim == 2 and (not is_readout_or_gate):
            muon_params.append(p)
            manifest["muon_2d"].append(pname)
        else:
            adam_params.append(p)
            manifest["adam_readout_gate"].append(pname)

    groups: List[Dict[str, Any]] = []
    if muon_params:
        groups.append({
            "name": "crme_muon_2d",
            "params": muon_params,
            "lr": float(lr_muon),
            "weight_decay": float(muon_weight_decay),
            "use_muon": True,
            "muon": True,
        })
    if adam_params:
        groups.append({
            "name": "crme_adam_readout_gate",
            "params": adam_params,
            "lr": float(lr_adam),
            "weight_decay": float(adam_weight_decay),
            "use_muon": False,
            "muon": False,
        })
    return groups, manifest


def build_crme_normuon_optimizer(
    expansion: CausalRelationalMultirotaryExpansion,
    *,
    lr_muon: float = 8.0e-4,
    lr_adam: float = 2.5e-4,
    muon_weight_decay: float = 0.02,
    normuon_beta2: float = 0.95,
    ns_steps: int = 8,
    compute_dtype: str = "fp16",
    samuon: bool = True,
    samuon_rank: int = 16,
    samuon_gamma: float = 2.0,
    samuon_warmup_steps: int = 100,
    samuon_preserve_norm: bool = True,
) -> Tuple[torch.optim.Optimizer, Dict[str, List[str]]]:
    """Construct `geolip_svd_triton.optim.NorMuonNS8` (+ Norm-Matched `Triton-SAMuon-16`) for `CRME-v1`."""
    groups, manifest = partition_crme_param_groups(
        expansion,
        lr_muon=lr_muon,
        lr_adam=lr_adam,
        muon_weight_decay=muon_weight_decay,
        adam_weight_decay=0.0,
    )
    from geolip_svd_triton.optim import NorMuonNS8

    opt = NorMuonNS8(
        groups,
        lr=float(lr_muon),
        adamw_lr=float(lr_adam),
        weight_decay=float(muon_weight_decay),
        normuon_beta2=float(normuon_beta2),
        ns_steps=int(ns_steps),
        compute_dtype=str(compute_dtype),
        samuon=bool(samuon),
        samuon_rank=int(samuon_rank),
        samuon_gamma=float(samuon_gamma),
        samuon_warmup_steps=int(samuon_warmup_steps),
        samuon_preserve_norm=bool(samuon_preserve_norm),
    )
    return opt, manifest


def save_causal_expansion_bundle(
    dit: nn.Module,
    name: str,
    dst_path: str | Path,
    *,
    parent_ckpt_sha256: str = "",
    dtype: torch.dtype = torch.bfloat16,
    extra_meta: Optional[Mapping[str, str]] = None,
) -> Path:
    """Save one standalone `CRME-v1` expansion as a single self-contained `.safetensors` file."""
    from safetensors.torch import save_file

    if not hasattr(dit, "causal_expansions") or name not in dit.causal_expansions:
        raise KeyError(f"Unknown causal expansion: {name!r}")
    exp: CausalRelationalMultirotaryExpansion = dit.causal_expansions[name]
    out_p = Path(dst_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    sd: Dict[str, torch.Tensor] = {}
    sha = hashlib.sha256()
    raw_sd = exp.state_dict()
    for k in sorted(raw_sd.keys()):
        v = raw_sd[k].detach().cpu().contiguous()
        # Keep gate_head, norms, scalar gates, and rotary buffers in fp32 for exact fp64/fp32 math!
        keep_fp32 = (
            k.startswith("gate_head.")
            or k.startswith("rotary.")
            or v.ndim < 2
            or any(tag in k.lower() for tag in ("gate", "alpha", "temp", "norm", "tau", "beta"))
        )
        t_save = v.float() if (keep_fp32 and v.is_floating_point()) else (v.to(dtype=dtype) if v.is_floating_point() else v)
        sd[k] = t_save
        sha.update(k.encode("utf-8"))
        sha.update(t_save.to(torch.float32).numpy().tobytes() if t_save.is_floating_point() else t_save.numpy().tobytes())

    trunk_fp = compute_crme_trunk_fingerprint(dit)
    meta: Dict[str, str] = {
        "format": "geofractal_causal_relational_expansion_v1",
        "expansion_name": str(name),
        "trunk_fingerprint": trunk_fp,
        "parent_ckpt_sha256": str(parent_ckpt_sha256),
        "content_sha256": sha.hexdigest(),
        "config_json": json.dumps(exp.config.to_dict(), sort_keys=True),
    }
    if extra_meta:
        for ek, ev in extra_meta.items():
            meta[str(ek)] = str(ev)

    save_file(sd, str(out_p), metadata=meta)
    return out_p


def load_causal_expansion_bundle(
    dit: nn.Module,
    bundle_path: str | Path,
    *,
    name: Optional[str] = None,
    expected_parent_sha256: str = "",
    verify_trunk: bool = True,
    verify_sha256: bool = True,
    scale: float = 1.0,
) -> CausalRelationalMultirotaryExpansion:
    """Fail-closed load of a standalone `CRME-v1` `.safetensors` onto `UnifiedFlowDiT`.

    Verifies format, `parent_ckpt_sha256`, `trunk_fingerprint`, and `content_sha256` BEFORE
    mutating `dit.causal_expansions`.
    """
    from safetensors import safe_open

    src_p = Path(bundle_path)
    with safe_open(str(src_p), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        fmt = meta.get("format", "")
        if fmt != "geofractal_causal_relational_expansion_v1":
            raise ValueError(f"Invalid CRME bundle format: {fmt!r}")
        if expected_parent_sha256:
            got_psha = str(meta.get("parent_ckpt_sha256", "")).strip()
            if got_psha != str(expected_parent_sha256).strip():
                raise ValueError(f"CRME parent_ckpt_sha256 mismatch: bundle={got_psha} expected={expected_parent_sha256}")
        if verify_trunk and meta.get("trunk_fingerprint"):
            cur_fp = compute_crme_trunk_fingerprint(dit)
            if cur_fp != meta["trunk_fingerprint"]:
                raise ValueError(f"CRME trunk_fingerprint mismatch: bundle={meta['trunk_fingerprint']} model={cur_fp}")
        sd = {k: f.get_tensor(k) for k in f.keys()}

    if verify_sha256 and meta.get("content_sha256"):
        sha = hashlib.sha256()
        for k in sorted(sd.keys()):
            v = sd[k]
            sha.update(k.encode("utf-8"))
            sha.update(v.to(torch.float32).numpy().tobytes() if v.is_floating_point() else v.numpy().tobytes())
        if sha.hexdigest() != meta["content_sha256"]:
            raise ValueError(f"CRME content_sha256 mismatch: expected={meta['content_sha256']} got={sha.hexdigest()}")

    cfg = CausalRelationalExpansionConfig.from_dict(json.loads(meta["config_json"]))
    eff_name = str(name or meta.get("expansion_name") or cfg.name)
    cfg.name = eff_name
    exp = dit.attach_causal_relational_expansion(cfg, scale=float(scale))
    exp.load_state_dict(sd, strict=True)
    return exp
