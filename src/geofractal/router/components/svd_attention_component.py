"""
geofractal.router.components.svd_attention_component
====================================================

Differentiable SVD & Singularity-Free Polar Attention Component for GeoFractal.

Built as a standalone, zero-toe-stepping `TorchComponent` that plugs cleanly into:
  - `geofractal.router.components.transformer_component` (`PreNormBlock`, `PostNormBlock`,
    `ParallelBlock`, `SandwichBlock`, `Transformer`)
  - `geofractal.router.prefab.geometric_tower_builder` (`ConfigurableTower`, `ConfigurableCollective`)
  - `geofractal.router.components.rope_component` (all RoPE variants via `.rotate(q, k, seq_len=S)`)
  - `geofractal.router.components.embedding_component` (`BaseEmbedding` hierarchy)
  - Standard PyTorch models (`nn.MultiheadAttention`, ViT, causal ByteLM, Diffusion UNet/DiT, Cross-Attention)
    via `shoehorn_svd_attention(...)`

Supported Attention Modes (`SVDAttentionMode`):
  1. `spectral_basis`:
       O(S * d * r) linear-time subspace attention. Decomposes per-head Keys in-flight via
       fused differentiable Triton thin-SVD (or randomized top-r SVD when r < head_dim), shapes
       the singular spectrum with a learnable smooth transfer function g(Sigma), compresses Values
       into the orthonormal left-singular basis U^T V, and performs normalized softmax competition
       over the r principal semantic modes. Strictly causal when `causal=True` via chunked prefix
       SVD + local causal SDPA (zero future-token leakage).
  2. `polar_spectral`:
       Singularity-free Polar / Spectral-Shaped attention built atop QK-RMSNorm SDPA. Applies
       fused Triton Polar (U V^T, dividing by s_i + s_j so fp32 backward never produces NaN even
       at exact s_i == s_j) or fractional spectral equalization (U Sigma^alpha V^T).
       - Bidirectional (`causal=False`): spectral equalization across the per-head sequence block (S, b).
       - Causal (`causal=True`): strictly per-token across head/channel blocks (zero cross-time leak).
       Supports both zero-born residual gating (`zero_init_gate=True`) and direct load-bearing mode.
  3. `procrustes_cross`:
       Frame-aligning Procrustes cross-covariance attention. Computes the compact (d_h x d_h)
       attended cross-covariance C = Q^T (A K) / N, extracts its exact differentiable orthogonal
       Procrustes rotation R = Polar(C) = U V^T via fused Triton Polar, and transports attended
       values between coordinate frames. Works seamlessly for both self-attention and mismatched-length
       cross-attention (N_q != N_k).
  4. `hybrid_svd_softmax`:
       Smooth per-head learnable interpolation between QK-normed Softmax (sharp exact token lookup)
       and Spectral-Basis / Polar SVD (global rank-preserving spectral geometry).
  5. Built-in fair baselines & failing controls (identical parameter layout, QK-norm, and RoPE):
       - `softmax_qknorm`: QK-RMSNorm + fp32-guarded SDPA baseline
       - `chordal_qknorm`: Unit-sphere chordal differential (u_bar - alpha * v_hat)
       - `random_basis_null`: Failing control matching `spectral_basis` shape/cost with a random QR basis

Hardware & Safety Guarantees:
  - Uses `geolip_svd_triton` fused Triton kernels when installed and on CUDA outside `torch.func.vmap`.
  - Automatically falls back to pure-PyTorch singularity-free Gram-Eigh / safe SVD on CPU,
    inside `torch.func.vmap` (`WideRouter`), or when `geolip_svd_triton` is not installed.
  - Zero dict allocations on the hot path when `return_info=False` (`torch.compile`-friendly).

Copyright 2026 AbstractPhil / Abstract Powered Research
Licensed under the Apache License, Version 2.0
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from geofractal.router.components.torch_component import TorchComponent

try:
    from geolip_svd_triton import batched_polar as _triton_batched_polar
    from geolip_svd_triton import batched_svd as _triton_batched_svd
    _HAS_TRITON_SVD = True
except Exception:
    _triton_batched_polar = None
    _triton_batched_svd = None
    _HAS_TRITON_SVD = False


# =============================================================================
# PRECISION, VMAP, AND SINGULARITY-FREE KERNEL HELPERS
# =============================================================================


@contextmanager
def _fp32_guard(device: torch.device):
    dev_type = device.type if device.type in ("cuda", "cpu", "xpu", "mps") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        yield


def _is_vmap_tensor(x: Tensor) -> bool:
    try:
        return bool(torch._C._functorch.is_functorch_wrapped_tensor(x))
    except Exception:
        return False


def _can_use_triton_svd(x: Tensor, width: int, use_triton: bool) -> bool:
    return bool(
        use_triton
        and _HAS_TRITON_SVD
        and x.is_cuda
        and 2 <= width <= 32
        and (not _is_vmap_tensor(x))
    )


class _RMSNorm(nn.Module):
    """Lightweight fp32-safe RMSNorm for QK-norm hygiene."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        if hasattr(F, "rms_norm") and (not _is_vmap_tensor(x)):
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps).to(x.dtype)
        with _fp32_guard(x.device):
            xf = x.float()
            rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
            out = (xf * rms) * self.weight.float()
        return out.to(x.dtype)


def _deterministic_probe(
    rows: int, cols: int, device: torch.device, dtype: torch.dtype, seed: int
) -> Tensor:
    """Pure deterministic full-rank quasi-random matrix (zero RNG ops -> vmap & compile safe)."""
    r = torch.arange(rows, device=device, dtype=torch.float32).unsqueeze(1) + 1.0
    c = torch.arange(cols, device=device, dtype=torch.float32).unsqueeze(0) + 1.0
    # Irrational golden-ratio + prime phase frequencies give well-conditioned quasi-orthogonal columns
    phi = float(seed % 10007) * 0.61803398875
    freq = r * (c * 1.61803398875 + 0.31415926535) + c * 2.71828182846 + phi
    mat = torch.cos(freq) + 0.5 * torch.sin(freq * 1.41421356237 + r * 0.73205080757)
    return (mat / math.sqrt(max(rows, 1))).to(dtype)


def _safe_polar_pytorch(A: Tensor, eps: float = 1e-12) -> Tensor:
    """Singularity-free polar factor U V^T via coupled quintic + cubic Newton-Schulz.

    Works on CPU, CUDA, `torch.compile`, and `torch.func.vmap` (exact 0.0 vmap diff).
    Uses ONLY matrix multiplications (zero `eigh`/`svd`), so gradients are 100% finite
    even at exact repeated singular values (`s_i == s_j`), rank-deficient inputs, or `A == 0`.
    """
    orig_dtype = A.dtype
    with _fp32_guard(A.device):
        Af = A.float()
        transposed = Af.shape[-2] < Af.shape[-1]
        if transposed:
            Af = Af.transpose(-2, -1)
        scale = (Af.pow(2).sum(dim=(-2, -1), keepdim=True) + eps).sqrt()
        X = Af / scale
        eye = torch.eye(X.shape[-1], device=X.device, dtype=X.dtype)
        # 7 accelerated quintic steps lift tiny singular values quickly; 4 cubic steps polish to ~6e-7
        for _ in range(7):
            G = torch.matmul(X.transpose(-2, -1), X)
            X = torch.matmul(X, 3.4445 * eye + (-4.7750) * G + 2.0315 * torch.matmul(G, G))
        for _ in range(4):
            G = torch.matmul(X.transpose(-2, -1), X)
            X = torch.matmul(X, 1.5 * eye - 0.5 * G)
        if transposed:
            X = X.transpose(-2, -1)
    return X.to(orig_dtype)


def _safe_polar(A: Tensor, *, use_triton: bool = True, compute_dtype: str = "fp32") -> Tensor:
    """Differentiable singularity-free polar factor Q = U V^T for batched matrices (..., M, N)."""
    orig_shape = A.shape
    M, N = orig_shape[-2], orig_shape[-1]
    A_3d = A.reshape(-1, M, N)
    transposed = M < N
    if transposed:
        A_3d = A_3d.transpose(-2, -1).contiguous()
        M, N = N, M
    if _can_use_triton_svd(A_3d, N, use_triton):
        Q_3d = _triton_batched_polar(A_3d.contiguous(), method="auto", compute_dtype=compute_dtype)
    else:
        Q_3d = _safe_polar_pytorch(A_3d)
    if transposed:
        Q_3d = Q_3d.transpose(-2, -1)
    return Q_3d.reshape(orig_shape)


def _safe_thin_svd_pytorch(A: Tensor, eps: float = 1e-5) -> Tuple[Tensor, Tensor, Tensor]:
    """Scale-guarded thin SVD (U, S, Vh) with smooth regularized fallback for degenerate/zero spectra."""
    orig_dtype = A.dtype
    with _fp32_guard(A.device):
        Af = A.float()
        _, _, N = Af.shape
        # Smooth Frobenius norm avoids zero-matrix amax gradient singularities
        scale = (Af.pow(2).sum(dim=(-2, -1), keepdim=True) + 1e-12).sqrt()
        An = Af / scale
        # Distinct deterministic diagonal jitter guarantees separated eigenvalues even at A == 0 or s_i == s_j
        G = torch.matmul(An.transpose(-2, -1), An)
        G = 0.5 * (G + G.transpose(-2, -1))
        jitter = torch.linspace(1.0, 3.0, N, device=G.device, dtype=G.dtype) * eps
        G_reg = G + torch.diag_embed(jitter).unsqueeze(0)
        evals, V_asc = torch.linalg.eigh(G_reg)
        evals = evals.flip(-1).clamp(min=eps)
        V = V_asc.flip(-1)
        S_norm = evals.sqrt()
        U = torch.matmul(An, V) / S_norm.unsqueeze(-2).clamp(min=eps)
        S = S_norm * scale.squeeze(-1)
        Vh = V.transpose(-2, -1)
    return U.to(orig_dtype), S.to(orig_dtype), Vh.to(orig_dtype)


def _safe_thin_svd(
    A: Tensor,
    *,
    use_triton: bool = True,
    compute_dtype: str = "fp32",
) -> Tuple[Tensor, Tensor, Tensor]:
    """Differentiable thin SVD (U, S, Vh) for batched tall matrices (..., M, N) with M >= N."""
    orig_batch = A.shape[:-2]
    M, N = A.shape[-2], A.shape[-1]
    A_3d = A.reshape(-1, M, N)
    if _can_use_triton_svd(A_3d, N, use_triton) and M >= N:
        U_3d, S_3d, Vh_3d = _triton_batched_svd(
            A_3d.contiguous(),
            method="auto",
            compute_dtype=compute_dtype,
            gap_eps=1e-5,
        )
    else:
        U_3d, S_3d, Vh_3d = _safe_thin_svd_pytorch(A_3d)
    return (
        U_3d.reshape(*orig_batch, M, N),
        S_3d.reshape(*orig_batch, N),
        Vh_3d.reshape(*orig_batch, N, N),
    )


def _topk_thin_svd(
    A: Tensor,
    rank: int,
    *,
    use_triton: bool = True,
    compute_dtype: str = "fp32",
    power_iters: int = 1,
    basis_seed: int = 1337,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Differentiable rank-r thin SVD (U_r, S_r, V_r) for A of shape (..., M, D).

    When `M >= D` and `D <= 32` and `rank >= D`, runs exact fused Triton thin-SVD directly.
    When `rank < min(M, D)` or `D > 32`, uses deterministic on-device range sketch + fused Triton
    Polar orthonormalization + compact `(D, r)` Triton thin-SVD so every SVD call stays inside the
    microsecond `N <= 32` Triton sweet spot.
    """
    orig_batch = A.shape[:-2]
    M, D = A.shape[-2], A.shape[-1]
    r = min(int(rank), M, D)
    A_3d = A.reshape(-1, M, D)

    if r == D and M >= D and D <= 32:
        U, S, Vh = _safe_thin_svd(A_3d, use_triton=use_triton, compute_dtype=compute_dtype)
        V = Vh.transpose(-2, -1)
        return (
            U.reshape(*orig_batch, M, r),
            S.reshape(*orig_batch, r),
            V.reshape(*orig_batch, D, r),
        )

    if r == M and D >= M and M <= 32:
        # Short wide matrix (M <= 32, M <= D): transpose -> thin SVD -> flip U/V
        Vt, S, Ut = _safe_thin_svd(A_3d.transpose(-2, -1), use_triton=use_triton, compute_dtype=compute_dtype)
        U = Ut.transpose(-2, -1)
        V = Vt
        return (
            U.reshape(*orig_batch, M, r),
            S.reshape(*orig_batch, r),
            V.reshape(*orig_batch, D, r),
        )

    # Deterministic on-device subspace sketch + singularity-free Polar orthonormalization (vmap-safe)
    with _fp32_guard(A.device):
        Af = A_3d.float()
        omega = _deterministic_probe(D, r, A.device, torch.float32, basis_seed + 31 * D + 7 * r).unsqueeze(0)
        Y = torch.matmul(Af, omega)  # (B, M, r)
        Q = _safe_polar(Y, use_triton=use_triton, compute_dtype=compute_dtype)  # (B, M, r) orthonormal cols
        for _ in range(max(0, int(power_iters))):
            Z = torch.matmul(Af.transpose(-2, -1), Q)  # (B, D, r)
            Z = _safe_polar(Z, use_triton=use_triton, compute_dtype=compute_dtype)
            Y = torch.matmul(Af, Z)  # (B, M, r)
            Q = _safe_polar(Y, use_triton=use_triton, compute_dtype=compute_dtype)
        # Compact core: B_core = Q^T A -> (B, r, D)
        B_core = torch.matmul(Q.transpose(-2, -1), Af)  # (B, r, D)
        if D >= r:
            V_c, S_r, U_c_h = _safe_thin_svd(
                B_core.transpose(-2, -1), use_triton=use_triton, compute_dtype=compute_dtype
            )
            U_r = torch.matmul(Q, U_c_h.transpose(-2, -1))  # (B, M, r)
            V_r = V_c  # (B, D, r)
        else:
            U_c, S_r, V_c_h = _safe_thin_svd(B_core, use_triton=use_triton, compute_dtype=compute_dtype)
            U_r = torch.matmul(Q, U_c)
            V_r = V_c_h.transpose(-2, -1)

    return (
        U_r.to(A.dtype).reshape(*orig_batch, M, r),
        S_r.to(A.dtype).reshape(*orig_batch, r),
        V_r.to(A.dtype).reshape(*orig_batch, D, r),
    )


def _apply_rope_compat(rope: Any, q: Tensor, k: Tensor, seq_len_q: int, seq_len_k: int) -> Tuple[Tensor, Tensor]:
    """Apply any GeoFractal RoPE component or callable cleanly to (B, H, S, Hd)."""
    if rope is None:
        return q, k
    if seq_len_q == seq_len_k or hasattr(rope, "band_pair_spans"):
        if hasattr(rope, "rotate"):
            try:
                return rope.rotate(q, k, seq_len=seq_len_q)
            except TypeError:
                return rope.rotate(q, k)
        if callable(rope):
            return rope(q, k)
    else:
        # Cross-attention with mismatched lengths: rotate Q and K separately if supported
        if hasattr(rope, "embed") and hasattr(rope, "_apply_rope"):
            cq, sq = rope.embed(seq_len_q)
            ck, sk = rope.embed(seq_len_k)
            return rope._apply_rope(q, cq.to(q.device, q.dtype), sq.to(q.device, q.dtype)), rope._apply_rope(
                k, ck.to(k.device, k.dtype), sk.to(k.device, k.dtype)
            )
    return q, k


def _prepare_bool_mask(mask: Optional[Tensor], B: int, Nq: int, Nk: int, device: torch.device) -> Optional[Tensor]:
    """Normalize arbitrary 2D/3D/4D attention mask to broadcastable bool tensor where True = keep."""
    if mask is None:
        return None
    m = mask.to(device=device)
    if m.dtype != torch.bool:
        # Support additive float masks (0 keep, -inf mask) or 0/1 masks
        if m.is_floating_point():
            m = m > -1e4
        else:
            m = m != 0
    if m.ndim == 2:
        if m.shape == (B, Nk):
            m = m[:, None, None, :]
        elif m.shape == (Nq, Nk):
            m = m[None, None, :, :]
        else:
            m = m[:, None, None, :Nk]
    elif m.ndim == 3:
        m = m[:, None, :, :]
    return m


# =============================================================================
# CONFIGURATION & MODES
# =============================================================================


class SVDAttentionMode(str, Enum):
    """Supported SVD attention mechanisms and matched baselines/controls."""

    SPECTRAL_BASIS = "spectral_basis"
    SPECTRAL_CHORDAL = "spectral_chordal"
    POLAR_SPECTRAL = "polar_spectral"
    POLAR_CHORDAL = "polar_chordal"
    PROCRUSTES_CROSS = "procrustes_cross"
    HYBRID_SVD_SOFTMAX = "hybrid_svd_softmax"
    HYBRID_SVD_CHORDAL = "hybrid_svd_chordal"
    BAND_POLAR_DECOUPLED = "band_polar_decoupled"
    PHASE_ANCHORED_PROCRUSTES = "phase_anchored_procrustes"
    SOFTMAX_QKNORM = "softmax_qknorm"
    CHORDAL_QKNORM = "chordal_qknorm"
    RANDOM_BASIS_NULL = "random_basis_null"


@dataclass
class SVDAttentionConfig:
    """Configuration for `SVDAttentionComponent`."""

    dim: int = 256
    num_heads: int = 8
    context_dim: Optional[int] = None
    mode: Union[SVDAttentionMode, str] = SVDAttentionMode.POLAR_SPECTRAL
    # Spectral / SVD rank parameters (Triton sweet spot: 2 <= rank <= 32)
    svd_rank: int = 16
    block_size: int = 16
    power_iters: int = 1
    # Precision & kernel controls
    use_triton: bool = True
    compute_dtype: str = "fp32"  # "fp32" or "fp64" inside Triton kernels
    qk_norm: bool = True
    fast_sdpa: bool = False
    # Spectral shaping & residual wiring
    causal: bool = False
    causal_chunk_size: int = 64
    spectral_alpha_init: float = 0.5  # 0.0 = pure polar (U V^T), 1.0 = unwhitened (U S V^T)
    learnable_spectrum: bool = True
    zero_init_gate: bool = False  # True -> exact 0.0 birth delta from QK-norm SDPA / Chordal
    zero_init_out: bool = False   # True -> exact 0.0 residual block birth (e.g. specialist)
    hybrid_init_svd_weight: float = 0.5
    procrustes_anchor_tokens: int = 0  # >0: pre-align K & V via shared anchor slots before SDPA
    # Decoupled Multirotary + SVD options (`band_polar_decoupled`, `phase_anchored_procrustes`)
    band_polar_placement: str = "pre"  # "pre" (before rotary), "post" (after rotary), or "both"
    band_pair_unit_norm: bool = True   # Equalize 2D pair radii on routing bands (replaces manual rho hold!)
    band_chordal: bool = False         # Use unit-sphere chordal differential on band_polar_decoupled
    band_linear_context: bool = False  # Use linear O(S) spectral SVD after band Polar decoupling
    phase_procrustes_temp: float = 12.0
    phase_procrustes_conf_thresh: float = 0.25
    # Standard Transformer options
    qkv_bias: bool = False
    out_bias: bool = True
    dropout: float = 0.0
    tuple_output: bool = True  # True matches GeoFractal StandardAttention (out, info)

    def __post_init__(self) -> None:
        if isinstance(self.mode, str):
            self.mode = SVDAttentionMode(self.mode.lower())
        if self.dim % self.num_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by num_heads ({self.num_heads})")
        if self.svd_rank < 2:
            raise ValueError(f"svd_rank must be >= 2, got {self.svd_rank}")
        if self.block_size < 2 or self.block_size > 32:
            raise ValueError(f"block_size must be in [2, 32], got {self.block_size}")
        if self.band_polar_placement not in ("pre", "post", "both"):
            raise ValueError(f"band_polar_placement must be 'pre', 'post', or 'both', got {self.band_polar_placement!r}")

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads


# =============================================================================
# CORE SVD ATTENTION COMPONENT (TorchComponent)
# =============================================================================


class SVDAttentionComponent(TorchComponent):
    """Differentiable SVD & Polar Attention Component for GeoFractal.

    Compatible with:
      - `geofractal.router.components.transformer_component` (`forward(x, mask=..., rope=..., return_info=...)`)
      - Cross-attention (`forward(x, context=ctx, mask=..., rope=...)`)
      - `DecoupledMultiRotary` (automatic band-local Polar decoupling & Phase-Anchored Procrustes)
      - `torch.compile` (pure tensor path when `return_info=False`)
      - `WideRouter` (`vmap`-safe fallback when funcorch-wrapped)
    """

    def __init__(
        self,
        name: str,
        config: SVDAttentionConfig,
        uuid: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name, uuid=uuid, **kwargs)
        self.config = config
        self.dim = config.dim
        self.context_dim = config.context_dim if config.context_dim is not None else config.dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.mode = config.mode
        self.scale = self.head_dim ** -0.5

        # Standard projections
        self.q_proj = nn.Linear(self.dim, self.dim, bias=config.qkv_bias)
        self.k_proj = nn.Linear(self.context_dim, self.dim, bias=config.qkv_bias)
        self.v_proj = nn.Linear(self.context_dim, self.dim, bias=config.qkv_bias)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=config.out_bias)
        if config.zero_init_out:
            nn.init.zeros_(self.out_proj.weight)
            if self.out_proj.bias is not None:
                nn.init.zeros_(self.out_proj.bias)

        # QK-RMSNorm (baseline hygiene)
        if config.qk_norm:
            self.q_norm = _RMSNorm(self.head_dim)
            self.k_norm = _RMSNorm(self.head_dim)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

        self.attn_dropout = nn.Dropout(config.dropout)

        # Mode-specific compact spectral parameters (wd=0 friendly, per-head)
        eff_rank = min(config.svd_rank, self.head_dim)
        self.eff_rank = eff_rank

        if self.mode in (
            SVDAttentionMode.SPECTRAL_BASIS,
            SVDAttentionMode.SPECTRAL_CHORDAL,
            SVDAttentionMode.HYBRID_SVD_SOFTMAX,
            SVDAttentionMode.HYBRID_SVD_CHORDAL,
            SVDAttentionMode.RANDOM_BASIS_NULL,
        ) or (self.mode == SVDAttentionMode.BAND_POLAR_DECOUPLED and config.band_linear_context):
            init_logit = math.log(max(config.spectral_alpha_init, 1e-4) / max(1.0 - config.spectral_alpha_init, 1e-4))
            self.spectral_alpha_logit = nn.Parameter(
                torch.full((1, self.num_heads, 1), init_logit),
                requires_grad=config.learnable_spectrum,
            )
            self.mode_gain = nn.Parameter(
                torch.ones(1, self.num_heads, eff_rank),
                requires_grad=config.learnable_spectrum,
            )
            self.mode_temp = nn.Parameter(
                torch.ones(1, self.num_heads, 1, 1),
                requires_grad=config.learnable_spectrum,
            )

        if self.mode in (
            SVDAttentionMode.POLAR_SPECTRAL,
            SVDAttentionMode.POLAR_CHORDAL,
            SVDAttentionMode.PROCRUSTES_CROSS,
            SVDAttentionMode.HYBRID_SVD_SOFTMAX,
            SVDAttentionMode.HYBRID_SVD_CHORDAL,
            SVDAttentionMode.BAND_POLAR_DECOUPLED,
            SVDAttentionMode.PHASE_ANCHORED_PROCRUSTES,
        ):
            if config.zero_init_gate:
                gate_val = 0.0
            elif self.mode in (SVDAttentionMode.HYBRID_SVD_SOFTMAX, SVDAttentionMode.HYBRID_SVD_CHORDAL):
                w0 = min(max(float(config.hybrid_init_svd_weight), -0.95), 0.95)
                gate_val = math.atanh(w0)
            elif self.mode == SVDAttentionMode.PROCRUSTES_CROSS and config.procrustes_anchor_tokens > 0:
                gate_val = 2.0  # tanh(2.0) ~ 0.964 -> load-bearing frame alignment from step 0
            elif self.mode == SVDAttentionMode.PHASE_ANCHORED_PROCRUSTES:
                gate_val = 2.5  # tanh(2.5) ~ 0.987 -> sharp zero-shot phase-anchored alignment
            elif self.mode == SVDAttentionMode.BAND_POLAR_DECOUPLED:
                gate_val = 2.0  # load-bearing per-band Polar decoupling from step 0
            else:
                gate_val = 0.5
            self.svd_gate = nn.Parameter(torch.full((1, self.num_heads, 1, 1), float(gate_val)))

        if self.mode == SVDAttentionMode.BAND_POLAR_DECOUPLED:
            # Up to 8 disjoint bands; exp(0) = 1.0 at birth
            self.band_log_gain = nn.Parameter(torch.zeros(1, self.num_heads, 8))

        if self.mode == SVDAttentionMode.PHASE_ANCHORED_PROCRUSTES:
            # Softplus inverse of phase_procrustes_temp so effective temperature starts at config value
            t0 = max(float(config.phase_procrustes_temp), 0.5)
            inv_sp = math.log(math.expm1(t0)) if t0 < 20.0 else t0
            self.phase_temp_logit = nn.Parameter(torch.full((1, self.num_heads, 1, 1), inv_sp))

        if self.mode in (
            SVDAttentionMode.CHORDAL_QKNORM,
            SVDAttentionMode.POLAR_CHORDAL,
            SVDAttentionMode.SPECTRAL_CHORDAL,
            SVDAttentionMode.HYBRID_SVD_CHORDAL,
        ) or (self.mode == SVDAttentionMode.BAND_POLAR_DECOUPLED and config.band_chordal):
            self.chord_alpha = nn.Parameter(torch.ones(1, self.num_heads, 1, 1))

    # -------------------------------------------------------------------------
    # Core SDPA Helper (QK-normed, fp32-guarded or bf16 Flash)
    # -------------------------------------------------------------------------

    def _sdpa(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        bool_mask: Optional[Tensor],
        causal: bool,
    ) -> Tensor:
        drop_p = self.config.dropout if self.training else 0.0
        use_flash = self.config.fast_sdpa and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)
        if bool_mask is not None:
            # Guard rows that are completely masked out against NaN softmax
            all_masked = ~bool_mask.any(dim=-1, keepdim=True)
            safe_mask = bool_mask | all_masked
            if causal and q.shape[-2] == k.shape[-2]:
                S = q.shape[-2]
                tri = torch.tril(torch.ones((S, S), device=q.device, dtype=torch.bool))[None, None, :, :]
                safe_mask = safe_mask & tri
                all_masked = ~safe_mask.any(dim=-1, keepdim=True)
                safe_mask = safe_mask | all_masked
                is_causal_arg = False
            else:
                is_causal_arg = False
        else:
            all_masked = None
            safe_mask = None
            is_causal_arg = bool(causal and q.shape[-2] == k.shape[-2])

        if use_flash:
            out = F.scaled_dot_product_attention(
                q.to(v.dtype),
                k.to(v.dtype),
                v,
                attn_mask=safe_mask,
                dropout_p=drop_p,
                is_causal=is_causal_arg,
            )
        else:
            with _fp32_guard(q.device):
                out = F.scaled_dot_product_attention(
                    q.float(),
                    k.float(),
                    v.float(),
                    attn_mask=safe_mask,
                    dropout_p=drop_p,
                    is_causal=is_causal_arg,
                ).to(v.dtype)
        if all_masked is not None:
            out = out.masked_fill(all_masked, 0.0)
        return out

    # -------------------------------------------------------------------------
    # Mode 1: Spectral-Basis SVD Attention (O(S * d * r))
    # -------------------------------------------------------------------------

    def _spectral_basis_bidirectional(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        bool_mask: Optional[Tensor],
        *,
        random_null: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Exact bidirectional rank-r Spectral-Basis SVD attention.

        For each (B, H):
          K_h = U_h Sigma_h V_h^T     (U_h: [S_k, r], Sigma_h: [r], V_h: [d_h, r])
          V_modes = U_h^T V_h         ([r, d_h], orthonormal spectral summary of values)
          Q_modes = (Q_h V_h) * g(Sigma_h) / sqrt(d_h)   ([S_q, r])
          O_h = softmax_r(Q_modes * temp) @ V_modes      ([S_q, d_h])
        """
        B, H, Nq, Hd = q.shape
        Nk = k.shape[-2]
        r = min(self.eff_rank, Nk, Hd)

        # Mask padded key/value tokens to zero before SVD
        k_eff = k
        v_eff = v
        if bool_mask is not None:
            if bool_mask.shape[-2] == 1:
                kv_keep = bool_mask.transpose(-2, -1).to(k.dtype)  # (B, 1, Nk, 1)
                k_eff = k * kv_keep
                v_eff = v * kv_keep

        with _fp32_guard(q.device):
            qf = q.float()
            kf = k_eff.float()
            vf = v_eff.float()

            if random_null:
                # Failing control: deterministic random-like orthonormal basis (independent of K's spectrum, vmap-safe)
                R_u = _deterministic_probe(Nk, r, q.device, torch.float32, 9001 + 17 * Nk + 13 * Hd).view(1, 1, Nk, r)
                R_v = _deterministic_probe(Hd, r, q.device, torch.float32, 13007 + 19 * Nk + 29 * Hd).view(1, 1, Hd, r)
                U_r = _safe_polar(R_u, use_triton=self.config.use_triton).expand(B, H, Nk, r)
                V_r = _safe_polar(R_v, use_triton=self.config.use_triton).expand(B, H, Hd, r)
                S_r = torch.ones((B, H, r), device=q.device, dtype=torch.float32)
            else:
                U_r, S_r, V_r = _topk_thin_svd(
                    kf,
                    rank=r,
                    use_triton=self.config.use_triton,
                    compute_dtype=self.config.compute_dtype,
                    power_iters=self.config.power_iters,
                )

            # Smooth learnable spectral transfer g(Sigma) = (Sigma / mean(Sigma))^alpha * gain
            alpha = torch.sigmoid(self.spectral_alpha_logit.float())  # (1, H, 1)
            s_mean = S_r.mean(dim=-1, keepdim=True).clamp(min=1e-6)
            s_norm = (S_r / s_mean).clamp(min=1e-6)
            gain = F.softplus(self.mode_gain[..., :r].float()) / math.log(2.0)  # ~1.0 at init
            spec_weight = (s_norm.pow(alpha)) * gain  # (B, H, r)

            # Compress V into the r orthonormal left-singular modes: (B, H, r, Hd)
            # Match per-head RMS of v_modes to vf so scale stays order-1 for any S=64..16384
            v_modes = torch.matmul(U_r.transpose(-2, -1), vf)
            v_rms = vf.pow(2).mean(dim=(-2, -1), keepdim=True).add(1e-12).sqrt()
            vm_rms = v_modes.pow(2).mean(dim=(-2, -1), keepdim=True).add(1e-12).sqrt()
            v_modes = v_modes * (v_rms / vm_rms)

            # Project queries into right-singular mode space and weight by shaped singular values
            q_proj_modes = torch.matmul(qf, V_r) * (self.scale * self.mode_temp.float().clamp(min=0.1, max=10.0))
            logits = q_proj_modes * spec_weight.unsqueeze(-2)  # (B, H, Nq, r)

            # Exact odd sign-preserving spectral competition:
            # f(-z) == -f(z) identically -> exact (-u_k, -v_k) SVD sign invariance!
            # Unit slope at 0, smooth everywhere, sum_k |w_k| <= 1, competitive mode sharpening.
            mag = (logits * logits + 1e-2).sqrt()
            weights = torch.tanh(logits) * F.softmax(mag, dim=-1)
            weights = self.attn_dropout(weights)
            out = torch.matmul(weights, v_modes)

        return out.to(q.dtype), S_r

    def _spectral_basis_causal(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        bool_mask: Optional[Tensor],
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Strictly causal chunked Spectral-Basis SVD Attention (zero future-token leak).

        Splits sequence S into chunks of size C (`causal_chunk_size`):
          - Within each chunk c: exact causal local SDPA (positions <= t inside chunk c).
          - From all strictly prior chunks (< c): compressed rank-r Triton thin-SVD spectral
            modes of prefix keys/values `K[:c*C], V[:c*C]`.
        Because chunk c NEVER reads any token from >= c*C in the spectral summary,
        d(out_t)/d(x_j) == 0 identically for every j > t.
        """
        B, H, S, Hd = q.shape
        if S < 8:
            out = self._sdpa(q, k, v, bool_mask, causal=True)
            return out, None
        C = min(max(16, int(self.config.causal_chunk_size)), max(4, S // 2))

        n_chunks = (S + C - 1) // C
        outs: List[Tensor] = []
        last_s: Optional[Tensor] = None

        for ci in range(n_chunks):
            st = ci * C
            ed = min(S, st + C)
            qc = q[:, :, st:ed, :]
            kc = k[:, :, st:ed, :]
            vc = v[:, :, st:ed, :]

            # 1. Exact strictly causal local SDPA inside current chunk
            local_out = self._sdpa(qc, kc, vc, None, causal=True)

            if ci == 0:
                outs.append(local_out)
                continue

            # 2. Strictly past prefix [0 : st] compressed via differentiable Triton thin-SVD
            k_past = k[:, :, :st, :]
            v_past = v[:, :, :st, :]
            past_out, s_past = self._spectral_basis_bidirectional(qc, k_past, v_past, None, random_null=False)
            last_s = s_past

            # Blend local causal detail + global spectral past smoothly (length-aware)
            past_frac = float(st) / float(ed)
            outs.append((1.0 - 0.5 * past_frac) * local_out + (0.5 * past_frac) * past_out)

        return torch.cat(outs, dim=-2), last_s

    # -------------------------------------------------------------------------
    # Mode 2 & 2b: Singularity-Free Polar / Polar-Chordal Full Attention
    # -------------------------------------------------------------------------

    def _apply_polar_block(self, xf: Tensor) -> Tensor:
        """Apply RMS-matched singularity-free Triton Polar to fp32 tensor `(B, H, S, Hd)`.

        - Bidirectional (`causal=False`): per-head sequence blocks `(S, b)`.
        - Causal (`causal=True`): strictly per-token across heads `(H, b)` (zero cross-time leak).
        """
        B, H, S, Hd = xf.shape
        if self.config.causal:
            tok = xf.transpose(1, 2).contiguous()  # (B, S, H, Hd)
            b = min(self.config.block_size, Hd)
            if Hd % b == 0 and H >= 2:
                n_blk = Hd // b
                mat = tok.view(B * S, H, n_blk, b).transpose(1, 2).reshape(B * S * n_blk, H, b)
                rms = mat.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12).sqrt()
                pol = _safe_polar(mat, use_triton=self.config.use_triton, compute_dtype=self.config.compute_dtype)
                pol_rms = pol.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12).sqrt()
                pol_scaled = pol * (rms / pol_rms)
                return (
                    pol_scaled.view(B * S, n_blk, H, b)
                    .transpose(1, 2)
                    .reshape(B, S, H, Hd)
                    .transpose(1, 2)
                )
            return F.normalize(xf, dim=-1, eps=1e-6) * xf.norm(dim=-1, keepdim=True)

        b = min(self.config.block_size, Hd, S)
        if Hd % b == 0 and b >= 2:
            n_blk = Hd // b
            mat = xf.reshape(B * H, S, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, S, b)
            rms = mat.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12).sqrt()
            pol = _safe_polar(mat, use_triton=self.config.use_triton, compute_dtype=self.config.compute_dtype)
            pol_rms = pol.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12).sqrt()
            pol_scaled = pol * (rms / pol_rms)
            return pol_scaled.view(B, H, n_blk, S, b).transpose(2, 3).reshape(B, H, S, Hd)
        return xf

    def _polar_spectral_forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        bool_mask: Optional[Tensor],
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """QK-norm SDPA followed by singularity-free Triton Polar orthogonalization."""
        base_out = self._sdpa(q, k, v, bool_mask, causal=self.config.causal)
        with _fp32_guard(base_out.device):
            xf = base_out.float()
            pol_out = self._apply_polar_block(xf)
            gate = torch.tanh(self.svd_gate.float())  # 0.0 exact at zero_init_gate=True
            out = xf + gate * (pol_out - xf)
        return out.to(base_out.dtype), None

    def _polar_chordal_forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        bool_mask: Optional[Tensor],
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Unit-sphere Chordal differential fused with singularity-free Triton Polar equalization.

        Combines `chordal_qknorm` (`u_bar - alpha * ref_hat`) with `polar_spectral`
        (`U V^T` block orthogonalization) in one strictly causal-safe operator.
        """
        Nq, Nk = q.shape[-2], k.shape[-2]
        with _fp32_guard(q.device):
            v_hat = F.normalize(v.float(), dim=-1, eps=1e-6)
            u_bar = self._sdpa(q.float(), k.float(), v_hat, bool_mask, causal=self.config.causal)
            ref_hat = v_hat if Nq == Nk else F.normalize(q.float(), dim=-1, eps=1e-6)
            chord = u_bar - self.chord_alpha.float() * ref_hat
            pol_out = self._apply_polar_block(chord)
            gate = torch.tanh(self.svd_gate.float())  # 0.0 exact -> bit-identical to chordal_qknorm
            out = chord + gate * (pol_out - chord)
        return out.to(q.dtype), None

    # -------------------------------------------------------------------------
    # Mode 3: Procrustes Cross-Covariance Frame-Aligning Attention
    # -------------------------------------------------------------------------

    def _procrustes_cross_forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        bool_mask: Optional[Tensor],
        *,
        is_cross: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Differentiable Orthogonal Procrustes Frame-Aligning Attention.

        Two modes:
          1. Anchored Pre-Alignment (`procrustes_anchor_tokens > 0` and not causal):
             Estimates exact orthogonal rotation `R = Polar(Q_a^T K_a / A + eps I)` from the
             first `A` shared anchor tokens BEFORE attention, aligns `K_aligned = K R^T` and
             `V_aligned = V R^T` into Q's coordinate frame, and computes `SDPA(Q, K_aligned, V_aligned)`.
             Solves unknown per-sample frame rotations where static Softmax attention is blind.
          2. Post-Attention Alignment (`procrustes_anchor_tokens == 0`):
             Aligns attended values into Q's frame via `Polar(Q^T V_bar)` (self-attention)
             or `Polar(Q^T K_bar)` (cross-attention), with strictly causal cumulative prefixes
             when `causal=True`.
        """
        B, H, Nq, Hd = q.shape
        Nk = k.shape[-2]
        b = min(self.config.block_size, Hd)
        if Hd % b != 0 or b < 2:
            return self._sdpa(q, k, v, bool_mask, causal=self.config.causal), None
        n_blk = Hd // b

        # Path A: Anchored pre-alignment BEFORE SDPA (solves unknown per-sample orthogonal rotations!)
        A_tok = int(self.config.procrustes_anchor_tokens)
        if A_tok > 0 and (not self.config.causal) and A_tok <= min(Nq, Nk):
            with _fp32_guard(q.device):
                qa = q[:, :, :A_tok, :].float().reshape(B * H, A_tok, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, A_tok, b)
                ka = k[:, :, :A_tok, :].float().reshape(B * H, A_tok, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, A_tok, b)
                eye = torch.eye(b, device=q.device, dtype=torch.float32).unsqueeze(0)
                C_a = torch.matmul(qa.transpose(-2, -1), ka) / float(A_tok) + 1e-4 * eye
                R_a = _safe_polar(C_a, use_triton=self.config.use_triton, compute_dtype=self.config.compute_dtype)

                k_blk = k.float().reshape(B * H, Nk, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nk, b)
                v_blk = v.float().reshape(B * H, Nk, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nk, b)
                k_al = torch.matmul(k_blk, R_a.transpose(-2, -1)).view(B, H, n_blk, Nk, b).transpose(2, 3).reshape(B, H, Nk, Hd)
                v_al = torch.matmul(v_blk, R_a.transpose(-2, -1)).view(B, H, n_blk, Nk, b).transpose(2, 3).reshape(B, H, Nk, Hd)

                gate = torch.tanh(self.svd_gate.float())
                k_eff = k.float() + gate * (k_al - k.float())
                v_eff = v.float() + gate * (v_al - v.float())
                out = self._sdpa(q.float(), k_eff, v_eff, bool_mask, causal=False)
            return out.to(q.dtype), None

        # Path B: Post-attention alignment (supports arbitrary Nq != Nk and strict causality)
        if is_cross:
            kv_cat = torch.cat((k, v), dim=-1)
            kv_bar = self._sdpa(q, k, kv_cat, bool_mask, causal=self.config.causal)
            ref_bar, v_bar = kv_bar.chunk(2, dim=-1)
        else:
            # In self-attention, align V_bar toward Q directly rather than scrambling V_proj with K_bar's basis
            v_bar = self._sdpa(q, k, v, bool_mask, causal=self.config.causal)
            ref_bar = v_bar

        with _fp32_guard(q.device):
            qf = q.float().reshape(B * H, Nq, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nq, b)
            rf = ref_bar.float().reshape(B * H, Nq, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nq, b)
            vf = v_bar.float().reshape(B * H, Nq, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nq, b)

            if self.config.causal:
                C_sz = max(16, int(self.config.causal_chunk_size))
                n_chunks = (Nq + C_sz - 1) // C_sz
                cov_running = torch.zeros((B * H * n_blk, b, b), device=q.device, dtype=torch.float32)
                eye = torch.eye(b, device=q.device, dtype=torch.float32).unsqueeze(0)
                v_aligned_chunks: List[Tensor] = []
                seen = 0
                for ci in range(n_chunks):
                    st = ci * C_sz
                    ed = min(Nq, st + C_sz)
                    if seen == 0:
                        v_aligned_chunks.append(vf[:, st:ed, :])
                    else:
                        C_past = (cov_running / float(seen)) + 1e-4 * eye
                        R_past = _safe_polar(
                            C_past, use_triton=self.config.use_triton, compute_dtype=self.config.compute_dtype
                        )
                        v_aligned_chunks.append(torch.matmul(vf[:, st:ed, :], R_past.transpose(-2, -1)))
                    cov_running = cov_running + torch.matmul(qf[:, st:ed, :].transpose(-2, -1), rf[:, st:ed, :])
                    seen += (ed - st)
                v_aligned = torch.cat(v_aligned_chunks, dim=1)
            else:
                eye = torch.eye(b, device=q.device, dtype=torch.float32).unsqueeze(0)
                C = torch.matmul(qf.transpose(-2, -1), rf) / float(max(Nq, 1)) + 1e-4 * eye
                R = _safe_polar(C, use_triton=self.config.use_triton, compute_dtype=self.config.compute_dtype)
                v_aligned = torch.matmul(vf, R.transpose(-2, -1))

            v_aligned = v_aligned.view(B, H, n_blk, Nq, b).transpose(2, 3).reshape(B, H, Nq, Hd)
            gate = torch.tanh(self.svd_gate.float())
            out = v_bar.float() + gate * (v_aligned - v_bar.float())

        return out.to(v_bar.dtype), None

    # -------------------------------------------------------------------------
    # Mode 4: Band-Polar Decoupled Multirotary SVD Attention
    # -------------------------------------------------------------------------

    def _get_band_spans(self, rope: Optional[Any]) -> List[Tuple[str, int, int, str]]:
        """Return disjoint rotate-half pair spans `[(name, st, ed, role), ...]` covering `[0, Hd // 2)`."""
        if rope is not None and hasattr(rope, "band_pair_spans"):
            spans = list(rope.band_pair_spans())
            if spans:
                return spans
        P = self.head_dim // 2
        step = max(2, min(self.config.block_size // 2, P))
        out: List[Tuple[str, int, int, str]] = []
        st = 0
        idx = 0
        while st < P:
            ed = min(P, st + step)
            # Avoid 1-pair tail if possible
            if P - ed == 1:
                ed = P
            out.append((f"band_{idx}", st, ed, "context"))
            st = ed
            idx += 1
        return out

    def _polar_decouple_bands(
        self,
        x: Tensor,
        spans: List[Tuple[str, int, int, str]],
        *,
        causal: bool,
    ) -> Tensor:
        """Apply RMS-matched per-band Triton Polar (`d_b <= 16` peak speed!) + routing pair unit-norm.

        - Bidirectional (`causal=False`): per-head Polar over `(S, d_b)` orthogonalizes every band's
          feature axes independently -> zero cross-band covariance bleed and uniform pair energy.
        - Causal (`causal=True`): strictly per-token across-heads Polar `(H, d_b)` + per-pair unit
          normalization on routing bands -> exact `0.0` future-token leak and zero manual `rho` hack!
        """
        B, H, S, Hd = x.shape
        P = Hd // 2
        with _fp32_guard(x.device):
            xf = x.float()
            first_chunks: List[Tensor] = []
            second_chunks: List[Tensor] = []
            gains = torch.exp(self.band_log_gain.float().clamp(min=-2.0, max=2.0))  # (1, H, 8)

            for idx, (_, st, ed, role) in enumerate(spans):
                pb = ed - st
                db = 2 * pb
                a_raw = xf[..., st:ed]
                b_raw = xf[..., P + st : P + ed]
                xb = torch.cat((a_raw, b_raw), dim=-1)  # (B, H, S, db)

                if db >= 2:
                    if causal:
                        if H >= 2 and db <= 32:
                            mat = xb.transpose(1, 2).contiguous().reshape(B * S, H, db)
                            rms = mat.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12).sqrt()
                            pol = _safe_polar(
                                mat, use_triton=self.config.use_triton, compute_dtype=self.config.compute_dtype
                            )
                            pol_rms = pol.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12).sqrt()
                            xb_pol = (pol * (rms / pol_rms)).view(B, S, H, db).transpose(1, 2)
                        else:
                            xb_pol = xb
                    else:
                        if db <= 32 and S >= 2:
                            mat = xb.reshape(B * H, S, db)
                            rms = mat.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12).sqrt()
                            pol = _safe_polar(
                                mat, use_triton=self.config.use_triton, compute_dtype=self.config.compute_dtype
                            )
                            pol_rms = pol.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12).sqrt()
                            xb_pol = (pol * (rms / pol_rms)).view(B, H, S, db)
                        else:
                            xb_pol = xb
                else:
                    xb_pol = xb

                a_dec = xb_pol[..., :pb]
                b_dec = xb_pol[..., pb:]

                # On discrete routing bands (`address`, `key_same`, `key_next`), equalize every 2D pair's
                # radius differentiably so no competitor key can outvote exact phase cancellation by norm!
                if self.config.band_pair_unit_norm and role == "routing":
                    rad = (a_dec * a_dec + b_dec * b_dec + 1e-6).sqrt()
                    # Match average pair norm of RMS-normalized head (~sqrt(2)) so routing band matches QK scale
                    a_dec = (a_dec / rad) * math.sqrt(2.0)
                    b_dec = (b_dec / rad) * math.sqrt(2.0)

                g_b = gains[:, :, min(idx, 7)].unsqueeze(-1).unsqueeze(-1)  # (1, H, 1, 1)
                first_chunks.append(a_dec * g_b)
                second_chunks.append(b_dec * g_b)

            x_dec = torch.cat(first_chunks + second_chunks, dim=-1)
            gate = torch.tanh(self.svd_gate.float())  # exact 0.0 at zero_init_gate=True
            out = xf + gate * (x_dec - xf)
        return out.to(x.dtype)

    def _band_polar_decoupled_forward(
        self,
        q_raw: Tensor,
        k_raw: Tensor,
        v: Tensor,
        rope: Optional[Any],
        bool_mask: Optional[Tensor],
        Nq: int,
        Nk: int,
        *,
        is_cross: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Per-band Polar decoupling around `DecoupledMultiRotary` (supports `pre`, `post`, `both`,
        optional Chordal differential, and optional `O(S)` linear-time spectral readout).
        """
        spans = self._get_band_spans(rope)
        placement = self.config.band_polar_placement
        causal = self.config.causal

        q, k = q_raw, k_raw
        if placement in ("pre", "both"):
            q = self._polar_decouple_bands(q, spans, causal=causal)
            k = self._polar_decouple_bands(k, spans, causal=causal)

        if rope is not None:
            q, k = _apply_rope_compat(rope, q, k, Nq, Nk)

        if placement == "post":
            q = self._polar_decouple_bands(q, spans, causal=causal)
            k = self._polar_decouple_bands(k, spans, causal=causal)

        singular_vals: Optional[Tensor] = None
        if self.config.band_linear_context:
            with _fp32_guard(q.device):
                v_use = F.normalize(v.float(), dim=-1, eps=1e-6) if self.config.band_chordal else v.float()
                if causal and (not is_cross):
                    u_out, singular_vals = self._spectral_basis_causal(q.float(), k.float(), v_use, bool_mask)
                else:
                    u_out, singular_vals = self._spectral_basis_bidirectional(
                        q.float(), k.float(), v_use, bool_mask, random_null=False
                    )
                if self.config.band_chordal:
                    ref_hat = v_use if Nq == Nk else F.normalize(q.float(), dim=-1, eps=1e-6)
                    out = u_out - self.chord_alpha.float() * ref_hat
                else:
                    out = u_out
                if placement == "both":
                    pol_out = self._apply_polar_block(out)
                    gate = torch.tanh(self.svd_gate.float())
                    out = out + gate * (pol_out - out)
            return out.to(q.dtype), singular_vals

        if self.config.band_chordal:
            with _fp32_guard(q.device):
                v_hat = F.normalize(v.float(), dim=-1, eps=1e-6)
                u_bar = self._sdpa(q.float(), k.float(), v_hat, bool_mask, causal=causal)
                ref_hat = v_hat if Nq == Nk else F.normalize(q.float(), dim=-1, eps=1e-6)
                out = u_bar - self.chord_alpha.float() * ref_hat
                if placement == "both":
                    pol_out = self._apply_polar_block(out)
                    gate = torch.tanh(self.svd_gate.float())
                    out = out + gate * (pol_out - out)
            return out.to(q.dtype), None

        out = self._sdpa(q, k, v, bool_mask, causal=causal)
        if placement == "both":
            with _fp32_guard(out.device):
                xf = out.float()
                pol_out = self._apply_polar_block(xf)
                gate = torch.tanh(self.svd_gate.float())
                out = (xf + gate * (pol_out - xf)).to(out.dtype)
        return out, None

    # -------------------------------------------------------------------------
    # Mode 5: Phase-Anchored Procrustes Cross-Sense Alignment (Zero Fixed Anchors!)
    # -------------------------------------------------------------------------

    def _phase_anchored_procrustes_forward(
        self,
        q_raw: Tensor,
        k_raw: Tensor,
        v: Tensor,
        rope: Optional[Any],
        bool_mask: Optional[Tensor],
        Nq: int,
        Nk: int,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Automatic zero-anchor Orthogonal Procrustes alignment driven by multirotary phase correspondence.

        1. Uses the content-free multirotary routing band (`rope.compute_routing_carriers`) to compute
           rotation-invariant phase correspondences `P_phase [B, H, Nq, Nk]` and match confidences
           `w_conf [B, Nq]` — completely immune to unknown orthogonal rotations `R in O(d)` on `K, V`
           and completely invariant to token shuffling!
        2. Solves differentiable Triton Polar `R* = Polar(Q^T diag(w_conf) P_phase K / sum(w_conf) + eps I)`
           over `block_size`-width feature blocks.
        3. Aligns ALL keys and values (`K_al = K (R*)^T`, `V_al = V (R*)^T`) into Q's coordinate frame
           so even completely novel, un-keyed queries retrieve accurately from the rotated stream!
        """
        B, H, _, Hd = q_raw.shape
        b = min(self.config.block_size, Hd)
        if Hd % b != 0 or b < 2:
            q_rot, k_rot = _apply_rope_compat(rope, q_raw, k_raw, Nq, Nk) if rope is not None else (q_raw, k_raw)
            return self._sdpa(q_rot, k_rot, v, bool_mask, causal=self.config.causal), None
        n_blk = Hd // b

        carriers = None
        if rope is not None and hasattr(rope, "compute_routing_carriers"):
            carriers = rope.compute_routing_carriers(B, Nq, Nk, q_raw.device)

        with _fp32_guard(q_raw.device):
            temp = F.softplus(self.phase_temp_logit.float()).clamp(min=0.5, max=40.0)  # (1, H, 1, 1)
            qf_all = q_raw.float()
            kf_all = k_raw.float()
            vf_all = v.float()

            if carriers is not None:
                cq, ck, q_bound, k_bound = carriers
                # (B, Nq, Nk) in [-1, 1], exact +1.0 on matching keys regardless of frame rotation!
                cos_phase = torch.matmul(cq, ck.transpose(-1, -2))
                logits_p = cos_phase[:, None, :, :] * temp  # (B, H, Nq, Nk)
                k_allow = k_bound[:, None, None, :]  # (B, 1, 1, Nk)
                if bool_mask is not None:
                    k_allow = k_allow & bool_mask
                if self.config.causal and Nq == Nk:
                    tri = torch.tril(torch.ones((Nq, Nk), device=q_raw.device, dtype=torch.bool))[None, None]
                    k_allow = k_allow & tri
                row_any = k_allow.any(dim=-1, keepdim=True)
                safe_allow = k_allow | (~row_any)
                logits_p = logits_p.masked_fill(~safe_allow, -1e4)
                P_phase = torch.softmax(logits_p, dim=-1) * row_any.float()

                peak = cos_phase.masked_fill(~k_bound[:, None, :], -1.0).max(dim=-1).values  # (B, Nq)
                w_conf = F.relu(peak - float(self.config.phase_procrustes_conf_thresh)).pow(2) * q_bound.float()
                w_conf_h = w_conf[:, None, :, None]  # (B, 1, Nq, 1)
            else:
                # Fallback without explicit DecoupledMultiRotary streams: use second half of pairs as phase channel
                P = Hd // 2
                p_half = max(1, P // 2)
                qp = torch.cat((qf_all[..., p_half:P], qf_all[..., P + p_half :]), dim=-1)
                kp = torch.cat((kf_all[..., p_half:P], kf_all[..., P + p_half :]), dim=-1)
                qp = F.normalize(qp, dim=-1, eps=1e-6)
                kp = F.normalize(kp, dim=-1, eps=1e-6)
                cos_phase = torch.matmul(qp, kp.transpose(-1, -2))  # (B, H, Nq, Nk)
                logits_p = cos_phase * temp
                if bool_mask is not None:
                    row_any = bool_mask.any(dim=-1, keepdim=True)
                    logits_p = logits_p.masked_fill(~(bool_mask | (~row_any)), -1e4)
                if self.config.causal and Nq == Nk:
                    tri = torch.tril(torch.ones((Nq, Nk), device=q_raw.device, dtype=torch.bool))[None, None]
                    logits_p = logits_p.masked_fill(~tri, -1e4)
                P_phase = torch.softmax(logits_p, dim=-1)
                w_conf_h = torch.ones((B, H, Nq, 1), device=q_raw.device, dtype=torch.float32)

            eye = torch.eye(b, device=q_raw.device, dtype=torch.float32).unsqueeze(0)
            k_blk = kf_all.reshape(B * H, Nk, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nk, b)
            v_blk = vf_all.reshape(B * H, Nk, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nk, b)

            if self.config.causal and Nq == Nk:
                # Strictly causal chunked prefix Procrustes (zero future leak!)
                C_sz = max(16, int(self.config.causal_chunk_size))
                n_chunks = (Nq + C_sz - 1) // C_sz
                q_blk = qf_all.reshape(B * H, Nq, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nq, b)
                # Matched keys at each query position (already strictly causal via P_phase)
                k_matched = torch.matmul(P_phase, kf_all)
                km_blk = k_matched.reshape(B * H, Nq, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nq, b)
                w_blk = w_conf_h.expand(B, H, Nq, 1).reshape(B * H, Nq, 1).unsqueeze(1).expand(-1, n_blk, -1, -1).reshape(B * H * n_blk, Nq, 1)

                cov_run = torch.zeros((B * H * n_blk, b, b), device=q_raw.device, dtype=torch.float32)
                w_run = torch.zeros((B * H * n_blk, 1, 1), device=q_raw.device, dtype=torch.float32)
                v_al_chunks: List[Tensor] = []
                # Run causal SDPA first then align chunk-by-chunk with strictly past R*
                q_rot, k_rot = _apply_rope_compat(rope, q_raw, k_raw, Nq, Nk) if rope is not None else (q_raw, k_raw)
                v_bar = self._sdpa(q_rot.float(), k_rot.float(), vf_all, bool_mask, causal=True)
                vb_blk = v_bar.reshape(B * H, Nq, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nq, b)
                for ci in range(n_chunks):
                    st = ci * C_sz
                    ed = min(Nq, st + C_sz)
                    if ci == 0:
                        v_al_chunks.append(vb_blk[:, st:ed, :])
                    else:
                        C_past = cov_run / w_run.clamp(min=1e-4) + 1e-4 * eye
                        R_past = _safe_polar(
                            C_past, use_triton=self.config.use_triton, compute_dtype=self.config.compute_dtype
                        )
                        v_al_chunks.append(torch.matmul(vb_blk[:, st:ed, :], R_past.transpose(-2, -1)))
                    qw = q_blk[:, st:ed, :] * w_blk[:, st:ed, :]
                    cov_run = cov_run + torch.matmul(qw.transpose(-2, -1), km_blk[:, st:ed, :])
                    w_run = w_run + w_blk[:, st:ed, :].sum(dim=1, keepdim=True)
                v_aligned = torch.cat(v_al_chunks, dim=1).view(B, H, n_blk, Nq, b).transpose(2, 3).reshape(B, H, Nq, Hd)
                gate = torch.tanh(self.svd_gate.float())
                out = v_bar + gate * (v_aligned - v_bar)
                return out.to(q_raw.dtype), None

            # Bidirectional / Cross-Attention: recover global frame rotation R* BEFORE final SDPA!
            k_matched = torch.matmul(P_phase, kf_all)  # (B, H, Nq, Hd)
            qw_all = qf_all * w_conf_h  # (B, H, Nq, Hd)
            qw_blk = qw_all.reshape(B * H, Nq, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nq, b)
            km_blk = k_matched.reshape(B * H, Nq, n_blk, b).transpose(1, 2).reshape(B * H * n_blk, Nq, b)
            w_sum = (
                w_conf_h.expand(B, H, Nq, 1)
                .sum(dim=2, keepdim=True)
                .reshape(B * H, 1, 1, 1)
                .expand(-1, n_blk, 1, 1)
                .reshape(B * H * n_blk, 1, 1)
                .clamp(min=1e-4)
            )
            C = torch.matmul(qw_blk.transpose(-2, -1), km_blk) / w_sum + 1e-4 * eye
            R_star = _safe_polar(C, use_triton=self.config.use_triton, compute_dtype=self.config.compute_dtype)

            k_al = torch.matmul(k_blk, R_star.transpose(-2, -1)).view(B, H, n_blk, Nk, b).transpose(2, 3).reshape(B, H, Nk, Hd)
            v_al = torch.matmul(v_blk, R_star.transpose(-2, -1)).view(B, H, n_blk, Nk, b).transpose(2, 3).reshape(B, H, Nk, Hd)

            gate = torch.tanh(self.svd_gate.float())  # exact 0.0 when zero_init_gate=True
            k_eff = kf_all + gate * (k_al - kf_all)
            v_eff = vf_all + gate * (v_al - vf_all)

            if rope is not None:
                q_fin, k_fin = _apply_rope_compat(rope, qf_all, k_eff, Nq, Nk)
            else:
                q_fin, k_fin = qf_all, k_eff

            out = self._sdpa(q_fin, k_fin, v_eff, bool_mask, causal=False)
        return out.to(q_raw.dtype), None

    # -------------------------------------------------------------------------
    # Forward Dispatch
    # -------------------------------------------------------------------------

    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        rope: Optional[Any] = None,
        return_info: bool = False,
        context: Optional[Tensor] = None,
        context_v: Optional[Tensor] = None,
    ) -> Union[Tensor, Tuple[Tensor, Optional[Dict[str, Any]]]]:
        """Forward pass supporting self-attention (`context=None`) and cross-attention (`context!=None`)."""
        B, Nq, _ = x.shape
        k_in = x if context is None else context
        v_in = k_in if context_v is None else context_v
        Nk = k_in.shape[1]
        H, Hd = self.num_heads, self.head_dim

        q = self.q_norm(self.q_proj(x).view(B, Nq, H, Hd).transpose(1, 2))
        k = self.k_norm(self.k_proj(k_in).view(B, Nk, H, Hd).transpose(1, 2))
        v = self.v_proj(v_in).view(B, Nk, H, Hd).transpose(1, 2)

        bool_mask = _prepare_bool_mask(mask, B, Nq, Nk, x.device)
        singular_vals: Optional[Tensor] = None

        # Modes that orchestrate rotary application around pre-rotary Polar / Procrustes alignment
        if self.mode == SVDAttentionMode.BAND_POLAR_DECOUPLED:
            attn_out, singular_vals = self._band_polar_decoupled_forward(
                q, k, v, rope, bool_mask, Nq, Nk, is_cross=(context is not None)
            )
        elif self.mode == SVDAttentionMode.PHASE_ANCHORED_PROCRUSTES:
            attn_out, singular_vals = self._phase_anchored_procrustes_forward(
                q, k, v, rope, bool_mask, Nq, Nk
            )
        else:
            if rope is not None:
                q, k = _apply_rope_compat(rope, q, k, Nq, Nk)

            if self.mode == SVDAttentionMode.SOFTMAX_QKNORM:
                attn_out = self._sdpa(q, k, v, bool_mask, causal=self.config.causal)

            elif self.mode == SVDAttentionMode.CHORDAL_QKNORM:
                with _fp32_guard(x.device):
                    v_hat = F.normalize(v.float(), dim=-1, eps=1e-6)
                    u_bar = self._sdpa(q.float(), k.float(), v_hat, bool_mask, causal=self.config.causal)
                    ref_hat = v_hat if Nq == Nk else F.normalize(q.float(), dim=-1, eps=1e-6)
                    attn_out = (u_bar - self.chord_alpha.float() * ref_hat).to(x.dtype)

            elif self.mode == SVDAttentionMode.SPECTRAL_BASIS:
                if self.config.causal and context is None:
                    attn_out, singular_vals = self._spectral_basis_causal(q, k, v, bool_mask)
                else:
                    attn_out, singular_vals = self._spectral_basis_bidirectional(
                        q, k, v, bool_mask, random_null=False
                    )

            elif self.mode == SVDAttentionMode.SPECTRAL_CHORDAL:
                # Pure O(S * d * r) linear-time sign-invariant SVD attention + unit-sphere chordal differential
                with _fp32_guard(x.device):
                    v_hat = F.normalize(v.float(), dim=-1, eps=1e-6)
                    if self.config.causal and context is None:
                        u_svd, singular_vals = self._spectral_basis_causal(q.float(), k.float(), v_hat, bool_mask)
                    else:
                        u_svd, singular_vals = self._spectral_basis_bidirectional(
                            q.float(), k.float(), v_hat, bool_mask, random_null=False
                        )
                    ref_hat = v_hat if Nq == Nk else F.normalize(q.float(), dim=-1, eps=1e-6)
                    attn_out = (u_svd - self.chord_alpha.float() * ref_hat).to(x.dtype)

            elif self.mode == SVDAttentionMode.RANDOM_BASIS_NULL:
                attn_out, singular_vals = self._spectral_basis_bidirectional(
                    q, k, v, bool_mask, random_null=True
                )

            elif self.mode == SVDAttentionMode.POLAR_SPECTRAL:
                attn_out, singular_vals = self._polar_spectral_forward(q, k, v, bool_mask)

            elif self.mode == SVDAttentionMode.POLAR_CHORDAL:
                attn_out, singular_vals = self._polar_chordal_forward(q, k, v, bool_mask)

            elif self.mode == SVDAttentionMode.PROCRUSTES_CROSS:
                attn_out, singular_vals = self._procrustes_cross_forward(
                    q, k, v, bool_mask, is_cross=(context is not None)
                )

            elif self.mode == SVDAttentionMode.HYBRID_SVD_SOFTMAX:
                sdpa_out = self._sdpa(q, k, v, bool_mask, causal=self.config.causal)
                if self.config.causal and context is None:
                    svd_out, singular_vals = self._spectral_basis_causal(q, k, v, bool_mask)
                else:
                    svd_out, singular_vals = self._spectral_basis_bidirectional(
                        q, k, v, bool_mask, random_null=False
                    )
                w = torch.tanh(self.svd_gate.float()).to(sdpa_out.dtype)
                attn_out = sdpa_out + w * (svd_out - sdpa_out)

            elif self.mode == SVDAttentionMode.HYBRID_SVD_CHORDAL:
                with _fp32_guard(x.device):
                    v_hat = F.normalize(v.float(), dim=-1, eps=1e-6)
                    u_bar = self._sdpa(q.float(), k.float(), v_hat, bool_mask, causal=self.config.causal)
                    if self.config.causal and context is None:
                        u_svd, singular_vals = self._spectral_basis_causal(q.float(), k.float(), v_hat, bool_mask)
                    else:
                        u_svd, singular_vals = self._spectral_basis_bidirectional(
                            q.float(), k.float(), v_hat, bool_mask, random_null=False
                        )
                    w = torch.tanh(self.svd_gate.float())
                    u_mix = u_bar + w * (u_svd - u_bar)
                    ref_hat = v_hat if Nq == Nk else F.normalize(q.float(), dim=-1, eps=1e-6)
                    attn_out = (u_mix - self.chord_alpha.float() * ref_hat).to(x.dtype)

            else:
                raise ValueError(f"Unsupported SVDAttentionMode: {self.mode}")

        out = self.out_proj(attn_out.transpose(1, 2).contiguous().view(B, Nq, self.dim))

        if not self.config.tuple_output and not return_info:
            return out

        if return_info:
            info: Dict[str, Any] = {
                "mode": self.mode.value,
                "used_triton": _can_use_triton_svd(x, min(self.config.block_size, self.head_dim), self.config.use_triton),
            }
            if singular_vals is not None:
                info["singular_values"] = singular_vals.detach()
            return out, info

        return out, None

    def extra_repr(self) -> str:
        return (
            f"name='{self.name}', dim={self.dim}, heads={self.num_heads}, "
            f"mode={self.mode.value}, rank={self.eff_rank}, block={self.config.block_size}, "
            f"causal={self.config.causal}, triton={self.config.use_triton}"
        )


# =============================================================================
# UNIVERSAL SHOEHORN ADAPTERS (DROP-IN REPLACEMENT FOR KNOWN-GOOD SYSTEMS)
# =============================================================================


class SVDMultiheadAttentionAdapter(nn.Module):
    """Drop-in replacement for `torch.nn.MultiheadAttention` (`batch_first=True` or `False`).

    Allows shoehorning `SVDAttentionComponent` directly into any standard PyTorch
    `nn.TransformerEncoder`, `nn.TransformerDecoder`, ViT, or custom model without
    modifying upstream class definitions.
    """

    def __init__(
        self,
        name: str,
        embed_dim: int,
        num_heads: int,
        config: Optional[SVDAttentionConfig] = None,
        batch_first: bool = True,
        copy_from: Optional[nn.MultiheadAttention] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.batch_first = batch_first
        cfg = config or SVDAttentionConfig(dim=embed_dim, num_heads=num_heads, tuple_output=False)
        if cfg.dim != embed_dim or cfg.num_heads != num_heads:
            cfg = SVDAttentionConfig(
                **{**cfg.__dict__, "dim": embed_dim, "num_heads": num_heads, "tuple_output": False}
            )
        else:
            cfg = SVDAttentionConfig(**{**cfg.__dict__, "tuple_output": False})
        self.svd_attn = SVDAttentionComponent(name, cfg)
        if copy_from is not None:
            self._copy_weights_from_mha(copy_from)

    @torch.no_grad()
    def _copy_weights_from_mha(self, mha: nn.MultiheadAttention) -> None:
        if getattr(mha, "in_proj_weight", None) is not None and mha.in_proj_weight.shape == (3 * self.embed_dim, self.embed_dim):
            wq, wk, wv = mha.in_proj_weight.chunk(3, dim=0)
            self.svd_attn.q_proj.weight.copy_(wq)
            self.svd_attn.k_proj.weight.copy_(wk)
            self.svd_attn.v_proj.weight.copy_(wv)
            if mha.in_proj_bias is not None and self.svd_attn.q_proj.bias is not None:
                bq, bk, bv = mha.in_proj_bias.chunk(3, dim=0)
                self.svd_attn.q_proj.bias.copy_(bq)
                self.svd_attn.k_proj.bias.copy_(bk)
                self.svd_attn.v_proj.bias.copy_(bv)
        if hasattr(mha, "out_proj") and mha.out_proj.weight.shape == self.svd_attn.out_proj.weight.shape:
            self.svd_attn.out_proj.weight.copy_(mha.out_proj.weight)
            if mha.out_proj.bias is not None and self.svd_attn.out_proj.bias is not None:
                self.svd_attn.out_proj.bias.copy_(mha.out_proj.bias)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = False,
        attn_mask: Optional[Tensor] = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)
        context = None if key.data_ptr() == query.data_ptr() and key.shape == query.shape else key
        context_v = None if value.data_ptr() == key.data_ptr() and value.shape == key.shape else value
        mask = None
        if key_padding_mask is not None:
            # PyTorch MHA uses True = ignore; convert to True = keep
            mask = ~key_padding_mask.bool()
        elif attn_mask is not None:
            mask = attn_mask
        prev_causal = self.svd_attn.config.causal
        if is_causal and not prev_causal:
            self.svd_attn.config.causal = True
        try:
            out = self.svd_attn(query, mask=mask, context=context, context_v=context_v, return_info=False)
            if isinstance(out, tuple):
                out = out[0]
        finally:
            self.svd_attn.config.causal = prev_causal
        if not self.batch_first:
            out = out.transpose(0, 1)
        return out, None


def create_svd_attention(
    name: str = "svd_attn",
    dim: int = 256,
    num_heads: int = 8,
    mode: Union[SVDAttentionMode, str] = SVDAttentionMode.POLAR_SPECTRAL,
    **kwargs,
) -> SVDAttentionComponent:
    """Convenience factory for `SVDAttentionComponent`."""
    cfg = SVDAttentionConfig(dim=dim, num_heads=num_heads, mode=mode, **kwargs)
    return SVDAttentionComponent(name, cfg)


def shoehorn_svd_attention(
    model: nn.Module,
    mode: Union[SVDAttentionMode, str] = SVDAttentionMode.POLAR_SPECTRAL,
    *,
    svd_rank: int = 16,
    block_size: int = 16,
    causal: bool = False,
    use_triton: bool = True,
    compute_dtype: str = "fp32",
    qk_norm: bool = True,
    zero_init_gate: bool = False,
    copy_weights: bool = True,
    layer_filter: Optional[Callable[[str, nn.Module], bool]] = None,
    **extra_cfg_kwargs,
) -> List[str]:
    """Shoehorn `SVDAttentionComponent` in-place into known-good PyTorch & GeoFractal models.

    Automatically detects and replaces:
      1. `geofractal.router.components.transformer_component.StandardAttention`
         (inside `Transformer`, `PreNormBlock`, `PostNormBlock`, `ParallelBlock`,
         `SandwichBlock`, `ConfigurableTower`, and `ConfigurableCollective`)
      2. `torch.nn.MultiheadAttention` (inside `nn.TransformerEncoder`, ViTs, etc.)

    Returns the list of replaced module paths (empty if none matched).
    Leaves all non-matching modules untouched.
    """
    from geofractal.router.components.transformer_component import StandardAttention

    replaced: List[str] = []

    def _recurse(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if layer_filter is not None and not layer_filter(full_name, child):
                _recurse(child, full_name)
                continue

            if isinstance(child, StandardAttention):
                cfg = SVDAttentionConfig(
                    dim=child.dim,
                    num_heads=child.num_heads,
                    mode=mode,
                    svd_rank=min(svd_rank, child.head_dim),
                    block_size=min(block_size, child.head_dim),
                    causal=causal,
                    use_triton=use_triton,
                    compute_dtype=compute_dtype,
                    qk_norm=qk_norm,
                    zero_init_gate=zero_init_gate,
                    qkv_bias=(child.q_proj.bias is not None),
                    out_bias=(child.out_proj.bias is not None),
                    dropout=float(child.attn_dropout.p),
                    tuple_output=True,
                    **extra_cfg_kwargs,
                )
                new_mod = SVDAttentionComponent(name=f"{child.name}_svd", config=cfg)
                if copy_weights:
                    with torch.no_grad():
                        new_mod.q_proj.weight.copy_(child.q_proj.weight)
                        new_mod.k_proj.weight.copy_(child.k_proj.weight)
                        new_mod.v_proj.weight.copy_(child.v_proj.weight)
                        new_mod.out_proj.weight.copy_(child.out_proj.weight)
                        if child.q_proj.bias is not None and new_mod.q_proj.bias is not None:
                            new_mod.q_proj.bias.copy_(child.q_proj.bias)
                            new_mod.k_proj.bias.copy_(child.k_proj.bias)
                            new_mod.v_proj.bias.copy_(child.v_proj.bias)
                        if child.out_proj.bias is not None and new_mod.out_proj.bias is not None:
                            new_mod.out_proj.bias.copy_(child.out_proj.bias)
                new_mod.to(device=child.q_proj.weight.device, dtype=child.q_proj.weight.dtype)
                setattr(parent, child_name, new_mod)
                replaced.append(full_name)

            elif isinstance(child, nn.MultiheadAttention):
                hd = child.embed_dim // child.num_heads
                cfg = SVDAttentionConfig(
                    dim=child.embed_dim,
                    num_heads=child.num_heads,
                    mode=mode,
                    svd_rank=min(svd_rank, hd),
                    block_size=min(block_size, hd),
                    causal=causal,
                    use_triton=use_triton,
                    compute_dtype=compute_dtype,
                    qk_norm=qk_norm,
                    zero_init_gate=zero_init_gate,
                    qkv_bias=(getattr(child, "in_proj_bias", None) is not None),
                    out_bias=(child.out_proj.bias is not None),
                    dropout=float(child.dropout),
                    tuple_output=False,
                    **extra_cfg_kwargs,
                )
                adapter = SVDMultiheadAttentionAdapter(
                    name=f"{full_name.replace('.', '_')}_svd",
                    embed_dim=child.embed_dim,
                    num_heads=child.num_heads,
                    config=cfg,
                    batch_first=bool(child.batch_first),
                    copy_from=child if copy_weights else None,
                )
                dev = child.out_proj.weight.device
                dt = child.out_proj.weight.dtype
                adapter.to(device=dev, dtype=dt)
                setattr(parent, child_name, adapter)
                replaced.append(full_name)

            else:
                _recurse(child, full_name)

    _recurse(model)
    return replaced


def shoehorn_svd_attention_schedule(
    model: nn.Module,
    schedule: Iterable[Union[SVDAttentionMode, str]],
    *,
    svd_rank: int = 32,
    block_size: int = 16,
    causal: bool = False,
    use_triton: bool = True,
    compute_dtype: str = "fp32",
    qk_norm: bool = True,
    zero_init_gate: bool = False,
    copy_weights: bool = True,
    **extra_cfg_kwargs,
) -> List[Tuple[str, str]]:
    """Replace attention layers in-place cycling through a per-layer mode `schedule`.

    Example (2:1 linear-SVD to Polar exact-recall hybrid stack):
        `shoehorn_svd_attention_schedule(model, ["spectral_basis", "spectral_basis", "polar_spectral"], causal=True)`

    Returns a list of `(module_path, assigned_mode_value)` pairs.
    """
    sched = [m if isinstance(m, SVDAttentionMode) else SVDAttentionMode(str(m).lower()) for m in schedule]
    if not sched:
        raise ValueError("schedule must contain at least one attention mode")

    from geofractal.router.components.transformer_component import StandardAttention

    targets: List[Tuple[nn.Module, str, str, nn.Module]] = []

    def _collect(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, (StandardAttention, nn.MultiheadAttention)):
                targets.append((parent, child_name, full_name, child))
            else:
                _collect(child, full_name)

    _collect(model)
    assigned: List[Tuple[str, str]] = []
    for idx, (parent, child_name, full_name, child) in enumerate(targets):
        m = sched[idx % len(sched)]
        shoehorn_svd_attention(
            parent,
            mode=m,
            svd_rank=svd_rank,
            block_size=block_size,
            causal=causal,
            use_triton=use_triton,
            compute_dtype=compute_dtype,
            qk_norm=qk_norm,
            zero_init_gate=zero_init_gate,
            copy_weights=copy_weights,
            layer_filter=lambda name, _mod, target=child_name: name == target,
            **extra_cfg_kwargs,
        )
        assigned.append((full_name, m.value))
    return assigned


__all__ = [
    "SVDAttentionMode",
    "SVDAttentionConfig",
    "SVDAttentionComponent",
    "SVDMultiheadAttentionAdapter",
    "create_svd_attention",
    "shoehorn_svd_attention",
    "shoehorn_svd_attention_schedule",
]
