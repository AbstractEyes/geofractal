"""
Rotary Frequency Banks & Explicit Unit-Carrier Cross-Attention FIND Bus
=======================================================================

Implements the audited rotary and phase-coded addressing primitives:
  - ScaledRoPE NTK x4, golden-irrational Weyl frequencies, and orthonormal simplex anchors
  - Key-in-rotation FIND cross-attention binding:
      1. Cross-attention eliminates self-twin collisions automatically, so pure
         phase locks without needing an external rho=2.18 key-length hack.
      2. An explicit unit carrier on the FIND phase channels removes token-class
         angle tilt completely.
      3. Token-level residual write-in preserves bound payload (never mean-pool
         washout).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def fp32_guard(device: torch.device):
    """Disable autocast for a short block so strict-fp32 matmul/bmm/SDPA/trig ops never silently downcast to bf16."""
    dev_type = device.type if device.type in ("cuda", "cpu", "xpu", "mps") else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


class RMSNorm(nn.Module):
    """Parameter-light RMSNorm (always zero weight decay in scoped AdamW).

    Uses PyTorch's fused `F.rms_norm` kernel (internal fp32 variance accumulation) when available.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps).to(x.dtype)
        with fp32_guard(x.device):
            xf = x.float()
            rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
            out = (xf * rms) * self.weight.float()
        return out.to(x.dtype)


def build_rotary_frequencies(
    pairs: int,
    kind: str = "scaled_ntk4",
    theta: float = 10000.0,
    scale_factor: float = 4.0,
) -> torch.Tensor:
    """Return exact float64-derived pair frequencies (radians / unit step) as float32 tensor.

    Supported kinds:
      - 'scaled_ntk4':       ScaledRoPE NTK x4
      - 'golden_irrational': Smooth geometric span + golden-ratio Weyl irrational offset (zero primes)
      - 'rope':              Standard RoPE theta^(-j/P)
      - 'residue':           Co-prime / prime moduli 2*pi / m_j
      - 'simplex':           Orthonormal simplex anchors 2*pi*k / (2*P + 1)
    """
    j = np.arange(pairs, dtype=np.float64)
    if kind == "scaled_ntk4":
        dim = 2 * pairs
        base = theta * (scale_factor ** (dim / max(dim - 2.0, 1.0)))
        w = base ** (-j / pairs)
    elif kind == "golden_irrational":
        # Match NTK x4 high-to-low span (or compact span) with Weyl golden-ratio irrational jitter
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        w_max, w_min = 0.962, 1.68e-2
        u = (j + 0.15 * ((j * phi) % 1.0 - 0.5)) / max(1, pairs - 1)
        u = np.clip(u, 0.0, 1.0)
        u[0], u[-1] = 0.0, 1.0
        w = w_max * ((w_min / w_max) ** u)
    elif kind == "rope":
        w = theta ** (-j / pairs)
    elif kind == "residue":
        moduli = [3, 4, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]
        if pairs > len(moduli):
            raise ValueError(f"Residue bank supports up to {len(moduli)} pairs, got {pairs}")
        w = (2.0 * math.pi) / np.asarray(moduli[:pairs], dtype=np.float64)
    elif kind == "simplex":
        w = (2.0 * math.pi * (j + 1.0)) / float(2 * pairs + 1)
    else:
        raise ValueError(f"Unknown rotary kind: {kind!r}")
    return torch.tensor(w, dtype=torch.float32)


def _rotate_half_with_cs(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    p = x.shape[-1] // 2
    a = x[..., :p]
    b = x[..., p:]
    ct = c.to(x.dtype)
    st = s.to(x.dtype)
    return torch.cat((a * ct - b * st, a * st + b * ct), dim=-1)


def apply_rotate_half(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Exact fp32-angle rotate-half transformation (guarded against bf16 autocast).

    Args:
        x: (..., 2*P)
        angles: broadcastable to (..., P)
    """
    with fp32_guard(x.device):
        ang = angles.float()
        c = ang.cos()
        s = ang.sin()
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        return _rotate_half_with_cs(x, c, s)
    p = x.shape[-1] // 2
    with fp32_guard(x.device):
        a = x[..., :p].float()
        b = x[..., p:].float()
        out = torch.cat((a * c - b * s, a * s + b * c), dim=-1)
    return out.to(x.dtype)


class Axial2DRotaryEmbedding(nn.Module):
    """Commuting 2D axial rotary embedding (row pairs + col pairs) for uniform DiT patches."""

    def __init__(self, head_dim: int, kind: str = "scaled_ntk4", theta: float = 10000.0):
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim must be divisible by 4 for 2D axial RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.kind = kind
        self.theta = theta
        self.pairs_per_axis = head_dim // 4
        freqs = build_rotary_frequencies(self.pairs_per_axis, kind=kind, theta=theta)
        self.register_buffer("freqs", freqs, persistent=True)
        self._cs_cache: dict = {}

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._cs_cache.clear()

    def angles_2d(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        """Compute (1, 1, H*W, head_dim // 2) commuting axial phase tensor in strict fp32."""
        with fp32_guard(device):
            ys = torch.arange(height, device=device, dtype=torch.float32)
            xs = torch.arange(width, device=device, dtype=torch.float32)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            ang_y = grid_y.reshape(-1, 1) * self.freqs.float()[None, :]
            ang_x = grid_x.reshape(-1, 1) * self.freqs.float()[None, :]
            return torch.cat((ang_y, ang_x), dim=-1)[None, None, :, :]

    def _cos_sin_2d(self, height: int, width: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if torch.compiler.is_compiling():
            with fp32_guard(device):
                ang = self.angles_2d(height, width, device)
                return ang.cos(), ang.sin()
        key = (int(height), int(width), str(device))
        cached = self._cs_cache.get(key)
        if cached is not None and cached[0].device == device:
            return cached
        with fp32_guard(device):
            ang = self.angles_2d(height, width, device)
            cs = (ang.cos(), ang.sin())
        self._cs_cache[key] = cs
        return cs

    def cos_sin_2d(
        self,
        height: int,
        width: int,
        device: torch.device,
        token_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(cos, sin)` tensors ready for `apply_with_cs`, optionally gathered at `token_indices`.

        Supports `token_indices` of shape `[N_keep]` (shared mask across batch) or `[B, N_keep]`
        (per-sample spatial patch masking for `MicroDiT`/`MaskDiT` training).
        """
        c, s = self._cos_sin_2d(height, width, device)
        if token_indices is None:
            return c, s
        idx = token_indices.to(device=device, dtype=torch.long)
        if idx.ndim == 1:
            return c[:, :, idx, :], s[:, :, idx, :]
        if idx.ndim == 2:
            # c[0, 0]: [H*W, P] -> indexed by [B, N_keep] -> [B, 1, N_keep, P]
            return c[0, 0][idx][:, None, :, :], s[0, 0][idx][:, None, :, :]
        raise ValueError(f"token_indices must be 1D or 2D, got shape {tuple(idx.shape)}")

    @staticmethod
    def apply_with_cs(
        q: torch.Tensor,
        k: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply precomputed `(cos, sin)` 2D axial rotary tables with zero cache lookup overhead."""
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            return _rotate_half_with_cs(q, c, s), _rotate_half_with_cs(k, c, s)
        with fp32_guard(q.device):
            p = q.shape[-1] // 2
            qa, qb = q[..., :p].float(), q[..., p:].float()
            ka, kb = k[..., :p].float(), k[..., p:].float()
            qo = torch.cat((qa * c - qb * s, qa * s + qb * c), dim=-1).to(q.dtype)
            ko = torch.cat((ka * c - kb * s, ka * s + kb * c), dim=-1).to(k.dtype)
        return qo, ko

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        height: int,
        width: int,
        token_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c, s = self.cos_sin_2d(height, width, q.device, token_indices=token_indices)
        return self.apply_with_cs(q, k, c, s)


class PhaseKeyBank(nn.Module):
    """Deterministic phase codebook for Rotary FIND slot/entity/region binding.

    Supports:
      - 'simplex': exact regular simplex anchors for capacity <= 2*P + 1 (zero mutual interference up to -1/(2P))
      - 'random':  i.i.d. Uniform(0, 2*pi) phases for 10^6+ key capacity (ALHENA-E / CaptionBERT-Rotary law)
    """

    def __init__(self, num_keys: int, pairs: int, mode: str = "random", seed: int = 20261211):
        super().__init__()
        self.num_keys = num_keys
        self.pairs = pairs
        self.mode = mode
        if mode == "simplex":
            if num_keys > 2 * pairs + 1:
                raise ValueError(f"Simplex bank holds at most 2*P+1={2 * pairs + 1} keys, got {num_keys}")
            w = build_rotary_frequencies(pairs, kind="simplex").double()
            ids = torch.arange(num_keys, dtype=torch.float64)[:, None]
            phases = (ids * w[None, :]).float()
        elif mode == "random":
            gen = torch.Generator().manual_seed(seed)
            phases = torch.rand((num_keys, pairs), generator=gen, dtype=torch.float32) * (2.0 * math.pi)
        else:
            raise ValueError(f"Unknown phase bank mode: {mode!r}")
        self.register_buffer("phases", phases)

    def lookup(self, key_ids: torch.Tensor) -> torch.Tensor:
        """Return (..., pairs) phase angles for integer key_ids; negative IDs return zero phase (branchless)."""
        safe = key_ids.clamp(min=0, max=self.num_keys - 1)
        phases = self.phases if self.phases.device == safe.device else self.phases.to(device=safe.device)
        ph = phases[safe]
        return torch.where((key_ids >= 0)[..., None], ph, torch.zeros_like(ph))


class UnitCarrierRotaryFindCrossAttention(nn.Module):
    """Explicit Unit-Carrier Cross-Attention Rotary FIND Bus + Token-Level Payload Reader.

    Architecture:
      - Q comes from target stream (e.g., spatial DiT patch tokens) with shape (B, N_q, D).
      - K, V come from conditioning stream (e.g., text/object layout tokens) with shape (B, N_k, D_cond).
      - Disjoint Q/K streams eliminate self-twin collisions by construction.
      - Each head combines:
          1. QK-normed learned content similarity, AND
          2. An explicit unit-carrier rotary phase channel:
                 s_find(m, n) = (beta_h / P) * sum_{j=1}^P cos(phi_q,j(m) - phi_k,j(n))
             which equals +beta_h on exact phase match regardless of token class
             (nouns, numbers, function words, visual patches, or zero-mean vectors),
             and ~0 with std 1/sqrt(2P) on mismatched phases.
      - Token-level output writes the bound value payload directly into each query token's
        residual stream (zero mean-pool washout).
      - Built-in causal toggles (`find_enabled`), static KV precomputation (`precompute_kv`),
        and inspection (`return_attn`) for grounding checks.
    """

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        num_heads: int = 4,
        phase_pairs: int = 16,
        init_find_gain: float = 12.0,
        zero_init_out: bool = False,
        fast_sdpa: bool = True,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.cond_dim = cond_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.phase_pairs = phase_pairs
        self.fast_sdpa = bool(fast_sdpa)

        self.q_norm_in = RMSNorm(dim)
        self.kv_norm_in = RMSNorm(cond_dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(cond_dim, dim, bias=False)
        self.v_proj = nn.Linear(cond_dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=True)

        self.q_head_norm = RMSNorm(self.head_dim)
        self.k_head_norm = RMSNorm(self.head_dim)

        # Per-head learnable FIND gain (stored in log-space or softplus-ready; wd=0 in scoped AdamW)
        # Parameterized cleanly so initial gain = init_find_gain
        self.find_gain = nn.Parameter(torch.full((1, num_heads, 1, 1), float(init_find_gain)))
        # Content gate allows clean balance between content matching and phase addressing
        self.content_scale = nn.Parameter(torch.ones(1, num_heads, 1, 1))

        if zero_init_out:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def _carrier_scores(
        self,
        query_phases: torch.Tensor,
        key_phases: torch.Tensor,
        query_bound_mask: Optional[torch.Tensor] = None,
        key_bound_mask: Optional[torch.Tensor] = None,
        precomputed_ck: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute exact rotated unit-carrier inner product (B, 1, N_q, N_k) in strict fp32.

        Representing rotated unit carrier e^{i phi} = (cos phi, sin phi) / sqrt(P):
            <c(phi_q), c(phi_k)> = (1/P) * sum_j cos(phi_q,j - phi_k,j) in [-1, +1].
        """
        P = query_phases.shape[-1]
        inv_p = 1.0 / float(P)
        with fp32_guard(query_phases.device):
            qp = query_phases.float()
            cq = torch.cat((qp.cos(), qp.sin()), dim=-1)  # (B, N_q, 2P)
            if query_bound_mask is not None:
                cq = cq * query_bound_mask.float()[..., None]
            if precomputed_ck is not None:
                ck = precomputed_ck
            else:
                kp = key_phases.float()
                ck = torch.cat((kp.cos(), kp.sin()), dim=-1)  # (B, N_k, 2P)
                if key_bound_mask is not None:
                    ck = ck * key_bound_mask.float()[..., None]
            # (B, 1, N_q, N_k) in [-1, 1] — strictly fp32 even inside bf16 autocast
            scores = torch.matmul(cq, ck.transpose(-1, -2)) * inv_p
        return scores[:, None, :, :]

    def precompute_kv(
        self,
        cond: torch.Tensor,
        *,
        query_phases: Optional[torch.Tensor] = None,
        key_phases: Optional[torch.Tensor] = None,
        query_bound_mask: Optional[torch.Tensor] = None,
        key_bound_mask: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        find_enabled: bool = True,
        x_dtype: Optional[torch.dtype] = None,
    ) -> dict:
        """Precompute step-invariant K, V, masks, and unit-carrier tensors once per ODE sample."""
        B, Nk, _ = cond.shape
        H, Hd = self.num_heads, self.head_dim
        dt = x_dtype if x_dtype is not None else cond.dtype
        kv_in = self.kv_norm_in(cond)
        k = self.k_head_norm(self.k_proj(kv_in).view(B, Nk, H, Hd).transpose(1, 2))
        v = self.v_proj(kv_in).view(B, Nk, H, Hd).transpose(1, 2)

        if cond_valid_mask is not None and (not torch.compiler.is_compiling()) and bool(cond_valid_mask.all()):
            attn_mask = None
        else:
            attn_mask = cond_valid_mask[:, None, None, :].bool() if cond_valid_mask is not None else None
        has_find = bool(find_enabled and (query_phases is not None) and (key_phases is not None))
        ck = None
        cq = None
        q_car = None
        k_car = None
        v_pad = None
        k_aug = None
        phase_p = 0
        if has_find:
            phase_p = int(query_phases.shape[-1])
            with fp32_guard(cond.device):
                qp = query_phases.float()
                kp = key_phases.float()
                cq = torch.cat((qp.cos(), qp.sin()), dim=-1)
                ck = torch.cat((kp.cos(), kp.sin()), dim=-1)
                if query_bound_mask is not None:
                    cq = cq * query_bound_mask.float()[..., None]
                if key_bound_mask is not None:
                    ck = ck * key_bound_mask.float()[..., None]
                c_scale = torch.sqrt(self.find_gain.float().clamp(min=0.0) * (math.sqrt(Hd) / float(phase_p)))
                q_car = (cq[:, None, :, :].expand(-1, H, -1, -1) * c_scale).to(dt)
                k_car = (ck[:, None, :, :].expand(-1, H, -1, -1) * c_scale).to(dt)
            k_aug = torch.cat((k.to(dt), k_car), dim=-1)
            v_pad = F.pad(v.to(dt), (0, 2 * phase_p))

        return {
            "k": k,
            "v": v,
            "kf": k.to(dt),
            "vf": v.to(dt),
            "k_aug": k_aug,
            "v_pad": v_pad,
            "q_car": q_car,
            "cq": cq,
            "ck": ck,
            "attn_mask": attn_mask,
            "has_find": has_find,
            "phase_p": phase_p,
            "x_dtype": dt,
        }

    @staticmethod
    def slice_cached_kv(cached_kv: dict, start: int, end: int) -> dict:
        """Zero-copy batch slice of a `precompute_kv` dict (for Interval-CFG single-branch steps)."""
        out = {}
        for k, v in cached_kv.items():
            if isinstance(v, torch.Tensor):
                out[k] = v[start:end]
            else:
                out[k] = v
        return out

    def forward(
        self,
        x: torch.Tensor,
        cond: Optional[torch.Tensor],
        query_phases: Optional[torch.Tensor] = None,
        key_phases: Optional[torch.Tensor] = None,
        query_bound_mask: Optional[torch.Tensor] = None,
        key_bound_mask: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        find_enabled: bool = True,
        return_attn: bool = False,
        cached_kv: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, Nq, D = x.shape
        H, Hd = self.num_heads, self.head_dim

        q = self.q_head_norm(self.q_proj(self.q_norm_in(x)).view(B, Nq, H, Hd).transpose(1, 2))

        if cached_kv is not None:
            k = cached_kv["k"]
            v = cached_kv["v"]
        else:
            if cond is None:
                raise ValueError("cond must be provided when cached_kv is None")
            Nk = cond.shape[1]
            kv_in = self.kv_norm_in(cond)
            k = self.k_head_norm(self.k_proj(kv_in).view(B, Nk, H, Hd).transpose(1, 2))
            v = self.v_proj(kv_in).view(B, Nk, H, Hd).transpose(1, 2)

        scale = 1.0 / math.sqrt(Hd)
        use_fused = self.fast_sdpa and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and (not return_attn)
        if use_fused:
            # Exact algebraic identity in ONE fused SDPA call (internal fp32 softmax, zero Nq*Nk matrix!):
            #   (1/sqrt(Hd)) * <[alpha*q, s*c(phi_q)], [k, s*c(phi_k)]> = (alpha/sqrt(Hd))<q,k> + (gain/P)<cq,ck>
            dt = x.dtype
            qf = (q * self.content_scale.to(dt)).to(dt)
            if cached_kv is not None and cached_kv.get("x_dtype") == dt:
                attn_mask = cached_kv["attn_mask"]
                if cached_kv["has_find"]:
                    q_aug = torch.cat((qf, cached_kv["q_car"]), dim=-1)
                    out = F.scaled_dot_product_attention(
                        q_aug, cached_kv["k_aug"], cached_kv["v_pad"], attn_mask=attn_mask, scale=scale
                    )[..., :Hd]
                else:
                    out = F.scaled_dot_product_attention(
                        qf, cached_kv["kf"], cached_kv["vf"], attn_mask=attn_mask, scale=scale
                    )
            else:
                attn_mask = (
                    cached_kv["attn_mask"]
                    if cached_kv is not None
                    else (cond_valid_mask[:, None, None, :].bool() if cond_valid_mask is not None else None)
                )
                kf = k.to(dt)
                vf = v.to(dt)
                has_find = (
                    bool(cached_kv["has_find"])
                    if cached_kv is not None
                    else bool(find_enabled and query_phases is not None and key_phases is not None)
                )
                if has_find:
                    if cached_kv is not None and cached_kv["q_car"] is not None:
                        P = int(cached_kv["phase_p"])
                        q_aug = torch.cat((qf, cached_kv["q_car"].to(dt)), dim=-1)
                        k_aug = torch.cat((kf, cached_kv["k_aug"][..., Hd:].to(dt)), dim=-1)
                        v_pad = F.pad(vf, (0, 2 * P))
                    else:
                        P = query_phases.shape[-1]
                        with fp32_guard(x.device):
                            qp = query_phases.float()
                            kp = key_phases.float()
                            cq = torch.cat((qp.cos(), qp.sin()), dim=-1)
                            ck = torch.cat((kp.cos(), kp.sin()), dim=-1)
                            if query_bound_mask is not None:
                                cq = cq * query_bound_mask.float()[..., None]
                            if key_bound_mask is not None:
                                ck = ck * key_bound_mask.float()[..., None]
                            c_scale = torch.sqrt(self.find_gain.float().clamp(min=0.0) * (math.sqrt(Hd) / float(P)))
                            q_car = (cq[:, None, :, :].expand(-1, H, -1, -1) * c_scale).to(dt)
                            k_car = (ck[:, None, :, :].expand(-1, H, -1, -1) * c_scale).to(dt)
                        q_aug = torch.cat((qf, q_car), dim=-1)
                        k_aug = torch.cat((kf, k_car), dim=-1)
                        v_pad = F.pad(vf, (0, 2 * P))
                    out = F.scaled_dot_product_attention(q_aug, k_aug, v_pad, attn_mask=attn_mask, scale=scale)[..., :Hd]
                else:
                    out = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=attn_mask, scale=scale)
            out = self.out_proj(out.transpose(1, 2).reshape(B, Nq, D))
            return out, None

        # Strict fp32 reference path (CPU, fp32, fast_sdpa=False, or return_attn=True)
        with fp32_guard(x.device):
            logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale * self.content_scale.float()

            if cached_kv is not None:
                if cached_kv["has_find"] and cached_kv["cq"] is not None and cached_kv["ck"] is not None:
                    inv_p = 1.0 / float(cached_kv["phase_p"])
                    find_scores = (torch.matmul(cached_kv["cq"], cached_kv["ck"].transpose(-1, -2)) * inv_p)[:, None, :, :]
                    logits = logits + self.find_gain.float().clamp(min=0.0) * find_scores
                attn_mask = cached_kv["attn_mask"]
                if attn_mask is not None:
                    logits = logits.masked_fill(~attn_mask, -1e9)
            else:
                if find_enabled and query_phases is not None and key_phases is not None:
                    find_scores = self._carrier_scores(query_phases, key_phases, query_bound_mask, key_bound_mask)
                    logits = logits + self.find_gain.float().clamp(min=0.0) * find_scores
                if cond_valid_mask is not None:
                    logits = logits.masked_fill(~cond_valid_mask[:, None, None, :].bool(), -1e9)

            attn = logits.softmax(dim=-1)
            out = torch.matmul(attn, v.float()).to(x.dtype)

        out = self.out_proj(out.transpose(1, 2).reshape(B, Nq, D))
        return out, (attn if return_attn else None)
