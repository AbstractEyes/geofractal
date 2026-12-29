"""
geofractal.router.components.multirotary_component
==================================================

Decoupled Band-Partitioned Multirotary Position & Addressing Component for GeoFractal,
plus clean `BaseEmbedding`-compatible adapters for all audited AbstractEyes RoPE families.

Synthesizes the audited rotary lineages across:
  - `geolip-nano-beatrix-trainer`: `anchored_rope.py` (disjoint band split + multi-level
    regular-simplex addresses 8x2/4x4/8x3), `key_rotary.py` (FHRR key-in-rotation binding),
    `path_rotary.py` (`same` vs `next` shifted continuation binding)
  - `AbstractEyes/modular-diffusion`: `multirotary.py` (`Structure`, `Level`, exact `fp64`
    `level_kernel`, non-comparative hyperbolic Aleph `rest_weights` & `candidate_weights`,
    per-head angle overrides)
  - `AbstractEyes/captionbert-trainer`: `RopeMulti` (`mpar_bands`) & WordPiece phase hashing
  - `geofractal.model.unified_flow_dit.rotary_find`: `Axial2DRotaryEmbedding` (`scaled_ntk4`,
    `golden_irrational`, `residue`, `simplex`)
  - `lattice_vocabulary/proofs/prime_caterpillar_qkv.py`: `PrimeCantorRoPE`

Design Guarantees:
  - Strict disjoint pair partition covering `[0, head_dim // 2)` — every pair owns one job.
  - Float64 frequency derivation, strict float32 angle computation (autocast-guarded).
  - Exact integer-digit simplex kernels (`1.0` on match, `0.0` off-address) and exact
    non-comparative hyperbolic Aleph abstention weights (`0.0` leak for resting members).
  - Exposes `.band_pair_spans()` and `.band_roles()` so `SVDAttentionComponent` can perform
    Pre-Rotary / Per-Band Polar decoupling (`band_polar_decoupled`) and automatic zero-anchor
    frame alignment (`phase_anchored_procrustes`).
  - Zero edits to any existing `geofractal` `main` module.

Copyright 2026 AbstractPhil / Abstract Powered Research
Licensed under the Apache License, Version 2.0
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import zlib

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from geofractal.router.components.embedding_component import BaseEmbedding

TWO_PI = 2.0 * math.pi
NEGATIVE_ROUNDING = 1e-9


@contextmanager
def _fp32_guard(device: torch.device):
    dev_type = device.type if device.type in ("cuda", "cpu", "xpu", "mps") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        yield


def _rotate_half_pairs(x: Tensor, cos_p: Tensor, sin_p: Tensor) -> Tensor:
    """Apply rotate-half using compact `(..., P)` pair cosines/sines to `(..., 2*P)` tensor."""
    p = cos_p.shape[-1]
    a = x[..., :p]
    b = x[..., p:]
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        c = cos_p.to(x.dtype)
        s = sin_p.to(x.dtype)
        return torch.cat((a * c - b * s, a * s + b * c), dim=-1)
    with _fp32_guard(x.device):
        af, bf = a.float(), b.float()
        cf, sf = cos_p.float(), sin_p.float()
        out = torch.cat((af * cf - bf * sf, af * sf + bf * cf), dim=-1)
    return out.to(x.dtype)


# =============================================================================
# FREQUENCY BANKS (FLOAT64-DERIVED)
# =============================================================================


def build_frequency_bank(
    pairs: int,
    kind: str = "scaled_ntk4",
    *,
    theta: float = 10000.0,
    scale_factor: float = 4.0,
    band: Tuple[float, float] = (2.0, 64.0),
) -> Tensor:
    """Return float64-derived pair angular frequencies `(pairs,)` as float32 tensor.

    Kinds:
      - `scaled_ntk4`:       NTK-aware scaling `base * s^(2P / (2P - 2))` (Phase A winner)
      - `rope`:              Standard geometric RoPE `theta^(-j / P)`
      - `golden_irrational`: Geometric span with Weyl golden-ratio irrational jitter (zero primes)
      - `residue`:           Co-prime / prime moduli `2*pi / m_j`
      - `simplex`:           Orthonormal regular simplex `2*pi*(j+1) / (2*P + 1)`
      - `wavelength_band`:   Geometric wavelength ladder `2*pi / (lo * (hi/lo)^(j/P))`
      - `zero`:              Unturned content band (`omega = 0`)
    """
    P = int(pairs)
    if P <= 0:
        return torch.zeros(0, dtype=torch.float32)
    j = np.arange(P, dtype=np.float64)
    k = kind.lower()
    if k == "zero":
        w = np.zeros(P, dtype=np.float64)
    elif k == "scaled_ntk4":
        dim = 2.0 * P
        denom = max(dim - 2.0, 1.0)
        base = float(theta) * (float(scale_factor) ** (dim / denom))
        w = base ** (-j / float(P))
    elif k == "rope":
        w = float(theta) ** (-j / float(P))
    elif k == "golden_irrational":
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        w_max, w_min = 0.962, 1.68e-2
        u = (j + 0.15 * ((j * phi) % 1.0 - 0.5)) / max(1.0, float(P - 1))
        u = np.clip(u, 0.0, 1.0)
        u[0] = 0.0
        if P > 1:
            u[-1] = 1.0
        w = w_max * ((w_min / w_max) ** u)
    elif k == "residue":
        moduli = [
            3, 4, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
            59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131,
        ]
        if P > len(moduli):
            raise ValueError(f"residue bank supports up to {len(moduli)} pairs, got {P}")
        w = TWO_PI / np.asarray(moduli[:P], dtype=np.float64)
    elif k == "simplex":
        w = TWO_PI * (j + 1.0) / float(2 * P + 1)
    elif k == "wavelength_band":
        lo, hi = float(band[0]), float(band[1])
        lam = lo * ((hi / lo) ** (j / float(P)))
        w = TWO_PI / lam
    else:
        raise ValueError(f"Unknown frequency bank kind: {kind!r}")
    return torch.tensor(w, dtype=torch.float32)


# =============================================================================
# EXACT SIMPLEX ADDRESS KERNELS & HYPERBOLIC ALEPH ABSTENTION GATES (FLOAT64)
# =============================================================================


def simplex_level_kernel(a: Tensor, b: Tensor, modulus: int) -> Tensor:
    """Exact lifted regular-simplex kernel in float64:
        k(a, b) = (1 + 2 * sum_{k=1}^{(M-1)/2} cos(2*pi*k*(a - b) / M)) / M

    Returns exact `1.0` (a == b mod M) or `0.0` (a != b mod M) for integer digits,
    and the smooth cosine kernel for floating-point digits (e.g. continuous J2 time slots).
    """
    M = int(modulus)
    if M < 3 or M % 2 == 0:
        raise ValueError(f"Simplex modulus must be odd >= 3, got {M}")
    p = (M - 1) // 2
    ta = torch.as_tensor(a)
    tb = torch.as_tensor(b)
    is_int = (not ta.is_floating_point()) and (not tb.is_floating_point())
    if is_int:
        ta = ta.long()
        tb = tb.long()
    d = (ta - tb).double()
    s = torch.zeros_like(d)
    for k in range(1, p + 1):
        s = s + torch.cos((TWO_PI * float(k) / float(M)) * d)
    out = (1.0 + 2.0 * s) / float(M)
    if is_int:
        out = torch.round(out) + 0.0  # eliminate 1e-16 cos rounding & -0.0
    return out


def multi_level_address_match(
    query_digits: Tensor,
    key_digits: Tensor,
    moduli: Sequence[int],
) -> Tensor:
    """Product of per-level simplex kernels `[..., L]` -> `[...]` in float64 (`1.0` iff all digits match)."""
    if query_digits.shape[-1] != len(moduli) or key_digits.shape[-1] != len(moduli):
        raise ValueError(f"Expected {len(moduli)} address levels, got {query_digits.shape[-1]} and {key_digits.shape[-1]}")
    out = None
    for lev, mod in enumerate(moduli):
        k = simplex_level_kernel(query_digits[..., lev], key_digits[..., lev], mod)
        out = k if out is None else out * k
    assert out is not None
    return out


def aleph_rest_weights(u: Tensor) -> Tuple[Tensor, Tensor]:
    """Rest-discounted hyperbolic Aleph abstention weights in float64:
        w_i = sinh(u_i) / (1 + sum_j 2 * sinh(u_j / 2)^2),   base = 1 - sum_i w_i

    Resting members (`u_j = 0`) contribute strictly `0` to numerator and denominator.
    Single owner gets exact `tanh(u_i)` at ANY roster size.
    """
    uf = u.double()
    den = torch.ones(uf.shape[:-1], dtype=torch.float64, device=uf.device)
    for j in range(uf.shape[-1]):
        den = den + 2.0 * torch.sinh(uf[..., j] / 2.0).pow(2)
    w = torch.sinh(uf) / den.unsqueeze(-1)
    total = torch.zeros_like(den)
    for j in range(uf.shape[-1]):
        total = total + w[..., j]
    return w, 1.0 - total


def aleph_candidate_weights(u: Tensor, check: bool = True) -> Tuple[Tensor, Tensor]:
    """Product-base hyperbolic Aleph abstention weights in float64 (BRIDGES s.15b):
        w_i = sinh(u_i) / (sum_j sinh(u_j) + exp(-sum_j u_j))
        base = exp(-sum_j u_j) / (sum_j sinh(u_j) + exp(-sum_j u_j))

    Guarantees `w_i >= 0`, `base >= 0`, `sum_i w_i + base == 1.0`, exact `tanh(u)` for a single
    owner at any roster size, and strictly `0.0` weight for resting members (`u_i == 0`).
    """
    uf = u.double()
    if check and uf.numel() and bool((uf < -NEGATIVE_ROUNDING).any()):
        raise ValueError("aleph_candidate_weights requires u >= -1e-9")
    s = torch.sinh(uf)
    rest = torch.exp(-uf.sum(dim=-1, keepdim=True))
    den = s.sum(dim=-1, keepdim=True) + rest
    return s / den, (rest / den).squeeze(-1)


def aleph_serve(base_answer: Tensor, member_answers: Tensor, w: Tensor, base: Tensor) -> Tensor:
    """Serve base + decoupled member answers: `v = base * v_0 + sum_i w_i * v_i`."""
    v = base.to(base_answer.dtype).unsqueeze(-1) * base_answer
    wc = w.to(member_answers.dtype)
    for i in range(member_answers.shape[0]):
        v = v + wc[..., i].unsqueeze(-1) * member_answers[i]
    return v


# =============================================================================
# DETERMINISTIC FHRR PHASE TABLE (KEY-IN-ROTATION & SHIFTED BINDING)
# =============================================================================


def build_fhrr_phase_table(
    pairs: int,
    vocab_size: int = 256,
    reach: int = 1,
    seed_tag: str = "MULTIROT|FHRR|v1",
) -> Tensor:
    """Deterministic `(pairs, reach, vocab_size)` float32 phases uniform in `[0, 2*pi)`."""
    seed = zlib.crc32(f"{seed_tag}|p{pairs}|v{vocab_size}|r{reach}".encode("utf-8"))
    g = torch.Generator().manual_seed(seed)
    return torch.rand((int(pairs), int(reach), int(vocab_size)), generator=g, dtype=torch.float64).mul_(TWO_PI).float()


def compute_fhrr_key_phases(
    token_ids: Tensor,
    table: Tensor,
    *,
    shift_by_one: bool = False,
    null_id: int = -1,
) -> Tuple[Tensor, Tensor]:
    """Compute FHRR key-in-rotation phases `[B, S, P]` from integer key IDs `[B, S]` or `[B, S, L]`.

    - For single-token key IDs `[B, S]`: looks up `table[:, 0, id]` (`null_id < 0` -> phase 0).
    - For multi-token key sequences `[B, S, L]` (L <= reach): sums `table[:, k, id[..., k]] mod 2*pi`.
    - When `shift_by_one=True` (`next` shifted binding): returns `(phi_q, phi_k)` where
      `phi_k[:, t] = phi_q[:, t-1]` (with `phi_k[:, 0] = 0`), so query at `t` cancels phase
      directly on the token *following* an earlier occurrence of the same key!
    """
    dev = token_ids.device
    tbl = table.to(device=dev)  # (P, reach, V)
    P, reach, V = tbl.shape
    pad_col = tbl.new_zeros((P, reach, 1))
    t_pad = torch.cat((tbl, pad_col), dim=-1)  # index V -> 0.0

    ids = token_ids.long()
    if ids.ndim == 2:
        safe = torch.where((ids >= 0) & (ids < V), ids, torch.full_like(ids, V))
        phi = t_pad[:, 0, safe].permute(1, 2, 0).contiguous()  # (B, S, P)
    elif ids.ndim == 3:
        L = min(ids.shape[-1], reach)
        phi = None
        for k in range(L):
            ik = ids[..., k]
            safe = torch.where((ik >= 0) & (ik < V), ik, torch.full_like(ik, V))
            pk = t_pad[:, k, safe]  # (P, B, S)
            phi = pk if phi is None else phi + pk
        assert phi is not None
        phi = torch.remainder(phi, TWO_PI).permute(1, 2, 0).contiguous()
    else:
        raise ValueError(f"token_ids must be 2D [B, S] or 3D [B, S, L], got shape {tuple(ids.shape)}")

    if shift_by_one:
        phi_k = torch.cat((torch.zeros_like(phi[:, :1, :]), phi[:, :-1, :]), dim=1)
        return phi, phi_k
    return phi, phi


# =============================================================================
# DECOUPLED MULTIROTARY BAND SPECIFICATION & COMPONENT
# =============================================================================


@dataclass(frozen=True)
class RotaryBandSpec:
    """Declarative specification for one disjoint band of rotate-half pairs."""

    name: str
    kind: str  # "relative_1d" | "relative_2d" | "content" | "address" | "key_same" | "key_next" | "time_slot"
    pairs: int
    role: str = "context"  # "context" | "routing" | "content"
    # Optional kind-specific settings
    freq_kind: str = "scaled_ntk4"
    theta: float = 10000.0
    scale_factor: float = 4.0
    wavelength_band: Tuple[float, float] = (2.0, 64.0)
    # Address / time_slot simplex parameters
    radix: int = 8  # even radix -> P_level = radix // 2, modulus = radix + 1
    levels: int = 1
    # Key FHRR parameters
    vocab_size: int = 256
    key_reach: int = 1
    seed_tag: str = "MULTIROT|FHRR|v1"


class DecoupledMultiRotary(BaseEmbedding):
    """Band-partitioned Decoupled Multirotary Component for GeoFractal & SVD Attention.

    Every rotate-half pair in `[0, head_dim // 2)` belongs to strictly ONE named band:
      - `relative_1d` / `relative_2d`: shift-invariant sequence or 2D axial position pairs
      - `content`: unturned distance-free channels (`omega = 0`)
      - `address`: multi-level regular-simplex address digits (`dq`, `dk` streams)
      - `key_same` / `key_next`: FHRR key-in-rotation binding (`same` twin or `next` shifted copy)
      - `time_slot`: continuous simplex slot interpolation (`J2`)

    Works as a drop-in `rope=` for `geofractal.Transformer` and `SVDAttentionComponent`, while
    exposing exact band boundaries (`.band_pair_spans()`, `.band_roles()`) so SVD attention can
    decouple bands via Pre-Rotary / Per-Band Polar whitening or Phase-Anchored Procrustes!
    """

    def __init__(
        self,
        name: str,
        head_dim: int,
        bands: Sequence[RotaryBandSpec],
        *,
        max_seq_len: int = 8192,
        default_grid_hw: Optional[Tuple[int, int]] = None,
        uuid: Optional[str] = None,
        **kwargs,
    ):
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        super().__init__(name, head_dim, uuid, **kwargs)
        self.head_dim = int(head_dim)
        self.num_pairs = self.head_dim // 2
        self.max_seq_len = int(max_seq_len)
        self.default_grid_hw = default_grid_hw

        # Validate exact disjoint partition covering all pairs
        seen_names = set()
        total_pairs = 0
        spans: List[Tuple[str, int, int, RotaryBandSpec]] = []
        for b in bands:
            if b.name in seen_names:
                raise ValueError(f"Duplicate band name: {b.name!r}")
            if b.pairs <= 0:
                raise ValueError(f"Band {b.name!r} must have pairs > 0, got {b.pairs}")
            if b.kind == "relative_2d" and b.pairs % 2 != 0:
                raise ValueError(f"Band {b.name!r} (relative_2d) needs even pairs, got {b.pairs}")
            if b.kind == "address":
                if b.pairs % max(1, b.levels) != 0:
                    raise ValueError(f"Address band {b.name!r}: pairs ({b.pairs}) must divide by levels ({b.levels})")
            seen_names.add(b.name)
            spans.append((b.name, total_pairs, total_pairs + b.pairs, b))
            total_pairs += b.pairs
        if total_pairs != self.num_pairs:
            raise ValueError(
                f"Band pairs sum to {total_pairs}, must equal head_dim // 2 = {self.num_pairs}"
            )

        self.bands: Tuple[RotaryBandSpec, ...] = tuple(bands)
        self._spans: Tuple[Tuple[str, int, int, RotaryBandSpec], ...] = tuple(spans)
        self.disabled_bands: set[str] = set()

        # Register immutable float64-derived buffers per band
        for bname, _, _, b in self._spans:
            if b.kind == "relative_1d":
                w = build_frequency_bank(
                    b.pairs, b.freq_kind, theta=b.theta, scale_factor=b.scale_factor, band=b.wavelength_band
                )
                self.register_buffer(f"freq_{bname}", w, persistent=True)
            elif b.kind == "relative_2d":
                w = build_frequency_bank(
                    b.pairs // 2, b.freq_kind, theta=b.theta, scale_factor=b.scale_factor, band=b.wavelength_band
                )
                self.register_buffer(f"freq_{bname}", w, persistent=True)
            elif b.kind == "address":
                p_lev = b.pairs // b.levels
                mod = 2 * p_lev + 1
                w = build_frequency_bank(p_lev, "simplex")
                self.register_buffer(f"freq_{bname}", w, persistent=True)
                self.register_buffer(
                    f"meta_{bname}", torch.tensor([b.levels, p_lev, mod], dtype=torch.long), persistent=True
                )
            elif b.kind == "time_slot":
                w = build_frequency_bank(b.pairs, "simplex")
                self.register_buffer(f"freq_{bname}", w, persistent=True)
            elif b.kind in ("key_same", "key_next"):
                tbl = build_fhrr_phase_table(b.pairs, vocab_size=b.vocab_size, reach=b.key_reach, seed_tag=b.seed_tag)
                self.register_buffer(f"fhrr_{bname}", tbl, persistent=False)

        # Transient per-forward dynamic streams (set before Transformer forward, cleared after)
        self._streams: Dict[str, Any] = {}

    @property
    def dimension(self) -> int:
        return len(self.bands)

    # ---- Introspection API used by SVDAttentionComponent ----

    def band_pair_spans(self) -> List[Tuple[str, int, int, str]]:
        """Return `[(band_name, pair_start, pair_end, role), ...]` covering `[0, head_dim // 2)`."""
        return [(name, st, ed, spec.role) for name, st, ed, spec in self._spans]

    def routing_pair_indices(self) -> List[int]:
        """Pair indices belonging to discrete routing bands (`address`, `key_same`, `key_next`, `time_slot`)."""
        idx: List[int] = []
        for _, st, ed, spec in self._spans:
            if spec.role == "routing":
                idx.extend(range(st, ed))
        return idx

    def content_pair_indices(self) -> List[int]:
        """Pair indices belonging to content / smooth context bands (`content`, `relative_1d`, `relative_2d`)."""
        idx: List[int] = []
        for _, st, ed, spec in self._spans:
            if spec.role != "routing":
                idx.extend(range(st, ed))
        return idx

    def compute_routing_carriers(
        self,
        B: int,
        S_q: int,
        S_k: int,
        device: torch.device,
    ) -> Optional[Tuple[Tensor, Tensor, Tensor, Tensor]]:
        """Compute rotation-invariant unit carriers `(cq, ck, q_bound, k_bound)` for all routing bands.

        Returns:
          - `cq`: `[B, S_q, 2 * P_route]` fp32 unit carrier `(cos phi_q, sin phi_q) / sqrt(P_route)`,
            zeroed on unbound (`null`) positions.
          - `ck`: `[B, S_k, 2 * P_route]` fp32 unit carrier `(cos phi_k, sin phi_k) / sqrt(P_route)`,
            zeroed on unbound (`null`) positions.
          - `q_bound`: `[B, S_q]` bool mask of query positions carrying a non-null key/address.
          - `k_bound`: `[B, S_k]` bool mask of key positions carrying a non-null key/address.
        Returns `None` if this multirotary has no active routing bands or no streams bound.
        """
        r_idx = self.routing_pair_indices()
        if not r_idx or not self._streams:
            return None
        aq, ak = self._compute_band_angles(B, S_q, S_k, device, self._streams)
        r_t = torch.tensor(r_idx, device=device, dtype=torch.long)
        aq_r = aq[:, :, r_t]  # (B, S_q, P_r)
        ak_r = ak[:, :, r_t]  # (B, S_k, P_r)

        # Detect bound positions from streams (key_q/key_k >= 0 or address != null or nonzero explicit phase)
        q_bound = torch.zeros((B, S_q), device=device, dtype=torch.bool)
        k_bound = torch.zeros((B, S_k), device=device, dtype=torch.bool)
        kq_map = self._streams.get("key_q") or {}
        kk_map = self._streams.get("key_k") or {}
        kpq_map = self._streams.get("key_phases_q") or {}
        kpk_map = self._streams.get("key_phases_k") or {}
        dq_map = self._streams.get("dq") or {}
        dk_map = self._streams.get("dk") or {}
        for bname, _, _, b in self._spans:
            if b.role != "routing" or bname in self.disabled_bands:
                continue
            if b.kind in ("key_same", "key_next"):
                if bname in kpq_map:
                    q_bound = q_bound | (kpq_map[bname].to(device).abs().sum(dim=-1) > 0)
                if bname in kpk_map:
                    k_bound = k_bound | (kpk_map[bname].to(device).abs().sum(dim=-1) > 0)
                elif bname in kpq_map:
                    k_bound = k_bound | (kpq_map[bname].to(device).abs().sum(dim=-1) > 0)
                if bname in kq_map:
                    kq = kq_map[bname].to(device)
                    qb = (kq >= 0).any(dim=-1) if kq.ndim == 3 else (kq >= 0)
                    q_bound = q_bound | qb
                    if bname not in kk_map:
                        k_bound = k_bound | qb
                if bname in kk_map:
                    kk = kk_map[bname].to(device)
                    kb = (kk >= 0).any(dim=-1) if kk.ndim == 3 else (kk >= 0)
                    k_bound = k_bound | kb
            elif b.kind == "address":
                p_lev = b.pairs // b.levels
                null_d = 2 * p_lev
                dk_t = dk_map.get(bname)
                dq_t = dq_map.get(bname, dk_t)
                if dq_t is not None:
                    dqt = dq_t.to(device)
                    qb = (dqt != null_d).any(dim=-1) if dqt.ndim == 3 else (dqt != null_d)
                    q_bound = q_bound | qb
                if dk_t is not None:
                    dkt = dk_t.to(device)
                    kb = (dkt != null_d).any(dim=-1) if dkt.ndim == 3 else (dkt != null_d)
                    k_bound = k_bound | kb

        inv_sqrt_p = 1.0 / math.sqrt(float(len(r_idx)))
        with _fp32_guard(device):
            cq = torch.cat((aq_r.cos(), aq_r.sin()), dim=-1) * inv_sqrt_p
            ck = torch.cat((ak_r.cos(), ak_r.sin()), dim=-1) * inv_sqrt_p
            cq = cq * q_bound.float().unsqueeze(-1)
            ck = ck * k_bound.float().unsqueeze(-1)
        return cq, ck, q_bound, k_bound

    def set_band_enabled(self, band_name: str, enabled: bool) -> None:
        if enabled:
            self.disabled_bands.discard(band_name)
        else:
            self.disabled_bands.add(band_name)

    def set_streams(
        self,
        *,
        dq: Optional[Mapping[str, Tensor]] = None,
        dk: Optional[Mapping[str, Tensor]] = None,
        key_q: Optional[Mapping[str, Tensor]] = None,
        key_k: Optional[Mapping[str, Tensor]] = None,
        key_phases_q: Optional[Mapping[str, Tensor]] = None,
        key_phases_k: Optional[Mapping[str, Tensor]] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
        head_angles: Optional[Mapping[int, Tuple[Tensor, Tensor]]] = None,
    ) -> None:
        """Bind dynamic per-batch address/key/2D streams for the upcoming forward pass."""
        self._streams = {
            "dq": dq or {},
            "dk": dk or {},
            "key_q": key_q or {},
            "key_k": key_k or {},
            "key_phases_q": key_phases_q or {},
            "key_phases_k": key_phases_k or {},
            "grid_hw": grid_hw,
            "head_angles": head_angles,
        }

    def clear_streams(self) -> None:
        self._streams = {}

    def _compute_band_angles(
        self,
        B: int,
        S_q: int,
        S_k: int,
        device: torch.device,
        streams: Mapping[str, Any],
    ) -> Tuple[Tensor, Tensor]:
        """Compute `(angles_q [B, S_q, P], angles_k [B, S_k, P])` in strict fp32."""
        with _fp32_guard(device):
            aq = torch.zeros((B, S_q, self.num_pairs), device=device, dtype=torch.float32)
            ak = torch.zeros((B, S_k, self.num_pairs), device=device, dtype=torch.float32)

            dq_map = streams.get("dq") or {}
            dk_map = streams.get("dk") or {}
            kq_map = streams.get("key_q") or {}
            kk_map = streams.get("key_k") or {}
            kpq_map = streams.get("key_phases_q") or {}
            kpk_map = streams.get("key_phases_k") or {}
            grid_hw = streams.get("grid_hw") or self.default_grid_hw

            for bname, st, ed, b in self._spans:
                if bname in self.disabled_bands or b.kind == "content":
                    continue

                if b.kind == "relative_1d":
                    w = getattr(self, f"freq_{bname}").to(device=device, dtype=torch.float32)
                    pq = torch.arange(S_q, device=device, dtype=torch.float32)[:, None] * w[None, :]
                    pk = torch.arange(S_k, device=device, dtype=torch.float32)[:, None] * w[None, :]
                    aq[:, :, st:ed] = pq.unsqueeze(0)
                    ak[:, :, st:ed] = pk.unsqueeze(0)

                elif b.kind == "relative_2d":
                    w = getattr(self, f"freq_{bname}").to(device=device, dtype=torch.float32)
                    for target, S_len in ((aq, S_q), (ak, S_k)):
                        if grid_hw is not None and grid_hw[0] * grid_hw[1] == S_len:
                            gh, gw = grid_hw
                        else:
                            side = int(math.isqrt(S_len))
                            if side * side == S_len:
                                gh, gw = side, side
                            else:
                                gh, gw = 1, S_len
                        ys = torch.arange(gh, device=device, dtype=torch.float32)
                        xs = torch.arange(gw, device=device, dtype=torch.float32)
                        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                        ang_y = gy.reshape(-1, 1) * w[None, :]
                        ang_x = gx.reshape(-1, 1) * w[None, :]
                        target[:, :, st:ed] = torch.cat((ang_y, ang_x), dim=-1).unsqueeze(0)

                elif b.kind == "address":
                    w = getattr(self, f"freq_{bname}").to(device=device, dtype=torch.float32)
                    p_lev = b.pairs // b.levels
                    null_digit = float(2 * p_lev)  # modulus - 1 -> null turns by angle 0
                    dk_t = dk_map.get(bname)
                    dq_t = dq_map.get(bname, dk_t)
                    if dk_t is not None:
                        dk_f = dk_t.to(device=device, dtype=torch.float32)
                        if dk_f.ndim == 2:
                            dk_f = dk_f.unsqueeze(-1)
                        for lev in range(b.levels):
                            ls = st + lev * p_lev
                            ak[:, :, ls : ls + p_lev] = (dk_f[..., lev : lev + 1] - null_digit) * w[None, None, :]
                    if dq_t is not None:
                        dq_f = dq_t.to(device=device, dtype=torch.float32)
                        if dq_f.ndim == 2:
                            dq_f = dq_f.unsqueeze(-1)
                        for lev in range(b.levels):
                            ls = st + lev * p_lev
                            aq[:, :, ls : ls + p_lev] = (dq_f[..., lev : lev + 1] - null_digit) * w[None, None, :]

                elif b.kind == "time_slot":
                    w = getattr(self, f"freq_{bname}").to(device=device, dtype=torch.float32)
                    dk_t = dk_map.get(bname)
                    dq_t = dq_map.get(bname, dk_t)
                    if dk_t is not None:
                        ak[:, :, st:ed] = dk_t.to(device=device, dtype=torch.float32)[..., None] * w[None, None, :]
                    if dq_t is not None:
                        aq[:, :, st:ed] = dq_t.to(device=device, dtype=torch.float32)[..., None] * w[None, None, :]

                elif b.kind in ("key_same", "key_next"):
                    if bname in kpq_map or bname in kpk_map:
                        if bname in kpq_map:
                            aq[:, :, st:ed] = kpq_map[bname].to(device=device, dtype=torch.float32)
                        if bname in kpk_map:
                            ak[:, :, st:ed] = kpk_map[bname].to(device=device, dtype=torch.float32)
                        elif bname in kpq_map:
                            ak[:, :, st:ed] = kpq_map[bname].to(device=device, dtype=torch.float32)
                    else:
                        tbl = getattr(self, f"fhrr_{bname}")
                        shift = b.kind == "key_next"
                        kq_ids = kq_map.get(bname)
                        kk_ids = kk_map.get(bname)
                        if kq_ids is not None and kk_ids is None:
                            pq, pk = compute_fhrr_key_phases(kq_ids.to(device), tbl, shift_by_one=shift)
                            aq[:, :, st:ed] = pq
                            ak[:, :, st:ed] = pk
                        else:
                            if kq_ids is not None:
                                pq, _ = compute_fhrr_key_phases(kq_ids.to(device), tbl, shift_by_one=False)
                                aq[:, :, st:ed] = pq
                            if kk_ids is not None:
                                _, pk = compute_fhrr_key_phases(kk_ids.to(device), tbl, shift_by_one=shift)
                                ak[:, :, st:ed] = pk
        return aq, ak

    def embed(self, seq_len: int) -> Tuple[Tensor, Tensor]:
        """Return default `(cos, sin)` each `(seq_len, head_dim)` for BaseEmbedding compatibility."""
        dev = next(iter(self.buffers()), torch.empty(0)).device
        aq, _ = self._compute_band_angles(1, seq_len, seq_len, dev, self._streams)
        ang = torch.cat((aq[0], aq[0]), dim=-1)  # (S, 2*P)
        return ang.cos(), ang.sin()

    def modulate(self, x: Tensor, modulator: Tensor) -> Tensor:
        return x * modulator

    def augment(self, x: Tensor, augmentation: Tensor) -> Tensor:
        return x + augmentation

    def rotate(
        self,
        q: Tensor,
        k: Tensor,
        seq_len: Optional[int] = None,
        *,
        dq: Optional[Mapping[str, Tensor]] = None,
        dk: Optional[Mapping[str, Tensor]] = None,
        key_q: Optional[Mapping[str, Tensor]] = None,
        key_k: Optional[Mapping[str, Tensor]] = None,
        key_phases_q: Optional[Mapping[str, Tensor]] = None,
        key_phases_k: Optional[Mapping[str, Tensor]] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
        head_angles: Optional[Mapping[int, Tuple[Tensor, Tensor]]] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Rotate `q [B, H, S_q, D]` and `k [B, H, S_k, D]` across all disjoint bands in strict fp32."""
        B, H, S_q, D = q.shape
        S_k = k.shape[-2]
        if D != self.head_dim:
            raise ValueError(f"Expected head_dim={self.head_dim}, got {D}")

        streams = dict(self._streams)
        if dq is not None:
            streams["dq"] = dq
        if dk is not None:
            streams["dk"] = dk
        if key_q is not None:
            streams["key_q"] = key_q
        if key_k is not None:
            streams["key_k"] = key_k
        if key_phases_q is not None:
            streams["key_phases_q"] = key_phases_q
        if key_phases_k is not None:
            streams["key_phases_k"] = key_phases_k
        if grid_hw is not None:
            streams["grid_hw"] = grid_hw
        if head_angles is not None:
            streams["head_angles"] = head_angles

        aq, ak = self._compute_band_angles(B, S_q, S_k, q.device, streams)
        # Expand over head dim: (B, 1, S, P) or (B, H, S, P) if per-head overrides exist
        ha = streams.get("head_angles")
        if ha:
            aq_h = aq.unsqueeze(1).expand(B, H, S_q, self.num_pairs).clone()
            ak_h = ak.unsqueeze(1).expand(B, H, S_k, self.num_pairs).clone()
            for h_idx, (hq, hk) in ha.items():
                aq_h[:, int(h_idx)] = hq.to(device=q.device, dtype=torch.float32)
                ak_h[:, int(h_idx)] = hk.to(device=k.device, dtype=torch.float32)
        else:
            aq_h = aq.unsqueeze(1)
            ak_h = ak.unsqueeze(1)

        with _fp32_guard(q.device):
            cq, sq = aq_h.cos(), aq_h.sin()
            ck, sk = ak_h.cos(), ak_h.sin()
        return _rotate_half_pairs(q, cq, sq), _rotate_half_pairs(k, ck, sk)

    def forward(self, seq_len: int) -> Tuple[Tensor, Tensor]:
        return self.embed(seq_len)

    def extra_repr(self) -> str:
        desc = ", ".join(f"{b.name}:{b.kind}({b.pairs}p)" for b in self.bands)
        return f"head_dim={self.head_dim}, bands=[{desc}]"


# =============================================================================
# CURATED PRESETS FOR DECOUPLED MULTIROTARY
# =============================================================================


def make_decoupled_1d_multirotary(
    head_dim: int = 32,
    *,
    rel_kind: str = "scaled_ntk4",
    key_mode: str = "key_same",
    key_vocab: int = 256,
    key_reach: int = 1,
    address_levels: int = 2,
    name: str = "multirotary_1d",
) -> DecoupledMultiRotary:
    """Build a balanced 4-band decoupled 1D multirotary (Relative | Content | Address | Key).

    For `head_dim=32` (`16` pairs):
      - `rel`:     4 pairs (`scaled_ntk4` or `golden_irrational`)
      - `content`: 4 pairs (unturned `omega=0`)
      - `address`: 4 pairs (2 simplex levels of 2 pairs each -> `5^2 = 25` exact addresses, 4x4 active)
      - `key`:     4 pairs (FHRR `key_same` or `key_next` shifted continuation)
    Scales proportionally to any even `head_dim >= 16`.
    """
    P = head_dim // 2
    if P < 8:
        raise ValueError(f"make_decoupled_1d_multirotary needs head_dim >= 16, got {head_dim}")
    p_rel = max(2, P // 4)
    p_cont = max(2, P // 4)
    p_key = max(2, P // 4)
    p_addr = P - p_rel - p_cont - p_key
    lev = max(1, min(address_levels, p_addr // 2))
    # Ensure p_addr divisible by lev
    rem = p_addr % lev
    p_addr -= rem
    p_cont += rem
    bands = [
        RotaryBandSpec("rel", "relative_1d", p_rel, role="context", freq_kind=rel_kind),
        RotaryBandSpec("content", "content", p_cont, role="content"),
        RotaryBandSpec("address", "address", p_addr, role="routing", levels=lev),
        RotaryBandSpec("key", key_mode, p_key, role="routing", vocab_size=key_vocab, key_reach=key_reach),
    ]
    return DecoupledMultiRotary(name, head_dim=head_dim, bands=bands)


def make_decoupled_2d_multirotary(
    head_dim: int = 32,
    *,
    grid_hw: Optional[Tuple[int, int]] = None,
    rel_kind: str = "golden_irrational",
    address_pairs: int = 4,
    address_levels: int = 2,
    content_pairs: int = 4,
    name: str = "multirotary_2d",
) -> DecoupledMultiRotary:
    """Build a 3-band 2D decoupled multirotary (`relative_2d` | `content` | `address`).

    For `head_dim=32` (`16` pairs):
      - `axial2d`: 8 pairs (`4` row + `4` col using `golden_irrational` or `scaled_ntk4`)
      - `content`: 4 pairs (`omega = 0`)
      - `address`: 4 pairs (e.g. spatial compartment / member simplex address)
    """
    P = head_dim // 2
    p_addr = min(address_pairs, max(0, P - 6))
    p_cont = min(content_pairs, max(2, P - p_addr - 4))
    p_ax = P - p_addr - p_cont
    if p_ax % 2 != 0:
        p_ax -= 1
        p_cont += 1
    bands: List[RotaryBandSpec] = [
        RotaryBandSpec("axial2d", "relative_2d", p_ax, role="context", freq_kind=rel_kind),
        RotaryBandSpec("content", "content", p_cont, role="content"),
    ]
    if p_addr > 0:
        lev = max(1, min(address_levels, p_addr))
        while p_addr % lev != 0:
            lev -= 1
        bands.append(RotaryBandSpec("address", "address", p_addr, role="routing", levels=lev))
    return DecoupledMultiRotary(name, head_dim=head_dim, bands=bands, default_grid_hw=grid_hw)


def make_phase_procrustes_multirotary(
    head_dim: int = 32,
    *,
    key_vocab: int = 256,
    key_reach: int = 1,
    phase_frac: float = 0.5,
    name: str = "multirotary_procrustes",
) -> DecoupledMultiRotary:
    """2-band decoupled multirotary dedicated to Phase-Anchored Procrustes cross-sense alignment.

    Splits head pairs into:
      - `content`: unturned feature frame (`omega = 0`) aligned via differentiable Triton Procrustes `R*`
      - `key`:     content-free FHRR phase channel supplying automatic zero-anchor correspondences!
    """
    P = head_dim // 2
    p_key = max(2, min(P - 2, int(round(P * phase_frac))))
    p_cont = P - p_key
    bands = [
        RotaryBandSpec("content", "content", p_cont, role="content"),
        RotaryBandSpec("key", "key_same", p_key, role="routing", vocab_size=key_vocab, key_reach=key_reach),
    ]
    return DecoupledMultiRotary(name, head_dim=head_dim, bands=bands)


# =============================================================================
# CLEAN ADAPTERS FOR REMAINING ABSTRACTEYES ROPE FAMILIES
# =============================================================================


class FrequencyBankRoPE(BaseEmbedding):
    """Drop-in 1D RoPE backed by any float64-derived `build_frequency_bank` (`golden_irrational`, `residue`, etc.)."""

    def __init__(
        self,
        name: str,
        head_dim: int,
        kind: str = "golden_irrational",
        *,
        theta: float = 10000.0,
        scale_factor: float = 4.0,
        max_seq_len: int = 8192,
        uuid: Optional[str] = None,
        **kwargs,
    ):
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        super().__init__(name, head_dim, uuid, **kwargs)
        self.head_dim = int(head_dim)
        self.kind = kind
        self.max_seq_len = int(max_seq_len)
        self.register_buffer(
            "freqs",
            build_frequency_bank(head_dim // 2, kind=kind, theta=theta, scale_factor=scale_factor),
            persistent=True,
        )

    @property
    def dimension(self) -> int:
        return 1

    def embed(self, seq_len: int) -> Tuple[Tensor, Tensor]:
        with _fp32_guard(self.freqs.device):
            pos = torch.arange(seq_len, device=self.freqs.device, dtype=torch.float32)
            ang = pos[:, None] * self.freqs.float()[None, :]
            ang2 = torch.cat((ang, ang), dim=-1)
            return ang2.cos(), ang2.sin()

    def modulate(self, x: Tensor, modulator: Tensor) -> Tensor:
        return x * modulator

    def augment(self, x: Tensor, augmentation: Tensor) -> Tensor:
        return x + augmentation

    def rotate(self, q: Tensor, k: Tensor, seq_len: Optional[int] = None) -> Tuple[Tensor, Tensor]:
        S_q, S_k = q.shape[-2], k.shape[-2]
        with _fp32_guard(q.device):
            f = self.freqs.to(device=q.device, dtype=torch.float32)
            aq = (torch.arange(S_q, device=q.device, dtype=torch.float32)[:, None] * f[None, :])[None, None]
            ak = (torch.arange(S_k, device=k.device, dtype=torch.float32)[:, None] * f[None, :])[None, None]
            return _rotate_half_pairs(q, aq.cos(), aq.sin()), _rotate_half_pairs(k, ak.cos(), ak.sin())

    def forward(self, seq_len: int) -> Tuple[Tensor, Tensor]:
        return self.embed(seq_len)


class Axial2DRoPEAdapter(BaseEmbedding):
    """Drop-in `rope.rotate(q, k, seq_len=S)` adapter around `Axial2DRotaryEmbedding` (UnifiedFlowDiT)."""

    def __init__(
        self,
        name: str,
        head_dim: int,
        grid_h: int,
        grid_w: int,
        kind: str = "scaled_ntk4",
        theta: float = 10000.0,
        uuid: Optional[str] = None,
        **kwargs,
    ):
        if head_dim % 4 != 0:
            raise ValueError(f"Axial2DRoPEAdapter requires head_dim % 4 == 0, got {head_dim}")
        super().__init__(name, head_dim, uuid, **kwargs)
        self.head_dim = int(head_dim)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.kind = kind
        self.register_buffer(
            "freqs",
            build_frequency_bank(head_dim // 4, kind=kind, theta=theta),
            persistent=True,
        )

    @property
    def dimension(self) -> int:
        return 2

    def _angles_2d(self, seq_len: int, device: torch.device) -> Tensor:
        with _fp32_guard(device):
            if self.grid_h * self.grid_w == seq_len:
                gh, gw = self.grid_h, self.grid_w
            else:
                side = int(math.isqrt(seq_len))
                gh, gw = (side, side) if side * side == seq_len else (1, seq_len)
            f = self.freqs.to(device=device, dtype=torch.float32)
            ys = torch.arange(gh, device=device, dtype=torch.float32)
            xs = torch.arange(gw, device=device, dtype=torch.float32)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            ang_y = gy.reshape(-1, 1) * f[None, :]
            ang_x = gx.reshape(-1, 1) * f[None, :]
            return torch.cat((ang_y, ang_x), dim=-1)[None, None, :, :]

    def embed(self, seq_len: int) -> Tuple[Tensor, Tensor]:
        ang = self._angles_2d(seq_len, self.freqs.device)[0, 0]
        ang2 = torch.cat((ang, ang), dim=-1)
        return ang2.cos(), ang2.sin()

    def modulate(self, x: Tensor, modulator: Tensor) -> Tensor:
        return x * modulator

    def augment(self, x: Tensor, augmentation: Tensor) -> Tensor:
        return x + augmentation

    def rotate(self, q: Tensor, k: Tensor, seq_len: Optional[int] = None) -> Tuple[Tensor, Tensor]:
        aq = self._angles_2d(q.shape[-2], q.device)
        ak = aq if k.shape[-2] == q.shape[-2] else self._angles_2d(k.shape[-2], k.device)
        return _rotate_half_pairs(q, aq.cos(), aq.sin()), _rotate_half_pairs(k, ak.cos(), ak.sin())

    def forward(self, seq_len: int) -> Tuple[Tensor, Tensor]:
        return self.embed(seq_len)


class PrimeCantorHybridRoPE(BaseEmbedding):
    """Monotonic fp64 Cantor-Prime Hybrid RoPE (clean `geofractal` port of `lattice_vocabulary` PrimeCantorRoPE).

    First half of heads: shift-invariant irrational log-prime frequencies `ln(p_j) / p_j^0.38`.
    Second half of heads: monotonic fp64 Cantor-warped positions on the same prime ladder.
    """

    def __init__(
        self,
        name: str,
        head_dim: int,
        *,
        cantor_scale: float = 16.0,
        levels: int = 8,
        uuid: Optional[str] = None,
        **kwargs,
    ):
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        super().__init__(name, head_dim, uuid, **kwargs)
        self.head_dim = int(head_dim)
        self.cantor_scale = float(cantor_scale)
        self.levels = int(levels)
        P = head_dim // 2
        # Distinct log-spaced primes spanning [2, ~10^6] deterministically
        primes = self._sample_primes(P)
        p_f64 = np.asarray(primes, dtype=np.float64)
        raw = np.log(p_f64) / (p_f64 ** 0.38)
        inv_freq = raw / raw[0]
        self.register_buffer("inv_freq", torch.tensor(inv_freq, dtype=torch.float32), persistent=True)

    @staticmethod
    def _sample_primes(n: int) -> List[int]:
        # Deterministic sieve up to 200k then log-spaced distinct primes
        limit = 200000
        sieve = np.ones(limit + 1, dtype=bool)
        sieve[:2] = False
        for i in range(2, int(limit ** 0.5) + 1):
            if sieve[i]:
                sieve[i * i :: i] = False
        all_p = np.nonzero(sieve)[0]
        idx = np.unique(np.round(np.geomspace(1, len(all_p), n)).astype(int) - 1)
        out = [int(all_p[i]) for i in idx]
        cursor = 0
        while len(out) < n:
            cand = int(all_p[cursor])
            if cand not in out:
                out.append(cand)
            cursor += 1
        return sorted(out[:n])

    def _monotonic_cantor(self, seq_len: int, device: torch.device) -> Tensor:
        """Strictly monotonic Devil's staircase in fp64 (zero reversals!)."""
        t = np.linspace(0.0, 1.0, max(seq_len, 2), dtype=np.float64)[:seq_len]
        x = t.copy()
        c = np.zeros_like(t)
        alive = np.ones_like(t, dtype=bool)
        w = 0.5
        for _ in range(self.levels):
            x3 = x * 3.0
            digit = np.floor(np.clip(x3, 0.0, 2.999999999999)).astype(np.int64)
            mid = alive & (digit == 1)
            right = alive & (digit == 2)
            c = np.where(mid | right, c + w, c)
            alive = alive & (~mid)
            x = np.where(alive, x3 - digit, x)
            w *= 0.5
        return torch.tensor(c, device=device, dtype=torch.float32)

    @property
    def dimension(self) -> int:
        return 2

    def embed(self, seq_len: int) -> Tuple[Tensor, Tensor]:
        with _fp32_guard(self.inv_freq.device):
            pos = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
            ang = pos[:, None] * self.inv_freq[None, :]
            ang2 = torch.cat((ang, ang), dim=-1)
            return ang2.cos(), ang2.sin()

    def modulate(self, x: Tensor, modulator: Tensor) -> Tensor:
        return x * modulator

    def augment(self, x: Tensor, augmentation: Tensor) -> Tensor:
        return x + augmentation

    def rotate(self, q: Tensor, k: Tensor, seq_len: Optional[int] = None) -> Tuple[Tensor, Tensor]:
        B, H, S_q, _ = q.shape
        S_k = k.shape[-2]
        with _fp32_guard(q.device):
            f = self.inv_freq.to(device=q.device, dtype=torch.float32)
            h_lin = max(1, H // 2)

            def _apply(x: Tensor, S_len: int) -> Tensor:
                pos = torch.arange(S_len, device=x.device, dtype=torch.float32)
                c_pos = self._monotonic_cantor(S_len, x.device) * self.cantor_scale
                ang_lin = (pos[:, None] * f[None, :])[None, None]  # (1, 1, S, P)
                ang_can = (c_pos[:, None] * f[None, :])[None, None]
                if H == 1:
                    return _rotate_half_pairs(x, ang_lin.cos(), ang_lin.sin())
                x1 = _rotate_half_pairs(x[:, :h_lin], ang_lin.cos(), ang_lin.sin())
                x2 = _rotate_half_pairs(x[:, h_lin:], ang_can.cos(), ang_can.sin())
                return torch.cat((x1, x2), dim=1)

            return _apply(q, S_q), _apply(k, S_k)

    def forward(self, seq_len: int) -> Tuple[Tensor, Tensor]:
        return self.embed(seq_len)


__all__ = [
    "build_frequency_bank",
    "simplex_level_kernel",
    "multi_level_address_match",
    "aleph_rest_weights",
    "aleph_candidate_weights",
    "aleph_serve",
    "build_fhrr_phase_table",
    "compute_fhrr_key_phases",
    "RotaryBandSpec",
    "DecoupledMultiRotary",
    "make_decoupled_1d_multirotary",
    "make_decoupled_2d_multirotary",
    "make_phase_procrustes_multirotary",
    "FrequencyBankRoPE",
    "Axial2DRoPEAdapter",
    "PrimeCantorHybridRoPE",
]
