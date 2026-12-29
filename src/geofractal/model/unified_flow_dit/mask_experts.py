"""
Mask-Governed Address-Served Multi-Expert Architecture for UnifiedFlowDiT
=========================================================================

Implements snap-in / snap-out, zero-born experts governed by fixed spatial mask
domains (zero learned router, exact 0.0 outside-mask bleed):

  1. Fixed Orthogonal Mask Domains (`SimplexMaskAddressBank`):
     - Built-in domains: `face`, `body`, `foreground_object`, `background_structure`,
       `hands`, `text_signage` (plus deterministic registration for custom domains).
     - Feeds the exact same masks into `UnifiedFlowDiT`'s 32x32 Rotary FIND lookup
       (`inject_masks_into_rotary_phases`, zero new weights) AND into expert write gates.
  2. Read-Global / Write-Local Zero-Born Expert (`AddressServedMaskExpertBlock`):
     - Reads the ENTIRE H*W latent context (plus optional text/scene conditioning & timestep)
       so small COCO regions (e.g. 1-4 token faces) see full body/lighting/framing context.
     - Writes strictly through a zero-born, bias-free `out_proj` multiplied by spatial gate
       `g_k(i) in [0, 1]`: outside mask `k`, delta is bit-exact `0.0`.
     - DDP-safe `zero-touch` guard when a rank receives an all-empty mask micro-batch
       (keeps every parameter in autograd with exact 0.0 gradient without breaking
       homogeneous micro-batch purity).
  3. Mask-Governed Loss (`MaskGovernedFlowLoss`):
     - Unifies global rectified-flow MSE (with exact algebraic `x0_weight` folding) +
       per-domain normalized masked flow losses + masked interior spatial-gradient
       sharpness + optional outside-mask velocity preservation anchor + optional
       unannotated/hallucination downweighting mask.
  4. Snap-In / Snap-Out Persistence:
     - Independent `safetensors` bundle per expert with `trunk_fingerprint` verification
       and `muon_adam_readout` parameter-group routing.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rotary_find import RMSNorm, fp32_guard


DEFAULT_MASK_DOMAINS: Tuple[str, ...] = (
    "face",
    "body",
    "foreground_object",
    "background_structure",
    "hands",
    "text_signage",
)


@dataclass
class MaskExpertConfig:
    """Serializable configuration for one snappable mask-governed expert."""

    name: str
    mask_domain: str
    layer_indices: Tuple[int, ...] = (8, 9, 10, 11, 12, 13, 14, 15)
    dim: int = 768
    cond_dim: Optional[int] = 2048
    time_dim: Optional[int] = 768
    num_heads: int = 12
    hidden_mult: float = 2.0
    halo_min_tokens: int = 2
    halo_radius: int = 1
    allow_unmasked: bool = False  # True ONLY for everywhere-writing control arm B
    mask_mode: str = "true"       # "true" | "unmasked" | "wrong_mask" (batch-rolled control C)
    member_dropout: float = 0.0   # Per-sample dropout during training so nested parents stand alone
    fast_sdpa: bool = False

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["layer_indices"] = list(self.layer_indices)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "MaskExpertConfig":
        d = dict(data)
        d["layer_indices"] = tuple(int(i) for i in d.get("layer_indices", ()))
        return cls(**d)


class SimplexMaskAddressBank:
    """Deterministic fixed phase/address bank for mask domains (zero learned router).

    Maps every mask domain name to an orthogonal unit-carrier rotary phase vector in
    `[-pi, pi]^P` derived deterministically from `(slot_index, domain_name)` via blake2b.
    Never uses Python's process-salted `hash()`, so all DDP ranks & processes match.
    """

    def __init__(self, phase_pairs: int = 16, domains: Sequence[str] = DEFAULT_MASK_DOMAINS):
        self.phase_pairs = int(phase_pairs)
        self._domains: Dict[str, int] = {}
        self._phases: Dict[str, torch.Tensor] = {}
        for dom in domains:
            self.register_domain(dom)

    def register_domain(self, domain: str) -> int:
        dom = str(domain).strip().lower()
        if dom in self._domains:
            return self._domains[dom]
        slot = len(self._domains)
        self._domains[dom] = slot
        # Deterministic quasi-orthogonal phase vector via blake2b (salted-hash free)
        vals: List[float] = []
        for p in range(self.phase_pairs):
            digest = hashlib.blake2b(f"mask_domain:{dom}:pair:{p}".encode("utf-8"), digest_size=8).digest()
            u = int.from_bytes(digest, "little") / float(1 << 64)
            # Spread angles uniformly across [-pi, pi)
            vals.append((2.0 * u - 1.0) * math.pi)
        self._phases[dom] = torch.tensor(vals, dtype=torch.float32)
        return slot

    def slot_of(self, domain: str) -> int:
        dom = str(domain).strip().lower()
        if dom not in self._domains:
            return self.register_domain(dom)
        return self._domains[dom]

    def phase_of(self, domain: str, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        dom = str(domain).strip().lower()
        if dom not in self._phases:
            self.register_domain(dom)
        t = self._phases[dom]
        return t.to(device=device, dtype=dtype) if device is not None else t.to(dtype=dtype)

    @property
    def domains(self) -> Tuple[str, ...]:
        return tuple(self._domains.keys())


def expand_tiny_mask_halo(
    mask_2d: torch.Tensor,
    min_tokens: int = 2,
    halo_radius: int = 1,
) -> torch.Tensor:
    """Dilate tiny non-empty masks (`0 < area <= min_tokens`) by `halo_radius` tokens.

    Implements the COCO small-face rule: a 1-2 token face gets a 1-token context ring
    so the face expert has enough spatial canvas to draw eyes/mouth cleanly, while
    empty masks stay exact 0.0 and larger masks stay untouched.

    Args:
        mask_2d: `[B, H, W]` or `[B, 1, H, W]` float tensor in `[0, 1]`.
    Returns:
        Tensor of identical shape as `mask_2d`.
    """
    if halo_radius <= 0 or min_tokens <= 0:
        return mask_2d
    squeeze = mask_2d.ndim == 3
    m = mask_2d.unsqueeze(1) if squeeze else mask_2d
    areas = (m > 0).flatten(1).sum(dim=1)  # [B]
    tiny = (areas > 0) & (areas <= int(min_tokens))
    if not bool(tiny.any()):
        return mask_2d
    k = 2 * int(halo_radius) + 1
    dilated = F.max_pool2d(m.float(), kernel_size=k, stride=1, padding=int(halo_radius)).to(m.dtype)
    out = torch.where(tiny.view(-1, 1, 1, 1), dilated, m)
    return out.squeeze(1) if squeeze else out


def downsample_pixel_mask_to_tokens(
    mask_px: torch.Tensor,
    grid_h: int,
    grid_w: int,
    mode: str = "area",
    threshold: Optional[float] = None,
) -> torch.Tensor:
    """Convert pixel/latent 2D mask `[B, H, W]` or `[B, 1, H, W]` to token gate `[B, grid_h*grid_w]`."""
    m = mask_px.unsqueeze(1) if mask_px.ndim == 3 else mask_px
    m = m.float()
    if m.shape[-2:] != (grid_h, grid_w):
        if mode == "max":
            m = F.adaptive_max_pool2d(m, output_size=(grid_h, grid_w))
        elif mode == "nearest":
            m = F.interpolate(m, size=(grid_h, grid_w), mode="nearest-exact")
        else:
            m = F.interpolate(m, size=(grid_h, grid_w), mode="area")
    m = m.clamp(0.0, 1.0)
    if threshold is not None:
        m = (m >= float(threshold)).float()
    return m.flatten(1)


def inject_masks_into_rotary_phases(
    domain_masks_2d: Dict[str, torch.Tensor],
    address_bank: SimplexMaskAddressBank,
    priority: Optional[Sequence[str]] = None,
    threshold: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fill `UnifiedFlowDiT`'s existing 32x32 Rotary FIND query phases directly from masks.

    Zero new weights: higher-priority masks overwrite lower-priority ones (e.g. `face`
    on top of `body` on top of `background_structure`).

    Args:
        domain_masks_2d: mapping `domain -> [B, gh, gw]` or `[B, 1, gh, gw]`.
    Returns:
        `(query_phases [B, gh*gw, P], query_bound_mask [B, gh*gw] bool)`.
    """
    if not domain_masks_2d:
        raise ValueError("domain_masks_2d must be non-empty")
    first = next(iter(domain_masks_2d.values()))
    if first.ndim == 4:
        B, _, gh, gw = first.shape
    else:
        B, gh, gw = first.shape
    device = first.device
    P = address_bank.phase_pairs
    N = gh * gw

    q_phases = torch.zeros((B, N, P), device=device, dtype=torch.float32)
    q_bound = torch.zeros((B, N), device=device, dtype=torch.bool)

    # Apply lowest priority first so higher-priority domains win overlaps
    ordered = list(priority) if priority is not None else list(domain_masks_2d.keys())
    for dom in reversed(ordered):
        if dom not in domain_masks_2d:
            continue
        m = domain_masks_2d[dom]
        flat = (m.squeeze(1) if m.ndim == 4 else m).reshape(B, N) >= float(threshold)
        if not bool(flat.any()):
            continue
        ph = address_bank.phase_of(dom, device=device, dtype=torch.float32).view(1, 1, P)
        q_phases = torch.where(flat.unsqueeze(-1), ph.expand(B, N, P), q_phases)
        q_bound = q_bound | flat

    return q_phases, q_bound


def apply_mask_control_mode(
    gate: Optional[torch.Tensor],
    mode: str = "true",
) -> Optional[torch.Tensor]:
    """Apply experimental mask control transform to a `[B, N]` (or `[B, H, W]`) gate.

    Modes:
      - `"true"`: unchanged spatial mask gate (primary mask-governed arm).
      - `"unmasked"`: returns `None` (everywhere-writing control B).
      - `"wrong_mask"`: rolls masks across the batch (`roll(1, dims=0)`) when `B > 1`
        (or flips spatially when `B == 1`) — identical mask areas at wrong locations
        (falsification control C: focal gain must NOT survive wrong masks).
    """
    m = str(mode or "true").strip().lower()
    if m == "unmasked":
        return None
    if gate is None or m == "true":
        return gate
    if m == "wrong_mask":
        if gate.shape[0] > 1:
            return torch.roll(gate, shifts=1, dims=0)
        return torch.flip(gate, dims=tuple(range(1, gate.ndim)))
    raise ValueError(f"Unknown mask_mode={mode!r}; expected 'true', 'unmasked', or 'wrong_mask'")


@torch.no_grad()
def compute_write_effective_rank(
    delta: torch.Tensor,
    write_mask: Optional[torch.Tensor] = None,
    threshold: float = 0.0,
) -> Dict[str, float]:
    """Measure the spectral effective rank of an expert's masked write `[B, N, D]`.

    Low effective rank vs random-init write indicates a collapsed/generic write pattern.
    Returns both singular-value entropy rank (`erank_sv`), energy entropy rank
    (`erank_energy`), `active_tokens`, and `write_rms`.
    """
    d = delta.detach().float()
    B, N, D = d.shape
    flat_d = d.reshape(B * N, D)
    if write_mask is not None:
        m = write_mask.detach().reshape(B * N) > float(threshold)
        rows = flat_d[m]
    else:
        rows = flat_d
    active = int(rows.shape[0])
    if active == 0:
        return {"erank_sv": 0.0, "erank_energy": 0.0, "active_tokens": 0.0, "write_rms": 0.0}
    write_rms = float(rows.pow(2).mean().sqrt().item())
    if active < 2 or write_rms == 0.0:
        return {"erank_sv": float(min(active, 1)) if write_rms > 0 else 0.0,
                "erank_energy": float(min(active, 1)) if write_rms > 0 else 0.0,
                "active_tokens": float(active), "write_rms": write_rms}
    # Cap rows for fast SVD when inspecting huge batches
    if active > 2048:
        step = max(1, active // 2048)
        rows = rows[::step]
    s = torch.linalg.svdvals(rows)
    s = s[s > 1e-12]
    if s.numel() == 0:
        return {"erank_sv": 0.0, "erank_energy": 0.0, "active_tokens": float(active), "write_rms": write_rms}
    p_sv = s / s.sum()
    erank_sv = float(torch.exp(-(p_sv * p_sv.log()).sum()).item())
    s2 = s.pow(2)
    p_en = s2 / s2.sum()
    erank_energy = float(torch.exp(-(p_en * p_en.log()).sum()).item())
    return {
        "erank_sv": erank_sv,
        "erank_energy": erank_energy,
        "active_tokens": float(active),
        "write_rms": write_rms,
    }


class AddressServedMaskExpertBlock(nn.Module):
    """Read-Global / Write-Local zero-born expert block governed by a spatial mask gate.

    Properties:
      1. Global Read: attends across ALL `H*W` latent tokens (and optional text/scene `cond`)
         so tiny 1-4 token masks (e.g. COCO faces) see full-image framing, body, and lighting.
      2. Strict Local Zero-Born Write: `out_proj` has `bias=False` and `weight=0` at init,
         gated via `torch.where(g > 0, delta, 0) * g` so tokens with `g == 0` receive
         bit-exact `0.0` even under IEEE-754 non-finite overflow (`0.0 * NaN` avoided).
      3. Bit-Exact Snap-Out: `scale == 0.0` or `enabled=False` executes a true code-path skip.
      4. DDP-Safe Zero-Touch: when `g.sum() == 0` during training (e.g. homogeneous empty-face
         micro-batch), touches parameters directly (`0.0 * p.sum()`) so DDP all-reduce stays
         live with exact 0.0 gradient and zero branch-NaN exposure.
      5. Nested-Domain Member Dropout: optional per-sample `member_dropout` during training so
         parent domains (e.g. `body`) remain self-sufficient when a nested child (`face`) snaps out.
    """

    def __init__(
        self,
        dim: int,
        cond_dim: Optional[int] = None,
        time_dim: Optional[int] = None,
        num_heads: int = 12,
        hidden_mult: float = 2.0,
        member_dropout: float = 0.0,
        fast_sdpa: bool = False,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        if not (0.0 <= float(member_dropout) < 1.0):
            raise ValueError(f"member_dropout must be in [0, 1), got {member_dropout}")
        self.dim = int(dim)
        self.cond_dim = int(cond_dim) if cond_dim is not None else None
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.enabled = True
        self.member_dropout = float(member_dropout)
        self.fast_sdpa = bool(fast_sdpa)

        # Global spatial read (queries attend over the entire H*W latent canvas)
        self.norm_q = RMSNorm(self.dim)
        self.norm_kv = RMSNorm(self.dim)
        self.time_mod = nn.Linear(int(time_dim), 2 * self.dim, bias=True) if time_dim is not None else None
        if self.time_mod is not None:
            nn.init.zeros_(self.time_mod.weight)
            nn.init.zeros_(self.time_mod.bias)

        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        # Optional caption/scene cross-attention read
        if self.cond_dim is not None:
            self.cond_norm = RMSNorm(self.cond_dim)
            self.cond_k_proj = nn.Linear(self.cond_dim, self.dim, bias=False)
            self.cond_v_proj = nn.Linear(self.cond_dim, self.dim, bias=False)
            self.cond_k_norm = RMSNorm(self.head_dim)
        else:
            self.cond_norm = None
            self.cond_k_proj = None
            self.cond_v_proj = None
            self.cond_k_norm = None

        # Local nonlinear refinement (SquaredReLU matching FlowDiTBlock)
        inner = max(32, int(round(self.dim * float(hidden_mult))))
        self.ffn_norm = RMSNorm(self.dim)
        self.ffn_w1 = nn.Linear(self.dim, inner, bias=False)
        self.ffn_w2 = nn.Linear(inner, self.dim, bias=False)

        # Strict zero-born, bias-free write-back projection (readout -> Adam, wd=0)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def _zero_touch(self, x: torch.Tensor) -> torch.Tensor:
        """Keep every parameter in the autograd graph with exact 0.0 gradient & 0.0 delta."""
        acc = x.new_zeros((), dtype=x.dtype)
        for p in self.parameters():
            if p.requires_grad:
                acc = acc + p.sum().to(x.dtype) * 0.0
        return x + acc

    def forward(
        self,
        x: torch.Tensor,
        t_emb: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        write_mask: Optional[torch.Tensor] = None,
        scale: float = 1.0,
    ) -> torch.Tensor:
        """Apply read-global / write-local expert residual.

        Args:
            x: `[B, N, D]` latent patch hidden states.
            t_emb: `[B, time_dim]` timestep embedding.
            cond: optional `[B, L, cond_dim]` text/scene tokens.
            cond_valid_mask: optional `[B, L]` bool mask.
            write_mask: `[B, N]` float gate in `[0, 1]` (or `None` for everywhere-writing control).
            scale: scalar multiplier (`0.0` triggers bit-exact code-path skip).
        """
        if (not self.enabled) or (float(scale) == 0.0):
            return x

        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        if write_mask is not None:
            if write_mask.ndim == 3:
                g = write_mask.reshape(B, N)
            else:
                g = write_mask
            g = g.to(device=x.device, dtype=x.dtype)
            if self.training and self.member_dropout > 0.0:
                keep = (torch.rand((B, 1), device=x.device) >= self.member_dropout).to(g.dtype)
                g = g * keep
            if not bool((g > 0).any()):
                return self._zero_touch(x) if self.training else x
            g_view = g.unsqueeze(-1)  # [B, N, 1]
        else:
            if self.training and self.member_dropout > 0.0:
                keep = (torch.rand((B, 1, 1), device=x.device) >= self.member_dropout).to(x.dtype)
                if not bool((keep > 0).any()):
                    return self._zero_touch(x)
                g_view = keep.expand(B, N, 1)
            else:
                g_view = None

        # 1. Timestep-modulated query normalization + global KV read
        hq = self.norm_q(x)
        if self.time_mod is not None and t_emb is not None:
            shift, mod_scale = self.time_mod(F.silu(t_emb.to(hq.dtype))).chunk(2, dim=-1)
            hq = hq * (1.0 + mod_scale[:, None, :]) + shift[:, None, :]
        hkv = self.norm_kv(x)

        q = self.q_norm(self.q_proj(hq).view(B, N, H, Dh)).transpose(1, 2)  # [B, H, N, Dh]
        k_sp = self.k_norm(self.k_proj(hkv).view(B, N, H, Dh)).transpose(1, 2)
        v_sp = self.v_proj(hkv).view(B, N, H, Dh).transpose(1, 2)

        # Concatenate global image context + optional text/scene conditioning in ONE attention pass
        if self.cond_k_proj is not None and cond is not None and cond.shape[1] > 0:
            cn = self.cond_norm(cond.to(x.dtype))
            L = cn.shape[1]
            k_c = self.cond_k_norm(self.cond_k_proj(cn).view(B, L, H, Dh)).transpose(1, 2)
            v_c = self.cond_v_proj(cn).view(B, L, H, Dh).transpose(1, 2)
            k = torch.cat([k_sp, k_c], dim=2)
            v = torch.cat([v_sp, v_c], dim=2)
            if cond_valid_mask is not None:
                sp_ok = torch.ones((B, N), device=x.device, dtype=torch.bool)
                all_ok = torch.cat([sp_ok, cond_valid_mask.to(device=x.device, dtype=torch.bool)], dim=1)
                attn_mask = all_ok[:, None, None, :]  # broadcastable [B, 1, 1, N+L]
            else:
                attn_mask = None
        else:
            k, v, attn_mask = k_sp, v_sp, None

        if self.fast_sdpa and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            with fp32_guard(x.device):
                am = None
                if attn_mask is not None:
                    am = torch.where(attn_mask, 0.0, -1e9).to(torch.float32)
                ctx = F.scaled_dot_product_attention(
                    q.float(), k.float(), v.float(), attn_mask=am
                ).to(x.dtype)

        ctx = ctx.transpose(1, 2).contiguous().view(B, N, D)
        # 2. Local SquaredReLU refinement + zero-born bias-free write-back
        refined = ctx + self.ffn_w2(F.relu(self.ffn_w1(self.ffn_norm(ctx))).square())
        delta = self.out_proj(refined)

        if g_view is not None:
            # IEEE-754 safe: torch.where avoids 0.0 * NaN / 0.0 * Inf leaking outside the mask
            zero = torch.zeros_like(delta)
            delta = torch.where(g_view > 0, delta, zero) * g_view
        return x + (float(scale) * delta)


class MaskGovernedFlowLoss(nn.Module):
    """Unified mask-governed Rectified Flow loss for multi-expert training.

    Combines:
      1. Base rectified-flow velocity MSE with exact algebraic `x0` supervision fold:
         `w(t) = 1 + x0_weight * t^2` (or `1 + x0_weight * (1 - t) * t^2` if `x0_time_weighted=True`).
      2. Optional global 2D spatial-gradient sharpness (`grad_weight`) & optional
         `spatial_loss_mask` (e.g. hallucination/unannotated downweighting).
      3. Per-domain normalized masked flow loss + masked interior spatial-gradient loss
         so tiny domains (e.g. 2-token COCO faces) receive full normalized gradient signal.
      4. Optional dataset-normalized per-sample loss weights (`sample_weights` `[B]`,
         mean 1.0 over the corpus, Lever 3 IDF token-weighted gradient balancer):
         linearly weights each sample's flow + domain loss `mean_b(w_b * l_b)` so world
         size, micro-batch size, and gradient accumulation never alter effective gradients.
      5. Optional flow-form masked abstention (Lever 4, flow form of `KL(bare, armed)`
         outside each mask):
         `L_abst,k = lambda * mean_b [ sum_p (1 - M_k(b,p)) ||v_armed - v_ref,k||^2 / max(sum_p (1 - M_k(b,p)), floor) ]`.
         Supports `"union"` mode (against `v_bare` outside union mask, including full-image
         off-domain rows where `M_k == 0`) AND `"per_member"` mode (against per-member
         `v_ref_by_domain[dom]` with all other experts present for nested domains like `face` inside `body`).
      6. Legacy `outside_anchor_weight` retained intact for backward compatibility.
    """

    def __init__(
        self,
        base_weight: float = 1.0,
        x0_weight: float = 0.25,
        x0_time_weighted: bool = False,
        grad_weight: float = 0.15,
        domain_weights: Optional[Dict[str, float]] = None,
        domain_grad_weights: Optional[Dict[str, float]] = None,
        outside_anchor_weight: float = 0.0,
        min_domain_tokens: float = 16.0,
        eps: float = 1e-6,
        per_sample_domain_norm: bool = False,
        abstention_weight: float = 0.0,
        abstention_mode: str = "union",
        min_outside_tokens: float = 1.0,
    ):
        super().__init__()
        self.base_weight = float(base_weight)
        self.x0_weight = float(x0_weight)
        self.x0_time_weighted = bool(x0_time_weighted)
        self.grad_weight = float(grad_weight)
        self.domain_weights = {k: float(v) for k, v in (domain_weights or {}).items()}
        self.domain_grad_weights = {k: float(v) for k, v in (domain_grad_weights or {}).items()}
        self.outside_anchor_weight = float(outside_anchor_weight)
        self.min_domain_tokens = max(0.0, float(min_domain_tokens))
        self.eps = float(eps)
        self.per_sample_domain_norm = bool(per_sample_domain_norm)
        self.abstention_weight = float(abstention_weight)
        mode = str(abstention_mode or "union").strip().lower()
        if mode not in ("union", "per_member"):
            raise ValueError(f"Unknown abstention_mode={abstention_mode!r}; expected 'union' or 'per_member'")
        self.abstention_mode = mode
        self.min_outside_tokens = max(1e-6, float(min_outside_tokens))

    def _time_weight(self, t: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        if self.x0_weight <= 0.0:
            return torch.ones_like(tf)
        if self.x0_time_weighted:
            return 1.0 + self.x0_weight * (1.0 - tf) * (tf ** 2)
        return 1.0 + self.x0_weight * (tf ** 2)

    @staticmethod
    def _masked_spatial_grad_mse_per_sample(
        vp: torch.Tensor,
        vt: torch.Tensor,
        mask_4d: Optional[torch.Tensor],
        min_tokens: float = 0.0,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        dx_err = ((vp[:, :, :, 1:] - vp[:, :, :, :-1]) - (vt[:, :, :, 1:] - vt[:, :, :, :-1])).pow(2)
        dy_err = ((vp[:, :, 1:, :] - vp[:, :, :-1, :]) - (vt[:, :, 1:, :] - vt[:, :, :-1, :])).pow(2)
        if mask_4d is None:
            return 0.5 * (dx_err.mean(dim=(1, 2, 3)) + dy_err.mean(dim=(1, 2, 3)))
        mx = mask_4d[:, :, :, 1:] * mask_4d[:, :, :, :-1]
        my = mask_4d[:, :, 1:, :] * mask_4d[:, :, :-1, :]
        c = float(vp.shape[1])
        mx_sum = mx.flatten(1).sum(dim=1)
        my_sum = my.flatten(1).sum(dim=1)
        zeros = torch.zeros_like(mx_sum)
        lx_b = torch.where(
            mx_sum > 0.0,
            (dx_err * mx).flatten(1).sum(dim=1) / (mx_sum.clamp_min(min_tokens) * c + eps),
            zeros,
        )
        ly_b = torch.where(
            my_sum > 0.0,
            (dy_err * my).flatten(1).sum(dim=1) / (my_sum.clamp_min(min_tokens) * c + eps),
            zeros,
        )
        return 0.5 * (lx_b + ly_b)

    @staticmethod
    def _masked_spatial_grad_mse(
        vp: torch.Tensor,
        vt: torch.Tensor,
        mask_4d: Optional[torch.Tensor],
        min_tokens: float = 0.0,
        eps: float = 1e-6,
        per_sample: bool = False,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if per_sample or sample_weights is not None:
            gb = MaskGovernedFlowLoss._masked_spatial_grad_mse_per_sample(
                vp, vt, mask_4d, min_tokens=min_tokens, eps=eps
            )
            return (gb * sample_weights).mean() if sample_weights is not None else gb.mean()
        dx_err = ((vp[:, :, :, 1:] - vp[:, :, :, :-1]) - (vt[:, :, :, 1:] - vt[:, :, :, :-1])).pow(2)
        dy_err = ((vp[:, :, 1:, :] - vp[:, :, :-1, :]) - (vt[:, :, 1:, :] - vt[:, :, :-1, :])).pow(2)
        if mask_4d is None:
            return 0.5 * (dx_err.mean() + dy_err.mean())
        mx = mask_4d[:, :, :, 1:] * mask_4d[:, :, :, :-1]
        my = mask_4d[:, :, 1:, :] * mask_4d[:, :, :-1, :]
        c = float(vp.shape[1])
        lx = (
            (dx_err * mx).sum() / (mx.sum().clamp_min(min_tokens) * c + eps)
            if bool((mx > 0).any())
            else vp.new_zeros(())
        )
        ly = (
            (dy_err * my).sum() / (my.sum().clamp_min(min_tokens) * c + eps)
            if bool((my > 0).any())
            else vp.new_zeros(())
        )
        return 0.5 * (lx + ly)

    def _outside_mse_per_sample_mean(
        self,
        vp: torch.Tensor,
        v_ref: torch.Tensor,
        out_mask_4d: torch.Tensor,
    ) -> torch.Tensor:
        """Per-sample normalized outside-mask squared velocity gap `mean_b(outside_mse_b)`."""
        C = float(vp.shape[1])
        diff_sq = (vp - v_ref.detach().float().to(vp.device)).pow(2)
        om_sum = out_mask_4d.flatten(1).sum(dim=1)
        denom = om_sum.clamp_min(self.min_outside_tokens) * C + self.eps
        out_b = torch.where(
            om_sum > 0.0,
            (diff_sq * out_mask_4d).flatten(1).sum(dim=1) / denom,
            torch.zeros_like(om_sum),
        )
        return out_b.mean()

    def forward(
        self,
        v_pred: torch.Tensor,
        v_target: torch.Tensor,
        t: torch.Tensor,
        domain_masks: Optional[Dict[str, torch.Tensor]] = None,
        spatial_loss_mask: Optional[torch.Tensor] = None,
        v_ref: Optional[torch.Tensor] = None,
        v_ref_by_domain: Optional[Dict[str, torch.Tensor]] = None,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Compute mask-governed rectified-flow loss strictly in float32.

        Args:
            v_pred: `[B, C, H_lat, W_lat]` predicted velocity.
            v_target: `[B, C, H_lat, W_lat]` target velocity (`eps - x0`).
            t: `[B]` timestep in `(0, 1)`.
            domain_masks: optional `domain -> [B, 1, H_lat, W_lat]` (or `[B, H_lat, W_lat]`) masks in `[0, 1]`.
            spatial_loss_mask: optional `[B, 1, H_lat, W_lat]` global weight mask (e.g. hallucination downweight).
            v_ref: optional `[B, C, H_lat, W_lat]` bare-trunk velocity (`no_grad`, all experts off) for abstention / anchor.
            v_ref_by_domain: optional `domain -> [B, C, H_lat, W_lat]` per-member reference velocity (`no_grad`,
                all OTHER active experts present except `domain`) for nested-domain per-member abstention.
            sample_weights: optional `[B]` dataset-normalized per-sample loss weights (mean 1.0 over corpus).
        """
        with fp32_guard(v_pred.device):
            vp = v_pred.float()
            vt = v_target.float()
            B, C, H, W = vp.shape
            w_t = self._time_weight(t).to(vp.device).view(B, 1, 1, 1)
            sq_err = (vp - vt).pow(2) * w_t  # [B, C, H, W]

            sw: Optional[torch.Tensor] = None
            if sample_weights is not None:
                sw = sample_weights.to(device=vp.device, dtype=torch.float32).reshape(B)

            # 1. Base global flow loss (respecting optional spatial_loss_mask & sample_weights)
            if spatial_loss_mask is not None:
                sm = spatial_loss_mask.float()
                if sm.ndim == 3:
                    sm = sm.unsqueeze(1)
                if sm.shape[-2:] != (H, W):
                    sm = F.interpolate(sm, size=(H, W), mode="area")
                sm = sm.to(vp.device).clamp_min(0.0)
                if self.per_sample_domain_norm or sw is not None:
                    sm_sum = sm.flatten(1).sum(dim=1)
                    base_b = torch.where(
                        sm_sum > 0.0,
                        (sq_err * sm).flatten(1).sum(dim=1) / (sm_sum * float(C) + self.eps),
                        torch.zeros_like(sm_sum),
                    )
                    base_loss = (base_b * sw).mean() if sw is not None else base_b.mean()
                else:
                    base_loss = (sq_err * sm).sum() / (sm.sum() * float(C) + self.eps)
            else:
                sm = None
                if sw is not None:
                    base_loss = (sq_err.mean(dim=(1, 2, 3)) * sw).mean()
                else:
                    base_loss = sq_err.mean()

            grad_loss = (
                self._masked_spatial_grad_mse(
                    vp,
                    vt,
                    sm,
                    min_tokens=0.0,
                    eps=self.eps,
                    per_sample=self.per_sample_domain_norm,
                    sample_weights=sw,
                )
                if self.grad_weight > 0.0
                else vp.new_zeros(())
            )

            total = self.base_weight * base_loss + self.grad_weight * grad_loss

            # 2. Per-domain normalized masked losses (with denominator floor + ledger stats)
            domain_losses: Dict[str, torch.Tensor] = {}
            domain_active_tokens: Dict[str, float] = {}
            domain_loss_scales: Dict[str, float] = {}
            prepared_masks: Dict[str, torch.Tensor] = {}
            union_mask: Optional[torch.Tensor] = None
            if domain_masks:
                for dom, raw_m in domain_masks.items():
                    m = raw_m.float()
                    if m.ndim == 3:
                        m = m.unsqueeze(1)
                    if m.shape[-2:] != (H, W):
                        m = F.interpolate(m, size=(H, W), mode="area")
                    m = m.to(vp.device).clamp(0.0, 1.0)
                    prepared_masks[dom] = m
                    union_mask = m if union_mask is None else torch.maximum(union_mask, m)

                    dw = self.domain_weights.get(dom, 1.0)
                    dgw = self.domain_grad_weights.get(dom, self.grad_weight)
                    active_mass = float(m.sum().detach().item())
                    domain_active_tokens[dom] = active_mass
                    if active_mass > 0.0:
                        if self.per_sample_domain_norm or sw is not None:
                            mass_b = m.flatten(1).sum(dim=1)
                            has_b = mass_b > 0.0
                            denom_b = mass_b.clamp_min(self.min_domain_tokens)
                            flow_b = torch.where(
                                has_b,
                                (sq_err * m).flatten(1).sum(dim=1) / (denom_b * float(C) + self.eps),
                                torch.zeros_like(mass_b),
                            )
                            d_flow = (flow_b * sw).mean() if sw is not None else flow_b.mean()
                            d_grad = (
                                self._masked_spatial_grad_mse(
                                    vp,
                                    vt,
                                    m,
                                    min_tokens=self.min_domain_tokens,
                                    eps=self.eps,
                                    per_sample=True,
                                    sample_weights=sw,
                                )
                                if dgw > 0.0
                                else vp.new_zeros(())
                            )
                            d_tot = dw * d_flow + dgw * d_grad
                            active_scales = torch.where(has_b, dw / denom_b, torch.zeros_like(mass_b))
                            domain_loss_scales[dom] = float(active_scales.mean().detach().item())
                        else:
                            denom_tokens = max(active_mass, self.min_domain_tokens)
                            d_flow = (sq_err * m).sum() / (denom_tokens * float(C) + self.eps)
                            d_grad = (
                                self._masked_spatial_grad_mse(
                                    vp, vt, m, min_tokens=self.min_domain_tokens, eps=self.eps, per_sample=False
                                )
                                if dgw > 0.0
                                else vp.new_zeros(())
                            )
                            d_tot = dw * d_flow + dgw * d_grad
                            domain_loss_scales[dom] = float(dw / denom_tokens)
                    else:
                        d_tot = vp.new_zeros(())
                        domain_loss_scales[dom] = 0.0
                    domain_losses[dom] = d_tot
                    total = total + d_tot

            # 3. Legacy outside-mask preservation anchor (for partial trunk unfreezing)
            outside_anchor_loss = vp.new_zeros(())
            if self.outside_anchor_weight > 0.0 and v_ref is not None and union_mask is not None:
                out_m = (1.0 - union_mask).clamp(0.0, 1.0)
                if bool((out_m > 0).any()):
                    diff_ref = (vp - v_ref.detach().float().to(vp.device)).pow(2)
                    if self.per_sample_domain_norm:
                        om_sum = out_m.flatten(1).sum(dim=1)
                        out_b = torch.where(
                            om_sum > 0.0,
                            (diff_ref * out_m).flatten(1).sum(dim=1) / (om_sum * float(C) + self.eps),
                            torch.zeros_like(om_sum),
                        )
                        outside_anchor_loss = out_b.mean()
                    else:
                        outside_anchor_loss = (diff_ref * out_m).sum() / (out_m.sum() * float(C) + self.eps)
                    total = total + self.outside_anchor_weight * outside_anchor_loss

            # 4. Flow-form masked abstention (Lever 4: KL(bare, armed) outside each mask, unweighted by IDF)
            abstention_loss = vp.new_zeros(())
            domain_abstention_losses: Dict[str, torch.Tensor] = {}
            outside_drift_l2 = 0.0
            if v_ref is not None:
                with torch.no_grad():
                    diag_out_m = (
                        (1.0 - union_mask).clamp(0.0, 1.0)
                        if union_mask is not None
                        else torch.ones((B, 1, H, W), device=vp.device, dtype=torch.float32)
                    )
                    if bool((diag_out_m > 0).any()):
                        diag_mse = self._outside_mse_per_sample_mean(vp.detach(), v_ref, diag_out_m)
                        outside_drift_l2 = float(diag_mse.clamp_min(0.0).sqrt().item())

            if self.abstention_weight > 0.0 and (v_ref is not None or v_ref_by_domain):
                if self.abstention_mode == "per_member" and prepared_masks and v_ref_by_domain:
                    for dom, m_dom in prepared_masks.items():
                        ref_k = v_ref_by_domain.get(dom, v_ref)
                        if ref_k is None:
                            continue
                        out_k = (1.0 - m_dom).clamp(0.0, 1.0)
                        d_abst = self._outside_mse_per_sample_mean(vp, ref_k, out_k)
                        domain_abstention_losses[dom] = d_abst
                        abstention_loss = abstention_loss + d_abst
                elif v_ref is not None:
                    out_u = (
                        (1.0 - union_mask).clamp(0.0, 1.0)
                        if union_mask is not None
                        else torch.ones((B, 1, H, W), device=vp.device, dtype=torch.float32)
                    )
                    abstention_loss = self._outside_mse_per_sample_mean(vp, v_ref, out_u)
                    if len(prepared_masks) == 1:
                        only_dom = next(iter(prepared_masks.keys()))
                        domain_abstention_losses[only_dom] = abstention_loss
                total = total + self.abstention_weight * abstention_loss

        return {
            "loss": total,
            "base_loss": base_loss,
            "grad_loss": grad_loss,
            "outside_anchor_loss": outside_anchor_loss,
            "abstention_loss": abstention_loss,
            "domain_abstention_losses": domain_abstention_losses,
            "outside_drift_l2": outside_drift_l2,
            "domain_losses": domain_losses,
            "domain_active_tokens": domain_active_tokens,
            "domain_loss_scales": domain_loss_scales,
        }


@torch.no_grad()
def compute_abstention_diagnostics(
    v_armed: torch.Tensor,
    v_bare: torch.Tensor,
    v_target: torch.Tensor,
    domain_masks: Optional[Dict[str, torch.Tensor]] = None,
    eps: float = 1e-6,
) -> Dict[str, object]:
    """Compute held-out abstention gate metrics: outside drift vs bare + inside-mask focal MSE."""
    va = v_armed.detach().float()
    vb = v_bare.detach().float().to(va.device)
    vt = v_target.detach().float().to(va.device)
    B, C, H, W = va.shape

    union_mask: Optional[torch.Tensor] = None
    inside_armed_mse: Dict[str, float] = {}
    inside_bare_mse: Dict[str, float] = {}
    inside_delta_mse: Dict[str, float] = {}

    if domain_masks:
        for dom, raw_m in domain_masks.items():
            m = raw_m.detach().float()
            if m.ndim == 3:
                m = m.unsqueeze(1)
            if m.shape[-2:] != (H, W):
                m = F.interpolate(m, size=(H, W), mode="area")
            m = m.to(va.device).clamp(0.0, 1.0)
            union_mask = m if union_mask is None else torch.maximum(union_mask, m)
            denom = float(m.sum().item()) * float(C)
            if denom > 0.0:
                am = float(((va - vt).pow(2) * m).sum().item() / (denom + eps))
                bm = float(((vb - vt).pow(2) * m).sum().item() / (denom + eps))
            else:
                am = bm = 0.0
            inside_armed_mse[dom] = am
            inside_bare_mse[dom] = bm
            inside_delta_mse[dom] = am - bm

    out_m = (
        (1.0 - union_mask).clamp(0.0, 1.0)
        if union_mask is not None
        else torch.ones((B, 1, H, W), device=va.device, dtype=torch.float32)
    )
    out_denom = float(out_m.sum().item()) * float(C)
    if out_denom > 0.0:
        out_mse = float(((va - vb).pow(2) * out_m).sum().item() / (out_denom + eps))
    else:
        out_mse = 0.0

    return {
        "outside_drift_mse": out_mse,
        "outside_drift_l2": math.sqrt(max(0.0, out_mse)),
        "global_armed_mse": float((va - vt).pow(2).mean().item()),
        "global_bare_mse": float((vb - vt).pow(2).mean().item()),
        "inside_armed_mse": inside_armed_mse,
        "inside_bare_mse": inside_bare_mse,
        "inside_delta_mse": inside_delta_mse,
    }


def compute_trunk_fingerprint(dit: nn.Module) -> str:
    """Deterministic blake2b-128 fingerprint of frozen trunk weights (excludes `mask_experts.*`)."""
    h = hashlib.blake2b(digest_size=16)
    items = []
    for name, p in dit.named_parameters():
        if name.startswith("mask_experts.") or name.startswith("causal_expansions."):
            continue
        items.append((name, p))
    items.sort(key=lambda kv: kv[0])
    for name, p in items:
        h.update(name.encode("utf-8"))
        arr = p.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
        h.update(arr)
    return h.hexdigest()


def save_mask_expert_bundle(
    dit: nn.Module,
    name: str,
    save_dir: str | Path,
) -> Path:
    """Save one snappable mask expert to a self-contained safetensors + config bundle."""
    from safetensors.torch import save_file

    if name not in dit.mask_experts:
        raise KeyError(f"Unknown mask expert: {name!r}")
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sd = {k: v.detach().cpu().contiguous() for k, v in dit.mask_experts[name].state_dict().items()}
    sha = hashlib.sha256()
    for k in sorted(sd.keys()):
        sha.update(k.encode("utf-8"))
        sha.update(sd[k].to(torch.float32).numpy().tobytes())
    content_sha256 = sha.hexdigest()
    trunk_fp = compute_trunk_fingerprint(dit)

    weights_path = out_dir / "expert_weights.safetensors"
    save_file(
        sd,
        str(weights_path),
        metadata={
            "format": "pt",
            "expert_name": str(name),
            "trunk_fingerprint": trunk_fp,
            "content_sha256": content_sha256,
        },
    )
    cfg = dit.mask_expert_configs[name].to_dict()
    cfg["trunk_fingerprint"] = trunk_fp
    cfg["content_sha256"] = content_sha256
    (out_dir / "expert_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return out_dir


def load_mask_expert_bundle(
    dit: nn.Module,
    bundle_dir: str | Path,
    name: Optional[str] = None,
    verify_trunk: bool = True,
    verify_sha256: bool = True,
) -> nn.ModuleDict:
    """Snap a saved mask-expert bundle directly onto a `UnifiedFlowDiT` instance.

    Refuses trunk fingerprint mismatches by default (`verify_trunk=True`) because
    experts are trunk-bound.
    """
    from safetensors.torch import load_file

    src_dir = Path(bundle_dir)
    raw_cfg = json.loads((src_dir / "expert_config.json").read_text(encoding="utf-8"))
    saved_fp = raw_cfg.pop("trunk_fingerprint", None)
    saved_sha = raw_cfg.pop("content_sha256", None)
    if verify_trunk and saved_fp is not None:
        cur_fp = compute_trunk_fingerprint(dit)
        if cur_fp != saved_fp:
            raise ValueError(
                f"Mask expert trunk fingerprint mismatch: bundle={saved_fp} vs model={cur_fp}"
            )
    sd = load_file(str(src_dir / "expert_weights.safetensors"))
    if verify_sha256 and saved_sha is not None:
        sha = hashlib.sha256()
        for k in sorted(sd.keys()):
            sha.update(k.encode("utf-8"))
            sha.update(sd[k].to(torch.float32).numpy().tobytes())
        if sha.hexdigest() != saved_sha:
            raise ValueError(
                f"Mask expert content_sha256 mismatch: expected={saved_sha} got={sha.hexdigest()}"
            )
    cfg = MaskExpertConfig.from_dict(raw_cfg)
    eff_name = name or cfg.name
    mod_map = dit.attach_mask_expert(
        name=eff_name,
        mask_domain=cfg.mask_domain,
        layer_indices=cfg.layer_indices,
        num_heads=cfg.num_heads,
        hidden_mult=cfg.hidden_mult,
        halo_min_tokens=cfg.halo_min_tokens,
        halo_radius=cfg.halo_radius,
        allow_unmasked=cfg.allow_unmasked,
        mask_mode=cfg.mask_mode,
        member_dropout=cfg.member_dropout,
        use_cond=(cfg.cond_dim is not None),
    )
    mod_map.load_state_dict(sd, strict=True)
    return mod_map


def partition_mask_expert_param_groups(
    dit: nn.Module,
    expert_names: Optional[Sequence[str]] = None,
    adam_lr: float = 2e-4,
    muon_lr: float = 6e-4,
    weight_decay: float = 0.0,
) -> Tuple[List[Dict[str, object]], Dict[str, List[str]]]:
    """Build `muon_adam_readout` parameter groups for snappable mask experts.

    Routes interior 2D matrices (`q_proj`, `k_proj`, `v_proj`, `cond_k_proj`,
    `cond_v_proj`, `ffn_w1`, `ffn_w2`) to Muon, and residual write-back (`out_proj`)
    plus 1D norms & `time_mod` to Adam with `weight_decay=0.0`.
    """
    names = list(dit.mask_experts.keys()) if expert_names is None else list(expert_names)
    muon_params, adam_params = [], []
    manifest: Dict[str, List[str]] = {"muon_2d": [], "adam_readout_aux": []}

    for ename in names:
        for pname, p in dit.mask_experts[ename].named_parameters():
            if not p.requires_grad:
                continue
            full_name = f"mask_experts.{ename}.{pname}"
            low = full_name.lower()
            is_readout = low.endswith(".out_proj.weight") or ".time_mod." in low
            is_no_muon = any(k in low for k in ("norm", "bias", "emb", "gate", "scale", "alpha"))
            if p.ndim == 2 and (not is_readout) and (not is_no_muon):
                muon_params.append(p)
                manifest["muon_2d"].append(full_name)
            else:
                adam_params.append(p)
                manifest["adam_readout_aux"].append(full_name)

    groups: List[Dict[str, object]] = []
    if muon_params:
        groups.append({
            "name": "mask_experts_muon_2d",
            "params": muon_params,
            "lr": float(muon_lr),
            "weight_decay": float(weight_decay),
            "muon": True,
        })
    if adam_params:
        groups.append({
            "name": "mask_experts_adam_readout_aux",
            "params": adam_params,
            "lr": float(adam_lr),
            "weight_decay": float(weight_decay),
            "muon": False,
        })
    return groups, manifest
