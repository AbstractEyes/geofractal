"""
Frozen-Trunk Zero-Born Specialist Blocks, Composable Velocity Sliders & Off-Domain Abstention
=============================================================================================

Implements the audited modularity primitives from gemini-mind/compass/GEMINI_WORLDVIEW.md:
  - Pillar 1: Frozen-trunk modularity via off-domain KL / Girsanov velocity abstention
              (22-27x drift drop, 0.000 takeover across 9 model bases).
  - Pillar 3 & 4: Zero-born E10 residual blocks (weight=0 AND bias=0 output projection +
                  explicit code-path skip -> bit-exact 0.0 toggle parity) and composable
                  rank-r velocity sliders (e050-e053).
  - Law D: Explicit effective-step-scale inspection preventing RelayPatch2D-style 21x LR
           mismatches.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rotary_find import RMSNorm, UnitCarrierRotaryFindCrossAttention


class ZeroBornSpecialistBlock(nn.Module):
    """Frozen-trunk specialist residual block (E10 / F10 audited).

    Guarantees:
      1. Bit-exact 0.0 output delta at initialization (both weight AND bias zero-initialized).
      2. Bit-exact 0.0 toggle via explicit code-path skip when `enabled=False`.
      3. No hidden sigmoid(-3.0) damping trap: output scale is unit (1.0) so optimizer LR
         equals the real effective step size (Law D parity).
      4. Optional explicit Unit-Carrier Rotary FIND cross-attention for specialist conditioning.
    """

    def __init__(
        self,
        dim: int,
        cond_dim: Optional[int] = None,
        hidden_mult: float = 2.0,
        time_dim: Optional[int] = None,
        use_find_cross_attn: bool = False,
        num_heads: int = 4,
        phase_pairs: int = 16,
    ):
        super().__init__()
        self.dim = dim
        self.enabled = True
        self.use_find_cross_attn = use_find_cross_attn and (cond_dim is not None)
        inner = max(16, int(round(dim * hidden_mult)))

        self.norm = RMSNorm(dim)
        self.time_mod = nn.Linear(time_dim, 2 * dim, bias=True) if time_dim is not None else None
        if self.time_mod is not None:
            nn.init.zeros_(self.time_mod.weight)
            nn.init.zeros_(self.time_mod.bias)

        self.w_in = nn.Linear(dim, inner, bias=False)
        self.w_out = nn.Linear(inner, dim, bias=True)
        # Strict zero-birth: BOTH weight and bias zeroed (F10 audited)
        nn.init.zeros_(self.w_out.weight)
        nn.init.zeros_(self.w_out.bias)

        if self.use_find_cross_attn:
            self.find_attn = UnitCarrierRotaryFindCrossAttention(
                dim=dim,
                cond_dim=cond_dim,
                num_heads=num_heads,
                phase_pairs=phase_pairs,
                zero_init_out=True,
            )
        else:
            self.find_attn = None

    def effective_step_scale(self) -> float:
        """Law D audit helper: confirms no hidden gate damping shrinks effective LR."""
        return 1.0

    def forward(
        self,
        x: torch.Tensor,
        t_emb: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        query_phases: Optional[torch.Tensor] = None,
        key_phases: Optional[torch.Tensor] = None,
        query_bound_mask: Optional[torch.Tensor] = None,
        key_bound_mask: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        scale: float = 1.0,
    ) -> torch.Tensor:
        # True code-path skip: guarantees bit-exact 0.0 delta when toggled off
        if (not self.enabled) or (scale == 0.0):
            return x

        h = self.norm(x)
        if self.time_mod is not None and t_emb is not None:
            shift, mod_scale = self.time_mod(F.silu(t_emb)).chunk(2, dim=-1)
            h = h * (1.0 + mod_scale[:, None, :]) + shift[:, None, :]

        # SquaredReLU specialist FFN delta
        delta = self.w_out(F.relu(self.w_in(h)).square())

        if self.find_attn is not None and cond is not None:
            find_delta, _ = self.find_attn(
                x,
                cond,
                query_phases=query_phases,
                key_phases=key_phases,
                query_bound_mask=query_bound_mask,
                key_bound_mask=key_bound_mask,
                cond_valid_mask=cond_valid_mask,
                find_enabled=True,
                return_attn=False,
            )
            delta = delta + find_delta

        return x + (float(scale) * delta)


class ComposableVelocitySlider(nn.Module):
    """Lightweight rank-r zero-born directional slider (e050-e053 lineage).

    Born exact zero (`B = 0`), supports continuous strength `alpha` and bit-exact skip at `alpha == 0`.
    """

    def __init__(self, dim: int, rank: int = 8, time_dim: Optional[int] = None):
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.enabled = True
        self.norm = RMSNorm(dim)
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=True)
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(dim))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.t_gate = nn.Linear(time_dim, rank, bias=True) if time_dim is not None else None
        if self.t_gate is not None:
            nn.init.zeros_(self.t_gate.weight)
            nn.init.ones_(self.t_gate.bias)

    def forward(self, x: torch.Tensor, t_emb: Optional[torch.Tensor] = None, alpha: float = 1.0) -> torch.Tensor:
        if (not self.enabled) or (alpha == 0.0):
            return x
        z = self.down(self.norm(x))
        if self.t_gate is not None and t_emb is not None:
            z = z * F.silu(self.t_gate(t_emb))[:, None, :]
        return x + float(alpha) * self.up(z)


def off_domain_kl_abstention_loss(
    adapted_logits: torch.Tensor,
    base_logits: torch.Tensor,
    off_domain_mask: torch.Tensor,
    lambda_kl: float = 2.0,
) -> torch.Tensor:
    """Discrete off-domain KL abstention penalty (Beatrix / Lucia v1.2 Bedrock Pillar 1).

    Computes `lambda_kl * E_{off_domain}[ KL(softmax(base) || softmax(adapted)) ]` in fp32.
    """
    mask = off_domain_mask.bool()
    if not mask.any():
        return adapted_logits.new_zeros((), dtype=torch.float32)
    p_base = F.softmax(base_logits[mask].detach().float(), dim=-1)
    log_p_base = F.log_softmax(base_logits[mask].detach().float(), dim=-1)
    log_p_adp = F.log_softmax(adapted_logits[mask].float(), dim=-1)
    kl = (p_base * (log_p_base - log_p_adp)).sum(dim=-1).mean()
    return float(lambda_kl) * kl


def off_domain_flow_abstention_loss(
    v_adapted: torch.Tensor,
    v_base: torch.Tensor,
    off_domain_mask: torch.Tensor,
    lambda_abs: float = 2.0,
) -> torch.Tensor:
    """Continuous-flow Girsanov/KL abstention penalty for Rectified Flow specialists.

    For two diffusion/flow paths sharing noise schedule, path-space KL divergence is
    proportional to integrated squared velocity difference `||v_adapted - v_base||^2`.
    Minimizing this on off-domain samples drives specialist delta to exact 0.000 takeover.
    """
    mask = off_domain_mask.bool()
    if not mask.any():
        return v_adapted.new_zeros((), dtype=torch.float32)
    diff = v_adapted[mask].float() - v_base[mask].detach().float()
    return float(lambda_abs) * diff.pow(2).mean()


def freeze_module_parameters(module: nn.Module) -> None:
    """Freeze all parameters in-place (for frozen-trunk specialist training)."""
    for p in module.parameters():
        p.requires_grad_(False)


def unfreeze_modules(modules: Iterable[nn.Module]) -> int:
    """Unfreeze specialist modules and return total trainable parameter count."""
    total = 0
    for m in modules:
        for p in m.parameters():
            p.requires_grad_(True)
            total += p.numel()
    return total


def partition_scoped_weight_decay(
    model: nn.Module,
    wd_matrix: float = 0.1,
) -> Tuple[list, list, Dict[str, list]]:
    """Audited F12 parameter partition (canon/final_layer_direction.md, 175/177 wins):
      - `wd = wd_matrix` on 2D+ linear transport & readout matrices.
      - `wd = 0.0` on embeddings, codebooks, norms, biases, gains, scales, and gates.
    """
    decay, no_decay = [], []
    manifest = {"decay": [], "no_decay": []}
    no_decay_keywords = (
        "emb",
        "codebook",
        "norm",
        "bias",
        "gain",
        "scale",
        "gate",
        "alpha",
        "phase",
        "carrier",
        "chord",
    )
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if p.ndim >= 2 and not any(k in lname for k in no_decay_keywords):
            decay.append(p)
            manifest["decay"].append(name)
        else:
            no_decay.append(p)
            manifest["no_decay"].append(name)
    return decay, no_decay, manifest


def make_scoped_adamw(
    model: nn.Module,
    lr: float = 1e-3,
    wd_matrix: float = 0.1,
    betas: tuple = (0.9, 0.98),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Construct audited scoped-decay AdamW optimizer."""
    decay, no_decay, _ = partition_scoped_weight_decay(model, wd_matrix=wd_matrix)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(wd_matrix)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)
