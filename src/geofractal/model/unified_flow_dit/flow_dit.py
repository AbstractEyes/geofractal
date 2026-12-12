"""
Unified Rectified Flow DiT (`Lia` Lineage) + Explicit Unit-Carrier Rotary FIND + KL-Abstention + pHEMA
======================================================================================================

Unifies the six bedrock pillars that survived our 2026-12-11 forensic audit and M007 verification:
  1. Uniform deep Rectified Flow DiT (Lia lineage — no multi-tower Agatha drift) with linear
     x0 structural supervision and front-loaded Euler ODE sampling.
  2. Commuting 2D axial rotary embeddings (ScaledRoPE NTK x4 default; pluggable for C001 winner)
     with mandatory QK-norm + strict fp32 attention logits (immune to bf16 S-1801 blowups) and
     optional hybrid Fused Unit-Sphere Chordal Differential layers.
  3. Explicit Unit-Carrier Cross-Attention Rotary FIND Bus + Token-Level Payload Reader
     (M007-verified: zero self-twin collisions, zero token-class tilt, direct per-patch write-in).
  4. Frozen-trunk modularity via zero-born specialist blocks (E10, weight+bias zero-init + exact
     0.0 code-path skip), composable velocity sliders, and off-domain flow-KL abstention.
  5. Post-Hoc Power-Function EMA (pHEMA, g=8) eliminating last-weights evaluation jitter (39x
     FID std reduction) and audited Scoped Matrix AdamW (175/177 wins over blanket wd=0).
"""

from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kl_specialist import (
    ComposableVelocitySlider,
    ZeroBornSpecialistBlock,
    freeze_module_parameters,
    make_scoped_adamw,
    off_domain_flow_abstention_loss,
    unfreeze_modules,
)
from .lucia_scene import (
    LuciaSceneDocumentEncoder,
    LuciaSceneDocumentEncoderConfig,
    LuciaSceneEncoding,
    ZeroBornSceneConditioningBlock,
)
from .rotary_find import (
    Axial2DRotaryEmbedding,
    PhaseKeyBank,
    RMSNorm,
    UnitCarrierRotaryFindCrossAttention,
)


@dataclass
class UnifiedFlowDiTConfig:
    """Configuration for UnifiedFlowDiT."""

    patch_dim: int = 16
    hidden_dim: int = 256
    cond_dim: int = 256
    num_layers: int = 6
    num_heads: int = 4
    mlp_ratio: float = 4.0
    rotary_kind: str = "golden_irrational"  # C001 Stage 1 undefeated winner (0.952 +- 0.002 REL 1024 w/ hybrid chordal); also supports 'scaled_ntk4'
    rotary_theta: float = 10000.0
    layer_modes: Optional[Tuple[str, ...]] = None  # default: alternating ('chordal', 'softmax', ...) per C001 Stage 1
    find_layers: Tuple[int, ...] = (1, 3, 5)
    phase_pairs: int = 16
    init_find_gain: float = 12.0
    time_dim: Optional[int] = None

    def resolved_layer_modes(self) -> Tuple[str, ...]:
        if self.layer_modes is None:
            # C001 Stage 1 winner: alternating Unit-Sphere Chordal + QK-Norm Softmax (0.932 +- 0.003 REL 1024)
            return tuple("chordal" if (i % 2 == 0 and self.num_layers > 1) else "softmax" for i in range(self.num_layers))
        if len(self.layer_modes) != self.num_layers:
            raise ValueError(f"layer_modes len ({len(self.layer_modes)}) != num_layers ({self.num_layers})")
        for m in self.layer_modes:
            if m not in ("softmax", "chordal"):
                raise ValueError(f"Unsupported layer mode: {m!r}")
        return tuple(self.layer_modes)


class TimestepEmbedder(nn.Module):
    """Sinusoidal continuous timestep t in [0, 1] -> MLP embedding."""

    def __init__(self, hidden_dim: int, freq_dim: int = 128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float()[:, None] * 1000.0 * freqs[None, :]
        emb = torch.cat((args.cos(), args.sin()), dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class FlowDiTBlock(nn.Module):
    """Uniform adaLN-Zero Rectified Flow DiT block with 2D axial RoPE, QK-norm, and optional FIND cross-attn."""

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        time_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        mode: str = "softmax",
        use_find_cross_attn: bool = False,
        phase_pairs: int = 16,
        init_find_gain: float = 12.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.mode = mode
        self.use_find_cross_attn = use_find_cross_attn

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        if mode == "chordal":
            self.chord_alpha = nn.Parameter(torch.ones(1, num_heads, 1, 1))

        self.find_attn = (
            UnitCarrierRotaryFindCrossAttention(
                dim=dim,
                cond_dim=cond_dim,
                num_heads=num_heads,
                phase_pairs=phase_pairs,
                init_find_gain=init_find_gain,
                zero_init_out=False,
            )
            if use_find_cross_attn
            else None
        )

        self.norm2 = RMSNorm(dim)
        hidden = int(round(dim * mlp_ratio))
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

        # adaLN-Zero: (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.ada_ln = nn.Linear(time_dim, 6 * dim, bias=True)
        nn.init.zeros_(self.ada_ln.weight)
        nn.init.zeros_(self.ada_ln.bias)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        axial_rope: Axial2DRotaryEmbedding,
        height: int,
        width: int,
        cond: Optional[torch.Tensor] = None,
        query_phases: Optional[torch.Tensor] = None,
        key_phases: Optional[torch.Tensor] = None,
        query_bound_mask: Optional[torch.Tensor] = None,
        key_bound_mask: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        find_enabled: bool = True,
        return_find_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, N, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_ln(F.silu(t_emb)).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        qkv = self.qkv(h).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        q, k = axial_rope(q, k, height, width)

        # Strict fp32 SDPA for stability (prevents S-1801 bf16 overflow)
        if self.mode == "chordal":
            v_hat = F.normalize(v.float(), dim=-1, eps=1e-6)
            u_bar = F.scaled_dot_product_attention(q.float(), k.float(), v_hat, is_causal=False)
            attn_out = (u_bar - self.chord_alpha.float() * v_hat).to(x.dtype)
        else:
            attn_out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=False).to(x.dtype)

        attn_out = self.proj(attn_out.transpose(1, 2).reshape(B, N, D))
        x = x + gate_msa[:, None, :] * attn_out

        find_attn_weights = None
        if self.find_attn is not None and cond is not None:
            find_out, find_attn_weights = self.find_attn(
                x,
                cond,
                query_phases=query_phases,
                key_phases=key_phases,
                query_bound_mask=query_bound_mask,
                key_bound_mask=key_bound_mask,
                cond_valid_mask=cond_valid_mask,
                find_enabled=find_enabled,
                return_attn=return_find_attn,
            )
            x = x + find_out

        h2 = self.norm2(x) * (1.0 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        mlp_out = self.w2(F.relu(self.w1(h2)).square())
        x = x + gate_mlp[:, None, :] * mlp_out
        return x, find_attn_weights


class UnifiedFlowDiT(nn.Module):
    """Uniform Deep Rectified Flow DiT with Unit-Carrier Rotary FIND & Zero-Born KL Specialists."""

    def __init__(self, config: UnifiedFlowDiTConfig):
        super().__init__()
        self.config = config
        time_dim = config.time_dim or config.hidden_dim
        self.time_dim = time_dim

        self.patch_in = nn.Linear(config.patch_dim, config.hidden_dim, bias=True)
        self.time_embed = TimestepEmbedder(time_dim)
        self.axial_rope = Axial2DRotaryEmbedding(
            head_dim=config.hidden_dim // config.num_heads,
            kind=config.rotary_kind,
            theta=config.rotary_theta,
        )

        modes = config.resolved_layer_modes()
        find_set = set(config.find_layers)
        self.blocks = nn.ModuleList(
            [
                FlowDiTBlock(
                    dim=config.hidden_dim,
                    cond_dim=config.cond_dim,
                    time_dim=time_dim,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    mode=modes[i],
                    use_find_cross_attn=(i in find_set),
                    phase_pairs=config.phase_pairs,
                    init_find_gain=config.init_find_gain,
                )
                for i in range(config.num_layers)
            ]
        )

        self.final_norm = RMSNorm(config.hidden_dim)
        self.final_ada = nn.Linear(time_dim, 2 * config.hidden_dim, bias=True)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        self.patch_out = nn.Linear(config.hidden_dim, config.patch_dim, bias=True)
        nn.init.zeros_(self.patch_out.weight)
        nn.init.zeros_(self.patch_out.bias)

        # Modular zero-born attachments keyed by specialist name -> ModuleDict[str(layer_idx)]
        self.specialists = nn.ModuleDict()
        self.specialist_scales: Dict[str, float] = {}
        self.sliders = nn.ModuleDict()
        self.slider_alphas: Dict[str, float] = {}
        # Secondary structured scene conditioning (Lucia Scene Document stream — zero-born, 0.0 skip)
        self.scene_conditioners = nn.ModuleDict()
        self.scene_scale: float = 1.0
        self.scene_dim: Optional[int] = None
        self.scene_encoder: Optional[LuciaSceneDocumentEncoder] = None

    def attach_specialist(
        self,
        name: str,
        layer_indices: Optional[Sequence[int]] = None,
        hidden_mult: float = 2.0,
        use_find_cross_attn: bool = False,
    ) -> nn.ModuleDict:
        """Attach a zero-born specialist across chosen trunk depths (0.0 exact delta at birth)."""
        if name in self.specialists:
            raise ValueError(f"Specialist {name!r} already attached")
        indices = list(range(self.config.num_layers)) if layer_indices is None else list(layer_indices)
        mod_map = nn.ModuleDict()
        for idx in indices:
            if not (0 <= idx < self.config.num_layers):
                raise ValueError(f"Layer index {idx} out of range [0, {self.config.num_layers})")
            mod_map[str(idx)] = ZeroBornSpecialistBlock(
                dim=self.config.hidden_dim,
                cond_dim=self.config.cond_dim,
                hidden_mult=hidden_mult,
                time_dim=self.time_dim,
                use_find_cross_attn=use_find_cross_attn,
                num_heads=self.config.num_heads,
                phase_pairs=self.config.phase_pairs,
            )
        mod_map.to(device=self.patch_in.weight.device, dtype=self.patch_in.weight.dtype)
        self.specialists[name] = mod_map
        self.specialist_scales[name] = 1.0
        return mod_map

    def attach_velocity_slider(
        self,
        name: str,
        layer_indices: Optional[Sequence[int]] = None,
        rank: int = 8,
    ) -> nn.ModuleDict:
        """Attach a composable rank-r zero-born velocity slider (0.0 exact delta at birth)."""
        if name in self.sliders:
            raise ValueError(f"Slider {name!r} already attached")
        indices = list(range(self.config.num_layers)) if layer_indices is None else list(layer_indices)
        mod_map = nn.ModuleDict()
        for idx in indices:
            mod_map[str(idx)] = ComposableVelocitySlider(
                dim=self.config.hidden_dim, rank=rank, time_dim=self.time_dim
            )
        mod_map.to(device=self.patch_in.weight.device, dtype=self.patch_in.weight.dtype)
        self.sliders[name] = mod_map
        self.slider_alphas[name] = 1.0
        return mod_map

    def attach_scene_conditioner(
        self,
        scene_dim: int,
        layer_indices: Optional[Sequence[int]] = None,
        num_heads: Optional[int] = None,
    ) -> nn.ModuleDict:
        """Attach zero-born secondary scene conditioning blocks (0.0 exact delta at birth)."""
        indices = list(self.config.find_layers) if layer_indices is None else list(layer_indices)
        nh = int(num_heads or self.config.num_heads)
        self.scene_conditioners = nn.ModuleDict()
        for idx in indices:
            if not (0 <= idx < self.config.num_layers):
                raise ValueError(f"Layer index {idx} out of range [0, {self.config.num_layers})")
            self.scene_conditioners[str(idx)] = ZeroBornSceneConditioningBlock(
                dim=self.config.hidden_dim,
                scene_dim=int(scene_dim),
                num_heads=nh,
                time_dim=self.time_dim,
            )
        self.scene_conditioners.to(device=self.patch_in.weight.device, dtype=self.patch_in.weight.dtype)
        self.scene_dim = int(scene_dim)
        self.scene_scale = 1.0
        return self.scene_conditioners

    def attach_scene_encoder(
        self,
        config: Optional[LuciaSceneDocumentEncoderConfig] = None,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> LuciaSceneDocumentEncoder:
        """Attach a compact bidirectional `LuciaSceneDocumentEncoder` + zero-born conditioners."""
        cfg = config or LuciaSceneDocumentEncoderConfig(
            input_dim=self.config.cond_dim,
            scene_dim=self.config.hidden_dim,
            num_heads=self.config.num_heads,
        )
        enc = LuciaSceneDocumentEncoder(cfg).to(
            device=self.patch_in.weight.device, dtype=self.patch_in.weight.dtype
        )
        self.scene_encoder = enc
        if len(self.scene_conditioners) == 0 or self.scene_dim != cfg.scene_dim:
            self.attach_scene_conditioner(scene_dim=cfg.scene_dim, layer_indices=layer_indices)
        return enc

    def encode_scene_bundle(
        self,
        section_embs: torch.Tensor,
        role_ids: torch.Tensor,
        facet_ids: torch.Tensor,
        prov_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        facet_scales: Optional[torch.Tensor] = None,
        facet_only_mask: Optional[torch.Tensor] = None,
    ) -> LuciaSceneEncoding:
        """Run the attached `LuciaSceneDocumentEncoder` over a structured section tensor bundle."""
        if self.scene_encoder is None:
            raise RuntimeError("No scene_encoder attached; call attach_scene_encoder() first.")
        return self.scene_encoder(
            section_embs=section_embs,
            role_ids=role_ids,
            facet_ids=facet_ids,
            prov_ids=prov_ids,
            valid_mask=valid_mask,
            facet_scales=facet_scales,
            facet_only_mask=facet_only_mask,
        )

    def freeze_trunk(self) -> None:
        """Freeze base trunk weights while keeping attached specialists/sliders/scene modules trainable."""
        trunk_modules = [
            self.patch_in,
            self.time_embed,
            self.blocks,
            self.final_norm,
            self.final_ada,
            self.patch_out,
        ]
        for m in trunk_modules:
            freeze_module_parameters(m)

    def unfreeze_specialist(self, name: str) -> int:
        return unfreeze_modules([self.specialists[name]])

    def unfreeze_scene_conditioning(self) -> int:
        mods: List[nn.Module] = [self.scene_conditioners]
        if self.scene_encoder is not None:
            mods.append(self.scene_encoder)
        return unfreeze_modules(mods)

    def set_specialist_scale(self, name: str, scale: float) -> None:
        if name not in self.specialists:
            raise KeyError(f"Unknown specialist: {name!r}")
        self.specialist_scales[name] = float(scale)

    def set_slider_alpha(self, name: str, alpha: float) -> None:
        if name not in self.sliders:
            raise KeyError(f"Unknown slider: {name!r}")
        self.slider_alphas[name] = float(alpha)

    def set_scene_scale(self, scale: float) -> None:
        """Dial secondary Lucia scene conditioning strength (0.0 activates bit-exact code-path skip)."""
        self.scene_scale = float(scale)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        height: int,
        width: int,
        cond: Optional[torch.Tensor] = None,
        query_phases: Optional[torch.Tensor] = None,
        key_phases: Optional[torch.Tensor] = None,
        query_bound_mask: Optional[torch.Tensor] = None,
        key_bound_mask: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        find_enabled: bool = True,
        active_specialists: Optional[Sequence[str]] = None,
        active_sliders: Optional[Sequence[str]] = None,
        return_find_attns: bool = False,
        scene_cond: Optional[torch.Tensor] = None,
        scene_valid_mask: Optional[torch.Tensor] = None,
        scene_global: Optional[torch.Tensor] = None,
        scene_scale: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        """Predict Rectified Flow velocity v(x_t, t) with shape (B, H*W, patch_dim)."""
        if x_t.shape[1] != height * width:
            raise ValueError(f"x_t tokens ({x_t.shape[1]}) != height*width ({height * width})")

        h = self.patch_in(x_t)
        t_emb = self.time_embed(t)

        spec_names = list(self.specialists.keys()) if active_specialists is None else list(active_specialists)
        slider_names = list(self.sliders.keys()) if active_sliders is None else list(active_sliders)
        eff_scene_scale = self.scene_scale if scene_scale is None else float(scene_scale)
        use_scene = (scene_cond is not None) and (eff_scene_scale != 0.0) and (len(self.scene_conditioners) > 0)

        find_attns: Dict[int, torch.Tensor] = {}
        for idx, blk in enumerate(self.blocks):
            h, fa = blk(
                h,
                t_emb,
                self.axial_rope,
                height,
                width,
                cond=cond,
                query_phases=query_phases,
                key_phases=key_phases,
                query_bound_mask=query_bound_mask,
                key_bound_mask=key_bound_mask,
                cond_valid_mask=cond_valid_mask,
                find_enabled=find_enabled,
                return_find_attn=return_find_attns,
            )
            if fa is not None:
                find_attns[idx] = fa

            sidx = str(idx)
            if use_scene and sidx in self.scene_conditioners:
                h = self.scene_conditioners[sidx](
                    h,
                    scene_cond=scene_cond,
                    scene_valid_mask=scene_valid_mask,
                    scene_global=scene_global,
                    t_emb=t_emb,
                    scale=eff_scene_scale,
                )
            for sname in spec_names:
                scale = self.specialist_scales.get(sname, 1.0)
                if scale != 0.0 and sidx in self.specialists[sname]:
                    h = self.specialists[sname][sidx](
                        h,
                        t_emb=t_emb,
                        cond=cond,
                        query_phases=query_phases,
                        key_phases=key_phases,
                        query_bound_mask=query_bound_mask,
                        key_bound_mask=key_bound_mask,
                        cond_valid_mask=cond_valid_mask,
                        scale=scale,
                    )
            for lname in slider_names:
                alpha = self.slider_alphas.get(lname, 1.0)
                if alpha != 0.0 and sidx in self.sliders[lname]:
                    h = self.sliders[lname][sidx](h, t_emb=t_emb, alpha=alpha)

        shift_f, scale_f = self.final_ada(F.silu(t_emb)).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]
        v_pred = self.patch_out(h)
        return v_pred, find_attns

    def rectified_flow_loss(
        self,
        x0: torch.Tensor,
        height: int,
        width: int,
        cond: Optional[torch.Tensor] = None,
        query_phases: Optional[torch.Tensor] = None,
        key_phases: Optional[torch.Tensor] = None,
        query_bound_mask: Optional[torch.Tensor] = None,
        key_bound_mask: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        x0_weight: float = 0.25,
        find_enabled: bool = True,
        active_specialists: Optional[Sequence[str]] = None,
        t: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        t_sampling: str = "uniform",
        scene_cond: Optional[torch.Tensor] = None,
        scene_valid_mask: Optional[torch.Tensor] = None,
        scene_global: Optional[torch.Tensor] = None,
        scene_scale: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Rectified Flow velocity MSE + optional linear x0 structural supervision (exp013)."""
        B = x0.shape[0]
        if t is None:
            if t_sampling == "logit_normal":
                t = torch.sigmoid(torch.randn(B, device=x0.device, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3)
            else:
                t = torch.rand(B, device=x0.device, dtype=torch.float32).clamp(1e-3, 1.0 - 1e-3)
        if noise is None:
            noise = torch.randn_like(x0)

        t_view = t[:, None, None].to(x0.dtype)
        x_t = (1.0 - t_view) * x0 + t_view * noise
        v_target = noise - x0

        v_pred, _ = self.forward(
            x_t,
            t,
            height,
            width,
            cond=cond,
            query_phases=query_phases,
            key_phases=key_phases,
            query_bound_mask=query_bound_mask,
            key_bound_mask=key_bound_mask,
            cond_valid_mask=cond_valid_mask,
            find_enabled=find_enabled,
            active_specialists=active_specialists,
            scene_cond=scene_cond,
            scene_valid_mask=scene_valid_mask,
            scene_global=scene_global,
            scene_scale=scene_scale,
        )
        v_loss = F.mse_loss(v_pred.float(), v_target.float())
        x0_pred = x_t.float() - t[:, None, None].float() * v_pred.float()
        x0_loss = F.mse_loss(x0_pred, x0.float())
        total = v_loss + float(x0_weight) * x0_loss
        return {
            "loss": total,
            "v_loss": v_loss,
            "x0_loss": x0_loss,
            "v_pred": v_pred,
            "x_t": x_t,
            "t": t,
        }

    @torch.no_grad()
    def cfg_sample(
        self,
        noise: torch.Tensor,
        height: int,
        width: int,
        steps: int = 25,
        power: float = 1.0,
        method: str = "midpoint",
        cfg_scale: float = 1.0,
        cond: Optional[torch.Tensor] = None,
        uncond: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        uncond_valid_mask: Optional[torch.Tensor] = None,
        query_phases: Optional[torch.Tensor] = None,
        key_phases: Optional[torch.Tensor] = None,
        query_bound_mask: Optional[torch.Tensor] = None,
        key_bound_mask: Optional[torch.Tensor] = None,
        find_enabled: bool = True,
        active_specialists: Optional[Sequence[str]] = None,
        scene_cond: Optional[torch.Tensor] = None,
        scene_valid_mask: Optional[torch.Tensor] = None,
        scene_global: Optional[torch.Tensor] = None,
        scene_scale: Optional[float] = None,
        uncond_scene_cond: Optional[torch.Tensor] = None,
        uncond_scene_valid_mask: Optional[torch.Tensor] = None,
        uncond_scene_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Rectified Flow ODE sampler supporting Euler and 2nd-order Midpoint (Lia parity) + dual CFG."""
        x = noise.float().clone()
        B = x.shape[0]
        use_cfg = (float(cfg_scale) != 1.0) and (cond is not None) and (uncond is not None)

        def _vel(x_in: torch.Tensor, t_scalar: float) -> torch.Tensor:
            tb = torch.full((B,), t_scalar, device=x.device, dtype=torch.float32)
            v_c, _ = self.forward(
                x_in.to(noise.dtype),
                tb,
                height,
                width,
                cond=cond,
                query_phases=query_phases,
                key_phases=key_phases,
                query_bound_mask=query_bound_mask,
                key_bound_mask=key_bound_mask,
                cond_valid_mask=cond_valid_mask,
                find_enabled=find_enabled,
                active_specialists=active_specialists,
                scene_cond=scene_cond,
                scene_valid_mask=scene_valid_mask,
                scene_global=scene_global,
                scene_scale=scene_scale,
            )
            if not use_cfg:
                return v_c.float()
            v_u, _ = self.forward(
                x_in.to(noise.dtype),
                tb,
                height,
                width,
                cond=uncond,
                query_phases=None,
                key_phases=None,
                query_bound_mask=None,
                key_bound_mask=None,
                cond_valid_mask=uncond_valid_mask,
                find_enabled=False,
                active_specialists=active_specialists,
                scene_cond=uncond_scene_cond,
                scene_valid_mask=uncond_scene_valid_mask,
                scene_global=uncond_scene_global,
                scene_scale=scene_scale if uncond_scene_cond is not None else 0.0,
            )
            return v_u.float() + float(cfg_scale) * (v_c.float() - v_u.float())

        u = torch.linspace(0.0, 1.0, steps + 1, device=x.device, dtype=torch.float32)
        ts = 1.0 - (u ** float(power))  # t=1 (noise) -> t=0 (data)
        for k in range(steps):
            t0 = float(ts[k])
            t1 = float(ts[k + 1])
            dt = t1 - t0  # negative
            v0 = _vel(x, t0)
            if method == "midpoint":
                x_mid = x + 0.5 * dt * v0
                v_mid = _vel(x_mid, 0.5 * (t0 + t1))
                x = x + dt * v_mid
            else:
                x = x + dt * v0
        return x.to(noise.dtype)

    @torch.no_grad()
    def front_loaded_euler_sample(
        self,
        noise: torch.Tensor,
        height: int,
        width: int,
        steps: int = 20,
        power: float = 1.5,
        cond: Optional[torch.Tensor] = None,
        query_phases: Optional[torch.Tensor] = None,
        key_phases: Optional[torch.Tensor] = None,
        query_bound_mask: Optional[torch.Tensor] = None,
        key_bound_mask: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        find_enabled: bool = True,
        active_specialists: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        """Front-loaded Euler ODE sampler from t=1 (noise) -> t=0 (data)."""
        return self.cfg_sample(
            noise=noise,
            height=height,
            width=width,
            steps=steps,
            power=power,
            method="euler",
            cfg_scale=1.0,
            cond=cond,
            cond_valid_mask=cond_valid_mask,
            query_phases=query_phases,
            key_phases=key_phases,
            query_bound_mask=query_bound_mask,
            key_bound_mask=key_bound_mask,
            find_enabled=find_enabled,
            active_specialists=active_specialists,
        )


class PostHocEMA:
    """Power-Function Post-Hoc EMA (pHEMA, EDM2 / Bedrock Pillar 3: 39x FID std reduction).

    Tracks one or more power-law EMA shadows (`gamma` exponents, default `(4.0, 8.0, 16.0)`)
    with step-dependent decay `beta(n) = (1 - 1 / n)^(gamma + 1)` so early transient weights
    decay cleanly without fixed-beta bias, and allows post-hoc evaluation at any gamma.
    """

    def __init__(self, model: nn.Module, gammas: Sequence[float] = (4.0, 8.0, 16.0)):
        self.gammas = tuple(float(g) for g in gammas)
        self.step = 0
        self.shadows: Dict[float, Dict[str, torch.Tensor]] = {
            g: {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()}
            for g in self.gammas
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        sd = model.state_dict()
        for g in self.gammas:
            beta = 0.0 if self.step <= 1 else (1.0 - 1.0 / float(self.step)) ** (g + 1.0)
            shadow = self.shadows[g]
            for k, v in sd.items():
                if k in shadow:
                    shadow[k].mul_(beta).add_(v.detach().float(), alpha=(1.0 - beta))

    @contextmanager
    def apply_shadow(self, model: nn.Module, gamma: float = 8.0):
        """Temporarily swap the pHEMA shadow for `gamma` into `model` for clean evaluation."""
        if gamma not in self.shadows:
            raise KeyError(f"Gamma {gamma} not tracked; available: {self.gammas}")
        backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadows[gamma]}
        with torch.no_grad():
            sd = model.state_dict()
            for k, sh in self.shadows[gamma].items():
                sd[k].copy_(sh.to(sd[k].dtype))
        try:
            yield model
        finally:
            with torch.no_grad():
                sd = model.state_dict()
                for k, orig in backup.items():
                    sd[k].copy_(orig)
