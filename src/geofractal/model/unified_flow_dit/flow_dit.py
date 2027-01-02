"""
Unified Rectified Flow DiT + Explicit Unit-Carrier Rotary FIND + KL-Abstention + pHEMA
======================================================================================

Unifies modular geometric diffusion primitives in a uniform Rectified Flow DiT:
  1. Uniform deep Rectified Flow DiT with linear x0 weighting and front-loaded Euler / Midpoint
     ODE sampling.
  2. Commuting 2D axial rotary embeddings with QK-norm + strict fp32 or normalized bf16 SDPA
     and optional alternating Fused Unit-Sphere Chordal Differential attention layers.
  3. Explicit Unit-Carrier Cross-Attention Rotary FIND Bus + Token-Level Payload Reader
     (disjoint Q/K streams with direct per-patch residual write-in).
  4. Frozen-trunk modularity via zero-born specialist blocks (weight+bias zero-init + exact
     0.0 code-path skip), composable velocity sliders, and off-domain flow-KL abstention.
  5. Post-Hoc Power-Function EMA (pHEMA, g=4/8/16) and Scoped Matrix AdamW.
"""

from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .kl_specialist import (
    ComposableVelocitySlider,
    ZeroBornSpecialistBlock,
    freeze_module_parameters,
    make_scoped_adamw,
    off_domain_flow_abstention_loss,
    unfreeze_modules,
)
from .imprint_3d import (
    CoreImprint3DConfig,
    CoreImprint3DEncoder,
    CoreSubPredictor3DHead,
    Imprint3DInjector,
    LoosenessEmbedder,
    looseness_sigma_gate,
)
from .lucia_scene import (
    LuciaSceneDocumentEncoder,
    LuciaSceneDocumentEncoderConfig,
    LuciaSceneEncoding,
    ZeroBornSceneConditioningBlock,
)
from .causal_relational_expansion import (
    CausalRelationalExpansionConfig,
    CausalRelationalMultirotaryExpansion,
)
from .mask_experts import (
    AddressServedMaskExpertBlock,
    MaskExpertConfig,
    SimplexMaskAddressBank,
    apply_mask_control_mode,
    downsample_pixel_mask_to_tokens,
    expand_tiny_mask_halo,
)
from .rotary_find import (
    Axial2DRotaryEmbedding,
    PhaseKeyBank,
    RMSNorm,
    UnitCarrierRotaryFindCrossAttention,
    fp32_guard,
)
from .scene_blob_bridge import (
    SceneBlobBridgeConfig,
    ZeroBornSceneBlobBridge,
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
    rotary_kind: str = "golden_irrational"  # geometric span + golden-ratio Weyl offset; also supports 'scaled_ntk4'
    rotary_theta: float = 10000.0
    layer_modes: Optional[Tuple[str, ...]] = None  # default: alternating ('chordal', 'softmax', ...)
    find_layers: Tuple[int, ...] = (1, 3, 5)
    phase_pairs: int = 16
    init_find_gain: float = 12.0
    time_dim: Optional[int] = None
    fast_sdpa: bool = False  # bf16 FlashAttention-2 SDPA on CUDA (safe under RMSNorm QK-norm; 3-4x faster at N>=1024)
    flow_shift: float = 1.0  # SD3/FLUX/Anima resolution SNR shift: t' = s*t / (1 + (s-1)*t)

    def resolved_layer_modes(self) -> Tuple[str, ...]:
        if self.layer_modes is None:
            # Default: alternating Unit-Sphere Chordal + QK-Norm Softmax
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
        with fp32_guard(t.device):
            freqs = torch.exp(
                -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
            )
            args = t.float()[:, None] * 1000.0 * freqs[None, :]
            emb = torch.cat((args.cos(), args.sin()), dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class _AnimaBridgeLayer(nn.Module):
    """Single pre-norm bidirectional self-attention + squared-ReLU MLP block for AnimaCondBridge."""

    def __init__(self, dim: int, num_heads: int = 12, mlp_ratio: float = 2.0, fast_sdpa: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.fast_sdpa = bool(fast_sdpa)
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        hid = int(round(dim * mlp_ratio))
        self.w1 = nn.Linear(dim, hid, bias=False)
        self.w2 = nn.Linear(hid, dim, bias=False)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        attn_mask = None
        if valid_mask is not None:
            safe_mask = valid_mask.bool()
            all_pad = ~safe_mask.any(dim=-1, keepdim=True)
            safe_mask = torch.where(all_pad, torch.ones_like(safe_mask), safe_mask)
            attn_mask = safe_mask[:, None, None, :]
        if self.fast_sdpa and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            out = F.scaled_dot_product_attention(
                q.to(x.dtype), k.to(x.dtype), v.to(x.dtype), attn_mask=attn_mask, is_causal=False
            )
        else:
            with fp32_guard(x.device):
                out = F.scaled_dot_product_attention(
                    q.float(), k.float(), v.float(), attn_mask=attn_mask, is_causal=False
                ).to(x.dtype)
        x = x + self.proj(out.transpose(1, 2).reshape(B, L, D))
        x = x + self.w2(F.relu(self.w1(self.norm2(x))).square())
        return x


class _ZeroBornSceneSolidifier(nn.Module):
    """Zero-born Pentachoron scene-to-VLM cross-attention & global scene gate inside AnimaCondBridge.

    Solidifies primary VLM conditioning tokens directly with Lucia's 5-facet Pentachoron Scene Frame
    (`ENTITY / LAYOUT / OPTICS / AFFECT / VERIFY`) + structured scene sections so every DiT layer
    receives scene-solidified, 100% T5-free VLM context:
      - Bit-exact `0.0` output delta at birth (`out_proj` & `global_ada` zero-initialized).
      - Bit-exact `0.0` code-path skip when `scene_cond is None`, `scale == 0.0`, or all masked
        (branchless `row_gate`, zero GPU->CPU syncs).
      - QK-norm-guarded strict `fp32_guard` or fast bf16 Flash/cuDNN SDPA.
    """

    def __init__(self, dim: int, scene_dim: int, num_heads: int = 12, fast_sdpa: bool = False):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = int(dim)
        self.scene_dim = int(scene_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.fast_sdpa = bool(fast_sdpa)

        self.norm_q = RMSNorm(self.dim)
        self.norm_kv = RMSNorm(self.scene_dim)
        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.k_proj = nn.Linear(self.scene_dim, self.dim, bias=False)
        self.v_proj = nn.Linear(self.scene_dim, self.dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.out_proj = nn.Linear(self.dim, self.dim, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.global_ada = nn.Linear(self.scene_dim, 2 * self.dim, bias=True)
        nn.init.zeros_(self.global_ada.weight)
        nn.init.zeros_(self.global_ada.bias)

    def forward(
        self,
        x: torch.Tensor,
        scene_cond: Optional[torch.Tensor],
        scene_valid_mask: Optional[torch.Tensor] = None,
        scene_global: Optional[torch.Tensor] = None,
        scale: float = 1.0,
    ) -> torch.Tensor:
        if scene_cond is None or float(scale) == 0.0:
            return x
        B, L, D = x.shape
        M = scene_cond.shape[1]
        if scene_valid_mask is not None:
            row_has = scene_valid_mask.any(dim=-1)
            safe_mask = torch.where(row_has[:, None], scene_valid_mask, torch.ones_like(scene_valid_mask))
            row_gate = row_has.to(x.dtype)[:, None, None]
        else:
            safe_mask = None
            row_gate = None

        hx = self.norm_q(x)
        q = self.q_norm(self.q_proj(hx).view(B, L, self.num_heads, self.head_dim).transpose(1, 2))
        kv_in = self.norm_kv(scene_cond)
        k = self.k_norm(self.k_proj(kv_in).view(B, M, self.num_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(kv_in).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)

        if self.fast_sdpa and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            bool_mask = safe_mask[:, None, None, :].bool() if safe_mask is not None else None
            attn_out = F.scaled_dot_product_attention(
                q.to(x.dtype), k.to(x.dtype), v.to(x.dtype), attn_mask=bool_mask, is_causal=False
            )
        else:
            with fp32_guard(x.device):
                attn_bias = None
                if safe_mask is not None:
                    attn_bias = torch.zeros((B, 1, 1, M), device=x.device, dtype=torch.float32)
                    attn_bias = attn_bias.masked_fill(~safe_mask[:, None, None, :], -1e9)
                attn_out = F.scaled_dot_product_attention(
                    q.float(), k.float(), v.float(), attn_mask=attn_bias, is_causal=False
                ).to(x.dtype)

        delta = self.out_proj(attn_out.transpose(1, 2).reshape(B, L, D))
        if scene_global is not None:
            g_shift, g_scale = self.global_ada(scene_global.to(x.dtype)).chunk(2, dim=-1)
            delta = delta + hx * g_scale[:, None, :] + g_shift[:, None, :]
        if row_gate is not None:
            delta = delta * row_gate
        return x + float(scale) * delta


class AnimaCondBridge(nn.Module):
    """Zero-born T5-free bidirectional VLM conditioning bridge with token-0 sink guard and
    optional zero-born Pentachoron scene-solidification fusion.

    - Token 0 (causal attention sink) receives its own zero-born residual path (`first_tok_*`).
    - Bidirectional RMSNorm + QK-norm layers refine causal VLM states into clean DiT context
      while preserving token order for Rotary FIND phase keys.
    - Optional zero-born `_ZeroBornSceneSolidifier` layers let Lucia's Pentachoron Scene Frame
      cross-attend directly into the primary VLM conditioning stream (`0.0` exact birth & skip).
    - Output projections are strictly zero-initialized (`0.0` exact birth & `scale=0.0` skip).
    """

    def __init__(
        self,
        cond_dim: int,
        bridge_dim: int = 768,
        num_layers: int = 2,
        num_heads: int = 12,
        mlp_ratio: float = 2.0,
        scene_fusion_dim: Optional[int] = None,
        fast_sdpa: bool = False,
    ):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.bridge_dim = int(bridge_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.fast_sdpa = bool(fast_sdpa)
        self.scene_fusion_dim: Optional[int] = None

        self.first_tok_norm = RMSNorm(cond_dim)
        self.first_tok_in = nn.Linear(cond_dim, bridge_dim, bias=True)
        self.first_tok_out = nn.Linear(bridge_dim, cond_dim, bias=True)
        nn.init.zeros_(self.first_tok_out.weight)
        nn.init.zeros_(self.first_tok_out.bias)

        self.in_norm = RMSNorm(cond_dim)
        self.in_proj = nn.Linear(cond_dim, bridge_dim, bias=False)
        self.layers = nn.ModuleList(
            [
                _AnimaBridgeLayer(bridge_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, fast_sdpa=self.fast_sdpa)
                for _ in range(num_layers)
            ]
        )
        self.scene_fusers: Optional[nn.ModuleList] = None
        if scene_fusion_dim is not None:
            self.attach_scene_fusion(int(scene_fusion_dim))

        self.out_norm = RMSNorm(bridge_dim)
        self.out_proj = nn.Linear(bridge_dim, cond_dim, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def set_fast_sdpa(self, enabled: bool) -> None:
        """Toggle QK-norm-guarded bf16 Flash/cuDNN SDPA across all bridge layers & scene fusers."""
        self.fast_sdpa = bool(enabled)
        for layer in self.layers:
            layer.fast_sdpa = bool(enabled)
        if self.scene_fusers is not None:
            for fuser in self.scene_fusers:
                fuser.fast_sdpa = bool(enabled)

    def attach_scene_fusion(self, scene_dim: int) -> nn.ModuleList:
        """Attach zero-born Pentachoron scene-solidification layers (bit-exact 0.0 warm-start from C006)."""
        self.scene_fusion_dim = int(scene_dim)
        dev = self.in_proj.weight.device
        dt = self.in_proj.weight.dtype
        self.scene_fusers = nn.ModuleList(
            [
                _ZeroBornSceneSolidifier(
                    self.bridge_dim,
                    self.scene_fusion_dim,
                    num_heads=self.num_heads,
                    fast_sdpa=self.fast_sdpa,
                )
                for _ in range(self.num_layers)
            ]
        ).to(device=dev, dtype=dt)
        return self.scene_fusers

    def forward(
        self,
        cond: torch.Tensor,
        cond_valid_mask: Optional[torch.Tensor] = None,
        scale: float = 1.0,
        scene_cond: Optional[torch.Tensor] = None,
        scene_valid_mask: Optional[torch.Tensor] = None,
        scene_global: Optional[torch.Tensor] = None,
        scene_fusion_scale: float = 1.0,
    ) -> torch.Tensor:
        if scale == 0.0:
            return cond
        z = self.in_proj(self.in_norm(cond))
        use_sf = (
            self.scene_fusers is not None
            and scene_cond is not None
            and float(scene_fusion_scale) != 0.0
        )
        for idx, layer in enumerate(self.layers):
            z = layer(z, valid_mask=cond_valid_mask)
            if use_sf:
                z = self.scene_fusers[idx](
                    z,
                    scene_cond=scene_cond,
                    scene_valid_mask=scene_valid_mask,
                    scene_global=scene_global,
                    scale=float(scene_fusion_scale),
                )
        delta = self.out_proj(self.out_norm(z))

        tok0_delta = self.first_tok_out(F.silu(self.first_tok_in(self.first_tok_norm(cond[:, :1, :]))))
        if delta.shape[1] > 1:
            delta = torch.cat((delta[:, :1, :] + tok0_delta, delta[:, 1:, :]), dim=1)
        else:
            delta = delta + tok0_delta

        if cond_valid_mask is not None:
            delta = delta * cond_valid_mask.to(delta.dtype).unsqueeze(-1)
        return cond + float(scale) * delta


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
        fast_sdpa: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.mode = mode
        self.use_find_cross_attn = use_find_cross_attn
        self.fast_sdpa = bool(fast_sdpa)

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
                fast_sdpa=fast_sdpa,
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
        rope_cs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cached_find_kv: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, N, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_ln(F.silu(t_emb)).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        qkv = self.qkv(h).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        if rope_cs is not None:
            q, k = axial_rope.apply_with_cs(q, k, rope_cs[0], rope_cs[1])
        else:
            q, k = axial_rope(q, k, height, width)

        use_flash = self.fast_sdpa and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)
        if use_flash:
            # RMSNorm QK-norm guards logits; FlashAttention-2 accumulates softmax in fp32 internally
            qf, kf = q.to(x.dtype), k.to(x.dtype)
            if self.mode == "chordal":
                if hasattr(F, "rms_norm"):
                    v_hat = (F.rms_norm(v.to(x.dtype), (self.head_dim,), None, 1e-12) * (self.head_dim ** -0.5)).to(x.dtype)
                else:
                    with fp32_guard(x.device):
                        v_hat = F.normalize(v.float(), dim=-1, eps=1e-6).to(x.dtype)
                u_bar = F.scaled_dot_product_attention(qf, kf, v_hat, is_causal=False)
                attn_out = u_bar - self.chord_alpha.to(x.dtype) * v_hat
            else:
                attn_out = F.scaled_dot_product_attention(qf, kf, v.to(x.dtype), is_causal=False)
        else:
            # Strict fp32 SDPA guarded against silent bf16 autocast
            with fp32_guard(x.device):
                if self.mode == "chordal":
                    v_hat = F.normalize(v.float(), dim=-1, eps=1e-6)
                    u_bar = F.scaled_dot_product_attention(q.float(), k.float(), v_hat, is_causal=False)
                    attn_out = (u_bar - self.chord_alpha.float() * v_hat).to(x.dtype)
                else:
                    attn_out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=False).to(x.dtype)

        attn_out = self.proj(attn_out.transpose(1, 2).reshape(B, N, D))
        x = x + gate_msa[:, None, :] * attn_out

        find_attn_weights = None
        if self.find_attn is not None and (cond is not None or cached_find_kv is not None):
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
                cached_kv=cached_find_kv,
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
                    fast_sdpa=config.fast_sdpa,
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
        # Snappable mask-governed address-served experts (read-global, write-local, zero-born)
        self.mask_experts = nn.ModuleDict()
        self.mask_expert_scales: Dict[str, float] = {}
        self.mask_expert_configs: Dict[str, MaskExpertConfig] = {}
        self.mask_address_bank = SimplexMaskAddressBank(phase_pairs=self.config.phase_pairs)
        # Snappable Causal Relational Multirotary SVD Expansions (CRME-v1 — zero-born, 0.0 skip)
        self.causal_expansions = nn.ModuleDict()
        self.causal_expansion_scales: Dict[str, float] = {}
        self._capture_post_blocks_h: bool = False
        self._last_post_blocks_h: Optional[torch.Tensor] = None
        # Secondary structured scene conditioning (Lucia Scene Document stream — zero-born, 0.0 skip)
        self.scene_conditioners = nn.ModuleDict()
        self.scene_scale: float = 1.0
        self.scene_dim: Optional[int] = None
        self.scene_encoder: Optional[LuciaSceneDocumentEncoder] = None
        # Permanent Core 3D Imprint organ (Muon-native 2D encoder + looseness-tapered injectors + fp32 spine head)
        self.imprint3d_encoder: Optional[CoreImprint3DEncoder] = None
        self.imprint3d_looseness_embed: Optional[LoosenessEmbedder] = None
        self.imprint3d_injectors = nn.ModuleDict()
        self.imprint3d_subpredictor: Optional[CoreSubPredictor3DHead] = None
        self.imprint3d_config: Optional[CoreImprint3DConfig] = None
        self.imprint3d_scale: float = 1.0
        self.imprint3d_looseness: float = 0.0
        self.imprint3d_mid_layer_idx: int = self.config.num_layers // 2
        self.imprint3d_late_layer_idx: int = max(self.imprint3d_mid_layer_idx + 1, (3 * self.config.num_layers) // 4)
        # Bidirectional causal Scene-Control <-> 3D Blob cooperation bridge (zero-born, 0.0 skip)
        self.scene_blob_bridge: Optional[ZeroBornSceneBlobBridge] = None
        self.scene_blob_bridge_config: Optional[SceneBlobBridgeConfig] = None
        self.scene_blob_coop_scale: float = 1.0
        # Zero-born Anima-style bidirectional conditioning bridge + token-0 sink guard
        self.cond_bridge: Optional[AnimaCondBridge] = None
        self.cond_bridge_scale: float = 1.0
        # Optional Dual-Patch (FlexiViT p=1) secondary boundary stems (+0.27% params; 100% p=2 backward-compatible)
        self.patch_in_p1: Optional[nn.Linear] = None
        self.patch_out_p1: Optional[nn.Linear] = None
        self.axial_rope_p1: Optional[Axial2DRotaryEmbedding] = None
        self.imprint3d_encoder_p1: Optional[CoreImprint3DEncoder] = None
        self.imprint3d_subpredictor_p1: Optional[CoreSubPredictor3DHead] = None
        self.dual_patch_latent_channels: int = 0
        self.gradient_checkpointing: bool = False
        self.gradient_checkpointing_every: int = 1

    def set_fast_sdpa(self, enabled: bool) -> None:
        """Toggle bf16 FlashAttention-2 SDPA across all trunk, FIND, bridge, scene, and expert blocks."""
        flag = bool(enabled)
        self.config.fast_sdpa = flag
        for blk in self.blocks:
            blk.fast_sdpa = flag
            if blk.find_attn is not None:
                blk.find_attn.fast_sdpa = flag
        for mod_map in self.mask_experts.values():
            for blk in mod_map.values():
                blk.fast_sdpa = flag
        for cexp in self.causal_expansions.values():
            cexp.set_fast_sdpa(flag)
        if self.cond_bridge is not None:
            self.cond_bridge.set_fast_sdpa(flag)
        if self.scene_encoder is not None:
            self.scene_encoder.set_fast_sdpa(flag)
        for sc_blk in self.scene_conditioners.values():
            sc_blk.fast_sdpa = flag

    def set_gradient_checkpointing(self, enabled: bool, *, every: int = 1) -> None:
        """Configure full (`every=1`) or selective (`every=2,3,...`) block activation checkpointing."""
        self.gradient_checkpointing = bool(enabled)
        self.gradient_checkpointing_every = max(1, int(every))

    def attach_causal_relational_expansion(
        self,
        config: CausalRelationalExpansionConfig,
        *,
        scale: float = 1.0,
    ) -> CausalRelationalMultirotaryExpansion:
        """Snap a zero-born `CRME-v1` Causal Relational Multirotary SVD Expansion onto `UnifiedFlowDiT`."""
        name = str(config.name)
        if name in self.causal_expansions:
            raise ValueError(f"Causal expansion {name!r} already attached")
        if config.dim != self.config.hidden_dim:
            raise ValueError(f"CRME dim ({config.dim}) != trunk hidden_dim ({self.config.hidden_dim})")
        for idx in config.layer_indices:
            if not (0 <= idx < self.config.num_layers):
                raise ValueError(f"CRME layer index {idx} out of range [0, {self.config.num_layers})")
        if not (0 <= config.gate_layer_idx < self.config.num_layers):
            raise ValueError(f"CRME gate_layer_idx {config.gate_layer_idx} out of range [0, {self.config.num_layers})")
        exp = CausalRelationalMultirotaryExpansion(config)
        exp.to(device=self.patch_in.weight.device, dtype=self.patch_in.weight.dtype)
        # Keep gate_head, scalar gates, and rotary buffers in fp32 for exact fp64 Aleph / rotary math
        exp.gate_head.float()
        exp.rotary.float()
        self.causal_expansions[name] = exp
        self.causal_expansion_scales[name] = float(scale)
        return exp

    def detach_causal_relational_expansion(self, name: str) -> CausalRelationalMultirotaryExpansion:
        if name not in self.causal_expansions:
            raise KeyError(f"Unknown causal expansion: {name!r}")
        removed = self.causal_expansions.pop(name)
        self.causal_expansion_scales.pop(name, None)
        return removed

    def set_causal_expansion_scale(self, name: str, scale: float) -> None:
        if name not in self.causal_expansions:
            raise KeyError(f"Unknown causal expansion: {name!r}")
        self.causal_expansion_scales[name] = float(scale)

    def attach_mask_expert(
        self,
        name: str,
        mask_domain: Optional[str] = None,
        layer_indices: Optional[Sequence[int]] = None,
        num_heads: Optional[int] = None,
        hidden_mult: float = 2.0,
        halo_min_tokens: int = 2,
        halo_radius: int = 1,
        allow_unmasked: bool = False,
        mask_mode: str = "true",
        member_dropout: float = 0.0,
        use_cond: bool = True,
    ) -> nn.ModuleDict:
        """Snap a zero-born, read-global/write-local mask-governed expert onto chosen DiT depths."""
        if name in self.mask_experts:
            raise ValueError(f"Mask expert {name!r} already attached")
        dom = str(mask_domain or name).strip().lower()
        self.mask_address_bank.register_domain(dom)
        default_layers = tuple(range(self.config.num_layers // 2, self.config.num_layers))
        indices = tuple(int(i) for i in (default_layers if layer_indices is None else layer_indices))
        nh = int(num_heads or self.config.num_heads)
        cond_d = self.config.cond_dim if use_cond else None
        eff_mode = "unmasked" if allow_unmasked else str(mask_mode or "true").strip().lower()
        mod_map = nn.ModuleDict()
        for idx in indices:
            if not (0 <= idx < self.config.num_layers):
                raise ValueError(f"Layer index {idx} out of range [0, {self.config.num_layers})")
            mod_map[str(idx)] = AddressServedMaskExpertBlock(
                dim=self.config.hidden_dim,
                cond_dim=cond_d,
                time_dim=self.time_dim,
                num_heads=nh,
                hidden_mult=float(hidden_mult),
                member_dropout=float(member_dropout),
                fast_sdpa=self.config.fast_sdpa,
            )
        mod_map.to(device=self.patch_in.weight.device, dtype=self.patch_in.weight.dtype)
        self.mask_experts[name] = mod_map
        self.mask_expert_scales[name] = 1.0
        self.mask_expert_configs[name] = MaskExpertConfig(
            name=str(name),
            mask_domain=dom,
            layer_indices=indices,
            dim=self.config.hidden_dim,
            cond_dim=cond_d,
            time_dim=self.time_dim,
            num_heads=nh,
            hidden_mult=float(hidden_mult),
            halo_min_tokens=int(halo_min_tokens),
            halo_radius=int(halo_radius),
            allow_unmasked=(eff_mode == "unmasked"),
            mask_mode=eff_mode,
            member_dropout=float(member_dropout),
            fast_sdpa=self.config.fast_sdpa,
        )
        return mod_map

    def detach_mask_expert(self, name: str) -> nn.ModuleDict:
        """Snap out a mask expert cleanly, restoring exact pre-attachment behavior."""
        if name not in self.mask_experts:
            raise KeyError(f"Unknown mask expert: {name!r}")
        removed = self.mask_experts.pop(name)
        self.mask_expert_scales.pop(name, None)
        self.mask_expert_configs.pop(name, None)
        return removed

    def set_mask_expert_scale(self, name: str, scale: float) -> None:
        if name not in self.mask_experts:
            raise KeyError(f"Unknown mask expert: {name!r}")
        self.mask_expert_scales[name] = float(scale)

    def unfreeze_mask_expert(self, name: str) -> int:
        return unfreeze_modules([self.mask_experts[name]])

    def freeze_mask_expert(self, name: str) -> None:
        freeze_module_parameters(self.mask_experts[name])

    def attach_cond_bridge(
        self,
        bridge_dim: Optional[int] = None,
        num_layers: int = 2,
        num_heads: Optional[int] = None,
        mlp_ratio: float = 2.0,
        scene_fusion_dim: Optional[int] = None,
    ) -> AnimaCondBridge:
        """Attach a zero-born T5-free AnimaCondBridge with optional Pentachoron scene solidification."""
        bdim = int(bridge_dim or self.config.hidden_dim)
        nheads = int(num_heads or self.config.num_heads)
        self.cond_bridge = AnimaCondBridge(
            cond_dim=self.config.cond_dim,
            bridge_dim=bdim,
            num_layers=int(num_layers),
            num_heads=nheads,
            mlp_ratio=float(mlp_ratio),
            scene_fusion_dim=scene_fusion_dim,
            fast_sdpa=self.config.fast_sdpa,
        ).to(device=self.patch_in.weight.device, dtype=self.patch_in.weight.dtype)
        self.cond_bridge_scale = 1.0
        return self.cond_bridge

    def enable_bridge_scene_fusion(self, scene_dim: Optional[int] = None) -> nn.ModuleList:
        """Attach zero-born Pentachoron scene solidification onto an existing C006 AnimaCondBridge."""
        if self.cond_bridge is None:
            raise RuntimeError("No cond_bridge attached; call attach_cond_bridge() first.")
        sdim = int(scene_dim or self.scene_dim or self.config.hidden_dim)
        return self.cond_bridge.attach_scene_fusion(sdim)

    def set_cond_bridge_scale(self, scale: float) -> None:
        """Set inference scale for AnimaCondBridge (0.0 executes an exact zero-cost skip)."""
        self.cond_bridge_scale = float(scale)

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
                fast_sdpa=True,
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
        enc.set_fast_sdpa(self.config.fast_sdpa)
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
        reasoning_level: Optional[torch.Tensor | int] = None,
        reasoning_strength: Optional[torch.Tensor | float] = None,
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
            reasoning_level=reasoning_level,
            reasoning_strength=reasoning_strength,
        )

    def freeze_trunk(self) -> None:
        """Freeze base trunk weights while keeping attached specialists/sliders/scene modules trainable."""
        trunk_modules: List[nn.Module] = [
            self.patch_in,
            self.time_embed,
            self.blocks,
            self.final_norm,
            self.final_ada,
            self.patch_out,
        ]
        if self.patch_in_p1 is not None:
            trunk_modules.append(self.patch_in_p1)
        if self.patch_out_p1 is not None:
            trunk_modules.append(self.patch_out_p1)
        for m in trunk_modules:
            freeze_module_parameters(m)

    @property
    def has_dual_patch_p1(self) -> bool:
        """True when optional FlexiViT `p=1` secondary boundary stems are attached."""
        return (
            self.patch_in_p1 is not None
            and self.patch_out_p1 is not None
            and self.axial_rope_p1 is not None
        )

    def dual_patch_p1_modules(self) -> List[nn.Module]:
        """Return all attached `p=1` secondary boundary modules (trainable parameters only)."""
        mods: List[nn.Module] = []
        for m in (
            self.patch_in_p1,
            self.patch_out_p1,
            self.imprint3d_encoder_p1,
            self.imprint3d_subpredictor_p1,
        ):
            if m is not None:
                mods.append(m)
        return mods

    @torch.no_grad()
    def attach_dual_patch_p1(
        self,
        *,
        latent_channels: int = 32,
        init_from_p2: bool = True,
        patch_in_alpha: float = 0.85925,
        calib_x0: Optional[torch.Tensor] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Attach optional FlexiViT `p=1` secondary boundary stems alongside the primary `p=2` stems.

        Preserves 100% of `p=2` state-dict keys untouched while enabling `patch_size=1` and hybrid
        `p=2 -> p=1` coarse-to-fine ODE sampling on the exact same shared 28-block trunk.
        """
        c = int(latent_channels)
        if int(self.config.patch_dim) != c * 4:
            raise ValueError(
                f"attach_dual_patch_p1 requires config.patch_dim == 4 * latent_channels "
                f"(got patch_dim={self.config.patch_dim}, latent_channels={c})"
            )
        dev = self.patch_in.weight.device
        in_dt = dtype if dtype is not None else self.patch_in.weight.dtype
        out_dt = dtype if dtype is not None else self.patch_out.weight.dtype
        D = int(self.config.hidden_dim)

        self.patch_in_p1 = nn.Linear(c, D, bias=True).to(device=dev, dtype=in_dt)
        self.patch_out_p1 = nn.Linear(D, c, bias=True).to(device=dev, dtype=out_dt)
        self.axial_rope_p1 = Axial2DRotaryEmbedding(
            head_dim=D // int(self.config.num_heads),
            kind=self.config.rotary_kind,
            theta=self.config.rotary_theta,
        ).to(device=dev)
        # Half-step RoPE frequencies preserve exact physical pixel wavelength (1 RoPE unit = 16 px)
        self.axial_rope_p1.freqs.copy_(self.axial_rope.freqs.to(device=dev, dtype=self.axial_rope_p1.freqs.dtype) * 0.5)
        self.axial_rope_p1._cs_cache.clear()
        self.dual_patch_latent_channels = c

        rms_p2 = 0.0
        rms_p1_raw = 0.0
        eff_alpha = float(patch_in_alpha)
        if init_from_p2:
            w_in2 = self.patch_in.weight.detach().float()
            b_in2 = self.patch_in.bias.detach().float()
            w_in1_sum = w_in2.reshape(D, c, 2, 2).sum(dim=(2, 3))
            if calib_x0 is not None:
                x0_c = calib_x0.to(device=dev, dtype=torch.float32)
                g_cal = torch.Generator(device=dev).manual_seed(12345)
                eps_c = torch.randn(x0_c.shape, generator=g_cal, device=dev, dtype=torch.float32)
                xt_c = 0.5 * x0_c + 0.5 * eps_c
                B_c, C_c, H_c, W_c = xt_c.shape
                tok2 = xt_c.reshape(B_c, C_c, H_c // 2, 2, W_c // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(B_c, (H_c // 2) * (W_c // 2), C_c * 4)
                tok1 = xt_c.permute(0, 2, 3, 1).reshape(B_c, H_c * W_c, C_c)
                h2 = F.linear(tok2, w_in2, b_in2)
                h1_raw = F.linear(tok1, w_in1_sum, b_in2)
                rms_p2 = float(h2.std().item())
                rms_p1_raw = float(h1_raw.std().item())
                eff_alpha = rms_p2 / max(rms_p1_raw, 1e-6)
            else:
                rms_p2 = float(w_in2.norm().item())
                rms_p1_raw = float(w_in1_sum.norm().item())
            self.patch_in_p1.weight.copy_((w_in1_sum * eff_alpha).to(device=dev, dtype=in_dt))
            self.patch_in_p1.bias.copy_(b_in2.to(device=dev, dtype=in_dt))

            w_out2 = self.patch_out.weight.detach().float()
            b_out2 = self.patch_out.bias.detach().float()
            self.patch_out_p1.weight.copy_(w_out2.reshape(c, 2, 2, D).mean(dim=(1, 2)).to(device=dev, dtype=out_dt))
            self.patch_out_p1.bias.copy_(b_out2.reshape(c, 2, 2).mean(dim=(1, 2)).to(device=dev, dtype=out_dt))
        else:
            nn.init.zeros_(self.patch_out_p1.weight)
            nn.init.zeros_(self.patch_out_p1.bias)

        # Optional 3D Imprint p=1 encoder & subpredictor (lossless sub-patch collapse from p=2)
        if self.imprint3d_encoder is not None and self.imprint3d_config is not None:
            cfg1 = copy.deepcopy(self.imprint3d_config)
            cfg1.patch_size = 1
            enc_dt = dtype if dtype is not None else self.imprint3d_encoder.in_proj.weight.dtype
            enc1 = CoreImprint3DEncoder(cfg1).to(device=dev, dtype=enc_dt)
            if init_from_p2:
                sd_e2 = self.imprint3d_encoder.state_dict()
                sd_e1 = enc1.state_dict()
                ic = int(cfg1.in_channels)
                imp_d = int(cfg1.inner_dim)
                for k, v1 in sd_e1.items():
                    if k == "in_norm.weight":
                        v1.copy_(sd_e2[k].float().reshape(ic, 2, 2).mean(dim=(1, 2)).to(device=dev, dtype=v1.dtype))
                    elif k == "in_proj.weight":
                        v1.copy_((sd_e2[k].float().reshape(imp_d, ic, 2, 2).sum(dim=(2, 3)) * 0.5).to(device=dev, dtype=v1.dtype))
                    elif k in sd_e2 and tuple(sd_e2[k].shape) == tuple(v1.shape):
                        v1.copy_(sd_e2[k].to(device=dev, dtype=v1.dtype))
            self.imprint3d_encoder_p1 = enc1
        else:
            self.imprint3d_encoder_p1 = None

        if self.imprint3d_subpredictor is not None and self.imprint3d_config is not None:
            sub_dt = self.imprint3d_subpredictor.in_proj.weight.dtype
            sub1 = CoreSubPredictor3DHead(
                hidden_dim=D,
                inner_dim=int(self.imprint3d_config.inner_dim),
                patch_size=1,
            ).to(device=dev, dtype=sub_dt)
            if init_from_p2:
                sd_s2 = self.imprint3d_subpredictor.state_dict()
                sd_s1 = sub1.state_dict()
                up_ch = int(sub1.up_out_ch)
                sub_in = int(sub1.inner_dim)
                for k, v1 in sd_s1.items():
                    if k == "mid_proj.weight":
                        v1.copy_(sd_s2[k].float().reshape(up_ch, 2, 2, sub_in).mean(dim=(1, 2)).to(device=dev, dtype=v1.dtype))
                    elif k in sd_s2 and tuple(sd_s2[k].shape) == tuple(v1.shape):
                        v1.copy_(sd_s2[k].to(device=dev, dtype=v1.dtype))
            self.imprint3d_subpredictor_p1 = sub1
        else:
            self.imprint3d_subpredictor_p1 = None

        n_p1_params = sum(int(p.numel()) for m in self.dual_patch_p1_modules() for p in m.parameters())
        return {
            "latent_channels": c,
            "p1_params": n_p1_params,
            "patch_in_rms_p2": round(rms_p2, 5),
            "patch_in_rms_p1_raw": round(rms_p1_raw, 5),
            "patch_in_alpha_rms": round(eff_alpha, 5),
            "rope_freq_scale": 0.5,
            "has_imprint3d_encoder_p1": self.imprint3d_encoder_p1 is not None,
            "has_imprint3d_subpredictor_p1": self.imprint3d_subpredictor_p1 is not None,
        }

    def freeze_all_except_dual_patch_p1(self, *, include_subpredictor: bool = False) -> int:
        """Freeze the entire model except the attached `p=1` boundary stems (for Stage A warmup)."""
        if not self.has_dual_patch_p1:
            raise RuntimeError("Dual-Patch p=1 is not attached; call attach_dual_patch_p1() first.")
        for p in self.parameters():
            p.requires_grad = False
        mods: List[nn.Module] = [self.patch_in_p1, self.patch_out_p1]  # type: ignore[list-item]
        if self.imprint3d_encoder_p1 is not None:
            mods.append(self.imprint3d_encoder_p1)
        if include_subpredictor and self.imprint3d_subpredictor_p1 is not None:
            mods.append(self.imprint3d_subpredictor_p1)
        return unfreeze_modules(mods)

    def _resolve_patch_boundary(
        self,
        patch_size: Optional[int],
    ) -> Tuple[
        int,
        nn.Linear,
        nn.Linear,
        Axial2DRotaryEmbedding,
        Optional[CoreImprint3DEncoder],
        Optional[CoreSubPredictor3DHead],
    ]:
        """Resolve `(eff_p, patch_in, patch_out, axial_rope, i3d_enc, i3d_sub)` for `patch_size` (`None`->`2`)."""
        if patch_size is None or int(patch_size) == 2:
            return (
                2,
                self.patch_in,
                self.patch_out,
                self.axial_rope,
                self.imprint3d_encoder,
                self.imprint3d_subpredictor,
            )
        if int(patch_size) == 1:
            if not self.has_dual_patch_p1:
                raise RuntimeError(
                    "patch_size=1 requested on a UnifiedFlowDiT without Dual-Patch p=1 attached. "
                    "Call model.attach_dual_patch_p1() first."
                )
            return (
                1,
                self.patch_in_p1,  # type: ignore[return-value]
                self.patch_out_p1,  # type: ignore[return-value]
                self.axial_rope_p1,  # type: ignore[return-value]
                self.imprint3d_encoder_p1,
                self.imprint3d_subpredictor_p1,
            )
        raise ValueError(f"Unsupported Dual-Patch patch_size={patch_size!r}; expected None, 2, or 1.")

    def unfreeze_specialist(self, name: str) -> int:
        return unfreeze_modules([self.specialists[name]])

    def unfreeze_scene_conditioning(self) -> int:
        mods: List[nn.Module] = [self.scene_conditioners]
        if self.scene_encoder is not None:
            mods.append(self.scene_encoder)
        return unfreeze_modules(mods)

    @property
    def has_imprint3d(self) -> bool:
        return self.imprint3d_encoder is not None and len(self.imprint3d_injectors) > 0

    def attach_imprint3d(
        self,
        config: Optional[CoreImprint3DConfig] = None,
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> CoreImprint3DConfig:
        """Attach the permanent Muon-native Core 3D Imprint organ right beside Scene Control.

        Defaults to `torch.float32` master precision (preventing bf16 sub-ULP freezing on
        zero-born `out_proj` & `time_looseness_mod` weights). Bit-exact `0.0` output delta at
        birth and literal zero-cost skip when `imprint3d_undertone is None` or `scale == 0.0`.
        """
        cfg = copy.deepcopy(config) if config is not None else CoreImprint3DConfig()
        dev = self.patch_in.weight.device
        eff_dt = dtype if dtype is not None else torch.float32
        num_layers = int(self.config.num_layers)
        mid_idx = int(cfg.mid_layer_idx) if cfg.mid_layer_idx is not None else (num_layers // 2)
        late_idx = (
            int(cfg.late_layer_idx)
            if cfg.late_layer_idx is not None
            else min(num_layers - 1, max(mid_idx + 1, (3 * num_layers) // 4))
        )
        cfg.mid_layer_idx = mid_idx
        cfg.late_layer_idx = late_idx

        self.imprint3d_encoder = CoreImprint3DEncoder(cfg).to(device=dev, dtype=eff_dt)
        self.imprint3d_looseness_embed = LoosenessEmbedder(out_dim=self.time_dim).to(device=dev, dtype=eff_dt)
        injectors = nn.ModuleDict()
        if cfg.inject_early:
            injectors["early"] = Imprint3DInjector(
                inner_dim=cfg.inner_dim, hidden_dim=self.config.hidden_dim, time_dim=self.time_dim
            )
        if 0 <= mid_idx < num_layers:
            injectors[str(mid_idx)] = Imprint3DInjector(
                inner_dim=cfg.inner_dim, hidden_dim=self.config.hidden_dim, time_dim=self.time_dim
            )
        if 0 <= late_idx < num_layers and late_idx != mid_idx:
            injectors[str(late_idx)] = Imprint3DInjector(
                inner_dim=cfg.inner_dim, hidden_dim=self.config.hidden_dim, time_dim=self.time_dim
            )
        self.imprint3d_injectors = injectors.to(device=dev, dtype=eff_dt)
        if cfg.with_subpredictor:
            self.imprint3d_subpredictor = CoreSubPredictor3DHead(
                hidden_dim=self.config.hidden_dim,
                inner_dim=cfg.inner_dim,
                patch_size=cfg.patch_size,
            ).to(device=dev, dtype=torch.float32)
        else:
            self.imprint3d_subpredictor = None

        self.imprint3d_config = cfg
        self.imprint3d_mid_layer_idx = mid_idx
        self.imprint3d_late_layer_idx = late_idx
        self.imprint3d_scale = 1.0
        self.imprint3d_looseness = 0.0
        return cfg

    def set_imprint3d_scale(self, scale: float) -> None:
        """Dial Core 3D Imprint injection strength (0.0 activates bit-exact code-path skip)."""
        self.imprint3d_scale = float(scale)

    def set_imprint3d_looseness(self, looseness: float) -> None:
        """Dial default blob-to-shape freedom in `[0.0, 1.0]` (`0.0`=exact lock, `0.75`=creative morph)."""
        self.imprint3d_looseness = float(max(0.0, min(1.0, float(looseness))))

    def unfreeze_imprint3d(self) -> int:
        mods: List[nn.Module] = [self.imprint3d_injectors]
        if self.imprint3d_encoder is not None:
            mods.append(self.imprint3d_encoder)
        if self.imprint3d_encoder_p1 is not None:
            mods.append(self.imprint3d_encoder_p1)
        if self.imprint3d_looseness_embed is not None:
            mods.append(self.imprint3d_looseness_embed)
        if self.imprint3d_subpredictor is not None:
            mods.append(self.imprint3d_subpredictor)
        if self.imprint3d_subpredictor_p1 is not None:
            mods.append(self.imprint3d_subpredictor_p1)
        return unfreeze_modules(mods)

    def freeze_imprint3d(self) -> None:
        freeze_module_parameters(self.imprint3d_injectors)
        if self.imprint3d_encoder is not None:
            freeze_module_parameters(self.imprint3d_encoder)
        if self.imprint3d_encoder_p1 is not None:
            freeze_module_parameters(self.imprint3d_encoder_p1)
        if self.imprint3d_looseness_embed is not None:
            freeze_module_parameters(self.imprint3d_looseness_embed)
        if self.imprint3d_subpredictor is not None:
            freeze_module_parameters(self.imprint3d_subpredictor)
        if self.imprint3d_subpredictor_p1 is not None:
            freeze_module_parameters(self.imprint3d_subpredictor_p1)

    @property
    def has_scene_blob_bridge(self) -> bool:
        return self.scene_blob_bridge is not None

    def attach_scene_blob_bridge(
        self,
        config: Optional[SceneBlobBridgeConfig] = None,
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> SceneBlobBridgeConfig:
        """Attach the bidirectional zero-born Scene-Control <-> 3D Blob cooperation bridge.

        Defaults to `torch.float32` master precision so zero-born write-backs never suffer bf16
        sub-ULP freeze. Infers `imprint3d_dim` and `scene_dim` automatically from attached organs
        when `config` is omitted. Bit-exact `0.0` output delta at birth and at `coop_scale == 0.0`.
        """
        if config is None:
            i3d_d = int(self.imprint3d_config.inner_dim) if self.imprint3d_config is not None else 384
            sc_d = int(self.scene_dim) if self.scene_dim is not None else int(self.config.hidden_dim)
            nh = int(self.config.num_heads)
            while nh > 1 and (i3d_d % nh != 0 or sc_d % nh != 0):
                nh //= 2
            cfg = SceneBlobBridgeConfig(imprint3d_dim=i3d_d, scene_dim=sc_d, num_heads=max(1, nh))
        else:
            cfg = copy.deepcopy(config)
        dev = self.patch_in.weight.device
        eff_dt = dtype if dtype is not None else torch.float32
        self.scene_blob_bridge = ZeroBornSceneBlobBridge(cfg).to(device=dev, dtype=eff_dt)
        self.scene_blob_bridge_config = cfg
        self.scene_blob_coop_scale = 1.0
        return cfg

    def set_scene_blob_coop_scale(self, scale: float) -> None:
        """Dial Scene-Control <-> 3D Blob cooperation strength (`0.0` activates bit-exact skip)."""
        self.scene_blob_coop_scale = float(scale)

    def unfreeze_scene_blob_bridge(self) -> int:
        if self.scene_blob_bridge is None:
            return 0
        return unfreeze_modules([self.scene_blob_bridge])

    def freeze_scene_blob_bridge(self) -> None:
        if self.scene_blob_bridge is not None:
            freeze_module_parameters(self.scene_blob_bridge)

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

    def _resolve_mask_expert_gates(
        self,
        expert_names: Sequence[str],
        domain_masks: Optional[Dict[str, torch.Tensor]],
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Precompute `[B, H*W]` token write gates for each active mask expert."""
        gates: Dict[str, Optional[torch.Tensor]] = {}
        for ename in expert_names:
            if ename not in self.mask_experts:
                continue
            cfg = self.mask_expert_configs[ename]
            raw = None
            if domain_masks is not None:
                raw = domain_masks.get(ename)
                if raw is None:
                    raw = domain_masks.get(cfg.mask_domain)
            if raw is None:
                if cfg.allow_unmasked or cfg.mask_mode == "unmasked":
                    gates[ename] = None
                else:
                    # Strictly zero outside mask (no accidental global write when mask absent!)
                    gates[ename] = torch.zeros((batch_size, height * width), device=device, dtype=torch.float32)
                continue
            if cfg.allow_unmasked or cfg.mask_mode == "unmasked":
                gates[ename] = None
                continue
            if raw.ndim == 2 and raw.shape == (batch_size, height * width):
                m2d = raw.view(batch_size, height, width).float().clamp(0.0, 1.0)
            else:
                m2d = downsample_pixel_mask_to_tokens(raw, height, width, mode="area").view(batch_size, height, width)
            if cfg.halo_min_tokens > 0 and cfg.halo_radius > 0:
                m2d = expand_tiny_mask_halo(m2d, min_tokens=cfg.halo_min_tokens, halo_radius=cfg.halo_radius)
            gate = m2d.reshape(batch_size, height * width).to(device=device)
            gates[ename] = apply_mask_control_mode(gate, mode=cfg.mask_mode)
        return gates

    @staticmethod
    def _gather_spatial_tokens(
        tensor: Optional[torch.Tensor],
        token_indices: torch.Tensor,
        full_tokens: int,
    ) -> Optional[torch.Tensor]:
        """Gather spatial tokens `[B, full_tokens, ...]` along dim=1 using 1D `[N_keep]` or 2D `[B, N_keep]` indices."""
        if tensor is None or tensor.shape[1] != full_tokens:
            return tensor
        idx = token_indices.to(device=tensor.device, dtype=torch.long)
        if idx.ndim == 1:
            return tensor[:, idx] if tensor.ndim == 2 else tensor[:, idx, :]
        if idx.ndim == 2:
            if tensor.ndim == 2:
                return torch.gather(tensor, dim=1, index=idx)
            if tensor.ndim == 3:
                return torch.gather(tensor, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, tensor.shape[-1]))
        raise ValueError(f"Unsupported tensor shape {tuple(tensor.shape)} for token_indices {tuple(idx.shape)}")

    @torch.no_grad()
    def _prepare_branch_conditioning(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        x_dtype: torch.dtype,
        *,
        cond: Optional[torch.Tensor] = None,
        query_phases: Optional[torch.Tensor] = None,
        key_phases: Optional[torch.Tensor] = None,
        query_bound_mask: Optional[torch.Tensor] = None,
        key_bound_mask: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        find_enabled: bool = True,
        active_specialists: Optional[Sequence[str]] = None,
        active_sliders: Optional[Sequence[str]] = None,
        scene_cond: Optional[torch.Tensor] = None,
        scene_valid_mask: Optional[torch.Tensor] = None,
        scene_global: Optional[torch.Tensor] = None,
        scene_scale: Optional[float] = None,
        cond_bridge_scale: Optional[float] = None,
        scene_fusion_scale: Optional[float] = None,
        domain_masks: Optional[Dict[str, torch.Tensor]] = None,
        active_mask_experts: Optional[Sequence[str]] = None,
        imprint3d_undertone: Optional[torch.Tensor] = None,
        imprint3d_looseness: Optional[torch.Tensor | float] = None,
        imprint3d_scale: Optional[float] = None,
        imprint3d_active_mask: Optional[torch.Tensor] = None,
        imprint3d_use_taper: Optional[bool] = None,
        imprint3d_token_cluster_map: Optional[torch.Tensor] = None,
        scene_blob_assign_mask: Optional[torch.Tensor] = None,
        scene_blob_coop_scale: Optional[float] = None,
        patch_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run all step-invariant conditioning encoders/bridges ONCE for a single CFG branch."""
        B = int(batch_size)
        eff_p, _, _, _, i3d_enc, _ = self._resolve_patch_boundary(patch_size)

        def _expand_b(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            if t.shape[0] == 1 and B > 1:
                return t.expand(B, *([-1] * (t.ndim - 1)))
            return t

        cond = _expand_b(cond)
        cond_valid_mask = _expand_b(cond_valid_mask)
        query_phases = _expand_b(query_phases)
        key_phases = _expand_b(key_phases)
        query_bound_mask = _expand_b(query_bound_mask)
        key_bound_mask = _expand_b(key_bound_mask)
        scene_cond = _expand_b(scene_cond)
        scene_valid_mask = _expand_b(scene_valid_mask)
        scene_global = _expand_b(scene_global)
        imprint3d_undertone = _expand_b(imprint3d_undertone)
        imprint3d_active_mask = _expand_b(imprint3d_active_mask)

        eff_scene_scale = self.scene_scale if scene_scale is None else float(scene_scale)
        eff_fusion_scale = eff_scene_scale if scene_fusion_scale is None else float(scene_fusion_scale)
        eff_cb_scale = self.cond_bridge_scale if cond_bridge_scale is None else float(cond_bridge_scale)
        eff_i3d_scale = self.imprint3d_scale if imprint3d_scale is None else float(imprint3d_scale)
        eff_coop_scale = self.scene_blob_coop_scale if scene_blob_coop_scale is None else float(scene_blob_coop_scale)

        use_i3d = (i3d_enc is not None) and (len(self.imprint3d_injectors) > 0) and (imprint3d_undertone is not None) and (eff_i3d_scale != 0.0)
        feat_3d: Optional[torch.Tensor] = None
        looseness_emb: Optional[torch.Tensor] = None
        eff_loose: Any = self.imprint3d_looseness if imprint3d_looseness is None else imprint3d_looseness
        cfg3d = self.imprint3d_config
        want_taper = (
            bool(cfg3d.use_looseness_taper)
            if (imprint3d_use_taper is None and cfg3d is not None)
            else bool(imprint3d_use_taper)
        )

        if use_i3d:
            feat_3d = i3d_enc(imprint3d_undertone, height, width, looseness=eff_loose)
            if feat_3d.shape[0] == 1 and B > 1:
                feat_3d = feat_3d.expand(B, -1, -1)

            if (
                self.scene_blob_bridge is not None
                and scene_cond is not None
                and eff_scene_scale != 0.0
                and eff_coop_scale != 0.0
            ):
                feat_3d, scene_cond, scene_global, _ = self.scene_blob_bridge(
                    feat_3d,
                    scene_cond,
                    gh=height,
                    gw=width,
                    token_cluster_map=imprint3d_token_cluster_map,
                    undertone_fallback=imprint3d_undertone,
                    scene_valid_mask=scene_valid_mask,
                    scene_global=scene_global,
                    blob_to_scene_mask=scene_blob_assign_mask,
                    active_mask=imprint3d_active_mask,
                    coop_scale=eff_coop_scale,
                    return_attn=False,
                )

            if self.imprint3d_looseness_embed is not None:
                looseness_emb = self.imprint3d_looseness_embed(eff_loose, B, device)

        if self.cond_bridge is not None and cond is not None and eff_cb_scale != 0.0:
            cond = self.cond_bridge(
                cond,
                cond_valid_mask=cond_valid_mask,
                scale=eff_cb_scale,
                scene_cond=scene_cond,
                scene_valid_mask=scene_valid_mask,
                scene_global=scene_global,
                scene_fusion_scale=eff_fusion_scale,
            )

        if (
            use_i3d
            and self.scene_blob_bridge is not None
            and scene_cond is None
            and cond is not None
            and eff_coop_scale != 0.0
            and int(self.scene_blob_bridge.scene_dim) == int(self.config.cond_dim)
        ):
            feat_3d, cond, _, _ = self.scene_blob_bridge(
                feat_3d,
                cond,
                gh=height,
                gw=width,
                token_cluster_map=imprint3d_token_cluster_map,
                undertone_fallback=imprint3d_undertone,
                scene_valid_mask=cond_valid_mask,
                scene_global=None,
                blob_to_scene_mask=scene_blob_assign_mask,
                active_mask=imprint3d_active_mask,
                coop_scale=eff_coop_scale,
                return_attn=False,
            )

        spec_names = tuple(self.specialists.keys() if active_specialists is None else active_specialists)
        slider_names = tuple(self.sliders.keys() if active_sliders is None else active_sliders)
        mask_expert_names = tuple(self.mask_experts.keys() if active_mask_experts is None else active_mask_experts)
        mask_expert_gates = (
            self._resolve_mask_expert_gates(mask_expert_names, domain_masks, B, height, width, device)
            if mask_expert_names
            else {}
        )
        use_scene = (scene_cond is not None) and (eff_scene_scale != 0.0) and (len(self.scene_conditioners) > 0)

        return {
            "batch_size": B,
            "height": int(height),
            "width": int(width),
            "patch_size": int(eff_p),
            "device": device,
            "x_dtype": x_dtype,
            "cond": cond,
            "cond_valid_mask": cond_valid_mask,
            "query_phases": query_phases if find_enabled else None,
            "key_phases": key_phases if find_enabled else None,
            "query_bound_mask": query_bound_mask if find_enabled else None,
            "key_bound_mask": key_bound_mask if find_enabled else None,
            "find_enabled": bool(find_enabled and (query_phases is not None) and (key_phases is not None)),
            "scene_cond": scene_cond if use_scene else None,
            "scene_valid_mask": scene_valid_mask if use_scene else None,
            "scene_global": scene_global if use_scene else None,
            "eff_scene_scale": float(eff_scene_scale),
            "use_scene": bool(use_scene),
            "use_i3d": bool(use_i3d),
            "feat_3d": feat_3d,
            "looseness_emb": looseness_emb,
            "eff_loose": eff_loose,
            "eff_i3d_scale": float(eff_i3d_scale),
            "want_i3d_taper": bool(want_taper),
            "imprint3d_active_mask": imprint3d_active_mask,
            "mask_expert_gates": mask_expert_gates,
            "active_specialists": spec_names,
            "active_sliders": slider_names,
            "active_mask_experts": mask_expert_names,
        }

    @torch.no_grad()
    def _build_static_cache_from_branch_dict(self, br: Dict[str, Any]) -> "StaticConditioningCache":
        """Precompute per-layer FIND & Scene cross-attention KV caches + 2D RoPE from a prepared branch dict."""
        height = int(br["height"])
        width = int(br["width"])
        eff_p = int(br.get("patch_size", 2))
        _, _, _, rope_mod, _, _ = self._resolve_patch_boundary(eff_p)
        device = br["device"]
        x_dtype = br["x_dtype"]

        rope_cs = rope_mod.cos_sin_2d(height, width, device)
        find_kv_cache: Dict[int, dict] = {}
        cond = br["cond"]
        if cond is not None:
            for idx, blk in enumerate(self.blocks):
                if blk.find_attn is not None:
                    find_kv_cache[idx] = blk.find_attn.precompute_kv(
                        cond,
                        query_phases=br["query_phases"],
                        key_phases=br["key_phases"],
                        query_bound_mask=br["query_bound_mask"],
                        key_bound_mask=br["key_bound_mask"],
                        cond_valid_mask=br["cond_valid_mask"],
                        find_enabled=br["find_enabled"],
                        x_dtype=x_dtype,
                    )

        scene_kv_cache: Dict[str, dict] = {}
        if br["use_scene"] and br["scene_cond"] is not None:
            for sidx, sc_mod in self.scene_conditioners.items():
                scene_kv_cache[sidx] = sc_mod.precompute_kv(
                    br["scene_cond"],
                    scene_valid_mask=br["scene_valid_mask"],
                    x_dtype=x_dtype,
                )

        return StaticConditioningCache(
            batch_size=int(br["batch_size"]),
            height=height,
            width=width,
            x_dtype=x_dtype,
            cond=cond,
            cond_valid_mask=br["cond_valid_mask"],
            query_phases=br["query_phases"],
            key_phases=br["key_phases"],
            query_bound_mask=br["query_bound_mask"],
            key_bound_mask=br["key_bound_mask"],
            find_enabled=bool(br["find_enabled"]),
            scene_cond=br["scene_cond"],
            scene_valid_mask=br["scene_valid_mask"],
            scene_global=br["scene_global"],
            eff_scene_scale=float(br["eff_scene_scale"]),
            use_scene=bool(br["use_scene"]),
            use_i3d=bool(br["use_i3d"]),
            feat_3d=br["feat_3d"],
            looseness_emb=br["looseness_emb"],
            eff_loose=br["eff_loose"],
            eff_i3d_scale=float(br["eff_i3d_scale"]),
            want_i3d_taper=bool(br["want_i3d_taper"]),
            imprint3d_active_mask=br["imprint3d_active_mask"],
            mask_expert_gates=br["mask_expert_gates"],
            active_specialists=br["active_specialists"],
            active_sliders=br["active_sliders"],
            active_mask_experts=br["active_mask_experts"],
            rope_cs=rope_cs,
            find_kv_cache=find_kv_cache,
            scene_kv_cache=scene_kv_cache,
            scene_active_end=br.get("scene_active_end"),
            i3d_active_end=br.get("i3d_active_end"),
            patch_size=eff_p,
        )

    @torch.no_grad()
    def prepare_static_conditioning(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        x_dtype: torch.dtype,
        **kwargs: Any,
    ) -> "StaticConditioningCache":
        """Precompute all ODE-step-invariant conditioning (bridges, 3D imprint, scene, cross-attn KV, RoPE) ONCE."""
        br = self._prepare_branch_conditioning(batch_size, height, width, device, x_dtype, **kwargs)
        return self._build_static_cache_from_branch_dict(br)

    @torch.no_grad()
    def _pack_branch_dicts(self, branches: Sequence[Dict[str, Any]]) -> "StaticConditioningCache":
        """Pack K prepared CFG branches (`[pos, uncond, (neg)]`) into ONE bit-exact `[K*B]` StaticConditioningCache."""
        if len(branches) == 1:
            return self._build_static_cache_from_branch_dict(branches[0])

        b0 = branches[0]
        B = int(b0["batch_size"])
        K = len(branches)
        height = int(b0["height"])
        width = int(b0["width"])
        device = b0["device"]
        x_dtype = b0["x_dtype"]
        N_sp = height * width

        # 1. Pack `cond` + `cond_valid_mask` (pad along token dim with valid=False so cross-attn is bit-exact)
        conds = [br["cond"] for br in branches]
        if any(c is not None for c in conds):
            ref_c = next(c for c in conds if c is not None)
            max_lc = max(int(c.shape[1]) for c in conds if c is not None)
            c_dt = ref_c.dtype
            c_dim = int(ref_c.shape[-1])
            need_cmask = any(
                (br["cond_valid_mask"] is not None)
                or (br["cond"] is None)
                or (int(br["cond"].shape[1]) < max_lc)
                for br in branches
            )
            c_list: List[torch.Tensor] = []
            cm_list: List[torch.Tensor] = []
            for br in branches:
                c = br["cond"]
                cm = br["cond_valid_mask"]
                if c is None:
                    c_pad = torch.zeros((B, max_lc, c_dim), device=device, dtype=c_dt)
                    cm_pad = torch.zeros((B, max_lc), device=device, dtype=torch.bool)
                else:
                    lc = int(c.shape[1])
                    c_pad = F.pad(c.to(c_dt), (0, 0, 0, max_lc - lc)) if lc < max_lc else c.to(c_dt)
                    if need_cmask:
                        if cm is None:
                            cm_base = torch.ones((B, lc), device=device, dtype=torch.bool)
                        else:
                            cm_base = cm.to(device=device, dtype=torch.bool)
                        cm_pad = F.pad(cm_base, (0, max_lc - lc), value=False) if lc < max_lc else cm_base
                    else:
                        cm_pad = None
                c_list.append(c_pad)
                if need_cmask and cm_pad is not None:
                    cm_list.append(cm_pad)
            packed_cond: Optional[torch.Tensor] = torch.cat(c_list, dim=0)
            packed_cmask: Optional[torch.Tensor] = torch.cat(cm_list, dim=0) if need_cmask else None
        else:
            packed_cond = None
            packed_cmask = None
            max_lc = 0

        # 2. Pack Rotary FIND phases (branches with find_enabled=False receive exact 0.0 bound masks -> 0 carrier!)
        any_find = any(br["find_enabled"] for br in branches)
        if any_find and packed_cond is not None:
            ref_qp = next(br["query_phases"] for br in branches if br["find_enabled"])
            P = int(ref_qp.shape[-1])
            qp_list, kp_list, qbm_list, kbm_list = [], [], [], []
            for br in branches:
                if br["find_enabled"]:
                    qp_list.append(br["query_phases"].to(device=device, dtype=torch.float32))
                    kp_b = br["key_phases"].to(device=device, dtype=torch.float32)
                    lk = int(kp_b.shape[1])
                    kp_list.append(F.pad(kp_b, (0, 0, 0, max_lc - lk)) if lk < max_lc else kp_b)
                    qbm_b = (
                        torch.ones((B, N_sp), device=device, dtype=torch.float32)
                        if br["query_bound_mask"] is None
                        else br["query_bound_mask"].to(device=device, dtype=torch.float32)
                    )
                    kbm_b = (
                        torch.ones((B, lk), device=device, dtype=torch.float32)
                        if br["key_bound_mask"] is None
                        else br["key_bound_mask"].to(device=device, dtype=torch.float32)
                    )
                    qbm_list.append(qbm_b)
                    kbm_list.append(F.pad(kbm_b, (0, max_lc - lk), value=0.0) if lk < max_lc else kbm_b)
                else:
                    qp_list.append(torch.zeros((B, N_sp, P), device=device, dtype=torch.float32))
                    kp_list.append(torch.zeros((B, max_lc, P), device=device, dtype=torch.float32))
                    qbm_list.append(torch.zeros((B, N_sp), device=device, dtype=torch.float32))
                    kbm_list.append(torch.zeros((B, max_lc), device=device, dtype=torch.float32))
            packed_qp: Optional[torch.Tensor] = torch.cat(qp_list, dim=0)
            packed_kp: Optional[torch.Tensor] = torch.cat(kp_list, dim=0)
            packed_qbm: Optional[torch.Tensor] = torch.cat(qbm_list, dim=0)
            packed_kbm: Optional[torch.Tensor] = torch.cat(kbm_list, dim=0)
        else:
            packed_qp = packed_kp = packed_qbm = packed_kbm = None

        # 3. Pack SceneDoc — fast prefix slice when ONLY branch 0 (`pos`) uses SceneDoc (zero wasted uncond/neg FLOPs!)
        any_scene = any(br["use_scene"] for br in branches)
        scene_active_end: Optional[int] = None
        if any_scene:
            if branches[0]["use_scene"] and all(not br["use_scene"] for br in branches[1:]):
                br0 = branches[0]
                packed_sc = br0["scene_cond"]
                packed_sm = br0["scene_valid_mask"]
                packed_sg = br0["scene_global"]
                sc_scale = float(br0["eff_scene_scale"])
                scene_active_end = B
            else:
                ref_sc = next(br["scene_cond"] for br in branches if br["use_scene"])
                sc_scale = next(br["eff_scene_scale"] for br in branches if br["use_scene"])
                max_ms = max(int(br["scene_cond"].shape[1]) for br in branches if br["use_scene"])
                sc_dt = ref_sc.dtype
                sc_dim = int(ref_sc.shape[-1])
                any_sglob = any(br["use_scene"] and br["scene_global"] is not None for br in branches)
                sc_list, sm_list, sg_list = [], [], []
                for br in branches:
                    if br["use_scene"]:
                        sc_b = br["scene_cond"].to(sc_dt)
                        ms = int(sc_b.shape[1])
                        sc_list.append(F.pad(sc_b, (0, 0, 0, max_ms - ms)) if ms < max_ms else sc_b)
                        sm_base = (
                            torch.ones((B, ms), device=device, dtype=torch.bool)
                            if br["scene_valid_mask"] is None
                            else br["scene_valid_mask"].to(device=device, dtype=torch.bool)
                        )
                        sm_list.append(F.pad(sm_base, (0, max_ms - ms), value=False) if ms < max_ms else sm_base)
                        if any_sglob:
                            sg_b = br["scene_global"]
                            sg_list.append(
                                torch.zeros((B, sc_dim), device=device, dtype=sc_dt)
                                if sg_b is None
                                else sg_b.to(device=device, dtype=sc_dt)
                            )
                    else:
                        sc_list.append(torch.zeros((B, max_ms, sc_dim), device=device, dtype=sc_dt))
                        sm_list.append(torch.zeros((B, max_ms), device=device, dtype=torch.bool))
                        if any_sglob:
                            sg_list.append(torch.zeros((B, sc_dim), device=device, dtype=sc_dt))
                packed_sc = torch.cat(sc_list, dim=0)
                packed_sm = torch.cat(sm_list, dim=0)
                packed_sg = torch.cat(sg_list, dim=0) if any_sglob else None
        else:
            packed_sc = packed_sm = packed_sg = None
            sc_scale = 0.0

        # 4. Pack CoreImprint3D — fast prefix slice when ONLY branch 0 (`pos`) uses 3D Imprint
        any_i3d = any(br["use_i3d"] for br in branches)
        i3d_active_end: Optional[int] = None
        if any_i3d:
            if branches[0]["use_i3d"] and all(not br["use_i3d"] for br in branches[1:]):
                br0 = branches[0]
                packed_f3 = br0["feat_3d"]
                packed_lemb = br0["looseness_emb"]
                packed_loose = br0["eff_loose"]
                packed_am = br0["imprint3d_active_mask"]
                i3d_scale = float(br0["eff_i3d_scale"])
                want_taper = bool(br0["want_i3d_taper"])
                i3d_active_end = B
            else:
                ref_br = next(br for br in branches if br["use_i3d"])
                f3_ref = ref_br["feat_3d"]
                f3_dt = f3_ref.dtype
                f3_dim = int(f3_ref.shape[-1])
                i3d_scale = float(ref_br["eff_i3d_scale"])
                want_taper = bool(ref_br["want_i3d_taper"])
                has_lemb = ref_br["looseness_emb"] is not None
                f3_list, lemb_list, loose_list, am_list = [], [], [], []
                for br in branches:
                    if br["use_i3d"]:
                        f3_list.append(br["feat_3d"].to(f3_dt))
                        if has_lemb:
                            lemb_list.append(br["looseness_emb"])
                        el = br["eff_loose"]
                        if isinstance(el, torch.Tensor):
                            lt = el.to(device=device, dtype=torch.float32).reshape(-1)
                            if lt.numel() == 1:
                                lt = lt.expand(B)
                        else:
                            lt = torch.full((B,), float(el), device=device, dtype=torch.float32)
                        loose_list.append(lt)
                        am_b = (
                            torch.ones((B,), device=device, dtype=torch.float32)
                            if br["imprint3d_active_mask"] is None
                            else br["imprint3d_active_mask"].to(device=device, dtype=torch.float32).reshape(B)
                        )
                        am_list.append(am_b)
                    else:
                        f3_list.append(torch.zeros((B, N_sp, f3_dim), device=device, dtype=f3_dt))
                        if has_lemb:
                            lemb_list.append(torch.zeros_like(ref_br["looseness_emb"]))
                        loose_list.append(torch.zeros((B,), device=device, dtype=torch.float32))
                        am_list.append(torch.zeros((B,), device=device, dtype=torch.float32))
                packed_f3 = torch.cat(f3_list, dim=0)
                packed_lemb = torch.cat(lemb_list, dim=0) if has_lemb else None
                packed_loose = torch.cat(loose_list, dim=0)
                packed_am = torch.cat(am_list, dim=0)
        else:
            packed_f3 = packed_lemb = packed_am = None
            packed_loose = 0.0
            i3d_scale = 0.0
            want_taper = False

        # 5. Pack mask expert gates
        packed_me_gates: Dict[str, Optional[torch.Tensor]] = {}
        for ename in b0["active_mask_experts"]:
            g_vals = [br["mask_expert_gates"].get(ename) for br in branches]
            if all(g is None for g in g_vals):
                packed_me_gates[ename] = None
            else:
                packed_me_gates[ename] = torch.cat(
                    [
                        torch.ones((B, N_sp), device=device, dtype=torch.float32) if g is None else g
                        for g in g_vals
                    ],
                    dim=0,
                )

        merged = {
            "batch_size": K * B,
            "height": height,
            "width": width,
            "patch_size": int(b0.get("patch_size", 2)),
            "device": device,
            "x_dtype": x_dtype,
            "cond": packed_cond,
            "cond_valid_mask": packed_cmask,
            "query_phases": packed_qp,
            "key_phases": packed_kp,
            "query_bound_mask": packed_qbm,
            "key_bound_mask": packed_kbm,
            "find_enabled": any_find,
            "scene_cond": packed_sc,
            "scene_valid_mask": packed_sm,
            "scene_global": packed_sg,
            "eff_scene_scale": sc_scale,
            "use_scene": any_scene,
            "scene_active_end": scene_active_end,
            "use_i3d": any_i3d,
            "i3d_active_end": i3d_active_end,
            "feat_3d": packed_f3,
            "looseness_emb": packed_lemb,
            "eff_loose": packed_loose,
            "eff_i3d_scale": i3d_scale,
            "want_i3d_taper": want_taper,
            "imprint3d_active_mask": packed_am,
            "mask_expert_gates": packed_me_gates,
            "active_specialists": b0["active_specialists"],
            "active_sliders": b0["active_sliders"],
            "active_mask_experts": b0["active_mask_experts"],
        }
        return self._build_static_cache_from_branch_dict(merged)

    @torch.no_grad()
    def forward_cached(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cache: "StaticConditioningCache",
        *,
        return_imprint3d_pred: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Fast ODE-step forward reusing `StaticConditioningCache` (bit-exact with `forward()`, skips all bridges & K/V)."""
        _, patch_in_mod, patch_out_mod, rope_mod, _, i3d_sub = self._resolve_patch_boundary(cache.patch_size)
        h = patch_in_mod(x_t)
        t_emb = self.time_embed(t)

        cond_t_i3d: Optional[torch.Tensor] = None
        sigma_gate_i3d: Optional[torch.Tensor] = None
        i3d_end = cache.i3d_active_end
        sc_end = cache.scene_active_end
        if cache.use_i3d:
            B_i3d = int(i3d_end) if (i3d_end is not None and i3d_end < x_t.shape[0]) else x_t.shape[0]
            t_i3d = t[:B_i3d]
            t_emb_i3d = t_emb[:B_i3d]
            cond_t_i3d = (
                t_emb_i3d.to(cache.looseness_emb.dtype) + cache.looseness_emb
                if cache.looseness_emb is not None
                else t_emb_i3d
            )
            cfg3d = self.imprint3d_config
            if cache.want_i3d_taper and cfg3d is not None:
                sigma_gate_i3d = looseness_sigma_gate(
                    t_i3d,
                    cache.eff_loose,
                    lo_base=cfg3d.taper_lo_base,
                    lo_slope=cfg3d.taper_lo_slope,
                    hi_base=cfg3d.taper_hi_base,
                    hi_slope=cfg3d.taper_hi_slope,
                    amp_min=float(getattr(cfg3d, "taper_amp_min", 0.70)),
                )
            if cache.imprint3d_active_mask is not None:
                am = cache.imprint3d_active_mask.to(device=x_t.device, dtype=torch.float32).reshape(B_i3d, 1, 1)
                sigma_gate_i3d = am if sigma_gate_i3d is None else (sigma_gate_i3d * am)

            if "early" in self.imprint3d_injectors:
                if B_i3d < h.shape[0]:
                    h_e = self.imprint3d_injectors["early"](
                        h[:B_i3d],
                        cache.feat_3d,
                        cond_time_emb=cond_t_i3d,
                        sigma_gate=sigma_gate_i3d,
                        scale=cache.eff_i3d_scale,
                        return_delta=False,
                    )
                    h = torch.cat((h_e, h[B_i3d:]), dim=0)
                else:
                    h = self.imprint3d_injectors["early"](
                        h,
                        cache.feat_3d,
                        cond_time_emb=cond_t_i3d,
                        sigma_gate=sigma_gate_i3d,
                        scale=cache.eff_i3d_scale,
                        return_delta=False,
                    )

        h_mid_for_3d: Optional[torch.Tensor] = None
        crme_routings: Dict[str, Any] = {}
        crme_scene_c = (
            cache.scene_cond[:sc_end]
            if (cache.use_scene and cache.scene_cond is not None and sc_end is not None and sc_end < h.shape[0])
            else (cache.scene_cond if cache.use_scene else None)
        )
        crme_scene_m = (
            cache.scene_valid_mask[:sc_end]
            if (
                cache.use_scene
                and cache.scene_valid_mask is not None
                and sc_end is not None
                and sc_end < h.shape[0]
            )
            else (cache.scene_valid_mask if cache.use_scene else None)
        )
        for idx, blk in enumerate(self.blocks):
            sidx = str(idx)
            h, _ = blk(
                h,
                t_emb,
                rope_mod,
                cache.height,
                cache.width,
                cond=cache.cond,
                query_phases=cache.query_phases,
                key_phases=cache.key_phases,
                query_bound_mask=cache.query_bound_mask,
                key_bound_mask=cache.key_bound_mask,
                cond_valid_mask=cache.cond_valid_mask,
                find_enabled=cache.find_enabled,
                return_find_attn=False,
                rope_cs=cache.rope_cs,
                cached_find_kv=cache.find_kv_cache.get(idx),
            )
            if cache.use_scene and sidx in self.scene_conditioners:
                if sc_end is not None and sc_end < h.shape[0]:
                    h_sc = self.scene_conditioners[sidx](
                        h[:sc_end],
                        scene_cond=cache.scene_cond,
                        scene_valid_mask=cache.scene_valid_mask,
                        scene_global=cache.scene_global,
                        t_emb=t_emb[:sc_end],
                        scale=cache.eff_scene_scale,
                        cached_kv=cache.scene_kv_cache.get(sidx),
                    )
                    h = torch.cat((h_sc, h[sc_end:]), dim=0)
                else:
                    h = self.scene_conditioners[sidx](
                        h,
                        scene_cond=cache.scene_cond,
                        scene_valid_mask=cache.scene_valid_mask,
                        scene_global=cache.scene_global,
                        t_emb=t_emb,
                        scale=cache.eff_scene_scale,
                        cached_kv=cache.scene_kv_cache.get(sidx),
                    )

            if idx == self.imprint3d_mid_layer_idx and return_imprint3d_pred and i3d_sub is not None:
                h_mid_for_3d = h

            if cache.use_i3d and sidx in self.imprint3d_injectors:
                if i3d_end is not None and i3d_end < h.shape[0]:
                    h_i = self.imprint3d_injectors[sidx](
                        h[:i3d_end],
                        cache.feat_3d,
                        cond_time_emb=cond_t_i3d,
                        sigma_gate=sigma_gate_i3d,
                        scale=cache.eff_i3d_scale,
                        return_delta=False,
                    )
                    h = torch.cat((h_i, h[i3d_end:]), dim=0)
                else:
                    h = self.imprint3d_injectors[sidx](
                        h,
                        cache.feat_3d,
                        cond_time_emb=cond_t_i3d,
                        sigma_gate=sigma_gate_i3d,
                        scale=cache.eff_i3d_scale,
                        return_delta=False,
                    )

            for sname in cache.active_specialists:
                scale = self.specialist_scales.get(sname, 1.0)
                if scale != 0.0 and sidx in self.specialists[sname]:
                    h = self.specialists[sname][sidx](
                        h,
                        t_emb=t_emb,
                        cond=cache.cond,
                        query_phases=cache.query_phases,
                        key_phases=cache.key_phases,
                        query_bound_mask=cache.query_bound_mask,
                        key_bound_mask=cache.key_bound_mask,
                        cond_valid_mask=cache.cond_valid_mask,
                        scale=scale,
                    )
            for lname in cache.active_sliders:
                alpha = self.slider_alphas.get(lname, 1.0)
                if alpha != 0.0 and sidx in self.sliders[lname]:
                    h = self.sliders[lname][sidx](h, t_emb=t_emb, alpha=alpha)
            for ename in cache.active_mask_experts:
                escale = self.mask_expert_scales.get(ename, 1.0)
                if escale != 0.0 and ename in self.mask_experts and sidx in self.mask_experts[ename]:
                    h = self.mask_experts[ename][sidx](
                        h,
                        t_emb=t_emb,
                        cond=cache.cond,
                        cond_valid_mask=cache.cond_valid_mask,
                        write_mask=cache.mask_expert_gates.get(ename),
                        scale=escale,
                    )
            if self.causal_expansions:
                for cname, cexp in self.causal_expansions.items():
                    cscale = self.causal_expansion_scales.get(cname, 1.0)
                    if (not cexp.enabled) or cscale == 0.0:
                        continue
                    if idx == cexp.config.gate_layer_idx:
                        crme_routings[cname] = cexp.compute_routing(
                            h,
                            t,
                            t_emb,
                            cache.height,
                            cache.width,
                            cond=cache.cond,
                            cond_valid_mask=cache.cond_valid_mask,
                        )
                    if sidx in cexp.layers and cname in crme_routings:
                        h = cexp.forward_layer(
                            sidx,
                            h,
                            routing=crme_routings[cname],
                            t_emb=t_emb,
                            cond=cache.cond,
                            cond_valid_mask=cache.cond_valid_mask,
                            scene_cond=crme_scene_c,
                            scene_valid_mask=crme_scene_m,
                            scale=cscale,
                        )

        if self._capture_post_blocks_h:
            self._last_post_blocks_h = h

        with fp32_guard(h.device):
            w_dt = self.final_ada.weight.dtype
            hf = h.to(dtype=w_dt)
            tf = t_emb.to(dtype=w_dt)
            shift_f, scale_f = self.final_ada(F.silu(tf)).chunk(2, dim=-1)
            hf = self.final_norm(hf) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]
            v_pred = patch_out_mod(hf.to(dtype=patch_out_mod.weight.dtype))

        pred_3d: Optional[Dict[str, torch.Tensor]] = None
        if return_imprint3d_pred and i3d_sub is not None and h_mid_for_3d is not None:
            pred_3d = i3d_sub(h_mid_for_3d, cache.height, cache.width)
        return v_pred, pred_3d

    def _forward_core(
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
        cond_bridge_scale: Optional[float] = None,
        scene_fusion_scale: Optional[float] = None,
        domain_masks: Optional[Dict[str, torch.Tensor]] = None,
        active_mask_experts: Optional[Sequence[str]] = None,
        imprint3d_undertone: Optional[torch.Tensor] = None,
        imprint3d_looseness: Optional[torch.Tensor | float] = None,
        imprint3d_scale: Optional[float] = None,
        imprint3d_active_mask: Optional[torch.Tensor] = None,
        imprint3d_use_taper: Optional[bool] = None,
        imprint3d_token_cluster_map: Optional[torch.Tensor] = None,
        scene_blob_assign_mask: Optional[torch.Tensor] = None,
        scene_blob_coop_scale: Optional[float] = None,
        return_imprint3d_pred: bool = False,
        return_imprint3d_writes: bool = False,
        token_indices: Optional[torch.Tensor] = None,
        patch_size: Optional[int] = None,
    ) -> Tuple[
        torch.Tensor,
        Dict[int, torch.Tensor],
        Optional[Dict[str, torch.Tensor]],
        Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    ]:
        _, patch_in_mod, patch_out_mod, rope_mod, i3d_enc, i3d_sub = self._resolve_patch_boundary(patch_size)
        full_tokens = int(height) * int(width)
        if token_indices is None:
            if x_t.shape[1] != full_tokens:
                raise ValueError(f"x_t tokens ({x_t.shape[1]}) != height*width ({full_tokens})")
        else:
            n_keep = int(token_indices.shape[-1])
            if x_t.shape[1] == full_tokens and n_keep != full_tokens:
                x_t = self._gather_spatial_tokens(x_t, token_indices, full_tokens)
            elif x_t.shape[1] != n_keep:
                raise ValueError(
                    f"x_t tokens ({x_t.shape[1]}) must match token_indices ({n_keep}) or height*width ({full_tokens})"
                )
            query_phases = self._gather_spatial_tokens(query_phases, token_indices, full_tokens)
            query_bound_mask = self._gather_spatial_tokens(query_bound_mask, token_indices, full_tokens)

        h = patch_in_mod(x_t)
        t_emb = self.time_embed(t)
        rope_cs = rope_mod.cos_sin_2d(height, width, x_t.device, token_indices=token_indices)

        eff_scene_scale = self.scene_scale if scene_scale is None else float(scene_scale)
        eff_fusion_scale = eff_scene_scale if scene_fusion_scale is None else float(scene_fusion_scale)
        eff_cb_scale = self.cond_bridge_scale if cond_bridge_scale is None else float(cond_bridge_scale)
        eff_i3d_scale = self.imprint3d_scale if imprint3d_scale is None else float(imprint3d_scale)
        eff_coop_scale = self.scene_blob_coop_scale if scene_blob_coop_scale is None else float(scene_blob_coop_scale)

        # Permanent Core 3D Imprint shared encoding (bit-exact early skip when absent or scale == 0.0)
        use_i3d = (
            (i3d_enc is not None)
            and (len(self.imprint3d_injectors) > 0)
            and (imprint3d_undertone is not None)
            and (eff_i3d_scale != 0.0)
        )
        feat_3d: Optional[torch.Tensor] = None
        cond_t_i3d: Optional[torch.Tensor] = None
        sigma_gate_i3d: Optional[torch.Tensor] = None
        writes_3d: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

        if use_i3d:
            B = x_t.shape[0]
            eff_loose = self.imprint3d_looseness if imprint3d_looseness is None else imprint3d_looseness
            feat_3d = i3d_enc(imprint3d_undertone, height, width, looseness=eff_loose)
            if feat_3d.shape[0] == 1 and B > 1:
                feat_3d = feat_3d.expand(B, -1, -1)

            # Causal Scene-Control <-> 3D Blob Cooperation Bridge (runs BEFORE AnimaCondBridge & injectors!)
            # Three independent bit-exact 0.0 skips: scene_scale, imprint3d_scale, and scene_blob_coop_scale.
            if (
                self.scene_blob_bridge is not None
                and scene_cond is not None
                and eff_scene_scale != 0.0
                and eff_coop_scale != 0.0
            ):
                feat_3d, scene_cond, scene_global, _ = self.scene_blob_bridge(
                    feat_3d,
                    scene_cond,
                    gh=height,
                    gw=width,
                    token_cluster_map=imprint3d_token_cluster_map,
                    undertone_fallback=imprint3d_undertone,
                    scene_valid_mask=scene_valid_mask,
                    scene_global=scene_global,
                    blob_to_scene_mask=scene_blob_assign_mask,
                    active_mask=imprint3d_active_mask,
                    coop_scale=eff_coop_scale,
                    return_attn=False,
                )

            cond_t_i3d = t_emb
            if self.imprint3d_looseness_embed is not None:
                l_emb = self.imprint3d_looseness_embed(eff_loose, B, x_t.device)
                cond_t_i3d = t_emb.to(l_emb.dtype) + l_emb
            cfg3d = self.imprint3d_config
            want_taper = (
                bool(cfg3d.use_looseness_taper)
                if (imprint3d_use_taper is None and cfg3d is not None)
                else bool(imprint3d_use_taper)
            )
            if want_taper and cfg3d is not None:
                sigma_gate_i3d = looseness_sigma_gate(
                    t,
                    eff_loose,
                    lo_base=cfg3d.taper_lo_base,
                    lo_slope=cfg3d.taper_lo_slope,
                    hi_base=cfg3d.taper_hi_base,
                    hi_slope=cfg3d.taper_hi_slope,
                    amp_min=float(getattr(cfg3d, "taper_amp_min", 0.70)),
                )
            if imprint3d_active_mask is not None:
                am = imprint3d_active_mask.to(device=x_t.device, dtype=torch.float32).reshape(B, 1, 1)
                sigma_gate_i3d = am if sigma_gate_i3d is None else (sigma_gate_i3d * am)

        if self.cond_bridge is not None and cond is not None and eff_cb_scale != 0.0:
            cond = self.cond_bridge(
                cond,
                cond_valid_mask=cond_valid_mask,
                scale=eff_cb_scale,
                scene_cond=scene_cond,
                scene_valid_mask=scene_valid_mask,
                scene_global=scene_global,
                scene_fusion_scale=eff_fusion_scale,
            )

        # Direct full-sequence Scene/Cond <-> 3D Blob cooperation when no separate scene_cond stream is passed
        # (couples 3D blob slots directly with pretrained full-sequence Lucia 2B tokens — zero mean-pooling!)
        if (
            use_i3d
            and self.scene_blob_bridge is not None
            and scene_cond is None
            and cond is not None
            and eff_coop_scale != 0.0
            and int(self.scene_blob_bridge.scene_dim) == int(self.config.cond_dim)
        ):
            feat_3d, cond, _, _ = self.scene_blob_bridge(
                feat_3d,
                cond,
                gh=height,
                gw=width,
                token_cluster_map=imprint3d_token_cluster_map,
                undertone_fallback=imprint3d_undertone,
                scene_valid_mask=cond_valid_mask,
                scene_global=None,
                blob_to_scene_mask=scene_blob_assign_mask,
                active_mask=imprint3d_active_mask,
                coop_scale=eff_coop_scale,
                return_attn=False,
            )

        if token_indices is not None and feat_3d is not None:
            feat_3d = self._gather_spatial_tokens(feat_3d, token_indices, full_tokens)

        if use_i3d and "early" in self.imprint3d_injectors:
            h_before = h
            res_e = self.imprint3d_injectors["early"](
                h,
                feat_3d,
                cond_time_emb=cond_t_i3d,
                sigma_gate=sigma_gate_i3d,
                scale=eff_i3d_scale,
                return_delta=return_imprint3d_writes,
            )
            if return_imprint3d_writes:
                h, d_e = res_e
                if d_e is not None:
                    writes_3d["early"] = (d_e, h_before)
            else:
                h = res_e

        spec_names = list(self.specialists.keys()) if active_specialists is None else list(active_specialists)
        slider_names = list(self.sliders.keys()) if active_sliders is None else list(active_sliders)
        mask_expert_names = (
            list(self.mask_experts.keys()) if active_mask_experts is None else list(active_mask_experts)
        )
        mask_expert_gates = (
            self._resolve_mask_expert_gates(mask_expert_names, domain_masks, x_t.shape[0], height, width, x_t.device)
            if mask_expert_names
            else {}
        )
        if token_indices is not None and mask_expert_gates:
            mask_expert_gates = {
                k: self._gather_spatial_tokens(v, token_indices, full_tokens) for k, v in mask_expert_gates.items()
            }
        use_scene = (scene_cond is not None) and (eff_scene_scale != 0.0) and (len(self.scene_conditioners) > 0)
        use_ckpt = self.training and self.gradient_checkpointing and (not return_find_attns)
        ckpt_every = max(1, int(getattr(self, "gradient_checkpointing_every", 1)))
        is_full_grid = (h.shape[1] == full_tokens) and (token_indices is None)

        find_attns: Dict[int, torch.Tensor] = {}
        h_mid_for_3d: Optional[torch.Tensor] = None
        crme_routings: Dict[str, Any] = {}
        for idx, blk in enumerate(self.blocks):
            sidx = str(idx)
            sc_mod = self.scene_conditioners[sidx] if (use_scene and sidx in self.scene_conditioners) else None
            if use_ckpt and (idx % ckpt_every == 0):
                def _run_blk(
                    h_in: torch.Tensor,
                    t_in: torch.Tensor,
                    c_in: Optional[torch.Tensor],
                    qp_in: Optional[torch.Tensor],
                    kp_in: Optional[torch.Tensor],
                    qbm_in: Optional[torch.Tensor],
                    kbm_in: Optional[torch.Tensor],
                    cvm_in: Optional[torch.Tensor],
                    sc_in: Optional[torch.Tensor],
                    svm_in: Optional[torch.Tensor],
                    sg_in: Optional[torch.Tensor],
                    rc_in: torch.Tensor,
                    rs_in: torch.Tensor,
                    _blk: FlowDiTBlock = blk,
                    _sc_mod: Optional[nn.Module] = sc_mod,
                ) -> torch.Tensor:
                    out_h, _ = _blk(
                        h_in,
                        t_in,
                        rope_mod,
                        height,
                        width,
                        cond=c_in,
                        query_phases=qp_in,
                        key_phases=kp_in,
                        query_bound_mask=qbm_in,
                        key_bound_mask=kbm_in,
                        cond_valid_mask=cvm_in,
                        find_enabled=find_enabled,
                        return_find_attn=False,
                        rope_cs=(rc_in, rs_in),
                    )
                    if _sc_mod is not None and sc_in is not None:
                        out_h = _sc_mod(
                            out_h,
                            scene_cond=sc_in,
                            scene_valid_mask=svm_in,
                            scene_global=sg_in,
                            t_emb=t_in,
                            scale=eff_scene_scale,
                        )
                    return out_h

                h = torch.utils.checkpoint.checkpoint(
                    _run_blk,
                    h,
                    t_emb,
                    cond,
                    query_phases,
                    key_phases,
                    query_bound_mask,
                    key_bound_mask,
                    cond_valid_mask,
                    scene_cond,
                    scene_valid_mask,
                    scene_global,
                    rope_cs[0],
                    rope_cs[1],
                    use_reentrant=False,
                )
                fa = None
            else:
                h, fa = blk(
                    h,
                    t_emb,
                    rope_mod,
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
                    rope_cs=rope_cs,
                )
                if sc_mod is not None:
                    h = sc_mod(
                        h,
                        scene_cond=scene_cond,
                        scene_valid_mask=scene_valid_mask,
                        scene_global=scene_global,
                        t_emb=t_emb,
                        scale=eff_scene_scale,
                    )
            if fa is not None:
                find_attns[idx] = fa

            # Capture mid-layer spine representation BEFORE mid-layer 3D injection (enables blind RGB 3D!)
            if (
                is_full_grid
                and idx == self.imprint3d_mid_layer_idx
                and return_imprint3d_pred
                and i3d_sub is not None
            ):
                h_mid_for_3d = h

            # Mid / Late Core 3D Imprint injection
            if use_i3d and sidx in self.imprint3d_injectors:
                h_before = h
                res_l = self.imprint3d_injectors[sidx](
                    h,
                    feat_3d,
                    cond_time_emb=cond_t_i3d,
                    sigma_gate=sigma_gate_i3d,
                    scale=eff_i3d_scale,
                    return_delta=return_imprint3d_writes,
                )
                if return_imprint3d_writes:
                    h, d_l = res_l
                    if d_l is not None:
                        writes_3d[sidx] = (d_l, h_before)
                else:
                    h = res_l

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
            for ename in mask_expert_names:
                escale = self.mask_expert_scales.get(ename, 1.0)
                if escale != 0.0 and ename in self.mask_experts and sidx in self.mask_experts[ename]:
                    h = self.mask_experts[ename][sidx](
                        h,
                        t_emb=t_emb,
                        cond=cond,
                        cond_valid_mask=cond_valid_mask,
                        write_mask=mask_expert_gates.get(ename),
                        scale=escale,
                    )
            if self.causal_expansions and is_full_grid:
                for cname, cexp in self.causal_expansions.items():
                    cscale = self.causal_expansion_scales.get(cname, 1.0)
                    if (not cexp.enabled) or cscale == 0.0:
                        continue
                    if idx == cexp.config.gate_layer_idx:
                        crme_routings[cname] = cexp.compute_routing(
                            h,
                            t,
                            t_emb,
                            height,
                            width,
                            cond=cond,
                            cond_valid_mask=cond_valid_mask,
                            domain_masks=domain_masks,
                        )
                    if sidx in cexp.layers and cname in crme_routings:
                        h = cexp.forward_layer(
                            sidx,
                            h,
                            routing=crme_routings[cname],
                            t_emb=t_emb,
                            cond=cond,
                            cond_valid_mask=cond_valid_mask,
                            scene_cond=(scene_cond if use_scene else None),
                            scene_valid_mask=(scene_valid_mask if use_scene else None),
                            scale=cscale,
                        )

        if self._capture_post_blocks_h:
            self._last_post_blocks_h = h

        # Keep final velocity readout strictly in fp32 when master weights are fp32 (prevents VAE channel quantization),
        # while still supporting pure-bf16/fp16 inference casts without dtype mismatch.
        with fp32_guard(h.device):
            w_dt = self.final_ada.weight.dtype
            hf = h.to(dtype=w_dt)
            tf = t_emb.to(dtype=w_dt)
            shift_f, scale_f = self.final_ada(F.silu(tf)).chunk(2, dim=-1)
            hf = self.final_norm(hf) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]
            v_pred = patch_out_mod(hf.to(dtype=patch_out_mod.weight.dtype))

        pred_3d: Optional[Dict[str, torch.Tensor]] = None
        if is_full_grid and return_imprint3d_pred and i3d_sub is not None and h_mid_for_3d is not None:
            pred_3d = i3d_sub(h_mid_for_3d, height, width)
        return v_pred, find_attns, pred_3d, writes_3d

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
        cond_bridge_scale: Optional[float] = None,
        scene_fusion_scale: Optional[float] = None,
        domain_masks: Optional[Dict[str, torch.Tensor]] = None,
        active_mask_experts: Optional[Sequence[str]] = None,
        imprint3d_undertone: Optional[torch.Tensor] = None,
        imprint3d_looseness: Optional[torch.Tensor | float] = None,
        imprint3d_scale: Optional[float] = None,
        imprint3d_active_mask: Optional[torch.Tensor] = None,
        imprint3d_use_taper: Optional[bool] = None,
        imprint3d_token_cluster_map: Optional[torch.Tensor] = None,
        scene_blob_assign_mask: Optional[torch.Tensor] = None,
        scene_blob_coop_scale: Optional[float] = None,
        token_indices: Optional[torch.Tensor] = None,
        patch_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        """Predict Rectified Flow velocity v(x_t, t) with shape (B, N_tokens, patch_dim)."""
        v_pred, find_attns, _, _ = self._forward_core(
            x_t=x_t,
            t=t,
            height=height,
            width=width,
            cond=cond,
            query_phases=query_phases,
            key_phases=key_phases,
            query_bound_mask=query_bound_mask,
            key_bound_mask=key_bound_mask,
            cond_valid_mask=cond_valid_mask,
            find_enabled=find_enabled,
            active_specialists=active_specialists,
            active_sliders=active_sliders,
            return_find_attns=return_find_attns,
            scene_cond=scene_cond,
            scene_valid_mask=scene_valid_mask,
            scene_global=scene_global,
            scene_scale=scene_scale,
            cond_bridge_scale=cond_bridge_scale,
            scene_fusion_scale=scene_fusion_scale,
            domain_masks=domain_masks,
            active_mask_experts=active_mask_experts,
            imprint3d_undertone=imprint3d_undertone,
            imprint3d_looseness=imprint3d_looseness,
            imprint3d_scale=imprint3d_scale,
            imprint3d_active_mask=imprint3d_active_mask,
            imprint3d_use_taper=imprint3d_use_taper,
            imprint3d_token_cluster_map=imprint3d_token_cluster_map,
            scene_blob_assign_mask=scene_blob_assign_mask,
            scene_blob_coop_scale=scene_blob_coop_scale,
            return_imprint3d_pred=False,
            return_imprint3d_writes=False,
            token_indices=token_indices,
            patch_size=patch_size,
        )
        return v_pred, find_attns

    def forward_with_imprint3d(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        height: int,
        width: int,
        cond: Optional[torch.Tensor] = None,
        *,
        cond_valid_mask: Optional[torch.Tensor] = None,
        query_phases: Optional[torch.Tensor] = None,
        key_phases: Optional[torch.Tensor] = None,
        query_bound_mask: Optional[torch.Tensor] = None,
        key_bound_mask: Optional[torch.Tensor] = None,
        find_enabled: bool = False,
        imprint3d_undertone: Optional[torch.Tensor] = None,
        imprint3d_looseness: Optional[torch.Tensor | float] = None,
        imprint3d_scale: Optional[float] = None,
        imprint3d_active_mask: Optional[torch.Tensor] = None,
        imprint3d_use_taper: Optional[bool] = None,
        imprint3d_token_cluster_map: Optional[torch.Tensor] = None,
        scene_blob_assign_mask: Optional[torch.Tensor] = None,
        scene_blob_coop_scale: Optional[float] = None,
        return_imprint3d_pred: bool = True,
        return_imprint3d_writes: bool = False,
        scene_cond: Optional[torch.Tensor] = None,
        scene_valid_mask: Optional[torch.Tensor] = None,
        scene_global: Optional[torch.Tensor] = None,
        scene_scale: Optional[float] = None,
        cond_bridge_scale: Optional[float] = None,
        scene_fusion_scale: Optional[float] = None,
        token_indices: Optional[torch.Tensor] = None,
        patch_size: Optional[int] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[Dict[str, torch.Tensor]],
        Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    ]:
        """Explicit Core-3D forward returning `(v_pred, pred_3d, writes_3d)` with zero hidden state."""
        v_pred, _, pred_3d, writes_3d = self._forward_core(
            x_t=x_t,
            t=t,
            height=height,
            width=width,
            cond=cond,
            query_phases=query_phases,
            key_phases=key_phases,
            query_bound_mask=query_bound_mask,
            key_bound_mask=key_bound_mask,
            cond_valid_mask=cond_valid_mask,
            find_enabled=find_enabled,
            scene_cond=scene_cond,
            scene_valid_mask=scene_valid_mask,
            scene_global=scene_global,
            scene_scale=scene_scale,
            cond_bridge_scale=cond_bridge_scale,
            scene_fusion_scale=scene_fusion_scale,
            imprint3d_undertone=imprint3d_undertone,
            imprint3d_looseness=imprint3d_looseness,
            imprint3d_scale=imprint3d_scale,
            imprint3d_active_mask=imprint3d_active_mask,
            imprint3d_use_taper=imprint3d_use_taper,
            imprint3d_token_cluster_map=imprint3d_token_cluster_map,
            scene_blob_assign_mask=scene_blob_assign_mask,
            scene_blob_coop_scale=scene_blob_coop_scale,
            return_imprint3d_pred=return_imprint3d_pred,
            return_imprint3d_writes=return_imprint3d_writes,
            token_indices=token_indices,
            patch_size=patch_size,
        )
        return v_pred, pred_3d, writes_3d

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
        flow_shift: Optional[float] = None,
        grad_weight: float = 0.0,
        patch_size: int = 2,
        cond_bridge_scale: Optional[float] = None,
        scene_fusion_scale: Optional[float] = None,
        domain_masks: Optional[Dict[str, torch.Tensor]] = None,
        active_mask_experts: Optional[Sequence[str]] = None,
        token_indices: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Rectified Flow velocity MSE + linear x0 supervision + optional 2D spatial-gradient loss."""
        B = x0.shape[0]
        full_tokens = int(height) * int(width)
        eff_shift = float(self.config.flow_shift if flow_shift is None else flow_shift)
        with fp32_guard(x0.device):
            x0_f = x0.float()
            if t is None:
                if t_sampling == "logit_normal":
                    t = torch.sigmoid(torch.randn(B, device=x0.device, dtype=torch.float32))
                else:
                    t = torch.rand(B, device=x0.device, dtype=torch.float32)
                if eff_shift != 1.0:
                    t = (eff_shift * t) / (1.0 + (eff_shift - 1.0) * t)
                t = t.clamp(1e-3, 1.0 - 1e-3)
            else:
                t = t.float()
            if noise is None:
                noise_f = torch.randn_like(x0_f)
            else:
                noise_f = noise.float()

            t_view = t[:, None, None]
            x_t_f = (1.0 - t_view) * x0_f + t_view * noise_f
            v_target = noise_f - x0_f
            if token_indices is not None:
                x0_eval = self._gather_spatial_tokens(x0_f, token_indices, full_tokens)
                x_t_eval = self._gather_spatial_tokens(x_t_f, token_indices, full_tokens)
                v_tgt_eval = self._gather_spatial_tokens(v_target, token_indices, full_tokens)
            else:
                x0_eval = x0_f
                x_t_eval = x_t_f
                v_tgt_eval = v_target

        fwd_p = 1 if (int(patch_size) == 1 and self.has_dual_patch_p1) else None
        v_pred, _ = self.forward(
            x_t_eval.to(x0.dtype),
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
            cond_bridge_scale=cond_bridge_scale,
            scene_fusion_scale=scene_fusion_scale,
            domain_masks=domain_masks,
            active_mask_experts=active_mask_experts,
            token_indices=token_indices,
            patch_size=fwd_p,
        )
        with fp32_guard(x0.device):
            vp_f = v_pred.float()
            v_loss = F.mse_loss(vp_f, v_tgt_eval)
            x0_pred = x_t_eval - t_view * vp_f
            x0_loss = F.mse_loss(x0_pred, x0_eval)
            total = v_loss + float(x0_weight) * x0_loss

            grad_loss = v_loss.new_zeros(())
            if float(grad_weight) > 0.0 and token_indices is None and vp_f.shape[1] == full_tokens:
                p = int(patch_size)
                c = vp_f.shape[-1] // (p * p)
                vp = vp_f.view(B, height, width, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, c, height * p, width * p)
                vt = v_tgt_eval.view(B, height, width, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, c, height * p, width * p)
                dx_l = F.mse_loss(vp[:, :, :, 1:] - vp[:, :, :, :-1], vt[:, :, :, 1:] - vt[:, :, :, :-1])
                dy_l = F.mse_loss(vp[:, :, 1:, :] - vp[:, :, :-1, :], vt[:, :, 1:, :] - vt[:, :, :-1, :])
                grad_loss = 0.5 * (dx_l + dy_l)
                total = total + float(grad_weight) * grad_loss

        return {
            "loss": total,
            "v_loss": v_loss,
            "x0_loss": x0_loss,
            "grad_loss": grad_loss,
            "v_pred": v_pred,
            "x_t": x_t_eval,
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
        flow_shift: Optional[float] = None,
        cond_bridge_scale: Optional[float] = None,
        scene_fusion_scale: Optional[float] = None,
        domain_masks: Optional[Dict[str, torch.Tensor]] = None,
        uncond_domain_masks: Optional[Dict[str, torch.Tensor]] = None,
        active_mask_experts: Optional[Sequence[str]] = None,
        # Optional CoreImprint3D & SceneBlobBridge inputs (supported directly inside cached/batched ODE!)
        imprint3d_undertone: Optional[torch.Tensor] = None,
        imprint3d_looseness: Optional[torch.Tensor | float] = None,
        imprint3d_scale: Optional[float] = None,
        imprint3d_active_mask: Optional[torch.Tensor] = None,
        imprint3d_use_taper: Optional[bool] = None,
        imprint3d_token_cluster_map: Optional[torch.Tensor] = None,
        scene_blob_assign_mask: Optional[torch.Tensor] = None,
        scene_blob_coop_scale: Optional[float] = None,
        # Optional Negative-Prompting & Calibrated Guidance (APG + CFG-Zero* + Interval-CFG)
        neg_cond: Optional[torch.Tensor] = None,
        neg_valid_mask: Optional[torch.Tensor] = None,
        neg_scene_cond: Optional[torch.Tensor] = None,
        neg_scene_valid_mask: Optional[torch.Tensor] = None,
        neg_scene_global: Optional[torch.Tensor] = None,
        neg_scale: Optional[float] = None,
        guidance_mode: str = "standard",
        apg_eta: float = 0.0,
        apg_neg_eta: Optional[float] = None,
        apg_norm_cap: float = 2.5,
        apg_momentum: float = 0.0,
        cfg_zero_star: bool = False,
        cfg_zero_init_t: float = 1.0,
        cfg_interval: Optional[Tuple[float, float]] = None,
        # Fast Inference Engine toggles (bit-exact with legacy serial uncached mode!)
        batch_cfg: bool = True,
        use_static_cache: bool = True,
        # Optional Dual-Patch (FlexiViT) controls: pure `patch_size=1|2`, or hybrid `p=2 -> p=1` when `p1_switch_t` is set
        patch_size: Optional[int] = None,
        p1_switch_t: Optional[float] = None,
    ) -> torch.Tensor:
        """Rectified Flow ODE sampler supporting Euler, Midpoint, 1-NFE `dpm2m`, Heun, batched CFG,
        static KV/bridge caching, CoreImprint3D, calibrated decoupled negative guidance (`x0`-space RMS-`APG` + `CFG-Zero*` + `Interval-CFG`),
        and optional Dual-Patch `p=1` / hybrid `p=2 -> p=1` coarse-to-fine switching (`p1_switch_t`).
        """
        x = noise.float().clone()
        B = x.shape[0]
        dev = x.device
        x_dt = noise.dtype

        cur_p = 1 if (patch_size is not None and int(patch_size) == 1) else 2
        if cur_p == 1 or p1_switch_t is not None:
            if not self.has_dual_patch_p1:
                raise RuntimeError("Dual-Patch p=1 sampling requested without attach_dual_patch_p1().")
        cur_h = int(height)
        cur_w = int(width)
        can_hybrid_switch = (p1_switch_t is not None) and (cur_p == 2)
        c_lat = int(x.shape[-1] // 4) if can_hybrid_switch else int(x.shape[-1])
        switched_to_p1 = False

        eff_shift = float(self.config.flow_shift if flow_shift is None else flow_shift)
        eff_uncond_masks = domain_masks if uncond_domain_masks is None else uncond_domain_masks
        eff_neg_scale = 0.0 if neg_cond is None else (1.5 if neg_scale is None else float(neg_scale))

        # Determine active branch topology:
        #   - Decoupled 3-branch `[pos, uncond, neg]` when both `uncond` & `neg_cond` are active
        #   - Classic 2-branch `[pos, uncond]` (standard CFG) or `[pos, neg]` (replacement neg when `uncond is None`)
        #   - Single-branch `[pos]` when guidance is inactive
        has_pos = cond is not None
        has_unc = uncond is not None
        has_neg_decoupled = has_pos and has_unc and (neg_cond is not None) and (eff_neg_scale != 0.0)
        has_neg_replace = has_pos and (not has_unc) and (neg_cond is not None) and (float(cfg_scale) != 1.0)
        use_cfg_unc = has_pos and has_unc and ((float(cfg_scale) != 1.0) or has_neg_decoupled)
        use_guidance = use_cfg_unc or has_neg_replace

        pos_kw: Dict[str, Any] = dict(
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
            cond_bridge_scale=cond_bridge_scale,
            scene_fusion_scale=scene_fusion_scale,
            domain_masks=domain_masks,
            active_mask_experts=active_mask_experts,
            imprint3d_undertone=imprint3d_undertone,
            imprint3d_looseness=imprint3d_looseness,
            imprint3d_scale=imprint3d_scale,
            imprint3d_active_mask=imprint3d_active_mask,
            imprint3d_use_taper=imprint3d_use_taper,
            imprint3d_token_cluster_map=imprint3d_token_cluster_map,
            scene_blob_assign_mask=scene_blob_assign_mask,
            scene_blob_coop_scale=scene_blob_coop_scale,
            patch_size=cur_p,
        )
        unc_kw: Optional[Dict[str, Any]] = None
        if use_cfg_unc:
            unc_kw = dict(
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
                cond_bridge_scale=cond_bridge_scale,
                scene_fusion_scale=scene_fusion_scale if uncond_scene_cond is not None else 0.0,
                domain_masks=eff_uncond_masks,
                active_mask_experts=active_mask_experts,
                imprint3d_undertone=None,
                imprint3d_scale=0.0,
                scene_blob_coop_scale=0.0,
                patch_size=cur_p,
            )
        neg_kw: Optional[Dict[str, Any]] = None
        if has_neg_decoupled or has_neg_replace:
            # Cross-Stream Alignment Lock: neg branch uses `neg_scene_cond` if supplied, else cleanly muted (`0.0`)
            neg_kw = dict(
                cond=neg_cond,
                query_phases=None,
                key_phases=None,
                query_bound_mask=None,
                key_bound_mask=None,
                cond_valid_mask=neg_valid_mask,
                find_enabled=False,
                active_specialists=active_specialists,
                scene_cond=neg_scene_cond,
                scene_valid_mask=neg_scene_valid_mask,
                scene_global=neg_scene_global,
                scene_scale=scene_scale if neg_scene_cond is not None else 0.0,
                cond_bridge_scale=cond_bridge_scale,
                scene_fusion_scale=scene_fusion_scale if neg_scene_cond is not None else 0.0,
                domain_masks=eff_uncond_masks,
                active_mask_experts=active_mask_experts,
                imprint3d_undertone=None,
                imprint3d_scale=0.0,
                scene_blob_coop_scale=0.0,
                patch_size=cur_p,
            )

        # Build static caches ONCE before step 0 when enabled
        branch_kws: List[Dict[str, Any]] = [pos_kw]
        if unc_kw is not None:
            branch_kws.append(unc_kw)
        if neg_kw is not None:
            branch_kws.append(neg_kw)
        num_branches = len(branch_kws)

        def _build_caches_for_grid(
            gh: int, gw: int, bkws: List[Dict[str, Any]]
        ) -> Tuple[Optional[StaticConditioningCache], Optional[StaticConditioningCache], Optional[List[StaticConditioningCache]]]:
            if not use_static_cache:
                return None, None, None
            cache_x_dt = (
                torch.get_autocast_dtype("cuda")
                if (dev.type == "cuda" and torch.is_autocast_enabled("cuda"))
                else x_dt
            )
            b_dicts = [self._prepare_branch_conditioning(B, gh, gw, dev, cache_x_dt, **bkw) for bkw in bkws]
            if batch_cfg and num_branches > 1:
                pc = self._pack_branch_dicts(b_dicts)
                return pc, pc.slice_batch(0, B), None
            sc = [self._build_static_cache_from_branch_dict(bd) for bd in b_dicts]
            return None, sc[0], sc

        def _upsample_2x_spatial_if_match(t: Optional[torch.Tensor], h2: int, w2: int) -> Optional[torch.Tensor]:
            if t is None:
                return None
            if t.ndim == 2 and t.shape[1] == h2 * w2:
                return t.reshape(t.shape[0], h2, w2).repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).reshape(t.shape[0], 4 * h2 * w2)
            if t.ndim == 3 and t.shape[1] == h2 * w2:
                return t.reshape(t.shape[0], h2, w2, t.shape[2]).repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).reshape(t.shape[0], 4 * h2 * w2, t.shape[2])
            if t.ndim == 3 and t.shape[1] == h2 and t.shape[2] == w2:
                return t.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
            return t

        packed_cache, pos_cache, serial_caches = _build_caches_for_grid(cur_h, cur_w, branch_kws)
        mom_state: Dict[str, Optional[torch.Tensor]] = {"pos": None, "neg": None}

        def _in_guidance_window(t_scalar: float) -> bool:
            if not use_guidance:
                return False
            if cfg_interval is not None:
                t_lo, t_hi = float(cfg_interval[0]), float(cfg_interval[1])
                if not (t_lo <= t_scalar <= t_hi):
                    return False
            if cfg_zero_star and t_scalar > float(cfg_zero_init_t):
                return False
            return True

        def _eval_single_pos(x_in: torch.Tensor, t_scalar: float) -> torch.Tensor:
            tb = torch.full((B,), t_scalar, device=dev, dtype=torch.float32)
            if pos_cache is not None:
                v_c, _ = self.forward_cached(x_in.to(x_dt), tb, pos_cache)
            else:
                v_c, _ = self.forward(x_in.to(x_dt), tb, cur_h, cur_w, **branch_kws[0])
            return v_c.float()

        def _vel(x_in: torch.Tensor, t_scalar: float) -> torch.Tensor:
            if not _in_guidance_window(t_scalar):
                return _eval_single_pos(x_in, t_scalar)

            if packed_cache is not None:
                x_cat = x_in.to(x_dt).repeat(num_branches, 1, 1)
                t_cat = torch.full((num_branches * B,), t_scalar, device=dev, dtype=torch.float32)
                v_cat, _ = self.forward_cached(x_cat, t_cat, packed_cache)
                chunks = v_cat.float().chunk(num_branches, dim=0)
            elif serial_caches is not None:
                tb = torch.full((B,), t_scalar, device=dev, dtype=torch.float32)
                x_cast = x_in.to(x_dt)
                chunks = tuple(self.forward_cached(x_cast, tb, sc)[0].float() for sc in serial_caches)
            else:
                tb = torch.full((B,), t_scalar, device=dev, dtype=torch.float32)
                x_cast = x_in.to(x_dt)
                chunks = tuple(self.forward(x_cast, tb, cur_h, cur_w, **bkw)[0].float() for bkw in branch_kws)

            v_pos = chunks[0]
            if has_neg_decoupled:
                v_unc = chunks[1]
                v_neg = chunks[2]
            elif has_neg_replace:
                v_unc = None
                v_neg = chunks[1]
            else:
                v_unc = chunks[1]
                v_neg = None

            with fp32_guard(dev):
                return apply_calibrated_guidance(
                    v_pos,
                    v_uncond=v_unc,
                    v_neg=v_neg,
                    x_t=x_in,
                    t=t_scalar,
                    cfg_scale=float(cfg_scale),
                    neg_scale=float(eff_neg_scale),
                    guidance_mode=str(guidance_mode),
                    apg_eta=float(apg_eta),
                    apg_neg_eta=apg_neg_eta,
                    apg_norm_cap=float(apg_norm_cap),
                    apg_momentum=float(apg_momentum),
                    cfg_zero_star=bool(cfg_zero_star),
                    momentum_state=mom_state,
                )

        with fp32_guard(dev):
            u = torch.linspace(0.0, 1.0, steps + 1, device=dev, dtype=torch.float32)
            ts = 1.0 - (u ** float(power))  # t=1 (noise) -> t=0 (data)
            if eff_shift != 1.0:
                ts = (eff_shift * ts) / (1.0 + (eff_shift - 1.0) * ts)

        method_l = str(method).lower().strip()
        prev_v: Optional[torch.Tensor] = None
        prev_dt: Optional[float] = None
        prev_in_win: Optional[bool] = None

        for k in range(steps):
            t0 = float(ts[k])
            t1 = float(ts[k + 1])
            dt = t1 - t0  # negative
            if can_hybrid_switch and (not switched_to_p1) and (t0 <= float(p1_switch_t)):
                # Lossless p=2 [B, H2*W2, 4*C] -> p=1 [B, (2*H2)*(2*W2), C] token re-layout
                x = x.reshape(B, height, width, c_lat, 2, 2).permute(0, 1, 4, 2, 5, 3).reshape(B, 4 * height * width, c_lat)
                cur_p = 1
                cur_h = int(height) * 2
                cur_w = int(width) * 2
                new_bkws: List[Dict[str, Any]] = []
                for bkw in branch_kws:
                    nb = dict(bkw)
                    nb["patch_size"] = 1
                    nb["query_phases"] = _upsample_2x_spatial_if_match(nb.get("query_phases"), height, width)
                    nb["query_bound_mask"] = _upsample_2x_spatial_if_match(nb.get("query_bound_mask"), height, width)
                    nb["imprint3d_token_cluster_map"] = _upsample_2x_spatial_if_match(
                        nb.get("imprint3d_token_cluster_map"), height, width
                    )
                    new_bkws.append(nb)
                branch_kws = new_bkws
                packed_cache, pos_cache, serial_caches = _build_caches_for_grid(cur_h, cur_w, branch_kws)
                prev_v = None
                prev_dt = None
                mom_state = {"pos": None, "neg": None}
                switched_to_p1 = True

            in_win = _in_guidance_window(t0)
            if prev_in_win is not None and in_win != prev_in_win:
                # Avoid differentiating across a CFG on/off discontinuity in multistep dpm2m
                prev_v = None
                prev_dt = None
            v0 = _vel(x, t0)
            if method_l == "midpoint":
                with fp32_guard(dev):
                    x_mid = x + 0.5 * dt * v0
                v_mid = _vel(x_mid, 0.5 * (t0 + t1))
                with fp32_guard(dev):
                    x = x + dt * v_mid
            elif method_l == "heun":
                with fp32_guard(dev):
                    x_euler = x + dt * v0
                if k == steps - 1 and abs(t1) < 1e-6:
                    x = x_euler
                else:
                    v1 = _vel(x_euler, t1)
                    with fp32_guard(dev):
                        x = x + 0.5 * dt * (v0 + v1)
            elif method_l in ("dpm2m", "ab2"):
                # 1-NFE/step 2nd-order variable-step Rectified Flow multistep solver (exact on quadratic trajectories!)
                with fp32_guard(dev):
                    if prev_v is None or prev_dt is None or abs(prev_dt) < 1e-8:
                        x = x + dt * v0
                    else:
                        r = min(2.0, max(0.0, dt / prev_dt))
                        v_eff = (1.0 + 0.5 * r) * v0 - (0.5 * r) * prev_v
                        x = x + dt * v_eff
                prev_v = v0
                prev_dt = dt
            else:
                with fp32_guard(dev):
                    x = x + dt * v0
            prev_in_win = in_win

        if switched_to_p1:
            # Exact inverse re-layout p=1 [B, 4*H2*W2, C] -> p=2 [B, H2*W2, 4*C] matching noise.shape
            x = x.reshape(B, height, 2, width, 2, c_lat).permute(0, 1, 3, 5, 2, 4).reshape(B, height * width, 4 * c_lat)
        return x.to(x_dt)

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


@dataclass
class StaticConditioningCache:
    """Step-invariant inference cache holding precomputed bridges, 3D imprint, scene, cross-attn KV, and RoPE."""

    batch_size: int
    height: int
    width: int
    x_dtype: torch.dtype
    cond: Optional[torch.Tensor]
    cond_valid_mask: Optional[torch.Tensor]
    query_phases: Optional[torch.Tensor]
    key_phases: Optional[torch.Tensor]
    query_bound_mask: Optional[torch.Tensor]
    key_bound_mask: Optional[torch.Tensor]
    find_enabled: bool
    scene_cond: Optional[torch.Tensor]
    scene_valid_mask: Optional[torch.Tensor]
    scene_global: Optional[torch.Tensor]
    eff_scene_scale: float
    use_scene: bool
    use_i3d: bool
    feat_3d: Optional[torch.Tensor]
    looseness_emb: Optional[torch.Tensor]
    eff_loose: Any
    eff_i3d_scale: float
    want_i3d_taper: bool
    imprint3d_active_mask: Optional[torch.Tensor]
    mask_expert_gates: Dict[str, Optional[torch.Tensor]]
    active_specialists: Tuple[str, ...]
    active_sliders: Tuple[str, ...]
    active_mask_experts: Tuple[str, ...]
    rope_cs: Tuple[torch.Tensor, torch.Tensor]
    find_kv_cache: Dict[int, dict]
    scene_kv_cache: Dict[str, dict]
    scene_active_end: Optional[int] = None
    i3d_active_end: Optional[int] = None
    patch_size: int = 2

    def slice_batch(self, start: int, end: int) -> "StaticConditioningCache":
        """Zero-copy batch slice `[start:end]` for single-branch steps outside `cfg_interval`."""
        def _sl(t: Optional[torch.Tensor], s: int = start, e: int = end) -> Optional[torch.Tensor]:
            return None if t is None else t[s:e]

        new_b = int(end - start)
        if self.scene_active_end is not None:
            sc_e = min(end, self.scene_active_end)
            sc_ok = sc_e > start
            new_sc_end = (sc_e - start) if (sc_ok and (sc_e - start) < new_b) else None
        else:
            sc_e = end
            sc_ok = True
            new_sc_end = None

        if self.i3d_active_end is not None:
            i3_e = min(end, self.i3d_active_end)
            i3_ok = i3_e > start
            new_i3_end = (i3_e - start) if (i3_ok and (i3_e - start) < new_b) else None
        else:
            i3_e = end
            i3_ok = True
            new_i3_end = None

        eff_loose_sl = (
            self.eff_loose[start:i3_e]
            if (i3_ok and isinstance(self.eff_loose, torch.Tensor) and self.eff_loose.ndim > 0 and self.eff_loose.shape[0] >= i3_e)
            else self.eff_loose
        )
        return StaticConditioningCache(
            batch_size=new_b,
            height=self.height,
            width=self.width,
            x_dtype=self.x_dtype,
            cond=_sl(self.cond),
            cond_valid_mask=_sl(self.cond_valid_mask),
            query_phases=_sl(self.query_phases),
            key_phases=_sl(self.key_phases),
            query_bound_mask=_sl(self.query_bound_mask),
            key_bound_mask=_sl(self.key_bound_mask),
            find_enabled=self.find_enabled,
            scene_cond=(_sl(self.scene_cond, start, sc_e) if sc_ok else None),
            scene_valid_mask=(_sl(self.scene_valid_mask, start, sc_e) if sc_ok else None),
            scene_global=(_sl(self.scene_global, start, sc_e) if sc_ok else None),
            eff_scene_scale=self.eff_scene_scale,
            use_scene=bool(self.use_scene and sc_ok),
            use_i3d=bool(self.use_i3d and i3_ok),
            feat_3d=(_sl(self.feat_3d, start, i3_e) if i3_ok else None),
            looseness_emb=(_sl(self.looseness_emb, start, i3_e) if i3_ok else None),
            eff_loose=eff_loose_sl,
            eff_i3d_scale=self.eff_i3d_scale,
            want_i3d_taper=self.want_i3d_taper,
            imprint3d_active_mask=(_sl(self.imprint3d_active_mask, start, i3_e) if i3_ok else None),
            mask_expert_gates={k: _sl(v) for k, v in self.mask_expert_gates.items()},
            active_specialists=self.active_specialists,
            active_sliders=self.active_sliders,
            active_mask_experts=self.active_mask_experts,
            rope_cs=self.rope_cs,
            find_kv_cache={
                idx: UnitCarrierRotaryFindCrossAttention.slice_cached_kv(kv, start, end)
                for idx, kv in self.find_kv_cache.items()
            },
            scene_kv_cache=(
                {
                    sidx: ZeroBornSceneConditioningBlock.slice_cached_kv(kv, start, sc_e)
                    for sidx, kv in self.scene_kv_cache.items()
                }
                if sc_ok
                else {}
            ),
            scene_active_end=new_sc_end,
            i3d_active_end=new_i3_end,
            patch_size=self.patch_size,
        )


def _apg_project_delta(
    delta: torch.Tensor,
    ref: torch.Tensor,
    *,
    eta: float = 0.0,
    norm_cap: float = 2.5,
) -> torch.Tensor:
    """Adaptive Projected Guidance (APG): resolution-invariant RMS cap + decompose `delta` relative to `ref`.

    `ref` should be the predicted clean sample `x0_pos = x_t - t * v_pos` (falling back to `v_pos` when `x_t` is
    not supplied). `norm_cap` caps per-element RMS (`sqrt(mean(delta^2)) <= norm_cap`; `<= 0` disables), keeping
    effective guidance strength invariant across latent resolutions (256px -> 768px -> 1024px) and channel counts.
    """
    if float(norm_cap) > 0.0:
        d_rms = delta.flatten(1).pow(2).mean(dim=1).sqrt().clamp_min(1e-8)
        scale = torch.clamp(float(norm_cap) / d_rms, max=1.0).view(-1, *([1] * (delta.ndim - 1)))
        delta = delta * scale
    ref_norm = ref.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, *([1] * (ref.ndim - 1)))
    ref_unit = ref / ref_norm
    dims = tuple(range(1, delta.ndim))
    proj = (delta * ref_unit).sum(dim=dims, keepdim=True)
    d_par = proj * ref_unit
    d_orth = delta - d_par
    return d_orth + float(eta) * d_par


def apply_calibrated_guidance(
    v_pos: torch.Tensor,
    *,
    v_uncond: Optional[torch.Tensor] = None,
    v_neg: Optional[torch.Tensor] = None,
    x_t: Optional[torch.Tensor] = None,
    t: Optional[float | torch.Tensor] = None,
    cfg_scale: float = 1.0,
    neg_scale: float = 0.0,
    guidance_mode: str = "standard",
    apg_eta: float = 0.0,
    apg_neg_eta: Optional[float] = None,
    apg_norm_cap: float = 2.5,
    apg_momentum: float = 0.0,
    cfg_zero_star: bool = False,
    momentum_state: Optional[Dict[str, Optional[torch.Tensor]]] = None,
) -> torch.Tensor:
    """Combine `v_pos`, `v_uncond`, and optional `v_neg` via Standard CFG or Decoupled `x0`-space RMS-`APG + CFG-Zero*`.

    Invariants:
      - `guidance_mode="standard", cfg_zero_star=False, v_neg=None` reproduces exact `v_u + cfg * (v_pos - v_u)`.
      - Decoupled 3-branch (`v_uncond` and `v_neg` both provided): positive adherence (`cfg_scale`) and
        negative repulsion (`neg_scale`) scale independently; when `v_neg == v_uncond`, negative term is exact `0.0`
        (both with and without `cfg_zero_star=True`).
      - In `"apg"` mode with `x_t` and `t` supplied, projections are computed relative to the predicted clean sample
        `x0_pos = x_t - t * v_pos` (exact Rectified Flow `x0`-space APG, avoiding noisy `v_pos` projection at high `t`),
        with resolution-invariant RMS capping (`apg_norm_cap`).
    """
    vp = v_pos.float()
    mode = str(guidance_mode).lower().strip()
    dims = tuple(range(1, vp.ndim))
    eff_neg_eta = float(apg_eta) if apg_neg_eta is None else float(apg_neg_eta)

    if x_t is not None and t is not None:
        if isinstance(t, torch.Tensor):
            t_v = t.float().view(-1, *([1] * (vp.ndim - 1)))
        else:
            t_v = float(t)
        apg_ref = x_t.float() - t_v * vp
    else:
        apg_ref = vp

    # Case 1: Classic 2-branch negative replacement (`v_uncond` absent, `v_neg` provided)
    if v_uncond is None:
        if v_neg is None or float(cfg_scale) == 1.0:
            return vp
        vn = v_neg.float()
        if cfg_zero_star:
            s_star = ((vp * vn).sum(dim=dims, keepdim=True) / (vn * vn).sum(dim=dims, keepdim=True).clamp_min(1e-8)).clamp(0.5, 1.5)
            vn = s_star * vn
        delta = vp - vn
        if mode == "apg":
            if momentum_state is not None and float(apg_momentum) != 0.0:
                prev = momentum_state.get("pos")
                delta = delta if prev is None else (delta + float(apg_momentum) * prev)
                momentum_state["pos"] = delta
            delta = _apg_project_delta(delta, apg_ref, eta=float(apg_eta), norm_cap=float(apg_norm_cap))
            return vp + (float(cfg_scale) - 1.0) * delta
        return vn + float(cfg_scale) * delta

    vu = v_uncond.float()
    if cfg_zero_star:
        vu_norm2 = (vu * vu).sum(dim=dims, keepdim=True).clamp_min(1e-8)
        s_star_pos = ((vp * vu).sum(dim=dims, keepdim=True) / vu_norm2).clamp(0.5, 1.5)
        vu_pos = s_star_pos * vu
    else:
        vu_norm2 = None
        vu_pos = vu

    w_pos = float(cfg_scale) - 1.0
    d_pos = vp - vu_pos
    if mode == "apg":
        if momentum_state is not None and float(apg_momentum) != 0.0:
            prev_p = momentum_state.get("pos")
            d_pos = d_pos if prev_p is None else (d_pos + float(apg_momentum) * prev_p)
            momentum_state["pos"] = d_pos
        d_pos_eff = _apg_project_delta(d_pos, apg_ref, eta=float(apg_eta), norm_cap=float(apg_norm_cap))
        out = vp + w_pos * d_pos_eff
    else:
        # Exact bit-compatible expression with legacy `v_u + cfg * (v_pos - v_u)` when `v_neg is None`
        out = vu_pos + float(cfg_scale) * d_pos

    if v_neg is not None and float(neg_scale) != 0.0:
        vn = v_neg.float()
        if cfg_zero_star:
            assert vu_norm2 is not None
            s_star_neg = ((vn * vu).sum(dim=dims, keepdim=True) / vu_norm2).clamp(0.5, 1.5)
            vu_neg = s_star_neg * vu
        else:
            vu_neg = vu
        d_neg = vn - vu_neg
        if mode == "apg":
            if momentum_state is not None and float(apg_momentum) != 0.0:
                prev_n = momentum_state.get("neg")
                d_neg = d_neg if prev_n is None else (d_neg + float(apg_momentum) * prev_n)
                momentum_state["neg"] = d_neg
            d_neg_eff = _apg_project_delta(d_neg, apg_ref, eta=eff_neg_eta, norm_cap=float(apg_norm_cap))
            out = out - float(neg_scale) * d_neg_eff
        else:
            out = out - float(neg_scale) * d_neg
    return out


def apply_reasoning_strength_guidance(
    v_pos: torch.Tensor,
    *,
    v_uncond: Optional[torch.Tensor] = None,
    v_text_only: Optional[torch.Tensor] = None,
    v_scene_only: Optional[torch.Tensor] = None,
    v_neg: Optional[torch.Tensor] = None,
    v_low_depth: Optional[torch.Tensor] = None,
    x_t: Optional[torch.Tensor] = None,
    t: Optional[float | torch.Tensor] = None,
    text_scale: float = 1.0,
    reason_scale: float = 1.0,
    neg_scale: float = 0.0,
    depth_contrast_scale: float = 0.0,
    guidance_mode: str = "standard",
    apg_eta: float = 0.35,
    apg_neg_eta: Optional[float] = None,
    apg_norm_cap: float = 2.5,
    cfg_zero_star: bool = False,
) -> torch.Tensor:
    """Combine unconditional, plain-text, scene-only, reasoning-depth (`quick/medium/deep`), negative, and cross-depth branches.

    Three cleanly separated formulations (all finite under zero-norm deltas & continuous across 1.0):
      1. **Unified (`v_text_only is None`)**: delegates to `apply_calibrated_guidance(v_pos, v_uncond, v_neg, ...)`.
      2. **Sequential 3-Branch (`v_text_only` + `v_uncond`, `v_scene_only is None`)**:
           `v_out = U + a*(T - U) + b*(TD - T) - w_neg*(N - U)`
         Hits exact `U` at `(0,0)`, `T` at `(1,0)`, `TD` at `(1,1)` (note `(0,1)` is `U + (TD - T)`).
      3. **4-Corner Bilinear (`v_text_only` + `v_scene_only` + `v_uncond` all supplied)**:
           `v_out = U + a*(T - U) + b*(D - U) + a*b*(TD - T - D + U) - w_neg*(N - U)`
         Hits ALL FOUR exact corners: `(0,0) -> U`, `(1,0) -> T`, `(0,1) -> D`, `(1,1) -> TD`!
      Optional cross-depth contrast adds `+ depth_contrast_scale * (v_pos - v_low_depth)` (exact `0.0` when `v_pos == v_low_depth`,
      and reverses sign cleanly when branches are swapped).
    """
    vp = v_pos.float()
    mode = str(guidance_mode).lower().strip()
    eff_neg_eta = float(apg_eta) if apg_neg_eta is None else float(apg_neg_eta)

    if x_t is not None and t is not None:
        if isinstance(t, torch.Tensor):
            t_v = t.float().view(-1, *([1] * (vp.ndim - 1)))
        else:
            t_v = float(t)
        apg_ref = x_t.float() - t_v * vp
    else:
        apg_ref = vp

    if v_text_only is None or v_uncond is None:
        out = apply_calibrated_guidance(
            vp,
            v_uncond=v_uncond,
            v_neg=v_neg,
            x_t=x_t,
            t=t,
            cfg_scale=float(text_scale),
            neg_scale=float(neg_scale),
            guidance_mode=mode,
            apg_eta=float(apg_eta),
            apg_neg_eta=eff_neg_eta,
            apg_norm_cap=float(apg_norm_cap),
            cfg_zero_star=bool(cfg_zero_star),
        )
    else:
        vu = v_uncond.float()
        vt = v_text_only.float()
        wt = float(text_scale)
        wr = float(reason_scale)
        dims = tuple(range(1, vp.ndim))

        if cfg_zero_star:
            vu_norm2 = (vu * vu).sum(dim=dims, keepdim=True).clamp_min(1e-8)
            s_t = ((vt * vu).sum(dim=dims, keepdim=True) / vu_norm2).clamp(0.5, 1.5)
            vu_t = s_t * vu
        else:
            vu_norm2 = None
            vu_t = vu

        d_text = vt - vu_t
        if v_scene_only is not None:
            vd = v_scene_only.float()
            d_scene = vd - vu_t
            d_inter = vp - vt - vd + vu_t  # exact bilinear interaction term (TD - T - D + U)
            if mode == "apg":
                wt_b, wt_x = min(wt, 1.0), max(wt - 1.0, 0.0)
                wr_b, wr_x = min(wr, 1.0), max(wr - 1.0, 0.0)
                inter_b = wt_b * wr_b
                inter_x = (wt * wr) - inter_b
                out = vu_t + wt_b * d_text + wr_b * d_scene + inter_b * d_inter
                if wt_x > 0.0:
                    out = out + wt_x * _apg_project_delta(d_text, apg_ref, eta=float(apg_eta), norm_cap=float(apg_norm_cap))
                if wr_x > 0.0:
                    out = out + wr_x * _apg_project_delta(d_scene, apg_ref, eta=float(apg_eta), norm_cap=float(apg_norm_cap))
                if inter_x != 0.0:
                    out = out + inter_x * _apg_project_delta(d_inter, apg_ref, eta=float(apg_eta), norm_cap=float(apg_norm_cap))
            else:
                out = vu_t + wt * d_text + wr * d_scene + (wt * wr) * d_inter
        else:
            d_reason = vp - vt
            if mode == "apg":
                # Exact linear interpolation inside [0, 1], RMS-APG projected boost above 1.0 (continuous at 1.0!)
                wt_base = min(wt, 1.0)
                wt_boost = max(wt - 1.0, 0.0)
                wr_base = min(wr, 1.0)
                wr_boost = max(wr - 1.0, 0.0)
                out = vu_t + wt_base * d_text + wr_base * d_reason
                if wt_boost > 0.0:
                    out = out + wt_boost * _apg_project_delta(d_text, apg_ref, eta=float(apg_eta), norm_cap=float(apg_norm_cap))
                if wr_boost > 0.0:
                    out = out + wr_boost * _apg_project_delta(d_reason, apg_ref, eta=float(apg_eta), norm_cap=float(apg_norm_cap))
            else:
                out = vu_t + wt * d_text + wr * d_reason

        if v_neg is not None and float(neg_scale) != 0.0:
            vn = v_neg.float()
            if cfg_zero_star:
                assert vu_norm2 is not None
                s_n = ((vn * vu).sum(dim=dims, keepdim=True) / vu_norm2).clamp(0.5, 1.5)
                vu_n = s_n * vu
            else:
                vu_n = vu
            d_neg = vn - vu_n
            if mode == "apg":
                d_neg = _apg_project_delta(d_neg, apg_ref, eta=eff_neg_eta, norm_cap=float(apg_norm_cap))
            out = out - float(neg_scale) * d_neg

    if v_low_depth is not None and float(depth_contrast_scale) != 0.0:
        d_depth = vp - v_low_depth.float()
        if mode == "apg":
            d_depth = _apg_project_delta(d_depth, apg_ref, eta=float(apg_eta), norm_cap=float(apg_norm_cap))
        out = out + float(depth_contrast_scale) * d_depth
    return out


def configure_fp8_interior_blocks(
    model: UnifiedFlowDiT,
    *,
    recipe: str = "tensorwise",
) -> Dict[str, Any]:
    """Optionally convert ONLY interior `FlowDiTBlock` GEMMs (`qkv`, `proj`, `w1`, `w2`) to `torchao.float8` dynamic training.

    Strictly preserves `patch_in`, `patch_out`, `time_embed`, `ada_ln`, `final_ada`, `RMSNorm`,
    `find_attn`, `cond_bridge`, `scene_encoder`, `scene_conditioners`, `imprint3d_*`, and `scene_blob_bridge`
    in full `bf16`/`fp32`. Returns a receipt dict (never crashes if `torchao` is not installed).
    """
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training  # type: ignore
    except Exception as exc:
        return {"enabled": False, "reason": f"torchao.float8 unavailable: {exc}", "converted": 0}

    converted_names: List[str] = []
    allowed_leaf = {"qkv", "proj", "w1", "w2"}

    def _filter(mod: nn.Module, fqn: str) -> bool:
        if not isinstance(mod, nn.Linear):
            return False
        clean = fqn.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        parts = clean.split(".")
        if len(parts) == 3 and parts[0] == "blocks" and parts[2] in allowed_leaf:
            if (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0):
                converted_names.append(clean)
                return True
        return False

    try:
        if hasattr(Float8LinearConfig, "from_recipe_name"):
            f8_cfg = Float8LinearConfig.from_recipe_name(str(recipe))
        else:
            f8_cfg = Float8LinearConfig()
        convert_to_float8_training(model, config=f8_cfg, module_filter_fn=_filter)
        return {"enabled": True, "recipe": str(recipe), "converted": len(converted_names), "layers": converted_names}
    except Exception as exc:
        return {"enabled": False, "reason": f"float8 conversion failed: {exc}", "converted": 0}


def _clean_compiled_key(key: str) -> str:
    """Normalize `torch.compile` `_orig_mod.` prefixes so checkpoints & PostHocEMA stay bit-identical."""
    return key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


class PostHocEMA:
    """Power-Function Post-Hoc EMA (pHEMA, EDM2) with fused `torch._foreach_*` multi-tensor updates.

    Tracks one or more power-law EMA shadows (`gamma` exponents, default `(4.0, 8.0, 16.0)`)
    with step-dependent decay `beta(n) = (1 - 1 / n)^(gamma + 1)` so early transient weights
    decay cleanly without fixed-beta bias, and allows post-hoc evaluation at any gamma.
    """

    def __init__(self, model: nn.Module, gammas: Sequence[float] = (4.0, 8.0, 16.0)):
        self.gammas = tuple(float(g) for g in gammas)
        self.step = 0
        self._param_keys = {_clean_compiled_key(k) for k, _ in model.named_parameters()}
        self.shadows: Dict[float, Dict[str, torch.Tensor]] = {
            g: {
                _clean_compiled_key(k): v.detach().clone().float()
                for k, v in model.state_dict().items()
                if v.is_floating_point()
            }
            for g in self.gammas
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        sd = {_clean_compiled_key(k): v for k, v in model.state_dict().items()}
        use_foreach_lerp = hasattr(torch, "_foreach_lerp_") and hasattr(torch, "_foreach_copy_")
        for g in self.gammas:
            beta = 0.0 if self.step <= 1 else (1.0 - 1.0 / float(self.step)) ** (g + 1.0)
            one_minus = 1.0 - beta
            shadow = self.shadows[g]
            if use_foreach_lerp:
                # Group by device so each CUDA device executes ONE fused multi-tensor kernel instead of ~800 launches.
                # Parameters use lerp_ (`sh + (1-beta)*(src - sh)`) for bit-exact 0.0 drift on frozen params;
                # non-parameter floating buffers (e.g. axial_rope.freqs) are copied verbatim and NEVER EMA-blended.
                param_by_dev: Dict[torch.device, Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
                copy_by_dev: Dict[torch.device, Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
                for k, sh in shadow.items():
                    v = sd.get(k)
                    if v is None:
                        continue
                    vd = v.detach()
                    src = vd if (vd.dtype == sh.dtype and vd.device == sh.device) else vd.to(device=sh.device, dtype=sh.dtype)
                    target_map = copy_by_dev if (self.step <= 1 or k not in self._param_keys) else param_by_dev
                    bucket = target_map.get(sh.device)
                    if bucket is None:
                        target_map[sh.device] = ([sh], [src])
                    else:
                        bucket[0].append(sh)
                        bucket[1].append(src)
                for sh_list, src_list in copy_by_dev.values():
                    if sh_list:
                        torch._foreach_copy_(sh_list, src_list)
                for sh_list, src_list in param_by_dev.values():
                    if sh_list:
                        torch._foreach_lerp_(sh_list, src_list, one_minus)
            else:
                for k, sh in shadow.items():
                    v = sd.get(k)
                    if v is not None:
                        src = v.detach().to(device=sh.device, dtype=sh.dtype)
                        if self.step <= 1 or k not in self._param_keys:
                            sh.copy_(src)
                        else:
                            sh.lerp_(src, one_minus)

    @contextmanager
    def apply_shadow(self, model: nn.Module, gamma: float = 8.0):
        """Temporarily swap the pHEMA shadow for `gamma` into `model` for clean evaluation."""
        if gamma not in self.shadows:
            raise KeyError(f"Gamma {gamma} not tracked; available: {self.gammas}")
        sd = model.state_dict()
        shadow = self.shadows[gamma]
        key_map = {raw_k: _clean_compiled_key(raw_k) for raw_k in sd.keys() if _clean_compiled_key(raw_k) in shadow}
        backup = {raw_k: sd[raw_k].detach().clone() for raw_k in key_map}
        with torch.no_grad():
            for raw_k, ck in key_map.items():
                sd[raw_k].copy_(shadow[ck].to(device=sd[raw_k].device, dtype=sd[raw_k].dtype))
        try:
            yield model
        finally:
            with torch.no_grad():
                sd_now = model.state_dict()
                for raw_k, orig in backup.items():
                    sd_now[raw_k].copy_(orig)
