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
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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

    def __init__(self, dim: int, num_heads: int = 12, mlp_ratio: float = 2.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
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
        with fp32_guard(x.device):
            attn_mask = None
            if valid_mask is not None:
                safe_mask = valid_mask.bool()
                all_pad = ~safe_mask.any(dim=-1, keepdim=True)
                safe_mask = torch.where(all_pad, torch.ones_like(safe_mask), safe_mask)
                attn_mask = safe_mask[:, None, None, :]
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
      - Bit-exact `0.0` code-path skip when `scene_cond is None`, `scale == 0.0`, or all masked.
      - Strict `fp32_guard` around SDPA logits.
    """

    def __init__(self, dim: int, scene_dim: int, num_heads: int = 12):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = int(dim)
        self.scene_dim = int(scene_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads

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
            if (not torch.compiler.is_compiling()) and (not bool(row_has.any())):
                return x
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
    ):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.bridge_dim = int(bridge_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.scene_fusion_dim: Optional[int] = None

        self.first_tok_norm = RMSNorm(cond_dim)
        self.first_tok_in = nn.Linear(cond_dim, bridge_dim, bias=True)
        self.first_tok_out = nn.Linear(bridge_dim, cond_dim, bias=True)
        nn.init.zeros_(self.first_tok_out.weight)
        nn.init.zeros_(self.first_tok_out.bias)

        self.in_norm = RMSNorm(cond_dim)
        self.in_proj = nn.Linear(cond_dim, bridge_dim, bias=False)
        self.layers = nn.ModuleList(
            [_AnimaBridgeLayer(bridge_dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )
        self.scene_fusers: Optional[nn.ModuleList] = None
        if scene_fusion_dim is not None:
            self.attach_scene_fusion(int(scene_fusion_dim))

        self.out_norm = RMSNorm(bridge_dim)
        self.out_proj = nn.Linear(bridge_dim, cond_dim, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def attach_scene_fusion(self, scene_dim: int) -> nn.ModuleList:
        """Attach zero-born Pentachoron scene-solidification layers (bit-exact 0.0 warm-start from C006)."""
        self.scene_fusion_dim = int(scene_dim)
        dev = self.in_proj.weight.device
        dt = self.in_proj.weight.dtype
        self.scene_fusers = nn.ModuleList(
            [
                _ZeroBornSceneSolidifier(self.bridge_dim, self.scene_fusion_dim, num_heads=self.num_heads)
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
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, N, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_ln(F.silu(t_emb)).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        qkv = self.qkv(h).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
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
        self.gradient_checkpointing: bool = False

    def set_fast_sdpa(self, enabled: bool) -> None:
        """Toggle bf16 FlashAttention-2 SDPA across all transformer blocks (guarded by QK-norm)."""
        self.config.fast_sdpa = bool(enabled)
        for blk in self.blocks:
            blk.fast_sdpa = bool(enabled)
        for mod_map in self.mask_experts.values():
            for blk in mod_map.values():
                blk.fast_sdpa = bool(enabled)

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
        if self.imprint3d_looseness_embed is not None:
            mods.append(self.imprint3d_looseness_embed)
        if self.imprint3d_subpredictor is not None:
            mods.append(self.imprint3d_subpredictor)
        return unfreeze_modules(mods)

    def freeze_imprint3d(self) -> None:
        freeze_module_parameters(self.imprint3d_injectors)
        if self.imprint3d_encoder is not None:
            freeze_module_parameters(self.imprint3d_encoder)
        if self.imprint3d_looseness_embed is not None:
            freeze_module_parameters(self.imprint3d_looseness_embed)
        if self.imprint3d_subpredictor is not None:
            freeze_module_parameters(self.imprint3d_subpredictor)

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
    ) -> Tuple[
        torch.Tensor,
        Dict[int, torch.Tensor],
        Optional[Dict[str, torch.Tensor]],
        Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    ]:
        if x_t.shape[1] != height * width:
            raise ValueError(f"x_t tokens ({x_t.shape[1]}) != height*width ({height * width})")

        h = self.patch_in(x_t)
        t_emb = self.time_embed(t)

        eff_scene_scale = self.scene_scale if scene_scale is None else float(scene_scale)
        eff_fusion_scale = eff_scene_scale if scene_fusion_scale is None else float(scene_fusion_scale)
        eff_cb_scale = self.cond_bridge_scale if cond_bridge_scale is None else float(cond_bridge_scale)
        eff_i3d_scale = self.imprint3d_scale if imprint3d_scale is None else float(imprint3d_scale)
        eff_coop_scale = self.scene_blob_coop_scale if scene_blob_coop_scale is None else float(scene_blob_coop_scale)

        # Permanent Core 3D Imprint shared encoding (bit-exact early skip when absent or scale == 0.0)
        use_i3d = (
            self.has_imprint3d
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
            feat_3d = self.imprint3d_encoder(imprint3d_undertone, height, width, looseness=eff_loose)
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
        use_scene = (scene_cond is not None) and (eff_scene_scale != 0.0) and (len(self.scene_conditioners) > 0)
        use_ckpt = self.training and self.gradient_checkpointing and (not return_find_attns)

        find_attns: Dict[int, torch.Tensor] = {}
        h_mid_for_3d: Optional[torch.Tensor] = None
        for idx, blk in enumerate(self.blocks):
            sidx = str(idx)
            sc_mod = self.scene_conditioners[sidx] if (use_scene and sidx in self.scene_conditioners) else None
            if use_ckpt:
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
                    _blk: FlowDiTBlock = blk,
                    _sc_mod: Optional[nn.Module] = sc_mod,
                ) -> torch.Tensor:
                    out_h, _ = _blk(
                        h_in,
                        t_in,
                        self.axial_rope,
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
                    use_reentrant=False,
                )
                fa = None
            else:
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
            if idx == self.imprint3d_mid_layer_idx and return_imprint3d_pred and self.imprint3d_subpredictor is not None:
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

        # Keep final velocity readout strictly in fp32 when master weights are fp32 (prevents VAE channel quantization),
        # while still supporting pure-bf16/fp16 inference casts without dtype mismatch.
        with fp32_guard(h.device):
            w_dt = self.final_ada.weight.dtype
            hf = h.to(dtype=w_dt)
            tf = t_emb.to(dtype=w_dt)
            shift_f, scale_f = self.final_ada(F.silu(tf)).chunk(2, dim=-1)
            hf = self.final_norm(hf) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]
            v_pred = self.patch_out(hf.to(dtype=self.patch_out.weight.dtype))

        pred_3d: Optional[Dict[str, torch.Tensor]] = None
        if return_imprint3d_pred and self.imprint3d_subpredictor is not None and h_mid_for_3d is not None:
            pred_3d = self.imprint3d_subpredictor(h_mid_for_3d, height, width)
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
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        """Predict Rectified Flow velocity v(x_t, t) with shape (B, H*W, patch_dim)."""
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
    ) -> Dict[str, torch.Tensor]:
        """Rectified Flow velocity MSE + linear x0 supervision + optional 2D spatial-gradient loss."""
        B = x0.shape[0]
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

        v_pred, _ = self.forward(
            x_t_f.to(x0.dtype),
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
        )
        with fp32_guard(x0.device):
            vp_f = v_pred.float()
            v_loss = F.mse_loss(vp_f, v_target)
            x0_pred = x_t_f - t_view * vp_f
            x0_loss = F.mse_loss(x0_pred, x0_f)
            total = v_loss + float(x0_weight) * x0_loss

            grad_loss = v_loss.new_zeros(())
            if float(grad_weight) > 0.0:
                p = int(patch_size)
                c = vp_f.shape[-1] // (p * p)
                vp = vp_f.view(B, height, width, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, c, height * p, width * p)
                vt = v_target.view(B, height, width, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, c, height * p, width * p)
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
            "x_t": x_t_f,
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
    ) -> torch.Tensor:
        """Rectified Flow ODE sampler supporting Euler, 2nd-order Midpoint, resolution shift, and dual CFG."""
        x = noise.float().clone()
        B = x.shape[0]
        use_cfg = (float(cfg_scale) != 1.0) and (cond is not None) and (uncond is not None)
        eff_shift = float(self.config.flow_shift if flow_shift is None else flow_shift)
        eff_uncond_masks = domain_masks if uncond_domain_masks is None else uncond_domain_masks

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
                cond_bridge_scale=cond_bridge_scale,
                scene_fusion_scale=scene_fusion_scale,
                domain_masks=domain_masks,
                active_mask_experts=active_mask_experts,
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
                cond_bridge_scale=cond_bridge_scale,
                scene_fusion_scale=scene_fusion_scale if uncond_scene_cond is not None else 0.0,
                domain_masks=eff_uncond_masks,
                active_mask_experts=active_mask_experts,
            )
            with fp32_guard(x.device):
                return v_u.float() + float(cfg_scale) * (v_c.float() - v_u.float())

        with fp32_guard(x.device):
            u = torch.linspace(0.0, 1.0, steps + 1, device=x.device, dtype=torch.float32)
            ts = 1.0 - (u ** float(power))  # t=1 (noise) -> t=0 (data)
            if eff_shift != 1.0:
                ts = (eff_shift * ts) / (1.0 + (eff_shift - 1.0) * ts)
        for k in range(steps):
            t0 = float(ts[k])
            t1 = float(ts[k + 1])
            dt = t1 - t0  # negative
            v0 = _vel(x, t0)
            if method == "midpoint":
                with fp32_guard(x.device):
                    x_mid = x + 0.5 * dt * v0
                v_mid = _vel(x_mid, 0.5 * (t0 + t1))
                with fp32_guard(x.device):
                    x = x + dt * v_mid
            else:
                with fp32_guard(x.device):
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
    """Power-Function Post-Hoc EMA (pHEMA, EDM2).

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
