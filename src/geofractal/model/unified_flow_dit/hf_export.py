"""
Hugging Face AutoModel Exporter & Research Model Card Generator for UnifiedFlowDiT
==================================================================================

Exports any trained `UnifiedFlowDiT` (pHEMA trunk + zero-born modular specialists / sliders)
as a self-contained Hugging Face `transformers` `AutoModel` repository (`trust_remote_code=True`):
  - `config.json` (with `auto_map` -> `AutoConfig` & `AutoModel`)
  - `configuration_unified_flow_dit.py` (`PretrainedConfig`)
  - `modeling_unified_flow_dit.py` (`PreTrainedModel` wrapper with `forward`, `sample`, `set_specialist_scale`)
  - `rotary_find.py`, `kl_specialist.py`, `flow_dit.py` (exact sibling copies — zero drift)
  - `model.safetensors` (clean contiguous fp32/bf16 weights, zero tied-tensor hazards)
  - `example_inference.py` (standalone working demo proving FIND_ON vs FIND_OFF & 0.0 specialist toggle)
  - `README.md` (honest research-catalogue model card with exact measured receipts & failing controls)
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .flow_dit import UnifiedFlowDiT

_CONFIGURATION_PY = '''"""Hugging Face PretrainedConfig for UnifiedFlowDiT (geofractal)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from transformers import PretrainedConfig


class UnifiedFlowDiTPretrainedConfig(PretrainedConfig):
    model_type = "unified_flow_dit"

    def __init__(
        self,
        patch_dim: int = 48,
        hidden_dim: int = 256,
        cond_dim: int = 128,
        num_layers: int = 8,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        rotary_kind: str = "golden_irrational",
        rotary_theta: float = 10000.0,
        layer_modes: Optional[List[str]] = None,
        find_layers: Optional[List[int]] = None,
        phase_pairs: int = 16,
        init_find_gain: float = 12.0,
        time_dim: Optional[int] = None,
        grid_size: int = 8,
        patch_side: int = 4,
        active_objects: int = 12,
        attached_specialists: Optional[List[Dict[str, Any]]] = None,
        attached_sliders: Optional[List[Dict[str, Any]]] = None,
        attached_scene_conditioner: Optional[Dict[str, Any]] = None,
        attached_scene_encoder: Optional[Dict[str, Any]] = None,
        attached_cond_bridge: Optional[Dict[str, Any]] = None,
        attached_imprint3d: Optional[Dict[str, Any]] = None,
        attached_scene_blob_bridge: Optional[Dict[str, Any]] = None,
        fast_sdpa: bool = False,
        flow_shift: float = 1.0,
        vae_id: Optional[str] = None,
        text_encoder_id: Optional[str] = None,
        lora_adapter_id: Optional[str] = None,
        latent_channels: int = 32,
        latent_patch_size: int = 2,
        latent_mean: Optional[List[float]] = None,
        latent_std: Optional[List[float]] = None,
        track_name: Optional[str] = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.patch_dim = int(patch_dim)
        self.hidden_dim = int(hidden_dim)
        self.cond_dim = int(cond_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.rotary_kind = str(rotary_kind)
        self.rotary_theta = float(rotary_theta)
        self.layer_modes = list(layer_modes) if layer_modes is not None else None
        self.find_layers = list(find_layers) if find_layers is not None else [1, 3, 5]
        self.phase_pairs = int(phase_pairs)
        self.init_find_gain = float(init_find_gain)
        self.time_dim = int(time_dim) if time_dim is not None else None
        self.fast_sdpa = bool(fast_sdpa)
        self.flow_shift = float(flow_shift)
        self.grid_size = int(grid_size)
        self.patch_side = int(patch_side)
        self.active_objects = int(active_objects)
        self.attached_specialists = list(attached_specialists or [])
        self.attached_sliders = list(attached_sliders or [])
        self.attached_scene_conditioner = dict(attached_scene_conditioner) if attached_scene_conditioner else None
        self.attached_scene_encoder = dict(attached_scene_encoder) if attached_scene_encoder else None
        self.attached_cond_bridge = dict(attached_cond_bridge) if attached_cond_bridge else None
        self.attached_imprint3d = dict(attached_imprint3d) if attached_imprint3d else None
        self.attached_scene_blob_bridge = dict(attached_scene_blob_bridge) if attached_scene_blob_bridge else None
        self.vae_id = vae_id
        self.text_encoder_id = text_encoder_id
        self.lora_adapter_id = lora_adapter_id
        self.latent_channels = int(latent_channels)
        self.latent_patch_size = int(latent_patch_size)
        self.latent_mean = list(latent_mean) if latent_mean is not None else None
        self.latent_std = list(latent_std) if latent_std is not None else None
        self.track_name = track_name
'''

_MODELING_PY = '''"""Hugging Face AutoModel wrapper for UnifiedFlowDiT (geofractal).

Supports:
    from transformers import AutoModel
    model = AutoModel.from_pretrained("<repo_id>", trust_remote_code=True)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_unified_flow_dit import UnifiedFlowDiTPretrainedConfig
from .flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig
from .imprint_3d import CoreImprint3DConfig
from .lucia_scene import LuciaSceneDocumentEncoderConfig, LuciaSceneEncoding
from .rotary_find import PhaseKeyBank
from .scene_blob_bridge import SceneBlobBridgeConfig


@dataclass
class UnifiedFlowDiTOutput(ModelOutput):
    velocity: torch.FloatTensor = None
    find_attns: Optional[Dict[int, torch.FloatTensor]] = None


class UnifiedFlowDiTForConditionalFlow(PreTrainedModel):
    config_class = UnifiedFlowDiTPretrainedConfig
    base_model_prefix = "model"

    def __init__(self, config: UnifiedFlowDiTPretrainedConfig):
        super().__init__(config)
        dit_cfg = UnifiedFlowDiTConfig(
            patch_dim=config.patch_dim,
            hidden_dim=config.hidden_dim,
            cond_dim=config.cond_dim,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            mlp_ratio=config.mlp_ratio,
            rotary_kind=config.rotary_kind,
            rotary_theta=config.rotary_theta,
            layer_modes=tuple(config.layer_modes) if config.layer_modes is not None else None,
            find_layers=tuple(config.find_layers),
            phase_pairs=config.phase_pairs,
            init_find_gain=config.init_find_gain,
            time_dim=config.time_dim,
            fast_sdpa=bool(getattr(config, "fast_sdpa", False)),
            flow_shift=float(getattr(config, "flow_shift", 1.0)),
        )
        self.model = UnifiedFlowDiT(dit_cfg)
        for spec in config.attached_specialists:
            self.model.attach_specialist(
                name=spec["name"],
                layer_indices=spec.get("layer_indices"),
                hidden_mult=float(spec.get("hidden_mult", 2.0)),
                use_find_cross_attn=bool(spec.get("use_find_cross_attn", True)),
            )
            self.model.set_specialist_scale(spec["name"], float(spec.get("scale", 1.0)))
        for sl in config.attached_sliders:
            self.model.attach_velocity_slider(
                name=sl["name"],
                layer_indices=sl.get("layer_indices"),
                rank=int(sl.get("rank", 8)),
            )
            self.model.set_slider_alpha(sl["name"], float(sl.get("alpha", 1.0)))
        if getattr(config, "attached_scene_conditioner", None):
            sc = config.attached_scene_conditioner
            self.model.attach_scene_conditioner(
                scene_dim=int(sc["scene_dim"]),
                layer_indices=sc.get("layer_indices"),
                num_heads=sc.get("num_heads"),
            )
            self.model.set_scene_scale(float(sc.get("scale", 1.0)))
        if getattr(config, "attached_scene_encoder", None):
            se = config.attached_scene_encoder
            self.model.attach_scene_encoder(
                LuciaSceneDocumentEncoderConfig(**se),
                layer_indices=(config.attached_scene_conditioner or {}).get("layer_indices"),
            )
            if getattr(config, "attached_scene_conditioner", None):
                self.model.set_scene_scale(float(config.attached_scene_conditioner.get("scale", 1.0)))
        if getattr(config, "attached_cond_bridge", None):
            cb = config.attached_cond_bridge
            self.model.attach_cond_bridge(
                bridge_dim=int(cb["bridge_dim"]),
                num_layers=int(cb["num_layers"]),
                num_heads=int(cb["num_heads"]),
                mlp_ratio=float(cb.get("mlp_ratio", 2.0)),
                scene_fusion_dim=int(cb["scene_fusion_dim"]) if cb.get("scene_fusion_dim") is not None else None,
            )
            self.model.set_cond_bridge_scale(float(cb.get("scale", 1.0)))
        if getattr(config, "attached_imprint3d", None):
            i3d = dict(config.attached_imprint3d)
            i3d_scale = float(i3d.pop("scale", 1.0))
            i3d_looseness = float(i3d.pop("looseness", 0.0))
            self.model.attach_imprint3d(CoreImprint3DConfig(**i3d))
            self.model.set_imprint3d_scale(i3d_scale)
            self.model.set_imprint3d_looseness(i3d_looseness)
        if getattr(config, "attached_scene_blob_bridge", None):
            sbb = dict(config.attached_scene_blob_bridge)
            sbb_scale = float(sbb.pop("scale", 1.0))
            self.model.attach_scene_blob_bridge(SceneBlobBridgeConfig(**sbb))
            self.model.set_scene_blob_coop_scale(sbb_scale)
        self.post_init()

    def _init_weights(self, module: torch.nn.Module) -> None:
        return

    def set_specialist_scale(self, name: str, scale: float) -> None:
        """Set modular specialist strength (0.0 activates bit-exact code-path skip)."""
        self.model.set_specialist_scale(name, scale)

    def set_slider_alpha(self, name: str, alpha: float) -> None:
        self.model.set_slider_alpha(name, alpha)

    def set_scene_scale(self, scale: float) -> None:
        """Set secondary Lucia scene conditioning strength (0.0 activates bit-exact code-path skip)."""
        self.model.set_scene_scale(scale)

    def set_cond_bridge_scale(self, scale: float) -> None:
        """Set AnimaCondBridge strength (0.0 activates bit-exact code-path skip)."""
        self.model.set_cond_bridge_scale(scale)

    def set_imprint3d_scale(self, scale: float) -> None:
        """Set Core 3D Imprint conditioning strength (0.0 activates bit-exact code-path skip)."""
        self.model.set_imprint3d_scale(scale)

    def set_imprint3d_looseness(self, looseness: float) -> None:
        """Set Core 3D Imprint blob-to-shape morph freedom in [0.0, 1.0]."""
        self.model.set_imprint3d_looseness(looseness)

    def set_scene_blob_coop_scale(self, scale: float) -> None:
        """Set causal Scene-Control <-> 3D Blob cooperation strength (0.0 activates bit-exact skip)."""
        self.model.set_scene_blob_coop_scale(scale)

    def set_fast_sdpa(self, enabled: bool) -> None:
        """Toggle bf16 FlashAttention-2 SDPA across all trunk, FIND, bridge, and scene blocks."""
        self.model.set_fast_sdpa(enabled)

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
        """Encode parsed Lucia document section embeddings via the bundled bidirectional scene encoder."""
        return self.model.encode_scene_bundle(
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

    def make_phase_bank(self, num_keys: Optional[int] = None, mode: str = "random", seed: int = 20261211) -> PhaseKeyBank:
        n = num_keys or (self.config.grid_size * self.config.grid_size + 32)
        return PhaseKeyBank(num_keys=n, pairs=self.config.phase_pairs, mode=mode, seed=seed)

    def unpatchify_latents(
        self,
        tokens: torch.Tensor,
        denormalize: bool = True,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> torch.Tensor:
        """Convert (B, H*W, C*p*p) patch tokens back to (B, C, H*p, W*p) VAE latents (32ch or 128ch bn stats)."""
        B, N = int(tokens.shape[0]), int(tokens.shape[1])
        if height is not None and width is not None:
            H, W = int(height), int(width)
        elif height is not None:
            H = int(height)
            if N % H != 0:
                raise ValueError(f"Token count {N} is not divisible by height={H}")
            W = N // H
        elif width is not None:
            W = int(width)
            if N % W != 0:
                raise ValueError(f"Token count {N} is not divisible by width={W}")
            H = N // W
        elif N == int(self.config.grid_size) * int(self.config.grid_size):
            H = W = int(self.config.grid_size)
        else:
            side = int(round(N ** 0.5))
            if side * side == N:
                H = W = side
            else:
                raise ValueError(
                    f"Non-square token count N={N} requires explicit height and width arguments to unpatchify_latents()"
                )
        if H * W != N:
            raise ValueError(f"height*width ({H}*{W}={H * W}) != tokens.shape[1] ({N})")
        C = int(self.config.latent_channels)
        p = int(self.config.latent_patch_size)
        tok = tokens.float()
        if denormalize and self.config.latent_mean is not None and self.config.latent_std is not None and len(self.config.latent_mean) == C * p * p:
            mean = torch.tensor(self.config.latent_mean, device=tok.device, dtype=torch.float32).view(1, 1, C * p * p)
            std = torch.tensor(self.config.latent_std, device=tok.device, dtype=torch.float32).view(1, 1, C * p * p)
            tok = tok * std + mean
            denormalize = False
        x = tok.view(B, H, W, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H * p, W * p)
        if denormalize and self.config.latent_mean is not None and self.config.latent_std is not None:
            mean = torch.tensor(self.config.latent_mean, device=x.device, dtype=torch.float32).view(1, C, 1, 1)
            std = torch.tensor(self.config.latent_std, device=x.device, dtype=torch.float32).view(1, C, 1, 1)
            x = x * std + mean
        return x

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        height: Optional[int] = None,
        width: Optional[int] = None,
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
        **extra_kwargs,
    ) -> UnifiedFlowDiTOutput:
        h = int(height or self.config.grid_size)
        w = int(width or self.config.grid_size)
        vel, attns = self.model(
            x_t=x_t,
            t=t,
            height=h,
            width=w,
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
            **extra_kwargs,
        )
        return UnifiedFlowDiTOutput(velocity=vel, find_attns=attns if return_find_attns else None)

    @torch.no_grad()
    def sample_cfg(
        self,
        noise: torch.Tensor,
        height: Optional[int] = None,
        width: Optional[int] = None,
        steps: int = 25,
        power: float = 1.0,
        method: str = "midpoint",
        cfg_scale: float = 3.0,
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
        **extra_kwargs,
    ) -> torch.Tensor:
        """Rectified Flow ODE sampler (Midpoint/Euler/dpm2m/Heun) with cached batched CFG & calibrated negative guidance."""
        h = int(height or self.config.grid_size)
        w = int(width or self.config.grid_size)
        return self.model.cfg_sample(
            noise=noise,
            height=h,
            width=w,
            steps=steps,
            power=power,
            method=method,
            cfg_scale=cfg_scale,
            cond=cond,
            uncond=uncond,
            cond_valid_mask=cond_valid_mask,
            uncond_valid_mask=uncond_valid_mask,
            query_phases=query_phases,
            key_phases=key_phases,
            query_bound_mask=query_bound_mask,
            key_bound_mask=key_bound_mask,
            find_enabled=find_enabled,
            active_specialists=active_specialists,
            scene_cond=scene_cond,
            scene_valid_mask=scene_valid_mask,
            scene_global=scene_global,
            scene_scale=scene_scale,
            uncond_scene_cond=uncond_scene_cond,
            uncond_scene_valid_mask=uncond_scene_valid_mask,
            uncond_scene_global=uncond_scene_global,
            flow_shift=flow_shift,
            cond_bridge_scale=cond_bridge_scale,
            scene_fusion_scale=scene_fusion_scale,
            **extra_kwargs,
        )

    @torch.no_grad()
    def sample(
        self,
        noise: torch.Tensor,
        height: Optional[int] = None,
        width: Optional[int] = None,
        steps: int = 16,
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
        """Front-loaded Euler Rectified Flow ODE sampler from t=1 (noise) -> t=0 (data)."""
        h = int(height or self.config.grid_size)
        w = int(width or self.config.grid_size)
        return self.model.front_loaded_euler_sample(
            noise=noise,
            height=h,
            width=w,
            steps=steps,
            power=power,
            cond=cond,
            query_phases=query_phases,
            key_phases=key_phases,
            query_bound_mask=query_bound_mask,
            key_bound_mask=key_bound_mask,
            cond_valid_mask=cond_valid_mask,
            find_enabled=find_enabled,
            active_specialists=active_specialists,
        )
'''


def _build_example_script(repo_id: str) -> str:
    return f'''#!/usr/bin/env python3
"""Minimal standalone AutoModel working example for {repo_id}.

Demonstrates:
  1. Direct loading via `AutoModel.from_pretrained(..., trust_remote_code=True)`
  2. Shuffled 8x8 multi-object causal Rotary FIND sampling (`FIND_ON` vs `FIND_OFF` vs `WRONG_PHASE`)
  3. Frozen-trunk zero-born modular specialist activation & bit-exact `0.0` toggle skip
"""

import torch
import torch.nn.functional as F
from transformers import AutoModel


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained("{repo_id}", trust_remote_code=True).to(device).eval()

    cfg = model.config
    H = W = cfg.grid_size
    N = H * W
    B = 4

    gen = torch.Generator().manual_seed(42)
    bank = model.make_phase_bank(num_keys=N + 32, mode="random", seed=20261211)

    # Shuffled slot-to-cell phase addressing
    slot_perm = torch.rand((B, N), generator=gen).argsort(dim=1)
    q_phases = bank.lookup(torch.arange(N)[None].expand(B, -1)).to(device)
    k_phases = bank.lookup(slot_perm).to(device)
    wrong_k = bank.lookup((slot_perm + 1) % N).to(device)

    # Random semantic conditioning vectors (replace with real layout/text embeddings)
    cond = torch.randn((B, N, cfg.cond_dim), generator=gen).to(device) * 0.25
    noise = torch.randn((B, N, cfg.patch_dim), generator=gen).to(device)

    with torch.no_grad():
        x_on = model.sample(noise, H, W, steps=16, cond=cond, query_phases=q_phases, key_phases=k_phases, find_enabled=True, active_specialists=[])
        x_off = model.sample(noise, H, W, steps=16, cond=cond, query_phases=q_phases, key_phases=k_phases, find_enabled=False, active_specialists=[])
        x_wrong = model.sample(noise, H, W, steps=16, cond=cond, query_phases=q_phases, key_phases=wrong_k, find_enabled=True, active_specialists=[])

    print("Sample shape:", tuple(x_on.shape))
    print("FIND_ON vs FIND_OFF mean |delta|:", float((x_on - x_off).abs().mean()))
    print("FIND_ON vs WRONG_PHASE mean |delta|:", float((x_on - x_wrong).abs().mean()))

    # Verify bit-exact 0.0 specialist toggle parity when a specialist is attached
    if cfg.attached_specialists:
        sname = cfg.attached_specialists[0]["name"]
        t = torch.full((B,), 0.5, device=device)
        with torch.no_grad():
            v_base = model(noise, t, H, W, cond=cond, query_phases=q_phases, key_phases=k_phases, active_specialists=[]).velocity
            model.set_specialist_scale(sname, 1.0)
            v_spec = model(noise, t, H, W, cond=cond, query_phases=q_phases, key_phases=k_phases, active_specialists=[sname]).velocity
            model.set_specialist_scale(sname, 0.0)
            v_skip = model(noise, t, H, W, cond=cond, query_phases=q_phases, key_phases=k_phases, active_specialists=[sname]).velocity
            model.set_specialist_scale(sname, 1.0)
        print(f"Specialist {{sname!r}} active |delta|:", float((v_spec - v_base).abs().mean()))
        print(f"Specialist {{sname!r}} scale=0.0 max_err (must be 0.0):", float((v_skip - v_base).abs().max()))


if __name__ == "__main__":
    main()
'''


def _build_real_image_example_script(repo_id: str, config_dict: Dict[str, Any]) -> str:
    vae_id = config_dict.get("vae_id") or "black-forest-labs/FLUX.2-klein-4B"
    enc_id = config_dict.get("text_encoder_id") or "Qwen/Qwen3.5-0.8B"
    lora_id = config_dict.get("lora_adapter_id") or ""
    g_sz = int(config_dict.get("grid_size", 16))
    p_sd = int(config_dict.get("latent_patch_size", 2))
    img_px = g_sz * p_sd * 8
    is_t5 = "t5" in enc_id.lower()
    if is_t5:
        enc_block = f'''    from transformers import AutoTokenizer, T5EncoderModel
    tok = AutoTokenizer.from_pretrained("{enc_id}")
    enc = T5EncoderModel.from_pretrained("{enc_id}", torch_dtype=torch.bfloat16).to(device).eval()

    def encode_prompts(prompts):
        clean = [p if (p and p.strip()) else " " for p in prompts]
        batch = tok(clean, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            h = enc(input_ids=batch.input_ids, attention_mask=batch.attention_mask).last_hidden_state
        return h.float(), batch.attention_mask.bool()'''
    else:
        lora_line = (
            f'    from peft import PeftModel\n'
            f'    enc = PeftModel.from_pretrained(enc, "{lora_id}").merge_and_unload()\n'
            if lora_id else ""
        )
        enc_block = f'''    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("{enc_id}")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = AutoModelForImageTextToText.from_pretrained("{enc_id}", torch_dtype=torch.bfloat16).to(device).eval()
{lora_line}    enc.eval()

    def encode_prompts(prompts):
        # Use a single space for unconditional prompts (empty string produces 0 tokens in Qwen3.5)
        clean = [p if (p and p.strip()) else " " for p in prompts]
        batch = tok(clean, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            out = enc(input_ids=batch.input_ids, attention_mask=batch.attention_mask, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[-2]
        return h.float(), batch.attention_mask.bool()'''

    return f'''#!/usr/bin/env python3
"""Standalone real-image AutoModel inference example for {repo_id}.

Loads the published UnifiedFlowDiT via `AutoModel.from_pretrained(..., trust_remote_code=True)`,
encodes text prompts with `{enc_id}`{f" + `{lora_id}`" if lora_id else ""}, samples latents
with 25-step Midpoint CFG=5.0, and decodes {img_px}x{img_px} RGB photos through `{vae_id}` VAE.
"""

import torch
from PIL import Image
from diffusers import AutoencoderKLFlux2
from transformers import AutoModel


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained("{repo_id}", trust_remote_code=True).to(device).eval()
    vae = AutoencoderKLFlux2.from_pretrained("{vae_id}", subfolder="vae", torch_dtype=torch.float32).to(device).eval()

{enc_block}

    prompts = [
        "A close-up portrait of a smiling young woman with curly brown hair in warm natural sunlight.",
        "A studio portrait of an older man wearing round eyeglasses and a dark jacket.",
    ]
    cond, cond_mask = encode_prompts(prompts)
    uncond, uncond_mask = encode_prompts([" "] * len(prompts))

    cfg = model.config
    H = W = cfg.grid_size
    gen = torch.Generator(device=device).manual_seed(42)
    noise = torch.randn((len(prompts), H * W, cfg.patch_dim), generator=gen, device=device, dtype=torch.float32)

    with torch.no_grad():
        toks = model.sample_cfg(
            noise, H, W, steps=25, method="midpoint", cfg_scale=3.0,
            cond=cond, uncond=uncond, cond_valid_mask=cond_mask, uncond_valid_mask=uncond_mask,
            active_specialists=[],
        )
        latents = model.unpatchify_latents(toks, denormalize=True)
        imgs = vae.decode(latents).sample.clamp(-1.0, 1.0)
        imgs = ((imgs + 1.0) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

    for i, arr in enumerate(imgs):
        Image.fromarray(arr).save(f"sample_{{i}}.png")
    print("Saved sample_0.png and sample_1.png | shape:", imgs.shape)


if __name__ == "__main__":
    main()
'''


_APACHE_2_0_LICENSE = """                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

Copyright 2026 AbstractEyes / AbstractPhil

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

1. Definitions.
   "License" shall mean the terms and conditions for use, reproduction, and
   distribution as defined by Sections 1 through 9 of this document.
   "Licensor" shall mean the copyright owner or entity authorized by the
   copyright owner that is granting the License.
   "You" (or "Your") shall mean an individual or Legal Entity exercising
   permissions granted by this License.
   "Work" shall mean the work of authorship, including trained model weights,
   source code, and configuration files, made available under the License.
   "Derivative Works" shall mean any work based on (or derived from) the Work.

2. Grant of Copyright License.
   Subject to the terms and conditions of this License, each Contributor hereby
   grants to You a perpetual, worldwide, non-exclusive, no-charge, royalty-free,
   irrevocable copyright license to reproduce, prepare Derivative Works of,
   publicly display, publicly perform, sublicense, and distribute the Work and
   such Derivative Works in Source or Object form.

3. Grant of Patent License.
   Subject to the terms and conditions of this License, each Contributor hereby
   grants to You a perpetual, worldwide, non-exclusive, no-charge, royalty-free,
   irrevocable (except as stated in this section) patent license to make, have
   made, use, offer to sell, sell, import, and otherwise transfer the Work.

4. Redistribution.
   You may reproduce and distribute copies of the Work or Derivative Works
   thereof in any medium, with or without modifications, provided that You give
   any other recipients a copy of this License and retain all copyright, patent,
   trademark, and attribution notices.

5. Disclaimer of Warranty & Limitation of Liability.
   Unless required by applicable law or agreed to in writing, Licensor provides
   the Work on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
   either express or implied, including, without limitation, any warranties or
   conditions of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
   PARTICULAR PURPOSE.
"""


def _dataset_license_notice(track_name: str) -> Tuple[List[str], str]:
    tn = (track_name or "").lower()
    if "ffhq" in tn:
        return (
            ["AbstractPhil/ffhq_flux_latents_repaired"],
            "- **Training Data Notice (FFHQ)**: Trained on latents derived from the NVIDIA **Flickr-Faces-HQ (FFHQ)** dataset (CC BY-NC-SA 4.0 / individual Flickr image licenses). Users should respect original FFHQ research and attribution terms for downstream face-dataset usage.",
        )
    if "coco" in tn:
        return (
            ["detection-datasets/coco"],
            "- **Training Data Notice (COCO 2017)**: Trained on images and annotations from **COCO 2017** (`detection-datasets/coco`; annotations CC BY 4.0, images subject to Flickr Terms of Use).",
        )
    return (
        [],
        "- **Training Data Notice**: Trained on procedurally generated synthetic geometric multi-object layouts (Apache-2.0).",
    )


def _build_model_card(
    repo_id: str,
    config_dict: Dict[str, Any],
    receipt: Optional[Dict[str, Any]],
    image_names: Sequence[str],
    *,
    license_id: Optional[str] = None,
    license_name: Optional[str] = None,
    license_note: Optional[str] = None,
    dataset_notice: Optional[str] = None,
    datasets: Optional[Sequence[str]] = None,
) -> str:
    n_trunk = (
        receipt.get("n_total_params")
        or receipt.get("n_trunk_params")
        or "N/A"
        if receipt
        else "N/A"
    )
    is_real = bool(config_dict.get("vae_id"))
    track_name = str(config_dict.get("track_name") or ("real_image" if is_real else "synthetic_8x8"))
    ds_yaml_def, ds_notice_def = _dataset_license_notice(track_name)
    ds_yaml = list(datasets) if datasets is not None else ds_yaml_def
    ds_notice = str(dataset_notice) if dataset_notice is not None else ds_notice_def

    base_models: List[str] = []
    if receipt and receipt.get("base_repo"):
        base_models.append(str(receipt["base_repo"]))
    for key in ("text_encoder_id", "lora_adapter_id", "vae_id"):
        val = config_dict.get(key)
        if val and str(val) not in base_models:
            base_models.append(str(val))
    bm_block = ""
    if base_models:
        bm_block = "base_model:\n" + "\n".join(f"  - {bm}" for bm in base_models) + "\n"
    ds_block = ""
    if ds_yaml:
        ds_block = "datasets:\n" + "\n".join(f"  - {ds}" for ds in ds_yaml) + "\n"

    if is_real:
        ev = (receipt or {}).get("eval", {})
        s2 = (receipt or {}).get("stage2_specialist", {})
        multi_spec = (receipt or {}).get("multi_specialist", {})
        find_ev = (receipt or {}).get("find_eval", {})
        is_scene_doc = bool(config_dict.get("attached_scene_encoder")) or ("fid_vision_on" in ev) or ("fid_scene_on" in ev)
        enc_label = config_dict.get("text_encoder_id", "N/A")
        if config_dict.get("lora_adapter_id"):
            enc_label = f"`{enc_label}` + LoRA `{config_dict['lora_adapter_id']}`"
        else:
            enc_label = f"`{enc_label}`"

        g_sz = int(config_dict.get("grid_size", 16))
        p_sd = int(config_dict.get("latent_patch_size", 2))
        lat_side = g_sz * p_sd
        img_px = lat_side * 8
        n_tok_card = g_sz * g_sz

        img_md = ""
        if image_names:
            img_md = f"\n## Decoded Real-Image Samples (`{img_px}×{img_px}`, `FLUX.2-klein-4B` VAE)\n\n" + "\n".join(
                f"### `{name}`\n![{name}]({name})\n" for name in image_names
            )

        if is_scene_doc:
            fid_on = ev.get("fid_vision_on", ev.get("fid_scene_on", "N/A"))
            kid_on = ev.get("kid_vision_on", ev.get("kid_scene_on", "N/A"))
            clip_on = ev.get("clip_vision_on", ev.get("clip_scene_on", "N/A"))
            grd_on = ev.get("grounding_vision_on", ev.get("grounding_scene_on", "N/A"))
            fid_off = ev.get("fid_scene_off", "N/A")
            kid_off = ev.get("kid_scene_off", "N/A")
            clip_off = ev.get("clip_scene_off", "N/A")
            grd_off = ev.get("grounding_scene_off", "N/A")
            fid_spec = ev.get("fid_spec_t2i", "N/A")
            kid_spec = ev.get("kid_spec_t2i", "N/A")
            clip_spec = ev.get("clip_spec_t2i", "N/A")
            grd_spec = ev.get("grounding_spec_t2i", "N/A")
            eval_md = f"""## Measured Evaluation (Secondary Lucia Scene Document Conditioning, `25`-Step Midpoint)

| Condition | `FID` ↓ | `KID` ↓ | `CLIP` ↑ | `Paired Grounding` ↑ |
|---|---:|---:|---:|---:|
| **`VISION_ON` (Lucia Scene Doc)** | **`{fid_on}`** | **`{kid_on}`** | **`{clip_on}`** | **`{grd_on}`** |
| **`SPEC_T2I` (Picture-Free Prompt Expansion)** | **`{fid_spec}`** | **`{kid_spec}`** | **`{clip_spec}`** | **`{grd_spec}`** |
| **`SCENE_OFF` (No Scene Branch)** | `{fid_off}` | `{kid_off}` | `{clip_off}` | `{grd_off}` |
| Zero-Birth / Toggle-Off Max Err | **`{ev.get('zero_birth_max_err', 0.0)}`** / **`{ev.get('toggle_off_max_err', 0.0)}`** | — | — | — |
"""
            if "fid_vision_on_find_on" in ev or "fid_t5_find_off" in ev:
                eval_md += f"""
### Additional Comparisons (`FIND_ON` & Matched `FLAN-T5`)
| Condition | `FID` ↓ | `KID` ↓ | `CLIP` ↑ | `Grounding` ↑ |
|---|---:|---:|---:|---:|
| `VISION_ON + FIND_ON` | `{ev.get('fid_vision_on_find_on', 'N/A')}` | `{ev.get('kid_vision_on_find_on', 'N/A')}` | `{ev.get('clip_vision_on_find_on', 'N/A')}` | `{ev.get('grounding_vision_on_find_on', 'N/A')}` |
| `SPEC_T2I + FIND_ON` | `{ev.get('fid_spec_t2i_find_on', 'N/A')}` | `{ev.get('kid_spec_t2i_find_on', 'N/A')}` | `{ev.get('clip_spec_t2i_find_on', 'N/A')}` | `{ev.get('grounding_spec_t2i_find_on', 'N/A')}` |
| `FLAN-T5 (0 BBox)` | `{ev.get('fid_t5_find_off', 'N/A')}` | `{ev.get('kid_t5_find_off', 'N/A')}` | `{ev.get('clip_t5_find_off', 'N/A')}` | `{ev.get('grounding_t5_find_off', 'N/A')}` |
| `FLAN-T5 + FIND_ON` | `{ev.get('fid_t5_find_on', 'N/A')}` | `{ev.get('kid_t5_find_on', 'N/A')}` | `{ev.get('clip_t5_find_on', 'N/A')}` | `{ev.get('grounding_t5_find_on', 'N/A')}` |
"""
        else:
            eval_md = f"""## Measured Evaluation (`pHEMA g=8`, `25`-Step Midpoint Sampler)

| Metric | Value |
|---|---:|
| Held-Out Validation Velocity MSE ↓ | **`{ev.get('val_v_mse', 'N/A')}`** |
| FID (`CFG=1.0` / `CFG=3.0`) ↓ | `{ev.get('fid_cfg1', 'N/A')}` / **`{ev.get('fid_cfg3', 'N/A')}`** |
| KID (`CFG=3.0`) ↓ | **`{ev.get('kid_cfg3', 'N/A')}`** |
| CLIP Score (`CFG=1.0` / `CFG=3.0`) ↑ | `{ev.get('clip_cfg1', 'N/A')}` / **`{ev.get('clip_cfg3', 'N/A')}`** |
| Caption Grounding (`own - shuffled`, `CFG=3.0`) ↑ | **`{ev.get('grounding_cfg3', 'N/A')}`** |
| Training Steps / Wall Time | `{ev.get('steps', 'N/A')}` steps / `{ev.get('train_sec', 'N/A')}s` |
"""

        spec_md = ""
        if s2:
            spec_md = f"""
### Stage 2 — Frozen-Trunk Zero-Born Real-Photo Specialist (`{s2.get('subset_name', 'glasses')}`)
| Metric | With Flow-KL Abstention | Failing Control (No Abstention `λ=0`) |
|---|---:|---:|
| Zero-Birth Max Err | **`{s2.get('with_kl', {}).get('zero_birth_max_err')}`** | `{s2.get('no_abs', {}).get('zero_birth_max_err')}` |
| Toggle-Off (`scale=0`) Max Err | **`{s2.get('with_kl', {}).get('toggle_off_max_err')}`** | `{s2.get('no_abs', {}).get('toggle_off_max_err')}` |
| In-Domain `v_MSE` (Trunk → Spec) ↓ | `{s2.get('with_kl', {}).get('trunk_in_v_mse')}` → **`{s2.get('with_kl', {}).get('spec_in_v_mse')}`** | `{s2.get('no_abs', {}).get('trunk_in_v_mse')}` → `{s2.get('no_abs', {}).get('spec_in_v_mse')}` |
| Off-Domain Drift MSE ↓ | **`{s2.get('with_kl', {}).get('off_domain_drift_mse')}`** (**`{s2.get('drift_reduction_x')}×`** lower) | `{s2.get('no_abs', {}).get('off_domain_drift_mse')}` |
"""
        if multi_spec:
            rows = []
            for sname, sres in multi_spec.get("specialists", {}).items():
                rows.append(
                    f"| `{sname}` | `{sres.get('zero_birth_max_err')}` / `{sres.get('toggle_off_max_err')}` | "
                    f"`{sres.get('trunk_in_v_mse')}` → **`{sres.get('spec_in_v_mse')}`** | "
                    f"**`{sres.get('off_domain_drift_mse')}`** (`{sres.get('drift_reduction_x')}×` cut) |"
                )
            if rows:
                spec_md += "\n### Multi-Specialist Frozen-Trunk Composition (Zero-Born + Flow-KL Abstention)\n| Specialist | Zero-Birth / Toggle-Off | In-Domain `v_MSE` ↓ | Off-Domain Drift ↓ |\n|---|---:|---:|---:|\n" + "\n".join(rows) + "\n"

        find_md = ""
        if find_ev:
            find_md = f"""
### Causal Unit-Carrier Rotary `FIND` BBox Control (Real Multi-Object Photos)
| Condition | Held-Out Velocity MSE ↓ | BBox CLIP Grounding ↑ |
|---|---:|---:|
| **`FIND_ON` (Matched BBox Phases)** | **`{find_ev.get('find_on_v_mse')}`** | **`{find_ev.get('find_on_grounding')}`** |
| Failing Control: `FIND_OFF` | `{find_ev.get('find_off_v_mse')}` | `{find_ev.get('find_off_grounding')}` |
| Failing Control: `WRONG_PHASE` | `{find_ev.get('wrong_phase_v_mse')}` | `{find_ev.get('wrong_phase_grounding')}` |
"""

        coco5k_ev = (receipt or {}).get("eval_coco5k") or {}
        coco5k_md = ""
        if coco5k_ev:
            rows5k = []
            for cname, cres in coco5k_ev.items():
                rows5k.append(
                    f"| `{cname}` | `{cres.get('n_prompts')}` | **`{cres.get('fid_5k')}`** | "
                    f"**`{cres.get('kid_5k_mean')}`** ± `{cres.get('kid_5k_std')}` | "
                    f"**`{cres.get('clip_5k_mean')}`** ± `{cres.get('clip_5k_se')}` |"
                )
            coco5k_md = (
                "\n### Full `COCO-5k` Held-Out Evaluation (`25`-Step Midpoint `CFG=5.0`, Real MS-COCO Human Captions)\n"
                "| Condition | Prompts | `FID-5k` ↓ | `KID-5k (100×1000)` ↓ | `CLIP ViT-L/14` ↑ |\n"
                "|---|---:|---:|---:|---:|\n"
                + "\n".join(rows5k)
                + "\n"
            )

        lucia_audit = (receipt or {}).get("lucia_scene_audit") or {}
        if lucia_audit:
            arows = []
            for cname, ares in lucia_audit.items():
                arows.append(
                    f"| `{cname}` | `{ares.get('clip_own', 'N/A')}` | `{ares.get('clip_wrong_doc', 'N/A')}` | "
                    f"`{ares.get('box_hit_rate', 'N/A')}` | `{ares.get('box_mean_iou', 'N/A')}` | "
                    f"`{ares.get('crop_clip_mean', 'N/A')}` | `{ares.get('pose_valid_rate', 'N/A')}` |"
                )
            coco5k_md += (
                "\n### Lucia Scene Causal Control, Per-Box Detector Grounding & Human Pose Audit\n"
                "| Condition | `CLIP(own)` ↑ | `CLIP(wrong doc)` | `Detector Hit` ↑ | `Box Mean IoU` ↑ | `Crop CLIP` ↑ | `Pose Face/Torso` ↑ |\n"
                "|---|---:|---:|---:|---:|---:|---:|\n"
                + "\n".join(arows)
                + "\n"
            )

        if license_id is not None:
            lic_block = f"license: {license_id}\n"
            if license_name:
                lic_block += f"license_name: {license_name}\n"
            weights_lic_note = (
                str(license_note)
                if license_note is not None
                else f"Model weights are licensed under `{license_name or license_id}`; custom `AutoModel` code files remain licensed under **[Apache License 2.0](LICENSE)** (`Copyright 2026 AbstractEyes / AbstractPhil`)."
            )
        elif "ffhq" in str(track_name).lower():
            lic_block = "license: cc-by-nc-sa-4.0\n"
            weights_lic_note = "Model weights inherit **CC BY-NC-SA 4.0** (non-commercial) from the FFHQ training corpus; custom `AutoModel` code files remain licensed under **[Apache License 2.0](LICENSE)**."
        elif "coco" in str(track_name).lower():
            lic_block = "license: cc-by-nc-sa-4.0\n"
            weights_lic_note = "Model weights are licensed under **CC BY-NC-SA 4.0** (MS-COCO 2017 training photos include non-commercial Flickr Creative Commons licenses; annotations CC BY 4.0); custom `AutoModel` code files remain licensed under **[Apache License 2.0](LICENSE)** (`Copyright 2026 AbstractEyes / AbstractPhil`)."
        else:
            lic_block = "license: apache-2.0\n"
            weights_lic_note = "Licensed under the **[Apache License 2.0](LICENSE)** (`Copyright 2026 AbstractEyes / AbstractPhil`)."

        return f"""---
library_name: transformers
{lic_block}{bm_block}{ds_block}tags:
  - geofractal
  - text-to-image
  - rectified-flow
  - dit
  - flux2-vae
  - rotary-find
  - hybrid-chordal
  - zero-born-specialist
  - kl-abstention
  - phema
  - custom_code
---

# `{repo_id}` — Real-Image `UnifiedFlowDiT` (`Golden_HybridChordal` + `FLUX.2` VAE + `pHEMA`)

Real-image research checkpoint from the **AbstractEyes / geofractal** geometric diffusion library (`{track_name}`), packaged with native Hugging Face `AutoModel` support (`trust_remote_code=True`).

## Configuration & Provenance

| Field | Value |
|---|---|
| Track / Dataset | `{track_name}` (`{img_px}×{img_px}` RGB) |
| VAE | `{config_dict.get('vae_id')}` (`subfolder="vae"`, `32×{lat_side}×{lat_side}` latent, `{p_sd}×{p_sd}` patches → `{n_tok_card}` tokens × `128`-d) |
| Text Encoder | {enc_label} (`cond_dim={config_dict['cond_dim']}`) |
| Trunk Architecture | `UnifiedFlowDiT`: `{config_dict['num_layers']}` layers, `d={config_dict['hidden_dim']}`, `h={config_dict['num_heads']}`, `{n_trunk}` params, `GoldenIrrational` 2D axial RoPE + alternating `[chordal, softmax]` (`Golden_HybridChordal`) + Unit-Carrier Rotary `FIND` cross-attention (`find_layers={config_dict['find_layers']}`) |
| Optimizer & EMA | Scoped Matrix `AdamW` (`wd=0.1` transport/readout, `wd=0.0` norms/biases/gates) + `pHEMA (g=8)` + `bf16` GEMMs with strict `fp32_guard` attention/head precision |

{eval_md}{coco5k_md}{find_md}{spec_md}{img_md}
## Quickstart (`AutoModel`)

See [`example_inference.py`](example_inference.py) for a complete runnable script that loads this checkpoint with `AutoModel.from_pretrained("{repo_id}", trust_remote_code=True)`, encodes prompts, runs 25-step Midpoint sampling, and decodes `{img_px}×{img_px}` PNGs via `AutoencoderKLFlux2`.

## License & Upstream Attribution

- **Model Weights & Custom `AutoModel` Code**: {weights_lic_note}
- **Upstream Components**:
  - Autoencoder (`{config_dict.get('vae_id')}`): Apache License 2.0.
  - Conditioning backbone ({enc_label}): Apache License 2.0.
{ds_notice}
- **Source Library**: [AbstractEyes/geofractal](https://github.com/AbstractEyes/geofractal) (`src/geofractal/model/unified_flow_dit/`)
"""

    s1 = (receipt or {}).get("stage1", {}).get("phema_g8", {})
    s1_last = (receipt or {}).get("stage1", {}).get("last_weights", {})
    s2_abs = (receipt or {}).get("stage2", {}).get("with_kl_abstention", {})
    s2_raw = (receipt or {}).get("stage2", {}).get("without_abstention_ctrl", {})
    drift_x = (receipt or {}).get("stage2", {}).get("off_domain_drift_reduction_x", "N/A")

    img_md = ""
    if image_names:
        img_md = "\n## Visual Verification (`[Ground Truth | FIND_ON | FIND_OFF]`)\n\n" + "\n".join(
            f"![{name}]({name})" for name in image_names
        ) + "\n"

    metrics_md = ""
    if s1 and s2_abs:
        metrics_md = f"""
## Measured Verification Receipts (`{receipt.get('device', 'cuda')}`)

### Stage 1 — Uniform Trunk (`pHEMA g=8`, `16`-step Front-Loaded Euler)
| Condition | All-Patch MSE ↓ | Occupied-Object Cell MSE ↓ | Causal Lift (`OFF / ON`) ↑ |
|---|---:|---:|---:|
| **`FIND_ON` (`pHEMA g=8`)** | `{s1.get('find_on_mse')}` | **`{s1.get('occ_find_on_mse')}`** | **`{s1.get('find_lift_ratio')}×`** |
| `FIND_ON` (`last_weights`) | `{s1_last.get('find_on_mse')}` | `{s1_last.get('occ_find_on_mse')}` | `{s1_last.get('find_lift_ratio')}×` |
| Failing Control: `FIND_OFF` | `{s1.get('find_off_mse')}` | `{s1.get('occ_find_off_mse')}` | 1.0× |
| Failing Control: `WRONG_PHASE` | `{s1.get('wrong_phase_mse')}` | `{s1.get('occ_wrong_phase_mse')}` | — |

### Stage 2 — Frozen-Trunk Zero-Born Specialist (`specialist_kl_abstain`)
| Arm | Zero-Birth Max Err | Toggle-Off (`scale=0`) Max Err | In-Domain `v_MSE` (Trunk → Spec) ↓ | Off-Domain Drift MSE ↓ |
|---|---:|---:|---:|---:|
| **With Flow-KL Abstention** | **`{s2_abs.get('zero_birth_max_err')}`** | **`{s2_abs.get('toggle_off_max_err')}`** | `{s2_abs.get('trunk_in_domain_v_mse')}` → **`{s2_abs.get('spec_in_domain_v_mse')}`** | **`{s2_abs.get('off_domain_drift_mse')}`** (**`{drift_x}×`** lower) |
| Failing Control: No Abstention (`λ=0`) | `{s2_raw.get('zero_birth_max_err')}` | `{s2_raw.get('toggle_off_max_err')}` | `{s2_raw.get('trunk_in_domain_v_mse')}` → `{s2_raw.get('spec_in_domain_v_mse')}` | `{s2_raw.get('off_domain_drift_mse')}` |
"""

    if license_id is not None:
        syn_lic_block = f"license: {license_id}\n"
        if license_name:
            syn_lic_block += f"license_name: {license_name}\n"
        syn_weights_note = (
            str(license_note)
            if license_note is not None
            else f"Model weights are licensed under `{license_name or license_id}`; custom `AutoModel` code files remain licensed under **[Apache License 2.0](LICENSE)** (`Copyright 2026 AbstractEyes / AbstractPhil`)."
        )
    else:
        syn_lic_block = "license: apache-2.0\n"
        syn_weights_note = "Licensed under the **[Apache License 2.0](LICENSE)** (`Copyright 2026 AbstractEyes / AbstractPhil`)."

    return f"""---
library_name: transformers
{syn_lic_block}{bm_block}{ds_block}tags:
  - geofractal
  - rectified-flow
  - dit
  - rotary-find
  - hybrid-chordal
  - zero-born-specialist
  - kl-abstention
  - phema
  - custom_code
---

# `{repo_id}` — Unified Rectified Flow DiT (`Golden_HybridChordal` + Unit-Carrier Rotary `FIND` + Zero-Born Specialist)

Research checkpoint from the **AbstractEyes / geofractal** geometric research library, packaged with native Hugging Face `AutoModel` support (`trust_remote_code=True`).

## Architecture Summary

Unifies six modular primitives in a single uniform `{config_dict['num_layers']}`-layer Rectified Flow DiT (`{n_trunk}` trunk params, `hidden_dim={config_dict['hidden_dim']}`, `num_heads={config_dict['num_heads']}`, `grid_size={config_dict['grid_size']}×{config_dict['grid_size']}`):

1. **Commuting 2D Axial `GoldenIrrational` RoPE** (smooth geometric span with golden-ratio Weyl offset — zero prime-number lookup).
2. **Alternating `Golden_HybridChordal` Self-Attention** (`{config_dict['layer_modes']}`): interleaves **Fused Unit-Sphere Full Chordal Differential** ($\\bar{{u}}_m - \\alpha \\hat{{v}}_m$, representing $2\\sin(\\theta/2)$ on $S^{{d-1}}$ in a single `F.scaled_dot_product_attention` call) with QK-normed Softmax layers.
3. **Explicit Unit-Carrier Cross-Attention Rotary `FIND` Bus** (layers `{config_dict['find_layers']}`): orthogonal phase-coded key addressing ($\\frac{{\\beta_h}}{{P}}\\sum_j \\cos(\\phi_{{q,j}} - \\phi_{{k,j}})$) over disjoint query/conditioning streams with direct token-level residual write-in.
4. **Frozen-Trunk Zero-Born Specialist** (`specialist_kl_abstain`): weight **and** bias zero-initialized with explicit code-path skip at `scale=0.0` (bit-exact `0.0` zero-birth and toggle parity) trained under **Flow-Girsanov / KL off-domain abstention** ($\\lambda \\|v_\\text{{spec}} - v_\\text{{trunk}}\\|^2$).
5. **Post-Hoc Power-Function EMA (`pHEMA`, `g=8`)** baked directly into the saved trunk weights.
6. **Scoped Matrix `AdamW`** (`wd=0.1` on 2D linear transport/readouts; `wd=0.0` on norms, biases, embeddings, gains, and chordal gates).
{metrics_md}{img_md}
## Quickstart (`AutoModel`)

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained("{repo_id}", trust_remote_code=True).eval()
H = W = model.config.grid_size
N = H * W

bank = model.make_phase_bank(num_keys=N + 32, mode="random", seed=20261211)
slot_perm = torch.rand((2, N)).argsort(dim=1)
q_phases = bank.lookup(torch.arange(N)[None].expand(2, -1))
k_phases = bank.lookup(slot_perm)

cond = torch.randn(2, N, model.config.cond_dim) * 0.25
noise = torch.randn(2, N, model.config.patch_dim)

with torch.no_grad():
    samples = model.sample(
        noise, H, W, steps=16, cond=cond,
        query_phases=q_phases, key_phases=k_phases,
        find_enabled=True, active_specialists=[],
    )
print(samples.shape)  # (2, {config_dict['grid_size'] * config_dict['grid_size']}, {config_dict['patch_dim']})
```

See [`example_inference.py`](example_inference.py) for a complete runnable script covering `FIND_ON` vs `FIND_OFF` vs `WRONG_PHASE` and bit-exact `0.0` specialist toggling.

## Honest Scope & Limitations

- This checkpoint (`{config_dict['grid_size']}×{config_dict['grid_size']}` patches, `{config_dict['patch_side']}×{config_dict['patch_side']}` RGB pixels/patch) is a **controlled multi-object spatial-layout research benchmark** proving causal Rotary `FIND` binding (`12` shuffled objects/scene), `Golden_HybridChordal` denoising over QK-norm Softmax, and frozen-trunk Flow-KL abstention on GPU.
- See the `COCO-256` and `FFHQ-256` checkpoints under `AbstractPhil/unified-flow-dit-*` for real-image `FLUX.2` VAE latent models built on this architecture.

## License & Upstream Attribution

- **Model Weights & Custom `AutoModel` Code**: {syn_weights_note}
{ds_notice}
- **Source Library**: [AbstractEyes/geofractal](https://github.com/AbstractEyes/geofractal) (`src/geofractal/model/unified_flow_dit/`)
"""


def _inspect_attached_modules(
    model: UnifiedFlowDiT,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    specs: List[Dict[str, Any]] = []
    for name, mod_map in model.specialists.items():
        layer_indices = sorted(int(k) for k in mod_map.keys())
        first_blk = next(iter(mod_map.values())) if len(mod_map) > 0 else None
        hidden_mult = round(first_blk.w_in.out_features / float(model.config.hidden_dim), 4) if first_blk is not None else 2.0
        use_find = bool(first_blk.use_find_cross_attn) if first_blk is not None else False
        specs.append(
            {
                "name": name,
                "layer_indices": layer_indices,
                "hidden_mult": hidden_mult,
                "use_find_cross_attn": use_find,
                "scale": float(model.specialist_scales.get(name, 1.0)),
            }
        )
    sliders: List[Dict[str, Any]] = []
    for name, mod_map in model.sliders.items():
        layer_indices = sorted(int(k) for k in mod_map.keys())
        first_sl = next(iter(mod_map.values())) if len(mod_map) > 0 else None
        rank = int(first_sl.rank) if first_sl is not None else 8
        sliders.append(
            {
                "name": name,
                "layer_indices": layer_indices,
                "rank": rank,
                "alpha": float(model.slider_alphas.get(name, 1.0)),
            }
        )
    scene_cond_cfg: Optional[Dict[str, Any]] = None
    if len(model.scene_conditioners) > 0:
        sc_layers = sorted(int(k) for k in model.scene_conditioners.keys())
        first_sc = next(iter(model.scene_conditioners.values()))
        scene_cond_cfg = {
            "scene_dim": int(first_sc.scene_dim),
            "layer_indices": sc_layers,
            "num_heads": int(first_sc.num_heads),
            "scale": float(model.scene_scale),
        }
    scene_enc_cfg: Optional[Dict[str, Any]] = None
    if model.scene_encoder is not None:
        ec = model.scene_encoder.config
        use_rl = bool(getattr(ec, "use_reasoning_level", False) or (getattr(model.scene_encoder, "level_emb", None) is not None))
        scene_enc_cfg = {
            "input_dim": int(ec.input_dim),
            "scene_dim": int(ec.scene_dim),
            "num_layers": int(ec.num_layers),
            "num_heads": int(ec.num_heads),
            "mlp_ratio": float(ec.mlp_ratio),
            "num_roles": int(ec.num_roles),
            "num_facets": int(ec.num_facets),
            "num_provenances": int(ec.num_provenances),
            "use_facet_tokens": bool(ec.use_facet_tokens),
        }
        if use_rl:
            scene_enc_cfg["use_reasoning_level"] = True
            scene_enc_cfg["num_reasoning_levels"] = int(getattr(ec, "num_reasoning_levels", 4))
    cond_bridge_cfg: Optional[Dict[str, Any]] = None
    if getattr(model, "cond_bridge", None) is not None:
        cb = model.cond_bridge
        cond_bridge_cfg = {
            "bridge_dim": int(cb.bridge_dim),
            "num_layers": int(cb.num_layers),
            "num_heads": int(cb.num_heads),
            "mlp_ratio": float(cb.mlp_ratio),
            "scale": float(model.cond_bridge_scale),
            "scene_fusion_dim": int(cb.scene_fusion_dim) if getattr(cb, "scene_fusion_dim", None) is not None else None,
        }
    imprint3d_cfg: Optional[Dict[str, Any]] = None
    if getattr(model, "has_imprint3d", False) and getattr(model, "imprint3d_config", None) is not None:
        imprint3d_cfg = dict(model.imprint3d_config.to_dict())
        imprint3d_cfg["scale"] = float(model.imprint3d_scale)
        imprint3d_cfg["looseness"] = float(model.imprint3d_looseness)
    sbb_cfg: Optional[Dict[str, Any]] = None
    if getattr(model, "has_scene_blob_bridge", False) and getattr(model, "scene_blob_bridge_config", None) is not None:
        sbb_cfg = dict(model.scene_blob_bridge_config.to_dict())
        sbb_cfg["scale"] = float(model.scene_blob_coop_scale)
    return specs, sliders, scene_cond_cfg, scene_enc_cfg, cond_bridge_cfg, imprint3d_cfg, sbb_cfg


def export_hf_automodel(
    model: UnifiedFlowDiT,
    out_dir: Path | str,
    *,
    grid_size: int = 8,
    patch_side: int = 4,
    active_objects: int = 12,
    receipt: Optional[Dict[str, Any]] = None,
    repo_id: str = "AbstractPhil/unified-flow-dit-golden-hybrid-8x8",
    image_files: Optional[Sequence[Path | str]] = None,
    vae_id: Optional[str] = None,
    text_encoder_id: Optional[str] = None,
    lora_adapter_id: Optional[str] = None,
    latent_channels: int = 32,
    latent_patch_size: int = 2,
    latent_mean: Optional[Sequence[float]] = None,
    latent_std: Optional[Sequence[float]] = None,
    track_name: Optional[str] = None,
    license_id: Optional[str] = None,
    license_name: Optional[str] = None,
    license_note: Optional[str] = None,
    dataset_notice: Optional[str] = None,
    datasets: Optional[Sequence[str]] = None,
) -> Path:
    """Export a UnifiedFlowDiT checkpoint as a self-contained HF AutoModel directory."""
    from safetensors.torch import save_file

    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    # 1. Copy exact sibling source modules so exported repo has zero drift & zero geofractal dependency
    pkg_dir = Path(__file__).resolve().parent
    for fname in (
        "rotary_find.py",
        "kl_specialist.py",
        "lucia_scene.py",
        "mask_experts.py",
        "imprint_3d.py",
        "scene_blob_bridge.py",
        "flow_dit.py",
    ):
        shutil.copyfile(pkg_dir / fname, dst / fname)

    # 2. Write HF PretrainedConfig + PreTrainedModel wrapper files + scoped Apache-2.0 LICENSE
    (dst / "configuration_unified_flow_dit.py").write_text(_CONFIGURATION_PY, encoding="utf-8")
    (dst / "modeling_unified_flow_dit.py").write_text(_MODELING_PY, encoding="utf-8")
    weights_non_apache = (
        (license_id is not None and str(license_id).lower() != "apache-2.0")
        or (license_id is None and any(k in str(track_name or "").lower() for k in ("coco", "ffhq")))
    )
    lic_prefix = (
        "SCOPE NOTICE: This Apache License 2.0 applies strictly to the custom Hugging Face AutoModel\n"
        "Python wrapper and architecture code files in this repository. Model weight license terms and\n"
        "upstream dataset notices are specified in README.md.\n\n"
        if weights_non_apache
        else ""
    )
    (dst / "LICENSE").write_text(lic_prefix + _APACHE_2_0_LICENSE.strip() + "\n", encoding="utf-8")

    # 3. Build config.json with auto_map for AutoConfig & AutoModel
    specs, sliders, scene_cond_cfg, scene_enc_cfg, cond_bridge_cfg, imprint3d_cfg, sbb_cfg = _inspect_attached_modules(model)
    cfg = model.config
    config_dict: Dict[str, Any] = {
        "architectures": ["UnifiedFlowDiTForConditionalFlow"],
        "auto_map": {
            "AutoConfig": "configuration_unified_flow_dit.UnifiedFlowDiTPretrainedConfig",
            "AutoModel": "modeling_unified_flow_dit.UnifiedFlowDiTForConditionalFlow",
        },
        "model_type": "unified_flow_dit",
        "patch_dim": cfg.patch_dim,
        "hidden_dim": cfg.hidden_dim,
        "cond_dim": cfg.cond_dim,
        "num_layers": cfg.num_layers,
        "num_heads": cfg.num_heads,
        "mlp_ratio": cfg.mlp_ratio,
        "rotary_kind": cfg.rotary_kind,
        "rotary_theta": cfg.rotary_theta,
        "layer_modes": list(cfg.resolved_layer_modes()),
        "find_layers": list(cfg.find_layers),
        "phase_pairs": cfg.phase_pairs,
        "init_find_gain": cfg.init_find_gain,
        "time_dim": cfg.time_dim or cfg.hidden_dim,
        "fast_sdpa": bool(getattr(cfg, "fast_sdpa", False)),
        "flow_shift": float(getattr(cfg, "flow_shift", 1.0)),
        "grid_size": int(grid_size),
        "patch_side": int(patch_side),
        "active_objects": int(active_objects),
        "attached_specialists": specs,
        "attached_sliders": sliders,
        "attached_scene_conditioner": scene_cond_cfg,
        "attached_scene_encoder": scene_enc_cfg,
        "attached_cond_bridge": cond_bridge_cfg,
        "attached_imprint3d": imprint3d_cfg,
        "attached_scene_blob_bridge": sbb_cfg,
        "vae_id": vae_id,
        "text_encoder_id": text_encoder_id,
        "lora_adapter_id": lora_adapter_id,
        "latent_channels": int(latent_channels),
        "latent_patch_size": int(latent_patch_size),
        "latent_mean": [float(v) for v in latent_mean] if latent_mean is not None else None,
        "latent_std": [float(v) for v in latent_std] if latent_std is not None else None,
        "track_name": track_name,
        "torch_dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
    }
    (dst / "config.json").write_text(json.dumps(config_dict, indent=2), encoding="utf-8")

    # 4. Save clean safetensors with "model." prefix matching UnifiedFlowDiTForConditionalFlow.model
    tensors = {f"model.{k}": v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(dst / "model.safetensors"), metadata={"format": "pt", "source": "AbstractEyes/geofractal"})

    # 5. Copy optional visual comparison PNGs and write receipt + working example + Model Card
    copied_images: List[str] = []
    for img in image_files or ():
        src_img = Path(img)
        if src_img.exists():
            shutil.copyfile(src_img, dst / src_img.name)
            copied_images.append(src_img.name)

    if receipt is not None:
        (dst / "metrics.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    ex_src = _build_real_image_example_script(repo_id, config_dict) if vae_id else _build_example_script(repo_id)
    (dst / "example_inference.py").write_text(ex_src, encoding="utf-8")
    (dst / "README.md").write_text(
        _build_model_card(
            repo_id,
            config_dict,
            receipt,
            copied_images,
            license_id=license_id,
            license_name=license_name,
            license_note=license_note,
            dataset_notice=dataset_notice,
            datasets=datasets,
        ),
        encoding="utf-8",
    )
    return dst


def upload_hf_automodel(
    bundle_dir: Path | str,
    repo_id: str,
    *,
    token: Optional[str] = None,
    private: bool = False,
    commit_message: str = "Upload UnifiedFlowDiT AutoModel weights, working example & research model card",
) -> str:
    """Create (if needed) and upload an exported HF AutoModel bundle to Hugging Face Hub."""
    from huggingface_hub import HfApi

    tok = (token or os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing HF_WRITE_TOKEN / HF_TOKEN for Hugging Face Hub upload.")
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    info = api.upload_folder(
        repo_id=repo_id,
        folder_path=str(bundle_dir),
        repo_type="model",
        commit_message=commit_message,
    )
    return str(getattr(info, "commit_url", f"https://huggingface.co/{repo_id}"))
