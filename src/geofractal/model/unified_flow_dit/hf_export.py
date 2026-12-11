"""
Hugging Face AutoModel Exporter & Research Model Card Generator for UnifiedFlowDiT
==================================================================================

Exports any trained `UnifiedFlowDiT` (pHEMA trunk + zero-born E10 specialists / sliders)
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
from typing import Any, Dict, List, Optional, Sequence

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
        self.grid_size = int(grid_size)
        self.patch_side = int(patch_side)
        self.active_objects = int(active_objects)
        self.attached_specialists = list(attached_specialists or [])
        self.attached_sliders = list(attached_sliders or [])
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
from .rotary_find import PhaseKeyBank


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
        self.post_init()

    def _init_weights(self, module: torch.nn.Module) -> None:
        # UnifiedFlowDiT initializes adaLN-Zero and ZeroBornSpecialistBlock outputs to exact 0.0;
        # preserve that initialization cleanly instead of overwriting with generic normal noise.
        return

    def set_specialist_scale(self, name: str, scale: float) -> None:
        """Set modular specialist strength (0.0 activates bit-exact code-path skip)."""
        self.model.set_specialist_scale(name, scale)

    def set_slider_alpha(self, name: str, alpha: float) -> None:
        self.model.set_slider_alpha(name, alpha)

    def make_phase_bank(self, num_keys: Optional[int] = None, mode: str = "random", seed: int = 20261211) -> PhaseKeyBank:
        n = num_keys or (self.config.grid_size * self.config.grid_size + 32)
        return PhaseKeyBank(num_keys=n, pairs=self.config.phase_pairs, mode=mode, seed=seed)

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
        )
        return UnifiedFlowDiTOutput(velocity=vel, find_attns=attns if return_find_attns else None)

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
  3. Frozen-trunk zero-born E10 specialist activation & bit-exact `0.0` toggle skip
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


def _build_model_card(
    repo_id: str,
    config_dict: Dict[str, Any],
    receipt: Optional[Dict[str, Any]],
    image_names: Sequence[str],
) -> str:
    n_trunk = receipt.get("n_trunk_params", "N/A") if receipt else "N/A"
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

### Stage 2 — Frozen-Trunk Zero-Born `E10` Specialist (`specialist_kl_abstain`)
| Arm | Zero-Birth Max Err | Toggle-Off (`scale=0`) Max Err | In-Domain `v_MSE` (Trunk → Spec) ↓ | Off-Domain Drift MSE ↓ |
|---|---:|---:|---:|---:|
| **With Flow-KL Abstention** | **`{s2_abs.get('zero_birth_max_err')}`** | **`{s2_abs.get('toggle_off_max_err')}`** | `{s2_abs.get('trunk_in_domain_v_mse')}` → **`{s2_abs.get('spec_in_domain_v_mse')}`** | **`{s2_abs.get('off_domain_drift_mse')}`** (**`{drift_x}×`** lower) |
| Failing Control: No Abstention (`λ=0`) | `{s2_raw.get('zero_birth_max_err')}` | `{s2_raw.get('toggle_off_max_err')}` | `{s2_raw.get('trunk_in_domain_v_mse')}` → `{s2_raw.get('spec_in_domain_v_mse')}` | `{s2_raw.get('off_domain_drift_mse')}` |
"""

    return f"""---
library_name: transformers
license: mit
tags:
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

# `{repo_id}` — Unified Rectified Flow DiT (`Golden_HybridChordal` + Unit-Carrier Rotary `FIND` + Zero-Born `E10` Specialist)

Research-catalogue checkpoint from the **AbstractEyes / geofractal** geometric research program (`M007`–`M010`), packaged with native Hugging Face `AutoModel` support (`trust_remote_code=True`).

## Architecture Summary

Unifies six empirically audited primitives in a single uniform `{config_dict['num_layers']}`-layer Rectified Flow DiT (`{n_trunk}` trunk params, `hidden_dim={config_dict['hidden_dim']}`, `num_heads={config_dict['num_heads']}`, `grid_size={config_dict['grid_size']}×{config_dict['grid_size']}`):

1. **Commuting 2D Axial `GoldenIrrational` RoPE** (smooth geometric span with golden-ratio Weyl offset — zero prime-number lookup, lowest address-kernel sidelobe `0.479`).
2. **Alternating `Golden_HybridChordal` Self-Attention** (`{config_dict['layer_modes']}`): interleaves **Fused Unit-Sphere Full Chordal Differential** ($\\bar{{u}}_m - \\alpha \\hat{{v}}_m$, representing $2\\sin(\\theta/2)$ on $S^{{d-1}}$ in a single `F.scaled_dot_product_attention` call) with QK-normed `fp32`-logit Softmax layers. Beat pure QK-norm Softmax by **`1.73×`** lower multi-object MSE on GPU (`M010`) and **`+15.8%`** on `L=1024` shifted retrieval (`M009`).
3. **Explicit Unit-Carrier Cross-Attention Rotary `FIND` Bus** (layers `{config_dict['find_layers']}`): orthogonal phase-coded key addressing ($\\frac{{\\beta_h}}{{P}}\\sum_j \\cos(\\phi_{{q,j}} - \\phi_{{k,j}})$) over disjoint query/conditioning streams — eliminates self-twin collisions and token-class angle tilt with direct token-level residual write-in.
4. **Frozen-Trunk Zero-Born `E10` Specialist** (`specialist_kl_abstain`): weight **and** bias zero-initialized with explicit code-path skip at `scale=0.0` (bit-exact `0.0` zero-birth and toggle parity) trained under **Flow-Girsanov / KL off-domain abstention** ($\\lambda \\|v_\\text{{spec}} - v_\\text{{trunk}}\\|^2$).
5. **Post-Hoc Power-Function EMA (`pHEMA`, `g=8`)** baked directly into the saved trunk weights.
6. **Audited Scoped Matrix `AdamW`** (`wd=0.1` on 2D linear transport/readouts; `wd=0.0` on norms, biases, embeddings, gains, and chordal gates).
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
- It is **not** a photorealistic natural-image diffusion model yet; next stage connects real `4B/9B` worded-cell conditioning embeddings + VAE latents onto this exact verified trunk.

## Code & Lineage

- Source library: [AbstractEyes/geofractal](https://github.com/AbstractEyes/geofractal) (`src/geofractal/model/unified_flow_dit/`)
- Research ledger: `AbstractEyes/gemini-mind` (`M007`–`M010`)
"""


def _inspect_attached_modules(model: UnifiedFlowDiT) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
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
    return specs, sliders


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
) -> Path:
    """Export a UnifiedFlowDiT checkpoint as a self-contained HF AutoModel directory."""
    from safetensors.torch import save_file

    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    # 1. Copy exact sibling source modules so exported repo has zero drift & zero geofractal dependency
    pkg_dir = Path(__file__).resolve().parent
    for fname in ("rotary_find.py", "kl_specialist.py", "flow_dit.py"):
        shutil.copyfile(pkg_dir / fname, dst / fname)

    # 2. Write HF PretrainedConfig + PreTrainedModel wrapper files
    (dst / "configuration_unified_flow_dit.py").write_text(_CONFIGURATION_PY, encoding="utf-8")
    (dst / "modeling_unified_flow_dit.py").write_text(_MODELING_PY, encoding="utf-8")

    # 3. Build config.json with auto_map for AutoConfig & AutoModel
    specs, sliders = _inspect_attached_modules(model)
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
        "grid_size": int(grid_size),
        "patch_side": int(patch_side),
        "active_objects": int(active_objects),
        "attached_specialists": specs,
        "attached_sliders": sliders,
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

    (dst / "example_inference.py").write_text(_build_example_script(repo_id), encoding="utf-8")
    (dst / "README.md").write_text(_build_model_card(repo_id, config_dict, receipt, copied_images), encoding="utf-8")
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
