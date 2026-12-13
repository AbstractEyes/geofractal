#!/usr/bin/env python3
"""
C007: Warm-Start 512x512 UnifiedFlowDiT-Base on Real Apache-2.0 Multi-Model Helped-Look Captions,
Guaranteed COCO GT Boxes, and Fused T5-Free Pentachoron Scene-Solidified Bridge
==================================================================================================

Builds directly on `AbstractPhil/unified-flow-dit-base-coco512-lucia-2b` (`C006`, 273.5M params,
0/32 dead/overshot FLUX.2 VAE channels) with 100% weight reuse (zero from-scratch retraining):
  1. Reuses 100% of C006 trunk (206.7M), T5-free AnimaCondBridge (18.0M), and Lucia SceneDoc
     encoder/conditioners (48.8M), then attaches zero-born `_ZeroBornSceneSolidifier` layers
     directly inside `AnimaCondBridge` (`0.0` exact birth delta from C006!).
  2. Replaces C006's synthetic bbox-quadrant templates with 100% real natural-language captions
     produced by the exact Apache-2.0 3-pass Helped-Look chain from
     `AbstractPhil/think-symbolic-images-testbed`:
       - Pass 1: `SmilingWolf/wd-eva02-large-tagger-v3` (fp32, BGR, `GENDER_COUNT` stripped)
       - Pass 2: Base `Qwen/Qwen3.5-2B` (NO LoRA) refining official MS-COCO 2017 human captions
                 joined 1-to-1 via `image_id` from `phiyodr/coco2017` as `DRAFT`
       - Pass 3: `Lucia 2B v1.2` via `extract.with_helpers` (`Helper caption:` + `Helper tags:`)
     alongside strict `xyxy` guaranteed COCO GT bounding boxes on the 32x32 Rotary-FIND grid.
  3. Trains jointly with differential Scoped AdamW (gentle 6e-5 on C006 trunk to preserve 0/32
     VAE balance; 2e-4 on fused bridge + scene stack), native bf16 Blackwell Tensor Cores with
     verified `fp32_guard` precision on FIND carrier/content logits, strict-fp32 SDPA, Gram dets,
     and final velocity readout head.
  4. Evaluates Step-0 C006 vs C007 on held-out real COCO-512 human captions across CFG=3.0/5.0,
     bare human / helper-caption / helped-VISION / picture-free SPEC_T2I (with & without GT boxes),
     causal bridge scene-fusion ablation (`fusion=1.0` vs `0.0`), and `WRONG_PHASE` grounding.
  5. Exports Apache-2.0 HF AutoModel + reusable Apache-2.0 helped-look JSONL dataset repo!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geofractal.model.unified_flow_dit.flow_dit import (
    PostHocEMA,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
)
from geofractal.model.unified_flow_dit.helped_caption_pipeline import (
    WD_EVA02_TAGGER_REPO,
    build_coco_helped_multiview_cache,
)
from geofractal.model.unified_flow_dit.hf_export import (
    _APACHE_2_0_LICENSE,
    export_hf_automodel,
    upload_hf_automodel,
)
from geofractal.model.unified_flow_dit.kl_specialist import partition_scoped_weight_decay
from geofractal.model.unified_flow_dit.lucia_scene import (
    LUCIA_ADAPTER_SPECS,
    LuciaSceneDocumentEncoderConfig,
)
from geofractal.model.unified_flow_dit.real_image_pipeline import (
    FLUX2_VAE_ID,
    Flux2VAEWrapper,
    _cosine_lr,
    compute_vae_utilization_metrics,
    patchify_latents,
    save_labeled_comparison_grid,
    unpatchify_latents,
)
from geofractal.model.unified_flow_dit.rotary_find import PhaseKeyBank, fp32_guard


def _expand_32_to_128(vec32: torch.Tensor) -> torch.Tensor:
    return vec32.float().view(32, 1, 1).expand(32, 2, 2).reshape(128)


def _fold_normalization_affine(
    model: UnifiedFlowDiT,
    old_mean_128: torch.Tensor,
    old_std_128: torch.Tensor,
    new_mean_128: torch.Tensor,
    new_std_128: torch.Tensor,
) -> float:
    """Exact affine weight folding when switching patch normalization statistics (0.0 functional shift)."""
    device = model.patch_in.weight.device
    dtype = model.patch_in.weight.dtype
    mu_o = old_mean_128.to(device=device, dtype=torch.float64)
    sd_o = old_std_128.to(device=device, dtype=torch.float64).clamp_min(1e-6)
    mu_n = new_mean_128.to(device=device, dtype=torch.float64)
    sd_n = new_std_128.to(device=device, dtype=torch.float64).clamp_min(1e-6)

    scale_in = sd_n / sd_o
    shift_in = (mu_n - mu_o) / sd_o
    scale_out = sd_o / sd_n

    with torch.no_grad():
        w_in = model.patch_in.weight.data.to(torch.float64)
        b_in = model.patch_in.bias.data.to(torch.float64)
        probe_raw = torch.randn((2, 4, 128), device=device, dtype=torch.float64)
        ref_in = F.linear((probe_raw - mu_o) / sd_o, w_in, b_in)

        new_b_in = b_in + (w_in * shift_in[None, :]).sum(dim=1)
        new_w_in = w_in * scale_in[None, :]
        chk_in = F.linear((probe_raw - mu_n) / sd_n, new_w_in, new_b_in)
        max_err = float((ref_in - chk_in).abs().max().item())

        model.patch_in.weight.data.copy_(new_w_in.to(dtype))
        model.patch_in.bias.data.copy_(new_b_in.to(dtype))

        model.patch_out.weight.data.copy_((model.patch_out.weight.data.to(torch.float64) * scale_out[:, None]).to(dtype))
        model.patch_out.bias.data.copy_((model.patch_out.bias.data.to(torch.float64) * scale_out).to(dtype))
    return max_err


def _load_c006_warm_start(
    base_repo: str,
    flow_shift: float,
    fast_sdpa: bool,
    device: torch.device,
) -> Tuple[UnifiedFlowDiT, Dict[str, Any], torch.Tensor, torch.Tensor]:
    """Load 100% of C006 weights (trunk + AnimaCondBridge + LuciaSceneDoc) with strict=True."""
    from transformers import AutoModel

    print(f"[C007 WARM-START] Loading 100% of C006 512px weights from {base_repo}...", flush=True)
    hf_m = AutoModel.from_pretrained(base_repo, trust_remote_code=True)
    cfg = hf_m.config
    dit_cfg = UnifiedFlowDiTConfig(
        patch_dim=int(cfg.patch_dim),
        hidden_dim=int(cfg.hidden_dim),
        cond_dim=int(cfg.cond_dim),
        num_layers=int(cfg.num_layers),
        num_heads=int(cfg.num_heads),
        mlp_ratio=float(cfg.mlp_ratio),
        rotary_kind=str(cfg.rotary_kind),
        rotary_theta=float(cfg.rotary_theta),
        layer_modes=tuple(cfg.layer_modes) if cfg.layer_modes is not None else None,
        find_layers=tuple(cfg.find_layers),
        phase_pairs=int(cfg.phase_pairs),
        init_find_gain=float(cfg.init_find_gain),
        time_dim=int(cfg.time_dim) if cfg.time_dim is not None else None,
        fast_sdpa=bool(fast_sdpa),
        flow_shift=float(flow_shift),
    )
    model = UnifiedFlowDiT(dit_cfg)
    if getattr(cfg, "attached_scene_encoder", None):
        se = cfg.attached_scene_encoder
        model.attach_scene_encoder(
            LuciaSceneDocumentEncoderConfig(**se),
            layer_indices=(cfg.attached_scene_conditioner or {}).get("layer_indices"),
        )
    if getattr(cfg, "attached_cond_bridge", None):
        cb = cfg.attached_cond_bridge
        model.attach_cond_bridge(
            bridge_dim=int(cb["bridge_dim"]),
            num_layers=int(cb["num_layers"]),
            num_heads=int(cb["num_heads"]),
            mlp_ratio=float(cb.get("mlp_ratio", 2.0)),
            scene_fusion_dim=int(cb["scene_fusion_dim"]) if cb.get("scene_fusion_dim") is not None else None,
        )
    missing, unexpected = model.load_state_dict(hf_m.model.state_dict(), strict=True)
    assert not missing and not unexpected, f"C006 warm-start mismatch: missing={missing}, unexpected={unexpected}"

    old_mean = torch.tensor(cfg.latent_mean, dtype=torch.float32)
    old_std = torch.tensor(cfg.latent_std, dtype=torch.float32)
    old_mean_128 = old_mean if old_mean.numel() == 128 else _expand_32_to_128(old_mean)
    old_std_128 = old_std if old_std.numel() == 128 else _expand_32_to_128(old_std)
    meta = {
        "text_encoder_id": cfg.text_encoder_id,
        "lora_adapter_id": cfg.lora_adapter_id,
        "base_repo": base_repo,
        "base_grid_size": int(cfg.grid_size),
    }
    del hf_m
    gc.collect()
    return model.to(device), meta, old_mean_128, old_std_128


def _make_differential_scoped_adamw(
    model: UnifiedFlowDiT,
    lr_trunk: float,
    lr_bridge_scene: float,
    wd_matrix: float = 0.1,
) -> Tuple[torch.optim.AdamW, List[float]]:
    """Scoped F12 AdamW with gentle LR on C006 trunk and faster LR on fused bridge + scene stack."""
    no_decay_keywords = (
        "emb", "codebook", "norm", "bias", "gain", "scale", "gate", "alpha", "phase", "carrier", "chord",
    )
    fast_prefixes = ("cond_bridge.", "scene_encoder.", "scene_conditioners.")

    tr_dec, tr_nod, fs_dec, fs_nod = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        is_decay = (p.ndim >= 2) and not any(k in lname for k in no_decay_keywords)
        is_fast = name.startswith(fast_prefixes)
        if is_fast:
            (fs_dec if is_decay else fs_nod).append(p)
        else:
            (tr_dec if is_decay else tr_nod).append(p)

    groups: List[Dict[str, Any]] = []
    base_lrs: List[float] = []
    for params, lr, wd in (
        (tr_dec, lr_trunk, wd_matrix),
        (tr_nod, lr_trunk, 0.0),
        (fs_dec, lr_bridge_scene, wd_matrix),
        (fs_nod, lr_bridge_scene, 0.0),
    ):
        if params:
            groups.append({"params": params, "lr": float(lr), "weight_decay": float(wd)})
            base_lrs.append(float(lr))
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8), base_lrs


def _pad_to_len(h: torch.Tensor, m: torch.Tensor, target_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    L = int(h.shape[1])
    if L == target_len:
        return h, m
    if L > target_len:
        return h[:, :target_len, :], m[:, :target_len]
    pad_l = target_len - L
    h_pad = F.pad(h, (0, 0, 0, pad_l))
    m_pad = F.pad(m, (0, pad_l), value=False)
    return h_pad, m_pad


def _assemble_multiview_find_batch(
    idx: torch.Tensor,
    cap_h: torch.Tensor,
    cap_m: torch.Tensor,
    cat_embs: torch.Tensor,
    query_key_ids: torch.Tensor,
    obj_cat_ids: torch.Tensor,
    phase_bank: PhaseKeyBank,
    device: torch.device,
    wrong_phase: bool = False,
) -> Dict[str, torch.Tensor]:
    """Append guaranteed COCO GT object slots with explicit PhaseKeyBank keys to real caption tokens."""
    B = idx.shape[0]
    L_cap = cap_h.shape[1]
    K_obj = obj_cat_ids.shape[1]

    cids = obj_cat_ids[idx]
    obj_valid = cids >= 0
    safe_cids = cids.clamp(min=0).long()
    obj_h = cat_embs[safe_cids].to(device, dtype=cap_h.dtype, non_blocking=True) * obj_valid[:, :, None].to(device, dtype=cap_h.dtype)

    cond = torch.cat((cap_h, obj_h), dim=1)
    cond_mask = torch.cat((cap_m, obj_valid.to(device)), dim=1)

    q_ids = query_key_ids[idx].long()
    q_bound = (q_ids >= 0).to(device)
    q_phases = phase_bank.lookup(q_ids).to(device)

    slot_ids = torch.arange(K_obj)[None, :].expand(B, -1)
    if wrong_phase:
        slot_ids = (slot_ids + 1) % K_obj
    k_ids = torch.cat(
        (torch.full((B, L_cap), -1, dtype=torch.long), torch.where(obj_valid, slot_ids, torch.full_like(slot_ids, -1))),
        dim=1,
    )
    k_bound = (k_ids >= 0).to(device)
    k_phases = phase_bank.lookup(k_ids).to(device)

    return {
        "cond": cond,
        "cond_mask": cond_mask,
        "query_phases": q_phases,
        "key_phases": k_phases,
        "query_bound_mask": q_bound,
        "key_bound_mask": k_bound,
    }


def _save_vae_utilization_chart(
    before_u: Dict[str, Any],
    after_u: Dict[str, Any],
    after_fused_u: Optional[Dict[str, Any]],
    out_path: Path,
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chs = np.arange(int(before_u["n_channels"]))
    r_bef = np.array(before_u["per_ch_var_ratio"], dtype=np.float64)
    r_aft = np.array(after_u["per_ch_var_ratio"], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=160, gridspec_kw={"width_ratios": [2.2, 1.0]})
    fig.patch.set_facecolor("#0f141e")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161d2b")
        ax.tick_params(colors="#dbe4f0", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    w = 0.38
    ax1.bar(
        chs - w / 2, r_bef, width=w, color="#f97316", alpha=0.85,
        label=f"Step-0 C006 (mean={before_u['per_ch_var_ratio_mean']:.2f}, dead={before_u['dead_channels_lt_070']}, over={before_u['overshot_channels_gt_130']})",
    )
    ax1.bar(
        chs + w / 2, r_aft, width=w, color="#22c55e", alpha=0.90,
        label=f"C007 Helped+GT (mean={after_u['per_ch_var_ratio_mean']:.2f}, dead={after_u['dead_channels_lt_070']}, over={after_u['overshot_channels_gt_130']})",
    )
    ax1.axhline(1.0, color="#e2e8f0", linestyle="--", linewidth=1.2, label="Real FLUX.2 Target (1.00)")
    ax1.axhspan(0.70, 1.30, color="#38bdf8", alpha=0.08)
    ax1.set_title("Column 1: FLUX.2 32-Channel Variance Utilization (C006 -> C007)", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("FLUX.2 VAE Latent Channel (0..31)", color="#cbd5e1", fontsize=10)
    ax1.set_ylabel("Variance Ratio (1.0 = Exact Match)", color="#cbd5e1", fontsize=10)
    ax1.set_xticks(chs[::2])
    ax1.set_ylim(0.0, max(1.8, float(max(r_bef.max(), r_aft.max())) * 1.12))
    ax1.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", color="#334155", linestyle=":", alpha=0.6)

    labels = ["Effective Rank\n(gen / real)", "Spatial HF Energy\n(dx²+dy² gen/real)", "Channel Log-Err\n(lower is better)"]
    er_real = max(float(after_u["latent_erank_real"]), 1e-6)
    vals_b = [before_u["latent_erank_gen"] / er_real, before_u["spatial_hf_energy_ratio"], before_u["per_ch_log_ratio_mae"]]
    vals_a = [after_u["latent_erank_gen"] / er_real, after_u["spatial_hf_energy_ratio"], after_u["per_ch_log_ratio_mae"]]
    x2 = np.arange(len(labels))
    ax2.bar(x2 - 0.19, vals_b, width=0.35, color="#f97316", alpha=0.85, label="Step-0 C006")
    ax2.bar(x2 + 0.19, vals_a, width=0.35, color="#22c55e", alpha=0.90, label="C007 Bare+GT")
    if after_fused_u is not None:
        vals_s = [after_fused_u["latent_erank_gen"] / er_real, after_fused_u["spatial_hf_energy_ratio"], after_fused_u["per_ch_log_ratio_mae"]]
        ax2.plot(x2, vals_s, "o--", color="#38bdf8", linewidth=1.8, markersize=6, label="C007 Fused Scene")
    ax2.axhline(1.0, color="#e2e8f0", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_title("Column 2: Spectrum & High-Freq Audit", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, color="#dbe4f0", fontsize=8.5)
    ax2.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5, loc="upper right")
    ax2.grid(axis="y", color="#334155", linestyle=":", alpha=0.6)

    fig.suptitle("C007 FLUX.2 32-Channel VAE Audit (Step-0 C006 vs C007 Helped-Look Real Captions)", color="#ffffff", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out_path)


def _prepare_helped_dataset_repo(jsonl_path: Path, out_ds_dir: Path, n_train: int, n_val: int, well_formed_rate: float, lucia_model: str) -> Path:
    """Package the reusable Apache-2.0 helped-look captions + COCO GT box manifest for HF Dataset upload."""
    out_ds_dir.mkdir(parents=True, exist_ok=True)
    dst_jsonl = out_ds_dir / "helped_captions_coco512.jsonl"
    if jsonl_path.resolve() != dst_jsonl.resolve():
        import shutil
        shutil.copyfile(jsonl_path, dst_jsonl)
    (out_ds_dir / "LICENSE").write_text(_APACHE_2_0_LICENSE.strip() + "\n", encoding="utf-8")
    spec = LUCIA_ADAPTER_SPECS[lucia_model]
    card = f"""---
license: apache-2.0
task_categories:
  - image-to-text
  - text-to-image
  - object-detection
language:
  - en
tags:
  - coco
  - lucia
  - helped-look
  - symbolic-image-captions
  - apache-2.0
---

# COCO-512 Apache-2.0 Multi-Model Helped-Look Captions & GT Boxes

Reusable Apache-2.0 helped-look caption and symbolic scene manifest covering **`{n_train:,}` train + `{n_val:,}` val** high-resolution (`min_side >= 420`, center-cropped `512x512`) MS-COCO 2017 images, generated with the exact 3-pass Apache-2.0 chain from `AbstractPhil/think-symbolic-images-testbed`:

1. **Guaranteed Ground-Truth COCO Boxes**: strict `[x_min, y_min, x_max, y_max]` annotations from `detection-datasets/coco` (normalized to the `512x512` center crop) joined 1-to-1 by `image_id` to all 5 official MS-COCO 2017 human captions (`phiyodr/coco2017`).
2. **Pass 1 — Pre-Tagger (`Helper tags`)**: `{WD_EVA02_TAGGER_REPO}` (`Apache-2.0`, strict `float32`, BGR, thresholds `0.35`/`0.75`, rating + gender/count tags stripped).
3. **Pass 2 — Pre-Captioner (`Helper caption`)**: original base `{spec['base_model']}` (`Apache-2.0`, no LoRA) refining the official COCO human caption as `DRAFT` with the anti-hallucination `detailed` prompt.
4. **Pass 3 — Final Looker**: `{spec['lora_adapter']}` (`Apache-2.0`, `Lucia 2B v1.2`) called with `Helper caption:` + `Helper tags:` (`{well_formed_rate*100:.1f}%` well-formed structured rows).

## Licensing & Upstream Attribution
- **Generated captions, helper tags, and Lucia symbolic rows**: **Apache-2.0** (every model in the 3-pass chain is Apache-2.0).
- **No images are redistributed**: each row stores only `image_id`, normalized GT boxes, and text annotations.
- **MS-COCO 2017 annotations (`detection-datasets/coco`, `phiyodr/coco2017`)**: CC BY 4.0 (underlying Flickr images retain their own licenses).
"""
    (out_ds_dir / "README.md").write_text(card, encoding="utf-8")
    return out_ds_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-repo", type=str, default="AbstractPhil/unified-flow-dit-base-coco512-lucia-2b")
    parser.add_argument("--encoder-key", type=str, default="lucia_2b_v12")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--min-side", type=int, default=420)
    parser.add_argument("--n-train", type=int, default=12000)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--spec-n-train", type=int, default=2048)
    parser.add_argument("--lucia-depth", type=str, default="medium")
    parser.add_argument("--max-len-human", type=int, default=48)
    parser.add_argument("--max-len-dense", type=int, default=128)
    parser.add_argument("--vlm-batch-size", type=int, default=48)
    parser.add_argument("--tagger-batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-trunk", type=float, default=6e-5)
    parser.add_argument("--lr-bridge-scene", type=float, default=2e-4)
    parser.add_argument("--flow-shift", type=float, default=2.5)
    parser.add_argument("--grad-weight", type=float, default=0.15)
    parser.add_argument("--find-train-prob", type=float, default=0.65)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--ode-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cache-dir", type=str, default="/content/cache/c007_helped_coco512")
    parser.add_argument("--out-dir", type=str, default="/content/runs/c007_helped_coco512")
    parser.add_argument("--hf-repo", type=str, default="AbstractPhil/unified-flow-dit-base-coco512-lucia-2b-c007")
    parser.add_argument("--dataset-hf-repo", type=str, default="AbstractPhil/coco512-lucia-helped-captions")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[C007 HW] GPU={gpu_name} | VRAM={vram_gb:.1f} GiB | native bf16 + fp32_guard", flush=True)
    else:
        gpu_name, vram_gb = "CPU", 0.0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    img_size = int(args.image_size)
    grid = img_size // 16
    n_tok = grid * grid
    n_train = 64 if args.smoke else int(args.n_train)
    n_val = 24 if args.smoke else int(args.n_val)
    spec_n_train = 32 if args.smoke else int(args.spec_n_train)
    steps = 30 if args.smoke else int(args.steps)
    eval_samples = 8 if args.smoke else int(args.eval_samples)
    ode_steps = 8 if args.smoke else int(args.ode_steps)
    bs_train = min(16, int(args.batch_size)) if args.smoke else int(args.batch_size)
    vlm_bs = 16 if args.smoke else int(args.vlm_batch_size)
    tag_bs = 32 if args.smoke else int(args.tagger_batch_size)
    if (not args.smoke) and use_amp and 0.0 < vram_gb < 44.0:
        bs_train = min(bs_train, 32)
        vlm_bs = min(vlm_bs, 24)
        print(f"[C007 HW AUTO-TUNE] VRAM={vram_gb:.1f} GiB -> bs_train={bs_train}, vlm_bs={vlm_bs}, grad_ckpt=True", flush=True)

    # 1. Build / reuse Apache-2.0 multi-model helped-look + guaranteed COCO GT box cache
    t_all0 = time.perf_counter()
    paths = build_coco_helped_multiview_cache(
        cache_dir,
        n_train=n_train,
        n_val=n_val,
        image_size=img_size,
        min_side=int(args.min_side),
        grid_size=grid,
        max_objects=8,
        lucia_model=args.encoder_key,
        lucia_depth=args.lucia_depth,
        max_len_human=int(args.max_len_human),
        max_len_dense=int(args.max_len_dense),
        spec_n_train=spec_n_train,
        vlm_batch_size=vlm_bs,
        tagger_batch_size=tag_bs,
        device=device,
    )
    lat_data = torch.load(paths["latents"], map_location="cpu", weights_only=False)
    bundle = torch.load(paths["bundle"], map_location="cpu", weights_only=False)

    actual_tr = int(lat_data["n_train"])
    actual_va = int(lat_data["n_val"])
    N_all = actual_tr + actual_va
    new_mean_128 = lat_data["patch_mean_128"].float()
    new_std_128 = lat_data["patch_std_128"].float().clamp_min(1e-5)

    # Chunked patchify + normalize in fp16 RAM, then free raw latents
    raw_lat = lat_data["latents"]
    val_raw_latents = raw_lat[actual_tr:].clone()
    all_tokens = torch.empty((N_all, n_tok, 128), dtype=torch.float16)
    for s0 in range(0, N_all, 1024):
        s1 = min(N_all, s0 + 1024)
        psl = patchify_latents(raw_lat[s0:s1].float(), patch_size=2)
        all_tokens[s0:s1] = ((psl - new_mean_128[None, None, :]) / new_std_128[None, None, :]).to(torch.float16)
    del raw_lat
    lat_data["latents"] = None
    gc.collect()

    L_dense = int(bundle["max_len_dense"])
    human_h, human_m = bundle["human_states"], bundle["human_mask"]
    alt_human_h, alt_human_m = bundle["alt_human_states"], bundle["alt_human_mask"]
    helper_h, helper_m = bundle["helper_states"], bundle["helper_mask"]
    lucia_h, lucia_m = bundle["lucia_states"], bundle["lucia_mask"]
    cat_embs = bundle["cat_embs"]
    vis_bundle = bundle["vis_bundle"]
    spec_bundle = bundle["spec_bundle"]
    n_spec_tr = int(bundle["spec_n_train"])
    K_obj = int(lat_data["max_objects"])
    cond_dim = int(human_h.shape[-1])

    null_dense_h = bundle["null_dense_states"].to(device=device, dtype=torch.bfloat16 if use_amp else torch.float32)
    null_dense_m = bundle["null_dense_mask"].to(device=device, dtype=torch.bool)
    null_dense_h_full = torch.cat((null_dense_h, torch.zeros((K_obj, cond_dim), device=device, dtype=null_dense_h.dtype)), dim=0)
    null_dense_m_full = torch.cat((null_dense_m, torch.zeros((K_obj,), device=device, dtype=torch.bool)), dim=0)

    phase_bank = PhaseKeyBank(num_keys=32, pairs=16, mode="random", seed=20261211)

    # 2. Load 100% of C006 weights + exact affine fold + zero-born Pentachoron bridge scene fusion!
    model, base_meta, old_mean_128, old_std_128 = _load_c006_warm_start(
        args.base_repo, flow_shift=args.flow_shift, fast_sdpa=True, device=device
    )
    affine_err = _fold_normalization_affine(model, old_mean_128, old_std_128, new_mean_128, new_std_128)
    print(f"[C007 AFFINE FOLD] Exact 128-ch stats fold max_abs_err={affine_err:.2e}", flush=True)

    # Attach zero-born Pentachoron scene solidification directly inside AnimaCondBridge
    scene_dim = int(model.scene_dim or model.config.hidden_dim)
    model.enable_bridge_scene_fusion(scene_dim=scene_dim)
    # Only enable gradient checkpointing on <60 GiB cards; on 96 GiB Blackwell keep it OFF for max speed!
    model.gradient_checkpointing = bool(use_amp and vram_gb < 60.0)

    n_total_params = sum(p.numel() for p in model.parameters())
    n_bridge_params = sum(p.numel() for p in model.cond_bridge.parameters())
    n_fusion_params = sum(p.numel() for p in model.cond_bridge.scene_fusers.parameters())
    n_scene_params = sum(p.numel() for p in model.scene_encoder.parameters()) + sum(p.numel() for p in model.scene_conditioners.parameters())
    print(
        f"[C007 MODEL] total={n_total_params/1e6:.2f}M | bridge={n_bridge_params/1e6:.2f}M "
        f"(new zero-born scene_fusers={n_fusion_params/1e6:.2f}M) | scene_stack={n_scene_params/1e6:.2f}M "
        f"| grad_ckpt={model.gradient_checkpointing}",
        flush=True,
    )

    # 3. Verify bit-exact 0.0 birth delta of new `_ZeroBornSceneSolidifier` under bf16 autocast!
    model.eval()
    val_indices = torch.arange(actual_tr, actual_tr + actual_va)
    n_ev = min(eval_samples, actual_va)
    ev_idx = val_indices[:n_ev]
    with torch.no_grad():
        px = all_tokens[ev_idx[:4]].to(device, dtype=torch.bfloat16 if use_amp else torch.float32)
        pt = torch.full((4,), 0.5, device=device, dtype=torch.float32)
        pc, pm = _pad_to_len(human_h[ev_idx[:4]], human_m[ev_idx[:4]], L_dense)
        pc, pm = pc.to(device, dtype=px.dtype), pm.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            sc_probe = model.encode_scene_bundle(
                vis_bundle["section_embs"][ev_idx[:4]].to(device, dtype=px.dtype),
                vis_bundle["role_ids"][ev_idx[:4]].to(device),
                vis_bundle["facet_ids"][ev_idx[:4]].to(device),
                vis_bundle["prov_ids"][ev_idx[:4]].to(device),
                vis_bundle["valid_mask"][ev_idx[:4]].to(device),
            )
            v_f0, _ = model(px, pt, grid, grid, cond=pc, cond_valid_mask=pm, find_enabled=False,
                            scene_cond=sc_probe.scene_tokens, scene_valid_mask=sc_probe.scene_mask,
                            scene_global=sc_probe.scene_global, scene_scale=1.0, scene_fusion_scale=0.0)
            v_f1, _ = model(px, pt, grid, grid, cond=pc, cond_valid_mask=pm, find_enabled=False,
                            scene_cond=sc_probe.scene_tokens, scene_valid_mask=sc_probe.scene_mask,
                            scene_global=sc_probe.scene_global, scene_scale=1.0, scene_fusion_scale=1.0)
        birth_fusion_diff = float((v_f1.float() - v_f0.float()).abs().max().item())
        assert v_f1.dtype == torch.float32, f"Expected strict fp32 velocity head output, got {v_f1.dtype}"
        assert birth_fusion_diff == 0.0, f"Expected exact 0.0 scene-fusion birth diff, got {birth_fusion_diff}"
    print(f"[C007 ZERO-BIRTH CHECK] scene_fusion birth_diff={birth_fusion_diff:.1e} | v_pred.dtype={v_f1.dtype}", flush=True)

    # Helper to sample 512px latents cleanly under bf16 autocast (with fp32_guard inside model!)
    s_noise = torch.randn((n_ev, n_tok, 128), generator=torch.Generator().manual_seed(20260707), dtype=torch.float32)

    @torch.no_grad()
    def _sample_cond(
        text_src_h: torch.Tensor,
        text_src_m: torch.Tensor,
        *,
        cfg_scale: float = 5.0,
        find_on: bool = True,
        wrong_phase: bool = False,
        scene_src: Optional[Dict[str, torch.Tensor]] = None,
        scene_loc_offset: int = 0,
        scene_scale: float = 1.0,
        scene_fusion_scale: Optional[float] = None,
        cond_bridge_scale: float = 1.0,
        batch_s: int = 16,
    ) -> torch.Tensor:
        model.eval()
        outs = []
        comp_dtype = torch.bfloat16 if use_amp else torch.float32
        for s0 in range(0, n_ev, batch_s):
            s1 = min(n_ev, s0 + batch_s)
            ic = ev_idx[s0:s1]
            b = int(ic.shape[0])
            ch, cm = _pad_to_len(text_src_h[ic], text_src_m[ic], L_dense)
            ch = ch.to(device, dtype=comp_dtype)
            cm = cm.to(device)
            if find_on:
                fb = _assemble_multiview_find_batch(
                    ic, ch, cm, cat_embs, lat_data["query_key_ids"], lat_data["obj_cat_ids"],
                    phase_bank, device, wrong_phase=wrong_phase,
                )
                c, m = fb["cond"], fb["cond_mask"]
                u, um = null_dense_h_full[None].expand(b, -1, -1), null_dense_m_full[None].expand(b, -1)
                q_ph, k_ph, q_bm, k_bm = fb["query_phases"], fb["key_phases"], fb["query_bound_mask"], fb["key_bound_mask"]
            else:
                c, m = ch, cm
                u, um = null_dense_h[None].expand(b, -1, -1), null_dense_m[None].expand(b, -1)
                q_ph = k_ph = q_bm = k_bm = None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                sc_t = sc_m = sc_g = None
                if scene_src is not None and scene_scale != 0.0:
                    sl0, sl1 = scene_loc_offset + s0, scene_loc_offset + s1
                    sc_enc = model.encode_scene_bundle(
                        scene_src["section_embs"][sl0:sl1].to(device, dtype=comp_dtype),
                        scene_src["role_ids"][sl0:sl1].to(device),
                        scene_src["facet_ids"][sl0:sl1].to(device),
                        scene_src["prov_ids"][sl0:sl1].to(device),
                        scene_src["valid_mask"][sl0:sl1].to(device),
                    )
                    sc_t, sc_m, sc_g = sc_enc.scene_tokens, sc_enc.scene_mask, sc_enc.scene_global

                tok = model.cfg_sample(
                    s_noise[s0:s1].to(device), grid, grid,
                    steps=ode_steps, method="midpoint", cfg_scale=cfg_scale,
                    cond=c, uncond=u, cond_valid_mask=m, uncond_valid_mask=um,
                    query_phases=q_ph, key_phases=k_ph, query_bound_mask=q_bm, key_bound_mask=k_bm,
                    find_enabled=find_on,
                    scene_cond=sc_t, scene_valid_mask=sc_m, scene_global=sc_g,
                    scene_scale=scene_scale if sc_t is not None else 0.0,
                    cond_bridge_scale=cond_bridge_scale,
                    scene_fusion_scale=scene_fusion_scale if sc_t is not None else 0.0,
                    flow_shift=args.flow_shift,
                )
            outs.append(tok.float().cpu())
        toks = torch.cat(outs, dim=0)
        unnorm = toks.float() * new_std_128.view(1, 1, 128) + new_mean_128.view(1, 1, 128)
        return unpatchify_latents(unnorm, grid, grid, patch_size=2)

    # 4. Step-0 Baseline Audit (C006 weights on REAL human COCO captions BEFORE C007 fine-tuning!)
    print(f"\n[C007 STEP-0 BASELINE] Auditing Step-0 C006 on {n_ev} REAL human COCO captions @ CFG=5.0...", flush=True)
    step0_lat = _sample_cond(human_h, human_m, cfg_scale=5.0, find_on=True, scene_src=None, scene_scale=0.0)
    vae_u_before = compute_vae_utilization_metrics(val_raw_latents[:n_ev], step0_lat)
    print(f"[C007 STEP-0 VAE] mean={vae_u_before['per_ch_var_ratio_mean']} dead={vae_u_before['dead_channels_lt_070']} over={vae_u_before['overshot_channels_gt_130']} hf={vae_u_before['spatial_hf_energy_ratio']}", flush=True)

    # 5. Unified Joint Warm-Start Training (Real Multi-View Captions + GT Boxes + Fused Scene Bridge)
    for p in model.parameters():
        p.requires_grad_(True)
    opt, base_lrs = _make_differential_scoped_adamw(
        model, lr_trunk=args.lr_trunk, lr_bridge_scene=args.lr_bridge_scene, wd_matrix=0.1
    )
    phema = PostHocEMA(model, gammas=(4.0, 8.0, 16.0))
    gen = torch.Generator().manual_seed(7000 + args.seed)
    t_tr0 = time.perf_counter()
    losses: List[float] = []
    comp_dtype = torch.bfloat16 if use_amp else torch.float32

    print(
        f"\n[C007 TRAIN] Joint warm-start on {actual_tr:,} real helped-look COCO-{img_size} photos | "
        f"steps={steps}, B={bs_train}, lr_trunk={args.lr_trunk}, lr_bridge_scene={args.lr_bridge_scene}, "
        f"flow_shift={args.flow_shift}, grad_w={args.grad_weight}, find_p={args.find_train_prob}",
        flush=True,
    )
    model.train()
    for step in range(steps):
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = _cosine_lr(step, steps, blr)

        idx = torch.randint(0, actual_tr, (bs_train,), generator=gen)
        b = int(idx.shape[0])
        x0 = all_tokens[idx].to(device, dtype=torch.float32, non_blocking=True)

        # Multi-view real natural-language caption mix per sample (ZERO synthetic templates!):
        #   0.00..0.20: primary official human COCO caption
        #   0.20..0.35: alternate official human COCO caption
        #   0.35..0.70: base-VLM DRAFT-refined Helper caption
        #   0.70..1.00: Lucia helped-look wording (caption + prompt + tags)
        u_view = torch.rand((b,), generator=gen)
        cap_h_cpu = torch.zeros((b, L_dense, cond_dim), dtype=torch.bfloat16)
        cap_m_cpu = torch.zeros((b, L_dense), dtype=torch.bool)
        for bi in range(b):
            gi = int(idx[bi].item())
            uv = float(u_view[bi].item())
            if uv < 0.20:
                L0 = human_h.shape[1]
                cap_h_cpu[bi, :L0] = human_h[gi]
                cap_m_cpu[bi, :L0] = human_m[gi]
            elif uv < 0.35:
                L0 = alt_human_h.shape[1]
                cap_h_cpu[bi, :L0] = alt_human_h[gi]
                cap_m_cpu[bi, :L0] = alt_human_m[gi]
            elif uv < 0.70:
                cap_h_cpu[bi] = helper_h[gi]
                cap_m_cpu[bi] = helper_m[gi]
            else:
                cap_h_cpu[bi] = lucia_h[gi]
                cap_m_cpu[bi] = lucia_m[gi]

        cap_h_dev = cap_h_cpu.to(device, dtype=comp_dtype, non_blocking=True)
        cap_m_dev = cap_m_cpu.to(device, non_blocking=True)
        drop_c = (torch.rand((b,), generator=gen) < 0.10).to(device)
        use_find = float(torch.rand((), generator=gen).item()) < float(args.find_train_prob)

        if use_find:
            fb = _assemble_multiview_find_batch(
                idx, cap_h_dev, cap_m_dev, cat_embs, lat_data["query_key_ids"], lat_data["obj_cat_ids"],
                phase_bank, device,
            )
            cond = torch.where(drop_c[:, None, None], null_dense_h_full[None].expand(b, -1, -1), fb["cond"])
            cmask = torch.where(drop_c[:, None], null_dense_m_full[None].expand(b, -1), fb["cond_mask"])
            q_ph, k_ph = fb["query_phases"], fb["key_phases"]
            q_bm = fb["query_bound_mask"] & (~drop_c[:, None])
            k_bm = fb["key_bound_mask"] & (~drop_c[:, None])
        else:
            cond = torch.where(drop_c[:, None, None], null_dense_h[None].expand(b, -1, -1), cap_h_dev)
            cmask = torch.where(drop_c[:, None], null_dense_m[None].expand(b, -1), cap_m_dev)
            q_ph = k_ph = q_bm = k_bm = None

        # Fused SceneDoc selection: mix helped-look vision docs + picture-free SPEC_T2I docs + 15% bare-text dropout
        drop_s = (torch.rand((b,), generator=gen) < 0.15) | drop_c.cpu()
        want_spec = (torch.rand((b,), generator=gen) < 0.30) & (idx < n_spec_tr)
        se = vis_bundle["section_embs"][idx].clone()
        ri = vis_bundle["role_ids"][idx].clone()
        fi = vis_bundle["facet_ids"][idx].clone()
        pi = vis_bundle["prov_ids"][idx].clone()
        sm = vis_bundle["valid_mask"][idx].clone()
        if want_spec.any():
            sp_pos = torch.nonzero(want_spec, as_tuple=False).squeeze(-1)
            sp_idx = idx[sp_pos]
            se[sp_pos] = spec_bundle["section_embs"][sp_idx]
            ri[sp_pos] = spec_bundle["role_ids"][sp_idx]
            fi[sp_pos] = spec_bundle["facet_ids"][sp_idx]
            pi[sp_pos] = spec_bundle["prov_ids"][sp_idx]
            sm[sp_pos] = spec_bundle["valid_mask"][sp_idx]

        se = se.to(device, dtype=comp_dtype, non_blocking=True)
        ri = ri.to(device, non_blocking=True)
        fi = fi.to(device, non_blocking=True)
        pi = pi.to(device, non_blocking=True)
        sm = sm.to(device, non_blocking=True) & (~drop_s.to(device)[:, None])
        fs = (torch.rand((b, 5), generator=gen) > 0.10).float().to(device)
        fs = torch.where(fs.sum(dim=-1, keepdim=True) > 0, fs, torch.ones_like(fs))
        fo = (torch.rand((b,), generator=gen) < 0.30).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            sc = model.encode_scene_bundle(se, ri, fi, pi, sm, facet_scales=fs, facet_only_mask=fo)
            out = model.rectified_flow_loss(
                x0, grid, grid,
                cond=cond, cond_valid_mask=cmask,
                query_phases=q_ph, key_phases=k_ph,
                query_bound_mask=q_bm, key_bound_mask=k_bm,
                x0_weight=0.10, find_enabled=use_find, t_sampling="logit_normal",
                scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask,
                scene_global=sc.scene_global, scene_scale=1.0, scene_fusion_scale=1.0,
                flow_shift=args.flow_shift, grad_weight=args.grad_weight, patch_size=2,
            )
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        phema.update(model)

        losses.append(float(loss.item()))
        if (step + 1) % max(200, steps // 15) == 0 or step == 0:
            el = time.perf_counter() - t_tr0
            sps = (step + 1) / max(el, 1e-6)
            mem_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0
            print(
                f"  step {step+1:5d}/{steps} | loss={np.mean(losses[-50:]):.4f} "
                f"| v={float(out['v_loss'].item()):.4f} | grad={float(out['grad_loss'].item()):.4f} "
                f"| {sps:.2f} st/s | VRAM={mem_gb:.1f}G | {el:.0f}s",
                flush=True,
            )
    train_sec = round(time.perf_counter() - t_tr0, 1)

    # 6. Apply pHEMA (gamma=8.0) permanently and run full held-out evaluation!
    with torch.no_grad():
        sd = model.state_dict()
        for k, sh in phema.shadows[8.0].items():
            sd[k].copy_(sh.to(sd[k].dtype))

    # Val velocity MSE diagnostics (FIND, bridge, fused scene solidification)
    ev_gen = torch.Generator().manual_seed(20260708)
    val_noise_all = torch.randn((actual_va, n_tok, 128), generator=ev_gen, dtype=torch.float32)
    val_t_all = torch.rand((actual_va,), generator=ev_gen, dtype=torch.float32).clamp(0.02, 0.98)

    @torch.no_grad()
    def _eval_val_mse(find_on: bool, wrong_phase: bool, cb_scale: float, sc_scale: float, sf_scale: float) -> float:
        model.eval()
        mses = []
        for s0 in range(0, actual_va, 16):
            s1 = min(actual_va, s0 + 16)
            ic = val_indices[s0:s1]
            x0 = all_tokens[ic].to(device, dtype=torch.float32)
            ts = val_t_all[s0:s1].to(device)
            ns = val_noise_all[s0:s1].to(device)
            ch, cm = _pad_to_len(human_h[ic], human_m[ic], L_dense)
            ch, cm = ch.to(device, dtype=comp_dtype), cm.to(device)
            fb = _assemble_multiview_find_batch(
                ic, ch, cm, cat_embs, lat_data["query_key_ids"], lat_data["obj_cat_ids"],
                phase_bank, device, wrong_phase=wrong_phase,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                sc_t = sc_m = sc_g = None
                if sc_scale != 0.0 or sf_scale != 0.0:
                    sc_e = model.encode_scene_bundle(
                        vis_bundle["section_embs"][ic].to(device, dtype=comp_dtype),
                        vis_bundle["role_ids"][ic].to(device),
                        vis_bundle["facet_ids"][ic].to(device),
                        vis_bundle["prov_ids"][ic].to(device),
                        vis_bundle["valid_mask"][ic].to(device),
                    )
                    sc_t, sc_m, sc_g = sc_e.scene_tokens, sc_e.scene_mask, sc_e.scene_global
                r = model.rectified_flow_loss(
                    x0, grid, grid, cond=fb["cond"], cond_valid_mask=fb["cond_mask"],
                    query_phases=fb["query_phases"], key_phases=fb["key_phases"],
                    query_bound_mask=fb["query_bound_mask"], key_bound_mask=fb["key_bound_mask"],
                    x0_weight=0.0, find_enabled=find_on, t=ts, noise=ns,
                    scene_cond=sc_t, scene_valid_mask=sc_m, scene_global=sc_g,
                    scene_scale=sc_scale, cond_bridge_scale=cb_scale, scene_fusion_scale=sf_scale,
                )
            mses.append(float(r["v_loss"].item()))
        return round(float(np.mean(mses)), 5)

    val_diag = {
        "human_find_on_bare": _eval_val_mse(True, False, 1.0, 0.0, 0.0),
        "human_find_on_fused_scene": _eval_val_mse(True, False, 1.0, 1.0, 1.0),
        "human_find_on_scene_no_bridge_fusion": _eval_val_mse(True, False, 1.0, 1.0, 0.0),
        "human_find_on_bridge_off": _eval_val_mse(True, False, 0.0, 0.0, 0.0),
        "human_find_off": _eval_val_mse(False, False, 1.0, 0.0, 0.0),
        "human_wrong_phase": _eval_val_mse(True, True, 1.0, 0.0, 0.0),
    }
    print(f"[C007 VAL MSE DIAGNOSTICS] {json.dumps(val_diag)}", flush=True)

    # 7. Sample all 512x512 eval conditions (evaluated on REAL human COCO captions!)
    print(f"\n[C007 EVAL] Sampling 10 conditions + shifted grounding control ({n_ev} x {img_size}px, {ode_steps}-step Midpoint)...", flush=True)
    shuf_human_h = human_h.clone()
    shuf_human_m = human_m.clone()
    shuf_perm = ev_idx.roll(shifts=1, dims=0)
    shuf_human_h[ev_idx] = human_h[shuf_perm]
    shuf_human_m[ev_idx] = human_m[shuf_perm]

    lat_shuf_cfg5 = _sample_cond(shuf_human_h, shuf_human_m, cfg_scale=5.0, find_on=False, scene_src=None, scene_scale=0.0)
    lat_bare_cfg3 = _sample_cond(human_h, human_m, cfg_scale=3.0, find_on=True, scene_src=None, scene_scale=0.0)
    lat_bare_cfg5 = _sample_cond(human_h, human_m, cfg_scale=5.0, find_on=True, scene_src=None, scene_scale=0.0)
    lat_0bbox_cfg5 = _sample_cond(human_h, human_m, cfg_scale=5.0, find_on=False, scene_src=None, scene_scale=0.0)
    lat_helper_cfg5 = _sample_cond(helper_h, helper_m, cfg_scale=5.0, find_on=True, scene_src=None, scene_scale=0.0)
    lat_vis_fused_cfg5 = _sample_cond(
        human_h, human_m, cfg_scale=5.0, find_on=True,
        scene_src=vis_bundle, scene_loc_offset=actual_tr, scene_scale=1.0, scene_fusion_scale=1.0,
    )
    lat_vis_nofuse_cfg5 = _sample_cond(
        human_h, human_m, cfg_scale=5.0, find_on=True,
        scene_src=vis_bundle, scene_loc_offset=actual_tr, scene_scale=1.0, scene_fusion_scale=0.0,
    )
    lat_spec_find_cfg5 = _sample_cond(
        human_h, human_m, cfg_scale=5.0, find_on=True,
        scene_src=spec_bundle, scene_loc_offset=n_spec_tr, scene_scale=1.0, scene_fusion_scale=1.0,
    )
    lat_spec_0bbox_cfg5 = _sample_cond(
        human_h, human_m, cfg_scale=5.0, find_on=False,
        scene_src=spec_bundle, scene_loc_offset=n_spec_tr, scene_scale=1.0, scene_fusion_scale=1.0,
    )
    lat_wrong_cfg5 = _sample_cond(human_h, human_m, cfg_scale=5.0, find_on=True, wrong_phase=True, scene_src=None, scene_scale=0.0)

    vae_u_after = compute_vae_utilization_metrics(val_raw_latents[:n_ev], lat_bare_cfg5)
    vae_u_fused = compute_vae_utilization_metrics(val_raw_latents[:n_ev], lat_vis_fused_cfg5)
    vae_chart_path = _save_vae_utilization_chart(
        vae_u_before, vae_u_after, vae_u_fused, out_dir / "c007_vae_utilization_chart.png"
    )
    print(
        f"[C007 VAE AUDIT]\n"
        f"  Step-0 C006 : mean={vae_u_before['per_ch_var_ratio_mean']} dead={vae_u_before['dead_channels_lt_070']} over={vae_u_before['overshot_channels_gt_130']} hf={vae_u_before['spatial_hf_energy_ratio']}\n"
        f"  C007 Bare+GT: mean={vae_u_after['per_ch_var_ratio_mean']} dead={vae_u_after['dead_channels_lt_070']} over={vae_u_after['overshot_channels_gt_130']} hf={vae_u_after['spatial_hf_energy_ratio']}\n"
        f"  C007 Fused  : mean={vae_u_fused['per_ch_var_ratio_mean']} dead={vae_u_fused['dead_channels_lt_070']} over={vae_u_fused['overshot_channels_gt_130']} hf={vae_u_fused['spatial_hf_energy_ratio']}",
        flush=True,
    )

    # Decode all conditions through FLUX.2 VAE (strict fp32) & compute FID/KID/CLIP/Grounding on REAL human COCO captions
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    vae = Flux2VAEWrapper(device=device)
    real_val_u8 = lat_data["val_images_uint8"][:n_ev]
    ev_human_caps = [lat_data["primary_human_captions"][int(i)] for i in ev_idx]

    def _dec(lat: torch.Tensor) -> torch.Tensor:
        return vae.decode_latents_uint8(lat.float(), batch_size=8)

    imgs_shuf = _dec(lat_shuf_cfg5)
    imgs = {
        "step0_c006": _dec(step0_lat),
        "bare_cfg3": _dec(lat_bare_cfg3),
        "bare_cfg5": _dec(lat_bare_cfg5),
        "zero_bbox_cfg5": _dec(lat_0bbox_cfg5),
        "helper_cap_cfg5": _dec(lat_helper_cfg5),
        "vis_fused_cfg5": _dec(lat_vis_fused_cfg5),
        "vis_nofuse_cfg5": _dec(lat_vis_nofuse_cfg5),
        "spec_find_cfg5": _dec(lat_spec_find_cfg5),
        "spec_0bbox_cfg5": _dec(lat_spec_0bbox_cfg5),
        "wrong_phase_cfg5": _dec(lat_wrong_cfg5),
    }
    vae.unload()

    from geofractal.router.prefab.agatha_v2.metrics import (
        ClipJudge,
        frechet_distance,
        gaussian_stats,
        inception_extractor,
        kernel_inception_distance,
    )

    inc = inception_extractor(device=str(device))
    def _ext(u8: torch.Tensor) -> torch.Tensor:
        return torch.cat([inc(u8[i : i + 16]).cpu() for i in range(0, u8.shape[0], 16)], dim=0)

    f_real = _ext(real_val_u8)
    mu_r, sig_r = gaussian_stats(f_real)
    ksub = min(120, n_ev)
    metrics_by_cond: Dict[str, Dict[str, Any]] = {}
    for k, im_u8 in imgs.items():
        f = _ext(im_u8)
        fid = round(float(frechet_distance(mu_r, sig_r, *gaussian_stats(f))), 3)
        kid = round(float(kernel_inception_distance(f_real, f, subsets=50, subset_size=ksub)["kid_mean"]), 5)
        metrics_by_cond[k] = {"fid": fid, "kid_mean": kid}
    del inc

    judge = ClipJudge(device=str(device))
    for k, im_u8 in imgs.items():
        metrics_by_cond[k]["clip_score"] = round(float(judge.clip_score(im_u8, ev_human_caps)["mean"]), 3)
        metrics_by_cond[k]["caption_grounding"] = round(float(judge.paired_grounding(im_u8, imgs_shuf, real_val_u8)["mean"]), 4)
        print(f"  [METRIC:{k}] {metrics_by_cond[k]}", flush=True)
    del judge

    # Save 3 crisp column-labeled 512px comparison grids
    k_vis = min(6, n_ev)
    row_lbls = [f"Val #{i + 1}" for i in range(k_vis)]

    g1 = save_labeled_comparison_grid(
        None,
        out_dir / "c007_before_vs_after_real_captions.png",
        col_labels=[
            "Real COCO-512\n(Ground Truth)",
            "Step-0 C006\n(Template-Trained)",
            "C007 Human Cap\n+ GT Boxes (CFG=5)",
            "C007 Helper Cap\n+ GT Boxes (CFG=5)",
            "C007 Fused Scene\n+ GT Boxes (CFG=5)",
        ],
        columns=[real_val_u8[:k_vis], imgs["step0_c006"][:k_vis], imgs["bare_cfg5"][:k_vis], imgs["helper_cap_cfg5"][:k_vis], imgs["vis_fused_cfg5"][:k_vis]],
        row_labels=row_lbls,
        title="C007: Real Apache-2.0 Helped-Look Captions + Guaranteed COCO GT Boxes vs Step-0 C006 (512x512)",
    )
    g2 = save_labeled_comparison_grid(
        None,
        out_dir / "c007_fused_bridge_and_spec_t2i.png",
        col_labels=[
            "Real COCO-512\n(Ground Truth)",
            "Fused Bridge ON\n(Helped VISION)",
            "Bridge Fusion OFF\n(Sidecar Only)",
            "SPEC_T2I + GT Box\n(0 Img, Prompt Only)",
            "SPEC_T2I 0-BBox\n(0 Img, 0 Box T2I)",
        ],
        columns=[real_val_u8[:k_vis], imgs["vis_fused_cfg5"][:k_vis], imgs["vis_nofuse_cfg5"][:k_vis], imgs["spec_find_cfg5"][:k_vis], imgs["spec_0bbox_cfg5"][:k_vis]],
        row_labels=row_lbls,
        title="C007: T5-Free Fused Scene-Solidified Bridge Ablation & Picture-Free SPEC_T2I (512x512, CFG=5.0)",
    )
    g3 = save_labeled_comparison_grid(
        None,
        out_dir / "c007_find_grounding_and_modes.png",
        col_labels=[
            "Real COCO-512\n(Ground Truth)",
            "C007 GT Boxes\n(CFG=3.0)",
            "C007 GT Boxes\n(CFG=5.0)",
            "C007 0-BBox T2I\n(Human Prompt Only)",
            "WRONG_PHASE\n(Shifted FIND Keys)",
        ],
        columns=[real_val_u8[:k_vis], imgs["bare_cfg3"][:k_vis], imgs["bare_cfg5"][:k_vis], imgs["zero_bbox_cfg5"][:k_vis], imgs["wrong_phase_cfg5"][:k_vis]],
        row_labels=row_lbls,
        title="C007: Guaranteed COCO GT Box Rotary-FIND Grounding & CFG=3 vs 5 Comparison (512x512)",
    )

    receipt: Dict[str, Any] = {
        "campaign": "C007_helped_look_coco512_fused_bridge",
        "smoke": bool(args.smoke),
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "base_repo": args.base_repo,
        "hf_repo": args.hf_repo,
        "dataset_hf_repo": args.dataset_hf_repo,
        "encoder_key": args.encoder_key,
        "image_size": img_size,
        "grid_size": grid,
        "n_train": actual_tr,
        "n_val": actual_va,
        "spec_n_train": n_spec_tr,
        "lucia_depth": args.lucia_depth,
        "lucia_well_formed_rate": lat_data["lucia_well_formed_rate"],
        "steps": steps,
        "batch_size": bs_train,
        "lr_trunk": args.lr_trunk,
        "lr_bridge_scene": args.lr_bridge_scene,
        "flow_shift": args.flow_shift,
        "grad_weight": args.grad_weight,
        "find_train_prob": args.find_train_prob,
        "params_total": n_total_params,
        "params_bridge": n_bridge_params,
        "params_scene_fusers": n_fusion_params,
        "params_scene_stack": n_scene_params,
        "affine_fold_max_err": affine_err,
        "scene_fusion_birth_diff": birth_fusion_diff,
        "train_sec": train_sec,
        "total_sec": round(time.perf_counter() - t_all0, 1),
        "final_loss": round(float(np.mean(losses[-50:])), 5) if losses else None,
        "val_mse_diag": val_diag,
        "vae_utilization": {
            "step0_c006": vae_u_before,
            "c007_bare_gt": vae_u_after,
            "c007_fused_scene": vae_u_fused,
        },
        "eval_cfg_modes": metrics_by_cond,
        "eval": {
            # Populate standard card keys with C007's primary CFG=5.0 metrics for hf_export card
            "fid_cfg3": metrics_by_cond["bare_cfg5"]["fid"],
            "kid_cfg3": metrics_by_cond["bare_cfg5"]["kid_mean"],
            "clip_cfg3": metrics_by_cond["bare_cfg5"]["clip_score"],
            "grounding_cfg3": metrics_by_cond["bare_cfg5"]["caption_grounding"],
            "fid_vision_on": metrics_by_cond["vis_fused_cfg5"]["fid"],
            "kid_vision_on": metrics_by_cond["vis_fused_cfg5"]["kid_mean"],
            "clip_vision_on": metrics_by_cond["vis_fused_cfg5"]["clip_score"],
            "grounding_vision_on": metrics_by_cond["vis_fused_cfg5"]["caption_grounding"],
            "fid_spec_t2i": metrics_by_cond["spec_0bbox_cfg5"]["fid"],
            "kid_spec_t2i": metrics_by_cond["spec_0bbox_cfg5"]["kid_mean"],
            "clip_spec_t2i": metrics_by_cond["spec_0bbox_cfg5"]["clip_score"],
            "grounding_spec_t2i": metrics_by_cond["spec_0bbox_cfg5"]["caption_grounding"],
            "fid_spec_t2i_find_on": metrics_by_cond["spec_find_cfg5"]["fid"],
            "kid_spec_t2i_find_on": metrics_by_cond["spec_find_cfg5"]["kid_mean"],
            "clip_spec_t2i_find_on": metrics_by_cond["spec_find_cfg5"]["clip_score"],
            "grounding_spec_t2i_find_on": metrics_by_cond["spec_find_cfg5"]["caption_grounding"],
            "fid_0bbox": metrics_by_cond["zero_bbox_cfg5"]["fid"],
            "kid_0bbox": metrics_by_cond["zero_bbox_cfg5"]["kid_mean"],
            "clip_0bbox": metrics_by_cond["zero_bbox_cfg5"]["clip_score"],
            "grounding_0bbox": metrics_by_cond["zero_bbox_cfg5"]["caption_grounding"],
            "fid_wrong_phase": metrics_by_cond["wrong_phase_cfg5"]["fid"],
            "clip_wrong_phase": metrics_by_cond["wrong_phase_cfg5"]["clip_score"],
            "grounding_wrong_phase": metrics_by_cond["wrong_phase_cfg5"]["caption_grounding"],
        },
        "images": [g1, g2, g3, vae_chart_path],
        "helped_jsonl": str(paths["jsonl"]),
    }
    # 8. Export Apache-2.0 HF AutoModel bundle + reusable Apache-2.0 helped-look dataset folder
    hf_dir = out_dir / "hf_export"
    export_hf_automodel(
        model,
        hf_dir,
        grid_size=grid,
        patch_side=2,
        active_objects=8,
        receipt=receipt,
        repo_id=args.hf_repo,
        image_files=[g1, g2, g3, vae_chart_path],
        vae_id=FLUX2_VAE_ID,
        text_encoder_id=base_meta["text_encoder_id"],
        lora_adapter_id=base_meta["lora_adapter_id"],
        latent_channels=32,
        latent_patch_size=2,
        latent_mean=new_mean_128.tolist(),
        latent_std=new_std_128.tolist(),
        track_name=f"coco{img_size}",
    )
    ds_dir = _prepare_helped_dataset_repo(
        paths["jsonl"], out_dir / "helped_dataset_repo", actual_tr, actual_va,
        float(lat_data["lucia_well_formed_rate"]), args.encoder_key,
    )
    receipt["hf_bundle_dir"] = str(hf_dir)
    receipt["dataset_bundle_dir"] = str(ds_dir)
    receipt_txt = json.dumps(receipt, indent=2)
    (out_dir / "c007_receipt.json").write_text(receipt_txt, encoding="utf-8")
    (out_dir / "receipt.json").write_text(receipt_txt, encoding="utf-8")
    print(f"[C007 EXPORT] Ready -> {hf_dir} & {ds_dir}", flush=True)

    if args.push_hf and not args.smoke:
        upload_hf_automodel(hf_dir, args.hf_repo)
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.dataset_hf_repo, repo_type="dataset", exist_ok=True)
        api.upload_folder(folder_path=str(ds_dir), repo_id=args.dataset_hf_repo, repo_type="dataset")
        print(f"[C007 PUSHED] Model={args.hf_repo} | Dataset={args.dataset_hf_repo}", flush=True)

    print(f"\n[C007 DONE] Total wall time: {receipt['total_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
