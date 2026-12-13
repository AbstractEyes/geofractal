#!/usr/bin/env python3
"""
C007: Warm-Start 512x512 UnifiedFlowDiT-Base on ALL ~92.6k High-Res COCO-2017 Captions +
ALL ~58.5k Existing GPT-6 Luna Teacher Scene Documents (`thought-symbolic-image-recaptioned`,
reviewed by Claude Haiku), Guaranteed COCO GT Boxes, Fused Pentachoron Scene-Solidified Bridge,
Better Lucia Causal/Detector/Pose Audit, and Streaming Full COCO-5k Evaluation
===============================================================================================
"""

from __future__ import annotations

import argparse
import gc
import json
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
    RECAPTIONED_DATASET_REPO,
    WD_EVA02_TAGGER_REPO,
    build_coco_all92k_recaptioned_cache,
    build_coco_all92k_with_helped_cache,
)
from geofractal.model.unified_flow_dit.hf_export import (
    export_hf_automodel,
    upload_hf_automodel,
)
from geofractal.model.unified_flow_dit.lucia_eval_audit import (
    evaluate_lucia_scene_and_anatomy,
)
from geofractal.model.unified_flow_dit.lucia_scene import (
    LUCIA_ADAPTER_SPECS,
    LuciaSceneDocumentEncoderConfig,
)
from geofractal.model.unified_flow_dit.real_image_pipeline import (
    FLUX2_VAE_ID,
    Flux2VAEWrapper,
    _cosine_lr,
    compute_vae_utilization_metrics,
    save_labeled_comparison_grid,
    unpatchify_latents,
)
from geofractal.model.unified_flow_dit.rotary_find import PhaseKeyBank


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
    use_fused = any(p.is_cuda for g in groups for p in g["params"])
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8, fused=use_fused), base_lrs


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
        label=f"C007 All-92.6k+Helped (mean={after_u['per_ch_var_ratio_mean']:.2f}, dead={after_u['dead_channels_lt_070']}, over={after_u['overshot_channels_gt_130']})",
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

    fig.suptitle("C007 FLUX.2 32-Channel VAE Audit (Step-0 C006 vs C007 All-92.6k Real Captions)", color="#ffffff", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-repo", type=str, default="AbstractPhil/unified-flow-dit-base-coco512-lucia-2b")
    parser.add_argument("--encoder-key", type=str, default="lucia_2b_v12")
    parser.add_argument("--scene-source", type=str, default="recaptioned", choices=["recaptioned", "helped"])
    parser.add_argument("--recaptioned-repo", type=str, default=RECAPTIONED_DATASET_REPO)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--min-side", type=int, default=420)
    parser.add_argument("--val-min-side", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=96000)
    parser.add_argument("--n-val", type=int, default=5000)
    parser.add_argument("--n-helped-train", type=int, default=12000)
    parser.add_argument("--n-helped-val", type=int, default=256)
    parser.add_argument("--spec-n-train", type=int, default=2048)
    parser.add_argument("--lucia-depth", type=str, default="medium")
    parser.add_argument("--max-len-human", type=int, default=32)
    parser.add_argument("--max-len-dense", type=int, default=128)
    parser.add_argument("--max-len-wording", type=int, default=48)
    parser.add_argument("--vlm-batch-size", type=int, default=64)
    parser.add_argument("--tagger-batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=42000)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr-trunk", type=float, default=9e-5)
    parser.add_argument("--lr-bridge-scene", type=float, default=2.8e-4)
    parser.add_argument("--helped-mix-prob", type=float, default=0.30)
    parser.add_argument("--flow-shift", type=float, default=2.5)
    parser.add_argument("--grad-weight", type=float, default=0.15)
    parser.add_argument("--find-train-prob", type=float, default=0.55)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--ode-steps", type=int, default=25)
    parser.add_argument("--coco5k-batch-size", type=int, default=64)
    parser.add_argument("--skip-coco5k", action="store_true")
    parser.add_argument("--skip-detectors", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=15000)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--grad-ckpt", type=str, default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cache-dir", type=str, default="/content/cache/c007_all92k_recaptioned_coco512")
    parser.add_argument("--out-dir", type=str, default="/content/runs/c007_all92k_coco512")
    parser.add_argument("--hf-repo", type=str, default="AbstractPhil/unified-flow-dit-base-coco512-lucia-2b-c007")
    parser.add_argument("--dataset-hf-repo", type=str, default="AbstractPhil/coco512-lucia-spec-t2i-docs")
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
        print(f"[C007 HW] GPU={gpu_name} | VRAM={vram_gb:.1f} GiB | scene_source={args.scene_source} | native bf16 + fp32_guard", flush=True)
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
    n_helped_train = 32 if args.smoke else int(args.n_helped_train)
    n_helped_val = 16 if args.smoke else int(args.n_helped_val)
    spec_n_train = 16 if args.smoke else int(args.spec_n_train)
    steps = 30 if args.smoke else int(args.steps)
    eval_samples = 8 if args.smoke else int(args.eval_samples)
    ode_steps = 8 if args.smoke else int(args.ode_steps)
    target_bs = int(args.batch_size)
    bs_train = min(16, target_bs) if args.smoke else target_bs
    vlm_bs = 16 if args.smoke else int(args.vlm_batch_size)
    tag_bs = 32 if args.smoke else int(args.tagger_batch_size)
    coco5k_bs = min(16, int(args.coco5k_batch_size)) if args.smoke else int(args.coco5k_batch_size)
    if (not args.smoke) and use_amp and 0.0 < vram_gb < 44.0:
        bs_train = min(bs_train, 64)
        vlm_bs = min(vlm_bs, 24)
        coco5k_bs = min(coco5k_bs, 32)
        print(f"[C007 HW AUTO-TUNE] VRAM={vram_gb:.1f} GiB -> bs_train={bs_train}, vlm_bs={vlm_bs}, coco5k_bs={coco5k_bs}", flush=True)

    # 1. Build/reuse ALL-92.6k COCO-512 cache (Option A: 58.5k existing Lucia scene docs, or legacy helped)
    t_all0 = time.perf_counter()
    if args.scene_source == "recaptioned":
        data = build_coco_all92k_recaptioned_cache(
            cache_dir,
            n_train=n_train,
            n_val=n_val,
            eval_val_cap=eval_samples,
            image_size=img_size,
            min_side=int(args.min_side),
            val_min_side=int(args.val_min_side),
            grid_size=grid,
            max_objects=8,
            lucia_model=args.encoder_key,
            lucia_depth=args.lucia_depth,
            max_len_human=int(args.max_len_human),
            max_len_dense=int(args.max_len_dense),
            max_len_wording=int(args.max_len_wording),
            spec_n_train=spec_n_train,
            vlm_batch_size=vlm_bs,
            recaptioned_repo=args.recaptioned_repo,
            dataset_hf_repo=args.dataset_hf_repo if not args.smoke else "",
            bank_dataset_now=(not args.smoke) and bool(args.push_hf),
            compute_val_inception=True,
            device=device,
        )
    else:
        data = build_coco_all92k_with_helped_cache(
            cache_dir,
            n_train=n_train,
            n_val=n_val,
            n_helped_train=n_helped_train,
            n_helped_val=n_helped_val,
            image_size=img_size,
            min_side=int(args.min_side),
            val_min_side=int(args.val_min_side),
            grid_size=grid,
            max_objects=8,
            lucia_model=args.encoder_key,
            lucia_depth=args.lucia_depth,
            max_len_human=int(args.max_len_human),
            max_len_dense=int(args.max_len_dense),
            spec_n_train=spec_n_train,
            vlm_batch_size=vlm_bs,
            tagger_batch_size=tag_bs,
            dataset_hf_repo=args.dataset_hf_repo if not args.smoke else "",
            bank_dataset_now=(not args.smoke) and bool(args.push_hf),
            compute_val_inception=True,
            device=device,
        )

    actual_tr = int(data["n_train"])
    actual_va = int(data["n_val"])
    N_all = actual_tr + actual_va
    n_spec_tr = int(data["spec_n_train"])
    all_tokens = data["all_tokens"]
    val_raw_latents = data["val_raw_latents"]
    val_images_uint8 = data["val_images_uint8"]
    val_inception_features = data["val_inception_features"]
    new_mean_128 = data["patch_mean_128"].float()
    new_std_128 = data["patch_std_128"].float().clamp_min(1e-5)

    L_human = int(data["max_len_human"])
    L_dense = int(data["max_len_dense"])
    human_h, human_m = data["human_states"], data["human_mask"]
    alt_human_h, alt_human_m = data["alt_human_states"], data["alt_human_mask"]
    cat_embs = data["cat_embs"]
    cat_names = data["cat_names"]
    vis_bundle = data["vis_bundle"]
    spec_bundle = data["spec_bundle"]
    query_key_ids = data["query_key_ids"]
    obj_cat_ids = data["obj_cat_ids"]
    bboxes_norm = data["bboxes_norm"]
    primary_human_captions = data["primary_human_captions"]
    K_obj = int(data["max_objects"])
    cond_dim = int(human_h.shape[-1])
    S_sec = int(vis_bundle["section_embs"].shape[1])

    # Normalize both `recaptioned` and `helped` cache formats into unified slot lookup tables
    if args.scene_source == "recaptioned":
        n_scene_tr = int(data["n_scene_train"])
        n_scene_va = int(data["n_scene_val"])
        scene_slot_of_global = data["scene_slot_of_global"]
        spec_slot_of_global = data["spec_slot_of_global"]
        ev_idx = data["eval_val_global_indices"][:eval_samples].long()
        scene_desc_h, scene_desc_m = data["scene_desc_states"], data["scene_desc_mask"]
        scene_word_h, scene_word_m = data["scene_word_states"], data["scene_word_mask"]
        L_word = int(data["max_len_wording"])
        scene_captions_list = data["scene_captions"]
    else:
        n_scene_tr = int(data["n_helped_train"])
        n_scene_va = int(data["n_helped_val"])
        scene_slot_of_global = torch.full((N_all,), -1, dtype=torch.int32)
        for pos, gi in enumerate(data["helped_global_indices"].tolist()):
            scene_slot_of_global[int(gi)] = pos
        spec_slot_of_global = torch.full((N_all,), -1, dtype=torch.int32)
        for s_i in range(n_spec_tr):
            spec_slot_of_global[s_i] = s_i
        for s_i in range(n_scene_va):
            spec_slot_of_global[actual_tr + s_i] = n_spec_tr + s_i
        ev_idx = torch.arange(actual_tr, actual_tr + min(eval_samples, n_scene_va), dtype=torch.long)
        scene_desc_h, scene_desc_m = data["helper_states"], data["helper_mask"]
        scene_word_h, scene_word_m = data["lucia_states"], data["lucia_mask"]
        L_word = L_dense
        scene_captions_list = data["helper_captions"]

    n_ev = int(ev_idx.numel())
    ev_vis_slots = scene_slot_of_global[ev_idx].long()
    ev_vis_slots_wrong = ev_vis_slots.roll(shifts=1, dims=0)
    ev_spec_slots = spec_slot_of_global[ev_idx].long()

    comp_dtype = torch.bfloat16 if use_amp else torch.float32
    null_dense_h = data["null_dense_states"].to(device=device, dtype=comp_dtype)
    null_dense_m = data["null_dense_mask"].to(device=device, dtype=torch.bool)
    null_dense_h_full = torch.cat((null_dense_h, torch.zeros((K_obj, cond_dim), device=device, dtype=comp_dtype)), dim=0)
    null_dense_m_full = torch.cat((null_dense_m, torch.zeros((K_obj,), device=device, dtype=torch.bool)), dim=0)

    phase_bank = PhaseKeyBank(num_keys=32, pairs=16, mode="random", seed=20261211)

    # 2. Load 100% of C006 weights + exact affine fold + zero-born Pentachoron bridge scene fusion!
    model, base_meta, old_mean_128, old_std_128 = _load_c006_warm_start(
        args.base_repo, flow_shift=args.flow_shift, fast_sdpa=True, device=device
    )
    affine_err = _fold_normalization_affine(model, old_mean_128, old_std_128, new_mean_128, new_std_128)
    print(f"[C007 AFFINE FOLD] Exact 128-ch stats fold max_abs_err={affine_err:.2e}", flush=True)

    scene_dim = int(model.scene_dim or model.config.hidden_dim)
    model.enable_bridge_scene_fusion(scene_dim=scene_dim)
    if args.grad_ckpt == "on":
        full_grad_ckpt = True
    elif args.grad_ckpt == "off":
        full_grad_ckpt = False
    else:
        if args.compile and use_amp and vram_gb >= 80.0 and target_bs <= 96:
            full_grad_ckpt = False
        else:
            full_grad_ckpt = bool(use_amp and ((img_size >= 512 and target_bs >= 48) or vram_gb < 60.0))
    model.gradient_checkpointing = full_grad_ckpt
    use_compile = bool(args.compile and use_amp and (not full_grad_ckpt))

    n_total_params = sum(p.numel() for p in model.parameters())
    n_bridge_params = sum(p.numel() for p in model.cond_bridge.parameters())
    n_fusion_params = sum(p.numel() for p in model.cond_bridge.scene_fusers.parameters())
    n_scene_params = sum(p.numel() for p in model.scene_encoder.parameters()) + sum(p.numel() for p in model.scene_conditioners.parameters())
    print(
        f"[C007 MODEL] total={n_total_params/1e6:.2f}M | bridge={n_bridge_params/1e6:.2f}M "
        f"(new zero-born scene_fusers={n_fusion_params/1e6:.2f}M) | scene_stack={n_scene_params/1e6:.2f}M "
        f"| grad_ckpt={model.gradient_checkpointing} | compile={use_compile} "
        f"| train_pool={actual_tr:,} (scene_docs={n_scene_tr:,}) | val_pool={actual_va:,} (scene_docs={n_scene_va:,}, eval_slice={n_ev})",
        flush=True,
    )

    def _gather_scene_bundle(
        bundle: Dict[str, torch.Tensor],
        slots: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = int(slots.shape[0])
        valid_row = slots >= 0
        safe_s = slots.clamp_min(0).long()
        se = torch.zeros((bsz, S_sec, cond_dim), dtype=torch.bfloat16)
        ri = torch.zeros((bsz, S_sec), dtype=torch.long)
        fi = torch.zeros((bsz, S_sec), dtype=torch.long)
        pi = torch.zeros((bsz, S_sec), dtype=torch.long)
        sm = torch.zeros((bsz, S_sec), dtype=torch.bool)
        if valid_row.any() and bundle["section_embs"].shape[0] > 0:
            vp = torch.nonzero(valid_row, as_tuple=False).squeeze(-1)
            vs = safe_s[vp]
            se[vp] = bundle["section_embs"][vs]
            ri[vp] = bundle["role_ids"][vs]
            fi[vp] = bundle["facet_ids"][vs]
            pi[vp] = bundle["prov_ids"][vs]
            sm[vp] = bundle["valid_mask"][vs]
        return se, ri, fi, pi, sm

    # 3. Verify bit-exact 0.0 birth delta of new `_ZeroBornSceneSolidifier` under bf16 autocast!
    model.eval()
    val_indices = torch.arange(actual_tr, actual_tr + actual_va)
    n_probe = min(4, n_ev)
    with torch.no_grad():
        px = all_tokens[ev_idx[:n_probe]].to(device, dtype=comp_dtype)
        pt = torch.full((n_probe,), 0.5, device=device, dtype=torch.float32)
        pc, pm = _pad_to_len(human_h[ev_idx[:n_probe]], human_m[ev_idx[:n_probe]], L_dense)
        pc, pm = pc.to(device, dtype=comp_dtype), pm.to(device)
        p_se, p_ri, p_fi, p_pi, p_sm = _gather_scene_bundle(vis_bundle, ev_vis_slots[:n_probe])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            sc_probe = model.encode_scene_bundle(
                p_se.to(device, dtype=comp_dtype),
                p_ri.to(device),
                p_fi.to(device),
                p_pi.to(device),
                p_sm.to(device),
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

    # Pre-slice compact N=256 eval text views (human + Lucia describing main text + shuffled control)
    ev_human_h = human_h[ev_idx].clone()
    ev_human_m = human_m[ev_idx].clone()
    ev_scene_desc_h = torch.zeros((n_ev, L_dense, cond_dim), dtype=torch.bfloat16)
    ev_scene_desc_m = torch.zeros((n_ev, L_dense), dtype=torch.bool)
    for bi in range(n_ev):
        sl = int(ev_vis_slots[bi].item())
        if sl >= 0 and scene_desc_h.shape[0] > sl:
            ev_scene_desc_h[bi] = scene_desc_h[sl]
            ev_scene_desc_m[bi] = scene_desc_m[sl]
        else:
            ev_scene_desc_h[bi, :L_human] = ev_human_h[bi]
            ev_scene_desc_m[bi, :L_human] = ev_human_m[bi]
    ev_shuf_human_h = ev_human_h.roll(shifts=1, dims=0)
    ev_shuf_human_m = ev_human_m.roll(shifts=1, dims=0)

    s_noise = torch.randn((n_ev, n_tok, 128), generator=torch.Generator().manual_seed(20260707), dtype=torch.float32)

    @torch.no_grad()
    def _sample_ev_cond(
        ev_text_h: torch.Tensor,
        ev_text_m: torch.Tensor,
        *,
        cfg_scale: float = 5.0,
        find_on: bool = True,
        wrong_phase: bool = False,
        scene_src: Optional[Dict[str, torch.Tensor]] = None,
        scene_slots: Optional[torch.Tensor] = None,
        scene_scale: float = 1.0,
        scene_fusion_scale: Optional[float] = None,
        cond_bridge_scale: float = 1.0,
        batch_s: int = 32,
    ) -> torch.Tensor:
        model.eval()
        outs = []
        for s0 in range(0, n_ev, batch_s):
            s1 = min(n_ev, s0 + batch_s)
            ic = ev_idx[s0:s1]
            b = int(ic.shape[0])
            ch, cm = _pad_to_len(ev_text_h[s0:s1], ev_text_m[s0:s1], L_dense)
            ch = ch.to(device, dtype=comp_dtype)
            cm = cm.to(device)
            if find_on:
                fb = _assemble_multiview_find_batch(
                    ic, ch, cm, cat_embs, query_key_ids, obj_cat_ids, phase_bank, device, wrong_phase=wrong_phase,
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
                if scene_src is not None and scene_slots is not None and scene_scale != 0.0:
                    b_se, b_ri, b_fi, b_pi, b_sm = _gather_scene_bundle(scene_src, scene_slots[s0:s1])
                    sc_enc = model.encode_scene_bundle(
                        b_se.to(device, dtype=comp_dtype),
                        b_ri.to(device),
                        b_fi.to(device),
                        b_pi.to(device),
                        b_sm.to(device),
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

    @torch.no_grad()
    def _sample_coco5k_latents(find_on: bool, cfg_scale: float = 5.0, batch_s: int = 64) -> torch.Tensor:
        """Sample all `actual_va` (~4,952) val latents in fp16 (~1.29 GB CPU RAM) with deterministic noise."""
        model.eval()
        n5k = actual_va
        out_lat = torch.empty((n5k, 32, grid * 2, grid * 2), dtype=torch.float16)
        g5k = torch.Generator().manual_seed(20265000)
        pm_c = new_mean_128.view(1, 1, 128)
        ps_c = new_std_128.view(1, 1, 128)
        t0 = time.perf_counter()
        for s0 in range(0, n5k, batch_s):
            s1 = min(n5k, s0 + batch_s)
            ic = val_indices[s0:s1]
            b = int(ic.shape[0])
            noise = torch.randn((b, n_tok, 128), generator=g5k, dtype=torch.float32).to(device)
            ch, cm = _pad_to_len(human_h[ic], human_m[ic], L_dense)
            ch = ch.to(device, dtype=comp_dtype)
            cm = cm.to(device)
            if find_on:
                fb = _assemble_multiview_find_batch(ic, ch, cm, cat_embs, query_key_ids, obj_cat_ids, phase_bank, device)
                c, m = fb["cond"], fb["cond_mask"]
                u, um = null_dense_h_full[None].expand(b, -1, -1), null_dense_m_full[None].expand(b, -1)
                q_ph, k_ph, q_bm, k_bm = fb["query_phases"], fb["key_phases"], fb["query_bound_mask"], fb["key_bound_mask"]
            else:
                c, m = ch, cm
                u, um = null_dense_h[None].expand(b, -1, -1), null_dense_m[None].expand(b, -1)
                q_ph = k_ph = q_bm = k_bm = None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                tok = model.cfg_sample(
                    noise, grid, grid,
                    steps=ode_steps, method="midpoint", cfg_scale=cfg_scale,
                    cond=c, uncond=u, cond_valid_mask=m, uncond_valid_mask=um,
                    query_phases=q_ph, key_phases=k_ph, query_bound_mask=q_bm, key_bound_mask=k_bm,
                    find_enabled=find_on, scene_scale=0.0, scene_fusion_scale=0.0,
                    flow_shift=args.flow_shift,
                )
            unnorm = tok.float().cpu() * ps_c + pm_c
            out_lat[s0:s1] = unpatchify_latents(unnorm, grid, grid, patch_size=2).to(torch.float16)
            if (s1 % 1024 < batch_s) or (s1 == n5k):
                el = time.perf_counter() - t0
                print(f"  [COCO-5k SAMPLE find={find_on}] {s1:,}/{n5k:,} ({s1/max(el,1e-6):.1f} img/s, {el:.0f}s)", flush=True)
        return out_lat

    # Uniform all-92.6k photo sampling (zero subset over-sampling!) with mixed real captions + 58.5k Lucia scene docs
    def _run_train_step(
        b: int,
        gen_rng: torch.Generator,
        opt_obj: torch.optim.Optimizer,
        force_find: Optional[bool] = None,
    ) -> Tuple[float, float, float]:
        if args.scene_source == "recaptioned":
            # 100% uniform over ALL ~92,618 high-res COCO photos (~63.2% have a real Lucia scene document!)
            idx = torch.randint(0, actual_tr, (b,), generator=gen_rng)
        else:
            is_helped = torch.rand((b,), generator=gen_rng) < float(args.helped_mix_prob)
            idx_all = torch.randint(0, actual_tr, (b,), generator=gen_rng)
            idx_help = torch.randint(0, max(1, n_scene_tr), (b,), generator=gen_rng)
            idx = torch.where(is_helped, idx_help, idx_all)

        x0 = all_tokens[idx].to(device, dtype=torch.float32, non_blocking=True)
        sc_slots = scene_slot_of_global[idx].long()
        sp_slots = spec_slot_of_global[idx].long()
        has_sc = sc_slots >= 0

        # Mixed-length natural caption draw into main text stream (ZERO synthetic templates!):
        #   - Photos WITH Lucia scene doc (~63.2%): 27% primary human / 18% alt human / 35% Lucia describing doc (<=128 tok) / 20% Lucia wording
        #   - Photos WITHOUT scene doc (~36.8%): 60% primary human / 40% alt human
        u_view = torch.rand((b,), generator=gen_rng)
        cap_h_cpu = torch.zeros((b, L_dense, cond_dim), dtype=torch.bfloat16)
        cap_m_cpu = torch.zeros((b, L_dense), dtype=torch.bool)

        m_no_prim = (~has_sc) & (u_view < 0.60)
        m_no_alt = (~has_sc) & (~m_no_prim)
        m_sc_prim = has_sc & (u_view < 0.27)
        m_sc_alt = has_sc & (u_view >= 0.27) & (u_view < 0.45)
        m_sc_desc = has_sc & (u_view >= 0.45) & (u_view < 0.80)
        m_sc_word = has_sc & (u_view >= 0.80)

        m_prim = m_no_prim | m_sc_prim
        m_alt = m_no_alt | m_sc_alt
        if m_prim.any():
            p = torch.nonzero(m_prim, as_tuple=False).squeeze(-1)
            gi = idx[p]
            cap_h_cpu[p, :L_human] = human_h[gi]
            cap_m_cpu[p, :L_human] = human_m[gi]
        if m_alt.any():
            p = torch.nonzero(m_alt, as_tuple=False).squeeze(-1)
            gi = idx[p]
            cap_h_cpu[p, :L_human] = alt_human_h[gi]
            cap_m_cpu[p, :L_human] = alt_human_m[gi]
        if m_sc_desc.any():
            p = torch.nonzero(m_sc_desc, as_tuple=False).squeeze(-1)
            sl = sc_slots[p]
            cap_h_cpu[p] = scene_desc_h[sl]
            cap_m_cpu[p] = scene_desc_m[sl]
        if m_sc_word.any():
            p = torch.nonzero(m_sc_word, as_tuple=False).squeeze(-1)
            sl = sc_slots[p]
            cap_h_cpu[p, :L_word] = scene_word_h[sl]
            cap_m_cpu[p, :L_word] = scene_word_m[sl]

        cap_h_dev = cap_h_cpu.to(device, dtype=comp_dtype, non_blocking=True)
        cap_m_dev = cap_m_cpu.to(device, non_blocking=True)
        drop_c_cpu = torch.rand((b,), generator=gen_rng) < 0.10
        drop_c = drop_c_cpu.to(device)
        use_find = bool(force_find) if force_find is not None else (float(torch.rand((), generator=gen_rng).item()) < float(args.find_train_prob))

        if use_find:
            fb = _assemble_multiview_find_batch(idx, cap_h_dev, cap_m_dev, cat_embs, query_key_ids, obj_cat_ids, phase_bank, device)
            cond = torch.where(drop_c[:, None, None], null_dense_h_full[None].expand(b, -1, -1), fb["cond"])
            cmask = torch.where(drop_c[:, None], null_dense_m_full[None].expand(b, -1), fb["cond_mask"])
            q_ph, k_ph = fb["query_phases"], fb["key_phases"]
            q_bm = fb["query_bound_mask"] & (~drop_c[:, None])
            k_bm = fb["key_bound_mask"] & (~drop_c[:, None])
        else:
            cond = torch.where(drop_c[:, None, None], null_dense_h[None].expand(b, -1, -1), cap_h_dev)
            cmask = torch.where(drop_c[:, None], null_dense_m[None].expand(b, -1), cap_m_dev)
            q_ph = k_ph = q_bm = k_bm = None

        # Fused Pentachoron SceneDoc conditioning: active on 65% of non-dropped scene-matched rows
        active_scene = has_sc & (~drop_c_cpu) & (torch.rand((b,), generator=gen_rng) < 0.65)
        want_spec = active_scene & (sp_slots >= 0) & (torch.rand((b,), generator=gen_rng) < 0.25)
        want_vis = active_scene & (~want_spec)

        se = torch.zeros((b, S_sec, cond_dim), dtype=torch.bfloat16)
        ri = torch.zeros((b, S_sec), dtype=torch.long)
        fi = torch.zeros((b, S_sec), dtype=torch.long)
        pi = torch.zeros((b, S_sec), dtype=torch.long)
        sm = torch.zeros((b, S_sec), dtype=torch.bool)
        if want_vis.any():
            vp = torch.nonzero(want_vis, as_tuple=False).squeeze(-1)
            vs = sc_slots[vp]
            se[vp] = vis_bundle["section_embs"][vs]
            ri[vp] = vis_bundle["role_ids"][vs]
            fi[vp] = vis_bundle["facet_ids"][vs]
            pi[vp] = vis_bundle["prov_ids"][vs]
            sm[vp] = vis_bundle["valid_mask"][vs]
        if want_spec.any():
            sp_p = torch.nonzero(want_spec, as_tuple=False).squeeze(-1)
            ss = sp_slots[sp_p]
            se[sp_p] = spec_bundle["section_embs"][ss]
            ri[sp_p] = spec_bundle["role_ids"][ss]
            fi[sp_p] = spec_bundle["facet_ids"][ss]
            pi[sp_p] = spec_bundle["prov_ids"][ss]
            sm[sp_p] = spec_bundle["valid_mask"][ss]

        se = se.to(device, dtype=comp_dtype, non_blocking=True)
        ri = ri.to(device, non_blocking=True)
        fi = fi.to(device, non_blocking=True)
        pi = pi.to(device, non_blocking=True)
        sm = sm.to(device, non_blocking=True)
        fs = (torch.rand((b, 5), generator=gen_rng) > 0.10).float().to(device)
        fs = torch.where(fs.sum(dim=-1, keepdim=True) > 0, fs, torch.ones_like(fs))
        fo = (torch.rand((b,), generator=gen_rng) < 0.30).to(device)

        opt_obj.zero_grad(set_to_none=True)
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
        opt_obj.step()
        return float(loss.item()), float(out["v_loss"].item()), float(out["grad_loss"].item())

    # 4. Step-0 Baseline Audit (C006 weights on REAL human COCO captions BEFORE C007 fine-tuning!)
    print(f"\n[C007 STEP-0 BASELINE] Auditing Step-0 C006 on {n_ev} REAL human COCO captions @ CFG=5.0...", flush=True)
    step0_lat = _sample_ev_cond(ev_human_h, ev_human_m, cfg_scale=5.0, find_on=True, scene_src=None, scene_scale=0.0)
    vae_u_before = compute_vae_utilization_metrics(val_raw_latents[:n_ev], step0_lat)
    print(f"[C007 STEP-0 VAE] mean={vae_u_before['per_ch_var_ratio_mean']} dead={vae_u_before['dead_channels_lt_070']} over={vae_u_before['overshot_channels_gt_130']} hf={vae_u_before['spatial_hf_energy_ratio']}", flush=True)

    # 5. Setup Optimizer + Optional In-Place Block Compile (clean state_dict keys!) + Mandatory Target-B Live Probe!
    for p in model.parameters():
        p.requires_grad_(True)
    opt, base_lrs = _make_differential_scoped_adamw(
        model, lr_trunk=args.lr_trunk, lr_bridge_scene=args.lr_bridge_scene, wd_matrix=0.1
    )
    if use_compile:
        torch._dynamo.config.cache_size_limit = 32
        for blk in model.blocks:
            blk.compile()
        for sc_mod in model.scene_conditioners.values():
            sc_mod.compile()
        print("[C007 COMPILE] Enabled in-place torch.compile on 16 FlowDiTBlocks + 8 scene_conditioners (clean state_dict)", flush=True)

    target_b_probe: Optional[Dict[str, Any]] = None
    if args.smoke and use_amp and target_bs > bs_train:
        print(f"\n[C007 SMOKE TARGET-B PROBE] Live full-batch test at B={target_bs} (grad_ckpt={model.gradient_checkpointing}, compile={use_compile})...", flush=True)
        model.train()
        probe_gen = torch.Generator().manual_seed(9991)
        torch.cuda.reset_peak_memory_stats()
        _run_train_step(target_bs, probe_gen, opt, force_find=True)
        _run_train_step(target_bs, probe_gen, opt, force_find=True)
        torch.cuda.synchronize()
        t_p0 = time.perf_counter()
        p_loss, _, _ = _run_train_step(target_bs, probe_gen, opt, force_find=True)
        torch.cuda.synchronize()
        p_sec = time.perf_counter() - t_p0
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        target_b_probe = {
            "batch_size": target_bs,
            "grad_ckpt": bool(model.gradient_checkpointing),
            "compile": bool(use_compile),
            "peak_vram_gb": round(peak_gb, 2),
            "step_sec": round(p_sec, 3),
            "steps_per_sec": round(1.0 / max(p_sec, 1e-6), 2),
            "imgs_per_sec": round(target_bs / max(p_sec, 1e-6), 1),
            "probe_loss": round(p_loss, 4),
        }
        print(
            f"[C007 SMOKE TARGET-B PROBE PASS] B={target_bs} | grad_ckpt={model.gradient_checkpointing} "
            f"| compile={use_compile} | peak_VRAM={peak_gb:.2f}/{vram_gb:.1f} GiB | {target_b_probe['steps_per_sec']} st/s "
            f"({target_b_probe['imgs_per_sec']} img/s)",
            flush=True,
        )
        torch.cuda.empty_cache()

    phema = PostHocEMA(model, gammas=(4.0, 8.0, 16.0))
    gen = torch.Generator().manual_seed(7000 + args.seed)
    t_tr0 = time.perf_counter()
    losses: List[float] = []

    print(
        f"\n[C007 TRAIN] Uniform All-{actual_tr:,} COCO-{img_size} ({args.scene_source}: {n_scene_tr:,} scene docs) | "
        f"steps={steps:,}, B={bs_train} ({steps*bs_train/1e6:.2f}M img-views), lr_trunk={args.lr_trunk}, "
        f"lr_bridge_scene={args.lr_bridge_scene}, flow_shift={args.flow_shift}, grad_w={args.grad_weight}, find_p={args.find_train_prob}",
        flush=True,
    )
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = _cosine_lr(step, steps, blr)

        l_val, v_val, g_val = _run_train_step(bs_train, gen, opt)
        phema.update(model)
        losses.append(l_val)

        if (step + 1) % max(250, steps // 20) == 0 or step == 0:
            el = time.perf_counter() - t_tr0
            sps = (step + 1) / max(el, 1e-6)
            eta_m = (steps - (step + 1)) / max(sps, 1e-6) / 60.0
            mem_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0
            print(
                f"  step {step+1:5d}/{steps} | loss={np.mean(losses[-50:]):.4f} "
                f"| v={v_val:.4f} | grad={g_val:.4f} "
                f"| {sps:.2f} st/s ({sps*bs_train:.0f} img/s) | VRAM={mem_gb:.1f}G | {el:.0f}s | ETA {eta_m:.1f}m",
                flush=True,
            )
        if (not args.smoke) and args.checkpoint_every > 0 and (step + 1) % args.checkpoint_every == 0 and (step + 1) < steps:
            ck_p = out_dir / f"c007_ckpt_step{step+1}.pt"
            torch.save({"step": step + 1, "model": model.state_dict(), "phema_g8": phema.shadows[8.0]}, ck_p)
            print(f"  [C007 CKPT] Saved recovery checkpoint -> {ck_p}", flush=True)
    train_sec = round(time.perf_counter() - t_tr0, 1)

    # 6. Apply pHEMA (gamma=8.0) permanently and run full held-out evaluation!
    with torch.no_grad():
        sd = model.state_dict()
        for k, sh in phema.shadows[8.0].items():
            sd[k].copy_(sh.to(sd[k].dtype))

    # Val velocity MSE diagnostics on held-out eval slice (`n_ev`), INCLUDING wrong-document causal control!
    ev_gen = torch.Generator().manual_seed(20260708)
    val_noise_h = torch.randn((n_ev, n_tok, 128), generator=ev_gen, dtype=torch.float32)
    val_t_h = torch.rand((n_ev,), generator=ev_gen, dtype=torch.float32).clamp(0.02, 0.98)

    @torch.no_grad()
    def _eval_val_mse(
        text_h: torch.Tensor,
        text_m: torch.Tensor,
        find_on: bool,
        wrong_phase: bool,
        cb_scale: float,
        sc_scale: float,
        sf_scale: float,
        sc_slots: Optional[torch.Tensor] = None,
    ) -> float:
        model.eval()
        mses = []
        for s0 in range(0, n_ev, 32):
            s1 = min(n_ev, s0 + 32)
            ic = ev_idx[s0:s1]
            x0 = all_tokens[ic].to(device, dtype=torch.float32)
            ts = val_t_h[s0:s1].to(device)
            ns = val_noise_h[s0:s1].to(device)
            ch, cm = _pad_to_len(text_h[s0:s1], text_m[s0:s1], L_dense)
            ch, cm = ch.to(device, dtype=comp_dtype), cm.to(device)
            fb = _assemble_multiview_find_batch(ic, ch, cm, cat_embs, query_key_ids, obj_cat_ids, phase_bank, device, wrong_phase=wrong_phase)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                sc_t = sc_m = sc_g = None
                if (sc_scale != 0.0 or sf_scale != 0.0) and sc_slots is not None:
                    b_se, b_ri, b_fi, b_pi, b_sm = _gather_scene_bundle(vis_bundle, sc_slots[s0:s1])
                    sc_e = model.encode_scene_bundle(
                        b_se.to(device, dtype=comp_dtype),
                        b_ri.to(device),
                        b_fi.to(device),
                        b_pi.to(device),
                        b_sm.to(device),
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
        "human_find_on_bare": _eval_val_mse(ev_human_h, ev_human_m, True, False, 1.0, 0.0, 0.0, None),
        "human_find_on_fused_scene": _eval_val_mse(ev_human_h, ev_human_m, True, False, 1.0, 1.0, 1.0, ev_vis_slots),
        "human_find_on_wrong_doc": _eval_val_mse(ev_human_h, ev_human_m, True, False, 1.0, 1.0, 1.0, ev_vis_slots_wrong),
        "human_find_on_scene_no_bridge_fusion": _eval_val_mse(ev_human_h, ev_human_m, True, False, 1.0, 1.0, 0.0, ev_vis_slots),
        "scene_desc_main_find_on": _eval_val_mse(ev_scene_desc_h, ev_scene_desc_m, True, False, 1.0, 0.0, 0.0, None),
        "human_find_on_bridge_off": _eval_val_mse(ev_human_h, ev_human_m, True, False, 0.0, 0.0, 0.0, None),
        "human_find_off": _eval_val_mse(ev_human_h, ev_human_m, False, False, 1.0, 0.0, 0.0, None),
        "human_wrong_phase": _eval_val_mse(ev_human_h, ev_human_m, True, True, 1.0, 0.0, 0.0, None),
    }
    print(f"[C007 VAL MSE DIAGNOSTICS] {json.dumps(val_diag)}", flush=True)

    # 7. Sample 11-condition N=256 ablation (including wrong-document causal control + main-text Lucia doc) + full COCO-5k!
    print(f"\n[C007 EVAL] Sampling 11 conditions + wrong-doc & shifted controls ({n_ev} x {img_size}px, {ode_steps}-step Midpoint)...", flush=True)
    lat_shuf_cfg5 = _sample_ev_cond(ev_shuf_human_h, ev_shuf_human_m, cfg_scale=5.0, find_on=False, scene_src=None, scene_scale=0.0)
    lat_bare_cfg3 = _sample_ev_cond(ev_human_h, ev_human_m, cfg_scale=3.0, find_on=True, scene_src=None, scene_scale=0.0)
    lat_bare_cfg5 = _sample_ev_cond(ev_human_h, ev_human_m, cfg_scale=5.0, find_on=True, scene_src=None, scene_scale=0.0)
    lat_0bbox_cfg5 = _sample_ev_cond(ev_human_h, ev_human_m, cfg_scale=5.0, find_on=False, scene_src=None, scene_scale=0.0)
    lat_scene_main_cfg5 = _sample_ev_cond(ev_scene_desc_h, ev_scene_desc_m, cfg_scale=5.0, find_on=True, scene_src=None, scene_scale=0.0)
    lat_vis_fused_cfg5 = _sample_ev_cond(
        ev_human_h, ev_human_m, cfg_scale=5.0, find_on=True,
        scene_src=vis_bundle, scene_slots=ev_vis_slots, scene_scale=1.0, scene_fusion_scale=1.0,
    )
    lat_vis_wrong_doc_cfg5 = _sample_ev_cond(
        ev_human_h, ev_human_m, cfg_scale=5.0, find_on=True,
        scene_src=vis_bundle, scene_slots=ev_vis_slots_wrong, scene_scale=1.0, scene_fusion_scale=1.0,
    )
    lat_vis_nofuse_cfg5 = _sample_ev_cond(
        ev_human_h, ev_human_m, cfg_scale=5.0, find_on=True,
        scene_src=vis_bundle, scene_slots=ev_vis_slots, scene_scale=1.0, scene_fusion_scale=0.0,
    )
    lat_spec_find_cfg5 = _sample_ev_cond(
        ev_human_h, ev_human_m, cfg_scale=5.0, find_on=True,
        scene_src=spec_bundle, scene_slots=ev_spec_slots, scene_scale=1.0, scene_fusion_scale=1.0,
    )
    lat_spec_0bbox_cfg5 = _sample_ev_cond(
        ev_human_h, ev_human_m, cfg_scale=5.0, find_on=False,
        scene_src=spec_bundle, scene_slots=ev_spec_slots, scene_scale=1.0, scene_fusion_scale=1.0,
    )
    lat_wrong_cfg5 = _sample_ev_cond(ev_human_h, ev_human_m, cfg_scale=5.0, find_on=True, wrong_phase=True, scene_src=None, scene_scale=0.0)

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

    # 7b. Sample full COCO-5k (~4,952 prompts) latents for BOTH GT-box guided & pure 0-BBox T2I!
    coco5k_lats: Dict[str, torch.Tensor] = {}
    if not args.skip_coco5k:
        print(f"\n[C007 COCO-5k EVAL] Sampling FULL {actual_va:,} val prompts ({img_size}px, {ode_steps}-step Midpoint, CFG=5.0, B={coco5k_bs})...", flush=True)
        coco5k_lats["bare_cfg5"] = _sample_coco5k_latents(find_on=True, cfg_scale=5.0, batch_s=coco5k_bs)
        coco5k_lats["zero_bbox_cfg5"] = _sample_coco5k_latents(find_on=False, cfg_scale=5.0, batch_s=coco5k_bs)

    # Move DiT to CPU so VAE + Inception + CLIP + Detectors have the full GPU cleanly
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    vae = Flux2VAEWrapper(device=device)
    real_val_u8 = val_images_uint8[:n_ev]
    ev_human_caps = [primary_human_captions[int(i)] for i in ev_idx.tolist()]
    ev_own_scene_caps = [
        scene_captions_list[int(s)] if (int(s) >= 0 and int(s) < len(scene_captions_list)) else primary_human_captions[int(gi)]
        for gi, s in zip(ev_idx.tolist(), ev_vis_slots.tolist())
    ]
    ev_wrong_scene_caps = [ev_own_scene_caps[(i - 1) % n_ev] for i in range(n_ev)]
    all_val_human_caps = [primary_human_captions[int(i)] for i in val_indices.tolist()]

    def _dec(lat: torch.Tensor) -> torch.Tensor:
        return vae.decode_latents_uint8(lat.float(), batch_size=16)

    imgs_shuf = _dec(lat_shuf_cfg5)
    imgs = {
        "step0_c006": _dec(step0_lat),
        "bare_cfg3": _dec(lat_bare_cfg3),
        "bare_cfg5": _dec(lat_bare_cfg5),
        "zero_bbox_cfg5": _dec(lat_0bbox_cfg5),
        "scene_desc_main_cfg5": _dec(lat_scene_main_cfg5),
        "vis_fused_cfg5": _dec(lat_vis_fused_cfg5),
        "vis_wrong_doc_cfg5": _dec(lat_vis_wrong_doc_cfg5),
        "vis_nofuse_cfg5": _dec(lat_vis_nofuse_cfg5),
        "spec_find_cfg5": _dec(lat_spec_find_cfg5),
        "spec_0bbox_cfg5": _dec(lat_spec_0bbox_cfg5),
        "wrong_phase_cfg5": _dec(lat_wrong_cfg5),
    }

    from geofractal.router.prefab.agatha_v2.metrics import (
        ClipJudge,
        frechet_distance,
        gaussian_stats,
        inception_extractor,
        kernel_inception_distance,
    )

    inc = inception_extractor(device=str(device))
    def _ext(u8: torch.Tensor) -> torch.Tensor:
        return torch.cat([inc(u8[i : i + 32]).float().cpu() for i in range(0, u8.shape[0], 32)], dim=0)

    ev_val_local_idx = (ev_idx - actual_tr).long()
    f_real_ev = val_inception_features[ev_val_local_idx] if val_inception_features is not None else _ext(real_val_u8)
    mu_r_ev, sig_r_ev = gaussian_stats(f_real_ev)
    ksub_ev = min(120, n_ev)
    metrics_by_cond: Dict[str, Dict[str, Any]] = {}
    for k, im_u8 in imgs.items():
        f = _ext(im_u8)
        fid = round(float(frechet_distance(mu_r_ev, sig_r_ev, *gaussian_stats(f))), 3)
        kid = round(float(kernel_inception_distance(f_real_ev, f, subsets=50, subset_size=ksub_ev)["kid_mean"]), 5)
        metrics_by_cond[k] = {"fid": fid, "kid_mean": kid}

    judge = ClipJudge(device=str(device))
    for k, im_u8 in imgs.items():
        metrics_by_cond[k]["clip_score"] = round(float(judge.clip_score(im_u8, ev_human_caps)["mean"]), 3)
        metrics_by_cond[k]["caption_grounding"] = round(float(judge.paired_grounding(im_u8, imgs_shuf, real_val_u8)["mean"]), 4)
        print(f"  [METRIC:N={n_ev}:{k}] {metrics_by_cond[k]}", flush=True)

    # 7c. Better Lucia Scene Causal Control + Per-Box Object Detector + Crop CLIP + 17-Keypoint Pose Audit!
    ev_gt_boxes: List[List[Tuple[float, float, float, float]]] = []
    ev_gt_names: List[List[str]] = []
    for gi in ev_idx.tolist():
        cids = obj_cat_ids[int(gi)].tolist()
        bbs = bboxes_norm[int(gi)].tolist()
        r_b: List[Tuple[float, float, float, float]] = []
        r_n: List[str] = []
        for cid, bb in zip(cids, bbs):
            if int(cid) >= 0:
                r_b.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
                r_n.append(cat_names[int(cid)] if 0 <= int(cid) < len(cat_names) else "object")
        ev_gt_boxes.append(r_b)
        ev_gt_names.append(r_n)

    audit_conds = {
        "real_gt": real_val_u8,
        "step0_c006": imgs["step0_c006"],
        "bare_cfg5": imgs["bare_cfg5"],
        "zero_bbox_cfg5": imgs["zero_bbox_cfg5"],
        "scene_desc_main_cfg5": imgs["scene_desc_main_cfg5"],
        "vis_fused_cfg5": imgs["vis_fused_cfg5"],
        "vis_wrong_doc_cfg5": imgs["vis_wrong_doc_cfg5"],
        "spec_0bbox_cfg5": imgs["spec_0bbox_cfg5"],
        "wrong_phase_cfg5": imgs["wrong_phase_cfg5"],
    }
    print(f"\n[C007 LUCIA AUDIT] Running wrong-doc causal control + per-box detector/crop CLIP + 17-kpt pose audit on N={n_ev}...", flush=True)
    lucia_scene_audit = evaluate_lucia_scene_and_anatomy(
        audit_conds,
        human_captions=ev_human_caps,
        own_scene_captions=ev_own_scene_caps,
        wrong_scene_captions=ev_wrong_scene_caps,
        gt_boxes_norm_list=ev_gt_boxes,
        gt_cat_names_list=ev_gt_names,
        judge=judge,
        device=device,
        right_doc_key="vis_fused_cfg5",
        run_detectors=(not args.skip_detectors),
    )

    # Streaming full COCO-5k decode -> Inception + CLIP (chunked 64 images at a time -> <50 MB peak RAM!)
    eval_coco5k: Dict[str, Dict[str, Any]] = {}
    if coco5k_lats and val_inception_features is not None:
        mu_r_5k, sig_r_5k = gaussian_stats(val_inception_features)
        e_txt_5k = judge.embed_texts(all_val_human_caps)
        ksub_5k = min(1000, actual_va)
        for cond_name, lat_5k in coco5k_lats.items():
            t_5k0 = time.perf_counter()
            f_chunks: List[torch.Tensor] = []
            c_chunks: List[torch.Tensor] = []
            for s0 in range(0, actual_va, 64):
                s1 = min(actual_va, s0 + 64)
                u8_chunk = vae.decode_latents_uint8(lat_5k[s0:s1].float(), batch_size=16)
                f_chunks.append(_ext(u8_chunk))
                c_chunks.append(judge.embed_images(u8_chunk))
                del u8_chunk
            f_fake_5k = torch.cat(f_chunks, dim=0)
            e_img_5k = torch.cat(c_chunks, dim=0)
            fid_5k = round(float(frechet_distance(mu_r_5k, sig_r_5k, *gaussian_stats(f_fake_5k))), 3)
            kid_res = kernel_inception_distance(val_inception_features, f_fake_5k, subsets=100, subset_size=ksub_5k)
            clip_res = judge.clip_score_from_embeddings(e_img_5k, e_txt_5k)
            eval_coco5k[cond_name] = {
                "n_prompts": actual_va,
                "fid_5k": fid_5k,
                "kid_5k_mean": round(float(kid_res["kid_mean"]), 5),
                "kid_5k_std": round(float(kid_res["kid_std"]), 5),
                "kid_subset_size": int(kid_res["subset_size_used"]),
                "clip_5k_mean": round(float(clip_res["mean"]), 3),
                "clip_5k_se": round(float(clip_res["se"]), 4),
                "decode_score_sec": round(time.perf_counter() - t_5k0, 1),
            }
            print(f"  [COCO-5k METRIC:{cond_name}] {eval_coco5k[cond_name]}", flush=True)
        del coco5k_lats

    vae.unload()
    del inc, judge
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Save 4 crisp column-labeled 512px comparison grids (including Wrong-Doc Causal Control!)
    k_vis = min(6, n_ev)
    row_lbls = [f"Val #{i + 1}" for i in range(k_vis)]

    g1 = save_labeled_comparison_grid(
        None,
        out_dir / "c007_before_vs_after_real_captions.png",
        col_labels=[
            "Real COCO-512\n(Ground Truth)",
            "Step-0 C006\n(Template-Trained)",
            "C007 Human Cap\n+ GT Boxes (CFG=5)",
            "C007 Scene Main\n(GPT-6 Luna Doc)",
            "C007 Fused Scene\n(GPT-6 Luna Doc)",
        ],
        columns=[real_val_u8[:k_vis], imgs["step0_c006"][:k_vis], imgs["bare_cfg5"][:k_vis], imgs["scene_desc_main_cfg5"][:k_vis], imgs["vis_fused_cfg5"][:k_vis]],
        row_labels=row_lbls,
        title="C007: All-92.6k Real Captions + 58.5k GPT-6 Luna Teacher Scene Docs vs Step-0 C006 (512x512)",
    )
    g2 = save_labeled_comparison_grid(
        None,
        out_dir / "c007_wrong_doc_causal_control.png",
        col_labels=[
            "Real COCO-512\n(Ground Truth)",
            "C007 Human+GT\n(No Scene Doc)",
            "C007 RIGHT Doc\n(GPT-6 Luna Doc)",
            "C007 WRONG Doc\n(Photo i-1 Doc)",
            "Bridge Fusion OFF\n(Sidecar Only)",
        ],
        columns=[real_val_u8[:k_vis], imgs["bare_cfg5"][:k_vis], imgs["vis_fused_cfg5"][:k_vis], imgs["vis_wrong_doc_cfg5"][:k_vis], imgs["vis_nofuse_cfg5"][:k_vis]],
        row_labels=row_lbls,
        title="C007: Scene Wrong-Document Causal Control & Fused Bridge Ablation (512x512, CFG=5.0)",
    )
    g3 = save_labeled_comparison_grid(
        None,
        out_dir / "c007_fused_bridge_and_spec_t2i.png",
        col_labels=[
            "Real COCO-512\n(Ground Truth)",
            "Fused Bridge ON\n(GPT-6 Luna Doc)",
            "Scene Main Text\n(Describing Doc)",
            "SPEC_T2I + GT Box\n(Lucia 2B, 0 Img)",
            "SPEC_T2I 0-BBox\n(Lucia 2B, 0 Box)",
        ],
        columns=[real_val_u8[:k_vis], imgs["vis_fused_cfg5"][:k_vis], imgs["scene_desc_main_cfg5"][:k_vis], imgs["spec_find_cfg5"][:k_vis], imgs["spec_0bbox_cfg5"][:k_vis]],
        row_labels=row_lbls,
        title="C007: GPT-6 Luna Scene Conditioning & Lucia 2B Picture-Free SPEC_T2I (512x512, CFG=5.0)",
    )
    g4 = save_labeled_comparison_grid(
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
        "campaign": "C007_all92k_recaptioned_coco512_fused_bridge",
        "scene_source": args.scene_source,
        "recaptioned_repo": args.recaptioned_repo if args.scene_source == "recaptioned" else None,
        "smoke": bool(args.smoke),
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "base_repo": args.base_repo,
        "hf_repo": args.hf_repo,
        "dataset_hf_repo": args.dataset_hf_repo,
        "banked_dataset_url": data.get("banked_dataset_url"),
        "encoder_key": args.encoder_key,
        "image_size": img_size,
        "grid_size": grid,
        "n_train": actual_tr,
        "n_val": actual_va,
        "n_scene_train": n_scene_tr,
        "n_scene_val": n_scene_va,
        "eval_slice_n": n_ev,
        "spec_n_train": n_spec_tr,
        "lucia_depth": args.lucia_depth,
        "lucia_well_formed_rate": data["lucia_well_formed_rate"],
        "steps": steps,
        "batch_size": bs_train,
        "total_image_views": steps * bs_train,
        "lr_trunk": args.lr_trunk,
        "lr_bridge_scene": args.lr_bridge_scene,
        "flow_shift": args.flow_shift,
        "grad_weight": args.grad_weight,
        "find_train_prob": args.find_train_prob,
        "grad_ckpt": bool(model.gradient_checkpointing),
        "compile": bool(use_compile),
        "target_b_probe": target_b_probe,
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
        "lucia_scene_audit": lucia_scene_audit,
        "eval_coco5k": eval_coco5k,
        "eval": {
            "fid_cfg3": metrics_by_cond["bare_cfg5"]["fid"],
            "kid_cfg3": metrics_by_cond["bare_cfg5"]["kid_mean"],
            "clip_cfg3": metrics_by_cond["bare_cfg5"]["clip_score"],
            "grounding_cfg3": metrics_by_cond["bare_cfg5"]["caption_grounding"],
            "fid_scene_off": metrics_by_cond["bare_cfg5"]["fid"],
            "kid_scene_off": metrics_by_cond["bare_cfg5"]["kid_mean"],
            "clip_scene_off": metrics_by_cond["bare_cfg5"]["clip_score"],
            "grounding_scene_off": metrics_by_cond["bare_cfg5"]["caption_grounding"],
            "fid_vision_on": metrics_by_cond["vis_fused_cfg5"]["fid"],
            "kid_vision_on": metrics_by_cond["vis_fused_cfg5"]["kid_mean"],
            "clip_vision_on": metrics_by_cond["vis_fused_cfg5"]["clip_score"],
            "grounding_vision_on": metrics_by_cond["vis_fused_cfg5"]["caption_grounding"],
            "fid_wrong_doc": metrics_by_cond["vis_wrong_doc_cfg5"]["fid"],
            "kid_wrong_doc": metrics_by_cond["vis_wrong_doc_cfg5"]["kid_mean"],
            "clip_wrong_doc": metrics_by_cond["vis_wrong_doc_cfg5"]["clip_score"],
            "grounding_wrong_doc": metrics_by_cond["vis_wrong_doc_cfg5"]["caption_grounding"],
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
        "images": [g1, g2, g3, g4, vae_chart_path],
        "helped_jsonl": str(data["jsonl_path"]),
    }

    # 8. Export zero-peft HF AutoModel bundle
    hf_dir = out_dir / "hf_export"
    export_hf_automodel(
        model,
        hf_dir,
        grid_size=grid,
        patch_side=2,
        active_objects=8,
        receipt=receipt,
        repo_id=args.hf_repo,
        image_files=[g1, g2, g3, g4, vae_chart_path],
        vae_id=FLUX2_VAE_ID,
        text_encoder_id=base_meta["text_encoder_id"],
        lora_adapter_id=base_meta["lora_adapter_id"],
        latent_channels=32,
        latent_patch_size=2,
        latent_mean=new_mean_128.tolist(),
        latent_std=new_std_128.tolist(),
        track_name=f"coco{img_size}",
    )
    ds_dir = Path(data["dataset_bundle_dir"])
    receipt["hf_bundle_dir"] = str(hf_dir)
    receipt["dataset_bundle_dir"] = str(ds_dir)
    receipt_txt = json.dumps(receipt, indent=2)
    (out_dir / "c007_receipt.json").write_text(receipt_txt, encoding="utf-8")
    (out_dir / "receipt.json").write_text(receipt_txt, encoding="utf-8")
    print(f"[C007 EXPORT] Ready -> {hf_dir} & {ds_dir}", flush=True)

    if args.push_hf and not args.smoke:
        upload_hf_automodel(hf_dir, args.hf_repo)
        if args.dataset_hf_repo and (not data.get("banked_dataset_url")) and ds_dir.exists():
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(args.dataset_hf_repo, repo_type="dataset", exist_ok=True)
            api.upload_folder(folder_path=str(ds_dir), repo_id=args.dataset_hf_repo, repo_type="dataset")
        print(f"[C007 PUSHED] Model={args.hf_repo} | Dataset={args.dataset_hf_repo}", flush=True)

    print(f"\n[C007 DONE] Total wall time: {receipt['total_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
