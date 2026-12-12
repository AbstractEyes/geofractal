#!/usr/bin/env python3
"""
C006 — UnifiedFlowDiT-Base 256 -> 512 FLUX.2 VAE-Capacity Warm-Start Boost
==========================================================================

Warm-starts directly from our trained 206.7M/255.5M C005 flagship checkpoint
(`AbstractPhil/unified-flow-dit-base-coco256-lucia-2b`) and closes four concrete gaps
limiting visual detail and FLUX.2 32-channel VAE utilization:

  1. 4x Spatial VAE Capacity (256x256 -> 512x512): 64x64x32 FLUX.2 latents -> 32x32 = 1,024
     tokens using FlashAttention-2 bf16 QK-normed SDPA (`fast_sdpa=True`) + activation checkpointing,
     filtering COCO for high-resolution sources (`min_side >= 420`).
  2. Native 128-Channel Patch Standardization + Exact Step-0 Affine Folding: inspects FLUX.2's
     built-in `vae.bn` vs empirical 128-channel (32x2x2) stats and analytically folds the exact
     affine basis change into `patch_in` / `patch_out` so warm-start starts with zero shock.
  3. Resolution-Shifted Rectified Flow (`flow_shift=2.5`) + 2D Latent Spatial-Gradient Loss
     (`grad_weight=0.15`): shifts training & ODE sampling onto high-noise global structure while
     supervising 2D latent finite differences (dx, dy) to populate FLUX.2's high-frequency channels.
  4. Zero-Born T5-Free `AnimaCondBridge` (Lucia/Qwen3.5-native bidirectional refiner + dedicated
     token-0 attention-sink guard, exact 0.0 at birth & 0.0 toggle-off) + 2x larger Phase-2
     `Lucia 2B` SceneDoc refit (`2,048` train docs, 50/50 FIND_ON/OFF, 35% spec_full).

Logs an honest Step-0 BEFORE vs AFTER FLUX.2 32-channel utilization audit (`per_ch_var_ratio`,
`latent_erank`, `spatial_hf_energy_ratio`, dead/overshot channel counts) alongside FID/KID/CLIP/
grounding and publishes an Apache-2.0 HF AutoModel (`AbstractPhil/unified-flow-dit-base-coco512-lucia-2b`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from geofractal.model.unified_flow_dit.flow_dit import PostHocEMA, UnifiedFlowDiT, UnifiedFlowDiTConfig
from geofractal.model.unified_flow_dit.hf_export import export_hf_automodel, upload_hf_automodel
from geofractal.model.unified_flow_dit.kl_specialist import make_scoped_adamw
from geofractal.model.unified_flow_dit.lucia_scene import (
    LuciaSceneDocumentEncoderConfig,
    LuciaVisionDocumentExtractor,
)
from geofractal.model.unified_flow_dit.real_image_pipeline import (
    ENCODER_SPECS,
    FLUX2_VAE_ID,
    Flux2VAEWrapper,
    _assemble_coco_find_batch,
    build_coco256_latent_cache,
    build_text_cache,
    compute_vae_utilization_metrics,
    patchify_latents,
    save_image_grid,
    save_labeled_comparison_grid,
    unpatchify_latents,
)
from geofractal.model.unified_flow_dit.rotary_find import PhaseKeyBank


def _cosine_lr(step: int, total: int, base_lr: float, min_ratio: float = 0.1) -> float:
    warm = min(500, max(10, total // 20))
    if step < warm:
        return base_lr * float(step + 1) / float(warm)
    p = float(step - warm) / float(max(1, total - warm))
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p)))


def _expand_32_to_128(vec32: torch.Tensor) -> torch.Tensor:
    """Expand per-channel [32] stats into [128] matching patchify_latents(C=32, p=2) ordering (c, py, px)."""
    return vec32.float().view(32, 1, 1).expand(32, 2, 2).reshape(128)


def _fold_patch_affine(
    model: UnifiedFlowDiT,
    old_mean_128: torch.Tensor,
    old_std_128: torch.Tensor,
    new_mean_128: torch.Tensor,
    new_std_128: torch.Tensor,
) -> float:
    """Analytically fold (old_mean, old_std) -> (new_mean, new_std) into patch_in/patch_out.

    Let x_old = (p - mu_old)/sig_old and x_new = (p - mu_new)/sig_new.
    Then x_old = a * x_new + b with a = sig_new/sig_old, b = (mu_new - mu_old)/sig_old.
    Folding into patch_in gives bit-exact representation parity at step 0; scaling patch_out
    by 1/a keeps velocity magnitude aligned in the new standardized basis.
    """
    device = model.patch_in.weight.device
    dtype = model.patch_in.weight.dtype
    mu_o = old_mean_128.to(device=device, dtype=torch.float64)
    sd_o = old_std_128.to(device=device, dtype=torch.float64).clamp_min(1e-6)
    mu_n = new_mean_128.to(device=device, dtype=torch.float64)
    sd_n = new_std_128.to(device=device, dtype=torch.float64).clamp_min(1e-6)

    a = sd_n / sd_o
    b = (mu_n - mu_o) / sd_o

    # Verify parity before/after on a random raw patch
    with torch.no_grad():
        probe_raw = torch.randn((2, 4, 128), device=device, dtype=torch.float64)
        x_old = ((probe_raw - mu_o) / sd_o).to(dtype)
        y_old = model.patch_in(x_old).double()

        W_in = model.patch_in.weight.data.double()
        b_in = model.patch_in.bias.data.double()
        model.patch_in.bias.data.copy_((b_in + W_in @ b).to(dtype))
        model.patch_in.weight.data.copy_((W_in * a[None, :]).to(dtype))

        x_new = ((probe_raw - mu_n) / sd_n).to(dtype)
        y_new = model.patch_in(x_new).double()
        parity_err = float((y_new - y_old).abs().max().item())

        inv_a = 1.0 / a
        model.patch_out.weight.data.copy_((model.patch_out.weight.data.double() * inv_a[:, None]).to(dtype))
        model.patch_out.bias.data.copy_((model.patch_out.bias.data.double() * inv_a).to(dtype))
    return parity_err


def _inspect_flux2_bn(vae_wrapper: Flux2VAEWrapper, sample_raw_tokens: torch.Tensor) -> Dict[str, Any]:
    """Audit AutoencoderKLFlux2's built-in 128-channel bn stats against empirical 512px patches."""
    bn = getattr(vae_wrapper.vae, "bn", None)
    if bn is None or not hasattr(bn, "running_mean") or not hasattr(bn, "running_var"):
        return {"has_bn": False}
    bm = bn.running_mean.detach().cpu().float()
    bv = bn.running_var.detach().cpu().float()
    eps = float(getattr(bn, "eps", 1e-4))
    bs = (bv + eps).sqrt()
    if bm.numel() != 128:
        return {"has_bn": True, "num_features": int(bm.numel())}
    # Check alignment with our patchify_latents [N, T, 128] ordering (c, py, px)
    z_norm = (sample_raw_tokens.float() - bm[None, None, :]) / bs[None, None, :]
    return {
        "has_bn": True,
        "num_features": 128,
        "bn_mean_min_max": [round(float(bm.min()), 4), round(float(bm.max()), 4)],
        "bn_std_min_max": [round(float(bs.min()), 4), round(float(bs.max()), 4)],
        "empirical_after_bn_mean_abs_avg": round(float(z_norm.mean(dim=(0, 1)).abs().mean().item()), 4),
        "empirical_after_bn_std_avg": round(float(z_norm.std(dim=(0, 1)).mean().item()), 4),
    }


def _save_vae_utilization_chart(
    before_u: Dict[str, Any],
    after_u: Dict[str, Any],
    after_scene_u: Optional[Dict[str, Any]],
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
    ax1.bar(chs - w / 2, r_bef, width=w, color="#f97316", alpha=0.85, label=f"Step-0 C005 ZS-512 (mean={before_u['per_ch_var_ratio_mean']:.2f}, dead={before_u['dead_channels_lt_070']}, over={before_u['overshot_channels_gt_130']})")
    ax1.bar(chs + w / 2, r_aft, width=w, color="#22c55e", alpha=0.90, label=f"C006 512px Trained (mean={after_u['per_ch_var_ratio_mean']:.2f}, dead={after_u['dead_channels_lt_070']}, over={after_u['overshot_channels_gt_130']})")
    ax1.axhline(1.0, color="#e2e8f0", linestyle="--", linewidth=1.2, label="Real FLUX.2 Target (1.00)")
    ax1.axhspan(0.70, 1.30, color="#38bdf8", alpha=0.08)
    ax1.set_title("Column 1: FLUX.2 32-Channel Variance Utilization (var_gen / var_real)", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("FLUX.2 VAE Latent Channel (0..31)", color="#cbd5e1", fontsize=10)
    ax1.set_ylabel("Variance Ratio (1.0 = Exact Match)", color="#cbd5e1", fontsize=10)
    ax1.set_xticks(chs[::2])
    ax1.set_ylim(0.0, max(2.0, float(max(r_bef.max(), r_aft.max())) * 1.12))
    ax1.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", color="#334155", linestyle=":", alpha=0.6)

    # Column 2: Summary utilization bars (Effective Rank ratio & High-Freq Spatial Energy ratio)
    labels = ["Effective Rank\n(gen / real)", "Spatial HF Energy\n(dx²+dy² gen/real)", "Channel Log-Err\n(lower is better)"]
    er_real = max(float(after_u["latent_erank_real"]), 1e-6)
    vals_b = [before_u["latent_erank_gen"] / er_real, before_u["spatial_hf_energy_ratio"], before_u["per_ch_log_ratio_mae"]]
    vals_a = [after_u["latent_erank_gen"] / er_real, after_u["spatial_hf_energy_ratio"], after_u["per_ch_log_ratio_mae"]]
    x2 = np.arange(len(labels))
    ax2.bar(x2 - 0.19, vals_b, width=0.35, color="#f97316", alpha=0.85, label="Step-0 C005 ZS-512")
    ax2.bar(x2 + 0.19, vals_a, width=0.35, color="#22c55e", alpha=0.90, label="C006 512px Trained")
    if after_scene_u is not None:
        vals_s = [after_scene_u["latent_erank_gen"] / er_real, after_scene_u["spatial_hf_energy_ratio"], after_scene_u["per_ch_log_ratio_mae"]]
        ax2.plot(x2, vals_s, "o--", color="#38bdf8", linewidth=1.8, markersize=6, label="C006 + SceneDoc")
    ax2.axhline(1.0, color="#e2e8f0", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_title("Column 2: Spectrum & High-Freq Audit", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, color="#dbe4f0", fontsize=8.5)
    ax2.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5, loc="upper right")
    ax2.grid(axis="y", color="#334155", linestyle=":", alpha=0.6)

    fig.suptitle("C006 FLUX.2 32-Channel VAE Capacity Utilization Audit (Before vs After 256 -> 512 Warm-Start)", color="#ffffff", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out_path)


def _load_warm_start_base(base_repo: str, flow_shift: float, fast_sdpa: bool, device: torch.device) -> Tuple[UnifiedFlowDiT, Dict[str, Any], torch.Tensor, torch.Tensor]:
    """Load C005 HF AutoModel cleanly into a live UnifiedFlowDiT configured for 512px warm-start."""
    from transformers import AutoModel

    print(f"[C006 WARM-START] Loading pretrained C005 flagship from {base_repo}...", flush=True)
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
    missing, unexpected = model.load_state_dict(hf_m.model.state_dict(), strict=True)
    assert not missing and not unexpected, f"Warm-start load mismatch: missing={missing}, unexpected={unexpected}"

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-repo", type=str, default="AbstractPhil/unified-flow-dit-base-coco256-lucia-2b")
    parser.add_argument("--encoder-key", type=str, default="lucia_2b_v12")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--min-side", type=int, default=420)
    parser.add_argument("--n-train", type=int, default=24000)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--flow-shift", type=float, default=2.5)
    parser.add_argument("--grad-weight", type=float, default=0.15)
    parser.add_argument("--find-train-prob", type=float, default=0.85)
    parser.add_argument("--bridge-layers", type=int, default=2)
    parser.add_argument("--bridge-dim", type=int, default=768)
    parser.add_argument("--scene-n-train", type=int, default=2048)
    parser.add_argument("--scene-steps", type=int, default=4000)
    parser.add_argument("--scene-batch-size", type=int, default=16)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--ode-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cache-dir", type=str, default="/content/cache/c006_coco512")
    parser.add_argument("--out-dir", type=str, default="/content/runs/c006_coco512")
    parser.add_argument("--hf-repo", type=str, default="AbstractPhil/unified-flow-dit-base-coco512-lucia-2b")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    img_size = int(args.image_size)
    grid = img_size // 16  # 32 for 512px
    n_tok = grid * grid    # 1024 for 512px

    n_train = 64 if args.smoke else args.n_train
    n_val = 24 if args.smoke else args.n_val
    steps = 25 if args.smoke else args.steps
    scene_n_train = 24 if args.smoke else args.scene_n_train
    scene_steps = 20 if args.smoke else args.scene_steps
    eval_samples = 16 if args.smoke else args.eval_samples
    ode_steps = 8 if args.smoke else args.ode_steps
    bs_train = min(8, args.batch_size) if args.smoke else args.batch_size
    bs_scene = min(8, args.scene_batch_size) if args.smoke else args.scene_batch_size

    # 1. Build high-res 512x512 FLUX.2 VAE + BBox cache and Lucia 2B text cache
    lat_path = build_coco256_latent_cache(
        cache_dir,
        n_train=n_train,
        n_val=n_val,
        max_objects=8,
        grid_size=grid,
        device=device,
        image_size=img_size,
        min_side=args.min_side,
    )
    lat_data = torch.load(lat_path, map_location="cpu", weights_only=False)
    txt_path = build_text_cache(cache_dir, lat_data, args.encoder_key, max_len=64, device=device)
    txt_data = torch.load(txt_path, map_location="cpu", weights_only=False)

    actual_tr = int(lat_data["n_train"])
    actual_va = int(lat_data["n_val"])
    K_obj = int(lat_data["max_objects"])
    new_mean_128 = lat_data["patch_mean_128"].float()
    new_std_128 = lat_data["patch_std_128"].float().clamp_min(1e-5)

    # Chunked 128-channel sub-patch normalization & immediate release of raw latents
    raw_lat = lat_data.pop("latents")
    val_raw_latents = raw_lat[actual_tr : actual_tr + actual_va].clone()
    sc_tr_latents = raw_lat[: min(scene_n_train, actual_tr)].clone()

    # Audit FLUX.2's built-in 128ch BatchNorm stats on real 512px patches
    vae_diag = Flux2VAEWrapper(device=device)
    bn_diag = _inspect_flux2_bn(vae_diag, patchify_latents(val_raw_latents[: min(32, actual_va)].float(), patch_size=2))
    vae_diag.unload()
    print(f"[C006 FLUX.2 BN DIAGNOSTIC] {json.dumps(bn_diag)}", flush=True)

    tok_chunks = []
    m_v = new_mean_128.view(1, 1, 128)
    s_v = new_std_128.view(1, 1, 128)
    for s0 in range(0, raw_lat.shape[0], 1024):
        psl = patchify_latents(raw_lat[s0 : s0 + 1024].float(), patch_size=2)
        tok_chunks.append(((psl - m_v) / s_v).to(torch.float16))
    all_tokens = torch.cat(tok_chunks, dim=0)
    del raw_lat, tok_chunks
    gc.collect()

    text_states = txt_data["states"]
    text_mask = txt_data["mask"]
    cat_embs = txt_data["cat_embs"]
    cond_dim = int(text_states.shape[-1])
    null_h = txt_data["null_states"].float().to(device)
    null_m = txt_data["null_mask"].bool().to(device)
    null_h_full = torch.cat((null_h, torch.zeros((K_obj, cond_dim), device=device)), dim=0)
    null_m_full = torch.cat((null_m, torch.zeros((K_obj,), dtype=torch.bool, device=device)), dim=0)

    # 2. Warm-start from C005 flagship + exact affine fold into 128ch patch standardization + zero-born AnimaCondBridge
    model, base_meta, old_mean_128, old_std_128 = _load_warm_start_base(
        args.base_repo, flow_shift=args.flow_shift, fast_sdpa=True, device=device
    )
    affine_fold_err = _fold_patch_affine(model, old_mean_128, old_std_128, new_mean_128, new_std_128)
    print(f"[C006 AFFINE FOLD] 32ch -> 128ch patch standardization folded | step-0 patch_in max_err={affine_fold_err:.2e}", flush=True)
    assert affine_fold_err < 1e-3, f"Affine fold parity failed: {affine_fold_err}"

    val_indices = torch.arange(actual_tr, actual_tr + actual_va)
    n_ev = min(eval_samples, actual_va)
    ev_idx = val_indices[:n_ev]
    shuf_idx = val_indices[torch.roll(torch.arange(n_ev), shifts=1)]
    s_noise = torch.randn((n_ev, n_tok, 128), generator=torch.Generator().manual_seed(2026512), dtype=torch.float32)
    phase_bank = PhaseKeyBank(num_keys=32, pairs=16, mode="random", seed=20261211)

    @torch.no_grad()
    def _sample(
        idx_sub: torch.Tensor,
        noise_sub: torch.Tensor,
        cfg_scale: float = 3.0,
        find_enabled: bool = True,
        wrong_phase: bool = False,
        scene_bundle: Optional[Dict[str, torch.Tensor]] = None,
        flow_shift_override: Optional[float] = None,
        cond_bridge_scale: Optional[float] = None,
    ) -> torch.Tensor:
        outs = []
        sb = 8 if img_size >= 512 else 32
        for s0 in range(0, idx_sub.shape[0], sb):
            s1 = min(idx_sub.shape[0], s0 + sb)
            ic = idx_sub[s0:s1]
            b = ic.shape[0]
            ns = noise_sub[s0:s1].to(device)
            if find_enabled:
                fb = _assemble_coco_find_batch(
                    ic, text_states, text_mask, cat_embs,
                    lat_data["query_key_ids"], lat_data["obj_cat_ids"], phase_bank, device,
                    wrong_phase=wrong_phase,
                )
                c, m = fb["cond"], fb["cond_mask"]
                uh, um = null_h_full[None].expand(b, -1, -1), null_m_full[None].expand(b, -1)
                q_ph, k_ph, q_bm, k_bm = fb["query_phases"], fb["key_phases"], fb["query_bound_mask"], fb["key_bound_mask"]
            else:
                c, m = text_states[ic].to(device, dtype=torch.float32), text_mask[ic].to(device)
                uh, um = null_h[None].expand(b, -1, -1), null_m[None].expand(b, -1)
                q_ph = k_ph = q_bm = k_bm = None

            sc_tok = sc_msk = sc_glb = None
            if scene_bundle is not None:
                sc = model.encode_scene_bundle(
                    scene_bundle["section_embs"][s0:s1].to(device, dtype=torch.float32),
                    scene_bundle["role_ids"][s0:s1].to(device), scene_bundle["facet_ids"][s0:s1].to(device),
                    scene_bundle["prov_ids"][s0:s1].to(device), scene_bundle["valid_mask"][s0:s1].to(device),
                )
                sc_tok, sc_msk, sc_glb = sc.scene_tokens, sc.scene_mask, sc.scene_global

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                tok = model.cfg_sample(
                    ns, grid, grid, steps=ode_steps, method="midpoint", cfg_scale=cfg_scale,
                    cond=c, uncond=uh, cond_valid_mask=m, uncond_valid_mask=um,
                    query_phases=q_ph, key_phases=k_ph, query_bound_mask=q_bm, key_bound_mask=k_bm,
                    find_enabled=find_enabled,
                    scene_cond=sc_tok, scene_valid_mask=sc_msk, scene_global=sc_glb,
                    scene_scale=1.0 if scene_bundle is not None else 0.0,
                    flow_shift=flow_shift_override,
                    cond_bridge_scale=cond_bridge_scale,
                )
            outs.append(tok.float().cpu())
        return torch.cat(outs, dim=0)

    def _tokens_to_raw_latents(toks: torch.Tensor) -> torch.Tensor:
        unnorm = toks.float() * new_std_128.view(1, 1, 128) + new_mean_128.view(1, 1, 128)
        return unpatchify_latents(unnorm, grid_size=grid, channels=32, patch_size=2)

    # 3. STEP-0 DIAGNOSTIC BEFORE TRAINING (Zero-Shot C005 256 -> 512 Extrapolation & VAE Utilization Audit)
    model.eval()
    print(f"\n[C006 STEP-0 BEFORE AUDIT] Evaluating warm-started C005 zero-shot at {img_size}x{img_size} (N={n_ev})...", flush=True)
    tok_step0 = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=True, flow_shift_override=1.0)
    lat_step0 = _tokens_to_raw_latents(tok_step0)
    vae_util_before = compute_vae_utilization_metrics(val_raw_latents[:n_ev], lat_step0)
    print(
        f"[C006 BEFORE VAE AUDIT] var_ratio_mean={vae_util_before['per_ch_var_ratio_mean']} "
        f"dead(<0.7)={vae_util_before['dead_channels_lt_070']} over(>1.3)={vae_util_before['overshot_channels_gt_130']} "
        f"erank={vae_util_before['latent_erank_gen']}/{vae_util_before['latent_erank_real']} "
        f"hf_ratio={vae_util_before['spatial_hf_energy_ratio']}",
        flush=True,
    )

    # Attach zero-born T5-free AnimaCondBridge (Lucia/Qwen3.5-native + token-0 sink guard) and verify exact 0.0 birth!
    with torch.no_grad():
        px = all_tokens[ev_idx[:4]].to(device, dtype=torch.float32)
        pt = torch.full((px.shape[0],), 0.5, device=device)
        pc = text_states[ev_idx[:4]].to(device, dtype=torch.float32)
        pm = text_mask[ev_idx[:4]].to(device)
        vb_before_cb, _ = model(px, pt, grid, grid, cond=pc, cond_valid_mask=pm, find_enabled=False, scene_scale=0.0)
    model.attach_cond_bridge(bridge_dim=args.bridge_dim, num_layers=args.bridge_layers, num_heads=model.config.num_heads)
    n_bridge_params = sum(p.numel() for p in model.cond_bridge.parameters())
    with torch.no_grad():
        vb_born_cb, _ = model(px, pt, grid, grid, cond=pc, cond_valid_mask=pm, find_enabled=False, scene_scale=0.0, cond_bridge_scale=1.0)
        cb_zb_err = float((vb_born_cb - vb_before_cb).abs().max().item())
        assert cb_zb_err == 0.0, f"AnimaCondBridge zero-birth violated: {cb_zb_err}"
    print(f"[C006 ANIMA BRIDGE] Attached T5-free AnimaCondBridge ({n_bridge_params/1e6:.2f}M params) | zero_birth_max_err={cb_zb_err}", flush=True)

    # 4. PHASE 1: WARM-START 512x512 TRUNK + ANIMA BRIDGE CO-TRAINING
    # Freeze SceneDoc during Phase 1 so trunk + bridge learn crisp 512x512 VAE capacity cleanly
    for p in model.parameters():
        p.requires_grad_(True)
    if model.scene_encoder is not None:
        for p in model.scene_encoder.parameters():
            p.requires_grad_(False)
    for p in model.scene_conditioners.parameters():
        p.requires_grad_(False)

    n_p1_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.gradient_checkpointing = True
    phema = PostHocEMA(model, gammas=(4.0, 8.0, 16.0))
    opt = make_scoped_adamw(model, lr=args.lr, wd_matrix=0.1)

    print(
        f"\n[C006 PHASE 1] Warm-starting {n_p1_params/1e6:.2f}M (trunk+AnimaBridge) at {img_size}x{img_size} "
        f"({grid}x{grid}={n_tok} tok) on {actual_tr:,} high-res COCO photos for {steps:,} steps @ B={bs_train} "
        f"(flow_shift={args.flow_shift}, grad_w={args.grad_weight}, fast_sdpa=True, ckpt=True)...",
        flush=True,
    )
    gen = torch.Generator().manual_seed(6000 + args.seed)
    t_tr0 = time.perf_counter()
    losses: List[float] = []
    grad_losses: List[float] = []
    model.train()
    for step in range(steps):
        lr_c = _cosine_lr(step, steps, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_c
        idx = torch.randint(0, actual_tr, (min(bs_train, actual_tr),), generator=gen)
        B_cur = idx.shape[0]
        x0 = all_tokens[idx].to(device, dtype=torch.float32, non_blocking=True)
        drop = (torch.rand((B_cur,), generator=gen) < 0.10).to(device)
        use_find = float(torch.rand((), generator=gen).item()) < float(args.find_train_prob)

        if use_find:
            fb = _assemble_coco_find_batch(
                idx, text_states, text_mask, cat_embs,
                lat_data["query_key_ids"], lat_data["obj_cat_ids"], phase_bank, device,
            )
            cond = torch.where(drop[:, None, None], null_h_full[None].expand(B_cur, -1, -1), fb["cond"])
            cmask = torch.where(drop[:, None], null_m_full[None].expand(B_cur, -1), fb["cond_mask"])
            q_bm = fb["query_bound_mask"] & (~drop[:, None])
            k_bm = fb["key_bound_mask"] & (~drop[:, None])
            q_ph, k_ph = fb["query_phases"], fb["key_phases"]
        else:
            cond = torch.where(drop[:, None, None], null_h[None].expand(B_cur, -1, -1), text_states[idx].to(device, dtype=torch.float32, non_blocking=True))
            cmask = torch.where(drop[:, None], null_m[None].expand(B_cur, -1), text_mask[idx].to(device, non_blocking=True))
            q_ph = k_ph = q_bm = k_bm = None

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model.rectified_flow_loss(
                x0, grid, grid, cond=cond, cond_valid_mask=cmask,
                query_phases=q_ph, key_phases=k_ph,
                query_bound_mask=q_bm, key_bound_mask=k_bm,
                x0_weight=0.1, find_enabled=use_find, t_sampling="logit_normal",
                scene_scale=0.0, flow_shift=args.flow_shift,
                grad_weight=args.grad_weight, patch_size=2,
            )
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        phema.update(model)

        losses.append(float(loss.item()))
        grad_losses.append(float(out["grad_loss"].item()))
        if (step + 1) % max(1000, steps // 12) == 0 or step == 0 or (step + 1) == steps:
            el = time.perf_counter() - t_tr0
            print(
                f"  step {step+1:5d}/{steps} | loss={np.mean(losses[-100:]):.4f} | v={float(out['v_loss'].item()):.4f} "
                f"| grad={np.mean(grad_losses[-100:]):.4f} | {(step+1)/max(el,1e-6):.2f} st/s | {el/60.0:.1f} min",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = round(time.perf_counter() - t_tr0, 1)

    # Bake pHEMA g=8 permanently into Phase 1 trunk + bridge (leaving SceneDoc untouched!)
    with torch.no_grad():
        sd = model.state_dict()
        for k, sh in phema.shadows[8.0].items():
            if not k.startswith("scene_encoder.") and not k.startswith("scene_conditioners."):
                sd[k].copy_(sh.to(sd[k].dtype))
    del phema, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.gradient_checkpointing = False
    model.eval()
    torch.save(model.state_dict(), out_dir / "c006_trunk_512_phema.pt")

    # Verify AnimaCondBridge live delta & exact 0.0 toggle-off parity
    with torch.no_grad():
        vb_on_cb, _ = model(px, pt, grid, grid, cond=pc, cond_valid_mask=pm, find_enabled=False, scene_scale=0.0, cond_bridge_scale=1.0)
        vb_off_cb, _ = model(px, pt, grid, grid, cond=pc, cond_valid_mask=pm, find_enabled=False, scene_scale=0.0, cond_bridge_scale=0.0)
        cb_active_delta = float((vb_on_cb - vb_off_cb).abs().max().item())
    print(f"[C006 ANIMA BRIDGE POST-TRAIN] active_delta_max={cb_active_delta:.4f}", flush=True)

    # 5. PHASE 1 VALIDATION MSE (FIND_ON vs FIND_OFF vs WRONG_PHASE vs BRIDGE_OFF)
    ev_gen = torch.Generator().manual_seed(7777)
    val_noise_all = torch.randn((actual_va, n_tok, 128), generator=ev_gen, dtype=torch.float32)
    val_t_all = torch.rand((actual_va,), generator=ev_gen, dtype=torch.float32).clamp(0.02, 0.98)

    @torch.no_grad()
    def _eval_val_mse(find_enabled: bool, wrong_phase: bool = False, cb_scale: float = 1.0) -> float:
        mses = []
        for s0 in range(0, min(actual_va, 256), 16):
            s1 = min(min(actual_va, 256), s0 + 16)
            idx = val_indices[s0:s1]
            x0 = all_tokens[idx].to(device, dtype=torch.float32)
            ns, ts = val_noise_all[s0:s1].to(device), val_t_all[s0:s1].to(device)
            fb = _assemble_coco_find_batch(
                idx, text_states, text_mask, cat_embs,
                lat_data["query_key_ids"], lat_data["obj_cat_ids"], phase_bank, device,
                wrong_phase=wrong_phase,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                r = model.rectified_flow_loss(
                    x0, grid, grid, cond=fb["cond"], cond_valid_mask=fb["cond_mask"],
                    query_phases=fb["query_phases"], key_phases=fb["key_phases"],
                    query_bound_mask=fb["query_bound_mask"], key_bound_mask=fb["key_bound_mask"],
                    x0_weight=0.0, find_enabled=find_enabled, t=ts, noise=ns,
                    scene_scale=0.0, cond_bridge_scale=cb_scale,
                )
            mses.append(float(r["v_loss"].item()))
        return round(float(np.mean(mses)), 5)

    find_eval = {
        "find_on_v_mse": _eval_val_mse(True, False, 1.0),
        "bridge_off_v_mse": _eval_val_mse(True, False, 0.0),
        "find_off_v_mse": _eval_val_mse(False, False, 1.0),
        "wrong_phase_v_mse": _eval_val_mse(True, True, 1.0),
    }
    print(f"[C006 VAL FIND & BRIDGE] {json.dumps(find_eval)}", flush=True)

    # 6. PHASE 2: SCALED LUCIA 2B SCENEDOC REFIT AT 512x512 (2,048 Train Docs)
    print(f"\n[C006 PHASE 2] Refitting Lucia 2B SceneDoc at {img_size}x{img_size} on {min(scene_n_train, actual_tr)} train + {n_ev} val docs...", flush=True)
    sc_tr_idx = torch.arange(min(scene_n_train, actual_tr))
    sc_va_idx = val_indices[:n_ev]
    sc_all_idx = torch.cat((sc_tr_idx, sc_va_idx), dim=0)
    n_sc_tr = int(sc_tr_idx.numel())
    n_sc_all = int(sc_all_idx.numel())

    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    from PIL import Image

    vae_tmp = Flux2VAEWrapper(device=device)
    tr_u8 = vae_tmp.decode_latents_uint8(sc_tr_latents.float(), batch_size=16)
    vae_tmp.unload()
    del sc_tr_latents
    va_u8 = lat_data["val_images_uint8"][:n_ev]
    # Resize decoded 512px images to 384px for fast crisp Lucia vision reading
    all_sc_u8 = torch.cat((tr_u8, va_u8), dim=0)
    pil_sc = [Image.fromarray(all_sc_u8[i].permute(1, 2, 0).numpy()).resize((384, 384), Image.BICUBIC) for i in range(n_sc_all)]
    sc_caps = [lat_data["captions"][int(i)] for i in sc_all_idx]
    del all_sc_u8, tr_u8

    extractor = LuciaVisionDocumentExtractor(model_key=args.encoder_key, device=device)
    vis_docs = extractor.predict_documents_from_images_batch(pil_sc, depth="deep", full=True, max_new_tokens=420, batch_size=16)
    vis_bundle = extractor.encode_documents_to_section_bundle(vis_docs, max_sections=24, exclude_wordings=("caption",), batch_size=32)
    spec_docs = extractor.predict_documents_from_specs_batch(sc_caps, depth="deep", full=True, max_new_tokens=420, batch_size=24)
    spec_bundle = extractor.encode_documents_to_section_bundle(spec_docs, max_sections=24, exclude_wordings=("caption",), batch_size=32)
    extractor.unload()
    del pil_sc

    model.to(device)
    model.freeze_trunk()
    if model.cond_bridge is not None:
        for p in model.cond_bridge.parameters():
            p.requires_grad_(False)
    n_sc_train_params = model.unfreeze_scene_conditioning()
    model.gradient_checkpointing = True

    sc_opt = make_scoped_adamw(model, lr=2e-4, wd_matrix=0.1)
    sc_gen = torch.Generator().manual_seed(9000 + args.seed)
    t_sc0 = time.perf_counter()
    for st in range(scene_steps):
        lr_s = _cosine_lr(st, scene_steps, 2e-4)
        for pg in sc_opt.param_groups:
            pg["lr"] = lr_s
        loc_i = torch.randint(0, n_sc_tr, (min(bs_scene, n_sc_tr),), generator=sc_gen)
        glb_i = sc_tr_idx[loc_i]
        b = loc_i.shape[0]
        x0 = all_tokens[glb_i].to(device, dtype=torch.float32)
        dc = (torch.rand((b,), generator=sc_gen) < 0.10).to(device)
        ds = (torch.rand((b,), generator=sc_gen) < 0.10).to(device)
        uf = float(torch.rand((), generator=sc_gen).item()) < 0.50
        if uf:
            fb = _assemble_coco_find_batch(glb_i, text_states, text_mask, cat_embs, lat_data["query_key_ids"], lat_data["obj_cat_ids"], phase_bank, device)
            c = torch.where(dc[:, None, None], null_h_full[None].expand(b, -1, -1), fb["cond"])
            m = torch.where(dc[:, None], null_m_full[None].expand(b, -1), fb["cond_mask"])
            q_ph, k_ph = fb["query_phases"], fb["key_phases"]
            q_bm, k_bm = fb["query_bound_mask"] & (~dc[:, None]), fb["key_bound_mask"] & (~dc[:, None])
        else:
            c = torch.where(dc[:, None, None], null_h[None].expand(b, -1, -1), text_states[glb_i].to(device, dtype=torch.float32))
            m = torch.where(dc[:, None], null_m[None].expand(b, -1), text_mask[glb_i].to(device))
            q_ph = k_ph = q_bm = k_bm = None

        use_sp = (torch.rand((b,), generator=sc_gen) < 0.35).to(device)
        se = torch.where(use_sp[:, None, None], spec_bundle["section_embs"][loc_i].to(device, dtype=torch.float32), vis_bundle["section_embs"][loc_i].to(device, dtype=torch.float32))
        ri = torch.where(use_sp[:, None], spec_bundle["role_ids"][loc_i].to(device), vis_bundle["role_ids"][loc_i].to(device))
        fi = torch.where(use_sp[:, None], spec_bundle["facet_ids"][loc_i].to(device), vis_bundle["facet_ids"][loc_i].to(device))
        pi = torch.where(use_sp[:, None], spec_bundle["prov_ids"][loc_i].to(device), vis_bundle["prov_ids"][loc_i].to(device))
        sm = torch.where(use_sp[:, None], spec_bundle["valid_mask"][loc_i].to(device), vis_bundle["valid_mask"][loc_i].to(device)) & (~ds[:, None])
        fs = (torch.rand((b, 5), generator=sc_gen) > 0.10).float().to(device)
        fs = torch.where(fs.sum(dim=-1, keepdim=True) > 0, fs, torch.ones_like(fs))
        fo = (torch.rand((b,), generator=sc_gen) < 0.30).to(device)

        model.scene_encoder.train()
        model.scene_conditioners.train()
        sc_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            sc = model.encode_scene_bundle(se, ri, fi, pi, sm, facet_scales=fs, facet_only_mask=fo)
            loss = model.rectified_flow_loss(
                x0, grid, grid, cond=c, cond_valid_mask=m, x0_weight=0.1,
                query_phases=q_ph, key_phases=k_ph, query_bound_mask=q_bm, key_bound_mask=k_bm,
                find_enabled=uf, t_sampling="logit_normal",
                scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global, scene_scale=1.0,
                flow_shift=args.flow_shift, grad_weight=args.grad_weight, patch_size=2,
            )["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        sc_opt.step()
        if (st + 1) % max(500, scene_steps // 4) == 0 or (st + 1) == scene_steps:
            print(f"  [SceneDoc-512] step {st+1}/{scene_steps} | loss={float(loss.item()):.4f} | {time.perf_counter()-t_sc0:.0f}s", flush=True)

    model.gradient_checkpointing = False
    model.eval()
    # Verify exact 0.0 toggle-off parity on SceneDoc
    with torch.no_grad():
        sc_p = model.encode_scene_bundle(
            vis_bundle["section_embs"][n_sc_tr : n_sc_tr + 4].to(device, dtype=torch.float32),
            vis_bundle["role_ids"][n_sc_tr : n_sc_tr + 4].to(device),
            vis_bundle["facet_ids"][n_sc_tr : n_sc_tr + 4].to(device),
            vis_bundle["prov_ids"][n_sc_tr : n_sc_tr + 4].to(device),
            vis_bundle["valid_mask"][n_sc_tr : n_sc_tr + 4].to(device),
        )
        v_base_sc, _ = model(px, pt, grid, grid, cond=pc, cond_valid_mask=pm, find_enabled=False, scene_cond=None)
        v_skip_sc, _ = model(px, pt, grid, grid, cond=pc, cond_valid_mask=pm, find_enabled=False, scene_cond=sc_p.scene_tokens, scene_valid_mask=sc_p.scene_mask, scene_global=sc_p.scene_global, scene_scale=0.0)
        sc_toggle_err = float((v_skip_sc - v_base_sc).abs().max().item())
        assert sc_toggle_err == 0.0
    vis_val_bundle = {k: v[n_sc_tr:] for k, v in vis_bundle.items()}
    spec_val_bundle = {k: v[n_sc_tr:] for k, v in spec_bundle.items()}
    scene_train_sec = round(time.perf_counter() - t_sc0, 1)

    # 7. FULL 512x512 EVALUATION, BEFORE-VS-AFTER VAE AUDIT & LABELED GRIDS
    print(f"\n[C006 EVAL] Sampling {n_ev} real {img_size}x{img_size} COCO images across ablations...", flush=True)
    tok_g3 = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=True, cond_bridge_scale=1.0)
    tok_boff = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=True, cond_bridge_scale=0.0)
    tok_shuf = _sample(shuf_idx, s_noise, cfg_scale=3.0, find_enabled=True, cond_bridge_scale=1.0)
    tok_off = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=False, cond_bridge_scale=1.0)
    k_wrg = min(64, n_ev)
    tok_wrg = _sample(ev_idx[:k_wrg], s_noise[:k_wrg], cfg_scale=3.0, find_enabled=True, wrong_phase=True, cond_bridge_scale=1.0)
    tok_spec = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=False, scene_bundle=spec_val_bundle, cond_bridge_scale=1.0)
    tok_vis = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=False, scene_bundle=vis_val_bundle, cond_bridge_scale=1.0)
    tok_spec_find = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=True, scene_bundle=spec_val_bundle, cond_bridge_scale=1.0)
    tok_vis_find = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=True, scene_bundle=vis_val_bundle, cond_bridge_scale=1.0)

    lat_g3 = _tokens_to_raw_latents(tok_g3)
    lat_spec_find = _tokens_to_raw_latents(tok_spec_find)
    vae_util_after = compute_vae_utilization_metrics(val_raw_latents[:n_ev], lat_g3)
    vae_util_after_scene = compute_vae_utilization_metrics(val_raw_latents[:n_ev], lat_spec_find)
    print(
        f"[C006 AFTER VAE AUDIT] var_ratio_mean={vae_util_after['per_ch_var_ratio_mean']} "
        f"dead(<0.7)={vae_util_after['dead_channels_lt_070']} over(>1.3)={vae_util_after['overshot_channels_gt_130']} "
        f"erank={vae_util_after['latent_erank_gen']}/{vae_util_after['latent_erank_real']} "
        f"hf_ratio={vae_util_after['spatial_hf_energy_ratio']}",
        flush=True,
    )

    vae = Flux2VAEWrapper(device=device)
    def _dec(raw_lat_sub: torch.Tensor) -> torch.Tensor:
        return vae.decode_latents_uint8(raw_lat_sub.float(), batch_size=8)

    imgs_step0 = _dec(lat_step0)
    imgs_g3 = _dec(lat_g3)
    imgs_boff = _dec(_tokens_to_raw_latents(tok_boff))
    imgs_shuf = _dec(_tokens_to_raw_latents(tok_shuf))
    imgs_off = _dec(_tokens_to_raw_latents(tok_off))
    imgs_wrg = _dec(_tokens_to_raw_latents(tok_wrg))
    imgs_spec = _dec(_tokens_to_raw_latents(tok_spec))
    imgs_vis = _dec(_tokens_to_raw_latents(tok_vis))
    imgs_spec_find = _dec(lat_spec_find)
    imgs_vis_find = _dec(_tokens_to_raw_latents(tok_vis_find))
    real_val_u8 = lat_data["val_images_uint8"][:n_ev]
    vae.unload()

    k_vis = min(6, imgs_wrg.shape[0])
    r_lbls = [f"#{i + 1}" for i in range(k_vis)]
    chart_png = _save_vae_utilization_chart(vae_util_before, vae_util_after, vae_util_after_scene, out_dir / "c006_vae_channel_utilization.png")
    saved_pngs = [
        save_image_grid(imgs_g3[:16], out_dir / "samples_512_cfg3.png", nrow=4, title=f"C006 UnifiedFlowDiT-Base ({img_size}x{img_size}, 4x FLUX.2 VAE Capacity) | FIND_ON | CFG=3.0"),
        save_labeled_comparison_grid(
            None,
            out_dir / "c006_before_after_512_labeled.png",
            col_labels=[
                f"Ground Truth\n({img_size}px)",
                "Step-0 C005\nZero-Shot 512px",
                "C006 512px\nFIND_ON (Bridge ON)",
                "C006 512px\nBridge OFF (0.0)",
                "C006 512px\nSPEC_T2I + FIND_ON",
            ],
            columns=[real_val_u8[:k_vis], imgs_step0[:k_vis], imgs_g3[:k_vis], imgs_boff[:k_vis], imgs_spec_find[:k_vis]],
            row_labels=r_lbls,
            title=f"C006 Warm-Start Before vs After ({img_size}x{img_size} FLUX.2 VAE Capacity + T5-Free Bridge + SceneDoc)",
        ),
        save_labeled_comparison_grid(
            None,
            out_dir / "c006_512_find_and_scenedoc_labeled.png",
            col_labels=[
                f"Ground Truth\n({img_size}px)",
                "C006 FIND_ON\n(Matched Phase)",
                "C006 FIND_OFF\n(0 BBox)",
                "C006 WRONG_PHASE\n(Shifted Slot +1)",
                "C006 SPEC_T2I\n(0 Img, 0 BBox)",
            ],
            columns=[real_val_u8[:k_vis], imgs_g3[:k_vis], imgs_off[:k_vis], imgs_wrg[:k_vis], imgs_spec[:k_vis]],
            row_labels=r_lbls,
            title=f"C006 {img_size}x{img_size} Causal Rotary FIND & Zero-BBox SPEC_T2I Ablation",
        ),
        chart_png,
    ]

    eval_metrics: Dict[str, Any] = {
        "image_size": img_size,
        "grid_size": grid,
        "steps_phase1": steps,
        "steps_phase2_scene": scene_steps,
        "train_sec_phase1": train_sec,
        "train_sec_phase2_scene": scene_train_sec,
        "final_train_loss": round(float(np.mean(losses[-100:])), 5),
        "final_grad_loss": round(float(np.mean(grad_losses[-100:])), 5),
        "n_train": actual_tr,
        "n_scene_train": n_sc_tr,
        "n_eval": n_ev,
        "flow_shift": args.flow_shift,
        "grad_weight": args.grad_weight,
        "affine_fold_max_err": round(affine_fold_err, 7),
        "cond_bridge_zero_birth_err": cb_zb_err,
        "cond_bridge_active_delta_max": round(cb_active_delta, 5),
        "scene_toggle_off_err": sc_toggle_err,
    }
    try:
        from geofractal.router.prefab.agatha_v2.metrics import ClipJudge, frechet_distance, gaussian_stats, inception_extractor, kernel_inception_distance

        inc = inception_extractor(device=str(device))
        def _ext(u8: torch.Tensor) -> torch.Tensor:
            return torch.cat([inc(u8[i : i + 16]).cpu() for i in range(0, u8.shape[0], 16)], dim=0)
        f_real = _ext(real_val_u8)
        mu_r, sig_r = gaussian_stats(f_real)
        ksub = min(120, n_ev)
        def _fk(u8: torch.Tensor):
            f = _ext(u8)
            return round(frechet_distance(mu_r, sig_r, *gaussian_stats(f)), 3), round(kernel_inception_distance(f_real, f, subsets=50, subset_size=ksub)["kid_mean"], 5)

        eval_metrics["fid_step0_zs512"], eval_metrics["kid_step0_zs512"] = _fk(imgs_step0)
        eval_metrics["fid_cfg3"], eval_metrics["kid_cfg3"] = _fk(imgs_g3)
        eval_metrics["fid_bridge_off"], eval_metrics["kid_bridge_off"] = _fk(imgs_boff)
        eval_metrics["fid_scene_off"], eval_metrics["kid_scene_off"] = _fk(imgs_off)
        eval_metrics["fid_spec_t2i"], eval_metrics["kid_spec_t2i"] = _fk(imgs_spec)
        eval_metrics["fid_vision_on"], eval_metrics["kid_vision_on"] = _fk(imgs_vis)
        eval_metrics["fid_spec_t2i_find_on"], eval_metrics["kid_spec_t2i_find_on"] = _fk(imgs_spec_find)
        eval_metrics["fid_vision_on_find_on"], eval_metrics["kid_vision_on_find_on"] = _fk(imgs_vis_find)
        del inc

        judge = ClipJudge(device=str(device))
        val_caps = [lat_data["captions"][int(i)] for i in ev_idx]
        eval_metrics["clip_step0_zs512"] = round(float(judge.clip_score(imgs_step0, val_caps)["mean"]), 3)
        eval_metrics["clip_cfg3"] = round(float(judge.clip_score(imgs_g3, val_caps)["mean"]), 3)
        eval_metrics["clip_bridge_off"] = round(float(judge.clip_score(imgs_boff, val_caps)["mean"]), 3)
        eval_metrics["clip_scene_off"] = round(float(judge.clip_score(imgs_off, val_caps)["mean"]), 3)
        eval_metrics["clip_spec_t2i"] = round(float(judge.clip_score(imgs_spec, val_caps)["mean"]), 3)
        eval_metrics["clip_vision_on"] = round(float(judge.clip_score(imgs_vis, val_caps)["mean"]), 3)
        eval_metrics["clip_spec_t2i_find_on"] = round(float(judge.clip_score(imgs_spec_find, val_caps)["mean"]), 3)
        eval_metrics["clip_vision_on_find_on"] = round(float(judge.clip_score(imgs_vis_find, val_caps)["mean"]), 3)

        eval_metrics["grounding_step0_zs512"] = round(float(judge.paired_grounding(imgs_step0, imgs_shuf, real_val_u8)["mean"]), 4)
        eval_metrics["grounding_cfg3"] = round(float(judge.paired_grounding(imgs_g3, imgs_shuf, real_val_u8)["mean"]), 4)
        eval_metrics["grounding_bridge_off"] = round(float(judge.paired_grounding(imgs_boff, imgs_shuf, real_val_u8)["mean"]), 4)
        eval_metrics["grounding_scene_off"] = round(float(judge.paired_grounding(imgs_off, imgs_shuf, real_val_u8)["mean"]), 4)
        eval_metrics["grounding_spec_t2i"] = round(float(judge.paired_grounding(imgs_spec, imgs_shuf, real_val_u8)["mean"]), 4)
        eval_metrics["grounding_vision_on"] = round(float(judge.paired_grounding(imgs_vis, imgs_shuf, real_val_u8)["mean"]), 4)
        eval_metrics["grounding_spec_t2i_find_on"] = round(float(judge.paired_grounding(imgs_spec_find, imgs_shuf, real_val_u8)["mean"]), 4)
        eval_metrics["grounding_vision_on_find_on"] = round(float(judge.paired_grounding(imgs_vis_find, imgs_shuf, real_val_u8)["mean"]), 4)

        find_eval["find_on_grounding"] = round(float(judge.paired_grounding(imgs_g3[:k_wrg], imgs_shuf[:k_wrg], real_val_u8[:k_wrg])["mean"]), 4)
        find_eval["find_off_grounding"] = round(float(judge.paired_grounding(imgs_off[:k_wrg], imgs_shuf[:k_wrg], real_val_u8[:k_wrg])["mean"]), 4)
        find_eval["wrong_phase_grounding"] = round(float(judge.paired_grounding(imgs_wrg, imgs_shuf[:k_wrg], real_val_u8[:k_wrg])["mean"]), 4)
        del judge
    except Exception as exc:
        eval_metrics["metrics_error"] = str(exc)

    enc_spec = ENCODER_SPECS[args.encoder_key]
    n_total_params = sum(p.numel() for p in model.parameters())
    receipt = {
        "experiment": "C006_unified_flow_dit_base_coco512_vae_capacity_warmstart",
        "base_repo": args.base_repo,
        "encoder_key": args.encoder_key,
        "image_size": img_size,
        "grid_size": grid,
        "n_total_params": n_total_params,
        "n_bridge_params": n_bridge_params,
        "n_scene_trainable_params": n_sc_train_params,
        "flux2_bn_diagnostic": bn_diag,
        "vae_utilization_before_step0": vae_util_before,
        "vae_utilization_after_512": vae_util_after,
        "vae_utilization_after_512_scenedoc": vae_util_after_scene,
        "eval": eval_metrics,
        "find_eval": find_eval,
        "hf_repo": args.hf_repo,
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    model.to("cpu")
    bundle_dir = out_dir / "hf_bundle"
    export_hf_automodel(
        model,
        bundle_dir,
        grid_size=grid,
        patch_side=2,
        active_objects=K_obj,
        receipt=receipt,
        repo_id=args.hf_repo,
        image_files=saved_pngs,
        vae_id=FLUX2_VAE_ID,
        text_encoder_id=enc_spec["base_model"],
        lora_adapter_id=enc_spec["lora_adapter"],
        latent_channels=32,
        latent_patch_size=2,
        latent_mean=new_mean_128.tolist(),
        latent_std=new_std_128.tolist(),
        track_name=f"coco{img_size}_flagship_base",
    )
    receipt["hf_bundle_dir"] = str(bundle_dir)
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[C006 COMPLETE] {json.dumps(eval_metrics)} | FIND={json.dumps(find_eval)}", flush=True)

    if args.push_hf and not args.smoke:
        url = upload_hf_automodel(bundle_dir, args.hf_repo)
        print(f"[HF UPLOAD OK] {url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
