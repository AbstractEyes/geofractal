#!/usr/bin/env python3
"""
Fast 512x512 CFG Guidance Sweep (CFG = 3.0, 4.5, 5.0, 6.0, 7.0) on Published C006 Base
======================================================================================

Loads `AbstractPhil/unified-flow-dit-base-coco512-lucia-2b` directly via `AutoModel`,
evaluates identical noise seeds across CFG scales (FIND_ON, SPEC_T2I+FIND_ON, and
0-BBox SPEC_T2I), audits FLUX.2 32-channel VAE variance/HF-energy saturation per CFG,
and saves column-labeled 512x512 comparison contact sheets.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from transformers import AutoModel

from geofractal.model.unified_flow_dit.lucia_scene import LuciaVisionDocumentExtractor
from geofractal.model.unified_flow_dit.real_image_pipeline import (
    FLUX2_VAE_ID,
    Flux2VAEWrapper,
    _assemble_coco_find_batch,
    build_coco256_latent_cache,
    build_text_cache,
    compute_vae_utilization_metrics,
    save_image_grid,
    save_labeled_comparison_grid,
)
from geofractal.model.unified_flow_dit.rotary_find import PhaseKeyBank


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", type=str, default="AbstractPhil/unified-flow-dit-base-coco512-lucia-2b")
    parser.add_argument("--encoder-key", type=str, default="lucia_2b_v12")
    parser.add_argument("--n-eval", type=int, default=64)
    parser.add_argument("--ode-steps", type=int, default=25)
    parser.add_argument("--cfg-scales", type=str, default="3.0,4.5,5.0,6.0,7.0")
    parser.add_argument("--cache-dir", type=str, default="/content/cache/c006_cfg_sweep")
    parser.add_argument("--out-dir", type=str, default="/content/runs/c006_cfg_sweep")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    n_ev = 8 if args.smoke else int(args.n_eval)
    ode_steps = 8 if args.smoke else int(args.ode_steps)
    cfg_list = [3.0, 5.0] if args.smoke else [float(x.strip()) for x in args.cfg_scales.split(",") if x.strip()]

    # 1. Stream held-out real 512x512 COCO val photos (exact same filter as C006)
    lat_path = build_coco256_latent_cache(
        cache_dir, n_train=8, n_val=n_ev, max_objects=8, grid_size=32,
        device=device, image_size=512, min_side=420,
    )
    lat_data = torch.load(lat_path, map_location="cpu", weights_only=False)
    txt_path = build_text_cache(cache_dir, lat_data, args.encoder_key, max_len=64, device=device)
    txt_data = torch.load(txt_path, map_location="cpu", weights_only=False)

    actual_tr = int(lat_data["n_train"])
    actual_va = int(lat_data["n_val"])
    n_ev = min(n_ev, actual_va)
    K_obj = int(lat_data["max_objects"])

    val_indices = torch.arange(actual_tr, actual_tr + n_ev)
    shuf_indices = actual_tr + torch.roll(torch.arange(n_ev), shifts=1)
    val_raw_latents = lat_data["latents"][actual_tr : actual_tr + n_ev].float()
    real_val_u8 = lat_data["val_images_uint8"][:n_ev]
    val_caps = [lat_data["captions"][int(i)] for i in val_indices]

    # Extract picture-free Lucia 2B spec_full scene documents for the val prompts
    extractor = LuciaVisionDocumentExtractor(model_key=args.encoder_key, device=device)
    spec_docs = extractor.predict_documents_from_specs_batch(val_caps, depth="deep", full=True, max_new_tokens=420, batch_size=24)
    spec_bundle = extractor.encode_documents_to_section_bundle(spec_docs, max_sections=24, exclude_wordings=("caption",), batch_size=32)
    extractor.unload()

    # 2. Load published C006 512x512 AutoModel directly from Hugging Face
    print(f"[CFG SWEEP] Loading {args.repo_id} via AutoModel...", flush=True)
    hf_model = AutoModel.from_pretrained(args.repo_id, trust_remote_code=True).to(device).eval()
    model = hf_model.model
    model.set_fast_sdpa(True)

    text_states = txt_data["states"]
    text_mask = txt_data["mask"]
    cat_embs = txt_data["cat_embs"]
    cond_dim = int(text_states.shape[-1])
    null_h = txt_data["null_states"].float().to(device)
    null_m = txt_data["null_mask"].bool().to(device)
    null_h_full = torch.cat((null_h, torch.zeros((K_obj, cond_dim), device=device)), dim=0)
    null_m_full = torch.cat((null_m, torch.zeros((K_obj,), dtype=torch.bool, device=device)), dim=0)
    phase_bank = PhaseKeyBank(num_keys=32, pairs=16, mode="random", seed=20261211)

    s_noise = torch.randn((n_ev, 32 * 32, 128), generator=torch.Generator().manual_seed(2026512), dtype=torch.float32)

    @torch.no_grad()
    def _sample(idx_sub: torch.Tensor, cfg_scale: float, find_enabled: bool = True, use_spec: bool = False, flow_shift: Optional[float] = None) -> torch.Tensor:
        outs = []
        sb = 16
        for s0 in range(0, idx_sub.shape[0], sb):
            s1 = min(idx_sub.shape[0], s0 + sb)
            ic = idx_sub[s0:s1]
            b = ic.shape[0]
            ns = s_noise[s0:s1].to(device)
            if find_enabled:
                fb = _assemble_coco_find_batch(
                    ic, text_states, text_mask, cat_embs,
                    lat_data["query_key_ids"], lat_data["obj_cat_ids"], phase_bank, device,
                )
                c, m = fb["cond"], fb["cond_mask"]
                uh, um = null_h_full[None].expand(b, -1, -1), null_m_full[None].expand(b, -1)
                q_ph, k_ph, q_bm, k_bm = fb["query_phases"], fb["key_phases"], fb["query_bound_mask"], fb["key_bound_mask"]
            else:
                c, m = text_states[ic].to(device, dtype=torch.float32), text_mask[ic].to(device)
                uh, um = null_h[None].expand(b, -1, -1), null_m[None].expand(b, -1)
                q_ph = k_ph = q_bm = k_bm = None

            sc_tok = sc_msk = sc_glb = None
            if use_spec:
                sc = hf_model.encode_scene_bundle(
                    spec_bundle["section_embs"][s0:s1].to(device, dtype=torch.float32),
                    spec_bundle["role_ids"][s0:s1].to(device),
                    spec_bundle["facet_ids"][s0:s1].to(device),
                    spec_bundle["prov_ids"][s0:s1].to(device),
                    spec_bundle["valid_mask"][s0:s1].to(device),
                )
                sc_tok, sc_msk, sc_glb = sc.scene_tokens, sc.scene_mask, sc.scene_global

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                tok = hf_model.sample_cfg(
                    ns, 32, 32, steps=ode_steps, method="midpoint", cfg_scale=cfg_scale,
                    cond=c, uncond=uh, cond_valid_mask=m, uncond_valid_mask=um,
                    query_phases=q_ph, key_phases=k_ph, query_bound_mask=q_bm, key_bound_mask=k_bm,
                    find_enabled=find_enabled,
                    scene_cond=sc_tok, scene_valid_mask=sc_msk, scene_global=sc_glb,
                    scene_scale=1.0 if use_spec else 0.0,
                    flow_shift=flow_shift,
                )
            outs.append(tok.float().cpu())
        return torch.cat(outs, dim=0)

    # 3. Sample all CFG scales + CFG=5.0 SceneDoc modes
    tok_shuf = _sample(shuf_indices, cfg_scale=5.0, find_enabled=True, use_spec=False)
    lat_by_cfg: Dict[str, torch.Tensor] = {}
    for g in cfg_list:
        key = f"cfg_{g:g}_find_on"
        print(f"[CFG SWEEP] Sampling {key} ({n_ev} x 512px)...", flush=True)
        tok = _sample(val_indices, cfg_scale=g, find_enabled=True, use_spec=False)
        lat_by_cfg[key] = hf_model.unpatchify_latents(tok, denormalize=True).cpu()

    print(f"[CFG SWEEP] Sampling cfg_5_spec_find_on & cfg_5_spec_0bbox ({n_ev} x 512px)...", flush=True)
    lat_by_cfg["cfg_5_spec_find_on"] = hf_model.unpatchify_latents(
        _sample(val_indices, cfg_scale=5.0, find_enabled=True, use_spec=True), denormalize=True
    ).cpu()
    lat_by_cfg["cfg_5_spec_0bbox"] = hf_model.unpatchify_latents(
        _sample(val_indices, cfg_scale=5.0, find_enabled=False, use_spec=True), denormalize=True
    ).cpu()
    lat_shuf = hf_model.unpatchify_latents(tok_shuf, denormalize=True).cpu()

    hf_model.to("cpu")
    del hf_model, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Decode all 512x512 latents via FLUX.2 VAE
    vae = Flux2VAEWrapper(device=device)
    imgs_by_key: Dict[str, torch.Tensor] = {k: vae.decode_latents_uint8(v, batch_size=8) for k, v in lat_by_cfg.items()}
    imgs_shuf = vae.decode_latents_uint8(lat_shuf, batch_size=8)
    vae.unload()

    # 5. Compute FID / KID / CLIP / Grounding / FLUX.2 32ch VAE utilization per CFG
    from geofractal.router.prefab.agatha_v2.metrics import ClipJudge, frechet_distance, gaussian_stats, inception_extractor, kernel_inception_distance

    inc = inception_extractor(device=str(device))
    def _ext(u8: torch.Tensor) -> torch.Tensor:
        return torch.cat([inc(u8[i : i + 16]).cpu() for i in range(0, u8.shape[0], 16)], dim=0)
    f_real = _ext(real_val_u8)
    mu_r, sig_r = gaussian_stats(f_real)
    ksub = min(60, n_ev)

    judge = ClipJudge(device=str(device))
    results: Dict[str, Any] = {}
    for k, lat in lat_by_cfg.items():
        u8 = imgs_by_key[k]
        f = _ext(u8)
        fid = round(frechet_distance(mu_r, sig_r, *gaussian_stats(f)), 3)
        kid = round(kernel_inception_distance(f_real, f, subsets=50, subset_size=ksub)["kid_mean"], 5)
        clip = round(float(judge.clip_score(u8, val_caps)["mean"]), 3)
        grd = round(float(judge.paired_grounding(u8, imgs_shuf, real_val_u8)["mean"]), 4)
        vae_u = compute_vae_utilization_metrics(val_raw_latents, lat)
        results[k] = {
            "fid": fid,
            "kid": kid,
            "clip": clip,
            "grounding": grd,
            "var_ratio_mean": vae_u["per_ch_var_ratio_mean"],
            "var_ratio_max": vae_u["per_ch_var_ratio_max"],
            "dead_ch": vae_u["dead_channels_lt_070"],
            "over_ch": vae_u["overshot_channels_gt_130"],
            "erank_gen": vae_u["latent_erank_gen"],
            "erank_real": vae_u["latent_erank_real"],
            "hf_ratio": vae_u["spatial_hf_energy_ratio"],
        }
        print(f"  [{k:20s}] FID={fid:7.3f} | KID={kid:8.5f} | CLIP={clip:6.3f} | grd={grd:+.4f} | var={vae_u['per_ch_var_ratio_mean']:.3f} (over={vae_u['overshot_channels_gt_130']}) | hf={vae_u['spatial_hf_energy_ratio']:.3f}", flush=True)
    del inc, judge

    # 6. Save column-labeled 512x512 contact sheets
    k_vis = min(8, n_ev)
    r_lbls = [f"#{i + 1}" for i in range(k_vis)]
    saved_pngs: List[str] = []

    cfg_cols = [real_val_u8[:k_vis]] + [imgs_by_key[f"cfg_{g:g}_find_on"][:k_vis] for g in cfg_list]
    cfg_hdrs = ["Ground Truth\n(512px)"] + [f"CFG = {g:g}\n(FIND_ON)" for g in cfg_list]
    saved_pngs.append(
        save_labeled_comparison_grid(
            None, out_dir / "c006_cfg_sweep_find_on_labeled.png",
            col_labels=cfg_hdrs, columns=cfg_cols, row_labels=r_lbls,
            title="C006 512x512 Guidance Scale Sweep (CFG 3.0 -> 7.0, Identical Seeds)",
        )
    )
    if "cfg_5_find_on" in imgs_by_key:
        saved_pngs.append(
            save_image_grid(
                imgs_by_key["cfg_5_find_on"][: min(16, n_ev)],
                out_dir / "c006_cfg5_showcase_16.png",
                nrow=4,
                title="C006 UnifiedFlowDiT-Base (512x512, 4x FLUX.2 VAE) | FIND_ON | CFG=5.0",
            )
        )
        saved_pngs.append(
            save_labeled_comparison_grid(
                None, out_dir / "c006_cfg5_modes_labeled.png",
                col_labels=[
                    "Ground Truth\n(512px)",
                    "CFG = 3.0\nFIND_ON",
                    "CFG = 5.0\nFIND_ON",
                    "CFG = 5.0\nSPEC_T2I + FIND",
                    "CFG = 5.0\nSPEC_T2I (0 BBox)",
                ],
                columns=[
                    real_val_u8[:k_vis],
                    imgs_by_key["cfg_3_find_on"][:k_vis],
                    imgs_by_key["cfg_5_find_on"][:k_vis],
                    imgs_by_key["cfg_5_spec_find_on"][:k_vis],
                    imgs_by_key["cfg_5_spec_0bbox"][:k_vis],
                ],
                row_labels=r_lbls,
                title="C006 512x512 Higher Guidance (CFG=5.0) Across FIND_ON & Picture-Free SPEC_T2I",
            )
        )

    receipt = {
        "experiment": "C006_cfg_guidance_sweep_512",
        "repo_id": args.repo_id,
        "n_eval": n_ev,
        "ode_steps": ode_steps,
        "cfg_scales": cfg_list,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "results": results,
        "saved_pngs": saved_pngs,
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[CFG SWEEP COMPLETE in {receipt['elapsed_sec']}s] {json.dumps(results)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
