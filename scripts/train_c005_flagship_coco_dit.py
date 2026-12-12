#!/usr/bin/env python3
"""
C005 — Scaled Open-Weights Flagship UnifiedFlowDiT-Base (d=768, L=16, ~170M) on COCO-256
========================================================================================

Scales UnifiedFlowDiT from 73M (d=512, L=12, 16k images) to a ~170M flagship (d=768, L=16, H=12)
trained on 50,000 real multi-object COCO-256 photographs with FLUX.2-klein-4B VAE latents and
Lucia 2B v1.2 (`Qwen3.5-2B` + `think-symbolic-image` LoRA):

  - Phase 1 (Flagship Trunk): 30,000 steps @ B=64, 85/15 FIND_ON/FIND_OFF co-training,
    Golden_HybridChordal alternating [chordal, softmax], Unit-Carrier Rotary FIND on all
    8 odd layers (1,3,5,7,9,11,13,15), F12 Scoped Matrix AdamW, pHEMA (g=8).
  - Phase 2 (Co-Trained Secondary Lucia SceneDoc): Freezes the pHEMA flagship trunk and
    attaches `LuciaSceneDocumentEncoder` (2048 -> 768) + `ZeroBornSceneConditioningBlock`,
    trained with 50/50 FIND_ON/OFF, 35% picture-free `spec_full` mix, and 30% facet-only
    Pentachoron dropout (bit-exact 0.0 birth & toggle-off parity).
  - Visuals & Publishing: Saves crisp column-labeled comparison sheets and exports a complete
    Apache-2.0 Hugging Face AutoModel (`AbstractPhil/unified-flow-dit-base-coco256-lucia-2b`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from geofractal.model.unified_flow_dit.flow_dit import PostHocEMA, UnifiedFlowDiT, UnifiedFlowDiTConfig
from geofractal.model.unified_flow_dit.hf_export import export_hf_automodel, upload_hf_automodel
from geofractal.model.unified_flow_dit.kl_specialist import make_scoped_adamw
from geofractal.model.unified_flow_dit.lucia_scene import (
    LuciaSceneDocumentEncoder,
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
    patchify_latents,
    save_image_grid,
    save_labeled_comparison_grid,
    unpatchify_latents,
)
from geofractal.model.unified_flow_dit.rotary_find import PhaseKeyBank


def _cosine_lr(step: int, total: int, base_lr: float) -> float:
    warm = min(1000, max(20, total // 20))
    if step < warm:
        return base_lr * float(step + 1) / float(warm)
    p = float(step - warm) / float(max(1, total - warm))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-key", type=str, default="lucia_2b_v12")
    parser.add_argument("--n-train", type=int, default=50000)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--hidden-dim", type=int, default=768)
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--num-heads", type=int, default=12)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--find-train-prob", type=float, default=0.85)
    # Phase 2: Co-trained Lucia SceneDoc adapter on frozen flagship trunk
    parser.add_argument("--attach-scene-doc", action="store_true", default=True)
    parser.add_argument("--scene-n-train", type=int, default=1024)
    parser.add_argument("--scene-steps", type=int, default=4000)
    parser.add_argument("--scene-batch-size", type=int, default=32)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--ode-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cache-dir", type=str, default="/content/cache/c005_flagship_coco")
    parser.add_argument("--out-dir", type=str, default="/content/runs/c005_flagship_coco")
    parser.add_argument("--hf-repo", type=str, default="AbstractPhil/unified-flow-dit-base-coco256-lucia-2b")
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

    n_train = 128 if args.smoke else args.n_train
    n_val = 32 if args.smoke else args.n_val
    steps = 40 if args.smoke else args.steps
    scene_n_train = 32 if args.smoke else args.scene_n_train
    scene_steps = 30 if args.smoke else args.scene_steps
    eval_samples = 16 if args.smoke else args.eval_samples
    ode_steps = 8 if args.smoke else args.ode_steps

    # 1. Shared 50k COCO-256 FLUX.2 VAE + BBox Rotary FIND cache & Lucia 2B text cache
    lat_path = build_coco256_latent_cache(cache_dir, n_train=n_train, n_val=n_val, device=device)
    lat_data = torch.load(lat_path, map_location="cpu", weights_only=False)
    txt_path = build_text_cache(cache_dir, lat_data, args.encoder_key, max_len=64, device=device)
    txt_data = torch.load(txt_path, map_location="cpu", weights_only=False)

    actual_tr = int(lat_data["n_train"])
    actual_va = int(lat_data["n_val"])
    K_obj = int(lat_data["max_objects"])
    ch_mean = lat_data["latent_mean"].float().view(1, 32, 1, 1)
    ch_std = lat_data["latent_std"].float().view(1, 32, 1, 1)

    raw_lat = lat_data.pop("latents")
    sc_tr_latents = raw_lat[: min(scene_n_train, actual_tr)].clone()
    tok_chunks = []
    for s0 in range(0, raw_lat.shape[0], 4096):
        sl = raw_lat[s0 : s0 + 4096].float()
        tok_chunks.append(patchify_latents((sl - ch_mean) / ch_std, patch_size=2).to(torch.float16))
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

    phase_bank = PhaseKeyBank(num_keys=32, pairs=16, mode="random", seed=20261211)
    find_layers = tuple(i for i in range(args.num_layers) if i % 2 == 1)
    dit_cfg = UnifiedFlowDiTConfig(
        patch_dim=128,
        hidden_dim=args.hidden_dim,
        cond_dim=cond_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        rotary_kind="golden_irrational",
        layer_modes=tuple("chordal" if (i % 2 == 0) else "softmax" for i in range(args.num_layers)),
        find_layers=find_layers,
        phase_pairs=16,
        init_find_gain=10.0,
    )
    model = UnifiedFlowDiT(dit_cfg).to(device)
    n_trunk_params = sum(p.numel() for p in model.parameters())
    phema = PostHocEMA(model, gammas=(4.0, 8.0, 16.0))
    opt = make_scoped_adamw(model, lr=args.lr, wd_matrix=0.1)

    print(
        f"\n[C005 FLAGSHIP] Training UnifiedFlowDiT-Base ({n_trunk_params/1e6:.2f}M params, "
        f"d={args.hidden_dim}, L={args.num_layers}, H={args.num_heads}, cond={cond_dim}) "
        f"on {actual_tr:,} COCO-256 photos for {steps:,} steps @ B={args.batch_size}...",
        flush=True,
    )

    gen = torch.Generator().manual_seed(1000 + args.seed)
    t_tr0 = time.perf_counter()
    losses: List[float] = []
    model.train()
    for step in range(steps):
        lr_c = _cosine_lr(step, steps, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_c

        idx = torch.randint(0, actual_tr, (min(args.batch_size, actual_tr),), generator=gen)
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
                x0, 16, 16, cond=cond, cond_valid_mask=cmask,
                query_phases=q_ph, key_phases=k_ph,
                query_bound_mask=q_bm, key_bound_mask=k_bm,
                x0_weight=0.1, find_enabled=use_find, t_sampling="logit_normal",
            )
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        phema.update(model)

        losses.append(float(loss.item()))
        if (step + 1) % max(1000, steps // 15) == 0 or step == 0 or (step + 1) == steps:
            el = time.perf_counter() - t_tr0
            print(
                f"  step {step+1:5d}/{steps} | loss={np.mean(losses[-100:]):.4f} | v={float(out['v_loss'].item()):.4f} "
                f"| {(step+1)/max(el,1e-6):.2f} st/s | {el/60.0:.1f} min",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = round(time.perf_counter() - t_tr0, 1)

    # Bake pHEMA g=8 permanently into flagship trunk
    with torch.no_grad():
        sd = model.state_dict()
        for k, sh in phema.shadows[8.0].items():
            sd[k].copy_(sh.to(sd[k].dtype))
    del phema, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.eval()

    # Save trunk checkpoint before Phase 2 so it's durable on disk
    torch.save(model.state_dict(), out_dir / "flagship_trunk_phema.pt")

    # ---------------- PHASE 1 EVALUATION: FIND_ON vs FIND_OFF vs WRONG_PHASE ----------------
    val_indices = torch.arange(actual_tr, actual_tr + actual_va)
    ev_gen = torch.Generator().manual_seed(7777)
    val_noise_all = torch.randn((actual_va, 256, 128), generator=ev_gen, dtype=torch.float32)
    val_t_all = torch.rand((actual_va,), generator=ev_gen, dtype=torch.float32).clamp(0.02, 0.98)

    @torch.no_grad()
    def _eval_find_mse(find_enabled: bool, wrong_phase: bool = False) -> float:
        mses = []
        for s0 in range(0, actual_va, 32):
            s1 = min(actual_va, s0 + 32)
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
                    x0, 16, 16, cond=fb["cond"], cond_valid_mask=fb["cond_mask"],
                    query_phases=fb["query_phases"], key_phases=fb["key_phases"],
                    query_bound_mask=fb["query_bound_mask"], key_bound_mask=fb["key_bound_mask"],
                    x0_weight=0.0, find_enabled=find_enabled, t=ts, noise=ns,
                )
            mses.append(float(r["v_loss"].item()))
        return round(float(np.mean(mses)), 5)

    find_eval = {
        "find_on_v_mse": _eval_find_mse(True, False),
        "find_off_v_mse": _eval_find_mse(False, False),
        "wrong_phase_v_mse": _eval_find_mse(True, True),
    }
    print(f"[C005 VAL FIND] {json.dumps(find_eval)}", flush=True)

    # ---------------- PHASE 2: ATTACH CO-TRAINED LUCIA SCENE DOCUMENT ENCODER ON FROZEN FLAGSHIP ----------------
    scene_eval: Dict[str, Any] = {}
    spec_val_bundle = None
    vis_val_bundle = None
    if args.attach_scene_doc and args.encoder_key.startswith("lucia_"):
        print(f"\n[C005 PHASE 2] Attaching LuciaSceneDocumentEncoder (2048 -> {args.hidden_dim}) + ZeroBornSceneConditioners onto frozen flagship trunk...", flush=True)
        # Decode `scene_n_train` train images + `eval_samples` val images cleanly via FLUX.2 VAE for Lucia vision reading!
        n_ev_sc = min(eval_samples, actual_va)
        sc_tr_idx = torch.arange(min(scene_n_train, actual_tr))
        sc_va_idx = val_indices[:n_ev_sc]
        sc_all_idx = torch.cat((sc_tr_idx, sc_va_idx), dim=0)
        n_sc_tr = int(sc_tr_idx.numel())
        n_sc_all = int(sc_all_idx.numel())

        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        from PIL import Image
        vae_tmp = Flux2VAEWrapper(device=device)
        tr_u8 = vae_tmp.decode_latents_uint8(sc_tr_latents.float(), batch_size=32)
        vae_tmp.unload()
        del sc_tr_latents
        va_u8 = lat_data["val_images_uint8"][:n_ev_sc]
        all_sc_u8 = torch.cat((tr_u8, va_u8), dim=0)
        pil_sc = [Image.fromarray(all_sc_u8[i].permute(1, 2, 0).numpy()) for i in range(n_sc_all)]
        sc_caps = [lat_data["captions"][int(i)] for i in sc_all_idx]

        extractor = LuciaVisionDocumentExtractor(model_key=args.encoder_key, device=device)
        vis_docs = extractor.predict_documents_from_images_batch(pil_sc, depth="deep", full=True, max_new_tokens=420, batch_size=16)
        vis_bundle = extractor.encode_documents_to_section_bundle(vis_docs, max_sections=24, exclude_wordings=("caption",), batch_size=32)
        spec_docs = extractor.predict_documents_from_specs_batch(sc_caps, depth="deep", full=True, max_new_tokens=420, batch_size=24)
        spec_bundle = extractor.encode_documents_to_section_bundle(spec_docs, max_sections=24, exclude_wordings=("caption",), batch_size=32)
        extractor.unload()
        del pil_sc, all_sc_u8, tr_u8

        model.to(device)
        model.freeze_trunk()
        model.eval()
        enc_cfg = LuciaSceneDocumentEncoderConfig(
            input_dim=int(vis_bundle["section_embs"].shape[-1]),
            scene_dim=int(args.hidden_dim),
            num_layers=2,
            num_heads=int(args.num_heads),
            mlp_ratio=2.0,
        )
        model.attach_scene_encoder(enc_cfg, layer_indices=list(find_layers))
        n_sc_train_params = model.unfreeze_scene_conditioning()

        # Verify bit-exact 0.0 zero-birth on flagship trunk
        with torch.no_grad():
            p0 = sc_va_idx[: min(8, n_ev_sc)]
            x0p = all_tokens[p0].to(device, dtype=torch.float32)
            nsp = val_noise_all[: p0.shape[0]].to(device)
            tsp = val_t_all[: p0.shape[0]].to(device)
            xtp = (1.0 - tsp[:, None, None]) * x0p + tsp[:, None, None] * nsp
            cp, mp = text_states[p0].to(device, dtype=torch.float32), text_mask[p0].to(device)
            sc0 = model.encode_scene_bundle(
                vis_bundle["section_embs"][n_sc_tr : n_sc_tr + p0.shape[0]].to(device, dtype=torch.float32),
                vis_bundle["role_ids"][n_sc_tr : n_sc_tr + p0.shape[0]].to(device),
                vis_bundle["facet_ids"][n_sc_tr : n_sc_tr + p0.shape[0]].to(device),
                vis_bundle["prov_ids"][n_sc_tr : n_sc_tr + p0.shape[0]].to(device),
                vis_bundle["valid_mask"][n_sc_tr : n_sc_tr + p0.shape[0]].to(device),
            )
            vb0, _ = model(xtp, tsp, 16, 16, cond=cp, cond_valid_mask=mp, find_enabled=False, scene_cond=None)
            vbr, _ = model(xtp, tsp, 16, 16, cond=cp, cond_valid_mask=mp, find_enabled=False, scene_cond=sc0.scene_tokens, scene_valid_mask=sc0.scene_mask, scene_global=sc0.scene_global, scene_scale=1.0)
            zb_err = float((vbr - vb0).abs().max().item())
            assert zb_err == 0.0, f"Flagship zero-birth violated: {zb_err}"

        sc_opt = make_scoped_adamw(model, lr=3e-4, wd_matrix=0.1)
        sc_gen = torch.Generator().manual_seed(3000 + args.seed)
        t_sc0 = time.perf_counter()
        for st in range(scene_steps):
            lr_s = _cosine_lr(st, scene_steps, 3e-4)
            for pg in sc_opt.param_groups:
                pg["lr"] = lr_s
            loc_i = torch.randint(0, n_sc_tr, (min(args.scene_batch_size, n_sc_tr),), generator=sc_gen)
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
                    x0, 16, 16, cond=c, cond_valid_mask=m, x0_weight=0.1,
                    query_phases=q_ph, key_phases=k_ph, query_bound_mask=q_bm, key_bound_mask=k_bm,
                    find_enabled=uf, t_sampling="logit_normal",
                    scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global, scene_scale=1.0,
                )["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            sc_opt.step()
            if (st + 1) % max(500, scene_steps // 4) == 0 or (st + 1) == scene_steps:
                print(f"  [SceneDoc] step {st+1}/{scene_steps} | loss={float(loss.item()):.4f} | {time.perf_counter()-t_sc0:.0f}s", flush=True)

        model.eval()
        with torch.no_grad():
            sc1 = model.encode_scene_bundle(
                vis_bundle["section_embs"][n_sc_tr : n_sc_tr + p0.shape[0]].to(device, dtype=torch.float32),
                vis_bundle["role_ids"][n_sc_tr : n_sc_tr + p0.shape[0]].to(device),
                vis_bundle["facet_ids"][n_sc_tr : n_sc_tr + p0.shape[0]].to(device),
                vis_bundle["prov_ids"][n_sc_tr : n_sc_tr + p0.shape[0]].to(device),
                vis_bundle["valid_mask"][n_sc_tr : n_sc_tr + p0.shape[0]].to(device),
            )
            vsk, _ = model(xtp, tsp, 16, 16, cond=cp, cond_valid_mask=mp, find_enabled=False, scene_cond=sc1.scene_tokens, scene_valid_mask=sc1.scene_mask, scene_global=sc1.scene_global, scene_scale=0.0)
            to_err = float((vsk - vb0).abs().max().item())
            assert to_err == 0.0
        vis_val_bundle = {k: v[n_sc_tr:] for k, v in vis_bundle.items()}
        spec_val_bundle = {k: v[n_sc_tr:] for k, v in spec_bundle.items()}
        scene_eval = {"zero_birth_max_err": zb_err, "toggle_off_max_err": to_err, "n_scene_trainable_params": n_sc_train_params, "scene_train_sec": round(time.perf_counter() - t_sc0, 1)}

    # ---------------- FULL REAL-IMAGE SAMPLING, LABELED SHEETS & METRICS ----------------
    n_ev = min(eval_samples, actual_va)
    ev_idx = val_indices[:n_ev]
    shuf_idx = val_indices[torch.roll(torch.arange(n_ev), shifts=1)]
    s_noise = torch.randn((n_ev, 256, 128), generator=torch.Generator().manual_seed(202601), dtype=torch.float32)

    @torch.no_grad()
    def _sample(idx_sub: torch.Tensor, noise_sub: torch.Tensor, cfg_scale: float = 3.0, find_enabled: bool = True, wrong_phase: bool = False, scene_bundle: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        outs = []
        for s0 in range(0, idx_sub.shape[0], 32):
            s1 = min(idx_sub.shape[0], s0 + 32)
            ic = idx_sub[s0:s1]
            b = ic.shape[0]
            ns = noise_sub[s0:s1].to(device)
            if find_enabled:
                fb = _assemble_coco_find_batch(ic, text_states, text_mask, cat_embs, lat_data["query_key_ids"], lat_data["obj_cat_ids"], phase_bank, device, wrong_phase=wrong_phase)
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
                    ns, 16, 16, steps=ode_steps, method="midpoint", cfg_scale=cfg_scale,
                    cond=c, uncond=uh, cond_valid_mask=m, uncond_valid_mask=um,
                    query_phases=q_ph, key_phases=k_ph, query_bound_mask=q_bm, key_bound_mask=k_bm,
                    find_enabled=find_enabled,
                    scene_cond=sc_tok, scene_valid_mask=sc_msk, scene_global=sc_glb,
                    scene_scale=1.0 if scene_bundle is not None else 0.0,
                )
            outs.append(tok.float().cpu())
        return torch.cat(outs, dim=0)

    print(f"[C005 EVAL] Decoding {n_ev} flagship COCO-256 images...", flush=True)
    tok_g1 = _sample(ev_idx, s_noise, cfg_scale=1.0, find_enabled=True)
    tok_g3 = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=True)
    tok_shuf = _sample(shuf_idx, s_noise, cfg_scale=3.0, find_enabled=True)
    tok_off = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=False)
    tok_wrg = _sample(ev_idx[:64], s_noise[:64], cfg_scale=3.0, find_enabled=True, wrong_phase=True)

    tok_spec = tok_vis = tok_vis_find = tok_spec_find = None
    if spec_val_bundle is not None and vis_val_bundle is not None:
        tok_spec = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=False, scene_bundle=spec_val_bundle)
        tok_vis = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=False, scene_bundle=vis_val_bundle)
        tok_spec_find = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=True, scene_bundle=spec_val_bundle)
        tok_vis_find = _sample(ev_idx, s_noise, cfg_scale=3.0, find_enabled=True, scene_bundle=vis_val_bundle)

    vae = Flux2VAEWrapper(device=device)
    def _dec(toks: torch.Tensor) -> torch.Tensor:
        lat = unpatchify_latents(toks.float(), grid_size=16, channels=32, patch_size=2)
        return vae.decode_latents_uint8(lat * ch_std + ch_mean, batch_size=16)

    imgs_g1, imgs_g3, imgs_shuf, imgs_off, imgs_wrg = _dec(tok_g1), _dec(tok_g3), _dec(tok_shuf), _dec(tok_off), _dec(tok_wrg)
    imgs_spec = _dec(tok_spec) if tok_spec is not None else None
    imgs_vis = _dec(tok_vis) if tok_vis is not None else None
    imgs_spec_find = _dec(tok_spec_find) if tok_spec_find is not None else None
    imgs_vis_find = _dec(tok_vis_find) if tok_vis_find is not None else None
    real_val_u8 = lat_data["val_images_uint8"][:n_ev]
    vae.unload()

    k_vis = min(8, imgs_wrg.shape[0])
    r_lbls = [f"#{i + 1}" for i in range(k_vis)]
    saved_pngs = [
        save_image_grid(imgs_g3[:16], out_dir / "samples_cfg3.png", nrow=4, title="C005 Flagship UnifiedFlowDiT-Base (d=768, 50k COCO) | FIND_ON | CFG=3.0"),
        save_labeled_comparison_grid(
            None,
            out_dir / "c005_flagship_find_ablation_labeled.png",
            col_labels=["Ground Truth", "Flagship FIND_ON\n(Matched BBox Phase)", "Flagship FIND_OFF\n(No Spatial Phase)", "Flagship WRONG_PHASE\n(Shifted Slot +1)"],
            columns=[real_val_u8[:k_vis], imgs_g3[:k_vis], imgs_off[:k_vis], imgs_wrg[:k_vis]],
            row_labels=r_lbls,
            title="C005 Flagship d=768 Unit-Carrier Rotary FIND Causal Ablation (COCO-256)",
        ),
    ]
    if imgs_spec is not None and imgs_vis is not None and imgs_vis_find is not None:
        saved_pngs.append(
            save_labeled_comparison_grid(
                None,
                out_dir / "c005_flagship_scene_doc_labeled.png",
                col_labels=["Ground Truth", "Flagship SPEC_T2I\n(0 Img, 0 BBox)", "Flagship VISION_ON\n(0 BBox)", "Flagship VISION\n+ FIND_ON"],
                columns=[real_val_u8[:k_vis], imgs_spec[:k_vis], imgs_vis[:k_vis], imgs_vis_find[:k_vis]],
                row_labels=r_lbls,
                title="C005 Flagship d=768 Co-Trained Lucia 2B SceneDoc Conditioning (COCO-256)",
            )
        )

    eval_metrics: Dict[str, Any] = {
        "steps": steps,
        "train_sec": train_sec,
        "final_train_loss": round(float(np.mean(losses[-100:])), 5),
        "val_v_mse": find_eval["find_on_v_mse"],
        "n_train": actual_tr,
        "n_eval": n_ev,
        **scene_eval,
    }
    try:
        from geofractal.router.prefab.agatha_v2.metrics import ClipJudge, frechet_distance, gaussian_stats, inception_extractor, kernel_inception_distance

        inc = inception_extractor(device=str(device))
        def _ext(u8: torch.Tensor) -> torch.Tensor:
            return torch.cat([inc(u8[i : i + 32]).cpu() for i in range(0, u8.shape[0], 32)], dim=0)
        f_real = _ext(real_val_u8)
        mu_r, sig_r = gaussian_stats(f_real)
        ksub = min(250, n_ev)
        def _fk(u8: torch.Tensor):
            f = _ext(u8)
            return round(frechet_distance(mu_r, sig_r, *gaussian_stats(f)), 3), round(kernel_inception_distance(f_real, f, subsets=50, subset_size=ksub)["kid_mean"], 5)

        eval_metrics["fid_cfg1"], _ = _fk(imgs_g1)
        eval_metrics["fid_cfg3"], eval_metrics["kid_cfg3"] = _fk(imgs_g3)
        eval_metrics["fid_scene_off"], eval_metrics["kid_scene_off"] = _fk(imgs_off)
        if imgs_spec is not None:
            eval_metrics["fid_spec_t2i"], eval_metrics["kid_spec_t2i"] = _fk(imgs_spec)
            eval_metrics["fid_vision_on"], eval_metrics["kid_vision_on"] = _fk(imgs_vis)
            eval_metrics["fid_spec_t2i_find_on"], eval_metrics["kid_spec_t2i_find_on"] = _fk(imgs_spec_find)
            eval_metrics["fid_vision_on_find_on"], eval_metrics["kid_vision_on_find_on"] = _fk(imgs_vis_find)
        del inc

        judge = ClipJudge(device=str(device))
        val_caps = [lat_data["captions"][int(i)] for i in ev_idx]
        eval_metrics["clip_cfg1"] = round(float(judge.clip_score(imgs_g1, val_caps)["mean"]), 3)
        eval_metrics["clip_cfg3"] = round(float(judge.clip_score(imgs_g3, val_caps)["mean"]), 3)
        eval_metrics["grounding_cfg3"] = round(float(judge.paired_grounding(imgs_g3, imgs_shuf, real_val_u8)["mean"]), 4)
        k64 = imgs_wrg.shape[0]
        find_eval["find_on_grounding"] = round(float(judge.paired_grounding(imgs_g3[:k64], imgs_shuf[:k64], real_val_u8[:k64])["mean"]), 4)
        find_eval["find_off_grounding"] = round(float(judge.paired_grounding(imgs_off[:k64], imgs_shuf[:k64], real_val_u8[:k64])["mean"]), 4)
        find_eval["wrong_phase_grounding"] = round(float(judge.paired_grounding(imgs_wrg, imgs_shuf[:k64], real_val_u8[:k64])["mean"]), 4)
        if imgs_spec is not None:
            eval_metrics["clip_scene_off"] = round(float(judge.clip_score(imgs_off, val_caps)["mean"]), 3)
            eval_metrics["clip_spec_t2i"] = round(float(judge.clip_score(imgs_spec, val_caps)["mean"]), 3)
            eval_metrics["clip_vision_on"] = round(float(judge.clip_score(imgs_vis, val_caps)["mean"]), 3)
            eval_metrics["clip_spec_t2i_find_on"] = round(float(judge.clip_score(imgs_spec_find, val_caps)["mean"]), 3)
            eval_metrics["clip_vision_on_find_on"] = round(float(judge.clip_score(imgs_vis_find, val_caps)["mean"]), 3)
            eval_metrics["grounding_scene_off"] = round(float(judge.paired_grounding(imgs_off, imgs_shuf, real_val_u8)["mean"]), 4)
            eval_metrics["grounding_spec_t2i"] = round(float(judge.paired_grounding(imgs_spec, imgs_shuf, real_val_u8)["mean"]), 4)
            eval_metrics["grounding_vision_on"] = round(float(judge.paired_grounding(imgs_vis, imgs_shuf, real_val_u8)["mean"]), 4)
            eval_metrics["grounding_vision_on_find_on"] = round(float(judge.paired_grounding(imgs_vis_find, imgs_shuf, real_val_u8)["mean"]), 4)
        del judge
    except Exception as exc:
        eval_metrics["metrics_error"] = str(exc)

    enc_spec = ENCODER_SPECS[args.encoder_key]
    n_total_params = sum(p.numel() for p in model.parameters())
    receipt = {
        "experiment": "C005_flagship_unified_flow_dit_base_coco256",
        "encoder_key": args.encoder_key,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "n_trunk_params": n_trunk_params,
        "n_total_params": n_total_params,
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
        grid_size=16,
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
        latent_mean=lat_data["latent_mean"].float().tolist(),
        latent_std=lat_data["latent_std"].float().tolist(),
        track_name="coco256_flagship_base",
    )
    receipt["hf_bundle_dir"] = str(bundle_dir)
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[C005 COMPLETE] {json.dumps(eval_metrics)} | FIND={json.dumps(find_eval)}", flush=True)

    if args.push_hf and not args.smoke:
        url = upload_hf_automodel(bundle_dir, args.hf_repo)
        print(f"[HF UPLOAD OK] {url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
