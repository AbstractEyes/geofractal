#!/usr/bin/env python3
"""
Lucia Symbolic Scene Document Tool & Secondary Scene Conditioning Proof (`M013`)
================================================================================

A compact, standalone tool engineered specifically for Lucia v1.2's vision-language
symbolic-image grammar (`16` ordered steps + `4` wordings + `[record|chain|unknown]` Q&A)
— capabilities that a blind, non-generative T5 encoder structurally cannot perform:

Subcommands:
  1. `inspect`:   Parse raw Lucia text (or a text file) into its 5-facet Pentachoron
                  breakdown (`ENTITY`, `LAYOUT`, `OPTICS`, `AFFECT`, `VERIFY`), provenance
                  stats, and BBox-free spatial zone hints (CPU, zero GPU needed).
  2. `extract`:   Show Lucia v1.2 (`0.8B`/`2B`/`4B`/`9B`) real images (a folder, a file,
                  or streaming `COCO-256`) or terse prompts, next-token predict organized
                  Lucia scene documents, and save structured JSONL + span-aligned hidden-state
                  `.pt` bundles (zero BOS dilution, `[unknown]` strictly abstained).
  3. `train-secondary`:
                  Controlled real-image proof attaching `LuciaSceneDocumentEncoder` +
                  `ZeroBornSceneConditioningBlock` onto our ALREADY-PUBLISHED frozen
                  `AbstractPhil/unified-flow-dit-coco256-lucia-0.8b-v1.2` trunk (excluding
                  `caption:` from the secondary document so ZERO duplicate-caption shortcut
                  exists!). Evaluates `SCENE_ON` vs `SCENE_OFF` (exact `0.0` parity) vs
                  `SCENE_SHUFFLED` (failing control) vs `FACET_ABLATION` vs `FACET_SWAP`
                  (`ENTITY+LAYOUT` from Scene A + `OPTICS+AFFECT` from Scene B), saves real
                  decoded PNG contact sheets, and exports a live HF `AutoModel` bundle.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from geofractal.model.unified_flow_dit.hf_export import export_hf_automodel, upload_hf_automodel
from geofractal.model.unified_flow_dit.kl_specialist import make_scoped_adamw
from geofractal.model.unified_flow_dit.lucia_scene import (
    FACET_TO_ID,
    LUCIA_FACETS,
    LuciaSceneDocument,
    LuciaSceneDocumentEncoder,
    LuciaSceneDocumentEncoderConfig,
    LuciaVisionDocumentExtractor,
    extract_spatial_zones,
    parse_lucia_document,
)
from geofractal.model.unified_flow_dit.real_image_pipeline import (
    FLUX2_VAE_ID,
    Flux2VAEWrapper,
    FrozenTextEncoderWrapper,
    center_crop_resize_pil,
    patchify_latents,
    save_image_grid,
    unpatchify_latents,
)


def _cosine_lr(step: int, total: int, base_lr: float) -> float:
    warm = min(300, max(10, total // 15))
    if step < warm:
        return base_lr * float(step + 1) / float(warm)
    p = float(step - warm) / float(max(1, total - warm))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


# ------------------------------------------------------------------ Subcommand 1: inspect (CPU)
def cmd_inspect(args: argparse.Namespace) -> int:
    raw = Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read()
    doc = parse_lucia_document(raw, depth=args.depth)
    facets = doc.facet_summary(include_unknown=False)
    zones = extract_spatial_zones(doc, grid_size=16)
    summary = {
        "well_formed": doc.is_well_formed,
        "n_thoughts": len(doc.thoughts),
        "steps": [t.step for t in doc.thoughts],
        "wordings": sorted(doc.wordings.keys()),
        "questions_by_provenance": {
            k: sum(1 for q in doc.questions if q.needs == k) for k in ("record", "chain", "unknown")
        },
        "pentachoron_facets": facets,
        "spatial_zone_hits": [{"role": h["role"], "zone": h["zone"], "text": h["text"]} for h in zones["hits"]],
    }
    print(json.dumps(summary, indent=2))
    return 0


# ------------------------------------------------------------------ Subcommand 2: extract (GPU/CPU)
def cmd_extract(args: argparse.Namespace) -> int:
    from PIL import Image

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = LuciaVisionDocumentExtractor(model_key=args.lucia_model, device=device)

    docs: List[LuciaSceneDocument] = []
    sources: List[str] = []

    if args.spec:
        doc = extractor.predict_document_from_spec(args.spec, depth=args.depth, full=True, max_new_tokens=args.max_new_tokens)
        docs.append(doc)
        sources.append(f"spec:{args.spec[:80]}")
    else:
        img_paths: List[Path] = []
        p = Path(args.images)
        if p.is_file():
            img_paths = [p]
        else:
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
                img_paths.extend(sorted(p.glob(ext)))
        img_paths = img_paths[: args.limit]
        pil_imgs = [Image.open(ip).convert("RGB") for ip in img_paths]
        docs = extractor.predict_documents_from_images_batch(
            pil_imgs, depth=args.depth, full=True, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
        )
        sources = [str(ip) for ip in img_paths]

    # Save structured JSONL
    jsonl_path = out_dir / "lucia_documents.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for src, doc in zip(sources, docs):
            rec = doc.to_dict()
            rec["source"] = src
            rec["well_formed"] = doc.is_well_formed
            fh.write(json.dumps(rec) + "\n")

    # Encode span-aligned section bundle in a single pass
    bundle = extractor.encode_documents_to_section_bundle(
        docs, max_sections=args.max_sections, exclude_wordings=tuple(w for w in args.exclude_wordings.split(",") if w)
    )
    bundle_path = out_dir / "lucia_scene_bundle.pt"
    torch.save({"sources": sources, "lucia_model": args.lucia_model, **bundle}, bundle_path)
    extractor.unload()

    n_ok = sum(1 for d in docs if d.is_well_formed)
    mean_secs = float(bundle["valid_mask"].sum(dim=1).float().mean().item()) if docs else 0.0
    print(f"[LUCIA EXTRACT] {len(docs)} docs ({n_ok}/{len(docs)} well-formed, avg {mean_secs:.1f} active non-unknown sections)")
    print(f"  JSONL  -> {jsonl_path}")
    print(f"  Bundle -> {bundle_path}")
    if docs:
        print("\n--- SAMPLE LUCIA READING (#0) ---\n" + docs[0].raw_text[:1200])
    return 0


# ------------------------------------------------------------------ Subcommand 3: train-secondary (Live GPU Proof)
def _build_coco_lucia_scene_cache(
    cache_dir: Path,
    lucia_model: str,
    n_train: int,
    n_val: int,
    depth: str,
    gen_batch_size: int,
    max_sections: int,
    device: torch.device,
) -> Path:
    """Stream real COCO-256 images -> FLUX.2 VAE latents -> Lucia vision-predicted organized scene
    documents -> span-aligned section embeddings + primary bare captions (separate streams!)."""
    cache_path = cache_dir / f"coco_lucia_scene_{lucia_model}_{depth}_tr{n_train}_va{n_val}.pt"
    if cache_path.exists():
        print(f"[CACHE] Reusing existing Lucia scene cache: {cache_path}", flush=True)
        return cache_path
    cache_dir.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    from geofractal.model.unified_flow_dit.real_image_pipeline import _extract_coco_category_names, _quadrant_name

    print(f"[CACHE:LUCIA-SCENE] Streaming {n_train} train + {n_val} val real COCO-256 images...", flush=True)
    ds_tr = load_dataset("detection-datasets/coco", split="train", streaming=True)
    try:
        ds_va = load_dataset("detection-datasets/coco", split="val", streaming=True)
    except ValueError:
        ds_va = load_dataset("detection-datasets/coco", split="validation", streaming=True)
    cat_names = _extract_coco_category_names(ds_tr.features)

    pil_imgs: List[Any] = []
    short_captions: List[str] = []
    val_imgs_u8: List[torch.Tensor] = []

    def _collect(stream, limit: int, is_val: bool) -> int:
        cnt = 0
        for row in stream:
            if cnt >= limit:
                break
            im = row.get("image")
            objs = row.get("objects") or {}
            bboxes = objs.get("bbox") or []
            cats = objs.get("category") or []
            if im is None or not bboxes:
                continue
            pil_im, (x0, y0, side, _) = center_crop_resize_pil(im, size=256)
            kept = []
            for bb, cid in zip(bboxes, cats):
                bx0, by0, b2, b3 = [float(v) for v in bb]
                bx1 = b2 if b2 > bx0 else (bx0 + b2)
                by1 = b3 if b3 > by0 else (by0 + b3)
                nx0 = max(0.0, min(1.0, (bx0 - x0) / float(side)))
                ny0 = max(0.0, min(1.0, (by0 - y0) / float(side)))
                nx1 = max(0.0, min(1.0, (bx1 - x0) / float(side)))
                ny1 = max(0.0, min(1.0, (by1 - y0) / float(side)))
                area = max(0.0, nx1 - nx0) * max(0.0, ny1 - ny0)
                if area >= 0.015:
                    kept.append((area, nx0, ny0, nx1, ny1, int(cid)))
            if not kept:
                continue
            kept.sort(key=lambda t: t[0], reverse=True)
            kept = kept[:8]
            parts = []
            for _, nx0, ny0, nx1, ny1, cid in kept:
                cname = cat_names[cid] if 0 <= cid < len(cat_names) else "object"
                parts.append(f"a {cname} {_quadrant_name(0.5 * (nx0 + nx1), 0.5 * (ny0 + ny1))}")
            short_captions.append("A photograph showing " + ", ".join(parts) + ".")
            pil_imgs.append(pil_im)
            if is_val:
                val_imgs_u8.append(torch.from_numpy(np.asarray(pil_im, dtype=np.uint8)).permute(2, 0, 1))
            cnt += 1
        return cnt

    actual_tr = _collect(ds_tr, n_train, is_val=False)
    actual_va = _collect(ds_va, n_val, is_val=True)
    N = actual_tr + actual_va
    print(f"[CACHE:LUCIA-SCENE] Collected {actual_tr} train + {actual_va} val real images.", flush=True)

    # 1. Encode FLUX.2 VAE latents
    vae = Flux2VAEWrapper(device=device)
    lat_chunks = [vae.encode_pil_batch(pil_imgs[i : i + 64], batch_size=64) for i in range(0, N, 64)]
    all_lat = torch.cat(lat_chunks, dim=0)
    vae.unload()

    # 2. Let Lucia LOOK at every image and next-token predict an organized symbolic scene document!
    t0 = time.perf_counter()
    max_toks = 420 if depth == "deep" else 300
    print(f"[CACHE:LUCIA-VISION] Running {lucia_model} vision->scene document generation on {N} real images (depth={depth}, max_new_tokens={max_toks})...", flush=True)
    extractor = LuciaVisionDocumentExtractor(model_key=lucia_model, device=device)
    docs: List[LuciaSceneDocument] = []
    for s0 in range(0, N, gen_batch_size):
        s1 = min(N, s0 + gen_batch_size)
        chunk_docs = extractor.predict_documents_from_images_batch(
            pil_imgs[s0:s1], depth=depth, full=True, max_new_tokens=max_toks, batch_size=gen_batch_size
        )
        docs.extend(chunk_docs)
        if s1 % max(gen_batch_size * 4, 64) == 0 or s1 == N:
            el = time.perf_counter() - t0
            n_ok = sum(1 for d in docs if d.is_well_formed)
            print(f"  Lucia read {s1}/{N} images ({n_ok}/{s1} well-formed, {s1/max(el,1e-6):.2f} img/s, {el:.0f}s)", flush=True)

    # 3. Single-pass span-aligned hidden-state extraction (EXCLUDING `caption:` -> zero duplicate-caption shortcut!)
    print("[CACHE:LUCIA-ENCODE] Extracting span-aligned section hidden states (excluding caption, abstaining on [unknown])...", flush=True)
    sec_bundle = extractor.encode_documents_to_section_bundle(
        docs, max_sections=max_sections, exclude_wordings=("caption",), include_unknown=False, batch_size=32
    )
    extractor.unload()

    # 4. Also encode the primary bare captions (using exact same FrozenTextEncoderWrapper as C003!)
    print("[CACHE:PRIMARY-TEXT] Encoding primary bare captions with FrozenTextEncoderWrapper...", flush=True)
    txt_enc = FrozenTextEncoderWrapper(lucia_model, device=device, max_len=80)
    cap_states, cap_mask = txt_enc.encode_texts(short_captions, batch_size=64)
    null_h, null_m = txt_enc.encode_texts([""], batch_size=1)
    txt_enc.unload()

    # Stats on Lucia's generated documents
    n_well_formed = sum(1 for d in docs if d.is_well_formed)
    facet_counts = {f: 0 for f in LUCIA_FACETS}
    prov_counts = {"record": 0, "chain": 0, "unknown": 0}
    for d in docs:
        fs = d.facet_summary(include_unknown=False)
        for f in LUCIA_FACETS:
            if fs[f]:
                facet_counts[f] += 1
        for q in d.questions:
            if q.needs in prov_counts:
                prov_counts[q.needs] += 1

    payload = {
        "lucia_model": lucia_model,
        "depth": depth,
        "n_train": actual_tr,
        "n_val": actual_va,
        "latents": all_lat,  # un-normalized fp16 [N, 32, 32, 32]
        "cap_states": cap_states,
        "cap_mask": cap_mask,
        "null_states": null_h[0],
        "null_mask": null_m[0],
        "short_captions": short_captions,
        "lucia_raw_docs": [d.raw_text for d in docs],
        "lucia_doc_stats": {
            "n_total": N,
            "well_formed_rate": round(n_well_formed / max(1, N), 4),
            "mean_active_sections": round(float(sec_bundle["valid_mask"].sum(dim=1).float().mean().item()), 2),
            "facet_coverage": {k: round(v / max(1, N), 4) for k, v in facet_counts.items()},
            "qa_provenance_counts": prov_counts,
            "gen_sec": round(time.perf_counter() - t0, 1),
        },
        "val_images_uint8": torch.stack(val_imgs_u8, dim=0) if val_imgs_u8 else None,
        **sec_bundle,
    }
    torch.save(payload, cache_path)
    print(f"[CACHE:LUCIA-SCENE] Saved -> {cache_path} | stats={json.dumps(payload['lucia_doc_stats'])}", flush=True)
    return cache_path


def cmd_train_secondary(args: argparse.Namespace) -> int:
    from transformers import AutoModel
    from geofractal.model.unified_flow_dit.flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    n_train = 64 if args.smoke else args.n_train
    n_val = 16 if args.smoke else args.n_val
    steps = 30 if args.smoke else args.steps
    eval_samples = 16 if args.smoke else args.eval_samples
    ode_steps = 8 if args.smoke else args.ode_steps

    cache_path = _build_coco_lucia_scene_cache(
        cache_dir=cache_dir,
        lucia_model=args.lucia_model,
        n_train=n_train,
        n_val=n_val,
        depth=args.depth,
        gen_batch_size=args.gen_batch_size,
        max_sections=args.max_sections,
        device=device,
    )
    data = torch.load(cache_path, map_location="cpu", weights_only=False)
    actual_tr = int(data["n_train"])
    actual_va = int(data["n_val"])

    # Load our ALREADY-PUBLISHED C003 frozen trunk weights into the latest local UnifiedFlowDiT class!
    print(f"[TRUNK] Loading published base trunk: {args.base_repo}", flush=True)
    hf_wrap = AutoModel.from_pretrained(args.base_repo, trust_remote_code=True)
    cfg = hf_wrap.config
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
    )
    trunk = UnifiedFlowDiT(dit_cfg).to(device)
    trunk.load_state_dict(hf_wrap.model.state_dict(), strict=True)
    del hf_wrap
    ch_mean = torch.tensor(cfg.latent_mean, dtype=torch.float32).view(1, 32, 1, 1)
    ch_std = torch.tensor(cfg.latent_std, dtype=torch.float32).view(1, 32, 1, 1)

    all_lat_norm = (data["latents"].float() - ch_mean) / ch_std
    all_tokens = patchify_latents(all_lat_norm, patch_size=2).to(torch.float16)
    del all_lat_norm

    cap_states = data["cap_states"]
    cap_mask = data["cap_mask"]
    null_h = data["null_states"].float().to(device)
    null_m = data["null_mask"].bool().to(device)
    sec_embs = data["section_embs"]
    role_ids = data["role_ids"]
    facet_ids = data["facet_ids"]
    prov_ids = data["prov_ids"]
    sec_mask = data["valid_mask"]

    # Freeze base trunk completely & attach compact LuciaSceneDocumentEncoder + Zero-Born Secondary Conditioners
    trunk.freeze_trunk()
    trunk.eval()
    enc_cfg = LuciaSceneDocumentEncoderConfig(
        input_dim=int(sec_embs.shape[-1]),
        scene_dim=int(args.scene_dim),
        num_layers=int(args.scene_layers),
        num_heads=int(trunk.config.num_heads),
        mlp_ratio=2.0,
    )
    scene_layers = list(range(trunk.config.num_layers)) if args.all_layers else list(trunk.config.find_layers)
    trunk.attach_scene_encoder(enc_cfg, layer_indices=scene_layers)
    n_trainable = trunk.unfreeze_scene_conditioning()
    n_trunk_total = sum(p.numel() for p in trunk.parameters())
    print(
        f"[SECONDARY] Attached LuciaSceneDocumentEncoder ({sum(p.numel() for p in trunk.scene_encoder.parameters())/1e6:.2f}M) "
        f"+ ZeroBornSceneConditioners on layers {scene_layers} | trainable={n_trainable/1e6:.2f}M / total={n_trunk_total/1e6:.2f}M",
        flush=True,
    )

    # Verify strict F3 Zero-Birth (0.0 exact parity with base trunk before step 1!)
    val_indices = torch.arange(actual_tr, actual_tr + actual_va)
    ev_gen = torch.Generator().manual_seed(7777)
    val_noise_all = torch.randn((actual_va, 256, 128), generator=ev_gen, dtype=torch.float32)
    val_t_all = torch.rand((actual_va,), generator=ev_gen, dtype=torch.float32).clamp(0.02, 0.98)

    with torch.no_grad():
        p_idx = val_indices[: min(8, actual_va)]
        x0_p = all_tokens[p_idx].to(device, dtype=torch.float32)
        ns_p = val_noise_all[: p_idx.shape[0]].to(device)
        ts_p = val_t_all[: p_idx.shape[0]].to(device)
        xt_p = (1.0 - ts_p[:, None, None]) * x0_p + ts_p[:, None, None] * ns_p
        cp, mp = cap_states[p_idx].to(device, dtype=torch.float32), cap_mask[p_idx].to(device)
        sc_p = trunk.encode_scene_bundle(
            sec_embs[p_idx].to(device, dtype=torch.float32),
            role_ids[p_idx].to(device),
            facet_ids[p_idx].to(device),
            prov_ids[p_idx].to(device),
            sec_mask[p_idx].to(device),
        )
        v_base_p, _ = trunk(xt_p, ts_p, 16, 16, cond=cp, cond_valid_mask=mp, find_enabled=False, scene_cond=None)
        v_born_p, _ = trunk(
            xt_p, ts_p, 16, 16, cond=cp, cond_valid_mask=mp, find_enabled=False,
            scene_cond=sc_p.scene_tokens, scene_valid_mask=sc_p.scene_mask, scene_global=sc_p.scene_global, scene_scale=1.0,
        )
        zero_birth_err = float((v_born_p - v_base_p).abs().max().item())
        print(f"[GATE:ZERO-BIRTH] max |v_born - v_base| = {zero_birth_err}", flush=True)
        assert zero_birth_err == 0.0, f"Zero-birth violated: {zero_birth_err}"

    # Train ONLY the secondary Lucia scene encoder & zero-born adapters (Audited F12 Scoped Matrix AdamW)
    opt = make_scoped_adamw(trunk, lr=args.lr, wd_matrix=0.1)
    gen = torch.Generator().manual_seed(1000 + args.seed)
    t_train0 = time.perf_counter()
    losses: List[float] = []

    for step in range(steps):
        lr_cur = _cosine_lr(step, steps, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        idx = torch.randint(0, actual_tr, (min(args.batch_size, actual_tr),), generator=gen)
        B_cur = idx.shape[0]
        x0 = all_tokens[idx].to(device, dtype=torch.float32, non_blocking=True)
        c = cap_states[idx].to(device, dtype=torch.float32, non_blocking=True)
        m = cap_mask[idx].to(device, non_blocking=True)

        # Independent dropout: 10% drop primary caption, 10% drop secondary scene, 10% drop random facet
        drop_cap = (torch.rand((B_cur,), generator=gen) < 0.10).to(device)
        drop_scene = (torch.rand((B_cur,), generator=gen) < 0.10).to(device)
        c = torch.where(drop_cap[:, None, None], null_h[None].expand(B_cur, -1, -1), c)
        m = torch.where(drop_cap[:, None], null_m[None].expand(B_cur, -1), m)

        # Random facet dropout (p=0.10 per facet) teaches independent 5-facet Pentachoron disentanglement!
        f_scales = (torch.rand((B_cur, 5), generator=gen) > 0.10).float().to(device)
        f_scales = torch.where(f_scales.sum(dim=-1, keepdim=True) > 0, f_scales, torch.ones_like(f_scales))

        s_embs = sec_embs[idx].to(device, dtype=torch.float32, non_blocking=True)
        r_ids = role_ids[idx].to(device, non_blocking=True)
        f_ids = facet_ids[idx].to(device, non_blocking=True)
        p_ids = prov_ids[idx].to(device, non_blocking=True)
        s_msk = sec_mask[idx].to(device, non_blocking=True) & (~drop_scene[:, None])

        trunk.scene_encoder.train()
        trunk.scene_conditioners.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            sc = trunk.encode_scene_bundle(s_embs, r_ids, f_ids, p_ids, s_msk, facet_scales=f_scales)
            out = trunk.rectified_flow_loss(
                x0, 16, 16, cond=c, cond_valid_mask=m, x0_weight=0.1, find_enabled=False,
                t_sampling="logit_normal",
                scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global, scene_scale=1.0,
            )
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in trunk.parameters() if p.requires_grad], 1.0)
        opt.step()

        losses.append(float(loss.item()))
        if (step + 1) % max(250, steps // 10) == 0 or step == 0 or (step + 1) == steps:
            el = time.perf_counter() - t_train0
            print(
                f"  step {step+1:5d}/{steps} | loss={np.mean(losses[-50:]):.4f} | v={float(out['v_loss'].item()):.4f} "
                f"| {(step+1)/max(el,1e-6):.1f} st/s | {el:.0f}s",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = round(time.perf_counter() - t_train0, 1)
    trunk.eval()

    # ---------------- CAUSAL EVALUATION: SCENE_ON vs SCENE_OFF vs SCENE_SHUFFLED vs FACET_ABLATION ----------------
    with torch.no_grad():
        sc_p2 = trunk.encode_scene_bundle(
            sec_embs[p_idx].to(device, dtype=torch.float32),
            role_ids[p_idx].to(device), facet_ids[p_idx].to(device), prov_ids[p_idx].to(device), sec_mask[p_idx].to(device),
        )
        v_skip_p, _ = trunk(
            xt_p, ts_p, 16, 16, cond=cp, cond_valid_mask=mp, find_enabled=False,
            scene_cond=sc_p2.scene_tokens, scene_valid_mask=sc_p2.scene_mask, scene_global=sc_p2.scene_global, scene_scale=0.0,
        )
        toggle_off_err = float((v_skip_p - v_base_p).abs().max().item())
        print(f"[GATE:TOGGLE-OFF] max |v_scale0 - v_base| = {toggle_off_err}", flush=True)
        assert toggle_off_err == 0.0

    @torch.no_grad()
    def _eval_val_mse(scene_scale: float = 1.0, shuffle_scene: bool = False, drop_facet: Optional[str] = None) -> float:
        mses = []
        shuf_order = torch.roll(val_indices, shifts=max(1, actual_va // 3))
        for s0 in range(0, actual_va, 32):
            s1 = min(actual_va, s0 + 32)
            idx = val_indices[s0:s1]
            s_idx = shuf_order[s0:s1] if shuffle_scene else idx
            x0 = all_tokens[idx].to(device, dtype=torch.float32)
            ns = val_noise_all[s0:s1].to(device)
            ts = val_t_all[s0:s1].to(device)
            c = cap_states[idx].to(device, dtype=torch.float32)
            m = cap_mask[idx].to(device)
            fs = None
            if drop_facet is not None:
                fs = torch.ones((5,), device=device, dtype=torch.float32)
                fs[FACET_TO_ID[drop_facet]] = 0.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if scene_scale == 0.0:
                    r = trunk.rectified_flow_loss(
                        x0, 16, 16, cond=c, cond_valid_mask=m, x0_weight=0.0, find_enabled=False, t=ts, noise=ns,
                    )
                else:
                    sc = trunk.encode_scene_bundle(
                        sec_embs[s_idx].to(device, dtype=torch.float32),
                        role_ids[s_idx].to(device), facet_ids[s_idx].to(device), prov_ids[s_idx].to(device), sec_mask[s_idx].to(device),
                        facet_scales=fs,
                    )
                    r = trunk.rectified_flow_loss(
                        x0, 16, 16, cond=c, cond_valid_mask=m, x0_weight=0.0, find_enabled=False, t=ts, noise=ns,
                        scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global, scene_scale=scene_scale,
                    )
            mses.append(float(r["v_loss"].item()))
        return round(float(np.mean(mses)), 5)

    mse_on = _eval_val_mse(scene_scale=1.0, shuffle_scene=False)
    mse_off = _eval_val_mse(scene_scale=0.0, shuffle_scene=False)
    mse_shuf = _eval_val_mse(scene_scale=1.0, shuffle_scene=True)
    facet_drop_mse = {f: _eval_val_mse(scene_scale=1.0, drop_facet=f) for f in LUCIA_FACETS}
    # Measure 5-facet Pentachoron simplex volume on validation Lucia documents
    with torch.no_grad():
        sc_va = trunk.encode_scene_bundle(
            sec_embs[val_indices[: min(64, actual_va)]].to(device, dtype=torch.float32),
            role_ids[val_indices[: min(64, actual_va)]].to(device),
            facet_ids[val_indices[: min(64, actual_va)]].to(device),
            prov_ids[val_indices[: min(64, actual_va)]].to(device),
            sec_mask[val_indices[: min(64, actual_va)]].to(device),
        )
        mean_simplex_vol = round(float(LuciaSceneDocumentEncoder.facet_simplex_volume(sc_va.facet_tokens).mean().item()), 5)

    print(
        f"[VAL SCENE] ON={mse_on} | OFF={mse_off} | SHUFFLED={mse_shuf} | "
        f"delta(ON-OFF)={mse_on - mse_off:+.5f} | delta(SHUF-ON)={mse_shuf - mse_on:+.5f} | "
        f"pentachoron_vol={mean_simplex_vol}",
        flush=True,
    )
    print(f"[FACET DROP MSE] {json.dumps(facet_drop_mse)}", flush=True)

    # ---------------- DECODE REAL 256x256 SAMPLES: SCENE_ON vs SCENE_OFF vs SCENE_SHUFFLED vs FACET_SWAP ----------------
    n_ev = min(eval_samples, actual_va)
    ev_idx = val_indices[:n_ev]
    shuf_ev = val_indices[torch.roll(torch.arange(n_ev), shifts=max(1, n_ev // 3))]
    s_gen = torch.Generator().manual_seed(202612)
    s_noise = torch.randn((n_ev, 256, 128), generator=s_gen, dtype=torch.float32)

    @torch.no_grad()
    def _sample(idx_cap: torch.Tensor, idx_scene: Optional[torch.Tensor], noise_sub: torch.Tensor, scene_scale: float = 1.0, swap_optics_from: Optional[torch.Tensor] = None) -> torch.Tensor:
        outs = []
        for s0 in range(0, idx_cap.shape[0], 32):
            s1 = min(idx_cap.shape[0], s0 + 32)
            ic = idx_cap[s0:s1]
            b = ic.shape[0]
            ns = noise_sub[s0:s1].to(device)
            c = cap_states[ic].to(device, dtype=torch.float32)
            m = cap_mask[ic].to(device)
            uh = null_h[None].expand(b, -1, -1)
            um = null_m[None].expand(b, -1)
            sc_tok = sc_msk = sc_glb = None
            if idx_scene is not None and scene_scale != 0.0:
                isc = idx_scene[s0:s1]
                sc_a = trunk.encode_scene_bundle(
                    sec_embs[isc].to(device, dtype=torch.float32),
                    role_ids[isc].to(device), facet_ids[isc].to(device), prov_ids[isc].to(device), sec_mask[isc].to(device),
                )
                if swap_optics_from is not None:
                    isw = swap_optics_from[s0:s1]
                    sc_b = trunk.encode_scene_bundle(
                        sec_embs[isw].to(device, dtype=torch.float32),
                        role_ids[isw].to(device), facet_ids[isw].to(device), prov_ids[isw].to(device), sec_mask[isw].to(device),
                    )
                    sc_a = LuciaSceneDocumentEncoder.compose_facets(sc_a, sc_b, from_b_facets=("optics", "affect"))
                sc_tok, sc_msk, sc_glb = sc_a.scene_tokens, sc_a.scene_mask, sc_a.scene_global
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                tok = trunk.cfg_sample(
                    ns, 16, 16, steps=ode_steps, method="midpoint", cfg_scale=3.0,
                    cond=c, uncond=uh, cond_valid_mask=m, uncond_valid_mask=um,
                    find_enabled=False,
                    scene_cond=sc_tok, scene_valid_mask=sc_msk, scene_global=sc_glb, scene_scale=scene_scale,
                )
            outs.append(tok.float().cpu())
        return torch.cat(outs, dim=0)

    print(f"[EVAL] Sampling {n_ev} real images (SCENE_ON, SCENE_OFF, SCENE_SHUFFLED, + FACET_SWAP)...", flush=True)
    tok_on = _sample(ev_idx, ev_idx, s_noise, scene_scale=1.0)
    tok_off = _sample(ev_idx, None, s_noise, scene_scale=0.0)
    tok_shuf = _sample(ev_idx, shuf_ev, s_noise, scene_scale=1.0)
    tok_cap_shuf = _sample(shuf_ev, shuf_ev, s_noise, scene_scale=1.0)
    k_swap = min(8, n_ev)
    tok_swap = _sample(ev_idx[:k_swap], ev_idx[:k_swap], s_noise[:k_swap], scene_scale=1.0, swap_optics_from=shuf_ev[:k_swap])

    vae = Flux2VAEWrapper(device=device)
    def _dec(toks: torch.Tensor) -> torch.Tensor:
        lat = unpatchify_latents(toks.float(), grid_size=16, channels=32, patch_size=2)
        return vae.decode_latents_uint8(lat * ch_std + ch_mean, batch_size=16)

    imgs_on = _dec(tok_on)
    imgs_off = _dec(tok_off)
    imgs_shuf = _dec(tok_shuf)
    imgs_cap_shuf = _dec(tok_cap_shuf)
    imgs_swap = _dec(tok_swap)
    real_val_u8 = data["val_images_uint8"][:n_ev]
    vae.unload()

    # Save visual proof sheets:
    # 1) 8 rows x [GT | SCENE_ON (Lucia Doc) | SCENE_OFF (Caption-Only Base) | SCENE_SHUFFLED (Wrong Doc)]
    panel = []
    for i in range(min(8, n_ev)):
        panel.extend([real_val_u8[i], imgs_on[i], imgs_off[i], imgs_shuf[i]])
    # 2) 8 rows x [Scene A GT | Scene B GT (Optics+Affect Donor) | Scene A ON | Hybrid A(Entity+Layout)+B(Optics+Affect)]
    swap_panel = []
    for i in range(k_swap):
        b_rel = int((shuf_ev[i] - actual_tr).item())
        swap_panel.extend([real_val_u8[i], real_val_u8[b_rel], imgs_on[i], imgs_swap[i]])

    saved_pngs = [
        save_image_grid(imgs_on[:16], out_dir / "samples_scene_on.png", nrow=4),
        save_image_grid(imgs_off[:16], out_dir / "samples_scene_off.png", nrow=4),
        save_image_grid(torch.stack(panel, dim=0), out_dir / "lucia_scene_ablation_gt_on_off_shuf.png", nrow=4),
        save_image_grid(torch.stack(swap_panel, dim=0), out_dir / "lucia_scene_facet_swap_a_b_on_hybrid.png", nrow=4),
    ]

    # Compute Inception FID/KID + CLIP Score + Paired Grounding (SCENE_ON vs SCENE_OFF vs SCENE_SHUFFLED)
    eval_metrics: Dict[str, Any] = {
        "steps": steps,
        "train_sec": train_sec,
        "final_train_loss": round(float(np.mean(losses[-50:])), 5),
        "n_train": actual_tr,
        "n_val": actual_va,
        "n_eval": n_ev,
        "zero_birth_max_err": zero_birth_err,
        "toggle_off_max_err": toggle_off_err,
        "val_v_mse_scene_on": mse_on,
        "val_v_mse_scene_off": mse_off,
        "val_v_mse_scene_shuffled": mse_shuf,
        "val_v_mse_gain_vs_off": round(mse_off - mse_on, 5),
        "val_v_mse_penalty_shuffled": round(mse_shuf - mse_on, 5),
        "facet_drop_v_mse": facet_drop_mse,
        "pentachoron_facet_volume": mean_simplex_vol,
    }
    try:
        from geofractal.router.prefab.agatha_v2.metrics import (
            ClipJudge,
            frechet_distance,
            gaussian_stats,
            inception_extractor,
            kernel_inception_distance,
        )

        inc = inception_extractor(device=str(device))
        def _ext(u8: torch.Tensor) -> torch.Tensor:
            return torch.cat([inc(u8[i : i + 32]).cpu() for i in range(0, u8.shape[0], 32)], dim=0)

        f_real, f_on, f_off, f_sh = _ext(real_val_u8), _ext(imgs_on), _ext(imgs_off), _ext(imgs_shuf)
        mu_r, sig_r = gaussian_stats(f_real)
        eval_metrics["fid_scene_on"] = round(frechet_distance(mu_r, sig_r, *gaussian_stats(f_on)), 3)
        eval_metrics["fid_scene_off"] = round(frechet_distance(mu_r, sig_r, *gaussian_stats(f_off)), 3)
        eval_metrics["fid_scene_shuffled"] = round(frechet_distance(mu_r, sig_r, *gaussian_stats(f_sh)), 3)
        eval_metrics["kid_scene_on"] = round(kernel_inception_distance(f_real, f_on, subsets=50, subset_size=min(250, n_ev))["kid_mean"], 5)
        eval_metrics["kid_scene_off"] = round(kernel_inception_distance(f_real, f_off, subsets=50, subset_size=min(250, n_ev))["kid_mean"], 5)
        del inc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        judge = ClipJudge(device=str(device))
        val_caps = [data["short_captions"][int(i)] for i in ev_idx]
        eval_metrics["clip_scene_on"] = round(float(judge.clip_score(imgs_on, val_caps)["mean"]), 3)
        eval_metrics["clip_scene_off"] = round(float(judge.clip_score(imgs_off, val_caps)["mean"]), 3)
        eval_metrics["clip_scene_shuffled"] = round(float(judge.clip_score(imgs_shuf, val_caps)["mean"]), 3)
        # Paired visual similarity directly to ground-truth photograph (captures scene/lighting/layout fidelity beyond flat caption!)
        g_on = judge.paired_grounding(imgs_on, imgs_cap_shuf, real_val_u8)
        g_off = judge.paired_grounding(imgs_off, imgs_cap_shuf, real_val_u8)
        g_shuf = judge.paired_grounding(imgs_shuf, imgs_cap_shuf, real_val_u8)
        eval_metrics["grounding_scene_on"] = round(float(g_on["mean"]), 4)
        eval_metrics["grounding_scene_on_se"] = round(float(g_on["se"]), 4)
        eval_metrics["grounding_scene_off"] = round(float(g_off["mean"]), 4)
        eval_metrics["grounding_scene_shuffled"] = round(float(g_shuf["mean"]), 4)
        eval_metrics["grounding_lift_vs_off_pct"] = round(
            100.0 * (eval_metrics["grounding_scene_on"] - eval_metrics["grounding_scene_off"]) / max(abs(eval_metrics["grounding_scene_off"]), 1e-6), 1
        )
        del judge
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        eval_metrics["metrics_error"] = str(exc)

    receipt = {
        "experiment": "M013_lucia_scene_document_secondary_conditioning",
        "base_repo": args.base_repo,
        "lucia_model": args.lucia_model,
        "depth": args.depth,
        "scene_layers": scene_layers,
        "n_trainable_scene_params": n_trainable,
        "n_total_params": n_trunk_total,
        "lucia_doc_stats": data["lucia_doc_stats"],
        "eval": eval_metrics,
        "sample_lucia_val_doc_0": data["lucia_raw_docs"][actual_tr][:1200],
        "hf_repo": args.hf_repo,
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    bundle_dir = out_dir / "hf_bundle"
    export_hf_automodel(
        trunk,
        bundle_dir,
        grid_size=16,
        patch_side=2,
        active_objects=int(cfg.active_objects),
        receipt=receipt,
        repo_id=args.hf_repo,
        image_files=saved_pngs,
        vae_id=FLUX2_VAE_ID,
        text_encoder_id=cfg.text_encoder_id,
        lora_adapter_id=cfg.lora_adapter_id,
        latent_channels=32,
        latent_patch_size=2,
        latent_mean=list(cfg.latent_mean),
        latent_std=list(cfg.latent_std),
        track_name="coco256_lucia_scene_doc",
    )
    receipt["hf_bundle_dir"] = str(bundle_dir)
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[M013 COMPLETE] {json.dumps(eval_metrics)}", flush=True)

    if args.push_hf and not args.smoke:
        url = upload_hf_automodel(bundle_dir, args.hf_repo)
        print(f"[HF UPLOAD OK] {url}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_in = sub.add_parser("inspect", help="Parse raw Lucia reading into 5-facet Pentachoron + spatial zones")
    p_in.add_argument("--file", type=str, default="", help="Path to raw Lucia text file (default: stdin)")
    p_in.add_argument("--depth", type=str, default="medium", choices=["simple", "medium", "deep"])

    p_ex = sub.add_parser("extract", help="Run Lucia vision->scene document prediction & span encoding")
    p_ex.add_argument("--lucia-model", type=str, default="lucia_08b_v12")
    p_ex.add_argument("--images", type=str, default="", help="Image file or folder")
    p_ex.add_argument("--spec", type=str, default="", help="Picture-free prompt/spec to expand into a Lucia document")
    p_ex.add_argument("--depth", type=str, default="medium", choices=["simple", "medium", "deep"])
    p_ex.add_argument("--limit", type=int, default=16)
    p_ex.add_argument("--batch-size", type=int, default=4)
    p_ex.add_argument("--max-new-tokens", type=int, default=320)
    p_ex.add_argument("--max-sections", type=int, default=24)
    p_ex.add_argument("--exclude-wordings", type=str, default="caption")
    p_ex.add_argument("--out-dir", type=str, required=True)

    p_tr = sub.add_parser("train-secondary", help="Train & evaluate frozen-trunk secondary Lucia scene conditioning")
    p_tr.add_argument("--base-repo", type=str, default="AbstractPhil/unified-flow-dit-coco256-lucia-0.8b-v1.2")
    p_tr.add_argument("--lucia-model", type=str, default="lucia_08b_v12")
    p_tr.add_argument("--depth", type=str, default="medium", choices=["simple", "medium", "deep"])
    p_tr.add_argument("--n-train", type=int, default=1024)
    p_tr.add_argument("--n-val", type=int, default=128)
    p_tr.add_argument("--gen-batch-size", type=int, default=16)
    p_tr.add_argument("--max-sections", type=int, default=24)
    p_tr.add_argument("--scene-dim", type=int, default=512)
    p_tr.add_argument("--scene-layers", type=int, default=2)
    p_tr.add_argument("--all-layers", action="store_true")
    p_tr.add_argument("--steps", type=int, default=4000)
    p_tr.add_argument("--batch-size", type=int, default=32)
    p_tr.add_argument("--lr", type=float, default=3e-4)
    p_tr.add_argument("--eval-samples", type=int, default=128)
    p_tr.add_argument("--ode-steps", type=int, default=25)
    p_tr.add_argument("--seed", type=int, default=1)
    p_tr.add_argument("--cache-dir", type=str, default="/content/cache/m013_lucia_scene")
    p_tr.add_argument("--out-dir", type=str, default="/content/runs/m013_lucia_scene")
    p_tr.add_argument("--hf-repo", type=str, default="AbstractPhil/unified-flow-dit-coco256-lucia-0.8b-scene-doc")
    p_tr.add_argument("--push-hf", action="store_true")
    p_tr.add_argument("--smoke", action="store_true")

    args = parser.parse_args()
    if args.cmd == "inspect":
        return cmd_inspect(args)
    if args.cmd == "extract":
        return cmd_extract(args)
    return cmd_train_secondary(args)


if __name__ == "__main__":
    raise SystemExit(main())
