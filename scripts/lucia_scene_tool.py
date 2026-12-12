#!/usr/bin/env python3
"""
Lucia Symbolic Scene Document Tool & Secondary Scene Conditioning Proof (`M013` / `M014`)
=========================================================================================

A compact, standalone tool engineered specifically for Lucia v1.2's vision-language
symbolic-image grammar (`16` ordered steps + `4` wordings + `[record|chain|unknown]` Q&A)
— capabilities that a blind, non-generative T5 encoder structurally cannot perform:

Subcommands:
  1. `inspect`:   Parse raw Lucia text (or a text file) into its 5-facet Pentachoron
                  breakdown (`ENTITY`, `LAYOUT`, `OPTICS`, `AFFECT`, `VERIFY`), provenance
                  stats, and BBox-free spatial zone hints (CPU, zero GPU needed).
  2. `extract`:   Show Lucia v1.2 (`0.8B`/`2B`/`4B`/`9B`) real images (a folder, a file)
                  or terse prompts (`--spec`), next-token predict organized Lucia scene
                  documents, and save structured JSONL + span-aligned hidden-state `.pt`
                  bundles (zero BOS dilution, `[unknown]` strictly abstained).
  3. `train-secondary`:
                  Controlled real-image proof attaching `LuciaSceneDocumentEncoder` +
                  `ZeroBornSceneConditioningBlock` onto an ALREADY-PUBLISHED frozen
                  `UnifiedFlowDiT` COCO-256 trunk (`Lucia 0.8B v1.2` or `Lucia 2B v1.2`),
                  excluding `caption:` from the secondary document (ZERO duplicate-caption
                  shortcut) and training with ZERO bounding boxes (`find_enabled=False`) +
                  configurable facet-only dropout (`--facet-only-drop-prob`, default `0.30`).

                  Evaluates on identical held-out real `COCO-256` photos & noise seeds:
                    - `VISION_ON` (full `[5 Pentachoron vertices | sections]`, 0 BBox)
                    - `VISION_5TOK` (standalone 5 Pentachoron vertices only, 0 BBox)
                    - `SPEC_T2I` (picture-free `spec_full` expansion from bare caption ONLY —
                                  ZERO reference image, ZERO BBox!)
                    - `SCENE_OFF` (exact `0.0` toggle-off parity with frozen base trunk)
                    - `SCENE_SHUFFLED` (wrong-scene failing control)
                    - `FIND_ON` orthogonality (`SCENE_OFF+FIND_ON`, `SPEC_T2I+FIND_ON`,
                                               `VISION_ON+FIND_ON`)
                    - `FACET_SWAP_FULL` (`mode="full"`, swapping vertices + `optics`/`affect`
                                         sections) & `FACET_SWAP_5TOK` (`mode="facets_only"`)
                      with quantitative subject-preservation & palette/luminance transfer metrics
                    - Optional direct head-to-head `FLAN-T5` comparator (`--compare-t5-repo`,
                      e.g., `FLAN-T5-Large` / `FLAN-T5-XL` in both `FIND_OFF` & `FIND_ON`) on
                      the EXACT SAME held-out photos, captions, and noise seeds!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    _assemble_coco_find_batch,
    center_crop_resize_pil,
    patchify_latents,
    save_image_grid,
    save_labeled_comparison_grid,
    unpatchify_latents,
)
from geofractal.model.unified_flow_dit.rotary_find import PhaseKeyBank


def _cosine_lr(step: int, total: int, base_lr: float) -> float:
    warm = min(300, max(10, total // 15))
    if step < warm:
        return base_lr * float(step + 1) / float(warm)
    p = float(step - warm) / float(max(1, total - warm))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


def _doc_collection_stats(
    docs: Sequence[LuciaSceneDocument],
    valid_mask: torch.Tensor,
    gen_sec: float,
) -> Dict[str, Any]:
    N = max(1, len(docs))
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
    return {
        "n_total": len(docs),
        "well_formed_rate": round(n_well_formed / N, 4),
        "mean_active_sections": round(float(valid_mask.sum(dim=1).float().mean().item()), 2) if len(docs) else 0.0,
        "facet_coverage": {k: round(v / N, 4) for k, v in facet_counts.items()},
        "qa_provenance_counts": prov_counts,
        "gen_sec": round(gen_sec, 1),
    }


def _image_palette_signature(imgs_u8: torch.Tensor, bins: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-image RGB+luminance moments `[N, 8]` and per-channel histograms `[N, 3*bins]`.

    Pure PyTorch lighting/colour descriptor used to quantify `OPTICS+AFFECT` transfer in facet swaps.
    """
    x = imgs_u8.float() / 255.0  # [N, 3, H, W]
    N = x.shape[0]
    rgb_mean = x.mean(dim=(2, 3))  # [N, 3]
    rgb_std = x.std(dim=(2, 3))    # [N, 3]
    luma = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]  # [N, H, W]
    luma_mean = luma.mean(dim=(1, 2)).unsqueeze(1)
    luma_std = luma.std(dim=(1, 2)).unsqueeze(1)
    moments = torch.cat((rgb_mean, rgb_std, luma_mean, luma_std), dim=1)  # [N, 8]

    hists = torch.zeros((N, 3, bins), dtype=torch.float32)
    q = (x.clamp(0.0, 0.9999) * bins).long()  # [N, 3, H, W]
    n_pix = float(x.shape[2] * x.shape[3])
    for i in range(N):
        for c in range(3):
            hists[i, c] = torch.bincount(q[i, c].reshape(-1), minlength=bins).float() / n_pix
    return moments, hists.reshape(N, 3 * bins)


def compute_facet_swap_optics_metrics(
    imgs_a_on: torch.Tensor,
    imgs_b_ref: torch.Tensor,
    imgs_hybrid: torch.Tensor,
) -> Dict[str, float]:
    """Measure whether `imgs_hybrid` moved measurably closer to Donor B's lighting/palette than `imgs_a_on`."""
    mom_a, hist_a = _image_palette_signature(imgs_a_on)
    mom_b, hist_b = _image_palette_signature(imgs_b_ref)
    mom_h, hist_h = _image_palette_signature(imgs_hybrid)

    # Combined L1 moment + histogram distance to Donor B (lower = closer to Donor B's optics/palette)
    d_base_mom = (mom_a - mom_b).abs().mean(dim=1)
    d_hyb_mom = (mom_h - mom_b).abs().mean(dim=1)
    d_base_hist = 0.5 * (hist_a - hist_b).abs().sum(dim=1) / 3.0  # TV distance averaged over RGB in [0, 1]
    d_hyb_hist = 0.5 * (hist_h - hist_b).abs().sum(dim=1) / 3.0

    d_base = 0.5 * d_base_mom + 0.5 * d_base_hist
    d_hyb = 0.5 * d_hyb_mom + 0.5 * d_hyb_hist

    mean_base = float(d_base.mean().item())
    mean_hyb = float(d_hyb.mean().item())
    win_rate = float((d_hyb < d_base).float().mean().item())
    red_pct = 100.0 * (mean_base - mean_hyb) / max(mean_base, 1e-6)
    pix_rms = float(((imgs_hybrid.float() - imgs_a_on.float()) / 255.0).pow(2).mean().sqrt().item())
    return {
        "palette_dist_a_to_b": round(mean_base, 4),
        "palette_dist_hybrid_to_b": round(mean_hyb, 4),
        "palette_dist_reduction_pct": round(red_pct, 2),
        "palette_transfer_win_rate": round(win_rate, 4),
        "pixel_delta_rms_vs_a": round(pix_rms, 4),
    }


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

    jsonl_path = out_dir / "lucia_documents.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for src, doc in zip(sources, docs):
            rec = doc.to_dict()
            rec["source"] = src
            rec["well_formed"] = doc.is_well_formed
            fh.write(json.dumps(rec) + "\n")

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


# ------------------------------------------------------------------ Shared Base & Lucia Scene Caches
def _build_shared_coco_base_cache(
    cache_dir: Path,
    n_train: int,
    n_val: int,
    device: torch.device,
    max_objects: int = 8,
    grid_size: int = 16,
) -> Tuple[Path, Optional[List[Any]]]:
    """Stream real COCO-256 images once -> FLUX.2 VAE latents + exact M012 BBox FIND layouts.

    Shared across Lucia 0.8B, Lucia 2B, and FLAN-T5 comparators so train/val splits are 100% identical.
    """
    base_path = cache_dir / f"coco_base_tr{n_train}_va{n_val}.pt"
    if base_path.exists():
        print(f"[CACHE:BASE] Reusing shared COCO-256 latent + BBox cache: {base_path}", flush=True)
        return base_path, None
    cache_dir.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    from geofractal.model.unified_flow_dit.real_image_pipeline import _extract_coco_category_names, _quadrant_name

    print(f"[CACHE:BASE] Streaming {n_train} train + {n_val} val real COCO-256 images + BBoxes...", flush=True)
    ds_tr = load_dataset("detection-datasets/coco", split="train", streaming=True)
    try:
        ds_va = load_dataset("detection-datasets/coco", split="val", streaming=True)
    except ValueError:
        ds_va = load_dataset("detection-datasets/coco", split="validation", streaming=True)
    cat_names = _extract_coco_category_names(ds_tr.features)

    pil_imgs: List[Any] = []
    short_captions: List[str] = []
    query_key_ids_list: List[torch.Tensor] = []
    obj_cat_ids_list: List[List[int]] = []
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
            kept = kept[:max_objects]

            q_grid = torch.full((grid_size, grid_size), -1, dtype=torch.int8)
            obj_cids: List[int] = []
            parts = []
            for slot_k, (_, nx0, ny0, nx1, ny1, cid) in enumerate(kept):
                gx0 = max(0, min(grid_size - 1, int(math.floor(nx0 * grid_size))))
                gy0 = max(0, min(grid_size - 1, int(math.floor(ny0 * grid_size))))
                gx1 = max(gx0 + 1, min(grid_size, int(math.ceil(nx1 * grid_size))))
                gy1 = max(gy0 + 1, min(grid_size, int(math.ceil(ny1 * grid_size))))
                q_grid[gy0:gy1, gx0:gx1] = slot_k
                obj_cids.append(cid)
                cname = cat_names[cid] if 0 <= cid < len(cat_names) else "object"
                parts.append(f"a {cname} {_quadrant_name(0.5 * (nx0 + nx1), 0.5 * (ny0 + ny1))}")
            short_captions.append("A photograph showing " + ", ".join(parts) + ".")
            pil_imgs.append(pil_im)
            query_key_ids_list.append(q_grid.reshape(-1))
            obj_cat_ids_list.append(obj_cids)
            if is_val:
                val_imgs_u8.append(torch.from_numpy(np.asarray(pil_im, dtype=np.uint8)).permute(2, 0, 1))
            cnt += 1
        return cnt

    actual_tr = _collect(ds_tr, n_train, is_val=False)
    actual_va = _collect(ds_va, n_val, is_val=True)
    N = actual_tr + actual_va
    print(f"[CACHE:BASE] Collected {actual_tr} train + {actual_va} val real images.", flush=True)

    vae = Flux2VAEWrapper(device=device)
    lat_chunks = [vae.encode_pil_batch(pil_imgs[i : i + 64], batch_size=64) for i in range(0, N, 64)]
    all_lat = torch.cat(lat_chunks, dim=0)
    vae.unload()

    obj_cat_mat = torch.full((N, max_objects), -1, dtype=torch.int16)
    for i, row in enumerate(obj_cat_ids_list):
        obj_cat_mat[i, : len(row)] = torch.tensor(row, dtype=torch.int16)

    # Save uint8 images so a second Lucia model (e.g. 2B after 0.8B) never has to re-stream COCO!
    all_imgs_u8 = torch.stack(
        [torch.from_numpy(np.asarray(im, dtype=np.uint8)).permute(2, 0, 1) for im in pil_imgs], dim=0
    )
    payload = {
        "n_train": actual_tr,
        "n_val": actual_va,
        "latents": all_lat,  # un-normalized fp16 [N, 32, 32, 32]
        "short_captions": short_captions,
        "cat_names": cat_names,
        "query_key_ids": torch.stack(query_key_ids_list, dim=0),  # [N, 256] int8
        "obj_cat_ids": obj_cat_mat,                               # [N, 8] int16
        "max_objects": max_objects,
        "all_images_uint8": all_imgs_u8,
        "val_images_uint8": torch.stack(val_imgs_u8, dim=0) if val_imgs_u8 else None,
    }
    torch.save(payload, base_path)
    print(f"[CACHE:BASE] Saved shared COCO base cache -> {base_path}", flush=True)
    return base_path, pil_imgs


def _build_lucia_doc_cache(
    cache_dir: Path,
    base_data: Dict[str, Any],
    pil_imgs: Optional[List[Any]],
    lucia_model: str,
    depth: str,
    gen_batch_size: int,
    max_sections: int,
    device: torch.device,
    include_train_specs: bool = False,
) -> Path:
    """Run Lucia v1.2 to:
      1. Vision-read all N real photos into organized deep documents + span embeddings.
      2. Picture-free `spec_full` expand val captions (or ALL train+val captions when
         `include_train_specs=True`) with ZERO image input + span embeddings.
      3. Encode primary bare captions + COCO category bank via FrozenTextEncoderWrapper.
    """
    actual_tr = int(base_data["n_train"])
    actual_va = int(base_data["n_val"])
    N = actual_tr + actual_va
    spec_tag = "_specall" if include_train_specs else ""
    doc_path = cache_dir / f"lucia_docs_{lucia_model}_{depth}_tr{actual_tr}_va{actual_va}{spec_tag}.pt"
    if doc_path.exists():
        print(f"[CACHE:LUCIA] Reusing existing Lucia scene-doc cache: {doc_path}", flush=True)
        return doc_path

    from PIL import Image

    if pil_imgs is None:
        all_u8 = base_data["all_images_uint8"]
        pil_imgs = [Image.fromarray(all_u8[i].permute(1, 2, 0).numpy()) for i in range(N)]

    max_toks = 420 if depth == "deep" else 300
    extractor = LuciaVisionDocumentExtractor(model_key=lucia_model, device=device)

    # 1. Vision -> organized Lucia scene documents on all N real COCO photos
    t0 = time.perf_counter()
    print(f"[CACHE:LUCIA-VISION] {lucia_model} reading {N} real images (depth={depth}, max_new_tokens={max_toks}, B={gen_batch_size})...", flush=True)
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
            print(f"  Vision read {s1}/{N} ({n_ok}/{s1} well-formed, {s1/max(el,1e-6):.2f} img/s, {el:.0f}s)", flush=True)
    vis_gen_sec = time.perf_counter() - t0

    print("[CACHE:LUCIA-ENCODE] Span-encoding vision docs (excluding caption, abstaining [unknown])...", flush=True)
    sec_bundle = extractor.encode_documents_to_section_bundle(
        docs, max_sections=max_sections, exclude_wordings=("caption",), include_unknown=False, batch_size=32
    )

    # 2. Picture-free `spec_full` T2I expansion (val-only or train+val when mixing spec_full in training!)
    spec_caps = base_data["short_captions"] if include_train_specs else base_data["short_captions"][actual_tr : actual_tr + actual_va]
    n_spec = len(spec_caps)
    t_sp0 = time.perf_counter()
    print(f"[CACHE:LUCIA-SPEC] {lucia_model} picture-free spec_full expanding {n_spec} bare captions (ZERO image!)...", flush=True)
    spec_docs_all: List[LuciaSceneDocument] = []
    spec_bs = max(gen_batch_size, 24)
    for s0 in range(0, n_spec, spec_bs):
        s1 = min(n_spec, s0 + spec_bs)
        spec_docs_all.extend(
            extractor.predict_documents_from_specs_batch(
                spec_caps[s0:s1], depth=depth, full=True, max_new_tokens=max_toks, batch_size=spec_bs
            )
        )
        if s1 % max(spec_bs * 4, 64) == 0 or s1 == n_spec:
            el = time.perf_counter() - t_sp0
            n_ok = sum(1 for d in spec_docs_all if d.is_well_formed)
            print(f"  Spec expanded {s1}/{n_spec} ({n_ok}/{s1} well-formed, {s1/max(el,1e-6):.2f} cap/s, {el:.0f}s)", flush=True)
    spec_gen_sec = time.perf_counter() - t_sp0

    spec_bundle_all = extractor.encode_documents_to_section_bundle(
        spec_docs_all, max_sections=max_sections, exclude_wordings=("caption",), include_unknown=False, batch_size=32
    )
    extractor.unload()

    # Slice val portion cleanly whether we ran val-only or train+val
    if include_train_specs:
        spec_val_docs = spec_docs_all[actual_tr : actual_tr + actual_va]
        spec_val_bundle = {k: v[actual_tr : actual_tr + actual_va] for k, v in spec_bundle_all.items()}
    else:
        spec_val_docs = spec_docs_all
        spec_val_bundle = spec_bundle_all

    # 3. Primary bare caption states + COCO category phrases (exact M012 parity!)
    print(f"[CACHE:PRIMARY-TEXT] Encoding primary bare captions + {len(base_data['cat_names'])} COCO categories with {lucia_model}...", flush=True)
    txt_enc = FrozenTextEncoderWrapper(lucia_model, device=device, max_len=80)
    cap_states, cap_mask = txt_enc.encode_texts(base_data["short_captions"], batch_size=64)
    null_h, null_m = txt_enc.encode_texts([""], batch_size=1)
    cat_embs = txt_enc.encode_pooled_phrases(base_data["cat_names"], batch_size=128)
    txt_enc.unload()

    vis_stats = _doc_collection_stats(docs, sec_bundle["valid_mask"], vis_gen_sec)
    spec_stats = _doc_collection_stats(spec_val_docs, spec_val_bundle["valid_mask"], spec_gen_sec)

    payload = {
        "lucia_model": lucia_model,
        "depth": depth,
        "cap_states": cap_states,
        "cap_mask": cap_mask,
        "null_states": null_h[0],
        "null_mask": null_m[0],
        "cat_embs": cat_embs,
        "lucia_raw_docs": [d.raw_text for d in docs],
        "lucia_spec_val_raw_docs": [d.raw_text for d in spec_val_docs],
        "lucia_doc_stats": vis_stats,
        "lucia_spec_val_stats": spec_stats,
        "spec_val_section_embs": spec_val_bundle["section_embs"],
        "spec_val_role_ids": spec_val_bundle["role_ids"],
        "spec_val_facet_ids": spec_val_bundle["facet_ids"],
        "spec_val_prov_ids": spec_val_bundle["prov_ids"],
        "spec_val_valid_mask": spec_val_bundle["valid_mask"],
        **sec_bundle,
    }
    if include_train_specs:
        payload["spec_all_section_embs"] = spec_bundle_all["section_embs"]
        payload["spec_all_role_ids"] = spec_bundle_all["role_ids"]
        payload["spec_all_facet_ids"] = spec_bundle_all["facet_ids"]
        payload["spec_all_prov_ids"] = spec_bundle_all["prov_ids"]
        payload["spec_all_valid_mask"] = spec_bundle_all["valid_mask"]
    torch.save(payload, doc_path)
    print(f"[CACHE:LUCIA] Saved -> {doc_path}", flush=True)
    print(f"  Vision stats: {json.dumps(vis_stats)}", flush=True)
    print(f"  Spec stats:   {json.dumps(spec_stats)}", flush=True)
    return doc_path


def _load_published_dit(repo_id: str, device: torch.device):
    """Load an already-published C003 HF AutoModel into the latest local UnifiedFlowDiT class."""
    from transformers import AutoModel
    from geofractal.model.unified_flow_dit.flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig

    hf_wrap = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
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
    return trunk, cfg


# ------------------------------------------------------------------ Subcommand 3: train-secondary (Live GPU Proof)
def cmd_train_secondary(args: argparse.Namespace) -> int:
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

    base_path, pil_imgs = _build_shared_coco_base_cache(
        cache_dir=cache_dir, n_train=n_train, n_val=n_val, device=device
    )
    base_data = torch.load(base_path, map_location="cpu", weights_only=False)
    doc_path = _build_lucia_doc_cache(
        cache_dir=cache_dir,
        base_data=base_data,
        pil_imgs=pil_imgs,
        lucia_model=args.lucia_model,
        depth=args.depth,
        gen_batch_size=args.gen_batch_size,
        max_sections=args.max_sections,
        device=device,
        include_train_specs=bool(args.spec_train_mix_prob > 0.0),
    )
    del pil_imgs
    gc.collect()
    doc_data = torch.load(doc_path, map_location="cpu", weights_only=False)

    actual_tr = int(base_data["n_train"])
    actual_va = int(base_data["n_val"])
    K_obj = int(base_data["max_objects"])

    print(f"[TRUNK] Loading published base trunk: {args.base_repo}", flush=True)
    trunk, cfg = _load_published_dit(args.base_repo, device=device)
    ch_mean = torch.tensor(cfg.latent_mean, dtype=torch.float32).view(1, 32, 1, 1)
    ch_std = torch.tensor(cfg.latent_std, dtype=torch.float32).view(1, 32, 1, 1)
    phase_bank = PhaseKeyBank(num_keys=32, pairs=int(cfg.phase_pairs), mode="random", seed=20261211)

    all_lat_norm = (base_data["latents"].float() - ch_mean) / ch_std
    all_tokens = patchify_latents(all_lat_norm, patch_size=2).to(torch.float16)
    del all_lat_norm

    cap_states = doc_data["cap_states"]
    cap_mask = doc_data["cap_mask"]
    null_h = doc_data["null_states"].float().to(device)
    null_m = doc_data["null_mask"].bool().to(device)
    cat_embs = doc_data["cat_embs"]
    cond_dim = int(cap_states.shape[-1])
    null_h_full = torch.cat((null_h, torch.zeros((K_obj, cond_dim), device=device)), dim=0)
    null_m_full = torch.cat((null_m, torch.zeros((K_obj,), dtype=torch.bool, device=device)), dim=0)

    sec_embs = doc_data["section_embs"]
    role_ids = doc_data["role_ids"]
    facet_ids = doc_data["facet_ids"]
    prov_ids = doc_data["prov_ids"]
    sec_mask = doc_data["valid_mask"]

    spec_embs = doc_data["spec_val_section_embs"]
    spec_roles = doc_data["spec_val_role_ids"]
    spec_facets = doc_data["spec_val_facet_ids"]
    spec_provs = doc_data["spec_val_prov_ids"]
    spec_mask = doc_data["spec_val_valid_mask"]

    has_spec_all = "spec_all_section_embs" in doc_data
    spec_all_embs = doc_data.get("spec_all_section_embs")
    spec_all_roles = doc_data.get("spec_all_role_ids")
    spec_all_facets = doc_data.get("spec_all_facet_ids")
    spec_all_provs = doc_data.get("spec_all_prov_ids")
    spec_all_mask = doc_data.get("spec_all_valid_mask")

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
        f"+ ZeroBornSceneConditioners on layers {scene_layers} | trainable={n_trainable/1e6:.2f}M / total={n_trunk_total/1e6:.2f}M "
        f"| facet_only={args.facet_only_drop_prob:.2f} | co_train_find={args.co_train_find_prob:.2f} | spec_mix={args.spec_train_mix_prob:.2f}",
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
            role_ids[p_idx].to(device), facet_ids[p_idx].to(device), prov_ids[p_idx].to(device), sec_mask[p_idx].to(device),
        )
        v_base_p, _ = trunk(xt_p, ts_p, 16, 16, cond=cp, cond_valid_mask=mp, find_enabled=False, scene_cond=None)
        v_born_p, _ = trunk(
            xt_p, ts_p, 16, 16, cond=cp, cond_valid_mask=mp, find_enabled=False,
            scene_cond=sc_p.scene_tokens, scene_valid_mask=sc_p.scene_mask, scene_global=sc_p.scene_global, scene_scale=1.0,
        )
        zero_birth_err = float((v_born_p - v_base_p).abs().max().item())
        print(f"[GATE:ZERO-BIRTH] max |v_born - v_base| = {zero_birth_err}", flush=True)
        assert zero_birth_err == 0.0, f"Zero-birth violated: {zero_birth_err}"

    # Train ONLY secondary Lucia scene encoder & zero-born adapters (Scoped Matrix AdamW)
    opt = make_scoped_adamw(trunk, lr=args.lr, wd_matrix=0.1)
    gen = torch.Generator().manual_seed(1000 + args.seed)
    t_train0 = time.perf_counter()
    losses: List[float] = []
    fo_prob = float(args.facet_only_drop_prob)
    find_prob = float(args.co_train_find_prob)
    spec_mix = float(args.spec_train_mix_prob) if has_spec_all else 0.0

    for step in range(steps):
        lr_cur = _cosine_lr(step, steps, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        idx = torch.randint(0, actual_tr, (min(args.batch_size, actual_tr),), generator=gen)
        B_cur = idx.shape[0]
        x0 = all_tokens[idx].to(device, dtype=torch.float32, non_blocking=True)

        # Independent dropout: 10% primary caption, 10% secondary scene, 10% per-facet, fo_prob facet-only
        drop_cap = (torch.rand((B_cur,), generator=gen) < 0.10).to(device)
        drop_scene = (torch.rand((B_cur,), generator=gen) < 0.10).to(device)

        use_find_step = (find_prob > 0.0) and (float(torch.rand((), generator=gen).item()) < find_prob)
        if use_find_step:
            fb = _assemble_coco_find_batch(
                idx, cap_states, cap_mask, cat_embs,
                base_data["query_key_ids"], base_data["obj_cat_ids"], phase_bank, device,
            )
            c = torch.where(drop_cap[:, None, None], null_h_full[None].expand(B_cur, -1, -1), fb["cond"])
            m = torch.where(drop_cap[:, None], null_m_full[None].expand(B_cur, -1), fb["cond_mask"])
            q_ph, k_ph = fb["query_phases"], fb["key_phases"]
            q_bm = fb["query_bound_mask"] & (~drop_cap[:, None])
            k_bm = fb["key_bound_mask"] & (~drop_cap[:, None])
        else:
            c = cap_states[idx].to(device, dtype=torch.float32, non_blocking=True)
            m = cap_mask[idx].to(device, non_blocking=True)
            c = torch.where(drop_cap[:, None, None], null_h[None].expand(B_cur, -1, -1), c)
            m = torch.where(drop_cap[:, None], null_m[None].expand(B_cur, -1), m)
            q_ph = k_ph = q_bm = k_bm = None

        f_scales = (torch.rand((B_cur, 5), generator=gen) > 0.10).float().to(device)
        f_scales = torch.where(f_scales.sum(dim=-1, keepdim=True) > 0, f_scales, torch.ones_like(f_scales))
        fo_mask = (torch.rand((B_cur,), generator=gen) < fo_prob).to(device) if fo_prob > 0.0 else None

        s_embs = sec_embs[idx].to(device, dtype=torch.float32, non_blocking=True)
        r_ids = role_ids[idx].to(device, non_blocking=True)
        f_ids = facet_ids[idx].to(device, non_blocking=True)
        p_ids = prov_ids[idx].to(device, non_blocking=True)
        s_msk = sec_mask[idx].to(device, non_blocking=True)
        if spec_mix > 0.0:
            use_sp = (torch.rand((B_cur,), generator=gen) < spec_mix).to(device)
            if bool(use_sp.any()):
                sp_e = spec_all_embs[idx].to(device, dtype=torch.float32, non_blocking=True)
                sp_r = spec_all_roles[idx].to(device, non_blocking=True)
                sp_f = spec_all_facets[idx].to(device, non_blocking=True)
                sp_p = spec_all_provs[idx].to(device, non_blocking=True)
                sp_m = spec_all_mask[idx].to(device, non_blocking=True)
                s_embs = torch.where(use_sp[:, None, None], sp_e, s_embs)
                r_ids = torch.where(use_sp[:, None], sp_r, r_ids)
                f_ids = torch.where(use_sp[:, None], sp_f, f_ids)
                p_ids = torch.where(use_sp[:, None], sp_p, p_ids)
                s_msk = torch.where(use_sp[:, None], sp_m, s_msk)
        s_msk = s_msk & (~drop_scene[:, None])

        trunk.scene_encoder.train()
        trunk.scene_conditioners.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            sc = trunk.encode_scene_bundle(
                s_embs, r_ids, f_ids, p_ids, s_msk, facet_scales=f_scales, facet_only_mask=fo_mask
            )
            out = trunk.rectified_flow_loss(
                x0, 16, 16, cond=c, cond_valid_mask=m, x0_weight=0.1,
                query_phases=q_ph, key_phases=k_ph,
                query_bound_mask=q_bm, key_bound_mask=k_bm,
                find_enabled=use_find_step,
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

    # ---------------- TOGGLE-OFF GATE ----------------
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

    # ---------------- HELD-OUT VELOCITY MSE ABLATIONS ----------------
    @torch.no_grad()
    def _eval_val_mse(
        mode: str = "vision",
        scene_scale: float = 1.0,
        shuffle_scene: bool = False,
        drop_facet: Optional[str] = None,
        facet_only: bool = False,
    ) -> float:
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
                    if mode == "spec":
                        sc = trunk.encode_scene_bundle(
                            spec_embs[s0:s1].to(device, dtype=torch.float32),
                            spec_roles[s0:s1].to(device), spec_facets[s0:s1].to(device),
                            spec_provs[s0:s1].to(device), spec_mask[s0:s1].to(device),
                            facet_scales=fs,
                        )
                    else:
                        sc = trunk.encode_scene_bundle(
                            sec_embs[s_idx].to(device, dtype=torch.float32),
                            role_ids[s_idx].to(device), facet_ids[s_idx].to(device),
                            prov_ids[s_idx].to(device), sec_mask[s_idx].to(device),
                            facet_scales=fs,
                        )
                    if facet_only:
                        sc = LuciaSceneDocumentEncoder.facet_only_view(sc)
                    r = trunk.rectified_flow_loss(
                        x0, 16, 16, cond=c, cond_valid_mask=m, x0_weight=0.0, find_enabled=False, t=ts, noise=ns,
                        scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global, scene_scale=scene_scale,
                    )
            mses.append(float(r["v_loss"].item()))
        return round(float(np.mean(mses)), 5)

    mse_on = _eval_val_mse(mode="vision", scene_scale=1.0)
    mse_5tok = _eval_val_mse(mode="vision", scene_scale=1.0, facet_only=True)
    mse_spec = _eval_val_mse(mode="spec", scene_scale=1.0)
    mse_off = _eval_val_mse(mode="vision", scene_scale=0.0)
    mse_shuf = _eval_val_mse(mode="vision", scene_scale=1.0, shuffle_scene=True)
    facet_drop_mse = {f: _eval_val_mse(mode="vision", scene_scale=1.0, drop_facet=f) for f in LUCIA_FACETS}

    with torch.no_grad():
        k_vol = min(64, actual_va)
        sc_va = trunk.encode_scene_bundle(
            sec_embs[val_indices[:k_vol]].to(device, dtype=torch.float32),
            role_ids[val_indices[:k_vol]].to(device), facet_ids[val_indices[:k_vol]].to(device),
            prov_ids[val_indices[:k_vol]].to(device), sec_mask[val_indices[:k_vol]].to(device),
        )
        sc_sp = trunk.encode_scene_bundle(
            spec_embs[:k_vol].to(device, dtype=torch.float32),
            spec_roles[:k_vol].to(device), spec_facets[:k_vol].to(device),
            spec_provs[:k_vol].to(device), spec_mask[:k_vol].to(device),
        )
        mean_simplex_vol = round(float(LuciaSceneDocumentEncoder.facet_simplex_volume(sc_va.facet_tokens).mean().item()), 5)
        spec_simplex_vol = round(float(LuciaSceneDocumentEncoder.facet_simplex_volume(sc_sp.facet_tokens).mean().item()), 5)

    print(
        f"[VAL SCENE] VISION_ON={mse_on} | VISION_5TOK={mse_5tok} | SPEC_T2I={mse_spec} | "
        f"OFF={mse_off} | SHUF={mse_shuf} | vol(vis/spec)={mean_simplex_vol}/{spec_simplex_vol}",
        flush=True,
    )
    print(f"[FACET DROP MSE] {json.dumps(facet_drop_mse)}", flush=True)

    # ---------------- ODE SAMPLING: ZERO-BBOX + FIND_ON + SPEC_T2I + FACET SWAPS ----------------
    n_ev = min(eval_samples, actual_va)
    ev_idx = val_indices[:n_ev]
    shuf_rel = torch.roll(torch.arange(n_ev), shifts=max(1, n_ev // 3))
    shuf_ev = val_indices[shuf_rel]
    s_gen = torch.Generator().manual_seed(202612)
    s_noise = torch.randn((n_ev, 256, 128), generator=s_gen, dtype=torch.float32)

    @torch.no_grad()
    def _sample_lucia(
        idx_cap: torch.Tensor,
        noise_sub: torch.Tensor,
        scene_mode: str = "vision",          # "none" | "vision" | "vision_5tok" | "spec" | "swap_full" | "swap_5tok"
        idx_scene: Optional[torch.Tensor] = None,
        swap_donor: Optional[torch.Tensor] = None,
        scene_scale: float = 1.0,
        find_enabled: bool = False,
    ) -> torch.Tensor:
        outs = []
        for s0 in range(0, idx_cap.shape[0], 32):
            s1 = min(idx_cap.shape[0], s0 + 32)
            ic = idx_cap[s0:s1]
            b = ic.shape[0]
            ns = noise_sub[s0:s1].to(device)
            if find_enabled:
                fb = _assemble_coco_find_batch(
                    ic, cap_states, cap_mask, cat_embs,
                    base_data["query_key_ids"], base_data["obj_cat_ids"], phase_bank, device,
                )
                c, m = fb["cond"], fb["cond_mask"]
                uh = null_h_full[None].expand(b, -1, -1)
                um = null_m_full[None].expand(b, -1)
                q_ph, k_ph = fb["query_phases"], fb["key_phases"]
                q_bm, k_bm = fb["query_bound_mask"], fb["key_bound_mask"]
            else:
                c = cap_states[ic].to(device, dtype=torch.float32)
                m = cap_mask[ic].to(device)
                uh = null_h[None].expand(b, -1, -1)
                um = null_m[None].expand(b, -1)
                q_ph = k_ph = q_bm = k_bm = None

            sc_tok = sc_msk = sc_glb = None
            if scene_mode != "none" and scene_scale != 0.0:
                if scene_mode == "spec":
                    rel = (ic - actual_tr).clamp(0, actual_va - 1)
                    sc_a = trunk.encode_scene_bundle(
                        spec_embs[rel].to(device, dtype=torch.float32),
                        spec_roles[rel].to(device), spec_facets[rel].to(device),
                        spec_provs[rel].to(device), spec_mask[rel].to(device),
                    )
                else:
                    isc = idx_scene[s0:s1] if idx_scene is not None else ic
                    sc_a = trunk.encode_scene_bundle(
                        sec_embs[isc].to(device, dtype=torch.float32),
                        role_ids[isc].to(device), facet_ids[isc].to(device),
                        prov_ids[isc].to(device), sec_mask[isc].to(device),
                    )
                    if scene_mode == "vision_5tok":
                        sc_a = LuciaSceneDocumentEncoder.facet_only_view(sc_a)
                    elif scene_mode in ("swap_full", "swap_5tok", "swap_5tok_boost"):
                        assert swap_donor is not None
                        isw = swap_donor[s0:s1]
                        b_fs = None
                        if scene_mode == "swap_5tok_boost":
                            bs = float(args.swap_optics_scale)
                            b_fs = torch.tensor([1.0, 1.0, bs, bs, 1.0], device=device, dtype=torch.float32)
                        sc_b = trunk.encode_scene_bundle(
                            sec_embs[isw].to(device, dtype=torch.float32),
                            role_ids[isw].to(device), facet_ids[isw].to(device),
                            prov_ids[isw].to(device), sec_mask[isw].to(device),
                            facet_scales=b_fs,
                        )
                        sc_a = LuciaSceneDocumentEncoder.compose_facets(
                            sc_a, sc_b, from_b_facets=("optics", "affect"),
                            mode="full" if scene_mode == "swap_full" else "facets_only",
                        )
                sc_tok, sc_msk, sc_glb = sc_a.scene_tokens, sc_a.scene_mask, sc_a.scene_global

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                tok = trunk.cfg_sample(
                    ns, 16, 16, steps=ode_steps, method="midpoint", cfg_scale=3.0,
                    cond=c, uncond=uh, cond_valid_mask=m, uncond_valid_mask=um,
                    query_phases=q_ph, key_phases=k_ph,
                    query_bound_mask=q_bm, key_bound_mask=k_bm,
                    find_enabled=find_enabled,
                    scene_cond=sc_tok, scene_valid_mask=sc_msk, scene_global=sc_glb,
                    scene_scale=0.0 if scene_mode == "none" else scene_scale,
                )
            outs.append(tok.float().cpu())
        return torch.cat(outs, dim=0)

    print(f"[EVAL] Sampling {n_ev} real images across Vision, 5-Tok, Spec-T2I, Off, Shuf, FIND_ON & Facet Swaps...", flush=True)
    tok_on = _sample_lucia(ev_idx, s_noise, scene_mode="vision", idx_scene=ev_idx, find_enabled=False)
    tok_5tok = _sample_lucia(ev_idx, s_noise, scene_mode="vision_5tok", idx_scene=ev_idx, find_enabled=False)
    tok_spec = _sample_lucia(ev_idx, s_noise, scene_mode="spec", find_enabled=False)
    tok_off = _sample_lucia(ev_idx, s_noise, scene_mode="none", scene_scale=0.0, find_enabled=False)
    tok_shuf = _sample_lucia(ev_idx, s_noise, scene_mode="vision", idx_scene=shuf_ev, find_enabled=False)
    tok_cap_shuf = _sample_lucia(shuf_ev, s_noise, scene_mode="vision", idx_scene=shuf_ev, find_enabled=False)

    # Stacked FIND_ON orthogonality checks (exact M012 BBox Rotary FIND + Secondary SceneDoc!)
    tok_off_find = _sample_lucia(ev_idx, s_noise, scene_mode="none", scene_scale=0.0, find_enabled=True)
    tok_spec_find = _sample_lucia(ev_idx, s_noise, scene_mode="spec", find_enabled=True)
    tok_on_find = _sample_lucia(ev_idx, s_noise, scene_mode="vision", idx_scene=ev_idx, find_enabled=True)
    tok_cap_shuf_find = _sample_lucia(shuf_ev, s_noise, scene_mode="none", scene_scale=0.0, find_enabled=True)

    # Facet Swap quantitative batch (k_swap = min(32, n_ev): full, 5-tok 1.0x, and 5-tok boosted optics!)
    k_swap = min(32, n_ev)
    tok_swap_full = _sample_lucia(
        ev_idx[:k_swap], s_noise[:k_swap], scene_mode="swap_full", idx_scene=ev_idx[:k_swap], swap_donor=shuf_ev[:k_swap]
    )
    tok_swap_5tok = _sample_lucia(
        ev_idx[:k_swap], s_noise[:k_swap], scene_mode="swap_5tok", idx_scene=ev_idx[:k_swap], swap_donor=shuf_ev[:k_swap]
    )
    tok_swap_5tok_boost = _sample_lucia(
        ev_idx[:k_swap], s_noise[:k_swap], scene_mode="swap_5tok_boost", idx_scene=ev_idx[:k_swap], swap_donor=shuf_ev[:k_swap]
    )

    # Optional direct apples-to-apples FLAN-T5 comparator on the EXACT SAME n_ev val photos & noise seeds!
    t5_tokens: Dict[str, torch.Tensor] = {}
    t5_mean_std: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    if args.compare_t5_repo and args.compare_t5_key:
        print(f"[COMPARE-T5] Running apples-to-apples {args.compare_t5_key} ({args.compare_t5_repo}) on exact same {n_ev} val photos...", flush=True)
        trunk_cpu_state = trunk.to("cpu")
        del trunk_cpu_state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        val_caps_all = [base_data["short_captions"][int(i)] for i in ev_idx]
        t5_enc = FrozenTextEncoderWrapper(args.compare_t5_key, device=device, max_len=80)
        t5_states, t5_mask = t5_enc.encode_texts(val_caps_all, batch_size=64)
        t5_null_h, t5_null_m = t5_enc.encode_texts([""], batch_size=1)
        t5_cat_embs = t5_enc.encode_pooled_phrases(base_data["cat_names"], batch_size=128)
        t5_enc.unload()

        t5_model, t5_cfg = _load_published_dit(args.compare_t5_repo, device=device)
        t5_model.eval()
        t5_pb = PhaseKeyBank(num_keys=32, pairs=int(t5_cfg.phase_pairs), mode="random", seed=20261211)
        t5_mean_std = (
            torch.tensor(t5_cfg.latent_mean, dtype=torch.float32).view(1, 32, 1, 1),
            torch.tensor(t5_cfg.latent_std, dtype=torch.float32).view(1, 32, 1, 1),
        )
        t5_cd = int(t5_states.shape[-1])
        t5_nh = t5_null_h[0].float().to(device)
        t5_nm = t5_null_m[0].bool().to(device)
        t5_nh_full = torch.cat((t5_nh, torch.zeros((K_obj, t5_cd), device=device)), dim=0)
        t5_nm_full = torch.cat((t5_nm, torch.zeros((K_obj,), dtype=torch.bool, device=device)), dim=0)

        val_qkids = base_data["query_key_ids"][ev_idx]
        val_ocids = base_data["obj_cat_ids"][ev_idx]
        loc_idx = torch.arange(n_ev)

        @torch.no_grad()
        def _sample_t5(idx_loc: torch.Tensor, find_enabled: bool) -> torch.Tensor:
            outs = []
            for s0 in range(0, idx_loc.shape[0], 32):
                s1 = min(idx_loc.shape[0], s0 + 32)
                il = idx_loc[s0:s1]
                b = il.shape[0]
                ns = s_noise[s0:s1].to(device)
                if find_enabled:
                    fb = _assemble_coco_find_batch(
                        il, t5_states, t5_mask, t5_cat_embs, val_qkids, val_ocids, t5_pb, device
                    )
                    c, m = fb["cond"], fb["cond_mask"]
                    uh, um = t5_nh_full[None].expand(b, -1, -1), t5_nm_full[None].expand(b, -1)
                    q_ph, k_ph = fb["query_phases"], fb["key_phases"]
                    q_bm, k_bm = fb["query_bound_mask"], fb["key_bound_mask"]
                else:
                    c = t5_states[il].to(device, dtype=torch.float32)
                    m = t5_mask[il].to(device)
                    uh, um = t5_nh[None].expand(b, -1, -1), t5_nm[None].expand(b, -1)
                    q_ph = k_ph = q_bm = k_bm = None
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    tok = t5_model.cfg_sample(
                        ns, 16, 16, steps=ode_steps, method="midpoint", cfg_scale=3.0,
                        cond=c, uncond=uh, cond_valid_mask=m, uncond_valid_mask=um,
                        query_phases=q_ph, key_phases=k_ph, query_bound_mask=q_bm, key_bound_mask=k_bm,
                        find_enabled=find_enabled,
                    )
                outs.append(tok.float().cpu())
            return torch.cat(outs, dim=0)

        t5_tokens["find_off"] = _sample_t5(loc_idx, find_enabled=False)
        t5_tokens["find_on"] = _sample_t5(loc_idx, find_enabled=True)
        t5_tokens["cap_shuf_off"] = _sample_t5(shuf_rel, find_enabled=False)
        t5_tokens["cap_shuf_on"] = _sample_t5(shuf_rel, find_enabled=True)

        del t5_model, t5_states, t5_mask, t5_cat_embs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Decode all token sets with FLUX.2 VAE
    vae = Flux2VAEWrapper(device=device)
    def _dec(toks: torch.Tensor, mean: torch.Tensor = ch_mean, std: torch.Tensor = ch_std) -> torch.Tensor:
        lat = unpatchify_latents(toks.float(), grid_size=16, channels=32, patch_size=2)
        return vae.decode_latents_uint8(lat * std + mean, batch_size=16)

    imgs_on = _dec(tok_on)
    imgs_5tok = _dec(tok_5tok)
    imgs_spec = _dec(tok_spec)
    imgs_off = _dec(tok_off)
    imgs_shuf = _dec(tok_shuf)
    imgs_cap_shuf = _dec(tok_cap_shuf)
    imgs_off_find = _dec(tok_off_find)
    imgs_spec_find = _dec(tok_spec_find)
    imgs_on_find = _dec(tok_on_find)
    imgs_cap_shuf_find = _dec(tok_cap_shuf_find)
    imgs_swap_full = _dec(tok_swap_full)
    imgs_swap_5tok = _dec(tok_swap_5tok)
    imgs_swap_5tok_boost = _dec(tok_swap_5tok_boost)

    imgs_t5: Dict[str, torch.Tensor] = {}
    if t5_tokens and t5_mean_std is not None:
        tm, ts_ = t5_mean_std
        for k, v in t5_tokens.items():
            imgs_t5[k] = _dec(v, mean=tm, std=ts_)

    real_val_u8 = base_data["val_images_uint8"][:n_ev]
    vae.unload()

    # Build crisp COLUMN-LABELED visual proof contact sheets
    n_vis = min(8, n_ev)
    r_lbls = [f"#{i + 1}" for i in range(n_vis)]
    donor_vis = real_val_u8[shuf_rel[:n_vis]]
    m_tag = args.lucia_model.replace("_", " ").upper()
    t5_tag = (args.compare_t5_key or "FLAN-T5").replace("_", "-").upper()
    bs_str = f"{float(args.swap_optics_scale):.2f}x"

    saved_pngs = [
        save_image_grid(imgs_on[:16], out_dir / "samples_scene_on.png", nrow=4, title=f"{m_tag} | VISION_ON (0 BBox) | CFG=3.0"),
        save_image_grid(imgs_spec[:16], out_dir / "samples_spec_t2i.png", nrow=4, title=f"{m_tag} | SPEC_T2I (0 Img, 0 BBox) | CFG=3.0"),
        save_labeled_comparison_grid(
            None,
            out_dir / "lucia_scene_ablation_gt_on_off_shuf.png",
            col_labels=["Ground Truth", f"{m_tag}\nVISION_ON (0 BBox)", "Frozen Base\n(SCENE_OFF)", "Wrong Scene\n(SCENE_SHUFFLED)"],
            columns=[real_val_u8[:n_vis], imgs_on[:n_vis], imgs_off[:n_vis], imgs_shuf[:n_vis]],
            row_labels=r_lbls,
            title=f"Causal Scene Document Ablation ({m_tag}, Zero BBoxes)",
        ),
        save_labeled_comparison_grid(
            None,
            out_dir / "lucia_spec_t2i_gt_spec_off_vision.png",
            col_labels=["Ground Truth", f"{m_tag} SPEC_T2I\n(0 Img, 0 BBox)", "Frozen Base\n(SCENE_OFF)", f"{m_tag} VISION_ON\n(Image Read)"],
            columns=[real_val_u8[:n_vis], imgs_spec[:n_vis], imgs_off[:n_vis], imgs_on[:n_vis]],
            row_labels=r_lbls,
            title=f"Picture-Free Prompt Expansion (SPEC_T2I) vs Base & Vision ({m_tag})",
        ),
        save_labeled_comparison_grid(
            None,
            out_dir / "lucia_scene_facet_swap_optics_compare.png",
            col_labels=["Scene A\nGround Truth", "Donor B\n(Optics + Affect)", "Scene A\nVISION_ON", "5-Tok Swap\n(1.0x Optics)", f"5-Tok Swap\n({bs_str} Optics)"],
            columns=[real_val_u8[:n_vis], donor_vis, imgs_on[:n_vis], imgs_swap_5tok[:n_vis], imgs_swap_5tok_boost[:n_vis]],
            row_labels=r_lbls,
            title=f"Pentachoron Cross-Scene OPTICS+AFFECT Transfer ({m_tag})",
        ),
    ]
    if "find_off" in imgs_t5:
        saved_pngs.append(
            save_labeled_comparison_grid(
                None,
                out_dir / "lucia_vs_t5_zero_bbox.png",
                col_labels=["Ground Truth", f"{m_tag}\nVISION_ON (0 BBox)", f"{m_tag} SPEC_T2I\n(0 Img, 0 BBox)", f"{t5_tag}\n(0 BBox)"],
                columns=[real_val_u8[:n_vis], imgs_on[:n_vis], imgs_spec[:n_vis], imgs_t5["find_off"][:n_vis]],
                row_labels=r_lbls,
                title=f"Zero-BBox Head-to-Head: {m_tag} SceneDoc vs {t5_tag}",
            )
        )
        saved_pngs.append(
            save_labeled_comparison_grid(
                None,
                out_dir / "lucia_vs_t5_find_on.png",
                col_labels=["Ground Truth", f"{m_tag} VISION_ON\n+ FIND_ON", f"{m_tag} SPEC_T2I\n+ FIND_ON", f"{t5_tag}\n+ FIND_ON"],
                columns=[real_val_u8[:n_vis], imgs_on_find[:n_vis], imgs_spec_find[:n_vis], imgs_t5["find_on"][:n_vis]],
                row_labels=r_lbls,
                title=f"BBox Rotary FIND_ON Head-to-Head: {m_tag} SceneDoc + FIND vs {t5_tag}",
            )
        )

    # ---------------- FULL QUANTITATIVE EVALUATION ----------------
    eval_metrics: Dict[str, Any] = {
        "steps": steps,
        "train_sec": train_sec,
        "final_train_loss": round(float(np.mean(losses[-50:])), 5),
        "n_train": actual_tr,
        "n_val": actual_va,
        "n_eval": n_ev,
        "facet_only_drop_prob": fo_prob,
        "co_train_find_prob": find_prob,
        "spec_train_mix_prob": spec_mix,
        "swap_optics_scale": float(args.swap_optics_scale),
        "zero_birth_max_err": zero_birth_err,
        "toggle_off_max_err": toggle_off_err,
        "val_v_mse_vision_on": mse_on,
        "val_v_mse_vision_5tok": mse_5tok,
        "val_v_mse_spec_t2i": mse_spec,
        "val_v_mse_scene_off": mse_off,
        "val_v_mse_scene_shuffled": mse_shuf,
        "val_v_mse_gain_vision_vs_off": round(mse_off - mse_on, 5),
        "val_v_mse_gain_spec_vs_off": round(mse_off - mse_spec, 5),
        "val_v_mse_penalty_shuffled": round(mse_shuf - mse_on, 5),
        "facet_drop_v_mse": facet_drop_mse,
        "pentachoron_facet_volume_vision": mean_simplex_vol,
        "pentachoron_facet_volume_spec": spec_simplex_vol,
    }

    # Quantitative Optics/Palette transfer on k_swap pairs (pure PyTorch, always runs!)
    donor_gt_swap = real_val_u8[shuf_rel[:k_swap]]
    eval_metrics["facet_swap_full_optics"] = compute_facet_swap_optics_metrics(
        imgs_on[:k_swap], donor_gt_swap, imgs_swap_full
    )
    eval_metrics["facet_swap_5tok_optics"] = compute_facet_swap_optics_metrics(
        imgs_on[:k_swap], donor_gt_swap, imgs_swap_5tok
    )
    eval_metrics["facet_swap_5tok_boost_optics"] = compute_facet_swap_optics_metrics(
        imgs_on[:k_swap], donor_gt_swap, imgs_swap_5tok_boost
    )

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

        f_real = _ext(real_val_u8)
        mu_r, sig_r = gaussian_stats(f_real)
        kid_sub = min(250, n_ev)

        def _fid_kid(u8: torch.Tensor) -> Tuple[float, float]:
            feats = _ext(u8)
            fid = round(frechet_distance(mu_r, sig_r, *gaussian_stats(feats)), 3)
            kid = round(kernel_inception_distance(f_real, feats, subsets=50, subset_size=kid_sub)["kid_mean"], 5)
            return fid, kid

        cond_map = {
            "vision_on": imgs_on,
            "vision_5tok": imgs_5tok,
            "spec_t2i": imgs_spec,
            "scene_off": imgs_off,
            "scene_shuffled": imgs_shuf,
            "scene_off_find_on": imgs_off_find,
            "spec_t2i_find_on": imgs_spec_find,
            "vision_on_find_on": imgs_on_find,
        }
        if "find_off" in imgs_t5:
            cond_map["t5_find_off"] = imgs_t5["find_off"]
            cond_map["t5_find_on"] = imgs_t5["find_on"]

        for name, u8 in cond_map.items():
            fid, kid = _fid_kid(u8)
            eval_metrics[f"fid_{name}"] = fid
            eval_metrics[f"kid_{name}"] = kid

        del inc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        judge = ClipJudge(device=str(device))
        val_caps = [base_data["short_captions"][int(i)] for i in ev_idx]
        swap_caps_a = val_caps[:k_swap]
        swap_caps_b = [val_caps[int(r)] for r in shuf_rel[:k_swap]]

        for name, u8 in cond_map.items():
            eval_metrics[f"clip_{name}"] = round(float(judge.clip_score(u8, val_caps)["mean"]), 3)
            shuf_ref = (
                imgs_t5["cap_shuf_on"]
                if name == "t5_find_on"
                else (
                    imgs_t5["cap_shuf_off"]
                    if name == "t5_find_off"
                    else (imgs_cap_shuf_find if name.endswith("find_on") else imgs_cap_shuf)
                )
            )
            g = judge.paired_grounding(u8, shuf_ref, real_val_u8)
            eval_metrics[f"grounding_{name}"] = round(float(g["mean"]), 4)
            eval_metrics[f"grounding_{name}_se"] = round(float(g["se"]), 4)

        eval_metrics["grounding_lift_vision_vs_off_pct"] = round(
            100.0 * (eval_metrics["grounding_vision_on"] - eval_metrics["grounding_scene_off"])
            / max(abs(eval_metrics["grounding_scene_off"]), 1e-6),
            1,
        )
        eval_metrics["grounding_lift_spec_vs_off_pct"] = round(
            100.0 * (eval_metrics["grounding_spec_t2i"] - eval_metrics["grounding_scene_off"])
            / max(abs(eval_metrics["grounding_scene_off"]), 1e-6),
            1,
        )

        # Subject preservation vs donor identity leakage on the k_swap facet swaps!
        clip_a_base = round(float(judge.clip_score(imgs_on[:k_swap], swap_caps_a)["mean"]), 3)
        eval_metrics["facet_swap_full_clip"] = {
            "clip_base_a": clip_a_base,
            "clip_hybrid_to_caption_a": round(float(judge.clip_score(imgs_swap_full, swap_caps_a)["mean"]), 3),
            "clip_hybrid_to_caption_b": round(float(judge.clip_score(imgs_swap_full, swap_caps_b)["mean"]), 3),
        }
        eval_metrics["facet_swap_5tok_clip"] = {
            "clip_base_a": clip_a_base,
            "clip_hybrid_to_caption_a": round(float(judge.clip_score(imgs_swap_5tok, swap_caps_a)["mean"]), 3),
            "clip_hybrid_to_caption_b": round(float(judge.clip_score(imgs_swap_5tok, swap_caps_b)["mean"]), 3),
        }
        eval_metrics["facet_swap_5tok_boost_clip"] = {
            "clip_base_a": clip_a_base,
            "clip_hybrid_to_caption_a": round(float(judge.clip_score(imgs_swap_5tok_boost, swap_caps_a)["mean"]), 3),
            "clip_hybrid_to_caption_b": round(float(judge.clip_score(imgs_swap_5tok_boost, swap_caps_b)["mean"]), 3),
        }

        del judge
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        eval_metrics["metrics_error"] = str(exc)

    receipt = {
        "experiment": args.experiment_id,
        "base_repo": args.base_repo,
        "compare_t5_repo": args.compare_t5_repo or None,
        "compare_t5_key": args.compare_t5_key or None,
        "lucia_model": args.lucia_model,
        "depth": args.depth,
        "scene_layers": scene_layers,
        "n_trainable_scene_params": n_trainable,
        "n_total_params": n_trunk_total,
        "lucia_doc_stats": doc_data["lucia_doc_stats"],
        "lucia_spec_val_stats": doc_data["lucia_spec_val_stats"],
        "eval": eval_metrics,
        "sample_lucia_val_doc_0": doc_data["lucia_raw_docs"][actual_tr][:1200],
        "sample_lucia_spec_val_doc_0": doc_data["lucia_spec_val_raw_docs"][0][:1200],
        "hf_repo": args.hf_repo,
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    trunk.to("cpu")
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
        track_name=f"coco256_{args.lucia_model}_scene_doc",
    )
    receipt["hf_bundle_dir"] = str(bundle_dir)
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[{args.experiment_id} COMPLETE] {json.dumps(eval_metrics)}", flush=True)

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
    p_ex.add_argument("--depth", type=str, default="deep", choices=["simple", "medium", "deep"])
    p_ex.add_argument("--limit", type=int, default=16)
    p_ex.add_argument("--batch-size", type=int, default=4)
    p_ex.add_argument("--max-new-tokens", type=int, default=420)
    p_ex.add_argument("--max-sections", type=int, default=24)
    p_ex.add_argument("--exclude-wordings", type=str, default="caption")
    p_ex.add_argument("--out-dir", type=str, required=True)

    p_tr = sub.add_parser("train-secondary", help="Train & evaluate frozen-trunk secondary Lucia scene conditioning")
    p_tr.add_argument("--experiment-id", type=str, default="M015_lucia_2b_scene_doc_v3")
    p_tr.add_argument("--base-repo", type=str, default="AbstractPhil/unified-flow-dit-coco256-lucia-2b-v1.2")
    p_tr.add_argument("--lucia-model", type=str, default="lucia_2b_v12")
    p_tr.add_argument("--compare-t5-repo", type=str, default="", help="Optional published FLAN-T5 HF repo for 1:1 eval")
    p_tr.add_argument("--compare-t5-key", type=str, default="", help="e.g. flan_t5_large or flan_t5_xl")
    p_tr.add_argument("--depth", type=str, default="deep", choices=["simple", "medium", "deep"])
    p_tr.add_argument("--n-train", type=int, default=1024)
    p_tr.add_argument("--n-val", type=int, default=256)
    p_tr.add_argument("--gen-batch-size", type=int, default=16)
    p_tr.add_argument("--max-sections", type=int, default=24)
    p_tr.add_argument("--scene-dim", type=int, default=512)
    p_tr.add_argument("--scene-layers", type=int, default=2)
    p_tr.add_argument("--all-layers", action="store_true")
    p_tr.add_argument("--facet-only-drop-prob", type=float, default=0.30)
    p_tr.add_argument("--co-train-find-prob", type=float, default=0.0, help="Prob of FIND_ON co-training step (e.g. 0.50)")
    p_tr.add_argument("--spec-train-mix-prob", type=float, default=0.0, help="Prob of mixing picture-free spec_full into train")
    p_tr.add_argument("--swap-optics-scale", type=float, default=1.75, help="Boosted optics+affect scale for facet swap")
    p_tr.add_argument("--steps", type=int, default=4000)
    p_tr.add_argument("--batch-size", type=int, default=32)
    p_tr.add_argument("--lr", type=float, default=3e-4)
    p_tr.add_argument("--eval-samples", type=int, default=256)
    p_tr.add_argument("--ode-steps", type=int, default=25)
    p_tr.add_argument("--seed", type=int, default=1)
    p_tr.add_argument("--cache-dir", type=str, default="/content/cache/m015_lucia_scene")
    p_tr.add_argument("--out-dir", type=str, default="/content/runs/m015_lucia_scene")
    p_tr.add_argument("--hf-repo", type=str, default="AbstractPhil/unified-flow-dit-coco256-lucia-2b-scene-doc-v3")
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
