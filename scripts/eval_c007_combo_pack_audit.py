#!/usr/bin/env python3
"""
Post-Training Combo-Pack vs Solo-Lucia vs GPT-6 Luna Teacher Audit for C007
===========================================================================

Evaluates the trained C007 512x512 UnifiedFlowDiT checkpoint on the EXACT same `N=256` held-out
`val2017` photos, GT boxes, and deterministic ODE noise (`seed=20260707`) across four scene-document
writers so C007 directly measures how well the 3-model Apache-2.0 combo pack works:

  (a) `luna_teacher_fused`: GPT-6 Luna teacher scene document from
      `AbstractPhil/thought-symbolic-image-recaptioned` (reviewed by Claude Haiku; the training teacher).
  (b) `luna_wrong_doc`: Photo `i-1`'s GPT-6 Luna teacher scene document (wrong-document causal control).
  (c) `combo_chain_fused` & `combo_chain_main`: 3-model helped-look combo pack
      (`WD-EVA02-large v3` tagger -> base `Qwen3.5-2B` DRAFT captioner -> merged `Lucia 2B v1.2`)
      reading the held-out val2017 photos.
  (d) `lucia_solo_fused` & `lucia_solo_main`: Solo `Lucia 2B v1.2` reading the exact same photos
      with NO tagger and NO helper caption.
  (e) `combo_wrong_doc`: Photo `i-1`'s 3-model combo-pack document (tests whether the combo pack's
      own writing causally steers the generated picture).

Outputs:
  - Held-out velocity MSE diagnostics (`val_mse_combo_audit`)
  - Full `evaluate_lucia_scene_and_anatomy` table (CLIP own/scene/wrong-doc, pixel L1, Faster R-CNN
    per-box hit rate / mean IoU / IoU>=0.50 / count MAE, per-box crop CLIP, 17-keypoint pose sanity)
  - Dedicated 5-column 512x512 visual sheet `c007_combo_pack_vs_solo_vs_luna.png`
  - Optional `cc-by-nc-sa-4.0` JSONL log of the 256 held-out combo-pack & solo Lucia documents
  - Appends the honest GPT-6 Luna provenance note + Combo-Pack Audit table into `hf_export/README.md`
    and optionally uploads the updated assets directly to the Hugging Face model repo.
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
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geofractal.model.unified_flow_dit.flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig
from geofractal.model.unified_flow_dit.helped_caption_pipeline import (
    MAX_HELPER_TAGS,
    RECAPTIONED_DATASET_REPO,
    WD_EVA02_TAGGER_REPO,
    SharedWeightHelpedLuciaRunner,
    WDTaggerV3BatchRunner,
    _bank_helped_dataset_to_hf,
    _reopen_mmap_tensor,
    build_describing_scene_text,
    clean_one_line,
    load_recaptioned_coco_scene_docs,
)
from geofractal.model.unified_flow_dit.lucia_eval_audit import evaluate_lucia_scene_and_anatomy
from geofractal.model.unified_flow_dit.lucia_scene import (
    LUCIA_ADAPTER_SPECS,
    LuciaSceneDocument,
    LuciaSceneDocumentEncoderConfig,
    format_lucia_image_prompt,
    parse_lucia_document,
)
from geofractal.model.unified_flow_dit.real_image_pipeline import (
    FLUX2_VAE_ID,
    Flux2VAEWrapper,
    save_labeled_comparison_grid,
    unpatchify_latents,
)
from geofractal.model.unified_flow_dit.rotary_find import PhaseKeyBank


def _pad_to_len(h: torch.Tensor, m: torch.Tensor, target_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    L = int(h.shape[1])
    if L == target_len:
        return h, m
    if L > target_len:
        return h[:, :target_len, :], m[:, :target_len]
    pad_l = target_len - L
    return F.pad(h, (0, 0, 0, pad_l)), F.pad(m, (0, pad_l), value=False)


def _assemble_find_batch(
    idx: torch.Tensor,
    cap_h: torch.Tensor,
    cap_m: torch.Tensor,
    cat_embs: torch.Tensor,
    query_key_ids: torch.Tensor,
    obj_cat_ids: torch.Tensor,
    phase_bank: PhaseKeyBank,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    B = idx.shape[0]
    L_cap = cap_h.shape[1]
    K_obj = obj_cat_ids.shape[1]
    cids = obj_cat_ids[idx]
    obj_valid = cids >= 0
    safe_cids = cids.clamp(min=0).long()
    obj_h = cat_embs[safe_cids].to(device, dtype=cap_h.dtype) * obj_valid[:, :, None].to(device, dtype=cap_h.dtype)
    cond = torch.cat((cap_h, obj_h), dim=1)
    cond_mask = torch.cat((cap_m, obj_valid.to(device)), dim=1)
    q_ids = query_key_ids[idx].long()
    q_bound = (q_ids >= 0).to(device)
    q_phases = phase_bank.lookup(q_ids).to(device)
    slot_ids = torch.arange(K_obj)[None, :].expand(B, -1)
    k_ids = torch.cat(
        (torch.full((B, L_cap), -1, dtype=torch.long), torch.where(obj_valid, slot_ids, torch.full_like(slot_ids, -1))),
        dim=1,
    )
    return {
        "cond": cond,
        "cond_mask": cond_mask,
        "query_phases": q_phases,
        "key_phases": phase_bank.lookup(k_ids).to(device),
        "query_bound_mask": q_bound,
        "key_bound_mask": (k_ids >= 0).to(device),
    }


@torch.no_grad()
def generate_solo_lucia_docs_batch(
    vlm: SharedWeightHelpedLuciaRunner,
    images: Sequence[Image.Image],
    *,
    depth: str = "medium",
    full: bool = True,
    max_new_tokens: int = 320,
    batch_size: int = 32,
) -> List[LuciaSceneDocument]:
    """Row (d): Solo Lucia v1.2 reading photos directly with NO helper tags and NO helper caption."""
    if not vlm._merged:
        vlm.merge_for_lucia()
    orig_side = vlm.tokenizer.padding_side
    vlm.tokenizer.padding_side = "left"
    docs: List[LuciaSceneDocument] = []
    N = len(images)
    t0 = time.perf_counter()
    try:
        prompt_txt = format_lucia_image_prompt(depth=depth, full=full, helper_caption="", helper_tags="")
        for s0 in range(0, N, batch_size):
            s1 = min(N, s0 + batch_size)
            chunk_ims = [im.convert("RGB") for im in images[s0:s1]]
            texts = [
                vlm.processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt_txt}]}],
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=False,
                )
                for im in chunk_ims
            ]
            inputs = vlm.processor(text=texts, images=chunk_ims, padding=True, return_tensors="pt").to(vlm.device)
            plen = inputs["input_ids"].shape[1]
            gen = vlm.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=vlm.tokenizer.pad_token_id,
            )
            decoded = vlm.processor.batch_decode(gen[:, plen:], skip_special_tokens=True)
            for raw in decoded:
                docs.append(parse_lucia_document(raw.strip(), depth=depth))
        el = time.perf_counter() - t0
        n_ok = sum(1 for d in docs if d.is_well_formed)
        print(f"  [ROW D:LUCIA-SOLO] {N}/{N} docs | well_formed={n_ok}/{N} ({100.0*n_ok/max(N,1):.1f}%) in {el:.1f}s", flush=True)
    finally:
        vlm.tokenizer.padding_side = orig_side
    return docs


def render_combo_pack_markdown_section(
    audit_rows: Dict[str, Dict[str, Any]],
    val_mse_rows: Dict[str, float],
    meta: Dict[str, Any],
) -> str:
    """Render an honest model-card appendix separating GPT-6 Luna teacher docs from Combo-Pack & Solo-Lucia."""
    lines = [
        "\n## Scene-Document Writer Attribution & 3-Model Combo-Pack Evaluation (`N=" + str(meta.get("n_eval", 256)) + "` Held-Out `val2017`)\n",
        "- **Training Scene-Document Provenance**: The `~58,533` train / `~3,150` val scene documents loaded from `AbstractPhil/thought-symbolic-image-recaptioned` were written primarily by **GPT-6 Luna** (reviewed by Claude Haiku) — the teacher corpus Lucia v1.2 learned from, *not* Lucia's own writing.",
        "- **Held-Out Combo-Pack Test (Rows `c` & `d`)**: Evaluated on the exact same held-out `val2017` photos, guaranteed GT boxes, and deterministic ODE noise (`seed=20260707`, 25-step Midpoint `CFG=5.0`) across:",
        "  - **`luna_teacher_fused`**: GPT-6 Luna teacher scene document (reviewed by Claude Haiku).",
        "  - **`combo_chain_fused` / `combo_chain_main` (Row `c`)**: 3-model helped-look combo pack (`SmilingWolf/wd-eva02-large-tagger-v3` → base `Qwen/Qwen3.5-2B` DRAFT captioner → merged `Lucia 2B v1.2`, well-formed `" + f"{meta.get('combo_well_formed_pct', 0.0):.1f}%" + "`).",
        "  - **`lucia_solo_fused` / `lucia_solo_main` (Row `d`)**: Solo `Lucia 2B v1.2` reading each photo with **no tagger and no helper caption** (well-formed `" + f"{meta.get('solo_well_formed_pct', 0.0):.1f}%" + "`).",
        "  - **`luna_wrong_doc` & `combo_wrong_doc`**: Photo `i-1`'s scene document fed alongside photo `i`'s caption & boxes (causal steering control).\n",
        "| Condition | `Val v_MSE` ↓ | `CLIP(own)` ↑ | `CLIP(own scene)` ↑ | `CLIP(wrong doc)` | `Box Hit` ↑ | `Box Mean IoU` ↑ | `Crop CLIP` ↑ | `Pose Valid` ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order = [
        "real_gt",
        "bare_human_gt",
        "luna_teacher_fused",
        "luna_wrong_doc",
        "combo_chain_fused",
        "combo_wrong_doc",
        "combo_chain_main",
        "lucia_solo_fused",
        "lucia_solo_main",
    ]
    for k in order:
        if k not in audit_rows:
            continue
        r = audit_rows[k]
        vm = val_mse_rows.get(k, "—")
        lines.append(
            f"| `{k}` | `{vm}` | `{r.get('clip_own', '—')}` | `{r.get('clip_own_scene', '—')}` | "
            f"`{r.get('clip_wrong_doc', '—')}` | `{r.get('box_hit_rate', '—')}` | "
            f"`{r.get('box_mean_iou', '—')}` | `{r.get('crop_clip_mean', '—')}` | `{r.get('pose_valid_rate', '—')}` |"
        )
    lines.append("\n### `c007_combo_pack_vs_solo_vs_luna.png`\n![c007_combo_pack_vs_solo_vs_luna.png](c007_combo_pack_vs_solo_vs_luna.png)\n")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=str, default="/content/runs/c007_all92k_coco512/hf_export")
    parser.add_argument("--cache-dir", type=str, default="/content/cache/c007_all92k_recaptioned_coco512")
    parser.add_argument("--out-dir", type=str, default="/content/runs/c007_all92k_coco512")
    parser.add_argument("--encoder-key", type=str, default="lucia_2b_v12")
    parser.add_argument("--lucia-depth", type=str, default="medium")
    parser.add_argument("--n-eval", type=int, default=256)
    parser.add_argument("--ode-steps", type=int, default=25)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--vlm-batch-size", type=int, default=32)
    parser.add_argument("--hf-repo", type=str, default="AbstractPhil/unified-flow-dit-base-coco512-lucia-2b-c007")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--skip-detectors", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    comp_dtype = torch.bfloat16 if use_amp else torch.float32
    t0 = time.perf_counter()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir)

    # 1. Load persistent Pass-0 metadata & normalized tokens from C007 cache
    p0_candidates = sorted(cache_dir.glob("vae_pass0_meta_*.pt"))
    if not p0_candidates:
        raise FileNotFoundError(f"No vae_pass0_meta_*.pt found in {cache_dir}")
    p0 = torch.load(p0_candidates[-1], map_location="cpu", weights_only=False)

    actual_tr = int(p0["n_train"])
    actual_va = int(p0["n_val"])
    N_all = actual_tr + actual_va
    ev_idx = p0["eval_val_global_indices"][: int(args.n_eval)].long()
    n_ev = int(ev_idx.numel())
    val_images_uint8 = p0["val_images_uint8"][:n_ev]
    image_size = int(val_images_uint8.shape[-1])
    grid = image_size // 16
    n_tok = grid * grid

    tok_path = cache_dir / f"all_tokens_coco{image_size}_fp16.bin"
    all_tokens = _reopen_mmap_tensor(tok_path, (N_all, n_tok, 128), torch.float16)
    new_mean_128 = p0["patch_mean_128"].float()
    new_std_128 = p0["patch_std_128"].float().clamp_min(1e-5)
    query_key_ids = p0["query_key_ids"]
    obj_cat_ids = p0["obj_cat_ids"]
    bboxes_norm = p0["bboxes_norm"]
    cat_names = p0["cat_names"]
    image_ids = p0["image_ids"]
    primary_human = p0["primary_human_captions"]
    ev_human_caps = [primary_human[int(gi)] for gi in ev_idx.tolist()]

    # Load matching GPT-6 Luna teacher docs for the exact eval val2017 IDs
    recaptioned = load_recaptioned_coco_scene_docs(RECAPTIONED_DATASET_REPO)
    luna_docs: List[LuciaSceneDocument] = []
    luna_caps: List[str] = []
    for gi in ev_idx.tolist():
        iid = int(image_ids[int(gi)].item())
        rec = recaptioned.get(("val2017", iid))
        if rec is not None:
            luna_docs.append(rec["doc"])
            luna_caps.append(rec["caption"])
        else:
            fallback_cap = primary_human[int(gi)]
            luna_docs.append(parse_lucia_document(f"see: {fallback_cap}\ncaption: {fallback_cap}", depth=args.lucia_depth))
            luna_caps.append(fallback_cap)

    # Convert val_images_uint8 [n_ev, 3, H, W] -> 384x384 RGB PIL thumbnails for Pass 1-3 & Solo Lucia
    pil_thumbs = [
        Image.fromarray(val_images_uint8[i].permute(1, 2, 0).numpy(), mode="RGB").resize((384, 384), Image.BICUBIC)
        for i in range(n_ev)
    ]

    # 2. Run Row (c) 3-Model Combo Pack AND Row (d) Solo Lucia 2B v1.2 on the exact N=256 held-out photos!
    print(f"\n[COMBO AUDIT] Generating Row (c) 3-Model Combo Pack & Row (d) Solo Lucia on N={n_ev} val2017 photos...", flush=True)
    tagger = WDTaggerV3BatchRunner(device=device)
    helper_tags = tagger.tag_images_batch(pil_thumbs, batch_size=64, max_tags=MAX_HELPER_TAGS)
    tagger.unload()

    vlm = SharedWeightHelpedLuciaRunner(model_key=args.encoder_key, device=device)
    helper_caps = vlm.generate_helper_captions_batch(
        pil_thumbs, ev_human_caps, preset="detailed", max_new_tokens=140, batch_size=args.vlm_batch_size
    )
    vlm.merge_for_lucia()
    combo_docs = vlm.generate_helped_lucia_docs_batch(
        pil_thumbs, helper_caps, helper_tags, depth=args.lucia_depth, full=True, max_new_tokens=320, batch_size=args.vlm_batch_size
    )
    solo_docs = generate_solo_lucia_docs_batch(
        vlm, pil_thumbs, depth=args.lucia_depth, full=True, max_new_tokens=320, batch_size=args.vlm_batch_size
    )

    combo_wf_pct = 100.0 * sum(1 for d in combo_docs if d.is_well_formed) / max(n_ev, 1)
    solo_wf_pct = 100.0 * sum(1 for d in solo_docs if d.is_well_formed) / max(n_ev, 1)
    combo_desc_texts = [build_describing_scene_text(d, fallback=hc) for d, hc in zip(combo_docs, helper_caps)]
    solo_desc_texts = [build_describing_scene_text(d, fallback=cap) for d, cap in zip(solo_docs, ev_human_caps)]
    combo_caps = [clean_one_line(d.caption or hc) for d, hc in zip(combo_docs, helper_caps)]
    solo_caps = [clean_one_line(d.caption or cap) for d, cap in zip(solo_docs, ev_human_caps)]

    # Save reusable JSONL of all 256 held-out combo-pack & solo rows (non-commercial cc-by-nc-sa-4.0)
    rows_jsonl = out_dir / "c007_val256_combo_vs_solo_vs_luna.jsonl"
    with open(rows_jsonl, "w", encoding="utf-8") as fh:
        for i, gi in enumerate(ev_idx.tolist()):
            fh.write(json.dumps({
                "image_id": int(image_ids[int(gi)].item()),
                "human_caption": ev_human_caps[i],
                "luna_teacher_caption": luna_caps[i],
                "helper_tags": helper_tags[i],
                "helper_caption": helper_caps[i],
                "combo_well_formed": bool(combo_docs[i].is_well_formed),
                "combo_raw": combo_docs[i].raw_text,
                "combo_caption": combo_caps[i],
                "solo_well_formed": bool(solo_docs[i].is_well_formed),
                "solo_raw": solo_docs[i].raw_text,
                "solo_caption": solo_caps[i],
            }, ensure_ascii=False) + "\n")

    # Encode all text views & Pentachoron section bundles with merged Lucia 2B v1.2
    L_dense = 128
    ev_human_h, ev_human_m = vlm.encode_texts_bf16(ev_human_caps, max_len=L_dense, batch_size=64)
    ev_combo_main_h, ev_combo_main_m = vlm.encode_texts_bf16(combo_desc_texts, max_len=L_dense, batch_size=64)
    ev_solo_main_h, ev_solo_main_m = vlm.encode_texts_bf16(solo_desc_texts, max_len=L_dense, batch_size=64)
    null_h, null_m = vlm.encode_texts_bf16([" "], max_len=L_dense, batch_size=1)
    cat_embs = vlm.encode_pooled_phrases_bf16(cat_names, batch_size=128)

    luna_bundle = vlm.encode_documents_to_section_bundle(luna_docs, max_sections=24, max_doc_tokens=384, batch_size=32)
    combo_bundle = vlm.encode_documents_to_section_bundle(combo_docs, max_sections=24, max_doc_tokens=384, batch_size=32)
    solo_bundle = vlm.encode_documents_to_section_bundle(solo_docs, max_sections=24, max_doc_tokens=384, batch_size=32)
    vlm.unload()

    # 3. Load trained C007 AutoModel directly from local hf_export (or HF repo)
    from transformers import AutoModel

    print(f"\n[COMBO AUDIT] Loading trained C007 checkpoint from {model_dir}...", flush=True)
    hf_m = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True).to(device).eval()
    model = hf_m.model
    flow_shift = float(getattr(hf_m.config, "flow_shift", 2.5))
    cond_dim = int(ev_human_h.shape[-1])
    K_obj = int(obj_cat_ids.shape[1])

    null_dense_h = null_h[0].to(device=device, dtype=comp_dtype)
    null_dense_m = null_m[0].to(device=device, dtype=torch.bool)
    null_dense_h_full = torch.cat((null_dense_h, torch.zeros((K_obj, cond_dim), device=device, dtype=comp_dtype)), dim=0)
    null_dense_m_full = torch.cat((null_dense_m, torch.zeros((K_obj,), device=device, dtype=torch.bool)), dim=0)
    phase_bank = PhaseKeyBank(num_keys=32, pairs=16, mode="random", seed=20261211)

    def _roll_bundle(b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.roll(shifts=1, dims=0) for k, v in b.items()}

    luna_wrong_bundle = _roll_bundle(luna_bundle)
    combo_wrong_bundle = _roll_bundle(combo_bundle)

    # 4. Held-out Velocity MSE on identical val noise (seed=20260708)
    ev_gen = torch.Generator().manual_seed(20260708)
    val_noise = torch.randn((n_ev, n_tok, 128), generator=ev_gen, dtype=torch.float32)
    val_t = torch.rand((n_ev,), generator=ev_gen, dtype=torch.float32).clamp(0.02, 0.98)

    @torch.no_grad()
    def _eval_mse(text_h: torch.Tensor, text_m: torch.Tensor, bundle: Optional[Dict[str, torch.Tensor]]) -> float:
        mses = []
        for s0 in range(0, n_ev, 32):
            s1 = min(n_ev, s0 + 32)
            ic = ev_idx[s0:s1]
            x0 = all_tokens[ic].to(device, dtype=torch.float32)
            ch, cm = _pad_to_len(text_h[s0:s1], text_m[s0:s1], L_dense)
            fb = _assemble_find_batch(ic, ch.to(device, dtype=comp_dtype), cm.to(device), cat_embs, query_key_ids, obj_cat_ids, phase_bank, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                sc_t = sc_m = sc_g = None
                if bundle is not None:
                    sc_e = model.encode_scene_bundle(
                        bundle["section_embs"][s0:s1].to(device, dtype=comp_dtype),
                        bundle["role_ids"][s0:s1].to(device),
                        bundle["facet_ids"][s0:s1].to(device),
                        bundle["prov_ids"][s0:s1].to(device),
                        bundle["valid_mask"][s0:s1].to(device),
                    )
                    sc_t, sc_m, sc_g = sc_e.scene_tokens, sc_e.scene_mask, sc_e.scene_global
                r = model.rectified_flow_loss(
                    x0, grid, grid, cond=fb["cond"], cond_valid_mask=fb["cond_mask"],
                    query_phases=fb["query_phases"], key_phases=fb["key_phases"],
                    query_bound_mask=fb["query_bound_mask"], key_bound_mask=fb["key_bound_mask"],
                    x0_weight=0.0, find_enabled=True, t=val_t[s0:s1].to(device), noise=val_noise[s0:s1].to(device),
                    scene_cond=sc_t, scene_valid_mask=sc_m, scene_global=sc_g,
                    scene_scale=1.0 if sc_t is not None else 0.0,
                    scene_fusion_scale=1.0 if sc_t is not None else 0.0,
                )
            mses.append(float(r["v_loss"].item()))
        return round(float(np.mean(mses)), 5)

    val_mse_rows = {
        "bare_human_gt": _eval_mse(ev_human_h, ev_human_m, None),
        "luna_teacher_fused": _eval_mse(ev_human_h, ev_human_m, luna_bundle),
        "luna_wrong_doc": _eval_mse(ev_human_h, ev_human_m, luna_wrong_bundle),
        "combo_chain_fused": _eval_mse(ev_human_h, ev_human_m, combo_bundle),
        "combo_wrong_doc": _eval_mse(ev_human_h, ev_human_m, combo_wrong_bundle),
        "combo_chain_main": _eval_mse(ev_combo_main_h, ev_combo_main_m, None),
        "lucia_solo_fused": _eval_mse(ev_human_h, ev_human_m, solo_bundle),
        "lucia_solo_main": _eval_mse(ev_solo_main_h, ev_solo_main_m, None),
    }
    print(f"[COMBO AUDIT VAL MSE] {json.dumps(val_mse_rows)}", flush=True)

    # 5. Sample all 8 conditions on IDENTICAL deterministic ODE noise (seed=20260707)
    s_noise = torch.randn((n_ev, n_tok, 128), generator=torch.Generator().manual_seed(20260707), dtype=torch.float32)

    @torch.no_grad()
    def _sample(text_h: torch.Tensor, text_m: torch.Tensor, bundle: Optional[Dict[str, torch.Tensor]]) -> torch.Tensor:
        outs = []
        for s0 in range(0, n_ev, 32):
            s1 = min(n_ev, s0 + 32)
            ic = ev_idx[s0:s1]
            b = int(ic.shape[0])
            ch, cm = _pad_to_len(text_h[s0:s1], text_m[s0:s1], L_dense)
            fb = _assemble_find_batch(ic, ch.to(device, dtype=comp_dtype), cm.to(device), cat_embs, query_key_ids, obj_cat_ids, phase_bank, device)
            u, um = null_dense_h_full[None].expand(b, -1, -1), null_dense_m_full[None].expand(b, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                sc_t = sc_m = sc_g = None
                if bundle is not None:
                    sc_e = model.encode_scene_bundle(
                        bundle["section_embs"][s0:s1].to(device, dtype=comp_dtype),
                        bundle["role_ids"][s0:s1].to(device),
                        bundle["facet_ids"][s0:s1].to(device),
                        bundle["prov_ids"][s0:s1].to(device),
                        bundle["valid_mask"][s0:s1].to(device),
                    )
                    sc_t, sc_m, sc_g = sc_e.scene_tokens, sc_e.scene_mask, sc_e.scene_global
                tok = model.cfg_sample(
                    s_noise[s0:s1].to(device), grid, grid,
                    steps=int(args.ode_steps), method="midpoint", cfg_scale=float(args.cfg_scale),
                    cond=fb["cond"], uncond=u, cond_valid_mask=fb["cond_mask"], uncond_valid_mask=um,
                    query_phases=fb["query_phases"], key_phases=fb["key_phases"],
                    query_bound_mask=fb["query_bound_mask"], key_bound_mask=fb["key_bound_mask"],
                    find_enabled=True,
                    scene_cond=sc_t, scene_valid_mask=sc_m, scene_global=sc_g,
                    scene_scale=1.0 if sc_t is not None else 0.0,
                    scene_fusion_scale=1.0 if sc_t is not None else 0.0,
                    flow_shift=flow_shift,
                )
            outs.append(tok.float().cpu())
        toks = torch.cat(outs, dim=0)
        unnorm = toks * new_std_128.view(1, 1, 128) + new_mean_128.view(1, 1, 128)
        return unpatchify_latents(unnorm, grid, grid, patch_size=2)

    lats = {
        "bare_human_gt": _sample(ev_human_h, ev_human_m, None),
        "luna_teacher_fused": _sample(ev_human_h, ev_human_m, luna_bundle),
        "luna_wrong_doc": _sample(ev_human_h, ev_human_m, luna_wrong_bundle),
        "combo_chain_fused": _sample(ev_human_h, ev_human_m, combo_bundle),
        "combo_wrong_doc": _sample(ev_human_h, ev_human_m, combo_wrong_bundle),
        "combo_chain_main": _sample(ev_combo_main_h, ev_combo_main_m, None),
        "lucia_solo_fused": _sample(ev_human_h, ev_human_m, solo_bundle),
        "lucia_solo_main": _sample(ev_solo_main_h, ev_solo_main_m, None),
    }

    hf_m.to("cpu")
    del hf_m, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    vae = Flux2VAEWrapper(device=device)
    imgs_by_cond: Dict[str, torch.Tensor] = {"real_gt": val_images_uint8}
    for k, lt in lats.items():
        imgs_by_cond[k] = vae.decode_latents_uint8(lt.float(), batch_size=16)
    vae.unload()

    from geofractal.router.prefab.agatha_v2.metrics import ClipJudge

    judge = ClipJudge(device=str(device))
    ev_gt_boxes, ev_gt_names = [], []
    for gi in ev_idx.tolist():
        r_b, r_n = [], []
        for cid, bb in zip(obj_cat_ids[int(gi)].tolist(), bboxes_norm[int(gi)].tolist()):
            if int(cid) >= 0:
                r_b.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
                r_n.append(cat_names[int(cid)] if 0 <= int(cid) < len(cat_names) else "object")
        ev_gt_boxes.append(r_b)
        ev_gt_names.append(r_n)

    wrong_combo_caps = [combo_caps[(i - 1) % n_ev] for i in range(n_ev)]
    audit_rows = evaluate_lucia_scene_and_anatomy(
        imgs_by_cond,
        human_captions=ev_human_caps,
        own_scene_captions=combo_caps,
        wrong_scene_captions=wrong_combo_caps,
        gt_boxes_norm_list=ev_gt_boxes,
        gt_cat_names_list=ev_gt_names,
        judge=judge,
        device=device,
        right_doc_key="combo_chain_fused",
        run_detectors=(not args.skip_detectors),
    )
    del judge
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. Save dedicated 5-column visual sheet comparing Real | Luna Teacher | 3-Model Combo | Solo Lucia | Wrong Doc
    k_vis = min(6, n_ev)
    grid_path = out_dir / "c007_combo_pack_vs_solo_vs_luna.png"
    save_labeled_comparison_grid(
        None,
        grid_path,
        col_labels=[
            "Real COCO-512\n(Ground Truth)",
            "GPT-6 Luna Teacher\n(Recaptioned Doc)",
            "3-Model Combo Pack\n(Row c: Helped Lucia)",
            "Solo Lucia 2B v1.2\n(Row d: No Helpers)",
            "Combo WRONG Doc\n(Photo i-1 Control)",
        ],
        columns=[
            val_images_uint8[:k_vis],
            imgs_by_cond["luna_teacher_fused"][:k_vis],
            imgs_by_cond["combo_chain_fused"][:k_vis],
            imgs_by_cond["lucia_solo_fused"][:k_vis],
            imgs_by_cond["combo_wrong_doc"][:k_vis],
        ],
        row_labels=[f"Val #{i + 1}" for i in range(k_vis)],
        title="C007 Scene-Writer Showdown: GPT-6 Luna Teacher vs 3-Model Combo Pack (Row c) vs Solo Lucia (Row d) vs Wrong Doc",
    )

    meta = {
        "n_eval": n_ev,
        "combo_well_formed_pct": round(combo_wf_pct, 1),
        "solo_well_formed_pct": round(solo_wf_pct, 1),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    payload = {
        "meta": meta,
        "val_mse_combo_audit": val_mse_rows,
        "combo_pack_audit": audit_rows,
        "grid_path": str(grid_path),
        "rows_jsonl": str(rows_jsonl),
    }
    audit_json = out_dir / "c007_combo_pack_audit.json"
    audit_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Copy visual sheet + audit JSON into hf_export and append accurate provenance + table to README.md
    if model_dir.exists():
        import shutil
        shutil.copyfile(grid_path, model_dir / grid_path.name)
        shutil.copyfile(audit_json, model_dir / audit_json.name)
        readme_path = model_dir / "README.md"
        if readme_path.exists():
            old_md = readme_path.read_text(encoding="utf-8")
            section_md = render_combo_pack_markdown_section(audit_rows, val_mse_rows, meta)
            marker = "## Scene-Document Writer Attribution"
            if marker in old_md:
                old_md = old_md[: old_md.index(marker)].rstrip() + "\n"
            readme_path.write_text(old_md.rstrip() + "\n" + section_md, encoding="utf-8")

        if args.push_hf:
            tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
            if tok and args.hf_repo:
                from huggingface_hub import HfApi
                api = HfApi(token=tok)
                for fname in (grid_path.name, audit_json.name, "README.md"):
                    fpath = model_dir / fname
                    if fpath.exists():
                        api.upload_file(path_or_fileobj=str(fpath), path_in_repo=fname, repo_id=args.hf_repo, repo_type="model")
                print(f"[COMBO AUDIT PUSHED] Updated {args.hf_repo} with Row (c)/(d) audit & GPT-6 Luna attribution", flush=True)

    print(f"\n[COMBO AUDIT DONE] Elapsed={meta['elapsed_sec']}s -> {audit_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
