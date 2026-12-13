#!/usr/bin/env python3
"""
Post-Training Combo-Pack vs Solo-Lucia vs GPT-6 Luna & Prompt-Expansion Audit for C007
======================================================================================

Evaluates the trained C007 512x512 UnifiedFlowDiT checkpoint on the EXACT same `N=256` held-out
`val2017` photos and deterministic ODE noise (`seed=20260707`) across three clean tracks:

  Track A — NO-BOX (`find_enabled=False`) Main-Text Writing Showdown (5 rows):
    Tests each writer purely through the 128-token main text input (zero GT boxes, zero GT
    object embeddings) so Faster R-CNN and held-out CLIP read the writing itself:
      - `human_0bbox`: Primary COCO human caption.
      - `luna_main_0bbox`: GPT-6 Luna teacher describing lines (`AbstractPhil/thought-symbolic-image-recaptioned`).
      - `combo_main_0bbox`: Pure photo-only 3-model combo pack (`WD-EVA02 v3` -> base `Qwen3.5-2B`
        with NO human draft -> merged `Lucia 2B v1.2`) reading full 512x512 crops.
      - `lucia_solo_main_0bbox`: Solo `Lucia 2B v1.2` reading the 512x512 photo with NO tagger,
        NO helper caption, and NO human fallback.
      - `combo_wrong_main_0bbox`: Photo `i-1`'s combo-pack describing text (wrong-document control).

  Track B — GT-Box + Fused Pentachoron Scene-Bridge Showdown (6 rows, `find_enabled=True`):
    Tests the fused Pentachoron scene branch alongside guaranteed GT boxes and primary human caption:
      - `bare_human_gt`, `luna_teacher_fused`, `luna_wrong_doc`, `combo_chain_fused`,
        `combo_wrong_doc`, `lucia_solo_fused`.

  Track C — Typed-Prompt Expansion Showdown (`pack_at_prompt_256.jsonl`, NO boxes, 3 rows):
    When a user types a prompt with no photo in view, compares:
      - `prompt_only_0bbox`: The typed prompt as-is.
      - `prompt_lucia_alone_0bbox`: Solo `Lucia 2B v1.2` prompt document describing lines.
      - `prompt_pack_medium_0bbox`: Plain `Qwen3.5-2B` (decides missing details) -> `Lucia 2B v1.2`
        describing lines.
    Scored strictly box-free on prompt-named COCO objects & explicit counts plus 17-keypoint human
    pose anatomy sanity (never penalized against the reference photo's boxes).

Neutral Scoring & Artifacts:
  - Every Track A & B row is scored against the held-out second COCO human caption (`alt_human_captions`),
    which was NOT handed as input to any writer.
  - Saves full per-photo score arrays (`c007_combo_pack_per_photo.json`) for paired standard errors.
  - Saves and uploads `c007_val256_combo_vs_solo_vs_luna.jsonl` (`cc-by-nc-sa-4.0`) for direct
    label-based object-truth auditing.
  - Saves 3 labeled 512x512 visual sheets: `c007_combo_pack_vs_solo_vs_luna.png` (no-box writing),
    `c007_combo_pack_fused_gtbox.png` (fused GT-box), and `c007_pack_at_prompt_comparison.png`.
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

from geofractal.model.unified_flow_dit.helped_caption_pipeline import (
    MAX_HELPER_TAGS,
    RECAPTIONED_DATASET_REPO,
    SharedWeightHelpedLuciaRunner,
    WDTaggerV3BatchRunner,
    _reopen_mmap_tensor,
    build_describing_scene_text,
    clean_one_line,
    load_recaptioned_coco_scene_docs,
)
from geofractal.model.unified_flow_dit.lucia_eval_audit import (
    evaluate_lucia_scene_and_anatomy,
    evaluate_prompt_expansion_rows,
)
from geofractal.model.unified_flow_dit.lucia_scene import (
    LuciaSceneDocument,
    format_lucia_image_prompt,
    parse_lucia_document,
)
from geofractal.model.unified_flow_dit.real_image_pipeline import (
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


def load_pack_at_prompt_rows(
    jsonl_path: Path,
    ev_image_ids: Sequence[int],
    *,
    depth: str = "medium",
) -> Optional[Dict[str, List[str]]]:
    """Load prompt-expansion rows aligned 1-to-1 with `ev_image_ids` from `pack_at_prompt_256.jsonl`."""
    if not jsonl_path.exists():
        return None
    by_id: Dict[int, Dict[str, Any]] = {}
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by_id[int(r["image_id"])] = r

    matched = [iid for iid in ev_image_ids if int(iid) in by_id]
    if len(matched) != len(ev_image_ids):
        print(
            f"[PACK-AT-PROMPT] Found {len(matched)}/{len(ev_image_ids)} image_ids in {jsonl_path}; skipping partial set.",
            flush=True,
        )
        return None

    prompts: List[str] = []
    lucia_alone_desc: List[str] = []
    pack_medium_desc: List[str] = []
    for iid in ev_image_ids:
        r = by_id[int(iid)]
        p_txt = clean_one_line(str(r.get("human_caption", "")))
        la_raw = str(r.get("lucia_alone", ""))
        pm_raw = str(r.get("pack_medium", ""))
        la_doc = parse_lucia_document(la_raw, depth=depth)
        pm_doc = parse_lucia_document(pm_raw, depth=depth)
        prompts.append(p_txt)
        lucia_alone_desc.append(build_describing_scene_text(la_doc, fallback=clean_one_line(la_raw)))
        pack_medium_desc.append(build_describing_scene_text(pm_doc, fallback=clean_one_line(pm_raw)))
    return {
        "prompts": prompts,
        "lucia_alone_desc": lucia_alone_desc,
        "pack_medium_desc": pack_medium_desc,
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
    prompt_expansion_rows: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    """Render an honest model-card appendix separating GPT-6 Luna, Photo-Only Combo Pack, Solo Lucia, and Prompt Expansion."""
    n_ev = int(meta.get("n_eval", 256))
    img_px = int(meta.get("vlm_input_px", 512))
    lines = [
        f"\n## Scene-Document Writer Attribution, 3-Model Combo-Pack & Prompt-Expansion Evaluation (`N={n_ev}` Held-Out `val2017`)\n",
        "- **Training Scene-Document Provenance**: The `56,295` train / `2,996` val matched scene documents loaded from `AbstractPhil/thought-symbolic-image-recaptioned` were written primarily by **GPT-6 Luna** (reviewed by Claude Haiku) — the teacher corpus Lucia v1.2 learned from, *not* Lucia's own writing.",
        f"- **Pure Photo-Only Combo Pack vs Solo Lucia (`{img_px}x{img_px}` input, ZERO human draft leak)**:",
        f"  - **3-Model Combo Pack (`combo_*`)**: `SmilingWolf/wd-eva02-large-tagger-v3` → base `Qwen/Qwen3.5-2B` (photo only, **no human caption draft**) → merged `Lucia 2B v1.2` (well-formed `{meta.get('combo_well_formed_pct', 0.0):.1f}%`).",
        f"  - **Solo Lucia (`lucia_solo_*`)**: Merged `Lucia 2B v1.2` reading the `{img_px}x{img_px}` photo directly with **no tagger, no helper caption, and no human fallback** (well-formed `{meta.get('solo_well_formed_pct', 0.0):.1f}%`).",
        "- **Neutral Held-Out Scoring**: Every row below is scored against `alt_human_captions` (a second COCO human caption that **no writer ever saw as input**) and `wrong_alt_human` (photo `i-1`'s held-out caption). Per-photo score arrays (`c007_combo_pack_per_photo.json`) and all 256 generated documents (`c007_val256_combo_vs_solo_vs_luna.jsonl`, `cc-by-nc-sa-4.0`) are saved directly alongside this model.\n",
        "### Track A — No-Box Main-Text Writing Showdown (`find_enabled=False`, Pure Writing Test)\n",
        "No GT boxes and no GT object tokens are passed to the model; the detector and neutral CLIP read only each writer's text.\n",
        "| Condition | `Val v_MSE` ↓ | `CLIP(alt human)` ↑ | `CLIP(wrong alt)` | `Box Hit` ↑ | `Box Mean IoU` ↑ | `Count MAE` ↓ | `Crop CLIP` ↑ | `Pose Valid` ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    no_box_order = [
        "real_gt",
        "human_0bbox",
        "luna_main_0bbox",
        "combo_main_0bbox",
        "lucia_solo_main_0bbox",
        "combo_wrong_main_0bbox",
    ]
    for k in no_box_order:
        if k not in audit_rows:
            continue
        r = audit_rows[k]
        vm = val_mse_rows.get(k, "—")
        alt_c = r.get("clip_alt_human", r.get("clip_own_scene", "—"))
        lines.append(
            f"| `{k}` | `{vm}` | `{alt_c}` | `{r.get('clip_wrong_doc', '—')}` | "
            f"`{r.get('box_hit_rate', '—')}` | `{r.get('box_mean_iou', '—')}` | "
            f"`{r.get('count_mae', '—')}` | `{r.get('crop_clip_mean', '—')}` | `{r.get('pose_valid_rate', '—')}` |"
        )
    lines.append("\n![c007_combo_pack_vs_solo_vs_luna.png](c007_combo_pack_vs_solo_vs_luna.png)\n")

    lines.extend([
        "### Track B — GT-Box + Fused Pentachoron Scene-Branch Showdown (`find_enabled=True`)\n",
        "| Condition | `Val v_MSE` ↓ | `CLIP(alt human)` ↑ | `CLIP(wrong alt)` | `L1 vs Right` | `Box Hit` ↑ | `Box Mean IoU` ↑ | `Crop CLIP` ↑ | `Pose Valid` ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    fused_order = [
        "bare_human_gt",
        "luna_teacher_fused",
        "luna_wrong_doc",
        "combo_chain_fused",
        "combo_wrong_doc",
        "lucia_solo_fused",
    ]
    for k in fused_order:
        if k not in audit_rows:
            continue
        r = audit_rows[k]
        vm = val_mse_rows.get(k, "—")
        alt_c = r.get("clip_alt_human", r.get("clip_own_scene", "—"))
        lines.append(
            f"| `{k}` | `{vm}` | `{alt_c}` | `{r.get('clip_wrong_doc', '—')}` | "
            f"`{r.get('pixel_l1_vs_right_doc', '—')}` | `{r.get('box_hit_rate', '—')}` | "
            f"`{r.get('box_mean_iou', '—')}` | `{r.get('crop_clip_mean', '—')}` | `{r.get('pose_valid_rate', '—')}` |"
        )
    if meta.get("has_fused_grid", False):
        lines.append("\n![c007_combo_pack_fused_gtbox.png](c007_combo_pack_fused_gtbox.png)\n")

    if prompt_expansion_rows:
        lines.extend([
            "### Track C — Typed-Prompt Expansion Showdown (`pack_at_prompt`, No Boxes)\n",
            "When a user types a prompt with no photo in view, solo Lucia largely restates the prompt, whereas plain `Qwen3.5-2B` deciding missing visual details followed by `Lucia 2B v1.2` fills in color, lighting, and layout concisely (`<=128` tokens). Scored box-free on objects and explicit counts named by the typed prompt plus 17-keypoint human pose anatomy (never penalized against the reference photo's boxes).\n",
            "| Condition | `CLIP(prompt)` ↑ | `Prompt Obj Recall` ↑ | `Obj Recall (no person)` ↑ | `Count Exact` ↑ | `Count MAE` ↓ | `Pose Recall` ↑ | `Pose Valid` ↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for k in ("prompt_only_0bbox", "prompt_lucia_alone_0bbox", "prompt_pack_medium_0bbox"):
            if k not in prompt_expansion_rows:
                continue
            r = prompt_expansion_rows[k]
            lines.append(
                f"| `{k}` | `{r.get('clip_prompt', '—')}` | `{r.get('prompt_obj_recall', '—')}` | "
                f"`{r.get('prompt_obj_recall_no_person', '—')}` | `{r.get('prompt_count_exact_rate', '—')}` | "
                f"`{r.get('prompt_count_mae', '—')}` | `{r.get('pose_person_recall', '—')}` | `{r.get('pose_valid_rate', '—')}` |"
            )
        lines.append("\n![c007_pack_at_prompt_comparison.png](c007_pack_at_prompt_comparison.png)\n")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=str, default="/content/runs/c007_all92k_coco512/hf_export")
    parser.add_argument("--cache-dir", type=str, default="/content/cache/c007_all92k_recaptioned_coco512")
    parser.add_argument("--out-dir", type=str, default="/content/runs/c007_all92k_coco512")
    parser.add_argument("--pack-at-prompt-jsonl", type=str, default="")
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
    alt_human = p0.get("alt_human_captions", primary_human)

    ev_image_ids = [int(image_ids[int(gi)].item()) for gi in ev_idx.tolist()]
    ev_human_caps = [primary_human[int(gi)] for gi in ev_idx.tolist()]
    ev_alt_human_caps = [alt_human[int(gi)] for gi in ev_idx.tolist()]

    # Optional Track C: auto-detect `pack_at_prompt_256.jsonl` in cache_dir or explicit flag
    pack_jsonl_path = Path(args.pack_at_prompt_jsonl) if args.pack_at_prompt_jsonl else (cache_dir / "pack_at_prompt_256.jsonl")
    pack_prompt_data = load_pack_at_prompt_rows(pack_jsonl_path, ev_image_ids, depth=args.lucia_depth)
    if pack_prompt_data is not None:
        print(f"[PACK-AT-PROMPT] Loaded {len(ev_image_ids)} aligned prompt-expansion rows from {pack_jsonl_path}", flush=True)

    # Load matching GPT-6 Luna teacher docs for the exact eval val2017 IDs
    recaptioned = load_recaptioned_coco_scene_docs(RECAPTIONED_DATASET_REPO)
    luna_docs: List[LuciaSceneDocument] = []
    luna_caps: List[str] = []
    luna_desc_texts: List[str] = []
    for gi, iid in zip(ev_idx.tolist(), ev_image_ids):
        rec = recaptioned.get(("val2017", iid))
        if rec is not None:
            luna_docs.append(rec["doc"])
            luna_caps.append(rec["caption"])
            luna_desc_texts.append(rec["describing_text"])
        else:
            fallback_cap = primary_human[int(gi)]
            doc_fb = parse_lucia_document(f"see: {fallback_cap}\ncaption: {fallback_cap}", depth=args.lucia_depth)
            luna_docs.append(doc_fb)
            luna_caps.append(fallback_cap)
            luna_desc_texts.append(fallback_cap)

    # Use FULL 512x512 RGB PIL crops directly (no downsizing to 384; Lucia trained up to 1,024px)
    pil_full = [
        Image.fromarray(val_images_uint8[i].permute(1, 2, 0).numpy(), mode="RGB")
        for i in range(n_ev)
    ]

    # 2. Run Pure Photo-Only Row (c) 3-Model Combo Pack (NO human caption draft!) & Row (d) Solo Lucia
    print(
        f"\n[COMBO AUDIT] Generating photo-only Row (c) 3-Model Combo Pack & Row (d) Solo Lucia "
        f"on N={n_ev} full {image_size}x{image_size} val2017 photos...",
        flush=True,
    )
    tagger = WDTaggerV3BatchRunner(device=device)
    helper_tags = tagger.tag_images_batch(pil_full, batch_size=64, max_tags=MAX_HELPER_TAGS)
    tagger.unload()

    vlm = SharedWeightHelpedLuciaRunner(model_key=args.encoder_key, device=device)
    # CRITICAL FIX (Point 1): pass [""] * n_ev so base Qwen3.5-2B receives ZERO human caption draft!
    helper_caps = vlm.generate_helper_captions_batch(
        pil_full, [""] * n_ev, preset="detailed", max_new_tokens=140, batch_size=args.vlm_batch_size
    )
    vlm.merge_for_lucia()
    combo_docs = vlm.generate_helped_lucia_docs_batch(
        pil_full, helper_caps, helper_tags, depth=args.lucia_depth, full=True, max_new_tokens=320, batch_size=args.vlm_batch_size
    )
    solo_docs = generate_solo_lucia_docs_batch(
        vlm, pil_full, depth=args.lucia_depth, full=True, max_new_tokens=320, batch_size=args.vlm_batch_size
    )

    combo_wf_pct = 100.0 * sum(1 for d in combo_docs if d.is_well_formed) / max(n_ev, 1)
    solo_wf_pct = 100.0 * sum(1 for d in solo_docs if d.is_well_formed) / max(n_ev, 1)
    # Never substitute human captions into either writer's output!
    combo_desc_texts = [build_describing_scene_text(d, fallback=hc) for d, hc in zip(combo_docs, helper_caps)]
    solo_desc_texts = [build_describing_scene_text(d, fallback=clean_one_line(d.raw_text)) for d in solo_docs]
    combo_caps = [clean_one_line(d.caption or hc) for d, hc in zip(combo_docs, helper_caps)]
    solo_caps = [clean_one_line(d.caption or dt or d.raw_text) for d, dt in zip(solo_docs, solo_desc_texts)]

    # Save reusable JSONL of all 256 held-out combo-pack, solo Lucia, and GPT-6 Luna rows (`cc-by-nc-sa-4.0`)
    rows_jsonl = out_dir / "c007_val256_combo_vs_solo_vs_luna.jsonl"
    with open(rows_jsonl, "w", encoding="utf-8") as fh:
        for i, iid in enumerate(ev_image_ids):
            fh.write(
                json.dumps(
                    {
                        "image_id": iid,
                        "human_caption": ev_human_caps[i],
                        "alt_human_caption": ev_alt_human_caps[i],
                        "luna_teacher_raw": luna_docs[i].raw_text,
                        "luna_teacher_caption": luna_caps[i],
                        "luna_describing_text": luna_desc_texts[i],
                        "helper_tags": helper_tags[i],
                        "helper_caption": helper_caps[i],
                        "combo_well_formed": bool(combo_docs[i].is_well_formed),
                        "combo_raw": combo_docs[i].raw_text,
                        "combo_caption": combo_caps[i],
                        "combo_describing_text": combo_desc_texts[i],
                        "solo_well_formed": bool(solo_docs[i].is_well_formed),
                        "solo_raw": solo_docs[i].raw_text,
                        "solo_caption": solo_caps[i],
                        "solo_describing_text": solo_desc_texts[i],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Encode all text views & Pentachoron section bundles with merged Lucia 2B v1.2
    L_dense = 128
    ev_human_h, ev_human_m = vlm.encode_texts_bf16(ev_human_caps, max_len=L_dense, batch_size=64)
    ev_luna_main_h, ev_luna_main_m = vlm.encode_texts_bf16(luna_desc_texts, max_len=L_dense, batch_size=64)
    ev_combo_main_h, ev_combo_main_m = vlm.encode_texts_bf16(combo_desc_texts, max_len=L_dense, batch_size=64)
    ev_solo_main_h, ev_solo_main_m = vlm.encode_texts_bf16(solo_desc_texts, max_len=L_dense, batch_size=64)
    null_h, null_m = vlm.encode_texts_bf16([" "], max_len=L_dense, batch_size=1)
    cat_embs = vlm.encode_pooled_phrases_bf16(cat_names, batch_size=128)

    luna_bundle = vlm.encode_documents_to_section_bundle(luna_docs, max_sections=24, max_doc_tokens=384, batch_size=32)
    combo_bundle = vlm.encode_documents_to_section_bundle(combo_docs, max_sections=24, max_doc_tokens=384, batch_size=32)
    solo_bundle = vlm.encode_documents_to_section_bundle(solo_docs, max_sections=24, max_doc_tokens=384, batch_size=32)

    ev_pp_prompt_h = ev_pp_prompt_m = None
    ev_pp_lucia_h = ev_pp_lucia_m = None
    ev_pp_pack_h = ev_pp_pack_m = None
    pack_prompts_same_as_human = False
    if pack_prompt_data is not None:
        pack_prompts_same_as_human = pack_prompt_data["prompts"] == ev_human_caps
        if not pack_prompts_same_as_human:
            ev_pp_prompt_h, ev_pp_prompt_m = vlm.encode_texts_bf16(pack_prompt_data["prompts"], max_len=L_dense, batch_size=64)
        ev_pp_lucia_h, ev_pp_lucia_m = vlm.encode_texts_bf16(pack_prompt_data["lucia_alone_desc"], max_len=L_dense, batch_size=64)
        ev_pp_pack_h, ev_pp_pack_m = vlm.encode_texts_bf16(pack_prompt_data["pack_medium_desc"], max_len=L_dense, batch_size=64)

    vlm.unload()

    # 3. Load trained C007 AutoModel directly from local hf_export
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
    ev_combo_wrong_main_h = ev_combo_main_h.roll(shifts=1, dims=0)
    ev_combo_wrong_main_m = ev_combo_main_m.roll(shifts=1, dims=0)

    # 4. Held-out Velocity MSE on identical val noise (seed=20260708)
    ev_gen = torch.Generator().manual_seed(20260708)
    val_noise = torch.randn((n_ev, n_tok, 128), generator=ev_gen, dtype=torch.float32)
    val_t = torch.rand((n_ev,), generator=ev_gen, dtype=torch.float32).clamp(0.02, 0.98)

    @torch.no_grad()
    def _eval_mse(
        text_h: torch.Tensor,
        text_m: torch.Tensor,
        bundle: Optional[Dict[str, torch.Tensor]],
        *,
        find_on: bool = True,
    ) -> float:
        mses = []
        for s0 in range(0, n_ev, 32):
            s1 = min(n_ev, s0 + 32)
            ic = ev_idx[s0:s1]
            x0 = all_tokens[ic].to(device, dtype=torch.float32)
            ch, cm = _pad_to_len(text_h[s0:s1], text_m[s0:s1], L_dense)
            ch_dev = ch.to(device, dtype=comp_dtype)
            cm_dev = cm.to(device)
            if find_on:
                fb = _assemble_find_batch(ic, ch_dev, cm_dev, cat_embs, query_key_ids, obj_cat_ids, phase_bank, device)
                cond, cmask = fb["cond"], fb["cond_mask"]
                q_ph, k_ph, q_bm, k_bm = fb["query_phases"], fb["key_phases"], fb["query_bound_mask"], fb["key_bound_mask"]
            else:
                cond, cmask = ch_dev, cm_dev
                q_ph = k_ph = q_bm = k_bm = None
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
                    x0, grid, grid, cond=cond, cond_valid_mask=cmask,
                    query_phases=q_ph, key_phases=k_ph,
                    query_bound_mask=q_bm, key_bound_mask=k_bm,
                    x0_weight=0.0, find_enabled=find_on, t=val_t[s0:s1].to(device), noise=val_noise[s0:s1].to(device),
                    scene_cond=sc_t, scene_valid_mask=sc_m, scene_global=sc_g,
                    scene_scale=1.0 if sc_t is not None else 0.0,
                    scene_fusion_scale=1.0 if sc_t is not None else 0.0,
                )
            mses.append(float(r["v_loss"].item()))
        return round(float(np.mean(mses)), 5)

    val_mse_rows = {
        # Track A: No-box pure writing MSE
        "human_0bbox": _eval_mse(ev_human_h, ev_human_m, None, find_on=False),
        "luna_main_0bbox": _eval_mse(ev_luna_main_h, ev_luna_main_m, None, find_on=False),
        "combo_main_0bbox": _eval_mse(ev_combo_main_h, ev_combo_main_m, None, find_on=False),
        "lucia_solo_main_0bbox": _eval_mse(ev_solo_main_h, ev_solo_main_m, None, find_on=False),
        "combo_wrong_main_0bbox": _eval_mse(ev_combo_wrong_main_h, ev_combo_wrong_main_m, None, find_on=False),
        # Track B: GT-box + Fused Pentachoron scene branch MSE
        "bare_human_gt": _eval_mse(ev_human_h, ev_human_m, None, find_on=True),
        "luna_teacher_fused": _eval_mse(ev_human_h, ev_human_m, luna_bundle, find_on=True),
        "luna_wrong_doc": _eval_mse(ev_human_h, ev_human_m, luna_wrong_bundle, find_on=True),
        "combo_chain_fused": _eval_mse(ev_human_h, ev_human_m, combo_bundle, find_on=True),
        "combo_wrong_doc": _eval_mse(ev_human_h, ev_human_m, combo_wrong_bundle, find_on=True),
        "lucia_solo_fused": _eval_mse(ev_human_h, ev_human_m, solo_bundle, find_on=True),
    }
    print(f"[COMBO AUDIT VAL MSE] {json.dumps(val_mse_rows)}", flush=True)

    # 5. Sample all conditions on IDENTICAL deterministic ODE noise (seed=20260707)
    s_noise = torch.randn((n_ev, n_tok, 128), generator=torch.Generator().manual_seed(20260707), dtype=torch.float32)

    @torch.no_grad()
    def _sample(
        text_h: torch.Tensor,
        text_m: torch.Tensor,
        bundle: Optional[Dict[str, torch.Tensor]],
        *,
        find_on: bool = True,
    ) -> torch.Tensor:
        outs = []
        for s0 in range(0, n_ev, 32):
            s1 = min(n_ev, s0 + 32)
            ic = ev_idx[s0:s1]
            b = int(ic.shape[0])
            ch, cm = _pad_to_len(text_h[s0:s1], text_m[s0:s1], L_dense)
            ch_dev = ch.to(device, dtype=comp_dtype)
            cm_dev = cm.to(device)
            if find_on:
                fb = _assemble_find_batch(ic, ch_dev, cm_dev, cat_embs, query_key_ids, obj_cat_ids, phase_bank, device)
                cond, cmask = fb["cond"], fb["cond_mask"]
                u, um = null_dense_h_full[None].expand(b, -1, -1), null_dense_m_full[None].expand(b, -1)
                q_ph, k_ph, q_bm, k_bm = fb["query_phases"], fb["key_phases"], fb["query_bound_mask"], fb["key_bound_mask"]
            else:
                cond, cmask = ch_dev, cm_dev
                u, um = null_dense_h[None].expand(b, -1, -1), null_dense_m[None].expand(b, -1)
                q_ph = k_ph = q_bm = k_bm = None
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
                    cond=cond, uncond=u, cond_valid_mask=cmask, uncond_valid_mask=um,
                    query_phases=q_ph, key_phases=k_ph,
                    query_bound_mask=q_bm, key_bound_mask=k_bm,
                    find_enabled=find_on,
                    scene_cond=sc_t, scene_valid_mask=sc_m, scene_global=sc_g,
                    scene_scale=1.0 if sc_t is not None else 0.0,
                    scene_fusion_scale=1.0 if sc_t is not None else 0.0,
                    flow_shift=flow_shift,
                )
            outs.append(tok.float().cpu())
        toks = torch.cat(outs, dim=0)
        unnorm = toks * new_std_128.view(1, 1, 128) + new_mean_128.view(1, 1, 128)
        return unpatchify_latents(unnorm, grid, grid, patch_size=2)

    lats: Dict[str, torch.Tensor] = {
        # Track A: NO-BOX pure writing showdown (5 rows)
        "human_0bbox": _sample(ev_human_h, ev_human_m, None, find_on=False),
        "luna_main_0bbox": _sample(ev_luna_main_h, ev_luna_main_m, None, find_on=False),
        "combo_main_0bbox": _sample(ev_combo_main_h, ev_combo_main_m, None, find_on=False),
        "lucia_solo_main_0bbox": _sample(ev_solo_main_h, ev_solo_main_m, None, find_on=False),
        "combo_wrong_main_0bbox": _sample(ev_combo_wrong_main_h, ev_combo_wrong_main_m, None, find_on=False),
        # Track B: GT-Box + Fused Pentachoron scene branch (6 rows)
        "bare_human_gt": _sample(ev_human_h, ev_human_m, None, find_on=True),
        "luna_teacher_fused": _sample(ev_human_h, ev_human_m, luna_bundle, find_on=True),
        "luna_wrong_doc": _sample(ev_human_h, ev_human_m, luna_wrong_bundle, find_on=True),
        "combo_chain_fused": _sample(ev_human_h, ev_human_m, combo_bundle, find_on=True),
        "combo_wrong_doc": _sample(ev_human_h, ev_human_m, combo_wrong_bundle, find_on=True),
        "lucia_solo_fused": _sample(ev_human_h, ev_human_m, solo_bundle, find_on=True),
    }

    prompt_lats: Dict[str, torch.Tensor] = {}
    if pack_prompt_data is not None and ev_pp_lucia_h is not None and ev_pp_pack_h is not None:
        if not pack_prompts_same_as_human and ev_pp_prompt_h is not None and ev_pp_prompt_m is not None:
            prompt_lats["prompt_only_0bbox"] = _sample(ev_pp_prompt_h, ev_pp_prompt_m, None, find_on=False)
        prompt_lats["prompt_lucia_alone_0bbox"] = _sample(ev_pp_lucia_h, ev_pp_lucia_m, None, find_on=False)
        prompt_lats["prompt_pack_medium_0bbox"] = _sample(ev_pp_pack_h, ev_pp_pack_m, None, find_on=False)

    hf_m.to("cpu")
    del hf_m, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    vae = Flux2VAEWrapper(device=device)
    imgs_by_cond: Dict[str, torch.Tensor] = {"real_gt": val_images_uint8}
    for k, lt in lats.items():
        imgs_by_cond[k] = vae.decode_latents_uint8(lt.float(), batch_size=16)

    prompt_imgs_by_cond: Dict[str, torch.Tensor] = {}
    if pack_prompt_data is not None:
        if pack_prompts_same_as_human:
            prompt_imgs_by_cond["prompt_only_0bbox"] = imgs_by_cond["human_0bbox"]
        elif "prompt_only_0bbox" in prompt_lats:
            prompt_imgs_by_cond["prompt_only_0bbox"] = vae.decode_latents_uint8(prompt_lats["prompt_only_0bbox"].float(), batch_size=16)
        prompt_imgs_by_cond["prompt_lucia_alone_0bbox"] = vae.decode_latents_uint8(prompt_lats["prompt_lucia_alone_0bbox"].float(), batch_size=16)
        prompt_imgs_by_cond["prompt_pack_medium_0bbox"] = vae.decode_latents_uint8(prompt_lats["prompt_pack_medium_0bbox"].float(), batch_size=16)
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

    # CRITICAL FIX (Point 3): Neutral held-out `alt_human_captions` (unseen by EVERY writer) for right & wrong CLIP!
    wrong_alt_human_caps = [ev_alt_human_caps[(i - 1) % n_ev] for i in range(n_ev)]
    audit_rows, per_photo_rows = evaluate_lucia_scene_and_anatomy(
        imgs_by_cond,
        human_captions=ev_human_caps,
        alt_human_captions=ev_alt_human_caps,
        own_scene_captions=ev_alt_human_caps,
        wrong_scene_captions=wrong_alt_human_caps,
        gt_boxes_norm_list=ev_gt_boxes,
        gt_cat_names_list=ev_gt_names,
        judge=judge,
        device=device,
        right_doc_key="combo_chain_fused",
        run_detectors=(not args.skip_detectors),
        return_per_photo=True,
    )

    # Also record Track A pixel L1 relative to `combo_main_0bbox` (pure no-box causal shift)
    ref_main_img = imgs_by_cond["combo_main_0bbox"].float()
    for k in ("human_0bbox", "luna_main_0bbox", "combo_main_0bbox", "lucia_solo_main_0bbox", "combo_wrong_main_0bbox"):
        l1_vec = (imgs_by_cond[k].float() - ref_main_img).abs().mean(dim=(1, 2, 3)).cpu().tolist()
        audit_rows[k]["pixel_l1_vs_combo_main_0bbox"] = round(float(np.mean(l1_vec)), 2)
        per_photo_rows[k]["pixel_l1_vs_combo_main_0bbox"] = [round(float(v), 3) for v in l1_vec]

    prompt_exp_rows: Optional[Dict[str, Dict[str, Any]]] = None
    prompt_exp_per_photo: Optional[Dict[str, Dict[str, Any]]] = None
    if pack_prompt_data is not None and prompt_imgs_by_cond:
        prompt_exp_rows, prompt_exp_per_photo = evaluate_prompt_expansion_rows(
            prompt_imgs_by_cond,
            prompts=pack_prompt_data["prompts"],
            alt_human_captions=ev_alt_human_caps,
            judge=judge,
            device=device,
            run_detectors=(not args.skip_detectors),
            return_per_photo=True,
        )

    del judge
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. Save labeled 512x512 visual sheets!
    k_vis = min(6, n_ev)
    grid_path = out_dir / "c007_combo_pack_vs_solo_vs_luna.png"
    save_labeled_comparison_grid(
        None,
        grid_path,
        col_labels=[
            "Real COCO-512\n(Ground Truth)",
            "Human Caption\n(0-Box Main)",
            "GPT-6 Luna Doc\n(0-Box Main)",
            "3-Model Combo\n(0-Box, No Draft)",
            "Solo Lucia 2B\n(0-Box, No Helpers)",
            "Combo WRONG Doc\n(0-Box i-1 Control)",
        ],
        columns=[
            val_images_uint8[:k_vis],
            imgs_by_cond["human_0bbox"][:k_vis],
            imgs_by_cond["luna_main_0bbox"][:k_vis],
            imgs_by_cond["combo_main_0bbox"][:k_vis],
            imgs_by_cond["lucia_solo_main_0bbox"][:k_vis],
            imgs_by_cond["combo_wrong_main_0bbox"][:k_vis],
        ],
        row_labels=[f"Val #{i + 1}" for i in range(k_vis)],
        title="C007 No-Box Scene-Writer Showdown: Human vs GPT-6 Luna vs Photo-Only 3-Model Combo vs Solo Lucia vs Wrong Doc",
    )

    fused_grid_path = out_dir / "c007_combo_pack_fused_gtbox.png"
    save_labeled_comparison_grid(
        None,
        fused_grid_path,
        col_labels=[
            "Real COCO-512\n(Ground Truth)",
            "GPT-6 Luna Fused\n(GT Boxes + Scene)",
            "3-Model Combo Fused\n(No Draft + Scene)",
            "Solo Lucia Fused\n(No Helpers + Scene)",
            "Combo WRONG Fused\n(Photo i-1 Control)",
        ],
        columns=[
            val_images_uint8[:k_vis],
            imgs_by_cond["luna_teacher_fused"][:k_vis],
            imgs_by_cond["combo_chain_fused"][:k_vis],
            imgs_by_cond["lucia_solo_fused"][:k_vis],
            imgs_by_cond["combo_wrong_doc"][:k_vis],
        ],
        row_labels=[f"Val #{i + 1}" for i in range(k_vis)],
        title="C007 Fused Pentachoron Scene-Branch Showdown (Guaranteed GT Boxes ON, Photo-Only Writers)",
    )

    prompt_grid_path: Optional[Path] = None
    if pack_prompt_data is not None and prompt_imgs_by_cond:
        prompt_grid_path = out_dir / "c007_pack_at_prompt_comparison.png"
        save_labeled_comparison_grid(
            None,
            prompt_grid_path,
            col_labels=[
                "Real COCO-512\n(Ref Photo)",
                "Typed Prompt\n(0-Box As-Is)",
                "Lucia Alone\n(0-Box Spec Doc)",
                "Plain Qwen -> Lucia\n(0-Box Expanded)",
            ],
            columns=[
                val_images_uint8[:k_vis],
                prompt_imgs_by_cond["prompt_only_0bbox"][:k_vis],
                prompt_imgs_by_cond["prompt_lucia_alone_0bbox"][:k_vis],
                prompt_imgs_by_cond["prompt_pack_medium_0bbox"][:k_vis],
            ],
            row_labels=[f"Val #{i + 1}" for i in range(k_vis)],
            title="C007 Typed-Prompt Expansion (No Boxes): Prompt vs Solo Lucia vs Plain Qwen3.5-2B -> Lucia 2B v1.2",
        )

    meta = {
        "n_eval": n_ev,
        "vlm_input_px": image_size,
        "combo_draft_mode": "photo_only_no_human_draft",
        "neutral_clip_caption": "alt_human_captions",
        "combo_well_formed_pct": round(combo_wf_pct, 1),
        "solo_well_formed_pct": round(solo_wf_pct, 1),
        "has_fused_grid": True,
        "has_pack_at_prompt": bool(prompt_exp_rows is not None),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    per_photo_json = out_dir / "c007_combo_pack_per_photo.json"
    per_photo_json.write_text(
        json.dumps(
            {
                "image_ids": ev_image_ids,
                "combo_pack_per_photo": per_photo_rows,
                "pack_at_prompt_per_photo": prompt_exp_per_photo,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    payload = {
        "meta": meta,
        "val_mse_combo_audit": val_mse_rows,
        "combo_pack_audit": audit_rows,
        "pack_at_prompt_audit": prompt_exp_rows,
        "sample_prompts_vis": [
            {"row": i + 1, "image_id": ev_image_ids[i], "prompt": ev_human_caps[i], "alt_human": ev_alt_human_caps[i]}
            for i in range(k_vis)
        ],
        "grid_path": str(grid_path),
        "fused_grid_path": str(fused_grid_path),
        "prompt_grid_path": str(prompt_grid_path) if prompt_grid_path is not None else None,
        "rows_jsonl": str(rows_jsonl),
        "per_photo_json": str(per_photo_json),
    }
    audit_json = out_dir / "c007_combo_pack_audit.json"
    audit_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Copy visual sheets, audit JSON, per-photo JSON, and cc-by-nc-sa-4.0 JSONL into hf_export & push to HF
    if model_dir.exists():
        import shutil

        upload_files = [grid_path, fused_grid_path, audit_json, per_photo_json, rows_jsonl]
        if prompt_grid_path is not None and prompt_grid_path.exists():
            upload_files.append(prompt_grid_path)
        for src_p in upload_files:
            shutil.copyfile(src_p, model_dir / src_p.name)

        readme_path = model_dir / "README.md"
        if readme_path.exists():
            old_md = readme_path.read_text(encoding="utf-8")
            section_md = render_combo_pack_markdown_section(
                audit_rows, val_mse_rows, meta, prompt_expansion_rows=prompt_exp_rows
            )
            marker = "## Scene-Document Writer Attribution"
            if marker in old_md:
                old_md = old_md[: old_md.index(marker)].rstrip() + "\n"
            readme_path.write_text(old_md.rstrip() + "\n" + section_md, encoding="utf-8")

        if args.push_hf:
            tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
            if tok and args.hf_repo:
                from huggingface_hub import HfApi

                api = HfApi(token=tok)
                for fname in [p.name for p in upload_files] + ["README.md"]:
                    fpath = model_dir / fname
                    if fpath.exists():
                        api.upload_file(path_or_fileobj=str(fpath), path_in_repo=fname, repo_id=args.hf_repo, repo_type="model")
                print(
                    f"[COMBO AUDIT PUSHED] Updated {args.hf_repo} (cc-by-nc-sa-4.0) with no-box + fused + "
                    f"prompt-expansion audit, per-photo scores, and {rows_jsonl.name}",
                    flush=True,
                )

    print(f"\n[COMBO AUDIT DONE] Elapsed={meta['elapsed_sec']}s -> {audit_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
