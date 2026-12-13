"""
Apache-2.0 Multi-Model Helped-Look Captioning & Guaranteed COCO GT-Box Pipeline (`C007`)
========================================================================================

Mirrors the exact 3-pass Apache-2.0 helped-look chain from
`AbstractPhil/think-symbolic-images-testbed` (`app.py`, `taggers.py`) and
`AbstractEyes/qwen-symbolic-thinking` (`extract.py`, `prompts.py`) for fast batched GPU caching:

  Pass 1 — Pre-Tagger (`Helper tags`):
    - `SmilingWolf/wd-eva02-large-tagger-v3` (Apache-2.0) in strict `float32` (BGR channel order,
      white-square padded, `0.35` general / `0.75` character thresholds, rating dropped, max 40).
    - Exact Space tag hygiene: underscores -> spaces (preserving kaomoji), deduplication, and
      stripping gender & people-count tags (`GENDER_COUNT`) so the final VLM reads who is in the
      picture directly from pixels.

  Pass 2 — Pre-Captioner (`Helper caption`, Base VLM with NO adapter):
    - `Qwen/Qwen3.5-2B` (Apache-2.0, original base weights via PEFT `disable_adapter()`).
    - Uses the Space's `detailed` ask (anti-hallucination rule: "without mentioning missing
      information") + `DRAFT` refinement seeded by the image's official human COCO-2017 caption
      joined 1-to-1 via `image_id` from `phiyodr/coco2017`.

  Pass 3 — Final Lucia Looker (`Lucia 2B v1.2` / `Lucia 4B v1.2`, Apache-2.0):
    - Merges the LoRA adapter in-place (zero reload churn!) and runs `extract.with_helpers`
      (`Helper caption:` + `Helper tags:`) to produce structured `LuciaSceneDocument` rows
      (`thoughts`, `caption`, `prompt`, `tags`, `questions`) plus span-aligned `bf16` bundles
      and 3 real natural-language text views (`human`, `helper`, `lucia_wording`).

  Guaranteed COCO GT Boxes:
    - Streams `detection-datasets/coco` with strict `[x_min, y_min, x_max, y_max]` parsing
      (dropping degenerate boxes `x1 <= x0` or `y1 <= y0`), saving `image_ids`, `bboxes_norm`,
      `obj_cat_ids`, and `32x32` Rotary-FIND `query_key_ids`.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from .lucia_scene import (
    LUCIA_ADAPTER_SPECS,
    PROVENANCE_TO_ID,
    LuciaSceneDocument,
    LuciaSection,
    format_lucia_image_prompt,
    format_lucia_spec_prompt,
    parse_lucia_document,
    render_with_section_spans,
)
from .real_image_pipeline import (
    FLUX2_VAE_ID,
    Flux2VAEWrapper,
    _extract_coco_category_names,
    _quadrant_name,
    center_crop_resize_pil,
    patchify_latents,
)
from .rotary_find import fp32_guard

# ------------------------------------------------------------------ Exact Space Helper Constants
WD_EVA02_TAGGER_REPO = "SmilingWolf/wd-eva02-large-tagger-v3"
WD_THRESHOLDS: Dict[int, float] = {0: 0.35, 4: 0.75}  # general, character; 9 = rating dropped
WD_KEEP_CATS: Tuple[int, ...] = (0, 4)
MAX_HELPER_TAGS = 40

_NUMBER_PAT = r"(?:\d+\+?|no|one|two|three|four|five|six|multiple|many)"
_PEOPLE_PAT = r"(?:girl|boy|other|woman|man|women|men|female|male|person|people|human)s?"
GENDER_COUNT_RE = re.compile(
    rf"^(?:{_NUMBER_PAT}\s*)?{_PEOPLE_PAT}$"
    r"|^solo(?: focus)?$|^(?:fe)?male focus$"
    r"|^(?:[\w-]+\s){1,2}(?:female|male|girl|boy)s?$",
    re.I,
)
_SPLIT_TAGS_RE = re.compile(r"[,\n·]+")

CAPTION_ASKS: Dict[str, str] = {
    "detailed": (
        "Describe this picture in a short paragraph: the subject, each garment and object with "
        "its color, the pose, the light and the setting. Answer with the description only without mentioning missing "
        "information."
    ),
    "garments": (
        "Describe this picture in one or two sentences: who or what is in it, each garment with its "
        "color and any print or text on it, the pose and the setting. Answer with the description only without "
        "mentioning missing information."
    ),
    "short": "Write a one-sentence caption for this picture. Answer with the caption only.",
    "catalogue": (
        "Describe the outfit in this photo as a fashion catalogue would, in one or two "
        "sentences: every garment, its color, pattern and fit. Answer with the description only without mentioning "
        "missing information."
    ),
}
DRAFT_SUFFIX = (
    "\n\nA draft caption, which may be wrong or incomplete: {draft}\n"
    "Keep what the picture shows, correct what it does not, and add what is missing. Answer with the caption only."
)


def tag_name(name: str) -> str:
    """Turn booru underscores into spaces while preserving kaomoji (no letters, e.g. ^_^)."""
    return name.replace("_", " ") if any(ch.isalpha() for ch in name) and len(name) > 3 else name


def is_gender_or_count(tag: str) -> bool:
    """Return True for gender / people-count booru tags stripped before Lucia sees the picture."""
    return bool(GENDER_COUNT_RE.match((tag or "").strip()))


def split_tags(text: str) -> List[str]:
    return [t.strip().strip(".").strip() for t in _SPLIT_TAGS_RE.split(text or "") if t.strip().strip(".").strip()]


def merge_helper_tags(own: str, model_tags: Sequence[str]) -> List[str]:
    """Merge user/upstream tags + tagger predictions, deduplicated, with gender/count tags stripped."""
    out: List[str] = []
    seen = set()
    for tag in split_tags(own) + [tag_name(t) for t in model_tags]:
        key = tag.lower().replace("_", " ")
        if not key or key in seen or is_gender_or_count(key):
            continue
        seen.add(key)
        out.append(tag)
    return out


def format_caption_ask(preset_or_ask: str = "detailed", draft: str = "") -> str:
    """Build Pass-2 base-VLM caption prompt with optional COCO human caption as DRAFT."""
    ask = CAPTION_ASKS.get(preset_or_ask, preset_or_ask).strip()
    d = " ".join((draft or "").split())
    return ask + (DRAFT_SUFFIX.format(draft=d) if d else "")


def clean_one_line(text: str) -> str:
    """Normalize a model caption to one clean line (strips leading 'Caption:' and wrapping quotes)."""
    t = " ".join((text or "").split())
    t = re.sub(r"^(?:caption|description)\s*:\s*", "", t, flags=re.I)
    if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    return t


def parse_coco_xyxy_boxes(
    bboxes: Sequence[Sequence[float]],
    cats: Sequence[int],
    crop_box: Tuple[int, int, int, int],
    *,
    grid_size: int = 32,
    max_objects: int = 8,
    min_area: float = 0.015,
) -> Tuple[torch.Tensor, List[int], List[Tuple[float, float, float, float]]]:
    """Strict guaranteed COCO GT `[x_min, y_min, x_max, y_max]` box -> Rotary-FIND grid parser.

    Drops degenerate (`x1 <= x0` or `y1 <= y0`) or sub-threshold boxes after center-crop clamping,
    sorts largest-to-smallest so small foreground objects overwrite only their own patches.
    """
    x0, y0, side, _ = crop_box
    kept: List[Tuple[float, float, float, float, float, int]] = []
    for bb, cid in zip(bboxes, cats):
        bx0, by0, bx1, by1 = [float(v) for v in bb]
        if bx1 <= bx0 or by1 <= by0:
            continue
        nx0 = max(0.0, min(1.0, (bx0 - x0) / float(side)))
        ny0 = max(0.0, min(1.0, (by0 - y0) / float(side)))
        nx1 = max(0.0, min(1.0, (bx1 - x0) / float(side)))
        ny1 = max(0.0, min(1.0, (by1 - y0) / float(side)))
        area = max(0.0, nx1 - nx0) * max(0.0, ny1 - ny0)
        if area >= float(min_area):
            kept.append((area, nx0, ny0, nx1, ny1, int(cid)))

    kept.sort(key=lambda t: t[0], reverse=True)
    kept = kept[: int(max_objects)]

    q_grid = torch.full((grid_size, grid_size), -1, dtype=torch.int8)
    obj_cids: List[int] = []
    obj_boxes: List[Tuple[float, float, float, float]] = []
    for slot_k, (_, nx0, ny0, nx1, ny1, cid) in enumerate(kept):
        gx0 = max(0, min(grid_size - 1, int(math.floor(nx0 * grid_size))))
        gy0 = max(0, min(grid_size - 1, int(math.floor(ny0 * grid_size))))
        gx1 = max(gx0 + 1, min(grid_size, int(math.ceil(nx1 * grid_size))))
        gy1 = max(gy0 + 1, min(grid_size, int(math.ceil(ny1 * grid_size))))
        q_grid[gy0:gy1, gx0:gx1] = slot_k
        obj_cids.append(cid)
        obj_boxes.append((nx0, ny0, nx1, ny1))
    return q_grid.reshape(-1), obj_cids, obj_boxes


def build_lucia_wording_text(doc: LuciaSceneDocument, fallback: str = "") -> str:
    """Combine Lucia's natural wording fields (`caption`, `prompt`, `tags`) into a rich training caption."""
    parts: List[str] = []
    cap = clean_one_line(doc.wordings.get("caption", ""))
    prm = clean_one_line(doc.wordings.get("prompt", ""))
    tgs = clean_one_line(doc.wordings.get("tags", ""))
    if cap:
        parts.append(cap)
    if prm and prm.lower() != cap.lower():
        parts.append(prm)
    if tgs:
        parts.append(f"Tags: {tgs}")
    if not parts:
        return clean_one_line(fallback)
    return " ".join(parts)


# ------------------------------------------------------------------ Pass 1: Apache-2.0 WD EVA02-Large Tagger v3
def white_rgb(image: Image.Image) -> Image.Image:
    """Composite alpha onto pure white RGB canvas (exact Space taggers.py preprocessing)."""
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGBA") if "transparency" in image.info else image.convert("RGB")
    if image.mode == "RGBA":
        canvas = Image.new("RGBA", image.size, (255, 255, 255))
        canvas.alpha_composite(image)
        image = canvas.convert("RGB")
    return image


class WDTaggerV3BatchRunner:
    """Batched GPU runner for `SmilingWolf/wd-eva02-large-tagger-v3` (Apache-2.0, strict fp32, BGR)."""

    def __init__(self, device: torch.device, repo_id: str = WD_EVA02_TAGGER_REPO):
        import timm
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from timm.data import create_transform, resolve_data_config

        self.device = device
        self.repo_id = repo_id
        cfg_path = hf_hub_download(repo_id, "config.json")
        wt_path = hf_hub_download(repo_id, "model.safetensors")
        csv_path = hf_hub_download(repo_id, "selected_tags.csv")

        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        model = timm.create_model(
            cfg["architecture"],
            pretrained=False,
            num_classes=cfg["num_classes"],
            **(cfg.get("model_args") or {}),
        )
        model.load_state_dict(load_file(wt_path))
        self.model = model.to(device=device, dtype=torch.float32).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.transform = create_transform(**resolve_data_config(pretrained_cfg=cfg["pretrained_cfg"]))

        csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
        with open(csv_path, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.names = [r["name"] for r in rows]
        self.cats = np.array([int(r["category"]) for r in rows], dtype=np.int32)
        self.thresholds = np.array([WD_THRESHOLDS.get(int(c), 1.0) for c in self.cats], dtype=np.float32)
        self.keep_mask = np.isin(self.cats, WD_KEEP_CATS)

    def _prep_image(self, im: Image.Image) -> torch.Tensor:
        rgb = white_rgb(im)
        side = max(rgb.size)
        if rgb.width != rgb.height:
            sq = Image.new("RGB", (side, side), (255, 255, 255))
            sq.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
            rgb = sq
        t = self.transform(rgb)
        return t[[2, 1, 0], :, :]  # RGB -> BGR as WD v3 taggers were trained

    @torch.no_grad()
    def tag_images_batch(
        self,
        images: Sequence[Image.Image],
        batch_size: int = 64,
        max_tags: int = MAX_HELPER_TAGS,
    ) -> List[str]:
        """Return cleaned comma-separated helper tag strings (gender/count stripped) for every image."""
        results: List[str] = []
        N = len(images)
        t0 = time.perf_counter()
        with fp32_guard(self.device):
            for s0 in range(0, N, batch_size):
                s1 = min(N, s0 + batch_size)
                xs = torch.stack([self._prep_image(im) for im in images[s0:s1]], dim=0).to(
                    self.device, dtype=torch.float32, non_blocking=True
                )
                probs = torch.sigmoid(self.model(xs).float()).cpu().numpy()
                for row_p in probs:
                    hits = np.where(self.keep_mask & (row_p >= self.thresholds))[0]
                    order = sorted(hits.tolist(), key=lambda j: (-float(row_p[j]), self.names[j]))[:max_tags]
                    raw_tags = [self.names[j] for j in order]
                    cleaned = merge_helper_tags("", raw_tags)
                    results.append(", ".join(cleaned))
                if s1 % max(batch_size * 16, 1024) == 0 or s1 == N:
                    el = time.perf_counter() - t0
                    print(f"  [PASS1:WD-EVA02] tagged {s1}/{N} images ({s1/max(el,1e-6):.1f} img/s)", flush=True)
        return results

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ Pass 2 & Pass 3: Shared-Weight Qwen3.5 + Lucia v1.2
class SharedWeightHelpedLuciaRunner:
    """Single-VRAM-load Apache-2.0 VLM runner:
      - Pass 2 (`disable_adapter()`): original base `Qwen/Qwen3.5-2B` (NO LoRA!) refines COCO
        human draft caption -> rich anti-hallucination `Helper caption`.
      - `merge_for_lucia()`: merges `Lucia 2B v1.2` LoRA permanently for zero-overhead inference.
      - Pass 3: `Lucia 2B v1.2` runs `extract.with_helpers` (`Helper caption:` + `Helper tags:`)
        -> structured `LuciaSceneDocument` + `bf16` span bundles + `bf16` multi-view text caches!
    """

    def __init__(self, model_key: str = "lucia_2b_v12", device: Optional[torch.device] = None):
        if model_key not in LUCIA_ADAPTER_SPECS:
            raise ValueError(f"Unknown model_key {model_key!r}; choose from {sorted(LUCIA_ADAPTER_SPECS)}")
        self.model_key = model_key
        self.spec = LUCIA_ADAPTER_SPECS[model_key]
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self._merged = False

        import importlib
        from transformers import AutoModelForImageTextToText, AutoProcessor

        PeftModel = importlib.import_module("peft").PeftModel
        self.processor = AutoProcessor.from_pretrained(self.spec["lora_adapter"])
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForImageTextToText.from_pretrained(self.spec["base_model"], torch_dtype=self.dtype)
        self.model = PeftModel.from_pretrained(base, self.spec["lora_adapter"]).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.lm = None

    def _resolve_lm(self):
        m = self.model
        inner = getattr(m, "model", m)
        return getattr(inner, "language_model", getattr(m, "language_model", inner))

    @torch.no_grad()
    def generate_helper_captions_batch(
        self,
        images: Sequence[Image.Image],
        draft_captions: Sequence[str],
        *,
        preset: str = "detailed",
        max_new_tokens: int = 140,
        batch_size: int = 32,
    ) -> List[str]:
        """Pass 2: original base Qwen3.5 (NO LoRA!) refines each COCO human draft caption."""
        if self._merged:
            raise RuntimeError("Adapter already merged; run Pass 2 before calling merge_for_lucia().")
        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        out_caps: List[str] = []
        N = len(images)
        t0 = time.perf_counter()
        try:
            with self.model.disable_adapter():
                for s0 in range(0, N, batch_size):
                    s1 = min(N, s0 + batch_size)
                    chunk_ims = [im.convert("RGB") for im in images[s0:s1]]
                    chunk_drafts = draft_captions[s0:s1]
                    texts = [
                        self.processor.apply_chat_template(
                            [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "image", "image": im},
                                        {"type": "text", "text": format_caption_ask(preset, dr)},
                                    ],
                                }
                            ],
                            add_generation_prompt=True,
                            tokenize=False,
                            enable_thinking=False,
                        )
                        for im, dr in zip(chunk_ims, chunk_drafts)
                    ]
                    inputs = self.processor(text=texts, images=chunk_ims, padding=True, return_tensors="pt").to(self.device)
                    plen = inputs["input_ids"].shape[1]
                    gen = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                    decoded = self.processor.batch_decode(gen[:, plen:], skip_special_tokens=True)
                    for raw, dr in zip(decoded, chunk_drafts):
                        c = clean_one_line(raw)
                        out_caps.append(c if c else clean_one_line(dr))
                    if s1 % max(batch_size * 8, 256) == 0 or s1 == N:
                        el = time.perf_counter() - t0
                        print(f"  [PASS2:BASE-VLM] refined {s1}/{N} helper captions ({s1/max(el,1e-6):.1f} img/s, {el:.0f}s)", flush=True)
        finally:
            self.tokenizer.padding_side = orig_side
        return out_caps

    def merge_for_lucia(self) -> None:
        """Merge Lucia v1.2 LoRA in-place for fastest Pass-3 generation & hidden-state encoding."""
        if not self._merged:
            self.model = self.model.merge_and_unload().to(self.device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            self._merged = True
        self.lm = self._resolve_lm().eval()

    @torch.no_grad()
    def generate_helped_lucia_docs_batch(
        self,
        images: Sequence[Image.Image],
        helper_captions: Sequence[str],
        helper_tags: Sequence[str],
        *,
        depth: str = "medium",
        full: bool = True,
        max_new_tokens: int = 320,
        batch_size: int = 32,
    ) -> List[LuciaSceneDocument]:
        """Pass 3: Lucia v1.2 reads every image with exact Space `Helper caption:` & `Helper tags:` lines."""
        if not self._merged:
            self.merge_for_lucia()
        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        docs: List[LuciaSceneDocument] = []
        N = len(images)
        t0 = time.perf_counter()
        try:
            for s0 in range(0, N, batch_size):
                s1 = min(N, s0 + batch_size)
                chunk_ims = [im.convert("RGB") for im in images[s0:s1]]
                chunk_hc = helper_captions[s0:s1]
                chunk_ht = helper_tags[s0:s1]
                texts = [
                    self.processor.apply_chat_template(
                        [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": im},
                                    {
                                        "type": "text",
                                        "text": format_lucia_image_prompt(
                                            depth=depth, full=full, helper_caption=hc, helper_tags=ht
                                        ),
                                    },
                                ],
                            }
                        ],
                        add_generation_prompt=True,
                        tokenize=False,
                        enable_thinking=False,
                    )
                    for im, hc, ht in zip(chunk_ims, chunk_hc, chunk_ht)
                ]
                inputs = self.processor(text=texts, images=chunk_ims, padding=True, return_tensors="pt").to(self.device)
                plen = inputs["input_ids"].shape[1]
                gen = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                decoded = self.processor.batch_decode(gen[:, plen:], skip_special_tokens=True)
                for raw in decoded:
                    docs.append(parse_lucia_document(raw.strip(), depth=depth))
                if s1 % max(batch_size * 8, 256) == 0 or s1 == N:
                    el = time.perf_counter() - t0
                    n_ok = sum(1 for d in docs if d.is_well_formed)
                    print(
                        f"  [PASS3:LUCIA-HELPED] {s1}/{N} docs | well_formed={n_ok}/{len(docs)} "
                        f"({100.0*n_ok/max(len(docs),1):.1f}%) | {s1/max(el,1e-6):.1f} img/s ({el:.0f}s)",
                        flush=True,
                    )
        finally:
            self.tokenizer.padding_side = orig_side
        return docs

    @torch.no_grad()
    def generate_spec_docs_batch(
        self,
        captions: Sequence[str],
        *,
        depth: str = "medium",
        full: bool = True,
        max_new_tokens: int = 320,
        batch_size: int = 48,
    ) -> List[LuciaSceneDocument]:
        """Picture-free `spec_full` expansion on real natural-language prompts (for SPEC_T2I)."""
        if not self._merged:
            self.merge_for_lucia()
        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        docs: List[LuciaSceneDocument] = []
        N = len(captions)
        t0 = time.perf_counter()
        try:
            for s0 in range(0, N, batch_size):
                s1 = min(N, s0 + batch_size)
                chunk = captions[s0:s1]
                texts = [
                    self.processor.apply_chat_template(
                        [{"role": "user", "content": [{"type": "text", "text": format_lucia_spec_prompt(c, depth=depth, full=full)}]}],
                        add_generation_prompt=True,
                        tokenize=False,
                        enable_thinking=False,
                    )
                    for c in chunk
                ]
                inputs = self.processor(text=texts, padding=True, return_tensors="pt").to(self.device)
                plen = inputs["input_ids"].shape[1]
                gen = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                decoded = self.processor.batch_decode(gen[:, plen:], skip_special_tokens=True)
                for raw in decoded:
                    docs.append(parse_lucia_document(raw.strip(), depth=depth))
                if s1 % max(batch_size * 8, 512) == 0 or s1 == N:
                    el = time.perf_counter() - t0
                    print(f"  [SPEC-T2I] expanded {s1}/{N} real prompts ({s1/max(el,1e-6):.1f} doc/s, {el:.0f}s)", flush=True)
        finally:
            self.tokenizer.padding_side = orig_side
        return docs

    @torch.no_grad()
    def encode_documents_to_section_bundle(
        self,
        docs: Sequence[LuciaSceneDocument],
        *,
        max_sections: int = 24,
        max_doc_tokens: int = 512,
        exclude_wordings: Sequence[str] = (),
        include_unknown: bool = False,
        batch_size: int = 32,
    ) -> Dict[str, torch.Tensor]:
        """Single-pass span-aligned extraction -> native `bfloat16` section bundle."""
        if not self._merged:
            self.merge_for_lucia()
        N = len(docs)
        D = int(self.spec["hidden_dim"])
        sec_embs = torch.zeros((N, max_sections, D), dtype=torch.bfloat16)
        role_ids = torch.zeros((N, max_sections), dtype=torch.long)
        facet_ids = torch.zeros((N, max_sections), dtype=torch.long)
        prov_ids = torch.full((N, max_sections), PROVENANCE_TO_ID["unknown"], dtype=torch.long)
        valid_mask = torch.zeros((N, max_sections), dtype=torch.bool)

        rendered: List[str] = []
        span_lists: List[List[Tuple[LuciaSection, int, int]]] = []
        for doc in docs:
            txt, sp = render_with_section_spans(
                doc, include_unknown=include_unknown, exclude_wordings=exclude_wordings
            )
            rendered.append(txt if txt.strip() else "see: empty scene")
            span_lists.append(sp[:max_sections])

        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        try:
            for s0 in range(0, N, batch_size):
                s1 = min(N, s0 + batch_size)
                tok = self.tokenizer(
                    rendered[s0:s1],
                    padding=True,
                    truncation=True,
                    max_length=max_doc_tokens,
                    return_offsets_mapping=True,
                    return_tensors="pt",
                )
                offsets = tok.pop("offset_mapping")
                ids = tok["input_ids"].to(self.device)
                am = tok["attention_mask"].to(self.device)
                out = self.lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
                h = out.hidden_states[-2].float().cpu()
                am_cpu = am.bool().cpu()

                for bi in range(s1 - s0):
                    g_idx = s0 + bi
                    offs = offsets[bi].tolist()
                    valid_len = int(am_cpu[bi].sum().item())
                    for si, (sec, c_start, c_end) in enumerate(span_lists[g_idx]):
                        tok_idxs = [
                            ti
                            for ti in range(valid_len)
                            if (offs[ti][1] > offs[ti][0]) and (offs[ti][1] > c_start) and (offs[ti][0] < c_end)
                        ]
                        if not tok_idxs:
                            continue
                        span_h = h[bi, tok_idxs]
                        vec = 0.5 * span_h.mean(dim=0) + 0.5 * span_h[-1]
                        sec_embs[g_idx, si] = vec.to(torch.bfloat16)
                        role_ids[g_idx, si] = sec.role_id
                        facet_ids[g_idx, si] = sec.facet_id
                        prov_ids[g_idx, si] = sec.provenance_id
                        valid_mask[g_idx, si] = (sec.provenance != "unknown")
        finally:
            self.tokenizer.padding_side = orig_side

        return {
            "section_embs": sec_embs,
            "role_ids": role_ids,
            "facet_ids": facet_ids,
            "prov_ids": prov_ids,
            "valid_mask": valid_mask,
        }

    @torch.no_grad()
    def encode_texts_bf16(
        self, texts: Sequence[str], max_len: int = 128, batch_size: int = 64
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode captions with the merged Lucia LM -> (states [N, max_len, D] bf16 CPU, mask bool CPU)."""
        if not self._merged:
            self.merge_for_lucia()
        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        all_h: List[torch.Tensor] = []
        all_m: List[torch.Tensor] = []
        try:
            for s0 in range(0, len(texts), batch_size):
                chunk = [t if (t and t.strip()) else " " for t in texts[s0 : s0 + batch_size]]
                tok = self.tokenizer(
                    chunk,
                    padding="max_length",
                    truncation=True,
                    max_length=int(max_len),
                    return_tensors="pt",
                )
                ids = tok["input_ids"].to(self.device)
                am = tok["attention_mask"].to(self.device)
                empty_rows = am.sum(dim=1) == 0
                if empty_rows.any():
                    am[empty_rows, 0] = 1
                out = self.lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
                h = out.hidden_states[-2]
                m_bool = am.bool()
                h = (h.float() * m_bool[..., None].float()).cpu().to(torch.bfloat16)
                all_h.append(h)
                all_m.append(m_bool.cpu())
        finally:
            self.tokenizer.padding_side = orig_side
        return torch.cat(all_h, dim=0), torch.cat(all_m, dim=0)

    @torch.no_grad()
    def encode_pooled_phrases_bf16(self, phrases: Sequence[str], batch_size: int = 128) -> torch.Tensor:
        """Encode COCO category names -> mean-pooled [N, D] bf16 CPU vectors for Rotary-FIND slots."""
        if not self._merged:
            self.merge_for_lucia()
        if not phrases:
            return torch.zeros((0, int(self.spec["hidden_dim"])), dtype=torch.bfloat16)
        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        outs: List[torch.Tensor] = []
        try:
            for s0 in range(0, len(phrases), batch_size):
                chunk = [p if p.strip() else "object" for p in phrases[s0 : s0 + batch_size]]
                tok = self.tokenizer(chunk, padding=True, truncation=True, max_length=16, return_tensors="pt")
                ids = tok["input_ids"].to(self.device)
                am = tok["attention_mask"].to(self.device)
                h = self.lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[-2].float()
                w = am.float()[..., None]
                pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
                outs.append(pooled.cpu().to(torch.bfloat16))
        finally:
            self.tokenizer.padding_side = orig_side
        return torch.cat(outs, dim=0)

    def unload(self) -> None:
        del self.lm
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ COCO-2017 Human Captions + Guaranteed GT Box Cache
def load_coco2017_human_captions() -> Dict[int, List[str]]:
    """Load official MS-COCO 2017 human captions keyed by `image_id` from `phiyodr/coco2017` (~30 MB)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = sorted(
        s.rfilename
        for s in api.dataset_info("phiyodr/coco2017").siblings
        if s.rfilename.endswith(".parquet")
    )
    cap_map: Dict[int, List[str]] = {}
    for rf in files:
        lp = hf_hub_download("phiyodr/coco2017", rf, repo_type="dataset")
        tbl = pq.read_table(lp, columns=["image_id", "captions"])
        ids = tbl["image_id"].to_pylist()
        caps = tbl["captions"].to_pylist()
        for iid, clist in zip(ids, caps):
            cleaned = [clean_one_line(c) for c in (clist or []) if clean_one_line(c)]
            if cleaned:
                cap_map[int(iid)] = cleaned
    print(f"[COCO-CAPTIONS] Loaded official human captions for {len(cap_map):,} COCO-2017 image_ids", flush=True)
    return cap_map


def build_coco_helped_multiview_cache(
    cache_dir: Path,
    *,
    n_train: int = 12000,
    n_val: int = 500,
    image_size: int = 512,
    min_side: int = 420,
    grid_size: int = 32,
    max_objects: int = 8,
    lucia_model: str = "lucia_2b_v12",
    lucia_depth: str = "medium",
    max_len_human: int = 48,
    max_len_dense: int = 128,
    spec_n_train: int = 2048,
    vlm_batch_size: int = 32,
    tagger_batch_size: int = 64,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Path]:
    """Build complete reusable `C007` cache:
      1. `latents_coco512_gt.pt`: FLUX.2 32ch latents + strict `xyxy` guaranteed COCO GT boxes +
         exact `image_id` + all 5 official human COCO captions.
      2. `helped_captions_coco512.jsonl`: reusable 100% Apache-2.0 helped-look manifest
         (`human_captions`, `helper_tags`, `helper_caption`, `lucia_raw`, `lucia_caption/prompt/tags`,
         `bboxes_norm`, `obj_cat_names`).
      3. `helped_multiview_bundle.pt`: `bf16` multi-view text states (`human`, `helper`, `lucia`),
         `bf16` SceneDoc section bundles (vision helped + picture-free `spec_full`), and COCO `cat_embs`.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    lat_path = cache_dir / f"latents_coco{image_size}_gt.pt"
    jsonl_path = cache_dir / f"helped_captions_coco{image_size}.jsonl"
    bundle_path = cache_dir / f"helped_multiview_bundle_{lucia_model}.pt"

    if lat_path.exists() and jsonl_path.exists() and bundle_path.exists():
        print(f"[CACHE:C007] Reusing complete helped-look cache in {cache_dir}", flush=True)
        return {"latents": lat_path, "jsonl": jsonl_path, "bundle": bundle_path}

    from datasets import load_dataset

    cap_map = load_coco2017_human_captions()
    print(
        f"[CACHE:C007] Streaming {n_train} train + {n_val} val high-res COCO-{image_size} photos "
        f"(min_side>={min_side}, strict xyxy GT boxes, joined to human COCO captions)...",
        flush=True,
    )
    ds_tr = load_dataset("detection-datasets/coco", split="train", streaming=True)
    try:
        ds_va = load_dataset("detection-datasets/coco", split="val", streaming=True)
    except ValueError:
        ds_va = load_dataset("detection-datasets/coco", split="validation", streaming=True)
    cat_names = _extract_coco_category_names(ds_tr.features)

    vae = Flux2VAEWrapper(device=device)
    vae_bs = 32 if int(image_size) >= 512 else 64

    lat_chunks: List[torch.Tensor] = []
    vlm_imgs: List[Image.Image] = []  # 384x384 RGB thumbnails for fast Pass 1-3 vision reading
    val_imgs_u8: List[torch.Tensor] = []
    query_key_ids_list: List[torch.Tensor] = []
    obj_cat_ids_list: List[List[int]] = []
    bboxes_norm_list: List[List[Tuple[float, float, float, float]]] = []
    image_ids_list: List[int] = []
    human_captions_all: List[List[str]] = []
    template_captions: List[str] = []
    buf_imgs: List[Image.Image] = []

    def _stream(ds, limit: int, is_val: bool) -> int:
        cnt = 0
        for row in ds:
            if cnt >= limit:
                break
            im = row.get("image")
            iid = int(row.get("image_id", -1))
            objs = row.get("objects") or {}
            bboxes = objs.get("bbox") or []
            cats = objs.get("category") or []
            if im is None or not bboxes or iid not in cap_map:
                continue
            if int(min_side) > 0 and min(im.size) < int(min_side):
                continue
            pil_im, crop_box = center_crop_resize_pil(im, size=int(image_size))
            q_flat, obj_cids, obj_boxes = parse_coco_xyxy_boxes(
                bboxes, cats, crop_box, grid_size=grid_size, max_objects=max_objects, min_area=0.015
            )
            if not obj_cids:
                continue

            phrase_parts = [
                f"a {cat_names[cid] if 0 <= cid < len(cat_names) else 'object'} "
                f"{_quadrant_name(0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3]))}"
                for cid, bx in zip(obj_cids, obj_boxes)
            ]
            template_captions.append("A photograph showing " + ", ".join(phrase_parts) + ".")
            human_captions_all.append(cap_map[iid])
            query_key_ids_list.append(q_flat)
            obj_cat_ids_list.append(obj_cids)
            bboxes_norm_list.append(obj_boxes)
            image_ids_list.append(iid)
            vlm_imgs.append(pil_im.resize((384, 384), Image.BICUBIC))
            buf_imgs.append(pil_im)
            if is_val:
                val_imgs_u8.append(torch.from_numpy(np.asarray(pil_im, dtype=np.uint8)).permute(2, 0, 1))
            cnt += 1
            if len(buf_imgs) >= vae_bs:
                lat_chunks.append(vae.encode_pil_batch(buf_imgs, batch_size=vae_bs))
                buf_imgs.clear()
                if cnt % 2000 < vae_bs:
                    print(f"  [VAE] encoded {cnt}/{limit} COCO-{image_size} {'val' if is_val else 'train'} photos...", flush=True)
        return cnt

    actual_tr = _stream(ds_tr, n_train, is_val=False)
    actual_va = _stream(ds_va, n_val, is_val=True)
    if buf_imgs:
        lat_chunks.append(vae.encode_pil_batch(buf_imgs, batch_size=vae_bs))
        buf_imgs.clear()
    vae.unload()

    all_lat = torch.cat(lat_chunks, dim=0)
    del lat_chunks
    N = actual_tr + actual_va

    # Chunked float64 channel (32ch) and 2x2 patch (128ch) mean/std
    C = int(all_lat.shape[1])
    sum_c = torch.zeros(C, dtype=torch.float64)
    sq_c = torch.zeros(C, dtype=torch.float64)
    n_pix = 0
    sum_p = torch.zeros(C * 4, dtype=torch.float64)
    sq_p = torch.zeros(C * 4, dtype=torch.float64)
    n_tok = 0
    for s0 in range(0, actual_tr, 1024):
        sl = all_lat[s0 : min(actual_tr, s0 + 1024)].to(torch.float64)
        sum_c += sl.sum(dim=(0, 2, 3))
        sq_c += sl.pow(2).sum(dim=(0, 2, 3))
        n_pix += int(sl.shape[0] * sl.shape[2] * sl.shape[3])
        psl = patchify_latents(sl, patch_size=2)
        sum_p += psl.sum(dim=(0, 1))
        sq_p += psl.pow(2).sum(dim=(0, 1))
        n_tok += int(psl.shape[0] * psl.shape[1])
    ch_mean = (sum_c / max(n_pix, 1)).float()
    ch_std = (sq_c / max(n_pix, 1) - (sum_c / max(n_pix, 1)).pow(2)).clamp_min(1e-10).sqrt().float()
    patch_mean_128 = (sum_p / max(n_tok, 1)).float()
    patch_std_128 = (sq_p / max(n_tok, 1) - (sum_p / max(n_tok, 1)).pow(2)).clamp_min(1e-10).sqrt().float()

    obj_cat_mat = torch.full((N, max_objects), -1, dtype=torch.int16)
    bboxes_mat = torch.zeros((N, max_objects, 4), dtype=torch.float32)
    for i, (rc, rb) in enumerate(zip(obj_cat_ids_list, bboxes_norm_list)):
        obj_cat_mat[i, : len(rc)] = torch.tensor(rc, dtype=torch.int16)
        if rb:
            bboxes_mat[i, : len(rb)] = torch.tensor(rb, dtype=torch.float32)

    # Pick the richest (longest) human caption as Pass-2 DRAFT and primary natural prompt
    primary_human = [max(clist, key=len) for clist in human_captions_all]
    alt_human = [clist[0] if clist[0] != ph else (clist[1] if len(clist) > 1 else ph) for clist, ph in zip(human_captions_all, primary_human)]

    # Pass 1: WD EVA02-large v3 (Apache-2.0, fp32, BGR, GENDER_COUNT stripped)
    p1_ckpt = cache_dir / f"pass1_tags_n{N}.json"
    if p1_ckpt.exists():
        helper_tags = json.loads(p1_ckpt.read_text(encoding="utf-8"))
        print(f"\n[CACHE:C007 PASS 1] Reusing {len(helper_tags)} checkpointed WD-EVA02 tags -> {p1_ckpt}", flush=True)
    else:
        print(f"\n[CACHE:C007 PASS 1] Running {WD_EVA02_TAGGER_REPO} on {N} images...", flush=True)
        tagger = WDTaggerV3BatchRunner(device=device)
        helper_tags = tagger.tag_images_batch(vlm_imgs, batch_size=tagger_batch_size, max_tags=MAX_HELPER_TAGS)
        tagger.unload()
        p1_ckpt.write_text(json.dumps(helper_tags, ensure_ascii=False), encoding="utf-8")

    # Pass 2 & Pass 3: Shared-weight Qwen3.5-2B (base NO-LoRA -> Lucia 2B v1.2 WITH-LoRA)
    p2_ckpt = cache_dir / f"pass2_captions_n{N}.json"
    vlm = SharedWeightHelpedLuciaRunner(model_key=lucia_model, device=device)
    if p2_ckpt.exists():
        helper_captions = json.loads(p2_ckpt.read_text(encoding="utf-8"))
        print(f"\n[CACHE:C007 PASS 2] Reusing {len(helper_captions)} checkpointed base-VLM captions -> {p2_ckpt}", flush=True)
    else:
        print(f"\n[CACHE:C007 PASS 2] Running base Qwen3.5 (NO LoRA) DRAFT-refining captioner on {N} images...", flush=True)
        helper_captions = vlm.generate_helper_captions_batch(
            vlm_imgs, primary_human, preset="detailed", max_new_tokens=140, batch_size=vlm_batch_size
        )
        p2_ckpt.write_text(json.dumps(helper_captions, ensure_ascii=False), encoding="utf-8")

    print(f"\n[CACHE:C007 PASS 3] Merging {lucia_model} & running helped-look Lucia readings on {N} images...", flush=True)
    vlm.merge_for_lucia()
    lucia_docs = vlm.generate_helped_lucia_docs_batch(
        vlm_imgs,
        helper_captions,
        helper_tags,
        depth=lucia_depth,
        full=True,
        max_new_tokens=320,
        batch_size=vlm_batch_size,
    )
    del vlm_imgs
    gc.collect()

    lucia_wording_texts = [build_lucia_wording_text(doc, fallback=hc) for doc, hc in zip(lucia_docs, helper_captions)]
    well_formed_count = sum(1 for d in lucia_docs if d.is_well_formed)
    print(
        f"[CACHE:C007 PASS 3 SUMMARY] well_formed={well_formed_count}/{N} "
        f"({100.0 * well_formed_count / max(N, 1):.1f}%)",
        flush=True,
    )

    # Save reusable Apache-2.0 helped-look JSONL manifest (text + GT box geometry only, zero images)
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for i in range(N):
            doc = lucia_docs[i]
            rec = {
                "split": "train" if i < actual_tr else "val",
                "image_id": int(image_ids_list[i]),
                "image_size": int(image_size),
                "bboxes_norm": [[round(v, 5) for v in b] for b in bboxes_norm_list[i]],
                "obj_cat_ids": obj_cat_ids_list[i],
                "obj_cat_names": [cat_names[c] for c in obj_cat_ids_list[i]],
                "human_captions": human_captions_all[i],
                "primary_human_caption": primary_human[i],
                "helper_tags": helper_tags[i],
                "helper_caption": helper_captions[i],
                "lucia_depth": lucia_depth,
                "lucia_well_formed": bool(doc.is_well_formed),
                "lucia_caption": clean_one_line(doc.wordings.get("caption", "")),
                "lucia_prompt": clean_one_line(doc.wordings.get("prompt", "")),
                "lucia_tags": clean_one_line(doc.wordings.get("tags", "")),
                "lucia_raw": doc.raw_text,
                "models_all_apache_2_0": True,
                "chain": {
                    "tagger": WD_EVA02_TAGGER_REPO,
                    "captioner_base": LUCIA_ADAPTER_SPECS[lucia_model]["base_model"],
                    "final_looker": LUCIA_ADAPTER_SPECS[lucia_model]["lora_adapter"],
                },
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[CACHE:C007] Wrote reusable Apache-2.0 JSONL manifest -> {jsonl_path}", flush=True)

    # Encode SceneDoc section bundles (ALL N helped-look docs) + picture-free SPEC_T2I subset
    print(f"\n[CACHE:C007 ENCODE] Encoding {N} helped-look SceneDocs + SPEC_T2I + 3 real caption views in bf16...", flush=True)
    vis_bundle = vlm.encode_documents_to_section_bundle(
        lucia_docs, max_sections=24, exclude_wordings=(), batch_size=32
    )
    n_spec_tr = min(int(spec_n_train), actual_tr)
    spec_indices = list(range(n_spec_tr)) + list(range(actual_tr, N))
    spec_prompts = [primary_human[i] for i in spec_indices]
    spec_docs = vlm.generate_spec_docs_batch(
        spec_prompts, depth=lucia_depth, full=True, max_new_tokens=320, batch_size=max(32, vlm_batch_size)
    )
    spec_bundle = vlm.encode_documents_to_section_bundle(
        spec_docs, max_sections=24, exclude_wordings=(), batch_size=32
    )

    # Encode 3 real text views in native bf16 (zero fp16 sink overflow!)
    human_h, human_m = vlm.encode_texts_bf16(primary_human, max_len=max_len_human, batch_size=64)
    alt_human_h, alt_human_m = vlm.encode_texts_bf16(alt_human, max_len=max_len_human, batch_size=64)
    helper_h, helper_m = vlm.encode_texts_bf16(helper_captions, max_len=max_len_dense, batch_size=64)
    lucia_h, lucia_m = vlm.encode_texts_bf16(lucia_wording_texts, max_len=max_len_dense, batch_size=64)
    null_h_short, null_m_short = vlm.encode_texts_bf16([""], max_len=max_len_human, batch_size=1)
    null_h_dense, null_m_dense = vlm.encode_texts_bf16([""], max_len=max_len_dense, batch_size=1)
    cat_embs = vlm.encode_pooled_phrases_bf16(cat_names, batch_size=128)
    vlm.unload()

    lat_payload = {
        "track": f"coco{image_size}_helped_gt",
        "image_size": int(image_size),
        "grid_size": int(grid_size),
        "vae_id": FLUX2_VAE_ID,
        "latents": all_lat,
        "latent_mean": ch_mean,
        "latent_std": ch_std,
        "patch_mean_128": patch_mean_128,
        "patch_std_128": patch_std_128,
        "n_train": actual_tr,
        "n_val": actual_va,
        "cat_names": cat_names,
        "query_key_ids": torch.stack(query_key_ids_list, dim=0),
        "obj_cat_ids": obj_cat_mat,
        "bboxes_norm": bboxes_mat,
        "image_ids": torch.tensor(image_ids_list, dtype=torch.int64),
        "max_objects": max_objects,
        "human_captions_all": human_captions_all,
        "primary_human_captions": primary_human,
        "helper_captions": helper_captions,
        "helper_tags": helper_tags,
        "lucia_wording_texts": lucia_wording_texts,
        "template_captions": template_captions,
        "val_images_uint8": torch.stack(val_imgs_u8, dim=0) if val_imgs_u8 else None,
        "lucia_well_formed_rate": round(well_formed_count / max(N, 1), 4),
    }
    torch.save(lat_payload, lat_path)

    bundle_payload = {
        "lucia_model": lucia_model,
        "lucia_depth": lucia_depth,
        "max_len_human": int(max_len_human),
        "max_len_dense": int(max_len_dense),
        "human_states": human_h,
        "human_mask": human_m,
        "alt_human_states": alt_human_h,
        "alt_human_mask": alt_human_m,
        "helper_states": helper_h,
        "helper_mask": helper_m,
        "lucia_states": lucia_h,
        "lucia_mask": lucia_m,
        "null_short_states": null_h_short[0],
        "null_short_mask": null_m_short[0],
        "null_dense_states": null_h_dense[0],
        "null_dense_mask": null_m_dense[0],
        "cat_embs": cat_embs,
        "vis_bundle": vis_bundle,
        "spec_indices": torch.tensor(spec_indices, dtype=torch.long),
        "spec_n_train": n_spec_tr,
        "spec_bundle": spec_bundle,
    }
    torch.save(bundle_payload, bundle_path)
    print(f"[CACHE:C007] Saved complete multi-view cache -> {lat_path} & {bundle_path}", flush=True)
    return {"latents": lat_path, "jsonl": jsonl_path, "bundle": bundle_path}
