"""
Real-Image Flagship Showdown Pipeline (`C003`) for UnifiedFlowDiT
=================================================================

Unified real-photo training, evaluation, and Hugging Face AutoModel publishing pipeline:
  - Autoencoder: `black-forest-labs/FLUX.2-klein-4B` (`subfolder="vae"`, 32x32x32 latents at 256px)
  - Matched Text Encoder Pairs (identical cond_dim & depth -> exact DiT parameter parity):
      * 0.8B Tier (d=1024, 24 layers):
          - `lucia_08b_v12`: Qwen/Qwen3.5-0.8B + LoRA AbstractPhil/qwen3.5-0.8b-think-symbolic-image
          - `flan_t5_large`: google/flan-t5-large (T5EncoderModel)
      * 2B Tier (d=2048, 24 layers):
          - `lucia_2b_v12`:  Qwen/Qwen3.5-2B + LoRA AbstractPhil/qwen3.5-2b-think-symbolic-image
          - `flan_t5_xl`:    google/flan-t5-xl (T5EncoderModel)
  - Track 1 (`ffhq256`): Real portraits from `AbstractPhil/ffhq_flux_latents_repaired` + Stage-2
    frozen-trunk zero-born `E10` real-photo specialist (`glasses` subset with Flow-KL abstention).
  - Track 2 (`coco256`): Real multi-object photos + bounding boxes from `detection-datasets/coco`
    with per-object BBox-to-Patch Unit-Carrier Rotary `FIND` binding (`FIND_ON` vs `FIND_OFF` vs `WRONG_PHASE`).
  - Evaluation (`Lia` parity via `agatha_v2.metrics`): held-out velocity MSE, 25-step Midpoint CFG=1/3,
    FID, KID, CLIP Score (`openai/clip-vit-large-patch14`), Caption Grounding (`own - shuffled`),
    decoded 4x4 real-photo PNG grids, and automatic HF Hub `AutoModel` publishing.
"""

from __future__ import annotations

import gc
import io
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .flow_dit import PostHocEMA, UnifiedFlowDiT, UnifiedFlowDiTConfig
from .hf_export import export_hf_automodel, upload_hf_automodel
from .kl_specialist import make_scoped_adamw, off_domain_flow_abstention_loss
from .rotary_find import PhaseKeyBank, fp32_guard

FLUX2_VAE_ID = "black-forest-labs/FLUX.2-klein-4B"

ENCODER_SPECS: Dict[str, Dict[str, Any]] = {
    "lucia_08b_v12": {
        "kind": "qwen_lora",
        "base_model": "Qwen/Qwen3.5-0.8B",
        "lora_adapter": "AbstractPhil/qwen3.5-0.8b-think-symbolic-image",
        "cond_dim": 1024,
        "tier": "0.8B",
        "slug": "lucia-0.8b-v1.2",
    },
    "flan_t5_large": {
        "kind": "t5",
        "base_model": "google/flan-t5-large",
        "lora_adapter": None,
        "cond_dim": 1024,
        "tier": "0.8B",
        "slug": "flan-t5-large",
    },
    "lucia_2b_v12": {
        "kind": "qwen_lora",
        "base_model": "Qwen/Qwen3.5-2B",
        "lora_adapter": "AbstractPhil/qwen3.5-2b-think-symbolic-image",
        "cond_dim": 2048,
        "tier": "2B",
        "slug": "lucia-2b-v1.2",
    },
    "flan_t5_xl": {
        "kind": "t5",
        "base_model": "google/flan-t5-xl",
        "lora_adapter": None,
        "cond_dim": 2048,
        "tier": "2B",
        "slug": "flan-t5-xl",
    },
}


# ------------------------------------------------------------------ Image & Latent Helpers
def center_crop_resize_pil(img: Image.Image, size: int = 256) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Center-crop to square and resize to (size, size). Returns (img, (x0, y0, side, side))."""
    img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    cropped = img.crop((x0, y0, x0 + side, y0 + side))
    if side != size:
        cropped = cropped.resize((size, size), Image.BICUBIC)
    return cropped, (x0, y0, side, side)


def pil_list_to_tensor(imgs: Sequence[Image.Image]) -> torch.Tensor:
    """List of RGB PIL images -> float32 tensor [B, 3, H, W] in [-1, 1]."""
    arrs = [np.asarray(im, dtype=np.float32) for im in imgs]
    t = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2)
    return (t / 127.5) - 1.0


def patchify_latents(latents: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """(B, C, H, W) -> (B, (H/p)*(W/p), C*p*p)."""
    B, C, H, W = latents.shape
    p = int(patch_size)
    gh, gw = H // p, W // p
    return latents.view(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(B, gh * gw, C * p * p)


def unpatchify_latents(tokens: torch.Tensor, grid_size: int = 16, channels: int = 32, patch_size: int = 2) -> torch.Tensor:
    """(B, gh*gw, C*p*p) -> (B, C, gh*p, gw*p)."""
    B = tokens.shape[0]
    p = int(patch_size)
    return tokens.view(B, grid_size, grid_size, channels, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, channels, grid_size * p, grid_size * p)


def _load_grid_font(size: int) -> Any:
    """Load a clean sans-serif TrueType font at `size` px, falling back safely on any OS."""
    from PIL import ImageFont

    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _wrap_label_lines(text: str, font: Any, max_width_px: int, draw: Any) -> List[str]:
    """Wrap a column header onto at most 2–3 readable lines fitting inside `max_width_px`."""
    out: List[str] = []
    for raw_line in str(text).split("\n"):
        words = raw_line.split()
        if not words:
            continue
        cur = words[0]
        for w in words[1:]:
            cand = f"{cur} {w}"
            bbox = draw.textbbox((0, 0), cand, font=font)
            if (bbox[2] - bbox[0]) <= max_width_px:
                cur = cand
            else:
                out.append(cur)
                cur = w
        out.append(cur)
    return out or [str(text)]


def save_labeled_comparison_grid(
    imgs_uint8: Optional[torch.Tensor],
    out_path: Path,
    col_labels: Sequence[str],
    *,
    columns: Optional[Sequence[torch.Tensor]] = None,
    row_labels: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    gutter: int = 3,
) -> str:
    """Save a comparison contact sheet with crisp dark-header column labels, optional title, and row labels.

    Accepts EITHER:
      - `imgs_uint8`: row-major `[R * C, 3, H, W]` uint8 tensor where `C = len(col_labels)`, OR
      - `columns`: sequence of `C` tensors each shaped `[R, 3, H, W]` uint8 (interleaved cleanly).
    """
    from PIL import ImageDraw

    if columns is not None:
        if len(columns) != len(col_labels):
            raise ValueError(f"len(columns)={len(columns)} != len(col_labels)={len(col_labels)}")
        R = int(columns[0].shape[0])
        stacked = []
        for r in range(R):
            for col_t in columns:
                stacked.append(col_t[r])
        imgs_uint8 = torch.stack(stacked, dim=0)
    if imgs_uint8 is None:
        raise ValueError("Provide either `imgs_uint8` or `columns`.")

    arr = imgs_uint8.detach().cpu().permute(0, 2, 3, 1).numpy()
    n, H, W, C_ch = arr.shape
    ncol = len(col_labels)
    if ncol <= 0:
        raise ValueError("col_labels must be non-empty.")
    nrows = math.ceil(n / ncol)

    col_font_sz = max(13, min(20, int(round(W * 0.068))))
    title_font_sz = max(15, min(24, int(round(W * 0.082))))
    row_font_sz = max(12, min(18, int(round(W * 0.060))))
    col_font = _load_grid_font(col_font_sz)
    title_font = _load_grid_font(title_font_sz)
    row_font = _load_grid_font(row_font_sz)

    # Measure header & optional left row-label gutter heights/widths cleanly
    probe = Image.new("RGB", (64, 64))
    pdraw = ImageDraw.Draw(probe)
    wrapped_cols = [_wrap_label_lines(lbl, col_font, W - 12, pdraw) for lbl in col_labels]
    max_col_lines = max(len(ls) for ls in wrapped_cols)
    line_h = col_font_sz + 5
    col_bar_h = max(32, max_col_lines * line_h + 14)

    title_bar_h = (title_font_sz + 20) if title else 0
    left_gutter = 0
    if row_labels:
        max_rw = max(
            (pdraw.textbbox((0, 0), str(rl), font=row_font)[2] - pdraw.textbbox((0, 0), str(rl), font=row_font)[0])
            for rl in row_labels[:nrows]
        )
        left_gutter = max(44, max_rw + 18)

    total_w = left_gutter + ncol * W + (ncol + 1) * gutter
    total_h = title_bar_h + col_bar_h + nrows * H + (nrows + 1) * gutter

    canvas = Image.new("RGB", (total_w, total_h), (20, 24, 32))
    draw = ImageDraw.Draw(canvas)

    # Optional title bar
    y_cursor = 0
    if title:
        draw.rectangle([0, 0, total_w, title_bar_h], fill=(15, 19, 27))
        tb = draw.textbbox((0, 0), title, font=title_font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.text(((total_w - tw) // 2, (title_bar_h - th) // 2 - tb[1]), title, fill=(238, 242, 250), font=title_font)
        draw.line([(0, title_bar_h - 1), (total_w, title_bar_h - 1)], fill=(48, 56, 72), width=1)
        y_cursor = title_bar_h

    # Column header bar
    draw.rectangle([0, y_cursor, total_w, y_cursor + col_bar_h], fill=(28, 34, 46))
    for ci, lines in enumerate(wrapped_cols):
        x0 = left_gutter + gutter + ci * (W + gutter)
        if ci > 0 or left_gutter > 0:
            draw.line([(x0 - gutter // 2 - 1, y_cursor + 4), (x0 - gutter // 2 - 1, y_cursor + col_bar_h - 4)], fill=(58, 68, 88), width=1)
        block_h = len(lines) * line_h
        y_line = y_cursor + (col_bar_h - block_h) // 2
        for ln in lines:
            lb = draw.textbbox((0, 0), ln, font=col_font)
            lw = lb[2] - lb[0]
            draw.text((x0 + (W - lw) // 2, y_line - lb[1]), ln, fill=(244, 247, 252), font=col_font)
            y_line += line_h
    draw.line([(0, y_cursor + col_bar_h - 1), (total_w, y_cursor + col_bar_h - 1)], fill=(66, 78, 100), width=1)
    y_grid0 = y_cursor + col_bar_h

    # Paste image tiles + optional row labels
    for i in range(n):
        r, c = divmod(i, ncol)
        x0 = left_gutter + gutter + c * (W + gutter)
        y0 = y_grid0 + gutter + r * (H + gutter)
        canvas.paste(Image.fromarray(arr[i]), (x0, y0))

    if row_labels:
        for r in range(min(nrows, len(row_labels))):
            rl = str(row_labels[r])
            y0 = y_grid0 + gutter + r * (H + gutter)
            rb = draw.textbbox((0, 0), rl, font=row_font)
            rw, rh = rb[2] - rb[0], rb[3] - rb[1]
            draw.text(((left_gutter - rw) // 2, y0 + (H - rh) // 2 - rb[1]), rl, fill=(210, 218, 232), font=row_font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return str(out_path)


def save_image_grid(
    imgs_uint8: torch.Tensor,
    out_path: Path,
    nrow: int = 4,
    *,
    col_labels: Optional[Sequence[str]] = None,
    row_labels: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
) -> str:
    """Save [N, 3, H, W] uint8 tensor as an `nrow`-column PNG contact sheet (with optional column headers)."""
    if col_labels is not None or row_labels is not None or title is not None:
        n = int(imgs_uint8.shape[0])
        ncol = len(col_labels) if col_labels is not None else min(nrow, n)
        labels = list(col_labels) if col_labels is not None else [f"Col {i + 1}" for i in range(ncol)]
        return save_labeled_comparison_grid(
            imgs_uint8, out_path, labels, row_labels=row_labels, title=title
        )
    arr = imgs_uint8.detach().cpu().permute(0, 2, 3, 1).numpy()
    n, H, W, C = arr.shape
    ncol = min(nrow, n)
    nrows = math.ceil(n / ncol)
    canvas = np.full((nrows * H, ncol * W, C), 20, dtype=np.uint8)
    for i in range(n):
        r, c = divmod(i, ncol)
        canvas[r * H : (r + 1) * H, c * W : (c + 1) * W] = arr[i]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_path)
    return str(out_path)


# ------------------------------------------------------------------ FLUX.2 VAE & Text Encoders
class Flux2VAEWrapper:
    """Ungated FLUX.2-klein-4B VAE (32-ch, 8x spatial compression -> 32x32x32 at 256px)."""

    def __init__(self, device: torch.device, vae_id: str = FLUX2_VAE_ID):
        from diffusers import AutoencoderKLFlux2

        self.vae_id = vae_id
        self.device = device
        self.vae = AutoencoderKLFlux2.from_pretrained(vae_id, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
        for p in self.vae.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode_pil_batch(self, imgs: Sequence[Image.Image], batch_size: int = 32) -> torch.Tensor:
        outs = []
        with fp32_guard(self.device):
            for i in range(0, len(imgs), batch_size):
                x = pil_list_to_tensor(imgs[i : i + batch_size]).to(self.device, dtype=torch.float32)
                z = self.vae.encode(x).latent_dist.mode()
                outs.append(z.cpu().to(torch.float16))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def decode_latents_uint8(self, latents: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
        """Decode [N, 32, H_lat, W_lat] un-normalized latents -> uint8 [N, 3, H, W] in strict fp32."""
        outs = []
        with fp32_guard(self.device):
            for i in range(0, latents.shape[0], batch_size):
                z = latents[i : i + batch_size].to(self.device, dtype=torch.float32)
                x = self.vae.decode(z).sample.float().clamp(-1.0, 1.0)
                u8 = ((x + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()
                outs.append(u8)
        return torch.cat(outs, dim=0)

    def unload(self) -> None:
        del self.vae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class FrozenTextEncoderWrapper:
    """Unified wrapper for Lucia v1.2 (Qwen3.5 + PEFT LoRA) and comparable FLAN-T5 encoders."""

    def __init__(self, encoder_key: str, device: torch.device, max_len: int = 80):
        if encoder_key not in ENCODER_SPECS:
            raise KeyError(f"Unknown encoder {encoder_key!r}; valid: {list(ENCODER_SPECS)}")
        self.encoder_key = encoder_key
        self.spec = ENCODER_SPECS[encoder_key]
        self.device = device
        self.max_len = int(max_len)
        self.kind = self.spec["kind"]

        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.spec["base_model"])
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.kind == "t5":
            from transformers import T5EncoderModel

            self.model = T5EncoderModel.from_pretrained(
                self.spec["base_model"], torch_dtype=torch.bfloat16
            ).to(device).eval()
            self.lm = self.model
        else:
            from peft import PeftModel
            from transformers import AutoModelForImageTextToText

            base = AutoModelForImageTextToText.from_pretrained(
                self.spec["base_model"], torch_dtype=torch.bfloat16
            ).to(device)
            if self.spec["lora_adapter"]:
                base = PeftModel.from_pretrained(base, self.spec["lora_adapter"]).merge_and_unload()
            base.eval()
            self.model = base
            # Extract text backbone directly to skip massive 248k-vocab lm_head matmul!
            inner = getattr(base, "model", base)
            self.lm = getattr(inner, "language_model", inner)
            self.lm.eval()

        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode captions -> (states [N, max_len, D] bf16 CPU, mask [N, max_len] bool CPU).

        Stored in native bfloat16 (not float16) so Qwen3/3.5 token-0 attention sinks never overflow fp16.
        """
        all_h: List[torch.Tensor] = []
        all_m: List[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            chunk = [t if (t and t.strip()) else " " for t in texts[i : i + batch_size]]
            tok = self.tokenizer(
                chunk,
                padding="max_length",
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            )
            input_ids = tok["input_ids"].to(self.device)
            attn_mask = tok["attention_mask"].to(self.device)
            # Guard: guarantee >=1 valid token even on empty/whitespace string
            empty_rows = attn_mask.sum(dim=1) == 0
            if empty_rows.any():
                attn_mask[empty_rows, 0] = 1
            if self.kind == "t5":
                h = self.lm(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            else:
                out = self.lm(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                # Penultimate layer avoids next-token logit warping (standard for causal LLM diffusion encoders)
                h = out.hidden_states[-2]
            m_bool = attn_mask.bool()
            h = h.float() * m_bool[..., None].float()
            all_h.append(h.cpu().to(torch.bfloat16))
            all_m.append(m_bool.cpu())
        return torch.cat(all_h, dim=0), torch.cat(all_m, dim=0)

    @torch.no_grad()
    def encode_pooled_phrases(self, phrases: Sequence[str], batch_size: int = 128) -> torch.Tensor:
        """Encode short object category phrases -> mean-pooled [N, D] bf16 CPU vectors (for Track 2 FIND slots)."""
        if not phrases:
            return torch.zeros((0, self.spec["cond_dim"]), dtype=torch.bfloat16)
        outs: List[torch.Tensor] = []
        for i in range(0, len(phrases), batch_size):
            chunk = [p if p.strip() else "object" for p in phrases[i : i + batch_size]]
            tok = self.tokenizer(chunk, padding=True, truncation=True, max_length=16, return_tensors="pt")
            ids = tok["input_ids"].to(self.device)
            am = tok["attention_mask"].to(self.device)
            if self.kind == "t5":
                h = self.lm(input_ids=ids, attention_mask=am).last_hidden_state.float()
            else:
                h = self.lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[-2].float()
            w = am.float()[..., None]
            pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            outs.append(pooled.cpu().to(torch.bfloat16))
        return torch.cat(outs, dim=0)

    def unload(self) -> None:
        del self.lm
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ Dataset Cache Builders
def _is_glasses_caption(cap: str) -> bool:
    return bool(re.search(r"\b(glasses|eyeglasses|sunglasses|spectacles)\b", cap.lower()))


def build_ffhq256_latent_cache(
    cache_dir: Path,
    n_train: int = 12000,
    n_val: int = 500,
    device: torch.device = torch.device("cuda"),
) -> Path:
    """Build reusable FLUX.2-klein-4B VAE latent cache from AbstractPhil/ffhq_flux_latents_repaired."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    lat_path = cache_dir / "latents_flux2.pt"
    if lat_path.exists():
        print(f"[CACHE] Reusing existing FFHQ-256 FLUX.2 latent cache: {lat_path}", flush=True)
        return lat_path

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    total_needed = n_train + n_val
    api = HfApi()
    all_files = sorted(
        f for f in api.list_repo_files("AbstractPhil/ffhq_flux_latents_repaired", repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    )
    print(f"[CACHE:FFHQ256] Streaming up to {total_needed} real faces from AbstractPhil/ffhq_flux_latents_repaired ({len(all_files)} shards available)...", flush=True)

    vae = Flux2VAEWrapper(device=device)
    lat_chunks: List[torch.Tensor] = []
    captions: List[str] = []
    val_imgs_u8: List[torch.Tensor] = []

    buf_imgs: List[Image.Image] = []
    collected = 0
    for shard_fn in all_files:
        if collected >= total_needed:
            break
        local_pq = hf_hub_download("AbstractPhil/ffhq_flux_latents_repaired", shard_fn, repo_type="dataset")
        # Read ONLY image + captions (skip the giant legacy latent column for 5x speedup!)
        tbl = pq.read_table(local_pq, columns=["image", "text_florence", "text_llava"])
        img_col = tbl["image"].to_pylist()
        flo_col = tbl["text_florence"].to_pylist()
        lla_col = tbl["text_llava"].to_pylist()
        for im_obj, cf, cl in zip(img_col, flo_col, lla_col):
            if collected >= total_needed:
                break
            raw_bytes = im_obj.get("bytes") if isinstance(im_obj, dict) else None
            if not raw_bytes:
                continue
            cap = (cf or cl or "A portrait of a person.").strip().strip('"')
            pil_im, _ = center_crop_resize_pil(Image.open(io.BytesIO(raw_bytes)), size=256)
            buf_imgs.append(pil_im)
            captions.append(cap)
            if collected >= n_train:
                val_imgs_u8.append(torch.from_numpy(np.asarray(pil_im, dtype=np.uint8)).permute(2, 0, 1))
            collected += 1
            if len(buf_imgs) >= 64:
                lat_chunks.append(vae.encode_pil_batch(buf_imgs, batch_size=64))
                buf_imgs.clear()
                if collected % 2000 < 64:
                    print(f"  encoded {collected}/{total_needed} FFHQ faces...", flush=True)
    if buf_imgs:
        lat_chunks.append(vae.encode_pil_batch(buf_imgs, batch_size=64))
        buf_imgs.clear()
    vae.unload()

    all_lat = torch.cat(lat_chunks, dim=0)  # [N, 32, 32, 32] fp16
    actual_n = all_lat.shape[0]
    actual_val = min(n_val, max(16, actual_n // 10))
    actual_train = actual_n - actual_val

    # Compute exact per-channel mean/std on training split only (float64)
    tr_f = all_lat[:actual_train].float()
    ch_mean = tr_f.mean(dim=(0, 2, 3))
    ch_std = tr_f.std(dim=(0, 2, 3)).clamp_min(1e-5)
    glasses_mask = torch.tensor([_is_glasses_caption(c) for c in captions], dtype=torch.bool)

    payload = {
        "track": "ffhq256",
        "vae_id": FLUX2_VAE_ID,
        "latents": all_lat,  # un-normalized fp16 [N, 32, 32, 32]
        "latent_mean": ch_mean,
        "latent_std": ch_std,
        "captions": captions,
        "n_train": actual_train,
        "n_val": actual_val,
        "specialist_mask": glasses_mask,
        "specialist_name": "glasses",
        "val_images_uint8": torch.stack(val_imgs_u8[:actual_val], dim=0) if val_imgs_u8 else None,
    }
    torch.save(payload, lat_path)
    print(
        f"[CACHE:FFHQ256] Saved {actual_train} train + {actual_val} val latents ({int(glasses_mask[:actual_train].sum())} glasses train) -> {lat_path}",
        flush=True,
    )
    return lat_path


def _quadrant_name(cx: float, cy: float) -> str:
    h = "left" if cx < 0.36 else ("right" if cx > 0.64 else "center")
    v = "top" if cy < 0.36 else ("bottom" if cy > 0.64 else "middle")
    if h == "center" and v == "middle":
        return "in the center"
    if v == "middle":
        return f"on the {h}"
    return f"in the {v} {h}"


def _extract_coco_category_names(features: Any) -> List[str]:
    """Extract COCO ClassLabel names across both datasets 2.x (Sequence-of-dict) and 3.x/4.x (dict-of-Sequence/List)."""
    objs = features["objects"]
    if isinstance(objs, dict):
        cat = objs["category"]
    elif hasattr(objs, "feature") and isinstance(objs.feature, dict):
        cat = objs.feature["category"]
    else:
        cat = objs["category"]
    while not hasattr(cat, "names"):
        if hasattr(cat, "feature"):
            cat = cat.feature
        else:
            raise AttributeError(f"Unable to locate ClassLabel.names inside objects.category feature: {cat!r}")
    return list(cat.names)


def build_coco256_latent_cache(
    cache_dir: Path,
    n_train: int = 12000,
    n_val: int = 500,
    max_objects: int = 8,
    grid_size: int = 16,
    device: torch.device = torch.device("cuda"),
    image_size: int = 256,
    min_side: int = 0,
) -> Path:
    """Build reusable FLUX.2-klein-4B latent + BBox-to-Patch Rotary FIND cache from detection-datasets/coco."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    lat_name = "latents_flux2.pt" if int(image_size) == 256 else f"latents_flux2_{int(image_size)}.pt"
    lat_path = cache_dir / lat_name
    if lat_path.exists():
        print(f"[CACHE] Reusing existing COCO-{image_size} FLUX.2 + BBox cache: {lat_path}", flush=True)
        return lat_path

    from datasets import load_dataset

    print(
        f"[CACHE:COCO{image_size}] Streaming {n_train} train + {n_val} val multi-object photos "
        f"(min_side>={min_side}, grid={grid_size}x{grid_size}) from detection-datasets/coco...",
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
    captions: List[str] = []
    query_key_ids_list: List[torch.Tensor] = []
    obj_cat_ids_list: List[List[int]] = []
    bboxes_norm_list: List[List[Tuple[float, float, float, float]]] = []
    image_ids_list: List[int] = []
    val_imgs_u8: List[torch.Tensor] = []
    buf_imgs: List[Image.Image] = []

    def _process_stream(stream, limit: int, is_val: bool) -> int:
        count = 0
        for row in stream:
            if count >= limit:
                break
            im = row.get("image")
            objs = row.get("objects") or {}
            bboxes = objs.get("bbox") or []
            cats = objs.get("category") or []
            if im is None or len(bboxes) == 0:
                continue
            if int(min_side) > 0 and min(im.size) < int(min_side):
                continue
            pil_im, (x0, y0, side, _) = center_crop_resize_pil(im, size=int(image_size))
            kept = []
            for bb, cid in zip(bboxes, cats):
                # detection-datasets/coco stores guaranteed GT COCO 2017 boxes as [x_min, y_min, x_max, y_max]
                bx0, by0, bx1, by1 = [float(v) for v in bb]
                if bx1 <= bx0 or by1 <= by0:
                    continue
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
            obj_boxes: List[Tuple[float, float, float, float]] = []
            phrase_parts: List[str] = []
            for slot_k, (area, nx0, ny0, nx1, ny1, cid) in enumerate(kept):
                gx0 = max(0, min(grid_size - 1, int(math.floor(nx0 * grid_size))))
                gy0 = max(0, min(grid_size - 1, int(math.floor(ny0 * grid_size))))
                gx1 = max(gx0 + 1, min(grid_size, int(math.ceil(nx1 * grid_size))))
                gy1 = max(gy0 + 1, min(grid_size, int(math.ceil(ny1 * grid_size))))
                q_grid[gy0:gy1, gx0:gx1] = slot_k
                obj_cids.append(cid)
                obj_boxes.append((nx0, ny0, nx1, ny1))
                cname = cat_names[cid] if 0 <= cid < len(cat_names) else "object"
                loc = _quadrant_name(0.5 * (nx0 + nx1), 0.5 * (ny0 + ny1))
                phrase_parts.append(f"a {cname} {loc}")

            cap = "A photograph showing " + ", ".join(phrase_parts) + "."
            buf_imgs.append(pil_im)
            captions.append(cap)
            query_key_ids_list.append(q_grid.reshape(-1))
            obj_cat_ids_list.append(obj_cids)
            bboxes_norm_list.append(obj_boxes)
            image_ids_list.append(int(row.get("image_id", -1)))
            if is_val:
                val_imgs_u8.append(torch.from_numpy(np.asarray(pil_im, dtype=np.uint8)).permute(2, 0, 1))
            count += 1
            if len(buf_imgs) >= vae_bs:
                lat_chunks.append(vae.encode_pil_batch(buf_imgs, batch_size=vae_bs))
                buf_imgs.clear()
                if count % 2000 < vae_bs:
                    print(f"  encoded {count}/{limit} COCO-{image_size} {'val' if is_val else 'train'} photos...", flush=True)
        return count

    actual_train = _process_stream(ds_tr, n_train, is_val=False)
    actual_val = _process_stream(ds_va, n_val, is_val=True)
    if buf_imgs:
        lat_chunks.append(vae.encode_pil_batch(buf_imgs, batch_size=vae_bs))
        buf_imgs.clear()
    vae.unload()

    all_lat = torch.cat(lat_chunks, dim=0)
    del lat_chunks

    # Chunked float64 channel (32ch) and 2x2 patch (128ch) mean/std to stay memory-light at 512px+
    C = int(all_lat.shape[1])
    sum_c = torch.zeros(C, dtype=torch.float64)
    sq_c = torch.zeros(C, dtype=torch.float64)
    n_pix = 0
    sum_p = torch.zeros(C * 4, dtype=torch.float64)
    sq_p = torch.zeros(C * 4, dtype=torch.float64)
    n_tok = 0
    for s0 in range(0, actual_train, 1024):
        sl = all_lat[s0 : min(actual_train, s0 + 1024)].to(torch.float64)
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

    obj_cat_mat = torch.full((len(obj_cat_ids_list), max_objects), -1, dtype=torch.int16)
    bboxes_mat = torch.zeros((len(bboxes_norm_list), max_objects, 4), dtype=torch.float32)
    for i, (row_c, row_b) in enumerate(zip(obj_cat_ids_list, bboxes_norm_list)):
        obj_cat_mat[i, : len(row_c)] = torch.tensor(row_c, dtype=torch.int16)
        if row_b:
            bboxes_mat[i, : len(row_b)] = torch.tensor(row_b, dtype=torch.float32)

    payload = {
        "track": f"coco{image_size}",
        "image_size": int(image_size),
        "grid_size": int(grid_size),
        "vae_id": FLUX2_VAE_ID,
        "latents": all_lat,
        "latent_mean": ch_mean,
        "latent_std": ch_std,
        "patch_mean_128": patch_mean_128,
        "patch_std_128": patch_std_128,
        "captions": captions,
        "n_train": actual_train,
        "n_val": actual_val,
        "cat_names": cat_names,
        "query_key_ids": torch.stack(query_key_ids_list, dim=0),  # [N, grid*grid] int8
        "obj_cat_ids": obj_cat_mat,                               # [N, max_objects] int16
        "bboxes_norm": bboxes_mat,                                # [N, max_objects, 4] float32
        "image_ids": torch.tensor(image_ids_list, dtype=torch.int64),
        "max_objects": max_objects,
        "val_images_uint8": torch.stack(val_imgs_u8, dim=0) if val_imgs_u8 else None,
    }
    torch.save(payload, lat_path)
    print(f"[CACHE:COCO{image_size}] Saved {actual_train} train + {actual_val} val latents -> {lat_path}", flush=True)
    return lat_path


def compute_vae_utilization_metrics(real_latents: torch.Tensor, gen_latents: torch.Tensor) -> Dict[str, Any]:
    """Audit how faithfully a generator utilizes all 32 FLUX.2 VAE channels and spatial high-frequencies.

    Measures:
      - per-channel variance ratio var(gen_c)/var(real_c) (1.0 = exact match, <0.70 = dead/underutilized, >1.30 = overshot/invented)
      - channel-covariance effective rank (erank = exp(H(eigvals))) for real vs generated latents
      - 2D spatial high-frequency gradient energy ratio E[dx^2 + dy^2] (gen / real)
    """
    r = real_latents.float()
    g = gen_latents.float()
    C = int(r.shape[1])

    var_r = r.var(dim=(0, 2, 3), unbiased=False).clamp_min(1e-8)
    var_g = g.var(dim=(0, 2, 3), unbiased=False)
    ratios = (var_g / var_r).cpu().tolist()
    ratios_t = torch.tensor(ratios, dtype=torch.float32)

    # Effective rank of channel covariance matrix [C, C]
    def _erank(x: torch.Tensor) -> float:
        flat = x.permute(0, 2, 3, 1).reshape(-1, C)
        flat = flat - flat.mean(dim=0, keepdim=True)
        cov = (flat.T @ flat) / max(flat.shape[0] - 1, 1)
        evals = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
        p = evals / evals.sum()
        return float(torch.exp(-(p * p.log()).sum()).item())

    # 2D finite-difference spatial high-frequency energy
    def _hf_energy(x: torch.Tensor) -> float:
        dx = (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).mean()
        dy = (x[:, :, 1:, :] - x[:, :, :-1, :]).pow(2).mean()
        return float((0.5 * (dx + dy)).item())

    hf_r = max(_hf_energy(r), 1e-8)
    hf_g = _hf_energy(g)
    return {
        "n_channels": C,
        "per_ch_var_ratio": [round(float(v), 4) for v in ratios],
        "per_ch_var_ratio_mean": round(float(ratios_t.mean().item()), 4),
        "per_ch_var_ratio_min": round(float(ratios_t.min().item()), 4),
        "per_ch_var_ratio_max": round(float(ratios_t.max().item()), 4),
        "per_ch_log_ratio_mae": round(float(ratios_t.clamp_min(1e-4).log().abs().mean().item()), 4),
        "dead_channels_lt_070": int((ratios_t < 0.70).sum().item()),
        "overshot_channels_gt_130": int((ratios_t > 1.30).sum().item()),
        "latent_erank_real": round(_erank(r), 3),
        "latent_erank_gen": round(_erank(g), 3),
        "spatial_hf_energy_real": round(hf_r, 5),
        "spatial_hf_energy_gen": round(hf_g, 5),
        "spatial_hf_energy_ratio": round(hf_g / hf_r, 4),
    }


def build_text_cache(
    cache_dir: Path,
    lat_data: Dict[str, Any],
    encoder_key: str,
    max_len: int = 80,
    device: torch.device = torch.device("cuda"),
) -> Path:
    """Encode captions (and COCO category bank if present) once per text encoder."""
    txt_path = cache_dir / f"text_{encoder_key}.pt"
    if txt_path.exists():
        print(f"[CACHE] Reusing existing text cache: {txt_path}", flush=True)
        return txt_path

    print(f"[CACHE:TEXT] Encoding {len(lat_data['captions'])} captions with {encoder_key}...", flush=True)
    t0 = time.perf_counter()
    enc = FrozenTextEncoderWrapper(encoder_key, device=device, max_len=max_len)
    states, mask = enc.encode_texts(lat_data["captions"], batch_size=64)
    null_h, null_m = enc.encode_texts([""], batch_size=1)
    cat_embs = None
    if "cat_names" in lat_data:
        cat_embs = enc.encode_pooled_phrases(lat_data["cat_names"], batch_size=128)
    enc.unload()

    out = {
        "encoder_key": encoder_key,
        "spec": ENCODER_SPECS[encoder_key],
        "states": states,         # [N, L, D] fp16
        "mask": mask,             # [N, L] bool
        "null_states": null_h[0], # [L, D] fp16
        "null_mask": null_m[0],   # [L] bool
        "cat_embs": cat_embs,     # [n_cats, D] fp16 or None
        "encode_sec": round(time.perf_counter() - t0, 1),
    }
    torch.save(out, txt_path)
    print(f"[CACHE:TEXT] Saved {encoder_key} text cache in {out['encode_sec']}s -> {txt_path}", flush=True)
    return txt_path


# ------------------------------------------------------------------ Training & Evaluation Engine
@dataclass
class RealImageShowdownConfig:
    track: str = "ffhq256"                 # "ffhq256" or "coco256"
    encoder_key: str = "lucia_08b_v12"
    hidden_dim: int = 512
    num_layers: int = 12
    num_heads: int = 8
    phase_pairs: int = 16
    steps: int = 10000
    batch_size: int = 64
    lr: float = 3e-4
    wd_matrix: float = 0.1
    x0_weight: float = 0.1
    cfg_drop_prob: float = 0.10
    t_sampling: str = "logit_normal"
    # Stage 2 frozen-trunk E10 specialist (Track 1)
    run_stage2_specialist: bool = True
    stage2_steps: int = 1200
    stage2_lambda_abs: float = 3.0
    # Eval
    eval_samples: int = 256
    ode_steps: int = 25
    seed: int = 1
    out_dir: str = "/content/runs/c003"
    hf_repo: str = ""


def _cosine_lr(step: int, total: int, base_lr: float) -> float:
    warm = min(500, max(20, total // 20))
    if step < warm:
        return base_lr * float(step + 1) / float(warm)
    p = float(step - warm) / float(max(1, total - warm))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


def _assemble_coco_find_batch(
    idx: torch.Tensor,
    text_states: torch.Tensor,
    text_mask: torch.Tensor,
    cat_embs: torch.Tensor,
    query_key_ids: torch.Tensor,
    obj_cat_ids: torch.Tensor,
    phase_bank: PhaseKeyBank,
    device: torch.device,
    wrong_phase: bool = False,
) -> Dict[str, torch.Tensor]:
    """Append object category slot tokens with explicit PhaseKeyBank keys to caption tokens."""
    B = idx.shape[0]
    L_cap = text_states.shape[1]
    K_obj = obj_cat_ids.shape[1]
    D = text_states.shape[2]

    cap_h = text_states[idx].to(device, dtype=torch.float32, non_blocking=True)
    cap_m = text_mask[idx].to(device, non_blocking=True)

    cids = obj_cat_ids[idx]  # [B, K_obj] int16
    obj_valid = cids >= 0
    safe_cids = cids.clamp(min=0).long()
    obj_h = cat_embs[safe_cids].to(device, dtype=torch.float32, non_blocking=True) * obj_valid[:, :, None].to(device).float()

    cond = torch.cat((cap_h, obj_h), dim=1)                             # [B, L_cap + K_obj, D]
    cond_mask = torch.cat((cap_m, obj_valid.to(device)), dim=1)         # [B, L_cap + K_obj]

    q_ids = query_key_ids[idx].long()                                   # [B, 256]
    q_bound = (q_ids >= 0).to(device)
    q_phases = phase_bank.lookup(q_ids).to(device)

    slot_ids = torch.arange(K_obj)[None, :].expand(B, -1)
    if wrong_phase:
        slot_ids = (slot_ids + 1) % K_obj
    k_ids = torch.cat((torch.full((B, L_cap), -1, dtype=torch.long), torch.where(obj_valid, slot_ids, torch.full_like(slot_ids, -1))), dim=1)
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


def run_real_image_arm(
    cfg: RealImageShowdownConfig,
    lat_data: Dict[str, Any],
    txt_data: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Train, evaluate (FID/KID/CLIP/Grounding + real PNG grids + Stage-2 E10), and export HF AutoModel."""
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(cfg.out_dir) / f"{cfg.track}_{cfg.encoder_key}_s{cfg.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_train = int(lat_data["n_train"])
    n_val = int(lat_data["n_val"])
    ch_mean = lat_data["latent_mean"].float().view(1, 32, 1, 1)
    ch_std = lat_data["latent_std"].float().view(1, 32, 1, 1)
    is_coco = (cfg.track == "coco256") and ("query_key_ids" in lat_data)

    # Pre-normalize & patchify all latents ONCE in fp16 RAM ([N, 256, 128])
    all_lat_norm = (lat_data["latents"].float() - ch_mean) / ch_std
    all_tokens = patchify_latents(all_lat_norm, patch_size=2).to(torch.float16)  # [N, 256, 128]
    del all_lat_norm

    text_states = txt_data["states"]        # [N, L, D] fp16
    text_mask = txt_data["mask"]            # [N, L] bool
    null_h_cpu = txt_data["null_states"].float()   # [L, D]
    null_m_cpu = txt_data["null_mask"].bool()      # [L]
    cond_dim = int(text_states.shape[-1])
    L_cap = int(text_states.shape[1])
    cat_embs = txt_data.get("cat_embs")

    phase_bank = PhaseKeyBank(num_keys=32, pairs=cfg.phase_pairs, mode="random", seed=20261211)
    find_layers = tuple(i for i in range(cfg.num_layers) if i % 2 == 1)

    dit_cfg = UnifiedFlowDiTConfig(
        patch_dim=128,
        hidden_dim=cfg.hidden_dim,
        cond_dim=cond_dim,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        rotary_kind="golden_irrational",
        layer_modes=tuple("chordal" if (i % 2 == 0) else "softmax" for i in range(cfg.num_layers)),
        find_layers=find_layers,
        phase_pairs=cfg.phase_pairs,
        init_find_gain=10.0,
    )
    model = UnifiedFlowDiT(dit_cfg).to(device)
    n_trunk_params = sum(p.numel() for p in model.parameters())
    phema = PostHocEMA(model, gammas=(4.0, 8.0, 16.0))
    opt = make_scoped_adamw(model, lr=cfg.lr, wd_matrix=cfg.wd_matrix)

    null_h_dev = null_h_cpu.to(device)
    null_m_dev = null_m_cpu.to(device)
    K_obj = int(lat_data.get("max_objects", 0)) if is_coco else 0
    if is_coco:
        # Pad null_text with K_obj empty slots so shape matches [B, L_cap + K_obj, D]
        null_h_full = torch.cat((null_h_dev, torch.zeros((K_obj, cond_dim), device=device)), dim=0)
        null_m_full = torch.cat((null_m_dev, torch.zeros((K_obj,), dtype=torch.bool, device=device)), dim=0)
    else:
        null_h_full, null_m_full = null_h_dev, null_m_dev

    print(
        f"\n[C003:{cfg.track}] Training UnifiedFlowDiT ({n_trunk_params/1e6:.2f}M params, cond_dim={cond_dim}) "
        f"with encoder={cfg.encoder_key} | steps={cfg.steps}, B={cfg.batch_size}, coco_find={is_coco}",
        flush=True,
    )

    gen = torch.Generator().manual_seed(1000 + cfg.seed)
    t_train0 = time.perf_counter()
    losses: List[float] = []
    use_amp = device.type == "cuda"

    model.train()
    for step in range(cfg.steps):
        lr_cur = _cosine_lr(step, cfg.steps, cfg.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        idx = torch.randint(0, n_train, (cfg.batch_size,), generator=gen)
        x0 = all_tokens[idx].to(device, dtype=torch.float32, non_blocking=True)
        drop = (torch.rand((cfg.batch_size,), generator=gen) < cfg.cfg_drop_prob).to(device)

        if is_coco:
            fb = _assemble_coco_find_batch(
                idx, text_states, text_mask, cat_embs,
                lat_data["query_key_ids"], lat_data["obj_cat_ids"], phase_bank, device,
            )
            cond = torch.where(drop[:, None, None], null_h_full[None].expand(cfg.batch_size, -1, -1), fb["cond"])
            cmask = torch.where(drop[:, None], null_m_full[None].expand(cfg.batch_size, -1), fb["cond_mask"])
            q_bound = fb["query_bound_mask"] & (~drop[:, None])
            k_bound = fb["key_bound_mask"] & (~drop[:, None])
            q_ph, k_ph = fb["query_phases"], fb["key_phases"]
            find_on = True
        else:
            cond = text_states[idx].to(device, dtype=torch.float32, non_blocking=True)
            cmask = text_mask[idx].to(device, non_blocking=True)
            cond = torch.where(drop[:, None, None], null_h_full[None].expand(cfg.batch_size, -1, -1), cond)
            cmask = torch.where(drop[:, None], null_m_full[None].expand(cfg.batch_size, -1), cmask)
            q_ph = k_ph = q_bound = k_bound = None
            find_on = False

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model.rectified_flow_loss(
                x0, 16, 16,
                cond=cond,
                cond_valid_mask=cmask,
                query_phases=q_ph,
                key_phases=k_ph,
                query_bound_mask=q_bound,
                key_bound_mask=k_bound,
                x0_weight=cfg.x0_weight,
                find_enabled=find_on,
                t_sampling=cfg.t_sampling,
            )
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        phema.update(model)

        lv = float(loss.item())
        losses.append(lv)
        if (step + 1) % max(200, cfg.steps // 10) == 0 or step == 0:
            el = time.perf_counter() - t_train0
            sps = (step + 1) / max(el, 1e-6)
            print(
                f"  step {step+1:6d}/{cfg.steps} | loss={np.mean(losses[-50:]):.4f} "
                f"| v={float(out['v_loss'].item()):.4f} | {sps:.1f} st/s | {el:.0f}s",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = round(time.perf_counter() - t_train0, 1)

    # Bake pHEMA g=8 permanently into trunk before eval & Stage-2 specialist
    with torch.no_grad():
        sd = model.state_dict()
        for k, sh in phema.shadows[8.0].items():
            sd[k].copy_(sh.to(sd[k].dtype))
    model.eval()

    # ---------------- HELD-OUT VALIDATION LOSS & CAUSAL FIND CHECK ----------------
    val_indices = torch.arange(n_train, n_train + n_val)
    ev_gen = torch.Generator().manual_seed(7777)
    val_noise_all = torch.randn((n_val, 256, 128), generator=ev_gen, dtype=torch.float32)
    val_t_all = torch.rand((n_val,), generator=ev_gen, dtype=torch.float32).clamp(0.02, 0.98)

    @torch.no_grad()
    def _eval_val_mse(find_enabled: bool = True, wrong_phase: bool = False) -> float:
        mses = []
        for s0 in range(0, n_val, 32):
            s1 = min(n_val, s0 + 32)
            idx = val_indices[s0:s1]
            x0 = all_tokens[idx].to(device, dtype=torch.float32)
            ns = val_noise_all[s0:s1].to(device)
            ts = val_t_all[s0:s1].to(device)
            if is_coco:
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
            else:
                c = text_states[idx].to(device, dtype=torch.float32)
                m = text_mask[idx].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    r = model.rectified_flow_loss(
                        x0, 16, 16, cond=c, cond_valid_mask=m,
                        x0_weight=0.0, find_enabled=False, t=ts, noise=ns,
                    )
            mses.append(float(r["v_loss"].item()))
        return round(float(np.mean(mses)), 5)

    val_v_mse = _eval_val_mse(find_enabled=is_coco, wrong_phase=False)
    find_eval: Dict[str, Any] = {}
    if is_coco:
        find_eval["find_on_v_mse"] = val_v_mse
        find_eval["find_off_v_mse"] = _eval_val_mse(find_enabled=False, wrong_phase=False)
        find_eval["wrong_phase_v_mse"] = _eval_val_mse(find_enabled=True, wrong_phase=True)
        print(f"[VAL FIND] ON={find_eval['find_on_v_mse']} | OFF={find_eval['find_off_v_mse']} | WRONG={find_eval['wrong_phase_v_mse']}", flush=True)

    # ---------------- DECODE REAL IMAGES & COMPUTE FID / KID / CLIP / GROUNDING ----------------
    n_eval = min(int(cfg.eval_samples), n_val)
    sample_gen = torch.Generator().manual_seed(202601)
    sample_noise = torch.randn((n_eval, 256, 128), generator=sample_gen, dtype=torch.float32)

    @torch.no_grad()
    def _sample_tokens(idx_sub: torch.Tensor, noise_sub: torch.Tensor, cfg_scale: float, find_enabled: bool = True, wrong_phase: bool = False, active_specialists: Optional[Sequence[str]] = None) -> torch.Tensor:
        outs = []
        for s0 in range(0, idx_sub.shape[0], 32):
            s1 = min(idx_sub.shape[0], s0 + 32)
            idx = idx_sub[s0:s1]
            b = idx.shape[0]
            ns = noise_sub[s0:s1].to(device)
            u_h = null_h_full[None].expand(b, -1, -1)
            u_m = null_m_full[None].expand(b, -1)
            if is_coco:
                fb = _assemble_coco_find_batch(
                    idx, text_states, text_mask, cat_embs,
                    lat_data["query_key_ids"], lat_data["obj_cat_ids"], phase_bank, device,
                    wrong_phase=wrong_phase,
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    tok = model.cfg_sample(
                        ns, 16, 16, steps=cfg.ode_steps, method="midpoint", cfg_scale=cfg_scale,
                        cond=fb["cond"], uncond=u_h, cond_valid_mask=fb["cond_mask"], uncond_valid_mask=u_m,
                        query_phases=fb["query_phases"], key_phases=fb["key_phases"],
                        query_bound_mask=fb["query_bound_mask"], key_bound_mask=fb["key_bound_mask"],
                        find_enabled=find_enabled, active_specialists=active_specialists or [],
                    )
            else:
                c = text_states[idx].to(device, dtype=torch.float32)
                m = text_mask[idx].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    tok = model.cfg_sample(
                        ns, 16, 16, steps=cfg.ode_steps, method="midpoint", cfg_scale=cfg_scale,
                        cond=c, uncond=u_h, cond_valid_mask=m, uncond_valid_mask=u_m,
                        find_enabled=False, active_specialists=active_specialists or [],
                    )
            outs.append(tok.float().cpu())
        return torch.cat(outs, dim=0)

    ev_idx = val_indices[:n_eval]
    shuf_idx = val_indices[torch.roll(torch.arange(n_eval), shifts=1)]

    print(f"[EVAL] Sampling {n_eval} real images (25-step Midpoint CFG=1.0 & CFG=3.0 + shuffled grounding)...", flush=True)
    tok_g1 = _sample_tokens(ev_idx, sample_noise, cfg_scale=1.0, find_enabled=is_coco)
    tok_g3 = _sample_tokens(ev_idx, sample_noise, cfg_scale=3.0, find_enabled=is_coco)
    tok_shuf = _sample_tokens(shuf_idx, sample_noise, cfg_scale=3.0, find_enabled=is_coco)

    # Decode through FLUX.2-klein-4B VAE
    vae = Flux2VAEWrapper(device=device)
    def _decode_toks(toks: torch.Tensor) -> torch.Tensor:
        lat = unpatchify_latents(toks.float(), grid_size=16, channels=32, patch_size=2)
        lat = lat * ch_std + ch_mean
        return vae.decode_latents_uint8(lat, batch_size=16)

    imgs_g1 = _decode_toks(tok_g1)
    imgs_g3 = _decode_toks(tok_g3)
    imgs_shuf = _decode_toks(tok_shuf)

    real_val_u8 = lat_data.get("val_images_uint8")
    if real_val_u8 is None or real_val_u8.shape[0] < n_eval:
        real_val_u8 = vae.decode_latents_uint8(lat_data["latents"][ev_idx].float(), batch_size=16)
    else:
        real_val_u8 = real_val_u8[:n_eval]

    saved_pngs: List[str] = [
        save_image_grid(imgs_g3[:16], out_dir / "samples_cfg3.png", nrow=4, title=f"{cfg.track} | {cfg.encoder_key} | CFG=3.0"),
        save_image_grid(imgs_g1[:16], out_dir / "samples_cfg1.png", nrow=4, title=f"{cfg.track} | {cfg.encoder_key} | CFG=1.0"),
        save_image_grid(real_val_u8[:16], out_dir / "val_ground_truth.png", nrow=4, title=f"{cfg.track} | Held-Out Ground Truth"),
    ]

    # On Track 2 (COCO-256), also decode FIND_ON vs FIND_OFF vs WRONG_PHASE side-by-side!
    imgs_find_off = imgs_find_wrong = None
    if is_coco:
        tok_off = _sample_tokens(ev_idx[:64], sample_noise[:64], cfg_scale=3.0, find_enabled=False)
        tok_wrg = _sample_tokens(ev_idx[:64], sample_noise[:64], cfg_scale=3.0, find_enabled=True, wrong_phase=True)
        imgs_find_off = _decode_toks(tok_off)
        imgs_find_wrong = _decode_toks(tok_wrg)
        k_vis = min(8, imgs_find_off.shape[0])
        saved_pngs.append(
            save_labeled_comparison_grid(
                None,
                out_dir / "coco_find_ablation_gt_on_off_wrong.png",
                col_labels=[
                    "Ground Truth",
                    "FIND_ON\n(Matched BBox Phase)",
                    "FIND_OFF\n(No Spatial Phase)",
                    "WRONG_PHASE\n(Shifted Slot +1)",
                ],
                columns=[real_val_u8[:k_vis], imgs_g3[:k_vis], imgs_find_off[:k_vis], imgs_find_wrong[:k_vis]],
                row_labels=[f"#{i + 1}" for i in range(k_vis)],
                title=f"COCO-256 Unit-Carrier Rotary FIND Ablation ({cfg.encoder_key})",
            )
        )

    # ---------------- STAGE 2: FROZEN-TRUNK ZERO-BORN E10 REAL-PHOTO SPECIALIST ----------------
    stage2_res: Dict[str, Any] = {}
    if cfg.run_stage2_specialist and ("specialist_mask" in lat_data):
        spec_mask_tr = lat_data["specialist_mask"][:n_train]
        spec_mask_va = lat_data["specialist_mask"][n_train : n_train + n_val]
        in_tr_idx = torch.nonzero(spec_mask_tr, as_tuple=False).squeeze(-1)
        off_tr_idx = torch.nonzero(~spec_mask_tr, as_tuple=False).squeeze(-1)
        in_va_idx = val_indices[spec_mask_va]
        off_va_idx = val_indices[~spec_mask_va]
        if in_tr_idx.numel() >= 16 and off_tr_idx.numel() >= 16 and in_va_idx.numel() >= 4 and off_va_idx.numel() >= 4:
            print(f"[STAGE 2] Freezing trunk & training Zero-Born E10 real-photo specialist ({lat_data.get('specialist_name')}: {in_tr_idx.numel()} in-domain faces)...", flush=True)
            model.freeze_trunk()
            model.eval()
            spec_layers = list(range(cfg.num_layers))

            p_in = in_va_idx[: min(16, in_va_idx.numel())]
            p_off = off_va_idx[: min(16, off_va_idx.numel())]
            pg = torch.Generator().manual_seed(9191)
            x0_in = all_tokens[p_in].to(device, dtype=torch.float32)
            x0_off = all_tokens[p_off].to(device, dtype=torch.float32)
            n_in = torch.randn(x0_in.shape, generator=pg).to(device)
            n_off = torch.randn(x0_off.shape, generator=pg).to(device)
            t_in = torch.full((x0_in.shape[0],), 0.5, device=device)
            t_off = torch.full((x0_off.shape[0],), 0.5, device=device)
            xt_in = 0.5 * x0_in + 0.5 * n_in
            xt_off = 0.5 * x0_off + 0.5 * n_off
            c_in, m_in = text_states[p_in].to(device, dtype=torch.float32), text_mask[p_in].to(device)
            c_off, m_off = text_states[p_off].to(device, dtype=torch.float32), text_mask[p_off].to(device)
            v_tgt_in = n_in - x0_in

            with torch.no_grad():
                v_tr_in, _ = model(xt_in, t_in, 16, 16, cond=c_in, cond_valid_mask=m_in, find_enabled=False, active_specialists=[])
                v_tr_off, _ = model(xt_off, t_off, 16, 16, cond=c_off, cond_valid_mask=m_off, find_enabled=False, active_specialists=[])

            def _fit_real_spec(name: str, lam_abs: float) -> Dict[str, float]:
                model.attach_specialist(name, layer_indices=spec_layers, hidden_mult=1.0, use_find_cross_attn=False)
                with torch.no_grad():
                    v_born, _ = model(xt_off, t_off, 16, 16, cond=c_off, cond_valid_mask=m_off, find_enabled=False, active_specialists=[name])
                    zb = float((v_born - v_tr_off).abs().max().item())
                model.unfreeze_specialist(name)
                sopt = make_scoped_adamw(model.specialists[name], lr=3e-4, wd_matrix=cfg.wd_matrix)
                sg = torch.Generator().manual_seed(5555 + cfg.seed)
                sb = min(32, int(in_tr_idx.numel()))
                for st in range(cfg.stage2_steps):
                    lr_s = _cosine_lr(st, cfg.stage2_steps, 3e-4)
                    for pg_i in sopt.param_groups:
                        pg_i["lr"] = lr_s
                    i_sel = in_tr_idx[torch.randint(0, in_tr_idx.numel(), (sb,), generator=sg)]
                    x0_i = all_tokens[i_sel].to(device, dtype=torch.float32)
                    ci, mi = text_states[i_sel].to(device, dtype=torch.float32), text_mask[i_sel].to(device)
                    sopt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        loss_s = model.rectified_flow_loss(
                            x0_i, 16, 16, cond=ci, cond_valid_mask=mi, x0_weight=0.0,
                            find_enabled=False, active_specialists=[name], t_sampling=cfg.t_sampling,
                        )["loss"]
                        if lam_abs > 0.0:
                            o_sel = off_tr_idx[torch.randint(0, off_tr_idx.numel(), (sb,), generator=sg)]
                            x0_o = all_tokens[o_sel].to(device, dtype=torch.float32)
                            co, mo = text_states[o_sel].to(device, dtype=torch.float32), text_mask[o_sel].to(device)
                            to = torch.sigmoid(torch.randn(sb, device=device)).clamp(0.02, 0.98)
                            no = torch.randn_like(x0_o)
                            xto = (1.0 - to[:, None, None]) * x0_o + to[:, None, None] * no
                            with torch.no_grad():
                                vb, _ = model(xto, to, 16, 16, cond=co, cond_valid_mask=mo, find_enabled=False, active_specialists=[])
                            va, _ = model(xto, to, 16, 16, cond=co, cond_valid_mask=mo, find_enabled=False, active_specialists=[name])
                            loss_s = loss_s + off_domain_flow_abstention_loss(va, vb, torch.ones(sb, dtype=torch.bool, device=device), lambda_abs=lam_abs)
                    loss_s.backward()
                    torch.nn.utils.clip_grad_norm_(model.specialists[name].parameters(), 1.0)
                    sopt.step()

                with torch.no_grad():
                    v_in_a, _ = model(xt_in, t_in, 16, 16, cond=c_in, cond_valid_mask=m_in, find_enabled=False, active_specialists=[name])
                    v_off_a, _ = model(xt_off, t_off, 16, 16, cond=c_off, cond_valid_mask=m_off, find_enabled=False, active_specialists=[name])
                    model.set_specialist_scale(name, 0.0)
                    v_skip, _ = model(xt_off, t_off, 16, 16, cond=c_off, cond_valid_mask=m_off, find_enabled=False, active_specialists=[name])
                    model.set_specialist_scale(name, 1.0)
                return {
                    "zero_birth_max_err": zb,
                    "toggle_off_max_err": float((v_skip - v_tr_off).abs().max().item()),
                    "trunk_in_v_mse": round(F.mse_loss(v_tr_in.float(), v_tgt_in.float()).item(), 5),
                    "spec_in_v_mse": round(F.mse_loss(v_in_a.float(), v_tgt_in.float()).item(), 5),
                    "off_domain_drift_mse": round(F.mse_loss(v_off_a.float(), v_tr_off.float()).item(), 6),
                }

            res_kl = _fit_real_spec("specialist_kl_abstain", cfg.stage2_lambda_abs)
            res_no = _fit_real_spec("specialist_no_abstain_ctrl", 0.0)
            # Detach failing control before HF AutoModel export
            del model.specialists["specialist_no_abstain_ctrl"]
            model.specialist_scales.pop("specialist_no_abstain_ctrl", None)
            stage2_res = {
                "subset_name": lat_data.get("specialist_name", "glasses"),
                "with_kl": res_kl,
                "no_abs": res_no,
                "drift_reduction_x": round(res_no["off_domain_drift_mse"] / max(res_kl["off_domain_drift_mse"], 1e-12), 2),
            }
            print(f"[STAGE 2 DONE] {json.dumps(stage2_res)}", flush=True)

    vae.unload()

    # ---------------- METRICS: FID / KID / CLIP / GROUNDING (agatha_v2.metrics) ----------------
    eval_metrics: Dict[str, Any] = {
        "steps": cfg.steps,
        "train_sec": train_sec,
        "final_train_loss": round(float(np.mean(losses[-50:])), 5),
        "val_v_mse": val_v_mse,
        "n_eval": n_eval,
    }
    try:
        from geofractal.router.prefab.agatha_v2.metrics import (
            ClipJudge,
            frechet_distance,
            gaussian_stats,
            inception_extractor,
            kernel_inception_distance,
        )

        print("[METRICS] Computing FID & KID (InceptionV3)...", flush=True)
        inc = inception_extractor(device=str(device))
        def _extract(imgs_u8: torch.Tensor) -> torch.Tensor:
            fs = []
            for i in range(0, imgs_u8.shape[0], 32):
                fs.append(inc(imgs_u8[i : i + 32]).cpu())
            return torch.cat(fs, dim=0)

        f_real = _extract(real_val_u8)
        f_g1 = _extract(imgs_g1)
        f_g3 = _extract(imgs_g3)
        mu_r, sig_r = gaussian_stats(f_real)
        mu_1, sig_1 = gaussian_stats(f_g1)
        mu_3, sig_3 = gaussian_stats(f_g3)
        eval_metrics["fid_cfg1"] = round(frechet_distance(mu_r, sig_r, mu_1, sig_1), 3)
        eval_metrics["fid_cfg3"] = round(frechet_distance(mu_r, sig_r, mu_3, sig_3), 3)
        kid3 = kernel_inception_distance(f_real, f_g3, subsets=50, subset_size=min(250, n_eval))
        eval_metrics["kid_cfg3"] = round(kid3["kid_mean"], 5)
        del inc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("[METRICS] Computing CLIP Score & Caption Grounding (ViT-L/14)...", flush=True)
        judge = ClipJudge(device=str(device))
        val_caps = [lat_data["captions"][int(i)] for i in ev_idx]
        c1 = judge.clip_score(imgs_g1, val_caps)
        c3 = judge.clip_score(imgs_g3, val_caps)
        g3 = judge.paired_grounding(imgs_g3, imgs_shuf, real_val_u8)
        eval_metrics["clip_cfg1"] = round(float(c1["mean"]), 3)
        eval_metrics["clip_cfg3"] = round(float(c3["mean"]), 3)
        eval_metrics["grounding_cfg3"] = round(float(g3["mean"]), 4)
        eval_metrics["grounding_se"] = round(float(g3["se"]), 4)
        if is_coco and imgs_find_off is not None and imgs_find_wrong is not None:
            k64 = imgs_find_off.shape[0]
            find_eval["find_on_grounding"] = round(float(judge.paired_grounding(imgs_g3[:k64], imgs_shuf[:k64], real_val_u8[:k64])["mean"]), 4)
            find_eval["find_off_grounding"] = round(float(judge.paired_grounding(imgs_find_off, imgs_shuf[:k64], real_val_u8[:k64])["mean"]), 4)
            find_eval["wrong_phase_grounding"] = round(float(judge.paired_grounding(imgs_find_wrong, imgs_shuf[:k64], real_val_u8[:k64])["mean"]), 4)
        del judge
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        eval_metrics["metrics_error"] = str(e)
        print(f"[METRICS WARN] {e}", flush=True)

    enc_spec = ENCODER_SPECS[cfg.encoder_key]
    repo_id = cfg.hf_repo or f"AbstractPhil/unified-flow-dit-{cfg.track}-{enc_spec['slug']}"

    receipt = {
        "track": cfg.track,
        "encoder_key": cfg.encoder_key,
        "encoder_spec": enc_spec,
        "config": asdict(cfg),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "n_trunk_params": n_trunk_params,
        "eval": eval_metrics,
        "find_eval": find_eval,
        "stage2_specialist": stage2_res,
        "hf_repo": repo_id,
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    # Export complete Hugging Face AutoModel bundle
    bundle_dir = out_dir / "hf_bundle"
    export_hf_automodel(
        model,
        bundle_dir,
        grid_size=16,
        patch_side=2,
        active_objects=K_obj,
        receipt=receipt,
        repo_id=repo_id,
        image_files=saved_pngs,
        vae_id=FLUX2_VAE_ID,
        text_encoder_id=enc_spec["base_model"],
        lora_adapter_id=enc_spec["lora_adapter"],
        latent_channels=32,
        latent_patch_size=2,
        latent_mean=lat_data["latent_mean"].float().tolist(),
        latent_std=lat_data["latent_std"].float().tolist(),
        track_name=cfg.track,
    )
    receipt["hf_bundle_dir"] = str(bundle_dir)
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[ARM COMPLETE] {cfg.track}/{cfg.encoder_key} -> {json.dumps(eval_metrics)}", flush=True)
    return receipt
