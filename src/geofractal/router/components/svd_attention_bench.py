"""
geofractal.router.components.svd_attention_bench
================================================

Full experimental battery, known-good system shoehorns, `.safetensors` weight saver,
and fault-isolated Colab GPU-preserving task queue for `SVDAttentionComponent`.

Batteries:
  B1 — Subcomponent Matrix, Safety Gates & Sequence-Length Scaling:
       * Exact fp32 degenerate singular-value stability gate (s_i == s_j)
       * Exact causal gradient leak gate (max |d out_t / d x_{>t}| == 0.0)
       * Compatibility matrix across GeoFractal RoPE variants, BaseEmbedding variants,
         Transformer variants (PreNorm/PostNorm/Parallel/Sandwich), and nn.TransformerEncoder
       * Sequence-length F+B latency & VRAM sweep (S = 64..4096) across all 7 modes

  B2 — Vision Transformer Shoehorn (Real CIFAR-10, 7 Modes + Failing Control):
       * Shoehorns SVDAttentionComponent into Patch-4 ViT via `shoehorn_svd_attention`
       * Compares softmax_qknorm, chordal_qknorm, spectral_basis, polar_spectral,
         procrustes_cross, hybrid_svd_softmax, and random_basis_null (failing control)
       * Exports real `.safetensors` checkpoints + config.json + full telemetry

  B3 — RoPE x SVD Attention Interaction Crucible:
       * Tests RoPE, ScaledRoPE (NTK), BeatrixRoPE, CantorRoPE, SinusoidalRoPE, NoPE
         paired with SVD attention modes on:
           (a) Long-range Associative Key-Value Recall (S = 256 / 1024)
           (b) Real CIFAR-10 GeoFractal Transformer + DualContentPositionEmbedding

  B4 — Known-Good System Shoehorns (4 Real Architectures):
       * 4a: Strictly Causal Byte-Level Language Model (WikiText-103)
       * 4b: Multi-Tower GeoFractal Collective + WalkerFusion('shiva') (CIFAR-10)
       * 4c: Diffusion UNet2D Middle-Attention & Compact DiT Denoiser (CIFAR-10, sigma=0.50)
       * 4d: Cross-Attention Frame Alignment (rotated dual-stream Procrustes Cross-Attention)

Hardware Support:
  Auto-detects A100-80GB, A100-40GB, RTX PRO 6000 Blackwell (G4), H100, L4, T4, and CPU,
  with strict VRAM cleanup between every arm/task so a live Colab GPU stays healthy.

Copyright 2026 AbstractPhil / Abstract Powered Research
Licensed under the Apache License, Version 2.0
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from geofractal.router.components.embedding_component import (
    DualContentPositionEmbedding,
    LookupEmbedding,
    QuadRotaryEmbedding,
    SinusoidalEmbedding,
    TriFrequencyEmbedding,
)
from geofractal.router.components.rope_component import (
    BeatrixRoPE,
    CantorRoPE,
    DualRoPE,
    PartialRoPE,
    QuadRoPE,
    RoPE,
    ScaledRoPE,
    SinusoidalRoPE,
    TriRoPE,
    YaRNRoPE,
)
from geofractal.router.components.multirotary_component import (
    Axial2DRoPEAdapter,
    DecoupledMultiRotary,
    FrequencyBankRoPE,
    PrimeCantorHybridRoPE,
    RotaryBandSpec,
    aleph_candidate_weights,
    aleph_rest_weights,
    build_fhrr_phase_table,
    make_decoupled_1d_multirotary,
    make_decoupled_2d_multirotary,
    make_phase_procrustes_multirotary,
    multi_level_address_match,
    simplex_level_kernel,
)
from geofractal.router.components.svd_attention_component import (
    SVDAttentionComponent,
    SVDAttentionConfig,
    SVDAttentionMode,
    _HAS_TRITON_SVD,
    create_svd_attention,
    shoehorn_svd_attention,
    shoehorn_svd_attention_schedule,
)
from geofractal.router.components.transformer_component import (
    ActivationType,
    Transformer,
    TransformerConfig,
    TransformerVariant,
)
from geofractal.router.components.walker_component import WalkerFusion

DEFAULT_SVD_ATTN_HF_REPO = "AbstractPhil/geofractal-svd-attention"

try:
    from geolip_svd_triton import NorMuonNS8
    _HAS_NORMUON = True
except Exception:
    NorMuonNS8 = None
    _HAS_NORMUON = False

try:
    from safetensors.torch import save_file as _save_safetensors
    _HAS_SAFETENSORS = True
except Exception:
    _save_safetensors = None
    _HAS_SAFETENSORS = False


# =============================================================================
# HARDWARE, CLEANUP, METRICS, AND HF WEIGHT UPLOAD UTILITIES
# =============================================================================


def detect_gpu_tier() -> Tuple[str, str, float]:
    """Return `(gpu_tier_slug, device_name, total_vram_gb)`."""
    if not torch.cuda.is_available():
        return "cpu", "CPU", 0.0
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    nl = name.lower()
    if "a100" in nl:
        tier = "a100_80g" if vram_gb >= 60.0 else "a100_40g"
    elif "h100" in nl or "h200" in nl:
        tier = "h100"
    elif "rtx pro 6000" in nl or "blackwell" in nl or "b200" in nl or "b100" in nl or "5090" in nl:
        tier = "g4_blackwell"
    elif "l4" in nl:
        tier = "l4"
    elif "t4" in nl:
        tier = "t4"
    elif "4090" in nl:
        tier = "rtx4090"
    else:
        tier = "cuda_other"
    return tier, name, round(vram_gb, 2)


def cleanup_gpu() -> Dict[str, float]:
    """Aggressive VRAM hygiene between benchmark arms/tasks."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return {
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024.0 ** 2), 3),
            "reserved_mb": round(torch.cuda.memory_reserved() / (1024.0 ** 2), 3),
        }
    return {"allocated_mb": 0.0, "reserved_mb": 0.0}


def seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def compute_erank(X: Tensor) -> float:
    """Roy-Vetterli effective rank exp(H(p)) of a 2D representation matrix (N, D)."""
    Xf = X.detach().float()
    if Xf.ndim > 2:
        Xf = Xf.reshape(-1, Xf.shape[-1])
    if Xf.shape[0] > 2048:
        Xf = Xf[:2048]
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Xc)
    p = s / s.sum().clamp(min=1e-12)
    p = p.clamp(min=1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


@torch.no_grad()
def compute_mean_self_cos(X: Tensor, max_rows: int = 512) -> float:
    """Mean off-diagonal cosine similarity (isotropy gauge; ~0 is isotropic)."""
    Xf = X.detach().float()
    if Xf.ndim > 2:
        Xf = Xf.reshape(-1, Xf.shape[-1])
    Xf = F.normalize(Xf[:max_rows], dim=-1, eps=1e-6)
    sim = Xf @ Xf.T
    n = sim.shape[0]
    if n <= 1:
        return 0.0
    return float(((sim.sum() - sim.diag().sum()) / (n * (n - 1))).item())


def _make_optimizer(model: nn.Module, opt_kind: str = "normuon", lr: float = 3e-3, adamw_lr: float = 1e-3, wd: float = 0.05):
    if opt_kind == "normuon" and _HAS_NORMUON:
        return NorMuonNS8.from_model(
            model,
            lr=lr,
            adamw_lr=adamw_lr,
            matrix_wd=wd,
            exclude_residual_readout=True,
            normuon_beta2=0.95,
            samuon=False,
        )
    return torch.optim.AdamW(model.parameters(), lr=adamw_lr, weight_decay=wd)


def _time_fn_ms(fn: Callable[[], Any], device: torch.device, warmup: int = 3, iters: int = 10) -> Tuple[float, float]:
    """Return `(median_ms, peak_vram_gb)` for `fn()`."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_gb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 3) if device.type == "cuda" else 0.0
    )
    return round(float(statistics.median(times)), 4), round(float(peak_gb), 4)


def save_checkpoint_safetensors(
    model: nn.Module,
    out_dir: str,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Save clean `.safetensors` weights (or `.pt` fallback if safetensors missing) + `config.json`."""
    os.makedirs(out_dir, exist_ok=True)
    cfg_path = os.path.join(out_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if _HAS_SAFETENSORS:
        w_path = os.path.join(out_dir, "model.safetensors")
        # Handle tied weights cleanly by cloning shared storage tensors
        seen_ptrs = set()
        safe_state = {}
        for k, v in state.items():
            ptr = v.data_ptr()
            if ptr in seen_ptrs:
                v = v.clone()
            else:
                seen_ptrs.add(ptr)
            safe_state[k] = v
        _save_safetensors(safe_state, w_path)
        return {"weights_path": w_path, "config_path": cfg_path, "format": "safetensors"}
    w_path = os.path.join(out_dir, "model.pt")
    torch.save(state, w_path)
    return {"weights_path": w_path, "config_path": cfg_path, "format": "pt"}


class SVDAttentionHFSync:
    """Uploads JSON telemetry and trained `.safetensors` checkpoints to Hugging Face."""

    def __init__(
        self,
        repo_id: str = DEFAULT_SVD_ATTN_HF_REPO,
        token: Optional[str] = None,
        gpu_tier: Optional[str] = None,
        enabled: bool = True,
    ):
        self.repo_id = repo_id
        self.token = token or os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN")
        self.gpu_tier = gpu_tier or detect_gpu_tier()[0]
        self.enabled = bool(enabled and self.token)
        self._api = None
        if self.enabled:
            try:
                from huggingface_hub import HfApi
                self._api = HfApi(token=self.token)
                self._api.create_repo(repo_id=self.repo_id, repo_type="model", private=True, exist_ok=True)
            except Exception as e:
                print(f"[HF-SYNC] Disabled (init warning: {e})")
                self.enabled = False

    def upload_task_json(self, local_path: str, task_id: str) -> Optional[str]:
        if not self.enabled or self._api is None:
            return None
        repo_path = f"{self.gpu_tier}/latest/tasks/{task_id}.json"
        self._api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=repo_path,
            repo_id=self.repo_id,
            repo_type="model",
            commit_message=f"[{self.gpu_tier}] task result: {task_id}",
        )
        return repo_path

    def has_remote_task(self, task_id: str) -> bool:
        """Check whether `<gpu_tier>/latest/tasks/<task_id>.json` already exists on HF."""
        if not self.enabled or self._api is None:
            return False
        repo_path = f"{self.gpu_tier}/latest/tasks/{task_id}.json"
        try:
            return bool(self._api.file_exists(repo_id=self.repo_id, filename=repo_path, repo_type="model"))
        except Exception:
            return False

    def upload_checkpoint_dir(self, local_dir: str, task_id: str, arm_name: str) -> Optional[str]:
        if not self.enabled or self._api is None:
            return None
        repo_dir = f"{self.gpu_tier}/checkpoints/{task_id}/{arm_name}"
        self._api.upload_folder(
            folder_path=local_dir,
            path_in_repo=repo_dir,
            repo_id=self.repo_id,
            repo_type="model",
            commit_message=f"[{self.gpu_tier}] checkpoint: {task_id}/{arm_name}",
        )
        return repo_dir


# =============================================================================
# DATA LOADERS (REAL CIFAR-10 / WIKITEXT-103 WITH DETERMINISTIC SMOKE FALLBACK)
# =============================================================================


def _load_cifar10_tensors(
    device: torch.device,
    *,
    smoke: bool = False,
    data_root: str = "/tmp/geofractal_cifar10",
    seed: int = 42,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, str]:
    """Return `(x_train, y_train, x_val, y_val, dataset_tag)` normalized to `[-1, 1]`."""
    if smoke:
        gen = torch.Generator().manual_seed(seed)
        x_tr = torch.randn((256, 3, 32, 32), generator=gen) * 0.5
        y_tr = torch.randint(0, 10, (256,), generator=gen)
        x_va = torch.randn((128, 3, 32, 32), generator=gen) * 0.5
        y_va = torch.randint(0, 10, (128,), generator=gen)
        # Inject learnable class-correlated color patch so smoke verifies actual loss drop
        for c in range(10):
            patch = torch.randn((3, 4, 4), generator=gen) * 0.8
            x_tr[y_tr == c, :, :4, :4] += patch
            x_va[y_va == c, :, :4, :4] += patch
        return x_tr.to(device), y_tr.to(device), x_va.to(device), y_va.to(device), "synthetic_smoke"

    try:
        import torchvision
        tr = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True)
        va = torchvision.datasets.CIFAR10(root=data_root, train=False, download=True)
        x_tr = torch.tensor(tr.data, dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1.0
        y_tr = torch.tensor(tr.targets, dtype=torch.long)
        x_va = torch.tensor(va.data, dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1.0
        y_va = torch.tensor(va.targets, dtype=torch.long)
        return x_tr.to(device), y_tr.to(device), x_va.to(device), y_va.to(device), "cifar10"
    except Exception:
        # Fallback via HuggingFace `datasets` if torchvision absent
        from datasets import load_dataset
        import numpy as np
        ds = load_dataset("uoft-cs/cifar10")
        x_tr = torch.from_numpy(np.stack([np.asarray(im, dtype=np.float32) for im in ds["train"]["img"]])).permute(0, 3, 1, 2) / 127.5 - 1.0
        y_tr = torch.tensor(ds["train"]["label"], dtype=torch.long)
        x_va = torch.from_numpy(np.stack([np.asarray(im, dtype=np.float32) for im in ds["test"]["img"]])).permute(0, 3, 1, 2) / 127.5 - 1.0
        y_va = torch.tensor(ds["test"]["label"], dtype=torch.long)
        return x_tr.to(device), y_tr.to(device), x_va.to(device), y_va.to(device), "cifar10_hf"


def _load_wikitext_bytes(
    *,
    smoke: bool = False,
    max_train_bytes: int = 8_000_000,
    max_val_bytes: int = 250_000,
) -> Tuple[Tensor, Tensor, str]:
    """Return `(train_bytes_uint8, val_bytes_uint8, dataset_tag)` for causal ByteLM shoehorn."""
    if smoke:
        # Structured byte pattern (copy/repeating grammar) so smoke verifies real bpb descent
        pattern = (b"The geometric singular value spectrum aligns rotated frames cleanly. " * 2000)[:131072]
        tr = torch.tensor(list(pattern[:98304]), dtype=torch.uint8)
        va = torch.tensor(list(pattern[98304:]), dtype=torch.uint8)
        return tr, va, "synthetic_byte_smoke"

    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
        tr_buf = bytearray()
        for row in ds["train"]:
            t = row["text"]
            if t:
                tr_buf.extend(t.encode("utf-8"))
                if len(tr_buf) >= max_train_bytes:
                    break
        va_buf = bytearray()
        for row in ds["validation"]:
            t = row["text"]
            if t:
                va_buf.extend(t.encode("utf-8"))
                if len(va_buf) >= max_val_bytes:
                    break
        return (
            torch.tensor(list(tr_buf[:max_train_bytes]), dtype=torch.uint8),
            torch.tensor(list(va_buf[:max_val_bytes]), dtype=torch.uint8),
            "wikitext103_bytes",
        )
    except Exception:
        # Secondary WikiText-2 fallback
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        tr_b = "\n".join(ds["train"]["text"]).encode("utf-8")[:max_train_bytes]
        va_b = "\n".join(ds["validation"]["text"]).encode("utf-8")[:max_val_bytes]
        return (
            torch.tensor(list(tr_b), dtype=torch.uint8),
            torch.tensor(list(va_b), dtype=torch.uint8),
            "wikitext2_bytes",
        )


# =============================================================================
# KNOWN-GOOD ARCHITECTURES FOR SHOEHORNING
# =============================================================================


class _PatchViT(nn.Module):
    """Known-good Patch-4 Vision Transformer using `geofractal.Transformer` (ready for shoehorning)."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        num_classes: int = 10,
        rope_kind: str = "rope",
        variant: str = "prenorm",
        activation: str = "swiglu",
    ):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.head_dim = dim // num_heads
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, dim) * 0.02)
        cfg = TransformerConfig(
            dim=dim,
            num_heads=num_heads,
            depth=depth,
            ffn_mult=3.0 if activation == "swiglu" else 4.0,
            variant=TransformerVariant(variant),
            activation=ActivationType(activation),
            dropout=0.0,
            attention_dropout=0.0,
            ffn_dropout=0.0,
        )
        self.encoder = Transformer("vit_tf", cfg)
        self.rope = _build_rope_variant(rope_kind, head_dim=self.head_dim, seq_len=self.num_patches)
        self.head = nn.Linear(dim, num_classes)

    def forward_features(self, x: Tensor) -> Tensor:
        tok = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        h, _ = self.encoder(tok, rope=self.rope)
        return h

    def forward(self, x: Tensor, return_feat: bool = False):
        h = self.forward_features(x)
        # Token-RMS / attention-free summary: use mean of normalized tokens for linear classification probe
        feat = h.mean(dim=1)
        logits = self.head(feat)
        if return_feat:
            return logits, feat
        return logits


class _CausalByteLM(nn.Module):
    """Known-good Causal Byte-Level Transformer LM built on `geofractal.Transformer`."""

    def __init__(
        self,
        vocab_size: int = 256,
        dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        seq_len: int = 256,
        rope_kind: str = "rope",
    ):
        super().__init__()
        self.seq_len = seq_len
        self.head_dim = dim // num_heads
        self.tok_emb = nn.Embedding(vocab_size, dim)
        cfg = TransformerConfig(
            dim=dim,
            num_heads=num_heads,
            depth=depth,
            ffn_mult=3.0,
            variant=TransformerVariant.PRENORM,
            activation=ActivationType.SWIGLU,
            dropout=0.0,
            attention_dropout=0.0,
            ffn_dropout=0.0,
        )
        self.encoder = Transformer("bytelm_tf", cfg)
        self.rope = _build_rope_variant(rope_kind, head_dim=self.head_dim, seq_len=seq_len)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, ids: Tensor, return_feat: bool = False):
        B, S = ids.shape
        x = self.tok_emb(ids)
        causal_mask = torch.tril(torch.ones((S, S), device=ids.device, dtype=torch.bool))
        h, _ = self.encoder(x, mask=causal_mask, rope=self.rope)
        logits = self.lm_head(h)
        if return_feat:
            return logits, h
        return logits


class _MultiTowerWalkerCollective(nn.Module):
    """3-tower GeoFractal collective (RoPE + ScaledRoPE + SinusoidalRoPE) fused by WalkerFusion('shiva')."""

    def __init__(self, dim: int = 192, depth: int = 3, num_heads: int = 6, num_classes: int = 10):
        super().__init__()
        self.num_patches = 64
        self.head_dim = dim // num_heads
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.tower_ropes = nn.ModuleList([
            _build_rope_variant("rope", self.head_dim, self.num_patches),
            _build_rope_variant("scaled_ntk", self.head_dim, self.num_patches),
            _build_rope_variant("sinusoidal", self.head_dim, self.num_patches),
        ])
        cfg = TransformerConfig(
            dim=dim,
            num_heads=num_heads,
            depth=depth,
            ffn_mult=3.0,
            variant=TransformerVariant.PRENORM,
            activation=ActivationType.SWIGLU,
            dropout=0.0,
        )
        self.towers = nn.ModuleList([Transformer(f"tower_{i}", cfg) for i in range(3)])
        self.walker = WalkerFusion("collective_walker", in_features=dim, preset="shiva", num_steps=4)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: Tensor, return_feat: bool = False):
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)
        opinions = []
        for tower, rope in zip(self.towers, self.tower_ropes):
            h, _ = tower(tok, rope=rope)
            opinions.append(h.mean(dim=1))
        fused = self.walker(*opinions)
        logits = self.head(fused)
        if return_feat:
            return logits, fused
        return logits


class _CompactDiffusionUNet2D(nn.Module):
    """Known-good 2D Diffusion UNet denoiser with a middle `geofractal.Transformer` self-attention stage."""

    def __init__(self, base_ch: int = 64, attn_dim: int = 256, num_heads: int = 8, attn_depth: int = 2):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, base_ch, 3, padding=1),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
        )
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1)  # 16x16
        self.enc2 = nn.Sequential(
            nn.GroupNorm(8, base_ch * 2),
            nn.SiLU(),
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, padding=1),
            nn.GroupNorm(8, base_ch * 2),
            nn.SiLU(),
        )
        self.down2 = nn.Conv2d(base_ch * 2, attn_dim, 3, stride=2, padding=1)  # 8x8 -> 64 tokens
        cfg = TransformerConfig(
            dim=attn_dim,
            num_heads=num_heads,
            depth=attn_depth,
            ffn_mult=3.0,
            variant=TransformerVariant.PRENORM,
            activation=ActivationType.SWIGLU,
            dropout=0.0,
        )
        self.mid_attn = Transformer("unet_mid_tf", cfg)
        self.mid_rope = _build_rope_variant("scaled_ntk", attn_dim // num_heads, 64)
        self.up2 = nn.ConvTranspose2d(attn_dim, base_ch * 2, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 2, 3, padding=1),
            nn.GroupNorm(8, base_ch * 2),
            nn.SiLU(),
        )
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, 3, 3, padding=1),
        )

    def forward(self, x: Tensor, return_mid: bool = False):
        h1 = self.enc1(x)
        h2 = self.enc2(self.down1(h1))
        mid = self.down2(h2)  # (B, D, 8, 8)
        B, D, H, W = mid.shape
        tok = mid.flatten(2).transpose(1, 2)  # (B, 64, D)
        tok_out, _ = self.mid_attn(tok, rope=self.mid_rope)
        mid_out = tok_out.transpose(1, 2).reshape(B, D, H, W)
        u2 = self.dec2(torch.cat((self.up2(mid_out), h2), dim=1))
        out = self.dec1(torch.cat((self.up1(u2), h1), dim=1))
        if return_mid:
            return out, tok_out.mean(dim=1)
        return out


class _RoPEModeAdapter(nn.Module):
    """Wrap Dual/Tri/QuadRoPE so `.rotate(q, k, seq_len=S)` invokes the chosen `mode` (`augment` or `modulate`)."""

    def __init__(self, inner: nn.Module, mode: str = "modulate"):
        super().__init__()
        self.inner = inner
        self.mode = mode

    def rotate(self, q: Tensor, k: Tensor, seq_len: Optional[int] = None) -> Tuple[Tensor, Tensor]:
        s = int(seq_len) if seq_len is not None else q.shape[-2]
        return self.inner.rotate(q, k, seq_len=s, mode=self.mode)


def _build_rope_variant(kind: str, head_dim: int, seq_len: int) -> Optional[nn.Module]:
    """Construct all audited GeoFractal & AbstractEyes RoPE variants cleanly."""
    k = kind.lower()
    if k in ("none", "nope"):
        return None
    if k == "rope":
        return RoPE("rope", head_dim=head_dim, max_seq_len=max(seq_len, 256))
    if k == "scaled_ntk":
        return ScaledRoPE("scaled_ntk", head_dim=head_dim, scale_factor=4.0, scaling_type="ntk", max_seq_len=max(seq_len, 256))
    if k == "yarn":
        return YaRNRoPE("yarn", head_dim=head_dim, scale_factor=2.0, max_seq_len=max(seq_len, 256))
    if k == "partial":
        rdim = max(2, (head_dim // 2) // 2 * 2)
        return PartialRoPE("partial", head_dim=head_dim, rotary_dim=rdim, max_seq_len=max(seq_len, 256))
    if k in ("dual", "dual_lerp"):
        return DualRoPE("dual_lerp", head_dim=head_dim, theta_primary=10000.0, theta_secondary=3000.0, augmentation="lerp")
    if k == "dual_phase":
        return _RoPEModeAdapter(
            DualRoPE("dual_phase", head_dim=head_dim, theta_primary=10000.0, theta_secondary=3000.0, modulation="phase_blend"),
            mode="modulate",
        )
    if k in ("tri", "tri_bary"):
        return TriRoPE("tri_bary", head_dim=head_dim, theta_alpha=10000.0, theta_beta=5000.0, theta_gamma=2500.0, augmentation="barycentric")
    if k == "tri_phase":
        return _RoPEModeAdapter(
            TriRoPE("tri_phase", head_dim=head_dim, theta_alpha=10000.0, theta_beta=5000.0, theta_gamma=2500.0, modulation="phase_blend"),
            mode="modulate",
        )
    if k in ("quad", "quad_simplex"):
        return QuadRoPE("quad_simplex", head_dim=head_dim, normalize_output=True)
    if k == "beatrix":
        # Audited fix: set max_seq_len == seq_len so Beatrix staircase spans [0, 1] cleanly
        return BeatrixRoPE("beatrix", head_dim=head_dim, levels=5, max_seq_len=seq_len)
    if k == "cantor":
        return CantorRoPE("cantor", head_dim=head_dim, levels=5, max_seq_len=seq_len)
    if k == "sinusoidal":
        return SinusoidalRoPE("sinusoidal", head_dim=head_dim, max_seq_len=max(seq_len, 256))
    if k == "golden_irrational":
        return FrequencyBankRoPE("golden_irrational", head_dim=head_dim, kind="golden_irrational")
    if k == "residue":
        return FrequencyBankRoPE("residue", head_dim=head_dim, kind="residue")
    if k == "axial2d_ntk":
        side = int(math.isqrt(seq_len))
        gh, gw = (side, side) if side * side == seq_len else (1, seq_len)
        return Axial2DRoPEAdapter("axial2d_ntk", head_dim=head_dim, grid_h=gh, grid_w=gw, kind="scaled_ntk4")
    if k == "axial2d_golden":
        side = int(math.isqrt(seq_len))
        gh, gw = (side, side) if side * side == seq_len else (1, seq_len)
        return Axial2DRoPEAdapter("axial2d_golden", head_dim=head_dim, grid_h=gh, grid_w=gw, kind="golden_irrational")
    if k == "prime_cantor":
        return PrimeCantorHybridRoPE("prime_cantor", head_dim=head_dim, cantor_scale=16.0, levels=8)
    if k == "multirotary_1d":
        return make_decoupled_1d_multirotary(head_dim=head_dim, rel_kind="scaled_ntk4")
    if k == "multirotary_2d":
        side = int(math.isqrt(seq_len))
        gh, gw = (side, side) if side * side == seq_len else (1, seq_len)
        return make_decoupled_2d_multirotary(head_dim=head_dim, grid_hw=(gh, gw), rel_kind="golden_irrational")
    raise ValueError(f"Unknown rope kind: {kind!r}")


# =============================================================================
# BATTERY 1: SAFETY GATES, SUBCOMPONENT MATRIX & SEQUENCE SCALING
# =============================================================================


def run_b1_subcomponents_speed_and_gates(
    *,
    smoke: bool = False,
    use_triton: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run B1: degenerate crash gate, causal leak gate, RoPE/Embedding/Shoehorn matrix, & S-scaling."""
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, vram_gb = detect_gpu_tier()

    # 1. Exact degenerate fp32 crash gate (s_i == s_j)
    deg_results: Dict[str, Any] = {}
    B, S, D, H = 4, 64, 64, 4
    # Exact rank-repeated input: square orthogonal (B, 64, 64) -> ALL 64 singular values == 2.0
    u_orth, _ = torch.linalg.qr(torch.randn(B, S, D, device=device, dtype=torch.float32))
    x_deg = (u_orth * 2.0).detach().requires_grad_(True)
    # Raw PyTorch fp32 SVD control (expected NaN on tied s_i == s_j!)
    A_tie = (torch.eye(16, device=device, dtype=torch.float32)[None, :, :].repeat(4, 1, 1) * 2.0).requires_grad_(True)
    U_t, S_t, Vh_t = torch.linalg.svd(A_tie, full_matrices=False)
    loss_raw = (U_t * torch.randn_like(U_t)).sum() + (Vh_t * torch.randn_like(Vh_t)).sum()
    loss_raw.backward()
    deg_results["raw_torch_svd_fp32_finite"] = bool(torch.isfinite(A_tie.grad).all().item())

    for mode in (
        SVDAttentionMode.SPECTRAL_BASIS,
        SVDAttentionMode.POLAR_SPECTRAL,
        SVDAttentionMode.PROCRUSTES_CROSS,
        SVDAttentionMode.HYBRID_SVD_SOFTMAX,
    ):
        mod = create_svd_attention(
            f"deg_{mode.value}", dim=D, num_heads=H, mode=mode, svd_rank=16, block_size=16, use_triton=use_triton
        ).to(device)
        xd = x_deg.detach().clone().requires_grad_(True)
        out, _ = mod(xd)
        loss = (out * torch.randn_like(out)).sum()
        loss.backward()
        ok = bool(
            torch.isfinite(out).all().item()
            and torch.isfinite(xd.grad).all().item()
            and all(torch.isfinite(p.grad).all().item() for p in mod.parameters() if p.grad is not None)
        )
        deg_results[f"{mode.value}_fp32_finite"] = ok

    # 2. Strict causal gradient leak gate: max |d(out[:, :t+1]) / d(x[:, t+1:])| must be == 0.0
    causal_results: Dict[str, Any] = {}
    Sc = 80  # spans > 1 chunk (chunk_size=32) to test chunked prefix SVD too!
    t_cut = 40
    for mode in (
        SVDAttentionMode.SOFTMAX_QKNORM,
        SVDAttentionMode.POLAR_SPECTRAL,
        SVDAttentionMode.SPECTRAL_BASIS,
        SVDAttentionMode.PROCRUSTES_CROSS,
        SVDAttentionMode.HYBRID_SVD_SOFTMAX,
    ):
        mod = create_svd_attention(
            f"causal_{mode.value}",
            dim=64,
            num_heads=4,
            mode=mode,
            svd_rank=16,
            block_size=16,
            causal=True,
            causal_chunk_size=32,
            use_triton=use_triton,
        ).to(device)
        mod.eval()
        xc = torch.randn((2, Sc, 64), device=device, dtype=torch.float32, requires_grad=True)
        out, _ = mod(xc)
        out[:, : t_cut + 1, :].sum().backward()
        future_grad_max = float(xc.grad[:, t_cut + 1 :, :].abs().max().item())
        causal_results[mode.value] = {"max_future_grad": future_grad_max, "strictly_causal": future_grad_max == 0.0}

    # 3. GeoFractal Subcomponent Compatibility Matrix (RoPE x Embedding x Transformer variants x nn.MHA)
    rope_kinds = ["none", "rope", "scaled_ntk", "yarn", "partial", "dual", "beatrix", "cantor", "sinusoidal"]
    rope_rows = []
    S_sub = 32
    for rk in rope_kinds:
        rope = _build_rope_variant(rk, head_dim=16, seq_len=S_sub)
        if rope is not None:
            rope = rope.to(device)
        for mode in (SVDAttentionMode.SPECTRAL_BASIS, SVDAttentionMode.POLAR_SPECTRAL, SVDAttentionMode.PROCRUSTES_CROSS):
            attn = create_svd_attention(
                f"r_{rk}_{mode.value}", dim=64, num_heads=4, mode=mode, svd_rank=16, block_size=16, use_triton=use_triton
            ).to(device)
            xs = torch.randn((2, S_sub, 64), device=device, requires_grad=True)
            out, info = attn(xs, rope=rope, return_info=True)
            out.pow(2).mean().backward()
            ok = bool(torch.isfinite(out).all() and torch.isfinite(xs.grad).all())
            rope_rows.append({
                "rope": rk,
                "mode": mode.value,
                "passed": ok,
                "out_std": round(float(out.detach().std().item()), 4),
                "grad_norm": round(float(xs.grad.norm().item()), 4),
            })

    # Embedding + GeoFractal Transformer variants + PyTorch nn.TransformerEncoder shoehorn matrix
    embed_rows = []
    emb_builders = {
        "LookupEmbedding": lambda: LookupEmbedding("lkp", num_embeddings=128, embed_dim=64),
        "SinusoidalEmbedding": lambda: SinusoidalEmbedding("sin", embed_dim=64),
        "DualContentPositionEmbedding": lambda: DualContentPositionEmbedding("dual_cp", num_embeddings=128, embed_dim=64),
        "TriFrequencyEmbedding": lambda: TriFrequencyEmbedding("tri_f", embed_dim=64),
        "QuadRotaryEmbedding": lambda: QuadRotaryEmbedding("quad_r", embed_dim=64),
    }
    pos_idx = torch.arange(32, device=device)
    for ename, builder in emb_builders.items():
        emb = builder().to(device)
        tf = Transformer(
            f"tf_{ename}",
            TransformerConfig(dim=64, num_heads=4, depth=2, variant=TransformerVariant.PRENORM, activation=ActivationType.SWIGLU, dropout=0.0),
        ).to(device)
        replaced = shoehorn_svd_attention(tf, mode=SVDAttentionMode.POLAR_SPECTRAL, svd_rank=16, block_size=16, use_triton=use_triton)
        ids = torch.randint(0, 128, (2, 32), device=device)
        if ename == "LookupEmbedding":
            h_in = emb(ids)
        elif ename == "DualContentPositionEmbedding":
            h_in = emb.embed_combined(ids, mode="augment")
        elif ename == "SinusoidalEmbedding":
            h_in = emb(pos_idx).unsqueeze(0).expand(2, -1, -1) + torch.randn((2, 32, 64), device=device) * 0.05
        elif ename == "TriFrequencyEmbedding":
            t0, t1, t2 = emb(pos_idx)
            h_in = (t0 + t1 + t2).unsqueeze(0).expand(2, -1, -1) + torch.randn((2, 32, 64), device=device) * 0.05
        else:
            q_out = emb(32)
            h_in = sum(q_out).unsqueeze(0).expand(2, -1, -1) + torch.randn((2, 32, 64), device=device) * 0.05
        out, _ = tf(h_in)
        out.pow(2).mean().backward()
        embed_rows.append({
            "embedding": ename,
            "replaced_layers": len(replaced),
            "passed": bool(len(replaced) == 2 and torch.isfinite(out).all().item()),
        })

    # All 4 Transformer variants + PyTorch nn.TransformerEncoder shoehorn check
    shoehorn_rows = []
    for var in ("prenorm", "postnorm", "parallel", "sandwich"):
        tf = Transformer(
            f"tf_{var}",
            TransformerConfig(dim=64, num_heads=4, depth=2, variant=TransformerVariant(var), dropout=0.0),
        ).to(device)
        rep = shoehorn_svd_attention(tf, mode=SVDAttentionMode.SPECTRAL_BASIS, svd_rank=16, block_size=16, use_triton=use_triton)
        xv = torch.randn((2, 32, 64), device=device, requires_grad=True)
        out, _ = tf(xv)
        out.pow(2).mean().backward()
        shoehorn_rows.append({"target": f"geofractal.Transformer[{var}]", "replaced": len(rep), "passed": bool(len(rep) == 2 and torch.isfinite(out).all())})

    pt_enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, batch_first=True), num_layers=2).to(device)
    rep_pt = shoehorn_svd_attention(pt_enc, mode=SVDAttentionMode.PROCRUSTES_CROSS, svd_rank=16, block_size=16, use_triton=use_triton)
    xp = torch.randn((2, 32, 64), device=device, requires_grad=True)
    out_pt = pt_enc(xp)
    out_pt.pow(2).mean().backward()
    shoehorn_rows.append({"target": "torch.nn.TransformerEncoder", "replaced": len(rep_pt), "passed": bool(len(rep_pt) == 2 and torch.isfinite(out_pt).all())})

    # 4. Sequence-Length Scaling Latency & VRAM Sweep (S = 64..4096 on GPU, 64..256 in smoke)
    seq_lens = [64, 128] if smoke else ([64, 128, 256, 512, 1024, 2048, 4096] if vram_gb >= 35.0 else [64, 128, 256, 512, 1024])
    B_t, D_t, H_t = (2, 128, 4) if smoke else (8, 256, 8)  # head_dim = 32 (exact Triton N=32 sweet spot!)
    timing_rows = []
    modes_to_time = [
        SVDAttentionMode.SOFTMAX_QKNORM,
        SVDAttentionMode.CHORDAL_QKNORM,
        SVDAttentionMode.SPECTRAL_BASIS,
        SVDAttentionMode.POLAR_SPECTRAL,
        SVDAttentionMode.PROCRUSTES_CROSS,
        SVDAttentionMode.HYBRID_SVD_SOFTMAX,
        SVDAttentionMode.RANDOM_BASIS_NULL,
    ]
    for S_len in seq_lens:
        row: Dict[str, Any] = {"seq_len": S_len, "batch": B_t, "dim": D_t, "heads": H_t, "head_dim": D_t // H_t}
        for mode in modes_to_time:
            mod = create_svd_attention(
                f"t_{mode.value}", dim=D_t, num_heads=H_t, mode=mode, svd_rank=16, block_size=16, use_triton=use_triton, tuple_output=False
            ).to(device)
            xt = torch.randn((B_t, S_len, D_t), device=device, dtype=torch.float32)

            def _step():
                mod.zero_grad(set_to_none=True)
                xi = xt.detach().requires_grad_(True)
                y = mod(xi)
                y.pow(2).mean().backward()

            ms, peak_gb = _time_fn_ms(_step, device, warmup=2 if smoke else 4, iters=3 if smoke else 10)
            row[f"{mode.value}_fb_ms"] = ms
            row[f"{mode.value}_vram_gb"] = peak_gb
            del mod
        timing_rows.append(row)
        cleanup_gpu()

    passed = (
        all(v for k, v in deg_results.items() if k != "raw_torch_svd_fp32_finite")
        and all(v["strictly_causal"] for v in causal_results.values())
        and all(r["passed"] for r in rope_rows)
        and all(r["passed"] for r in embed_rows)
        and all(r["passed"] for r in shoehorn_rows)
    )
    return {
        "passed": passed,
        "gpu_tier": tier,
        "device_name": dev_name,
        "vram_gb": vram_gb,
        "has_triton_svd": _HAS_TRITON_SVD,
        "has_normuon": _HAS_NORMUON,
        "degenerate_gate": deg_results,
        "causal_leak_gate": causal_results,
        "rope_compat_rows": rope_rows,
        "embedding_compat_rows": embed_rows,
        "shoehorn_compat_rows": shoehorn_rows,
        "seq_scaling_rows": timing_rows,
    }


# =============================================================================
# BATTERY 2: CIFAR-10 VIT SHOEHORN (7 MODES + FAILING CONTROL + .SAFETENSORS)
# =============================================================================


def run_b2_vit_cifar10_shoehorn(
    *,
    smoke: bool = False,
    steps: int = 800,
    batch_size: int = 128,
    dim: int = 256,
    depth: int = 6,
    num_heads: int = 8,
    patch_size: int = 4,
    rope_kind: str = "scaled_ntk",
    svd_rank: int = 16,
    block_size: int = 16,
    zero_init_gate: bool = False,
    optimizer_kind: str = "normuon",
    seeds: Sequence[int] = (42,),
    modes: Sequence[str] = (
        "softmax_qknorm",
        "chordal_qknorm",
        "spectral_basis",
        "polar_spectral",
        "procrustes_cross",
        "hybrid_svd_softmax",
        "random_basis_null",
    ),
    ckpt_root: Optional[str] = None,
    hf_sync: Optional[SVDAttentionHFSync] = None,
    task_id: str = "b2_vit_cifar10_shoehorn",
) -> Dict[str, Any]:
    """Shoehorn attention modes into Patch-P ViT on CIFAR-10 and save `.safetensors`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        steps = 8
        batch_size = 32
        dim = 64
        depth = 2
        num_heads = 4
        patch_size = 4
        modes = ("softmax_qknorm", "spectral_chordal", "polar_chordal", "hybrid_svd_chordal", "random_basis_null")

    x_tr, y_tr, x_va, y_va, ds_tag = _load_cifar10_tensors(device, smoke=smoke)
    N_tr = x_tr.shape[0]
    rows = []

    for seed in seeds:
        for mode_str in modes:
            seed_all(seed)
            model = _PatchViT(
                patch_size=patch_size, dim=dim, depth=depth, num_heads=num_heads, rope_kind=rope_kind
            ).to(device)
            replaced = shoehorn_svd_attention(
                model,
                mode=mode_str,
                svd_rank=min(svd_rank, dim // num_heads),
                block_size=min(block_size, dim // num_heads),
                causal=False,
                use_triton=True,
                qk_norm=True,
                zero_init_gate=zero_init_gate,
            )
            opt = _make_optimizer(model, optimizer_kind, lr=4e-3, adamw_lr=1e-3, wd=0.05)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
            params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            step_times = []
            nonfinite = 0
            gen = torch.Generator(device=device).manual_seed(seed + 1000)

            model.train()
            for st in range(steps):
                idx = torch.randint(0, N_tr, (batch_size,), generator=gen, device=device)
                xb, yb = x_tr[idx], y_tr[idx]
                if not smoke and torch.rand(1, generator=gen, device=device).item() > 0.5:
                    xb = torch.flip(xb, dims=(-1,))
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                if not torch.isfinite(loss):
                    nonfinite += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_times.append((time.perf_counter() - t0) * 1000.0)

            # Held-out evaluation
            model.eval()
            correct = 0
            val_loss_sum = 0.0
            feats_all = []
            with torch.no_grad():
                for i in range(0, x_va.shape[0], 256):
                    xv, yv = x_va[i : i + 256], y_va[i : i + 256]
                    lg, ft = model(xv, return_feat=True)
                    val_loss_sum += float(F.cross_entropy(lg, yv, reduction="sum").item())
                    correct += int((lg.argmax(dim=-1) == yv).sum().item())
                    if len(feats_all) * 256 < 1024:
                        feats_all.append(ft.cpu())
            feats_cat = torch.cat(feats_all, dim=0)
            val_acc = round(100.0 * correct / max(x_va.shape[0], 1), 2)
            val_loss = round(val_loss_sum / max(x_va.shape[0], 1), 5)
            erank = round(compute_erank(feats_cat), 2)
            self_cos = round(compute_mean_self_cos(feats_cat), 5)
            peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3) if device.type == "cuda" else 0.0
            step_ms = round(float(statistics.median(step_times[min(2, len(step_times) - 1) :])), 3) if step_times else 0.0

            arm_name = f"vit_{mode_str}_{optimizer_kind}_s{seed}"
            ckpt_info = None
            if ckpt_root is not None:
                cdir = os.path.join(ckpt_root, task_id, arm_name)
                ckpt_info = save_checkpoint_safetensors(
                    model,
                    cdir,
                    {
                        "architecture": "PatchViT_GeoFractal_Shoehorn",
                        "mode": mode_str,
                        "optimizer": optimizer_kind,
                        "seed": seed,
                        "dim": dim,
                        "depth": depth,
                        "num_heads": num_heads,
                        "steps": steps,
                        "dataset": ds_tag,
                        "val_acc": val_acc,
                        "val_loss": val_loss,
                        "erank": erank,
                    },
                )
                if hf_sync is not None and hf_sync.enabled and (not smoke):
                    ckpt_info["hf_path"] = hf_sync.upload_checkpoint_dir(cdir, task_id, arm_name)

            rows.append({
                "arm": arm_name,
                "mode": mode_str,
                "optimizer": optimizer_kind,
                "seed": seed,
                "replaced_layers": len(replaced),
                "params_m": params_m,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "erank": erank,
                "self_cos": self_cos,
                "step_ms_median": step_ms,
                "peak_vram_gb": peak_gb,
                "nonfinite_steps": nonfinite,
                "checkpoint": ckpt_info,
            })
            del model, opt, sched
            cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in rows),
        "dataset": ds_tag,
        "gpu_tier": tier,
        "device_name": dev_name,
        "rows": rows,
    }


# =============================================================================
# BATTERY 3: ROPE x SVD ATTENTION INTERACTION CRUCIBLE
# =============================================================================


class _AssociativeRecallNet(nn.Module):
    """Compact key-value associative recall benchmark network using `geofractal.Transformer` + RoPE."""

    def __init__(self, vocab_size: int, dim: int, depth: int, num_heads: int, seq_len: int, rope_kind: str):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.rope = _build_rope_variant(rope_kind, dim // num_heads, seq_len)
        cfg = TransformerConfig(
            dim=dim, num_heads=num_heads, depth=depth, ffn_mult=2.0,
            variant=TransformerVariant.PRENORM, activation=ActivationType.SWIGLU, dropout=0.0,
        )
        self.encoder = Transformer("recall_tf", cfg)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, x: Tensor) -> Tensor:
        h, _ = self.encoder(self.emb(x), rope=self.rope)
        return self.head(h[:, -1, :])


def _sample_associative_recall_batch(
    B: int, seq_len: int, num_keys: int, num_vals: int, device: torch.device, gen: torch.Generator
) -> Tuple[Tensor, Tensor]:
    """Sequence `[k_0, v_0, k_1, v_1, ..., query_k]` -> predict paired `v_i` (chance = 1/num_vals)."""
    n_pairs = (seq_len - 1) // 2
    keys = torch.randint(0, num_keys, (B, n_pairs), generator=gen, device=device)
    vals = torch.randint(num_keys, num_keys + num_vals, (B, n_pairs), generator=gen, device=device)
    # Pick a random unique query index and ensure its key appears only once
    q_idx = torch.randint(0, n_pairs, (B,), generator=gen, device=device)
    q_key = keys[torch.arange(B, device=device), q_idx]
    target = vals[torch.arange(B, device=device), q_idx]
    # Guarantee no duplicate key collision with q_key
    coll = keys == q_key[:, None]
    coll[torch.arange(B, device=device), q_idx] = False
    keys = torch.where(coll, (keys + 1) % num_keys, keys)
    seq = torch.empty((B, 2 * n_pairs + 1), device=device, dtype=torch.long)
    seq[:, 0:-1:2] = keys
    seq[:, 1:-1:2] = vals
    seq[:, -1] = q_key
    return seq, target


def run_b3_rope_x_svd_crucible(
    *,
    smoke: bool = False,
    steps: int = 500,
    seq_len: int = 129,
    rope_kinds: Sequence[str] = ("rope", "scaled_ntk", "beatrix", "cantor", "sinusoidal", "none"),
    modes: Sequence[str] = ("softmax_qknorm", "spectral_basis", "polar_spectral", "hybrid_svd_softmax"),
    seed: int = 42,
    ckpt_root: Optional[str] = None,
    hf_sync: Optional[SVDAttentionHFSync] = None,
    task_id: str = "b3_rope_x_svd_crucible",
) -> Dict[str, Any]:
    """Direct RoPE x SVD Attention interaction matrix on Associative Recall."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        steps = 10
        seq_len = 33
        rope_kinds = ("rope", "beatrix", "none")
        modes = ("softmax_qknorm", "polar_spectral", "hybrid_svd_softmax")

    num_keys, num_vals = 32, 32
    vocab = num_keys + num_vals
    dim, depth, heads = (64, 2, 4) if smoke else (128, 3, 4)
    B = 32 if smoke else 64
    rows = []

    for rk in rope_kinds:
        for mode_str in modes:
            seed_all(seed)
            model = _AssociativeRecallNet(vocab, dim, depth, heads, seq_len, rk).to(device)
            shoehorn_svd_attention(
                model, mode=mode_str, svd_rank=min(16, dim // heads), block_size=min(16, dim // heads), causal=False
            )
            opt = _make_optimizer(model, "normuon", lr=4e-3, adamw_lr=1.5e-3, wd=0.01)
            gen_tr = torch.Generator(device=device).manual_seed(seed + 10)
            gen_va = torch.Generator(device=device).manual_seed(seed + 9999)
            nonfinite = 0
            step_times = []

            model.train()
            for _ in range(steps):
                xs, yt = _sample_associative_recall_batch(B, seq_len, num_keys, num_vals, device, gen_tr)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xs), yt)
                if not torch.isfinite(loss):
                    nonfinite += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_times.append((time.perf_counter() - t0) * 1000.0)

            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for _ in range(4 if smoke else 16):
                    xv, yv = _sample_associative_recall_batch(B, seq_len, num_keys, num_vals, device, gen_va)
                    correct += int((model(xv).argmax(dim=-1) == yv).sum().item())
                    total += B
            acc = round(100.0 * correct / max(total, 1), 2)
            rows.append({
                "rope": rk,
                "mode": mode_str,
                "seq_len": seq_len,
                "recall_acc": acc,
                "chance_acc": round(100.0 / num_vals, 2),
                "step_ms_median": round(float(statistics.median(step_times)), 3) if step_times else 0.0,
                "nonfinite_steps": nonfinite,
            })
            del model, opt
            cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in rows),
        "gpu_tier": tier,
        "device_name": dev_name,
        "rows": rows,
    }


# =============================================================================
# BATTERY 4: KNOWN-GOOD SYSTEM SHOEHORNS (BYTELM, COLLECTIVE, UNET2D, CROSS-ATTN)
# =============================================================================


def run_b4_known_good_system_shoehorns(
    *,
    smoke: bool = False,
    lm_steps: int = 600,
    collective_steps: int = 600,
    unet_steps: int = 600,
    cross_steps: int = 400,
    seed: int = 42,
    ckpt_root: Optional[str] = None,
    hf_sync: Optional[SVDAttentionHFSync] = None,
    task_id: str = "b4_known_good_system_shoehorns",
) -> Dict[str, Any]:
    """Shoehorn SVDAttentionComponent into 4 distinct known-good systems."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        lm_steps = 8
        collective_steps = 8
        unet_steps = 8
        cross_steps = 8

    # ---- 4a: Strictly Causal ByteLM (WikiText-103 bytes) ----
    tr_b, va_b, lm_tag = _load_wikitext_bytes(smoke=smoke)
    S_lm = 64 if smoke else 256
    B_lm = 8 if smoke else 32
    dim_lm, depth_lm, heads_lm = (64, 2, 4) if smoke else (256, 6, 8)
    lm_modes = ("softmax_qknorm", "polar_spectral", "spectral_basis", "procrustes_cross", "hybrid_svd_softmax")
    if smoke:
        lm_modes = ("softmax_qknorm", "polar_spectral", "spectral_basis")
    lm_rows = []
    for mode_str in lm_modes:
        seed_all(seed)
        model = _CausalByteLM(256, dim_lm, depth_lm, heads_lm, S_lm, rope_kind="rope").to(device)
        shoehorn_svd_attention(
            model,
            mode=mode_str,
            svd_rank=min(16, dim_lm // heads_lm),
            block_size=min(16, dim_lm // heads_lm),
            causal=True,
            causal_chunk_size=32 if smoke else 64,
        )
        opt = _make_optimizer(model, "normuon", lr=3e-3, adamw_lr=8e-4, wd=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(lm_steps, 1))
        gen = torch.Generator().manual_seed(seed + 101)
        max_start = tr_b.numel() - S_lm - 1
        nonfinite = 0
        times = []
        model.train()
        for _ in range(lm_steps):
            starts = torch.randint(0, max_start, (B_lm,), generator=gen)
            batch = torch.stack([tr_b[s : s + S_lm + 1] for s in starts]).long().to(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)

        model.eval()
        va_losses = []
        feats = []
        with torch.no_grad():
            n_val_batches = 4 if smoke else 16
            v_starts = torch.linspace(0, max(1, va_b.numel() - S_lm - 1), n_val_batches * B_lm).long()
            for bi in range(n_val_batches):
                bs = v_starts[bi * B_lm : (bi + 1) * B_lm]
                vb = torch.stack([va_b[s : s + S_lm + 1] for s in bs]).long().to(device)
                lg, h = model(vb[:, :-1], return_feat=True)
                va_losses.append(float(F.cross_entropy(lg.reshape(-1, 256), vb[:, 1:].reshape(-1)).item()))
                if bi == 0:
                    feats.append(h.reshape(-1, h.shape[-1]).cpu())
        val_bpb = round(sum(va_losses) / len(va_losses) / math.log(2.0), 5)
        erank = round(compute_erank(feats[0]), 2)
        arm = f"bytelm_{mode_str}_s{seed}"
        ckpt_info = None
        if ckpt_root is not None:
            cdir = os.path.join(ckpt_root, task_id, arm)
            ckpt_info = save_checkpoint_safetensors(model, cdir, {"track": "bytelm", "mode": mode_str, "val_bpb": val_bpb, "erank": erank})
            if hf_sync is not None and hf_sync.enabled and (not smoke):
                ckpt_info["hf_path"] = hf_sync.upload_checkpoint_dir(cdir, task_id, arm)
        lm_rows.append({
            "arm": arm, "mode": mode_str, "dataset": lm_tag, "val_bpb": val_bpb, "erank": erank,
            "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
            "nonfinite_steps": nonfinite, "checkpoint": ckpt_info,
        })
        del model, opt, sched
        cleanup_gpu()

    # ---- 4b: Multi-Tower GeoFractal Collective + WalkerFusion('shiva') (CIFAR-10) ----
    x_tr, y_tr, x_va, y_va, ds_tag = _load_cifar10_tensors(device, smoke=smoke)
    B_c = 32 if smoke else 128
    coll_modes = ("softmax_qknorm", "polar_spectral", "spectral_basis", "hybrid_svd_softmax")
    if smoke:
        coll_modes = ("softmax_qknorm", "polar_spectral")
    collective_rows = []
    for mode_str in coll_modes:
        seed_all(seed)
        model = _MultiTowerWalkerCollective(
            dim=64 if smoke else 192, depth=2 if smoke else 3, num_heads=4 if smoke else 6
        ).to(device)
        rep = shoehorn_svd_attention(model, mode=mode_str, svd_rank=16, block_size=16, causal=False)
        opt = _make_optimizer(model, "normuon", lr=4e-3, adamw_lr=1e-3, wd=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(collective_steps, 1))
        gen = torch.Generator(device=device).manual_seed(seed + 202)
        nonfinite = 0
        times = []
        model.train()
        for _ in range(collective_steps):
            idx = torch.randint(0, x_tr.shape[0], (B_c,), generator=gen, device=device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)
        model.eval()
        correct, feats = 0, []
        with torch.no_grad():
            for i in range(0, x_va.shape[0], 256):
                lg, ft = model(x_va[i : i + 256], return_feat=True)
                correct += int((lg.argmax(dim=-1) == y_va[i : i + 256]).sum().item())
                if len(feats) < 4:
                    feats.append(ft.cpu())
        val_acc = round(100.0 * correct / max(x_va.shape[0], 1), 2)
        erank = round(compute_erank(torch.cat(feats, dim=0)), 2)
        arm = f"walker_collective_{mode_str}_s{seed}"
        ckpt_info = None
        if ckpt_root is not None:
            cdir = os.path.join(ckpt_root, task_id, arm)
            ckpt_info = save_checkpoint_safetensors(model, cdir, {"track": "walker_collective", "mode": mode_str, "val_acc": val_acc, "erank": erank})
            if hf_sync is not None and hf_sync.enabled and (not smoke):
                ckpt_info["hf_path"] = hf_sync.upload_checkpoint_dir(cdir, task_id, arm)
        collective_rows.append({
            "arm": arm, "mode": mode_str, "replaced_layers": len(rep), "val_acc": val_acc, "erank": erank,
            "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
            "nonfinite_steps": nonfinite, "checkpoint": ckpt_info,
        })
        del model, opt, sched
        cleanup_gpu()

    # ---- 4c: Diffusion UNet2D Middle-Attention Shoehorn (CIFAR-10 Denoising sigma=0.50) ----
    unet_modes = ("softmax_qknorm", "chordal_qknorm", "polar_spectral", "spectral_basis", "procrustes_cross", "hybrid_svd_softmax")
    if smoke:
        unet_modes = ("softmax_qknorm", "polar_spectral")
    unet_rows = []
    for mode_str in unet_modes:
        seed_all(seed)
        model = _CompactDiffusionUNet2D(
            base_ch=32 if smoke else 64, attn_dim=64 if smoke else 256, num_heads=4 if smoke else 8, attn_depth=2
        ).to(device)
        rep = shoehorn_svd_attention(model, mode=mode_str, svd_rank=16, block_size=16, causal=False)
        opt = _make_optimizer(model, "normuon", lr=3e-3, adamw_lr=1e-3, wd=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(unet_steps, 1))
        gen = torch.Generator(device=device).manual_seed(seed + 303)
        nonfinite = 0
        times = []
        model.train()
        for _ in range(unet_steps):
            idx = torch.randint(0, x_tr.shape[0], (B_c,), generator=gen, device=device)
            clean = x_tr[idx]
            noisy = clean + 0.50 * torch.randn(clean.shape, generator=gen, device=device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(noisy), clean)
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)
        model.eval()
        gen_va = torch.Generator(device=device).manual_seed(seed + 909)
        mse_sum, n_val, mids = 0.0, 0, []
        with torch.no_grad():
            for i in range(0, min(x_va.shape[0], 2048), 256):
                clean = x_va[i : i + 256]
                noisy = clean + 0.50 * torch.randn(clean.shape, generator=gen_va, device=device)
                pred, mid = model(noisy, return_mid=True)
                mse_sum += float(F.mse_loss(pred, clean, reduction="sum").item())
                n_val += clean.numel()
                mids.append(mid.cpu())
        val_mse = mse_sum / max(n_val, 1)
        val_psnr = round(10.0 * math.log10(4.0 / max(val_mse, 1e-12)), 3)  # range [-1, 1] -> peak=2 -> 2^2=4
        erank = round(compute_erank(torch.cat(mids, dim=0)), 2)
        arm = f"unet2d_{mode_str}_s{seed}"
        ckpt_info = None
        if ckpt_root is not None:
            cdir = os.path.join(ckpt_root, task_id, arm)
            ckpt_info = save_checkpoint_safetensors(model, cdir, {"track": "unet2d", "mode": mode_str, "val_psnr_db": val_psnr, "val_mse": round(val_mse, 6)})
            if hf_sync is not None and hf_sync.enabled and (not smoke):
                ckpt_info["hf_path"] = hf_sync.upload_checkpoint_dir(cdir, task_id, arm)
        unet_rows.append({
            "arm": arm, "mode": mode_str, "replaced_layers": len(rep), "val_psnr_db": val_psnr,
            "val_mse": round(val_mse, 6), "mid_erank": erank,
            "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
            "nonfinite_steps": nonfinite, "checkpoint": ckpt_info,
        })
        del model, opt, sched
        cleanup_gpu()

    # ---- 4d: Cross-Attention Frame Alignment (Rotated Conditioning Stream) ----
    cross_modes = ("softmax_qknorm", "procrustes_cross", "spectral_basis", "hybrid_svd_softmax")
    if smoke:
        cross_modes = ("softmax_qknorm", "procrustes_cross")
    cross_rows = []
    D_x = 64 if smoke else 128
    H_x = 4
    Nq_x, Nk_x = (16, 24) if smoke else (32, 48)
    for mode_str in cross_modes:
        seed_all(seed)
        attn = create_svd_attention(
            f"xattn_{mode_str}", dim=D_x, num_heads=H_x, mode=mode_str, svd_rank=16, block_size=16, causal=False, tuple_output=False
        ).to(device)
        opt = _make_optimizer(attn, "normuon", lr=5e-3, adamw_lr=2e-3, wd=0.0)
        gen = torch.Generator(device=device).manual_seed(seed + 404)
        nonfinite = 0
        times = []
        attn.train()
        for _ in range(cross_steps):
            # Per-batch random orthogonal frame rotation on context stream: target = unrotated matched values
            B_x = 16 if smoke else 64
            base_tokens = torch.randn((B_x, Nk_x, D_x), generator=gen, device=device)
            # Queries match top-Nq tokens with mild noise
            perm = torch.randint(0, Nk_x, (B_x, Nq_x), generator=gen, device=device)
            q_stream = torch.gather(base_tokens, 1, perm.unsqueeze(-1).expand(-1, -1, D_x)) + 0.1 * torch.randn((B_x, Nq_x, D_x), generator=gen, device=device)
            # Rotate context stream per-sample with a random block-orthogonal rotation R_batch!
            R_raw = torch.randn((B_x, D_x // 16, 16, 16), generator=gen, device=device)
            R_blk, _ = torch.linalg.qr(R_raw)
            ctx_rot = torch.matmul(base_tokens.view(B_x, Nk_x, D_x // 16, 16).transpose(1, 2), R_blk).transpose(1, 2).reshape(B_x, Nk_x, D_x)
            target = torch.gather(base_tokens, 1, perm.unsqueeze(-1).expand(-1, -1, D_x))
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            pred = attn(q_stream, context=ctx_rot)
            loss = F.mse_loss(pred, target)
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)

        attn.eval()
        val_mses = []
        with torch.no_grad():
            for _ in range(8):
                B_x = 16 if smoke else 64
                base_tokens = torch.randn((B_x, Nk_x, D_x), generator=gen, device=device)
                perm = torch.randint(0, Nk_x, (B_x, Nq_x), generator=gen, device=device)
                q_stream = torch.gather(base_tokens, 1, perm.unsqueeze(-1).expand(-1, -1, D_x)) + 0.1 * torch.randn((B_x, Nq_x, D_x), generator=gen, device=device)
                R_raw = torch.randn((B_x, D_x // 16, 16, 16), generator=gen, device=device)
                R_blk, _ = torch.linalg.qr(R_raw)
                ctx_rot = torch.matmul(base_tokens.view(B_x, Nk_x, D_x // 16, 16).transpose(1, 2), R_blk).transpose(1, 2).reshape(B_x, Nk_x, D_x)
                target = torch.gather(base_tokens, 1, perm.unsqueeze(-1).expand(-1, -1, D_x))
                val_mses.append(float(F.mse_loss(attn(q_stream, context=ctx_rot), target).item()))
        cross_rows.append({
            "mode": mode_str,
            "val_mse_rotated_frame": round(sum(val_mses) / len(val_mses), 5),
            "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
            "nonfinite_steps": nonfinite,
        })
        del attn, opt
        cleanup_gpu()

    return {
        "passed": (
            all(r["nonfinite_steps"] == 0 for r in lm_rows)
            and all(r["nonfinite_steps"] == 0 for r in collective_rows)
            and all(r["nonfinite_steps"] == 0 for r in unet_rows)
            and all(r["nonfinite_steps"] == 0 for r in cross_rows)
        ),
        "gpu_tier": tier,
        "device_name": dev_name,
        "bytelm_rows": lm_rows,
        "walker_collective_rows": collective_rows,
        "unet2d_rows": unet_rows,
        "cross_frame_rows": cross_rows,
    }


# =============================================================================
# WAVE 2: EXACT R=32 LONG-CONTEXT SCALING, MQAR CRUCIBLE, POLAR-CHORDAL & PROCRUSTES
# =============================================================================


def run_w2_long_context_r32_scaling(
    *,
    smoke: bool = False,
    use_triton: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare single-launch exact `r=32` Triton `spectral_basis` vs `r=16` sketch, `softmax_qknorm`,
    `polar_spectral`, and `polar_chordal` across `S = 64..16384` (adaptive batch for VRAM safety).
    """
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, vram_gb = detect_gpu_tier()

    if smoke:
        configs = [(64, 2), (128, 2)]
        D_t, H_t = 128, 4  # head_dim = 32
    elif vram_gb >= 60.0:
        configs = [
            (64, 8), (128, 8), (256, 8), (512, 8), (1024, 8),
            (2048, 8), (4096, 8), (8192, 4), (16384, 2),
        ]
        D_t, H_t = 256, 8  # head_dim = 32 (exact Triton N=32 sweet spot!)
    elif vram_gb >= 35.0:
        configs = [
            (64, 8), (128, 8), (256, 8), (512, 8), (1024, 8),
            (2048, 8), (4096, 4), (8192, 2),
        ]
        D_t, H_t = 256, 8
    else:
        configs = [(64, 4), (128, 4), (256, 4), (512, 4), (1024, 4), (2048, 2)]
        D_t, H_t = 256, 8

    arms = [
        ("softmax_qknorm", SVDAttentionMode.SOFTMAX_QKNORM, 32, 16),
        ("chordal_qknorm", SVDAttentionMode.CHORDAL_QKNORM, 32, 16),
        ("polar_spectral_b16", SVDAttentionMode.POLAR_SPECTRAL, 32, 16),
        ("polar_chordal_b16", SVDAttentionMode.POLAR_CHORDAL, 32, 16),
        ("spectral_basis_r16_sketch", SVDAttentionMode.SPECTRAL_BASIS, 16, 16),
        ("spectral_basis_r32_exact", SVDAttentionMode.SPECTRAL_BASIS, 32, 32),
        ("spectral_chordal_r32_exact", SVDAttentionMode.SPECTRAL_CHORDAL, 32, 32),
        ("hybrid_svd_r32_exact", SVDAttentionMode.HYBRID_SVD_SOFTMAX, 32, 32),
    ]

    rows = []
    for S_len, B_t in configs:
        row: Dict[str, Any] = {"seq_len": S_len, "batch": B_t, "dim": D_t, "heads": H_t, "head_dim": D_t // H_t}
        for arm_name, mode, rank, blk in arms:
            try:
                mod = create_svd_attention(
                    f"lc_{arm_name}",
                    dim=D_t,
                    num_heads=H_t,
                    mode=mode,
                    svd_rank=min(rank, D_t // H_t),
                    block_size=min(blk, D_t // H_t),
                    use_triton=use_triton,
                    tuple_output=False,
                ).to(device)
                xt = torch.randn((B_t, S_len, D_t), device=device, dtype=torch.float32)

                def _step():
                    mod.zero_grad(set_to_none=True)
                    xi = xt.detach().requires_grad_(True)
                    y = mod(xi)
                    y.pow(2).mean().backward()

                ms, peak_gb = _time_fn_ms(_step, device, warmup=2 if smoke else 3, iters=3 if smoke else 8)
                row[f"{arm_name}_fb_ms"] = ms
                row[f"{arm_name}_vram_gb"] = peak_gb
                del mod, xt
            except torch.cuda.OutOfMemoryError:
                row[f"{arm_name}_fb_ms"] = None
                row[f"{arm_name}_vram_gb"] = "OOM"
            cleanup_gpu()

        base_ms = row.get("softmax_qknorm_fb_ms")
        r32_ms = row.get("spectral_basis_r32_exact_fb_ms")
        r16_ms = row.get("spectral_basis_r16_sketch_fb_ms")
        if base_ms and r32_ms:
            row["speedup_r32_vs_softmax"] = round(base_ms / r32_ms, 3)
        if base_ms and r16_ms:
            row["speedup_r16_vs_softmax"] = round(base_ms / r16_ms, 3)
        rows.append(row)

    return {
        "passed": len(rows) > 0,
        "gpu_tier": tier,
        "device_name": dev_name,
        "vram_gb": vram_gb,
        "has_triton_svd": _HAS_TRITON_SVD,
        "seq_scaling_rows": rows,
    }


class _MQARNet(nn.Module):
    """Multi-Query Associative Recall network: 24-32 simultaneous queries per sequence for sharp grokking."""

    def __init__(self, vocab_size: int, dim: int, depth: int, num_heads: int, seq_len: int, rope_kind: str):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.rope = _build_rope_variant(rope_kind, dim // num_heads, seq_len)
        cfg = TransformerConfig(
            dim=dim,
            num_heads=num_heads,
            depth=depth,
            ffn_mult=2.5,
            variant=TransformerVariant.PRENORM,
            activation=ActivationType.SWIGLU,
            dropout=0.0,
        )
        self.encoder = Transformer("mqar_tf", cfg)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, x: Tensor, n_queries: int) -> Tensor:
        h, _ = self.encoder(self.emb(x), rope=self.rope)
        return self.head(h[:, -n_queries:, :])


def _sample_mqar_batch(
    B: int, n_pairs: int, num_keys: int, num_vals: int, device: torch.device, gen: torch.Generator
) -> Tuple[Tensor, Tensor]:
    """Build `[k_0, v_0, ..., k_{M-1}, v_{M-1}, q_0, ..., q_{M-1}]` with M unique keys & M queries.

    Each query `q_j` is a random permutation of the context keys; targets are their exact paired values.
    Gives `M` supervised induction targets per sequence (`24x-32x` denser gradient than single-query recall).
    """
    # Unique keys per sample via argsort of random scores (fast on GPU & CPU!)
    scores_k = torch.rand((B, num_keys), generator=gen, device=device)
    keys = scores_k.argsort(dim=-1)[:, :n_pairs]  # (B, M), strictly unique per row!
    vals = torch.randint(num_keys, num_keys + num_vals, (B, n_pairs), generator=gen, device=device)

    # Query permutation of the M context pairs
    scores_q = torch.rand((B, n_pairs), generator=gen, device=device)
    perm = scores_q.argsort(dim=-1)
    q_keys = torch.gather(keys, 1, perm)
    targets = torch.gather(vals, 1, perm)

    seq = torch.empty((B, 3 * n_pairs), device=device, dtype=torch.long)
    seq[:, 0 : 2 * n_pairs : 2] = keys
    seq[:, 1 : 2 * n_pairs : 2] = vals
    seq[:, 2 * n_pairs :] = q_keys
    return seq, targets


def run_w2_mqar_rope_x_svd_crucible(
    *,
    smoke: bool = False,
    steps: int = 600,
    n_pairs: int = 24,
    rope_kinds: Sequence[str] = ("rope", "scaled_ntk", "beatrix", "cantor", "sinusoidal", "none"),
    modes: Sequence[str] = ("softmax_qknorm", "chordal_qknorm", "polar_chordal", "polar_spectral", "spectral_basis"),
    seed: int = 42,
) -> Dict[str, Any]:
    """High-signal Multi-Query Associative Recall (MQAR) RoPE x SVD Attention crucible."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        steps = 8
        n_pairs = 8
        rope_kinds = ("rope", "beatrix", "none")
        modes = ("softmax_qknorm", "polar_chordal", "spectral_basis")

    num_keys = max(64, n_pairs * 2)
    num_vals = 32
    vocab = num_keys + num_vals
    seq_len = 3 * n_pairs
    dim, depth, heads = (64, 2, 4) if smoke else (128, 3, 4)  # head_dim = 32 -> exact Triton r=32!
    B = 32 if smoke else 64
    rows = []

    for rk in rope_kinds:
        for mode_str in modes:
            seed_all(seed)
            model = _MQARNet(vocab, dim, depth, heads, seq_len, rk).to(device)
            shoehorn_svd_attention(
                model,
                mode=mode_str,
                svd_rank=min(32, dim // heads),
                block_size=min(16, dim // heads),
                causal=False,
            )
            opt = _make_optimizer(model, "normuon", lr=4e-3, adamw_lr=2e-3, wd=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
            gen_tr = torch.Generator(device=device).manual_seed(seed + 17)
            gen_va = torch.Generator(device=device).manual_seed(seed + 8888)
            nonfinite = 0
            step_times = []

            model.train()
            for _ in range(steps):
                xs, yt = _sample_mqar_batch(B, n_pairs, num_keys, num_vals, device, gen_tr)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                logits = model(xs, n_pairs)
                loss = F.cross_entropy(logits.reshape(-1, vocab), yt.reshape(-1))
                if not torch.isfinite(loss):
                    nonfinite += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_times.append((time.perf_counter() - t0) * 1000.0)

            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for _ in range(4 if smoke else 16):
                    xv, yv = _sample_mqar_batch(B, n_pairs, num_keys, num_vals, device, gen_va)
                    pred = model(xv, n_pairs).argmax(dim=-1)
                    correct += int((pred == yv).sum().item())
                    total += yv.numel()
            acc = round(100.0 * correct / max(total, 1), 2)
            rows.append({
                "rope": rk,
                "mode": mode_str,
                "n_pairs": n_pairs,
                "seq_len": seq_len,
                "mqar_acc": acc,
                "chance_acc": round(100.0 / num_vals, 2),
                "step_ms_median": round(float(statistics.median(step_times)), 3) if step_times else 0.0,
                "nonfinite_steps": nonfinite,
            })
            del model, opt, sched
            cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in rows),
        "gpu_tier": tier,
        "device_name": dev_name,
        "rows": rows,
    }


def run_w2_bytelm_and_walker_shoehorns(
    *,
    smoke: bool = False,
    lm_steps: int = 1000,
    collective_steps: int = 800,
    seed: int = 42,
    ckpt_root: Optional[str] = None,
    hf_sync: Optional[SVDAttentionHFSync] = None,
    task_id: str = "w2_bytelm_and_walker_shoehorns",
) -> Dict[str, Any]:
    """Wave 2 shoehorn head-to-head on Causal ByteLM (WikiText-103) and 3-Tower Walker Collective (CIFAR-10)
    evaluating `polar_chordal`, `chordal_qknorm`, `polar_spectral`, and fixed sign-invariant exact `r=32` SVD.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        lm_steps = 8
        collective_steps = 8

    modes = (
        ("softmax_qknorm", "polar_chordal", "spectral_basis")
        if smoke
        else ("softmax_qknorm", "chordal_qknorm", "polar_chordal", "polar_spectral", "spectral_basis", "hybrid_svd_softmax")
    )

    # 1. Strictly Causal ByteLM on WikiText-103
    tr_b, va_b, lm_tag = _load_wikitext_bytes(smoke=smoke)
    S_lm = 64 if smoke else 256
    B_lm = 8 if smoke else 32
    dim_lm, depth_lm, heads_lm = (64, 2, 4) if smoke else (256, 6, 8)
    lm_rows = []
    for mode_str in modes:
        seed_all(seed)
        model = _CausalByteLM(256, dim_lm, depth_lm, heads_lm, S_lm, rope_kind="rope").to(device)
        shoehorn_svd_attention(
            model,
            mode=mode_str,
            svd_rank=min(32, dim_lm // heads_lm),
            block_size=min(16, dim_lm // heads_lm),
            causal=True,
            causal_chunk_size=32 if smoke else 64,
        )
        opt = _make_optimizer(model, "normuon", lr=3e-3, adamw_lr=8e-4, wd=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(lm_steps, 1))
        gen = torch.Generator().manual_seed(seed + 501)
        max_start = tr_b.numel() - S_lm - 1
        nonfinite, times = 0, []
        model.train()
        for _ in range(lm_steps):
            starts = torch.randint(0, max_start, (B_lm,), generator=gen)
            batch = torch.stack([tr_b[s : s + S_lm + 1] for s in starts]).long().to(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch[:, :-1]).reshape(-1, 256), batch[:, 1:].reshape(-1))
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)

        model.eval()
        va_losses, feats = [], []
        with torch.no_grad():
            n_vb = 4 if smoke else 16
            v_starts = torch.linspace(0, max(1, va_b.numel() - S_lm - 1), n_vb * B_lm).long()
            for bi in range(n_vb):
                bs = v_starts[bi * B_lm : (bi + 1) * B_lm]
                vb = torch.stack([va_b[s : s + S_lm + 1] for s in bs]).long().to(device)
                lg, h = model(vb[:, :-1], return_feat=True)
                va_losses.append(float(F.cross_entropy(lg.reshape(-1, 256), vb[:, 1:].reshape(-1)).item()))
                if bi == 0:
                    feats.append(h.reshape(-1, h.shape[-1]).cpu())
        val_bpb = round(sum(va_losses) / len(va_losses) / math.log(2.0), 5)
        erank = round(compute_erank(feats[0]), 2)
        arm = f"w2_bytelm_{mode_str}_s{seed}"
        ckpt_info = None
        if ckpt_root is not None:
            cdir = os.path.join(ckpt_root, task_id, arm)
            ckpt_info = save_checkpoint_safetensors(model, cdir, {"track": "w2_bytelm", "mode": mode_str, "val_bpb": val_bpb, "erank": erank, "steps": lm_steps})
            if hf_sync is not None and hf_sync.enabled and (not smoke):
                ckpt_info["hf_path"] = hf_sync.upload_checkpoint_dir(cdir, task_id, arm)
        lm_rows.append({
            "arm": arm, "mode": mode_str, "dataset": lm_tag, "val_bpb": val_bpb, "erank": erank,
            "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
            "nonfinite_steps": nonfinite, "checkpoint": ckpt_info,
        })
        del model, opt, sched
        cleanup_gpu()

    # 2. 3-Tower GeoFractal Collective + WalkerFusion('shiva') on CIFAR-10
    x_tr, y_tr, x_va, y_va, ds_tag = _load_cifar10_tensors(device, smoke=smoke)
    B_c = 32 if smoke else 128
    collective_rows = []
    for mode_str in modes:
        seed_all(seed)
        dim_c, depth_c, heads_c = (64, 2, 4) if smoke else (192, 3, 6)  # head_dim = 32!
        model = _MultiTowerWalkerCollective(dim=dim_c, depth=depth_c, num_heads=heads_c).to(device)
        rep = shoehorn_svd_attention(
            model, mode=mode_str, svd_rank=min(32, dim_c // heads_c), block_size=min(16, dim_c // heads_c), causal=False
        )
        opt = _make_optimizer(model, "normuon", lr=4e-3, adamw_lr=1e-3, wd=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(collective_steps, 1))
        gen = torch.Generator(device=device).manual_seed(seed + 602)
        nonfinite, times = 0, []
        model.train()
        for _ in range(collective_steps):
            idx = torch.randint(0, x_tr.shape[0], (B_c,), generator=gen, device=device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)
        model.eval()
        correct, feats = 0, []
        with torch.no_grad():
            for i in range(0, x_va.shape[0], 256):
                lg, ft = model(x_va[i : i + 256], return_feat=True)
                correct += int((lg.argmax(dim=-1) == y_va[i : i + 256]).sum().item())
                if len(feats) < 4:
                    feats.append(ft.cpu())
        val_acc = round(100.0 * correct / max(x_va.shape[0], 1), 2)
        erank = round(compute_erank(torch.cat(feats, dim=0)), 2)
        arm = f"w2_walker_{mode_str}_s{seed}"
        ckpt_info = None
        if ckpt_root is not None:
            cdir = os.path.join(ckpt_root, task_id, arm)
            ckpt_info = save_checkpoint_safetensors(model, cdir, {"track": "w2_walker", "mode": mode_str, "val_acc": val_acc, "erank": erank, "steps": collective_steps})
            if hf_sync is not None and hf_sync.enabled and (not smoke):
                ckpt_info["hf_path"] = hf_sync.upload_checkpoint_dir(cdir, task_id, arm)
        collective_rows.append({
            "arm": arm, "mode": mode_str, "replaced_layers": len(rep), "val_acc": val_acc, "erank": erank,
            "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
            "nonfinite_steps": nonfinite, "checkpoint": ckpt_info,
        })
        del model, opt, sched
        cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in lm_rows) and all(r["nonfinite_steps"] == 0 for r in collective_rows),
        "gpu_tier": tier,
        "device_name": dev_name,
        "bytelm_rows": lm_rows,
        "walker_collective_rows": collective_rows,
    }


def run_w2_procrustes_anchored_frame_alignment(
    *,
    smoke: bool = False,
    steps: int = 400,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cross-attention frame alignment with per-sample random `O(16)` rotations and `A=16` shared anchors.

    Evaluates whether anchored `procrustes_cross` recovers unknown per-sample frame rotations before SDPA
    on unseen query tokens, where static linear `softmax_qknorm` hits an information-theoretic wall.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        steps = 8

    D, H, Hd = 64, 4, 16
    A_tok = 16
    N_cand = 24 if smoke else 32
    B = 16 if smoke else 64

    def _make_batch(gen: torch.Generator):
        # Shared unrotated anchors (B, A, D) + candidate bank (B, N_cand, D)
        anchors = torch.randn((B, A_tok, D), generator=gen, device=device)
        cands = torch.randn((B, N_cand, D), generator=gen, device=device)
        # Queries select random candidates with light noise
        perm = torch.randint(0, N_cand, (B, N_cand), generator=gen, device=device)
        q_unseen = torch.gather(cands, 1, perm.unsqueeze(-1).expand(-1, -1, D)) + 0.1 * torch.randn((B, N_cand, D), generator=gen, device=device)
        q_stream = torch.cat((anchors, q_unseen), dim=1)  # (B, A + N_cand, D)
        target = torch.gather(cands, 1, perm.unsqueeze(-1).expand(-1, -1, D))  # (B, N_cand, D)

        # Rotate context stream [anchors, cands] by an independent random per-sample, per-head O(16) matrix!
        R_raw = torch.randn((B, H, Hd, Hd), generator=gen, device=device)
        R_orth, _ = torch.linalg.qr(R_raw)
        ctx_raw = torch.cat((anchors, cands), dim=1)  # (B, A + N_cand, D)
        ctx_rot = torch.matmul(ctx_raw.view(B, A_tok + N_cand, H, Hd).transpose(1, 2), R_orth).transpose(1, 2).reshape(B, A_tok + N_cand, D)
        return q_stream, ctx_rot, target

    arm_specs = [
        ("softmax_qknorm", SVDAttentionMode.SOFTMAX_QKNORM, 0, False),
        ("polar_chordal", SVDAttentionMode.POLAR_CHORDAL, 0, False),
        ("procrustes_anchored_id_init", SVDAttentionMode.PROCRUSTES_CROSS, A_tok, True),
        ("procrustes_anchored_learned", SVDAttentionMode.PROCRUSTES_CROSS, A_tok, False),
    ]
    rows = []
    for arm_name, mode, n_anc, id_init in arm_specs:
        seed_all(seed)
        attn = create_svd_attention(
            f"anc_{arm_name}",
            dim=D,
            num_heads=H,
            mode=mode,
            svd_rank=Hd,
            block_size=Hd,
            causal=False,
            procrustes_anchor_tokens=n_anc,
            tuple_output=False,
        ).to(device)
        if id_init:
            with torch.no_grad():
                eye = torch.eye(D, device=device)
                attn.q_proj.weight.copy_(eye)
                attn.k_proj.weight.copy_(eye)
                attn.v_proj.weight.copy_(eye)
                attn.out_proj.weight.copy_(eye)
                if attn.out_proj.bias is not None:
                    attn.out_proj.bias.zero_()

        opt = torch.optim.AdamW(attn.parameters(), lr=2e-3, weight_decay=0.0)
        gen_tr = torch.Generator(device=device).manual_seed(seed + 707)
        gen_va = torch.Generator(device=device).manual_seed(seed + 9099)
        nonfinite, times = 0, []

        # Measure zero-shot (step 0) MSE first
        attn.eval()
        with torch.no_grad():
            qs0, cr0, tg0 = _make_batch(gen_va)
            p0 = attn(qs0, context=cr0)[:, A_tok:, :]
            zs_mse = round(float(F.mse_loss(p0, tg0).item()), 5)

        attn.train()
        for _ in range(steps):
            qs, cr, tg = _make_batch(gen_tr)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            pred = attn(qs, context=cr)[:, A_tok:, :]
            loss = F.mse_loss(pred, tg)
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(attn.parameters(), 1.0)
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)

        attn.eval()
        va_mses = []
        with torch.no_grad():
            for _ in range(8):
                qs, cr, tg = _make_batch(gen_va)
                pred = attn(qs, context=cr)[:, A_tok:, :]
                va_mses.append(float(F.mse_loss(pred, tg).item()))
        rows.append({
            "arm": arm_name,
            "mode": mode.value,
            "anchor_tokens": n_anc,
            "zeroshot_mse": zs_mse,
            "val_mse_unseen_queries": round(sum(va_mses) / len(va_mses), 5),
            "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
            "nonfinite_steps": nonfinite,
        })
        del attn, opt
        cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in rows),
        "gpu_tier": tier,
        "device_name": dev_name,
        "rows": rows,
    }


# =============================================================================
# WAVE 3: CAUSAL MQAR (VERIFIED GROKKING) & REAL CIFAR-10 ROPE x SVD CRUCIBLES
# =============================================================================


def run_w3_causal_mqar_rope_x_svd(
    *,
    smoke: bool = False,
    steps: int = 700,
    n_pairs: int = 16,
    rope_kinds: Sequence[str] = ("rope", "scaled_ntk", "beatrix", "cantor", "sinusoidal", "none"),
    modes: Sequence[str] = (
        "softmax_qknorm",
        "chordal_qknorm",
        "polar_chordal",
        "polar_spectral",
        "spectral_basis",
        "spectral_chordal",
    ),
    seed: int = 42,
) -> Dict[str, Any]:
    """Strictly causal Multi-Query Associative Recall (`causal=True`, `AdamW`) across RoPE x SVD modes.

    Unlike bidirectional MQAR (where value tokens attend symmetrically left/right), strictly causal
    MQAR exposes `k_i` exclusively at relative offset -1 before `v_i`, enabling clean induction grokking.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        steps = 8
        n_pairs = 6
        rope_kinds = ("rope", "none")
        modes = ("softmax_qknorm", "polar_chordal", "spectral_chordal")

    num_keys = max(48, n_pairs * 2)
    num_vals = 32
    vocab = num_keys + num_vals
    seq_len = 3 * n_pairs
    dim, depth, heads = (64, 2, 4) if smoke else (128, 3, 4)
    B = 32 if smoke else 64
    rows = []

    for rk in rope_kinds:
        for mode_str in modes:
            seed_all(seed)
            model = _MQARNet(vocab, dim, depth, heads, seq_len, rk).to(device)
            shoehorn_svd_attention(
                model,
                mode=mode_str,
                svd_rank=min(32, dim // heads),
                block_size=min(16, dim // heads),
                causal=True,
                causal_chunk_size=16 if smoke else 24,
            )
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
            gen_tr = torch.Generator(device=device).manual_seed(seed + 31)
            gen_va = torch.Generator(device=device).manual_seed(seed + 7777)
            nonfinite, step_times = 0, []

            model.train()
            for _ in range(steps):
                xs, yt = _sample_mqar_batch(B, n_pairs, num_keys, num_vals, device, gen_tr)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                logits = model(xs, n_pairs)
                loss = F.cross_entropy(logits.reshape(-1, vocab), yt.reshape(-1))
                if not torch.isfinite(loss):
                    nonfinite += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_times.append((time.perf_counter() - t0) * 1000.0)

            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for _ in range(4 if smoke else 16):
                    xv, yv = _sample_mqar_batch(B, n_pairs, num_keys, num_vals, device, gen_va)
                    pred = model(xv, n_pairs).argmax(dim=-1)
                    correct += int((pred == yv).sum().item())
                    total += yv.numel()
            acc = round(100.0 * correct / max(total, 1), 2)
            rows.append({
                "rope": rk,
                "mode": mode_str,
                "n_pairs": n_pairs,
                "seq_len": seq_len,
                "causal_mqar_acc": acc,
                "chance_acc": round(100.0 / num_vals, 2),
                "step_ms_median": round(float(statistics.median(step_times)), 3) if step_times else 0.0,
                "nonfinite_steps": nonfinite,
            })
            del model, opt, sched
            cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in rows),
        "gpu_tier": tier,
        "device_name": dev_name,
        "rows": rows,
    }


def run_w3_real_cifar10_rope_x_svd(
    *,
    smoke: bool = False,
    steps: int = 600,
    batch_size: int = 128,
    dim: int = 256,
    depth: int = 6,
    num_heads: int = 8,
    rope_kinds: Sequence[str] = ("rope", "scaled_ntk", "beatrix", "cantor", "sinusoidal", "none"),
    modes: Sequence[str] = ("softmax_qknorm", "polar_chordal", "spectral_chordal", "spectral_basis"),
    seed: int = 42,
) -> Dict[str, Any]:
    """Real-image CIFAR-10 Patch-4 ViT interaction matrix across 6 GeoFractal RoPEs x 4 SVD attention modes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        steps = 6
        batch_size = 32
        dim, depth, num_heads = 64, 2, 4
        rope_kinds = ("rope", "beatrix", "none")
        modes = ("softmax_qknorm", "spectral_chordal")

    x_tr, y_tr, x_va, y_va, ds_tag = _load_cifar10_tensors(device, smoke=smoke)
    N_tr = x_tr.shape[0]
    rows = []

    for rk in rope_kinds:
        for mode_str in modes:
            seed_all(seed)
            model = _PatchViT(patch_size=4, dim=dim, depth=depth, num_heads=num_heads, rope_kind=rk).to(device)
            shoehorn_svd_attention(
                model,
                mode=mode_str,
                svd_rank=min(32, dim // num_heads),
                block_size=min(16, dim // num_heads),
                causal=False,
            )
            opt = _make_optimizer(model, "normuon", lr=4e-3, adamw_lr=1e-3, wd=0.05)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
            gen = torch.Generator(device=device).manual_seed(seed + 1000)
            nonfinite, times = 0, []

            model.train()
            for _ in range(steps):
                idx = torch.randint(0, N_tr, (batch_size,), generator=gen, device=device)
                xb, yb = x_tr[idx], y_tr[idx]
                if not smoke and torch.rand(1, generator=gen, device=device).item() > 0.5:
                    xb = torch.flip(xb, dims=(-1,))
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb)
                if not torch.isfinite(loss):
                    nonfinite += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                times.append((time.perf_counter() - t0) * 1000.0)

            model.eval()
            correct, val_loss_sum = 0, 0.0
            with torch.no_grad():
                for i in range(0, x_va.shape[0], 256):
                    xv, yv = x_va[i : i + 256], y_va[i : i + 256]
                    lg = model(xv)
                    val_loss_sum += float(F.cross_entropy(lg, yv, reduction="sum").item())
                    correct += int((lg.argmax(dim=-1) == yv).sum().item())
            rows.append({
                "rope": rk,
                "mode": mode_str,
                "val_acc": round(100.0 * correct / max(x_va.shape[0], 1), 2),
                "val_loss": round(val_loss_sum / max(x_va.shape[0], 1), 5),
                "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
                "nonfinite_steps": nonfinite,
            })
            del model, opt, sched
            cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in rows),
        "dataset": ds_tag,
        "gpu_tier": tier,
        "device_name": dev_name,
        "rows": rows,
    }


# =============================================================================
# WAVE 4: HYBRID-STACK (ALTERNATING LINEAR-SVD + POLAR EXACT-RECALL) BENCHMARKS
# =============================================================================


def run_w4_hybrid_stack_causal_mqar(
    *,
    smoke: bool = False,
    steps: int = 700,
    n_pairs: int = 16,
    rope_kinds: Sequence[str] = ("rope", "beatrix", "cantor"),
    seed: int = 42,
) -> Dict[str, Any]:
    """Test whether alternating linear O(S) `spectral_basis` layers with periodic `polar_spectral`
    recall layers recovers ~100% exact causal MQAR recall while keeping 33%-67% of layers linear.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        steps = 8
        n_pairs = 6
        rope_kinds = ("rope",)

    num_keys = max(48, n_pairs * 2)
    num_vals = 32
    vocab = num_keys + num_vals
    seq_len = 3 * n_pairs
    dim, heads = (64, 4) if smoke else (128, 4)
    B = 32 if smoke else 64

    # Test 4-layer stacks so 2:1, 1:1 (50% linear), and 3:1 (75% linear) are cleanly comparable!
    depth = 2 if smoke else 4
    schedules = [
        ("all_softmax_4L", ["softmax_qknorm"]),
        ("all_polar_spectral_4L", ["polar_spectral"]),
        ("all_hybrid_svd_softmax_4L", ["hybrid_svd_softmax"]),
        ("stack_1lin_1polar_50pct_4L", ["spectral_basis", "polar_spectral"]),
        ("stack_1polar_1lin_50pct_4L", ["polar_spectral", "spectral_basis"]),
        ("stack_2lin_2polar_back_4L", ["spectral_basis", "spectral_basis", "polar_spectral", "polar_spectral"]),
        ("stack_3lin_1polar_75pct_4L", ["spectral_basis", "spectral_basis", "spectral_basis", "polar_spectral"]),
    ]
    if smoke:
        schedules = schedules[:4]

    rows = []
    for rk in rope_kinds:
        for sname, sched_modes in schedules:
            seed_all(seed)
            model = _MQARNet(vocab, dim, depth, heads, seq_len, rk).to(device)
            assigned = shoehorn_svd_attention_schedule(
                model,
                sched_modes,
                svd_rank=min(32, dim // heads),
                block_size=min(16, dim // heads),
                causal=True,
                causal_chunk_size=16 if smoke else 24,
            )
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
            gen_tr = torch.Generator(device=device).manual_seed(seed + 41)
            gen_va = torch.Generator(device=device).manual_seed(seed + 7777)
            nonfinite, step_times = 0, []

            model.train()
            for _ in range(steps):
                xs, yt = _sample_mqar_batch(B, n_pairs, num_keys, num_vals, device, gen_tr)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xs, n_pairs).reshape(-1, vocab), yt.reshape(-1))
                if not torch.isfinite(loss):
                    nonfinite += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_times.append((time.perf_counter() - t0) * 1000.0)

            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for _ in range(4 if smoke else 16):
                    xv, yv = _sample_mqar_batch(B, n_pairs, num_keys, num_vals, device, gen_va)
                    correct += int((model(xv, n_pairs).argmax(dim=-1) == yv).sum().item())
                    total += yv.numel()
            rows.append({
                "rope": rk,
                "stack": sname,
                "layer_modes": [m for _, m in assigned],
                "causal_mqar_acc": round(100.0 * correct / max(total, 1), 2),
                "step_ms_median": round(float(statistics.median(step_times)), 3) if step_times else 0.0,
                "nonfinite_steps": nonfinite,
            })
            del model, opt, sched
            cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in rows),
        "gpu_tier": tier,
        "device_name": dev_name,
        "rows": rows,
    }


def run_w4_hybrid_stack_bytelm_and_pixel_vit(
    *,
    smoke: bool = False,
    lm_steps: int = 1000,
    pixel_steps: int = 600,
    seed: int = 42,
    ckpt_root: Optional[str] = None,
    hf_sync: Optional[SVDAttentionHFSync] = None,
    task_id: str = "w4_hybrid_stack_bytelm_and_pixel_vit",
) -> Dict[str, Any]:
    """Evaluate Hybrid-Stack schedules on real 6L WikiText-103 ByteLM and 4L 1024-token CIFAR-10 Pixel-ViT."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        lm_steps = 8
        pixel_steps = 8

    # 1. 6L Strictly Causal ByteLM on WikiText-103
    tr_b, va_b, lm_tag = _load_wikitext_bytes(smoke=smoke)
    S_lm = 64 if smoke else 256
    B_lm = 8 if smoke else 32
    dim_lm, depth_lm, heads_lm = (64, 2, 4) if smoke else (256, 6, 8)
    lm_stacks = [
        ("lm_stack_2lin_1polar_67pct", ["spectral_basis", "spectral_basis", "polar_spectral"]),
        ("lm_stack_1lin_1polar_50pct", ["spectral_basis", "polar_spectral"]),
        ("lm_stack_1polar_1lin_50pct", ["polar_spectral", "spectral_basis"]),
    ]
    if smoke:
        lm_stacks = lm_stacks[:2]

    lm_rows = []
    for sname, sched_modes in lm_stacks:
        seed_all(seed)
        model = _CausalByteLM(256, dim_lm, depth_lm, heads_lm, S_lm, rope_kind="rope").to(device)
        assigned = shoehorn_svd_attention_schedule(
            model,
            sched_modes,
            svd_rank=min(32, dim_lm // heads_lm),
            block_size=min(16, dim_lm // heads_lm),
            causal=True,
            causal_chunk_size=32 if smoke else 64,
        )
        opt = _make_optimizer(model, "normuon", lr=3e-3, adamw_lr=8e-4, wd=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(lm_steps, 1))
        gen = torch.Generator().manual_seed(seed + 501)
        max_start = tr_b.numel() - S_lm - 1
        nonfinite, times = 0, []
        model.train()
        for _ in range(lm_steps):
            starts = torch.randint(0, max_start, (B_lm,), generator=gen)
            batch = torch.stack([tr_b[s : s + S_lm + 1] for s in starts]).long().to(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch[:, :-1]).reshape(-1, 256), batch[:, 1:].reshape(-1))
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)

        model.eval()
        va_losses, feats = [], []
        with torch.no_grad():
            n_vb = 4 if smoke else 16
            v_starts = torch.linspace(0, max(1, va_b.numel() - S_lm - 1), n_vb * B_lm).long()
            for bi in range(n_vb):
                bs = v_starts[bi * B_lm : (bi + 1) * B_lm]
                vb = torch.stack([va_b[s : s + S_lm + 1] for s in bs]).long().to(device)
                lg, h = model(vb[:, :-1], return_feat=True)
                va_losses.append(float(F.cross_entropy(lg.reshape(-1, 256), vb[:, 1:].reshape(-1)).item()))
                if bi == 0:
                    feats.append(h.reshape(-1, h.shape[-1]).cpu())
        val_bpb = round(sum(va_losses) / len(va_losses) / math.log(2.0), 5)
        erank = round(compute_erank(feats[0]), 2)
        ckpt_info = None
        if ckpt_root is not None:
            cdir = os.path.join(ckpt_root, task_id, sname)
            ckpt_info = save_checkpoint_safetensors(
                model, cdir, {"track": "w4_bytelm_stack", "stack": sname, "layer_modes": [m for _, m in assigned], "val_bpb": val_bpb, "erank": erank}
            )
            if hf_sync is not None and hf_sync.enabled and (not smoke):
                ckpt_info["hf_path"] = hf_sync.upload_checkpoint_dir(cdir, task_id, sname)
        lm_rows.append({
            "stack": sname, "layer_modes": [m for _, m in assigned], "dataset": lm_tag,
            "val_bpb": val_bpb, "erank": erank,
            "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
            "nonfinite_steps": nonfinite, "checkpoint": ckpt_info,
        })
        del model, opt, sched
        cleanup_gpu()

    # 2. 4L 1,024-token CIFAR-10 Pixel-ViT (Patch-1) Hybrid Stacks
    x_tr, y_tr, x_va, y_va, ds_tag = _load_cifar10_tensors(device, smoke=smoke)
    patch_sz = 4 if smoke else 1
    B_p = 16 if smoke else 32
    dim_p, depth_p, heads_p = (64, 2, 4) if smoke else (192, 4, 6)
    pix_stacks = [
        ("pix_stack_3lin_1polar_chordal_75pct", ["spectral_chordal", "spectral_chordal", "spectral_chordal", "polar_chordal"]),
        ("pix_stack_2lin_2polar_chordal_50pct", ["spectral_chordal", "polar_chordal"]),
        ("pix_stack_1polar_3lin_chordal_75pct", ["polar_chordal", "spectral_chordal", "spectral_chordal", "spectral_chordal"]),
    ]
    if smoke:
        pix_stacks = pix_stacks[:2]

    pix_rows = []
    for sname, sched_modes in pix_stacks:
        seed_all(seed)
        model = _PatchViT(patch_size=patch_sz, dim=dim_p, depth=depth_p, num_heads=heads_p, rope_kind="scaled_ntk").to(device)
        assigned = shoehorn_svd_attention_schedule(
            model,
            sched_modes,
            svd_rank=min(32, dim_p // heads_p),
            block_size=min(16, dim_p // heads_p),
            causal=False,
        )
        opt = _make_optimizer(model, "normuon", lr=4e-3, adamw_lr=1e-3, wd=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(pixel_steps, 1))
        gen = torch.Generator(device=device).manual_seed(seed + 1000)
        nonfinite, times = 0, []
        model.train()
        for _ in range(pixel_steps):
            idx = torch.randint(0, x_tr.shape[0], (B_p,), generator=gen, device=device)
            xb, yb = x_tr[idx], y_tr[idx]
            if not smoke and torch.rand(1, generator=gen, device=device).item() > 0.5:
                xb = torch.flip(xb, dims=(-1,))
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)

        model.eval()
        correct, val_loss_sum, feats = 0, 0.0, []
        with torch.no_grad():
            for i in range(0, x_va.shape[0], 128):
                xv, yv = x_va[i : i + 128], y_va[i : i + 128]
                lg, ft = model(xv, return_feat=True)
                val_loss_sum += float(F.cross_entropy(lg, yv, reduction="sum").item())
                correct += int((lg.argmax(dim=-1) == yv).sum().item())
                if len(feats) * 128 < 1024:
                    feats.append(ft.cpu())
        val_acc = round(100.0 * correct / max(x_va.shape[0], 1), 2)
        val_loss = round(val_loss_sum / max(x_va.shape[0], 1), 5)
        erank = round(compute_erank(torch.cat(feats, dim=0)), 2)
        ckpt_info = None
        if ckpt_root is not None:
            cdir = os.path.join(ckpt_root, task_id, sname)
            ckpt_info = save_checkpoint_safetensors(
                model, cdir, {"track": "w4_pixel_vit_stack", "stack": sname, "layer_modes": [m for _, m in assigned], "val_acc": val_acc, "val_loss": val_loss}
            )
            if hf_sync is not None and hf_sync.enabled and (not smoke):
                ckpt_info["hf_path"] = hf_sync.upload_checkpoint_dir(cdir, task_id, sname)
        pix_rows.append({
            "stack": sname, "layer_modes": [m for _, m in assigned], "dataset": ds_tag,
            "val_acc": val_acc, "val_loss": val_loss, "erank": erank,
            "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
            "nonfinite_steps": nonfinite, "checkpoint": ckpt_info,
        })
        del model, opt, sched
        cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in lm_rows) and all(r["nonfinite_steps"] == 0 for r in pix_rows),
        "gpu_tier": tier,
        "device_name": dev_name,
        "bytelm_stack_rows": lm_rows,
        "pixel_vit_stack_rows": pix_rows,
    }


def run_w4_hybrid_stack_6l_transformer_scaling(
    *,
    smoke: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Full end-to-end 6-layer `geofractal.Transformer` (PreNorm + SwiGLU + RoPE) F+B scaling across S=512..8192."""
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, vram_gb = detect_gpu_tier()

    if smoke:
        configs = [(64, 2), (128, 2)]
        D_t, H_t, depth = 128, 4, 2
    elif vram_gb >= 60.0:
        configs = [(512, 8), (1024, 8), (2048, 4), (4096, 4), (8192, 2)]
        D_t, H_t, depth = 256, 8, 6
    else:
        configs = [(512, 4), (1024, 4), (2048, 2), (4096, 2)]
        D_t, H_t, depth = 256, 8, 6

    stacks = [
        ("all_softmax_6L", ["softmax_qknorm"]),
        ("all_polar_chordal_6L", ["polar_chordal"]),
        ("stack_1lin_1polar_50pct_6L", ["spectral_chordal", "polar_chordal"]),
        ("stack_2lin_1polar_67pct_6L", ["spectral_chordal", "spectral_chordal", "polar_chordal"]),
        ("all_spectral_chordal_6L", ["spectral_chordal"]),
    ]

    rows = []
    for S_len, B_t in configs:
        row: Dict[str, Any] = {"seq_len": S_len, "batch": B_t, "dim": D_t, "depth": depth, "heads": H_t}
        rope = _build_rope_variant("scaled_ntk", D_t // H_t, S_len).to(device)
        for sname, sched_modes in stacks:
            try:
                tf = Transformer(
                    f"tf_{sname}",
                    TransformerConfig(
                        dim=D_t, num_heads=H_t, depth=depth, ffn_mult=3.0,
                        variant=TransformerVariant.PRENORM, activation=ActivationType.SWIGLU, dropout=0.0,
                    ),
                ).to(device)
                shoehorn_svd_attention_schedule(
                    tf, sched_modes, svd_rank=min(32, D_t // H_t), block_size=min(16, D_t // H_t), causal=False
                )
                xt = torch.randn((B_t, S_len, D_t), device=device, dtype=torch.float32)

                def _step():
                    tf.zero_grad(set_to_none=True)
                    xi = xt.detach().requires_grad_(True)
                    y, _ = tf(xi, rope=rope)
                    y.pow(2).mean().backward()

                ms, peak_gb = _time_fn_ms(_step, device, warmup=2 if smoke else 3, iters=3 if smoke else 8)
                row[f"{sname}_fb_ms"] = ms
                row[f"{sname}_vram_gb"] = peak_gb
                del tf, xt
            except torch.cuda.OutOfMemoryError:
                row[f"{sname}_fb_ms"] = None
                row[f"{sname}_vram_gb"] = "OOM"
            cleanup_gpu()

        base = row.get("all_softmax_6L_fb_ms")
        for sname, _ in stacks[1:]:
            val = row.get(f"{sname}_fb_ms")
            if base and val:
                row[f"speedup_{sname}"] = round(base / val, 3)
        rows.append(row)

    return {
        "passed": len(rows) > 0,
        "gpu_tier": tier,
        "device_name": dev_name,
        "vram_gb": vram_gb,
        "rows": rows,
    }


# =============================================================================
# WAVE 5: REMAINING ROPES, DECOUPLED MULTIROTARY & PHASE-ANCHORED PROCRUSTES
# =============================================================================


def run_w5_remaining_ropes_cifar10(
    *,
    smoke: bool = False,
    steps: int = 600,
    batch_size: int = 128,
    dim: int = 256,
    depth: int = 6,
    num_heads: int = 8,
    rope_kinds: Sequence[str] = (
        "partial",
        "dual_lerp",
        "tri_bary",
        "quad_simplex",
        "axial2d_ntk",
        "axial2d_golden",
        "prime_cantor",
        "multirotary_2d",
    ),
    modes: Sequence[str] = ("softmax_qknorm", "polar_chordal", "band_polar_decoupled"),
    seed: int = 42,
    ckpt_root: Optional[str] = None,
    hf_sync: Optional[SVDAttentionHFSync] = None,
    task_id: str = "w5_remaining_ropes_cifar10",
) -> Dict[str, Any]:
    """Real CIFAR-10 Patch-4 ViT across all remaining AbstractEyes RoPE families x SVD modes.

    Tests whether `polar_chordal` and `band_polar_decoupled` (`band_chordal=True`) rescue
    non-unit multi-ladder RoPEs (`dual_lerp`, `tri_bary`) and lift 2D Axial / `PrimeCantor` /
    `DecoupledMultiRotary` over `softmax_qknorm`.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        steps = 6
        batch_size = 32
        dim, depth, num_heads = 64, 2, 4
        rope_kinds = ("dual_lerp", "axial2d_golden", "multirotary_2d")
        modes = ("softmax_qknorm", "band_polar_decoupled")

    x_tr, y_tr, x_va, y_va, ds_tag = _load_cifar10_tensors(device, smoke=smoke)
    N_tr = x_tr.shape[0]
    gh, gw = 8, 8
    ys = (torch.arange(gh, device=device) * 4) // gh
    xs = (torch.arange(gw, device=device) * 4) // gw
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    quad_digits_1 = torch.stack((gy.reshape(-1), gx.reshape(-1)), dim=-1).unsqueeze(0)  # (1, 64, 2)
    rows = []

    for rk in rope_kinds:
        for mode_str in modes:
            seed_all(seed)
            model = _PatchViT(patch_size=4, dim=dim, depth=depth, num_heads=num_heads, rope_kind=rk).to(device)
            is_mrot2d = rk == "multirotary_2d"
            extra = (
                {"band_polar_placement": "pre", "band_chordal": True, "band_pair_unit_norm": True}
                if mode_str == "band_polar_decoupled"
                else {}
            )
            shoehorn_svd_attention(
                model,
                mode=mode_str,
                svd_rank=min(32, dim // num_heads),
                block_size=min(16, dim // num_heads),
                causal=False,
                **extra,
            )
            opt = _make_optimizer(model, "normuon", lr=4e-3, adamw_lr=1e-3, wd=0.05)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
            gen = torch.Generator(device=device).manual_seed(seed + 1000)
            nonfinite, times = 0, []

            model.train()
            for _ in range(steps):
                idx = torch.randint(0, N_tr, (batch_size,), generator=gen, device=device)
                xb, yb = x_tr[idx], y_tr[idx]
                if not smoke and torch.rand(1, generator=gen, device=device).item() > 0.5:
                    xb = torch.flip(xb, dims=(-1,))
                if is_mrot2d:
                    qd = quad_digits_1.expand(xb.shape[0], -1, -1)
                    model.rope.set_streams(dq={"address": qd}, dk={"address": qd}, grid_hw=(gh, gw))
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb)
                if is_mrot2d:
                    model.rope.clear_streams()
                if not torch.isfinite(loss):
                    nonfinite += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                times.append((time.perf_counter() - t0) * 1000.0)

            model.eval()
            correct, val_loss_sum = 0, 0.0
            with torch.no_grad():
                for i in range(0, x_va.shape[0], 256):
                    xv, yv = x_va[i : i + 256], y_va[i : i + 256]
                    if is_mrot2d:
                        qd = quad_digits_1.expand(xv.shape[0], -1, -1)
                        model.rope.set_streams(dq={"address": qd}, dk={"address": qd}, grid_hw=(gh, gw))
                    lg = model(xv)
                    if is_mrot2d:
                        model.rope.clear_streams()
                    val_loss_sum += float(F.cross_entropy(lg, yv, reduction="sum").item())
                    correct += int((lg.argmax(dim=-1) == yv).sum().item())
            val_acc = round(100.0 * correct / max(x_va.shape[0], 1), 2)
            val_loss = round(val_loss_sum / max(x_va.shape[0], 1), 5)

            ckpt_info = None
            if ckpt_root is not None and rk in ("axial2d_golden", "multirotary_2d", "prime_cantor"):
                arm = f"w5_c10_{rk}_{mode_str}_s{seed}"
                cdir = os.path.join(ckpt_root, task_id, arm)
                ckpt_info = save_checkpoint_safetensors(
                    model, cdir, {"track": "w5_ropes_c10", "rope": rk, "mode": mode_str, "val_acc": val_acc, "val_loss": val_loss}
                )
                if hf_sync is not None and hf_sync.enabled and (not smoke):
                    ckpt_info["hf_path"] = hf_sync.upload_checkpoint_dir(cdir, task_id, arm)

            rows.append({
                "rope": rk,
                "mode": mode_str,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
                "nonfinite_steps": nonfinite,
                "checkpoint": ckpt_info,
            })
            del model, opt, sched
            cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in rows),
        "dataset": ds_tag,
        "gpu_tier": tier,
        "device_name": dev_name,
        "rows": rows,
    }


class _DecoupledMultiRotaryNet(nn.Module):
    """3-layer causal Transformer testing simultaneous Address-Band + Shifted-Key-Band decoupling."""

    def __init__(self, vocab_size: int, dim: int, depth: int, num_heads: int, seq_len: int, use_multirotary: bool):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.use_multirotary = bool(use_multirotary)
        hd = dim // num_heads
        if self.use_multirotary:
            self.rope = make_decoupled_1d_multirotary(
                head_dim=hd,
                rel_kind="scaled_ntk4",
                key_mode="key_next",
                key_vocab=vocab_size,
                key_reach=1,
                address_levels=2,
                name="mrot_crucible",
            )
        else:
            self.rope = RoPE("plain_rope", head_dim=hd, max_seq_len=max(seq_len, 256))
        cfg = TransformerConfig(
            dim=dim,
            num_heads=num_heads,
            depth=depth,
            ffn_mult=2.0,
            variant=TransformerVariant.PRENORM,
            activation=ActivationType.SWIGLU,
            dropout=0.0,
        )
        self.encoder = Transformer("mrot_tf", cfg)
        self.head = nn.Linear(dim, vocab_size)

    def forward(
        self,
        tokens: Tensor,
        dq: Tensor,
        dk: Tensor,
        key_q: Tensor,
        key_k: Tensor,
        *,
        amp_scale: Optional[Tensor] = None,
    ) -> Tensor:
        h = self.emb(tokens)
        if amp_scale is not None:
            # Anisotropic channel distortion (survives PreNorm RMSNorm & whole-head QK-norm):
            # scales first half of channels by amp_scale and second half by 1/amp_scale.
            d_half = h.shape[-1] // 2
            s = amp_scale.unsqueeze(-1)
            h = torch.cat((h[..., :d_half] * s, h[..., d_half:] / s), dim=-1)
        if self.use_multirotary:
            self.rope.set_streams(
                dq={"address": dq},
                dk={"address": dk},
                key_q={"key": key_q},
                key_k={"key": key_k},
            )
        try:
            out, _ = self.encoder(h, rope=self.rope)
        finally:
            if self.use_multirotary:
                self.rope.clear_streams()
        return self.head(out)


def _sample_decoupled_multirotary_batch(
    B: int,
    n_rec: int,
    num_keys: int,
    num_vals: int,
    device: torch.device,
    gen: torch.Generator,
    *,
    distractor_boost: float = 1.0,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Generate a strictly causal sequence testing BOTH disjoint routing bands simultaneously.

    Layout (`S = 3 * n_rec`, where `n_rec <= 16` for 2-level radix-4 simplex `4x4 = 16` addresses):
      - Prefix `[0 .. 2*n_rec - 1]`: `n_rec` shuffled records `[k_i, v_i]`.
        Each record `i` sits at unique 2-digit simplex address `(a0_i, a1_i) in {0..3} x {0..3}`
        placed on the VALUE token `v_i` (`dk` at `2*i+1`), while its key token `k_i` carries
        FHRR key phase `k_i` at `2*i` (so `key_next` shifts `phi_k(k_i)` directly onto `v_i` at `2*i+1`!).
      - Suffix `[2*n_rec .. 3*n_rec - 1]`: `n_rec` simultaneous queries:
          * First `n_rec // 2` queries are ADDRESS-ONLY queries: token ID = `ADDR_Q_TOK` (NO key info!),
            `dq = (a0_target, a1_target)`, `key_q = -1` -> MUST use the simplex `address` band!
          * Last `n_rec // 2` queries are SHIFTED-KEY-ONLY queries: token ID = `KEY_Q_TOK` (NO address!),
            `dq = (4, 4)` (null), `key_q = k_target` -> MUST use the FHRR `key_next` band!
    """
    S = 3 * n_rec
    addr_q_tok = num_keys + num_vals
    key_q_tok = num_keys + num_vals + 1

    # Unique keys per sample in [0, num_keys)
    scores_k = torch.rand((B, num_keys), generator=gen, device=device)
    keys = scores_k.argsort(dim=-1)[:, :n_rec]  # (B, n_rec)
    vals = torch.randint(num_keys, num_keys + num_vals, (B, n_rec), generator=gen, device=device)

    # Shuffled unique 2-digit simplex addresses (a0, a1) in {0..3}x{0..3} -> 16 compartments
    addr_perm = torch.rand((B, 16), generator=gen, device=device).argsort(dim=-1)[:, :n_rec]
    a0 = addr_perm // 4
    a1 = addr_perm % 4

    tokens = torch.empty((B, S), device=device, dtype=torch.long)
    tokens[:, 0 : 2 * n_rec : 2] = keys
    tokens[:, 1 : 2 * n_rec : 2] = vals

    # Null simplex digit = 4 (modulus=5 -> null turns by 0)
    dk = torch.full((B, S, 2), 4, device=device, dtype=torch.long)
    dq = torch.full((B, S, 2), 4, device=device, dtype=torch.long)
    key_k = torch.full((B, S), -1, device=device, dtype=torch.long)
    key_q = torch.full((B, S), -1, device=device, dtype=torch.long)

    # Place compartment address digits on value slots 2*i+1 (both dk and dq on prefix)
    dk[:, 1 : 2 * n_rec : 2, 0] = a0
    dk[:, 1 : 2 * n_rec : 2, 1] = a1
    # Place key IDs on key slots 2*i (key_next automatically shifts them onto value slot 2*i+1!)
    key_k[:, 0 : 2 * n_rec : 2] = keys

    # Query permutations for half address queries, half shifted-key queries
    n_half = n_rec // 2
    q_perm = torch.rand((B, n_rec), generator=gen, device=device).argsort(dim=-1)
    idx_addr = q_perm[:, :n_half]
    idx_key = q_perm[:, n_half : 2 * n_half]

    q_start = 2 * n_rec
    tokens[:, q_start : q_start + n_half] = addr_q_tok
    tokens[:, q_start + n_half : q_start + 2 * n_half] = key_q_tok

    dq[:, q_start : q_start + n_half, 0] = torch.gather(a0, 1, idx_addr)
    dq[:, q_start : q_start + n_half, 1] = torch.gather(a1, 1, idx_addr)
    key_q[:, q_start + n_half : q_start + 2 * n_half] = torch.gather(keys, 1, idx_key)

    tgt_addr = torch.gather(vals, 1, idx_addr)
    tgt_key = torch.gather(vals, 1, idx_key)

    # Optional amplitude stress: boost half of prefix tokens by `distractor_boost`
    amp = torch.ones((B, S), device=device, dtype=torch.float32)
    if distractor_boost != 1.0:
        flip = (torch.rand((B, n_rec), generator=gen, device=device) > 0.5).float()
        scale_rec = 1.0 + flip * (float(distractor_boost) - 1.0)
        amp[:, 0 : 2 * n_rec : 2] = scale_rec
        amp[:, 1 : 2 * n_rec : 2] = scale_rec

    return tokens, dq, dk, key_q, key_k, tgt_addr, tgt_key, amp


def run_w5_decoupled_multirotary_crucible(
    *,
    smoke: bool = False,
    steps: int = 700,
    n_rec: int = 16,
    seed: int = 42,
    ckpt_root: Optional[str] = None,
    hf_sync: Optional[SVDAttentionHFSync] = None,
    task_id: str = "w5_decoupled_multirotary_crucible",
) -> Dict[str, Any]:
    """Headline Decoupled Multirotary + Band-Polar SVD Crucible.

    Tests simultaneous 2-level simplex address routing + FHRR shifted-next key binding +
    zero-retraining band-off decoupling ablations + 5x amplitude-stress robustness (no manual rho!)
    + zero-retraining fresh random phase-table swap + exact Aleph abstention check.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        steps = 8
        n_rec = 8

    num_keys, num_vals = 48, 32
    vocab = num_keys + num_vals + 2
    seq_len = 3 * n_rec
    n_half = n_rec // 2
    dim, depth, heads = (64, 2, 4) if smoke else (128, 3, 4)
    B = 32 if smoke else 64

    # Exact fp64 Aleph abstention parity gate (zero off-address leak)
    u_test = torch.tensor([[8.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    w_cand, base_cand = aleph_candidate_weights(u_test)
    aleph_off_leak = float(w_cand[0, 1:].abs().max().item() + w_cand[1].abs().max().item())
    aleph_sum_err = float((w_cand.sum(dim=-1) + base_cand - 1.0).abs().max().item())

    arm_specs = [
        ("control_plain_rope_softmax", False, "softmax_qknorm", {}),
        ("multirotary_softmax_no_rho", True, "softmax_qknorm", {}),
        ("multirotary_polar_spectral", True, "polar_spectral", {}),
        ("multirotary_band_polar_pre", True, "band_polar_decoupled", {"band_polar_placement": "pre", "band_pair_unit_norm": True}),
        ("multirotary_band_polar_post", True, "band_polar_decoupled", {"band_polar_placement": "post", "band_pair_unit_norm": True}),
        ("multirotary_band_polar_both", True, "band_polar_decoupled", {"band_polar_placement": "both", "band_pair_unit_norm": True}),
    ]
    if smoke:
        arm_specs = [arm_specs[0], arm_specs[1], arm_specs[3]]

    rows = []
    for arm_name, use_mrot, mode_str, extra in arm_specs:
        seed_all(seed)
        model = _DecoupledMultiRotaryNet(vocab, dim, depth, heads, seq_len, use_multirotary=use_mrot).to(device)
        shoehorn_svd_attention(
            model,
            mode=mode_str,
            svd_rank=min(32, dim // heads),
            block_size=min(16, dim // heads),
            causal=True,
            **extra,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
        gen_tr = torch.Generator(device=device).manual_seed(seed + 51)
        nonfinite, times = 0, []

        model.train()
        for _ in range(steps):
            tok, dq, dk, kq, kk, t_addr, t_key, amp = _sample_decoupled_multirotary_batch(
                B, n_rec, num_keys, num_vals, device, gen_tr, distractor_boost=1.0
            )
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            lg = model(tok, dq, dk, kq, kk, amp_scale=amp)
            q_lg = lg[:, 2 * n_rec :, :]
            tgt = torch.cat((t_addr, t_key), dim=1)
            loss = F.cross_entropy(q_lg.reshape(-1, vocab), tgt.reshape(-1))
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)

        def _eval_split(*, boost: float = 1.0, disable_band: Optional[str] = None, fresh_phase: bool = False):
            model.eval()
            saved_tbl = None
            if use_mrot and disable_band is not None:
                model.rope.set_band_enabled(disable_band, False)
            if use_mrot and fresh_phase:
                saved_tbl = model.rope.fhrr_key.clone()
                model.rope.fhrr_key.copy_(
                    build_fhrr_phase_table(
                        model.rope.fhrr_key.shape[0],
                        vocab_size=model.rope.fhrr_key.shape[2],
                        reach=model.rope.fhrr_key.shape[1],
                        seed_tag="FRESH_RANDOM_PHASE_SWAP_2026",
                    ).to(device)
                )
            c_a, c_k, tot = 0, 0, 0
            gen_va = torch.Generator(device=device).manual_seed(seed + 8888)
            with torch.no_grad():
                for _ in range(3 if smoke else 12):
                    tok, dq, dk, kq, kk, t_addr, t_key, amp = _sample_decoupled_multirotary_batch(
                        B, n_rec, num_keys, num_vals, device, gen_va, distractor_boost=boost
                    )
                    lg = model(tok, dq, dk, kq, kk, amp_scale=amp)[:, 2 * n_rec :, :]
                    pred_a = lg[:, :n_half, :].argmax(dim=-1)
                    pred_k = lg[:, n_half:, :].argmax(dim=-1)
                    c_a += int((pred_a == t_addr).sum().item())
                    c_k += int((pred_k == t_key).sum().item())
                    tot += t_addr.numel()
            if use_mrot and disable_band is not None:
                model.rope.set_band_enabled(disable_band, True)
            if saved_tbl is not None:
                model.rope.fhrr_key.copy_(saved_tbl)
            return round(100.0 * c_a / max(tot, 1), 2), round(100.0 * c_k / max(tot, 1), 2)

        addr_acc, key_acc = _eval_split(boost=1.0)
        s5_addr, s5_key = _eval_split(boost=5.0)
        aoff_a, aoff_k = _eval_split(boost=1.0, disable_band="address") if use_mrot else (addr_acc, key_acc)
        koff_a, koff_k = _eval_split(boost=1.0, disable_band="key") if use_mrot else (addr_acc, key_acc)
        fp_addr, fp_key = _eval_split(boost=1.0, fresh_phase=True) if use_mrot else (addr_acc, key_acc)

        ckpt_info = None
        if ckpt_root is not None:
            cdir = os.path.join(ckpt_root, task_id, arm_name)
            ckpt_info = save_checkpoint_safetensors(
                model,
                cdir,
                {
                    "track": "w5_decoupled_multirotary",
                    "arm": arm_name,
                    "mode": mode_str,
                    "addr_acc": addr_acc,
                    "key_next_acc": key_acc,
                    "stress5x_addr_acc": s5_addr,
                    "stress5x_key_acc": s5_key,
                    "fresh_phase_key_acc": fp_key,
                },
            )
            if hf_sync is not None and hf_sync.enabled and (not smoke):
                ckpt_info["hf_path"] = hf_sync.upload_checkpoint_dir(cdir, task_id, arm_name)

        rows.append({
            "arm": arm_name,
            "mode": mode_str,
            "addr_acc": addr_acc,
            "key_next_acc": key_acc,
            "mean_acc": round(0.5 * (addr_acc + key_acc), 2),
            "stress5x_addr_acc": s5_addr,
            "stress5x_key_acc": s5_key,
            "addr_off_addr_acc": aoff_a,
            "addr_off_key_acc": aoff_k,
            "key_off_addr_acc": koff_a,
            "key_off_key_acc": koff_k,
            "fresh_phase_key_acc": fp_key,
            "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
            "nonfinite_steps": nonfinite,
            "checkpoint": ckpt_info,
        })
        del model, opt, sched
        cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in rows) and aleph_off_leak == 0.0 and aleph_sum_err < 1e-14,
        "gpu_tier": tier,
        "device_name": dev_name,
        "aleph_off_addr_leak": aleph_off_leak,
        "aleph_sum_err": aleph_sum_err,
        "rows": rows,
    }


def run_w5_phase_anchored_procrustes_shuffled_frames(
    *,
    smoke: bool = False,
    steps: int = 400,
    seed: int = 42,
) -> Dict[str, Any]:
    """Zero-anchor cross-sense alignment under SHUFFLED positions & unknown per-sample O(16) / O(32) rotations.

    Stream A (Nq=48) and Stream B (Nk=48) share 16 phase-keyed concepts placed at COMPLETELY RANDOM
    SHUFFLED positions, plus 32 completely novel UN-KEYED queries (`key_id = -1`, zero phase).
    Stream B is rotated by a fresh random per-sample, per-head orthogonal matrix `R in O(Hd)`.
    Evaluates MSE EXCLUSIVELY on the 32 novel un-keyed queries, plus a zero-retraining fresh-random-phase
    table swap proving the phase-correspondence interface is 100% content-free!
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, _ = detect_gpu_tier()
    if smoke:
        steps = 8

    head_dims = (16,) if smoke else (16, 32)
    rows = []
    for Hd in head_dims:
        H = 4
        D = H * Hd
        A_shared = 16
        N_novel = 16 if smoke else 32
        N_tot = A_shared + N_novel
        B = 16 if smoke else 64
        key_vocab = 64

        def _make_shuffled_batch(gen: torch.Generator):
            shared_keys = torch.randn((B, A_shared, D), generator=gen, device=device)
            shared_vals = torch.randn((B, A_shared, D), generator=gen, device=device)
            novel_keys = torch.randn((B, N_novel, D), generator=gen, device=device)
            novel_vals = torch.randn((B, N_novel, D), generator=gen, device=device)

            # Novel queries ask for random novel KEYS and must retrieve their DISTINCT unrotated VALUES!
            q_pick = torch.randint(0, N_novel, (B, N_novel), generator=gen, device=device)
            novel_q = torch.gather(novel_keys, 1, q_pick.unsqueeze(-1).expand(-1, -1, D)) + 0.08 * torch.randn(
                (B, N_novel, D), generator=gen, device=device
            )
            novel_tgt = torch.gather(novel_vals, 1, q_pick.unsqueeze(-1).expand(-1, -1, D))

            # Assign unique key IDs to the 16 shared tokens; -1 (unbound!) to all 32 novel tokens
            shared_ids = torch.rand((B, key_vocab), generator=gen, device=device).argsort(dim=-1)[:, :A_shared]
            unbound_ids = torch.full((B, N_novel), -1, device=device, dtype=torch.long)

            q_raw = torch.cat((shared_keys, novel_q), dim=1)
            q_ids_raw = torch.cat((shared_ids, unbound_ids), dim=1)
            is_novel_raw = torch.cat(
                (
                    torch.zeros((B, A_shared), device=device, dtype=torch.bool),
                    torch.ones((B, N_novel), device=device, dtype=torch.bool),
                ),
                dim=1,
            )

            k_raw = torch.cat((shared_keys, novel_keys), dim=1)
            v_raw = torch.cat((shared_vals, novel_vals), dim=1)
            k_ids_raw = torch.cat((shared_ids, unbound_ids), dim=1)

            # INDEPENDENT random shuffles of Stream A and Stream B!
            perm_q = torch.rand((B, N_tot), generator=gen, device=device).argsort(dim=-1)
            perm_k = torch.rand((B, N_tot), generator=gen, device=device).argsort(dim=-1)

            q_shuf = torch.gather(q_raw, 1, perm_q.unsqueeze(-1).expand(-1, -1, D))
            q_ids = torch.gather(q_ids_raw, 1, perm_q)
            is_novel_q = torch.gather(is_novel_raw, 1, perm_q)
            tgt_full_raw = torch.cat((shared_vals, novel_tgt), dim=1)
            tgt_shuf = torch.gather(tgt_full_raw, 1, perm_q.unsqueeze(-1).expand(-1, -1, D))

            k_shuf_unrot = torch.gather(k_raw, 1, perm_k.unsqueeze(-1).expand(-1, -1, D))
            v_shuf_unrot = torch.gather(v_raw, 1, perm_k.unsqueeze(-1).expand(-1, -1, D))
            k_ids = torch.gather(k_ids_raw, 1, perm_k)

            # Exact Mezzadri Haar-uniform per-sample, per-head random orthogonal rotation R in O(Hd) on Stream B!
            Q_raw, R_tri = torch.linalg.qr(torch.randn((B, H, Hd, Hd), generator=gen, device=device))
            sgn = torch.sign(torch.diagonal(R_tri, dim1=-2, dim2=-1))
            sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
            R_orth = Q_raw * sgn.unsqueeze(-2)
            k_rot = (
                torch.matmul(k_shuf_unrot.view(B, N_tot, H, Hd).transpose(1, 2), R_orth)
                .transpose(1, 2)
                .reshape(B, N_tot, D)
            )
            v_rot = (
                torch.matmul(v_shuf_unrot.view(B, N_tot, H, Hd).transpose(1, 2), R_orth)
                .transpose(1, 2)
                .reshape(B, N_tot, D)
            )
            return q_shuf, k_rot, v_rot, q_ids, k_ids, tgt_shuf, is_novel_q

        arm_specs = [
            ("softmax_qknorm", SVDAttentionMode.SOFTMAX_QKNORM, 0, False, False),
            ("procrustes_fixed_anchors_must_fail", SVDAttentionMode.PROCRUSTES_CROSS, A_shared, True, False),
            ("phase_anchored_procrustes_id_init", SVDAttentionMode.PHASE_ANCHORED_PROCRUSTES, 0, True, True),
            ("phase_anchored_procrustes_learned", SVDAttentionMode.PHASE_ANCHORED_PROCRUSTES, 0, False, True),
        ]

        for arm_name, mode, n_anc, id_init, use_mrot in arm_specs:
            seed_all(seed)
            mrot = make_phase_procrustes_multirotary(head_dim=Hd, key_vocab=key_vocab).to(device) if use_mrot else None
            attn = create_svd_attention(
                f"pa_{Hd}_{arm_name}",
                dim=D,
                num_heads=H,
                mode=mode,
                svd_rank=Hd,
                block_size=Hd,
                causal=False,
                procrustes_anchor_tokens=n_anc,
                tuple_output=False,
            ).to(device)
            if id_init:
                with torch.no_grad():
                    eye = torch.eye(D, device=device)
                    attn.q_proj.weight.copy_(eye)
                    attn.k_proj.weight.copy_(eye)
                    attn.v_proj.weight.copy_(eye)
                    attn.out_proj.weight.copy_(eye)
                    if attn.out_proj.bias is not None:
                        attn.out_proj.bias.zero_()

            def _run_fwd(qs, kr, vr, qid, kid):
                if mrot is not None:
                    mrot.set_streams(key_q={"key": qid}, key_k={"key": kid})
                try:
                    return attn(qs, context=kr, context_v=vr, rope=mrot)
                finally:
                    if mrot is not None:
                        mrot.clear_streams()

            opt = torch.optim.AdamW(attn.parameters(), lr=2e-3, weight_decay=0.0)
            gen_tr = torch.Generator(device=device).manual_seed(seed + 717 + Hd)
            gen_va = torch.Generator(device=device).manual_seed(seed + 9199 + Hd)
            nonfinite, times = 0, []

            # Zero-shot MSE on novel un-keyed queries (step 0)
            attn.eval()
            with torch.no_grad():
                qs0, kr0, vr0, qid0, kid0, tg0, nov0 = _make_shuffled_batch(gen_va)
                p0 = _run_fwd(qs0, kr0, vr0, qid0, kid0)
                zs_mse = round(float(F.mse_loss(p0[nov0], tg0[nov0]).item()), 5)
                zs_cos = round(float(F.cosine_similarity(p0[nov0], tg0[nov0], dim=-1).mean().item()), 4)

            attn.train()
            for _ in range(steps):
                qs, kr, vr, qid, kid, tg, nov = _make_shuffled_batch(gen_tr)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                pred = _run_fwd(qs, kr, vr, qid, kid)
                loss = F.mse_loss(pred[nov], tg[nov])
                if not torch.isfinite(loss):
                    nonfinite += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(attn.parameters(), 1.0)
                opt.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                times.append((time.perf_counter() - t0) * 1000.0)

            attn.eval()
            va_mses, va_cos = [], []
            gen_va2 = torch.Generator(device=device).manual_seed(seed + 9199 + Hd)
            with torch.no_grad():
                for _ in range(4 if smoke else 8):
                    qs, kr, vr, qid, kid, tg, nov = _make_shuffled_batch(gen_va2)
                    pred = _run_fwd(qs, kr, vr, qid, kid)
                    va_mses.append(float(F.mse_loss(pred[nov], tg[nov]).item()))
                    va_cos.append(float(F.cosine_similarity(pred[nov], tg[nov], dim=-1).mean().item()))
            trained_mse = round(sum(va_mses) / len(va_mses), 5)
            trained_cos = round(sum(va_cos) / len(va_cos), 4)

            # Zero-retraining fresh random phase-table swap test (proves 100% content-free interface!)
            fresh_swap_mse = trained_mse
            if mrot is not None:
                saved = mrot.fhrr_key.clone()
                mrot.fhrr_key.copy_(
                    build_fhrr_phase_table(
                        mrot.fhrr_key.shape[0],
                        vocab_size=mrot.fhrr_key.shape[2],
                        reach=mrot.fhrr_key.shape[1],
                        seed_tag="FRESH_PHASE_PROCRUSTES_SWAP_2026",
                    ).to(device)
                )
                sw_mses = []
                gen_va3 = torch.Generator(device=device).manual_seed(seed + 9199 + Hd)
                with torch.no_grad():
                    for _ in range(4 if smoke else 8):
                        qs, kr, vr, qid, kid, tg, nov = _make_shuffled_batch(gen_va3)
                        pred = _run_fwd(qs, kr, vr, qid, kid)
                        sw_mses.append(float(F.mse_loss(pred[nov], tg[nov]).item()))
                fresh_swap_mse = round(sum(sw_mses) / len(sw_mses), 5)
                mrot.fhrr_key.copy_(saved)

            rows.append({
                "head_dim": Hd,
                "rotation_group": f"O({Hd})",
                "arm": arm_name,
                "mode": mode.value,
                "zeroshot_novel_mse": zs_mse,
                "zeroshot_novel_cos": zs_cos,
                "trained_novel_mse": trained_mse,
                "trained_novel_cos": trained_cos,
                "fresh_phase_swap_mse": fresh_swap_mse,
                "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
                "nonfinite_steps": nonfinite,
            })
            del attn, opt
            if mrot is not None:
                del mrot
            cleanup_gpu()

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in rows),
        "gpu_tier": tier,
        "device_name": dev_name,
        "rows": rows,
    }


def run_w5_band_split_2d_vision_and_scaling(
    *,
    smoke: bool = False,
    pixel_steps: int = 600,
    seed: int = 42,
    ckpt_root: Optional[str] = None,
    hf_sync: Optional[SVDAttentionHFSync] = None,
    task_id: str = "w5_band_split_2d_vision_and_scaling",
) -> Dict[str, Any]:
    """2D DecoupledMultiRotary (Axial2D golden + Content + 4x4 spatial compartment simplex Address)
    on 1,024-token CIFAR-10 Pixel-ViT AND 6-layer Transformer scaling (S = 512..8,192).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tier, dev_name, vram_gb = detect_gpu_tier()
    if smoke:
        pixel_steps = 6

    # Part A: Real 1,024-token CIFAR-10 Pixel-ViT with 2D spatial compartment multirotary addresses
    x_tr, y_tr, x_va, y_va, ds_tag = _load_cifar10_tensors(device, smoke=smoke)
    patch_p = 4 if smoke else 1
    gh = 32 // patch_p
    gw = 32 // patch_p
    B_px = 32
    dim_px, depth_px, heads_px = (64, 2, 4) if smoke else (192, 4, 6)

    # Precompute 4x4 quadrant spatial compartment address digits [1, gh*gw, 2]
    ys = (torch.arange(gh, device=device) * 4) // max(gh, 1)
    xs = (torch.arange(gw, device=device) * 4) // max(gw, 1)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    quad_digits_1 = torch.stack((gy.reshape(-1), gx.reshape(-1)), dim=-1).unsqueeze(0)  # (1, N, 2)

    pixel_arms = [
        ("mrot2d_softmax_qknorm", ["softmax_qknorm"], [{}]),
        ("mrot2d_polar_chordal", ["polar_chordal"], [{}]),
        ("mrot2d_band_polar_chordal", ["band_polar_decoupled"], [{"band_polar_placement": "pre", "band_chordal": True}]),
        (
            "mrot2d_band_polar_linear_chordal",
            ["band_polar_decoupled"],
            [{"band_polar_placement": "pre", "band_chordal": True, "band_linear_context": True}],
        ),
        (
            "mrot2d_hybrid_50pct_band_polar",
            ["band_polar_decoupled", "band_polar_decoupled"],
            [
                {"band_polar_placement": "pre", "band_chordal": True, "band_linear_context": True},
                {"band_polar_placement": "pre", "band_chordal": True, "band_linear_context": False},
            ],
        ),
    ]
    if smoke:
        pixel_arms = [pixel_arms[0], pixel_arms[2], pixel_arms[3]]

    pixel_rows = []
    for arm_name, mode_list, extra_list in pixel_arms:
        seed_all(seed)
        model = _PatchViT(
            patch_size=patch_p, dim=dim_px, depth=depth_px, num_heads=heads_px, rope_kind="multirotary_2d"
        ).to(device)
        # Apply per-layer shoehorn with custom extra kwargs per layer
        from geofractal.router.components.transformer_component import StandardAttention

        targets = []
        for pname, mod in model.named_modules():
            for cname, ch in list(mod.named_children()):
                if isinstance(ch, StandardAttention):
                    targets.append((mod, cname))
        for li, (par, cname) in enumerate(targets):
            m_i = mode_list[li % len(mode_list)]
            ex_i = extra_list[li % len(extra_list)]
            shoehorn_svd_attention(
                par,
                mode=m_i,
                svd_rank=min(32, dim_px // heads_px),
                block_size=min(16, dim_px // heads_px),
                causal=False,
                layer_filter=lambda name, _m, tgt=cname: name == tgt,
                **ex_i,
            )

        opt = _make_optimizer(model, "normuon", lr=4e-3, adamw_lr=1e-3, wd=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(pixel_steps, 1))
        gen = torch.Generator(device=device).manual_seed(seed + 1300)
        nonfinite, times = 0, []

        model.train()
        for _ in range(pixel_steps):
            idx = torch.randint(0, x_tr.shape[0], (B_px,), generator=gen, device=device)
            xb, yb = x_tr[idx], y_tr[idx]
            if not smoke and torch.rand(1, generator=gen, device=device).item() > 0.5:
                xb = torch.flip(xb, dims=(-1,))
            qd = quad_digits_1.expand(xb.shape[0], -1, -1)
            model.rope.set_streams(dq={"address": qd}, dk={"address": qd}, grid_hw=(gh, gw))
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            model.rope.clear_streams()
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)

        model.eval()
        correct, val_loss_sum = 0, 0.0
        with torch.no_grad():
            for i in range(0, x_va.shape[0], 128):
                xv, yv = x_va[i : i + 128], y_va[i : i + 128]
                qd = quad_digits_1.expand(xv.shape[0], -1, -1)
                model.rope.set_streams(dq={"address": qd}, dk={"address": qd}, grid_hw=(gh, gw))
                lg = model(xv)
                model.rope.clear_streams()
                val_loss_sum += float(F.cross_entropy(lg, yv, reduction="sum").item())
                correct += int((lg.argmax(dim=-1) == yv).sum().item())
        val_acc = round(100.0 * correct / max(x_va.shape[0], 1), 2)
        val_loss = round(val_loss_sum / max(x_va.shape[0], 1), 5)

        ckpt_info = None
        if ckpt_root is not None:
            cdir = os.path.join(ckpt_root, task_id, arm_name)
            ckpt_info = save_checkpoint_safetensors(
                model, cdir, {"track": "w5_mrot2d_pixel_vit", "arm": arm_name, "val_acc": val_acc, "val_loss": val_loss}
            )
            if hf_sync is not None and hf_sync.enabled and (not smoke):
                ckpt_info["hf_path"] = hf_sync.upload_checkpoint_dir(cdir, task_id, arm_name)

        pixel_rows.append({
            "arm": arm_name,
            "seq_len": gh * gw,
            "val_acc": val_acc,
            "val_loss": val_loss,
            "step_ms_median": round(float(statistics.median(times)), 3) if times else 0.0,
            "nonfinite_steps": nonfinite,
            "checkpoint": ckpt_info,
        })
        del model, opt, sched
        cleanup_gpu()

    # Part B: End-to-end 6L Transformer scaling with DecoupledMultiRotary (S = 512..8,192)
    if smoke:
        configs = [(64, 2)]
        D_t, H_t, depth = 128, 4, 2
    elif vram_gb >= 60.0:
        configs = [(512, 8), (1024, 8), (2048, 4), (4096, 4), (8192, 2)]
        D_t, H_t, depth = 256, 8, 6
    else:
        configs = [(512, 4), (1024, 4), (2048, 2), (4096, 2)]
        D_t, H_t, depth = 256, 8, 6

    scale_arms = [
        ("mrot_softmax_6L", "softmax_qknorm", {}),
        ("mrot_band_polar_6L", "band_polar_decoupled", {"band_polar_placement": "pre", "band_chordal": True}),
        (
            "mrot_band_polar_linear_6L",
            "band_polar_decoupled",
            {"band_polar_placement": "pre", "band_chordal": True, "band_linear_context": True},
        ),
    ]
    scaling_rows = []
    for S_len, B_t in configs:
        row: Dict[str, Any] = {"seq_len": S_len, "batch": B_t, "dim": D_t, "depth": depth, "heads": H_t}
        rope = make_decoupled_2d_multirotary(head_dim=D_t // H_t, rel_kind="golden_irrational").to(device)
        for sname, mstr, ex in scale_arms:
            tf = Transformer(
                f"tf_{sname}",
                TransformerConfig(
                    dim=D_t, num_heads=H_t, depth=depth, ffn_mult=3.0,
                    variant=TransformerVariant.PRENORM, activation=ActivationType.SWIGLU, dropout=0.0,
                ),
            ).to(device)
            shoehorn_svd_attention(
                tf, mode=mstr, svd_rank=min(32, D_t // H_t), block_size=min(16, D_t // H_t), causal=False, **ex
            )
            xt = torch.randn((B_t, S_len, D_t), device=device, dtype=torch.float32)

            def _step():
                tf.zero_grad(set_to_none=True)
                xi = xt.detach().requires_grad_(True)
                y, _ = tf(xi, rope=rope)
                y.pow(2).mean().backward()

            ms, peak_gb = _time_fn_ms(_step, device, warmup=2 if smoke else 3, iters=3 if smoke else 8)
            row[f"{sname}_fb_ms"] = ms
            row[f"{sname}_vram_gb"] = peak_gb
            del tf, xt
            cleanup_gpu()
        base = row.get("mrot_softmax_6L_fb_ms")
        for sname, _, _ in scale_arms[1:]:
            val = row.get(f"{sname}_fb_ms")
            if base and val:
                row[f"speedup_{sname}"] = round(base / val, 3)
        scaling_rows.append(row)

    return {
        "passed": all(r["nonfinite_steps"] == 0 for r in pixel_rows) and len(scaling_rows) > 0,
        "dataset": ds_tag,
        "gpu_tier": tier,
        "device_name": dev_name,
        "pixel_vit_rows": pixel_rows,
        "scaling_rows": scaling_rows,
    }


# =============================================================================
# FAULT-ISOLATED TASK QUEUE & COLAB POLLING ENGINE
# =============================================================================

_TASK_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "b1_subcomponents_speed_and_gates": run_b1_subcomponents_speed_and_gates,
    "b2_vit_cifar10_shoehorn": run_b2_vit_cifar10_shoehorn,
    "b3_rope_x_svd_crucible": run_b3_rope_x_svd_crucible,
    "b4_known_good_system_shoehorns": run_b4_known_good_system_shoehorns,
    "w2_long_context_r32_scaling": run_w2_long_context_r32_scaling,
    "w2_mqar_rope_x_svd_crucible": run_w2_mqar_rope_x_svd_crucible,
    "w2_bytelm_and_walker_shoehorns": run_w2_bytelm_and_walker_shoehorns,
    "w2_procrustes_anchored_frame_alignment": run_w2_procrustes_anchored_frame_alignment,
    "w3_causal_mqar_rope_x_svd": run_w3_causal_mqar_rope_x_svd,
    "w3_real_cifar10_rope_x_svd": run_w3_real_cifar10_rope_x_svd,
    "w4_hybrid_stack_causal_mqar": run_w4_hybrid_stack_causal_mqar,
    "w4_hybrid_stack_bytelm_and_pixel_vit": run_w4_hybrid_stack_bytelm_and_pixel_vit,
    "w4_hybrid_stack_6l_transformer_scaling": run_w4_hybrid_stack_6l_transformer_scaling,
    "w5_remaining_ropes_cifar10": run_w5_remaining_ropes_cifar10,
    "w5_decoupled_multirotary_crucible": run_w5_decoupled_multirotary_crucible,
    "w5_phase_anchored_procrustes_shuffled_frames": run_w5_phase_anchored_procrustes_shuffled_frames,
    "w5_band_split_2d_vision_and_scaling": run_w5_band_split_2d_vision_and_scaling,
}


def run_svd_attention_task(
    task: Dict[str, Any],
    *,
    output_dir: str = "/tmp/geofractal_svd_attn_runs",
    hf_sync: Optional[SVDAttentionHFSync] = None,
) -> Dict[str, Any]:
    """Execute one task fault-isolated with guaranteed GPU teardown and HF upload."""
    task_id = str(task["task_id"])
    ttype = str(task["type"])
    params = dict(task.get("params", {}))
    tier, dev_name, _ = detect_gpu_tier()

    fn = _TASK_REGISTRY.get(ttype)
    if fn is None:
        raise KeyError(f"Unknown SVD attention task type: {ttype!r}. Valid: {sorted(_TASK_REGISTRY)}")

    os.makedirs(output_dir, exist_ok=True)
    ckpt_root = os.path.join(output_dir, "checkpoints")
    if ttype in (
        "b2_vit_cifar10_shoehorn",
        "b3_rope_x_svd_crucible",
        "b4_known_good_system_shoehorns",
        "w2_bytelm_and_walker_shoehorns",
        "w4_hybrid_stack_bytelm_and_pixel_vit",
        "w5_remaining_ropes_cifar10",
        "w5_decoupled_multirotary_crucible",
        "w5_band_split_2d_vision_and_scaling",
    ):
        params.setdefault("ckpt_root", ckpt_root)
        params.setdefault("hf_sync", hf_sync)
        params.setdefault("task_id", task_id)

    t0 = time.perf_counter()
    status = "ok"
    out: Dict[str, Any] = {}
    err_tb: Optional[str] = None
    try:
        out = fn(**params)
    except Exception:
        status = "error"
        err_tb = traceback.format_exc()
    finally:
        mem_after = cleanup_gpu()

    dur = round(time.perf_counter() - t0, 3)
    record = {
        "task_id": task_id,
        "type": ttype,
        "gpu_tier": tier,
        "device_name": dev_name,
        "params": {k: v for k, v in params.items() if k not in ("hf_sync",)},
        "status": status,
        "duration_s": dur,
        "output": out,
        "error": err_tb,
        "post_cleanup_mem_mb": mem_after,
    }
    json_path = os.path.join(output_dir, f"{task_id}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    if hf_sync is not None and hf_sync.enabled:
        hf_sync.upload_task_json(json_path, task_id)
    return record


def run_svd_attention_queue(
    queue_path: str,
    *,
    output_dir: str = "/tmp/geofractal_svd_attn_runs",
    hf_sync: Optional[SVDAttentionHFSync] = None,
    skip_completed: bool = True,
    check_remote: bool = True,
    smoke_override: bool = False,
    task_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Run all pending enabled tasks in `queue_path`, isolating failures per task."""
    with open(queue_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)
    wanted = set(task_ids) if task_ids else None
    results = []
    for task in tasks:
        if not task.get("enabled", True):
            continue
        tid = str(task["task_id"])
        if wanted is not None and tid not in wanted:
            continue
        done_path = os.path.join(output_dir, f"{tid}.json")
        if skip_completed and os.path.exists(done_path):
            try:
                prev = json.load(open(done_path, "r", encoding="utf-8"))
                if prev.get("status") == "ok":
                    print(f"[SVD-ATTN LAB] Skipping {tid} (already completed locally).")
                    continue
            except Exception:
                pass
        if skip_completed and check_remote and hf_sync is not None and hf_sync.has_remote_task(tid):
            print(f"[SVD-ATTN LAB] Skipping {tid} (already uploaded to {hf_sync.repo_id}/{hf_sync.gpu_tier}).")
            continue

        run_task = dict(task)
        if smoke_override:
            p = dict(run_task.get("params", {}))
            p["smoke"] = True
            run_task["params"] = p

        print(f"\n[SVD-ATTN LAB] Running {tid} ({run_task['type']})...", flush=True)
        rec = run_svd_attention_task(run_task, output_dir=output_dir, hf_sync=hf_sync)
        print(
            f"[SVD-ATTN LAB] Done {tid}: status={rec['status']} "
            f"passed={rec['output'].get('passed')} ({rec['duration_s']}s)",
            flush=True,
        )
        if rec["status"] == "error" and rec.get("error"):
            print(rec["error"], flush=True)
        results.append(rec)
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="GeoFractal SVD Attention Lab Queue Runner")
    parser.add_argument("--queue", nargs="+", required=True, help="One or more JSON task queue files")
    parser.add_argument("--output-dir", default="/tmp/geofractal_svd_attn_runs", help="Directory for task JSONs & checkpoints")
    parser.add_argument("--hf-repo", default=DEFAULT_SVD_ATTN_HF_REPO, help="Hugging Face model repo for telemetry & safetensors")
    parser.add_argument("--no-hf", action="store_true", help="Disable Hugging Face uploads")
    parser.add_argument("--smoke", action="store_true", help="Force smoke=True on all tasks in the queue")
    parser.add_argument("--force", action="store_true", help="Re-run tasks even if completed locally or on HF")
    parser.add_argument("--no-remote-skip", action="store_true", help="Do not skip tasks already uploaded to HF")
    parser.add_argument("--task-ids", nargs="*", default=None, help="Optional subset of task_ids to execute")
    args = parser.parse_args(argv)

    tier, dev_name, vram_gb = detect_gpu_tier()
    print(
        f"[SVD-ATTN LAB] Device: {dev_name} | tier={tier} | vram={vram_gb}GB | "
        f"triton_svd={_HAS_TRITON_SVD} | normuon={_HAS_NORMUON} | safetensors={_HAS_SAFETENSORS}",
        flush=True,
    )

    hf_sync = None if args.no_hf else SVDAttentionHFSync(repo_id=args.hf_repo, gpu_tier=tier, enabled=True)
    all_records: List[Dict[str, Any]] = []
    for qpath in args.queue:
        all_records.extend(
            run_svd_attention_queue(
                qpath,
                output_dir=args.output_dir,
                hf_sync=hf_sync,
                skip_completed=not args.force,
                check_remote=not args.no_remote_skip,
                smoke_override=args.smoke,
                task_ids=args.task_ids,
            )
        )

    n_err = sum(1 for r in all_records if r.get("status") != "ok")
    print(f"[SVD-ATTN LAB] Queue finished: {len(all_records)} executed, {n_err} errors.", flush=True)
    return 0 if n_err == 0 else 1


__all__ = [
    "DEFAULT_SVD_ATTN_HF_REPO",
    "SVDAttentionHFSync",
    "detect_gpu_tier",
    "cleanup_gpu",
    "save_checkpoint_safetensors",
    "run_b1_subcomponents_speed_and_gates",
    "run_b2_vit_cifar10_shoehorn",
    "run_b3_rope_x_svd_crucible",
    "run_b4_known_good_system_shoehorns",
    "run_svd_attention_task",
    "run_svd_attention_queue",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
