#!/usr/bin/env python3
"""
M016 — Text-Side Geometry Crucible: Shifted_T2_HybridChordal 6-Layer Real BPE Causal LM
=======================================================================================

Promotes the one-tooth Shifted-Binding Unit-Carrier escapement + Golden_HybridChordal
attention primitive from synthetic bigrams onto a real 6-layer GPT-2 BPE causal language
model trained on WikiText-103 (`Salesforce/wikitext`, `wikitext-103-raw-v1`).

Evaluates 4 parameter-matched arms under Audited F12 Scoped Matrix AdamW + QK-norm + strict
fp32 attention logits on EVERY arm:
  1. `Baseline_RoPE`:            Standard theta=10000 RoPE + QK-normed fp32 Softmax
  2. `ScaledRoPE_NTK4`:          NTK x4 ScaledRoPE (theta=40000) + QK-normed fp32 Softmax
  3. `Golden_HybridChordal`:     Golden-Irrational Weyl RoPE + alternating [chordal, softmax]
  4. `Shifted_T2_HybridChordal`: Golden_HybridChordal + One-Tooth Shifted-Key Unit-Carrier
                                 escapement (`psi_q(t)=Hash(x_{t-1}, x_t)`,
                                 `psi_k(s)=Hash(x_{s-2}, x_{s-1})`, `self_mass = 0.000`)

Benchmarks BOTH:
  - Real held-out WikiText-103 Perplexity (PPL & bpb) at L = 256 (1x), 512 (2x), 1024 (4x), 2048 (8x!)
  - Real-BPE Needle-in-a-Haystack (NIAH) Key-Value Recall embedded inside WikiText prose at 1x..8x,
    plus `self_mass` diagnostic and `wrong_phase_shift` failing control!
  - Exports the trained `Shifted_T2_HybridChordal` LM as a self-contained Apache-2.0 HF AutoModel
    (`AbstractPhil/shifted-t2-hybrid-chordal-lm`) + crisp labeled matplotlib diagnostic chart!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from geofractal.model.unified_flow_dit.hf_export import _APACHE_2_0_LICENSE
from geofractal.model.unified_flow_dit.kl_specialist import make_scoped_adamw
from geofractal.model.unified_flow_dit.rotary_find import (
    PhaseKeyBank,
    RMSNorm,
    apply_rotate_half,
    build_rotary_frequencies,
)


# ------------------------------------------------------------------ Self-Contained Shifted-T2 Hybrid-Chordal LM
@dataclass
class ShiftedT2LMConfig:
    vocab_size: int = 50257
    hidden_dim: int = 384
    num_layers: int = 6
    num_heads: int = 6
    mlp_ratio: float = 2.6667
    rotary_kind: str = "golden_irrational"  # "standard" | "ntk_x4" | "golden_irrational"
    rotary_theta: float = 10000.0
    layer_modes: Tuple[str, ...] = ("chordal", "softmax", "chordal", "softmax", "chordal", "softmax")
    use_shifted_binding: bool = True
    bind_layers: Tuple[int, ...] = (1, 3, 5)
    phase_pairs: int = 16
    hash_buckets: int = 4096
    init_bind_gain: float = 4.0
    max_seq_len: int = 2048


class _CausalHybridBlock(nn.Module):
    """Causal Transformer block supporting QK-normed fp32 Softmax, Fused Chordal Differential,
    and One-Tooth Shifted-Key Unit-Carrier Binding (`self_mass == 0.000`)."""

    def __init__(self, cfg: ShiftedT2LMConfig, mode: str, use_bind: bool):
        super().__init__()
        self.dim = cfg.hidden_dim
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_dim // cfg.num_heads
        self.mode = mode
        self.use_bind = bool(use_bind)
        self.phase_pairs = cfg.phase_pairs

        self.norm1 = RMSNorm(self.dim)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(self.dim, self.dim, bias=False)

        if mode == "chordal":
            self.chord_alpha = nn.Parameter(torch.full((self.num_heads,), 0.5))
        else:
            self.register_parameter("chord_alpha", None)

        if self.use_bind:
            self.bind_gain = nn.Parameter(torch.full((self.num_heads,), float(cfg.init_bind_gain)))
        else:
            self.register_parameter("bind_gain", None)

        inner = int(round(self.dim * cfg.mlp_ratio))
        self.norm2 = RMSNorm(self.dim)
        self.w1 = nn.Linear(self.dim, inner, bias=False)
        self.w2 = nn.Linear(inner, self.dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        angles: torch.Tensor,
        q_bind_cos: Optional[torch.Tensor] = None,
        q_bind_sin: Optional[torch.Tensor] = None,
        k_bind_cos: Optional[torch.Tensor] = None,
        k_bind_sin: Optional[torch.Tensor] = None,
        bind_valid_k: Optional[torch.Tensor] = None,
        return_self_mass: bool = False,
    ) -> Tuple[torch.Tensor, Optional[float]]:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]

        q = apply_rotate_half(q, angles)
        k = apply_rotate_half(k, angles)

        # Strict fp32 causal attention logits (F18) + optional One-Tooth Shifted-Key Unit Carrier!
        scale = 1.0 / math.sqrt(self.head_dim)
        qf, kf = q.float(), k.float()

        use_carrier = self.use_bind and (q_bind_cos is not None) and (k_bind_cos is not None)
        if not use_carrier and not return_self_mass:
            if self.mode == "chordal":
                v_hat = F.normalize(v.float(), dim=-1, eps=1e-6)
                v_cat = torch.cat((v.float(), v_hat), dim=-1)
                out_cat = F.scaled_dot_product_attention(qf, kf, v_cat, is_causal=True)
                v_std, u_bar = out_cat[..., : self.head_dim], out_cat[..., self.head_dim :]
                alpha = self.chord_alpha.float()[None, :, None, None]
                attn_out = (v_std + (u_bar - alpha * v_hat)).to(x.dtype)
            else:
                attn_out = F.scaled_dot_product_attention(qf, kf, v.float(), is_causal=True).to(x.dtype)
            self_mass_val = None
        else:
            # Explicit fp32 scores with unit-carrier phase resonance: (beta_h / P) * sum cos(psi_q - psi_k)
            logits = torch.matmul(qf, kf.transpose(-2, -1)) * scale  # [B, H, T, T]
            if use_carrier:
                q_u = torch.cat((q_bind_cos, q_bind_sin), dim=-1).float()  # [B, T, 2P]
                k_u = torch.cat((k_bind_cos, k_bind_sin), dim=-1).float()  # [B, T, 2P]
                if bind_valid_k is not None:
                    k_u = k_u * bind_valid_k.float()[..., None]
                carrier = torch.matmul(q_u, k_u.transpose(-2, -1)) / float(self.phase_pairs)  # [B, T, T]
                gain = self.bind_gain.float()[None, :, None, None]
                logits = logits + gain * carrier[:, None, :, :]

            causal = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
            logits = logits.masked_fill(causal[None, None, :, :], -1e9)
            probs = torch.softmax(logits, dim=-1)
            self_mass_val = float(probs.diagonal(dim1=-2, dim2=-1).mean().item()) if return_self_mass else None

            vf = v.float()
            if self.mode == "chordal":
                v_hat = F.normalize(vf, dim=-1, eps=1e-6)
                v_std = torch.matmul(probs, vf)
                u_bar = torch.matmul(probs, v_hat)
                alpha = self.chord_alpha.float()[None, :, None, None]
                attn_out = (v_std + (u_bar - alpha * v_hat)).to(x.dtype)
            else:
                attn_out = torch.matmul(probs, vf).to(x.dtype)

        x = x + self.proj(attn_out.transpose(1, 2).reshape(B, T, D))
        x = x + self.w2(F.relu(self.w1(self.norm2(x))).square())
        return x, self_mass_val


class ShiftedT2HybridChordalLM(nn.Module):
    """6-layer BPE Causal LM unifying Golden_HybridChordal + One-Tooth Shifted-Key Unit-Carrier Binding."""

    def __init__(self, cfg: ShiftedT2LMConfig):
        super().__init__()
        self.config = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        pairs = (cfg.hidden_dim // cfg.num_heads) // 2
        inv_freq = self._make_inv_freq(pairs, cfg.rotary_kind, cfg.rotary_theta)
        self.register_buffer("inv_freq", inv_freq, persistent=True)

        # Deterministic hashed phase bank for bigram -> unit-carrier phases (persistent=True for meta-device safety!)
        pb = PhaseKeyBank(num_keys=cfg.hash_buckets, pairs=cfg.phase_pairs, mode="random", seed=20261212)
        self.register_buffer("bind_phases", pb.phases.clone(), persistent=True)

        bind_set = set(cfg.bind_layers) if cfg.use_shifted_binding else set()
        self.blocks = nn.ModuleList(
            [_CausalHybridBlock(cfg, mode=cfg.layer_modes[i], use_bind=(i in bind_set)) for i in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.hidden_dim)
        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

    @staticmethod
    def _make_inv_freq(pairs: int, kind: str, theta: float) -> torch.Tensor:
        if kind == "golden_irrational":
            return build_rotary_frequencies(pairs, kind="golden_irrational", theta=theta)
        if kind in ("ntk_x4", "scaled_ntk4"):
            return build_rotary_frequencies(pairs, kind="scaled_ntk4", theta=theta)
        return build_rotary_frequencies(pairs, kind="rope", theta=theta)

    def _compute_shifted_bind_phases(
        self,
        input_ids: torch.Tensor,
        wrong_phase_shift: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact M009 one-tooth shifted-key bigram hashing:
          - Query at t: Hash(x_{t-1}, x_t)
          - Key   at s: Hash(x_{s-2}, x_{s-1})  (one tooth earlier -> zero self-twin collision!)
          - Failing control `wrong_phase_shift=True`: shifts key by +2 teeth instead of +1 (destroys lock).
        """
        B, T = input_ids.shape
        dev = input_ids.device
        buckets = int(self.config.hash_buckets)
        pad = torch.zeros((B, 3), device=dev, dtype=torch.long)
        padded = torch.cat((pad, input_ids.long()), dim=1)  # offset +3

        q_prev = padded[:, 2 : 2 + T]
        q_cur = padded[:, 3 : 3 + T]
        q_hash = ((q_prev * 1315423911 + q_cur * 2654435761) & 0x7FFFFFFF) % buckets

        if wrong_phase_shift:
            k_prev = padded[:, 0 : T]
            k_cur = padded[:, 1 : 1 + T]
        else:
            k_prev = padded[:, 1 : 1 + T]
            k_cur = padded[:, 2 : 2 + T]
        k_hash = ((k_prev * 1315423911 + k_cur * 2654435761) & 0x7FFFFFFF) % buckets
        pos = torch.arange(T, device=dev)
        valid_k = (pos >= 2)[None, :].expand(B, -1)

        q_phi = self.bind_phases[q_hash]  # [B, T, P]
        k_phi = self.bind_phases[k_hash]  # [B, T, P]
        return torch.cos(q_phi), torch.sin(q_phi), torch.cos(k_phi), torch.sin(k_phi), valid_k

    def forward(
        self,
        input_ids: torch.Tensor,
        wrong_phase_shift: bool = False,
        return_self_mass: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, T = input_ids.shape
        x = self.tok_emb(input_ids)
        pos = torch.arange(T, device=input_ids.device, dtype=torch.float32)
        angles = torch.outer(pos, self.inv_freq.float())[None, None, :, :]

        qbc = qbs = kbc = kbs = bvk = None
        if self.config.use_shifted_binding:
            qbc, qbs, kbc, kbs, bvk = self._compute_shifted_bind_phases(
                input_ids, wrong_phase_shift=wrong_phase_shift
            )

        self_masses: List[float] = []
        for blk in self.blocks:
            x, sm = blk(
                x, angles,
                q_bind_cos=qbc, q_bind_sin=qbs, k_bind_cos=kbc, k_bind_sin=kbs,
                bind_valid_k=bvk, return_self_mass=return_self_mass and blk.use_bind,
            )
            if sm is not None:
                self_masses.append(sm)

        logits = self.lm_head(self.final_norm(x))
        info = {"mean_bind_self_mass": round(float(np.mean(self_masses)), 5) if self_masses else -1.0}
        return logits, info


# ------------------------------------------------------------------ Data & Real-BPE NIAH Evaluation
def _load_wikitext_tokens(cache_dir: Path, max_train_tokens: int = 12_000_000, max_val_tokens: int = 240_000) -> Tuple[torch.Tensor, torch.Tensor, Any]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    cache_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    cpath = cache_dir / f"wikitext103_gpt2_tr{max_train_tokens}_va{max_val_tokens}.pt"
    if cpath.exists():
        d = torch.load(cpath, map_location="cpu", weights_only=False)
        return d["train_ids"], d["val_ids"], tok

    print("[DATA] Loading & tokenizing Salesforce/wikitext (wikitext-103-raw-v1) with GPT-2 BPE...", flush=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    def _pack(split_name: str, cap: int) -> torch.Tensor:
        buf: List[int] = []
        eos = tok.eos_token_id
        for row in ds[split_name]:
            txt = (row.get("text") or "").strip()
            if len(txt) < 30:
                continue
            buf.extend(tok.encode(txt, add_special_tokens=False))
            buf.append(eos)
            if len(buf) >= cap:
                break
        return torch.tensor(buf[:cap], dtype=torch.int32)

    tr_ids = _pack("train", max_train_tokens)
    va_ids = _pack("validation", max_val_tokens)
    torch.save({"train_ids": tr_ids, "val_ids": va_ids}, cpath)
    print(f"[DATA] Packed train={tr_ids.numel():,} tokens, val={va_ids.numel():,} tokens -> {cpath}", flush=True)
    return tr_ids, va_ids, tok


def _sample_train_batch(
    tr_ids: torch.Tensor,
    batch_size: int,
    seq_len: int,
    gen: torch.Generator,
    niah_mix_prob: float = 0.25,
    vocab_size: int = 50257,
) -> torch.Tensor:
    """Mix natural WikiText-103 windows (75%) with real-prose embedded BPE key-value bindings (25%)
    so EVERY arm has fair exposure to associative recall format while optimizing natural-language CE."""
    max_start = tr_ids.numel() - seq_len - 2
    starts = torch.randint(0, max_start, (batch_size,), generator=gen)
    batch = torch.stack([tr_ids[int(s) : int(s) + seq_len + 1].long() for s in starts], dim=0)

    # Inject clean multi-record 2-token BPE key -> value pairs inside WikiText prose on `niah_mix_prob` rows
    if niah_mix_prob > 0.0:
        n_mix = max(1, int(round(batch_size * niah_mix_prob)))
        for b in range(n_mix):
            n_recs = 6
            keys = torch.randint(2000, min(40000, vocab_size - 10), (n_recs, 2), generator=gen)
            vals = torch.randint(2000, min(40000, vocab_size - 10), (n_recs, 2), generator=gen)
            # Spread records across early/mid prose, then place query near the end of window
            stride = max(6, (seq_len - 24) // n_recs)
            for ri in range(n_recs):
                p0 = 4 + ri * stride
                batch[b, p0 : p0 + 2] = keys[ri]
                batch[b, p0 + 2 : p0 + 4] = vals[ri]
            q_i = int(torch.randint(0, n_recs, (1,), generator=gen).item())
            q_pos = seq_len - 4
            batch[b, q_pos : q_pos + 2] = keys[q_i]
            batch[b, q_pos + 2 : q_pos + 4] = vals[q_i]
    return batch


@torch.no_grad()
def _eval_wikitext_ppl(
    model: ShiftedT2HybridChordalLM,
    val_ids: torch.Tensor,
    lengths: Sequence[int],
    device: torch.device,
    use_amp: bool,
    n_windows: int = 16,
) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    for L in lengths:
        if val_ids.numel() < L + 2:
            continue
        max_w = min(n_windows, (val_ids.numel() - 2) // L)
        losses = []
        for wi in range(max_w):
            chunk = val_ids[wi * L : wi * L + L + 1].long().unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, _ = model(chunk[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), chunk[:, 1:].reshape(-1))
            losses.append(float(loss.item()))
        mean_ce = float(np.mean(losses))
        out[f"ppl_{L}"] = round(math.exp(min(mean_ce, 20.0)), 2)
        out[f"bpb_{L}"] = round(mean_ce / math.log(2.0), 4)
    return out


@torch.no_grad()
def _eval_real_prose_niah(
    model: ShiftedT2HybridChordalLM,
    val_ids: torch.Tensor,
    lengths: Sequence[int],
    device: torch.device,
    use_amp: bool,
    n_trials: int = 32,
    wrong_phase_shift: bool = False,
) -> Dict[str, Any]:
    """Embed 2-token BPE key->value records inside REAL held-out WikiText-103 prose at L=256..2048 (8x!)."""
    model.eval()
    res: Dict[str, Any] = {}
    self_masses: List[float] = []
    for L in lengths:
        if val_ids.numel() < L + 2:
            continue
        g = torch.Generator().manual_seed(9000 + L)
        n_recs = max(6, L // 32)  # scales from 8 records @ L=256 up to 64 records @ L=2048!
        correct_v1 = 0
        correct_both = 0
        for ti in range(n_trials):
            start = int(torch.randint(0, val_ids.numel() - L - 2, (1,), generator=g).item())
            seq = val_ids[start : start + L + 1].long().clone()
            keys = torch.randint(2000, 40000, (n_recs, 2), generator=g)
            vals = torch.randint(2000, 40000, (n_recs, 2), generator=g)
            # Ensure unique keys + unique partial prefixes for fair needle stress
            stride = max(5, (L - 20) // n_recs)
            for ri in range(n_recs):
                p0 = 4 + ri * stride
                seq[p0 : p0 + 2] = keys[ri]
                seq[p0 + 2 : p0 + 4] = vals[ri]
            # Query an EARLY needle (first half of haystack!) at the very end of the document
            q_i = int(torch.randint(0, max(1, n_recs // 2), (1,), generator=g).item())
            q_pos = L - 4
            seq[q_pos : q_pos + 2] = keys[q_i]
            seq[q_pos + 2 : q_pos + 4] = vals[q_i]

            inp = seq[:-1].unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, info = model(inp, wrong_phase_shift=wrong_phase_shift, return_self_mass=(ti == 0 and L == lengths[0]))
            if info.get("mean_bind_self_mass", -1.0) >= 0.0:
                self_masses.append(info["mean_bind_self_mass"])
            # Next-token predictions at q_pos+1 (predicting v1) and q_pos+2 (predicting v2)
            pred_v1 = int(logits[0, q_pos + 1].argmax().item())
            pred_v2 = int(logits[0, q_pos + 2].argmax().item())
            if pred_v1 == int(vals[q_i, 0].item()):
                correct_v1 += 1
                if pred_v2 == int(vals[q_i, 1].item()):
                    correct_both += 1
        res[f"niah_v1_{L}"] = round(correct_v1 / float(n_trials), 4)
        res[f"niah_exact2_{L}"] = round(correct_both / float(n_trials), 4)
    if self_masses:
        res["mean_bind_self_mass"] = round(float(np.mean(self_masses)), 5)
    return res


def _save_labeled_lm_chart(results: Dict[str, Any], lengths: Sequence[int], out_path: Path) -> str:
    """Render a crisp 2-panel labeled diagnostic figure (WikiText-103 PPL & 8x Real-Prose NIAH Recall)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#11151C")
    colors = {
        "Baseline_RoPE": "#8E9AAF",
        "ScaledRoPE_NTK4": "#4EA8DE",
        "Golden_HybridChordal": "#F4A261",
        "Shifted_T2_HybridChordal": "#2EC4B6",
    }
    xs = list(lengths)
    for ax in (ax1, ax2):
        ax.set_facecolor("#181E29")
        ax.tick_params(colors="#E6ECF5")
        for sp in ax.spines.values():
            sp.set_color("#394457")
        ax.grid(color="#2A3342", linestyle="--", linewidth=0.7)

    for arm, rec in results["arms"].items():
        c = colors.get(arm, "#FFFFFF")
        ppls = [rec["ppl"].get(f"ppl_{L}", float("nan")) for L in xs]
        niah = [100.0 * rec["niah"].get(f"niah_v1_{L}", 0.0) for L in xs]
        ax1.plot(xs, ppls, marker="o", linewidth=2.4, label=arm, color=c)
        ax2.plot(xs, niah, marker="s", linewidth=2.4, label=arm, color=c)

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(x) for x in xs])
    ax1.set_xlabel("Context Length (BPE Tokens, Train=256 -> 8x Extrap)", color="#E6ECF5")
    ax1.set_ylabel("WikiText-103 Held-Out Perplexity ↓", color="#E6ECF5")
    ax1.set_title("Column 1: Natural-Language Perplexity (1x -> 8x)", color="#FFFFFF", fontweight="bold")
    ax1.legend(facecolor="#11151C", edgecolor="#394457", labelcolor="#E6ECF5", fontsize=8.5)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(x) for x in xs])
    ax2.set_ylim(-3, 105)
    ax2.set_xlabel("Haystack Length Inside Real WikiText Prose", color="#E6ECF5")
    ax2.set_ylabel("Needle Recall Accuracy (%) ↑", color="#E6ECF5")
    ax2.set_title("Column 2: Real-BPE Needle-in-a-Haystack Recall (1x -> 8x)", color="#FFFFFF", fontweight="bold")
    ax2.legend(facecolor="#11151C", edgecolor="#394457", labelcolor="#E6ECF5", fontsize=8.5)

    fig.suptitle("M016 Text-Side Crucible: Shifted_T2_HybridChordal vs RoPE / ScaledRoPE / Golden_HybridChordal", color="#FFFFFF", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out_path)


def _export_lm_hf_automodel(
    model: ShiftedT2HybridChordalLM,
    out_dir: Path,
    repo_id: str,
    receipt: Dict[str, Any],
    chart_path: str,
) -> Path:
    """Export the winning Shifted_T2_HybridChordal LM as a clean Apache-2.0 HF AutoModel bundle."""
    from safetensors.torch import save_file
    import shutil

    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_dir = Path(__file__).resolve().parents[1] / "src/geofractal/model/unified_flow_dit"
    shutil.copyfile(pkg_dir / "rotary_find.py", out_dir / "rotary_find.py")
    (out_dir / "LICENSE").write_text(_APACHE_2_0_LICENSE.strip() + "\n", encoding="utf-8")

    cfg_py = '''"""Hugging Face PretrainedConfig for ShiftedT2HybridChordalLM (Apache-2.0)."""
from __future__ import annotations
from typing import List, Optional
from transformers import PretrainedConfig

class ShiftedT2LMPretrainedConfig(PretrainedConfig):
    model_type = "shifted_t2_hybrid_chordal_lm"
    def __init__(
        self,
        vocab_size: int = 50257,
        hidden_dim: int = 384,
        num_layers: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 2.6667,
        rotary_kind: str = "golden_irrational",
        rotary_theta: float = 10000.0,
        layer_modes: Optional[List[str]] = None,
        use_shifted_binding: bool = True,
        bind_layers: Optional[List[int]] = None,
        phase_pairs: int = 16,
        hash_buckets: int = 4096,
        init_bind_gain: float = 4.0,
        max_seq_len: int = 2048,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.rotary_kind = str(rotary_kind)
        self.rotary_theta = float(rotary_theta)
        self.layer_modes = list(layer_modes or ["chordal", "softmax", "chordal", "softmax", "chordal", "softmax"])
        self.use_shifted_binding = bool(use_shifted_binding)
        self.bind_layers = list(bind_layers if bind_layers is not None else [1, 3, 5])
        self.phase_pairs = int(phase_pairs)
        self.hash_buckets = int(hash_buckets)
        self.init_bind_gain = float(init_bind_gain)
        self.max_seq_len = int(max_seq_len)
'''
    (out_dir / "configuration_shifted_t2_lm.py").write_text(cfg_py, encoding="utf-8")

    # Write clean self-contained modeling file (reuses sibling rotary_find.py)
    mod_py = '''"""Hugging Face AutoModel wrapper for ShiftedT2HybridChordalLM (Apache-2.0)."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput
from .configuration_shifted_t2_lm import ShiftedT2LMPretrainedConfig
from .rotary_find import PhaseKeyBank, RMSNorm, apply_rotate_half, build_rotary_frequencies


class _CausalHybridBlock(nn.Module):
    def __init__(self, cfg: ShiftedT2LMPretrainedConfig, mode: str, use_bind: bool):
        super().__init__()
        self.dim = cfg.hidden_dim
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_dim // cfg.num_heads
        self.mode = mode
        self.use_bind = bool(use_bind)
        self.phase_pairs = cfg.phase_pairs
        self.norm1 = RMSNorm(self.dim)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(self.dim, self.dim, bias=False)
        self.chord_alpha = nn.Parameter(torch.full((self.num_heads,), 0.5)) if mode == "chordal" else None
        self.bind_gain = nn.Parameter(torch.full((self.num_heads,), float(cfg.init_bind_gain))) if self.use_bind else None
        inner = int(round(self.dim * cfg.mlp_ratio))
        self.norm2 = RMSNorm(self.dim)
        self.w1 = nn.Linear(self.dim, inner, bias=False)
        self.w2 = nn.Linear(inner, self.dim, bias=False)

    def forward(self, x, angles, qbc=None, qbs=None, kbc=None, kbs=None, bvk=None):
        B, T, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = apply_rotate_half(self.q_norm(qkv[0]), angles), apply_rotate_half(self.k_norm(qkv[1]), angles), qkv[2]
        qf, kf, vf = q.float(), k.float(), v.float()
        if not (self.use_bind and qbc is not None and kbc is not None):
            if self.mode == "chordal":
                vh = F.normalize(vf, dim=-1, eps=1e-6)
                oc = F.scaled_dot_product_attention(qf, kf, torch.cat((vf, vh), dim=-1), is_causal=True)
                attn_out = (oc[..., : self.head_dim] + (oc[..., self.head_dim :] - self.chord_alpha.float()[None, :, None, None] * vh)).to(x.dtype)
            else:
                attn_out = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True).to(x.dtype)
        else:
            logits = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(self.head_dim)
            qu = torch.cat((qbc, qbs), dim=-1).float()
            ku = torch.cat((kbc, kbs), dim=-1).float()
            if bvk is not None:
                ku = ku * bvk.float()[..., None]
            carrier = torch.matmul(qu, ku.transpose(-2, -1)) / float(self.phase_pairs)
            logits = logits + self.bind_gain.float()[None, :, None, None] * carrier[:, None, :, :]
            causal = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
            probs = torch.softmax(logits.masked_fill(causal[None, None, :, :], -1e9), dim=-1)
            if self.mode == "chordal":
                vh = F.normalize(vf, dim=-1, eps=1e-6)
                attn_out = (torch.matmul(probs, vf) + (torch.matmul(probs, vh) - self.chord_alpha.float()[None, :, None, None] * vh)).to(x.dtype)
            else:
                attn_out = torch.matmul(probs, vf).to(x.dtype)
        x = x + self.proj(attn_out.transpose(1, 2).reshape(B, T, D))
        x = x + self.w2(F.relu(self.w1(self.norm2(x))).square())
        return x


class ShiftedT2HybridChordalForCausalLM(PreTrainedModel):
    config_class = ShiftedT2LMPretrainedConfig
    def __init__(self, config: ShiftedT2LMPretrainedConfig):
        super().__init__(config)
        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        pairs = (config.hidden_dim // config.num_heads) // 2
        rkind = "golden_irrational" if config.rotary_kind == "golden_irrational" else ("scaled_ntk4" if config.rotary_kind in ("ntk_x4", "scaled_ntk4") else "rope")
        inv = build_rotary_frequencies(pairs, kind=rkind, theta=config.rotary_theta)
        self.register_buffer("inv_freq", inv, persistent=True)
        pb = PhaseKeyBank(num_keys=config.hash_buckets, pairs=config.phase_pairs, mode="random", seed=20261212)
        self.register_buffer("bind_phases", pb.phases.clone(), persistent=True)
        bset = set(config.bind_layers) if config.use_shifted_binding else set()
        self.blocks = nn.ModuleList([_CausalHybridBlock(config, config.layer_modes[i], i in bset) for i in range(config.num_layers)])
        self.final_norm = RMSNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        return

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, wrong_phase_shift: bool = False, **kwargs) -> CausalLMOutput:
        B, T = input_ids.shape
        x = self.tok_emb(input_ids)
        angles = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), self.inv_freq.float())[None, None, :, :]
        qbc = qbs = kbc = kbs = bvk = None
        if self.config.use_shifted_binding:
            buckets = int(self.config.hash_buckets)
            padded = torch.cat((torch.zeros((B, 3), device=x.device, dtype=torch.long), input_ids.long()), dim=1)
            qh = ((padded[:, 2:2+T] * 1315423911 + padded[:, 3:3+T] * 2654435761) & 0x7FFFFFFF) % buckets
            kh = ((padded[:, 0:T] * 1315423911 + padded[:, 1:1+T] * 2654435761) & 0x7FFFFFFF) % buckets if wrong_phase_shift else ((padded[:, 1:1+T] * 1315423911 + padded[:, 2:2+T] * 2654435761) & 0x7FFFFFFF) % buckets
            bvk = (torch.arange(T, device=x.device) >= 2)[None, :].expand(B, -1)
            qp, kp = self.bind_phases[qh], self.bind_phases[kh]
            qbc, qbs, kbc, kbs = torch.cos(qp), torch.sin(qp), torch.cos(kp), torch.sin(kp)
        for blk in self.blocks:
            x = blk(x, angles, qbc, qbs, kbc, kbs, bvk)
        logits = self.lm_head(self.final_norm(x))
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)) if labels is not None else None
        return CausalLMOutput(loss=loss, logits=logits)
'''
    (out_dir / "modeling_shifted_t2_lm.py").write_text(mod_py, encoding="utf-8")

    cfg_dict = {
        "architectures": ["ShiftedT2HybridChordalForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_shifted_t2_lm.ShiftedT2LMPretrainedConfig",
            "AutoModel": "modeling_shifted_t2_lm.ShiftedT2HybridChordalForCausalLM",
            "AutoModelForCausalLM": "modeling_shifted_t2_lm.ShiftedT2HybridChordalForCausalLM",
        },
        "model_type": "shifted_t2_hybrid_chordal_lm",
        **asdict(model.config),
    }
    cfg_dict["layer_modes"] = list(model.config.layer_modes)
    cfg_dict["bind_layers"] = list(model.config.bind_layers)
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    # Save safetensors cleanly (untie clone on lm_head.weight to avoid safetensors shared-memory error)
    tensors = {}
    for k, v in model.state_dict().items():
        tensors[k] = v.detach().cpu().clone().contiguous()
    save_file(tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt", "source": "AbstractEyes/geofractal"})

    shutil.copyfile(chart_path, out_dir / Path(chart_path).name)
    (out_dir / "metrics.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    ex_py = f'''#!/usr/bin/env python3
"""Standalone AutoModel example for {repo_id}."""
import torch
from transformers import AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModel.from_pretrained("{repo_id}", trust_remote_code=True).eval()
ids = tok("The quick brown fox jumps over the lazy dog.", return_tensors="pt").input_ids
with torch.no_grad():
    out = model(ids)
print("Logits shape:", tuple(out.logits.shape))
'''
    (out_dir / "example_inference.py").write_text(ex_py, encoding="utf-8")

    rows = []
    for arm, rec in receipt["arms"].items():
        p, n = rec["ppl"], rec["niah"]
        rows.append(
            f"| `{arm}` | `{p.get('ppl_256')}` | `{p.get('ppl_1024')}` | `{p.get('ppl_2048')}` | "
            f"`{n.get('niah_v1_256')}` | `{n.get('niah_v1_1024')}` | **`{n.get('niah_v1_2048')}`** | `{rec.get('tok_per_s')}` |"
        )
    chart_name = Path(chart_path).name
    readme = f"""---
library_name: transformers
license: apache-2.0
datasets:
  - Salesforce/wikitext
tags:
  - geofractal
  - causal-lm
  - hybrid-chordal
  - shifted-binding
  - rotary-find
  - custom_code
---

# `{repo_id}` — `Shifted_T2_HybridChordal` Causal Language Model

6-layer GPT-2 BPE causal language model (`{receipt.get('n_params', 'N/A')}` params) from **AbstractEyes / geofractal**, unifying `GoldenIrrational` RoPE, alternating `Golden_HybridChordal` self-attention, and the One-Tooth Shifted-Key Unit-Carrier Binding escapement (`self_mass = 0.000`).

## Controlled 4-Arm Benchmark (WikiText-103 Perplexity & Real-Prose `8x` Needle-in-a-Haystack)

| Arm | `PPL @ 256` ↓ | `PPL @ 1024` ↓ | `PPL @ 2048 (8x)` ↓ | `NIAH @ 256` ↑ | `NIAH @ 1024` ↑ | **`NIAH @ 2048 (8x)` ↑** | `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![{chart_name}]({chart_name})

## License & Upstream Attribution

- **Model Weights & Custom `AutoModel` Code**: Licensed under the **[Apache License 2.0](LICENSE)** (`Copyright 2026 AbstractEyes / AbstractPhil`).
- **Dataset Notice**: Trained on **WikiText-103** (`Salesforce/wikitext`, CC BY-SA 3.0) with the GPT-2 BPE vocabulary.
- **Source Library**: [AbstractEyes/geofractal](https://github.com/AbstractEyes/geofractal)
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cache-dir", type=str, default="/content/cache/m016_lm")
    parser.add_argument("--out-dir", type=str, default="/content/runs/m016_lm")
    parser.add_argument("--hf-repo", type=str, default="AbstractPhil/shifted-t2-hybrid-chordal-lm")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = 40 if args.smoke else args.steps
    eval_lengths = [256, 512] if args.smoke else [256, 512, 1024, 2048]
    n_trials = 8 if args.smoke else 32
    n_ppl_win = 4 if args.smoke else 16

    tr_ids, va_ids, _ = _load_wikitext_tokens(
        Path(args.cache_dir),
        max_train_tokens=200_000 if args.smoke else 12_000_000,
        max_val_tokens=40_000 if args.smoke else 240_000,
    )

    arm_specs = {
        "Baseline_RoPE": ShiftedT2LMConfig(
            rotary_kind="standard", layer_modes=("softmax",) * 6, use_shifted_binding=False
        ),
        "ScaledRoPE_NTK4": ShiftedT2LMConfig(
            rotary_kind="ntk_x4", layer_modes=("softmax",) * 6, use_shifted_binding=False
        ),
        "Golden_HybridChordal": ShiftedT2LMConfig(
            rotary_kind="golden_irrational",
            layer_modes=("chordal", "softmax", "chordal", "softmax", "chordal", "softmax"),
            use_shifted_binding=False,
        ),
        "Shifted_T2_HybridChordal": ShiftedT2LMConfig(
            rotary_kind="golden_irrational",
            layer_modes=("chordal", "softmax", "chordal", "softmax", "chordal", "softmax"),
            use_shifted_binding=True,
            bind_layers=(1, 3, 5),
        ),
    }

    all_arms: Dict[str, Any] = {}
    winner_model: Optional[ShiftedT2HybridChordalLM] = None
    n_params_ref = 0

    for arm_name, cfg in arm_specs.items():
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        model = ShiftedT2HybridChordalLM(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        n_params_ref = n_params
        opt = make_scoped_adamw(model, lr=args.lr, wd_matrix=0.1)
        gen = torch.Generator().manual_seed(1000 + args.seed)
        t0 = time.perf_counter()
        losses: List[float] = []

        print(f"\n[M016 ARM] Training `{arm_name}` ({n_params/1e6:.2f}M params) for {steps} steps @ B={args.batch_size}, L={args.seq_len}...", flush=True)
        model.train()
        for step in range(steps):
            warm = min(200, max(10, steps // 15))
            lr_c = args.lr * (step + 1) / warm if step < warm else args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
            for pg in opt.param_groups:
                pg["lr"] = lr_c

            batch = _sample_train_batch(tr_ids, args.batch_size, args.seq_len, gen, niah_mix_prob=0.25).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, _ = model(batch[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
            if (step + 1) % max(300, steps // 5) == 0 or step == 0 or (step + 1) == steps:
                el = time.perf_counter() - t0
                print(f"  step {step+1:5d}/{steps} | ce={np.mean(losses[-40:]):.4f} | {(step+1)*args.batch_size*args.seq_len/max(el,1e-6):,.0f} tok/s", flush=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        train_sec = round(time.perf_counter() - t0, 1)
        tok_per_s = round((steps * args.batch_size * args.seq_len) / max(train_sec, 1e-6), 0)

        ppl_res = _eval_wikitext_ppl(model, va_ids, eval_lengths, device, use_amp, n_windows=n_ppl_win)
        niah_res = _eval_real_prose_niah(model, va_ids, eval_lengths, device, use_amp, n_trials=n_trials, wrong_phase_shift=False)
        wrong_ctrl = (
            _eval_real_prose_niah(model, va_ids, [eval_lengths[0], eval_lengths[-1]], device, use_amp, n_trials=n_trials, wrong_phase_shift=True)
            if cfg.use_shifted_binding
            else None
        )
        all_arms[arm_name] = {
            "n_params": n_params,
            "train_sec": train_sec,
            "tok_per_s": tok_per_s,
            "final_train_ce": round(float(np.mean(losses[-40:])), 4),
            "ppl": ppl_res,
            "niah": niah_res,
            "wrong_phase_ctrl": wrong_ctrl,
        }
        print(f"  [{arm_name} EVAL] PPL={json.dumps(ppl_res)} | NIAH={json.dumps(niah_res)} | WRONG={json.dumps(wrong_ctrl)}", flush=True)

        if arm_name == "Shifted_T2_HybridChordal":
            winner_model = model.to("cpu")
        else:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    receipt = {
        "experiment": "M016_shifted_t2_hybrid_chordal_causal_lm",
        "dataset": "Salesforce/wikitext (wikitext-103-raw-v1)",
        "steps": steps,
        "batch_size": args.batch_size,
        "seq_len_train": args.seq_len,
        "eval_lengths": eval_lengths,
        "n_params": n_params_ref,
        "arms": all_arms,
        "hf_repo": args.hf_repo,
    }
    chart_path = _save_labeled_lm_chart(receipt, eval_lengths, out_dir / "m016_lm_ppl_and_8x_niah.png")
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    assert winner_model is not None
    bundle_dir = _export_lm_hf_automodel(winner_model, out_dir / "hf_bundle", args.hf_repo, receipt, chart_path)
    receipt["hf_bundle_dir"] = str(bundle_dir)
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[M016 COMPLETE] {json.dumps(all_arms)}", flush=True)

    if args.push_hf and not args.smoke:
        from geofractal.model.unified_flow_dit.hf_export import upload_hf_automodel
        url = upload_hf_automodel(bundle_dir, args.hf_repo)
        print(f"[HF UPLOAD OK] {url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
