#!/usr/bin/env python3
"""
CUDA-Accelerated C001 SEG 3,000-Step Tie-Breaker (Closing M008's CPU Caveat)
============================================================================

Runs the exact M008 SEG (shifted-compartment MARK-counting + offset lookup) benchmark on GPU
for 3,000 steps per arm x 2 seeds, evaluating L=128 -> 256 -> 512 -> 1024 extrapolation with:
  - Mandatory QK-norm (RMSNorm per head) + fp32 attention logits
  - Audited F12 Scoped Matrix AdamW (wd=0.1 on 2D linear transport/readout, wd=0.0 elsewhere)
  - SquaredReLU FFN (parameter-matched across all arms)
  - Failing control (`none`) + pure QK-norm softmax (`ScaledNTK4`, `GoldenIrrational`) vs
    alternating Hybrid Chordal (`NTK4_HybridChordal`, `Golden_HybridChordal`) vs `Golden_AllChordal`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import zlib
from pathlib import Path
from typing import Dict, List

if int(os.environ.get("OMP_NUM_THREADS", "0") or 0) == 0:
    os.environ["OMP_NUM_THREADS"] = str(min(16, os.cpu_count() or 4))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from geofractal.model.unified_flow_dit.rotary_find import build_rotary_frequencies

C = 32
BOS, MARK = 32, 33
QR0, NR = 34, 24
QS0, NS, NSR = QR0 + NR, 4, 15
VOCAB = QS0 + NS * NSR  # 118
SEG_W = NSR + 1         # 16
PRE_MAX = 20


def crc(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) & 0x7FFFFFFF


def gen_seg(B: int, L: int, g: torch.Generator, device: torch.device) -> Dict[str, torch.Tensor]:
    assert L >= 1 + PRE_MAX + NS * SEG_W + 8
    P_pre = torch.randint(0, PRE_MAX + 1, (B,), generator=g)
    x = torch.randint(0, C, (B, L), generator=g)
    x[:, 0] = BOS
    t = torch.arange(L)[None, :].expand(B, L)
    start = (1 + P_pre)[:, None]
    rel = t - start
    in_block = (rel >= 0) & (rel < NS * SEG_W)
    x = torch.where(in_block & (rel % SEG_W == 0), torch.full_like(x, MARK), x)
    qstart = start + NS * SEG_W
    isq = t >= qstart
    s = torch.randint(0, NS, (B, L), generator=g)
    r = torch.randint(0, NSR, (B, L), generator=g)
    src = (start + s * SEG_W + 1 + r).clamp(max=L - 1)
    tgt = torch.gather(x, 1, src)
    x = torch.where(isq, QS0 + s * NSR + r, x)
    y = torch.where(isq, tgt, torch.full_like(x, -100))
    return {
        "x": x.to(device, non_blocking=True),
        "y": y.to(device, non_blocking=True),
        "pos": t.to(device, non_blocking=True),
    }


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


def apply_rope_half(t: torch.Tensor, freqs: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    P = freqs.shape[-1]
    ang = pos[:, None, :, None].float() * freqs[None, None, None, :].float()
    c, s = ang.cos(), ang.sin()
    a, b = t[..., :P].float(), t[..., P:].float()
    return torch.cat([a * c - b * s, a * s + b * c], dim=-1).to(t.dtype)


class CrucibleBlock(nn.Module):
    def __init__(self, d: int, h: int, freqs: torch.Tensor | None, mode: str = "softmax"):
        super().__init__()
        self.h = h
        self.hd = d // h
        self.mode = mode
        self.ln1 = RMSNorm(d)
        self.ln2 = RMSNorm(d)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.w1 = nn.Linear(d, 4 * d, bias=False)
        self.w2 = nn.Linear(4 * d, d, bias=False)
        if freqs is not None:
            self.register_buffer("freqs", freqs.float().clone(), persistent=False)
        else:
            self.freqs = None
        if mode == "chordal":
            self.chord_alpha = nn.Parameter(torch.ones(1, h, 1, 1))

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, S, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        if self.freqs is not None:
            q = apply_rope_half(q, self.freqs, pos)
            k = apply_rope_half(k, self.freqs, pos)
        if self.mode == "chordal":
            v_hat = F.normalize(v.float(), dim=-1, eps=1e-6)
            u_bar = F.scaled_dot_product_attention(q.float(), k.float(), v_hat, is_causal=True)
            a = (u_bar - self.chord_alpha.float() * v_hat).to(x.dtype)
        else:
            a = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True).to(x.dtype)
        x = x + self.o(a.transpose(1, 2).reshape(B, S, D))
        h = F.relu(self.w1(self.ln2(x))).square()
        return x + self.w2(h)


class CrucibleNet(nn.Module):
    def __init__(self, freqs: torch.Tensor | None, layer_modes: List[str], d: int = 64, h: int = 2):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList([CrucibleBlock(d, h, freqs, mode=m) for m in layer_modes])
        self.lnf = RMSNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, sel: torch.Tensor, return_erank: bool = False):
        h = self.emb(x)
        eranks = []
        for blk in self.blocks:
            h = blk(h, pos)
            if return_erank:
                m = h.detach().float().reshape(-1, h.shape[-1])
                m = m - m.mean(dim=0, keepdim=True)
                sv = torch.linalg.svdvals(m)
                e = sv.pow(2)
                p = e / e.sum().clamp_min(1e-30)
                p = p[p > 1e-30]
                eranks.append(float(torch.exp(-(p * p.log()).sum())))
        logits = self.head(self.lnf(h[sel]))
        if return_erank:
            return logits, eranks
        return logits


def make_scoped_adamw(model: nn.Module, lr: float, wd_matrix: float = 0.1) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd_matrix}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.98),
        eps=1e-8,
    )


def lr_schedule(step: int, total: int, base_lr: float, warm: int = 120) -> float:
    if step < warm:
        return base_lr * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


@torch.no_grad()
def eval_seg(net: nn.Module, L: int, device: torch.device, n_batches: int = 8, B: int = 16, compute_erank: bool = False):
    net.eval()
    g = torch.Generator().manual_seed(crc(f"SEG|eval|{L}"))
    hits = []
    erank_accum = None
    for bi in range(n_batches):
        bt = gen_seg(B, L, g, device)
        sel = bt["y"] >= 0
        if compute_erank and bi == 0:
            logits, ers = net(bt["x"], bt["pos"], sel, return_erank=True)
            erank_accum = [round(e, 2) for e in ers]
        else:
            logits = net(bt["x"], bt["pos"], sel, return_erank=False)
        hits.append((logits.argmax(-1) == bt["y"][sel]).float().cpu())
    net.train()
    return {"acc": float(torch.cat(hits).mean()), "eranks": erank_accum}


def train_and_eval_arm(
    arm_name: str,
    freqs: torch.Tensor | None,
    layer_modes: List[str],
    seed: int,
    steps: int,
    batch_size: int,
    device: torch.device,
    lr: float = 3e-3,
) -> Dict:
    torch.manual_seed(crc(f"{arm_name}|SEG|s{seed}"))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(crc(f"{arm_name}|SEG|s{seed}"))
    net = CrucibleNet(freqs, layer_modes, d=64, h=2).to(device)
    opt = make_scoped_adamw(net, lr=lr, wd_matrix=0.1)
    g = torch.Generator().manual_seed(crc(f"data|SEG|s{seed}"))

    warm = min(120, max(10, steps // 10))
    t0 = time.perf_counter()
    losses = []
    spikes = 0
    prev_loss = None
    milestones = {}
    check_pts = {s for s in (500, 1000, 1500, 2000, 3000) if s <= steps}

    for step in range(1, steps + 1):
        cur_lr = lr_schedule(step - 1, steps, lr, warm=warm)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        bt = gen_seg(batch_size, 128, g, device)
        sel = bt["y"] >= 0
        logits = net(bt["x"], bt["pos"], sel)
        loss = F.cross_entropy(logits.float(), bt["y"][sel])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        lv = float(loss.item())
        losses.append(lv)
        if prev_loss is not None and step > 100 and (lv - prev_loss) > 0.35:
            spikes += 1
        prev_loss = lv
        if step in check_pts:
            m128 = eval_seg(net, 128, device, n_batches=4, B=16)["acc"]
            milestones[str(step)] = round(m128, 4)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    s128 = eval_seg(net, 128, device, n_batches=8, B=16, compute_erank=True)
    s256 = eval_seg(net, 256, device, n_batches=6, B=16)
    s512 = eval_seg(net, 512, device, n_batches=4, B=16)
    s1024 = eval_seg(net, 1024, device, n_batches=2, B=8)
    return {
        "arm": arm_name,
        "seed": seed,
        "steps": steps,
        "final_loss": round(float(np.mean(losses[-20:])), 4),
        "spikes": spikes,
        "elapsed_sec": round(elapsed, 2),
        "ms_per_step": round((elapsed / max(1, steps)) * 1000.0, 2),
        "SEG_128": round(s128["acc"], 4),
        "SEG_256": round(s256["acc"], 4),
        "SEG_512": round(s512["acc"], 4),
        "SEG_1024": round(s1024["acc"], 4),
        "milestones_128": milestones,
        "eranks_L1_L4": s128["eranks"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", type=str, default="1,2")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=str, default="/content/runs/c001_seg_gpu.json" if Path("/content").exists() else "runs/c001_seg_gpu.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.smoke:
        args.steps = min(args.steps, 20)
        seeds = [seeds[0]]

    w_ntk4 = build_rotary_frequencies(pairs=16, kind="scaled_ntk4")
    w_golden = build_rotary_frequencies(pairs=16, kind="golden_irrational")
    roster = [
        ("none", None, ["softmax"] * 4),
        ("ScaledNTK4", w_ntk4, ["softmax"] * 4),
        ("GoldenIrrational", w_golden, ["softmax"] * 4),
        ("NTK4_HybridChordal", w_ntk4, ["chordal", "softmax", "chordal", "softmax"]),
        ("Golden_HybridChordal", w_golden, ["chordal", "softmax", "chordal", "softmax"]),
        ("Golden_AllChordal", w_golden, ["chordal"] * 4),
    ]

    print(
        f"[C001 SEG GPU] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), "
        f"steps={args.steps}, B={args.batch_size}, seeds={seeds}",
        flush=True,
    )
    t_all = time.perf_counter()
    runs = []
    for arm_name, freqs, modes in roster:
        arm_runs = []
        for s in seeds:
            r = train_and_eval_arm(arm_name, freqs, modes, seed=s, steps=args.steps, batch_size=args.batch_size, device=device)
            arm_runs.append(r)
            runs.append(r)
        m128 = np.mean([r["SEG_128"] for r in arm_runs])
        m256 = np.mean([r["SEG_256"] for r in arm_runs])
        m512 = np.mean([r["SEG_512"] for r in arm_runs])
        m1024 = np.mean([r["SEG_1024"] for r in arm_runs])
        s1024 = np.std([r["SEG_1024"] for r in arm_runs])
        ms = np.mean([r["ms_per_step"] for r in arm_runs])
        print(
            f"  {arm_name:22s} | SEG 128={m128:.3f} | 256={m256:.3f} | 512={m512:.3f} | "
            f"1024={m1024:.3f} (±{s1024:.3f}) | ms/st={ms:4.2f} | erank={arm_runs[0]['eranks_L1_L4']}",
            flush=True,
        )

    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seeds": seeds,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "runs": runs,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[DONE] Saved C001 SEG GPU results to {out_path} ({payload['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
