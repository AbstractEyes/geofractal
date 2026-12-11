"""
Turn-Key Training & Compositional Evaluation Harness for UnifiedFlowDiT
=======================================================================

Two-stage scientific-method pipeline ready for RTX 4090 / RunPod GPU (and fast CPU --smoke):
  - Stage 1: Train uniform Rectified Flow DiT trunk (GoldenIrrational + Alternating Hybrid
             Chordal/Softmax + Explicit Unit-Carrier Rotary FIND) on a multi-object spatial
             layout benchmark (4-9 objects bound to explicit grid cells — the exact failure
             mode where frozen Lucia 2B scored 0.20-0.40) using linear x0 structural loss,
             Audited F12 Scoped Matrix AdamW, and Post-Hoc EMA (pHEMA, g=4/8/16).
  - Stage 2: Freeze trunk, verify exact 0.0 zero-birth, attach zero-born E10 specialist(s),
             and train WITH off-domain flow-KL abstention (plus a matched NO-ABSTENTION
             failing control) to prove in-domain adaptation + near-zero off-domain drift +
             exact 0.0 code-path skip toggle.
  - Built-in causal failing controls: FIND_ON vs FIND_OFF vs WRONG_PHASE, exact turn/binding
    verification, pHEMA vs last-weights comparison, and optional HF Hub artifact shipping.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .flow_dit import PostHocEMA, UnifiedFlowDiT, UnifiedFlowDiTConfig
from .kl_specialist import make_scoped_adamw, off_domain_flow_abstention_loss
from .rotary_find import PhaseKeyBank


@dataclass
class TrainerConfig:
    """Configuration for 2-stage UnifiedFlowDiT training & verification."""

    grid_size: int = 4           # 4x4 = 16 patches (or 8x8 = 64 patches on GPU)
    patch_side: int = 4          # pixels per patch side -> patch_dim = 3 * patch_side^2
    hidden_dim: int = 128
    cond_dim: int = 64
    num_layers: int = 6
    num_heads: int = 4
    rotary_kind: str = "golden_irrational"
    hybrid_chordal: bool = True
    phase_pairs: int = 16
    init_find_gain: float = 12.0
    n_slots: int = 16            # worded cell layout slots (e.g. 4x4 cell grid)
    active_objects: int = 6      # 6 distinct colored/shaped objects per scene!
    # Stage 1 (Base Trunk)
    stage1_steps: int = 600
    batch_size: int = 32
    lr: float = 3e-3
    wd_matrix: float = 0.1
    x0_weight: float = 0.25
    # Stage 2 (Frozen-Trunk Zero-Born Specialist)
    stage2_steps: int = 250
    specialist_lr: float = 3e-3
    lambda_abs: float = 3.0
    # Eval & Sampling
    eval_batches: int = 4
    euler_steps: int = 16
    euler_power: float = 1.5
    seed: int = 1
    strict_fp32: bool = True
    out_dir: str = "runs/unified_flow_dit"
    save_hf_bundle: bool = True
    hf_repo_id: str = "AbstractPhil/unified-flow-dit-golden-hybrid-8x8"

    @property
    def patch_dim(self) -> int:
        return 3 * self.patch_side * self.patch_side


class MultiObjectSpatialLayoutGenerator:
    """Deterministic multi-object spatial layout scene generator (RGB patches in [-1, 1]).

    Each scene places `active_objects` distinct colored geometric shapes (circle, diamond,
    square, cross) into randomly chosen cells of a `grid_size x grid_size` canvas.
    Conditioning stream `cond` provides `n_slots` cell concept descriptors in SHUFFLED order,
    paired with explicit `PhaseKeyBank` keys so the DiT MUST use the Unit-Carrier Rotary FIND
    bus to route each shuffled concept descriptor to its exact target spatial patch!

    Domains:
      - 'base':       neutral background + colored geometric shapes
      - 'specialist': adds a distinct high-contrast rim/invert highlight on occupied cells
                      (tests frozen-trunk zero-born adaptation + off-domain flow-KL abstention)
    """

    def __init__(self, grid_size: int = 4, patch_side: int = 4, cond_dim: int = 64, phase_pairs: int = 16):
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size
        self.patch_side = patch_side
        self.patch_dim = 3 * patch_side * patch_side
        self.cond_dim = cond_dim
        self.phase_bank = PhaseKeyBank(num_keys=self.num_patches + 32, pairs=phase_pairs, mode="random", seed=20261211)

        # Precompute 4 non-empty distinct shape masks of size (patch_side, patch_side)
        if patch_side == 2:
            masks = torch.tensor(
                [
                    [[1.0, 1.0], [1.0, 1.0]],  # 0: full block
                    [[1.0, 0.0], [0.0, 1.0]],  # 1: diagonal
                    [[1.0, 1.0], [0.0, 0.0]],  # 2: top bar
                    [[1.0, 0.0], [1.0, 0.0]],  # 3: left bar
                ],
                dtype=torch.float32,
            )
        else:
            step = 1.0 / float(patch_side)
            coords = torch.linspace(-1.0 + step, 1.0 - step, patch_side)
            yy, xx = torch.meshgrid(coords, coords, indexing="ij")
            r2 = xx.pow(2) + yy.pow(2)
            l1 = xx.abs() + yy.abs()
            masks = torch.stack(
                [
                    (r2 <= 0.68).float(),                                # 0: disk
                    (l1 <= 0.95).float(),                                # 1: diamond
                    ((xx.abs() <= 0.68) & (yy.abs() <= 0.68)).float(),   # 2: square
                    ((xx.abs() <= 0.42) | (yy.abs() <= 0.42)).float(),   # 3: cross
                ],
                dim=0,
            )  # (4, P, P)
        assert (masks.sum(dim=(1, 2)) > 0).all(), "All shape masks must be non-empty"
        self.shape_masks = masks

        # Palette: vivid distinct RGB colors in [-0.9, +0.9]
        self.palette = torch.tensor(
            [
                [0.90, -0.70, -0.70],   # crimson
                [-0.70, 0.85, -0.60],   # emerald
                [-0.65, -0.55, 0.92],   # cobalt
                [0.92, 0.78, -0.70],    # amber
                [0.85, -0.65, 0.85],    # violet
                [-0.70, 0.85, 0.85],    # cyan
                [0.90, 0.30, -0.75],    # orange
                [0.88, 0.88, 0.85],     # ivory
            ],
            dtype=torch.float32,
        )

        # Fixed orthonormal projection from 9-d semantic descriptor (occ, r, g, b, 4-way shape, domain) -> cond_dim
        gen = torch.Generator().manual_seed(9001)
        q, _ = torch.linalg.qr(torch.randn(cond_dim, 16, generator=gen))
        self.desc_proj = q[:, :9].contiguous()  # (cond_dim, 9)

    def sample_batch(
        self,
        batch_size: int,
        active_objects: int,
        domain: str,
        gen: torch.Generator,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        N = self.num_patches
        K = min(active_objects, N)
        P = self.patch_side

        # Fully vectorized batch generation (eliminates CPU loop bottleneck on GPU)
        cells = torch.rand((batch_size, N), generator=gen).argsort(dim=1)[:, :K]  # (B, K) unique cells
        colors = torch.randint(0, len(self.palette), (batch_size, K), generator=gen)
        shapes = torch.randint(0, 4, (batch_size, K), generator=gen)

        cols = self.palette[colors]            # (B, K, 3)
        masks = self.shape_masks[shapes]       # (B, K, P, P)
        dom_flag = 1.0 if domain == "specialist" else -1.0

        if domain == "specialist":
            bg = torch.tensor([0.75, 0.65, -0.25], dtype=torch.float32).view(1, 1, 3, 1, 1)
            fg = (-cols).clamp(-0.95, 0.95)[:, :, :, None, None]
        else:
            bg = torch.full((1, 1, 3, 1, 1), -0.80, dtype=torch.float32)
            fg = cols[:, :, :, None, None]
        obj_patches = bg * (1.0 - masks[:, :, None, :, :]) + fg * masks[:, :, None, :, :]  # (B, K, 3, P, P)

        x0 = torch.full((batch_size, N, 3, P, P), -0.80, dtype=torch.float32)
        x0.scatter_(1, cells[:, :, None, None, None].expand(-1, -1, 3, P, P), obj_patches)

        occupied = torch.zeros((batch_size, N), dtype=torch.bool)
        occupied.scatter_(1, cells, torch.ones((batch_size, K), dtype=torch.bool))

        descs = torch.zeros((batch_size, N, 9), dtype=torch.float32)
        descs[:, :, 8] = dom_flag
        obj_descs = torch.zeros((batch_size, K, 9), dtype=torch.float32)
        obj_descs[:, :, 0] = 1.0
        obj_descs[:, :, 1:4] = cols
        obj_descs[:, :, 4:8] = F.one_hot(shapes, num_classes=4).float()
        obj_descs[:, :, 8] = dom_flag
        descs.scatter_(1, cells[:, :, None].expand(-1, -1, 9), obj_descs)

        # CRITICAL: Shuffle conditioning slot order per sample!
        slot_perm = torch.rand((batch_size, N), generator=gen).argsort(dim=1)  # (B, N)
        shuffled_descs = torch.gather(descs, 1, slot_perm[:, :, None].expand(-1, -1, 9))
        cond = shuffled_descs @ self.desc_proj.T  # (B, N, cond_dim)

        q_ids = torch.arange(N)[None].expand(batch_size, -1)
        q_phases = self.phase_bank.lookup(q_ids)
        k_phases = self.phase_bank.lookup(slot_perm)
        wrong_k_phases = self.phase_bank.lookup((slot_perm + 1) % N)

        return {
            "x0": x0.reshape(batch_size, N, self.patch_dim).to(device, non_blocking=True),
            "cond": cond.to(device, non_blocking=True),
            "query_phases": q_phases.to(device, non_blocking=True),
            "key_phases": k_phases.to(device, non_blocking=True),
            "wrong_key_phases": wrong_k_phases.to(device, non_blocking=True),
            "occupied": occupied.to(device, non_blocking=True),
        }


def patches_to_image_grid(x_patches: torch.Tensor, grid_size: int, patch_side: int) -> np.ndarray:
    """Convert (B, H*W, 3*P*P) in [-1, 1] -> (B, H*P, W*P, 3) uint8 numpy images."""
    B = x_patches.shape[0]
    imgs = x_patches.detach().cpu().float().clamp(-1.0, 1.0)
    imgs = imgs.view(B, grid_size, grid_size, 3, patch_side, patch_side)
    imgs = imgs.permute(0, 1, 4, 2, 5, 3).reshape(B, grid_size * patch_side, grid_size * patch_side, 3)
    return ((imgs + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).numpy()


def save_comparison_sheet(
    gt_imgs: np.ndarray,
    gen_on: np.ndarray,
    gen_off: np.ndarray,
    out_path: Path,
) -> Optional[str]:
    """Save side-by-side PNG comparison sheet [GT | FIND_ON | FIND_OFF] if Pillow is installed."""
    try:
        from PIL import Image
    except ImportError:
        return None
    n = min(6, gt_imgs.shape[0])
    rows = []
    for i in range(n):
        gap = np.full((gt_imgs.shape[1], 2, 3), 255, dtype=np.uint8)
        row = np.concatenate([gt_imgs[i], gap, gen_on[i], gap, gen_off[i]], axis=1)
        rows.append(row)
    grid = np.concatenate(rows, axis=0)
    # Upscale 4x nearest-neighbor so small 16x16 / 32x32 grids are crisp
    img = Image.fromarray(grid).resize((grid.shape[1] * 4, grid.shape[0] * 4), Image.NEAREST)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return str(out_path)


def _cosine_lr(step: int, total: int, base_lr: float) -> float:
    warm = max(10, total // 10)
    if step < warm:
        return base_lr * float(step + 1) / float(warm)
    p = float(step - warm) / float(max(1, total - warm))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


class UnifiedFlowDiTTrainer:
    """Two-stage trainer with built-in failing controls, pHEMA, and frozen-trunk KL abstention."""

    def __init__(self, cfg: TrainerConfig, device: Optional[torch.device] = None):
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if cfg.strict_fp32 and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        torch.manual_seed(cfg.seed)
        modes = (
            tuple("chordal" if (i % 2 == 0 and cfg.num_layers > 1) else "softmax" for i in range(cfg.num_layers))
            if cfg.hybrid_chordal
            else tuple(["softmax"] * cfg.num_layers)
        )
        find_layers = tuple(i for i in range(cfg.num_layers) if (i % 2 == 1) or cfg.num_layers <= 2)
        self.model_cfg = UnifiedFlowDiTConfig(
            patch_dim=cfg.patch_dim,
            hidden_dim=cfg.hidden_dim,
            cond_dim=cfg.cond_dim,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            rotary_kind=cfg.rotary_kind,
            layer_modes=modes,
            find_layers=find_layers,
            phase_pairs=cfg.phase_pairs,
            init_find_gain=cfg.init_find_gain,
        )
        self.model = UnifiedFlowDiT(self.model_cfg).to(self.device)
        self.phema = PostHocEMA(self.model, gammas=(4.0, 8.0, 16.0))
        self.data = MultiObjectSpatialLayoutGenerator(
            grid_size=cfg.grid_size,
            patch_side=cfg.patch_side,
            cond_dim=cfg.cond_dim,
            phase_pairs=cfg.phase_pairs,
        )

    @torch.no_grad()
    def evaluate_stage1(self, use_phema: bool = True, gamma: float = 8.0) -> Dict[str, float]:
        """Evaluate Stage 1 multi-object spatial binding WITH failing controls (FIND_OFF & WRONG_PHASE)."""
        self.model.eval()
        ctx = self.phema.apply_shadow(self.model, gamma=gamma) if (use_phema and self.phema.step > 0) else _null_ctx(self.model)
        H = W = self.cfg.grid_size
        gen = torch.Generator().manual_seed(77700 + self.cfg.seed)

        mse_on, mse_off, mse_wrong = [], [], []
        occ_mse_on, occ_mse_off, occ_mse_wrong = [], [], []
        sample_viz = None

        with ctx:
            for bi in range(self.cfg.eval_batches):
                bt = self.data.sample_batch(min(16, self.cfg.batch_size), self.cfg.active_objects, "base", gen, self.device)
                noise = torch.randn(bt["x0"].shape, generator=gen).to(self.device)
                pred_on = self.model.front_loaded_euler_sample(
                    noise, H, W, steps=self.cfg.euler_steps, power=self.cfg.euler_power,
                    cond=bt["cond"], query_phases=bt["query_phases"], key_phases=bt["key_phases"],
                    find_enabled=True, active_specialists=[],
                )
                pred_off = self.model.front_loaded_euler_sample(
                    noise, H, W, steps=self.cfg.euler_steps, power=self.cfg.euler_power,
                    cond=bt["cond"], query_phases=bt["query_phases"], key_phases=bt["key_phases"],
                    find_enabled=False, active_specialists=[],
                )
                pred_wrong = self.model.front_loaded_euler_sample(
                    noise, H, W, steps=self.cfg.euler_steps, power=self.cfg.euler_power,
                    cond=bt["cond"], query_phases=bt["query_phases"], key_phases=bt["wrong_key_phases"],
                    find_enabled=True, active_specialists=[],
                )
                x0 = bt["x0"]
                occ = bt["occupied"]
                mse_on.append(F.mse_loss(pred_on, x0).item())
                mse_off.append(F.mse_loss(pred_off, x0).item())
                mse_wrong.append(F.mse_loss(pred_wrong, x0).item())
                occ_mse_on.append(F.mse_loss(pred_on[occ], x0[occ]).item())
                occ_mse_off.append(F.mse_loss(pred_off[occ], x0[occ]).item())
                occ_mse_wrong.append(F.mse_loss(pred_wrong[occ], x0[occ]).item())
                if bi == 0:
                    sample_viz = (x0, pred_on, pred_off)

        self.model.train()
        out = {
            "find_on_mse": round(float(np.mean(mse_on)), 5),
            "find_off_mse": round(float(np.mean(mse_off)), 5),
            "wrong_phase_mse": round(float(np.mean(mse_wrong)), 5),
            "occ_find_on_mse": round(float(np.mean(occ_mse_on)), 5),
            "occ_find_off_mse": round(float(np.mean(occ_mse_off)), 5),
            "occ_wrong_phase_mse": round(float(np.mean(occ_mse_wrong)), 5),
            "find_lift_ratio": round(float(np.mean(occ_mse_off) / max(np.mean(occ_mse_on), 1e-8)), 2),
        }
        return out, sample_viz

    def run(self) -> Dict:
        t0 = time.perf_counter()
        out_dir = Path(self.cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        H = W = self.cfg.grid_size

        # ---------------- STAGE 1: BASE TRUNK ----------------
        opt = make_scoped_adamw(self.model, lr=self.cfg.lr, wd_matrix=self.cfg.wd_matrix)
        gen = torch.Generator().manual_seed(1000 + self.cfg.seed)
        s1_losses = []
        self.model.train()
        for step in range(self.cfg.stage1_steps):
            lr = _cosine_lr(step, self.cfg.stage1_steps, self.cfg.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            bt = self.data.sample_batch(self.cfg.batch_size, self.cfg.active_objects, "base", gen, self.device)
            res = self.model.rectified_flow_loss(
                bt["x0"], H, W, cond=bt["cond"], query_phases=bt["query_phases"], key_phases=bt["key_phases"],
                x0_weight=self.cfg.x0_weight, find_enabled=True, active_specialists=[],
            )
            opt.zero_grad(set_to_none=True)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            self.phema.update(self.model)
            s1_losses.append(float(res["loss"].item()))

        s1_phema, viz = self.evaluate_stage1(use_phema=True, gamma=8.0)
        s1_last, _ = self.evaluate_stage1(use_phema=False)

        sheet_path = None
        if viz is not None:
            sheet_path = save_comparison_sheet(
                patches_to_image_grid(viz[0], H, self.cfg.patch_side),
                patches_to_image_grid(viz[1], H, self.cfg.patch_side),
                patches_to_image_grid(viz[2], H, self.cfg.patch_side),
                out_dir / f"stage1_phema_seed{self.cfg.seed}.png",
            )

        # Load pHEMA g=8 shadow into trunk permanently before freezing for Stage 2!
        with torch.no_grad():
            sd = self.model.state_dict()
            for k, sh in self.phema.shadows[8.0].items():
                sd[k].copy_(sh.to(sd[k].dtype))

        # ---------------- STAGE 2: FROZEN-TRUNK ZERO-BORN SPECIALISTS ----------------
        self.model.freeze_trunk()
        self.model.eval()
        spec_layers = list(range(self.cfg.num_layers))

        # Verify bit-exact 0.0 zero-birth on a fixed probe batch
        probe_gen = torch.Generator().manual_seed(99900 + self.cfg.seed)
        probe_base = self.data.sample_batch(12, self.cfg.active_objects, "base", probe_gen, self.device)
        probe_spec = self.data.sample_batch(12, self.cfg.active_objects, "specialist", probe_gen, self.device)
        probe_noise = torch.randn(probe_base["x0"].shape, generator=probe_gen).to(self.device)
        probe_t = torch.full((12,), 0.5, device=self.device)
        xt_base = 0.5 * probe_base["x0"] + 0.5 * probe_noise
        xt_spec = 0.5 * probe_spec["x0"] + 0.5 * probe_noise

        with torch.no_grad():
            v_trunk_base, _ = self.model(
                xt_base, probe_t, H, W, cond=probe_base["cond"],
                query_phases=probe_base["query_phases"], key_phases=probe_base["key_phases"], active_specialists=[]
            )
            v_trunk_spec, _ = self.model(
                xt_spec, probe_t, H, W, cond=probe_spec["cond"],
                query_phases=probe_spec["query_phases"], key_phases=probe_spec["key_phases"], active_specialists=[]
            )

        def _train_spec(name: str, lambda_abs: float) -> Dict[str, float]:
            self.model.attach_specialist(name, layer_indices=spec_layers, hidden_mult=2.0, use_find_cross_attn=True)
            # Zero-birth check
            with torch.no_grad():
                v_born, _ = self.model(
                    xt_base, probe_t, H, W, cond=probe_base["cond"],
                    query_phases=probe_base["query_phases"], key_phases=probe_base["key_phases"], active_specialists=[name]
                )
                zero_birth_err = float((v_born - v_trunk_base).abs().max().item())

            self.model.unfreeze_specialist(name)
            sopt = make_scoped_adamw(self.model.specialists[name], lr=self.cfg.specialist_lr, wd_matrix=self.cfg.wd_matrix)
            sg = torch.Generator().manual_seed(5000 + self.cfg.seed)

            for step in range(self.cfg.stage2_steps):
                lr = _cosine_lr(step, self.cfg.stage2_steps, self.cfg.specialist_lr)
                for pg in sopt.param_groups:
                    pg["lr"] = lr
                bt_in = self.data.sample_batch(self.cfg.batch_size, self.cfg.active_objects, "specialist", sg, self.device)
                loss = self.model.rectified_flow_loss(
                    bt_in["x0"], H, W, cond=bt_in["cond"], query_phases=bt_in["query_phases"],
                    key_phases=bt_in["key_phases"], x0_weight=self.cfg.x0_weight, active_specialists=[name],
                )["loss"]
                if lambda_abs > 0.0:
                    bt_off = self.data.sample_batch(self.cfg.batch_size, self.cfg.active_objects, "base", sg, self.device)
                    t_off = torch.rand(self.cfg.batch_size, generator=sg).clamp(0.02, 0.98).to(self.device)
                    n_off = torch.randn(bt_off["x0"].shape, generator=sg).to(self.device)
                    xt_off = (1.0 - t_off[:, None, None]) * bt_off["x0"] + t_off[:, None, None] * n_off
                    with torch.no_grad():
                        vb, _ = self.model(
                            xt_off, t_off, H, W, cond=bt_off["cond"],
                            query_phases=bt_off["query_phases"], key_phases=bt_off["key_phases"], active_specialists=[]
                        )
                    va, _ = self.model(
                        xt_off, t_off, H, W, cond=bt_off["cond"],
                        query_phases=bt_off["query_phases"], key_phases=bt_off["key_phases"], active_specialists=[name]
                    )
                    loss = loss + off_domain_flow_abstention_loss(
                        va, vb, torch.ones(self.cfg.batch_size, dtype=torch.bool, device=self.device), lambda_abs=lambda_abs
                    )
                sopt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.specialists[name].parameters(), 1.0)
                sopt.step()

            # Evaluate in-domain improvement, off-domain velocity drift, and exact 0.0 toggle skip!
            with torch.no_grad():
                v_in, _ = self.model(
                    xt_spec, probe_t, H, W, cond=probe_spec["cond"],
                    query_phases=probe_spec["query_phases"], key_phases=probe_spec["key_phases"], active_specialists=[name]
                )
                v_off, _ = self.model(
                    xt_base, probe_t, H, W, cond=probe_base["cond"],
                    query_phases=probe_base["query_phases"], key_phases=probe_base["key_phases"], active_specialists=[name]
                )
                self.model.set_specialist_scale(name, 0.0)
                v_toggled_off, _ = self.model(
                    xt_base, probe_t, H, W, cond=probe_base["cond"],
                    query_phases=probe_base["query_phases"], key_phases=probe_base["key_phases"], active_specialists=[name]
                )
                self.model.set_specialist_scale(name, 1.0)

            v_tgt_spec = probe_noise - probe_spec["x0"]
            return {
                "zero_birth_max_err": zero_birth_err,
                "toggle_off_max_err": float((v_toggled_off - v_trunk_base).abs().max().item()),
                "trunk_in_domain_v_mse": round(F.mse_loss(v_trunk_spec, v_tgt_spec).item(), 5),
                "spec_in_domain_v_mse": round(F.mse_loss(v_in, v_tgt_spec).item(), 5),
                "off_domain_drift_mse": round(F.mse_loss(v_off, v_trunk_base).item(), 6),
            }

        spec_abstain = _train_spec("specialist_kl_abstain", lambda_abs=self.cfg.lambda_abs)
        spec_no_abs = _train_spec("specialist_no_abstain_ctrl", lambda_abs=0.0)
        # Detach failing control before saving/exporting so the published checkpoint holds only clean weights
        if "specialist_no_abstain_ctrl" in self.model.specialists:
            del self.model.specialists["specialist_no_abstain_ctrl"]
            self.model.specialist_scales.pop("specialist_no_abstain_ctrl", None)

        drift_reduction = round(
            spec_no_abs["off_domain_drift_mse"] / max(spec_abstain["off_domain_drift_mse"], 1e-12), 2
        )

        receipt = {
            "config": asdict(self.cfg),
            "device": str(self.device),
            "n_trunk_params": sum(p.numel() for n, p in self.model.named_parameters() if not n.startswith("specialists.")),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "stage1": {
                "final_train_loss": round(float(np.mean(s1_losses[-20:])), 5),
                "phema_g8": s1_phema,
                "last_weights": s1_last,
                "comparison_sheet": sheet_path,
            },
            "stage2": {
                "with_kl_abstention": spec_abstain,
                "without_abstention_ctrl": spec_no_abs,
                "off_domain_drift_reduction_x": drift_reduction,
            },
        }
        (out_dir / f"receipt_seed{self.cfg.seed}.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

        if self.cfg.save_hf_bundle:
            from .hf_export import export_hf_automodel

            bundle_dir = out_dir / f"hf_bundle_seed{self.cfg.seed}"
            imgs = [sheet_path] if sheet_path else []
            export_hf_automodel(
                self.model,
                bundle_dir,
                grid_size=self.cfg.grid_size,
                patch_side=self.cfg.patch_side,
                active_objects=self.cfg.active_objects,
                receipt=receipt,
                repo_id=self.cfg.hf_repo_id,
                image_files=imgs,
            )
            receipt["hf_bundle_dir"] = str(bundle_dir)
            (out_dir / f"receipt_seed{self.cfg.seed}.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

        return receipt


class _null_ctx:
    def __init__(self, obj):
        self.obj = obj

    def __enter__(self):
        return self.obj

    def __exit__(self, *args):
        return False
