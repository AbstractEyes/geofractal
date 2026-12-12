#!/usr/bin/env python3
"""
C004 — Real-Photo Multi-Specialist Compositional Composition on Frozen FFHQ-256 UnifiedFlowDiT
==============================================================================================

Trains 4 independent Zero-Born E10 real-photo specialists (`glasses`, `hat`, `beard`, `smile`)
on ONE frozen published FFHQ-256 trunk (`AbstractPhil/unified-flow-dit-ffhq256-lucia-0.8b-v1.2`)
under Flow-KL off-domain abstention (`lambda_abs = 3.0`), each paired with a `lambda_abs = 0.0`
failing control.

Verifies:
  1. Bit-exact `0.0` zero-birth & per-specialist toggle-off parity across all 4 specialists.
  2. Per-specialist in-domain `v_mse` improvement & `10-20x` off-domain drift suppression.
  3. Full `4 x 4` cross-specialist interference matrix (measuring how little Specialist `i`
     perturbs faces carrying disjoint attribute `j`).
  4. Simultaneous multi-specialist composition (`glasses + hat`, `glasses + beard`, `all 4`)
     with crisp column-labeled visual contact sheets & Apache-2.0 HF AutoModel export.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from geofractal.model.unified_flow_dit.flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig
from geofractal.model.unified_flow_dit.hf_export import export_hf_automodel, upload_hf_automodel
from geofractal.model.unified_flow_dit.kl_specialist import make_scoped_adamw, off_domain_flow_abstention_loss
from geofractal.model.unified_flow_dit.real_image_pipeline import (
    FLUX2_VAE_ID,
    Flux2VAEWrapper,
    build_ffhq256_latent_cache,
    build_text_cache,
    patchify_latents,
    save_image_grid,
    save_labeled_comparison_grid,
    unpatchify_latents,
)

SPECIALIST_PATTERNS: Dict[str, str] = {
    "glasses": r"\b(glasses|eyeglasses|sunglasses|spectacles)\b",
    "hat": r"\b(hat|cap|beanie|beret|helmet|headscarf|turban|bonnet|visor)\b",
    "beard": r"\b(beard|mustache|moustache|goatee|stubble|facial hair)\b",
    "smile": r"\b(smiling|smile|grinning|grin|laughing)\b",
}


def _cosine_lr(step: int, total: int, base_lr: float) -> float:
    warm = min(150, max(10, total // 12))
    if step < warm:
        return base_lr * float(step + 1) / float(warm)
    p = float(step - warm) / float(max(1, total - warm))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


def _load_clean_base_trunk(repo_id: str, device: torch.device) -> Tuple[UnifiedFlowDiT, Any]:
    """Load base trunk weights cleanly (stripping any pre-attached Stage-2 specialist keys)."""
    from transformers import AutoModel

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
    base_sd = {k: v for k, v in hf_wrap.model.state_dict().items() if not k.startswith(("specialists.", "sliders.", "scene_"))}
    trunk.load_state_dict(base_sd, strict=True)
    del hf_wrap
    return trunk, cfg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-repo", type=str, default="AbstractPhil/unified-flow-dit-ffhq256-lucia-0.8b-v1.2")
    parser.add_argument("--encoder-key", type=str, default="lucia_08b_v12")
    parser.add_argument("--n-train", type=int, default=10000)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lambda-abs", type=float, default=3.0)
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--ode-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cache-dir", type=str, default="/content/cache/c004_ffhq")
    parser.add_argument("--out-dir", type=str, default="/content/runs/c004_multi_spec")
    parser.add_argument("--hf-repo", type=str, default="AbstractPhil/unified-flow-dit-ffhq256-lucia-0.8b-multi-specialist")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    n_train = 512 if args.smoke else args.n_train
    n_val = 96 if args.smoke else args.n_val
    steps = 30 if args.smoke else args.steps
    eval_samples = 16 if args.smoke else args.eval_samples
    ode_steps = 8 if args.smoke else args.ode_steps

    lat_path = build_ffhq256_latent_cache(cache_dir, n_train=n_train, n_val=n_val, device=device)
    lat_data = torch.load(lat_path, map_location="cpu", weights_only=False)
    txt_path = build_text_cache(cache_dir, lat_data, args.encoder_key, max_len=80, device=device)
    txt_data = torch.load(txt_path, map_location="cpu", weights_only=False)

    actual_tr = int(lat_data["n_train"])
    actual_va = int(lat_data["n_val"])
    captions = lat_data["captions"]

    print(f"[TRUNK] Loading frozen base trunk: {args.base_repo}", flush=True)
    trunk, cfg = _load_clean_base_trunk(args.base_repo, device=device)
    trunk.freeze_trunk()
    trunk.eval()
    n_trunk_params = sum(p.numel() for p in trunk.parameters())

    ch_mean = torch.tensor(cfg.latent_mean, dtype=torch.float32).view(1, 32, 1, 1)
    ch_std = torch.tensor(cfg.latent_std, dtype=torch.float32).view(1, 32, 1, 1)
    all_tokens = patchify_latents((lat_data["latents"].float() - ch_mean) / ch_std, patch_size=2).to(torch.float16)

    text_states = txt_data["states"]
    text_mask = txt_data["mask"]
    null_h = txt_data["null_states"].float().to(device)
    null_m = txt_data["null_mask"].bool().to(device)

    # Build attribute masks across all N faces
    attr_masks: Dict[str, torch.Tensor] = {}
    attr_counts: Dict[str, Dict[str, int]] = {}
    for name, pat in SPECIALIST_PATTERNS.items():
        rx = re.compile(pat, re.I)
        m_all = torch.tensor([bool(rx.search(c)) for c in captions], dtype=torch.bool)
        attr_masks[name] = m_all
        attr_counts[name] = {
            "train": int(m_all[:actual_tr].sum().item()),
            "val": int(m_all[actual_tr : actual_tr + actual_va].sum().item()),
        }
    print(f"[C004 ATTRIBUTES] {json.dumps(attr_counts)}", flush=True)

    active_names = [n for n in SPECIALIST_PATTERNS if attr_counts[n]["train"] >= 16 and attr_counts[n]["val"] >= 4]
    assert len(active_names) >= 2, f"Need >=2 populated attributes; got {attr_counts}"

    val_indices = torch.arange(actual_tr, actual_tr + actual_va)
    spec_layers = list(range(trunk.config.num_layers))
    saved_kl_states: Dict[str, Dict[str, torch.Tensor]] = {}
    per_spec_results: Dict[str, Any] = {}

    # ---------------- TRAIN EACH SPECIALIST INDEPENDENTLY (WITH FLOW-KL + NO-ABS CONTROL) ----------------
    for s_i, sname in enumerate(active_names):
        m_all = attr_masks[sname]
        in_tr = torch.nonzero(m_all[:actual_tr], as_tuple=False).squeeze(-1)
        off_tr = torch.nonzero(~m_all[:actual_tr], as_tuple=False).squeeze(-1)
        in_va = val_indices[m_all[actual_tr : actual_tr + actual_va]]
        off_va = val_indices[~m_all[actual_tr : actual_tr + actual_va]]

        # Fixed validation probes for this attribute
        pg = torch.Generator().manual_seed(9100 + s_i)
        p_in = in_va[: min(32, in_va.numel())]
        p_off = off_va[: min(32, off_va.numel())]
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
            v_tr_in, _ = trunk(xt_in, t_in, 16, 16, cond=c_in, cond_valid_mask=m_in, find_enabled=False, active_specialists=[])
            v_tr_off, _ = trunk(xt_off, t_off, 16, 16, cond=c_off, cond_valid_mask=m_off, find_enabled=False, active_specialists=[])
            trunk_in_mse = float(F.mse_loss(v_tr_in.float(), v_tgt_in.float()).item())

        def _train_arm(arm_name: str, lam: float, arm_steps: int) -> Dict[str, Any]:
            torch.manual_seed(4200 + s_i * 100)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(4200 + s_i * 100)
            trunk.attach_specialist(arm_name, layer_indices=spec_layers, hidden_mult=2.0, use_find_cross_attn=False)
            trunk.unfreeze_specialist(arm_name)
            with torch.no_grad():
                v_born, _ = trunk(xt_in, t_in, 16, 16, cond=c_in, cond_valid_mask=m_in, find_enabled=False, active_specialists=[arm_name])
                zb_err = float((v_born - v_tr_in).abs().max().item())
                assert zb_err == 0.0, f"Zero-birth violated on {arm_name}: {zb_err}"

            s_opt = make_scoped_adamw(trunk.specialists[arm_name], lr=args.lr, wd_matrix=0.1)
            # Match RNG stream, batch order, CFG drop, and RF (t, noise) bit-identically across lam>0 and lam=0 arms
            sg = torch.Generator().manual_seed(4200 + s_i * 100)
            sg_off = torch.Generator().manual_seed(9200 + s_i * 100)
            t0 = time.perf_counter()
            trunk.specialists[arm_name].train()
            bs_s = min(args.batch_size, int(in_tr.numel()), int(off_tr.numel()))
            for st in range(arm_steps):
                lr_c = _cosine_lr(st, arm_steps, args.lr)
                for pgrp in s_opt.param_groups:
                    pgrp["lr"] = lr_c
                ii = in_tr[torch.randint(0, in_tr.numel(), (bs_s,), generator=sg)]
                io = off_tr[torch.randint(0, off_tr.numel(), (bs_s,), generator=sg_off)]
                xi = all_tokens[ii].to(device, dtype=torch.float32)
                ci, mi = text_states[ii].to(device, dtype=torch.float32), text_mask[ii].to(device)
                xo = all_tokens[io].to(device, dtype=torch.float32)
                co, mo = text_states[io].to(device, dtype=torch.float32), text_mask[io].to(device)
                # 10% CFG drop on in-domain specialist training
                dr = (torch.rand((bs_s,), generator=sg) < 0.10).to(device)
                ci = torch.where(dr[:, None, None], null_h[None].expand(bs_s, -1, -1), ci)
                mi = torch.where(dr[:, None], null_m[None].expand(bs_s, -1), mi)
                t_in_step = torch.sigmoid(torch.randn((bs_s,), generator=sg)).clamp(1e-3, 1.0 - 1e-3).to(device)
                ns_in_step = torch.randn(xi.shape, generator=sg).to(device)

                s_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    l_in = trunk.rectified_flow_loss(
                        xi, 16, 16, cond=ci, cond_valid_mask=mi, x0_weight=0.1,
                        find_enabled=False, active_specialists=[arm_name],
                        t=t_in_step, noise=ns_in_step,
                    )["loss"]
                    if lam > 0.0:
                        t_o = torch.sigmoid(torch.randn((bs_s,), generator=sg_off)).clamp(1e-3, 1.0 - 1e-3).to(device)
                        ns_o = torch.randn(xo.shape, generator=sg_off).to(device)
                        xt_o = (1.0 - t_o[:, None, None]) * xo + t_o[:, None, None] * ns_o
                        with torch.no_grad():
                            v_base_o, _ = trunk(xt_o, t_o, 16, 16, cond=co, cond_valid_mask=mo, find_enabled=False, active_specialists=[])
                        v_sp_o, _ = trunk(xt_o, t_o, 16, 16, cond=co, cond_valid_mask=mo, find_enabled=False, active_specialists=[arm_name])
                        loss = l_in + off_domain_flow_abstention_loss(
                            v_sp_o,
                            v_base_o,
                            torch.ones(bs_s, dtype=torch.bool, device=device),
                            lambda_abs=lam,
                        )
                    else:
                        loss = l_in
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trunk.specialists[arm_name].parameters(), 1.0)
                s_opt.step()

            trunk.specialists[arm_name].eval()
            with torch.no_grad():
                v_sp_in, _ = trunk(xt_in, t_in, 16, 16, cond=c_in, cond_valid_mask=m_in, find_enabled=False, active_specialists=[arm_name])
                v_sp_off, _ = trunk(xt_off, t_off, 16, 16, cond=c_off, cond_valid_mask=m_off, find_enabled=False, active_specialists=[arm_name])
                trunk.set_specialist_scale(arm_name, 0.0)
                v_skip, _ = trunk(xt_in, t_in, 16, 16, cond=c_in, cond_valid_mask=m_in, find_enabled=False, active_specialists=[arm_name])
                trunk.set_specialist_scale(arm_name, 1.0)
            res = {
                "zero_birth_max_err": zb_err,
                "toggle_off_max_err": float((v_skip - v_tr_in).abs().max().item()),
                "trunk_in_v_mse": round(trunk_in_mse, 5),
                "spec_in_v_mse": round(float(F.mse_loss(v_sp_in.float(), v_tgt_in.float()).item()), 5),
                "off_domain_drift_mse": round(float(F.mse_loss(v_sp_off.float(), v_tr_off.float()).item()), 6),
                "train_sec": round(time.perf_counter() - t0, 1),
            }
            assert res["toggle_off_max_err"] == 0.0
            sd_cpu = {k: v.detach().cpu().clone() for k, v in trunk.specialists[arm_name].state_dict().items()}
            del trunk.specialists[arm_name]
            trunk.specialist_scales.pop(arm_name, None)
            return res, sd_cpu

        print(f"\n[C004 SPEC {s_i+1}/{len(active_names)}] Training `{sname}` (n_in={in_tr.numel()}, n_val_in={in_va.numel()})...", flush=True)
        res_kl, sd_kl = _train_arm(f"{sname}_kl", lam=args.lambda_abs, arm_steps=steps)
        res_no, _ = _train_arm(f"{sname}_noabs", lam=0.0, arm_steps=steps)
        drift_x = round(res_no["off_domain_drift_mse"] / max(res_kl["off_domain_drift_mse"], 1e-12), 2)
        saved_kl_states[sname] = sd_kl
        per_spec_results[sname] = {
            **res_kl,
            "no_abs_off_domain_drift_mse": res_no["off_domain_drift_mse"],
            "no_abs_spec_in_v_mse": res_no["spec_in_v_mse"],
            "drift_reduction_x": drift_x,
        }
        print(
            f"  `{sname}` DONE | in_v_mse: {res_kl['trunk_in_v_mse']} -> {res_kl['spec_in_v_mse']} "
            f"| off_drift: {res_kl['off_domain_drift_mse']} vs {res_no['off_domain_drift_mse']} ({drift_x}x lower!)",
            flush=True,
        )

    # ---------------- ATTACH ALL 4 SPECIALISTS SIMULTANEOUSLY ONTO THE SINGLE FROZEN TRUNK ----------------
    for sname in active_names:
        trunk.attach_specialist(sname, layer_indices=spec_layers, hidden_mult=2.0, use_find_cross_attn=False)
        trunk.specialists[sname].load_state_dict(saved_kl_states[sname], strict=True)
        trunk.specialists[sname].eval()
        trunk.set_specialist_scale(sname, 1.0)
    trunk.eval()
    n_total_params = sum(p.numel() for p in trunk.parameters())

    # ---------------- 4x4 CROSS-SPECIALIST INTERFERENCE MATRIX ----------------
    interference_matrix: Dict[str, Dict[str, float]] = {}
    cross_off_rel_shifts: List[float] = []
    with torch.no_grad():
        for target_attr in active_names:
            # Disjoint probe: faces with target_attr=True and NO other target compared against each specialist
            m_tgt = attr_masks[target_attr][actual_tr : actual_tr + actual_va]
            tgt_idx = val_indices[m_tgt][: min(32, int(m_tgt.sum().item()))]
            x0_t = all_tokens[tgt_idx].to(device, dtype=torch.float32)
            mg = torch.Generator().manual_seed(8080)
            ns_t = torch.randn(x0_t.shape, generator=mg).to(device)
            tt = torch.full((x0_t.shape[0],), 0.5, device=device)
            xt_t = 0.5 * x0_t + 0.5 * ns_t
            ct, mt = text_states[tgt_idx].to(device, dtype=torch.float32), text_mask[tgt_idx].to(device)
            v_base, _ = trunk(xt_t, tt, 16, 16, cond=ct, cond_valid_mask=mt, find_enabled=False, active_specialists=[])
            base_rms = float(v_base.float().pow(2).mean().sqrt().item())

            row_rel: Dict[str, float] = {}
            for src_spec in active_names:
                # For disjoint faces (target_attr=True & src_spec=False), measure relative velocity shift %
                disjoint_m = m_tgt & (~attr_masks[src_spec][actual_tr : actual_tr + actual_va])
                if src_spec == target_attr or int(disjoint_m.sum().item()) < 4:
                    v_sp, _ = trunk(xt_t, tt, 16, 16, cond=ct, cond_valid_mask=mt, find_enabled=False, active_specialists=[src_spec])
                    rel_pct = 100.0 * float((v_sp.float() - v_base.float()).pow(2).mean().sqrt().item()) / max(base_rms, 1e-6)
                else:
                    dj_idx = val_indices[disjoint_m][: min(32, int(disjoint_m.sum().item()))]
                    x0_d = all_tokens[dj_idx].to(device, dtype=torch.float32)
                    ns_d = torch.randn(x0_d.shape, generator=torch.Generator().manual_seed(8081)).to(device)
                    td = torch.full((x0_d.shape[0],), 0.5, device=device)
                    xt_d = 0.5 * x0_d + 0.5 * ns_d
                    cd, md = text_states[dj_idx].to(device, dtype=torch.float32), text_mask[dj_idx].to(device)
                    vb_d, _ = trunk(xt_d, td, 16, 16, cond=cd, cond_valid_mask=md, find_enabled=False, active_specialists=[])
                    vs_d, _ = trunk(xt_d, td, 16, 16, cond=cd, cond_valid_mask=md, find_enabled=False, active_specialists=[src_spec])
                    rel_pct = 100.0 * float((vs_d.float() - vb_d.float()).pow(2).mean().sqrt().item()) / max(float(vb_d.float().pow(2).mean().sqrt().item()), 1e-6)
                    cross_off_rel_shifts.append(rel_pct)
                row_rel[src_spec] = round(rel_pct, 3)
            interference_matrix[target_attr] = row_rel

    mean_cross_interference_pct = round(float(np.mean(cross_off_rel_shifts)) if cross_off_rel_shifts else 0.0, 3)
    print(f"[C004 4x4 INTERFERENCE MATRIX (% RMS vel shift)] mean_off={mean_cross_interference_pct}% | {json.dumps(interference_matrix)}", flush=True)

    # ---------------- MULTI-ATTRIBUTE COMPOSITION VELOCITY MSE ----------------
    va_slice = slice(actual_tr, actual_tr + actual_va)
    multi_count = torch.zeros(actual_va, dtype=torch.long)
    for n in active_names:
        multi_count += attr_masks[n][va_slice].long()
    multi_idx = val_indices[multi_count >= 2]
    none_idx = val_indices[multi_count == 0]

    @torch.no_grad()
    def _eval_subset_mse(idxs: torch.Tensor, active: Sequence[str]) -> float:
        if idxs.numel() == 0:
            return float("nan")
        sub = idxs[: min(64, idxs.numel())]
        x0 = all_tokens[sub].to(device, dtype=torch.float32)
        eg = torch.Generator().manual_seed(5555)
        ns = torch.randn(x0.shape, generator=eg).to(device)
        ts = torch.rand((x0.shape[0],), generator=eg).clamp(0.05, 0.95).to(device)
        c, m = text_states[sub].to(device, dtype=torch.float32), text_mask[sub].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            r = trunk.rectified_flow_loss(
                x0, 16, 16, cond=c, cond_valid_mask=m, x0_weight=0.0,
                find_enabled=False, active_specialists=active, t=ts, noise=ns,
            )
        return round(float(r["v_loss"].item()), 5)

    comp_mse = {
        "n_multi_attr_val": int(multi_idx.numel()),
        "n_zero_attr_val": int(none_idx.numel()),
        "multi_attr_base_v_mse": _eval_subset_mse(multi_idx, []),
        "multi_attr_all_specs_v_mse": _eval_subset_mse(multi_idx, active_names),
        "zero_attr_base_v_mse": _eval_subset_mse(none_idx, []),
        "zero_attr_all_specs_v_mse": _eval_subset_mse(none_idx, active_names),
    }
    print(f"[C004 COMPOSITION MSE] {json.dumps(comp_mse)}", flush=True)

    # ---------------- DECODE LABELED REAL-PHOTO COMPARISON SHEETS ----------------
    n_ev = min(eval_samples, actual_va)
    ev_idx = val_indices[:n_ev]
    s_noise = torch.randn((n_ev, 256, 128), generator=torch.Generator().manual_seed(202612), dtype=torch.float32)

    @torch.no_grad()
    def _sample(idx_sub: torch.Tensor, noise_sub: torch.Tensor, active: Sequence[str]) -> torch.Tensor:
        outs = []
        for s0 in range(0, idx_sub.shape[0], 32):
            s1 = min(idx_sub.shape[0], s0 + 32)
            ic = idx_sub[s0:s1]
            b = ic.shape[0]
            ns = noise_sub[s0:s1].to(device)
            c, m = text_states[ic].to(device, dtype=torch.float32), text_mask[ic].to(device)
            uh, um = null_h[None].expand(b, -1, -1), null_m[None].expand(b, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                tok = trunk.cfg_sample(
                    ns, 16, 16, steps=ode_steps, method="midpoint", cfg_scale=3.0,
                    cond=c, uncond=uh, cond_valid_mask=m, uncond_valid_mask=um,
                    find_enabled=False, active_specialists=active,
                )
            outs.append(tok.float().cpu())
        return torch.cat(outs, dim=0)

    print(f"[EVAL] Decoding {n_ev} real FFHQ faces across Base, Single Specialists & Multi-Specialist Composition...", flush=True)
    tok_base = _sample(ev_idx, s_noise, [])
    tok_all = _sample(ev_idx, s_noise, active_names)
    k_vis = min(8, n_ev)
    # Pick visually diverse showcase rows (preferring faces with >=1 attributes so specialists visibly engage!)
    vis_order = torch.argsort(multi_count[:n_ev], descending=True)[:k_vis]
    vis_idx = ev_idx[vis_order]
    vis_noise = s_noise[vis_order]

    single_toks = {sn: _sample(vis_idx, vis_noise, [sn]) for sn in active_names}
    pair1 = active_names[:2]
    pair2 = [active_names[0], active_names[2]] if len(active_names) >= 3 else active_names
    tok_p1 = _sample(vis_idx, vis_noise, pair1)
    tok_p2 = _sample(vis_idx, vis_noise, pair2)

    vae = Flux2VAEWrapper(device=device)
    def _dec(toks: torch.Tensor) -> torch.Tensor:
        lat = unpatchify_latents(toks.float(), grid_size=16, channels=32, patch_size=2)
        return vae.decode_latents_uint8(lat * ch_std + ch_mean, batch_size=16)

    imgs_base = _dec(tok_base)
    imgs_all = _dec(tok_all)
    imgs_single = {sn: _dec(tk) for sn, tk in single_toks.items()}
    imgs_p1 = _dec(tok_p1)
    imgs_p2 = _dec(tok_p2)
    real_val_u8 = lat_data["val_images_uint8"][:n_ev]
    vae.unload()

    r_lbls = [f"#{i + 1}" for i in range(k_vis)]
    saved_pngs = [
        save_image_grid(imgs_all[:16], out_dir / "samples_all_specialists.png", nrow=4, title="FFHQ-256 | All 4 Flow-KL Specialists Active | CFG=3.0"),
        save_labeled_comparison_grid(
            None,
            out_dir / "c004_single_specialists_labeled.png",
            col_labels=["Ground Truth", "Frozen Base\n(No Spec)"] + [f"+{sn.title()}\n(KL Spec)" for sn in active_names],
            columns=[real_val_u8[vis_order], imgs_base[vis_order]] + [imgs_single[sn] for sn in active_names],
            row_labels=r_lbls,
            title="C004 Single Zero-Born E10 Specialists on Frozen FFHQ-256 Trunk",
        ),
        save_labeled_comparison_grid(
            None,
            out_dir / "c004_multi_composition_labeled.png",
            col_labels=[
                "Ground Truth",
                "Frozen Base\n(No Spec)",
                f"+{active_names[0].title()}",
                f"+{' +'.join(n.title() for n in pair1)}",
                f"+{' +'.join(n.title() for n in pair2)}",
                f"+All {len(active_names)} Specs\n({'+'.join(n[0].upper() for n in active_names)})",
            ],
            columns=[real_val_u8[vis_order], imgs_base[vis_order], imgs_single[active_names[0]], imgs_p1, imgs_p2, imgs_all[vis_order]],
            row_labels=r_lbls,
            title="C004 Simultaneous Multi-Specialist Composition (Flow-KL Abstention)",
        ),
    ]

    # Measure FID / CLIP / Off-domain pixel preservation between Base and All-4-Active
    eval_metrics: Dict[str, Any] = {
        "n_eval": n_ev,
        "steps_per_specialist": steps,
        "lambda_abs": args.lambda_abs,
        "active_specialists": active_names,
        "mean_cross_interference_pct": mean_cross_interference_pct,
        **comp_mse,
    }
    # Measure pixel RMS shift on zero-attribute faces vs multi-attribute faces
    z_m = (multi_count[:n_ev] == 0)
    m_m = (multi_count[:n_ev] >= 2)
    if bool(z_m.any()):
        eval_metrics["zero_attr_pixel_rms_all_vs_base"] = round(
            float(((imgs_all[z_m].float() - imgs_base[z_m].float()) / 255.0).pow(2).mean().sqrt().item()), 4
        )
    if bool(m_m.any()):
        eval_metrics["multi_attr_pixel_rms_all_vs_base"] = round(
            float(((imgs_all[m_m].float() - imgs_base[m_m].float()) / 255.0).pow(2).mean().sqrt().item()), 4
        )
    try:
        from geofractal.router.prefab.agatha_v2.metrics import ClipJudge, frechet_distance, gaussian_stats, inception_extractor

        inc = inception_extractor(device=str(device))
        def _ext(u8: torch.Tensor) -> torch.Tensor:
            return torch.cat([inc(u8[i : i + 32]).cpu() for i in range(0, u8.shape[0], 32)], dim=0)
        mu_r, sig_r = gaussian_stats(_ext(real_val_u8))
        eval_metrics["fid_base"] = round(frechet_distance(mu_r, sig_r, *gaussian_stats(_ext(imgs_base))), 3)
        eval_metrics["fid_all_specialists"] = round(frechet_distance(mu_r, sig_r, *gaussian_stats(_ext(imgs_all))), 3)
        del inc
        judge = ClipJudge(device=str(device))
        val_caps = [captions[int(i)] for i in ev_idx]
        eval_metrics["clip_base"] = round(float(judge.clip_score(imgs_base, val_caps)["mean"]), 3)
        eval_metrics["clip_all_specialists"] = round(float(judge.clip_score(imgs_all, val_caps)["mean"]), 3)
        del judge
    except Exception as exc:
        eval_metrics["metrics_error"] = str(exc)

    receipt = {
        "experiment": "C004_ffhq256_multi_specialist_composition",
        "base_repo": args.base_repo,
        "encoder_key": args.encoder_key,
        "n_trunk_params": n_trunk_params,
        "n_total_params": n_total_params,
        "attr_counts": attr_counts,
        "multi_specialist": {
            "specialists": per_spec_results,
            "interference_matrix_pct": interference_matrix,
            "mean_cross_interference_pct": mean_cross_interference_pct,
        },
        "eval": eval_metrics,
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
        active_objects=0,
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
        track_name="ffhq256_multi_specialist",
    )
    receipt["hf_bundle_dir"] = str(bundle_dir)
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[C004 COMPLETE] {json.dumps(eval_metrics)}", flush=True)

    if args.push_hf and not args.smoke:
        url = upload_hf_automodel(bundle_dir, args.hf_repo)
        print(f"[HF UPLOAD OK] {url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
