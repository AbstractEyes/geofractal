"""Comprehensive parity, negative-guidance, and torch.compile tests for geofractal speed upgrades."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pytest
import torch

from geofractal.model.unified_flow_dit import (
    CoreImprint3DConfig,
    CoreImprint3DEncoder,
    LuciaSceneDocumentEncoderConfig,
    PhaseKeyBank,
    PostHocEMA,
    SceneBlobBridgeConfig,
    StaticConditioningCache,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    apply_calibrated_guidance,
    configure_fp8_interior_blocks,
    export_hf_automodel,
    format_avoid_prompt,
)


def _full_organ_dit(seed: int = 123, fast_sdpa: bool = False) -> UnifiedFlowDiT:
    """Build a compact UnifiedFlowDiT with ALL organs live (non-zero outputs so every path is exercised!)."""
    torch.manual_seed(seed)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,
        hidden_dim=64,
        cond_dim=32,
        num_layers=4,
        num_heads=4,
        mlp_ratio=2.0,
        find_layers=(1, 3),
        phase_pairs=8,
        fast_sdpa=fast_sdpa,
    )
    dit = UnifiedFlowDiT(cfg)
    dit.attach_scene_encoder(
        LuciaSceneDocumentEncoderConfig(input_dim=32, scene_dim=64, num_layers=1, num_heads=4, mlp_ratio=2.0),
        layer_indices=(0, 2),
    )
    dit.attach_cond_bridge(bridge_dim=64, num_layers=2, num_heads=4, mlp_ratio=2.0, scene_fusion_dim=64)
    dit.attach_imprint3d(CoreImprint3DConfig(inner_dim=32, patch_size=2, encoder_layers=1))
    dit.attach_scene_blob_bridge(SceneBlobBridgeConfig(imprint3d_dim=32, scene_dim=64, num_heads=4))

    # Populate zero-born projections with small non-zero weights so every organ actively contributes!
    with torch.no_grad():
        for name, p in dit.named_parameters():
            if any(
                k in name
                for k in (
                    "patch_out",
                    "out_proj",
                    "first_tok_out",
                    "global_ada",
                    "time_looseness_mod",
                    "s2b_film",
                    "b2s_global_proj",
                    "ada_ln",
                    "final_ada",
                )
            ):
                p.normal_(0.0, 0.05)
    return dit.eval()


def test_branchless_pool_cluster_slots_and_phase_lookup_parity() -> None:
    torch.manual_seed(7)
    B, N, D, K = 3, 24, 16, 8
    feat = torch.randn(B, N, D)
    cm = torch.randint(-1, K + 2, (B, N))  # includes -1, 0 (bg), 1..K, and out-of-range K+1
    cm[1, :] = 0  # completely empty sample

    # Reference scalar loop
    ref_slots = torch.zeros((B, K, D))
    ref_valid = torch.zeros((B, K), dtype=torch.bool)
    for k in range(1, K + 1):
        m = cm == k
        cnt = m.sum(dim=1)
        has = cnt > 0
        if bool(has.any()):
            pooled = (feat * m.float().unsqueeze(-1)).sum(dim=1) / cnt.clamp_min(1).float().unsqueeze(-1)
            ref_slots[:, k - 1] = torch.where(has[:, None], pooled, ref_slots[:, k - 1])
            ref_valid[:, k - 1] = has

    slots, valid = CoreImprint3DEncoder.pool_cluster_slots(feat, cm, max_clusters=K)
    assert torch.equal(valid, ref_valid)
    assert float((slots - ref_slots).abs().max().item()) < 1e-6

    # Branchless PhaseKeyBank.lookup with negative & valid IDs
    bank = PhaseKeyBank(num_keys=32, pairs=8, mode="random", seed=99)
    ids = torch.tensor([[-1, 0, 5, 31], [-5, -1, 12, 3]])
    ph = bank.lookup(ids)
    assert float(ph[ids < 0].abs().max().item()) == 0.0
    assert torch.equal(ph[0, 2], bank.phases[5])
    assert torch.equal(ph[1, 3], bank.phases[3])


def test_set_fast_sdpa_propagates_everywhere() -> None:
    dit = _full_organ_dit(fast_sdpa=False)
    dit.attach_mask_expert("hands", layer_indices=(2, 3))

    dit.set_fast_sdpa(True)
    assert dit.config.fast_sdpa is True
    assert all(blk.fast_sdpa for blk in dit.blocks)
    assert all(blk.find_attn.fast_sdpa for blk in dit.blocks if blk.find_attn is not None)
    assert all(layer.fast_sdpa for layer in dit.cond_bridge.layers)
    assert all(f.fast_sdpa for f in dit.cond_bridge.scene_fusers)
    assert all(b.fast_sdpa for b in dit.scene_encoder.blocks)
    assert all(sc.fast_sdpa for sc in dit.scene_conditioners.values())
    assert all(m.fast_sdpa for m in dit.mask_experts["hands"].values())

    dit.set_fast_sdpa(False)
    assert dit.config.fast_sdpa is False
    assert not any(blk.fast_sdpa for blk in dit.blocks)
    assert not any(blk.find_attn.fast_sdpa for blk in dit.blocks if blk.find_attn is not None)
    assert not any(layer.fast_sdpa for layer in dit.cond_bridge.layers)
    assert not any(f.fast_sdpa for f in dit.cond_bridge.scene_fusers)
    assert not any(b.fast_sdpa for b in dit.scene_encoder.blocks)
    assert not any(sc.fast_sdpa for sc in dit.scene_conditioners.values())


def test_static_conditioning_cache_and_batched_cfg_bit_exact_parity() -> None:
    dit = _full_organ_dit(seed=321)
    B, H, W = 2, 4, 4
    N = H * W
    torch.manual_seed(42)

    noise = torch.randn(B, N, 16)
    t = torch.tensor([0.75, 0.30])
    # Deliberately mismatched sequence lengths across pos / uncond / neg!
    cond = torch.randn(B, 11, 32)
    cond_mask = torch.ones(B, 11, dtype=torch.bool)
    cond_mask[0, 9:] = False

    uncond = torch.randn(B, 4, 32)
    uncond_mask = torch.ones(B, 4, dtype=torch.bool)
    uncond_mask[:, 2:] = False

    neg_cond = torch.randn(B, 7, 32)
    neg_mask = torch.ones(B, 7, dtype=torch.bool)
    neg_mask[1, 5:] = False

    scene_cond = torch.randn(B, 6, 64)
    scene_mask = torch.ones(B, 6, dtype=torch.bool)
    scene_mask[1, :] = False  # test all-False row inside mixed batch!
    scene_global = torch.randn(B, 64)

    u3d = torch.randn(B, 16, H * 2, W * 2)
    cm = torch.randint(0, 4, (B, H, W))
    bank = PhaseKeyBank(num_keys=32, pairs=8, seed=17)
    q_ph = bank.lookup(torch.arange(N)[None].expand(B, -1))
    k_ph = bank.lookup(torch.arange(11)[None].expand(B, -1))
    q_bm = torch.ones(B, N)
    k_bm = cond_mask.float()

    # 1. Single forward_cached vs uncached forward_with_imprint3d (all organs active!)
    with torch.no_grad():
        v_ref, pred_ref, _ = dit.forward_with_imprint3d(
            noise,
            t,
            H,
            W,
            cond=cond,
            cond_valid_mask=cond_mask,
            query_phases=q_ph,
            key_phases=k_ph,
            query_bound_mask=q_bm,
            key_bound_mask=k_bm,
            find_enabled=True,
            scene_cond=scene_cond,
            scene_valid_mask=scene_mask,
            scene_global=scene_global,
            scene_scale=0.85,
            imprint3d_undertone=u3d,
            imprint3d_looseness=0.4,
            imprint3d_scale=1.0,
            imprint3d_token_cluster_map=cm,
            scene_blob_coop_scale=1.0,
            return_imprint3d_pred=True,
        )
        cache = dit.prepare_static_conditioning(
            B,
            H,
            W,
            noise.device,
            noise.dtype,
            cond=cond,
            cond_valid_mask=cond_mask,
            query_phases=q_ph,
            key_phases=k_ph,
            query_bound_mask=q_bm,
            key_bound_mask=k_bm,
            find_enabled=True,
            scene_cond=scene_cond,
            scene_valid_mask=scene_mask,
            scene_global=scene_global,
            scene_scale=0.85,
            imprint3d_undertone=u3d,
            imprint3d_looseness=0.4,
            imprint3d_scale=1.0,
            imprint3d_token_cluster_map=cm,
            scene_blob_coop_scale=1.0,
        )
        assert isinstance(cache, StaticConditioningCache)
        v_cached, pred_cached = dit.forward_cached(noise, t, cache, return_imprint3d_pred=True)

    assert float((v_ref - v_cached).abs().max().item()) < 1e-5
    assert float((pred_ref["depth_inv"] - pred_cached["depth_inv"]).abs().max().item()) < 1e-5

    # 2. Full 3-branch ODE cfg_sample parity: batched+cached vs serial+cached vs legacy serial+uncached!
    common_kw = dict(
        noise=noise,
        height=H,
        width=W,
        steps=4,
        method="midpoint",
        cfg_scale=3.5,
        cond=cond,
        uncond=uncond,
        cond_valid_mask=cond_mask,
        uncond_valid_mask=uncond_mask,
        query_phases=q_ph,
        key_phases=k_ph,
        query_bound_mask=q_bm,
        key_bound_mask=k_bm,
        find_enabled=True,
        scene_cond=scene_cond,
        scene_valid_mask=scene_mask,
        scene_global=scene_global,
        scene_scale=0.9,
        imprint3d_undertone=u3d,
        imprint3d_looseness=0.5,
        imprint3d_scale=1.0,
        imprint3d_token_cluster_map=cm,
        scene_blob_coop_scale=1.0,
        neg_cond=neg_cond,
        neg_valid_mask=neg_mask,
        neg_scale=1.8,
        guidance_mode="apg",
        apg_eta=0.25,
        apg_neg_eta=0.0,
        apg_norm_cap=0.8,
        cfg_zero_star=True,
        cfg_interval=(0.15, 0.88),
    )
    out_legacy = dit.cfg_sample(**common_kw, batch_cfg=False, use_static_cache=False)
    out_ser_cache = dit.cfg_sample(**common_kw, batch_cfg=False, use_static_cache=True)
    out_bat_cache = dit.cfg_sample(**common_kw, batch_cfg=True, use_static_cache=True)

    assert float((out_legacy - out_ser_cache).abs().max().item()) < 2e-5
    assert float((out_legacy - out_bat_cache).abs().max().item()) < 2e-5


def test_dpm2m_quadratic_accuracy_and_interval_cfg_nfe_savings() -> None:
    # 1. Analytical quadratic trajectory x(t) = x0 + a*t + b*t^2 -> v(t) = a + 2*b*t
    #    DPM++ 2M (AB2) must integrate quadratic trajectories with tiny error using ONLY 1 NFE/step!
    dit = _full_organ_dit(seed=11)
    B, H, W = 1, 2, 2
    noise = torch.randn(B, H * W, 16)
    a = torch.randn_like(noise) * 0.5
    b = torch.randn_like(noise) * 0.8
    x0_true = noise - a - b  # since x(1) = x0 + a + b = noise

    nfe_count = {"calls": 0, "batch_total": 0}
    orig_fc = dit.forward_cached

    def _analytic_forward(x_t, t, cache, **kw):
        nfe_count["calls"] += 1
        nfe_count["batch_total"] += int(x_t.shape[0])
        v = a + 2.0 * b * t[:, None, None]
        return v.to(x_t.dtype), None

    dit.forward_cached = _analytic_forward  # type: ignore[method-assign]
    try:
        out_euler = dit.cfg_sample(noise, H, W, steps=10, method="euler", cfg_scale=1.0)
        nfe_count["calls"] = 0
        out_dpm2m = dit.cfg_sample(noise, H, W, steps=10, method="dpm2m", cfg_scale=1.0)
        assert nfe_count["calls"] == 10  # strictly 1 NFE/step!
    finally:
        dit.forward_cached = orig_fc  # type: ignore[method-assign]

    err_euler = float((out_euler - x0_true).abs().max().item())
    err_dpm2m = float((out_dpm2m - x0_true).abs().max().item())
    assert err_dpm2m < err_euler * 0.25  # 2nd-order beats 1st-order Euler cleanly!

    # 2. Verify Interval-CFG actually drops batch size from 3*B -> 1*B outside [0.25, 0.75]
    cond = torch.randn(2, 6, 32)
    uncond = torch.randn(2, 4, 32)
    neg = torch.randn(2, 5, 32)
    noise2 = torch.randn(2, H * W, 16)
    bs_seen = []

    def _spy_fc(x_t, t, cache, **kw):
        bs_seen.append((int(x_t.shape[0]), float(t[0].item())))
        return orig_fc(x_t, t, cache, **kw)

    dit.forward_cached = _spy_fc  # type: ignore[method-assign]
    try:
        _ = dit.cfg_sample(
            noise2,
            H,
            W,
            steps=10,
            method="dpm2m",
            cfg_scale=4.0,
            cond=cond,
            uncond=uncond,
            neg_cond=neg,
            neg_scale=2.0,
            cfg_interval=(0.25, 0.75),
            batch_cfg=True,
            use_static_cache=True,
        )
    finally:
        dit.forward_cached = orig_fc  # type: ignore[method-assign]

    assert len(bs_seen) == 10
    inside = [bs for bs, tv in bs_seen if 0.25 <= tv <= 0.75]
    outside = [bs for bs, tv in bs_seen if not (0.25 <= tv <= 0.75)]
    assert inside and all(bs == 6 for bs in inside)   # 3 * B inside window
    assert outside and all(bs == 2 for bs in outside)  # 1 * B outside window!


def test_calibrated_negative_guidance_invariants() -> None:
    torch.manual_seed(55)
    vp = torch.randn(2, 16, 16)
    vu = torch.randn(2, 16, 16)
    vn = torch.randn(2, 16, 16)
    xt = torch.randn(2, 16, 16)
    t_val = 0.85

    # 1. Exact standard CFG identity
    g_std = apply_calibrated_guidance(vp, v_uncond=vu, cfg_scale=4.5, guidance_mode="standard")
    assert float((g_std - (vu + 4.5 * (vp - vu))).abs().max().item()) == 0.0

    # 2. Decoupled negative with v_neg == v_uncond gives exact 0.0 negative contribution (BOTH with & without cfg_zero_star!)
    for zstar in (False, True):
        for gmode in ("standard", "apg"):
            g_no_neg = apply_calibrated_guidance(
                vp, v_uncond=vu, v_neg=None, x_t=xt, t=t_val,
                cfg_scale=4.0, guidance_mode=gmode, cfg_zero_star=zstar,
            )
            g_empty_neg = apply_calibrated_guidance(
                vp, v_uncond=vu, v_neg=vu, x_t=xt, t=t_val,
                cfg_scale=4.0, neg_scale=3.0, guidance_mode=gmode, cfg_zero_star=zstar,
            )
            assert float((g_no_neg - g_empty_neg).abs().max().item()) < 1e-6

    # 3. x0-space APG (eta=0.0): projected delta is strictly orthogonal to x0_pos = x_t - t*v_pos (NOT noisy v_pos!)
    x0_pos = xt - t_val * vp
    g_apg_pos_only = apply_calibrated_guidance(
        vp, v_uncond=vu, x_t=xt, t=t_val, cfg_scale=5.0, guidance_mode="apg", apg_eta=0.0, apg_norm_cap=0.75
    )
    delta_pos = (g_apg_pos_only - vp) / 4.0
    dot_x0 = (delta_pos * x0_pos).sum(dim=(1, 2)).abs().max().item()
    assert float(dot_x0) < 1e-4
    # Per-element RMS is cleanly capped at 0.75 (NOT raw L2 norm!)
    rms_pos = delta_pos.flatten(1).pow(2).mean(dim=1).sqrt().max().item()
    assert float(rms_pos) <= 0.75 + 1e-5

    # Exact algebraic equivalence to converting v -> x0 -> APG -> v!
    x0_unc = xt - t_val * vu
    dx0 = x0_pos - x0_unc
    dx0_rms = dx0.flatten(1).pow(2).mean(dim=1).sqrt()
    # Since dx0 = -t*dv, capping rms(dv) at 0.75 equals capping rms(dx0) at 0.75 * t
    dx0_cap = dx0 * torch.clamp((0.75 * t_val) / dx0_rms, max=1.0).view(-1, 1, 1)
    r_unit = x0_pos / x0_pos.flatten(1).norm(dim=1).view(-1, 1, 1)
    dx0_orth = dx0_cap - (dx0_cap * r_unit).sum(dim=(1, 2), keepdim=True) * r_unit
    x0_guided_ref = x0_pos + 4.0 * dx0_orth
    v_guided_ref = (xt - x0_guided_ref) / t_val
    assert float((g_apg_pos_only - v_guided_ref).abs().max().item()) < 1e-5

    # Negative branch with apg_neg_eta=0.0 is also strictly orthogonal to x0_pos and RMS-capped
    g_apg_with_neg = apply_calibrated_guidance(
        vp, v_uncond=vu, v_neg=vn, x_t=xt, t=t_val,
        cfg_scale=5.0, neg_scale=7.5, guidance_mode="apg", apg_eta=0.35, apg_neg_eta=0.0, apg_norm_cap=0.75,
    )
    g_apg_pos_eta = apply_calibrated_guidance(
        vp, v_uncond=vu, v_neg=None, x_t=xt, t=t_val,
        cfg_scale=5.0, guidance_mode="apg", apg_eta=0.35, apg_norm_cap=0.75,
    )
    neg_shift = g_apg_pos_eta - g_apg_with_neg  # == 7.5 * d_neg_eff
    dot_neg = (neg_shift * x0_pos).sum(dim=(1, 2)).abs().max().item()
    assert float(dot_neg) < 1e-3
    assert float((neg_shift / 7.5).flatten(1).pow(2).mean(dim=1).sqrt().max().item()) <= 0.75 + 1e-5

    # 4. Resolution-invariance regression guard (256px vs 768px latent element counts!):
    #    Normal unit-scale delta (rms ~ 0.6) MUST NOT be crushed at 256px (32,768 el) OR 768px (294,912 el)!
    for n_tok in (256, 2304):  # 256px (16x16x128) and 768px (48x48x128)
        vp_hi = torch.randn(1, n_tok, 128)
        vu_hi = vp_hi - 0.6 * torch.randn(1, n_tok, 128)
        xt_hi = torch.randn(1, n_tok, 128)
        g_hi_eta1 = apply_calibrated_guidance(
            vp_hi, v_uncond=vu_hi, x_t=xt_hi, t=0.8,
            cfg_scale=4.8, guidance_mode="apg", apg_eta=1.0, apg_norm_cap=2.5,
        )
        g_hi_std = apply_calibrated_guidance(vp_hi, v_uncond=vu_hi, cfg_scale=4.8, guidance_mode="standard")
        # With eta=1.0 and rms (~0.6) < cap (2.5), APG must match standard CFG exactly (ZERO crushing!)
        assert float((g_hi_eta1 - g_hi_std).abs().max().item()) < 1e-4

        # Extreme spike (rms ~ 8.0) MUST be cleanly clamped to rms=2.5 at BOTH resolutions
        vu_spike = vp_hi - 8.0 * torch.randn(1, n_tok, 128)
        g_spike = apply_calibrated_guidance(
            vp_hi, v_uncond=vu_spike, x_t=xt_hi, t=0.8,
            cfg_scale=2.0, guidance_mode="apg", apg_eta=1.0, apg_norm_cap=2.5,
        )
        spike_rms = float((g_spike - vp_hi).flatten(1).pow(2).mean(dim=1).sqrt().item())
        assert abs(spike_rms - 2.5) < 1e-4

    # 5. CFG-Zero* optimal scalar matches closed-form clamp([0.5, 1.5])
    s_star = ((vp * vu).sum(dim=(1, 2), keepdim=True) / (vu * vu).sum(dim=(1, 2), keepdim=True)).clamp(0.5, 1.5)
    g_zstar = apply_calibrated_guidance(vp, v_uncond=vu, cfg_scale=3.0, guidance_mode="standard", cfg_zero_star=True)
    assert float((g_zstar - (s_star * vu + 3.0 * (vp - s_star * vu))).abs().max().item()) < 1e-6

    # 6. Verify cfg_zero_star=True does NOT skip t=1.0 by default (cfg_zero_init_t=1.0)
    dit = _full_organ_dit(seed=17)
    bs_seen = []
    orig_fc = dit.forward_cached
    def _spy(x_in, tb, cache, **kw):
        bs_seen.append((int(x_in.shape[0]), float(tb[0].item())))
        return orig_fc(x_in, tb, cache, **kw)
    dit.forward_cached = _spy  # type: ignore[method-assign]
    try:
        dit.cfg_sample(
            torch.randn(1, 4, 16), 2, 2, steps=4, method="dpm2m", cfg_scale=4.0,
            cond=torch.randn(1, 5, 32), uncond=torch.randn(1, 3, 32),
            cfg_zero_star=True, batch_cfg=True, use_static_cache=True,
        )
    finally:
        dit.forward_cached = orig_fc  # type: ignore[method-assign]
    assert bs_seen[0][1] == pytest.approx(1.0) and bs_seen[0][0] == 2  # batched CFG active at t=1.0!


def test_spatial_patch_masking_and_selective_checkpointing() -> None:
    dit = _full_organ_dit(seed=77).train()
    B, H, W = 2, 4, 4
    N = H * W
    torch.manual_seed(88)

    x0 = torch.randn(B, N, 16)
    t = torch.tensor([0.4, 0.7])
    cond = torch.randn(B, 8, 32)
    scene_cond = torch.randn(B, 5, 64)
    scene_mask = torch.ones(B, 5, dtype=torch.bool)
    u3d = torch.randn(B, 16, H * 2, W * 2)

    # 1. Identity token_indices [0..N-1] must match unmasked forward to exact 0.0!
    dit.eval()
    with torch.no_grad():
        v_full, _ = dit(x0, t, H, W, cond=cond, scene_cond=scene_cond, scene_valid_mask=scene_mask, imprint3d_undertone=u3d)
        idx_id = torch.arange(N)
        v_id, _ = dit(
            x0, t, H, W, cond=cond, scene_cond=scene_cond, scene_valid_mask=scene_mask,
            imprint3d_undertone=u3d, token_indices=idx_id,
        )
    assert float((v_full - v_id).abs().max().item()) == 0.0

    # 2. Per-sample 2D spatial patch masking (70% keep -> 11/16 tokens) runs forward+backward cleanly!
    dit.train()
    n_keep = 11
    idx_2d = torch.stack([torch.randperm(N)[:n_keep], torch.randperm(N)[:n_keep]], dim=0)
    loss_d = dit.rectified_flow_loss(
        x0, H, W, cond=cond, scene_cond=scene_cond, scene_valid_mask=scene_mask,
        t=t, grad_weight=0.1, token_indices=idx_2d,
    )
    assert loss_d["v_pred"].shape == (B, n_keep, 16)
    assert float(loss_d["grad_loss"].item()) == 0.0  # skipped cleanly when masked
    loss_d["loss"].backward()
    assert dit.patch_in.weight.grad is not None and torch.isfinite(dit.patch_in.weight.grad).all()

    # 3. Selective gradient checkpointing (every=2) matches uncheckpointed grads!
    dit.zero_grad(set_to_none=True)
    dit.set_gradient_checkpointing(False)
    l_no_ckpt = dit.rectified_flow_loss(x0, H, W, cond=cond, scene_cond=scene_cond, scene_valid_mask=scene_mask, t=t, noise=x0 * 0.1)["loss"]
    l_no_ckpt.backward()
    grads_ref: Dict[str, torch.Tensor] = {n: p.grad.detach().clone() for n, p in dit.named_parameters() if p.grad is not None}

    dit.zero_grad(set_to_none=True)
    dit.set_gradient_checkpointing(True, every=2)
    l_sel_ckpt = dit.rectified_flow_loss(x0, H, W, cond=cond, scene_cond=scene_cond, scene_valid_mask=scene_mask, t=t, noise=x0 * 0.1)["loss"]
    l_sel_ckpt.backward()
    max_gerr = max(float((p.grad - grads_ref[n]).abs().max().item()) for n, p in dit.named_parameters() if n in grads_ref)
    assert max_gerr < 1e-5
    dit.set_gradient_checkpointing(False)


def test_foreach_post_hoc_ema_parity_and_compiled_keys() -> None:
    dit = _full_organ_dit(seed=19)
    phema = PostHocEMA(dit, gammas=(4.0, 8.0))
    ref_shadows = {
        g: {k: v.detach().clone().float() for k, v in dit.state_dict().items() if v.is_floating_point()}
        for g in (4.0, 8.0)
    }

    for step in range(1, 6):
        with torch.no_grad():
            for p in dit.parameters():
                p.add_(torch.randn_like(p) * 0.01)
        phema.update(dit)
        sd = dit.state_dict()
        for g in (4.0, 8.0):
            beta = 0.0 if step <= 1 else (1.0 - 1.0 / float(step)) ** (g + 1.0)
            for k, sh in ref_shadows[g].items():
                sh.mul_(beta).add_(sd[k].detach().float(), alpha=1.0 - beta)
                assert float((phema.shadows[g][k] - sh).abs().max().item()) < 1e-6

    with phema.apply_shadow(dit, gamma=8.0):
        assert float((dit.patch_in.weight - ref_shadows[8.0]["patch_in.weight"]).abs().max().item()) < 1e-6


def test_torch_compile_zero_graph_breaks_core_blocks() -> None:
    dit = _full_organ_dit(seed=101).eval()
    B, H, W = 2, 4, 4
    N = H * W
    x = torch.randn(B, N, 64)
    t_emb = torch.randn(B, 64)
    cond = torch.randn(B, 8, 32)
    cond_mask = torch.ones(B, 8, dtype=torch.bool)
    sc = torch.randn(B, 5, 64)
    sc_mask = torch.ones(B, 5, dtype=torch.bool)
    sc_mask[1, :] = False
    sc_glob = torch.randn(B, 64)
    rope_cs = dit.axial_rope.cos_sin_2d(H, W, x.device)

    # Compile with fullgraph=True (fails immediately on ANY Python/GPU->CPU sync graph break!)
    blk_compiled = torch.compile(dit.blocks[1], fullgraph=True, dynamic=True)
    sc_compiled = torch.compile(dit.scene_conditioners["0"], fullgraph=True, dynamic=True)
    cb_compiled = torch.compile(dit.cond_bridge, fullgraph=True, dynamic=True)
    pool_compiled = torch.compile(CoreImprint3DEncoder.pool_cluster_slots, fullgraph=True, dynamic=True)
    bank = PhaseKeyBank(num_keys=32, pairs=8, seed=3)
    lookup_compiled = torch.compile(bank.lookup, fullgraph=True, dynamic=True)

    with torch.no_grad():
        y_ref, _ = dit.blocks[1](x, t_emb, dit.axial_rope, H, W, cond=cond, cond_valid_mask=cond_mask, rope_cs=rope_cs)
        y_cmp, _ = blk_compiled(x, t_emb, dit.axial_rope, H, W, cond=cond, cond_valid_mask=cond_mask, rope_cs=rope_cs)
        assert float((y_ref - y_cmp).abs().max().item()) < 1e-5

        s_ref = dit.scene_conditioners["0"](x, sc, scene_valid_mask=sc_mask, scene_global=sc_glob, t_emb=t_emb)
        s_cmp = sc_compiled(x, sc, scene_valid_mask=sc_mask, scene_global=sc_glob, t_emb=t_emb)
        assert float((s_ref - s_cmp).abs().max().item()) < 1e-5
        assert float((s_cmp[1] - x[1]).abs().max().item()) == 0.0  # all-False row exact 0.0!

        c_ref = dit.cond_bridge(cond, cond_valid_mask=cond_mask, scene_cond=sc, scene_valid_mask=sc_mask, scene_global=sc_glob)
        c_cmp = cb_compiled(cond, cond_valid_mask=cond_mask, scene_cond=sc, scene_valid_mask=sc_mask, scene_global=sc_glob)
        assert float((c_ref - c_cmp).abs().max().item()) < 1e-5

        cm = torch.randint(0, 5, (B, N))
        p_ref, v_ref = CoreImprint3DEncoder.pool_cluster_slots(x, cm, max_clusters=4)
        p_cmp, v_cmp = pool_compiled(x, cm, max_clusters=4)
        assert torch.equal(v_ref, v_cmp)
        assert float((p_ref - p_cmp).abs().max().item()) < 1e-5

        ids = torch.tensor([[-1, 2, 7], [0, -2, 3]])
        assert torch.equal(bank.lookup(ids), lookup_compiled(ids))


def test_format_avoid_prompt_fp8_helper_and_hf_export_neg_sample(tmp_path: Path) -> None:
    assert format_avoid_prompt("a red fox", ["anime", "cartoon"]) == "a red fox\navoid: anime, cartoon"
    assert format_avoid_prompt("a red fox", "") == "a red fox"
    assert format_avoid_prompt("a red fox", "blurry, border") == "a red fox\navoid: blurry, border"

    dit = _full_organ_dit(seed=9)
    rec = configure_fp8_interior_blocks(dit)
    assert isinstance(rec, dict) and "enabled" in rec

    export_dir = tmp_path / "hf_bundle"
    export_hf_automodel(dit, out_dir=export_dir, grid_size=4, patch_side=2, repo_id="test/neg-speed")
    try:
        from transformers import AutoModel
    except ImportError:
        return
    loaded = AutoModel.from_pretrained(str(export_dir), trust_remote_code=True).eval()
    noise = torch.randn(1, 16, 16)
    cond = torch.randn(1, 6, 32)
    uncond = torch.randn(1, 3, 32)
    neg = torch.randn(1, 5, 32)
    with torch.no_grad():
        out = loaded.sample_cfg(
            noise, 4, 4, steps=4, method="dpm2m", cfg_scale=3.0,
            cond=cond, uncond=uncond, neg_cond=neg, neg_scale=1.5,
            guidance_mode="apg", cfg_zero_star=True, cfg_interval=(0.15, 0.88),
        )
    assert out.shape == noise.shape and torch.isfinite(out).all()
