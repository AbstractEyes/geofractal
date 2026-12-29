"""Unit & causal-falsification test suite for CausalRelationalMultirotaryExpansion (CRME-v1)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

_SVD_REPO = Path("/home/antigravity/AbstractEyes/geolip-svd-triton")
if _SVD_REPO.is_dir() and str(_SVD_REPO) not in sys.path:
    sys.path.insert(0, str(_SVD_REPO))

from geofractal.model.unified_flow_dit import (
    CausalRelationalExpansionConfig,
    CausalRelationalMultirotaryExpansion,
    Oracle3DRelationalProcrustesLoss,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    build_crme_normuon_optimizer,
    compute_crme_trunk_fingerprint,
    compute_trunk_fingerprint,
    load_causal_expansion_bundle,
    partition_crme_param_groups,
    save_causal_expansion_bundle,
    smooth_noise_window,
)


def _make_tiny_dit() -> UnifiedFlowDiT:
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,
        hidden_dim=128,
        cond_dim=64,
        num_layers=6,
        num_heads=4,
        find_layers=(1, 3, 5),
        phase_pairs=8,
        fast_sdpa=False,
    )
    dit = UnifiedFlowDiT(cfg)
    with torch.no_grad():
        nn.init.normal_(dit.patch_out.weight, std=0.1)
    dit.attach_scene_conditioner(scene_dim=64, layer_indices=(0, 2, 4))
    dit.eval()
    return dit


def _make_tiny_crme_cfg(domains=("hands", "pose_limbs"), enforce_polar_last=True) -> CausalRelationalExpansionConfig:
    return CausalRelationalExpansionConfig(
        name="crme_test",
        domains=domains,
        layer_indices=(2, 3, 4, 5),
        layer_modes=("spectral_chordal", "polar_chordal", "spectral_chordal", "polar_chordal"),
        gate_layer_idx=1,
        dim=128,
        attn_dim=64,
        num_heads=2,  # head_dim = 32 -> 16 rotary pairs
        cond_dim=64,
        scene_dim=64,
        time_dim=128,
        ffn_mult=2.0,
        gate_hidden_dim=32,
        svd_rank=16,
        polar_block_size=16,
        noise_xfade=0.06,
        num_entity_slots=4,
        use_triton=False,
        fast_sdpa=False,
        enforce_polar_last=enforce_polar_last,
    )


def test_polar_last_law_enforced():
    with pytest.raises(ValueError, match="polar_chordal"):
        CausalRelationalExpansionConfig(
            layer_indices=(2, 3),
            layer_modes=("polar_chordal", "spectral_chordal"),
            gate_layer_idx=1,
            dim=128,
            attn_dim=64,
            num_heads=2,
            cond_dim=64,
            scene_dim=64,
            time_dim=128,
        )


def test_smooth_noise_window_crossfade_contracts():
    t = torch.tensor([0.0, 0.20, 0.75, 0.78, 0.81, 0.90])
    w_hands = smooth_noise_window(t, 0.00, 0.78, xfade=0.06)
    assert float(w_hands[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(w_hands[1]) == pytest.approx(1.0, abs=1e-6)
    assert float(w_hands[2]) == pytest.approx(1.0, abs=1e-5)
    assert float(w_hands[3]) == pytest.approx(0.5, abs=1e-5)
    assert float(w_hands[4]) == pytest.approx(0.0, abs=1e-5)
    assert float(w_hands[5]) == pytest.approx(0.0, abs=1e-6)

    w_pose = smooth_noise_window(torch.tensor([0.0, 0.22, 0.25, 0.28, 1.0]), 0.25, 1.00, xfade=0.06)
    assert float(w_pose[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(w_pose[2]) == pytest.approx(0.5, abs=1e-5)
    assert float(w_pose[4]) == pytest.approx(1.0, abs=1e-6)


def _dit_v(dit: UnifiedFlowDiT, *args, **kwargs) -> torch.Tensor:
    out = dit(*args, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def test_zero_born_and_scale_zero_bit_exact_parity_both_paths():
    torch.manual_seed(42)
    dit = _make_tiny_dit()
    B, H, W = 2, 4, 4
    N = H * W
    x_t = torch.randn(B, N, 16)
    t = torch.tensor([0.25, 0.65])
    cond = torch.randn(B, 6, 64)
    cmask = torch.ones(B, 6, dtype=torch.bool)
    scene_cond = torch.randn(B, 4, 64)
    scene_mask = torch.ones(B, 4, dtype=torch.bool)
    scene_global = torch.randn(B, 64)

    with torch.no_grad():
        v_bare = _dit_v(
            dit, x_t, t, H, W,
            cond=cond, cond_valid_mask=cmask,
            scene_cond=scene_cond, scene_valid_mask=scene_mask, scene_global=scene_global,
        )
        cache_bare = dit.prepare_static_conditioning(
            B, H, W, x_t.device, x_t.dtype,
            cond=cond, cond_valid_mask=cmask,
            scene_cond=scene_cond, scene_valid_mask=scene_mask, scene_global=scene_global,
        )
        v_bare_cached, _ = dit.forward_cached(x_t, t, cache_bare)

    fp_before = compute_trunk_fingerprint(dit)
    crme_fp_before = compute_crme_trunk_fingerprint(dit)
    exp = dit.attach_causal_relational_expansion(_make_tiny_crme_cfg(), scale=1.0)
    assert compute_trunk_fingerprint(dit) == fp_before
    assert compute_crme_trunk_fingerprint(dit) == crme_fp_before

    # At birth (out_proj == 0), output is bit-exact with bare trunk on BOTH _forward_core and forward_cached!
    with torch.no_grad():
        v_birth = _dit_v(
            dit, x_t, t, H, W,
            cond=cond, cond_valid_mask=cmask,
            scene_cond=scene_cond, scene_valid_mask=scene_mask, scene_global=scene_global,
        )
        v_birth_cached, _ = dit.forward_cached(x_t, t, cache_bare)
    assert float((v_birth - v_bare).abs().max().item()) == 0.0
    assert float((v_birth_cached - v_bare_cached).abs().max().item()) == 0.0

    # Randomize out_proj -> non-zero output when scale=1.0, bit-exact 0.0 when scale=0.0!
    with torch.no_grad():
        for lyr in exp.layers.values():
            nn.init.normal_(lyr.out_proj.weight, std=0.1)
        exp.gate_head.domain_head.bias.fill_(2.0)  # activate Aleph gate
        v_active = _dit_v(
            dit, x_t, t, H, W,
            cond=cond, cond_valid_mask=cmask,
            scene_cond=scene_cond, scene_valid_mask=scene_mask, scene_global=scene_global,
        )
        assert float((v_active - v_bare).abs().max().item()) > 1e-4

        dit.set_causal_expansion_scale("crme_test", 0.0)
        v_zero = _dit_v(
            dit, x_t, t, H, W,
            cond=cond, cond_valid_mask=cmask,
            scene_cond=scene_cond, scene_valid_mask=scene_mask, scene_global=scene_global,
        )
        v_zero_cached, _ = dit.forward_cached(x_t, t, cache_bare)
    assert float((v_zero - v_bare).abs().max().item()) == 0.0
    assert float((v_zero_cached - v_bare_cached).abs().max().item()) == 0.0


def test_exact_zero_off_domain_aleph_leak_and_cfg_prefix_scene():
    torch.manual_seed(7)
    dit = _make_tiny_dit()
    exp = dit.attach_causal_relational_expansion(_make_tiny_crme_cfg(domains=("hands",)), scale=1.0)
    with torch.no_grad():
        for lyr in exp.layers.values():
            nn.init.normal_(lyr.out_proj.weight, std=0.2)

    B, H, W = 2, 4, 4
    x_t = torch.randn(B, H * W, 16)
    t = torch.tensor([0.30, 0.30])
    cond = torch.randn(B, 5, 64)
    cmask = torch.ones(B, 5, dtype=torch.bool)

    # All-resting Aleph gate (bias = -1.0 < tau=0.5 -> u == 0.0 -> exact 0.0 write everywhere!)
    with torch.no_grad():
        exp.gate_head.domain_head.bias.fill_(-1.0)
        dit.set_causal_expansion_scale("crme_test", 0.0)
        v_bare = _dit_v(dit, x_t, t, H, W, cond=cond, cond_valid_mask=cmask)
        dit.set_causal_expansion_scale("crme_test", 1.0)
        v_rest = _dit_v(dit, x_t, t, H, W, cond=cond, cond_valid_mask=cmask)
    assert float((v_rest - v_bare).abs().max().item()) == 0.0
    assert exp.last_routing is not None
    assert float(exp.last_routing.aleph_weights.max().item()) == 0.0
    assert float((exp.last_routing.aleph_base - 1.0).abs().max().item()) == 0.0

    # Prefix-sliced CFG cache test (scene_cond has B_sc = 1 < B = 2!)
    with torch.no_grad():
        exp.gate_head.domain_head.bias.fill_(2.5)
        br_c = dit._prepare_branch_conditioning(
            1, H, W, x_t.device, x_t.dtype,
            cond=cond[:1], cond_valid_mask=cmask[:1],
            scene_cond=torch.randn(1, 3, 64), scene_valid_mask=torch.ones(1, 3, dtype=torch.bool),
            scene_global=torch.randn(1, 64),
        )
        br_u = dit._prepare_branch_conditioning(
            1, H, W, x_t.device, x_t.dtype,
            cond=cond[1:], cond_valid_mask=cmask[1:],
        )
        packed = dit._pack_branch_dicts([br_c, br_u])
        v_cfg, _ = dit.forward_cached(x_t, t, packed)
    assert torch.isfinite(v_cfg).all()


def test_causal_falsification_toggles_wrong_mask_and_bands():
    torch.manual_seed(11)
    dit = _make_tiny_dit()
    exp = dit.attach_causal_relational_expansion(_make_tiny_crme_cfg(), scale=1.0)
    with torch.no_grad():
        for lyr in exp.layers.values():
            nn.init.normal_(lyr.out_proj.weight, std=0.15)

    B, H, W = 2, 4, 4
    x_t = torch.randn(B, H * W, 16)
    t = torch.tensor([0.35, 0.55])
    cond = torch.randn(B, 5, 64)
    cmask = torch.ones(B, 5, dtype=torch.bool)
    sc = torch.randn(B, 4, 64)
    sm = torch.ones(B, 4, dtype=torch.bool)
    sg = torch.randn(B, 64)

    # Distinct spatial masks for sample 0 (top-left) vs sample 1 (bottom-right)
    m_hand = torch.zeros(B, H, W)
    m_hand[0, :2, :2] = 1.0
    m_hand[1, 2:, 2:] = 1.0
    ent_map = torch.zeros(B, H, W, dtype=torch.long)
    ent_map[:, :, :2] = 1
    ent_map[:, :, 2:] = 2

    with torch.no_grad():
        with exp.step_context(gt_domain_masks={"hands": m_hand}, gt_entity_cluster_map=ent_map, gt_mix_prob=1.0, gate_override_mode="gt"):
            v_gt = _dit_v(dit, x_t, t, H, W, cond=cond, cond_valid_mask=cmask, scene_cond=sc, scene_valid_mask=sm, scene_global=sg)

        with exp.step_context(gt_domain_masks={"hands": m_hand}, gt_entity_cluster_map=ent_map, gt_mix_prob=1.0, gate_override_mode="wrong_mask"):
            v_wrong = _dit_v(dit, x_t, t, H, W, cond=cond, cond_valid_mask=cmask, scene_cond=sc, scene_valid_mask=sm, scene_global=sg)
        assert float((v_gt - v_wrong).abs().max().item()) > 1e-4

        exp.disable_band("address")
        with exp.step_context(gt_domain_masks={"hands": m_hand}, gt_entity_cluster_map=ent_map, gt_mix_prob=1.0, gate_override_mode="gt"):
            v_noaddr = _dit_v(dit, x_t, t, H, W, cond=cond, cond_valid_mask=cmask, scene_cond=sc, scene_valid_mask=sm, scene_global=sg)
        exp.enable_band("address")
        assert float((v_gt - v_noaddr).abs().max().item()) > 1e-5

        exp.set_swap_entity_keys(True)
        with exp.step_context(gt_domain_masks={"hands": m_hand}, gt_entity_cluster_map=ent_map, gt_mix_prob=1.0, gate_override_mode="gt"):
            v_swap = _dit_v(dit, x_t, t, H, W, cond=cond, cond_valid_mask=cmask, scene_cond=sc, scene_valid_mask=sm, scene_global=sg)
        exp.set_swap_entity_keys(False)
        assert float((v_gt - v_swap).abs().max().item()) > 1e-5


def test_oracle3d_procrustes_degenerate_finite_and_normuon_step():
    torch.manual_seed(19)
    dit = _make_tiny_dit()
    for p in dit.parameters():
        p.requires_grad_(False)
    exp = dit.attach_causal_relational_expansion(_make_tiny_crme_cfg(), scale=1.0)
    dit.train()

    # Exact-degenerate s_i == s_j test on Oracle3DRelationalProcrustesLoss
    proc_loss_fn = Oracle3DRelationalProcrustesLoss(dim=128, block_dim=16, max_roi_tokens=64)
    h_deg = torch.ones(2, 16, 128, requires_grad=True)
    roi_small = torch.zeros(2, 16)
    roi_small[0, :4] = 1.0  # < block_dim=16 -> Boundary A returns exact 0.0
    assert float(proc_loss_fn(h_deg, h_deg.detach(), roi_small).item()) == 0.0

    roi_full = torch.ones(2, 16)
    loss_deg = proc_loss_fn(h_deg, h_deg.detach(), roi_full)
    assert torch.isfinite(loss_deg)
    loss_deg.backward()
    assert h_deg.grad is not None and torch.isfinite(h_deg.grad).all()

    # Full forward/backward + NorMuonNS8 + SAMuon-16 step with frozen trunk L0..L1 untouched
    opt, manifest = build_crme_normuon_optimizer(exp, lr_muon=5e-4, lr_adam=2e-4, samuon=True, samuon_warmup_steps=0)
    assert len(manifest["muon_2d"]) > 0 and len(manifest["adam_readout_gate"]) > 0
    assert all("out_proj" not in n and not n.startswith("gate_head.") for n in manifest["muon_2d"])

    B, H, W = 2, 4, 4
    x_t = torch.randn(B, H * W, 16)
    t = torch.tensor([0.30, 0.50])
    cond = torch.randn(B, 5, 64)
    cmask = torch.ones(B, 5, dtype=torch.bool)
    m_hand = torch.ones(B, H, W)

    dit._capture_post_blocks_h = True
    with torch.no_grad():
        dit.set_causal_expansion_scale("crme_test", 0.0)
        _ = _dit_v(dit, x_t, t, H, W, cond=cond, cond_valid_mask=cmask)
        h_oracle = dit._last_post_blocks_h.detach().clone()

    dit.set_causal_expansion_scale("crme_test", 1.0)
    with exp.step_context(gt_domain_masks={"hands": m_hand}, gt_mix_prob=0.5, capture_h_final=True):
        v_pred = _dit_v(dit, x_t, t, H, W, cond=cond, cond_valid_mask=cmask)
        h_blind = dit._last_post_blocks_h
    assert h_blind is not None and exp.last_routing is not None

    loss = v_pred.pow(2).mean() + 0.1 * proc_loss_fn(h_blind, h_oracle, m_hand.reshape(B, -1))
    loss = loss + 0.1 * torch.nn.functional.binary_cross_entropy_with_logits(
        exp.last_routing.domain_logits[..., 0], m_hand.reshape(B, -1)
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    # Frozen trunk block 0 MUST have zero/None grad
    assert dit.blocks[0].qkv.weight.grad is None
    # Trainable expansion out_proj & gate_head MUST have finite gradients
    assert exp.layers["5"].out_proj.weight.grad is not None and torch.isfinite(exp.layers["5"].out_proj.weight.grad).all()
    assert exp.gate_head.domain_head.weight.grad is not None and torch.isfinite(exp.gate_head.domain_head.weight.grad).all()
    opt.step()
    for p in exp.parameters():
        assert torch.isfinite(p).all()


def test_fail_closed_save_load_roundtrip(tmp_path: Path):
    torch.manual_seed(23)
    dit = _make_tiny_dit()
    exp = dit.attach_causal_relational_expansion(_make_tiny_crme_cfg(), scale=1.0)
    with torch.no_grad():
        for p in exp.parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, std=0.05)

    bundle = tmp_path / "crme_test.safetensors"
    save_causal_expansion_bundle(dit, "crme_test", bundle, parent_ckpt_sha256="deadbeef", dtype=torch.float32)

    B, H, W = 1, 4, 4
    x_t = torch.randn(B, H * W, 16)
    t = torch.tensor([0.4])
    cond = torch.randn(B, 4, 64)
    cmask = torch.ones(B, 4, dtype=torch.bool)
    with torch.no_grad():
        exp.gate_head.domain_head.bias.fill_(2.0)
        save_causal_expansion_bundle(dit, "crme_test", bundle, parent_ckpt_sha256="deadbeef", dtype=torch.float32)
        v_ref = _dit_v(dit, x_t, t, H, W, cond=cond, cond_valid_mask=cmask)

    dit.detach_causal_relational_expansion("crme_test")

    # Reject wrong parent_ckpt_sha256 BEFORE mutating dit!
    with pytest.raises(ValueError, match="parent_ckpt_sha256"):
        load_causal_expansion_bundle(dit, bundle, expected_parent_sha256="wrongsha")
    assert "crme_test" not in dit.causal_expansions

    # Clean load -> bit-exact parity!
    load_causal_expansion_bundle(dit, bundle, expected_parent_sha256="deadbeef")
    with torch.no_grad():
        v_loaded = _dit_v(dit, x_t, t, H, W, cond=cond, cond_valid_mask=cmask)
    assert float((v_loaded - v_ref).abs().max().item()) == 0.0


def test_production_706m_param_footprint_under_100mb():
    cfg = CausalRelationalExpansionConfig(
        name="crme_v1_prod",
        domains=("hands", "pose_limbs", "multi_entity", "niche_contact"),
        layer_indices=(12, 14, 16, 18, 20, 23),
        layer_modes=("spectral_chordal", "polar_chordal") * 3,
        gate_layer_idx=11,
        dim=1024,
        attn_dim=512,
        num_heads=8,
        cond_dim=2048,
        scene_dim=1024,
        time_dim=1024,
        ffn_mult=2.0,
        use_triton=False,
    )
    exp = CausalRelationalMultirotaryExpansion(cfg)
    n_params = sum(p.numel() for p in exp.parameters())
    est_bf16_mb = (n_params * 2) / 1e6
    assert 40_000_000 <= n_params <= 52_000_000, f"Unexpected param count: {n_params}"
    assert est_bf16_mb < 105.0, f"Expected < 105 MB bf16 standalone bundle, got {est_bf16_mb:.1f} MB"
