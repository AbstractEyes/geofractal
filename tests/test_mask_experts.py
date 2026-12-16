"""CPU parity & invariant tests for Mask-Governed Address-Served Multi-Experts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from geofractal.model.unified_flow_dit import (
    AddressServedMaskExpertBlock,
    MaskGovernedFlowLoss,
    SimplexMaskAddressBank,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    apply_mask_control_mode,
    compute_trunk_fingerprint,
    compute_write_effective_rank,
    expand_tiny_mask_halo,
    inject_masks_into_rotary_phases,
    load_mask_expert_bundle,
    partition_mask_expert_param_groups,
    save_mask_expert_bundle,
)


def _tiny_dit() -> UnifiedFlowDiT:
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,
        hidden_dim=64,
        cond_dim=32,
        num_layers=4,
        num_heads=4,
        mlp_ratio=2.0,
        phase_pairs=8,
        layer_modes=("chordal", "softmax", "chordal", "softmax"),
        find_layers=(1, 3),
        flow_shift=2.5,
    )
    torch.manual_seed(0)
    return UnifiedFlowDiT(cfg).eval()


def test_zero_birth_snap_out_and_per_block_outside_mask_exact_zero():
    dit = _tiny_dit()
    B, gh, gw = 2, 4, 4
    N = gh * gw
    x_t = torch.randn(B, N, 16)
    t = torch.tensor([0.3, 0.7])
    cond = torch.randn(B, 6, 32)
    cond_m = torch.ones(B, 6, dtype=torch.bool)

    with torch.no_grad():
        v_base, _ = dit(x_t, t, gh, gw, cond=cond, cond_valid_mask=cond_m, find_enabled=False)

    dit.attach_mask_expert("face", mask_domain="face", layer_indices=(2, 3), halo_min_tokens=0)
    dit.attach_mask_expert("body", mask_domain="body", layer_indices=(2, 3), halo_min_tokens=0)

    face_mask = torch.zeros(B, gh, gw)
    face_mask[0, 1:3, 1:3] = 1.0
    face_mask[1, 0:2, 2:4] = 1.0
    body_mask = torch.zeros(B, gh, gw)
    body_mask[:, 1:, 1:] = 1.0

    with torch.no_grad():
        v_birth, _ = dit(
            x_t, t, gh, gw, cond=cond, cond_valid_mask=cond_m, find_enabled=False,
            domain_masks={"face": face_mask, "body": body_mask},
        )
    # 1. Bit-exact 0.0 delta at birth
    assert torch.equal(v_birth, v_base), f"max birth delta={(v_birth - v_base).abs().max().item()}"

    # 2. Perturb face expert weights -> check per-block outside-mask write is exact 0.0
    with torch.no_grad():
        for blk in dit.mask_experts["face"].values():
            blk.out_proj.weight.fill_(0.05)

    h_in = torch.randn(B, N, 64)
    t_emb = dit.time_embed(t)
    g_face = face_mask.reshape(B, N)
    with torch.no_grad():
        h_out = dit.mask_experts["face"]["3"](h_in, t_emb=t_emb, cond=cond, cond_valid_mask=cond_m, write_mask=g_face)
    delta = (h_out - h_in).abs()
    assert delta[g_face == 0].max().item() == 0.0, "Non-zero write outside face mask!"
    assert delta[g_face > 0].max().item() > 1e-4, "Face expert did not write inside mask!"

    # 3. Scale == 0.0 & detach snap-out restore bit-exact base output
    dit.set_mask_expert_scale("face", 0.0)
    with torch.no_grad():
        v_zero_scale, _ = dit(
            x_t, t, gh, gw, cond=cond, cond_valid_mask=cond_m, find_enabled=False,
            domain_masks={"face": face_mask, "body": body_mask},
        )
    assert torch.equal(v_zero_scale, v_base)

    dit.detach_mask_expert("face")
    dit.detach_mask_expert("body")
    with torch.no_grad():
        v_detached, _ = dit(x_t, t, gh, gw, cond=cond, cond_valid_mask=cond_m, find_enabled=False)
    assert torch.equal(v_detached, v_base)


def test_read_global_context_changes_inside_face_output():
    dit = _tiny_dit()
    dit.attach_mask_expert("face", mask_domain="face", layer_indices=(3,), halo_min_tokens=0)
    blk = dit.mask_experts["face"]["3"]
    with torch.no_grad():
        blk.out_proj.weight.normal_(std=0.1)

    B, N, D = 1, 16, 64
    h1 = torch.randn(B, N, D)
    h2 = h1.clone()
    # Mask covers only token 0; modify tokens 8..15 (strictly outside face)
    g = torch.zeros(B, N)
    g[0, 0] = 1.0
    h2[:, 8:, :] += 5.0
    t_emb = dit.time_embed(torch.tensor([0.5]))

    with torch.no_grad():
        y1 = blk(h1, t_emb=t_emb, write_mask=g)
        y2 = blk(h2, t_emb=t_emb, write_mask=g)

    # Inside-face output MUST change because the expert reads the full canvas globally
    assert (y1[0, 0] - y2[0, 0]).abs().max().item() > 1e-4
    # Outside-face output MUST equal unmodified input h1 / h2 identically
    assert torch.equal(y1[:, 1:, :], h1[:, 1:, :])
    assert torch.equal(y2[:, 1:, :], h2[:, 1:, :])


def test_tiny_mask_halo_expansion():
    m = torch.zeros(3, 6, 6)
    m[0, 2, 2] = 1.0        # 1 token (tiny -> should expand to 3x3 = 9 tokens)
    m[1, 1:4, 1:4] = 1.0    # 9 tokens (large -> unchanged)
    # m[2] is all zeros     (empty -> unchanged)
    out = expand_tiny_mask_halo(m, min_tokens=2, halo_radius=1)
    assert int((out[0] > 0).sum().item()) == 9
    assert torch.equal(out[1], m[1])
    assert int((out[2] > 0).sum().item()) == 0


def test_ddp_zero_touch_guard_on_all_empty_mask_batch():
    dit = _tiny_dit().train()
    dit.freeze_trunk()
    dit.attach_mask_expert("face", mask_domain="face", layer_indices=(2, 3), halo_min_tokens=0)

    B, gh, gw = 2, 4, 4
    x_t = torch.randn(B, gh * gw, 16)
    t = torch.tensor([0.4, 0.6])
    cond = torch.randn(B, 5, 32)
    empty_face = torch.zeros(B, gh, gw)

    v_pred, _ = dit(x_t, t, gh, gw, cond=cond, find_enabled=False, domain_masks={"face": empty_face})
    loss = v_pred.pow(2).mean()
    loss.backward()

    # Every trainable parameter in the mask expert must receive a non-None exact-zero gradient (no DDP hang!)
    for name, p in dit.mask_experts["face"].named_parameters():
        assert p.grad is not None, f"Missing grad on {name} (would stall DDP all-reduce!)"
        assert p.grad.abs().max().item() == 0.0, f"Non-zero grad on empty mask batch for {name}"


def test_snap_in_bundle_roundtrip_and_trunk_fingerprint(tmp_path: Path):
    dit = _tiny_dit()
    dit.attach_mask_expert("face", mask_domain="face", layer_indices=(2, 3))
    with torch.no_grad():
        dit.mask_experts["face"]["3"].out_proj.weight.normal_(std=0.02)

    fp_before = compute_trunk_fingerprint(dit)
    bundle_dir = save_mask_expert_bundle(dit, "face", tmp_path / "face_expert")
    assert (bundle_dir / "expert_weights.safetensors").exists()
    assert (bundle_dir / "expert_config.json").exists()

    # Snap out and snap back into a fresh copy of the same trunk
    dit2 = _tiny_dit()
    assert compute_trunk_fingerprint(dit2) == fp_before
    load_mask_expert_bundle(dit2, bundle_dir, verify_trunk=True)

    for (k1, v1), (k2, v2) in zip(
        sorted(dit.mask_experts["face"].state_dict().items()),
        sorted(dit2.mask_experts["face"].state_dict().items()),
    ):
        assert k1 == k2 and torch.equal(v1, v2)

    # Mutating trunk must trigger fingerprint verification failure
    with torch.no_grad():
        dit2.patch_in.weight.add_(0.1)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_mask_expert_bundle(dit2, bundle_dir, name="face_copy", verify_trunk=True)


def test_mask_governed_flow_loss_algebraic_equivalence_and_domain_focus():
    torch.manual_seed(7)
    B, C, H, W = 2, 4, 8, 8
    x0 = torch.randn(B, C, H, W)
    eps = torch.randn(B, C, H, W)
    t = torch.tensor([0.25, 0.75])
    x_t = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
    v_target = eps - x0
    v_pred = v_target + 0.1 * torch.randn_like(v_target)

    # Exact algebraic equivalence: ||v_pred - v*||^2 + w_x0 ||x0_pred - x0||^2 == (1 + w_x0*t^2)||v_pred - v*||^2
    w_x0 = 0.25
    v_mse = (v_pred - v_target).pow(2).mean()
    x0_pred = x_t - t[:, None, None, None] * v_pred
    x0_mse = (x0_pred - x0).pow(2).mean()
    expected = v_mse + w_x0 * x0_mse

    loss_fn = MaskGovernedFlowLoss(base_weight=1.0, x0_weight=w_x0, grad_weight=0.0)
    out = loss_fn(v_pred, v_target, t)
    assert torch.allclose(out["loss"], expected, atol=1e-6)

    # Domain focus: put huge error strictly inside a 2-pixel face mask
    face_m = torch.zeros(B, 1, H, W)
    face_m[0, 0, 2, 2:4] = 1.0
    v_bad_face = v_target.clone()
    v_bad_face[0, :, 2, 2:4] += 4.0

    loss_dom_raw = MaskGovernedFlowLoss(
        base_weight=1.0, x0_weight=0.25, grad_weight=0.1,
        domain_weights={"face": 2.0}, domain_grad_weights={"face": 0.2},
        outside_anchor_weight=0.5, min_domain_tokens=0.0,
    )
    res_raw = loss_dom_raw(v_bad_face, v_target, t, domain_masks={"face": face_m}, v_ref=v_target)
    assert res_raw["domain_losses"]["face"].item() > 20.0
    assert res_raw["outside_anchor_loss"].item() == 0.0  # outside face equals v_ref identically
    assert res_raw["domain_active_tokens"]["face"] == pytest.approx(2.0)

    # Denominator floor dampens tiny 2-pixel domain gradient variance cleanly
    loss_dom_floored = MaskGovernedFlowLoss(
        base_weight=1.0, x0_weight=0.25, grad_weight=0.1,
        domain_weights={"face": 2.0}, domain_grad_weights={"face": 0.2},
        min_domain_tokens=16.0,
    )
    res_floored = loss_dom_floored(v_bad_face, v_target, t, domain_masks={"face": face_m})
    assert res_floored["domain_losses"]["face"].item() < res_raw["domain_losses"]["face"].item() * 0.2
    assert res_floored["domain_loss_scales"]["face"] == pytest.approx(2.0 / 16.0)


def test_rotary_mask_injection_priority_and_cross_process_determinism():
    bank = SimplexMaskAddressBank(phase_pairs=8)
    face = torch.zeros(1, 4, 4)
    face[0, 1, 1] = 1.0
    body = torch.zeros(1, 4, 4)
    body[0, 1:3, 1:3] = 1.0

    q_ph, q_bound = inject_masks_into_rotary_phases(
        {"face": face, "body": body}, bank, priority=("face", "body")
    )
    # Token (1,1) = index 5 must carry face phase, token (2,2) = index 10 must carry body phase
    assert q_bound[0, 5].item() and q_bound[0, 10].item() and not q_bound[0, 0].item()
    assert torch.allclose(q_ph[0, 5], bank.phase_of("face"))
    assert torch.allclose(q_ph[0, 10], bank.phase_of("body"))

    # Two fresh subprocesses with different PYTHONHASHSEED must produce identical phase vectors
    cmd = [
        sys.executable, "-c",
        "from geofractal.model.unified_flow_dit import SimplexMaskAddressBank; "
        "b = SimplexMaskAddressBank(8); print(b.phase_of('face').tolist())"
    ]
    env1 = {**os.environ, "PYTHONHASHSEED": "11"}
    env2 = {**os.environ, "PYTHONHASHSEED": "9999"}
    o1 = subprocess.check_output(cmd, env=env1, text=True).strip()
    o2 = subprocess.check_output(cmd, env=env2, text=True).strip()
    assert o1 == o2


def test_partition_mask_expert_param_groups_routes_readout_to_adam():
    dit = _tiny_dit()
    dit.freeze_trunk()
    dit.attach_mask_expert("face", mask_domain="face", layer_indices=(2, 3))
    groups, manifest = partition_mask_expert_param_groups(dit, adam_lr=2e-4, muon_lr=6e-4, weight_decay=0.0)
    assert len(groups) == 2
    assert any(n.endswith(".q_proj.weight") for n in manifest["muon_2d"])
    assert any(n.endswith(".ffn_w1.weight") for n in manifest["muon_2d"])
    assert all(not n.endswith(".out_proj.weight") for n in manifest["muon_2d"])
    assert any(n.endswith(".out_proj.weight") for n in manifest["adam_readout_aux"])
    assert all(g["weight_decay"] == 0.0 for g in groups)


def test_ieee754_zero_times_nan_outside_mask_guard():
    """Verify torch.where gating guarantees bit-exact 0.0 outside mask even if delta overflows to NaN/Inf."""
    blk = AddressServedMaskExpertBlock(dim=32, cond_dim=None, time_dim=None, num_heads=4, hidden_mult=2.0).eval()
    x = torch.randn(1, 8, 32)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    # Inject NaN/Inf strictly into out_proj output at unmasked positions via forward hook
    def _corrupt_outside(_mod, _inp, out):
        corrupted = out.clone()
        corrupted[:, 2:5, :] = float("nan")
        corrupted[:, 5:, :] = float("inf")
        corrupted[:, :2, :] = 0.25
        return corrupted

    handle = blk.out_proj.register_forward_hook(_corrupt_outside)
    try:
        out = blk(x, write_mask=mask, scale=1.0)
    finally:
        handle.remove()

    assert torch.isfinite(out).all(), "NaN/Inf leaked outside the mask via 0.0 * NaN!"
    assert torch.equal(out[:, 2:, :], x[:, 2:, :]), "Outside-mask tokens must remain bit-exact unchanged"
    assert torch.allclose(out[:, :2, :] - x[:, :2, :], torch.full_like(x[:, :2, :], 0.25))


def test_member_dropout_wrong_mask_and_write_effective_rank(tmp_path: Path):
    # 1. member_dropout drops during train, never during eval
    torch.manual_seed(0)
    blk = AddressServedMaskExpertBlock(dim=32, num_heads=4, member_dropout=0.5)
    with torch.no_grad():
        blk.out_proj.weight.normal_(std=0.1)
    x = torch.randn(8, 6, 32)
    mask = torch.ones(8, 6)
    blk.eval()
    out_eval = blk(x, write_mask=mask)
    assert ((out_eval - x).abs().amax(dim=(1, 2)) > 0).all()

    blk.train()
    out_train = blk(x, write_mask=mask)
    per_sample_diff = (out_train - x).abs().amax(dim=(1, 2))
    assert (per_sample_diff == 0).any() and (per_sample_diff > 0).any()

    # 2. wrong_mask control rolls across batch preserving exact mask areas
    g = torch.zeros(2, 16)
    g[0, :4] = 1.0
    g[1, 10:12] = 1.0
    g_wrong = apply_mask_control_mode(g, mode="wrong_mask")
    assert torch.equal(g_wrong[0], g[1]) and torch.equal(g_wrong[1], g[0])
    assert apply_mask_control_mode(g, mode="unmasked") is None

    # 3. compute_write_effective_rank distinguishes rank-1 generic write vs full-rank write
    torch.manual_seed(42)
    v = torch.randn(1, 1, 32)
    generic_delta = v.expand(2, 16, 32).clone()
    rich_delta = torch.randn(2, 16, 32)
    r_gen = compute_write_effective_rank(generic_delta)
    r_rich = compute_write_effective_rank(rich_delta)
    assert r_gen["erank_sv"] == pytest.approx(1.0, abs=1e-4)
    assert r_rich["erank_sv"] > 15.0

    # 4. content_sha256 tamper rejection in load_mask_expert_bundle
    dit = _tiny_dit()
    dit.attach_mask_expert("face", mask_domain="face", layer_indices=(2, 3), member_dropout=0.25, mask_mode="wrong_mask")
    bundle = save_mask_expert_bundle(dit, "face", tmp_path / "b")
    import json
    cfg_p = bundle / "expert_config.json"
    data = json.loads(cfg_p.read_text())
    assert data["member_dropout"] == pytest.approx(0.25) and data["mask_mode"] == "wrong_mask"
    data["content_sha256"] = "0" * 64
    cfg_p.write_text(json.dumps(data))
    dit2 = _tiny_dit()
    with pytest.raises(ValueError, match="content_sha256 mismatch"):
        load_mask_expert_bundle(dit2, bundle, verify_trunk=True, verify_sha256=True)


def test_per_sample_domain_norm_exact_ddp_and_ga_parity():
    """Verify per_sample_domain_norm=True makes masked loss + gradients algebraically invariant
    across (1-GPU mbs=4, 1-GPU mbs=2 GA=2, 4-GPU DDP mbs=1) even when ranks have wildly
    different mask areas or completely empty masks (0 pixels).
    """
    torch.manual_seed(17)
    B, C, H, W = 4, 4, 8, 8
    v_target = torch.randn(B, C, H, W)
    v_pred_base = (v_target + 0.35 * torch.randn_like(v_target)).detach()
    v_ref = (v_target + 0.05 * torch.randn_like(v_target)).detach()
    t = torch.tensor([0.2, 0.4, 0.6, 0.8])

    # Deliberately asymmetric masks: sample 0 has tiny 2px face, sample 1 has huge 25px face,
    # samples 2 and 3 have ZERO face pixels (simulating empty-mask DDP ranks!)
    face_m = torch.zeros(B, 1, H, W)
    face_m[0, 0, 1, 1:3] = 1.0
    face_m[1, 0, 1:6, 1:6] = 1.0
    body_m = torch.zeros(B, 1, H, W)
    body_m[0, 0, 0:4, 0:4] = 1.0
    body_m[1, 0, 0:7, 0:7] = 1.0
    body_m[2, 0, 2:6, 2:6] = 1.0
    # sample 3 has empty body AND empty face
    spatial_m = torch.ones(B, 1, H, W)
    spatial_m[2, 0, :4, :] = 0.25

    def _eval_split(per_sample: bool, n_splits: int):
        crit = MaskGovernedFlowLoss(
            base_weight=1.0,
            x0_weight=0.25,
            grad_weight=0.15,
            domain_weights={"face": 2.0, "body": 1.5},
            domain_grad_weights={"face": 0.2, "body": 0.1},
            outside_anchor_weight=0.5,
            min_domain_tokens=4.0,
            per_sample_domain_norm=per_sample,
        )
        v_in = v_pred_base.clone().requires_grad_(True)
        total_loss = 0.0
        chunk = B // n_splits
        for s in range(n_splits):
            sl = slice(s * chunk, (s + 1) * chunk)
            out = crit(
                v_in[sl],
                v_target[sl],
                t[sl],
                domain_masks={"face": face_m[sl], "body": body_m[sl]},
                spatial_loss_mask=spatial_m[sl],
                v_ref=v_ref[sl],
            )
            (out["loss"] / float(n_splits)).backward()
            total_loss += float(out["loss"].item()) / float(n_splits)
        return total_loss, v_in.grad.detach().clone()

    l_b4, g_b4 = _eval_split(per_sample=True, n_splits=1)
    l_b2, g_b2 = _eval_split(per_sample=True, n_splits=2)
    l_b1, g_b1 = _eval_split(per_sample=True, n_splits=4)

    assert abs(l_b4 - l_b2) < 1e-6, f"b4 vs b2 loss drift: {l_b4} vs {l_b2}"
    assert abs(l_b4 - l_b1) < 1e-6, f"b4 vs b1 loss drift: {l_b4} vs {l_b1}"
    assert (g_b4 - g_b2).abs().max().item() < 1e-6
    assert (g_b4 - g_b1).abs().max().item() < 1e-6

    # Negative control: batch-pooled normalization (per_sample=False) breaks invariance when mbs changes
    l_pool_b4, _ = _eval_split(per_sample=False, n_splits=1)
    l_pool_b1, _ = _eval_split(per_sample=False, n_splits=4)
    assert abs(l_pool_b4 - l_pool_b1) > 0.05, (
        f"Expected batch-pooled loss to diverge across mbs=4 vs mbs=1 ({l_pool_b4} vs {l_pool_b1})"
    )


def test_masked_abstention_union_off_domain_and_per_member_nested():
    from geofractal.model.unified_flow_dit import compute_abstention_diagnostics

    torch.manual_seed(11)
    B, C, H, W = 2, 4, 8, 8
    v_bare = torch.randn(B, C, H, W)
    v_target = torch.randn(B, C, H, W)
    t = torch.tensor([0.3, 0.7])

    # Sample 0 has nested face inside body; sample 1 is completely off-domain (empty masks!)
    body_m = torch.zeros(B, H, W)
    body_m[0, 1:7, 1:7] = 1.0
    face_m = torch.zeros(B, H, W)
    face_m[0, 2:4, 2:4] = 1.0

    # Construct v_armed that ONLY writes inside union mask (0 outside) -> union abstention == 0!
    v_armed_clean = v_bare.clone()
    v_armed_clean[0, :, 1:7, 1:7] += 1.5
    crit_u = MaskGovernedFlowLoss(
        base_weight=0.0,
        grad_weight=0.0,
        domain_weights={"face": 0.0, "body": 0.0},
        domain_grad_weights={"face": 0.0, "body": 0.0},
        per_sample_domain_norm=True,
        abstention_weight=2.0,
        abstention_mode="union",
    )
    out_clean = crit_u(v_armed_clean, v_target, t, domain_masks={"face": face_m, "body": body_m}, v_ref=v_bare)
    assert float(out_clean["abstention_loss"].item()) == pytest.approx(0.0, abs=1e-7)
    assert out_clean["outside_drift_l2"] == pytest.approx(0.0, abs=1e-7)

    # Now leak +1.0 on off-domain sample 1 (empty mask -> whole image is outside!)
    v_armed_leak = v_armed_clean.clone().requires_grad_(True)
    v_armed_leak_mod = v_armed_leak + torch.stack([torch.zeros(C, H, W), torch.ones(C, H, W)], dim=0)
    out_leak = crit_u(v_armed_leak_mod, v_target, t, domain_masks={"face": face_m, "body": body_m}, v_ref=v_bare)
    # Sample 0 outside mse = 0, sample 1 outside mse = 1.0 -> mean = 0.5 -> weighted = 2.0 * 0.5 = 1.0
    assert float(out_leak["abstention_loss"].item()) == pytest.approx(0.5, rel=1e-4)
    assert float(out_leak["loss"].item()) == pytest.approx(1.0, rel=1e-4)
    out_leak["loss"].backward()
    # Gradient pushes sample 1 everywhere, and is zero inside sample 0's union mask!
    assert v_armed_leak.grad[0, :, 1:7, 1:7].abs().max().item() == 0.0
    assert v_armed_leak.grad[1].abs().mean().item() > 0.0

    # Per-member nested abstention: body legitimately writes in body\face; face only writes in face!
    # v_without_face = v_bare + body_delta (so v_armed == v_without_face everywhere outside face!)
    # v_without_body = v_bare + face_delta (so v_armed == v_without_body everywhere outside body!)
    body_delta = torch.zeros(B, C, H, W)
    body_delta[0, :, 1:7, 1:7] = 0.8
    face_delta = torch.zeros(B, C, H, W)
    face_delta[0, :, 2:4, 2:4] = 1.2
    v_armed_nested = v_bare + body_delta + face_delta
    v_without_face = v_bare + body_delta
    v_without_body = v_bare + face_delta

    crit_pm = MaskGovernedFlowLoss(
        base_weight=0.0,
        grad_weight=0.0,
        domain_weights={"face": 0.0, "body": 0.0},
        domain_grad_weights={"face": 0.0, "body": 0.0},
        per_sample_domain_norm=True,
        abstention_weight=1.0,
        abstention_mode="per_member",
    )
    out_pm = crit_pm(
        v_armed_nested,
        v_target,
        t,
        domain_masks={"face": face_m, "body": body_m},
        v_ref=v_bare,
        v_ref_by_domain={"face": v_without_face, "body": v_without_body},
    )
    # Neither member fights the other's valid write inside its own domain!
    assert float(out_pm["domain_abstention_losses"]["face"].item()) == pytest.approx(0.0, abs=1e-7)
    assert float(out_pm["domain_abstention_losses"]["body"].item()) == pytest.approx(0.0, abs=1e-7)

    # Diagnostics helper check
    diag = compute_abstention_diagnostics(v_armed_clean, v_bare, v_target, domain_masks={"face": face_m, "body": body_m})
    assert diag["outside_drift_l2"] == pytest.approx(0.0, abs=1e-7)
    assert "face" in diag["inside_armed_mse"] and "body" in diag["inside_bare_mse"]


def test_sample_weights_and_abstention_exact_batch_split_parity():
    """Verify Lever 3 (sample_weights) + Lever 4 (abstention) preserve 1-GPU GA vs 4-GPU DDP invariance."""
    torch.manual_seed(99)
    B, C, H, W = 4, 4, 8, 8
    v_pred = torch.randn(B, C, H, W)
    v_target = torch.randn(B, C, H, W)
    v_bare = torch.randn(B, C, H, W)
    v_wo_face = torch.randn(B, C, H, W)
    v_wo_body = torch.randn(B, C, H, W)
    t = torch.tensor([0.2, 0.4, 0.6, 0.8])
    # Dataset-normalized weights (mean == 1.0)
    sw = torch.tensor([0.4, 0.8, 1.2, 1.6])

    face_m = torch.zeros(B, H, W)
    face_m[0, 2:4, 2:4] = 1.0
    face_m[2, 1:3, 5:7] = 1.0
    body_m = torch.zeros(B, H, W)
    body_m[0, 1:7, 1:7] = 1.0
    body_m[1, 2:6, 2:6] = 1.0
    body_m[2, 0:6, 3:8] = 1.0
    # Sample 3 has empty masks (pure off-domain row)

    for amode in ("union", "per_member"):
        crit = MaskGovernedFlowLoss(
            base_weight=1.0,
            x0_weight=0.25,
            grad_weight=0.15,
            domain_weights={"face": 3.0, "body": 1.5},
            domain_grad_weights={"face": 0.2, "body": 0.1},
            min_domain_tokens=4.0,
            per_sample_domain_norm=True,
            abstention_weight=2.0,
            abstention_mode=amode,
        )

        def _eval(n_splits: int):
            v_in = v_pred.clone().requires_grad_(True)
            tot = 0.0
            chunk = B // n_splits
            for s in range(n_splits):
                sl = slice(s * chunk, (s + 1) * chunk)
                out = crit(
                    v_in[sl],
                    v_target[sl],
                    t[sl],
                    domain_masks={"face": face_m[sl], "body": body_m[sl]},
                    v_ref=v_bare[sl],
                    v_ref_by_domain={"face": v_wo_face[sl], "body": v_wo_body[sl]},
                    sample_weights=sw[sl],
                )
                (out["loss"] / float(n_splits)).backward()
                tot += float(out["loss"].item()) / float(n_splits)
            return tot, v_in.grad.detach().clone()

        l4, g4 = _eval(1)
        l2, g2 = _eval(2)
        l1, g1 = _eval(4)
        assert abs(l4 - l2) < 1e-6, f"{amode} b4 vs b2 loss: {l4} vs {l2}"
        assert abs(l4 - l1) < 1e-6, f"{amode} b4 vs b1 loss: {l4} vs {l1}"
        assert (g4 - g2).abs().max().item() < 1e-6
        assert (g4 - g1).abs().max().item() < 1e-6


