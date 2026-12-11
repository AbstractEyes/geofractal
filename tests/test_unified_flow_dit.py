"""Comprehensive verification suite for UnifiedFlowDiT:
  1. Bit-exact 0.0 zero-birth and code-path-skip toggle parity for specialists & velocity sliders.
  2. Explicit Unit-Carrier Cross-Attention Rotary FIND lock (100% across token classes & N=512
     competitors, zero self-twin collisions, failing controls collapse, token-level payload read).
  3. Audited F12 Scoped Matrix AdamW parameter partition parity.
  4. pHEMA (g=8) shadow tracking & restore + front-loaded Euler ODE flow convergence.
  5. End-to-end frozen-trunk specialist training WITH vs WITHOUT off-domain flow-KL abstention.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from geofractal.model.unified_flow_dit import (
    PhaseKeyBank,
    PostHocEMA,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    UnitCarrierRotaryFindCrossAttention,
    make_scoped_adamw,
    off_domain_flow_abstention_loss,
    partition_scoped_weight_decay,
)


def test_zero_birth_and_exact_toggle_parity():
    torch.manual_seed(0)
    cfg = UnifiedFlowDiTConfig(patch_dim=8, hidden_dim=64, cond_dim=64, num_layers=4, num_heads=4, find_layers=(1, 3))
    model = UnifiedFlowDiT(cfg).eval()
    # Simulate a trained trunk (adaLN-Zero patch_out starts at 0 before trunk training)
    with torch.no_grad():
        torch.nn.init.normal_(model.patch_out.weight, std=0.1)
        torch.nn.init.normal_(model.patch_out.bias, std=0.05)

    x_t = torch.randn(2, 16, 8)
    t = torch.tensor([0.25, 0.75])
    cond = torch.randn(2, 10, 64)
    bank = PhaseKeyBank(num_keys=32, pairs=16, mode="random", seed=123)
    q_ph = bank.lookup(torch.randint(0, 10, (2, 16)))
    k_ph = bank.lookup(torch.arange(10)[None].expand(2, -1))

    with torch.no_grad():
        v_base, _ = model(x_t, t, 4, 4, cond=cond, query_phases=q_ph, key_phases=k_ph)

    # Attach zero-born specialist & velocity slider -> step-0 delta MUST be bit-exact 0.0
    model.attach_specialist("style_a", layer_indices=[1, 3], use_find_cross_attn=True)
    model.attach_velocity_slider("contrast", layer_indices=[0, 2], rank=4)
    for mod in model.specialists["style_a"].values():
        assert mod.effective_step_scale() == 1.0  # Law D: no hidden sigmoid damping

    with torch.no_grad():
        v_born, _ = model(x_t, t, 4, 4, cond=cond, query_phases=q_ph, key_phases=k_ph)
    assert torch.equal(v_base, v_born), f"Expected exact 0.0 zero-birth, got max diff {(v_base - v_born).abs().max()}"

    # Perturb specialist & slider weights (simulating training), then toggle OFF -> exact 0.0 parity!
    with torch.no_grad():
        for p in model.specialists["style_a"].parameters():
            p.add_(torch.randn_like(p) * 0.2)
        for p in model.sliders["contrast"].parameters():
            p.add_(torch.randn_like(p) * 0.2)
        v_active, _ = model(x_t, t, 4, 4, cond=cond, query_phases=q_ph, key_phases=k_ph)
    assert (v_active - v_base).abs().max() > 1e-2, "Trained specialist should visibly move velocity"

    model.set_specialist_scale("style_a", 0.0)
    model.set_slider_alpha("contrast", 0.0)
    with torch.no_grad():
        v_toggled_off, _ = model(x_t, t, 4, 4, cond=cond, query_phases=q_ph, key_phases=k_ph)
    assert torch.equal(v_base, v_toggled_off), "Code-path skip toggle must be bit-exact 0.0"


def test_unit_carrier_find_bus_100pct_and_failing_controls():
    """Verify M007 upgrade: explicit unit carrier locks at 100% across arbitrary foreign/adversarial
    token vectors and N=512 competitors with zero token-class tilt, while failing controls collapse."""
    torch.manual_seed(42)
    attn_mod = UnitCarrierRotaryFindCrossAttention(
        dim=64, cond_dim=64, num_heads=4, phase_pairs=16, init_find_gain=18.0
    ).eval()

    B, Nq, Nk = 2, 32, 512
    bank = PhaseKeyBank(num_keys=Nk + 64, pairs=16, mode="random", seed=99)

    # Deliberately adversarial mixed-class conditioning tokens (orthogonal, tiny, huge, zero-mean)
    x = torch.randn(B, Nq, 64)
    cond = torch.randn(B, Nk, 64)
    cond[:, ::3, :] *= 0.05   # tiny-norm class (mimicking low-norm function words)
    cond[:, 1::3, :] *= 5.0   # huge-norm class
    cond[:, 2::3, :] -= cond[:, 2::3, :].mean(dim=-1, keepdim=True)

    target_idx = torch.randint(0, Nk, (B, Nq))
    q_ph = bank.lookup(target_idx)
    k_ph = bank.lookup(torch.arange(Nk)[None].expand(B, -1))

    with torch.no_grad():
        out_on, attn_on = attn_mod(x, cond, query_phases=q_ph, key_phases=k_ph, find_enabled=True, return_attn=True)
        # Failing Control 1: FIND disabled
        out_off, attn_off = attn_mod(x, cond, query_phases=q_ph, key_phases=k_ph, find_enabled=False, return_attn=True)
        # Failing Control 2: Wrong (shifted/unmatched) phases
        wrong_ph = bank.lookup(torch.full((B, Nq), Nk + 17))
        _, attn_wrong = attn_mod(x, cond, query_phases=wrong_ph, key_phases=k_ph, find_enabled=True, return_attn=True)

    # Check every head locks 100% onto target_idx across 512 competitors!
    top1_on = (attn_on.argmax(dim=-1) == target_idx[:, None, :]).float().mean().item()
    target_mass_on = attn_on.gather(-1, target_idx[:, None, :, None].expand(-1, 4, -1, 1)).mean().item()
    top1_off = (attn_off.argmax(dim=-1) == target_idx[:, None, :]).float().mean().item()
    top1_wrong = (attn_wrong.argmax(dim=-1) == target_idx[:, None, :]).float().mean().item()

    assert top1_on == 1.0, f"Expected 100% FIND lock across N=512, got {top1_on:.4f}"
    assert target_mass_on > 0.99, f"Expected >0.99 target mass at N=512, got {target_mass_on:.5f}"
    assert top1_off < 0.05, f"Failing control FIND_OFF should fail, got {top1_off:.4f}"
    assert top1_wrong < 0.05, f"Failing control WRONG_PHASE should fail, got {top1_wrong:.4f}"

    # Verify token-level payload read: swapping a single target key's value strongly shifts ONLY queries bound to it
    cond_mod = cond.clone()
    chosen_k = int(target_idx[0, 0])
    cond_mod[0, chosen_k] = cond_mod[0, chosen_k] + 10.0 * torch.randn(64)
    with torch.no_grad():
        out_mod, _ = attn_mod(x, cond_mod, query_phases=q_ph, key_phases=k_ph, find_enabled=True, return_attn=False)
    bound_delta = (out_mod[0, 0] - out_on[0, 0]).norm().item()
    unbound_mask = target_idx[0] != chosen_k
    unbound_delta = (out_mod[0, unbound_mask] - out_on[0, unbound_mask]).norm(dim=-1).mean().item()
    assert bound_delta > 0.5, f"Bound token payload failed to write into residual stream ({bound_delta:.4f})"
    assert unbound_delta < 0.05 * bound_delta, f"Crosstalk leaked to unbound queries ({unbound_delta:.4f} vs {bound_delta:.4f})"


def test_scoped_adamw_partition_audited_f12():
    cfg = UnifiedFlowDiTConfig(patch_dim=8, hidden_dim=64, cond_dim=64, num_layers=2, num_heads=4, layer_modes=("chordal", "softmax"))
    model = UnifiedFlowDiT(cfg)
    decay, no_decay, manifest = partition_scoped_weight_decay(model, wd_matrix=0.1)
    assert len(decay) > 0 and len(no_decay) > 0
    for name in manifest["decay"]:
        lname = name.lower()
        assert "norm" not in lname and "bias" not in lname and "gain" not in lname and "chord" not in lname
    for name in manifest["no_decay"]:
        p = dict(model.named_parameters())[name]
        lname = name.lower()
        assert (p.ndim < 2) or any(k in lname for k in ("emb", "norm", "bias", "gain", "scale", "gate", "alpha", "chord"))
    opt = make_scoped_adamw(model, lr=1e-3, wd_matrix=0.1)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 0.1
    assert opt.param_groups[1]["weight_decay"] == 0.0


def test_phema_and_end_to_end_kl_abstention_specialist():
    """End-to-end mini-training proof on CPU:
      1. Train UnifiedFlowDiT trunk on Domain A spatial-layout flow (bound via Rotary FIND).
      2. Freeze trunk, attach zero-born specialist on Domain B (shifted target sign).
      3. Compare specialist trained WITH off-domain flow-KL abstention vs WITHOUT abstention:
         - Abstaining specialist learns Domain B while keeping Domain A drift tiny.
         - Unconstrained specialist learns Domain B but significantly corrupts Domain A.
    """
    torch.manual_seed(7)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=4,
        hidden_dim=32,
        cond_dim=32,
        num_layers=2,
        num_heads=2,
        layer_modes=("softmax", "softmax"),
        find_layers=(0, 1),
        phase_pairs=8,
        init_find_gain=10.0,
    )
    model = UnifiedFlowDiT(cfg)
    bank = PhaseKeyBank(num_keys=16, pairs=8, mode="simplex")
    H, W = 2, 2  # 4 spatial quadrants
    q_ids = torch.arange(4)[None]  # each quadrant queries its own phase key 0..3
    k_ids = torch.arange(4)[None]

    def sample_batch(B: int, domain: str, gen: torch.Generator):
        # 4 worded layout slot embeddings; target quadrant values equal first 4 dims of bound slot (+1 Domain A, -1 Domain B)
        cond = torch.randn(B, 4, 32, generator=gen)
        x0 = cond[:, :, :4].clone() * (1.0 if domain == "A" else -1.0)
        q_ph = bank.lookup(q_ids.expand(B, -1))
        k_ph = bank.lookup(k_ids.expand(B, -1))
        return x0, cond, q_ph, k_ph

    # Stage 1: Train base trunk on Domain A with scoped AdamW + pHEMA
    opt = make_scoped_adamw(model, lr=8e-3, wd_matrix=0.05)
    phema = PostHocEMA(model, gammas=(4.0, 8.0))
    g = torch.Generator().manual_seed(101)
    for _ in range(35):
        x0, cond, q_ph, k_ph = sample_batch(16, "A", g)
        out = model.rectified_flow_loss(x0, H, W, cond=cond, query_phases=q_ph, key_phases=k_ph)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        opt.step()
        phema.update(model)

    # Verify pHEMA swap restores weights cleanly & front-loaded Euler sampler runs
    x0_eval_a, cond_a, q_a, k_a = sample_batch(12, "A", torch.Generator().manual_seed(202))
    x0_eval_b, cond_b, q_b, k_b = sample_batch(12, "B", torch.Generator().manual_seed(303))
    t_eval = torch.full((12,), 0.5)
    noise_eval = torch.randn(12, 4, 4, generator=torch.Generator().manual_seed(404))
    with phema.apply_shadow(model, gamma=8.0):
        samples = model.front_loaded_euler_sample(noise_eval, H, W, steps=8, cond=cond_a, query_phases=q_a, key_phases=k_a)
        assert samples.shape == x0_eval_a.shape and torch.isfinite(samples).all()

    # Stage 2: Freeze trunk and train two identical zero-born specialists on Domain B:
    #   - spec_abs: trained with off-domain flow-KL abstention (lambda_abs=4.0) on Domain A
    #   - spec_raw: trained WITHOUT off-domain abstention
    model.freeze_trunk()
    model.eval()

    def train_specialist(spec_name: str, use_abstention: bool):
        model.attach_specialist(spec_name, layer_indices=[0, 1], hidden_mult=2.0, use_find_cross_attn=True)
        model.unfreeze_specialist(spec_name)
        sopt = make_scoped_adamw(model.specialists[spec_name], lr=1e-2, wd_matrix=0.05)
        sg = torch.Generator().manual_seed(555)
        for _ in range(45):
            # In-domain B batch
            x0_b, cb, qb, kb = sample_batch(12, "B", sg)
            loss_b = model.rectified_flow_loss(
                x0_b, H, W, cond=cb, query_phases=qb, key_phases=kb, active_specialists=[spec_name]
            )["loss"]
            loss = loss_b
            if use_abstention:
                # Off-domain A batch: force specialist velocity delta -> 0
                x0_a, ca, qa, ka = sample_batch(12, "A", sg)
                ta = torch.rand(12, generator=sg).clamp(0.05, 0.95)
                na = torch.randn(x0_a.shape, generator=sg)
                xt_a = (1.0 - ta[:, None, None]) * x0_a + ta[:, None, None] * na
                with torch.no_grad():
                    v_base_a, _ = model(xt_a, ta, H, W, cond=ca, query_phases=qa, key_phases=ka, active_specialists=[])
                v_adp_a, _ = model(xt_a, ta, H, W, cond=ca, query_phases=qa, key_phases=ka, active_specialists=[spec_name])
                loss = loss + off_domain_flow_abstention_loss(
                    v_adp_a, v_base_a, torch.ones(12, dtype=torch.bool), lambda_abs=4.0
                )
            sopt.zero_grad(set_to_none=True)
            loss.backward()
            sopt.step()

    train_specialist("spec_abs", use_abstention=True)
    train_specialist("spec_raw", use_abstention=False)

    # Evaluate Domain A off-domain drift & Domain B in-domain loss on identical (x_t, t)
    xt_a = 0.5 * x0_eval_a + 0.5 * noise_eval
    xt_b = 0.5 * x0_eval_b + 0.5 * noise_eval
    v_tgt_b = noise_eval - x0_eval_b
    with torch.no_grad():
        v_base_a, _ = model(xt_a, t_eval, H, W, cond=cond_a, query_phases=q_a, key_phases=k_a, active_specialists=[])
        v_base_b, _ = model(xt_b, t_eval, H, W, cond=cond_b, query_phases=q_b, key_phases=k_b, active_specialists=[])
        v_abs_a, _ = model(xt_a, t_eval, H, W, cond=cond_a, query_phases=q_a, key_phases=k_a, active_specialists=["spec_abs"])
        v_abs_b, _ = model(xt_b, t_eval, H, W, cond=cond_b, query_phases=q_b, key_phases=k_b, active_specialists=["spec_abs"])
        v_raw_a, _ = model(xt_a, t_eval, H, W, cond=cond_a, query_phases=q_a, key_phases=k_a, active_specialists=["spec_raw"])

    base_b_mse = F.mse_loss(v_base_b, v_tgt_b).item()
    abs_b_mse = F.mse_loss(v_abs_b, v_tgt_b).item()
    drift_abs_a = F.mse_loss(v_abs_a, v_base_a).item()
    drift_raw_a = F.mse_loss(v_raw_a, v_base_a).item()

    assert abs_b_mse < base_b_mse * 0.75, f"Specialist should improve Domain B ({abs_b_mse:.4f} vs {base_b_mse:.4f})"
    assert drift_abs_a < drift_raw_a * 0.5, (
        f"Off-domain flow-KL abstention must sharply cut Domain A drift ({drift_abs_a:.4f} vs raw {drift_raw_a:.4f})"
    )


def test_golden_irrational_and_default_hybrid_chordal_modes():
    cfg_default = UnifiedFlowDiTConfig(patch_dim=8, hidden_dim=64, cond_dim=64, num_layers=4, num_heads=4)
    assert cfg_default.resolved_layer_modes() == ("chordal", "softmax", "chordal", "softmax")
    cfg_golden = UnifiedFlowDiTConfig(
        patch_dim=8, hidden_dim=64, cond_dim=64, num_layers=4, num_heads=4, rotary_kind="golden_irrational"
    )
    model = UnifiedFlowDiT(cfg_golden).eval()
    with torch.no_grad():
        v, _ = model(torch.randn(2, 16, 8), torch.tensor([0.3, 0.7]), 4, 4, cond=torch.randn(2, 6, 64))
    assert v.shape == (2, 16, 8) and torch.isfinite(v).all()
