"""Unit tests for zero-born 3-level Reasoning Strength Toggle and decoupled guidance contracts.

Verifies:
  1. Legacy state_dict compatibility (`use_reasoning_level=False` default has zero new keys).
  2. Bit-exact `0.0` zero-birth delta when attaching `enable_reasoning_strength()` to a trained encoder.
  3. Exact `0.0` toggle-off masking for `reasoning_level=0 / "off"` and `reasoning_strength=0.0`.
  4. Smooth continuous interpolation across `reasoning_strength in [0, 1]` + zero weight-decay scoping.
  5. Exact `(0,0)/(1,0)/(0,1)/(1,1)` + `1.01` continuity boundary contract for `apply_reasoning_strength_guidance`
     (standard + x0-APG + decoupled negative + cross-depth contrast).
  6. Real-optimizer warmup-freeze contract (`grad=None` keeps trunk weights & Adam state bit-exact under weight decay).
"""
from __future__ import annotations

import torch

from geofractal.model.unified_flow_dit import (
    LuciaSceneDocumentEncoder,
    LuciaSceneDocumentEncoderConfig,
    REASONING_DEPTH_TO_LEVEL,
    REASONING_LEVELS,
    apply_reasoning_strength_guidance,
    partition_scoped_weight_decay,
)


def _dummy_scene_inputs(B: int = 3, S: int = 6, D_in: int = 64):
    g = torch.Generator().manual_seed(123)
    embs = torch.randn((B, S, D_in), generator=g)
    roles = torch.randint(0, 16, (B, S), generator=g)
    facets = torch.randint(0, 5, (B, S), generator=g)
    provs = torch.randint(0, 3, (B, S), generator=g)  # valid (not unknown=3)
    valid = torch.ones((B, S), dtype=torch.bool)
    return embs, roles, facets, provs, valid


def test_legacy_state_dict_unchanged_and_zero_birth_parity():
    cfg = LuciaSceneDocumentEncoderConfig(input_dim=64, scene_dim=32, num_layers=2, num_heads=4)
    enc = LuciaSceneDocumentEncoder(cfg).eval()
    assert "level_emb.weight" not in enc.state_dict()
    assert "level_facet_gate" not in enc.state_dict()

    embs, roles, facets, provs, valid = _dummy_scene_inputs()
    with torch.no_grad():
        base_out = enc(embs, roles, facets, provs, valid)

    # Post-hoc attach zero-born reasoning strength parameters -> bit-exact 0.0 birth delta!
    enc.enable_reasoning_strength()
    assert "level_emb.weight" in enc.state_dict()
    assert "level_facet_gate" in enc.state_dict()

    with torch.no_grad():
        for lvl in ("quick", "medium", "deep", 1, 2, 3):
            out = enc(embs, roles, facets, provs, valid, reasoning_level=lvl)
            assert (out.scene_tokens - base_out.scene_tokens).abs().max().item() == 0.0
            assert (out.scene_global - base_out.scene_global).abs().max().item() == 0.0
        out_cont = enc(embs, roles, facets, provs, valid, reasoning_strength=0.75)
        assert (out_cont.scene_tokens - base_out.scene_tokens).abs().max().item() == 0.0
        assert (out_cont.scene_global - base_out.scene_global).abs().max().item() == 0.0


def test_reasoning_level_zero_toggle_off_and_mixed_batch_interpolation():
    cfg = LuciaSceneDocumentEncoderConfig(
        input_dim=64, scene_dim=32, num_layers=2, num_heads=4, use_reasoning_level=True
    )
    enc = LuciaSceneDocumentEncoder(cfg).eval()
    embs, roles, facets, provs, valid = _dummy_scene_inputs(B=4)

    # Populate distinct non-zero level embeddings & facet gates to test interpolation
    with torch.no_grad():
        for k in range(len(REASONING_LEVELS)):
            enc.level_emb.weight[k].fill_(float(k) * 0.25)
            enc.level_facet_gate[k].fill_(float(k) * 0.15)

        lvls = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        out = enc(embs, roles, facets, provs, valid, reasoning_level=lvls)
        # Row 0 (level=0 / off) must be exact 0.0 everywhere
        assert out.scene_tokens[0].abs().max().item() == 0.0
        assert out.scene_global[0].abs().max().item() == 0.0
        assert not bool(out.scene_mask[0].any().item())
        # Rows 1, 2, 3 must be active and mutually distinct
        assert bool(out.scene_mask[1:].any().item())
        assert (out.scene_global[3] - out.scene_global[1]).abs().max().item() > 1e-3

        # Continuous strength s=0.0 matches level=0; s=0.5 sits strictly between quick (1/3) and medium (2/3)
        out_0 = enc(embs[:1], roles[:1], facets[:1], provs[:1], valid[:1], reasoning_strength=0.0)
        assert out_0.scene_tokens.abs().max().item() == 0.0
        assert out_0.scene_global.abs().max().item() == 0.0

        out_q = enc(embs[:1], roles[:1], facets[:1], provs[:1], valid[:1], reasoning_strength=1.0 / 3.0)
        out_mid = enc(embs[:1], roles[:1], facets[:1], provs[:1], valid[:1], reasoning_strength=0.5)
        out_m = enc(embs[:1], roles[:1], facets[:1], provs[:1], valid[:1], reasoning_strength=2.0 / 3.0)
        assert (out_mid.scene_global - out_q.scene_global).abs().max().item() > 1e-4
        assert (out_m.scene_global - out_mid.scene_global).abs().max().item() > 1e-4

    # Verify level_emb and level_facet_gate receive wd=0.0 under scoped weight decay
    decay, no_decay, manifest = partition_scoped_weight_decay(enc, wd_matrix=0.05)
    no_decay_ids = {id(p) for p in no_decay}
    assert id(enc.level_emb.weight) in no_decay_ids
    assert id(enc.level_facet_gate) in no_decay_ids
    assert "level_emb.weight" in manifest["no_decay"]
    assert "level_facet_gate" in manifest["no_decay"]
    assert REASONING_DEPTH_TO_LEVEL["simple"] == 1
    assert REASONING_DEPTH_TO_LEVEL["deep"] == 3


def test_decoupled_reasoning_guidance_exact_boundary_contract():
    """Enforces bmo's non-collinear stub-velocity boundary contract across 3-branch, 4-corner, APG, and cross-depth."""
    g = torch.Generator().manual_seed(999)
    vu = torch.randn((2, 4, 8, 8), generator=g)
    vt = torch.randn((2, 4, 8, 8), generator=g)
    vd = torch.randn((2, 4, 8, 8), generator=g)
    vp = torch.randn((2, 4, 8, 8), generator=g)
    vn = torch.randn((2, 4, 8, 8), generator=g)
    x_t = torch.randn((2, 4, 8, 8), generator=g)

    for mode in ("standard", "apg"):
        # 1) Sequential 3-branch: exact U at (0,0), T at (1,0), TD at (1,1), U+(TD-T) at (0,1)
        g00 = apply_reasoning_strength_guidance(vp, v_uncond=vu, v_text_only=vt, x_t=x_t, t=0.5, text_scale=0.0, reason_scale=0.0, guidance_mode=mode)
        g10 = apply_reasoning_strength_guidance(vp, v_uncond=vu, v_text_only=vt, x_t=x_t, t=0.5, text_scale=1.0, reason_scale=0.0, guidance_mode=mode)
        g01 = apply_reasoning_strength_guidance(vp, v_uncond=vu, v_text_only=vt, x_t=x_t, t=0.5, text_scale=0.0, reason_scale=1.0, guidance_mode=mode)
        g11 = apply_reasoning_strength_guidance(vp, v_uncond=vu, v_text_only=vt, x_t=x_t, t=0.5, text_scale=1.0, reason_scale=1.0, guidance_mode=mode)
        assert torch.allclose(g00, vu, atol=1e-5)
        assert torch.allclose(g10, vt, atol=1e-5)
        assert torch.allclose(g01, vu + (vp - vt), atol=1e-5)
        assert torch.allclose(g11, vp, atol=1e-5)

        # 2) 4-corner bilinear decomposition: hits ALL FOUR non-collinear corners (U, T, D, TD)!
        c00 = apply_reasoning_strength_guidance(vp, v_uncond=vu, v_text_only=vt, v_scene_only=vd, x_t=x_t, t=0.5, text_scale=0.0, reason_scale=0.0, guidance_mode=mode)
        c10 = apply_reasoning_strength_guidance(vp, v_uncond=vu, v_text_only=vt, v_scene_only=vd, x_t=x_t, t=0.5, text_scale=1.0, reason_scale=0.0, guidance_mode=mode)
        c01 = apply_reasoning_strength_guidance(vp, v_uncond=vu, v_text_only=vt, v_scene_only=vd, x_t=x_t, t=0.5, text_scale=0.0, reason_scale=1.0, guidance_mode=mode)
        c11 = apply_reasoning_strength_guidance(vp, v_uncond=vu, v_text_only=vt, v_scene_only=vd, x_t=x_t, t=0.5, text_scale=1.0, reason_scale=1.0, guidance_mode=mode)
        assert torch.allclose(c00, vu, atol=1e-5)
        assert torch.allclose(c10, vt, atol=1e-5)
        assert torch.allclose(c01, vd, atol=1e-5)
        assert torch.allclose(c11, vp, atol=1e-5)

        # 3) Zero-norm APG finiteness (all identical branches -> delta == 0 -> finite & exact endpoint!)
        z_out = apply_reasoning_strength_guidance(
            vu, v_uncond=vu, v_text_only=vu, v_scene_only=vu, v_neg=vu, v_low_depth=vu,
            x_t=x_t, t=0.5, text_scale=3.5, reason_scale=2.0, neg_scale=2.5, depth_contrast_scale=1.0, guidance_mode=mode,
        )
        assert torch.isfinite(z_out).all()
        assert torch.allclose(z_out, vu, atol=1e-5)

        # 4) Smooth continuity across 1.0 (zero discontinuity at 1.01!)
        c0_101 = apply_reasoning_strength_guidance(
            vp, v_uncond=vu, v_text_only=vt, v_scene_only=vd, x_t=x_t, t=0.5,
            text_scale=0.0, reason_scale=1.01, guidance_mode=mode, apg_eta=1.0, apg_norm_cap=100.0,
        )
        assert (c0_101 - c01).abs().max().item() < 0.05 * (vd - vu).abs().max().item() + 1e-4

        # 5) Negative term is exact 0.0 when v_neg == v_uncond
        g_neg_same = apply_reasoning_strength_guidance(
            vp, v_uncond=vu, v_text_only=vt, v_neg=vu, x_t=x_t, t=0.5,
            text_scale=2.0, reason_scale=1.5, neg_scale=3.0, guidance_mode=mode,
        )
        g_neg_none = apply_reasoning_strength_guidance(
            vp, v_uncond=vu, v_text_only=vt, v_neg=None, x_t=x_t, t=0.5,
            text_scale=2.0, reason_scale=1.5, neg_scale=3.0, guidance_mode=mode,
        )
        assert torch.allclose(g_neg_same, g_neg_none, atol=1e-5)

    # 6) Cross-depth contrast: d == q gives exact 0 delta, and reversing (d, q) flips delta sign cleanly
    v_quick = torch.randn((2, 4, 8, 8), generator=g)
    g_zero_cd = apply_reasoning_strength_guidance(vp, v_uncond=vu, v_text_only=vt, v_low_depth=vp, text_scale=1.0, reason_scale=1.0, depth_contrast_scale=0.5)
    assert torch.allclose(g_zero_cd, vp, atol=1e-6)
    g_fwd = apply_reasoning_strength_guidance(vp, v_uncond=vu, v_text_only=vt, v_low_depth=v_quick, text_scale=1.0, reason_scale=1.0, depth_contrast_scale=0.5) - vp
    g_rev = apply_reasoning_strength_guidance(v_quick, v_uncond=vu, v_text_only=vt, v_low_depth=vp, text_scale=1.0, reason_scale=1.0, depth_contrast_scale=0.5) - v_quick
    assert torch.allclose(g_fwd, -g_rev, atol=1e-6)


def test_real_optimizer_warmup_freeze_preserves_trunk_bit_exact():
    """Enforces bmo's warmup-freeze invariant: frozen trunk params have grad=None and ZERO weight-decay/Adam drift."""
    cfg = LuciaSceneDocumentEncoderConfig(
        input_dim=64, scene_dim=32, num_layers=2, num_heads=4, use_reasoning_level=True
    )
    enc = LuciaSceneDocumentEncoder(cfg)
    embs, roles, facets, provs, valid = _dummy_scene_inputs(B=2)
    lvls = torch.tensor([1, 3], dtype=torch.long)

    trunk_params = [p for n, p in enc.named_parameters() if "level_" not in n]
    new_params = [p for n, p in enc.named_parameters() if "level_" in n]
    assert len(new_params) == 2

    opt = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": 1e-3, "weight_decay": 0.05},
            {"params": new_params, "lr": 1e-2, "weight_decay": 0.0},
        ]
    )

    trunk_snap = [p.detach().clone() for p in trunk_params]
    new_snap = [p.detach().clone() for p in new_params]

    # Step 1 (warmup freeze): clear trunk grads to None so AdamW weight decay & state do NOT touch trunk!
    out = enc(embs, roles, facets, provs, valid, reasoning_level=lvls)
    loss = (out.scene_global - 1.0).pow(2).mean()
    loss.backward()
    for p in trunk_params:
        p.grad = None
    opt.step()
    opt.zero_grad(set_to_none=True)

    for p, snap in zip(trunk_params, trunk_snap):
        assert torch.equal(p, snap), "Frozen trunk weight drifted during warmup!"
        assert len(opt.state[p]) == 0, "Frozen trunk AdamW state advanced during warmup!"
    assert any((p - s).abs().max().item() > 0.0 for p, s in zip(new_params, new_snap)), "New reasoning params did not update!"

    # Step 2 (unfrozen): trunk now updates cleanly
    out2 = enc(embs, roles, facets, provs, valid, reasoning_level=lvls)
    (out2.scene_global - 1.0).pow(2).mean().backward()
    opt.step()
    assert any((p - s).abs().max().item() > 0.0 for p, s in zip(trunk_params, trunk_snap)), "Trunk failed to update after unfreeze!"


def test_build_core_imprint3d_param_groups_routes_level_toggle_to_scene_adam_zero_wd():
    """Zero-born level_emb and level_facet_gate MUST route to scene_adam (muon=False, wd=0.0), never Muon."""
    from geofractal.model.unified_flow_dit.imprint_3d import build_core_imprint3d_param_groups

    class _StubModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scene_encoder = LuciaSceneDocumentEncoder(
                LuciaSceneDocumentEncoderConfig(
                    input_dim=32, scene_dim=64, num_heads=4, num_layers=1, use_reasoning_level=True
                )
            )

    m = _StubModel()
    groups, info = build_core_imprint3d_param_groups(
        m, trunk_lr=1e-4, imprint3d_lr=1e-4, scene_lr=1e-4, coop_lr=1e-4, weight_decay=0.01
    )
    scene_adam_names = set(info["manifest"]["scene_adam"])
    scene_muon_names = set(info["manifest"]["scene_muon"])
    assert "scene_encoder.level_emb.weight" in scene_adam_names
    assert "scene_encoder.level_facet_gate" in scene_adam_names
    assert "scene_encoder.level_emb.weight" not in scene_muon_names
    assert "scene_encoder.level_facet_gate" not in scene_muon_names
    for g in groups:
        if g["name"] == "scene_adam":
            assert g["muon"] is False
            assert g["weight_decay"] == 0.0

