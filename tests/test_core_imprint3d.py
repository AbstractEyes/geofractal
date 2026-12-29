"""Comprehensive unit tests for permanent CoreImprint3D organ inside UnifiedFlowDiT (geofractal)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import safetensors.torch as st
import torch

from geofractal.model.unified_flow_dit import (
    CoreImprint3DConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    build_core_imprint3d_param_groups,
    compute_subpredictor_3d_loss,
    export_hf_automodel,
    looseness_sigma_gate,
)


def _tiny_dit() -> UnifiedFlowDiT:
    torch.manual_seed(123)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,
        hidden_dim=64,
        cond_dim=32,
        num_layers=6,
        num_heads=4,
        mlp_ratio=2.0,
        find_layers=(1, 3),
        phase_pairs=8,
    )
    dit = UnifiedFlowDiT(cfg)
    # Give patch_out non-zero weights so output deltas are visible in tests
    with torch.no_grad():
        dit.patch_out.weight.normal_(0.0, 0.05)
        dit.patch_out.bias.zero_()
    return dit


def test_zero_birth_and_exact_scale_zero_skip() -> None:
    dit = _tiny_dit().eval()
    B, H, W = 2, 8, 8
    x_t = torch.randn(B, H * W, 16)
    t = torch.tensor([0.85, 0.35])
    cond = torch.randn(B, 12, 32)
    u = torch.randn(B, 16, H * 2, W * 2)

    with torch.no_grad():
        v_bare, _ = dit(x_t, t, H, W, cond=cond, find_enabled=False)

    dit.attach_imprint3d(CoreImprint3DConfig(inner_dim=48, patch_size=2, encoder_layers=2))
    dit.eval()

    # 1. Exact 0.0 delta at birth (zero-born out_proj)
    with torch.no_grad():
        v_birth, _ = dit(x_t, t, H, W, cond=cond, find_enabled=False, imprint3d_undertone=u, imprint3d_scale=1.0)
    assert float((v_birth - v_bare).abs().max().item()) == 0.0

    # 2. Mutate injector out_proj to non-zero -> scale=1.0 MUST move output, scale=0.0 MUST stay exact 0.0!
    with torch.no_grad():
        for inj in dit.imprint3d_injectors.values():
            inj.out_proj.weight.normal_(0.0, 0.25)
        v_active, _ = dit(x_t, t, H, W, cond=cond, find_enabled=False, imprint3d_undertone=u, imprint3d_scale=1.0)
        v_skip, _ = dit(x_t, t, H, W, cond=cond, find_enabled=False, imprint3d_undertone=u, imprint3d_scale=0.0)
        v_none, _ = dit(x_t, t, H, W, cond=cond, find_enabled=False, imprint3d_undertone=None, imprint3d_scale=1.0)

    assert float((v_active - v_bare).abs().max().item()) > 1e-3
    assert float((v_skip - v_bare).abs().max().item()) == 0.0
    assert float((v_none - v_bare).abs().max().item()) == 0.0


def test_looseness_sigma_gate_and_per_sample_active_mask() -> None:
    t = torch.tensor([0.90, 0.68, 0.50, 0.15, 0.02])
    g_strict = looseness_sigma_gate(t, 0.0).reshape(-1)
    g_morph = looseness_sigma_gate(t, 0.75).reshape(-1)

    # At looseness=0.0: full lock at t>=0.20, tapers smoothly between 0.20 and 0.05
    assert float(g_strict[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(g_strict[2]) == pytest.approx(1.0, abs=1e-6)
    assert 0.3 < float(g_strict[3]) < 0.9
    assert float(g_strict[4]) == pytest.approx(0.0, abs=1e-6)

    # At looseness=0.75 (calibrated from Sheet G1): amp=0.825 at t>=0.77, tapering at 0.68, fully off by 0.59!
    assert float(g_morph[0]) == pytest.approx(0.825, abs=1e-5)
    assert 0.20 < float(g_morph[1]) < 0.65
    assert float(g_morph[2]) == pytest.approx(0.0, abs=1e-6)
    assert float(g_morph[3]) == pytest.approx(0.0, abs=1e-6)

    # Verify automatic edge-channel attenuation (grad_depth 4:6 & clay_luma 15) at high looseness >= 0.80
    dit = _tiny_dit().eval()
    dit.attach_imprint3d(CoreImprint3DConfig(inner_dim=48, patch_size=2, encoder_layers=2))
    u_a = torch.randn(1, 16, 16, 16)
    u_b = u_a.clone()
    u_b[:, 4:6] += 5.0
    u_b[:, 15:16] += 5.0
    with torch.no_grad():
        f0_a = dit.imprint3d_encoder(u_a, 8, 8, looseness=0.0)
        f0_b = dit.imprint3d_encoder(u_b, 8, 8, looseness=0.0)
        f8_a = dit.imprint3d_encoder(u_a, 8, 8, looseness=0.85)
        f8_b = dit.imprint3d_encoder(u_b, 8, 8, looseness=0.85)
    assert float((f0_a - f0_b).abs().max().item()) > 1e-2
    assert float((f8_a - f8_b).abs().max().item()) == 0.0

    # Verify per-sample active_mask=0 gives exact bare output on dropped rows inside a mixed batch!
    with torch.no_grad():
        for inj in dit.imprint3d_injectors.values():
            inj.out_proj.weight.normal_(0.0, 0.25)
    B, H, W = 4, 8, 8
    x_t = torch.randn(B, H * W, 16)
    t_b = torch.tensor([0.85, 0.85, 0.85, 0.85])
    cond = torch.randn(B, 10, 32)
    u = torch.randn(B, 16, H * 2, W * 2)
    loose = torch.tensor([0.0, 0.4, 0.75, 0.0])
    active = torch.tensor([1.0, 1.0, 1.0, 0.0])

    with torch.no_grad():
        v_bare, _ = dit(x_t, t_b, H, W, cond=cond, find_enabled=False)
        v_mix, pred_3d, writes_3d = dit.forward_with_imprint3d(
            x_t,
            t_b,
            H,
            W,
            cond=cond,
            imprint3d_undertone=u,
            imprint3d_looseness=loose,
            imprint3d_active_mask=active,
            return_imprint3d_pred=True,
            return_imprint3d_writes=True,
        )
    # Row 3 had active_mask=0.0 -> bit-exact match with bare!
    assert float((v_mix[3] - v_bare[3]).abs().max().item()) == 0.0
    # Rows 0..2 had active_mask=1.0 -> non-zero residual applied
    assert float((v_mix[0] - v_bare[0]).abs().max().item()) > 1e-3
    assert pred_3d is not None and pred_3d["depth_inv"].dtype == torch.float32
    assert pred_3d["depth_inv"].shape == (B, 1, H * 2, W * 2)
    assert "early" in writes_3d and str(dit.imprint3d_mid_layer_idx) in writes_3d


def test_muon_native_routing_and_stage_a_vs_stage_b_differential_lrs() -> None:
    dit = _tiny_dit()
    dit.attach_imprint3d(CoreImprint3DConfig(inner_dim=128, patch_size=2, encoder_layers=2))

    # Stage A: frozen trunk -> ONLY imprint3d params in optimizer groups, and >= 65% on Muon (vs 0% in old Conv2d prototype!)
    dit.freeze_trunk()
    dit.unfreeze_imprint3d()
    groups_a, stats_a = build_core_imprint3d_param_groups(dit, trunk_lr=0.0, imprint3d_lr=2e-4, muon_lr_ratio=3.0)
    assert stats_a["param_counts"]["trunk_muon"] == 0
    assert stats_a["param_counts"]["trunk_adam"] == 0
    assert stats_a["param_counts"]["imprint3d_muon"] > 0
    assert stats_a["imprint3d_muon_fraction"] > 0.65
    # Verify NO out_proj / head / time_looseness_mod leaked into Muon!
    for name in stats_a["manifest"]["imprint3d_muon"]:
        assert not name.endswith(".out_proj.weight")
        assert not name.endswith(".head.weight")
        assert "time_looseness_mod" not in name
        assert "looseness_embed" not in name

    # Stage B: unfrozen trunk with differential 0.25x trunk LR vs 1.0x imprint3d LR
    for p in dit.parameters():
        p.requires_grad_(True)
    groups_b, stats_b = build_core_imprint3d_param_groups(dit, trunk_lr=5e-5, imprint3d_lr=2e-4, muon_lr_ratio=3.0)
    by_name = {g["name"]: g for g in groups_b}
    assert by_name["trunk_muon"]["lr"] == pytest.approx(1.5e-4)
    assert by_name["trunk_muon"]["muon"] is True
    assert by_name["trunk_adam"]["lr"] == pytest.approx(5e-5)
    assert by_name["trunk_adam"]["muon"] is False
    assert by_name["imprint3d_muon"]["lr"] == pytest.approx(6e-4)
    assert by_name["imprint3d_muon"]["muon"] is True
    assert by_name["imprint3d_adam"]["lr"] == pytest.approx(2e-4)
    assert by_name["imprint3d_adam"]["muon"] is False
    assert by_name["imprint3d_adam"]["weight_decay"] == 0.0


def test_gradient_checkpointing_and_subpredictor_loss_flow() -> None:
    dit = _tiny_dit().train()
    dit.attach_imprint3d(CoreImprint3DConfig(inner_dim=48, patch_size=2, encoder_layers=2))
    with torch.no_grad():
        for inj in dit.imprint3d_injectors.values():
            inj.out_proj.weight.normal_(0.0, 0.05)

    B, H, W = 2, 8, 8
    x_t = torch.randn(B, H * W, 16)
    t = torch.tensor([0.75, 0.45])
    cond = torch.randn(B, 8, 32)
    u = torch.randn(B, 16, H * 2, W * 2)
    u[:, 0] = u[:, 0].tanh()
    u[:, 6] = (u[:, 6] > 0).float()

    dit.gradient_checkpointing = False
    v0, p0, _ = dit.forward_with_imprint3d(x_t, t, H, W, cond=cond, imprint3d_undertone=u, return_imprint3d_pred=True)

    dit.gradient_checkpointing = True
    v1, p1, _ = dit.forward_with_imprint3d(x_t, t, H, W, cond=cond, imprint3d_undertone=u, return_imprint3d_pred=True)

    assert float((v0 - v1).abs().max().item()) < 1e-5
    assert float((p0["depth_inv"] - p1["depth_inv"]).abs().max().item()) < 1e-5

    l_flow = v1.pow(2).mean()
    l_3d = compute_subpredictor_3d_loss(p1, u)["loss_3d"]
    (l_flow + 0.15 * l_3d).backward()

    # Every CoreImprint3D submodule receives live finite gradients!
    assert dit.imprint3d_encoder.in_proj.weight.grad is not None
    assert float(dit.imprint3d_encoder.in_proj.weight.grad.abs().sum().item()) > 0.0
    assert dit.imprint3d_subpredictor.head.weight.grad is not None
    assert float(dit.imprint3d_subpredictor.head.weight.grad.abs().sum().item()) > 0.0


def test_hf_export_roundtrip_with_core_imprint3d(tmp_path: Path) -> None:
    dit = _tiny_dit().eval()
    dit.attach_imprint3d(CoreImprint3DConfig(inner_dim=48, patch_size=2, encoder_layers=2))
    dit.set_imprint3d_looseness(0.35)
    with torch.no_grad():
        for inj in dit.imprint3d_injectors.values():
            inj.out_proj.weight.normal_(0.0, 0.15)

    out_dir = export_hf_automodel(dit, tmp_path / "hf_bundle", grid_size=8, patch_side=2)
    assert (out_dir / "imprint_3d.py").is_file()
    assert (out_dir / "mask_experts.py").is_file()
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["attached_imprint3d"] is not None
    assert cfg["attached_imprint3d"]["inner_dim"] == 48
    assert cfg["attached_imprint3d"]["looseness"] == pytest.approx(0.35)

    # Reconstruct fresh model from exported config + safetensors and confirm 0.0 diff!
    i3d_d = dict(cfg["attached_imprint3d"])
    sc = i3d_d.pop("scale")
    ls = i3d_d.pop("looseness")
    dit2 = _tiny_dit().eval()
    dit2.attach_imprint3d(CoreImprint3DConfig(**i3d_d))
    dit2.set_imprint3d_scale(sc)
    dit2.set_imprint3d_looseness(ls)
    sd = st.load_file(str(out_dir / "model.safetensors"))
    clean_sd = {k[len("model.") :]: v for k, v in sd.items() if k.startswith("model.")}
    missing, unexpected = dit2.load_state_dict(clean_sd, strict=True)
    assert not missing and not unexpected

    x_t = torch.randn(2, 64, 16)
    t = torch.tensor([0.8, 0.4])
    cond = torch.randn(2, 8, 32)
    u = torch.randn(2, 16, 16, 16)
    with torch.no_grad():
        v1, _ = dit(x_t, t, 8, 8, cond=cond, find_enabled=False, imprint3d_undertone=u)
        v2, _ = dit2(x_t, t, 8, 8, cond=cond, find_enabled=False, imprint3d_undertone=u)
    assert float((v1 - v2).abs().max().item()) == 0.0


def test_core_imprint3d_normuon_ns8_optimizer_step() -> None:
    pytest.importorskip("geolip_svd_triton")
    from geofractal.model.unified_flow_dit import build_core_imprint3d_normuon_optimizer

    dit = _tiny_dit().train()
    dit.attach_imprint3d(CoreImprint3DConfig(inner_dim=48, patch_size=2, encoder_layers=2))
    opt, stats = build_core_imprint3d_normuon_optimizer(
        dit,
        trunk_lr=1e-4,
        imprint3d_lr=2e-4,
        muon_lr_ratio=3.0,
        weight_decay=0.08,
        compute_dtype="fp32",
    )
    assert stats["imprint3d_muon_fraction"] > 0.50

    by_name = {g["name"]: g for g in opt.param_groups}
    assert by_name["imprint3d_muon"]["use_svd"] is True
    assert by_name["imprint3d_muon"]["ns_steps"] == 8
    assert by_name["imprint3d_muon"]["normuon_beta2"] == pytest.approx(0.95)
    assert by_name["imprint3d_muon"]["weight_decay"] == 0.0
    assert by_name["imprint3d_adam"]["use_svd"] is False
    assert by_name["imprint3d_adam"]["weight_decay"] == 0.0
    assert by_name["trunk_muon"]["use_svd"] is True
    assert by_name["trunk_muon"]["weight_decay"] == pytest.approx(0.08)

    B, H, W = 2, 8, 8
    x_t = torch.randn(B, H * W, 16)
    t = torch.tensor([0.75, 0.45])
    cond = torch.randn(B, 8, 32)
    u = torch.randn(B, 16, H * 2, W * 2)
    u[:, 0] = u[:, 0].tanh()
    u[:, 6] = (u[:, 6] > 0).float()

    opt.zero_grad(set_to_none=True)
    v, p, _ = dit.forward_with_imprint3d(x_t, t, H, W, cond=cond, imprint3d_undertone=u, return_imprint3d_pred=True)
    loss = v.pow(2).mean() + 0.15 * compute_subpredictor_3d_loss(p, u)["loss_3d"]
    loss.backward()
    opt.step()
    assert all(torch.isfinite(param).all() for param in dit.parameters())

