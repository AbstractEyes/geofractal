"""Regression tests for forensic trainer/core audit fixes in `geofractal.model.unified_flow_dit`.

Covers:
  1. `PhaseKeyBank.lookup` cross-device safety & negative-ID branchless zeroing.
  2. `UnifiedFlowDiT.forward_with_imprint3d` forwarding `scene_fusion_scale` cleanly.
  3. `export_hf_automodel` + `UnifiedFlowDiTForConditionalFlow.unpatchify_latents` on square,
     non-default square, and rectangular (`H != W`) aspect buckets + `forward(**extra_kwargs)`.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from geofractal.model.unified_flow_dit import (
    CoreImprint3DConfig,
    LuciaSceneDocumentEncoderConfig,
    PhaseKeyBank,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    export_hf_automodel,
)


def test_phase_key_bank_lookup_handles_device_and_negative_ids():
    bank = PhaseKeyBank(num_keys=32, pairs=8, mode="random", seed=123)
    ids = torch.tensor([[-1, 0, 5, 31, 99]], dtype=torch.long)
    out = bank.lookup(ids)
    assert out.shape == (1, 5, 8)
    assert torch.all(out[0, 0] == 0.0), "Negative key_id must map to exact zero phase"
    assert torch.allclose(out[0, 1], bank.phases[0])
    assert torch.allclose(out[0, 3], bank.phases[31])
    assert torch.allclose(out[0, 4], bank.phases[31]), "Out-of-range key_id must clamp cleanly"

    # Cross-device guard via meta tensor (works on CPU-only CI machines too!)
    ids_meta = torch.empty((2, 4), dtype=torch.long, device="meta")
    out_meta = bank.lookup(ids_meta)
    assert out_meta.device.type == "meta" and out_meta.shape == (2, 4, 8)


def test_forward_with_imprint3d_forwards_scene_fusion_scale():
    torch.manual_seed(11)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,
        hidden_dim=64,
        cond_dim=32,
        num_layers=4,
        num_heads=4,
        find_layers=(1, 3),
        phase_pairs=8,
    )
    dit = UnifiedFlowDiT(cfg).eval()
    dit.attach_scene_encoder(
        LuciaSceneDocumentEncoderConfig(input_dim=32, scene_dim=64, num_layers=1, num_heads=4),
        layer_indices=[0, 2],
    )
    dit.attach_cond_bridge(bridge_dim=32, num_layers=1, num_heads=4, scene_fusion_dim=64)
    dit.attach_imprint3d(CoreImprint3DConfig(in_channels=16, inner_dim=32, patch_size=2, mid_layer_idx=1, late_layer_idx=3))

    # Perturb zero-born scene_fuser & patch_out weights so scene_fusion_scale creates a measurable delta
    with torch.no_grad():
        for p in dit.parameters():
            if p.abs().max() == 0:
                p.normal_(0.0, 0.15)

    B, H, W = 2, 4, 4
    x_t = torch.randn(B, H * W, 16)
    t = torch.tensor([0.3, 0.7])
    cond = torch.randn(B, 6, 32)
    cmask = torch.ones(B, 6, dtype=torch.bool)
    sc_cond = torch.randn(B, 5, 64)
    sc_mask = torch.ones(B, 5, dtype=torch.bool)
    sc_glob = torch.randn(B, 64)
    u_in = torch.randn(B, 16, H * 2, W * 2)

    with torch.no_grad():
        v_fwd_0, _ = dit(
            x_t, t, H, W,
            cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_cond, scene_valid_mask=sc_mask, scene_global=sc_glob,
            scene_scale=1.0, scene_fusion_scale=0.0,
            imprint3d_undertone=u_in, imprint3d_scale=1.0,
        )
        v_imp_0, pred_3d, _ = dit.forward_with_imprint3d(
            x_t, t, H, W,
            cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_cond, scene_valid_mask=sc_mask, scene_global=sc_glob,
            scene_scale=1.0, scene_fusion_scale=0.0,
            imprint3d_undertone=u_in, imprint3d_scale=1.0,
            return_imprint3d_pred=True,
        )
        v_imp_1, _, _ = dit.forward_with_imprint3d(
            x_t, t, H, W,
            cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_cond, scene_valid_mask=sc_mask, scene_global=sc_glob,
            scene_scale=1.0, scene_fusion_scale=1.0,
            imprint3d_undertone=u_in, imprint3d_scale=1.0,
            return_imprint3d_pred=True,
        )

    assert pred_3d is not None and "depth_inv" in pred_3d
    assert torch.allclose(v_fwd_0, v_imp_0, atol=1e-6), "forward_with_imprint3d must match forward() when scene_fusion_scale=0.0"
    assert (v_imp_1 - v_imp_0).abs().max().item() > 1e-4, "scene_fusion_scale=1.0 must actually affect forward_with_imprint3d output"


def test_hf_export_unpatchify_latents_rectangular_and_extra_kwargs(tmp_path: Path):
    torch.manual_seed(19)
    C, p = 4, 2
    cfg = UnifiedFlowDiTConfig(
        patch_dim=C * p * p,
        hidden_dim=32,
        cond_dim=16,
        num_layers=2,
        num_heads=4,
        find_layers=(1,),
        phase_pairs=8,
    )
    dit = UnifiedFlowDiT(cfg).eval()
    dit.attach_imprint3d(CoreImprint3DConfig(in_channels=16, inner_dim=16, patch_size=2, mid_layer_idx=0, late_layer_idx=1))

    mean_16 = [float(i) * 0.05 for i in range(C * p * p)]
    std_16 = [1.0 + float(i) * 0.02 for i in range(C * p * p)]
    out_dir = export_hf_automodel(
        dit,
        tmp_path / "hf_rect_test",
        grid_size=4,
        patch_side=2,
        latent_channels=C,
        latent_patch_size=p,
        latent_mean=mean_16,
        latent_std=std_16,
    )

    # Import exported wrapper cleanly as a package
    pkg_name = "_test_hf_export_rect_pkg"
    spec_init = importlib.util.spec_from_file_location(
        pkg_name, out_dir / "__init__.py" if (out_dir / "__init__.py").exists() else out_dir / "modeling_unified_flow_dit.py",
        submodule_search_locations=[str(out_dir)],
    )
    import types
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(out_dir)]
    sys.modules[pkg_name] = pkg
    try:
        mod_cfg = importlib.import_module(f"{pkg_name}.configuration_unified_flow_dit")
        mod_mdl = importlib.import_module(f"{pkg_name}.modeling_unified_flow_dit")
        hf_cfg = mod_cfg.UnifiedFlowDiTPretrainedConfig.from_pretrained(str(out_dir))
        wrapper = mod_mdl.UnifiedFlowDiTForConditionalFlow(hf_cfg).eval()

        # 1. Default square grid (4x4 = 16 tokens)
        tok_sq = torch.randn(2, 16, C * p * p)
        lat_sq = wrapper.unpatchify_latents(tok_sq, denormalize=True)
        assert lat_sq.shape == (2, C, 4 * p, 4 * p)

        # 2. Non-default square grid (6x6 = 36 tokens) inferred automatically
        tok_sq6 = torch.randn(2, 36, C * p * p)
        lat_sq6 = wrapper.unpatchify_latents(tok_sq6, denormalize=True)
        assert lat_sq6.shape == (2, C, 6 * p, 6 * p)

        # 3. Rectangular bucket (H=6, W=4 -> 24 tokens) works cleanly with explicit height/width!
        tok_rect = torch.randn(2, 24, C * p * p)
        lat_rect = wrapper.unpatchify_latents(tok_rect, denormalize=True, height=6, width=4)
        assert lat_rect.shape == (2, C, 6 * p, 4 * p)
        lat_rect_h = wrapper.unpatchify_latents(tok_rect, denormalize=True, height=6)
        assert torch.equal(lat_rect, lat_rect_h)

        # 4. Non-square without height/width raises a clear ValueError
        with pytest.raises(ValueError, match="Non-square token count"):
            wrapper.unpatchify_latents(tok_rect, denormalize=True)

        # 5. Extra kwargs (imprint3d_undertone) flow cleanly through AutoModel.forward()
        u_in = torch.randn(2, 16, 6 * p, 4 * p)
        out = wrapper(
            tok_rect,
            torch.tensor([0.5, 0.5]),
            height=6,
            width=4,
            cond=torch.randn(2, 5, 16),
            find_enabled=False,
            imprint3d_undertone=u_in,
            imprint3d_scale=1.0,
        )
        assert out.velocity.shape == (2, 24, C * p * p) and torch.isfinite(out.velocity).all()
    finally:
        for k in [k for k in list(sys.modules) if k == pkg_name or k.startswith(pkg_name + ".")]:
            sys.modules.pop(k, None)


def test_phema_zero_drift_on_buffers_and_frozen_params():
    """PostHocEMA must never EMA-blend non-parameter buffers (e.g. axial_rope.freqs)
    and must produce exact 0.0 ULP drift for unchanged/frozen parameters over 100+ updates."""
    from geofractal.model.unified_flow_dit.flow_dit import PostHocEMA

    torch.manual_seed(7)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=12,
        hidden_dim=48,
        cond_dim=32,
        num_layers=2,
        num_heads=4,
        rotary_kind="golden_irrational",
        phase_pairs=8,
    )
    dit = UnifiedFlowDiT(cfg)
    freqs_init = dit.axial_rope.freqs.detach().clone()
    frozen_w_init = dit.patch_in.weight.detach().clone()

    phema = PostHocEMA(dit, gammas=(4.0, 8.0, 16.0))
    for _ in range(120):
        # Mutate one parameter while leaving patch_in.weight & axial_rope.freqs untouched
        with torch.no_grad():
            dit.patch_out.weight.add_(0.001)
        phema.update(dit)

    for g in (4.0, 8.0, 16.0):
        assert torch.equal(phema.shadows[g]["axial_rope.freqs"], freqs_init), (
            f"pHEMA g={g} drifted axial_rope.freqs buffer!"
        )
        assert torch.equal(phema.shadows[g]["patch_in.weight"], frozen_w_init), (
            f"pHEMA g={g} drifted unchanged parameter patch_in.weight!"
        )
        assert not torch.equal(phema.shadows[g]["patch_out.weight"], dit.patch_out.weight), (
            "Mutated parameter should be EMA-smoothed behind live weight"
        )


def test_axial_rope_cache_invalidates_on_load_state_dict():
    from geofractal.model.unified_flow_dit.rotary_find import Axial2DRotaryEmbedding

    rope = Axial2DRotaryEmbedding(head_dim=16, kind="golden_irrational")
    c1, s1 = rope.cos_sin_2d(4, 4, torch.device("cpu"))
    assert len(rope._cs_cache) == 1
    sd = rope.state_dict()
    sd["freqs"] = sd["freqs"] * 2.0
    rope.load_state_dict(sd)
    assert len(rope._cs_cache) == 0
    c2, s2 = rope.cos_sin_2d(4, 4, torch.device("cpu"))
    assert not torch.equal(c1, c2) and not torch.equal(s1, s2)

