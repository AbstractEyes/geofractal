"""Unit tests for causal Scene-Control <-> 3D Blob cooperation (`ZeroBornSceneBlobBridge`)."""

from __future__ import annotations

import json
from pathlib import Path

import safetensors.torch as st
import torch

from geofractal.model.unified_flow_dit import (
    CoreImprint3DConfig,
    LuciaSceneDocumentEncoderConfig,
    SceneBlobBridgeConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    ZeroBornSceneBlobBridge,
    build_core_imprint3d_param_groups,
    export_hf_automodel,
)


def _make_joint_model(with_bridge: bool = True) -> UnifiedFlowDiT:
    torch.manual_seed(17)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=32,
        hidden_dim=64,
        cond_dim=48,
        num_layers=4,
        num_heads=4,
        mlp_ratio=2.0,
        find_layers=(1, 3),
        phase_pairs=8,
    )
    m = UnifiedFlowDiT(cfg)
    m.attach_cond_bridge(bridge_dim=64, num_layers=1, num_heads=4, scene_fusion_dim=64)
    m.attach_scene_encoder(
        LuciaSceneDocumentEncoderConfig(input_dim=48, scene_dim=64, num_layers=1, num_heads=4)
    )
    m.attach_imprint3d(
        CoreImprint3DConfig(in_channels=16, inner_dim=32, patch_size=2, encoder_layers=1, with_subpredictor=True),
        dtype=torch.float32,
    )
    if with_bridge:
        m.attach_scene_blob_bridge(
            SceneBlobBridgeConfig(imprint3d_dim=32, scene_dim=64, num_heads=4, max_clusters=4),
            dtype=torch.float32,
        )
    return m


def _perturb_zero_born_weights(m: UnifiedFlowDiT) -> None:
    torch.manual_seed(99)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if any(
                k in name
                for k in (
                    "out_proj",
                    "s2b_film",
                    "b2s_global_proj",
                    "global_ada",
                    "first_tok_out",
                    "time_looseness_mod",
                    "patch_out",
                )
            ):
                p.normal_(0.0, 0.05)


def test_zero_birth_and_three_independent_toggles() -> None:
    m = _make_joint_model(with_bridge=False)
    # Give trunk, scene, and imprint3d non-zero write-backs so their outputs are genuinely non-trivial
    _perturb_zero_born_weights(m)
    m.eval()

    B, gh, gw = 2, 4, 4
    x = torch.randn(B, gh * gw, 32)
    t = torch.tensor([0.85, 0.72])
    cond = torch.randn(B, 6, 48)
    cmask = torch.ones(B, 6, dtype=torch.bool)
    u = torch.randn(B, 16, gh * 2, gw * 2)
    u[:, 6] = 0.0
    u[:, 6, 1:4, 1:4] = 1.0
    cm = torch.zeros(B, gh, gw, dtype=torch.long)
    cm[:, 0:2, 0:2] = 1
    cm[:, 2:4, 2:4] = 2

    sec_emb = torch.randn(B, 4, 48)
    role_ids = torch.tensor([[0, 1, 6, 8], [0, 1, 6, 8]])
    facet_ids = torch.tensor([[0, 0, 2, 3], [0, 0, 2, 3]])
    prov_ids = torch.zeros(B, 4, dtype=torch.long)
    s_vmask = torch.ones(B, 4, dtype=torch.bool)
    sc_enc = m.encode_scene_bundle(sec_emb, role_ids, facet_ids, prov_ids, s_vmask)

    with torch.no_grad():
        v_pre, _ = m(
            x, t, gh, gw, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            imprint3d_undertone=u,
        )

        # Attach zero-born bridge -> MUST be bit-exact 0.0 delta at birth!
        m.attach_scene_blob_bridge(
            SceneBlobBridgeConfig(imprint3d_dim=32, scene_dim=64, num_heads=4, max_clusters=4),
            dtype=torch.float32,
        )
        m.eval()
        v_birth, _ = m(
            x, t, gh, gw, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            imprint3d_undertone=u, imprint3d_token_cluster_map=cm,
        )
        assert float((v_birth - v_pre).abs().max().item()) == 0.0

        # Wake up bridge write-backs -> now cooperation MUST change velocity!
        for p in (
            m.scene_blob_bridge.s2b_out_proj.weight,
            m.scene_blob_bridge.s2b_film.weight,
            m.scene_blob_bridge.s2b_film.bias,
            m.scene_blob_bridge.b2s_out_proj.weight,
            m.scene_blob_bridge.b2s_global_proj.weight,
        ):
            p.normal_(0.0, 0.1)

        v_coop_on, _ = m(
            x, t, gh, gw, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            imprint3d_undertone=u, imprint3d_token_cluster_map=cm, scene_blob_coop_scale=1.0,
        )
        assert float((v_coop_on - v_pre).abs().max().item()) > 1e-4

        # Toggle 1: coop_scale = 0.0 -> bit-exact match to unbridged Scene + 3D!
        v_coop_off, _ = m(
            x, t, gh, gw, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            imprint3d_undertone=u, imprint3d_token_cluster_map=cm, scene_blob_coop_scale=0.0,
        )
        assert float((v_coop_off - v_pre).abs().max().item()) == 0.0

        # Toggle 2: scene_scale = 0.0 -> bit-exact match to scene_cond = None (pure 3D only)!
        v_sc_off, _ = m(
            x, t, gh, gw, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            scene_scale=0.0, imprint3d_undertone=u, imprint3d_token_cluster_map=cm,
        )
        v_sc_none, _ = m(
            x, t, gh, gw, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=None, imprint3d_undertone=u, imprint3d_token_cluster_map=cm,
        )
        assert float((v_sc_off - v_sc_none).abs().max().item()) == 0.0

        # Toggle 3: imprint3d_scale = 0.0 -> bit-exact match to imprint3d_undertone = None (pure Scene only)!
        v_3d_off, _ = m(
            x, t, gh, gw, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            imprint3d_undertone=u, imprint3d_scale=0.0, imprint3d_token_cluster_map=cm,
        )
        v_3d_none, _ = m(
            x, t, gh, gw, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            imprint3d_undertone=None,
        )
        assert float((v_3d_off - v_3d_none).abs().max().item()) == 0.0

        # Per-sample active_mask leak check: row 1 inactive -> bit-identical to undertone=None!
        am = torch.tensor([1.0, 0.0])
        v_masked, _ = m(
            x, t, gh, gw, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            imprint3d_undertone=u, imprint3d_active_mask=am, imprint3d_token_cluster_map=cm,
        )
        assert float((v_masked[1] - v_3d_none[1]).abs().max().item()) == 0.0
        assert float((v_masked[0] - v_coop_on[0]).abs().max().item()) < 1e-6


def test_causal_blob_to_scene_slot_isolation_and_swap() -> None:
    """Mutating Entity B's scene token MUST NOT leak into Blob 1 when assigned causally to Blob 2."""
    torch.manual_seed(7)
    bridge = ZeroBornSceneBlobBridge(
        SceneBlobBridgeConfig(imprint3d_dim=32, scene_dim=64, num_heads=4, max_clusters=2)
    )
    with torch.no_grad():
        bridge.s2b_out_proj.weight.normal_(0.0, 0.1)
        bridge.s2b_film.weight.normal_(0.0, 0.1)
        bridge.b2s_out_proj.weight.normal_(0.0, 0.1)
        bridge.b2s_global_proj.weight.normal_(0.0, 0.1)

    B, gh, gw = 1, 4, 4
    feat_3d = torch.randn(B, gh * gw, 32)
    cm = torch.zeros(B, gh, gw, dtype=torch.long)
    cm[0, 1:3, 0:2] = 1  # Blob 1 (left)
    cm[0, 1:3, 2:4] = 2  # Blob 2 (right)

    # 3 scene tokens: 0 = Background, 1 = Entity A (apple), 2 = Entity B (teapot)
    sc_a = torch.randn(B, 3, 64)
    sc_b = sc_a.clone()
    sc_b[0, 2] = torch.randn(64) * 5.0  # drastically mutate ONLY Entity B!
    sc_mask = torch.ones(B, 3, dtype=torch.bool)
    sg = torch.randn(B, 64)

    # Assignment A: Slot 0 -> tok 0, Slot 1 -> tok 1 (Entity A), Slot 2 -> tok 2 (Entity B)
    assign_ab = torch.zeros(B, 3, 3, dtype=torch.bool)
    assign_ab[0, 0, 0] = True
    assign_ab[0, 1, 1] = True
    assign_ab[0, 2, 2] = True

    with torch.no_grad():
        f_a, s_a, _, info_a = bridge(
            feat_3d, sc_a, gh=gh, gw=gw, token_cluster_map=cm, scene_valid_mask=sc_mask,
            scene_global=sg, blob_to_scene_mask=assign_ab, return_attn=True,
        )
        f_b, _, _, _ = bridge(
            feat_3d, sc_b, gh=gh, gw=gw, token_cluster_map=cm, scene_valid_mask=sc_mask,
            scene_global=sg, blob_to_scene_mask=assign_ab, return_attn=False,
        )

    m1 = (cm.reshape(-1) == 1)
    m2 = (cm.reshape(-1) == 2)
    # Blob 1 MUST have exact 0.0 leakage from Entity B's mutation!
    assert float((f_a[0, m1] - f_b[0, m1]).abs().max().item()) == 0.0
    # Blob 2 MUST respond strongly to Entity B's mutation!
    assert float((f_a[0, m2] - f_b[0, m2]).abs().max().item()) > 1e-2
    # Attention map confirms exact slot->entity diagonal binding!
    assert info_a is not None
    assert float(info_a["s2b_attn"][0, 1, 1].item()) > 0.999
    assert float(info_a["s2b_attn"][0, 2, 2].item()) > 0.999
    assert float(info_a["b2s_attn"][0, 1, 1].item()) > 0.999
    assert float(info_a["b2s_attn"][0, 2, 2].item()) > 0.999

    # Swapping assignment (Slot 1 -> tok 2, Slot 2 -> tok 1) flips attention cleanly!
    assign_ba = torch.zeros(B, 3, 3, dtype=torch.bool)
    assign_ba[0, 0, 0] = True
    assign_ba[0, 1, 2] = True
    assign_ba[0, 2, 1] = True
    with torch.no_grad():
        _, _, _, info_ba = bridge(
            feat_3d, sc_a, gh=gh, gw=gw, token_cluster_map=cm, scene_valid_mask=sc_mask,
            scene_global=sg, blob_to_scene_mask=assign_ba, return_attn=True,
        )
    assert float(info_ba["s2b_attn"][0, 1, 2].item()) > 0.999
    assert float(info_ba["s2b_attn"][0, 2, 1].item()) > 0.999


def test_bidirectional_gradients_and_muon_routing() -> None:
    m = _make_joint_model(with_bridge=True)
    _perturb_zero_born_weights(m)
    m.train()
    m.gradient_checkpointing = True

    B, gh, gw = 2, 4, 4
    x = torch.randn(B, gh * gw, 32)
    t = torch.tensor([0.80, 0.40])
    cond = torch.randn(B, 6, 48)
    cmask = torch.ones(B, 6, dtype=torch.bool)
    u = torch.randn(B, 16, gh * 2, gw * 2)
    cm = torch.zeros(B, gh, gw, dtype=torch.long)
    cm[:, 1:3, 1:3] = 1
    sec_emb = torch.randn(B, 4, 48)
    role_ids = torch.zeros(B, 4, dtype=torch.long)
    facet_ids = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    prov_ids = torch.zeros(B, 4, dtype=torch.long)
    s_vmask = torch.ones(B, 4, dtype=torch.bool)
    sc_enc = m.encode_scene_bundle(sec_emb, role_ids, facet_ids, prov_ids, s_vmask)

    v, p3d, _ = m.forward_with_imprint3d(
        x, t, gh, gw, cond=cond, cond_valid_mask=cmask,
        scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
        imprint3d_undertone=u, imprint3d_token_cluster_map=cm, return_imprint3d_pred=True,
    )
    loss = v.pow(2).mean() + p3d["depth_inv"].pow(2).mean()
    loss.backward()

    # Both Scene->Blob and Blob->Scene directions receive non-zero finite gradients!
    for pname in ("s2b_out_proj.weight", "s2b_q.weight", "b2s_out_proj.weight", "b2s_q.weight", "b2s_global_proj.weight"):
        g = dict(m.scene_blob_bridge.named_parameters())[pname].grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum().item()) > 0.0

    # Muon routing check: >80% of bridge params ride Muon; all zero-born write-backs stay on Adam (wd=0)!
    groups, stats = build_core_imprint3d_param_groups(
        m, trunk_lr=5e-5, imprint3d_lr=2e-4, scene_lr=2e-4, coop_lr=2e-4, muon_lr_ratio=3.0
    )
    assert stats["coop_muon_fraction"] > 0.80
    assert "scene_blob_bridge.s2b_out_proj.weight" in stats["manifest"]["coop_adam"]
    assert "scene_blob_bridge.b2s_out_proj.weight" in stats["manifest"]["coop_adam"]
    assert "scene_blob_bridge.s2b_film.weight" in stats["manifest"]["coop_adam"]
    assert "scene_blob_bridge.b2s_global_proj.weight" in stats["manifest"]["coop_adam"]
    assert "scene_blob_bridge.s2b_q.weight" in stats["manifest"]["coop_muon"]
    assert "scene_blob_bridge.b2s_w1.weight" in stats["manifest"]["coop_muon"]
    assert len(stats["manifest"]["scene_muon"]) > 0
    assert any(g["name"] == "coop_muon" and g["muon"] and abs(g["lr"] - 6e-4) < 1e-9 for g in groups)


def test_hf_export_scene_blob_bridge_and_license_override(tmp_path: Path) -> None:
    m = _make_joint_model(with_bridge=True)
    m.set_scene_blob_coop_scale(0.85)
    out = export_hf_automodel(
        m,
        tmp_path / "bundle",
        repo_id="AbstractPhil/test-scene-blob-coop",
        vae_id="black-forest-labs/FLUX.2-klein-4B",
        text_encoder_id="Qwen/Qwen3.5-2B",
        track_name="coco512_scene_blob_coop",
        license_id="other",
        license_name="qwen-research",
        license_note="Experimental non-commercial checkpoint under Qwen Research License.",
        dataset_notice="- **Training Data Notice**: Custom verified manifest.",
    )
    assert (out / "scene_blob_bridge.py").is_file()
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["attached_scene_blob_bridge"]["imprint3d_dim"] == 32
    assert cfg["attached_scene_blob_bridge"]["scene_dim"] == 64
    assert cfg["attached_scene_blob_bridge"]["scale"] == 0.85

    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "license: other\n" in readme
    assert "license_name: qwen-research\n" in readme
    assert "license: apache-2.0" not in readme
    assert "Custom verified manifest." in readme

    # Strict state_dict round-trip check
    m2 = _make_joint_model(with_bridge=True)
    raw = st.load_file(str(out / "model.safetensors"), device="cpu")
    cleaned = {k[len("model.") :]: v for k, v in raw.items()}
    missing, unexpected = m2.load_state_dict(cleaned, strict=True)
    assert not missing and not unexpected


def test_direct_full_sequence_cond_coupling_and_find_phases() -> None:
    """Verify lean attn_dim bottleneck couples feat_3d <-> full-sequence cond directly + FIND phases cleanly."""
    from geofractal.model.unified_flow_dit import PhaseKeyBank

    torch.manual_seed(23)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=32, hidden_dim=64, cond_dim=96, num_layers=4, num_heads=4, mlp_ratio=2.0, find_layers=(1, 3), phase_pairs=8
    )
    m = UnifiedFlowDiT(cfg)
    m.attach_cond_bridge(bridge_dim=64, num_layers=1, num_heads=4)
    m.attach_imprint3d(CoreImprint3DConfig(in_channels=16, inner_dim=32, patch_size=2, encoder_layers=1), dtype=torch.float32)
    m.attach_scene_blob_bridge(
        SceneBlobBridgeConfig(imprint3d_dim=32, scene_dim=96, attn_dim=32, num_heads=4, max_clusters=4),
        dtype=torch.float32,
    )
    _perturb_zero_born_weights(m)
    m.eval()

    B, gh, gw, L = 2, 4, 4, 8
    x = torch.randn(B, gh * gw, 32)
    t = torch.tensor([0.82, 0.75])
    cond = torch.randn(B, L, 96)
    cmask = torch.ones(B, L, dtype=torch.bool)
    u = torch.randn(B, 16, gh * 2, gw * 2)
    cm = torch.zeros(B, gh, gw, dtype=torch.long)
    cm[:, 0:2, 0:2] = 1
    cm[:, 2:4, 2:4] = 2

    bank = PhaseKeyBank(num_keys=5, pairs=8, mode="simplex")
    q_ph = bank.lookup(cm.reshape(B, -1) - 1)
    q_bm = cm.reshape(B, -1) > 0
    tok_owner = torch.tensor([[1, 1, 2, 2, 0, 0, 0, 0], [1, 1, 2, 2, 0, 0, 0, 0]])
    k_ph = bank.lookup(tok_owner - 1)
    k_bm = tok_owner > 0
    assign = torch.ones(B, 5, L, dtype=torch.bool)

    with torch.no_grad():
        v_off, _, _ = m.forward_with_imprint3d(
            x, t, gh, gw, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            imprint3d_undertone=u, imprint3d_token_cluster_map=cm, scene_blob_coop_scale=0.0,
        )
        v_on, p3d, _ = m.forward_with_imprint3d(
            x, t, gh, gw, cond=cond, cond_valid_mask=cmask,
            query_phases=q_ph, key_phases=k_ph, query_bound_mask=q_bm, key_bound_mask=k_bm, find_enabled=True,
            imprint3d_undertone=u, imprint3d_token_cluster_map=cm, scene_blob_assign_mask=assign, scene_blob_coop_scale=1.0,
        )
    assert p3d is not None and torch.isfinite(v_on).all()
    assert float((v_on - v_off).abs().max().item()) > 1e-4

    # Confirm train_find_gain routes find_gain cleanly to coop_adam
    groups, stats = build_core_imprint3d_param_groups(m, trunk_lr=0.0, imprint3d_lr=2e-4, coop_lr=2.5e-4, train_find_gain=True)
    assert any("find_gain" in n for n in stats["manifest"]["coop_adam"])
    assert stats["coop_muon_fraction"] > 0.70

