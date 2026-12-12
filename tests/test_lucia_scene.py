"""Offline unit tests for Lucia Scene Document parser, 5-facet Pentachoron bidirectional
encoder, epistemic [unknown] abstention, cross-scene facet swapping, zero-born secondary
conditioning in UnifiedFlowDiT, F12 scoped weight decay, and bit-exact HF AutoModel export."""

from __future__ import annotations

from pathlib import Path

import torch

from geofractal.model.unified_flow_dit.flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig
from geofractal.model.unified_flow_dit.hf_export import export_hf_automodel
from geofractal.model.unified_flow_dit.kl_specialist import partition_scoped_weight_decay
from geofractal.model.unified_flow_dit.lucia_scene import (
    FACET_TO_ID,
    PROVENANCE_TO_ID,
    ROLE_TO_ID,
    LuciaSceneDocument,
    LuciaSceneDocumentEncoder,
    LuciaSceneDocumentEncoderConfig,
    extract_spatial_zones,
    format_lucia_image_prompt,
    format_lucia_spec_prompt,
    parse_lucia_document,
    render_lucia_document,
    render_with_section_spans,
)


# Verbatim Lucia 0.8B v1.2 reading of COCO 2017 photo 376084 from official README
SAMPLE_LUCIA_COCO = """
<think>hidden scratch should be stripped</think>
see: One yellow truck is parked at the center of the frame, with orange cones around it.
relate: The truck is left of the fence, and the fence is right of the motorcycle.
color: Warm yellow metal and bright orange cones under flat grey sky.
mood: The truck's parked state suggests a gentle pause.
caption: A yellow truck is parked at the center of the frame, left of a fence and right of a motorcycle.
prompt: yellow truck parked at center, orange cones around the truck, fence to the right of the motorcycle, photograph
tags: yellow truck, orange traffic cones, fence, motorcycle, photograph
question: thing name -> truck [record]
question: thing position -> centre [record]
question: rel1 b -> fence [chain]
question: scene layout -> unknown [unknown]
"""


def test_parse_render_spans_and_spatial_zones():
    doc = parse_lucia_document(SAMPLE_LUCIA_COCO, depth="medium")
    assert doc.is_well_formed
    assert doc.thinking == "hidden scratch should be stripped"
    assert [t.step for t in doc.thoughts] == ["see", "relate", "colour", "mood"]
    assert set(doc.wordings.keys()) == {"caption", "prompt", "tags"}
    assert len(doc.questions) == 4
    assert [q.needs for q in doc.questions] == ["record", "record", "chain", "unknown"]

    # Default sections() strictly excludes [unknown] epistemic abstentions
    secs_no_unk = doc.sections(include_unknown=False, exclude_wordings=("caption",))
    roles = [s.role for s in secs_no_unk]
    assert "caption" not in roles
    assert "qa_unknown" not in roles
    assert "qa_record" in roles and "qa_chain" in roles

    # Exact character-span alignment for single-pass hidden-state slicing
    rendered, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
    assert len(spans) == len(secs_no_unk)
    for sec, c0, c1 in spans:
        assert rendered[c0:c1] == sec.text

    # Spatial zone extraction without bounding boxes
    zones = extract_spatial_zones(doc, grid_size=16)
    hit_zones = {h["zone"] for h in zones["hits"]}
    assert "center" in hit_zones or "centre" in hit_zones
    assert "left" in hit_zones
    assert (zones["query_slot_ids"] >= 0).sum() > 0

    # Round-trip dict & dataset-row compatibility + prompt formatters
    doc2 = LuciaSceneDocument.from_dict(doc.to_dict())
    assert render_lucia_document(doc2, include_unknown=False) == render_lucia_document(doc, include_unknown=False)
    assert "a closer look" in format_lucia_image_prompt("medium", full=True)
    assert "There is no picture to see." in format_lucia_spec_prompt("a red boat in foggy harbor", depth="medium")


def test_scene_encoder_unknown_abstention_facet_swap_and_scoped_wd():
    cfg = LuciaSceneDocumentEncoderConfig(input_dim=64, scene_dim=32, num_layers=2, num_heads=4, mlp_ratio=2.0)
    enc = LuciaSceneDocumentEncoder(cfg).eval()

    # Verify F12 scoped weight decay keeps geometric embeddings/gates at wd=0.0 and 2D transport at wd=0.1
    _, _, manifest = partition_scoped_weight_decay(enc, wd_matrix=0.1)
    assert "role_emb.weight" in manifest["no_decay"]
    assert "facet_emb.weight" in manifest["no_decay"]
    assert "prov_emb.weight" in manifest["no_decay"]
    assert "prov_gate" in manifest["no_decay"]
    assert "facet_query_emb" in manifest["no_decay"]
    assert "in_proj.weight" in manifest["decay"]

    B, S = 2, 6
    embs = torch.randn(B, S, 64)
    role_ids = torch.tensor(
        [
            [ROLE_TO_ID["see"], ROLE_TO_ID["place"], ROLE_TO_ID["light"], ROLE_TO_ID["mood"], ROLE_TO_ID["qa_record"], ROLE_TO_ID["qa_unknown"]],
            [ROLE_TO_ID["see"], ROLE_TO_ID["relate"], ROLE_TO_ID["colour"], ROLE_TO_ID["story"], ROLE_TO_ID["qa_chain"], ROLE_TO_ID["qa_unknown"]],
        ]
    )
    facet_ids = torch.tensor(
        [
            [FACET_TO_ID["entity"], FACET_TO_ID["layout"], FACET_TO_ID["optics"], FACET_TO_ID["affect"], FACET_TO_ID["verify"], FACET_TO_ID["verify"]],
            [FACET_TO_ID["entity"], FACET_TO_ID["layout"], FACET_TO_ID["optics"], FACET_TO_ID["affect"], FACET_TO_ID["verify"], FACET_TO_ID["verify"]],
        ]
    )
    prov_ids = torch.tensor(
        [
            [0, 0, 0, 0, PROVENANCE_TO_ID["record"], PROVENANCE_TO_ID["unknown"]],
            [0, 0, 0, 0, PROVENANCE_TO_ID["chain"], PROVENANCE_TO_ID["unknown"]],
        ]
    )
    valid_mask = torch.ones(B, S, dtype=torch.bool)

    with torch.no_grad():
        out1 = enc(embs, role_ids, facet_ids, prov_ids, valid_mask)
        # Inject massive garbage into the [unknown] slot -> must have EXACT 0.0 effect!
        embs_poison = embs.clone()
        embs_poison[:, 5, :] = 1e4
        out2 = enc(embs_poison, role_ids, facet_ids, prov_ids, valid_mask)

    assert float((out1.scene_tokens - out2.scene_tokens).abs().max()) == 0.0
    assert float((out1.facet_tokens - out2.facet_tokens).abs().max()) == 0.0
    assert float((out1.scene_global - out2.scene_global).abs().max()) == 0.0
    assert out1.scene_tokens.shape == (B, 5 + S, 32)
    assert out1.facet_tokens.shape == (B, 5, 32)
    assert (LuciaSceneDocumentEncoder.facet_simplex_volume(out1.facet_tokens) > 0.0).all()

    # Verify 30% facet-only dropout masks out section tail while leaving Pentachoron vertices intact
    with torch.no_grad():
        fo_mask = torch.tensor([True, False])
        out_fo = enc(embs, role_ids, facet_ids, prov_ids, valid_mask, facet_only_mask=fo_mask)
    assert out_fo.scene_mask[0, :5].all() and not out_fo.scene_mask[0, 5:].any()
    assert out_fo.scene_mask[1, 5:10].all() and not out_fo.scene_mask[1, 10]  # unknown slot still masked
    assert torch.equal(out_fo.facet_tokens, out1.facet_tokens)
    assert float(out_fo.scene_tokens[0, 5:].abs().max()) == 0.0

    # Standalone 5-token Pentachoron view
    view5 = LuciaSceneDocumentEncoder.facet_only_view(out1)
    assert view5.scene_tokens.shape == (B, 5, 32)
    assert torch.equal(view5.scene_tokens, out1.facet_tokens)

    # Cross-scene Pentachoron facet swap (both full section-spliced AND 5-tok modes!)
    enc_a = enc(embs[:1], role_ids[:1], facet_ids[:1], prov_ids[:1], valid_mask[:1])
    enc_b = enc(embs[1:2], role_ids[1:2], facet_ids[1:2], prov_ids[1:2], valid_mask[1:2])

    hybrid_5 = LuciaSceneDocumentEncoder.compose_facets(enc_a, enc_b, from_b_facets=("optics", "affect"), mode="facets_only")
    assert hybrid_5.scene_tokens.shape == (1, 5, 32)
    assert torch.equal(hybrid_5.facet_tokens[:, FACET_TO_ID["entity"]], enc_a.facet_tokens[:, FACET_TO_ID["entity"]])
    assert torch.equal(hybrid_5.facet_tokens[:, FACET_TO_ID["layout"]], enc_a.facet_tokens[:, FACET_TO_ID["layout"]])
    assert torch.equal(hybrid_5.facet_tokens[:, FACET_TO_ID["optics"]], enc_b.facet_tokens[:, FACET_TO_ID["optics"]])
    assert torch.equal(hybrid_5.facet_tokens[:, FACET_TO_ID["affect"]], enc_b.facet_tokens[:, FACET_TO_ID["affect"]])

    hybrid_full = LuciaSceneDocumentEncoder.compose_facets(enc_a, enc_b, from_b_facets=("optics", "affect"), mode="full")
    assert hybrid_full.scene_tokens.shape == (1, 5 + S + S, 32)
    # Scene A's optics(idx 2) & affect(idx 3) sections MUST be masked out; entity(0), layout(1), verify(4) kept!
    a_sec_mask = hybrid_full.scene_mask[0, 5 : 5 + S]
    assert bool(a_sec_mask[0]) and bool(a_sec_mask[1]) and bool(a_sec_mask[4])
    assert not bool(a_sec_mask[2]) and not bool(a_sec_mask[3]) and not bool(a_sec_mask[5])
    # Donor B's optics(idx 2) & affect(idx 3) sections MUST be spliced in; B's entity/layout/verify masked out!
    b_sec_mask = hybrid_full.scene_mask[0, 5 + S :]
    assert bool(b_sec_mask[2]) and bool(b_sec_mask[3])
    assert not bool(b_sec_mask[0]) and not bool(b_sec_mask[1]) and not bool(b_sec_mask[4]) and not bool(b_sec_mask[5])
    # Verify exact token identity on spliced sections
    assert torch.equal(hybrid_full.scene_tokens[0, 5 + S + 2], enc_b.scene_tokens[0, 5 + 2])
    assert torch.equal(hybrid_full.scene_tokens[0, 5 + S + 3], enc_b.scene_tokens[0, 5 + 3])
    assert float(hybrid_full.scene_tokens[0, 5 + 2].detach().abs().max()) == 0.0


def test_zero_born_secondary_scene_conditioning_and_hf_roundtrip(tmp_path: Path):
    dit_cfg = UnifiedFlowDiTConfig(
        patch_dim=16,
        hidden_dim=64,
        cond_dim=48,
        num_layers=4,
        num_heads=4,
        find_layers=(1, 3),
        phase_pairs=8,
    )
    model = UnifiedFlowDiT(dit_cfg)
    with torch.no_grad():
        model.patch_out.weight.normal_(std=0.05)

    B, H, W = 2, 4, 4
    x_t = torch.randn(B, H * W, 16)
    t = torch.tensor([0.3, 0.7])
    cond = torch.randn(B, 8, 48)
    cmask = torch.ones(B, 8, dtype=torch.bool)

    model.eval()
    with torch.no_grad():
        v_before, _ = model(x_t, t, H, W, cond=cond, cond_valid_mask=cmask, find_enabled=False)

    # Attach LuciaSceneDocumentEncoder + zero-born secondary conditioners
    enc_cfg = LuciaSceneDocumentEncoderConfig(input_dim=48, scene_dim=32, num_layers=2, num_heads=4, mlp_ratio=2.0)
    model.attach_scene_encoder(enc_cfg, layer_indices=[1, 3])

    sec_embs = torch.randn(B, 6, 48)
    role_ids = torch.randint(0, 16, (B, 6))
    facet_ids = torch.randint(0, 5, (B, 6))
    prov_ids = torch.zeros(B, 6, dtype=torch.long)
    sec_mask = torch.ones(B, 6, dtype=torch.bool)

    model.eval()
    with torch.no_grad():
        sc = model.encode_scene_bundle(sec_embs, role_ids, facet_ids, prov_ids, sec_mask)
        v_born, _ = model(
            x_t, t, H, W, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global,
        )
    # Strict F3 Zero-Birth guarantee: exact 0.0 delta at birth!
    assert float((v_born - v_before).abs().max()) == 0.0

    # Freeze trunk and take 2 gradient steps on secondary scene conditioning only
    model.freeze_trunk()
    n_train = model.unfreeze_scene_conditioning()
    assert n_train > 0
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    model.train()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        sc = model.encode_scene_bundle(sec_embs, role_ids, facet_ids, prov_ids, sec_mask)
        loss = model.rectified_flow_loss(
            x_t, H, W, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global,
        )["loss"]
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        sc = model.encode_scene_bundle(sec_embs, role_ids, facet_ids, prov_ids, sec_mask)
        v_on, _ = model(
            x_t, t, H, W, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global, scene_scale=1.0,
        )
        v_skip, _ = model(
            x_t, t, H, W, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global, scene_scale=0.0,
        )
    # Active secondary scene must steer output; scale=0.0 must be bit-exact 0.0 identical to original trunk!
    assert float((v_on - v_before).abs().max()) > 1e-4
    assert float((v_skip - v_before).abs().max()) == 0.0

    # Export to self-contained HF AutoModel bundle and verify bit-exact 0.0 reload parity!
    bundle = export_hf_automodel(
        model,
        tmp_path / "lucia_scene_bundle",
        grid_size=4,
        patch_side=2,
        repo_id="AbstractPhil/test-lucia-scene-dit",
    )
    from transformers import AutoModel

    loaded = AutoModel.from_pretrained(str(bundle), trust_remote_code=True).eval()
    with torch.no_grad():
        sc_hf = loaded.encode_scene_bundle(sec_embs, role_ids, facet_ids, prov_ids, sec_mask)
        v_hf = loaded(
            x_t, t, H, W, cond=cond, cond_valid_mask=cmask, find_enabled=False,
            scene_cond=sc_hf.scene_tokens, scene_valid_mask=sc_hf.scene_mask, scene_global=sc_hf.scene_global, scene_scale=1.0,
        ).velocity
        s_orig = model.cfg_sample(
            x_t, H, W, steps=3, method="midpoint", cfg_scale=2.0,
            cond=cond, uncond=torch.zeros_like(cond), cond_valid_mask=cmask, uncond_valid_mask=cmask,
            find_enabled=False, scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global,
        )
        s_hf = loaded.sample_cfg(
            x_t, H, W, steps=3, method="midpoint", cfg_scale=2.0,
            cond=cond, uncond=torch.zeros_like(cond), cond_valid_mask=cmask, uncond_valid_mask=cmask,
            find_enabled=False, scene_cond=sc_hf.scene_tokens, scene_valid_mask=sc_hf.scene_mask, scene_global=sc_hf.scene_global,
        )
    assert float((v_on - v_hf).abs().max()) == 0.0
    assert float((s_orig - s_hf).abs().max()) == 0.0

    # Verify proper Apache-2.0 ML licensing and ZERO internal mind mentions in exported bundle
    assert (bundle / "LICENSE").exists()
    assert "Apache License" in (bundle / "LICENSE").read_text(encoding="utf-8")
    readme_txt = (bundle / "README.md").read_text(encoding="utf-8")
    assert "license: apache-2.0" in readme_txt
    for fp in bundle.iterdir():
        if fp.suffix in (".md", ".py", ".json", ".txt") or fp.name == "LICENSE":
            txt = fp.read_text(encoding="utf-8", errors="ignore").lower()
            assert "gemini-mind" not in txt and "claude-mind" not in txt, f"Internal ref leaked into {fp.name}"


def test_save_labeled_comparison_grid(tmp_path: Path):
    from PIL import Image
    from geofractal.model.unified_flow_dit.real_image_pipeline import save_labeled_comparison_grid

    cols = [
        torch.full((3, 3, 64, 64), 40, dtype=torch.uint8),
        torch.full((3, 3, 64, 64), 120, dtype=torch.uint8),
        torch.full((3, 3, 64, 64), 210, dtype=torch.uint8),
    ]
    out_png = tmp_path / "labeled_grid.png"
    save_labeled_comparison_grid(
        None,
        out_png,
        col_labels=["Ground Truth", "Lucia 2B SPEC_T2I\n(0 Img, 0 BBox)", "FLAN-T5-XL\n(0 BBox)"],
        columns=cols,
        row_labels=["#1", "#2", "#3"],
        title="Comparison Display Header Test",
    )
    assert out_png.exists()
    with Image.open(out_png) as im:
        w, h = im.size
    # Must include left row gutter + 3x64 tiles + header & title banners
    assert w > 3 * 64 + 30
    assert h > 3 * 64 + 50


def test_anima_cond_bridge_flow_shift_grad_loss_and_hf_roundtrip(tmp_path: Path):
    from transformers import AutoModel
    from geofractal.model.unified_flow_dit.real_image_pipeline import compute_vae_utilization_metrics

    torch.manual_seed(17)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,  # C=4, p=2
        hidden_dim=64,
        cond_dim=32,
        num_layers=4,
        num_heads=4,
        find_layers=(1, 3),
        phase_pairs=8,
        fast_sdpa=True,
        flow_shift=2.5,
    )
    model = UnifiedFlowDiT(cfg).eval()
    # Simulate a trained trunk (non-zero patch_out so gradients flow into attached bridge)
    torch.nn.init.normal_(model.patch_out.weight, std=0.05)
    B, H, W = 2, 4, 4
    x0 = torch.randn(B, H * W, 16)
    t = torch.tensor([0.3, 0.7])
    cond = torch.randn(B, 10, 32)
    cmask = torch.ones(B, 10, dtype=torch.bool)
    cmask[:, -2:] = False

    with torch.no_grad():
        v_base, _ = model(x0, t, H, W, cond=cond, cond_valid_mask=cmask, find_enabled=False)

    # Zero-born AnimaCondBridge (100% T5-free, Qwen/Lucia-native with token-0 sink guard)
    model.attach_cond_bridge(bridge_dim=48, num_layers=2, num_heads=4)
    with torch.no_grad():
        v_born, _ = model(x0, t, H, W, cond=cond, cond_valid_mask=cmask, find_enabled=False)
    assert float((v_born - v_base).abs().max()) == 0.0

    # Train 2 steps with gradient_checkpointing + flow_shift + 2D latent spatial-gradient loss
    model.gradient_checkpointing = True
    model.train()
    opt = torch.optim.AdamW(model.cond_bridge.parameters(), lr=5e-3)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = model.rectified_flow_loss(
            x0, H, W, cond=cond, cond_valid_mask=cmask,
            find_enabled=False, t_sampling="logit_normal",
            flow_shift=2.5, grad_weight=0.15, patch_size=2,
        )
        assert float(out["grad_loss"].item()) > 0.0
        out["loss"].backward()
        opt.step()

    model.gradient_checkpointing = False
    model.eval()
    with torch.no_grad():
        v_on, _ = model(x0, t, H, W, cond=cond, cond_valid_mask=cmask, find_enabled=False, cond_bridge_scale=1.0)
        v_off, _ = model(x0, t, H, W, cond=cond, cond_valid_mask=cmask, find_enabled=False, cond_bridge_scale=0.0)
    assert float((v_on - v_base).abs().max()) > 1e-4
    assert float((v_off - v_base).abs().max()) == 0.0

    # Export with 16-dim (C*p*p) patch stats & verify bit-exact HF AutoModel reload + flow_shift sample parity
    mean_16 = [0.1 * i for i in range(16)]
    std_16 = [1.0 + 0.05 * i for i in range(16)]
    bundle = export_hf_automodel(
        model,
        tmp_path / "c006_bundle",
        grid_size=4,
        patch_side=2,
        repo_id="AbstractPhil/test-c006-512",
        latent_channels=4,
        latent_patch_size=2,
        latent_mean=mean_16,
        latent_std=std_16,
    )
    loaded = AutoModel.from_pretrained(str(bundle), trust_remote_code=True).eval()
    assert loaded.config.flow_shift == 2.5
    assert loaded.config.attached_cond_bridge is not None
    with torch.no_grad():
        v_hf = loaded(x0, t, H, W, cond=cond, cond_valid_mask=cmask, find_enabled=False).velocity
        s_orig = model.cfg_sample(
            x0, H, W, steps=3, method="midpoint", cfg_scale=2.0,
            cond=cond, uncond=torch.zeros_like(cond), cond_valid_mask=cmask, uncond_valid_mask=cmask,
            find_enabled=False, flow_shift=2.5,
        )
        s_hf = loaded.sample_cfg(
            x0, H, W, steps=3, method="midpoint", cfg_scale=2.0,
            cond=cond, uncond=torch.zeros_like(cond), cond_valid_mask=cmask, uncond_valid_mask=cmask,
            find_enabled=False,
        )
        lat_unp = loaded.unpatchify_latents(s_hf, denormalize=True)
    assert float((v_on - v_hf).abs().max()) == 0.0
    assert float((s_orig - s_hf).abs().max()) == 0.0
    assert tuple(lat_unp.shape) == (B, 4, 8, 8)

    # Verify VAE channel utilization diagnostics
    real_z = torch.randn(8, 32, 16, 16)
    gen_z = real_z.clone()
    gen_z[:, :4] *= 0.5  # 4 underutilized channels
    u = compute_vae_utilization_metrics(real_z, gen_z)
    assert u["n_channels"] == 32
    assert u["dead_channels_lt_070"] == 4
    assert u["overshot_channels_gt_130"] == 0
    assert u["latent_erank_real"] > 25.0


