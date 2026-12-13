"""Regression tests for C007:
  1. Strict `fp32_guard` protection against silent PyTorch `bf16` autocast downcasting on
     `UnitCarrierRotaryFindCrossAttention`, `FlowDiTBlock`, `_AnimaBridgeLayer`,
     `_ZeroBornSceneSolidifier`, `LuciaSceneDocumentEncoder.facet_simplex_volume`,
     `ZeroBornSceneConditioningBlock`, and `UnifiedFlowDiT` output head & loss math.
  2. Zero-born `C006 -> C007` Pentachoron scene-solidified bridge attachment, gradient flow,
     toggle-off parity, and HF `AutoModel` round-trip.
  3. Exact Apache-2.0 Space helped-look tag/caption hygiene and strict `xyxy` guaranteed COCO box parsing.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from geofractal.model.unified_flow_dit.flow_dit import (
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
)
from geofractal.model.unified_flow_dit.helped_caption_pipeline import (
    clean_one_line,
    format_caption_ask,
    is_gender_or_count,
    merge_helper_tags,
    parse_coco_xyxy_boxes,
    tag_name,
)
from geofractal.model.unified_flow_dit.hf_export import export_hf_automodel
from geofractal.model.unified_flow_dit.lucia_scene import (
    LuciaSceneDocumentEncoder,
    LuciaSceneDocumentEncoderConfig,
    format_lucia_image_prompt,
)
from geofractal.model.unified_flow_dit.rotary_find import (
    PhaseKeyBank,
    UnitCarrierRotaryFindCrossAttention,
)


def _build_tiny_c006_model() -> UnifiedFlowDiT:
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,
        hidden_dim=64,
        cond_dim=48,
        num_layers=4,
        num_heads=4,
        mlp_ratio=2.0,
        rotary_kind="golden_irrational",
        find_layers=(1, 3),
        phase_pairs=8,
        init_find_gain=8.0,
        fast_sdpa=False,
        flow_shift=2.5,
    )
    m = UnifiedFlowDiT(cfg)
    m.attach_cond_bridge(bridge_dim=64, num_layers=2, num_heads=4, mlp_ratio=2.0)
    m.attach_scene_encoder(
        LuciaSceneDocumentEncoderConfig(input_dim=48, scene_dim=64, num_layers=1, num_heads=4, mlp_ratio=2.0),
        layer_indices=(1, 3),
    )
    return m


def test_fp32_guard_blocks_silent_bf16_autocast_downcast():
    """Prove FIND carrier/content logits, Gram det, and output head stay strictly fp32 inside bf16 autocast."""
    torch.manual_seed(42)
    find = UnitCarrierRotaryFindCrossAttention(dim=32, cond_dim=32, num_heads=4, phase_pairs=8).eval()
    x = torch.randn(2, 16, 32, dtype=torch.float32)
    cond = torch.randn(2, 10, 32, dtype=torch.float32)
    qp = torch.rand(2, 16, 8) * 6.28
    kp = torch.rand(2, 10, 8) * 6.28

    with torch.no_grad():
        ref_scores = find._carrier_scores(qp, kp)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            ac_scores = find._carrier_scores(qp, kp)
            out_ac, attn_ac = find(x, cond, query_phases=qp, key_phases=kp, return_attn=True)

    assert ac_scores.dtype == torch.float32, f"_carrier_scores downcasted to {ac_scores.dtype}"
    assert torch.allclose(ac_scores, ref_scores, atol=1e-6, rtol=0.0), "carrier scores drifted under bf16 autocast"
    assert attn_ac is not None and attn_ac.dtype == torch.float32, f"FIND attn downcasted to {attn_ac.dtype}"
    assert out_ac.dtype == torch.bfloat16, "control: linear out_proj should still run under bf16 autocast"

    # Cayley-Menger 4-simplex volume must stay fp32 under bf16 autocast
    ft = torch.randn(3, 5, 32, dtype=torch.float32)
    vol_ref = LuciaSceneDocumentEncoder.facet_simplex_volume(ft)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        vol_ac = LuciaSceneDocumentEncoder.facet_simplex_volume(ft)
    assert vol_ac.dtype == torch.float32
    assert torch.allclose(vol_ac, vol_ref, atol=1e-6, rtol=0.0)

    # Full UnifiedFlowDiT forward + loss inside bf16 autocast: linear body runs bf16, velocity head & losses stay fp32
    model = _build_tiny_c006_model()
    model.enable_bridge_scene_fusion(scene_dim=64)
    seen_body_dtypes = []
    hook = model.blocks[0].qkv.register_forward_hook(lambda mod, inp, out: seen_body_dtypes.append(out.dtype))
    try:
        x0 = torch.randn(2, 16, 16, dtype=torch.float32)
        c = torch.randn(2, 8, 48, dtype=torch.float32)
        cm = torch.ones(2, 8, dtype=torch.bool)
        se = torch.randn(2, 6, 48, dtype=torch.float32)
        ri = torch.zeros(2, 6, dtype=torch.long)
        fi = torch.arange(6, dtype=torch.long).remainder(5)[None].expand(2, -1)
        pi = torch.zeros(2, 6, dtype=torch.long)
        sm = torch.ones(2, 6, dtype=torch.bool)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            sc = model.encode_scene_bundle(se, ri, fi, pi, sm)
            out = model.rectified_flow_loss(
                x0, 4, 4, cond=c, cond_valid_mask=cm,
                scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask,
                scene_global=sc.scene_global, scene_scale=1.0, scene_fusion_scale=1.0,
                grad_weight=0.15, patch_size=2,
            )
    finally:
        hook.remove()

    assert torch.bfloat16 in seen_body_dtypes, "control: autocast was not active in DiT linear body"
    assert out["v_pred"].dtype == torch.float32, f"v_pred head downcasted to {out['v_pred'].dtype}"
    assert out["loss"].dtype == torch.float32
    assert out["v_loss"].dtype == torch.float32
    assert out["grad_loss"].dtype == torch.float32


def test_c006_to_c007_fused_bridge_zero_birth_grad_and_hf_roundtrip(tmp_path: Path):
    """Prove 100% C006 weight reuse, exact 0.0 birth/skip on scene fusion, gradient flow, and HF AutoModel roundtrip."""
    torch.manual_seed(7)
    c006 = _build_tiny_c006_model()
    # Simulate non-zero trained C006 weights on trunk & bridge
    with torch.no_grad():
        nn.init.normal_(c006.patch_out.weight, std=0.05)
        nn.init.normal_(c006.cond_bridge.out_proj.weight, std=0.05)

    # Warm-start C007 from C006 state_dict strict=True, then attach zero-born scene solidification
    c007 = _build_tiny_c006_model()
    c007.load_state_dict(c006.state_dict(), strict=True)
    c007.enable_bridge_scene_fusion(scene_dim=64)

    x_t = torch.randn(2, 16, 16)
    t = torch.tensor([0.3, 0.7])
    c = torch.randn(2, 8, 48)
    cm = torch.ones(2, 8, dtype=torch.bool)
    se = torch.randn(2, 6, 48)
    ri = torch.zeros(2, 6, dtype=torch.long)
    fi = torch.arange(6, dtype=torch.long).remainder(5)[None].expand(2, -1)
    pi = torch.zeros(2, 6, dtype=torch.long)
    sm = torch.ones(2, 6, dtype=torch.bool)

    c006.eval()
    c007.eval()
    with torch.no_grad():
        sc6 = c006.encode_scene_bundle(se, ri, fi, pi, sm)
        sc7 = c007.encode_scene_bundle(se, ri, fi, pi, sm)
        v6, _ = c006(x_t, t, 4, 4, cond=c, cond_valid_mask=cm, find_enabled=False,
                     scene_cond=sc6.scene_tokens, scene_valid_mask=sc6.scene_mask, scene_global=sc6.scene_global)
        v7_on, _ = c007(x_t, t, 4, 4, cond=c, cond_valid_mask=cm, find_enabled=False,
                        scene_cond=sc7.scene_tokens, scene_valid_mask=sc7.scene_mask, scene_global=sc7.scene_global,
                        scene_fusion_scale=1.0)
        v7_off, _ = c007(x_t, t, 4, 4, cond=c, cond_valid_mask=cm, find_enabled=False,
                         scene_cond=sc7.scene_tokens, scene_valid_mask=sc7.scene_mask, scene_global=sc7.scene_global,
                         scene_fusion_scale=0.0)

    assert float((v7_on - v6).abs().max().item()) == 0.0, "Zero-born scene fusion changed step-0 C006 output"
    assert float((v7_off - v6).abs().max().item()) == 0.0, "scene_fusion_scale=0.0 skip did not match C006"

    # Verify non-zero gradient reaches new `_ZeroBornSceneSolidifier` weights
    c007.train()
    sc_tr = c007.encode_scene_bundle(se, ri, fi, pi, sm)
    loss = c007.rectified_flow_loss(
        x_t, 4, 4, cond=c, cond_valid_mask=cm, find_enabled=False,
        scene_cond=sc_tr.scene_tokens, scene_valid_mask=sc_tr.scene_mask,
        scene_global=sc_tr.scene_global, scene_scale=1.0, scene_fusion_scale=1.0,
    )["loss"]
    loss.backward()
    fuser_grad = sum(float(p.grad.abs().sum().item()) for p in c007.cond_bridge.scene_fusers.parameters() if p.grad is not None)
    assert fuser_grad > 0.0, "Zero gradient in cond_bridge.scene_fusers"

    # Verify HF AutoModel export + reload preserves scene_fusion_dim and non-zero fused output
    with torch.no_grad():
        nn.init.normal_(c007.cond_bridge.scene_fusers[0].out_proj.weight, std=0.05)
    c007.eval()
    export_dir = tmp_path / "hf_c007"
    export_hf_automodel(c007, export_dir, grid_size=4, patch_side=2, active_objects=4, repo_id="test/c007")

    from transformers import AutoModel
    reloaded = AutoModel.from_pretrained(str(export_dir), trust_remote_code=True).eval()
    assert reloaded.config.attached_cond_bridge["scene_fusion_dim"] == 64
    with torch.no_grad():
        sc_orig = c007.encode_scene_bundle(se, ri, fi, pi, sm)
        sc_rel = reloaded.encode_scene_bundle(se, ri, fi, pi, sm)
        v_orig, _ = c007(x_t, t, 4, 4, cond=c, cond_valid_mask=cm, find_enabled=False,
                         scene_cond=sc_orig.scene_tokens, scene_valid_mask=sc_orig.scene_mask,
                         scene_global=sc_orig.scene_global, scene_fusion_scale=1.0)
        v_rel = reloaded(x_t, t, 4, 4, cond=c, cond_valid_mask=cm, find_enabled=False,
                         scene_cond=sc_rel.scene_tokens, scene_valid_mask=sc_rel.scene_mask,
                         scene_global=sc_rel.scene_global, scene_fusion_scale=1.0).velocity
        v_rel_off = reloaded(x_t, t, 4, 4, cond=c, cond_valid_mask=cm, find_enabled=False,
                             scene_cond=sc_rel.scene_tokens, scene_valid_mask=sc_rel.scene_mask,
                             scene_global=sc_rel.scene_global, scene_fusion_scale=0.0).velocity
    assert float((v_orig - v_rel).abs().max().item()) <= 1e-5
    assert float((v_rel - v_rel_off).abs().max().item()) > 1e-4, "Active scene_fusers should causally affect velocity"


def test_helped_look_hygiene_and_strict_coco_xyxy_boxes():
    """Verify exact Space tagger hygiene, DRAFT caption ask, extract.with_helpers, and strict xyxy boxes."""
    # Gender/people-count stripping + kaomoji preservation
    assert is_gender_or_count("1girl")
    assert is_gender_or_count("2boys")
    assert is_gender_or_count("solo")
    assert is_gender_or_count("no humans")
    assert is_gender_or_count("dark-skinned female")
    assert not is_gender_or_count("red dress")
    assert not is_gender_or_count("wooden table")
    assert tag_name("^_^") == "^_^"
    assert tag_name("red_jacket") == "red jacket"

    merged = merge_helper_tags("sunlight, 1girl", ["red_jacket", "solo", "sunlight", "no_humans", "brick_wall"])
    assert merged == ["sunlight", "red jacket", "brick wall"]

    # Pass-2 anti-hallucination DRAFT ask & Pass-3 extract.with_helpers line order
    ask2 = format_caption_ask("detailed", draft="A dog sitting next to a red bicycle.")
    assert "without mentioning missing information" in ask2
    assert "A draft caption, which may be wrong or incomplete: A dog sitting next to a red bicycle." in ask2
    assert clean_one_line('Caption: "A brown dog sits by a red bicycle."') == "A brown dog sits by a red bicycle."

    ask3 = format_lucia_image_prompt(depth="medium", full=True, helper_caption="A brown dog by a red bike.", helper_tags="dog, bicycle")
    lines = ask3.splitlines()
    assert lines[-2] == "Helper caption: A brown dog by a red bike."
    assert lines[-1] == "Helper tags: dog, bicycle"

    # Strict xyxy box parser drops degenerate x1<=x0 / y1<=y0 boxes (never mis-inflates them!)
    bboxes = [
        [100.0, 100.0, 100.0, 300.0],  # degenerate zero-width -> MUST drop
        [50.0, 200.0, 350.0, 150.0],   # inverted y1 < y0 -> MUST drop
        [0.0, 0.0, 500.0, 500.0],      # full valid box (area 1.0)
        [250.0, 250.0, 450.0, 450.0],  # smaller foreground box (area 0.16)
    ]
    cats = [0, 1, 2, 3]
    q_flat, obj_cids, obj_boxes = parse_coco_xyxy_boxes(bboxes, cats, crop_box=(0, 0, 500, 500), grid_size=16)
    assert obj_cids == [2, 3], f"Expected degenerate boxes dropped, got {obj_cids}"
    assert len(obj_boxes) == 2
    q_grid = q_flat.view(16, 16)
    # Top-left belongs to slot 0 (large box), bottom-right foreground belongs to slot 1 (painted on top)
    assert int(q_grid[1, 1].item()) == 0
    assert int(q_grid[10, 10].item()) == 1


def test_gradient_checkpointing_with_scene_conditioners_and_fusers():
    """Verify gradient_checkpointing=True wraps BOTH FlowDiTBlock and scene_conditioners with exact parity & finite grads."""
    torch.manual_seed(123)
    m_ref = _build_tiny_c006_model()
    m_ref.enable_bridge_scene_fusion(scene_dim=64)
    # Give non-zero weights to zero-born heads so scene_conditioners and scene_fusers actively participate
    with torch.no_grad():
        nn.init.normal_(m_ref.patch_out.weight, std=0.05)
        nn.init.normal_(m_ref.cond_bridge.out_proj.weight, std=0.05)
        for sf in m_ref.cond_bridge.scene_fusers:
            nn.init.normal_(sf.out_proj.weight, std=0.05)
        for sc in m_ref.scene_conditioners.values():
            nn.init.normal_(sc.out_proj.weight, std=0.05)

    m_ckpt = _build_tiny_c006_model()
    m_ckpt.enable_bridge_scene_fusion(scene_dim=64)
    m_ckpt.load_state_dict(m_ref.state_dict(), strict=True)
    m_ref.gradient_checkpointing = False
    m_ckpt.gradient_checkpointing = True

    # Mixed batch mirroring 70/30 all-92.6k + helped-look training: rows 0,2 active scene; rows 1,3 empty (all-False)
    B = 4
    x0 = torch.randn(B, 16, 16)
    t = torch.tensor([0.2, 0.4, 0.6, 0.8])
    noise = torch.randn_like(x0)
    c = torch.randn(B, 8, 48)
    cm = torch.ones(B, 8, dtype=torch.bool)
    se = torch.randn(B, 6, 48)
    ri = torch.zeros(B, 6, dtype=torch.long)
    fi = torch.arange(6, dtype=torch.long).remainder(5)[None].expand(B, -1)
    pi = torch.zeros(B, 6, dtype=torch.long)
    sm = torch.tensor(
        [[True] * 6, [False] * 6, [True] * 6, [False] * 6],
        dtype=torch.bool,
    )

    m_ref.train()
    m_ckpt.train()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        sc_ref = m_ref.encode_scene_bundle(se, ri, fi, pi, sm)
        out_ref = m_ref.rectified_flow_loss(
            x0, 4, 4, cond=c, cond_valid_mask=cm, t=t, noise=noise,
            find_enabled=False, scene_cond=sc_ref.scene_tokens,
            scene_valid_mask=sc_ref.scene_mask, scene_global=sc_ref.scene_global,
            scene_scale=1.0, scene_fusion_scale=1.0, grad_weight=0.15, patch_size=2,
        )
        sc_ck = m_ckpt.encode_scene_bundle(se, ri, fi, pi, sm)
        out_ck = m_ckpt.rectified_flow_loss(
            x0, 4, 4, cond=c, cond_valid_mask=cm, t=t, noise=noise,
            find_enabled=False, scene_cond=sc_ck.scene_tokens,
            scene_valid_mask=sc_ck.scene_mask, scene_global=sc_ck.scene_global,
            scene_scale=1.0, scene_fusion_scale=1.0, grad_weight=0.15, patch_size=2,
        )

    assert torch.isfinite(out_ck["loss"]), "Checkpointed loss is non-finite on mixed active/empty scene batch"
    assert float((out_ref["v_pred"] - out_ck["v_pred"]).abs().max().item()) <= 1e-5

    out_ref["loss"].backward()
    out_ck["loss"].backward()

    fuser_g = sum(float(p.grad.abs().sum().item()) for p in m_ckpt.cond_bridge.scene_fusers.parameters() if p.grad is not None)
    cond_g = sum(float(p.grad.abs().sum().item()) for p in m_ckpt.scene_conditioners.parameters() if p.grad is not None)
    assert fuser_g > 0.0, "Zero grad into cond_bridge.scene_fusers under gradient_checkpointing=True"
    assert cond_g > 0.0, "Zero grad into scene_conditioners under gradient_checkpointing=True"
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        if p1.grad is not None:
            assert p2.grad is not None, f"Missing checkpointed grad for {n2}"
            assert torch.isfinite(p2.grad).all(), f"Non-finite checkpointed grad for {n2}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-3), f"Grad mismatch for {n2}"


def test_describing_scene_text_and_dataset_license_hygiene(tmp_path):
    """Verify DESCRIBING_STEPS filtering and default cc-by-nc-sa-4.0 dataset banking hygiene."""
    from geofractal.model.unified_flow_dit.helped_caption_pipeline import (
        _bank_helped_dataset_to_hf,
        build_describing_scene_text,
    )
    from geofractal.model.unified_flow_dit.lucia_scene import LuciaSceneDocument

    sample_row = {
        "depth": "medium",
        "thoughts": [
            {"step": "see", "text": "One horse stands near a wooden fence."},
            {"step": "color", "text": "Warm chestnut coat against a golden sky."},
            {"step": "mood", "text": "A wistful mood lingers across the meadow."},
            {"step": "story", "text": "The rider stepped away moments earlier."},
            {"step": "place", "text": "The horse stands centered in the foreground."},
        ],
        "wordings": {
            "caption": "A solitary chestnut horse stands by a fence at dusk.",
            "prompt": "chestnut horse, wooden fence, golden sky",
        },
        "questions": [
            {"key": "thing name", "value": "horse", "needs": "record"},
            {"key": "shot focus", "value": "unknown", "needs": "unknown"},
        ],
    }
    doc = LuciaSceneDocument.from_dataset_row(sample_row)
    desc = build_describing_scene_text(doc)
    assert "wooden fence" in desc
    assert "chestnut coat" in desc
    assert "centered in the foreground" in desc
    assert "wistful mood" not in desc
    assert "rider stepped away" not in desc

    # Verify default dataset card writes cc-by-nc-sa-4.0 (never public apache-2.0)
    jl = tmp_path / "sample.jsonl"
    jl.write_text('{"image_id": 1}\n', encoding="utf-8")
    ds_out = tmp_path / "repo"
    _bank_helped_dataset_to_hf(jl, ds_out, "", 10, 2, 1.0, "lucia_2b_v12")
    readme = (ds_out / "README.md").read_text(encoding="utf-8")
    assert "license: cc-by-nc-sa-4.0" in readme
    assert "license: apache-2.0" not in readme


def test_lucia_eval_audit_box_iou_pose_and_wrong_doc():
    """Verify per-box detector scoring, 17-keypoint pose anatomy sanity, and wrong-doc causal steering."""
    import numpy as np
    from geofractal.model.unified_flow_dit.lucia_eval_audit import (
        box_iou_xyxy,
        evaluate_lucia_scene_and_anatomy,
        normalize_coco_category_name,
        score_detections_against_gt,
        score_person_pose_anatomy,
    )

    assert normalize_coco_category_name("Aeroplane") == "airplane"
    assert abs(box_iou_xyxy((0.0, 0.0, 0.5, 0.5), (0.0, 0.0, 0.5, 0.5)) - 1.0) < 1e-6
    assert abs(box_iou_xyxy((0.0, 0.0, 0.5, 0.5), (0.5, 0.5, 1.0, 1.0))) < 1e-6

    det = score_detections_against_gt(
        det_boxes_norm=[(0.1, 0.1, 0.5, 0.5), (0.6, 0.6, 0.9, 0.9)],
        det_names=["person", "sofa"],
        det_scores=[0.95, 0.85],
        gt_boxes_norm=[(0.1, 0.1, 0.5, 0.5), (0.6, 0.6, 0.9, 0.9)],
        gt_names=["person", "couch"],
    )
    assert det["hits"] == 2.0 and det["iou50_hits"] == 2.0 and det["count_err"] == 0.0

    # Pose sanity: valid person vs faceless person vs overlapping duplicate
    k_valid = np.zeros((1, 17, 3), dtype=np.float32)
    k_valid[0, [0, 1, 2], :] = [[50, 20, 2], [45, 18, 2], [55, 18, 2]]  # face at y~19
    k_valid[0, [5, 6], :] = [[35, 45, 2], [65, 45, 2]]                 # shoulders at y=45
    r_ok = score_person_pose_anatomy([(20, 10, 80, 160)], [0.95], k_valid)
    assert r_ok["n_valid"] == 1.0 and r_ok["has_dup_overlap"] == 0.0

    k_faceless = k_valid.copy()
    k_faceless[0, [0, 1, 2, 3, 4], 2] = 0.0  # missing face keypoints
    r_bad = score_person_pose_anatomy([(20, 10, 80, 160)], [0.95], k_faceless)
    assert r_bad["n_valid"] == 0.0

    r_dup = score_person_pose_anatomy([(20, 10, 80, 160), (25, 12, 82, 158)], [0.95, 0.88], np.concatenate([k_valid, k_valid], axis=0))
    assert r_dup["has_dup_overlap"] == 1.0

    # Mock ClipJudge proving wrong-doc selectivity & pixel L1 tracking
    class _MockJudge:
        def embed_texts(self, texts):
            out = []
            for t in texts:
                if "red" in t:
                    out.append([1.0, 0.0, 0.0, 0.0])
                elif "blue" in t:
                    out.append([0.0, 1.0, 0.0, 0.0])
                else:
                    out.append([0.0, 0.0, 1.0, 0.0])
            return torch.tensor(out, dtype=torch.float32)

        def embed_images(self, imgs_u8):
            r = imgs_u8[:, 0].float().mean(dim=(1, 2))
            b = imgs_u8[:, 2].float().mean(dim=(1, 2))
            z = torch.zeros_like(r)
            return torch.stack([r, b, z, z], dim=-1) + 1e-4

    im_right = torch.zeros((2, 3, 64, 64), dtype=torch.uint8)
    im_right[0, 0] = 250  # red image for prompt 0
    im_right[1, 2] = 250  # blue image for prompt 1
    im_wrong = im_right.roll(shifts=1, dims=0)

    res = evaluate_lucia_scene_and_anatomy(
        {"vis_fused_cfg5": im_right, "vis_wrong_doc_cfg5": im_wrong},
        human_captions=["a red car", "a blue boat"],
        own_scene_captions=["a red car", "a blue boat"],
        wrong_scene_captions=["a blue boat", "a red car"],
        gt_boxes_norm_list=[[(0.1, 0.1, 0.9, 0.9)], [(0.1, 0.1, 0.9, 0.9)]],
        gt_cat_names_list=[["car"], ["boat"]],
        judge=_MockJudge(),
        device=torch.device("cpu"),
        run_detectors=False,
    )
    assert res["vis_fused_cfg5"]["scene_selectivity_margin"] > 90.0
    assert res["vis_wrong_doc_cfg5"]["clip_wrong_doc"] > res["vis_fused_cfg5"]["clip_wrong_doc"]
    assert res["vis_wrong_doc_cfg5"]["pixel_l1_vs_right_doc"] > 100.0


def test_hf_export_example_uses_single_space_uncond_and_dynamic_res():
    """Verify hf_export.py fixes Qwen3.5 empty-string crash and dynamic 512px labels."""
    from geofractal.model.unified_flow_dit.hf_export import _build_real_image_example_script

    script = _build_real_image_example_script(
        "AbstractPhil/test-coco512",
        {
            "vae_id": "black-forest-labs/FLUX.2-klein-4B",
            "text_encoder_id": "Qwen/Qwen3.5-2B",
            "lora_adapter_id": "AbstractPhil/qwen3.5-2b-think-symbolic-image",
            "grid_size": 32,
            "latent_patch_size": 2,
        },
    )
    assert 'encode_prompts([" "] * len(prompts))' in script
    assert 'encode_prompts([""]' not in script
    assert "512x512" in script


def test_combo_pack_audit_markdown_credits_gpt6_luna_and_rows_c_d(tmp_path):
    """Verify eval_c007_combo_pack_audit.py accurately names GPT-6 Luna, renders Tracks A/B/C, and avoids human draft leak."""
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "eval_c007_combo_pack_audit.py"
    src = p.read_text(encoding="utf-8")
    # Ensure pure photo-only combo pack passes [""] * n_ev (never ev_human_caps) and uses full 512px input
    assert 'generate_helper_captions_batch(\n        pil_full, [""] * n_ev' in src
    assert "resize((384, 384)" not in src

    spec = importlib.util.spec_from_file_location("eval_c007_combo_pack_audit", str(p))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    # Verify load_pack_at_prompt_rows parses lucia_alone & pack_medium aligned by image_id
    pp_path = tmp_path / "pack_at_prompt.jsonl"
    pp_path.write_text(
        '{"image_id": 139, "human_caption": "two dogs on a bench", '
        '"lucia_alone": "see: Two dogs rest on a bench.\\nmood: calm", '
        '"pack_medium": "see: Two brown dogs sit on a wooden bench in a sunlit park.\\nlight: warm morning light\\nmood: cheerful"}\n',
        encoding="utf-8",
    )
    loaded = mod.load_pack_at_prompt_rows(pp_path, [139], depth="medium")
    assert loaded is not None
    assert loaded["prompts"] == ["two dogs on a bench"]
    assert "Two brown dogs" in loaded["pack_medium_desc"][0]
    assert "warm morning light" in loaded["pack_medium_desc"][0]
    assert "cheerful" not in loaded["pack_medium_desc"][0]

    md = mod.render_combo_pack_markdown_section(
        audit_rows={
            "human_0bbox": {"clip_alt_human": 23.0, "clip_wrong_doc": 8.0, "box_hit_rate": 0.45, "box_mean_iou": 0.25, "count_mae": 1.2, "crop_clip_mean": 21.0, "pose_valid_rate": 0.85},
            "luna_main_0bbox": {"clip_alt_human": 24.4, "clip_wrong_doc": 8.1, "box_hit_rate": 0.58, "box_mean_iou": 0.34, "count_mae": 0.9, "crop_clip_mean": 22.3, "pose_valid_rate": 0.90},
            "combo_main_0bbox": {"clip_alt_human": 24.1, "clip_wrong_doc": 8.0, "box_hit_rate": 0.55, "box_mean_iou": 0.32, "count_mae": 1.0, "crop_clip_mean": 22.0, "pose_valid_rate": 0.89},
            "lucia_solo_main_0bbox": {"clip_alt_human": 23.2, "clip_wrong_doc": 8.2, "box_hit_rate": 0.49, "box_mean_iou": 0.28, "count_mae": 1.1, "crop_clip_mean": 21.5, "pose_valid_rate": 0.86},
            "combo_wrong_main_0bbox": {"clip_alt_human": 14.0, "clip_wrong_doc": 22.5, "box_hit_rate": 0.12, "box_mean_iou": 0.05, "count_mae": 2.4, "crop_clip_mean": 17.5, "pose_valid_rate": 0.80},
            "luna_teacher_fused": {"clip_alt_human": 24.1, "clip_wrong_doc": 8.1, "pixel_l1_vs_right_doc": 18.2, "box_hit_rate": 0.72, "box_mean_iou": 0.51, "crop_clip_mean": 22.1, "pose_valid_rate": 0.90},
            "combo_chain_fused": {"clip_alt_human": 23.9, "clip_wrong_doc": 8.0, "pixel_l1_vs_right_doc": 0.0, "box_hit_rate": 0.71, "box_mean_iou": 0.50, "crop_clip_mean": 22.0, "pose_valid_rate": 0.89},
            "lucia_solo_fused": {"clip_alt_human": 22.8, "clip_wrong_doc": 8.4, "pixel_l1_vs_right_doc": 21.1, "box_hit_rate": 0.65, "box_mean_iou": 0.45, "crop_clip_mean": 21.4, "pose_valid_rate": 0.84},
            "combo_wrong_doc": {"clip_alt_human": 21.0, "clip_wrong_doc": 14.5, "pixel_l1_vs_right_doc": 34.0, "box_hit_rate": 0.58, "box_mean_iou": 0.41, "crop_clip_mean": 20.5, "pose_valid_rate": 0.80},
        },
        val_mse_rows={"luna_main_0bbox": 0.89, "combo_main_0bbox": 0.90, "luna_teacher_fused": 0.881, "combo_chain_fused": 0.884},
        meta={"n_eval": 256, "vlm_input_px": 512, "combo_well_formed_pct": 98.4, "solo_well_formed_pct": 94.1, "has_fused_grid": True},
        prompt_expansion_rows={
            "prompt_only_0bbox": {"clip_prompt": 24.0, "prompt_obj_recall": 0.71, "prompt_obj_recall_no_person": 0.68, "prompt_count_exact_rate": 0.40, "prompt_count_mae": 0.8, "pose_person_recall": 0.92, "pose_valid_rate": 0.88},
            "prompt_lucia_alone_0bbox": {"clip_prompt": 24.1, "prompt_obj_recall": 0.72, "prompt_obj_recall_no_person": 0.69, "prompt_count_exact_rate": 0.41, "prompt_count_mae": 0.8, "pose_person_recall": 0.92, "pose_valid_rate": 0.89},
            "prompt_pack_medium_0bbox": {"clip_prompt": 24.8, "prompt_obj_recall": 0.78, "prompt_obj_recall_no_person": 0.75, "prompt_count_exact_rate": 0.45, "prompt_count_mae": 0.7, "pose_person_recall": 0.94, "pose_valid_rate": 0.91},
        },
    )
    assert "GPT-6 Luna" in md
    assert "Claude Haiku" in md
    assert "Track A" in md and "combo_main_0bbox" in md and "luna_main_0bbox" in md
    assert "Track B" in md and "combo_chain_fused" in md and "lucia_solo_fused" in md
    assert "Track C" in md and "prompt_pack_medium_0bbox" in md
    assert "c007_combo_pack_vs_solo_vs_luna.png" in md
    assert "c007_combo_pack_fused_gtbox.png" in md
    assert "c007_pack_at_prompt_comparison.png" in md


def test_prompt_expansion_parser_and_per_photo_audit():
    """Verify COCO-80 prompt object/count extraction, box-free prompt scoring, and per-photo arrays."""
    from geofractal.model.unified_flow_dit.lucia_eval_audit import (
        evaluate_lucia_scene_and_anatomy,
        evaluate_prompt_expansion_rows,
        extract_prompt_coco_objects_and_counts,
        score_detections_against_prompt,
    )

    kinds, counts = extract_prompt_coco_objects_and_counts(
        "Two brown dogs sitting next to a hot dog on a wooden table near a bus stop with no cars."
    )
    assert "dog" in kinds and "hot dog" in kinds and "dining table" in kinds
    assert "bus" not in kinds, "bus stop must not match bus"
    assert "car" not in kinds, "negated 'no cars' must be skipped"
    assert (2, "dog") in counts

    sc = score_detections_against_prompt(
        det_names=["dog", "dog", "dining table"],
        det_scores=[0.91, 0.88, 0.75],
        prompt_kinds={"dog", "hot dog", "dining table"},
        prompt_counts=[(2, "dog")],
    )
    assert sc["kind_hits"] == 2.0 and sc["n_kinds"] == 3.0
    assert sc["count_exact"] == 1.0 and sc["count_abs_err"] == 0.0

    class _MockJudge:
        def embed_texts(self, texts):
            out = []
            for t in texts:
                if "red" in t:
                    out.append([1.0, 0.0, 0.0, 0.0])
                elif "blue" in t:
                    out.append([0.0, 1.0, 0.0, 0.0])
                else:
                    out.append([0.0, 0.0, 1.0, 0.0])
            return torch.tensor(out, dtype=torch.float32)

        def embed_images(self, imgs_u8):
            r = imgs_u8[:, 0].float().mean(dim=(1, 2))
            b = imgs_u8[:, 2].float().mean(dim=(1, 2))
            z = torch.zeros_like(r)
            return torch.stack([r, b, z, z], dim=-1) + 1e-4

    im_ok = torch.zeros((2, 3, 64, 64), dtype=torch.uint8)
    im_ok[0, 0] = 250
    im_ok[1, 2] = 250
    res, pp = evaluate_lucia_scene_and_anatomy(
        {"combo_main_0bbox": im_ok},
        human_captions=["a red car", "a blue boat"],
        alt_human_captions=["red sedan on road", "blue ship on water"],
        own_scene_captions=["red sedan on road", "blue ship on water"],
        wrong_scene_captions=["blue ship on water", "red sedan on road"],
        gt_boxes_norm_list=[[(0.1, 0.1, 0.9, 0.9)], [(0.1, 0.1, 0.9, 0.9)]],
        gt_cat_names_list=[["car"], ["boat"]],
        judge=_MockJudge(),
        device=torch.device("cpu"),
        run_detectors=False,
        return_per_photo=True,
    )
    assert res["combo_main_0bbox"]["clip_alt_human"] > 95.0
    assert len(pp["combo_main_0bbox"]["clip_alt_human"]) == 2
    assert len(pp["combo_main_0bbox"]["crop_clip"]) == 2

    pe_res, pe_pp = evaluate_prompt_expansion_rows(
        {"prompt_only_0bbox": im_ok, "prompt_pack_medium_0bbox": im_ok},
        prompts=["a red car", "a blue boat"],
        alt_human_captions=["red sedan", "blue ship"],
        judge=_MockJudge(),
        device=torch.device("cpu"),
        run_detectors=False,
        return_per_photo=True,
    )
    assert pe_res["prompt_pack_medium_0bbox"]["clip_prompt"] > 95.0
    assert len(pe_pp["prompt_pack_medium_0bbox"]["clip_prompt"]) == 2




