"""Offline unit tests for C003 real-image pipeline helpers (patchify/unpatchify, CFG Midpoint
sampler, COCO BBox FIND assembly, and real-image HF AutoModel round-trip)."""

from __future__ import annotations

from pathlib import Path

import torch

from geofractal.model.unified_flow_dit.flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig
from geofractal.model.unified_flow_dit.hf_export import export_hf_automodel
from geofractal.model.unified_flow_dit.real_image_pipeline import (
    _assemble_coco_find_batch,
    _extract_coco_category_names,
    patchify_latents,
    unpatchify_latents,
)
from geofractal.model.unified_flow_dit.rotary_find import PhaseKeyBank


def test_extract_coco_category_names_schemas():
    class _CL:
        names = ["person", "bicycle", "car"]

    class _Seq:
        def __init__(self, f):
            self.feature = f

    # datasets 3.x/4.x: objects is dict -> category is Sequence/List(ClassLabel)
    assert _extract_coco_category_names({"objects": {"category": _Seq(_CL())}}) == ["person", "bicycle", "car"]
    # datasets 2.x: objects is Sequence({"category": ClassLabel})
    assert _extract_coco_category_names({"objects": _Seq({"category": _CL()})}) == ["person", "bicycle", "car"]


def test_patchify_unpatchify_exact_roundtrip():
    z = torch.randn(3, 32, 32, 32)
    toks = patchify_latents(z, patch_size=2)
    assert toks.shape == (3, 256, 128)
    z_rec = unpatchify_latents(toks, grid_size=16, channels=32, patch_size=2)
    assert torch.equal(z, z_rec)


def test_cfg_midpoint_and_real_image_automodel_export(tmp_path: Path):
    cfg = UnifiedFlowDiTConfig(
        patch_dim=128,
        hidden_dim=64,
        cond_dim=48,
        num_layers=2,
        num_heads=4,
        find_layers=(1,),
        phase_pairs=8,
    )
    model = UnifiedFlowDiT(cfg).eval()
    # Non-zero patch_out so CFG & FIND signals are live
    with torch.no_grad():
        model.patch_out.weight.normal_(std=0.05)

    B = 2
    noise = torch.randn(B, 256, 128)
    cond = torch.randn(B, 10, 48)
    uncond = torch.zeros(B, 10, 48)
    cmask = torch.ones(B, 10, dtype=torch.bool)

    s1 = model.cfg_sample(noise, 16, 16, steps=3, method="midpoint", cfg_scale=1.0, cond=cond, uncond=uncond, cond_valid_mask=cmask, uncond_valid_mask=cmask, find_enabled=False)
    s3 = model.cfg_sample(noise, 16, 16, steps=3, method="midpoint", cfg_scale=3.0, cond=cond, uncond=uncond, cond_valid_mask=cmask, uncond_valid_mask=cmask, find_enabled=False)
    assert s1.shape == (B, 256, 128)
    assert float((s1 - s3).abs().max()) > 1e-4

    # Test COCO BBox FIND assembly
    bank = PhaseKeyBank(num_keys=16, pairs=8, mode="random", seed=1)
    text_states = torch.randn(4, 6, 48, dtype=torch.float16)
    text_mask = torch.ones(4, 6, dtype=torch.bool)
    cat_embs = torch.randn(5, 48, dtype=torch.float16)
    q_ids = torch.full((4, 256), -1, dtype=torch.int8)
    q_ids[:, :16] = 0
    q_ids[:, 16:32] = 1
    obj_cids = torch.tensor([[0, 2, -1], [1, 3, 4], [2, -1, -1], [0, 1, -1]], dtype=torch.int16)
    fb = _assemble_coco_find_batch(torch.tensor([0, 1]), text_states, text_mask, cat_embs, q_ids, obj_cids, bank, torch.device("cpu"))
    assert fb["cond"].shape == (2, 9, 48)
    assert fb["query_bound_mask"].sum() == 64
    assert fb["key_bound_mask"][0].sum() == 2

    # Test real-image HF AutoModel export + reload + unpatchify_latents parity
    mean = [0.1] * 32
    std = [2.0] * 32
    bundle = export_hf_automodel(
        model,
        tmp_path / "real_bundle",
        grid_size=16,
        patch_side=2,
        repo_id="AbstractPhil/test-real-dit",
        vae_id="black-forest-labs/FLUX.2-klein-4B",
        text_encoder_id="Qwen/Qwen3.5-0.8B",
        lora_adapter_id="AbstractPhil/qwen3.5-0.8b-think-symbolic-image",
        latent_channels=32,
        latent_patch_size=2,
        latent_mean=mean,
        latent_std=std,
        track_name="ffhq256",
    )
    from transformers import AutoModel

    loaded = AutoModel.from_pretrained(str(bundle), trust_remote_code=True).eval()
    s3_hf = loaded.sample_cfg(noise, 16, 16, steps=3, method="midpoint", cfg_scale=3.0, cond=cond, uncond=uncond, cond_valid_mask=cmask, uncond_valid_mask=cmask, find_enabled=False)
    assert float((s3 - s3_hf).abs().max()) == 0.0
    lat = loaded.unpatchify_latents(s3_hf, denormalize=True)
    assert lat.shape == (B, 32, 32, 32)
