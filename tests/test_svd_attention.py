"""
Unit, mathematical invariant, subcomponent, shoehorn, and smoke tests for
`geofractal.router.components.svd_attention_component` and `svd_attention_bench`.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from geofractal.router.components.embedding_component import (
    DualContentPositionEmbedding,
    LookupEmbedding,
    QuadRotaryEmbedding,
    SinusoidalEmbedding,
    TriFrequencyEmbedding,
)
from geofractal.router.components.svd_attention_bench import (
    _build_rope_variant,
    main as bench_cli_main,
    run_b1_subcomponents_speed_and_gates,
    run_b2_vit_cifar10_shoehorn,
    run_b3_rope_x_svd_crucible,
    run_b4_known_good_system_shoehorns,
    run_svd_attention_queue,
    save_checkpoint_safetensors,
)
from geofractal.router.components.svd_attention_component import (
    SVDAttentionComponent,
    SVDAttentionConfig,
    SVDAttentionMode,
    SVDMultiheadAttentionAdapter,
    create_svd_attention,
    shoehorn_svd_attention,
)
from geofractal.router.components.transformer_component import (
    ActivationType,
    Transformer,
    TransformerConfig,
    TransformerVariant,
)

ALL_MODES = list(SVDAttentionMode)
SVD_MODES = [
    SVDAttentionMode.SPECTRAL_BASIS,
    SVDAttentionMode.POLAR_SPECTRAL,
    SVDAttentionMode.PROCRUSTES_CROSS,
    SVDAttentionMode.HYBRID_SVD_SOFTMAX,
]


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("tuple_output", [True, False])
def test_all_modes_forward_backward_finite(mode: SVDAttentionMode, tuple_output: bool):
    torch.manual_seed(0)
    mod = create_svd_attention(
        f"attn_{mode.value}",
        dim=64,
        num_heads=4,
        mode=mode,
        svd_rank=8,
        block_size=8,
        use_triton=False,
        tuple_output=tuple_output,
    )
    x = torch.randn(2, 24, 64, requires_grad=True)
    res = mod(x)
    if tuple_output:
        assert isinstance(res, tuple) and len(res) == 2
        out, info = res
        assert info is None
    else:
        assert isinstance(res, torch.Tensor)
        out = res

    assert out.shape == (2, 24, 64)
    assert torch.isfinite(out).all()
    (out.pow(2).mean()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for pname, p in mod.named_parameters():
        if not p.requires_grad:
            continue
        if mode == SVDAttentionMode.RANDOM_BASIS_NULL and (pname.startswith("k_proj") or pname.startswith("k_norm")):
            # Failing control intentionally ignores K's spectrum
            assert p.grad is None, f"random_basis_null should not depend on {pname}"
            continue
        assert p.grad is not None, f"Missing grad for {pname} in {mode.value}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {pname} in {mode.value}"

    # Verify return_info=True always returns tuple with metadata dict
    out2, info2 = mod(x.detach(), return_info=True)
    assert out2.shape == (2, 24, 64)
    assert isinstance(info2, dict) and info2["mode"] == mode.value


@pytest.mark.parametrize("mode", SVD_MODES)
def test_degenerate_fp32_singular_values_finite(mode: SVDAttentionMode):
    """Exact repeated singular values (s_i == s_j == 2.0) must NEVER produce NaN gradients."""
    torch.manual_seed(7)
    # Confirm raw torch.linalg.svd DOES fail in fp32 on exact ties (sanity check on test strength)
    A_tie = (torch.eye(8, dtype=torch.float32)[None].repeat(2, 1, 1) * 2.0).requires_grad_(True)
    U_t, _, Vh_t = torch.linalg.svd(A_tie, full_matrices=False)
    ((U_t * torch.randn_like(U_t)).sum() + (Vh_t * torch.randn_like(Vh_t)).sum()).backward()
    assert not torch.isfinite(A_tie.grad).all(), "Expected raw fp32 torch.linalg.svd to hit 1/(s_i^2-s_j^2) NaN"

    # Square (2, 64, 64) orthogonal matrix -> ALL 64 singular values are identically 2.0
    u_orth, _ = torch.linalg.qr(torch.randn(2, 64, 64, dtype=torch.float32))
    x_deg = (u_orth * 2.0).detach().requires_grad_(True)
    mod = create_svd_attention(
        f"deg_{mode.value}", dim=64, num_heads=4, mode=mode, svd_rank=8, block_size=8, use_triton=False
    )
    out, _ = mod(x_deg)
    (out * torch.randn_like(out)).sum().backward()
    assert torch.isfinite(out).all()
    assert torch.isfinite(x_deg.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)


@pytest.mark.parametrize(
    "mode",
    [
        SVDAttentionMode.SOFTMAX_QKNORM,
        SVDAttentionMode.CHORDAL_QKNORM,
        SVDAttentionMode.POLAR_SPECTRAL,
        SVDAttentionMode.SPECTRAL_BASIS,
        SVDAttentionMode.PROCRUSTES_CROSS,
        SVDAttentionMode.HYBRID_SVD_SOFTMAX,
    ],
)
@pytest.mark.parametrize("seq_len,chunk_sz,t_cut", [(16, 32, 11), (72, 24, 35)])
def test_strict_causal_zero_future_gradient_leak(
    mode: SVDAttentionMode, seq_len: int, chunk_sz: int, t_cut: int
):
    """Exact causality: d(out[:, :t_cut+1]) / d(x[:, t_cut+1:]) MUST be identically 0.0."""
    torch.manual_seed(11)
    mod = create_svd_attention(
        f"causal_{mode.value}",
        dim=64,
        num_heads=4,
        mode=mode,
        svd_rank=8,
        block_size=8,
        causal=True,
        causal_chunk_size=chunk_sz,
        use_triton=False,
    )
    mod.eval()
    x = torch.randn(2, seq_len, 64, requires_grad=True)
    out, _ = mod(x)
    out[:, : t_cut + 1, :].sum().backward()
    future_grad_max = float(x.grad[:, t_cut + 1 :, :].abs().max().item())
    assert future_grad_max == 0.0, f"{mode.value} leaked future gradient {future_grad_max}"

    # Verify spectral parameters actually received non-zero gradients on spectral_basis causal
    if mode == SVDAttentionMode.SPECTRAL_BASIS:
        assert mod.mode_gain.grad is not None and mod.mode_gain.grad.abs().max().item() > 0.0


@pytest.mark.parametrize("mode", ALL_MODES)
def test_torch_func_vmap_wide_router_compatibility(mode: SVDAttentionMode):
    """Simulate WideRouter stacked multi-tower execution via `torch.func.vmap`."""
    torch.manual_seed(19)
    mod = create_svd_attention(
        f"vmap_{mode.value}",
        dim=32,
        num_heads=4,
        mode=mode,
        svd_rank=4,
        block_size=8,
        use_triton=True,  # must auto-detect vmap and fall back cleanly!
        tuple_output=False,
    )
    mod.eval()
    # Stack 3 independent inputs to vmap across tower axis
    xs = torch.randn(3, 2, 16, 32)
    out_vmap = torch.func.vmap(mod)(xs)
    assert out_vmap.shape == (3, 2, 16, 32)
    assert torch.isfinite(out_vmap).all()
    # Verify numerical parity with sequential execution
    out_seq = torch.stack([mod(xs[i]) for i in range(3)], dim=0)
    assert torch.allclose(out_vmap, out_seq, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "mode",
    [
        SVDAttentionMode.POLAR_SPECTRAL,
        SVDAttentionMode.PROCRUSTES_CROSS,
        SVDAttentionMode.HYBRID_SVD_SOFTMAX,
    ],
)
def test_zero_init_gate_bit_exact_softmax_parity(mode: SVDAttentionMode):
    """zero_init_gate=True must start bit-exact with QK-norm Softmax baseline."""
    torch.manual_seed(23)
    base = create_svd_attention(
        "base", dim=64, num_heads=4, mode=SVDAttentionMode.SOFTMAX_QKNORM, use_triton=False, tuple_output=False
    )
    gated = create_svd_attention(
        "gated",
        dim=64,
        num_heads=4,
        mode=mode,
        svd_rank=8,
        block_size=8,
        zero_init_gate=True,
        use_triton=False,
        tuple_output=False,
    )
    with torch.no_grad():
        gated.q_proj.weight.copy_(base.q_proj.weight)
        gated.k_proj.weight.copy_(base.k_proj.weight)
        gated.v_proj.weight.copy_(base.v_proj.weight)
        gated.out_proj.weight.copy_(base.out_proj.weight)
        gated.out_proj.bias.copy_(base.out_proj.bias)

    x = torch.randn(2, 24, 64)
    y_base = base(x)
    y_gated = gated(x)
    max_diff = float((y_base - y_gated).abs().max().item())
    assert max_diff < 1e-6, f"Expected exact zero-birth parity for {mode.value}, got diff={max_diff}"


def test_zero_init_out_exact_zero_birth():
    torch.manual_seed(29)
    mod = create_svd_attention(
        "zero_out", dim=64, num_heads=4, mode=SVDAttentionMode.SPECTRAL_BASIS, zero_init_out=True, tuple_output=False
    )
    x = torch.randn(2, 20, 64)
    y = mod(x)
    assert float(y.abs().max().item()) == 0.0


@pytest.mark.parametrize("mode", ALL_MODES)
def test_cross_attention_mismatched_lengths_and_all_masked_safety(mode: SVDAttentionMode):
    torch.manual_seed(31)
    mod = create_svd_attention(
        f"xattn_{mode.value}",
        dim=64,
        context_dim=48,
        num_heads=4,
        mode=mode,
        svd_rank=8,
        block_size=8,
        use_triton=False,
        tuple_output=False,
    )
    q_in = torch.randn(2, 17, 64, requires_grad=True)
    ctx_k = torch.randn(2, 29, 48, requires_grad=True)
    ctx_v = torch.randn(2, 29, 48, requires_grad=True)
    # Batch 0 has valid keys; Batch 1 has ALL keys masked out (NaN trap check!)
    pad_mask = torch.ones((2, 29), dtype=torch.bool)
    pad_mask[0, 20:] = False
    pad_mask[1, :] = False

    out = mod(q_in, mask=pad_mask, context=ctx_k, context_v=ctx_v)
    assert out.shape == (2, 17, 64)
    assert torch.isfinite(out).all()
    out.pow(2).mean().backward()
    assert torch.isfinite(q_in.grad).all()
    if mode == SVDAttentionMode.RANDOM_BASIS_NULL:
        assert ctx_k.grad is None
    else:
        assert ctx_k.grad is not None and torch.isfinite(ctx_k.grad).all()
    assert ctx_v.grad is not None and torch.isfinite(ctx_v.grad).all()


def test_spectral_basis_rms_invariance_across_seq_len():
    """Output RMS should remain order-1 between S=32 and S=256 (no sqrt(S/r) blowup)."""
    torch.manual_seed(37)
    mod = create_svd_attention(
        "rms_check", dim=64, num_heads=4, mode=SVDAttentionMode.SPECTRAL_BASIS, svd_rank=8, tuple_output=False
    )
    mod.eval()
    y32 = mod(torch.randn(4, 32, 64))
    y256 = mod(torch.randn(4, 256, 64))
    r32 = float(y32.pow(2).mean().sqrt().item())
    r256 = float(y256.pow(2).mean().sqrt().item())
    ratio = max(r32, r256) / max(min(r32, r256), 1e-6)
    assert ratio < 1.5, f"Unexpected RMS drift across S=32..256: r32={r32:.4f}, r256={r256:.4f}"


@pytest.mark.parametrize(
    "rope_kind",
    ["none", "rope", "scaled_ntk", "yarn", "partial", "dual", "beatrix", "cantor", "sinusoidal"],
)
def test_all_geofractal_rope_variants_compatible(rope_kind: str):
    torch.manual_seed(41)
    rope = _build_rope_variant(rope_kind, head_dim=16, seq_len=32)
    mod = create_svd_attention(
        f"rope_{rope_kind}", dim=64, num_heads=4, mode=SVDAttentionMode.POLAR_SPECTRAL, block_size=8, tuple_output=False
    )
    x = torch.randn(2, 32, 64, requires_grad=True)
    y = mod(x, rope=rope)
    assert y.shape == (2, 32, 64) and torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("variant", ["prenorm", "postnorm", "parallel", "sandwich"])
def test_shoehorn_geofractal_transformer_variants_and_weight_copy(variant: str):
    torch.manual_seed(43)
    tf = Transformer(
        f"tf_{variant}",
        TransformerConfig(
            dim=64, num_heads=4, depth=2, variant=TransformerVariant(variant), activation=ActivationType.SWIGLU, dropout=0.0
        ),
    )
    w_q0 = tf.blocks[0].attn.q_proj.weight.detach().clone()
    replaced = shoehorn_svd_attention(
        tf, mode=SVDAttentionMode.PROCRUSTES_CROSS, svd_rank=8, block_size=8, copy_weights=True, use_triton=False
    )
    assert len(replaced) == 2
    assert isinstance(tf.blocks[0].attn, SVDAttentionComponent)
    assert torch.equal(tf.blocks[0].attn.q_proj.weight, w_q0)
    x = torch.randn(2, 24, 64, requires_grad=True)
    out, _ = tf(x)
    assert out.shape == (2, 24, 64) and torch.isfinite(out).all()
    out.pow(2).mean().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("batch_first", [True, False])
def test_shoehorn_pytorch_transformer_encoder_and_mha_distinct_kv(batch_first: bool):
    torch.manual_seed(47)
    enc = nn.TransformerEncoder(
        nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, batch_first=batch_first),
        num_layers=2,
    )
    replaced = shoehorn_svd_attention(
        enc, mode=SVDAttentionMode.SPECTRAL_BASIS, svd_rank=8, block_size=8, copy_weights=True, use_triton=False
    )
    assert len(replaced) == 2
    assert isinstance(enc.layers[0].self_attn, SVDMultiheadAttentionAdapter)
    x = torch.randn(2, 20, 64) if batch_first else torch.randn(20, 2, 64)
    x.requires_grad_(True)
    y = enc(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert torch.isfinite(x.grad).all()

    # Also verify distinct (q, k, v) path in SVDMultiheadAttentionAdapter
    adapter = enc.layers[0].self_attn
    q = torch.randn(2, 12, 64) if batch_first else torch.randn(12, 2, 64)
    k = torch.randn(2, 18, 64) if batch_first else torch.randn(18, 2, 64)
    v1 = torch.randn(2, 18, 64) if batch_first else torch.randn(18, 2, 64)
    v2 = v1 + 2.5
    o1, _ = adapter(q, k, v1)
    o2, _ = adapter(q, k, v2)
    assert o1.shape == q.shape
    assert float((o1 - o2).abs().max().item()) > 1e-3, "Adapter ignored distinct value tensor!"


def test_end_to_end_smoke_batteries_and_checkpoint_roundtrip(tmp_path: Path):
    """Run all 4 batteries (B1-B4) in smoke mode via queue + CLI and verify checkpoint roundtrip."""
    q_tasks = [
        {"task_id": "smoke_b1", "type": "b1_subcomponents_speed_and_gates", "params": {"smoke": True, "use_triton": False}},
        {"task_id": "smoke_b2", "type": "b2_vit_cifar10_shoehorn", "params": {"smoke": True, "optimizer_kind": "adamw"}},
        {"task_id": "smoke_b3", "type": "b3_rope_x_svd_crucible", "params": {"smoke": True}},
        {"task_id": "smoke_b4", "type": "b4_known_good_system_shoehorns", "params": {"smoke": True}},
    ]
    q_file = tmp_path / "smoke_queue.json"
    q_file.write_text(json.dumps(q_tasks, indent=2), encoding="utf-8")
    out_dir = tmp_path / "runs"

    rc = bench_cli_main(["--queue", str(q_file), "--output-dir", str(out_dir), "--no-hf"])
    assert rc == 0

    for t in q_tasks:
        rec = json.loads((out_dir / f"{t['task_id']}.json").read_text(encoding="utf-8"))
        assert rec["status"] == "ok", f"Task {t['task_id']} errored: {rec.get('error')}"
        assert rec["output"]["passed"] is True, f"Task {t['task_id']} failed gates!"

    # Verify a saved checkpoint from B2 loads back cleanly
    b2_rec = json.loads((out_dir / "smoke_b2.json").read_text(encoding="utf-8"))
    ckpt = b2_rec["output"]["rows"][0]["checkpoint"]
    assert ckpt is not None and Path(ckpt["weights_path"]).exists() and Path(ckpt["config_path"]).exists()

    # Verify skip_completed skips already-finished tasks cleanly
    skipped = run_svd_attention_queue(str(q_file), output_dir=str(out_dir), hf_sync=None, skip_completed=True)
    assert skipped == []


def test_repo_queue_and_colab_notebook_valid_if_present():
    """Validate production queue JSON and Colab notebook Python syntax when present."""
    repo_root = Path(__file__).resolve().parents[1]
    q_path = repo_root / "tasks" / "svd_attention_queue.json"
    if q_path.exists():
        tasks = json.loads(q_path.read_text(encoding="utf-8"))
        assert isinstance(tasks, list) and len(tasks) >= 4
        seen_ids = set()
        for t in tasks:
            assert "task_id" in t and "type" in t
            assert t["task_id"] not in seen_ids
            seen_ids.add(t["task_id"])

    nb_path = repo_root / "notebooks" / "geofractal_svd_attention_lab.ipynb"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        assert len(code_cells) >= 2
        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            ast.parse(src, filename=f"{nb_path.name}#cell{idx}")
            # Confirm zero Google Drive usage anywhere in notebook
            assert "google.colab import drive" not in src
            assert "drive.mount" not in src
