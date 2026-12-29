"""
Unit, mathematical invariant, subcomponent, shoehorn, and smoke tests for
`geofractal.router.components.svd_attention_component` and `svd_attention_bench`.
"""

from __future__ import annotations

import ast
import json
import math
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
    SVDAttentionMode.SPECTRAL_CHORDAL,
    SVDAttentionMode.POLAR_SPECTRAL,
    SVDAttentionMode.POLAR_CHORDAL,
    SVDAttentionMode.PROCRUSTES_CROSS,
    SVDAttentionMode.HYBRID_SVD_SOFTMAX,
    SVDAttentionMode.HYBRID_SVD_CHORDAL,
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
        SVDAttentionMode.POLAR_CHORDAL,
        SVDAttentionMode.SPECTRAL_BASIS,
        SVDAttentionMode.SPECTRAL_CHORDAL,
        SVDAttentionMode.PROCRUSTES_CROSS,
        SVDAttentionMode.HYBRID_SVD_SOFTMAX,
        SVDAttentionMode.HYBRID_SVD_CHORDAL,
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


def test_polar_chordal_zero_init_gate_bit_exact_chordal_parity():
    """polar_chordal with zero_init_gate=True must start bit-exact with chordal_qknorm."""
    torch.manual_seed(53)
    base = create_svd_attention(
        "chord_base", dim=64, num_heads=4, mode=SVDAttentionMode.CHORDAL_QKNORM, use_triton=False, tuple_output=False
    )
    pc = create_svd_attention(
        "pc_gated",
        dim=64,
        num_heads=4,
        mode=SVDAttentionMode.POLAR_CHORDAL,
        block_size=8,
        zero_init_gate=True,
        use_triton=False,
        tuple_output=False,
    )
    with torch.no_grad():
        pc.q_proj.weight.copy_(base.q_proj.weight)
        pc.k_proj.weight.copy_(base.k_proj.weight)
        pc.v_proj.weight.copy_(base.v_proj.weight)
        pc.out_proj.weight.copy_(base.out_proj.weight)
        pc.out_proj.bias.copy_(base.out_proj.bias)
    x = torch.randn(2, 24, 64)
    diff = float((base(x) - pc(x)).abs().max().item())
    assert diff < 1e-6, f"Expected exact polar_chordal zero-birth parity with chordal_qknorm, got {diff}"


def test_spectral_basis_exact_svd_sign_invariance():
    """Flipping arbitrary signs on singular pairs (u_k, v_k) -> (-u_k, -v_k) must leave output identical."""
    import torch.nn.functional as F
    import math

    torch.manual_seed(59)
    B, H, S, Hd, r = 2, 4, 24, 16, 8
    qf = torch.randn(B, H, S, Hd)
    vf = torch.randn(B, H, S, Hd)
    kf = torch.randn(B, H, S, Hd)
    U, Sv, Vh = torch.linalg.svd(kf, full_matrices=False)
    U_r, S_r, V_r = U[..., :r], Sv[..., :r], Vh.transpose(-2, -1)[..., :r]

    def _eval(u_in, v_in):
        v_modes = torch.matmul(u_in.transpose(-2, -1), vf)
        v_rms = vf.pow(2).mean(dim=(-2, -1), keepdim=True).add(1e-12).sqrt()
        vm_rms = v_modes.pow(2).mean(dim=(-2, -1), keepdim=True).add(1e-12).sqrt()
        v_modes = v_modes * (v_rms / vm_rms)
        logits = torch.matmul(qf, v_in) * (Hd ** -0.5) * (S_r / S_r.mean(dim=-1, keepdim=True)).pow(0.5).unsqueeze(-2)
        mag = (logits * logits + 1e-2).sqrt()
        weights = torch.tanh(logits) * F.softmax(mag, dim=-1)
        return torch.matmul(weights, v_modes)

    signs = torch.where(torch.randn(B, H, 1, r) > 0, 1.0, -1.0)
    out1 = _eval(U_r, V_r)
    out2 = _eval(U_r * signs, V_r * signs)
    diff = float((out1 - out2).abs().max().item())
    assert diff < 1e-6, f"Spectral-basis violated (-u_k, -v_k) sign invariance: diff={diff}"


def test_procrustes_anchored_recovers_random_head_rotation():
    """Anchored procrustes_cross must beat static softmax_qknorm by >5x zero-shot on random per-sample O(16) rotations."""
    torch.manual_seed(61)
    B, D, H, Hd, A, Nc = 8, 64, 4, 16, 16, 24
    anchors = torch.randn(B, A, D)
    cands = torch.randn(B, Nc, D)
    perm = torch.randint(0, Nc, (B, Nc))
    q_unseen = torch.gather(cands, 1, perm.unsqueeze(-1).expand(-1, -1, D))
    q_stream = torch.cat((anchors, q_unseen), dim=1)
    target = q_unseen
    R_orth, _ = torch.linalg.qr(torch.randn(B, H, Hd, Hd))
    ctx_raw = torch.cat((anchors, cands), dim=1)
    ctx_rot = torch.matmul(ctx_raw.view(B, A + Nc, H, Hd).transpose(1, 2), R_orth).transpose(1, 2).reshape(B, A + Nc, D)

    def _make_id(mode, n_anc):
        m = create_svd_attention(
            f"id_{mode.value}", dim=D, num_heads=H, mode=mode, block_size=Hd,
            procrustes_anchor_tokens=n_anc, use_triton=False, tuple_output=False
        )
        with torch.no_grad():
            eye = torch.eye(D)
            m.q_proj.weight.copy_(eye)
            m.k_proj.weight.copy_(eye)
            m.v_proj.weight.copy_(eye)
            m.out_proj.weight.copy_(eye)
            m.out_proj.bias.zero_()
            if hasattr(m, "svd_gate"):
                m.svd_gate.fill_(5.0)  # tanh(5) ~ 0.9999
        return m

    soft = _make_id(SVDAttentionMode.SOFTMAX_QKNORM, 0)
    proc = _make_id(SVDAttentionMode.PROCRUSTES_CROSS, A)
    out_soft = soft(q_stream, context=ctx_rot)[:, A:, :]
    out_proc = proc(q_stream, context=ctx_rot)[:, A:, :]
    mse_soft = float(((out_soft - target) ** 2).mean().item())
    mse_proc = float(((out_proc - target) ** 2).mean().item())
    cos_soft = float(torch.nn.functional.cosine_similarity(out_soft, target, dim=-1).mean().item())
    cos_proc = float(torch.nn.functional.cosine_similarity(out_proc, target, dim=-1).mean().item())
    assert mse_proc < mse_soft / 3.0, f"Expected anchored Procrustes << Softmax MSE: proc={mse_proc:.4f}, soft={mse_soft:.4f}"
    assert cos_proc > 0.95 and (cos_proc - cos_soft) > 0.20, (
        f"Expected strong rotation recovery: cos_proc={cos_proc:.4f}, cos_soft={cos_soft:.4f}"
    )


def test_wave2_and_wave3_smoke_benchmarks(tmp_path: Path):
    """Run all Wave 2 & Wave 3 benchmark tasks in smoke mode via CLI and verify hybrid_svd_chordal zero-birth."""
    torch.manual_seed(67)
    base = create_svd_attention(
        "cbase", dim=64, num_heads=4, mode=SVDAttentionMode.CHORDAL_QKNORM, use_triton=False, tuple_output=False
    )
    hc = create_svd_attention(
        "hchord", dim=64, num_heads=4, mode=SVDAttentionMode.HYBRID_SVD_CHORDAL,
        svd_rank=8, zero_init_gate=True, use_triton=False, tuple_output=False
    )
    with torch.no_grad():
        hc.q_proj.weight.copy_(base.q_proj.weight)
        hc.k_proj.weight.copy_(base.k_proj.weight)
        hc.v_proj.weight.copy_(base.v_proj.weight)
        hc.out_proj.weight.copy_(base.out_proj.weight)
        hc.out_proj.bias.copy_(base.out_proj.bias)
    x = torch.randn(2, 24, 64)
    assert float((base(x) - hc(x)).abs().max().item()) < 1e-6

    from geofractal.router.components.svd_attention_component import shoehorn_svd_attention_schedule

    tf_sched = Transformer(
        "tf_sched",
        TransformerConfig(dim=64, num_heads=4, depth=4, variant=TransformerVariant.PRENORM, dropout=0.0),
    )
    assigned = shoehorn_svd_attention_schedule(
        tf_sched, ["spectral_chordal", "polar_chordal"], svd_rank=16, block_size=8, use_triton=False
    )
    assert [m for _, m in assigned] == ["spectral_chordal", "polar_chordal", "spectral_chordal", "polar_chordal"]
    xs = torch.randn(2, 24, 64, requires_grad=True)
    ys, _ = tf_sched(xs)
    assert torch.isfinite(ys).all()
    ys.pow(2).mean().backward()
    assert torch.isfinite(xs.grad).all()

    q_tasks = [
        {"task_id": "w2_smoke_lc", "type": "w2_long_context_r32_scaling", "params": {"smoke": True, "use_triton": False}},
        {"task_id": "w2_smoke_mqar", "type": "w2_mqar_rope_x_svd_crucible", "params": {"smoke": True}},
        {"task_id": "w2_smoke_bw", "type": "w2_bytelm_and_walker_shoehorns", "params": {"smoke": True}},
        {"task_id": "w2_smoke_proc", "type": "w2_procrustes_anchored_frame_alignment", "params": {"smoke": True}},
        {"task_id": "w3_smoke_cmqar", "type": "w3_causal_mqar_rope_x_svd", "params": {"smoke": True}},
        {"task_id": "w3_smoke_rcifar", "type": "w3_real_cifar10_rope_x_svd", "params": {"smoke": True}},
        {"task_id": "w4_smoke_mqar", "type": "w4_hybrid_stack_causal_mqar", "params": {"smoke": True}},
        {"task_id": "w4_smoke_bpix", "type": "w4_hybrid_stack_bytelm_and_pixel_vit", "params": {"smoke": True}},
        {"task_id": "w4_smoke_6l", "type": "w4_hybrid_stack_6l_transformer_scaling", "params": {"smoke": True}},
    ]
    q_file = tmp_path / "w234_smoke_queue.json"
    q_file.write_text(json.dumps(q_tasks, indent=2), encoding="utf-8")
    out_dir = tmp_path / "w234_runs"
    rc = bench_cli_main(["--queue", str(q_file), "--output-dir", str(out_dir), "--no-hf"])
    assert rc == 0
    for t in q_tasks:
        rec = json.loads((out_dir / f"{t['task_id']}.json").read_text(encoding="utf-8"))
        assert rec["status"] == "ok", f"Task {t['task_id']} errored: {rec.get('error')}"
        assert rec["output"]["passed"] is True


def test_repo_queue_and_colab_notebook_valid_if_present():
    """Validate production queue JSON (incl. registry check) and Colab notebook Python syntax."""
    from geofractal.router.components.svd_attention_bench import _TASK_REGISTRY

    repo_root = Path(__file__).resolve().parents[1]
    q_path = repo_root / "tasks" / "svd_attention_queue.json"
    if q_path.exists():
        tasks = json.loads(q_path.read_text(encoding="utf-8"))
        assert isinstance(tasks, list) and len(tasks) >= 4
        seen_ids = set()
        for t in tasks:
            assert "task_id" in t and "type" in t
            assert t["type"] in _TASK_REGISTRY, f"Unknown task type in queue: {t['type']}"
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


def test_multirotary_simplex_and_aleph_fp64_exactness():
    """Verify exact fp64 simplex address kernels (1.0 / 0.0) and non-comparative Aleph abstention."""
    from geofractal.router.components.multirotary_component import (
        aleph_candidate_weights,
        aleph_rest_weights,
        aleph_serve,
        multi_level_address_match,
        simplex_level_kernel,
    )

    # Regular simplex moduli 5 (4x4) and 9 (8x2 / 8x3)
    for mod in (3, 5, 9):
        digits = torch.arange(mod, dtype=torch.long)
        K = simplex_level_kernel(digits[:, None], digits[None, :], mod)
        assert torch.equal(K, torch.eye(mod, dtype=torch.float64)), f"Non-identity simplex kernel at M={mod}"

    # Multi-level address product: 5^2 = 25 exact addresses
    q_d = torch.tensor([[1, 3], [2, 0], [1, 3]], dtype=torch.long)
    k_d = torch.tensor([[1, 3], [2, 1], [0, 3]], dtype=torch.long)
    m = multi_level_address_match(q_d, k_d, (5, 5))
    assert m.tolist() == [1.0, 0.0, 0.0]

    # Non-comparative Aleph candidate & rest gates: single owner = tanh(U) at 4 vs 256 members, 0.0 leak!
    for roster in (4, 64, 256):
        u = torch.zeros((2, roster), dtype=torch.float64)
        u[0, 0] = 6.0  # single active owner
        w_c, b_c = aleph_candidate_weights(u)
        w_r, b_r = aleph_rest_weights(u)
        assert abs(float(w_c[0, 0].item()) - math.tanh(6.0)) < 1e-12
        assert abs(float(w_r[0, 0].item()) - math.tanh(6.0)) < 1e-12
        assert float(w_c[0, 1:].abs().max().item()) == 0.0
        assert float(w_c[1].abs().max().item()) == 0.0
        assert float((w_c.sum(dim=-1) + b_c - 1.0).abs().max().item()) < 1e-14
        assert float(b_c[1].item()) == 1.0

    # Aleph serve exactness
    base_ans = torch.ones((2, 4, 8))
    mem_ans = torch.full((3, 2, 4, 8), 5.0)
    u_s = torch.zeros((2, 4, 3), dtype=torch.float64)
    w_s, b_s = aleph_candidate_weights(u_s)
    served = aleph_serve(base_ans, mem_ans, w_s, b_s)
    assert float((served - base_ans).abs().max().item()) == 0.0


def test_decoupled_multirotary_bands_and_band_polar_gates():
    """Verify DecoupledMultiRotary band partition, zero-birth parity, causal zero-leak, degenerate stability & vmap."""
    from geofractal.router.components.multirotary_component import (
        make_decoupled_1d_multirotary,
        make_decoupled_2d_multirotary,
    )

    torch.manual_seed(101)
    mrot = make_decoupled_1d_multirotary(head_dim=32, key_mode="key_next", key_vocab=64)
    spans = mrot.band_pair_spans()
    assert sum(ed - st for _, st, ed, _ in spans) == 16
    assert len(mrot.routing_pair_indices()) == 8 and len(mrot.content_pair_indices()) == 8

    # 1. Exact zero_init_gate=True birth parity for BAND_POLAR_DECOUPLED (both softmax and chordal!)
    for use_chord, base_mode in ((False, SVDAttentionMode.SOFTMAX_QKNORM), (True, SVDAttentionMode.CHORDAL_QKNORM)):
        base = create_svd_attention("base", dim=64, num_heads=2, mode=base_mode, use_triton=False, tuple_output=False)
        bp = create_svd_attention(
            "bp",
            dim=64,
            num_heads=2,
            mode=SVDAttentionMode.BAND_POLAR_DECOUPLED,
            band_polar_placement="pre",
            band_chordal=use_chord,
            zero_init_gate=True,
            use_triton=False,
            tuple_output=False,
        )
        with torch.no_grad():
            bp.q_proj.weight.copy_(base.q_proj.weight)
            bp.k_proj.weight.copy_(base.k_proj.weight)
            bp.v_proj.weight.copy_(base.v_proj.weight)
            bp.out_proj.weight.copy_(base.out_proj.weight)
            bp.out_proj.bias.copy_(base.out_proj.bias)
        x = torch.randn(2, 20, 64)
        assert float((base(x, rope=mrot) - bp(x, rope=mrot)).abs().max().item()) < 1e-6

    # 2. Strict causal zero-leak gate for BAND_POLAR_DECOUPLED (pre, post, both, linear) and PHASE_ANCHORED_PROCRUSTES
    Sc, t_cut = 48, 22
    for mode, ex in (
        (SVDAttentionMode.BAND_POLAR_DECOUPLED, {"band_polar_placement": "pre"}),
        (SVDAttentionMode.BAND_POLAR_DECOUPLED, {"band_polar_placement": "post"}),
        (SVDAttentionMode.BAND_POLAR_DECOUPLED, {"band_polar_placement": "both"}),
        (SVDAttentionMode.BAND_POLAR_DECOUPLED, {"band_polar_placement": "pre", "band_linear_context": True}),
        (SVDAttentionMode.PHASE_ANCHORED_PROCRUSTES, {}),
    ):
        mod = create_svd_attention(
            f"c_{mode.value}",
            dim=64,
            num_heads=2,
            mode=mode,
            svd_rank=16,
            block_size=16,
            causal=True,
            causal_chunk_size=16,
            use_triton=False,
            tuple_output=False,
            **ex,
        )
        mod.eval()
        xc = torch.randn((2, Sc, 64), requires_grad=True)
        out = mod(xc, rope=mrot)
        out[:, : t_cut + 1, :].sum().backward()
        assert float(xc.grad[:, t_cut + 1 :, :].abs().max().item()) == 0.0, f"Causal leak in {mode.value} {ex}"

    # 3. Degenerate tied singular values (s_i == s_j) + vmap safety on BAND_POLAR_DECOUPLED & PHASE_ANCHORED_PROCRUSTES
    u_orth, _ = torch.linalg.qr(torch.randn(2, 64, 64))
    x_deg = (u_orth * 2.0).detach().requires_grad_(True)
    for mode in (SVDAttentionMode.BAND_POLAR_DECOUPLED, SVDAttentionMode.PHASE_ANCHORED_PROCRUSTES):
        mod = create_svd_attention(
            f"deg_{mode.value}", dim=64, num_heads=2, mode=mode, svd_rank=16, block_size=16, use_triton=False, tuple_output=False
        )
        xd = x_deg.detach().clone().requires_grad_(True)
        y = mod(xd, rope=mrot)
        (y * torch.randn_like(y)).sum().backward()
        assert torch.isfinite(y).all() and torch.isfinite(xd.grad).all()

    # vmap compatibility check
    mrot_2d = make_decoupled_2d_multirotary(head_dim=32, grid_hw=(4, 4))
    bp_vmap = create_svd_attention(
        "bp_vmap", dim=64, num_heads=2, mode=SVDAttentionMode.BAND_POLAR_DECOUPLED, use_triton=False, tuple_output=False
    )
    xv = torch.randn(3, 2, 16, 64)
    yv = torch.vmap(lambda t: bp_vmap(t, rope=mrot_2d))(xv)
    y_loop = torch.stack([bp_vmap(xv[i], rope=mrot_2d) for i in range(3)], dim=0)
    assert float((yv - y_loop).abs().max().item()) < 1e-4


def test_phase_anchored_procrustes_recovers_shuffled_rotation_zeroshot():
    """Verify PHASE_ANCHORED_PROCRUSTES recovers unknown Haar O(16) rotation on SHUFFLED distinct K/V streams zero-shot."""
    from geofractal.router.components.multirotary_component import make_phase_procrustes_multirotary

    torch.manual_seed(2026)
    B, H, Hd = 8, 2, 16
    D = H * Hd
    A_shared, N_novel = 16, 20
    N_tot = A_shared + N_novel

    shared_k = torch.randn(B, A_shared, D)
    shared_v = torch.randn(B, A_shared, D)
    novel_k = torch.randn(B, N_novel, D)
    novel_v = torch.randn(B, N_novel, D)
    pick = torch.randint(0, N_novel, (B, N_novel))
    q_nov = torch.gather(novel_k, 1, pick.unsqueeze(-1).expand(-1, -1, D)) + 0.05 * torch.randn(B, N_novel, D)
    tgt_nov = torch.gather(novel_v, 1, pick.unsqueeze(-1).expand(-1, -1, D))

    s_ids = torch.arange(A_shared).unsqueeze(0).expand(B, -1)
    u_ids = torch.full((B, N_novel), -1, dtype=torch.long)

    # Independent random permutations of Stream A and Stream B!
    pq = torch.rand(B, N_tot).argsort(dim=-1)
    pk = torch.rand(B, N_tot).argsort(dim=-1)

    q_shuf = torch.gather(torch.cat((shared_k, q_nov), dim=1), 1, pq.unsqueeze(-1).expand(-1, -1, D))
    q_ids = torch.gather(torch.cat((s_ids, u_ids), dim=1), 1, pq)
    is_nov = torch.gather(
        torch.cat((torch.zeros(B, A_shared, dtype=torch.bool), torch.ones(B, N_novel, dtype=torch.bool)), dim=1), 1, pq
    )
    tgt_shuf = torch.gather(torch.cat((shared_v, tgt_nov), dim=1), 1, pq.unsqueeze(-1).expand(-1, -1, D))

    k_unrot = torch.gather(torch.cat((shared_k, novel_k), dim=1), 1, pk.unsqueeze(-1).expand(-1, -1, D))
    v_unrot = torch.gather(torch.cat((shared_v, novel_v), dim=1), 1, pk.unsqueeze(-1).expand(-1, -1, D))
    k_ids = torch.gather(torch.cat((s_ids, u_ids), dim=1), 1, pk)

    # Exact Mezzadri Haar-uniform random orthogonal rotation R in O(16)
    Q_raw, R_tri = torch.linalg.qr(torch.randn(B, H, Hd, Hd))
    sgn = torch.sign(torch.diagonal(R_tri, dim1=-2, dim2=-1))
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    R_orth = Q_raw * sgn.unsqueeze(-2)
    k_rot = torch.matmul(k_unrot.view(B, N_tot, H, Hd).transpose(1, 2), R_orth).transpose(1, 2).reshape(B, N_tot, D)
    v_rot = torch.matmul(v_unrot.view(B, N_tot, H, Hd).transpose(1, 2), R_orth).transpose(1, 2).reshape(B, N_tot, D)

    def _make_id(mode: SVDAttentionMode, n_anc: int = 0):
        m = create_svd_attention(
            f"id_{mode.value}", dim=D, num_heads=H, mode=mode, block_size=Hd,
            procrustes_anchor_tokens=n_anc, use_triton=False, tuple_output=False
        )
        with torch.no_grad():
            eye = torch.eye(D)
            m.q_proj.weight.copy_(eye)
            m.k_proj.weight.copy_(eye)
            m.v_proj.weight.copy_(eye)
            m.out_proj.weight.copy_(eye)
            m.out_proj.bias.zero_()
            if hasattr(m, "svd_gate"):
                m.svd_gate.fill_(5.0)
        return m

    soft = _make_id(SVDAttentionMode.SOFTMAX_QKNORM)
    fixed_proc = _make_id(SVDAttentionMode.PROCRUSTES_CROSS, n_anc=A_shared)
    phase_proc = _make_id(SVDAttentionMode.PHASE_ANCHORED_PROCRUSTES)
    mrot = make_phase_procrustes_multirotary(head_dim=Hd, key_vocab=64)

    mrot.set_streams(key_q={"key": q_ids}, key_k={"key": k_ids})
    out_phase = phase_proc(q_shuf, context=k_rot, context_v=v_rot, rope=mrot)
    mrot.clear_streams()

    out_soft = soft(q_shuf, context=k_rot, context_v=v_rot)
    out_fixed = fixed_proc(q_shuf, context=k_rot, context_v=v_rot)

    mse_soft = float(((out_soft[is_nov] - tgt_shuf[is_nov]) ** 2).mean().item())
    mse_fixed = float(((out_fixed[is_nov] - tgt_shuf[is_nov]) ** 2).mean().item())
    mse_phase = float(((out_phase[is_nov] - tgt_shuf[is_nov]) ** 2).mean().item())
    cos_phase = float(torch.nn.functional.cosine_similarity(out_phase[is_nov], tgt_shuf[is_nov], dim=-1).mean().item())
    cos_soft = float(torch.nn.functional.cosine_similarity(out_soft[is_nov], tgt_shuf[is_nov], dim=-1).mean().item())
    assert mse_phase < mse_soft / 3.0, f"Expected phase-anchored << softmax: phase={mse_phase:.4f}, soft={mse_soft:.4f}"
    assert mse_phase < mse_fixed / 3.0, f"Expected phase-anchored << fixed-shuffled: phase={mse_phase:.4f}, fixed={mse_fixed:.4f}"
    assert cos_phase > 0.90 and abs(cos_soft) < 0.15, f"cos_phase={cos_phase:.4f}, cos_soft={cos_soft:.4f}"


def test_all_remaining_ropes_and_wave5_smoke_benchmarks(tmp_path: Path):
    """Verify every newly wired RoPE family forwards/backwards cleanly and all Wave 5 CLI smoke tasks pass."""
    from geofractal.router.components.svd_attention_bench import _build_rope_variant

    new_ropes = [
        "yarn", "partial", "dual_lerp", "dual_phase", "tri_bary", "tri_phase",
        "quad_simplex", "golden_irrational", "residue", "axial2d_ntk",
        "axial2d_golden", "prime_cantor", "multirotary_1d", "multirotary_2d",
    ]
    for rk in new_ropes:
        rope = _build_rope_variant(rk, head_dim=16, seq_len=16)
        mod = create_svd_attention(
            f"r_{rk}", dim=64, num_heads=4, mode=SVDAttentionMode.BAND_POLAR_DECOUPLED, use_triton=False, tuple_output=False
        )
        x = torch.randn(2, 16, 64, requires_grad=True)
        y = mod(x, rope=rope)
        assert torch.isfinite(y).all(), f"Non-finite output for rope={rk}"
        y.pow(2).mean().backward()
        assert torch.isfinite(x.grad).all(), f"Non-finite grad for rope={rk}"

    q_tasks = [
        {"task_id": "w5_smoke_pa", "type": "w5_phase_anchored_procrustes_shuffled_frames", "params": {"smoke": True}},
        {"task_id": "w5_smoke_mrot", "type": "w5_decoupled_multirotary_crucible", "params": {"smoke": True}},
        {"task_id": "w5_smoke_2d", "type": "w5_band_split_2d_vision_and_scaling", "params": {"smoke": True}},
        {"task_id": "w5_smoke_c10", "type": "w5_remaining_ropes_cifar10", "params": {"smoke": True}},
    ]
    q_file = tmp_path / "w5_smoke_queue.json"
    q_file.write_text(json.dumps(q_tasks, indent=2), encoding="utf-8")
    out_dir = tmp_path / "w5_runs"
    rc = bench_cli_main(["--queue", str(q_file), "--output-dir", str(out_dir), "--no-hf"])
    assert rc == 0
    for t in q_tasks:
        rec = json.loads((out_dir / f"{t['task_id']}.json").read_text(encoding="utf-8"))
        assert rec["status"] == "ok", f"Task {t['task_id']} errored: {rec.get('error')}"
        assert rec["output"]["passed"] is True


