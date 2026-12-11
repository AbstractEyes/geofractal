"""End-to-end smoke test for the 2-stage UnifiedFlowDiTTrainer (Stage 1 multi-object layout +
failing controls FIND_OFF / WRONG_PHASE + Stage 2 frozen-trunk KL-abstention specialist)."""

from __future__ import annotations

from pathlib import Path

from geofractal.model.unified_flow_dit.trainer import TrainerConfig, UnifiedFlowDiTTrainer


def test_unified_flow_dit_trainer_end_to_end_smoke(tmp_path: Path):
    cfg = TrainerConfig(
        grid_size=2,          # 2x2 = 4 spatial cells (fast on CPU)
        patch_side=2,         # 2x2 RGB patches -> patch_dim=12
        hidden_dim=48,
        cond_dim=32,
        num_layers=2,
        num_heads=4,
        rotary_kind="golden_irrational",
        hybrid_chordal=True,
        phase_pairs=8,
        active_objects=2,
        stage1_steps=70,
        stage2_steps=50,
        batch_size=16,
        lr=6e-3,
        specialist_lr=6e-3,
        lambda_abs=4.0,
        eval_batches=2,
        euler_steps=10,
        seed=1,
        out_dir=str(tmp_path / "smoke_run"),
    )
    trainer = UnifiedFlowDiTTrainer(cfg)
    receipt = trainer.run()

    s1 = receipt["stage1"]["phema_g8"]
    s2_abs = receipt["stage2"]["with_kl_abstention"]
    s2_raw = receipt["stage2"]["without_abstention_ctrl"]

    # Stage 1: Unit-Carrier FIND must beat BOTH failing controls (FIND_OFF & WRONG_PHASE)!
    assert s1["occ_find_on_mse"] < s1["occ_find_off_mse"] * 0.75, f"FIND_ON did not beat FIND_OFF: {s1}"
    assert s1["occ_find_on_mse"] < s1["occ_wrong_phase_mse"] * 0.75, f"FIND_ON did not beat WRONG_PHASE: {s1}"

    # Stage 2: Exact 0.0 zero-birth, exact 0.0 toggle, in-domain improvement, and KL abstention drift cut!
    assert s2_abs["zero_birth_max_err"] == 0.0
    assert s2_abs["toggle_off_max_err"] == 0.0
    assert s2_abs["spec_in_domain_v_mse"] < s2_abs["trunk_in_domain_v_mse"] * 0.75
    assert s2_abs["off_domain_drift_mse"] < s2_raw["off_domain_drift_mse"] * 0.6
    assert (tmp_path / "smoke_run" / "receipt_seed1.json").exists()

    # HF AutoModel bundle check (safetensors, config, AutoModel wrapper, Model Card, working example)
    bundle_dir = Path(receipt["hf_bundle_dir"])
    for fname in (
        "config.json",
        "model.safetensors",
        "configuration_unified_flow_dit.py",
        "modeling_unified_flow_dit.py",
        "example_inference.py",
        "README.md",
    ):
        assert (bundle_dir / fname).exists(), f"Missing HF AutoModel artifact: {fname}"

    try:
        import torch
        from transformers import AutoModel
    except ImportError:
        return

    loaded = AutoModel.from_pretrained(str(bundle_dir), trust_remote_code=True).to(trainer.device).eval()
    g = torch.Generator().manual_seed(777)
    bt = trainer.data.sample_batch(2, cfg.active_objects, "base", g, trainer.device)
    t = torch.full((2,), 0.5, device=trainer.device)
    with torch.no_grad():
        v_orig, _ = trainer.model(
            bt["x0"], t, cfg.grid_size, cfg.grid_size,
            cond=bt["cond"], query_phases=bt["query_phases"], key_phases=bt["key_phases"],
            active_specialists=["specialist_kl_abstain"],
        )
        v_hf = loaded(
            bt["x0"], t, cfg.grid_size, cfg.grid_size,
            cond=bt["cond"], query_phases=bt["query_phases"], key_phases=bt["key_phases"],
            active_specialists=["specialist_kl_abstain"],
        ).velocity
        assert float((v_orig - v_hf).abs().max()) == 0.0

        v_trunk = loaded(
            bt["x0"], t, cfg.grid_size, cfg.grid_size,
            cond=bt["cond"], query_phases=bt["query_phases"], key_phases=bt["key_phases"],
            active_specialists=[],
        ).velocity
        loaded.set_specialist_scale("specialist_kl_abstain", 0.0)
        v_skip = loaded(
            bt["x0"], t, cfg.grid_size, cfg.grid_size,
            cond=bt["cond"], query_phases=bt["query_phases"], key_phases=bt["key_phases"],
            active_specialists=["specialist_kl_abstain"],
        ).velocity
        assert float((v_trunk - v_skip).abs().max()) == 0.0
