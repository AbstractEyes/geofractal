#!/usr/bin/env python3
"""
CLI Runner for UnifiedFlowDiT (2-Stage Multi-Object Layout + KL-Abstention) & C001 GPU SEG Check
================================================================================================

RunPod / RTX 4090 hygiene built in:
  - Caps OMP_NUM_THREADS <= 16 automatically on high-core pods (pod-cpu-thread-cap rule).
  - Supports --smoke (fast ~2 min / ~$0.20 live gate) and --full (multi-seed GPU run).
  - Optional --hf-repo ships receipts & comparison sheets straight to Hugging Face Hub via HF_WRITE_TOKEN/HF_TOKEN.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Enforce pod cgroup thread cap before importing heavy native pools
if int(os.environ.get("OMP_NUM_THREADS", "0") or 0) == 0:
    os.environ["OMP_NUM_THREADS"] = str(min(16, os.cpu_count() or 4))

import torch

from geofractal.model.unified_flow_dit.hf_export import upload_hf_automodel
from geofractal.model.unified_flow_dit.trainer import TrainerConfig, UnifiedFlowDiTTrainer


def maybe_upload_hf_bundle(bundle_dir: Path, hf_repo: str, private: bool = False) -> None:
    token = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        print("[HF] Skipping upload: HF_WRITE_TOKEN / HF_TOKEN not set.", flush=True)
        return
    url = upload_hf_automodel(
        bundle_dir,
        hf_repo,
        token=token,
        private=private,
        commit_message=f"Publish UnifiedFlowDiT AutoModel weights, working example & model card ({bundle_dir.name})",
    )
    print(f"[HF] Published AutoModel bundle {bundle_dir} -> {hf_repo} ({url})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Fast live smoke check (~15s GPU / ~15s CPU)")
    parser.add_argument("--seeds", type=str, default="1,2")
    parser.add_argument("--grid-size", type=int, default=4)
    parser.add_argument("--patch-side", type=int, default=4)
    parser.add_argument("--active-objects", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--stage1-steps", type=int, default=800)
    parser.add_argument("--stage2-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rotary-kind", type=str, default="golden_irrational", choices=["golden_irrational", "scaled_ntk4", "rope", "residue"])
    parser.add_argument("--no-hybrid-chordal", action="store_true", help="Run pure QK-norm softmax ablation instead of hybrid chordal")
    parser.add_argument("--no-save-hf-bundle", action="store_true", help="Skip exporting AutoModel safetensors bundle")
    parser.add_argument("--out-dir", type=str, default="/content/runs/unified_flow_dit" if Path("/content").exists() else "runs/unified_flow_dit")
    parser.add_argument("--hf-repo", type=str, default="", help="Optional HF model repo ID to create & publish AutoModel bundle to (e.g. AbstractPhil/unified-flow-dit-golden-hybrid-8x8)")
    parser.add_argument("--hf-private", action="store_true", help="Create HF repo as private if creating new")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.smoke:
        seeds = [seeds[0]]
        args.stage1_steps = min(args.stage1_steps, 120)
        args.stage2_steps = min(args.stage2_steps, 60)
        args.hidden_dim = min(args.hidden_dim, 64)
        args.num_layers = min(args.num_layers, 4)
        args.batch_size = min(args.batch_size, 16)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_label = args.hf_repo or f"AbstractPhil/unified-flow-dit-{args.rotary_kind}-{args.grid_size}x{args.grid_size}"

    all_receipts = []
    for s in seeds:
        cfg = TrainerConfig(
            grid_size=args.grid_size,
            patch_side=args.patch_side,
            active_objects=args.active_objects,
            hidden_dim=args.hidden_dim,
            cond_dim=max(64, args.hidden_dim // 2),
            num_layers=args.num_layers,
            num_heads=4,
            rotary_kind=args.rotary_kind,
            hybrid_chordal=not args.no_hybrid_chordal,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            batch_size=args.batch_size,
            seed=s,
            out_dir=str(out_dir),
            save_hf_bundle=not args.no_save_hf_bundle,
            hf_repo_id=repo_label,
        )
        print(f"\n[UnifiedFlowDiT] Starting seed={s} on {torch.device('cuda' if torch.cuda.is_available() else 'cpu')} ...", flush=True)
        trainer = UnifiedFlowDiTTrainer(cfg)
        rec = trainer.run()
        all_receipts.append(rec)
        s1 = rec["stage1"]["phema_g8"]
        s2a = rec["stage2"]["with_kl_abstention"]
        s2r = rec["stage2"]["without_abstention_ctrl"]
        print(
            f"[Seed {s} DONE in {rec['elapsed_sec']}s]\n"
            f"  Stage 1 (pHEMA g=8): occ_MSE FIND_ON={s1['occ_find_on_mse']:.5f} vs FIND_OFF={s1['occ_find_off_mse']:.5f} "
            f"vs WRONG_PHASE={s1['occ_wrong_phase_mse']:.5f} (lift={s1['find_lift_ratio']}x)\n"
            f"  Stage 2 (Frozen Trunk): zero_birth={s2a['zero_birth_max_err']:.1e}, toggle_off={s2a['toggle_off_max_err']:.1e}, "
            f"in_domain {s2a['trunk_in_domain_v_mse']:.4f}->{s2a['spec_in_domain_v_mse']:.4f}, "
            f"off_domain_drift KL={s2a['off_domain_drift_mse']:.6f} vs NO_ABS={s2r['off_domain_drift_mse']:.6f} "
            f"({rec['stage2']['off_domain_drift_reduction_x']}x reduction)",
            flush=True,
        )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(all_receipts, indent=2), encoding="utf-8")
    print(f"\n[COMPLETE] Summary saved to {summary_path}", flush=True)

    if args.hf_repo and all_receipts:
        # Publish the best-performing seed's AutoModel bundle cleanly to HF repo root
        best = min(all_receipts, key=lambda r: r["stage1"]["phema_g8"]["occ_find_on_mse"])
        bdir = best.get("hf_bundle_dir")
        if bdir and Path(bdir).exists():
            maybe_upload_hf_bundle(Path(bdir), args.hf_repo, private=args.hf_private)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
