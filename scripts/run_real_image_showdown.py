#!/usr/bin/env python3
"""
CLI Runner for C003 Real-Image Flagship Showdown (`UnifiedFlowDiT` + `FLUX.2` VAE)
==================================================================================

Runs Track 1 (`ffhq256`) or Track 2 (`coco256` with BBox Unit-Carrier Rotary FIND) across
matched-size text encoder pairs:
  - 0.8B Tier (d=1024, L=24): `lucia_08b_v12` vs `flan_t5_large`
  - 2B Tier   (d=2048, L=24): `lucia_2b_v12`  vs `flan_t5_xl`

Supports `--smoke` (fast live gate), caching latents & text once per track, Stage-2
frozen-trunk zero-born E10 specialist, FID/KID/CLIP/Grounding eval, and direct HF Hub
`AutoModel` publishing (`--publish-hf`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

if int(os.environ.get("OMP_NUM_THREADS", "0") or 0) == 0:
    os.environ["OMP_NUM_THREADS"] = str(min(16, os.cpu_count() or 4))

import torch

from geofractal.model.unified_flow_dit.hf_export import upload_hf_automodel
from geofractal.model.unified_flow_dit.real_image_pipeline import (
    ENCODER_SPECS,
    RealImageShowdownConfig,
    build_coco256_latent_cache,
    build_ffhq256_latent_cache,
    build_text_cache,
    run_real_image_arm,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=str, default="ffhq256", choices=["ffhq256", "coco256"])
    parser.add_argument("--encoders", type=str, default="lucia_08b_v12,flan_t5_large")
    parser.add_argument("--smoke", action="store_true", help="Fast live GPU gate (~256 images, 150 steps)")
    parser.add_argument("--n-train", type=int, default=12000)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--stage2-steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--ode-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-stage2", action="store_true")
    parser.add_argument("--cache-dir", type=str, default="/content/cache/c003" if Path("/content").exists() else "cache/c003")
    parser.add_argument("--out-dir", type=str, default="/content/runs/c003" if Path("/content").exists() else "runs/c003")
    parser.add_argument("--publish-hf", action="store_true", help="Create & upload AutoModel repo for each arm via HF_WRITE_TOKEN/HF_TOKEN")
    parser.add_argument("--hf-prefix", type=str, default="AbstractPhil/unified-flow-dit")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoders = [e.strip() for e in args.encoders.split(",") if e.strip()]
    for e in encoders:
        if e not in ENCODER_SPECS:
            raise ValueError(f"Unknown encoder {e!r}; valid: {list(ENCODER_SPECS)}")

    if args.smoke:
        args.n_train = min(args.n_train, 256)
        args.n_val = min(args.n_val, 32)
        args.steps = min(args.steps, 120)
        args.stage2_steps = min(args.stage2_steps, 40)
        args.batch_size = min(args.batch_size, 32)
        args.eval_samples = min(args.eval_samples, 32)
        args.ode_steps = min(args.ode_steps, 10)

    cache_dir = Path(args.cache_dir) / (f"{args.track}_smoke" if args.smoke else args.track)
    out_dir = Path(args.out_dir) / (f"{args.track}_smoke" if args.smoke else args.track)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build/reuse FLUX.2-klein-4B VAE latent cache ONCE for all encoders on this track
    if args.track == "ffhq256":
        lat_path = build_ffhq256_latent_cache(cache_dir, n_train=args.n_train, n_val=args.n_val, device=device)
    else:
        lat_path = build_coco256_latent_cache(cache_dir, n_train=args.n_train, n_val=args.n_val, device=device)
    lat_data = torch.load(lat_path, map_location="cpu", weights_only=False)

    # 2. Run each matched encoder arm cleanly
    all_receipts = []
    for enc_key in encoders:
        txt_path = build_text_cache(cache_dir, lat_data, enc_key, max_len=80, device=device)
        txt_data = torch.load(txt_path, map_location="cpu", weights_only=False)

        slug = ENCODER_SPECS[enc_key]["slug"]
        repo_id = f"{args.hf_prefix}-{args.track}-{slug}"
        if args.smoke:
            repo_id += "-smoke"

        cfg = RealImageShowdownConfig(
            track=args.track,
            encoder_key=enc_key,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            run_stage2_specialist=(not args.no_stage2) and (args.track == "ffhq256"),
            stage2_steps=args.stage2_steps,
            eval_samples=args.eval_samples,
            ode_steps=args.ode_steps,
            seed=args.seed,
            out_dir=str(out_dir),
            hf_repo=repo_id,
        )
        rec = run_real_image_arm(cfg, lat_data, txt_data, device=device)
        del txt_data

        if args.publish_hf and not args.smoke:
            tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
            if tok:
                url = upload_hf_automodel(
                    rec["hf_bundle_dir"],
                    repo_id,
                    token=tok,
                    commit_message=f"Publish C003 {args.track} UnifiedFlowDiT ({enc_key}) AutoModel, decoded samples & receipts",
                )
                rec["hf_commit_url"] = url
                print(f"[HF PUBLISHED] {repo_id} -> {url}", flush=True)
            else:
                print(f"[HF] Skipping upload for {repo_id}: HF_WRITE_TOKEN/HF_TOKEN not set.", flush=True)

        all_receipts.append(rec)

    summary_path = out_dir / "showdown_summary.json"
    summary_path.write_text(json.dumps(all_receipts, indent=2), encoding="utf-8")
    print(f"\n[C003 COMPLETE] Saved showdown summary to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
