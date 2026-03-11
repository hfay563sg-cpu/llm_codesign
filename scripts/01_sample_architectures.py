#!/usr/bin/env python3
"""
Step 1: Sample architecture candidates using Latin Hypercube Sampling.

Generates:
  - results/candidates.jsonl       : full LHS candidate pool (~1942 configs)
  - results/training_subset.jsonl  : selected subset to actually train

Usage:
    python scripts/01_sample_architectures.py
    python scripts/01_sample_architectures.py --mode verify --budget 20
    python scripts/01_sample_architectures.py --n-candidates 1942 --budget 170
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.architecture.search_space import ArchitectureSampler
from src.roofline.hardware import HardwareSpec
from src.roofline.latency import make_latency_fn, make_memory_fn


def parse_args():
    parser = argparse.ArgumentParser(description="Sample architecture candidates")
    parser.add_argument("--mode",         default="toy", choices=["toy", "verify", "paper"])
    parser.add_argument("--n-candidates", type=int, default=1942)
    parser.add_argument("--budget",       type=int, default=None,
                        help="Override training budget from config")
    parser.add_argument("--hardware",     default="jetson_orin")
    parser.add_argument("--seed",         type=int, default=42)
    parser.add_argument("--out-dir",      default="results")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load configs
    cfg_dir = Path(__file__).parent.parent / "configs"
    with open(cfg_dir / "training.yaml")    as f: train_cfg = yaml.safe_load(f)
    with open(cfg_dir / "hardware.yaml")   as f: hw_cfg    = yaml.safe_load(f)
    with open(cfg_dir / "search_space.yaml") as f: ss_cfg  = yaml.safe_load(f)

    # Determine training budget
    mode_budgets = ss_cfg["sampling"]["train_budget"]
    budget = args.budget or mode_budgets.get(args.mode, 5)
    print(f"Mode: {args.mode}, Budget: {budget} models to train")

    # Setup hardware for latency filtering
    try:
        hw = HardwareSpec.from_yaml(str(cfg_dir / "hardware.yaml"), args.hardware)
    except Exception:
        hw = HardwareSpec.jetson_orin()
        print(f"  (using Jetson Orin defaults)")

    hw_infer = hw_cfg.get("inference_constraints", {})
    latency_fn = make_latency_fn(
        hw,
        prefill_len=hw_infer.get("prefill_length", 512),
        decode_len=hw_infer.get("decode_length", 128),
    )
    memory_fn = make_memory_fn(
        hw,
        prefill_len=hw_infer.get("prefill_length", 512),
        decode_len=hw_infer.get("decode_length", 128),
        memory_fraction=hw_infer.get("max_memory_fraction", 0.80),
    )

    # Create output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Initialize sampler
    sampler = ArchitectureSampler(seed=args.seed)

    # Step A: Generate large LHS candidate pool
    print(f"\nStep A: Generating {args.n_candidates} LHS candidates...")
    candidates = sampler.sample_lhs(n=args.n_candidates)
    stats = sampler.summary(candidates)
    print(f"  Valid candidates: {stats['total']}")
    print(f"  MoE: {stats['moe_count']}, Dense: {stats['dense_count']}")
    print(f"  Layer range: {stats['layers_range']}")
    print(f"  Hidden dim range: {stats['hidden_dim_range']}")

    # Filter by memory
    valid_candidates = [cfg for cfg in candidates if memory_fn(cfg)]
    print(f"  After memory filter: {len(valid_candidates)} candidates")

    # Estimate latency distribution
    latencies_ms = [latency_fn(cfg) * 1000 for cfg in valid_candidates[:100]]
    import numpy as np
    if latencies_ms:
        print(f"  Latency (first 100): {np.percentile(latencies_ms, [10,50,90])}")

    # Save full candidate pool
    candidates_path = out_dir / "candidates.jsonl"
    sampler.save_candidates(valid_candidates, str(candidates_path))

    # Step B: Select training subset
    print(f"\nStep B: Selecting {budget} architectures for training...")
    training_subset = sampler.select_training_subset(
        valid_candidates,
        budget=budget,
        roofline_fn=latency_fn,
        num_buckets=5,
        moe_fraction=0.6,
    )

    subset_stats = sampler.summary(training_subset)
    print(f"  Training subset: {subset_stats['total']} models")
    print(f"  MoE: {subset_stats['moe_count']}, Dense: {subset_stats['dense_count']}")

    subset_path = out_dir / "training_subset.jsonl"
    sampler.save_candidates(training_subset, str(subset_path))

    # Print summary table
    print(f"\nTraining subset details:")
    print(f"{'ID':>4}  {'l':>3}  {'d':>5}  {'r':>4}  {'E':>4}  {'rho':>5}  {'GQA':>3}  {'Type':>5}")
    print("-" * 50)
    for i, cfg in enumerate(training_subset):
        arch_type = "MoE" if cfg.is_moe else "Dense"
        lat = latency_fn(cfg) * 1000
        print(f"{i:>4}  {cfg.num_layers:>3}  {cfg.hidden_dim:>5}  "
              f"{cfg.ffn_ratio:>4.1f}  {cfg.num_experts:>4}  "
              f"{cfg.activation_ratio:>5.3f}  {cfg.gqa_ratio:>3}  "
              f"{arch_type:>5}  ({lat:.1f}ms)")

    print(f"\nSaved:")
    print(f"  {candidates_path}")
    print(f"  {subset_path}")
    print(f"\nNext: python scripts/02_train_models.py --subset {subset_path}")


if __name__ == "__main__":
    main()
