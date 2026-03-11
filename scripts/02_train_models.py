#!/usr/bin/env python3
"""
Step 2: Train all architectures in the training subset.

Trains each architecture for the configured token budget and records
the final validation loss to a CSV file.

Usage:
    # Train all architectures in subset (toy mode: 5 models, ~30min)
    python scripts/02_train_models.py

    # Specify subset file and mode
    python scripts/02_train_models.py --subset results/training_subset.jsonl --mode verify

    # Train only a specific architecture by ID
    python scripts/02_train_models.py --arch-id 3

    # Resume from checkpoint (skip already-trained architectures)
    python scripts/02_train_models.py --resume
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import yaml

from src.architecture.search_space import ArchitectureSampler
from src.training.trainer import ResultsLogger, train_one_arch


def parse_args():
    parser = argparse.ArgumentParser(description="Train architecture subset")
    parser.add_argument("--subset",   default="results/training_subset.jsonl")
    parser.add_argument("--mode",     default=None,
                        help="Override training mode (toy/verify/paper)")
    parser.add_argument("--arch-id",  type=int, default=None,
                        help="Train only this architecture index (0-based)")
    parser.add_argument("--resume",   action="store_true",
                        help="Skip architectures already in results CSV")
    parser.add_argument("--results",  default="results/training_results.csv")
    parser.add_argument("--device",   default=None,
                        help="cuda:0, cpu, mps, etc.")
    return parser.parse_args()


def get_completed_ids(results_csv: str) -> set:
    """Read already-completed arch IDs from CSV."""
    p = Path(results_csv)
    if not p.exists():
        return set()
    completed = set()
    with open(results_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            completed.add(row.get("arch_id", ""))
    return completed


def main():
    args = parse_args()

    # Load training config
    cfg_path = Path(__file__).parent.parent / "configs" / "training.yaml"
    with open(cfg_path) as f:
        train_cfg = yaml.safe_load(f)

    # Override mode if specified
    if args.mode:
        train_cfg["mode"] = args.mode
    mode = train_cfg["mode"]
    print(f"Training mode: {mode} ({train_cfg['modes'][mode].get('description', '')})")
    print(f"Tokens per model: {train_cfg['modes'][mode]['tokens_per_model']:,}")

    # Load architecture subset
    subset_path = Path(args.subset)
    if not subset_path.exists():
        print(f"Error: subset file not found: {subset_path}")
        print("Run: python scripts/01_sample_architectures.py first")
        sys.exit(1)

    candidates = ArchitectureSampler.load_candidates(str(subset_path))
    print(f"Loaded {len(candidates)} architectures from {subset_path}")

    # Filter to specific arch if requested
    if args.arch_id is not None:
        if args.arch_id >= len(candidates):
            print(f"Error: arch-id {args.arch_id} >= {len(candidates)}")
            sys.exit(1)
        candidates = [candidates[args.arch_id]]
        arch_ids = [f"arch_{args.arch_id:04d}"]
    else:
        arch_ids = [f"arch_{i:04d}" for i in range(len(candidates))]

    # Setup results logger
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    logger = ResultsLogger(args.results)

    # Get already-completed IDs (for resume)
    if args.resume:
        completed = get_completed_ids(args.results)
        print(f"Resuming: {len(completed)} already trained")
    else:
        completed = set()

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = None  # auto-detect

    # Train each architecture
    total = len(candidates)
    trained = 0
    skipped = 0

    for i, (cfg, arch_id) in enumerate(zip(candidates, arch_ids)):
        print(f"\n{'='*60}")
        print(f"[{i+1}/{total}] Training {arch_id}: {cfg}")

        if arch_id in completed:
            print(f"  Skipping (already trained)")
            skipped += 1
            continue

        try:
            result = train_one_arch(
                arch_cfg=cfg,
                training_yaml=train_cfg,
                arch_id=arch_id,
                device=device,
            )
            logger.log(result, cfg)
            trained += 1
            print(f"  ✓ val_loss={result['val_loss']:.4f}, "
                  f"perplexity={result['perplexity']:.2f}")

        except Exception as e:
            print(f"  ✗ Training failed: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'='*60}")
    print(f"Done! Trained: {trained}, Skipped: {skipped}, Total: {total}")
    print(f"Results saved to: {args.results}")
    print(f"\nNext: python scripts/03_fit_scaling_law.py --results {args.results}")


if __name__ == "__main__":
    main()
