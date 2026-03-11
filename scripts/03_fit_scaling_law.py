#!/usr/bin/env python3
"""
Step 3: Fit scaling law to training results.

Reads the CSV of (architecture, val_loss) pairs and fits the
parametric scaling law (Eq.2 from the paper) to predict loss
for any new architecture configuration.

Usage:
    python scripts/03_fit_scaling_law.py
    python scripts/03_fit_scaling_law.py --fit-mode simplified
    python scripts/03_fit_scaling_law.py --fit-mode regularized --results results/training_results.csv
    python scripts/03_fit_scaling_law.py --fit-mode paper_params
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import yaml

from src.scaling_law.fitting import ScalingLawFitter, records_from_csv
from src.scaling_law.predict import evaluate_fit_quality, ranking_accuracy


def parse_args():
    parser = argparse.ArgumentParser(description="Fit scaling law")
    parser.add_argument("--results",   default="results/training_results.csv")
    parser.add_argument("--fit-mode",  default=None,
                        choices=["simplified", "regularized", "paper_params"],
                        help="Override fit mode from config")
    parser.add_argument("--output",    default="results/scaling_law_params.json")
    parser.add_argument("--cv",        action="store_true",
                        help="Run cross-validation")
    parser.add_argument("--test-split", type=float, default=0.2,
                        help="Fraction of data held out for test evaluation")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load training config for default fit mode
    cfg_path = Path(__file__).parent.parent / "configs" / "training.yaml"
    with open(cfg_path) as f:
        train_cfg = yaml.safe_load(f)
    sl_cfg = train_cfg.get("scaling_law", {})

    fit_mode = args.fit_mode or sl_cfg.get("fit_mode", "simplified")
    l2_lambda = sl_cfg.get("l2_lambda", 0.01)
    cv_folds  = sl_cfg.get("cv_folds", 3)

    # Load data
    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Error: results file not found: {results_path}")
        print("Run: python scripts/02_train_models.py first")
        sys.exit(1)

    all_data = records_from_csv(str(results_path))
    print(f"Loaded {len(all_data)} training results from {results_path}")

    if len(all_data) == 0:
        print("Error: no data found in results file")
        sys.exit(1)

    # Print data summary
    print(f"\nData summary:")
    print(f"  N points: {len(all_data)}")
    losses = [r.val_loss for r in all_data]
    print(f"  Val loss: min={min(losses):.4f}, max={max(losses):.4f}, "
          f"mean={np.mean(losses):.4f}")
    n_moe = sum(1 for r in all_data if r.num_experts > 1)
    print(f"  MoE: {n_moe}, Dense: {len(all_data)-n_moe}")

    # Train/test split
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(all_data))
    n_test = max(1, int(len(all_data) * args.test_split))
    test_data  = [all_data[i] for i in indices[:n_test]]
    train_data = [all_data[i] for i in indices[n_test:]]

    if len(train_data) < 2:
        print("Warning: very few training points; using all data for fitting")
        train_data = all_data
        test_data  = all_data[:min(3, len(all_data))]

    print(f"\nSplit: {len(train_data)} train, {len(test_data)} test")
    print(f"Fit mode: {fit_mode}")

    # Fit scaling law
    fitter = ScalingLawFitter(
        fit_mode=fit_mode,
        l2_lambda=l2_lambda,
        cv_folds=cv_folds,
        min_points_full=sl_cfg.get("min_points_for_full", 50),
    )

    print(f"\nFitting...")
    fitter.fit(train_data)

    # Evaluate on training data
    r2_train = fitter.r_squared()
    print(f"\nTraining R² = {r2_train:.4f}")

    # Evaluate on test set
    if test_data and test_data != train_data:
        metrics = evaluate_fit_quality(fitter, test_data)
        print(f"\nTest set evaluation:")
        print(f"  R²:         {metrics['r_squared']:.4f}")
        print(f"  MAE:        {metrics['mae']:.4f}")
        print(f"  RMSE:       {metrics['rmse']:.4f}")
        print(f"  Max error:  {metrics['max_error']:.4f}")

        if len(test_data) >= 5:
            rank_acc = ranking_accuracy(fitter, test_data, top_k=min(5, len(test_data)))
            print(f"  Top-5 ranking accuracy: {rank_acc:.2f}")

    # Cross-validation
    if args.cv and len(all_data) >= cv_folds * 2:
        print(f"\nRunning {cv_folds}-fold cross-validation...")
        fitter_cv = ScalingLawFitter(
            fit_mode=fit_mode,
            l2_lambda=l2_lambda,
            cv_folds=cv_folds,
        )
        fitter_cv.fit(all_data)
        mean_r2, std_r2 = fitter_cv.cross_validate()
        print(f"  CV R² = {mean_r2:.4f} ± {std_r2:.4f}")

    # Validate quality
    if r2_train < 0.5 and fit_mode != "paper_params":
        print(f"\nWarning: R²={r2_train:.3f} is low. Consider:")
        print(f"  - Training more models (current: {len(train_data)})")
        print(f"  - Using --fit-mode paper_params for now")
        print(f"  - Checking for outliers in training data")

    # Print sample predictions vs actuals
    print(f"\nSample predictions (first 5 training points):")
    print(f"{'arch':>8}  {'actual':>8}  {'pred':>8}  {'error':>8}")
    print("-" * 40)
    for r in train_data[:5]:
        pred = fitter.predict(r)
        err  = pred - r.val_loss
        moe_str = "MoE" if r.num_experts > 1 else "Dense"
        print(f"  {moe_str:>5}  {r.val_loss:>8.4f}  {pred:>8.4f}  {err:>+8.4f}")

    # Save fitted parameters
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fitter.save(args.output)

    print(f"\nSaved scaling law parameters to: {args.output}")
    print(f"\nNext: python scripts/05_compute_pareto.py --scaling-law {args.output}")


if __name__ == "__main__":
    main()
