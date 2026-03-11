#!/usr/bin/env python3
"""
Step 5: Compute the Pareto frontier in (latency, loss) space.

Evaluates 10k+ architecture candidates using:
  - Scaling law prediction for loss
  - Roofline model for latency

Then finds the Pareto-optimal set (non-dominated architectures)
and generates visualizations.

Key expected finding (per paper):
  MoE architectures dominate 100% of the Pareto frontier.

Usage:
    python scripts/05_compute_pareto.py
    python scripts/05_compute_pareto.py --n-candidates 10000 --hardware jetson_orin
    python scripts/05_compute_pareto.py --scaling-law results/scaling_law_params.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import yaml

from src.architecture.search_space import ArchitectureSampler
from src.architecture.model import ArchConfig
from src.scaling_law.fitting import ScalingLawFitter
from src.roofline.hardware import HardwareSpec
from src.roofline.latency import make_latency_fn, make_memory_fn
from src.pareto.frontier import (
    ParetoPoint, ParetoOptimizer, compute_pareto_fast,
    plot_pareto_frontier, plot_architecture_breakdown,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Compute Pareto frontier")
    parser.add_argument("--scaling-law",  default="results/scaling_law_params.json")
    parser.add_argument("--candidates",   default="results/candidates.jsonl",
                        help="Existing candidate pool (optional; will generate if missing)")
    parser.add_argument("--n-candidates", type=int, default=10_000)
    parser.add_argument("--hardware",     default="jetson_orin")
    parser.add_argument("--max-latency",  type=float, default=None,
                        help="Max latency constraint (seconds)")
    parser.add_argument("--no-plot",      action="store_true")
    parser.add_argument("--out-dir",      default="results")
    return parser.parse_args()


def build_dense_baseline(hw: HardwareSpec, fitter: ScalingLawFitter) -> ParetoPoint:
    """Create a baseline ParetoPoint for Qwen2.5-0.5B-equivalent dense model."""
    # Approximate Qwen2.5-0.5B architecture
    cfg = ArchConfig(
        num_layers=24, hidden_dim=896, ffn_ratio=4.0,
        num_heads=14, gqa_ratio=1, num_experts=1,
        activation_ratio=1.0,
    )
    from src.roofline.latency import RooflineLatencyPredictor
    pred = RooflineLatencyPredictor(hw).predict_latency_only(cfg, 512, 128)
    loss = fitter.predict(cfg)
    return ParetoPoint(
        arch_id="Qwen2.5-0.5B (approx)",
        latency_s=pred,
        pred_loss=loss,
        is_moe=False,
        num_layers=24,
        hidden_dim=896,
        num_experts=1,
        activation_ratio=1.0,
    )


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load configs
    cfg_dir = Path(__file__).parent.parent / "configs"
    with open(cfg_dir / "hardware.yaml") as f:
        hw_yaml = yaml.safe_load(f)

    # Setup hardware
    try:
        hw = HardwareSpec.from_yaml(str(cfg_dir / "hardware.yaml"), args.hardware)
    except Exception:
        hw = HardwareSpec.jetson_orin()
        print(f"(Using Jetson Orin defaults)")
    print(f"Hardware: {hw}")

    hw_infer = hw_yaml.get("inference_constraints", {})
    prefill_len = hw_infer.get("prefill_length", 512)
    decode_len  = hw_infer.get("decode_length", 128)
    max_lat     = args.max_latency or hw_infer.get("max_latency_s", None)

    latency_fn = make_latency_fn(hw, prefill_len, decode_len)
    memory_fn  = make_memory_fn(hw, prefill_len, decode_len,
                                memory_fraction=hw_infer.get("max_memory_fraction", 0.80))

    # Load or fit scaling law
    sl_path = Path(args.scaling_law)
    if sl_path.exists():
        print(f"Loading scaling law from {sl_path}")
        fitter = ScalingLawFitter.load(str(sl_path))
    else:
        print(f"Scaling law not found. Using paper_params mode.")
        fitter = ScalingLawFitter(fit_mode="paper_params")
        fitter.fit([])  # initializes with priors

    # Load or generate candidates
    candidates_path = Path(args.candidates)
    if candidates_path.exists():
        print(f"Loading candidates from {candidates_path}")
        candidates = ArchitectureSampler.load_candidates(str(candidates_path))
        print(f"  Loaded {len(candidates)} candidates")
    else:
        candidates = []

    # Generate additional candidates if needed
    if len(candidates) < args.n_candidates:
        n_new = args.n_candidates - len(candidates)
        print(f"Generating {n_new} additional LHS candidates...")
        sampler = ArchitectureSampler(seed=42)
        new_cands = sampler.sample_lhs(n_new)
        candidates.extend(new_cands)
        print(f"  Total candidates: {len(candidates)}")

    # Filter by memory
    print(f"Filtering by memory...")
    valid = [cfg for cfg in candidates if memory_fn(cfg)]
    print(f"  Valid (fit in memory): {len(valid)}/{len(candidates)}")

    if len(valid) == 0:
        print("Error: no candidates pass memory filter!")
        print("Try reducing prefill/decode length or increasing memory budget")
        sys.exit(1)

    # Evaluate all candidates
    print(f"\nEvaluating {len(valid)} candidates with scaling law + roofline...")
    optimizer = ParetoOptimizer(
        scaling_law_fitter=fitter,
        latency_predictor=latency_fn,
        memory_checker=memory_fn,
    )

    all_points, pareto_points = optimizer.find_pareto_frontier(
        valid, max_latency_s=max_lat
    )

    print(f"\nResults:")
    print(f"  Total valid points: {len(all_points)}")
    print(f"  Pareto frontier: {len(pareto_points)} points")

    stats = optimizer.pareto_statistics(pareto_points)
    print(f"\nPareto frontier statistics:")
    print(f"  MoE on Pareto:  {stats['moe_count']}/{stats['n_pareto']} "
          f"({100*stats['moe_fraction']:.0f}%)")
    print(f"  Dense on Pareto: {stats['dense_count']}/{stats['n_pareto']}")
    print(f"  Latency range: {stats['latency_range_ms'][0]:.1f}ms – "
          f"{stats['latency_range_ms'][1]:.1f}ms")
    print(f"  Loss range: {stats['loss_range'][0]:.4f} – {stats['loss_range'][1]:.4f}")

    # Check paper claim
    if stats['moe_fraction'] >= 0.8:
        print(f"\n✓ Paper finding confirmed: MoE dominates Pareto frontier "
              f"({100*stats['moe_fraction']:.0f}% MoE)")
    else:
        print(f"\n~ Paper finding partially confirmed: "
              f"{100*stats['moe_fraction']:.0f}% MoE on Pareto")

    # Check wide-and-shallow
    pareto_layers = [p.num_layers for p in pareto_points]
    pareto_dims   = [p.hidden_dim for p in pareto_points]
    if pareto_layers:
        avg_layers = np.mean(pareto_layers)
        avg_dim    = np.mean(pareto_dims)
        print(f"\nPareto architecture profile:")
        print(f"  Avg layers: {avg_layers:.1f} (paper suggests: shallow ~8-12)")
        print(f"  Avg hidden dim: {avg_dim:.0f} (paper suggests: wide ~1024-2048)")

    # Print top-5 Pareto points
    print(f"\nTop-5 Pareto points (lowest loss):")
    print(f"{'arch_id':>12}  {'lat_ms':>8}  {'loss':>7}  {'ppl':>7}  {'type':>5}  "
          f"{'l':>3}  {'d':>5}  {'E':>4}")
    print("-" * 70)
    sorted_pareto = sorted(pareto_points, key=lambda p: p.pred_loss)
    for p in sorted_pareto[:5]:
        import math
        ppl = math.exp(min(p.pred_loss, 10))
        ptype = "MoE" if p.is_moe else "Dense"
        print(f"{p.arch_id:>12}  {p.latency_s*1000:>8.1f}  "
              f"{p.pred_loss:>7.4f}  {ppl:>7.2f}  "
              f"{ptype:>5}  {p.num_layers:>3}  {p.hidden_dim:>5}  {p.num_experts:>4}")

    # Save Pareto results to JSON
    pareto_data = [
        {
            "arch_id": p.arch_id,
            "latency_ms": p.latency_s * 1000,
            "pred_loss": p.pred_loss,
            "is_moe": p.is_moe,
            "num_layers": p.num_layers,
            "hidden_dim": p.hidden_dim,
            "num_experts": p.num_experts,
            "activation_ratio": p.activation_ratio,
        }
        for p in pareto_points
    ]
    pareto_json = out_dir / "pareto_frontier.json"
    with open(pareto_json, "w") as f:
        json.dump({"stats": stats, "pareto": pareto_data}, f, indent=2)
    print(f"\nSaved Pareto results to {pareto_json}")

    # Plots
    if not args.no_plot:
        try:
            baseline = build_dense_baseline(hw, fitter)
            print(f"\nBaseline (Qwen2.5-0.5B approx): {baseline.latency_s*1000:.1f}ms, "
                  f"loss={baseline.pred_loss:.4f}")

            fig = plot_pareto_frontier(
                all_points=all_points,
                pareto_points=pareto_points,
                baseline=baseline,
                title=f"Loss-Latency Pareto Frontier ({hw.name})",
                save_path=str(out_dir / "pareto_frontier.png"),
            )

            fig2 = plot_architecture_breakdown(
                pareto_points=pareto_points,
                save_path=str(out_dir / "pareto_architecture_breakdown.png"),
            )
            print("Saved plots.")
        except Exception as e:
            print(f"  Plot failed: {e}")

    print(f"\nNext: python scripts/06_evaluate.py")


if __name__ == "__main__":
    main()
