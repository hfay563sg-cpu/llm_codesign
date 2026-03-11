"""
Pareto frontier computation and visualization.

Computes the Pareto-optimal set of architectures in the
(latency, loss) objective space.

A point (lat_i, loss_i) dominates (lat_j, loss_j) if:
  lat_i <= lat_j  AND  loss_i <= loss_j  (with at least one strict)

The Pareto frontier contains all non-dominated points.

Key finding from the paper:
  MoE architectures dominate the Pareto frontier 100% of the time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class ParetoPoint:
    """One candidate architecture with its objectives."""
    arch_id: str
    latency_s: float       # predicted latency (seconds)
    pred_loss: float       # predicted validation loss
    is_moe: bool
    num_layers: int
    hidden_dim: int
    num_experts: int
    activation_ratio: float
    # Optional: actual measured values (post-training)
    actual_loss: Optional[float] = None
    actual_latency_s: Optional[float] = None

    @property
    def on_pareto(self) -> bool:
        return getattr(self, "_on_pareto", False)


# ---------------------------------------------------------------------------
# Pareto computation
# ---------------------------------------------------------------------------

def is_dominated(point: np.ndarray, others: np.ndarray) -> bool:
    """
    Check if `point` [lat, loss] is dominated by any row in `others`.
    A point is dominated if another point is <= in ALL objectives (strictly < in at least one).
    """
    # others dominates point if:  others <= point in both dims, and < in at least one
    dom_mask = np.all(others <= point, axis=1) & np.any(others < point, axis=1)
    return bool(dom_mask.any())


def compute_pareto_frontier(points: List[ParetoPoint]) -> List[ParetoPoint]:
    """
    Identify Pareto-optimal points from a list of candidates.

    Returns:
        Subset of points that are not dominated by any other point.
        Sorted by latency (ascending).
    """
    if not points:
        return []

    objectives = np.array([[p.latency_s, p.pred_loss] for p in points])

    pareto_indices = []
    for i in range(len(points)):
        others = np.delete(objectives, i, axis=0)
        if not is_dominated(objectives[i], others):
            pareto_indices.append(i)

    pareto_points = [points[i] for i in pareto_indices]
    # Sort by latency
    pareto_points.sort(key=lambda p: p.latency_s)
    return pareto_points


def compute_pareto_fast(points: List[ParetoPoint]) -> List[ParetoPoint]:
    """
    Faster O(n log n) Pareto computation via sorting.
    Equivalent to compute_pareto_frontier but scales to 10k+ points.
    """
    if not points:
        return []

    # Sort by latency ascending, then loss ascending for ties
    sorted_pts = sorted(points, key=lambda p: (p.latency_s, p.pred_loss))

    pareto = []
    min_loss = float("inf")

    for p in sorted_pts:
        if p.pred_loss < min_loss:
            pareto.append(p)
            min_loss = p.pred_loss

    return pareto


# ---------------------------------------------------------------------------
# Pareto optimizer: search over large candidate pool
# ---------------------------------------------------------------------------

class ParetoOptimizer:
    """
    Generates and evaluates a large pool of architecture candidates,
    then computes the Pareto frontier in (latency, loss) space.
    """

    def __init__(
        self,
        scaling_law_fitter,
        latency_predictor,
        memory_checker=None,
        hardware_cfg: Optional[dict] = None,
    ):
        """
        Args:
            scaling_law_fitter:  Fitted ScalingLawFitter
            latency_predictor:   Callable(cfg) -> float (seconds)
            memory_checker:      Callable(cfg) -> bool (fits in memory), optional
            hardware_cfg:        Hardware constraints dict
        """
        self.fitter = scaling_law_fitter
        self.latency_fn = latency_predictor
        self.memory_fn  = memory_checker
        self.hw_cfg     = hardware_cfg or {}

    def evaluate_candidates(
        self,
        candidates: list,
        max_latency_s: Optional[float] = None,
        max_memory_gb: Optional[float] = None,
    ) -> List[ParetoPoint]:
        """
        Evaluate all candidates with scaling law + roofline predictions.
        Filter by latency/memory constraints.

        Returns:
            List of ParetoPoint objects
        """
        points = []
        for i, cfg in enumerate(candidates):
            # Predict latency
            lat = self.latency_fn(cfg)
            if max_latency_s is not None and lat > max_latency_s:
                continue

            # Check memory
            if self.memory_fn is not None and not self.memory_fn(cfg):
                continue

            # Predict loss
            loss = self.fitter.predict(cfg)

            points.append(ParetoPoint(
                arch_id=f"arch_{i}",
                latency_s=lat,
                pred_loss=loss,
                is_moe=cfg.is_moe,
                num_layers=cfg.num_layers,
                hidden_dim=cfg.hidden_dim,
                num_experts=cfg.num_experts,
                activation_ratio=cfg.activation_ratio,
            ))

        return points

    def find_pareto_frontier(
        self,
        candidates: list,
        max_latency_s: Optional[float] = None,
        max_memory_gb: Optional[float] = None,
    ) -> Tuple[List[ParetoPoint], List[ParetoPoint]]:
        """
        Evaluate candidates and return (all_points, pareto_points).
        """
        all_points = self.evaluate_candidates(
            candidates, max_latency_s, max_memory_gb
        )
        pareto = compute_pareto_fast(all_points)
        return all_points, pareto

    def pareto_statistics(self, pareto: List[ParetoPoint]) -> dict:
        """Compute statistics about the Pareto frontier."""
        if not pareto:
            return {}
        n_moe   = sum(1 for p in pareto if p.is_moe)
        n_dense = len(pareto) - n_moe
        lats    = [p.latency_s for p in pareto]
        losses  = [p.pred_loss for p in pareto]
        return {
            "n_pareto":    len(pareto),
            "moe_count":   n_moe,
            "dense_count": n_dense,
            "moe_fraction": n_moe / len(pareto),
            "latency_range_ms": (min(lats)*1000, max(lats)*1000),
            "loss_range":  (min(losses), max(losses)),
        }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_pareto_frontier(
    all_points: List[ParetoPoint],
    pareto_points: List[ParetoPoint],
    baseline: Optional[ParetoPoint] = None,
    title: str = "Loss-Latency Pareto Frontier",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 7),
) -> plt.Figure:
    """
    Plot all candidates + Pareto frontier in (latency, loss) space.

    MoE architectures shown in orange/red, Dense in blue.
    Pareto frontier traced with a dashed line.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Separate by type and Pareto status
    dense_all   = [p for p in all_points if not p.is_moe]
    moe_all     = [p for p in all_points if p.is_moe]
    pareto_set  = set(id(p) for p in pareto_points)

    # Non-Pareto points (background scatter)
    if dense_all:
        ax.scatter(
            [p.latency_s * 1000 for p in dense_all],
            [p.pred_loss         for p in dense_all],
            c="royalblue", alpha=0.3, s=15, label="Dense (non-Pareto)",
            zorder=2,
        )
    if moe_all:
        ax.scatter(
            [p.latency_s * 1000 for p in moe_all],
            [p.pred_loss         for p in moe_all],
            c="tomato", alpha=0.3, s=15, label="MoE (non-Pareto)",
            zorder=2,
        )

    # Pareto points (larger markers)
    pareto_moe   = [p for p in pareto_points if p.is_moe]
    pareto_dense = [p for p in pareto_points if not p.is_moe]

    if pareto_dense:
        ax.scatter(
            [p.latency_s * 1000 for p in pareto_dense],
            [p.pred_loss         for p in pareto_dense],
            c="royalblue", s=80, marker="D", edgecolors="navy",
            label="Dense (Pareto)", zorder=4,
        )
    if pareto_moe:
        ax.scatter(
            [p.latency_s * 1000 for p in pareto_moe],
            [p.pred_loss         for p in pareto_moe],
            c="darkorange", s=80, marker="*", edgecolors="saddlebrown",
            label="MoE (Pareto)", zorder=4,
        )

    # Pareto frontier curve
    if pareto_points:
        lats_ms = [p.latency_s * 1000 for p in pareto_points]
        losses  = [p.pred_loss         for p in pareto_points]
        ax.plot(lats_ms, losses, "k--", linewidth=1.5,
                label="Pareto Frontier", zorder=3, alpha=0.7)

    # Baseline (e.g., Qwen2.5-0.5B)
    if baseline is not None:
        ax.scatter(
            [baseline.latency_s * 1000],
            [baseline.pred_loss],
            c="green", s=200, marker="^", edgecolors="darkgreen",
            label=f"Baseline ({baseline.arch_id})", zorder=5,
        )
        ax.annotate(
            baseline.arch_id,
            xy=(baseline.latency_s * 1000, baseline.pred_loss),
            xytext=(10, 5), textcoords="offset points",
            fontsize=9, color="darkgreen",
        )

    ax.set_xlabel("Inference Latency (ms)", fontsize=13)
    ax.set_ylabel("Predicted Val Loss (cross-entropy)", fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Add annotation about MoE dominance
    n_moe = sum(1 for p in pareto_points if p.is_moe)
    n_total = len(pareto_points)
    if n_total > 0:
        frac = 100 * n_moe / n_total
        ax.text(
            0.02, 0.97,
            f"MoE on Pareto: {n_moe}/{n_total} ({frac:.0f}%)",
            transform=ax.transAxes,
            va="top", ha="left",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8),
        )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {save_path}")
    return fig


def plot_architecture_breakdown(
    pareto_points: List[ParetoPoint],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Bar chart: distribution of architectures on Pareto frontier
    by type (MoE/Dense) and MoE config.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # --- Plot 1: MoE vs Dense ---
    ax = axes[0]
    n_moe   = sum(1 for p in pareto_points if p.is_moe)
    n_dense = len(pareto_points) - n_moe
    ax.bar(["Dense", "MoE"], [n_dense, n_moe], color=["royalblue", "darkorange"])
    ax.set_title("Pareto: MoE vs Dense")
    ax.set_ylabel("Count")

    # --- Plot 2: Layer depth distribution ---
    ax = axes[1]
    layers = [p.num_layers for p in pareto_points]
    ax.hist(layers, bins=range(8, 34, 2), color="slateblue", edgecolor="white")
    ax.set_title("Layer Depth Distribution (Pareto)")
    ax.set_xlabel("num_layers")
    ax.set_ylabel("Count")

    # --- Plot 3: Hidden dim distribution ---
    ax = axes[2]
    dims = [p.hidden_dim for p in pareto_points]
    ax.hist(dims, bins=8, color="salmon", edgecolor="white")
    ax.set_title("Hidden Dim Distribution (Pareto)")
    ax.set_xlabel("hidden_dim")
    ax.set_ylabel("Count")

    plt.suptitle("Architecture Characteristics on Pareto Frontier", fontsize=13)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
