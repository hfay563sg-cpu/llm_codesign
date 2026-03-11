"""
Adaptive sampler: focuses LHS sampling on the Pareto-promising region.

After an initial Pareto frontier estimate, generate new candidates by:
  1. Perturbing existing Pareto points (Gaussian noise in LHS space)
  2. Adaptive region shrinking around Pareto-optimal configs

This implements the "iterative densification" around Pareto region
mentioned in the paper.
"""

from __future__ import annotations

from typing import List, Optional, Callable
import numpy as np

from src.architecture.search_space import ArchitectureSampler
from src.pareto.frontier import ParetoPoint


class AdaptiveSampler:
    """
    Generates additional candidates focused near the Pareto frontier.

    Usage:
        sampler = AdaptiveSampler(base_sampler)
        new_candidates = sampler.generate_near_pareto(pareto_points, n=500)
    """

    def __init__(
        self,
        base_sampler: ArchitectureSampler,
        noise_scale: float = 0.1,
        exploitation_fraction: float = 0.7,
    ):
        """
        Args:
            base_sampler:            Base ArchitectureSampler for LHS
            noise_scale:             Gaussian noise std in [0,1] LHS space
            exploitation_fraction:   Fraction of new points near Pareto
                                     (rest are random exploration)
        """
        self.sampler = base_sampler
        self.noise_scale = noise_scale
        self.exploitation_fraction = exploitation_fraction

    def generate(
        self,
        pareto_points: List[ParetoPoint],
        n: int,
        latency_fn: Optional[Callable] = None,
        max_latency_s: Optional[float] = None,
    ) -> list:
        """
        Generate n new architecture candidates.

        Args:
            pareto_points:   Current Pareto frontier
            n:               Number of new candidates
            latency_fn:      Optional latency filter
            max_latency_s:   Filter out candidates exceeding this latency

        Returns:
            List of new ArchConfig objects
        """
        n_exploit = int(n * self.exploitation_fraction)
        n_explore = n - n_exploit

        # Convert Pareto points back to ArchConfig objects for perturbation
        pareto_configs = self._pareto_to_configs(pareto_points)

        # Exploitation: perturb Pareto configs
        exploit_candidates = self.sampler.refine_near_pareto(
            pareto_configs, n_exploit, noise_scale=self.noise_scale
        )

        # Exploration: random LHS
        explore_candidates = self.sampler.sample_lhs(n_explore)

        all_candidates = exploit_candidates + explore_candidates

        # Filter by latency if provided
        if latency_fn is not None and max_latency_s is not None:
            all_candidates = [
                cfg for cfg in all_candidates
                if latency_fn(cfg) <= max_latency_s
            ]

        return all_candidates

    def _pareto_to_configs(self, pareto_points: List[ParetoPoint]) -> list:
        """Convert ParetoPoint objects to mock ArchConfig-like objects."""
        from src.architecture.model import ArchConfig
        configs = []
        for p in pareto_points:
            # Reconstruct ArchConfig from stored fields
            num_heads = max(p.num_layers, p.hidden_dim // 64)
            gqa_ratio = 1
            try:
                cfg = ArchConfig(
                    num_layers=p.num_layers,
                    hidden_dim=p.hidden_dim,
                    ffn_ratio=2.0,  # default
                    num_heads=num_heads,
                    gqa_ratio=gqa_ratio,
                    num_experts=p.num_experts,
                    activation_ratio=p.activation_ratio,
                )
                cfg.validate()
                configs.append(cfg)
            except (AssertionError, ValueError):
                pass
        return configs

    def estimate_pareto_improvement(
        self,
        old_pareto: List[ParetoPoint],
        new_pareto: List[ParetoPoint],
    ) -> dict:
        """
        Compute improvement statistics between two Pareto frontier iterations.
        """
        if not old_pareto or not new_pareto:
            return {}

        old_losses = [p.pred_loss for p in old_pareto]
        new_losses = [p.pred_loss for p in new_pareto]

        return {
            "old_pareto_size": len(old_pareto),
            "new_pareto_size": len(new_pareto),
            "old_min_loss": min(old_losses),
            "new_min_loss": min(new_losses),
            "improvement": (min(old_losses) - min(new_losses)) / min(old_losses) * 100,
            "new_points_on_frontier": len(new_pareto) - len(old_pareto),
        }
