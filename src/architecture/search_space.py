"""
Architecture search space: Latin Hypercube Sampling + adaptive Pareto refinement.

Generates candidate architecture configs as JSON/YAML for the 6-dimensional
search space defined in the paper:
  (l, d, r, E, rho, gqa_ratio)

Usage:
    sampler = ArchitectureSampler(search_space_cfg, hardware_cfg)
    candidates = sampler.sample(n=1942)
    training_subset = sampler.select_training_subset(candidates, budget=20)
    sampler.save_candidates(candidates, "candidates.jsonl")
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import yaml

from src.architecture.model import ArchConfig, config_from_dict


# ---------------------------------------------------------------------------
# Search space bounds
# ---------------------------------------------------------------------------

# Continuous dimensions sampled via LHS, then mapped to discrete values
_SEARCH_DIMS = {
    "num_layers":       {"min": 8,     "max": 32,   "type": "int"},
    "hidden_dim":       {"min": 512,   "max": 2048, "type": "int", "multiple_of": 64},
    "ffn_ratio":        {"min": 1.0,   "max": 4.0,  "type": "float"},
    "log2_num_experts": {"min": 0,     "max": 8,    "type": "int"},   # 2^0=1 (dense) to 2^8=256
    "activation_ratio": {"min": 0.125, "max": 1.0,  "type": "float"},
    "log2_gqa_ratio":   {"min": 0,     "max": 3,    "type": "int"},   # 1,2,4,8
}

# Num heads must be divisible by gqa_ratio; we derive num_heads from hidden_dim
_HEAD_DIM = 64  # fixed head dimension


def _derive_num_heads(hidden_dim: int, gqa_ratio: int) -> int:
    """Compute num_heads such that head_dim ≈ 64 and divisible by gqa_ratio."""
    base = max(1, hidden_dim // _HEAD_DIM)
    # Round up to nearest multiple of gqa_ratio
    return max(gqa_ratio, math.ceil(base / gqa_ratio) * gqa_ratio)


def _lhs_to_config(lhs_row: np.ndarray) -> Optional[ArchConfig]:
    """
    Map one row of LHS samples (6 values in [0,1]) to an ArchConfig.
    Returns None if the config is invalid.
    """
    # Unpack 6 LHS dims
    u_l, u_d, u_r, u_E, u_rho, u_gqa = lhs_row

    # 1. num_layers (8–32, int)
    num_layers = int(round(8 + u_l * (32 - 8)))

    # 2. hidden_dim (512–2048, multiple of 64)
    raw_d = 512 + u_d * (2048 - 512)
    hidden_dim = int(round(raw_d / 64)) * 64
    hidden_dim = max(512, min(2048, hidden_dim))

    # 3. ffn_ratio (1.0–4.0, float, 1 decimal)
    ffn_ratio = round(1.0 + u_r * 3.0, 1)

    # 4. num_experts: 2^k for k in {0,1,...,8}
    k = int(round(u_E * 8))
    num_experts = 2 ** k  # 1 (dense) or 2,4,8,...,256

    # 5. activation_ratio (0.125–1.0)
    # Snap to valid fractions: K must be integer, K = rho * E
    if num_experts == 1:
        activation_ratio = 1.0
    else:
        raw_rho = 0.125 + u_rho * (1.0 - 0.125)
        # Find nearest valid K
        K = max(1, round(raw_rho * num_experts))
        K = min(K, num_experts)
        activation_ratio = K / num_experts

    # 6. gqa_ratio: 1,2,4,8
    g = int(round(u_gqa * 3))
    gqa_ratio = 2 ** g

    # Derive num_heads
    num_heads = _derive_num_heads(hidden_dim, gqa_ratio)
    if num_heads * _HEAD_DIM != hidden_dim:
        # Adjust hidden_dim to be compatible
        hidden_dim = num_heads * _HEAD_DIM
        # Re-snap to multiples of 64
        hidden_dim = int(round(hidden_dim / 64)) * 64
        num_heads = _derive_num_heads(hidden_dim, gqa_ratio)

    try:
        cfg = ArchConfig(
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            ffn_ratio=ffn_ratio,
            num_heads=num_heads,
            gqa_ratio=gqa_ratio,
            num_experts=num_experts,
            activation_ratio=activation_ratio,
        )
        cfg.validate()
        return cfg
    except (AssertionError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

class ArchitectureSampler:
    """
    Samples architectures from the 6-dimensional search space using LHS.
    Supports adaptive refinement near the Pareto frontier.
    """

    def __init__(
        self,
        search_space_cfg: Optional[dict] = None,
        seed: int = 42,
    ):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Primary sampling
    # ------------------------------------------------------------------

    def sample_lhs(self, n: int) -> List[ArchConfig]:
        """
        Generate n candidate architectures using Latin Hypercube Sampling.
        Returns list of valid ArchConfig objects.
        """
        try:
            from scipy.stats.qmc import LatinHypercube
            sampler = LatinHypercube(d=6, seed=self.seed)
            lhs_samples = sampler.random(n=n)  # (n, 6) in [0, 1]
        except ImportError:
            # Fallback: stratified random sampling without scipy
            lhs_samples = self._stratified_sample(n, 6)

        configs = []
        for row in lhs_samples:
            cfg = _lhs_to_config(row)
            if cfg is not None:
                configs.append(cfg)

        return configs

    def _stratified_sample(self, n: int, d: int) -> np.ndarray:
        """Fallback LHS without scipy."""
        samples = np.zeros((n, d))
        for j in range(d):
            perm = self.rng.permutation(n)
            samples[:, j] = (perm + self.rng.uniform(size=n)) / n
        return samples

    def sample_boundary_configs(self) -> List[ArchConfig]:
        """
        Generate a set of hand-crafted boundary/baseline configurations
        that bracket the search space extremes.
        """
        boundaries = [
            # Dense baseline (paper comparison point: l=12, d=768)
            ArchConfig(num_layers=12, hidden_dim=768, ffn_ratio=4.0,
                       num_heads=12, gqa_ratio=1, num_experts=1,
                       activation_ratio=1.0),
            # Wide-and-shallow (MoE)
            ArchConfig(num_layers=8, hidden_dim=2048, ffn_ratio=2.0,
                       num_heads=32, gqa_ratio=4, num_experts=32,
                       activation_ratio=0.25),
            # Narrow-and-deep (Dense)
            ArchConfig(num_layers=32, hidden_dim=512, ffn_ratio=4.0,
                       num_heads=8, gqa_ratio=1, num_experts=1,
                       activation_ratio=1.0),
            # Large MoE
            ArchConfig(num_layers=16, hidden_dim=1024, ffn_ratio=2.0,
                       num_heads=16, gqa_ratio=4, num_experts=64,
                       activation_ratio=0.125),
            # Minimal model
            ArchConfig(num_layers=8, hidden_dim=512, ffn_ratio=1.0,
                       num_heads=8, gqa_ratio=1, num_experts=1,
                       activation_ratio=1.0),
        ]
        return boundaries

    # ------------------------------------------------------------------
    # Training subset selection
    # ------------------------------------------------------------------

    def select_training_subset(
        self,
        candidates: List[ArchConfig],
        budget: int,
        roofline_fn=None,
        num_buckets: int = 5,
        moe_fraction: float = 0.6,
    ) -> List[ArchConfig]:
        """
        Select `budget` architectures from candidates for training.

        Strategy:
          1. Estimate latency for each candidate (via roofline_fn if provided)
          2. Stratify into `num_buckets` latency buckets
          3. From each bucket select proportional number, preserving MoE ratio
          4. Always include boundary configs

        If roofline_fn is None, fall back to random stratified selection.
        """
        if budget >= len(candidates):
            return candidates

        # Add boundary configs (always train these)
        boundaries = self.sample_boundary_configs()
        selected = list(boundaries)
        remaining_budget = budget - len(selected)

        if remaining_budget <= 0:
            return selected[:budget]

        # Compute latency proxy for each candidate
        if roofline_fn is not None:
            latencies = [roofline_fn(cfg) for cfg in candidates]
        else:
            # Use parameter count as proxy
            latencies = [self._param_proxy(cfg) for cfg in candidates]

        # Stratify by latency
        latencies_arr = np.array(latencies)
        bucket_edges = np.percentile(latencies_arr, np.linspace(0, 100, num_buckets + 1))

        per_bucket = max(1, remaining_budget // num_buckets)
        bucket_selected = []

        for i in range(num_buckets):
            lo, hi = bucket_edges[i], bucket_edges[i + 1]
            in_bucket = [
                (cfg, lat) for cfg, lat in zip(candidates, latencies)
                if lo <= lat <= hi
            ]
            if not in_bucket:
                continue

            # Separate MoE and Dense
            moe_bucket  = [(cfg, l) for cfg, l in in_bucket if cfg.is_moe]
            dense_bucket = [(cfg, l) for cfg, l in in_bucket if not cfg.is_moe]

            n_moe  = int(per_bucket * moe_fraction)
            n_dense = per_bucket - n_moe

            chosen_moe  = self._random_select(moe_bucket,  n_moe)
            chosen_dense = self._random_select(dense_bucket, n_dense)
            bucket_selected.extend(chosen_moe + chosen_dense)

        # Deduplicate (by repr) and fill remaining budget
        seen = {repr(cfg) for cfg in selected}
        for cfg, _ in bucket_selected:
            if repr(cfg) not in seen and len(selected) < budget:
                selected.append(cfg)
                seen.add(repr(cfg))

        # If still under budget, add randomly
        random.seed(self.seed)
        all_reprs = {repr(cfg) for cfg in selected}
        remaining = [cfg for cfg in candidates if repr(cfg) not in all_reprs]
        random.shuffle(remaining)
        for cfg in remaining:
            if len(selected) >= budget:
                break
            selected.append(cfg)

        return selected[:budget]

    def _random_select(self, items: list, n: int) -> list:
        if not items:
            return []
        n = min(n, len(items))
        indices = self.rng.choice(len(items), size=n, replace=False)
        return [items[i] for i in indices]

    def _param_proxy(self, cfg: ArchConfig) -> float:
        """Rough parameter count as latency proxy (used when roofline not available)."""
        attn = cfg.hidden_dim * (cfg.num_heads + 2 * cfg.num_kv_heads) * cfg.head_dim
        if cfg.is_moe:
            ffn = cfg.num_active_experts * 3 * cfg.hidden_dim * cfg.ffn_dim
        else:
            ffn = 3 * cfg.hidden_dim * cfg.ffn_dim
        return cfg.num_layers * (attn + ffn)

    # ------------------------------------------------------------------
    # Adaptive refinement near Pareto frontier
    # ------------------------------------------------------------------

    def refine_near_pareto(
        self,
        pareto_configs: List[ArchConfig],
        n_new: int,
        noise_scale: float = 0.1,
    ) -> List[ArchConfig]:
        """
        Generate new candidates by perturbing Pareto-optimal architectures.
        Used to densify sampling in promising regions after initial training.
        """
        new_configs = []
        pareto_vecs = [self._config_to_vec(cfg) for cfg in pareto_configs]

        attempts = 0
        while len(new_configs) < n_new and attempts < n_new * 20:
            attempts += 1
            # Pick a random Pareto config to perturb
            base_vec = pareto_vecs[self.rng.integers(len(pareto_vecs))]
            # Add Gaussian noise in LHS space
            noise = self.rng.normal(0, noise_scale, size=6)
            perturbed = np.clip(base_vec + noise, 0, 1)
            cfg = _lhs_to_config(perturbed)
            if cfg is not None:
                new_configs.append(cfg)

        return new_configs

    def _config_to_vec(self, cfg: ArchConfig) -> np.ndarray:
        """Map ArchConfig back to [0,1]^6 LHS space."""
        u_l   = (cfg.num_layers - 8) / (32 - 8)
        u_d   = (cfg.hidden_dim - 512) / (2048 - 512)
        u_r   = (cfg.ffn_ratio - 1.0) / 3.0
        u_E   = math.log2(max(1, cfg.num_experts)) / 8
        u_rho = (cfg.activation_ratio - 0.125) / (1.0 - 0.125)
        u_gqa = math.log2(max(1, cfg.gqa_ratio)) / 3
        return np.clip(np.array([u_l, u_d, u_r, u_E, u_rho, u_gqa]), 0, 1)

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def save_candidates(self, configs: List[ArchConfig], path: str):
        """Save candidate list to JSONL file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for i, cfg in enumerate(configs):
                record = {
                    "id": i,
                    "num_layers": cfg.num_layers,
                    "hidden_dim": cfg.hidden_dim,
                    "ffn_ratio": cfg.ffn_ratio,
                    "num_heads": cfg.num_heads,
                    "gqa_ratio": cfg.gqa_ratio,
                    "num_experts": cfg.num_experts,
                    "activation_ratio": cfg.activation_ratio,
                    "is_moe": cfg.is_moe,
                    "num_active_experts": cfg.num_active_experts,
                    "kv_dim": cfg.kv_dim,
                }
                f.write(json.dumps(record) + "\n")
        print(f"Saved {len(configs)} candidates to {path}")

    @staticmethod
    def load_candidates(path: str) -> List[ArchConfig]:
        """Load candidates from JSONL file."""
        configs = []
        with open(path) as f:
            for line in f:
                d = json.loads(line.strip())
                configs.append(config_from_dict(d))
        return configs

    def summary(self, configs: List[ArchConfig]) -> Dict[str, Any]:
        """Print summary statistics of the candidate pool."""
        layers = [c.num_layers for c in configs]
        dims   = [c.hidden_dim for c in configs]
        n_moe  = sum(1 for c in configs if c.is_moe)
        return {
            "total": len(configs),
            "moe_count": n_moe,
            "dense_count": len(configs) - n_moe,
            "layers_range": (min(layers), max(layers)),
            "hidden_dim_range": (min(dims), max(dims)),
        }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sampler = ArchitectureSampler(seed=42)

    print("Generating 1942 LHS candidates...")
    candidates = sampler.sample_lhs(n=1942)
    stats = sampler.summary(candidates)
    print(f"Valid candidates: {stats['total']}")
    print(f"  MoE: {stats['moe_count']}, Dense: {stats['dense_count']}")
    print(f"  Layers: {stats['layers_range']}, Dim: {stats['hidden_dim_range']}")

    # Select training subset (toy mode: 5 models)
    subset = sampler.select_training_subset(candidates, budget=5)
    print(f"\nTraining subset ({len(subset)} models):")
    for i, cfg in enumerate(subset):
        print(f"  [{i}] {cfg}")

    # Save
    sampler.save_candidates(candidates, "results/candidates.jsonl")
    sampler.save_candidates(subset, "results/training_subset.jsonl")
