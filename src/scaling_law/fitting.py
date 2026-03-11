"""
Scaling law fitting for the paper's Equation 2.

Full 10-parameter formula (Eq.2):
    L̂(θ) = κl/l^αl + (κr·ρ^αr)/(r^αr · d^β1) + κd/(r^αr · d^β2) + κm/dm^αm + L∞

Parameters: (κl, κr, κd, κm, αl, αr, αm, β1, β2, L∞) - 10 total

Three fit modes:
  - "simplified"  : 4-parameter version L = a/(l^α * d^β) + L∞  (safe for <20 points)
  - "regularized" : Full 10-param + L2 regularization
  - "paper_params": Use fixed parameter values (for validation without training data)

Usage:
    fitter = ScalingLawFitter(fit_mode="simplified")
    fitter.fit(arch_configs, val_losses)
    pred_loss = fitter.predict(new_cfg)
    print(f"R² = {fitter.r_squared():.4f}")
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize, curve_fit

# Suppress noisy scipy warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Data record
# ---------------------------------------------------------------------------

@dataclass
class ArchResult:
    """A single (architecture, val_loss) data point."""
    num_layers: int       # l
    hidden_dim: int       # d
    ffn_ratio: float      # r
    num_experts: int      # E
    activation_ratio: float  # rho (K/E)
    kv_dim: int           # d_m
    gqa_ratio: int        # GQA ratio
    val_loss: float

    @property
    def l(self): return float(self.num_layers)
    @property
    def d(self): return float(self.hidden_dim)
    @property
    def r(self): return float(self.ffn_ratio)
    @property
    def rho(self): return float(self.activation_ratio)
    @property
    def dm(self): return float(self.kv_dim)


def records_from_csv(csv_path: str) -> List[ArchResult]:
    """Load ArchResult list from training results CSV."""
    import csv
    results = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                results.append(ArchResult(
                    num_layers=int(row["num_layers"]),
                    hidden_dim=int(row["hidden_dim"]),
                    ffn_ratio=float(row["ffn_ratio"]),
                    num_experts=int(row["num_experts"]),
                    activation_ratio=float(row["activation_ratio"]),
                    kv_dim=int(row["kv_dim"]),
                    gqa_ratio=int(row["gqa_ratio"]),
                    val_loss=float(row["val_loss"]),
                ))
            except (KeyError, ValueError):
                continue
    return results


# ---------------------------------------------------------------------------
# Equation 2 implementations
# ---------------------------------------------------------------------------

def _eq2_predict(l, d, r, rho, dm, params):
    """
    Full 10-parameter Eq.2 prediction.
    params = (kl, kr, kd, km, al, ar, am, b1, b2, linf)
    """
    kl, kr, kd, km, al, ar, am, b1, b2, linf = params
    # Clamp to avoid numerical issues
    l  = max(l,  1.0)
    d  = max(d,  1.0)
    r  = max(r,  0.01)
    rho = max(rho, 1e-4)
    dm = max(dm, 1.0)

    term1 = kl / (l ** al)
    term2 = (kr * rho ** ar) / (r ** ar * d ** b1)
    term3 = kd / (r ** ar * d ** b2)
    term4 = km / (dm ** am)
    return term1 + term2 + term3 + term4 + linf


def _simplified_predict(l, d, params):
    """
    4-parameter simplified: L = a / (l^α * d^β) + L∞
    """
    a, alpha, beta, linf = params
    return a / (l ** alpha * d ** beta) + linf


# ---------------------------------------------------------------------------
# Fitter class
# ---------------------------------------------------------------------------

class ScalingLawFitter:
    """
    Fits scaling law parameters to (architecture, val_loss) data.

    fit_mode options:
      "simplified"   - 4-param, suitable for 5-20 training points
      "regularized"  - 10-param with L2, requires 20+ points
      "paper_params" - Use hardcoded paper parameters (no fitting)
    """

    # Paper-reported parameters (approximate; actual values not published)
    # These are reasonable priors based on the equation structure
    PAPER_PARAMS_PRIOR = {
        "kl": 3.0, "kr": 5.0, "kd": 1.0, "km": 2.0,
        "al": 0.8, "ar": 0.5, "am": 0.6,
        "b1": 0.3, "b2": 0.6,
        "linf": 1.0,
    }

    def __init__(
        self,
        fit_mode: str = "simplified",
        l2_lambda: float = 0.01,
        cv_folds: int = 3,
        min_points_full: int = 50,
        random_seed: int = 42,
    ):
        assert fit_mode in ("simplified", "regularized", "paper_params"), (
            f"fit_mode must be one of: simplified, regularized, paper_params"
        )
        self.fit_mode = fit_mode
        self.l2_lambda = l2_lambda
        self.cv_folds = cv_folds
        self.min_points_full = min_points_full
        self.rng = np.random.default_rng(random_seed)

        self._params = None
        self._data: Optional[List[ArchResult]] = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, data: List[ArchResult]) -> "ScalingLawFitter":
        """
        Fit parameters to the provided data.
        Auto-degrades to simplified mode if too few points for regularized.
        """
        self._data = data
        n = len(data)

        mode = self.fit_mode
        if mode == "regularized" and n < self.min_points_full:
            print(f"  Warning: only {n} data points; degrading to 'simplified' mode "
                  f"(need {self.min_points_full}+ for 'regularized')")
            mode = "simplified"

        if mode == "paper_params":
            self._params = list(self.PAPER_PARAMS_PRIOR.values())
            print("  Using paper prior parameters (no fitting performed)")
            return self

        if mode == "simplified":
            self._fit_simplified(data)
        else:
            self._fit_regularized(data)

        return self

    def _fit_simplified(self, data: List[ArchResult]):
        """Fit 4-parameter simplified model."""
        ls  = np.array([r.l  for r in data])
        ds  = np.array([r.d  for r in data])
        ys  = np.array([r.val_loss for r in data])

        # Normalize for numerical stability
        ls_norm = ls / ls.mean()
        ds_norm = ds / ds.mean()

        def model(X, a, alpha, beta, linf):
            l_n, d_n = X
            return a / (l_n ** alpha * d_n ** beta) + linf

        p0 = [2.0, 0.5, 0.3, 1.0]
        bounds = ([0.01, 0.01, 0.01, 0.1], [100., 5., 5., 10.])

        try:
            popt, _ = curve_fit(
                model, (ls_norm, ds_norm), ys,
                p0=p0, bounds=bounds,
                maxfev=10000,
            )
            self._params = list(popt)
            self._ls_mean = ls.mean()
            self._ds_mean = ds.mean()
            print(f"  Simplified fit: a={popt[0]:.3f}, α={popt[1]:.3f}, "
                  f"β={popt[2]:.3f}, L∞={popt[3]:.3f}")
        except RuntimeError as e:
            print(f"  Simplified fit failed: {e}. Using defaults.")
            self._params = p0
            self._ls_mean = ls.mean()
            self._ds_mean = ds.mean()

    def _fit_regularized(self, data: List[ArchResult]):
        """Fit full 10-parameter model with L2 regularization via L-BFGS-B."""
        ls   = np.array([r.l   for r in data])
        ds   = np.array([r.d   for r in data])
        rs   = np.array([r.r   for r in data])
        rhos = np.array([r.rho for r in data])
        dms  = np.array([r.dm  for r in data])
        ys   = np.array([r.val_loss for r in data])

        prior = list(self.PAPER_PARAMS_PRIOR.values())

        def objective(params):
            preds = np.array([
                _eq2_predict(l, d, r, rho, dm, params)
                for l, d, r, rho, dm in zip(ls, ds, rs, rhos, dms)
            ])
            # Clip predictions to avoid log(0)
            preds = np.clip(preds, 0.01, 100.0)
            residuals = (preds - ys) ** 2
            # L2 regularization toward prior
            reg = self.l2_lambda * np.sum((np.array(params) - np.array(prior)) ** 2)
            return residuals.mean() + reg

        # Bounds: all params positive, L∞ in [0.1, 5.0]
        bounds = [
            (0.01, 100),  # kl
            (0.01, 100),  # kr
            (0.01, 100),  # kd
            (0.01, 100),  # km
            (0.1,  5.0),  # al
            (0.1,  5.0),  # ar
            (0.1,  5.0),  # am
            (0.01, 3.0),  # b1
            (0.01, 3.0),  # b2
            (0.1,  5.0),  # linf
        ]

        best_result = None
        best_loss = float("inf")
        # Multi-start optimization
        for _ in range(10):
            x0 = [p * (0.8 + 0.4 * self.rng.uniform()) for p in prior]
            result = minimize(
                objective, x0, method="L-BFGS-B", bounds=bounds,
                options={"maxiter": 5000, "ftol": 1e-12},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                best_result = result

        self._params = list(best_result.x)
        names = ["kl", "kr", "kd", "km", "al", "ar", "am", "b1", "b2", "L∞"]
        print("  Regularized fit parameters:")
        for name, val in zip(names, self._params):
            print(f"    {name} = {val:.4f}")

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, arch) -> float:
        """
        Predict val_loss for an architecture.
        arch can be ArchConfig or ArchResult or dict.
        """
        assert self._params is not None, "Call fit() first"

        l, d, r, rho, dm = self._get_arch_params(arch)

        if self.fit_mode == "simplified" or (
            self.fit_mode == "regularized" and len(self._params) == 4
        ):
            # Simplified mode
            a, alpha, beta, linf = self._params
            l_n = l / self._ls_mean
            d_n = d / self._ds_mean
            return float(a / (l_n ** alpha * d_n ** beta) + linf)

        # Full 10-param (or paper_params with prior)
        return float(_eq2_predict(l, d, r, rho, dm, self._params))

    def predict_batch(self, archs: list) -> np.ndarray:
        return np.array([self.predict(a) for a in archs])

    def _get_arch_params(self, arch):
        """Extract (l, d, r, rho, dm) from various input types."""
        if isinstance(arch, ArchResult):
            return arch.l, arch.d, arch.r, arch.rho, arch.dm
        if hasattr(arch, "num_layers"):  # ArchConfig
            return (float(arch.num_layers), float(arch.hidden_dim),
                    float(arch.ffn_ratio), float(arch.activation_ratio),
                    float(arch.kv_dim))
        if isinstance(arch, dict):
            d = arch
            l   = float(d.get("num_layers", d.get("l", 12)))
            dim = float(d.get("hidden_dim", d.get("d", 768)))
            r   = float(d.get("ffn_ratio", d.get("r", 4.0)))
            rho = float(d.get("activation_ratio", d.get("rho", 1.0)))
            dm  = float(d.get("kv_dim", d.get("d_m", dim)))
            return l, dim, r, rho, dm
        raise TypeError(f"Cannot extract arch params from {type(arch)}")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def r_squared(self) -> float:
        """R² on training data."""
        if not self._data:
            return float("nan")
        ys = np.array([r.val_loss for r in self._data])
        preds = self.predict_batch(self._data)
        ss_res = np.sum((ys - preds) ** 2)
        ss_tot = np.sum((ys - ys.mean()) ** 2)
        return float(1 - ss_res / (ss_tot + 1e-12))

    def cross_validate(self) -> Tuple[float, float]:
        """
        K-fold cross-validation. Returns (mean_r2, std_r2).
        """
        if not self._data or len(self._data) < self.cv_folds * 2:
            return (self.r_squared(), 0.0)

        data = list(self._data)
        self.rng.shuffle(data)
        n = len(data)
        fold_size = n // self.cv_folds
        r2_scores = []

        for i in range(self.cv_folds):
            val_idx = list(range(i * fold_size, (i + 1) * fold_size))
            train_idx = [j for j in range(n) if j not in val_idx]

            train_data = [data[j] for j in train_idx]
            val_data   = [data[j] for j in val_idx]

            # Fit on train fold
            cv_fitter = ScalingLawFitter(
                fit_mode=self.fit_mode,
                l2_lambda=self.l2_lambda,
                cv_folds=1,
            )
            cv_fitter._ls_mean = np.mean([r.l for r in train_data])
            cv_fitter._ds_mean = np.mean([r.d for r in train_data])
            cv_fitter.fit(train_data)

            # Evaluate on val fold
            ys = np.array([r.val_loss for r in val_data])
            preds = cv_fitter.predict_batch(val_data)
            ss_res = np.sum((ys - preds) ** 2)
            ss_tot = np.sum((ys - ys.mean()) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-12)
            r2_scores.append(r2)

        return float(np.mean(r2_scores)), float(np.std(r2_scores))

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str):
        """Save fitted parameters to JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {
            "fit_mode": self.fit_mode,
            "params": self._params,
            "r_squared": self.r_squared(),
            "ls_mean": getattr(self, "_ls_mean", None),
            "ds_mean": getattr(self, "_ds_mean", None),
        }
        with open(path, "w") as f:
            json.dump(state, f, indent=2)
        print(f"Saved scaling law params to {path}")

    @classmethod
    def load(cls, path: str) -> "ScalingLawFitter":
        """Load fitted parameters from JSON."""
        with open(path) as f:
            state = json.load(f)
        fitter = cls(fit_mode=state["fit_mode"])
        fitter._params = state["params"]
        if state.get("ls_mean"):
            fitter._ls_mean = state["ls_mean"]
            fitter._ds_mean = state["ds_mean"]
        return fitter


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Generate synthetic data to test fitting
    rng = np.random.default_rng(42)
    n_points = 20

    data = []
    for _ in range(n_points):
        l   = rng.integers(8, 32)
        d   = rng.integers(4, 20) * 128  # 512..2048
        r   = rng.uniform(1.0, 4.0)
        E   = 2 ** rng.integers(0, 5)
        rho = rng.uniform(0.125, 1.0) if E > 1 else 1.0
        dm  = d // rng.choice([1, 2, 4])
        # Synthetic ground truth with noise
        true_loss = (
            3.0 / l**0.8 +
            5.0 * rho**0.5 / (r**0.5 * d**0.3) +
            0.1 / (r**0.5 * d**0.6) +
            2.0 / dm**0.6 +
            1.0 +
            rng.normal(0, 0.02)
        )
        data.append(ArchResult(
            num_layers=l, hidden_dim=d, ffn_ratio=r,
            num_experts=E, activation_ratio=rho, kv_dim=dm,
            gqa_ratio=1, val_loss=float(true_loss)
        ))

    # Test simplified mode
    fitter = ScalingLawFitter(fit_mode="simplified")
    fitter.fit(data)
    r2 = fitter.r_squared()
    print(f"\nSimplified R² = {r2:.4f}")

    mean_r2, std_r2 = fitter.cross_validate()
    print(f"CV R² = {mean_r2:.4f} ± {std_r2:.4f}")

    # Test prediction
    test_record = data[0]
    pred = fitter.predict(test_record)
    actual = test_record.val_loss
    print(f"\nSample prediction: {pred:.4f} vs actual: {actual:.4f}")

    fitter.save("results/scaling_law_params.json")
