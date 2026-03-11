"""
Use a fitted ScalingLawFitter to predict loss for new architectures.

Provides batch prediction over large candidate pools (10k+ architectures)
for use in Pareto frontier computation.
"""

from __future__ import annotations

from typing import List, Union
import numpy as np

from src.scaling_law.fitting import ScalingLawFitter, ArchResult


def predict_losses(
    fitter: ScalingLawFitter,
    candidates: list,
) -> np.ndarray:
    """
    Predict validation loss for a list of architecture candidates.

    Args:
        fitter:     Fitted ScalingLawFitter
        candidates: List of ArchConfig or ArchResult or dict objects

    Returns:
        np.ndarray of predicted losses, shape (N,)
    """
    return fitter.predict_batch(candidates)


def load_and_predict(
    params_json: str,
    candidates: list,
) -> np.ndarray:
    """
    Load fitted parameters from disk and predict.

    Args:
        params_json: Path to saved JSON parameters
        candidates:  List of arch configs

    Returns:
        np.ndarray of predicted losses
    """
    fitter = ScalingLawFitter.load(params_json)
    return predict_losses(fitter, candidates)


def evaluate_fit_quality(
    fitter: ScalingLawFitter,
    test_data: List[ArchResult],
) -> dict:
    """
    Evaluate fitter on a held-out test set.

    Returns:
        dict with r_squared, mae, mse, max_error
    """
    ys     = np.array([r.val_loss for r in test_data])
    preds  = fitter.predict_batch(test_data)
    errors = preds - ys

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((ys - ys.mean()) ** 2)
    r2     = 1 - ss_res / (ss_tot + 1e-12)

    return {
        "r_squared": float(r2),
        "mae":        float(np.abs(errors).mean()),
        "mse":        float((errors ** 2).mean()),
        "rmse":       float(np.sqrt((errors ** 2).mean())),
        "max_error":  float(np.abs(errors).max()),
        "n_test":     len(test_data),
    }


def ranking_accuracy(
    fitter: ScalingLawFitter,
    test_data: List[ArchResult],
    top_k: int = 10,
) -> float:
    """
    What fraction of the top-K predicted architectures are actually in the
    true top-K (by val_loss)?  Tests whether the fitter ranks correctly.
    """
    ys     = np.array([r.val_loss for r in test_data])
    preds  = fitter.predict_batch(test_data)

    true_topk  = set(np.argsort(ys)[:top_k])
    pred_topk  = set(np.argsort(preds)[:top_k])
    overlap    = len(true_topk & pred_topk)
    return overlap / top_k
