"""Evaluation metrics for predicted and reference global horizontal irradiance."""

from __future__ import annotations

from typing import Any

import numpy as np

MAPE_MINIMUM_TARGET_W_M2 = 20.0


def evaluate_ghi_predictions(
    actual_ghi: np.ndarray,
    estimated_ghi: np.ndarray,
) -> dict[str, Any]:
    """Compute held-out errors; suppress MAPE for near-zero reference values."""
    actual = np.asarray(actual_ghi, dtype=np.float64).reshape(-1)
    estimated = np.asarray(estimated_ghi, dtype=np.float64).reshape(-1)
    if actual.shape != estimated.shape or actual.size == 0:
        raise ValueError("Actual and estimated GHI must be non-empty arrays of equal length.")
    if not np.isfinite(actual).all() or not np.isfinite(estimated).all():
        raise ValueError("Actual and estimated GHI must contain only finite values.")
    if np.any(actual < 0) or np.any(estimated < 0):
        raise ValueError("Actual and estimated GHI cannot be negative.")
    residuals = estimated - actual
    mape_mask = actual >= MAPE_MINIMUM_TARGET_W_M2
    if np.any(mape_mask):
        mape = float(np.mean(np.abs(residuals[mape_mask] / actual[mape_mask])) * 100.0)
    else:
        mape = None
    total_variance = float(np.sum((actual - np.mean(actual)) ** 2))
    r_squared = (
        1.0 - float(np.sum(residuals**2)) / total_variance
        if actual.size >= 2 and total_variance > 0 else None
    )
    return {
        "sample_count": int(actual.size),
        "mae": float(np.mean(np.abs(residuals))),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "mape_percentage": mape,
        "mape_sample_count": int(np.count_nonzero(mape_mask)),
        "r_squared": r_squared,
        "residuals": residuals,
    }
