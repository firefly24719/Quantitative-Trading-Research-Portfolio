from __future__ import annotations
import numpy as np


def weighted_zero_mean_r2_np(y_true, y_pred, weight, eps: float = 1e-12) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    numerator = np.sum(weight * np.square(y_true - y_pred))
    denominator = np.sum(weight * np.square(y_true))
    if denominator <= eps:
        return 0.0 if numerator <= eps else -float(numerator / eps)
    return float(1.0 - numerator / denominator)


def weighted_mse_np(y_true, y_pred, weight, eps: float = 1e-12) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    return float(np.sum(weight * np.square(y_true - y_pred)) / max(np.sum(weight), eps))


def weighted_zero_mean_r2_torch(y_true, y_pred, weight, eps: float = 1e-12):
    import torch
    numerator = torch.sum(weight * torch.square(y_true - y_pred))
    denominator = torch.sum(weight * torch.square(y_true))
    return torch.where(denominator > eps, 1.0 - numerator / denominator, torch.zeros_like(denominator))


def weighted_mse_torch(y_true, y_pred, weight, eps: float = 1e-12):
    import torch
    return torch.sum(weight * torch.square(y_true - y_pred)) / torch.clamp(torch.sum(weight), min=eps)


def lightgbm_weighted_zero_mean_r2(y_true, y_pred, weight=None):
    """LightGBM sklearn API eval metric."""
    if weight is None:
        weight = np.ones_like(y_true, dtype=np.float64)
    return "weighted_zero_mean_r2", weighted_zero_mean_r2_np(y_true, y_pred, weight), True
