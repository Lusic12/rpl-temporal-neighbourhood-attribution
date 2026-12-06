"""Yeo-Johnson power transform followed by z-scoring, fitted on training nodes only.

This is a port of ``GraphPowerScaler`` (``gat_ids/src/data/transforms.py``) for
node features, kept numerically identical so models trained on either pipeline
see the same inputs. Edge descriptors are zeroed in the locked protocol and are
not scaled here.
"""
from __future__ import annotations

import numpy as np
import torch


def _yj(x: np.ndarray, lam: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    if abs(lam) < 1e-6:
        out[pos] = np.log1p(x[pos])
    else:
        out[pos] = (np.power(x[pos] + 1.0, lam) - 1.0) / lam
    neg = ~pos
    if abs(lam - 2.0) < 1e-6:
        out[neg] = -np.log1p(-x[neg])
    else:
        out[neg] = -(np.power(-x[neg] + 1.0, 2.0 - lam) - 1.0) / (2.0 - lam)
    return out


def _fit_lambda(col: np.ndarray, lo: float = -2.0, hi: float = 2.0, step: float = 0.1) -> float:
    col = np.asarray(col, dtype=np.float64)
    col = col[np.isfinite(col)]
    if col.size < 8 or np.allclose(col, col[0]):
        return 1.0
    sgn_term = np.sum(np.sign(col) * np.log1p(np.abs(col)))
    n = col.size
    best_lam, best_ll = 1.0, -np.inf
    for lam in np.arange(lo, hi + 1e-9, step):
        var = _yj(col, float(lam)).var()
        if var <= 1e-12:
            continue
        ll = -0.5 * n * np.log(var) + (lam - 1.0) * sgn_term
        if ll > best_ll:
            best_ll, best_lam = ll, float(lam)
    return best_lam


class PowerScaler:
    def __init__(self, use_power: bool = True, skip_binary: bool = True):
        self.use_power = use_power
        self.skip_binary = skip_binary
        self.lam = self.mean = self.std = None

    def fit(self, x: torch.Tensor) -> "PowerScaler":
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("fit needs a non-empty [N, d] matrix")
        M = x.numpy().astype(np.float64)
        d = M.shape[1]
        lam = np.ones(d)
        if self.use_power:
            for j in range(d):
                col = M[:, j]
                if self.skip_binary and np.unique(col[np.isfinite(col)]).size <= 2:
                    lam[j] = 1.0
                else:
                    lam[j] = _fit_lambda(col)
        Mt = M.copy()
        for j in range(d):
            if lam[j] != 1.0:
                Mt[:, j] = _yj(M[:, j], lam[j])
        std = Mt.std(0)
        std[std < 1e-6] = 1e-6
        self.lam, self.mean, self.std = lam, Mt.mean(0), std
        return self

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.lam is None:
            raise RuntimeError("PowerScaler is not fitted")
        M = x.numpy().astype(np.float64)
        for j in range(M.shape[1]):
            if self.lam[j] != 1.0:
                M[:, j] = _yj(M[:, j], self.lam[j])
        return torch.tensor((M - self.mean) / self.std, dtype=torch.float32)

    def state_dict(self) -> dict:
        return {"use_power": self.use_power, "x_lam": self.lam.tolist(),
                "x_mean": self.mean.tolist(), "x_std": self.std.tolist()}
