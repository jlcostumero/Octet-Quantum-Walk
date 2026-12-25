#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OP-2026-06 — Transport & Localization Metrics for the 3-State Chiral DTQW.

Uses exact isometric barycentric coordinates of the simplex {(i,j,k): i+j+k=t}:
  r^2(i,j,k; t) = (i - t/3)^2 + (j - t/3)^2 + (k - t/3)^2,
for which the classical 3D Pascal walk satisfies sigma_cl^2(t) = (2/3) * t identically.
"""
from __future__ import annotations

import numpy as np


def probability_layer(psi: np.ndarray) -> np.ndarray:
    """Return 2D probability array P_t(i, j) = sum_c |psi(i, j, c)|^2."""
    return np.sum(np.abs(psi) ** 2, axis=-1)


def compute_layer_metrics(psi_or_prob: np.ndarray, t: int, is_prob: bool = False) -> dict:
    """Compute norm, barycentric MSD sigma^2(t), sigma^2(t)/t^2, IPR(t), and Shannon entropy H(t)."""
    prob = psi_or_prob if is_prob else probability_layer(psi_or_prob)
    norm = float(np.sum(prob))

    idx = np.arange(t + 1, dtype=np.float64)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    kk = t - ii - jj
    mask = kk >= 0

    p_valid = prob[mask]
    c = t / 3.0
    r2 = (ii[mask] - c) ** 2 + (jj[mask] - c) ** 2 + (kk[mask] - c) ** 2
    msd = float(np.sum(p_valid * r2))
    ipr = float(np.sum(p_valid**2))

    pos = p_valid[p_valid > 1e-300]
    entropy = float(-np.sum(pos * np.log(pos)))

    return {
        "t": t,
        "norm": norm,
        "msd": msd,
        "msd_over_t2": (msd / (t * t)) if t > 0 else 0.0,
        "ipr": ipr,
        "entropy": entropy,
    }


def fit_scaling_exponent(ts: np.ndarray, msds: np.ndarray, t_min: int = 20) -> float:
    """Log-log linear regression slope gamma of sigma^2(t) ~ C * t^gamma for t >= t_min."""
    mask = (ts >= t_min) & (msds > 0)
    if np.sum(mask) < 3:
        return float("nan")
    x = np.log(ts[mask].astype(np.float64))
    y = np.log(msds[mask].astype(np.float64))
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)
