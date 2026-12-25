#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OP-2026-06 — Fail-Fast Pilot (T-015).

Checks:
1. Exact algebraic / numerical flat-band search for q in {1, 2, 3, 4, 6} (both C_G and C_F):
   tests whether det(U(k1, k2; p/q) - lam I) has any k-independent root (exact AB caging)
   and measures min/max band widths and ballistic coefficients v_eff^2(Phi).
2. Bloch weak-limit prediction v_eff^2(Phi) vs real-space sigma^2(t)/t^2 at t=80 and t=120
   for the preregistered rational fluxes Phi/pi in {0, 1/3, 1/2, 2/3, 1}.
3. Quick diagnostic of symmetry Phi <-> 2*pi - Phi for C_G vs C_F.
"""
import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from quantum_engine import (
    analytic_bloch_veff_sq,
    bloch_matrix,
    coin_fourier,
    coin_grover,
    evolve_dtqw,
    get_initial_coin,
)
from localization_metrics import compute_layer_metrics, fit_scaling_exponent


def check_exact_flat_band_numerical(p: int, q: int, coin: np.ndarray, n_samples: int = 12) -> dict:
    """
    Fast necessary & sufficient check for a k-independent eigenvalue (exact flat band):
    evaluate eigenvalues at n_samples random (k1, k2) points and check if any eigenvalue
    from sample 0 stays within 1e-10 across all samples.
    """
    rng = np.random.default_rng(12345 + 100 * q + p)
    ks = rng.uniform(-np.pi, np.pi, size=(n_samples, 2))
    ev0 = np.linalg.eigvals(bloch_matrix(ks[0, 0], ks[0, 1], p, q, coin))
    max_drifts = np.zeros(len(ev0), dtype=np.float64)
    for s in range(1, n_samples):
        evs = np.linalg.eigvals(bloch_matrix(ks[s, 0], ks[s, 1], p, q, coin))
        for idx, lam in enumerate(ev0):
            dist = float(np.min(np.abs(evs - lam)))
            if dist > max_drifts[idx]:
                max_drifts[idx] = dist
    min_drift = float(np.min(max_drifts))
    flat_count = int(np.sum(max_drifts < 1e-10))
    return {
        "p": p,
        "q": q,
        "phi_over_pi": 2.0 * p / q,
        "exact_flat_bands": flat_count,
        "min_eigenvalue_drift": min_drift,
    }


def main():
    chi_sym = get_initial_coin("sym")
    coins = {"grover": coin_grover(), "fourier": coin_fourier()}

    # 1. Flat-band search for all coprime p/q with q in {1, 2, 3, 4, 6}
    rationals = [
        (0, 1),
        (1, 2),
        (1, 3),
        (2, 3),
        (1, 4),
        (3, 4),
        (1, 6),
        (5, 6),
    ]
    flat_results = {}
    print("=== 1. EXACT FLAT-BAND SEARCH (q in {1,2,3,4,6}) ===")
    for cname, coin in coins.items():
        flat_results[cname] = []
        for p, q in rationals:
            res = check_exact_flat_band_numerical(p, q, coin)
            flat_results[cname].append(res)
            print(
                f"  {cname:7s} Phi={2*p/q:.3f}*pi ({p}/{q}): "
                f"flat_bands={res['exact_flat_bands']}, min_drift={res['min_eigenvalue_drift']:.3e}"
            )

    # 2. Bloch weak-limit vs Real-space evolution for preregistered fluxes
    test_fluxes = [
        ("0", 0, 1),
        ("pi/3", 1, 6),
        ("pi/2", 1, 4),
        ("2pi/3", 1, 3),
        ("pi", 1, 2),
        ("4pi/3", 2, 3),
        ("3pi/2", 3, 4),
    ]
    print("\n=== 2. BLOCH WEAK-LIMIT vs REAL SPACE (t=80, 120) ===")
    comp_results = {}
    for cname, coin in coins.items():
        comp_results[cname] = []
        for label, p, q in test_fluxes:
            phi = 2.0 * np.pi * p / q
            bloch = analytic_bloch_veff_sq(p, q, coin, chi_sym, nk=48)
            _, hist = evolve_dtqw(
                120,
                coin,
                phi,
                chi_sym,
                record_metrics_fn=lambda psi, t: compute_layer_metrics(psi, t),
            )
            m80 = hist[80]
            m120 = hist[120]
            ts = np.array([h["t"] for h in hist])
            msds = np.array([h["msd"] for h in hist])
            gamma = fit_scaling_exponent(ts, msds, t_min=30)
            rel_err_120 = (
                abs(m120["msd_over_t2"] - bloch["veff_sq"]) / bloch["veff_sq"]
                if bloch["veff_sq"] > 1e-12
                else float("nan")
            )
            row = {
                "label": label,
                "p": p,
                "q": q,
                "phi": phi,
                "bloch_veff_sq": bloch["veff_sq"],
                "real_t80_msd_t2": m80["msd_over_t2"],
                "real_t120_msd_t2": m120["msd_over_t2"],
                "rel_err_t120": rel_err_120,
                "gamma_30_120": gamma,
                "ipr_120": m120["ipr"],
                "entropy_120": m120["entropy"],
                "min_band_width": bloch["min_band_width"],
                "max_bary_speed": bloch["max_bary_speed"],
            }
            comp_results[cname].append(row)
            print(
                f"  {cname:7s} {label:5s} | Bloch v_eff^2={bloch['veff_sq']:.6f} | "
                f"Real(80)={m80['msd_over_t2']:.6f} | Real(120)={m120['msd_over_t2']:.6f} "
                f"(err={100*rel_err_120:.2f}%) | gamma={gamma:.4f} | IPR={m120['ipr']:.5f}"
            )

    out_path = STUDY_DIR / "salidas" / "pilot_t015_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"flat_band_search": flat_results, "bloch_vs_real": comp_results},
            f,
            indent=2,
        )
    print(f"\nSaved pilot summary to {out_path}")


if __name__ == "__main__":
    main()
