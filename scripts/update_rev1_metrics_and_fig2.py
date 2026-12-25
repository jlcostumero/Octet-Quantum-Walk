#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OP-2026-06 — Revision 1 Metrics & Fig 2 DOS Heatmap Generator.

Addresses Reviewer Points 1, 2, 3, 4, and Fig 2:
1. Computes exact coin-averaged (unpolarized rho_0 = I_3/3) weak-limit covariance tensor
   in the exact principal basis {e_B = (1,-2,1)/sqrt(6), e_perp = (1,0,-1)/sqrt(2)}
   (nk = 64 x 64) for all canonical rational fluxes Phi in {0, pi/3, pi/2, 2pi/3, pi}.
2. Computes branch-cut-free minimum eigenvalue drift across k-space for all 180 distinct
   coprime fractions 0 <= p < q <= 24 (excluding duplicate 1/1 == 0/1).
3. Regenerates publication/figures/fig2_hofstadter_butterfly.{pdf,png} as a crisp
   2D Quasienergy Density-of-States (DOS) heatmap across 180 distinct fluxes.
4. Updates publication/summary_metrics.json and salidas/rev1_anisotropy_unpol.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from quantum_engine import bloch_matrix, bloch_matrix_and_derivs, coin_fourier, coin_grover
from run_t020_full import bloch_batch_eigvals

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)


def compute_unpol_covariance(p: int, q: int, coin: np.ndarray, nk: int = 64) -> dict:
    """Exact coin-averaged (unpolarized) covariance in {e_B=(1,-2,1)/sqrt(6), e_perp=(1,0,-1)/sqrt(2)}."""
    ks = np.linspace(-np.pi, np.pi, nk, endpoint=False)
    cov = np.zeros((2, 2), dtype=np.float64)
    I = np.eye(3 * q, dtype=np.complex128)
    for k1 in ks:
        for k2 in ks:
            U, dU1, dU2 = bloch_matrix_and_derivs(k1, k2, p, q, coin)
            V1 = 1j * (U.conj().T @ dU1)
            V2 = 1j * (U.conj().T @ dU2)
            Vi = V1
            Vj = -V1 + q * V2
            Vk = I - Vi - Vj
            VB = (Vi - 2.0 * Vj + Vk) / np.sqrt(6.0)
            VP = (Vi - Vk) / np.sqrt(2.0)
            evals, evecs = np.linalg.eig(U)
            visited = np.zeros(3 * q, dtype=bool)
            for idx in range(3 * q):
                if visited[idx]:
                    continue
                cl = [idx]
                visited[idx] = True
                for jdx in range(idx + 1, 3 * q):
                    if not visited[jdx] and abs(evals[jdx] - evals[idx]) < 1e-8:
                        cl.append(jdx)
                        visited[jdx] = True
                Q, _ = np.linalg.qr(evecs[:, cl])
                Q0 = Q[:3, :]
                P0 = Q0.conj().T @ Q0
                vb = Q.conj().T @ VB @ Q
                vp = Q.conj().T @ VP @ Q
                cov[0, 0] += np.trace(vb @ vb @ P0).real / 3.0
                cov[1, 1] += np.trace(vp @ vp @ P0).real / 3.0
                cov[0, 1] += np.trace(vb @ vp @ P0).real / 3.0
    cov /= nk * nk
    cov[1, 0] = cov[0, 1]
    evs = np.linalg.eigvalsh(cov)
    var_B = float(cov[0, 0])
    var_P = float(cov[1, 1])
    total = var_B + var_P
    ratio = float(evs[1] / max(evs[0], 1e-15))
    return {
        "p": p,
        "q": q,
        "unpol_veff_sq": total,
        "var_B": var_B,
        "var_perpB": var_P,
        "offdiag_abs": float(abs(cov[0, 1])),
        "anisotropy_ratio": ratio,
    }


def build_dos_heatmap(coin: np.ndarray, q_max: int = 24, n_omega_bins: int = 180) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Build 2D DOS histogram across all 180 distinct coprime rational fluxes 0 <= p < q <= q_max
    plus branch-cut-free minimum eigenvalue drift (across 8 random k points) for every fraction.
    """
    fractions = [(0, 1)]
    for q in range(2, q_max + 1):
        for p in range(1, q):
            if math.gcd(p, q) == 1:
                fractions.append((p, q))
    fractions.sort(key=lambda x: x[0] / x[1])
    assert len(fractions) == 180, f"Expected 180 distinct fractions, got {len(fractions)}"

    rng = np.random.default_rng(202606)
    ks_probe = rng.uniform(-np.pi, np.pi, size=(8, 2))
    min_drift_global = 1e9

    n_phi_bins = 120
    dos_grid = np.zeros((n_omega_bins, n_phi_bins), dtype=np.float64)
    counts_col = np.zeros(n_phi_bins, dtype=np.float64)

    for p, q in fractions:
        # Branch-cut-free flat-band drift check (in complex unit circle C, immune to -pi/pi cut!)
        ev0 = np.linalg.eigvals(bloch_matrix(ks_probe[0, 0], ks_probe[0, 1], p, q, coin))
        drifts = np.zeros(len(ev0), dtype=np.float64)
        for s in range(1, len(ks_probe)):
            evs = np.linalg.eigvals(bloch_matrix(ks_probe[s, 0], ks_probe[s, 1], p, q, coin))
            for i, lam in enumerate(ev0):
                d = float(np.min(np.abs(evs - lam)))
                if d > drifts[i]:
                    drifts[i] = d
        min_drift_global = min(min_drift_global, float(np.min(drifts)))

        # Quasienergy DOS column
        nk_use = 36 if q <= 12 else 18
        om = bloch_batch_eigvals(p, q, coin, nk=nk_use).ravel()
        hist, _ = np.histogram(om, bins=n_omega_bins, range=(-np.pi, np.pi), density=True)
        col = min(n_phi_bins - 1, int((p / q) * n_phi_bins))
        dos_grid[:, col] += hist
        counts_col[col] += 1.0

    # Normalize populated columns and interpolate empty columns only for visual smoothness?
    # Better: keep exact populated columns and normalize each column by its count!
    for c in range(n_phi_bins):
        if counts_col[c] > 0:
            dos_grid[:, c] /= counts_col[c]
    # Fill any empty bin by nearest neighbor so there are no artificial white vertical stripes
    populated = np.where(counts_col > 0)[0]
    for c in range(n_phi_bins):
        if counts_col[c] == 0:
            nearest = populated[np.argmin(np.abs(populated - c))]
            dos_grid[:, c] = dos_grid[:, nearest]

    return dos_grid, np.array([p / q for p, q in fractions]), float(min_drift_global)


def main():
    coins = {"grover": coin_grover(), "fourier": coin_fourier()}
    fluxes = [("0", 0, 1), ("pi/3", 1, 6), ("pi/2", 1, 4), ("2pi/3", 1, 3), ("pi", 1, 2)]

    print("[1/2] Computing unpolarized principal-axis covariance (nk=64)...", flush=True)
    unpol_res = {}
    for cname, coin in coins.items():
        unpol_res[cname] = {}
        for lbl, p, q in fluxes:
            r = compute_unpol_covariance(p, q, coin, nk=64)
            unpol_res[cname][lbl] = r
            print(
                f"  {cname:7s} {lbl:5s} | unpol v^2={r['unpol_veff_sq']:.5f} | "
                f"var_B={r['var_B']:.6f}, var_perpB={r['var_perpB']:.6f} | ratio={r['anisotropy_ratio']:.1f}",
                flush=True,
            )

    print("[2/2] Building 180-flux DOS heatmaps & branch-cut-free drift check...", flush=True)
    dos_g, _, drift_g = build_dos_heatmap(coins["grover"], q_max=24)
    dos_f, _, drift_f = build_dos_heatmap(coins["fourier"], q_max=24)
    print(f"  180 distinct fluxes: min unit-circle drift Grover={drift_g:.4e}, Fourier={drift_f:.4e}", flush=True)

    # Plot crisp 2D DOS heatmap for Fig 2
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True, gridspec_kw={"wspace": 0.14})
    vmax = float(np.quantile(np.concatenate([dos_g.ravel(), dos_f.ravel()]), 0.985))
    for ax, dos, title in (
        (axes[0], dos_g, r"Grover Coin $C_G$ (Quasienergy DOS, $q \leq 24$)"),
        (axes[1], dos_f, r"Fourier Coin $C_F$ (Quasienergy DOS, $q \leq 24$)"),
    ):
        im = ax.imshow(
            dos,
            origin="lower",
            aspect="auto",
            extent=[0.0, 1.0, -1.0, 1.0],
            cmap="magma",
            vmin=0.0,
            vmax=vmax,
            interpolation="bilinear",
        )
        ax.set_title(title)
        ax.set_xlabel(r"Rational flux $\Phi / (2\pi) = p/q$")
        ax.set_xticks([0.0, 1/6, 0.25, 1/3, 0.5, 2/3, 0.75, 5/6, 1.0])
        ax.set_xticklabels([r"$0$", r"$1/6$", r"$1/4$", r"$1/3$", r"$1/2$", r"$2/3$", r"$3/4$", r"$5/6$", r"$1$"])
    axes[0].set_ylabel(r"Quasienergy $\omega / \pi$")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), pad=0.02, shrink=0.92)
    cbar.set_label(r"Density of states $\rho(\omega; \Phi)$")
    fig_dir = STUDY_DIR / "publication" / "figures"
    fig.savefig(fig_dir / "fig2_hofstadter_butterfly.pdf", bbox_inches="tight", metadata={"Creator": ""})
    fig.savefig(fig_dir / "fig2_hofstadter_butterfly.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved updated DOS heatmap fig2_hofstadter_butterfly.pdf/.png", flush=True)

    # Save rev1 JSON & update summary_metrics.json
    salidas = STUDY_DIR / "salidas"
    with open(salidas / "rev1_anisotropy_unpol.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_distinct_fluxes": 180,
                "min_unit_circle_drift_grover": drift_g,
                "min_unit_circle_drift_fourier": drift_f,
                "unpolarized_covariance": unpol_res,
            },
            f,
            indent=2,
        )

    sm_path = STUDY_DIR / "publication" / "summary_metrics.json"
    sm = json.loads(sm_path.read_text(encoding="utf-8"))
    g = unpol_res["grover"]
    fo = unpol_res["fourier"]
    sm["hofstadter_n_fractions"] = 180
    sm["min_drift_grover_fmt"] = f"{drift_g:.3f}"
    sm["min_drift_fourier_fmt"] = f"{drift_f:.3f}"
    sm["grover_unpol_zero_fmt"] = f"{g['0']['unpol_veff_sq']:.5f}"
    sm["grover_unpol_pithird_fmt"] = f"{g['pi/3']['unpol_veff_sq']:.5f}"
    sm["grover_unpol_pihalf_fmt"] = f"{g['pi/2']['unpol_veff_sq']:.5f}"
    sm["grover_unpol_twopithird_fmt"] = f"{g['2pi/3']['unpol_veff_sq']:.5f}"
    sm["grover_unpol_pi_fmt"] = f"{g['pi']['unpol_veff_sq']:.5f}"
    sm["grover_unpol_slowdown_pi_fmt"] = f"{g['0']['unpol_veff_sq']/g['pi']['unpol_veff_sq']:.2f}"
    sm["grover_aniso_pithird_fmt"] = f"{g['pi/3']['anisotropy_ratio']:.0f}"
    sm["grover_aniso_pihalf_fmt"] = f"{g['pi/2']['anisotropy_ratio']:.1f}"
    sm["grover_aniso_twopithird_fmt"] = f"{g['2pi/3']['anisotropy_ratio']:.1f}"
    sm["fourier_unpol_zero_fmt"] = f"{fo['0']['unpol_veff_sq']:.5f}"
    sm["fourier_unpol_pithird_fmt"] = f"{fo['pi/3']['unpol_veff_sq']:.5f}"
    sm["fourier_unpol_pihalf_fmt"] = f"{fo['pi/2']['unpol_veff_sq']:.5f}"
    sm["fourier_unpol_twopithird_fmt"] = f"{fo['2pi/3']['unpol_veff_sq']:.5f}"
    sm["fourier_unpol_pi_fmt"] = f"{fo['pi']['unpol_veff_sq']:.5f}"
    sm["fourier_unpol_slowdown_pithird_fmt"] = f"{fo['0']['unpol_veff_sq']/fo['pi/3']['unpol_veff_sq']:.2f}"
    sm["fourier_to_grover_unpol_pi_fmt"] = f"{fo['pi']['unpol_veff_sq']/g['pi']['unpol_veff_sq']:.2f}"
    sm["fourier_to_grover_unpol_zero_fmt"] = f"{fo['0']['unpol_veff_sq']/g['0']['unpol_veff_sq']:.2f}"
    sm["fourier_aniso_pithird_fmt"] = f"{fo['pi/3']['anisotropy_ratio']:.1f}"
    sm["fourier_aniso_pihalf_fmt"] = f"{fo['pi/2']['anisotropy_ratio']:.1f}"
    sm["fourier_aniso_twopithird_fmt"] = f"{fo['2pi/3']['anisotropy_ratio']:.1f}"
    sm_path.write_text(json.dumps(sm, indent=2), encoding="utf-8")
    print("Updated summary_metrics.json!", flush=True)


if __name__ == "__main__":
    main()
