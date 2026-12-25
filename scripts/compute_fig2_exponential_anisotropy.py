#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OP-2026-06 — Exponential Transverse Variance Collapse (q <= 12) & New Figure 2.

Computes the coin-averaged (unpolarized) principal variances (lambda_B, lambda_perp)
and anisotropy ratio lambda_B / lambda_perp for all coprime rational fluxes p/q with
1 <= q <= 12 (0 <= p <= q/2, exploiting exact Theorem 2.3 symmetry p/q <-> (q-p)/q),
for both Grover (C_G) and Fourier (C_F) coins.

Generates a publication-grade 2-panel Figure 2:
  (a) lambda_B and lambda_perp vs denominator q (log scale), showing ~exponential
      collapse of lambda_perp down to ~10^{-11} at q=12 for C_G while lambda_B stays O(10^{-2}).
  (b) Anisotropy ratio lambda_B / lambda_perp vs q (log scale) for C_G and C_F,
      highlighting both the p=1 principal branch and p>1 coprime fractions.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from quantum_engine import bloch_matrix_and_derivs, coin_fourier, coin_grover

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)


def compute_unpol_principal(p: int, q: int, coin: np.ndarray, nk: int = 28) -> dict:
    """
    Compute unpolarized principal variances (lambda_B, lambda_perp) via periodic
    trapezoidal quadrature on an nk x nk Brillouin-zone grid.
    (Note: for smooth periodic functions on T^2, trapezoidal quadrature converges
    exponentially in nk, achieving < 1e-12 accuracy by nk=28 for q >= 3.)
    """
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
            # Fast non-degenerate path when eigenvalues are well-separated
            # (check min gap; if degenerate, group into eigenspaces)
            order = np.argsort(np.angle(evals))
            evals = evals[order]
            evecs = evecs[:, order]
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
                if len(cl) == 1:
                    v = evecs[:, idx]
                    v /= np.linalg.norm(v)
                    w0 = float(np.sum(np.abs(v[:3]) ** 2)) / 3.0
                    vb_val = float(np.vdot(v, VB @ v).real)
                    vp_val = float(np.vdot(v, VP @ v).real)
                    cov[0, 0] += w0 * vb_val * vb_val
                    cov[1, 1] += w0 * vp_val * vp_val
                    cov[0, 1] += w0 * vb_val * vp_val
                else:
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
    lam_perp = max(0.0, float(evs[0]))
    lam_B = float(evs[1])
    return {
        "p": p,
        "q": q,
        "phi_over_2pi": p / q,
        "lambda_B": lam_B,
        "lambda_perp": lam_perp,
        "anisotropy_ratio": lam_B / max(lam_perp, 1e-16),
    }


def main():
    t0 = time.time()
    # All coprime fractions p/q with 1 <= q <= 12 and 0 <= p <= q/2
    fracs = [(0, 1)]
    for q in range(2, 13):
        for p in range(1, q // 2 + 1):
            if math.gcd(p, q) == 1:
                fracs.append((p, q))

    coins = {"grover": coin_grover(), "fourier": coin_fourier()}
    results = {}
    for cname, coin in coins.items():
        results[cname] = []
        print(f"=== {cname.upper()} (q <= 12, {len(fracs)} fractions) ===", flush=True)
        for p, q in fracs:
            nk = 48 if q <= 9 else 44
            r = compute_unpol_principal(p, q, coin, nk=nk)
            results[cname].append(r)
            if p == 1 or (q == 5):
                print(
                    f"  {p:2d}/{q:<2d}: lam_B={r['lambda_B']:.5f}, lam_perp={r['lambda_perp']:.3e}, "
                    f"ratio={r['anisotropy_ratio']:.2e}",
                    flush=True,
                )

    # Save JSON
    out_json = STUDY_DIR / "salidas" / "rev2_anisotropy_q12.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Fit exponential decay slope of log10(lambda_perp) vs q on p=1 branch (q=3..12) for Grover
    g_p1 = [r for r in results["grover"] if r["p"] == 1 and r["q"] >= 3]
    qs_fit = np.array([r["q"] for r in g_p1], dtype=np.float64)
    lps_fit = np.array([r["lambda_perp"] for r in g_p1], dtype=np.float64)
    slope_ln, intercept_ln = np.polyfit(qs_fit, np.log(lps_fit), 1)
    decay_rate = -float(slope_ln)

    # Build 2-panel Figure 2
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel (a): lambda_B and lambda_perp vs q (log scale)
    ax = axes[0]
    for cname, col, mk, lbl in (
        ("grover", "#1f77b4", "o", r"Grover $C_G$"),
        ("fourier", "#d62728", "s", r"Fourier $C_F$"),
    ):
        p1_rows = [r for r in results[cname] if r["p"] == 1 and r["q"] >= 2]
        other_rows = [r for r in results[cname] if r["p"] > 1]
        qs1 = [r["q"] for r in p1_rows]
        ax.semilogy(qs1, [r["lambda_B"] for r in p1_rows], f"--{mk}", ms=4.5, lw=1.2, color=col, alpha=0.65,
                    label=rf"{lbl} $\lambda_B$ ($p=1$)")
        ax.semilogy(qs1, [r["lambda_perp"] for r in p1_rows], f"-{mk}", ms=5.5, lw=1.8, color=col,
                    label=rf"{lbl} $\lambda_\perp$ ($p=1$)")
        if other_rows:
            ax.scatter([r["q"] for r in other_rows], [r["lambda_perp"] for r in other_rows],
                       marker=mk, s=26, facecolors="none", edgecolors=col, lw=1.1, alpha=0.85,
                       label=rf"{lbl} $\lambda_\perp$ ($p>1$)")

    # Exponential guide line for Grover p=1
    q_line = np.linspace(3, 12, 50)
    ax.semilogy(q_line, np.exp(intercept_ln + slope_ln * q_line), ":", color="#0b3c5d", lw=1.4,
                label=rf"Exp. fit $\propto e^{{-{decay_rate:.2f}q}}$")
    ax.set_xlabel(r"Flux denominator $q$ ($\Phi = 2\pi p/q$)")
    ax.set_ylabel(r"Principal variance ($\lambda_B$, $\lambda_\perp$)")
    ax.set_title(r"(a) Transverse Collapse $\lambda_\perp(p/q)$ vs. Longitudinal $\lambda_B$")
    ax.set_xticks(range(2, 13))
    ax.set_ylim(3e-12, 0.2)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.6, loc="lower left", ncol=2, frameon=True)

    # Panel (b): Anisotropy ratio lambda_B / lambda_perp vs q (log scale)
    ax = axes[1]
    for cname, col, mk, lbl in (
        ("grover", "#1f77b4", "o", r"Grover $C_G$"),
        ("fourier", "#d62728", "s", r"Fourier $C_F$"),
    ):
        p1_rows = [r for r in results[cname] if r["p"] == 1 and r["q"] >= 2]
        other_rows = [r for r in results[cname] if r["p"] > 1]
        ax.semilogy([r["q"] for r in p1_rows], [r["anisotropy_ratio"] for r in p1_rows],
                    f"-{mk}", ms=5.5, lw=1.8, color=col, label=rf"{lbl} ($p=1$)")
        if other_rows:
            ax.scatter([r["q"] for r in other_rows], [r["anisotropy_ratio"] for r in other_rows],
                       marker=mk, s=28, facecolors="none", edgecolors=col, lw=1.2, alpha=0.9,
                       label=rf"{lbl} ($p>1$)")

    ax.axhline(1.0, color="#666666", ls=":", lw=1.0)
    ax.set_xlabel(r"Flux denominator $q$ ($\Phi = 2\pi p/q$)")
    ax.set_ylabel(r"Anisotropy ratio $\lambda_B / \lambda_\perp$")
    ax.set_title(r"(b) Emergent Quasi-1D Anisotropy Along $\hat{\mathbf{e}}_B$")
    ax.set_xticks(range(2, 13))
    ax.set_ylim(0.5, 5e9)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    fig.tight_layout()
    fig_dir = STUDY_DIR / "publication" / "figures"
    fig.savefig(fig_dir / "fig2_hofstadter_butterfly.pdf", bbox_inches="tight", metadata={"Creator": ""})
    fig.savefig(fig_dir / "fig2_hofstadter_butterfly.png", bbox_inches="tight", dpi=260)
    plt.close(fig)

    # Update summary_metrics.json with q=5 (1/5 vs 2/5) and q=12 (1/12) metrics
    sm_path = STUDY_DIR / "publication" / "summary_metrics.json"
    sm = json.loads(sm_path.read_text(encoding="utf-8"))
    g_map = {(r["p"], r["q"]): r for r in results["grover"]}
    f_map = {(r["p"], r["q"]): r for r in results["fourier"]}
    sm["grover_aniso_onefifth_fmt"] = f"{g_map[(1, 5)]['anisotropy_ratio']:.0f}"
    sm["grover_aniso_twofifths_fmt"] = f"{g_map[(2, 5)]['anisotropy_ratio']:.0f}"
    sm["grover_lamperp_onetwelfth_fmt"] = f"{g_map[(1, 12)]['lambda_perp']:.1e}"
    sm["grover_aniso_onetwelfth_fmt"] = f"{g_map[(1, 12)]['anisotropy_ratio']:.1e}"
    sm["grover_decay_rate_fmt"] = f"{decay_rate:.2f}"
    sm["fourier_lamperp_onetwelfth_fmt"] = f"{f_map[(1, 12)]['lambda_perp']:.1e}"
    sm["fourier_aniso_onetwelfth_fmt"] = f"{f_map[(1, 12)]['anisotropy_ratio']:.0f}"
    sm_path.write_text(json.dumps(sm, indent=2), encoding="utf-8")

    print(
        f"Done in {time.time()-t0:.1f}s! Grover 1/5={g_map[(1,5)]['anisotropy_ratio']:.1f}, "
        f"2/5={g_map[(2,5)]['anisotropy_ratio']:.1f}, 1/12 lam_perp={g_map[(1,12)]['lambda_perp']:.2e}, "
        f"decay_rate={decay_rate:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
