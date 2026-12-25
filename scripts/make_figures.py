#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OP-2026-06 — Publication-Grade Vector Figures (T-020).

Generates 4 clean PDF + PNG figures in `publication/figures/` (zero EXIF, tight layout):
  Fig 1: fig1_baseline_caustics — Classical Pascal vs Grover (Phi=0) vs Fourier (Phi=0)
         at t=80 in barycentric equilateral triangle coordinates, with analytic
         group-velocity caustic boundary overlaid.
  Fig 2: fig2_hofstadter_butterfly — Exact Hofstadter-DTQW quasienergy spectra omega(Phi)
         for Grover C_G and Fourier C_F (all coprime p/q, q <= 24, 3q x 3q Bloch matrices).
  Fig 3: fig3_flux_phase_diagram — 3-panel transport phase diagram vs Phi/pi:
         (a) sigma^2(80)/80^2 with exact Bloch v_eff^2(p/q) markers overlaid,
         (b) IPR(80) (log scale), (c) Shannon entropy H(80) for C_G and C_F.
  Fig 4: fig4_critical_flux_regimes — 2x3 high-resolution triangular heatmaps at t=120
         for Grover and Fourier across Phi in {pi/3, pi/2, pi} (|chi_sym>), showing
         band-narrowing compression vs caustic splitting.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY_DIR = Path(__file__).resolve().parent.parent
SALIDAS = STUDY_DIR / "salidas"
FIG_DIR = STUDY_DIR / "publication" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)


def bary_xy(i: np.ndarray, j: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Map simplex coordinates (i, j, k = t - i - j) to 2D equilateral triangle centered at origin:
      vertices: (1,0,0) -> (0.5, -sqrt(3)/6), (0,1,0) -> (-0.5, -sqrt(3)/6), (0,0,1) -> (0, sqrt(3)/3)
      normalized by t so the triangle lies in [-0.5, 0.5] x [-0.289, 0.577].
    """
    fi = i / t
    fj = j / t
    fk = 1.0 - fi - fj
    x = 0.5 * (fi - fj)
    y = (np.sqrt(3.0) / 6.0) * (2.0 * fk - fi - fj)
    return x, y


def plot_triangle_heatmap(ax, prob: np.ndarray, t: int, title: str, cmap: str = "inferno",
                          overlay_xy=None, vmax_q: float = 0.995):
    idx = np.arange(t + 1, dtype=np.float64)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    mask = (t - ii - jj) >= 0
    x, y = bary_xy(ii[mask], jj[mask], float(t))
    vals = prob[mask]
    vmax = float(np.quantile(vals[vals > 0], vmax_q)) if np.any(vals > 0) else 1.0
    z = np.sqrt(np.clip(vals, 0, vmax) / vmax)
    # Seamless triangulated surface (zero white stippling between lattice points)
    ax.tripcolor(x, y, z, shading="gouraud", cmap=cmap, vmin=0.0, vmax=1.0, rasterized=True)
    # Draw equilateral triangle boundary
    bx = [0.5, -0.5, 0.0, 0.5]
    by = [-np.sqrt(3)/6, -np.sqrt(3)/6, np.sqrt(3)/3, -np.sqrt(3)/6]
    ax.plot(bx, by, color="#cccccc", lw=1.0, alpha=0.9)

    if overlay_xy is not None:
        ox, oy = overlay_xy
        ax.scatter(ox, oy, s=0.30, color="#00e5ff", alpha=0.14, linewidths=0, rasterized=True)

    ax.set_title(title, pad=6)
    ax.set_aspect("equal")
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.33, 0.62)
    ax.axis("off")


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", metadata={"Creator": ""})
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png", flush=True)


def main():
    npz = np.load(SALIDAS / "t020_full_data.npz")
    with open(SALIDAS / "t020_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    # ------------------------------------------------------------------
    # Fig 1: Baseline Phi=0 (t=80) + Analytic Group-Velocity Support
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))
    plot_triangle_heatmap(axes[0], npz["prob_classical_80"], 80, r"Classical 3D Pascal ($t=80$)", cmap="viridis")

    gx, gy = bary_xy(npz["caustic_grover_vi"], npz["caustic_grover_vj"], 1.0)
    plot_triangle_heatmap(
        axes[1], npz["prob_grover_0_80"], 80,
        r"Grover DTQW $C_G$ ($\Phi=0$, $t=80$)", cmap="inferno", overlay_xy=(gx, gy)
    )

    fx, fy = bary_xy(npz["caustic_fourier_vi"], npz["caustic_fourier_vj"], 1.0)
    plot_triangle_heatmap(
        axes[2], npz["prob_fourier_0_80"], 80,
        r"Fourier DTQW $C_F$ ($\Phi=0$, $t=80$)", cmap="inferno", overlay_xy=(fx, fy)
    )
    fig.suptitle(r"Zero-Flux Baseline ($\Phi=0$): Probability Density $\sqrt{P_{80}}$ vs. Bloch Group-Velocity Support (cyan)", y=1.02, fontsize=11)
    fig.tight_layout()
    save_fig(fig, "fig1_baseline_caustics")

    # ------------------------------------------------------------------
    # Fig 2: Hofstadter-DTQW Butterfly (q <= 24)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True)
    for ax, cname, title, col in (
        (axes[0], "grover", r"Grover Coin $C_G$ ($1 \leq q \leq 24$, $U \in U(3q)$)", "#1b4f72"),
        (axes[1], "fourier", r"Fourier Coin $C_F$ ($1 \leq q \leq 24$, $U \in U(3q)$)", "#7b241c"),
    ):
        phi2pi = npz[f"bf_{cname}_phi"]
        om = npz[f"bf_{cname}_om"] / np.pi
        ax.scatter(phi2pi, om, s=0.45, color=col, alpha=0.65, linewidths=0, rasterized=True)
        ax.set_title(title)
        ax.set_xlabel(r"Rational flux $\Phi / (2\pi) = p/q$")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-1.02, 1.02)
        ax.grid(alpha=0.22, lw=0.6)
    axes[0].set_ylabel(r"Quasienergy $\omega / \pi$")
    fig.tight_layout()
    save_fig(fig, "fig2_hofstadter_butterfly")

    # ------------------------------------------------------------------
    # Fig 3: Transport Phase Diagram vs Phi/pi (Sweep t=80 + Bloch Markers)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(8.8, 7.6), sharex=True)
    g_sw = res["flux_sweep_t80"]["grover"]
    f_sw = res["flux_sweep_t80"]["fourier"]
    g_phi = np.array([r["phi_over_pi"] for r in g_sw])
    f_phi = np.array([r["phi_over_pi"] for r in f_sw])

    # Panel (a): msd/t^2 + exact Bloch v_eff^2 markers
    axes[0].plot(g_phi, [r["msd_over_t2_80"] for r in g_sw], "-o", ms=2.8, lw=1.4, color="#1f77b4", label=r"Grover $C_G$ ($\sigma^2(80)/80^2$)")
    axes[0].plot(f_phi, [r["msd_over_t2_80"] for r in f_sw], "-s", ms=2.8, lw=1.4, color="#d62728", label=r"Fourier $C_F$ ($\sigma^2(80)/80^2$)")

    gb = res["bloch_vs_real_convergence"]["grover"]
    fb = res["bloch_vs_real_convergence"]["fourier"]
    axes[0].scatter([r["phi"] / np.pi for r in gb], [r["bloch_veff_sq"] for r in gb],
                    marker="D", s=34, facecolors="none", edgecolors="#0b3c5d", lw=1.3, zorder=5, label=r"Bloch $v_{\mathrm{eff}}^2$ ($C_G$)")
    axes[0].scatter([r["phi"] / np.pi for r in fb], [r["bloch_veff_sq"] for r in fb],
                    marker="^", s=38, facecolors="none", edgecolors="#7f0000", lw=1.3, zorder=5, label=r"Bloch $v_{\mathrm{eff}}^2$ ($C_F$)")
    axes[0].set_ylabel(r"Ballistic coeff. $\sigma^2(t)/t^2$")
    axes[0].legend(ncol=2, loc="upper center", frameon=True)
    axes[0].grid(alpha=0.25)

    # Panel (b): IPR(80)
    axes[1].semilogy(g_phi, [r["ipr_80"] for r in g_sw], "-o", ms=2.8, lw=1.4, color="#1f77b4", label=r"Grover $C_G$")
    axes[1].semilogy(f_phi, [r["ipr_80"] for r in f_sw], "-s", ms=2.8, lw=1.4, color="#d62728", label=r"Fourier $C_F$")
    axes[1].set_ylabel(r"$\mathrm{IPR}(80)$ (log)")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.25, which="both")

    # Panel (c): Shannon Entropy H(80)
    axes[2].plot(g_phi, [r["entropy_80"] for r in g_sw], "-o", ms=2.8, lw=1.4, color="#1f77b4", label=r"Grover $C_G$")
    axes[2].plot(f_phi, [r["entropy_80"] for r in f_sw], "-s", ms=2.8, lw=1.4, color="#d62728", label=r"Fourier $C_F$")
    axes[2].set_ylabel(r"Shannon Entropy $H(80)$")
    axes[2].set_xlabel(r"Synthetic plaquette flux $\Phi / \pi$")
    axes[2].set_xlim(0.0, 2.0)
    axes[2].set_xticks([0, 1/3, 0.5, 2/3, 1.0, 4/3, 1.5, 5/3, 2.0])
    axes[2].set_xticklabels([r"$0$", r"$1/3$", r"$1/2$", r"$2/3$", r"$1$", r"$4/3$", r"$3/2$", r"$5/3$", r"$2$"])
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig3_flux_phase_diagram")

    # ------------------------------------------------------------------
    # Fig 4: Critical Flux Regimes (t = 120) — 2 x 3 Grid
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.8))
    flux_specs = [("pi_3", r"\Phi = \pi/3"), ("pi_2", r"\Phi = \pi/2"), ("pi", r"\Phi = \pi")]
    for row_idx, (cname, clabel) in enumerate([("grover", "Grover $C_G$"), ("fourier", "Fourier $C_F$")]):
        for col_idx, (fkey, ftex) in enumerate(flux_specs):
            hm = npz[f"hm_{cname}_{fkey}_sym"]
            plot_triangle_heatmap(
                axes[row_idx, col_idx], hm, 120,
                f"{clabel}, ${ftex}$ ($t=120$)", cmap="inferno"
            )
    fig.suptitle(r"High-Resolution Probability Density $\sqrt{P_{120}}$ in Critical Flux Regimes ($|\chi_{\mathrm{sym}}\rangle$)", y=1.01, fontsize=11)
    fig.tight_layout()
    save_fig(fig, "fig4_critical_flux_regimes")


if __name__ == "__main__":
    main()
