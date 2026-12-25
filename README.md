# Three-State Chiral Quantum Walks with Uniform Plaquette Flux on the (2+1)D Directed Cubic Lattice

**Study ID:** `OP-2026-06` (Octet-Pascal-Research Cluster)  
**Author:** José Luis Costumero Burgos ([ORCID: 0009-0009-6913-6954](https://orcid.org/0009-0009-6913-6954))  
**Derived from:** `OP-2026-01` ([DOI: 10.5281/zenodo.25465861](https://doi.org/10.5281/zenodo.25465861))

## Overview

This repository contains the complete reproducible codebase, exact Floquet–Bloch spectral solver, datasets, verification suite, and LaTeX manuscript for **`OP-2026-06`**, analyzing three-state unitary discrete-time quantum walks ($C_G$ Grover and $C_F$ Fourier coins) with uniform synthetic Peierls plaquette flux $\Phi \in [0, 2\pi)$ on the $(2+1)$D directed cubic lattice.

### Key Results
- **Exact $U(3q)$ Magnetic Cell Reduction (`[THEOREM]`):** The diagonal magnetic translation $M_1 |i,j\rangle = e^{i\Phi j}|i+1, j-1\rangle$ commutes identically with $W_\Phi$, reducing the naive $q \times q$ cell to exact size $q$ ($U(k_1, k_2; p/q) \in U(3q)$) for all rational fluxes $\Phi = 2\pi p/q$.
- **Isospectral Flux-Reversal Symmetry (`[THEOREM]`):** For any symmetric coin $C = C^T$ (both $C_G$ and $C_F$), $U(k_1, k_2; p/q)^T$ is unitarily similar to $U(k_1 + \Phi, k_2; (q-p)/q)$, guaranteeing exact $\Phi \leftrightarrow 2\pi - \Phi$ symmetry of the quasienergy DOS and unpolarized covariance tensor.
- **No Exact Flat Bands within $1 \le q \le 24$ (`[COMPUTATIONAL]`):** Using a branch-cut-free unit-circle eigenvalue-drift criterion across all 180 distinct coprime rational fluxes $1 \le q \le 24$, both $C_G$ and $C_F$ exhibit 0 exact flat bands.
- **Principal-Axis Anisotropy along $\mathbf{B}_\parallel$ vs. Exact Isotropy at $\Phi = \pi$:** For $\Phi \notin \{0, \pi\}$, the unpolarized covariance tensor is diagonal along $\hat{\mathbf{e}}_B = \frac{1}{\sqrt{6}}(1,-2,1)$ (anisotropy ratios $17.0:1$ at $2\pi/3$, $314.6:1$ at $\pi/2$, and $17{,}423:1$ at $\pi/3$ for $C_G$), while $\Phi = \pi$ restores exact $S_3$ isotropy ($1.0:1$, $\mathbf{B}_\parallel \equiv \mathbf{0} \pmod{2\pi}$).
- **Bloch Weak-Limit Agreement:** Real-space evolution up to $t=160$ matches the analytic Bloch weak limit to within `0.74%`.

## Repository Structure
- `scripts/quantum_engine.py` — Unitary DTQW engine (two independent gauges), classical Pascal baseline, and exact $3q \times 3q$ Floquet–Bloch matrix.
- `scripts/localization_metrics.py` — Barycentric MSD, IPR, Shannon entropy, and scaling exponent.
- `scripts/run_t020_full.py` — Full Hofstadter butterfly ($q \le 24$), 69-point flux sweep, Bloch convergence ($t \le 160$), and critical regimes.
- `scripts/make_figures.py` — Generates all 4 vector figures in `publication/figures/`.
- `scripts/audit_t030.py` — Independent sparse-dictionary recalculation (`diff <= 4.44e-16`), 1:1 citation check, and SHA-256 `publication/manifest.json`.
- `tests/test_invariants.py` — 6/6 strict mathematical invariants (unitarity, gauge invariance, $S_3$ symmetry, real-space $\leftrightarrow$ Bloch $U(3q)$ equivalence).
- `data/` — JSON summary datasets (`pilot_t015_summary.json`, `t020_results.json`).
- `publication/` — LaTeX manuscript (`paper_op2026_06.tex`), bibliography (`references.bib`), SSOT macros (`metrics_macros.tex`), figures, and SHA-256 `manifest.json`.

## Quick Reproduction
```bash
python -m unittest tests/test_invariants.py -v
python scripts/run_t020_full.py
python scripts/make_figures.py
python scripts/audit_t030.py
```
