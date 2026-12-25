#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OP-2026-06 — Strict Mathematical Invariants Test Suite (T-015).
Compatible with both `pytest` and `python -m unittest`.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from quantum_engine import (
    bloch_matrix,
    coin_fourier,
    coin_grover,
    evolve_classical_pascal,
    evolve_dtqw,
    get_initial_coin,
    step_dtqw,
)
from localization_metrics import compute_layer_metrics, probability_layer


class TestOP202606Invariants(unittest.TestCase):
    def test_01_coin_unitarity(self):
        for coin in (coin_grover(), coin_fourier()):
            err = np.max(np.abs(coin.conj().T @ coin - np.eye(3)))
            self.assertLess(err, 1e-14, f"Coin unitarity error {err}")

    def test_02_evolution_unitarity(self):
        chi_sym = get_initial_coin("sym")
        chi_ch = get_initial_coin("chiral")
        for coin in (coin_grover(), coin_fourier()):
            for phi in (0.0, np.pi / 3.0, np.pi / 2.0, np.pi, 1.234567):
                for chi0 in (chi_sym, chi_ch):
                    psi, _ = evolve_dtqw(40, coin, phi, chi0)
                    norm = float(np.sum(np.abs(psi) ** 2))
                    self.assertLess(abs(norm - 1.0), 1e-12, f"Norm drift {abs(norm-1.0)}")

    def test_03_gauge_invariance_exact(self):
        """Standard gauge vs 'alt' gauge must produce identical P_t(i,j,k) to < 1e-12."""
        chi_sym = get_initial_coin("sym")
        for coin in (coin_grover(), coin_fourier()):
            for phi in (np.pi / 3.0, np.pi / 2.0, np.pi, 2.0 * np.pi / 5.0):
                psi_std, _ = evolve_dtqw(25, coin, phi, chi_sym, gauge="standard")
                psi_alt, _ = evolve_dtqw(25, coin, phi, chi_sym, gauge="alt")
                p_std = probability_layer(psi_std)
                p_alt = probability_layer(psi_alt)
                diff = float(np.max(np.abs(p_std - p_alt)))
                self.assertLess(diff, 1e-12, f"Gauge invariance violated: {diff}")

    def test_04_s3_symmetry_grover_zero_flux(self):
        """For C_G, Phi=0, |chi_sym>, P_t(i,j,k) is invariant under all 6 permutations of (i,j,k)."""
        t = 30
        psi, _ = evolve_dtqw(t, coin_grover(), 0.0, get_initial_coin("sym"))
        prob = probability_layer(psi)
        max_err = 0.0
        for i in range(t + 1):
            for j in range(t + 1 - i):
                k = t - i - j
                p_ref = prob[i, j]
                for a, b in ((i, k), (j, i), (j, k), (k, i), (k, j)):
                    max_err = max(max_err, abs(p_ref - prob[a, b]))
        self.assertLess(max_err, 1e-13, f"S3 symmetry broken: {max_err}")

    def test_05_bloch_matrix_unitarity_and_real_space_equivalence(self):
        """
        Verify two critical facts for q in {1, 2, 3, 4, 6}:
        (a) U(k1, k2; p/q) is strictly 3q x 3q unitary (< 1e-14).
        (b) Applying the real-space operator W_Phi to a finite patch of the exact
            magnetic Bloch eigenstate |k1, k2; v> equals U(k1, k2; p/q) v on every
            interior site to < 1e-12!
        """
        rng = np.random.default_rng(42)
        for coin in (coin_grover(), coin_fourier()):
            for p, q in ((0, 1), (1, 2), (1, 3), (1, 4), (1, 6), (2, 3)):
                phi = 2.0 * np.pi * p / q
                k1, k2 = 0.37, -1.19
                U = bloch_matrix(k1, k2, p, q, coin)
                u_err = float(np.max(np.abs(U.conj().T @ U - np.eye(3 * q))))
                self.assertLess(u_err, 1e-14, f"Bloch U not unitary for {p}/{q}: {u_err}")

                # Build Bloch state on a grid (i, j) in [0..L-1]^2 and apply 1 step of W_Phi
                v = rng.normal(size=3 * q) + 1j * rng.normal(size=3 * q)
                v /= np.linalg.norm(v)
                v_next = U @ v

                L = 2 * q + 4
                psi = np.zeros((L, L, 3), dtype=np.complex128)
                psi_expected = np.zeros((L + 1, L + 1, 3), dtype=np.complex128)

                # Helper: amplitude at (i, j, c) of sum_{r,c} v[3r+c] |k1,k2; r,c>
                # Recall M1^{n1} M2^{n2} |0, r> = e^{i phi (n1*s - n1*(n1-1)/2)} |n1, s - n1>
                # where s = r + n2*q = i + j, n1 = i, n2 = (i+j)//q, r = (i+j)%q.
                def eval_bloch_grid(vec, size):
                    arr = np.zeros((size, size, 3), dtype=np.complex128)
                    for i in range(size):
                        for j in range(size):
                            s = i + j
                            n1 = i
                            n2 = s // q
                            r = s % q
                            phase = np.exp(
                                1j * (k1 * n1 + k2 * n2)
                                + 1j * phi * (n1 * s - 0.5 * n1 * (n1 - 1))
                            )
                            arr[i, j, :] = phase * vec[3 * r : 3 * r + 3]
                    return arr

                psi = eval_bloch_grid(v, L)
                psi_step = step_dtqw(psi, coin, phi, gauge="standard")
                psi_expected = eval_bloch_grid(v_next, L + 1)

                # Check interior sites i in [1..L-1], j in [1..L-1] (unaffected by open boundary)
                diff = float(np.max(np.abs(psi_step[1:L, 1:L, :] - psi_expected[1:L, 1:L, :])))
                self.assertLess(
                    diff,
                    1e-12,
                    f"Real-space W_Phi vs Bloch U mismatch for {p}/{q}: {diff}",
                )

    def test_06_classical_pascal_baseline(self):
        """Classical 3D Pascal satisfies sigma_cl^2(t) = (2/3) * t identically."""
        for t in (10, 30, 60):
            prob = evolve_classical_pascal(t)
            m = compute_layer_metrics(prob, t, is_prob=True)
            self.assertLess(abs(m["norm"] - 1.0), 1e-12)
            self.assertLess(abs(m["msd"] - (2.0 / 3.0) * t), 1e-12)

    def test_07_isospectral_flux_reversal_symmetric_coins(self):
        """For any symmetric coin C = C^T (both C_G and C_F), U(k1,k2;p/q)^T ~ U(k1+Phi,k2;(q-p)/q)."""
        for coin in (coin_grover(), coin_fourier()):
            for p, q in ((1, 2), (1, 3), (1, 4), (1, 6), (2, 5)):
                phi = 2.0 * np.pi * p / q
                k1, k2 = 0.37, -1.19
                ev1 = np.sort(np.angle(np.linalg.eigvals(bloch_matrix(k1, k2, p, q, coin))))
                ev2 = np.sort(np.angle(np.linalg.eigvals(bloch_matrix(k1 + phi, k2, q - p, q, coin))))
                self.assertLess(float(np.max(np.abs(ev1 - ev2))), 1e-13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
