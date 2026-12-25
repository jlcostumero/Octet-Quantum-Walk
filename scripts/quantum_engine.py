#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OP-2026-06 — Core Unitary DTQW Engine & Exact 3q x 3q Magnetic Floquet-Bloch Operator.

Implements:
1. Canonical U(3) coins: 3D Grover (C_G) and 3D Discrete Fourier Transform (C_F).
2. Vectorized layer-by-layer unitary evolution W_Phi = S_Phi (I x C) on Z_{>=0}^3
   (layer t = i + j + k, stored as complex128 array of shape (t+1, t+1, 3)).
3. An independent alternative gauge S_Phi_alt with identical plaquette fluxes +Phi
   on (0,1), (0,2), (1,2) for strict gauge-invariance testing.
4. Classical 3D Pascal random walk baseline (equal 1/3 branching).
5. Exact 3q x 3q magnetic Floquet-Bloch unitary matrix U(k1, k2; p/q) using the
   commuting magnetic translations M1 |i,j> = e^{i Phi j} |i+1, j-1> and M2 |i,j> = |i, j+q>.
6. Analytic weak-limit ballistic coefficient v_eff^2(Phi, chi_0) via exact Bloch
   eigendecomposition and Hellmann-Feynman / unitary derivative group velocities.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def coin_grover() -> np.ndarray:
    """3x3 real symmetric Grover coin C_G."""
    return np.array(
        [
            [-1.0, 2.0, 2.0],
            [2.0, -1.0, 2.0],
            [2.0, 2.0, -1.0],
        ],
        dtype=np.complex128,
    ) / 3.0


def coin_fourier() -> np.ndarray:
    """3x3 unbiased Discrete Fourier Transform coin C_F."""
    w = np.exp(2j * np.pi / 3.0)
    return np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, w, w**2],
            [1.0, w**2, w],
        ],
        dtype=np.complex128,
    ) / np.sqrt(3.0)


def get_coin(name: str) -> np.ndarray:
    name_l = name.lower()
    if name_l in ("grover", "cg", "c_g"):
        return coin_grover()
    if name_l in ("fourier", "cf", "c_f", "dft"):
        return coin_fourier()
    raise ValueError(f"Unknown coin: {name}")


def get_initial_coin(name: str) -> np.ndarray:
    """Standard normalized initial coin states."""
    w = np.exp(2j * np.pi / 3.0)
    name_l = name.lower()
    if name_l in ("sym", "symmetric"):
        return np.array([1.0, 1.0, 1.0], dtype=np.complex128) / np.sqrt(3.0)
    if name_l in ("chiral", "chiral_plus"):
        return np.array([1.0, w, w**2], dtype=np.complex128) / np.sqrt(3.0)
    if name_l in ("chiral_minus",):
        return np.array([1.0, w**2, w], dtype=np.complex128) / np.sqrt(3.0)
    if name_l in ("loc0", "localized", "e0"):
        return np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    raise ValueError(f"Unknown initial coin state: {name}")


def step_dtqw(
    psi: np.ndarray,
    coin: np.ndarray,
    phi: float,
    gauge: str = "standard",
) -> np.ndarray:
    """
    Advance layer state psi of shape (t+1, t+1, 3) to layer t+1 of shape (t+2, t+2, 3).

    Standard gauge (SPEC_02):
      c=0: |i,j,k> -> |i+1,j,k>
      c=1: |i,j,k> -> e^{i phi i} |i,j+1,k>
      c=2: |i,j,k> -> e^{i phi (i+j)} |i,j,k+1>

    Alternative gauge ('symmetric_alt'), obtained by vertex gauge transformation
    |i,j,k>' = e^{i phi (i*j + j*k)} |i,j,k> (Wait: exact same plaquette fluxes +phi
    on (0,1), (0,2), (1,2)!):
      Let chi(i,j,k) = -phi * i * j:
      c=0: e^{-i phi j}
      c=1: e^{i phi i} * e^{-i phi i} = 1
      c=2: e^{i phi (i+j)}
    Check fluxes of 'alt':
      (0,1): (0 then 1: e^{-i phi j} * 1) vs (1 then 0: 1 * e^{-i phi (j+1)}) -> ratio e^{+i phi}
      (0,2): (0 then 2: e^{-i phi j} * e^{i phi (i+1+j)}) vs (2 then 0: e^{i phi (i+j)} * e^{-i phi j}) -> ratio e^{+i phi}
      (1,2): (1 then 2: 1 * e^{i phi (i+j+1)}) vs (2 then 1: e^{i phi (i+j)} * 1) -> ratio e^{+i phi}
    Exact match on all 3 elementary plaquettes!
    """
    t = psi.shape[0] - 1
    # Apply coin operator at every node: psi_tilde[i, j, c] = sum_{c'} C[c, c'] psi[i, j, c']
    psi_c = np.einsum("ab,ijb->ija", coin, psi)

    idx = np.arange(t + 1, dtype=np.float64)
    ii = idx[:, None]
    jj = idx[None, :]

    nxt = np.zeros((t + 2, t + 2, 3), dtype=np.complex128)
    if gauge == "standard":
        nxt[1:, :-1, 0] = psi_c[:, :, 0]
        nxt[:-1, 1:, 1] = np.exp(1j * phi * ii) * psi_c[:, :, 1]
        nxt[:-1, :-1, 2] = np.exp(1j * phi * (ii + jj)) * psi_c[:, :, 2]
    elif gauge == "alt":
        nxt[1:, :-1, 0] = np.exp(-1j * phi * jj) * psi_c[:, :, 0]
        nxt[:-1, 1:, 1] = psi_c[:, :, 1]
        nxt[:-1, :-1, 2] = np.exp(1j * phi * (ii + jj)) * psi_c[:, :, 2]
    else:
        raise ValueError(f"Unknown gauge: {gauge}")
    return nxt


def evolve_dtqw(
    t_max: int,
    coin: np.ndarray,
    phi: float,
    chi0: np.ndarray,
    gauge: str = "standard",
    record_metrics_fn=None,
) -> Tuple[np.ndarray, list]:
    """Evolve DTQW from |0,0,0> x |chi0> up to t = t_max."""
    psi = np.zeros((1, 1, 3), dtype=np.complex128)
    psi[0, 0, :] = chi0 / np.linalg.norm(chi0)
    history = []
    if record_metrics_fn is not None:
        history.append(record_metrics_fn(psi, 0))
    for t in range(1, t_max + 1):
        psi = step_dtqw(psi, coin, phi, gauge=gauge)
        if record_metrics_fn is not None:
            history.append(record_metrics_fn(psi, t))
    return psi, history


def evolve_classical_pascal(t_max: int) -> np.ndarray:
    """Classical 3D Pascal random walk probability distribution P_t(i,j) at layer t_max."""
    prob = np.zeros((1, 1), dtype=np.float64)
    prob[0, 0] = 1.0
    for t in range(1, t_max + 1):
        nxt = np.zeros((t + 1, t + 1), dtype=np.float64)
        p3 = prob / 3.0
        nxt[1:, :-1] += p3
        nxt[:-1, 1:] += p3
        nxt[:-1, :-1] += p3
        prob = nxt
    return prob


def bloch_matrix(
    k1: float,
    k2: float,
    p: int,
    q: int,
    coin: np.ndarray,
) -> np.ndarray:
    """
    Exact 3q x 3q magnetic Floquet-Bloch unitary matrix U(k1, k2; p/q) for Phi = 2*pi*p/q.

    Basis ordering: index = 3*r + c, with r in {0, ..., q-1} and c in {0, 1, 2}.
    Bloch kets satisfy:
      M1 |k1, k2; r, c> = e^{-i k1} |k1, k2; r, c>,  where M1 |i,j> = e^{i Phi j} |i+1, j-1>
      M2 |k1, k2; r, c> = e^{-i k2} |k1, k2; r, c>,  where M2 |i,j> = |i, j+q>
    """
    phi = 2.0 * np.pi * p / q
    dim = 3 * q
    S = np.zeros((dim, dim), dtype=np.complex128)
    e_mk1 = np.exp(-1j * k1)
    e_mk2 = np.exp(-1j * k2)

    for r in range(q):
        r_next = (r + 1) % q
        wrap = e_mk2 if (r == q - 1) else 1.0
        # c = 0: r -> r+1 (mod q), phase e^{-i phi (r+1)} e^{-i k1} * wrap
        S[3 * r_next + 0, 3 * r + 0] = np.exp(-1j * phi * (r + 1)) * e_mk1 * wrap
        # c = 1: r -> r+1 (mod q), phase wrap
        S[3 * r_next + 1, 3 * r + 1] = wrap
        # c = 2: r -> r, phase e^{i phi r}
        S[3 * r + 2, 3 * r + 2] = np.exp(1j * phi * r)

    # Apply block-diagonal coin I_q x C
    C_full = np.kron(np.eye(q, dtype=np.complex128), coin)
    return S @ C_full


def bloch_matrix_and_derivs(
    k1: float,
    k2: float,
    p: int,
    q: int,
    coin: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return U(k1, k2; p/q) and its exact partial derivatives dU/dk1, dU/dk2."""
    phi = 2.0 * np.pi * p / q
    dim = 3 * q
    S = np.zeros((dim, dim), dtype=np.complex128)
    dS_dk1 = np.zeros((dim, dim), dtype=np.complex128)
    dS_dk2 = np.zeros((dim, dim), dtype=np.complex128)

    e_mk1 = np.exp(-1j * k1)
    e_mk2 = np.exp(-1j * k2)

    for r in range(q):
        r_next = (r + 1) % q
        is_wrap = (r == q - 1)
        wrap = e_mk2 if is_wrap else 1.0

        val0 = np.exp(-1j * phi * (r + 1)) * e_mk1 * wrap
        S[3 * r_next + 0, 3 * r + 0] = val0
        dS_dk1[3 * r_next + 0, 3 * r + 0] = -1j * val0
        if is_wrap:
            dS_dk2[3 * r_next + 0, 3 * r + 0] = -1j * val0

        S[3 * r_next + 1, 3 * r + 1] = wrap
        if is_wrap:
            dS_dk2[3 * r_next + 1, 3 * r + 1] = -1j * wrap

        S[3 * r + 2, 3 * r + 2] = np.exp(1j * phi * r)

    C_full = np.kron(np.eye(q, dtype=np.complex128), coin)
    return S @ C_full, dS_dk1 @ C_full, dS_dk2 @ C_full


def barycentric_speed_sq_from_ij(vi: np.ndarray, vj: np.ndarray) -> np.ndarray:
    """
    Convert 2D velocity (vi, vj) in layer coordinates (where vk = 1 - vi - vj)
    into squared Euclidean speed in 2D barycentric equilateral coordinates (u, v)
    centered at (1/3, 1/3, 1/3).

    Convention (unit triangle side = 1):
      u = (i - j) / sqrt(2) ... Wait: let's match standard equilateral triangle
      vertices at (1,0,0), (0,1,0), (0,0,1) in R^3:
      |(i - t/3, j - t/3, k - t/3)|^2 = (i - t/3)^2 + (j - t/3)^2 + (k - t/3)^2
      For classical 3D Pascal (i,j,k ~ Multinomial(t; 1/3,1/3,1/3)):
        E[(i - t/3)^2] = t * (1/3)*(2/3) = (2/9) t
        Sum over 3 coords = (2/3) t.
      So using the exact isometric projection of the simplex {(i,j,k): i+j+k=t}
      onto R^2 gives u^2 + v^2 = (i - t/3)^2 + (j - t/3)^2 + (k - t/3)^2!
    """
    vk = 1.0 - vi - vj
    return (vi - 1.0 / 3.0) ** 2 + (vj - 1.0 / 3.0) ** 2 + (vk - 1.0 / 3.0) ** 2


def analytic_bloch_veff_sq(
    p: int,
    q: int,
    coin: np.ndarray,
    chi0: np.ndarray,
    nk: int = 64,
) -> dict:
    """
    Compute the exact weak-limit ballistic coefficient v_eff^2(p/q, chi0) = lim_{t->inf} sigma^2(t)/t^2
    and spectral band statistics on an nk x nk uniform grid in [-pi, pi)^2.

    Uses the exact unitary Hellmann-Feynman relation for U |phi> = lam |phi> (lam = e^{-i omega}):
      d(omega)/dk_a = i * lam^* * <phi | (dU/dk_a) | phi>.
    For degenerate eigenvalues, uses the exact trace of the projected velocity operator
    on the degenerate eigenspace (so degeneracies are handled without numerical breakdown!).
    """
    ks = np.linspace(-np.pi, np.pi, nk, endpoint=False)
    # Initial state |0, 0> x |chi0> has projection onto |k1, k2; r=0, c> equal to chi0[c] (r=0 only)
    psi0_bloch = np.zeros(3 * q, dtype=np.complex128)
    psi0_bloch[:3] = chi0 / np.linalg.norm(chi0)

    veff_sq_accum = 0.0
    max_speed = 0.0
    min_band_width = np.inf
    band_omegas = np.zeros((nk, nk, 3 * q), dtype=np.float64)

    # Note: for U unitary, V_a = i U^dagger (dU/dk_a) is strictly Hermitian!
    # Its eigenvalues in each eigen-subspace of U are the exact group velocities d(omega)/dk_a.
    # For the weak limit (Grimmett-Janson-Scudo / Konno):
    #   lim_{t->inf} E[|X_t/t - (1/3,1/3,1/3)|^2]
    #   = (1/N_k^2) sum_{k} sum_{m} |<phi_m | psi0>|^2 * |v_m(k) - (1/3,1/3,1/3)|^2
    # where v_m(k) is evaluated in the eigenbasis of the projected Hermitian velocity operators
    # if bands are non-degenerate, or more generally via block projection onto eigenspaces of U.
    for a1, k1 in enumerate(ks):
        for a2, k2 in enumerate(ks):
            U, dU1, dU2 = bloch_matrix_and_derivs(k1, k2, p, q, coin)
            # Hermitian velocity operators in (k1, k2)
            V1 = 1j * (U.conj().T @ dU1)
            V2 = 1j * (U.conj().T @ dU2)
            # Convert to physical (i, j) velocity operators:
            # Vi = V1, Vj = -V1 + q * V2
            Vi = V1
            Vj = -V1 + q * V2
            # Centered barycentric velocity operators (3 components summing to 0)
            I_mat = np.eye(3 * q, dtype=np.complex128)
            Di = Vi - (1.0 / 3.0) * I_mat
            Dj = Vj - (1.0 / 3.0) * I_mat
            Dk = (2.0 / 3.0) * I_mat - Vi - Vj

            evals, evecs = np.linalg.eig(U)
            # Unitary eigenvectors may need orthonormalization only if degenerate;
            # use Schur decomposition (always strictly orthonormal!) or eig + check
            omegas = -np.angle(evals)
            order = np.argsort(omegas)
            omegas = omegas[order]
            evals = evals[order]
            evecs = evecs[:, order]
            band_omegas[a1, a2, :] = omegas

            # Group into eigenspaces (tolerance 1e-9) to handle exact degeneracies cleanly
            # On each eigenspace P_E, the weak-limit contribution is <psi0 | P_E (Di P_E Di + Dj P_E Dj + Dk P_E Dk) P_E | psi0>
            # (this is the exact Grimmett-Janson-Scudo / Ahlbrecht et al. formula for arbitrary degeneracy!).
            visited = np.zeros(3 * q, dtype=bool)
            for idx in range(3 * q):
                if visited[idx]:
                    continue
                cluster = [idx]
                visited[idx] = True
                for jdx in range(idx + 1, 3 * q):
                    if not visited[jdx] and abs(evals[jdx] - evals[idx]) < 1e-8:
                        cluster.append(jdx)
                        visited[jdx] = True
                # Orthonormal basis Q for this eigenspace
                Q, _ = np.linalg.qr(evecs[:, cluster])
                c_proj = Q.conj().T @ psi0_bloch  # projection of psi0 into eigenspace
                # Projected velocity matrices inside eigenspace
                di_b = Q.conj().T @ Di @ Q
                dj_b = Q.conj().T @ Dj @ Q
                dk_b = Q.conj().T @ Dk @ Q
                # Contribution: ||di_b c_proj||^2 + ||dj_b c_proj||^2 + ||dk_b c_proj||^2
                contrib = (
                    np.vdot(di_b @ c_proj, di_b @ c_proj).real
                    + np.vdot(dj_b @ c_proj, dj_b @ c_proj).real
                    + np.vdot(dk_b @ c_proj, dk_b @ c_proj).real
                )
                veff_sq_accum += contrib
                # Track max group speed across all bands
                spd_mat = di_b @ di_b + dj_b @ dj_b + dk_b @ dk_b
                ev_spd = np.linalg.eigvalsh(spd_mat)
                max_speed = max(max_speed, float(np.sqrt(max(0.0, ev_spd[-1]))))

    veff_sq = veff_sq_accum / (nk * nk)
    # Band widths (note: sorted by omega in (-pi, pi], so check circular span carefully)
    widths = []
    for m in range(3 * q):
        vals = band_omegas[:, :, m].ravel()
        widths.append(float(np.max(vals) - np.min(vals)))
    min_band_width = min(widths)

    return {
        "p": p,
        "q": q,
        "phi": 2.0 * np.pi * p / q,
        "veff_sq": float(veff_sq),
        "max_bary_speed": float(max_speed),
        "min_band_width": float(min_band_width),
        "max_band_width": float(max(widths)),
        "band_widths": widths,
        "nk": nk,
    }
