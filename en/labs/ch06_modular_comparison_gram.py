#!/usr/bin/env python3
"""Chapter 6 Lab: Modular Bundling, Binomial Tail & Sign-Shuffle Isotropy.

Verifies:
1. Bundling principle counterexample Z_m = 1 - L - 2^q m, G_m = 2^q m:
   unbundled norms blow up in m while bundled |Z_m + G_m| = 1 - L stays put.
2. Exact binomial tail vs exponential-tilt (Chernoff / KL) upper bound and
   partial-slot vs full-monomial dyadic divisibility thresholds.
3. Exact Gram-matrix isotropy E[U^T U] = (||V||_F^2 / D) I_D over the full
   hyperoctahedral group B_D = {+-1}^D x S_D, preserving 2-adic grids.
"""

from __future__ import annotations
import itertools
import math
import numpy as np


def exact_binomial_tail(n: int, eps: float, ell: float) -> float:
    """Compute sum_{j > ell * n} C(n, j) * eps^j * (1 + eps)^(n - j)."""
    j_min = int(math.floor(ell * n)) + 1
    total = 0.0
    for j in range(j_min, n + 1):
        total += math.comb(n, j) * (eps**j) * ((1.0 + eps) ** (n - j))
    return total


def chernoff_tilt_bound(n: int, eps: float, ell: float) -> float:
    """Compute [(eps / ell)^ell * ((1 + eps) / (1 - ell))^(1 - ell)]^n."""
    theta = eps / (1.0 + 2.0 * eps)
    assert theta < ell < 1.0, "Chernoff regime requires theta < ell < 1"
    rate = ((eps / ell) ** ell) * (
        ((1.0 + eps) / (1.0 - ell)) ** (1.0 - ell)
    )
    return rate**n


def main() -> None:
    # 1. Bundling trap counterexample: Z_m = 1 - L - 2^q m, G_m = 2^q m
    b_ce, q_ce, n_ce = 7, 10, 8
    L_ce = 2.0 ** (-b_ce)
    ms = np.array([1, 10, 1000, 100000], dtype=np.int64)
    Z_ms = 1.0 - L_ce - (2**q_ce) * ms.astype(np.float64)
    G_ms = (2**q_ce) * ms.astype(np.float64)
    assert np.allclose(Z_ms + G_ms + L_ce, 1.0, atol=0.0, rtol=0.0)
    assert np.all(np.rint(Z_ms * (2**b_ce)).astype(np.int64) % 1 == 0)
    assert np.all(np.rint(G_ms).astype(np.int64) % (2**q_ce) == 0)

    unbundled_mixed = np.abs(Z_ms) * (L_ce ** (n_ce - 1))
    bundled_norm = np.abs(Z_ms + G_ms)
    assert unbundled_mixed[-1] / unbundled_mixed[0] > 90000.0
    assert np.allclose(bundled_norm, 1.0 - L_ce, atol=0.0, rtol=0.0)
    print(
        f"[Ch06.1] Bundling Counterexample (L=2^-{b_ce}, q={q_ce}): "
        f"unbundled |Z_m L^{n_ce-1}| grows {unbundled_mixed[0]:.2e} -> "
        f"{unbundled_mixed[-1]:.2e}, |Z_m+G_m|={bundled_norm[-1]:.7f}"
    )

    # 2. Binomial tail truncation + full-monomial dyadic valuation threshold
    eps, ell = 2.0 ** (-6), 0.08
    q_val, b_val = 9, 3
    print(
        f"[Ch06.2] Bundled Tail (eps=2^-6, ell={ell}) & "
        f"Dyadic Threshold (q={q_val}, b={b_val}):"
    )
    for n in (40, 80, 120):
        tail_exact = exact_binomial_tail(n=n, eps=eps, ell=ell)
        tail_bound = chernoff_tilt_bound(n=n, eps=eps, ell=ell)
        naive_explosion = (1.0 + eps) ** n - 1.0
        j_max = int(math.floor(ell * n))
        # The full word also pays b bits for each L slot.
        k_thresh = (b_val * n) // (q_val + b_val) + 1
        min_z_copies = n - j_max - (k_thresh - 1)
        assert tail_exact <= tail_bound + 1e-15 and tail_bound < 1.0
        assert q_val * k_thresh - b_val * (n - k_thresh) > 0
        print(
            f"         n={n:3d}: naive={naive_explosion:.3f}, "
            f"tail={tail_exact:.3e} <= bound={tail_bound:.3e}, "
            f"Z_copies>={min_z_copies}/{n}"
        )

    # v2(32^5*(-993/32)^4) = 5, but multiplying L=1/32 consumes all 5 bits.
    partial = 32 * 993**4
    full = partial // 32
    assert partial % 32 == 0 and full % 2 == 1
    local = min(
        96 - j - k
        for j in range(25)
        for k in range(97 - j)
        if 8 * k <= 2 * (96 - j)
    )
    whole = min(
        96 - j - k
        for j in range(25)
        for k in range(97 - j)
        if 8 * k <= 2 * 96
    )
    assert (local, whole) == (54, 48)
    print(f"[Ch06.2] Z minima under partial/full rules = {local}/{whole}")

    # 3. Exact Gram isotropy over B_4 = {+-1}^4 x S_4 (16 * 24 = 384 terms)
    V_int = np.array(
        [
            [3, -1, 0, 5],
            [2, 4, -2, 1],
            [0, 1, 3, -4],
            [-1, 2, 1, 2],
            [4, 0, -1, 3],
        ],
        dtype=np.int64,
    )
    V = V_int.astype(np.float64) / 4.0  # dyadic matrix in 2^-2 Z^{5 x 4}
    D = V.shape[1]
    frob_sq = float(np.sum(V * V))
    gram_accum = np.zeros((D, D), dtype=np.float64)
    count = 0

    for perm in itertools.permutations(range(D)):
        V_perm = V[:, perm]
        for signs in itertools.product((-1.0, 1.0), repeat=D):
            U = V_perm * np.asarray(signs, dtype=np.float64)
            assert abs(float(np.sum(U * U)) - frob_sq) < 1e-13
            u4 = U * 4.0
            assert np.allclose(u4, np.rint(u4), atol=0.0, rtol=0.0)
            gram_accum += U.T @ U
            count += 1

    assert count == (2**D) * math.factorial(D) == 384
    gram_mean = gram_accum / count
    gram_target = (frob_sq / D) * np.eye(D)
    iso_err = float(np.linalg.norm(gram_mean - gram_target, ord="fro"))
    raw_aniso = float(np.linalg.norm(V.T @ V - gram_target, ord="fro"))
    assert iso_err < 1e-13
    print(
        f"[Ch06.3] Hyperoctahedral B_{D} ({count} signed permutations): "
        f"raw_err={raw_aniso:.4f} -> iso_err={iso_err:.2e} -- PASS"
    )


if __name__ == "__main__":
    main()
