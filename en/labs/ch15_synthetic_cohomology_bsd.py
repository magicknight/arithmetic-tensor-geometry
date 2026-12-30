#!/usr/bin/env python3
"""Part IV: matrix identities, inverse problems, point counts, heights."""

from __future__ import annotations
import itertools
import math
import numpy as np


def forest_matching_sum(
    widths: np.ndarray, edges: list[tuple[int, int, float]]
) -> float:
    """Evaluate sum_{J in M(F)} (-1)^|J| prod_{e in J} E_e prod_{v} w_v."""
    n = len(widths)
    total = float(np.prod(widths))  # empty matching J = {}
    for k in range(1, n // 2 + 1):
        for comb in itertools.combinations(edges, k):
            used: set[int] = set()
            valid = True
            e_prod = 1.0
            for u, v, e_val in comb:
                if u in used or v in used:
                    valid = False
                    break
                used.add(u)
                used.add(v)
                e_prod *= e_val
            if valid:
                rem_w = 1.0
                for idx in range(n):
                    if idx not in used:
                        rem_w *= float(widths[idx])
                total += ((-1.0) ** k) * e_prod * rem_w
    return total


def count_weierstrass_fp(
    coeffs: tuple[int, int, int, int, int], p: int
) -> int:
    """Exact #E(F_p) (with point at infinity) on a Weierstrass model."""
    a1, a2, a3, a4, a6 = coeffs
    xs = np.arange(p, dtype=np.int64)[:, None]
    ys = np.arange(p, dtype=np.int64)[None, :]
    lhs = (ys * ys + a1 * xs * ys + a3 * ys) % p
    rhs = (xs * xs * xs + a2 * xs * xs + a4 * xs + a6) % p
    return int(np.sum(lhs == rhs)) + 1


def legendre_symbol(a: int, p: int) -> int:
    """Compute Legendre symbol (a / p) for an odd prime p."""
    r = pow(a % p, (p - 1) // 2, p)
    return -1 if r == p - 1 else r


def recover_known(gamma, weights, shifts, energies):
    """Estimate multiplicities given known frequencies and weights."""
    cos_mat = np.cos(shifts[:, None] * gamma[None, :])
    A = 2.0 * (1.0 + cos_mat) * weights[None, :]
    m, _, rank, sv = np.linalg.lstsq(A, energies, rcond=None)
    if rank < len(gamma) or sv[-1] <= 1e-14:
        raise ValueError("measurements do not identify all multiplicities")
    return m, sv[-1], sv[0] / sv[-1], np.max(np.abs(A @ m - energies))


def compare_precision(variance: float) -> float:
    gamma = np.array([1.7, 3.1, 4.8])
    truth = np.array([1.0, 3.0, 2.0])
    weights = np.exp(variance * (0.25 - gamma * gamma))
    shifts = np.array([0.0, 0.45, 0.90, 1.35])
    obs = []
    for u in shifts:
        terms = truth * weights * 2.0 * (1.0 + np.cos(u * gamma))
        coupling = math.sqrt(float(np.sum(terms)))
        mat = [[0.0, coupling], [coupling, 7.3]]
        obs.append(-float(np.linalg.det(mat)))
    m, smin, cond, resid = recover_known(
        gamma, weights, shifts, np.asarray(obs)
    )
    err = np.max(np.abs(m - truth))
    print(
        f"[Ch15.2] variance={variance:g}, cond={cond:.4g}, "
        f"smallest={smin:.3g}, residual={resid:.3g}, "
        f"max_abs_error={err:.3g}"
    )
    if variance == 0.25:
        np.testing.assert_allclose(m, truth, atol=1e-11, rtol=0.0)
    return float(cond)


def main() -> None:
    # 1. 5-axis tree matching determinant vs 3-cycle triangle interference
    w5 = np.array([2.4, -1.1, 3.2, 1.5, 0.8], dtype=np.float64)
    tree_edges = [(0, 1, 0.49), (1, 2, 0.81), (2, 3, 0.36), (2, 4, 0.64)]
    M_tree = np.diag(w5).copy()
    for u, v, e_val in tree_edges:
        M_tree[u, v] = M_tree[v, u] = math.sqrt(e_val)
    det_tree = float(np.linalg.det(M_tree))
    match_tree = forest_matching_sum(w5, tree_edges)
    assert abs(det_tree - match_tree) < 1e-12

    # 3-cycle counterexample: edges (0,1), (1,2), (2,0) all active
    w3 = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    e12, e23, e31 = 1.0, 2.25, 4.0
    tri_edges = [(0, 1, e12), (1, 2, e23), (2, 0, e31)]
    M_tri = np.array(
        [
            [w3[0], math.sqrt(e12), math.sqrt(e31)],
            [math.sqrt(e12), w3[1], math.sqrt(e23)],
            [math.sqrt(e31), math.sqrt(e23), w3[2]],
        ],
        dtype=np.float64,
    )
    det_tri = float(np.linalg.det(M_tri))
    match_tri = forest_matching_sum(w3, tri_edges)
    loop_excess = 2.0 * math.sqrt(e12 * e23 * e31)
    assert abs((det_tri - match_tri) - loop_excess) < 1e-12
    print(
        f"[Ch15.1] 5-Axis Tree det={det_tree:.6f} == "
        f"matching={match_tree:.6f}; 3-Cycle det={det_tri:.4f} vs "
        f"matching={match_tri:.4f} (loop +{loop_excess:.4f})"
    )

    # Cycles remain possible even when two numerical values agree.
    graph = [
        (0, 1, 1.0),
        (1, 2, 1.0),
        (0, 2, 1.0),
        (2, 3, 1.0),
        (3, 4, 1.0),
    ]
    for last in (1.0, 2.0):
        widths = np.array([2.0, 2.0, 2.0, 1.0, last])
        matrix = np.diag(widths)
        for i, j, value in graph:
            matrix[i, j] = matrix[j, i] = value
        reference = forest_matching_sum(widths, graph)
        det_m = float(np.linalg.det(matrix))
        assert abs(det_m - reference - 2.0 * (last - 1.0)) < 1e-12

    # 2. Negative control and two measurements from Exercise 13.2.
    try:
        recover_known(
            np.ones(1), np.ones(1), np.array([np.pi]), np.zeros(1)
        )
    except ValueError:
        pass
    else:
        raise AssertionError("zero measurement supplied no information")
    m, *_ = recover_known(
        np.array([np.pi / 2.0, np.pi]),
        np.ones(2),
        np.array([0.0, 1.0]),
        np.array([20.0, 6.0]),
    )
    np.testing.assert_allclose(m, [3.0, 2.0], atol=1e-12, rtol=0.0)
    cond1, cond2 = compare_precision(1.0), compare_precision(0.25)
    assert cond1 > cond2

    # 3. Exact F_p point counts & quadratic twists on 389a1:
    # y^2 + y = x^3 + x^2 - 2x -> Y^2 = X^3 + 4X^2 - 32X + 16
    e389_min = (0, 1, 1, -2, 0)
    assert count_weierstrass_fp(e389_min, 5) == 9  # L_5(E, 1)^(-1) = 9/5
    e389_short = (0, 4, 0, -32, 16)
    e389_twist_m1 = (0, -4, 0, -32, -16)  # twist D = -1
    e389_twist_m2 = (0, -8, 0, -128, -128)  # twist D = -2
    counts = [
        count_weierstrass_fp(curve, 3)
        for curve in (e389_min, e389_twist_m2, e389_twist_m1)
    ]
    assert counts == [6, 6, 2]
    assert 9 * counts[2] ** 2 == counts[0] * counts[1]
    assert count_weierstrass_fp(e389_min, 7) == 13
    good_primes = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
    for p in good_primes:
        ap_min = p + 1 - count_weierstrass_fp(e389_min, p)
        ap_short = p + 1 - count_weierstrass_fp(e389_short, p)
        ap_tw = p + 1 - count_weierstrass_fp(e389_twist_m1, p)
        ap_tw2 = p + 1 - count_weierstrass_fp(e389_twist_m2, p)
        assert ap_min == ap_short
        assert abs(ap_min) <= 2.0 * math.sqrt(p) + 1e-12
        assert ap_tw == legendre_symbol(-1, p) * ap_short
        assert ap_tw2 == legendre_symbol(-2, p) * ap_short
    print(
        f"[Ch15.3] Curve 389a1: #E(F_5)=9 (inverse factor 9/5), "
        f"U_3(1)=1/9, twists verified on {len(good_primes)} primes"
    )

    # 4. Split-torus period-height shear & Adelic Lie-volume cancellation
    omega_plus, h_nt, m_aux, c_inf = 2.49021, 0.30599, 6, 2
    for k_path in (-3, 0, 5):
        P_G = np.array(
            [
                [omega_plus, 0.71 + k_path * omega_plus],
                [0.0, -2.0 * m_aux * h_nt],
            ]
        )
        selmer_scale = c_inf / (2.0 * m_aux)
        lhs = abs(float(np.linalg.det(P_G))) * selmer_scale
        assert abs(lhs - (c_inf * omega_plus) * h_nt) < 1e-12

    # Global Lie basis change Phi in GL_2(Q) with det(Phi) = 39/35
    det_num, det_den = 39, 35  # active primes: 3, 5, 7, 13
    adelic_vol_sum = math.log2(det_num / det_den)
    for p in (2, 3, 5, 7, 11, 13, 17):
        vp = 0
        tn, td = det_num, det_den
        while tn % p == 0:
            tn //= p
            vp += 1
        while td % p == 0:
            td //= p
            vp -= 1
        adelic_vol_sum += -vp * math.log2(float(p))
    assert abs(adelic_vol_sum) < 1e-13
    print(
        f"[Ch15.4] Split-Torus m-cancellation & Adelic Lie-Volume "
        f"sum={adelic_vol_sum:.2e} -- PASS"
    )


if __name__ == "__main__":
    main()
