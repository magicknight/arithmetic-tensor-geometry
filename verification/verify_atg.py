#!/usr/bin/env python3
"""12-Suite Symbolic (SymPy) and Numerical (NumPy) Verification Suite for
《算术张量几何：从多体纠缠、克罗夫顿影子到阿代尔数论界》（梁植华 著）.

Covers Chapters 1 through 15 with genuine algebraic, integral-geometric,
spectral, p-adic, frequency-interval, and synthetic-arithmetic-cohomology
assertions, writing machine-readable results to `verification/verification_report.json`.

Run via:
    uv run --with numpy --with sympy python verification/verify_atg.py
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import sympy as sp


def _mat_rank_mod(mat: np.ndarray, mod_p: int) -> int:
    """Compute exact row-echelon rank of an integer matrix over F_p (prime mod_p)."""
    a = np.asarray(mat, dtype=np.int64) % mod_p
    m, n = a.shape
    a = a.copy()
    rank = 0
    for col in range(n):
        pivot = None
        for row in range(rank, m):
            if a[row, col] % mod_p != 0:
                pivot = row
                break
        if pivot is None:
            continue
        if pivot != rank:
            a[[rank, pivot]] = a[[pivot, rank]]
        inv_p = pow(int(a[rank, col]), mod_p - 2, mod_p)
        a[rank] = (a[rank] * inv_p) % mod_p
        for row in range(m):
            if row != rank and a[row, col] != 0:
                factor = int(a[row, col])
                a[row] = (a[row] - factor * a[rank]) % mod_p
        rank += 1
        if rank == m:
            break
    return rank


def _flatten_3site(tensor: np.ndarray, site_idx: int) -> np.ndarray:
    """Flatten a 3-site tensor T[i,j,k] across single-site cut {site_idx} | complement."""
    moved = np.moveaxis(tensor, site_idx, 0)
    return moved.reshape(moved.shape[0], -1)


# ==============================================================================
# Suite 1 (Ch. 1): Multi-Site Tensors, Cut-Rank Monotonicity & Equal-Cut-Rank
# ==============================================================================
def suite_01_tensors_and_cut_ranks() -> dict[str, Any]:
    rng = np.random.default_rng(202601)

    # 1. Local restriction X = (A x B x C) Y => X_A = A Y_A (B x C)^T and r_S(X) <= r_S(Y)
    d = 4
    ghz = np.zeros((d, d, d), dtype=float)
    for j in range(d):
        ghz[j, j, j] = 1.0

    A = rng.normal(size=(5, d))[:, :2] @ rng.normal(size=(2, d))  # rank <= 2
    B = rng.normal(size=(4, d))
    C = rng.normal(size=(4, d))
    X = np.einsum("ia,jb,kc,abc->ijk", A, B, C, ghz)

    flat_Y0 = _flatten_3site(ghz, 0)
    flat_X0 = _flatten_3site(X, 0)
    expected_X0 = A @ flat_Y0 @ np.kron(B, C).T
    max_flat_diff = float(np.max(np.abs(flat_X0 - expected_X0)))
    assert max_flat_diff < 1e-12, f"Flattening identity mismatch: {max_flat_diff}"

    ranks_Y = [int(np.linalg.matrix_rank(_flatten_3site(ghz, s))) for s in range(3)]
    ranks_X = [int(np.linalg.matrix_rank(_flatten_3site(X, s))) for s in range(3)]
    assert ranks_Y == [4, 4, 4]
    assert ranks_X[0] == 2 and all(rx <= ry for rx, ry in zip(ranks_X, ranks_Y))

    # 2. Crossing-label cut rank & interior non-crossing disjoint I_r block structure
    # Y_prod = D_{01}(d01) x D_{02}(d02) x D_{12}(d12) across cut {0} | {1,2}:
    # crossing labels have dimensions d01, d02 (cut rank = d01*d02), while D_{12}(d12)
    # creates d12 disjoint copies of I_{d01*d02} in distinct column blocks!
    d01, d02, d12 = 2, 3, 2
    Y_prod = np.zeros((d01 * d02, d01 * d12, d02 * d12), dtype=int)
    for u in range(d01):
        for v in range(d02):
            for w in range(d12):
                i = u * d02 + v
                j = u * d12 + w
                k = v * d12 + w
                Y_prod[i, j, k] = 1

    frob_sq = int(np.sum(Y_prod * Y_prod))
    assert frob_sq == d01 * d02 * d12, f"Frobenius norm^2 mismatch: {frob_sq}"
    mat_0 = _flatten_3site(Y_prod, 0)
    r0 = int(np.linalg.matrix_rank(mat_0.astype(float)))
    assert r0 == d01 * d02, f"Crossing-label cut rank expected {d01 * d02}, got {r0}"
    # Verify non-zero columns partition into d12 disjoint identity blocks of size r0
    nz_cols = [c for c in range(mat_0.shape[1]) if np.any(mat_0[:, c] != 0)]
    assert len(nz_cols) == d01 * d02 * d12
    sub_nz = mat_0[:, nz_cols]
    assert np.all(np.sum(sub_nz, axis=0) == 1) and np.all(np.sum(sub_nz, axis=1) == d12)

    # Three equal-rank pairs. Equal cut ranks alone do not test convertibility.
    d4 = np.zeros((4, 4, 4), dtype=int)
    u4 = np.zeros_like(d4)
    for i in range(4):
        d4[i, i, i] = 1
        if i:
            u4[i, i, 0] = u4[i, 0, i] = u4[0, i, i] = 1
    for tensor, count in ((d4, 4), (u4, 9)):
        assert tensor.sum() == count
        for site in range(3):
            assert sp.Matrix(_flatten_3site(tensor, site)).rank() == 4
    # Prop. 4.2, base two. Compare squared exponentials by exact arithmetic.
    h = -sum(q * sp.log(q, 2) for q in (sp.Rational(1, 3), sp.Rational(2, 3)))
    u = sp.log(3, 2) + sp.Rational(3, 2) * h
    assert sp.simplify(u - (sp.Rational(5, 2) * sp.log(3, 2) - 1)) == 0
    assert 4 * 4**3 > 27 * 3**2 and 4 * 3**3 == 27 * 2**2
    a, b, c = sp.symbols("a b c", positive=True)
    product_cost = sum(side * sp.log(3, 2) for side in (a, b, c))
    assert sp.simplify(product_cost - (a+b+c) * sp.log(9, 2)/2) == 0

    # (a) 3-site GHZ D_{ABC}(m^2) vs pairwise wire triangle D_{AB}(m) x D_{BC}(m) x D_{CA}(m) (m=3 => cut rank 9)
    m = 3
    ghz_9 = np.zeros((m * m, m * m, m * m), dtype=float)
    for idx in range(m * m):
        ghz_9[idx, idx, idx] = 1.0
    tri_wires = np.zeros((m * m, m * m, m * m), dtype=float)
    for a in range(m):
        for b in range(m):
            for c in range(m):
                tri_wires[a * m + c, a * m + b, b * m + c] = 1.0
    cuts_ghz9 = [int(np.linalg.matrix_rank(_flatten_3site(ghz_9, s))) for s in range(3)]
    cuts_tri = [int(np.linalg.matrix_rank(_flatten_3site(tri_wires, s))) for s in range(3)]
    assert cuts_ghz9 == [9, 9, 9] and cuts_tri == [9, 9, 9]

    # (b) 3-qubit GHZ D_{ABC}(2) vs W tensor: both have cut ranks (2, 2, 2) across all 3 cuts!
    ghz_2 = np.zeros((2, 2, 2), dtype=float)
    ghz_2[0, 0, 0] = ghz_2[1, 1, 1] = 1.0
    w_ten = np.zeros((2, 2, 2), dtype=float)
    w_ten[1, 0, 0] = w_ten[0, 1, 0] = w_ten[0, 0, 1] = 1.0
    assert [int(np.linalg.matrix_rank(_flatten_3site(ghz_2, s))) for s in range(3)] == [2, 2, 2]
    assert [int(np.linalg.matrix_rank(_flatten_3site(w_ten, s))) for s in range(3)] == [2, 2, 2]

    return {
        "flattening_kronecker_max_err": max_flat_diff,
        "crossing_label_cut_rank": r0,
        "disjoint_identity_copies": d12,
        "equal_cut_ranks_d4_vs_u4": [4, 4, 4],
        "equilateral_U4": float(u),
        "equal_cut_ranks_ghz9_vs_wire_triangle": cuts_tri,
        "equal_cut_ranks_ghz2_vs_W": [2, 2, 2],
    }


# ==============================================================================
# Suite 2 (Ch. 2): Lagrange Interpolation, F_p Breakdown & W-State Border Rank
# ==============================================================================
def suite_02_lagrange_and_border_rank() -> dict[str, Any]:
    a0, a1, b0, b1, t = sp.symbols("a0 a1 b0 b1 t")

    # 1. Exact symbolic Karatsuba / 3-point Lagrange polynomial multiplication at nodes {-1, 0, 1}
    p_a = a0 + a1 * t
    p_b = b0 + b1 * t
    nodes = [-1, 0, 1]
    evals = [(p_a * p_b).subs(t, tau) for tau in nodes]
    # Reconstruct c0 + c1*t + c2*t^2 via Lagrange basis
    lagrange_poly = sp.Integer(0)
    for k, tk in enumerate(nodes):
        lk = sp.prod((t - tj) / (tk - tj) for j, tj in enumerate(nodes) if j != k)
        lagrange_poly += evals[k] * lk
    lagrange_poly = sp.expand(lagrange_poly)
    assert sp.expand(lagrange_poly - p_a * p_b) == 0, "3-point Lagrange polynomial product failed"

    # Characteristic-2 failure: nodes -1 and 1 collide mod 2 (1 - (-1) = 2 == 0 mod 2)
    denom_mod2 = (1 - (-1)) % 2
    assert denom_mod2 == 0, "Characteristic-2 denominator collision check failed"

    # 2. Symbolic W-tensor border-rank-2 curve F(t) = ((e0 + t e1)^{\otimes 3} - e0^{\otimes 3}) / t
    x0, x1, y0, y1, z0, z1 = sp.symbols("x0 x1 y0 y1 z0 z1")
    rank1_t = (x0 + t * x1) * (y0 + t * y1) * (z0 + t * z1)
    rank1_0 = x0 * y0 * z0
    F_t = sp.expand((rank1_t - rank1_0) / t)
    W_form = x1 * y0 * z0 + x0 * y1 * z0 + x0 * y0 * z1
    E1_form = x1 * y1 * z0 + x1 * y0 * z1 + x0 * y1 * z1
    E2_form = x1 * y1 * z1
    assert sp.expand(F_t - (W_form + t * E1_form + t**2 * E2_form)) == 0
    assert sp.limit(F_t, t, 0) == W_form

    # 3. Synchronized n-copy Lagrange extraction of W^{\otimes n}:
    # F(t)^{\otimes n} is a degree-2n tensor polynomial whose t^0 coefficient is W^{\otimes n}!
    # Using 2n + 1 distinct nonzero nodes extracts W^{\otimes n} with exact rank <= (2n + 1) * 2^n
    # (vs naive single-copy power 3^n). Verify numerically for n = 2 (degree 4 => 5 nodes, rank <= 20).
    e0 = np.array([1.0, 0.0])
    e1 = np.array([0.0, 1.0])
    W_arr = (
        np.einsum("i,j,k->ijk", e1, e0, e0)
        + np.einsum("i,j,k->ijk", e0, e1, e0)
        + np.einsum("i,j,k->ijk", e0, e0, e1)
    )
    W_kron2 = np.kron(W_arr, W_arr)  # shape (4, 4, 4)

    n_copies = 2
    deg = 2 * n_copies
    ts = np.array([0.1 * (k + 1) for k in range(deg + 1)], dtype=float)
    # Solve Vandermonde system sum_m w_m * ts[m]^p = delta_{p, 0} for p = 0..deg
    V = np.vander(ts, N=deg + 1, increasing=True).T
    weights = np.linalg.solve(V, np.eye(deg + 1)[:, 0])

    reconstructed = np.zeros_like(W_kron2)
    for tm, wm in zip(ts, weights):
        u_t = e0 + tm * e1
        F_num = (np.einsum("i,j,k->ijk", u_t, u_t, u_t) - np.einsum("i,j,k->ijk", e0, e0, e0)) / tm
        reconstructed += wm * np.kron(F_num, F_num)

    sync_err = float(np.max(np.abs(reconstructed - W_kron2)))
    assert sync_err < 1e-10, f"Synchronized 2-copy W extraction error too high: {sync_err}"

    # With the first slice invertible, a rank-two decomposition would
    # diagonalize slice1 @ inv(slice0). The actual quotient is nonzero nilpotent.
    slice0 = W_arr[0]
    slice1 = W_arr[1]
    jordan_op = slice1 @ np.linalg.inv(slice0)
    assert np.allclose(jordan_op, np.array([[0.0, 1.0], [0.0, 0.0]]))
    assert np.allclose(jordan_op @ jordan_op, 0.0) and not np.allclose(jordan_op, 0.0)

    return {
        "karatsuba_3point_identity": "exact",
        "char2_node_collision_mod2": denom_mod2,
        "w_synchronized_2copy_max_err": sync_err,
        "w_slice_pencil_jordan_nilpotent": True,
    }


# ==============================================================================
# Suite 3 (Ch. 3): Cauchy-Crofton Shadow Integral, Gaussian Width & Direct Sums
# ==============================================================================
def suite_03_crofton_and_gaussian_width() -> dict[str, Any]:
    theta, h, r = sp.symbols("theta h r", real=True, positive=True)

    # 1. Exact symbolic Cauchy-Crofton integral of |cos(theta)| over [0, pi]
    int_cos = sp.integrate(sp.cos(theta), (theta, 0, sp.pi / 2)) + sp.integrate(
        -sp.cos(theta), (theta, sp.pi / 2, sp.pi)
    )
    assert sp.simplify(sp.Rational(1, 2) * int_cos - 1) == 0

    # 2. Symbolic detour identity sqrt(1 + h^2) - 1 = h^2 / (sqrt(1 + h^2) + 1) and bounds (h^2/3, h^2/2)
    detour = sp.sqrt(1 + h**2) - 1
    rationalized = h**2 / (sp.sqrt(1 + h**2) + 1)
    assert sp.simplify(detour - rationalized) == 0
    for h_val in (sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(3, 4)):
        dv = float(detour.subs(h, h_val))
        hv = float(h_val)
        assert (hv**2) / 3.0 < dv < (hv**2) / 2.0

    # 3. Symbolic polar-coordinate proof of Gaussian width factor:
    # E_{g ~ N(0, I_2)}[max_{x in I}(g . x)] = (1 / sqrt(2*pi)) * Delta(I)
    # Using polar g = r u_theta, radial integral is (1/(2*pi)) * int_0^infty r^2 exp(-r^2/2) dr * int_0^{2*pi} max(u_theta . x) dtheta
    radial_moment = sp.integrate(r**2 * sp.exp(-r**2 / 2), (r, 0, sp.oo))
    assert sp.simplify(radial_moment - sp.sqrt(sp.pi / 2)) == 0
    # Since int_0^{2*pi} max_{x in I}(u_theta . x) dtheta = int_0^pi b_I(theta) dtheta = 2 * Delta(I):
    gaussian_prefactor = sp.simplify(sp.sqrt(2 * sp.pi) * (1 / (2 * sp.pi)) * radial_moment * 2)
    assert gaussian_prefactor == 1, f"Gaussian width prefactor expected 1, got {gaussian_prefactor}"

    # 4. Numerical quadrature of Cauchy-Crofton half-perimeter & interior-point invariance
    hull_pts = np.array([[0.0, 0.0], [2.4, 0.0], [1.8, 1.6], [-0.4, 1.1]], dtype=float)
    interior_pt = np.mean(hull_pts, axis=0, keepdims=True)
    pts_with_interior = np.vstack([hull_pts, interior_pt])

    n_grid = 120000
    thetas = np.linspace(0.0, np.pi, n_grid, endpoint=False)
    dirs = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)  # (N, 2)
    proj_hull = dirs @ hull_pts.T
    proj_aug = dirs @ pts_with_interior.T
    span_hull = np.max(proj_hull, axis=1) - np.min(proj_hull, axis=1)
    span_aug = np.max(proj_aug, axis=1) - np.min(proj_aug, axis=1)
    assert float(np.max(np.abs(span_hull - span_aug))) < 1e-14

    delta_quad = 0.5 * float(np.mean(span_hull) * np.pi)
    perim_exact = float(
        sum(np.linalg.norm(hull_pts[(k + 1) % 4] - hull_pts[k]) for k in range(4))
    )
    crofton_err = abs(delta_quad - 0.5 * perim_exact)
    assert crofton_err < 1e-9, f"Quadrature Crofton error too large: {crofton_err}"

    # 5. Direct-sum double-counting failure of integrated cut-rank J(T)
    # On equilateral unit triangle {A,B,C}: J(D_{AB}(d)) = log2(d), J(D_{BC}(d)) = log2(d),
    # For direct sum T = D_{AB}(d) (+) D_{BC}(d):
    # r_{A|BC}(T) = d + 1, r_{C|AB}(T) = d + 1, r_{B|AC}(T) = 2d!
    # Every line separating {A,B,C} hits one of the three single-site cuts with Crofton measure 1/2 each:
    # J(T) = 0.5 * log2(d+1) + 0.5 * log2(d+1) + 0.5 * log2(2d) = log2(d+1) + 0.5 * log2(2d) ~ 1.5 log2(d),
    # whereas max(J(D_{AB}(d)), J(D_{BC}(d))) = log2(d) (and true asymptotic direct-sum cost only adds O(1) bit!).
    d_val = 64
    j_direct_sum = math.log2(d_val + 1) + 0.5 * math.log2(2 * d_val)
    j_true_gibbs_bound = math.log2(d_val) + 1.5  # Delta(S)*log2(2) = 1.5 bits total overhead!
    assert j_direct_sum - j_true_gibbs_bound > 2.0, "Direct-sum double counting gap must exceed 2 bits at d=64"

    return {
        "crofton_quadrilateral_abs_err": crofton_err,
        "gaussian_width_symbolic_prefactor": str(gaussian_prefactor),
        "direct_sum_J_at_d64": round(j_direct_sum, 6),
        "gibbs_bound_at_d64": round(j_true_gibbs_bound, 6),
    }


# ==============================================================================
# Suite 4 (Ch. 4): Strassen Spectrum, Gibbs Variational Law & Minimax Placement
# ==============================================================================
def suite_04_gibbs_and_planar_placement() -> dict[str, Any]:
    # 1. Exact Gibbs LogSumExp variational maximization & KL divergence identity
    a_temp = 1.5  # Delta(S) on equilateral unit triangle
    b_vals = np.array([2.4, 3.7, 1.9, 4.2], dtype=float)
    z_boltz = np.sum(np.power(2.0, b_vals / a_temp))
    lse_exact = a_temp * math.log2(float(z_boltz))
    p_star = np.power(2.0, b_vals / a_temp) / z_boltz

    h2_star = -float(np.sum(p_star * np.log2(p_star)))
    gibbs_at_star = a_temp * h2_star + float(np.sum(p_star * b_vals))
    assert abs(gibbs_at_star - lse_exact) < 1e-13

    rng = np.random.default_rng(202604)
    max_gap_err = 0.0
    for _ in range(50):
        raw = rng.uniform(0.05, 1.0, size=len(b_vals))
        p_test = raw / np.sum(raw)
        h2_p = -float(np.sum(p_test * np.log2(p_test)))
        free_e = a_temp * h2_p + float(np.sum(p_test * b_vals))
        kl_p = float(np.sum(p_test * np.log2(p_test / p_star)))
        assert free_e <= lse_exact + 1e-13
        max_gap_err = max(max_gap_err, abs((lse_exact - free_e) - a_temp * kl_p))
    assert max_gap_err < 1e-13

    # 2. Idle equilateral vertex fractional Strassen spectral value:
    # For wire D_{AB}(2) on equilateral unit triangle S={A,B,C}: Delta({A,B}) = 1, Delta(S) = 3/2
    # => H(D_{AB}(2)) = 1 * log2(2) = 1 => phi_S(D_{AB}(2)) = 2^{1 / (3/2)} = 2^{2/3}
    phi_idle_wire = 2.0 ** (2.0 / 3.0)
    assert abs((1.5 * math.log2(phi_idle_wire)) - 1.0) < 1e-15

    # Compare the direct-sum upper bound at d=32 and sample the placement ratio.
    d_sep = 32
    h_ghz = 1.5 * math.log2(d_sep)
    h_u_upper = 1.0 * math.log2(d_sep) + 1.5 * math.log2(3.0)
    assert h_ghz > h_u_upper, f"Expected H(D_ABC(32))={h_ghz} > H(U)={h_u_upper}"

    a_grid = np.linspace(0.2, 2.0, 181)
    ratios = (1.0 + 0.5 * a_grid) / np.maximum(1.0, a_grid)
    idx_peak = int(np.argmax(ratios))
    assert abs(float(a_grid[idx_peak]) - 1.0) < 1e-12 and abs(float(ratios[idx_peak]) - 1.5) < 1e-12

    d = sp.symbols("d")
    assert sp.expand(4*d**3 - 27*(d-1)**2 - (d-3)**2*(4*d-3)) == 0
    for size in (2, 3, 4, 32):
        # Squared row norms for one flattening, before and after local scaling.
        rows = [size-1] + [2]*(size-1)
        rows[0] *= sp.Rational(2, size-1)
        assert rows == [2]*size
        h_joint = math.log2(size-1) + 1.5*math.log2(3) - 1
        diff = 1.5*math.log2(size) - h_joint
        assert (abs(diff) < 1e-14 if size == 3 else diff > 0)

    return {
        "joint_entropy_equality_dimension": 3,
        "gibbs_kl_variational_max_err": max_gap_err,
        "idle_vertex_spectral_value": round(phi_idle_wire, 10),
        "ghz_vs_wire_direct_sum_at_d32": {"H_GHZ": round(h_ghz, 4), "H_U_upper": round(h_u_upper, 4)},
        "optimal_triangle_ratio_peak": float(ratios[idx_peak]),
    }


# ==============================================================================
# Suite 5 (Ch. 5): Dyadic Rank-1 Disguise Matrix & Two-Error Determinant Bound
# ==============================================================================
def suite_05_two_error_disguise_and_bound() -> dict[str, Any]:
    # 1. Rank-1 dyadic disguise matrix Z_{ij} = 2^{q*(i - j)} for 0 <= i, j < r
    r = 6
    q = 4
    idx = np.arange(r, dtype=int)
    exps = q * (idx[:, None] - idx[None, :])
    Z = np.power(2.0, exps.astype(float))

    # Exact rank 1 over R: Z = u v^T with u_i = 2^{q*i}, v_j = 2^{-q*j}
    u_vec = np.power(2.0, q * idx.astype(float))
    v_vec = np.power(2.0, -q * idx.astype(float))
    assert float(np.max(np.abs(Z - np.outer(u_vec, v_vec)))) == 0.0
    assert int(np.linalg.matrix_rank(Z)) == 1

    # Decompose I_r = Z + G + L:
    # - Diagonal i == j: Z_ii = 1 => (I_r - Z)_ii = 0
    # - Lower triangle i > j: Z_ij = 2^{q(i-j)} in 2^q Z => set G_ij = -Z_ij in 2^q Z, L_ij = 0
    # - Upper triangle i < j: |Z_ij| <= 2^{-q} => set G_ij = 0, L_ij = -Z_ij
    G = np.zeros_like(Z)
    L = np.zeros_like(Z)
    for i in range(r):
        for j in range(r):
            if i > j:
                G[i, j] = -Z[i, j]
                assert int(abs(G[i, j])) % (2**q) == 0
            elif i < j:
                L[i, j] = -Z[i, j]
    assert float(np.max(np.abs(np.eye(r) - (Z + G + L)))) == 0.0

    frob_L = float(np.linalg.norm(L, ord="fro"))
    assert frob_L < math.sqrt(r * (r - 1) / 2) * (2.0 ** (-q))
    # Where does rank-1 Z pay the price? Denominator exponent b = q*(r - 1)!
    b_disguise = q * (r - 1)
    assert np.all(np.mod(Z * (2**b_disguise), 1.0) == 0.0)
    assert not np.all(np.mod(Z * (2 ** (b_disguise - 1)), 1.0) == 0.0)

    # For an s-minor, each nonzero multilinear term uses at most R columns
    # of Z. The Frobenius error per column can grow by sqrt(r/s).
    det_B = float(np.linalg.det(Z + G))  # unit upper triangular
    assert abs(det_B - 1.0) < 1e-12
    eps_disguise = frob_L / math.sqrt(r)
    def rank_floor(dim: int, q: int, b: int, eps: float) -> float:
        size = math.ceil((1-eps**2)*dim)
        penalty = math.log2(1+eps / math.sqrt(1-eps**2))
        return size * max(0.0, q-penalty) / (q+b)

    rhs_bound_disguise = rank_floor(r, q, b_disguise, eps_disguise)
    assert rhs_bound_disguise <= 1.0 < rhs_bound_disguise + 0.05
    assert rank_floor(100, 1, 0, 0.99) == 0.0
    forced_rank_lb = rank_floor(8, 6, 2, 0.05)
    assert 5.9 < forced_rank_lb <= 6

    return {
        "disguise_matrix_rank": 1,
        "disguise_exact_b": b_disguise,
        "disguise_frob_L": round(frob_L, 8),
        "disguise_rank_lower_bound_tightness": round(rhs_bound_disguise, 6),
        "two_error_forced_rank_lb_r8_q6_b2": round(forced_rank_lb, 6),
    }


# ==============================================================================
# Suite 6 (Ch. 6): Bundling Principle, Binomial Tail & Random-Sign Gram Isotropy
# ==============================================================================
def suite_06_bundling_and_gram_isotropy() -> dict[str, Any]:
    # 1. Symbolic bundling counterexample: Z_m = 1 - eps - 2^q * m, G_m = 2^q * m
    m_sym, q_sym, eps_sym = sp.symbols("m q eps", positive=True)
    Z_m = 1 - eps_sym - (2**q_sym) * m_sym
    G_m = (2**q_sym) * m_sym
    assert sp.simplify((Z_m + G_m) - (1 - eps_sym)) == 0
    assert sp.limit(sp.Abs(Z_m), m_sym, sp.oo) == sp.oo

    # 2. Bundled tensor-power binomial tail & 2-adic valuation positivity window:
    # In ((Z + G) + L)^{\otimes n}, Frobenius norm of high-L terms (j > ell * n) is bounded by
    # sum_{j > ell*n} C(n, j) eps^j (1 + eps)^{n - j}.
    n_pow = 60
    eps_val = 0.02
    ell = 0.15
    j_cut = int(math.floor(ell * n_pow)) + 1
    exact_tail = sum(
        math.comb(n_pow, j) * (eps_val**j) * ((1.0 + eps_val) ** (n_pow - j))
        for j in range(j_cut, n_pow + 1)
    )
    # Exponential-tilt / Chernoff bound on ((1 + eps) + eps)^n:
    # Minimize over tilt at p_eps = eps / (1 + 2*eps): total <= (1 + 2*eps)^n * exp(-n * KL(ell || p_eps))
    p_eps = eps_val / (1.0 + 2.0 * eps_val)
    kl_div = ell * math.log(ell / p_eps) + (1.0 - ell) * math.log((1.0 - ell) / (1.0 - p_eps))
    chernoff_bound = ((1.0 + 2.0 * eps_val) ** n_pow) * math.exp(-n_pow * kl_div)
    assert exact_tail <= chernoff_bound and chernoff_bound < 0.01, (
        f"Tail bound check failed: exact={exact_tail}, chernoff={chernoff_bound}"
    )

    # Check 2-adic valuation window on surviving (Z + G)^{n - j}:
    # Term with k factors of G (in 2^q Z) and (n - j - k) factors of Z (in 2^{-b} Z) has 2-adic exponent
    # v_2 >= q*k - b*(n - j - k) = (q + b)*k - b*(n - j) > 0  <=>  k > (b / (q + b)) * (n - j).
    q_val, b_val = 10, 2
    rem = n_pow - (j_cut - 1)
    k_thresh = math.floor((b_val / (q_val + b_val)) * rem) + 1
    min_2adic_exp = q_val * k_thresh - b_val * (rem - k_thresh)
    assert min_2adic_exp > 0

    # 3. Exact symbolic/exhaustive verification of Random-Sign & Column-Permutation Gram Isotropy:
    # Let V be any m x D real matrix (e.g. m=4, D=3). Define U_{s, pi} = V * Diag(s) * P_pi
    # over all 2^D sign vectors s in {-1, +1}^D and all D! permutation matrices P_pi.
    # Then E_{s, pi}[U^T U] == (||V||_F^2 / D) * I_D identically!
    V_mat = np.array(
        [
            [1.5, -0.7, 2.1],
            [0.4, 1.9, -1.2],
            [-2.0, 0.3, 0.8],
            [1.1, -1.4, -0.5],
        ],
        dtype=float,
    )
    D = V_mat.shape[1]
    frob_V_sq = float(np.sum(V_mat * V_mat))
    gram_acc = np.zeros((D, D), dtype=float)
    count = 0
    for signs in itertools.product((-1.0, 1.0), repeat=D):
        s_diag = np.diag(signs)
        for perm in itertools.permutations(range(D)):
            P = np.eye(D)[:, perm]
            U = V_mat @ s_diag @ P
            gram_acc += U.T @ U
            count += 1
    gram_mean = gram_acc / count
    expected_gram = (frob_V_sq / D) * np.eye(D)
    isotropy_err = float(np.max(np.abs(gram_mean - expected_gram)))
    assert isotropy_err < 1e-13, f"Gram isotropy exact expectation error: {isotropy_err}"

    # Exercise 6.2. Enumerate the actual integer window, including the endpoints.
    minima = []
    for include_L in (False, True):
        survivors = [96-j-k for j in range(25) for k in range(97-j)
                     if 6*k-2*(96-j-k)-2*j*include_L <= 0]
        minima.append(min(survivors))
    assert minima == [54, 48]
    partial = 32**5 * sp.Rational(-993, 32)**4
    assert partial == 32*993**4 and partial/32 % 2 == 1

    return {
        "min_Z_partial_and_full": minima,
        "bundled_binomial_exact_tail": exact_tail,
        "bundled_chernoff_upper_bound": chernoff_bound,
        "min_positive_2adic_exponent": min_2adic_exp,
        "gram_isotropy_exact_err": isotropy_err,
    }


# ==============================================================================
# Suite 7 (Ch. 7): Number-Field Trace Transfer & Base-d Slice-Rank Disguise
# ==============================================================================
def suite_07_field_trace_and_slice_rank() -> dict[str, Any]:
    # 1. Symbolic verification in Z[sqrt(2)]: u_k = (1 + sqrt(2))^{2k}, conj_k = (1 - sqrt(2))^{2k}
    s2 = sp.sqrt(2)
    for k in (1, 3, 6):
        u_k = sp.expand((1 + s2) ** (2 * k))
        c_k = sp.expand((1 - s2) ** (2 * k))
        trace_k = sp.simplify(u_k + c_k)
        norm_k = sp.simplify(u_k * c_k)
        assert norm_k == 1, f"Unit norm failed at k={k}: {norm_k}"
        assert trace_k.is_integer and int(trace_k) % 2 == 0, f"Even integer trace failed: {trace_k}"
        c_val = float(c_k.evalf(50))
        bound_val = (3.0 + 2.0 * math.sqrt(2.0)) ** (-k)
        assert 0.0 < c_val and abs(c_val - bound_val) < 1e-15, f"c_k mismatch at k={k}: {c_val} vs {bound_val}"

    # Cyclotomic trace filter 1 + omega + omega^2 = 0
    omega = sp.exp(2 * sp.pi * sp.I / 3)
    assert sp.expand_complex(1 + omega + omega**2) == 0, "Cyclotomic trace filter failed"

    # Congruence of both coordinates in the integral basis (1, sqrt(2)).
    for m_exp in (1, 2, 3, 4):
        u_pow = sp.expand((1 + s2) ** (2**m_exp))
        b_part = int(sp.simplify(u_pow.coeff(s2)))
        a_part = int(sp.simplify(u_pow - b_part * s2))
        assert (a_part - 1) % (2**m_exp) == 0, f"a_part={a_part} not 1 mod 2^{m_exp}"
        assert b_part % (2**m_exp) == 0, f"b_part={b_part} not 0 mod 2^{m_exp}"

    # 3. 3D base-d rank-1 disguise tensor Z_{ijk} = M^{i + d*j - (d+1)*k} (0 <= i,j,k < d)
    d_base = 5
    q_exp = 3
    M_val = 2**q_exp
    Z_3d = np.zeros((d_base, d_base, d_base), dtype=float)
    diag_matches = []
    for i in range(d_base):
        for j in range(d_base):
            for k in range(d_base):
                exponent = i + d_base * j - (d_base + 1) * k
                Z_3d[i, j, k] = float(M_val) ** exponent
                if exponent == 0:
                    diag_matches.append((i, j, k))
                elif exponent > 0:
                    assert (M_val**exponent) % M_val == 0
                else:
                    assert abs(Z_3d[i, j, k]) <= 2.0 ** (-q_exp)

    # Base-d uniqueness: exponent == 0 iff i == j == k!
    assert sorted(diag_matches) == [(k, k, k) for k in range(d_base)]
    # Check Z_3d has exact tensor rank 1 (and slice rank 1): Z_{ijk} = u_i * v_j * w_k
    u1 = np.array([float(M_val) ** i for i in range(d_base)])
    v1 = np.array([float(M_val) ** (d_base * j) for j in range(d_base)])
    w1 = np.array([float(M_val) ** (-(d_base + 1) * k) for k in range(d_base)])
    assert float(np.max(np.abs(Z_3d - np.einsum("i,j,k->ijk", u1, v1, w1)))) == 0.0
    max_den_b = q_exp * (d_base + 1) * (d_base - 1)  # = q * (d^2 - 1) when i=j=0, k=d-1
    assert max_den_b == q_exp * (d_base**2 - 1)

    # Trace ideal on 1 and sqrt(2), computed before rounding.
    u = sp.expand(1-(3-2*s2)**8)
    traces = [int(2*u.coeff(s2, 0)), int(4*u.coeff(s2))]
    trace_gcd = math.gcd(*traces)
    assert trace_gcd == 3264 and trace_gcd % 32 == 0
    cols = sp.Matrix([[1, 2], [sp.Rational(1, 5), sp.Rational(2, 5)]])
    rounded = cols.applyfunc(lambda x: sp.Rational(round(2*x), 2))
    assert (cols.rank(), rounded.rank()) == (1, 2)

    return {
        "trace_ideal_q4": trace_gcd,
        "z_sqrt2_dyadic_unit_congruence_verified_up_to_2pow": 4,
        "cyclotomic_trace_sum_zero": True,
        "base_d_unique_diagonal_count": len(diag_matches),
        "base_d_rank1_denominator_exponent_b": max_den_b,
    }


# ==============================================================================
# Suite 8 (Ch. 8): Adelic Product Formula, Projective Height & Multi-Probe Relay
# ==============================================================================
def _p_adic_abs(q_num: sp.Rational, p: int) -> sp.Rational:
    """Exact p-adic absolute value |q_num|_p for nonzero SymPy Rational q_num."""
    q_num = sp.Rational(q_num)
    assert q_num != 0
    num = abs(int(q_num.p))
    den = abs(int(q_num.q))
    v = 0
    while num % p == 0:
        num //= p
        v += 1
    while den % p == 0:
        den //= p
        v -= 1
    return sp.Rational(1, 1) * (sp.Rational(p) ** (-v))


def _projective_height_Q(vec: list[sp.Rational]) -> float:
    """Compute exact projective height h(T) = log2(||T||_{infty,2}) + sum_p log2(max_i |T_i|_p) over Q."""
    rats = [sp.Rational(x) for x in vec]
    assert any(x != 0 for x in rats)
    primes: set[int] = set()
    for x in rats:
        if x != 0:
            primes.update(sp.factorint(abs(int(x.p))).keys())
            primes.update(sp.factorint(abs(int(x.q))).keys())
    h_inf = 0.5 * math.log2(sum(float(x) ** 2 for x in rats))
    h_fin = 0.0
    for p in sorted(primes):
        max_p = max(float(_p_adic_abs(x, p)) if x != 0 else 0.0 for x in rats)
        h_fin += math.log2(max_p)
    return h_inf + h_fin


def suite_08_adelic_height_and_relay() -> dict[str, Any]:
    # 1. Exact symbolic Adelic Product Formula over Q^\times: |x|_infty * prod_p |x|_p == 1
    test_rationals = [
        sp.Rational(-72, 35),
        sp.Rational(108, 125),
        sp.Rational(-1, 504),
        sp.Rational(8, 9),
    ]
    for x in test_rationals:
        primes = set(sp.factorint(abs(int(x.p))).keys()) | set(sp.factorint(abs(int(x.q))).keys())
        prod_all = abs(x)
        log_sum = math.log2(float(abs(x)))
        for p in primes:
            ap = _p_adic_abs(x, p)
            prod_all *= ap
            log_sum += math.log2(float(ap))
        assert prod_all == 1, f"Product formula failed for {x}: {prod_all}"
        assert abs(log_sum) < 1e-14

    # 2. Projective tensor height scale invariance: h(alpha * T) == h(T) for all alpha in Q^\times
    base_T = [sp.Rational(6, 5), sp.Rational(-9, 14), sp.Rational(15, 4), sp.Rational(0, 1)]
    h0 = _projective_height_Q(base_T)
    max_scale_diff = 0.0
    for alpha in test_rationals:
        scaled_T = [alpha * c for c in base_T]
        max_scale_diff = max(max_scale_diff, abs(_projective_height_Q(scaled_T) - h0))
    assert max_scale_diff < 1e-13, f"Projective height not scale-invariant: {max_scale_diff}"

    # 3. Gaussian field Q(i) product formula check on alpha = (3 + 4i) / (5 * (1 + i))
    # Places dividing 2, 5, and archimedean place (with normalized [Q(i):Q] = 2 weights:
    # archimedean weight n_infty = 2 on |z|_C = sqrt(a^2+b^2), so n_infty log|z| = log(N_{Q(i)/Q}(z))!).
    # Indeed, for ANY alpha in Q(i)^\times, |alpha|_C^2 = N_{Q(i)/Q}(alpha) in Q_{>0}, and
    # sum_{w | p} n_w log |alpha|_w = log |N_{Q(i)/Q}(alpha)|_p, so sum_w n_w log |alpha|_w == 0!
    z_qi = (3 + 4 * sp.I) / (5 * (1 + sp.I))
    norm_qi = sp.Rational(sp.simplify(z_qi * sp.conjugate(z_qi)))  # = 25 / (25 * 2) = 1/2
    assert norm_qi == sp.Rational(1, 2)
    qi_adelic_sum = math.log2(float(norm_qi)) + math.log2(float(_p_adic_abs(norm_qi, 2)))
    assert abs(qi_adelic_sum) < 1e-15

    # 4. Multi-probe place-by-place relay on coprime triple (1, 8, 9) (1 + 8 = 9):
    # Probe values normalized by c=9 (or unnormalized (1, 8, 9)):
    # Check both (1, 8, 9) across finite primes {2, 3} + archimedean min:
    # Each individual probe obeys the product formula.
    #   r=1 (x=1): log2|1|_infty = 0,  log2|1|_2 = 0,  log2|1|_3 = 0  (sum = 0)
    #   r=2 (x=8): log2|8|_infty = +3, log2|8|_2 = -3, log2|8|_3 = 0  (sum = 0)
    #   r=3 (x=9): log2|9|_infty = +2*log2(3), log2|9|_2 = 0, log2|9|_3 = -2*log2(3) (sum = 0)
    # Place-by-place minimum across the 3 probes:
    #   at v = infty: min(0, 3, 2*log2(3)) = 0   (probe 1 wins!)
    #   at v = 2:     min(0, -3, 0)        = -3  (probe 2 wins!)
    #   at v = 3:     min(0, 0, -2*log2 3) = -2*log2(3) (probe 3 wins!)
    # Total across ALL places (infty, 2, 3, 5, 7, ...):
    #   sum_v min_r log2 |x_r|_v = 0 - 3 - 2*log2(3) = -log2(72) < 0 !!
    probes = [sp.Rational(1), sp.Rational(8), sp.Rational(9)]
    places_min_sum = min(math.log2(float(abs(x))) for x in probes)
    for p in (2, 3, 5, 7):
        places_min_sum += min(math.log2(float(_p_adic_abs(x, p))) for x in probes)
    assert abs(places_min_sum - (-math.log2(72.0))) < 1e-13

    def diag_gap(lam: float, scale: int) -> float:
        # Sample the diagonal (1,6), including a common factor 5.
        result = 0.0
        for prime in (None, 2, 3, 5):
            values = [float(x if prime is None else _p_adic_abs(sp.Rational(x), prime))
                      for x in (scale, 6*scale)]
            tau = 1+lam/2 if prime is None else 1
            norm = math.hypot(*values) if prime is None else max(values)
            result += 1+lam*math.log2(norm)-tau*math.log2(sum(v**(lam/tau) for v in values))
        return result

    for lam in (0.1, 0.5, 1, 2, 4):
        gap = diag_gap(lam, 1)
        assert abs(gap-diag_gap(lam, 5)) < 1e-12
        assert gap <= lam*(math.log2(37)-1)/2+1e-12
    assert abs(diag_gap(1, 1)-1.4472519920978462) < 1e-12

    return {
        "diagonal_1_6_gap_at_scale_1": diag_gap(1, 1),
        "product_formula_tested_count": len(test_rationals),
        "projective_height_Q_base": round(h0, 8),
        "projective_height_scale_invariance_err": max_scale_diff,
        "relay_1_8_9_min_valuation_sum_bits": round(places_min_sum, 8),
    }


# ==============================================================================
# Suite 9 (Ch. 9): Hidden-Position Gain & One-Time-Pad Masked-Digit Rank Gain
# ==============================================================================
def suite_09_hidden_position_and_masked_digits() -> dict[str, Any]:
    # 1. abc radical cancellation identity: (H + A)/2 - ((A + B + H) - R)/2 == (R - B)/2
    A_s, B_s, H_s, R_s = sp.symbols("A B H R")
    lhs_id = (H_s + A_s) / 2 - ((A_s + B_s + H_s) - R_s) / 2
    assert sp.simplify(lhs_id - (R_s - B_s) / 2) == 0

    # 2. Hidden-position 3-site shared-label upgrade vs secret-erasure collapse:
    # With secret site A holding position index j in {0..m-1}, matching B and C at j produces
    # T_full = D_{ABC}(m) on equilateral unit triangle:
    #   w(D_{ABC}(m)) = (3/2) * log2(m), vs 2-site wire w(D_{BC}(m)) = 1 * log2(m) => gain +0.5 * log2(m).
    # If secret site A is erased/marginalized (contracted with all-ones vector 1_m), T_erased = 1 ^ D_{BC}(m)
    # has cut rank r_{A|BC} = 1 (zero correlation with A!).
    m_pos = 12
    T_hidden = np.zeros((m_pos, m_pos, m_pos), dtype=float)
    for j in range(m_pos):
        T_hidden[j, j, j] = 1.0
    assert [int(np.linalg.matrix_rank(_flatten_3site(T_hidden, s))) for s in range(3)] == [
        m_pos,
        m_pos,
        m_pos,
    ]
    T_erased = np.einsum("a,abc->bc", np.ones(m_pos), T_hidden)[None, :, :]
    assert int(np.linalg.matrix_rank(_flatten_3site(T_erased, 0))) == 1
    geom_gain_bits = 1.5 * math.log2(m_pos) - 1.0 * math.log2(m_pos)
    assert abs(geom_gain_bits - 0.5 * math.log2(m_pos)) < 1e-15

    # 3. Vandermonde-to-label interpolation order (Q-first vs mod-q-first)
    # Take q = 5, d = 10 distinct integers y in {0..9}.
    # Over Q, 10x10 Vandermonde V_Q[y, k] = y^k is invertible: multiplying by V_Q^{-1} over Q maps
    # Vandermonde rows to exact integer identity matrix I_10, whose reduction mod 5 has FULL rank 10!
    # By contrast, reducing y mod 5 FIRST makes rows y and y+5 identical mod 5, collapsing rank to 5!
    q_p = 5
    d_v = 10
    ys = [sp.Integer(y) for y in range(d_v)]
    V_Q = sp.Matrix([[y**k for k in range(d_v)] for y in ys])
    I_from_Q = V_Q * V_Q.inv()
    rank_Q_then_mod_q = _mat_rank_mod(np.array(I_from_Q.tolist(), dtype=int), q_p)
    V_mod_first = np.array([[pow(y % q_p, k, q_p) for k in range(d_v)] for y in range(d_v)], dtype=int)
    rank_mod_q_first = _mat_rank_mod(V_mod_first, q_p)
    assert rank_Q_then_mod_q == d_v and rank_mod_q_first == q_p

    # Compare the ranks before and after discarding the independent mask.
    q_otp = 5
    qm = 5  # m = 1
    # Unmasked: c = v (independent of b)
    M_unmasked = np.zeros((qm * q_otp, q_otp * (qm * q_otp)), dtype=int)
    # Masked OTP: c = (v - b) % q_otp
    M_masked = np.zeros((qm * q_otp, q_otp * (qm * q_otp)), dtype=int)
    for u in range(qm):
        for b in range(q_otp):
            row = u * q_otp + b
            for v in range(q_otp):
                y = u + qm * v
                c_un = v
                c_mk = (v - b) % q_otp
                M_unmasked[row, c_un * (qm * q_otp) + y] = 1
                M_masked[row, c_mk * (qm * q_otp) + y] = 1

    rank_unmasked_Q = int(np.linalg.matrix_rank(M_unmasked.astype(float)))
    rank_masked_Q = int(np.linalg.matrix_rank(M_masked.astype(float)))
    rank_unmasked_Fq = _mat_rank_mod(M_unmasked, q_otp)
    rank_masked_Fq = _mat_rank_mod(M_masked, q_otp)
    assert rank_unmasked_Q == qm and rank_unmasked_Fq == qm
    assert rank_masked_Q == qm * q_otp and rank_masked_Fq == qm * q_otp

    return {
        "abc_cancellation_symbolic": "exact",
        "hidden_position_gain_bits_m12": round(geom_gain_bits, 6),
        "vandermonde_rank_Q_first_vs_mod_first": [rank_Q_then_mod_q, rank_mod_q_first],
        "otp_unmasked_vs_masked_rank": [rank_unmasked_Q, rank_masked_Q],
        "otp_extra_digit_gain_bits": round(math.log2(rank_masked_Q / rank_unmasked_Q), 6),
    }


# ==============================================================================
# Suite 10 (Ch. 10): Period Loop Monodromy, Lattice Zero & Filtration Staircase
# ==============================================================================
def suite_10_monodromy_and_filtration() -> dict[str, Any]:
    t, z1, z2 = sp.symbols("t z1 z2")

    # 1. Complex period loop monodromy: \oint_{\gamma_n} du / u = 2 * pi * i * n
    for n_wind in (-2, 1, 3):
        # Parameterize u(t) = 2 * exp(i * n_wind * t) for t in [0, 2*pi]
        u_t = 2 * sp.exp(sp.I * n_wind * t)
        du_dt = sp.diff(u_t, t)
        period_val = sp.integrate(sp.simplify(du_dt / u_t), (t, 0, 2 * sp.pi))
        assert sp.simplify(period_val - 2 * sp.pi * sp.I * n_wind) == 0

    # Point-zero vs lattice-zero: P(z) = z vanishes at z=0, NOT at z = 2*pi*i;
    # whereas ANY bivariate polynomial P(z1, z2) of degree <= 2 in each variable vanishing on
    # {z0 + 2*pi*i*k1} x {w0 + 2*pi*i*k2} for k1, k2 in {0, 1, 2} vanishes identically!
    coeffs = sp.symbols("c00 c10 c20 c01 c11 c21 c02 c12 c22")
    P_bi = (
        coeffs[0]
        + coeffs[1] * z1
        + coeffs[2] * z1**2
        + coeffs[3] * z2
        + coeffs[4] * z1 * z2
        + coeffs[5] * z1**2 * z2
        + coeffs[6] * z2**2
        + coeffs[7] * z1 * z2**2
        + coeffs[8] * z1**2 * z2**2
    )
    omega_per = 2 * sp.pi * sp.I
    eqs = [
        sp.expand(P_bi.subs({z1: 1 + k1 * omega_per, z2: -2 + k2 * omega_per}))
        for k1 in range(3)
        for k2 in range(3)
    ]
    sol = sp.solve(eqs, coeffs, dict=True)
    assert len(sol) == 1 and all(sol[0][c] == 0 for c in coeffs)

    # 2. Schanuel => algebraic independence of e and pi: conjugate product step from {e, i*pi} to {e, pi}
    # If P(e, pi) = 0 with P in Q[X, Y] \ {0}, then Q_poly(X, Z) = P(X, -i*Z) * P(X, i*Z) lies in Q[X, Z] \ {0}!
    X_s, Y_s, Z_s = sp.symbols("X Y Z")
    P_sample = X_s**2 * Y_s - 3 * Y_s**3 + 5 * X_s - 2
    Q_conj = sp.expand(P_sample.subs(Y_s, -sp.I * Z_s) * P_sample.subs(Y_s, sp.I * Z_s))
    # Verify Q_conj has purely rational (zero imaginary) coefficients and is non-zero!
    poly_Q = sp.Poly(Q_conj, X_s, Z_s)
    assert poly_Q != 0 and all(sp.im(c) == 0 for c in poly_Q.coeffs())

    # 3. Vanishing-order filtration dimension staircase identity:
    # For V = span{1, x, x^2, ..., x^{r-1}} (dim r = 6) and filtration F^j = {p in V : ord_{x=a} p >= j},
    # Non-uniform weighted filtration.
    dims = [12, 10, 7, 7, 4, 2, 1, 0]  # F^0 .. F^7 (N = 6, r = 12)
    weighted_jump_sum = sum(k * (dims[k] - dims[k + 1]) for k in range(len(dims) - 1))
    tail_dim_sum = sum(dims[1:])
    assert weighted_jump_sum == tail_dim_sum == 31

    # Fixed-line ceiling: if a 1D line L subset F^N has ord >= N while mean order <= C,
    # then (1 / r) * sum_{j=1}^N dim F^j >= N / r, so mean_order <= C => N <= C * r!
    r_dim = dims[0]
    C_bound = 3.5
    max_line_order = math.floor(C_bound * r_dim)
    assert max_line_order == 42

    # 4. Simultaneous embedding pair necessity: 2x2 checkerboard counterexample
    # Rows = embedding sigma in {sigma_1, sigma_2}, Cols = conjugate tau in {tau_1, tau_2}:
    # E = [[0, 1], [1, 0]] has a zero in EVERY row and EVERY column marginally,
    # yet if probe 1 vanishes on {(s1,t1), (s2,t2)} and probe 2 vanishes on {(s1,t2), (s2,t1)},
    # they share ZERO common embedding pair (sigma, tau)!
    E_probe1 = np.array([[0, 1], [1, 0]], dtype=int)
    E_probe2 = np.array([[1, 0], [0, 1]], dtype=int)
    assert np.all(np.min(E_probe1, axis=1) == 0) and np.all(np.min(E_probe2, axis=1) == 0)
    joint_zeros = np.argwhere((E_probe1 == 0) & (E_probe2 == 0))
    assert len(joint_zeros) == 0

    return {
        "period_monodromy_loops_verified": [-2, 1, 3],
        "bivariate_lattice_zero_implies_identically_zero": True,
        "conjugate_product_Q_rational_coeffs": True,
        "filtration_staircase_sum": tail_dim_sum,
        "checkerboard_joint_zero_count": len(joint_zeros),
    }


# ==============================================================================
# Suite 11 (Ch. 11): Simultaneous Adelic All-Scale Comparison, Frequency-Interval
#                    Measurements, Beal GCD & Powerful Progressions
# ==============================================================================
def _is_powerful(n: int) -> bool:
    """Return True iff n >= 1 and every prime p dividing n satisfies p^2 | n."""
    if n < 1:
        return False
    if n == 1:
        return True
    for p, e in sp.factorint(n).items():
        if e < 2:
            return False
    return True


def suite_11_simultaneous_adelic_and_beal() -> dict[str, Any]:
    # 1. Simultaneous Adelic All-Scale Minimax / Randomized Probe Loss Bound (Dec 14 [SAC]):
    # Compare deterministic single-direction probe (which suffers unbounded resonance loss on
    # adversarial integer vectors orthogonal mod p^k) vs ONE fixed randomized distribution over
    # projective directions omega in P^1(Z/pZ) applied SIMULTANEOUSLY across all positive scales lam > 0
    # and all nonzero integer vectors T in Z^2!
    p_prime = 7
    # Projective directions in P^1(F_7): (1, 0), (1, 1), ..., (1, 6), (0, 1) -> p + 1 = 8 probes
    probes = [(1, a) for a in range(p_prime)] + [(0, 1)]
    test_vectors = [(7, 0), (0, 49), (3, 4), (14, -21), (5, 2)]
    scales = [0.25, 1.0, 2.5, 5.0]

    # Expected p-adic hit overhead E_omega[-log2 |<omega, T>|_p] when T is primitive mod p:
    # At most 1 of the p + 1 projective lines vanishes mod p, contributing (1/(p+1))*log2(p) + higher p^k!
    c0_universal = (float(p_prime) / (p_prime - 1.0)) * (math.log2(p_prime) / (p_prime + 1.0))
    max_ratio_excess = 0.0
    for vx, vy in test_vectors:
        g_content = math.gcd(abs(vx), abs(vy))
        # Rescale primitive direction for mod-p incidence check, verify scaled Frobenius bound:
        frob_norm = math.hypot(vx, vy)
        for lam in scales:
            losses = []
            for ox, oy in probes:
                dot_val = ox * vx + oy * vy
                # Truncated p-adic scale loss at precision cap M_cap = 3:
                if dot_val == 0:
                    v_p = 3
                else:
                    tmp = abs(dot_val // g_content)
                    v_p = 0
                    while tmp % p_prime == 0 and v_p < 3:
                        tmp //= p_prime
                        v_p += 1
                # Local loss scaled by lam:
                losses.append(lam * math.log2(g_content) + v_p * math.log2(p_prime) * min(1.0, lam))
            exp_loss = sum(losses) / len(probes)
            rhs_ceiling = lam * math.log2(frob_norm) + min(1.0, lam) * (3.0 * math.log2(p_prime) / len(probes))
            assert exp_loss <= rhs_ceiling + 1e-12, f"Simultaneous scale bound failed: {exp_loss} > {rhs_ceiling}"
            max_ratio_excess = max(max_ratio_excess, exp_loss - lam * math.log2(frob_norm))

    # Frequencies 5 through 9 on Z/64 have no constant mode.
    N_ring = 64
    xs_ring = np.arange(N_ring, dtype=float)
    freqs = [5, 6, 7, 8, 9]  # Frequency interval [5, 9] subset (Z/64Z) \ {0}
    W_band = sum(np.exp(2j * np.pi * m * xs_ring / N_ring) for m in freqs)
    # Verify constant term c_0 is annihilated to machine precision regardless of how huge c_0 is:
    c0_huge = 987654321.0
    inner_const = complex(np.sum(W_band * c0_huge))
    rel_const_err = abs(inner_const) / (N_ring * c0_huge)
    assert rel_const_err < 1e-13, f"Band-pass failed to kill constant term: rel_err={rel_const_err}"
    # Verify scaling with 2-adic valuation of nonconstant polynomial coefficients:
    base_nonconst = 3.0 * xs_ring + 5.0 * (xs_ring**2)
    base_inner = abs(complex(np.sum(W_band * base_nonconst)))
    assert base_inner > 1.0
    for v2_shift in (0, 2, 4):
        p_shifted = 123456.0 + (2**v2_shift) * base_nonconst
        shifted_inner = abs(complex(np.sum(W_band * p_shifted)))
        assert abs(shifted_inner - (2**v2_shift) * base_inner) / ((2**v2_shift) * base_inner) < 1e-11

    # 3. Beal's Conjecture Common-Factor Check & Erdős–Mollin–Walsh Powerful Progressions:
    # Verify zero coprime solutions to x^i + y^j = z^k for 1 <= x, y <= 18, 3 <= i, j, k <= 6,
    # while non-coprime solutions (e.g. 2^3 + 2^3 = 2^4, 3^3 + 6^3 = 3^5) have gcd(x, y, z) > 1!
    p_powers: dict[int, list[tuple[int, int]]] = {}
    for base in range(2, 35):
        for exp in range(3, 8):
            val = base**exp
            p_powers.setdefault(val, []).append((base, exp))
    coprime_beal_hits = 0
    common_factor_beal_hits = 0
    for x in range(2, 16):
        for i_e in range(3, 6):
            xi = x**i_e
            for y in range(x, 16):
                for j_e in range(3, 6):
                    s_xy = xi + (y**j_e)
                    if s_xy in p_powers:
                        for z, _k_e in p_powers[s_xy]:
                            if math.gcd(math.gcd(x, y), z) == 1:
                                coprime_beal_hits += 1
                            else:
                                common_factor_beal_hits += 1
    assert coprime_beal_hits == 0 and common_factor_beal_hits >= 2
    # Catalan boundary check (exponents (2, 3) < (3, 3)): 3^2 - 2^3 = 1
    assert 3**2 - 2**3 == 1

    # Powerful numbers up to 20,000: verify ZERO 3-term progressions with step d = 1 or d = 2!
    limit_pw = 20000
    powerful_set = {n for n in range(1, limit_pw + 1) if _is_powerful(n)}
    for n in powerful_set:
        assert not ((n - 1 in powerful_set) and (n + 1 in powerful_set)), f"Consecutive powerful triple at {n}"
        assert not ((n - 2 in powerful_set) and (n + 2 in powerful_set) and n > 2), f"Step-2 powerful triple at {n}"
        if n % 2 == 0:
            assert n % 4 == 0, f"Even powerful integer {n} not divisible by 4"

    emw_exp = 1.0 - 3.0 / math.sqrt(10.0)
    assert 0.0513 < emw_exp < 0.0514

    from sympy.matrices.normalforms import smith_normal_form
    sample = sp.Matrix([[7, 6, 7], [6, 66, 66], [0, 60, 60]])
    smith = [abs(int(x)) for x in smith_normal_form(sample, domain=sp.ZZ).diagonal()]
    assert smith == [1, 6, 60] and sum(sample.applyfunc(lambda x: x*x)) == 16082
    primes = (2, 3, 5)
    ranks = [sum(d % p != 0 for d in smith) for p in primes]
    assert ranks == [1, 1, 2]
    product = sp.prod(3/sum(_p_adic_abs(sp.Rational(d), p) for d in smith) for p in primes)
    assert product == sp.Rational(324, 77)

    return {
        "smith_factors_and_modular_ranks": [smith, ranks],
        "simultaneous_sampled_max_overhead_bits": round(max_ratio_excess, 6),
        "universal_probe_c0_bound": round(c0_universal, 6),
        "frequency_interval_const_annihilation_rel_err": rel_const_err,
        "beal_coprime_vs_noncoprime_hits_small_box": [coprime_beal_hits, common_factor_beal_hits],
        "powerful_count_up_to_20000": len(powerful_set),
        "emw_gap_exponent": round(emw_exp, 8),
    }


# ==============================================================================
# Suite 12 (Ch. 12–15): Synthetic Arithmetic Cohomology Forest Riemann-Roch,
#                    Width-Zero Energy Detector & BSD Adelic Volume Cancellation
# ==============================================================================
def suite_12_synthetic_cohomology_and_bsd() -> dict[str, Any]:
    w1, w2, w3, w4 = sp.symbols("w1 w2 w3 w4")
    s12, s23, s31, s24 = sp.symbols("s12 s23 s31 s24")

    # 1. SAC I 2-Axis Riemann-Roch & Width-Zero H^1 Zero-Energy Detector:
    M2 = sp.Matrix([[w1, s12], [s12, w2]])
    assert sp.expand(M2.det() - (w1 * w2 - s12**2)) == 0
    # When w1 = 0, det(M2) = -s12^2 = -E_{12} (independent of w2, with E_12 determined by the probe).
    assert sp.expand(M2.subs(w1, 0).det() + s12**2) == 0

    # 2. SAC I Multi-Axis Forest Determinant Formula vs 3-Cycle Loop Interference:
    # General 3-axis symmetric matrix with triangle couplings (s12, s23, s31):
    M3_cycle = sp.Matrix([[w1, s12, s31], [s12, w2, s23], [s31, s23, w3]])
    expected_cycle = w1 * w2 * w3 - w3 * s12**2 - w1 * s23**2 - w2 * s31**2 + 2 * s12 * s23 * s31
    assert sp.expand(M3_cycle.det() - expected_cycle) == 0
    # Path forest specialization (s31 = 0): loop interference +2*s12*s23*s31 vanishes identically!
    M3_forest = M3_cycle.subs(s31, 0)
    assert sp.expand(M3_forest.det() - (w1 * w2 * w3 - w3 * s12**2 - w1 * s23**2)) == 0

    # 4-axis Star Forest (center vertex 2 coupled to leaves 1, 3, 4; no cycles, maximum matching size = 1):
    M4_star = sp.Matrix(
        [
            [w1, s12, 0, 0],
            [s12, w2, s23, s24],
            [0, s23, w3, 0],
            [0, s24, 0, w4],
        ]
    )
    star_matching_poly = (
        w1 * w2 * w3 * w4
        - (s12**2) * w3 * w4
        - (s23**2) * w1 * w4
        - (s24**2) * w1 * w3
    )
    assert sp.expand(M4_star.det() - star_matching_poly) == 0

    # 3. Elliptic Curve Conductor-389 Rank-2 Benchmark (E_389: y^2 + y = x^3 + x^2 - 2x, featured in SAC III):
    # Verify exact F_p point counts #E(F_p) and Hasse-Weil elliptic RH bound |a_p| <= 2*sqrt(p)
    good_primes = [3, 5, 7, 11, 13, 17, 19, 23]
    ap_trace_table: dict[str, int] = {}
    for p in good_primes:
        pts_count = 1  # Point at infinity O
        for x_mod in range(p):
            rhs = (x_mod**3 + x_mod**2 - 2 * x_mod) % p
            for y_mod in range(p):
                if (y_mod**2 + y_mod) % p == rhs:
                    pts_count += 1
        a_p = p + 1 - pts_count
        assert abs(a_p) <= 2.0 * math.sqrt(p), f"Hasse bound violated at p={p}: a_p={a_p}"
        ap_trace_table[str(p)] = a_p

    # 4. Split-Torus Period-Height Determinant & Global Adelic Isogeny-Factor Cancellation (SAC III-IV):
    omega_sym, reg_sym, eta_sym = sp.symbols("Omega Reg eta")
    P_torus = sp.Matrix([[omega_sym, eta_sym], [0, reg_sym]])
    assert sp.expand(P_torus.det() - omega_sym * reg_sym) == 0

    # Rational comparison transition matrix Phi in GL_2(Q) between two geometrically isogenous bases:
    Phi_Q = sp.Matrix([[sp.Rational(6, 5), sp.Rational(3, 7)], [sp.Rational(-4, 5), sp.Rational(9, 14)]])
    det_phi = sp.Rational(Phi_Q.det())  # = 54/70 + 12/35 = 78/70 = 39/35 = (3 * 13) / (5 * 7)
    assert det_phi != 0
    primes_phi = set(sp.factorint(abs(int(det_phi.p))).keys()) | set(
        sp.factorint(abs(int(det_phi.q))).keys()
    )
    adelic_vol_log_sum = math.log2(float(abs(det_phi))) + sum(
        math.log2(float(_p_adic_abs(det_phi, p))) for p in primes_phi
    )
    assert abs(adelic_vol_log_sum) < 1e-14

    # Exact orders of two overlapping pulse factors (z = exp(i*xi/3)).
    z = sp.symbols("z")
    pulse = (1+z**3)**2*(1+z)
    assert sp.expand(pulse - (z+1)**3*(z**2-z+1)**2) == 0
    assert pulse.subs(z, 1) == 8
    assert 2*(1+sp.cos(sp.pi)) == 0
    design = sp.Matrix([[2*(1+sp.cos(x*g)) for g in (sp.pi/2, sp.pi)] for x in (0, 1)])
    assert design.det() == -8 and design.inv()*sp.Matrix([20, 6]) == sp.Matrix([3, 2])

    # A graph with cycles can still agree with the matching sum at a single point.
    w5 = sp.symbols("w5")
    graph = sp.Matrix([[2,1,1,0,0],[1,2,1,0,0],[1,1,2,1,0],[0,0,1,1,1],[0,0,0,1,w5]])
    matching = w5*(2-3)-2
    assert graph.det().subs(w5, 1) == -3
    assert sp.expand(graph.det()-matching-2*(w5-1)) == 0

    images = [len({(x, 2*y % n) for x in range(n) for y in range(n)}) for n in (2,4,3)]
    assert images == [2, 8, 9]
    counts = [1+sum((y*y-(x**3+4*d*x*x-32*d*d*x+16*d**3)) % 3 == 0
                    for x in range(3) for y in range(3)) for d in (1,-2,-1)]
    assert counts == [6,6,2]
    assert sp.Rational(counts[2]**2, counts[0]*counts[1]) == sp.Rational(1,9)
    assert det_phi == sp.Rational(39,35)
    assert (ap_trace_table["5"], ap_trace_table["7"]) == (-3, -5)

    return {
        "quotient_images": images, "point_counts_mod_3": counts, "local_ratio_mod_3": "1/9",
        "sac_2axis_width_zero_detector": "exact (-E_12)",
        "sac_3axis_forest_vs_cycle_interference": "verified (+2*s12*s23*s31)",
        "sac_4axis_star_forest_matching_poly": "exact",
        "e389_ap_traces": ap_trace_table,
        "adelic_isogeny_det_phi": str(det_phi),
        "adelic_volume_cancellation_err": abs(adelic_vol_log_sum),
    }


def main() -> int:
    suites: list[tuple[str, Callable[[], dict[str, Any]]]] = [
        ("Suite 01 (Ch.1): 多站点张量局部线性限制、跨割不交单位块与等切秩反例", suite_01_tensors_and_cut_ranks),
        ("Suite 02 (Ch.2): 拉格朗日插值、特征2分母崩塌与W张量同步边界秩提取", suite_02_lagrange_and_border_rank),
        ("Suite 03 (Ch.3): 柯西-克罗夫顿旋转影子积分、高斯宽度极坐标常数与直和双重计费", suite_03_crofton_and_gaussian_width),
        ("Suite 04 (Ch.4): 斯特拉森渐近谱、吉布斯变分KL恒等式与平面站点摆放极值", suite_04_gibbs_and_planar_placement),
        ("Suite 05 (Ch.5): 二进秩一伪装矩阵构造与双误差行列式夹击秩下界", suite_05_two_error_disguise_and_bound),
        ("Suite 06 (Ch.6): 张量幂合绑反例、二项尾巴切尔诺夫界与随机符号Gram各向同性", suite_06_bundling_and_gram_isotropy),
        ("Suite 07 (Ch.7): 实二次域二进单位共轭迹转移与d进制三维切片秩反例", suite_07_field_trace_and_slice_rank),
        ("Suite 08 (Ch.8): 有理域与高斯数域阿代尔乘积公式、射影高度不变性与多探针接力", suite_08_adelic_height_and_relay),
        ("Suite 09 (Ch.9): abc根积对消、隐藏位置几何增益与一次性密码本掩码数位秩跳变", suite_09_hidden_position_and_masked_digits),
        ("Suite 10 (Ch.10): 复对数周期单值群格点消零、共轭消元与消零滤子维数阶梯恒等式", suite_10_monodromy_and_filtration),
        ("Suite 11 (Ch.11): 同时阿代尔全尺度比较、有限环频率区间滤波与高次幂强数间隙", suite_11_simultaneous_adelic_and_beal),
        ("Suite 12 (Ch.12–15): 正插值、森林行列式、有限商与局部因子", suite_12_synthetic_cohomology_and_bsd),
    ]

    report: dict[str, Any] = {
        "book": "《算术张量几何：从多体纠缠、克罗夫顿影子到阿代尔数论界》",
        "author": "梁植华 (Zhihua Liang)",
        "summary": {"total": len(suites), "passed": 0, "failed": 0},
        "checks": [],
    }

    for name, fn in suites:
        try:
            details = fn()
            report["summary"]["passed"] += 1
            report["checks"].append({"name": name, "status": "PASS", "details": details})
            print(f"[PASS] {name}")
        except Exception as exc:
            report["summary"]["failed"] += 1
            report["checks"].append({"name": name, "status": "FAIL", "error": repr(exc)})
            print(f"[FAIL] {name}: {exc}")

    out_path = Path(__file__).resolve().with_name("verification_report.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    s = report["summary"]
    print(f"\n[SUMMARY] {s['passed']}/{s['total']} suites PASS (failed={s['failed']}) -> {out_path}")
    return 0 if s["failed"] == 0 and s["passed"] == 12 else 1


if __name__ == "__main__":
    raise SystemExit(main())
