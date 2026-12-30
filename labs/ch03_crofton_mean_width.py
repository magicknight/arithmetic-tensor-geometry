"""Chapter 3 Lab: Cauchy-Crofton Shadow Integral, Gaussian Width & Direct-Sum Double Counting."""

from __future__ import annotations
import math
import numpy as np


def crofton_delta(pts: np.ndarray, n_angles: int = 400_000) -> float:
    """Numerical normalized planar mean width Delta(I) = (1/2) int_0^pi b_I(theta) dtheta."""
    theta = (np.arange(n_angles) + 0.5) * (np.pi / n_angles)
    u = np.vstack([np.cos(theta), np.sin(theta)])
    proj = pts @ u
    b_theta = proj.max(axis=0) - proj.min(axis=0)
    return 0.5 * (np.pi / n_angles) * float(np.sum(b_theta))


def gaussian_width_delta(pts: np.ndarray, n_samples: int = 400_000, seed: int = 202603) -> float:
    """Antithetic Monte Carlo estimate of sqrt(2*pi) * E_{g ~ N(0, I_k)}[max_{x in I}(g . x)]."""
    rng = np.random.default_rng(seed)
    half = n_samples // 2
    g_half = rng.standard_normal((pts.shape[1], half))
    # Antithetic pairing (g, -g) cancels odd-moment translation variance identically
    max_pos = (pts @ g_half).max(axis=0)
    max_neg = (pts @ (-g_half)).max(axis=0)
    return math.sqrt(2.0 * math.pi) * 0.5 * float(np.mean(max_pos + max_neg))


def flatten_cut_rank(tensor: np.ndarray, cut_mask: tuple[int, ...]) -> int:
    """Matrix rank of multi-site tensor flattened across subset `cut_mask`."""
    n_sites = tensor.ndim
    comp = tuple(i for i in range(n_sites) if i not in cut_mask)
    if not cut_mask or not comp:
        return 1 if np.any(tensor != 0) else 0
    perm = np.transpose(tensor, cut_mask + comp)
    rows = int(np.prod([tensor.shape[i] for i in cut_mask]))
    return int(np.linalg.matrix_rank(perm.reshape(rows, -1)))


def main() -> None:
    # 1. Cauchy-Crofton half-perimeter & convex-hull interior-point invariance
    quad = np.array([[0.0, 0.0], [2.4, 0.0], [1.8, 1.6], [-0.4, 1.1]])
    perim = sum(float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4))
    quad_plus_inner = np.vstack([quad, [[0.8, 0.6], [1.1, 0.4]]])
    d_quad = crofton_delta(quad)
    d_aug = crofton_delta(quad_plus_inner)
    assert abs(d_quad - 0.5 * perim) < 1e-10
    assert abs(d_quad - d_aug) < 1e-14
    print(f"[Ch03.1] Convex quad half-perimeter = {0.5 * perim:.10f}, Crofton = {d_quad:.10f}")

    # 2. Third-reader quadratic detour sqrt(1 + h^2) - 1 in (h^2 / 3, h^2 / 2) for 0 < h <= 1
    for h in (0.1, 0.5, 1.0):
        tri = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, h]])
        detour = crofton_delta(tri) - 2.0
        exact_detour = math.hypot(1.0, h) - 1.0
        assert abs(detour - exact_detour) < 1e-10
        assert (h * h) / 3.0 < detour < (h * h) / 2.0
    print("[Ch03.2] Quadratic detour bounds h^2/3 < sqrt(1+h^2)-1 < h^2/2 verified.")

    # 3. Gaussian width identity in R^2 and isometric embedding into R^5
    gw_2d = gaussian_width_delta(quad)
    quad_5d = np.hstack([quad, np.zeros((4, 3))])
    gw_5d = gaussian_width_delta(quad_5d)
    assert abs(gw_2d - 0.5 * perim) < 8e-3 and abs(gw_5d - 0.5 * perim) < 8e-3
    print(f"[Ch03.3] Gaussian width: R^2 = {gw_2d:.4f}, R^5 embedding = {gw_5d:.4f} (exact = {0.5 * perim:.4f})")

    # 4. Integrated cut rank J(T) on collinear S = {(-1,0), (0,0), (1,0)}: J(U (+) V) = 2 log2(d + 1)
    d = 8
    U = np.zeros((d, d, 1), dtype=float)
    V = np.zeros((1, d, d), dtype=float)
    for j in range(d):
        U[j, j, 0] = 1.0
        V[0, j, j] = 1.0
    # Direct sum U (+) V in R^(d+1) x R^(2d) x R^(d+1)
    U_plus_V = np.zeros((d + 1, 2 * d, d + 1), dtype=float)
    U_plus_V[:d, :d, :1] = U
    U_plus_V[d:, d:, 1:] = V

    r_left = flatten_cut_rank(U_plus_V, (0,))       # cut {A} | {B, C} (Crofton width 1)
    r_right = flatten_cut_rank(U_plus_V, (0, 1))    # cut {A, B} | {C} (Crofton width 1)
    assert r_left == d + 1 and r_right == d + 1
    J_direct_sum = 1.0 * math.log2(r_left) + 1.0 * math.log2(r_right)
    H_smooth_max = math.log2(d) + 2.0
    assert abs(J_direct_sum - 2.0 * math.log2(d + 1)) < 1e-14
    assert J_direct_sum > 2.0 * math.log2(d) > H_smooth_max
    print(
        f"[Ch03.4] Direct-sum double counting (d={d}): J(U(+)V) = {J_direct_sum:.4f} bits "
        f"vs Gibbs smooth max = {H_smooth_max:.4f} bits"
    )


if __name__ == "__main__":
    main()
