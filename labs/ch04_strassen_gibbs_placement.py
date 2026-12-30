"""Chapter 4 Lab: Strassen Gibbs Smooth Maximum, Teleportation Transport & Placement Phase Transition."""

from __future__ import annotations
import math
import numpy as np


def gibbs_free_energy(p: np.ndarray, b: np.ndarray, a: float) -> float:
    """Variational objective a * h(p) + sum_j p_j b_j (with log = log2)."""
    mask = p > 0
    h_p = -float(np.sum(p[mask] * np.log2(p[mask])))
    return a * h_p + float(np.dot(p, b))


def triangle_crofton_weights(pts: np.ndarray) -> tuple[float, np.ndarray]:
    """Return Delta(S) and corner Crofton weights (mu_A, mu_B, mu_C) on a 3-site planar placement."""
    l_ab = float(np.linalg.norm(pts[0] - pts[1]))
    l_bc = float(np.linalg.norm(pts[1] - pts[2]))
    l_ca = float(np.linalg.norm(pts[2] - pts[0]))
    delta = 0.5 * (l_ab + l_bc + l_ca)
    mu = np.array([delta - l_bc, delta - l_ca, delta - l_ab])
    return delta, mu


def marginal_entropies_bits(T: np.ndarray) -> np.ndarray:
    """Single-site von Neumann entropies (in bits) of normalized 3-site state T / ||T||_F."""
    psi = T / np.linalg.norm(T)
    ent = np.zeros(3)
    for s in range(3):
        mat = np.moveaxis(psi, s, 0).reshape(psi.shape[s], -1)
        eigvals = np.linalg.eigvalsh(mat @ mat.T)
        pos = eigvals[eigvals > 1e-15]
        ent[s] = -float(np.sum(pos * np.log2(pos)))
    return ent


def main() -> None:
    rng = np.random.default_rng(202604)

    # 1. Gibbs variational principle & exact KL divergence gap
    a_scale = 1.5
    b_vec = np.array([1.8, 3.4, 2.5, 4.1])
    z_part = float(np.sum(np.power(2.0, b_vec / a_scale)))
    lse = a_scale * math.log2(z_part)
    p_boltz = np.power(2.0, b_vec / a_scale) / z_part
    assert abs(gibbs_free_energy(p_boltz, b_vec, a_scale) - lse) < 1e-13

    for _ in range(500):
        p_rand = rng.dirichlet(np.ones(len(b_vec)))
        val = gibbs_free_energy(p_rand, b_vec, a_scale)
        kl = float(np.sum(p_rand * np.log2(p_rand / p_boltz)))
        assert val <= lse + 1e-13
        assert abs((lse - val) - a_scale * kl) < 1e-12
    print(f"[Ch04.1] Gibbs variational supremum = {lse:.6f} verified across 500 simplex draws.")

    # 2. Idle equilateral vertex fractional spectral value phi_S(D_{AB}(2)) = 2^{2/3}
    equil = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]])
    delta_eq, mu_eq = triangle_crofton_weights(equil)
    wire_ab = np.zeros((2, 2, 1))
    wire_ab[0, 0, 0] = wire_ab[1, 1, 0] = 1.0
    h_wire = float(np.dot(mu_eq, marginal_entropies_bits(wire_ab)))
    phi_wire = 2.0 ** (h_wire / delta_eq)
    assert abs(delta_eq - 1.5) < 1e-14 and abs(phi_wire - 2.0 ** (2.0 / 3.0)) < 1e-14
    print(f"[Ch04.2] Equilateral idle-vertex wire: H = {h_wire:.4f}, phi_S = {phi_wire:.6f} (2^(2/3))")

    # 3. Teleportation local Bell-contraction identity & transport inequality
    dims = (3, 2, 4)
    T_orig = rng.normal(size=dims)
    # Teleport site 0 via wire W0 = I_{d0} and Bell contraction B_{0x}(e_alpha (x) e_beta) = delta_{alpha,beta}
    W0 = np.eye(dims[0])
    teleported = np.einsum("ijk,ia,ia->ajk", T_orig, np.eye(dims[0]), W0)
    assert np.allclose(teleported, T_orig, atol=1e-14, rtol=0.0)

    pts_y = equil + np.array([[0.15, -0.10], [-0.05, 0.20], [0.10, 0.08]])
    _, mu_y = triangle_crofton_weights(pts_y)
    ent_T = marginal_entropies_bits(T_orig)
    diff_h = abs(float(np.dot(mu_eq - mu_y, ent_T)))
    transport_bound = sum(
        float(np.linalg.norm(equil[i] - pts_y[i])) * math.log2(dims[i]) for i in range(3)
    )
    assert diff_h <= transport_bound + 1e-13
    print(f"[Ch04.3] Transport |H(x)-H(y)| = {diff_h:.4f} <= sum ||x_i-y_i|| log2 d_i = {transport_bound:.4f}")

    # 4. Planar placement phase transition from 2D coordinates under l_AB <= 1, l_BC <= 1, l_CA <= a
    # Fix B = (0, 0), sweep A = (r1, 0) with r1 in [0, 1] and C = (r2 cos phi, r2 sin phi) with r2 in [0, 1]
    r_grid = np.linspace(0.2, 1.0, 41)
    phi_grid = np.linspace(0.0, math.pi, 721)
    r1, r2, phi = np.meshgrid(r_grid, r_grid, phi_grid, indexing="ij")
    l_ca_2d = np.sqrt(r1 ** 2 + r2 ** 2 - 2.0 * r1 * r2 * np.cos(phi))
    delta_2d = 0.5 * (r1 + r2 + l_ca_2d)

    for a_param in (1.0, 1.5, 2.0, 2.8):
        feasible = delta_2d[l_ca_2d <= a_param + 1e-12]
        best_num = float(np.max(feasible))
        best_theory = 1.0 + 0.5 * a_param if a_param <= 2.0 else 2.0
        assert abs(best_num - best_theory) < 2e-3
    # Also verify equilateral separation H(D_ABC(32)) = 7.5 > H(U_3wire) <= 5 + 1.5 log2(3) = 7.3774
    assert 1.5 * math.log2(32) > math.log2(32) + 1.5 * math.log2(3.0)
    print("[Ch04.4] 2D placement phase transition verified: 1 + a/2 (1 <= a <= 2) -> 2 (a >= 2).")


if __name__ == "__main__":
    main()
