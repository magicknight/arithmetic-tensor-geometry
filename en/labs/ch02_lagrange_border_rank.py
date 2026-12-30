"""Ch. 2 Lab: Lagrange Addition Tensor, W Border Rank & F_p Breakdown."""

from __future__ import annotations
import numpy as np


def build_addition_tensor(m: int, n: int) -> np.ndarray:
    """Exact integer addition tensor T_add[i, j, i + j] = 1."""
    T = np.zeros((m, n, m + n - 1), dtype=float)
    for i in range(m):
        for j in range(n):
            T[i, j, i + j] = 1.0
    return T


def lagrange_addition_reconstruction(
    m: int, n: int, nodes: np.ndarray
) -> np.ndarray:
    """Reconstruct T_add^{(m, n)} with rank r = m + n - 1 via Lagrange."""
    r = m + n - 1
    assert len(nodes) == r
    A_mat = np.vander(nodes, N=m, increasing=True).T
    B_mat = np.vander(nodes, N=n, increasing=True).T
    V_full = np.vander(nodes, N=r, increasing=True)
    C_mat = np.linalg.inv(V_full)
    return np.einsum("ir,jr,kr->ijk", A_mat, B_mat, C_mat)


def kron_3site(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Same-site Kronecker product of two 3-site tensors."""
    return np.kron(X, Y)


def main() -> None:
    # 1. Lagrange rank-(m+n-1) exact reconstruction of T_add^{(3, 3)}
    m, n = 3, 3
    r = m + n - 1
    T_exact = build_addition_tensor(m, n)
    nodes = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    T_lag = lagrange_addition_reconstruction(m, n, nodes)
    err_add = float(np.max(np.abs(T_lag - T_exact)))
    assert err_add < 1e-12
    print(
        f"[Ch02.1] T_add^({m},{n}): Lagrange rank-{r} err = {err_add:.2e} "
        f"(nonneg rank = {m * n})"
    )

    # 2. 3-qubit W tensor: exact rank 3 (Jordan slice) vs border rank 2
    e0, e1 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    W = (
        np.einsum("i,j,k->ijk", e1, e0, e0)
        + np.einsum("i,j,k->ijk", e0, e1, e0)
        + np.einsum("i,j,k->ijk", e0, e0, e1)
    )
    jordan = W[1] @ np.linalg.inv(W[0])
    assert np.allclose(jordan @ jordan, 0.0) and not np.allclose(
        jordan, 0.0
    )

    # Synchronized n-copy extraction from F(t) = ((e0+t*e1)^3 - e0^3) / t
    e0_cube = np.einsum("i,j,k->ijk", e0, e0, e0)
    for n_copy in (1, 2, 3):
        W_pow = W
        for _ in range(n_copy - 1):
            W_pow = kron_3site(W_pow, W)
        deg = 2 * n_copy
        t_nodes = np.array([0.25 * (k + 1) for k in range(deg + 1)])
        V_sys = np.vander(t_nodes, N=deg + 1, increasing=True).T
        e_const = np.zeros(deg + 1)
        e_const[0] = 1.0
        weights = np.linalg.solve(V_sys, e_const)

        extracted = np.zeros_like(W_pow)
        for t_val, w_val in zip(t_nodes, weights):
            u = e0 + t_val * e1
            F_t = (np.einsum("i,j,k->ijk", u, u, u) - e0_cube) / t_val
            F_pow = F_t
            for _ in range(n_copy - 1):
                F_pow = kron_3site(F_pow, F_t)
            extracted += w_val * F_pow

        err_w = float(np.max(np.abs(extracted - W_pow)))
        max_coeff = float(np.max(np.abs(weights) / (t_nodes ** n_copy)))
        rk_ub = (2 * n_copy + 1) * (2 ** n_copy)
        assert err_w < 1e-9
        print(
            f"[Ch02.2] W^(x{n_copy}): rank <= {rk_ub:2d} "
            f"(vs 3^{n_copy}={3 ** n_copy:2d}), err = {err_w:.2e}, "
            f"max|c/t^n| = {max_coeff:.2e}"
        )

    # Confirm asymptotic crossover (2n + 1) * 2^n < 3^n at n = 7
    assert (2 * 6 + 1) * (2 ** 6) > (3 ** 6)
    assert (2 * 7 + 1) * (2 ** 7) < (3 ** 7)

    # 3. Finite-field F_p Lagrange denominator breakdown when r > p
    for p, req_nodes in ((2, 3), (3, 4), (5, 6)):
        cand = np.arange(req_nodes, dtype=int) % p
        diffs = cand[:, None] - cand[None, :]
        off_diag = diffs[~np.eye(req_nodes, dtype=bool)]
        assert np.any(off_diag % p == 0)
    print(
        "[Ch02.3] F_p denominator collision verified for r > p "
        "across p in {2, 3, 5}."
    )


if __name__ == "__main__":
    main()
