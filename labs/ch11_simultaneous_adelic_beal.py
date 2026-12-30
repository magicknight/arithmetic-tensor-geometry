"""Chapter 11 Lab: Simultaneous Adelic Comparison, Frequency Windows, Beal & Powerful Gaps."""

from __future__ import annotations
import math
import numpy as np


def p_adic_abs(n: int, p: int) -> float:
    """Normalized p-adic absolute value |n|_p = p^{-v_p(n)} for nonzero integer n."""
    assert n != 0
    m = abs(int(n))
    v = 0
    while m % p == 0:
        m //= p
        v += 1
    return float(p) ** (-v)


def rect_window_increment(h0: float, r1: float, r2: float, beta: float) -> float:
    """Closed-form integral int_{r1}^{r2} (h0 - beta / r)_+ dr / r."""
    if beta <= 0.0:
        return h0 * math.log(r2 / r1)
    r_star = max(r1, min(r2, beta / h0))
    return h0 * math.log(r2 / r_star) - beta * (1.0 / r_star - 1.0 / r2)


def two_layer_b_T(T: float, c: float, d: float) -> float:
    """Exact optimal du/u^2 two-layer P^1 proximity score b_T(c, d) from [ASH] Theorem 1.1."""
    num = max(0.0, math.sqrt(T * max(d, 0.0)) - math.sqrt(2.0 * c - d)) ** 2
    return d - num / (T - 1.0)


def main() -> None:
    # 1. All-scale Simultaneous Adelic Matrix Comparison & Universal Minimax Probe Law
    # Non-diagonal integer matrix T = U diag(1, 6, 60) V with U, V in SL_3(Z) (globally coprime entries)
    U = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=np.int64)
    V = np.array([[1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.int64)
    smith_d = (1, 6, 60)
    T_mat = U @ np.diag(smith_d) @ V
    assert abs(round(float(np.linalg.det(U)))) == 1 and abs(round(float(np.linalg.det(V)))) == 1
    entry_gcd = math.gcd(*[int(x) for x in T_mat.ravel()])
    assert entry_gcd == 1
    frob_log2 = math.log2(float(np.linalg.norm(T_mat.astype(float), ord="fro")))

    q_rank = len(smith_d)
    primes = (2, 3, 5)
    for lam in (0.25, 1.0, 4.0):
        total_loss = 0.0
        for p in primes:
            denom = sum(p_adic_abs(dj, p) ** lam for dj in smith_d)
            total_loss += math.log2(q_rank / denom)
        assert total_loss <= lam * frob_log2 + 1e-12
    print(f"[Ch11.1] Smith loss at the sampled scales checked (gcd={entry_gcd}, log2||T||_F={frob_log2:.4f}).")

    # Minimax universal probe law vs deterministic probe failure on 3 cyclic p-divisible test vectors
    loss_table = np.array([[2.0, 0.0, 1.0], [1.0, 2.0, 0.0], [0.0, 1.0, 2.0]])  # L[tensor_i, probe_j]
    det_worst = np.max(loss_table, axis=0)          # Every deterministic probe j suffers worst loss 2.0
    mu_univ = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    rand_worst = float(np.max(loss_table @ mu_univ))  # Single law mu_univ caps ALL tensors at 1.0!
    assert float(np.min(det_worst)) == 2.0 and abs(rand_worst - 1.0) < 1e-14

    # 2. Finite-ring Z / 2^b Z polynomial valuation shift & frequency-window quadrature
    b = 7
    mod_n = 1 << b
    xs = np.arange(mod_n, dtype=np.int64)
    x1, x2 = np.meshgrid(xs, xs, indexing="ij")
    for s_val in (0, 1, 2, 3, 4):
        # Least 2-adic valuation among nonconstant coefficients is s_val (unit odd factor 3 * 2^s_val)
        poly_vals = (19 + (3 << s_val) * x1 + (5 << (s_val + 1)) * (x2 * x2)) % mod_n
        _, counts = np.unique(poly_vals, return_counts=True)
        probs = counts / float(poly_vals.size)
        ent_bits = -float(np.sum(probs * np.log2(probs)))
        assert abs(ent_bits - float(b - s_val)) < 1e-12

    # Continuous rectangular window quadrature vs closed-form (H0 - beta/r)_+ dr/r
    h0, r1, r2, beta = 1.6, 0.8, 4.0, 2.0
    r_grid = np.linspace(r1, r2, 400_000)
    dr = (r2 - r1) / len(r_grid)
    r_mid = r1 + (np.arange(len(r_grid)) + 0.5) * dr
    num_win = float(np.sum(np.maximum(0.0, h0 - beta / r_mid) / r_mid)) * dr
    exact_win = rect_window_increment(h0, r1, r2, beta)
    assert abs(num_win - exact_win) < 1e-10

    # Verify two-layer P^1 du/u^2 optimization b_T(c, d)
    T_ratio, c_val, d_val = 2.5, 1.8, 1.1
    u_mid = 1.0 + (np.arange(80_000) + 0.5) * ((T_ratio - 1.0) / 80_000)
    du = (T_ratio - 1.0) / 80_000
    w_candidates = np.linspace(0.2, 2.5, 600)[:, None]
    i2_vals = np.minimum(np.minimum(w_candidates * u_mid, d_val), 2.0 * c_val - w_candidates * u_mid)
    scores = (T_ratio / (T_ratio - 1.0)) * np.sum(i2_vals / (u_mid ** 2), axis=1) * du
    assert abs(float(np.max(scores)) - two_layer_b_T(T_ratio, c_val, d_val)) < 2e-5
    print(f"[Ch11.2] Window increment = {exact_win:.6f} & two-layer b_T = {two_layer_b_T(T_ratio, c_val, d_val):.6f} verified.")

    # 3. Beal's conjecture scan (a^i + b^j = c^k <= 2*10^6, i,j,k >= 3) & Browkin-Brzezinski 3-full identity
    cap = 2_000_000
    high_powers: dict[int, list[tuple[int, int]]] = {}
    for base in range(1, int(round(cap ** (1.0 / 3.0))) + 2):
        val = base ** 3
        exp = 3
        while val <= cap:
            high_powers.setdefault(val, []).append((base, exp))
            if base == 1:
                break
            val *= base
            exp += 1
    vals_sorted = sorted(high_powers.keys())
    common_hits = 0
    for idx_u, u_val in enumerate(vals_sorted):
        for v_val in vals_sorted[idx_u:]:
            w_val = u_val + v_val
            if w_val > cap:
                break
            if w_val in high_powers:
                for bx, ix in high_powers[u_val]:
                    for by, jy in high_powers[v_val]:
                        for bz, kz in high_powers[w_val]:
                            g_all = math.gcd(bx, math.gcd(by, bz))
                            assert g_all > 1, f"Coprime Beal counterexample: {bx}^{ix}+{by}^{jy}={bz}^{kz}"
                            common_hits += 1
    assert common_hits >= 5
    # Verify Browkin-Brzezinski 3-full non-power difference & signed Catalan 9 - 8 = 1
    assert 919 ** 3 - 271 ** 3 == (2 ** 3) * (3 ** 5) * (73 ** 3) and math.gcd(919, 271) == 1
    assert 3 ** 2 - 2 ** 3 == 1
    print(f"[Ch11.3] Beal scan <= {cap}: {common_hits} common-factor hits, 0 coprime hits.")

    # 4. Erdos-Mollin-Walsh powerful progressions, mod-4 obstruction & radical deficit
    n_lim = 200_000
    is_powerful = np.ones(n_lim + 1, dtype=bool)
    is_powerful[0] = False
    is_prime = np.ones(n_lim + 1, dtype=bool)
    rad = np.ones(n_lim + 1, dtype=np.int64)
    p_simp = np.ones(n_lim + 1, dtype=np.int64)
    for p in range(2, n_lim + 1):
        if is_prime[p]:
            is_prime[p * p :: p] = False
            rad[p::p] *= p
            mults = np.arange(p, n_lim + 1, p)
            simple_mask = mults % (p * p) != 0
            is_powerful[mults[simple_mask]] = False
            p_simp[mults[simple_mask]] *= p

    powerful_nums = np.nonzero(is_powerful)[0]
    assert np.all(powerful_nums % 4 != 2), "No powerful integer can be 2 mod 4"
    # Verify rad(m)^2 <= m * P_simp(m) identically for all 1 <= m <= n_lim
    m_idx = np.arange(1, n_lim + 1, dtype=np.int64)
    assert np.all(rad[1:] * rad[1:] <= m_idx * p_simp[1:])

    # Assert zero powerful 3-term progressions for step d = 1 or d = 2
    for d_step in (1, 2):
        triples = np.nonzero(is_powerful[: n_lim - 2 * d_step] & is_powerful[d_step : n_lim - d_step] & is_powerful[2 * d_step : n_lim])[0]
        assert len(triples) == 0, f"Found forbidden step-{d_step} powerful triple at {triples}"

    # Verify primitive step-44 progression (81, 125, 169) satisfies EMW lower bound d > n^(1 - 3/sqrt(10)) / 52
    beta_emw = 1.0 - 3.0 / math.sqrt(10.0)
    assert is_powerful[81] and is_powerful[125] and is_powerful[169]
    assert 44 > (125.0 ** beta_emw) / 52.0
    print(f"[Ch11.4] EMW sieve <= {n_lim}: {len(powerful_nums)} powerful ints, 0 triples at d in {{1,2}}, rad^2 <= m*P_simp PASS.")


if __name__ == "__main__":
    main()
