#!/usr/bin/env python3
"""Chapter 8 Lab: Adelic Product Formula, Q(i) Gap-Sum & Multi-Probe Relay.

Verifies:
1. Product formula sum_v n_v log2 |x|_v = 0 over Q and Gaussian field Q(i)
   (complex archimedean, ramified 1+i, inert 3 & 7, split 2+-i & 3+-2i).
2. Scale invariance h(alpha*T) = h(T), nonnegativity g_{v,lam}(T) >= 0, and
   all-scale Matrix Gap-Sum bound sum_v n_v g_{v,lam}(T) <= lam*(h(T)-1/2).
3. Multi-probe place-by-place relay sum_v min_r log2 |x_r|_v = -log2(72) on
   (1, 8, 9), plus Markov selection of a simultaneous good prime place v*.
"""

from __future__ import annotations
import math
import numpy as np

# Gaussian primes above rational p <= 17: (name, pi_complex, norm_p, n_v)
QI_FINITE_PLACES: list[tuple[str, complex, int, float]] = [
    ("v_{1+i}", 1 + 1j, 2, 1.0),
    ("v_3", 3 + 0j, 9, 1.0),  # |x|_{v_3} = 3^(-ord_3(x)) = 9^(-ord_3(x)/2)
    ("v_{2+i}", 2 + 1j, 5, 0.5),
    ("v_{2-i}", 2 - 1j, 5, 0.5),
    ("v_7", 7 + 0j, 49, 1.0),
    ("v_11", 11 + 0j, 121, 1.0),
    ("v_{3+2i}", 3 + 2j, 13, 0.5),
    ("v_{3-2i}", 3 - 2j, 13, 0.5),
    ("v_{4+i}", 4 + 1j, 17, 0.5),
    ("v_{4-i}", 4 - 1j, 17, 0.5),
]


def gauss_divmod_exact(
    z: tuple[int, int], pi: tuple[int, int]
) -> tuple[bool, tuple[int, int]]:
    """Test exact divisibility of z = a + b*i by pi in Z[i]."""
    a, b = z
    c, d = pi
    norm_pi = c * c + d * d
    num_re = a * c + b * d
    num_im = b * c - a * d
    if num_re % norm_pi == 0 and num_im % norm_pi == 0:
        return True, (num_re // norm_pi, num_im // norm_pi)
    return False, (0, 0)


def qi_ord_int(z: tuple[int, int], pi: tuple[int, int]) -> int:
    """Exact pi-adic valuation ord_pi(z) for nonzero z in Z[i]."""
    assert z != (0, 0)
    k = 0
    cur = z
    while True:
        ok, q = gauss_divmod_exact(cur, pi)
        if not ok:
            return k
        cur = q
        k += 1


def qi_abs_v(
    num: tuple[int, int], den: tuple[int, int], pi_c: complex, n_v: float
) -> float:
    """Normalized local absolute value |num/den|_v on Q(i)."""
    pi = (int(round(pi_c.real)), int(round(pi_c.imag)))
    ord_v = qi_ord_int(num, pi) - qi_ord_int(den, pi)
    norm_pi = pi[0] * pi[0] + pi[1] * pi[1]
    return float(norm_pi) ** (-ord_v / (2.0 * n_v))


def evaluate_qi_matrix_adelic(
    num_mat: np.ndarray, den: tuple[int, int], delta: float, lam: float
) -> tuple[float, float, dict[str, float]]:
    """Compute (h(T), sum_v n_v g_{v,lam}(T), gaps) for 2x2 T over Q(i)."""
    den_c = complex(den[0], den[1])
    T_c = num_mat / den_c
    rank_r = int(np.linalg.matrix_rank(T_c))
    assert rank_r == 2
    H_val = delta * math.log2(rank_r)

    sv = np.linalg.svd(T_c, compute_uv=False)
    F_inf = float(np.linalg.norm(T_c, ord="fro"))
    tau_inf = delta + 0.5 * lam
    P_inf = tau_inf * math.log2(float(np.sum(np.power(sv, lam / tau_inf))))
    g_inf = H_val + lam * math.log2(F_inf) - P_inf

    h_total = 1.0 * math.log2(F_inf)
    gap_sum = 1.0 * g_inf
    gaps = {"v_inf": g_inf}

    det_c = num_mat[0, 0] * num_mat[1, 1] - num_mat[0, 1] * num_mat[1, 0]
    det_num = (int(round(det_c.real)), int(round(det_c.imag)))
    den_sq = (den[0] * den[0] - den[1] * den[1], 2 * den[0] * den[1])

    for v_name, pi_c, _, n_v in QI_FINITE_PLACES:
        entry_vals = []
        for idx in np.ndindex(2, 2):
            z_c = num_mat[idx]
            z_int = (int(round(z_c.real)), int(round(z_c.imag)))
            if z_int != (0, 0):
                entry_vals.append(qi_abs_v(z_int, den, pi_c, n_v))
        F_v = max(entry_vals)
        det_abs = qi_abs_v(det_num, den_sq, pi_c, n_v)
        s1 = F_v
        s2 = det_abs / s1
        e_p = lam / delta
        P_v = delta * math.log2((s1**e_p) + (s2**e_p))
        g_v = H_val + lam * math.log2(F_v) - P_v
        assert g_v >= -1e-12, f"Negative gap {g_v} at {v_name}"
        h_total += n_v * math.log2(F_v)
        gap_sum += n_v * g_v
        if abs(g_v) > 1e-12 or abs(math.log2(F_v)) > 1e-12:
            gaps[v_name] = g_v

    return h_total, gap_sum, gaps


def main() -> None:
    # 1. Product formula on Q(i): x = 3*(2+i)^2 / (2*(1+i)) = (9+12i)/(2+2i)
    num_x, den_x = (9, 12), (2, 2)
    x_c = complex(*num_x) / complex(*den_x)
    pf_sum = 1.0 * math.log2(abs(x_c))
    for _, pi_c, _, n_v in QI_FINITE_PLACES:
        pf_sum += n_v * math.log2(qi_abs_v(num_x, den_x, pi_c, n_v))
    assert abs(pf_sum) < 1e-12, f"Product formula failed: {pf_sum}"
    print(f"[Ch08.1] Q(i) Product Formula: sum n_v log|x|_v = {pf_sum:.2e}")

    # 2. All-scale Gap-Sum bound & projective scale invariance on Q(i)
    T_num = np.array(
        [[2 + 1j, 3 + 0j], [0 + 0j, 1 + 1j]], dtype=np.complex128
    )
    delta, lam = 1.5, 1.0
    h1, gsum1, _ = evaluate_qi_matrix_adelic(T_num, (1, 0), delta, lam)
    h2, gsum2, _ = evaluate_qi_matrix_adelic(
        T_num * (2 - 1j), (3, 0), delta, lam
    )
    assert abs(h1 - h2) < 1e-12 and abs(gsum1 - gsum2) < 1e-12
    for scale in (0.25, 1.0, 2.0, 4.0):
        height, loss, gaps = evaluate_qi_matrix_adelic(
            T_num, (1, 0), delta, scale
        )
        _, other, _ = evaluate_qi_matrix_adelic(
            T_num * (2 - 1j), (3, 0), delta, scale
        )
        assert min(gaps.values()) >= -1e-12 and abs(loss - other) < 1e-12
        assert loss <= scale * (height - 0.5) + 1e-12
        _, loss_id, _ = evaluate_qi_matrix_adelic(
            np.eye(2), (1, 0), delta, scale
        )
        assert abs(loss_id) < 1e-12
    print(
        f"[Ch08.2] Q(i) Gap-Sum (Delta={delta}, lam={lam}): "
        f"sum n_v g_v={gsum1:.5f} <= lam*h(T)={lam * h1:.5f} "
        f"(scale diff {abs(h1 - h2):.1e})"
    )

    # 3. Multi-probe relay on (1, 8, 9) and Markov simultaneous good place
    probes = (1, 8, 9)
    primes = (2, 3, 5, 7)
    relay_sum = min(math.log2(float(x)) for x in probes)
    for p in primes:
        vals = []
        for x in probes:
            v_p, tmp = 0, x
            while tmp % p == 0:
                tmp //= p
                v_p += 1
            vals.append(-v_p * math.log2(float(p)))
        relay_sum += min(vals)
    assert abs(relay_sum - (-math.log2(72.0))) < 1e-12

    cand_primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
    test_diags = [(1, 2), (1, 3), (1, 5), (1, 7)]
    r_cnt, M_pool = len(test_diags), len(cand_primes)
    gap_table = np.zeros((r_cnt, M_pool), dtype=np.float64)
    budgets = np.zeros(r_cnt, dtype=np.float64)
    for j, (_, m_val) in enumerate(test_diags):
        budgets[j] = 0.5 * math.log2(1.0 + float(m_val * m_val))
        for idx_p, p in enumerate(cand_primes):
            vp = 1 if (m_val % p == 0) else 0
            P_p = 1.0 * math.log2(1.0 + float(p) ** (-vp))
            gap_table[j, idx_p] = 1.0 - P_p
        assert float(np.sum(gap_table[j])) <= budgets[j] + 1e-12

    good_indices = [
        i
        for i in range(M_pool)
        if all(
            gap_table[j, i] <= r_cnt * budgets[j] / M_pool
            for j in range(r_cnt)
        )
    ]
    assert len(good_indices) == 10 and cand_primes[good_indices[0]] == 11
    best_p = cand_primes[good_indices[0]]
    print(
        f"[Ch08.3] Relay (1,8,9): sum min={relay_sum:.5f}=-log2(72); "
        f"Markov={len(good_indices)}/{M_pool} (first p*={best_p}) -- PASS"
    )


if __name__ == "__main__":
    main()
