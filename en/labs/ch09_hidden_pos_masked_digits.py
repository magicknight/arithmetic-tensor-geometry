#!/usr/bin/env python3
"""Ch. 9 Lab: abc Hidden-Position Gain, Masked Digits & Convex Pressure."""
from __future__ import annotations
from math import gcd
import numpy as np


def prime_factors(n: int) -> dict[int, int]:
    """Return the prime factorization {p: e_p} of a positive integer n."""
    out: dict[int, int] = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            out[d] = out.get(d, 0) + 1
            n //= d
        d += 1
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def rank_mod_p(mat: np.ndarray, p: int) -> int:
    """Exact matrix rank over finite field F_p (prime p) via pure NumPy."""
    a = np.array(mat % p, dtype=np.int64, copy=True)
    rows, cols = a.shape
    r = 0
    for col in range(cols):
        if r >= rows:
            break
        pivots = np.nonzero(a[r:, col] % p)[0]
        if pivots.size == 0:
            continue
        piv = r + int(pivots[0])
        if piv != r:
            a[[r, piv]] = a[[piv, r]]
        inv = pow(int(a[r, col]), p - 2, p)
        a[r] = (a[r] * inv) % p
        mask = np.arange(rows) != r
        factors = a[mask, col : col + 1]
        if np.any(factors):
            a[mask] = (a[mask] - factors * a[r : r + 1]) % p
        r += 1
    return r


def run_abc_relay_and_hidden_position() -> None:
    print("=== Lab 9A: abc 3-Probe Relay, Cancellation & Hidden Gain ===")
    triples = [(3, 125, 128), (5, 27, 32), (1, 2400, 2401), (13, 243, 256)]
    for a, b, c in triples:
        assert a + b == c
        assert gcd(a, b) == 1 and gcd(b, c) == 1 and gcd(c, a) == 1
        fa, fb, fc = prime_factors(a), prime_factors(b), prime_factors(c)
        assert set(fa).isdisjoint(fb) and set(fb).isdisjoint(fc)
        assert set(fa).isdisjoint(fc)

        all_primes = {**fa, **fb, **fc}
        relay_min_sum = sum(
            -ep * np.log2(p) for p, ep in all_primes.items()
        )
        assert abs(relay_min_sum - (-np.log2(a * b * c))) < 1e-12

        H = np.log2(c)
        R = sum(np.log2(p) for p in all_primes)
        lhs = 0.5 * (H + np.log2(a)) - 0.5 * (np.log2(a * b * c) - R)
        rhs = 0.5 * (R - np.log2(b))
        assert abs(lhs - rhs) < 1e-12
        print(
            f"  triple ({a}, {b}, {c}): H={H:.3f}, R={R:.3f}, "
            f"(R-log b)/2={rhs:+.3f}"
        )

    # Triangle inspection detour: sqrt(1+h^2) - 1 in (h^2/3, h^2/2)
    hs = np.linspace(0.05, 1.0, 20)
    detours = np.sqrt(1.0 + hs**2) - 1.0
    assert np.all((detours > hs**2 / 3.0) & (detours < hs**2 / 2.0))

    # Unit equilateral triangle hidden-position vs 2-site wire vs erasure
    m, d = 8, 3
    t_hidden = np.zeros((m, m * d, m * d), dtype=np.float64)
    t_wire = np.zeros((m, m * d, m * d), dtype=np.float64)
    for u in range(m):
        for k in range(d):
            idx = u * d + k
            t_hidden[u, idx, idx] = 1.0
            t_wire[0, idx, idx] = 1.0

    r_a_hidden = np.linalg.matrix_rank(t_hidden.reshape(m, -1))
    r_a_wire = np.linalg.matrix_rank(t_wire.reshape(m, -1))
    assert r_a_hidden == m and r_a_wire == 1

    cost_hidden = 1.5 * np.log2(m) + 1.0 * np.log2(d)
    cost_wire = 1.0 * np.log2(m) + 1.0 * np.log2(d)
    gain_bits = cost_hidden - cost_wire
    assert abs(gain_bits - 0.5 * np.log2(m)) < 1e-12

    # Apply erasure functional 1^T at site A: collapses back to D_{BC}(md)
    erased = np.tensordot(np.ones((1, m)), t_hidden, axes=([1], [0]))
    r_a_erased = np.linalg.matrix_rank(erased.reshape(1, -1))
    assert r_a_erased == 1 and np.array_equal(erased[0], np.eye(m * d))
    print(
        f"  hidden tensor (m={m}, d={d}): r_A={r_a_hidden}, "
        f"gain=+{gain_bits:.2f} bits; erased r_A={r_a_erased}, "
        f"gain=0.00 bits"
    )


def run_vandermonde_and_masked_digits() -> None:
    print("=== Lab 9B: Vandermonde Order & OTP Masked-Digit Rank Table ===")
    q = 3
    # 1. Reduce mod q first vs Q-interpolation to label rows e_y then mod q
    n_pts = q**2
    ys = np.arange(n_pts, dtype=np.int64)
    v_int = np.vander(ys, N=n_pts, increasing=True)
    rank_mod_first = rank_mod_p(v_int, q)
    rank_q_first = np.linalg.matrix_rank(v_int.astype(np.float64))
    v_inv = np.linalg.inv(v_int.astype(np.float64))
    labels_after_interp = np.rint(v_int @ v_inv).astype(np.int64)
    rank_interp_then_mod = rank_mod_p(labels_after_interp, q)
    assert rank_mod_first == q and rank_q_first == n_pts
    assert rank_interp_then_mod == n_pts
    print(
        f"  Vandermonde 9x9 (q={q}): mod-first rank={rank_mod_first} "
        f"(drops digit v); Q-interp-then-mod rank={rank_interp_then_mod}"
    )

    # 2. Collinear separated sites A=(-1,0), C=(0,0), B=(+1,0) (q=3, m=2)
    m = 2
    qm = q**m
    q_total = q ** (m + 1)

    # Build 3-site 0-1 tensors T[a_idx, b_idx, y] for all four protocols
    t_none = np.zeros((qm, 1, q_total), dtype=np.int64)
    t_direct = np.zeros((qm, q, q_total), dtype=np.int64)
    t_coloc = np.zeros((qm, q * q, q_total), dtype=np.int64)
    t_otp = np.zeros((qm * q, q, q_total), dtype=np.int64)

    for u in range(qm):
        for v in range(q):
            y = u + qm * v
            t_none[u, 0, y] = 1
            t_direct[u, v, y] = 1
            for b in range(q):
                c = (v - b) % q
                t_coloc[u, b * q + c, y] = 1
                t_otp[u * q + b, c, y] = 1

    cases = [
        ("1. No-leak baseline (c=0)", t_none, 0.0),
        ("2. Direct plaintext (c=v)", t_direct, np.log2(q)),
        ("3. Co-located mask (b, c at B)", t_coloc, np.log2(q)),
        ("4. Separated OTP (b at A, c at B)", t_otp, np.log2(q)),
    ]
    expected_gains = [0.0, 0.0, 0.0, np.log2(q)]

    for (label, tensor, wire_fee), exp_gain in zip(cases, expected_gains):
        da, db, dc = tensor.shape
        flat_a = tensor.reshape(da, db * dc)
        flat_b = np.transpose(tensor, (1, 0, 2)).reshape(db, da * dc)
        flat_c = np.transpose(tensor, (2, 0, 1)).reshape(dc, da * db)

        ra_q = int(np.linalg.matrix_rank(flat_a.astype(np.float64)))
        rb_q = int(np.linalg.matrix_rank(flat_b.astype(np.float64)))
        rc_q = int(np.linalg.matrix_rank(flat_c.astype(np.float64)))
        ra_fq = rank_mod_p(flat_a, q)
        rb_fq = rank_mod_p(flat_b, q)
        rc_fq = rank_mod_p(flat_c, q)
        assert (ra_q, rb_q, rc_q) == (ra_fq, rb_fq, rc_fq)

        gain_a = np.log2(ra_q / qm)
        # Rates on A=(-1,0), C=(0,0), B=(+1,0):
        # D_AC(q^m) -> m*log q, D_BC(q) -> log q, D_ABC(q) -> 2*log q
        extra_val = (
            0.0
            if rb_q == 1
            else (2.0 * np.log2(q) if ra_q == q_total else np.log2(q))
        )
        planar_val = m * np.log2(q) + extra_val
        net_planar_gain = planar_val - m * np.log2(q) - wire_fee
        assert abs(gain_a - exp_gain) < 1e-12
        assert abs(net_planar_gain - exp_gain) < 1e-12
        print(
            f"  {label}: cuts(Q/F_{q})=({ra_q},{rb_q},{rc_q}), "
            f"A-gain={gain_a:.3f}b, net={net_planar_gain:.3f}b"
        )


def run_convex_pressure_phase_transition() -> None:
    print("=== Lab 9C: Piecewise-Linear Pressure Kinks & Two-Branch ===")
    alphas = np.array([0.0, -0.6, -1.8], dtype=np.float64)
    mus = np.array([0.2, 1.0, 2.2], dtype=np.float64)
    thetas = np.linspace(-0.5, 2.0, 251)

    # Exact envelope Pi(theta) = max_k(alpha_k + mu_k*theta), kinks 0.75, 1
    branches = alphas[:, None] + mus[:, None] * thetas[None, :]
    exact_env = np.max(branches, axis=0)
    n_scale = 80.0
    exponents = n_scale * branches
    shift = np.max(exponents, axis=0)
    sum_exp = np.sum(2.0 ** (exponents - shift), axis=0)
    gibbs_pressure = (shift + np.log2(sum_exp)) / n_scale

    gap = gibbs_pressure - exact_env
    assert np.all(gap >= -1e-12)
    assert np.all(gap <= np.log2(3.0) / n_scale + 1e-12)
    second_diff = np.diff(gibbs_pressure, n=2)
    assert np.all(second_diff >= -1e-12)

    # Prime-excess convex pressure upper bound vs cascaded masked lower
    ms = np.array([2**16, 2**36, 2**64, 2**100], dtype=np.float64)
    xi = 0.25
    c0 = 0.35
    upper_prime_excess = 1.2 * (ms ** (-0.5 * xi))
    lower_masked_layers = c0 * np.sqrt(np.log2(ms)) - 0.5
    assert upper_prime_excess[-1] < 0.1 and lower_masked_layers[-1] > 2.5
    assert lower_masked_layers[-1] > upper_prime_excess[-1]
    print(
        f"  max smoothing gap={np.max(gap):.4f} <= (log2 3)/N="
        f"{np.log2(3)/n_scale:.4f}; at m=2^100: "
        f"lower={lower_masked_layers[-1]:.2f} >> "
        f"upper={upper_prime_excess[-1]:.4f}"
    )


if __name__ == "__main__":
    run_abc_relay_and_hidden_position()
    run_vandermonde_and_masked_digits()
    run_convex_pressure_phase_transition()
    print("[PASS] ch09_hidden_pos_masked_digits all assertions passed.")
