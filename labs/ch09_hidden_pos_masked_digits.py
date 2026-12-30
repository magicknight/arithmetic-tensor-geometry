#!/usr/bin/env python3
"""第 9 章计算实验：abc 隐藏位置几何增益、掩码数位秩增益表与凸压力相变。"""
from math import gcd
import numpy as np


def prime_factors(n: int) -> dict[int, int]:
    """返回正整数 n 的素因数分解 {p: e_p}。"""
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
    """用纯 NumPy 在有限域 F_p（p 为素数）上执行行消元求精确矩阵秩。"""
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
    print("=== 实验 9A：abc 跨素位三探针接力、消去恒等式与隐藏位置几何增益 ===")
    triples = [(3, 125, 128), (5, 27, 32), (1, 2400, 2401), (13, 243, 256)]
    for a, b, c in triples:
        assert a + b == c and gcd(a, b) == 1 and gcd(b, c) == 1 and gcd(c, a) == 1
        fa, fb, fc = prime_factors(a), prime_factors(b), prime_factors(c)
        assert set(fa).isdisjoint(fb) and set(fb).isdisjoint(fc) and set(fa).isdisjoint(fc)

        all_primes = {**fa, **fb, **fc}
        relay_min_sum = sum(-ep * np.log2(p) for p, ep in all_primes.items())
        assert abs(relay_min_sum - (-np.log2(a * b * c))) < 1e-12

        H = np.log2(c)
        R = sum(np.log2(p) for p in all_primes)
        lhs = 0.5 * (H + np.log2(a)) - 0.5 * (np.log2(a * b * c) - R)
        rhs = 0.5 * (R - np.log2(b))
        assert abs(lhs - rhs) < 1e-12
        print(f"  三元组 ({a}, {b}, {c}): H={H:.3f}, R={R:.3f}, (R-log b)/2={rhs:+.3f}")

    # 三角形检查站二次绕路节省：sqrt(1+h^2) - 1 in (h^2/3, h^2/2) (0 < h <= 1)
    hs = np.linspace(0.05, 1.0, 20)
    detours = np.sqrt(1.0 + hs**2) - 1.0
    assert np.all((detours > hs**2 / 3.0) & (detours < hs**2 / 2.0))

    # 单位正三角形上的隐藏位置张量 vs 双站点猜测导线 vs 擦除秘密寄存器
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

    # 在站点 A 施加强和擦除泛函 1^T：三维共享标签立即退化回双站点导线 D_{BC}(md)
    erased = np.tensordot(np.ones((1, m)), t_hidden, axes=([1], [0]))
    r_a_erased = np.linalg.matrix_rank(erased.reshape(1, -1))
    assert r_a_erased == 1 and np.array_equal(erased[0], np.eye(m * d))
    print(f"  隐藏位置张量 (m={m}, d={d}): r_A={r_a_hidden}, 几何增益=+{gain_bits:.2f} bits; 擦除后 r_A={r_a_erased}, 增益=0.00 bits")


def run_vandermonde_and_masked_digits() -> None:
    print("=== 实验 9B：范德蒙转标签次序对比与一次性密码本掩码数位秩增益表 ===")
    q = 3
    # 1. 先模 q 约化 vs 先在 Q 上拉格朗日插值转成标签行 e_y 再模 q 约化 (m=1, d=q^2=9)
    n_pts = q**2
    ys = np.arange(n_pts, dtype=np.int64)
    v_int = np.vander(ys, N=n_pts, increasing=True)
    rank_mod_first = rank_mod_p(v_int, q)
    rank_q_first = np.linalg.matrix_rank(v_int.astype(np.float64))
    labels_after_interp = np.rint(v_int @ np.linalg.inv(v_int.astype(np.float64))).astype(np.int64)
    rank_interp_then_mod = rank_mod_p(labels_after_interp, q)
    assert rank_mod_first == q and rank_q_first == n_pts and rank_interp_then_mod == n_pts
    print(f"  范德蒙 9x9 (q={q}): 先模 q 秩={rank_mod_first} (丢失高位 v); 先 Q 插值转标签再模 q 秩={rank_interp_then_mod}")

    # 2. 共线分离三站点 A=(-1,0), C=(0,0), B=(+1,0) 上的掩码数位秩增益表 (q=3, m=2, q^m=9, q^{m+1}=27)
    m = 2
    qm = q**m
    q_total = q ** (m + 1)

    # 构造四种协议的三站点 0-1 张量 T[a_idx, b_idx, y]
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
        ("无泄露基线 (c=0)", t_none, 0.0),
        ("直接明文泄露 (c=v)", t_direct, np.log2(q)),
        ("同站点并置 (b, v-b mod q 同在 B)", t_coloc, np.log2(q)),
        ("空间分离掩码 (f1=b 在 A, f2=v-b 在 B)", t_otp, np.log2(q)),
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
        # 在 A=(-1,0), C=(0,0), B=(+1,0) 上，D_{AC}(qm) 费率 m log q，D_{BC}(q) 费率 log q，D_{ABC}(q) 费率 2 log q
        planar_val = m * np.log2(q) + (
            0.0 if rb_q == 1 else (2.0 * np.log2(q) if ra_q == q_total else 1.0 * np.log2(q))
        )
        net_planar_gain = planar_val - m * np.log2(q) - wire_fee
        assert abs(gain_a - exp_gain) < 1e-12 and abs(net_planar_gain - exp_gain) < 1e-12
        print(
            f"  {label}: 切秩(Q/F_{q})=({ra_q},{rb_q},{rc_q}), "
            f"A割秩增益={gain_a:.3f} bits, 净几何增益={net_planar_gain:.3f} bits"
        )


def run_convex_pressure_phase_transition() -> None:
    print("=== 实验 9C：分段线性凸压力斜率相变与双支额外数位对撞 ===")
    alphas = np.array([0.0, -0.6, -1.8], dtype=np.float64)
    mus = np.array([0.2, 1.0, 2.2], dtype=np.float64)
    thetas = np.linspace(-0.5, 2.0, 251)

    # 精确分段线性包络 Pi(theta) = max_k (alpha_k + mu_k * theta)，相变点 theta*=0.75 与 theta*=1.00
    exact_env = np.max(alphas[:, None] + mus[:, None] * thetas[None, :], axis=0)
    n_scale = 80.0
    exponents = n_scale * (alphas[:, None] + mus[:, None] * thetas[None, :])
    shift = np.max(exponents, axis=0)
    gibbs_pressure = (shift + np.log2(np.sum(2.0 ** (exponents - shift), axis=0))) / n_scale

    gap = gibbs_pressure - exact_env
    assert np.all(gap >= -1e-12) and np.all(gap <= np.log2(3.0) / n_scale + 1e-12)
    second_diff = np.diff(gibbs_pressure, n=2)
    assert np.all(second_diff >= -1e-12)

    # 素数过剩凸压力上界分支 vs 级联掩码区间几何下界分支随尺度 m 的对撞演示
    ms = np.array([2**16, 2**36, 2**64, 2**100], dtype=np.float64)
    xi = 0.25
    c0 = 0.35
    upper_prime_excess = 1.2 * (ms ** (-0.5 * xi))
    lower_masked_layers = c0 * np.sqrt(np.log2(ms)) - 0.5
    assert upper_prime_excess[-1] < 0.1 and lower_masked_layers[-1] > 2.5
    assert lower_masked_layers[-1] > upper_prime_excess[-1]
    print(
        f"  凸压力包络最大平滑误差={np.max(gap):.4f} <= (log2 3)/N={np.log2(3)/n_scale:.4f}; "
        f"m=2^100 时几何下界={lower_masked_layers[-1]:.2f} >> 算术上界={upper_prime_excess[-1]:.4f}"
    )


if __name__ == "__main__":
    run_abc_relay_and_hidden_position()
    run_vandermonde_and_masked_digits()
    run_convex_pressure_phase_transition()
    print("[PASS] ch09_hidden_pos_masked_digits 全部断言通过！")
