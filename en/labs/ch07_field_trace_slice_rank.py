#!/usr/bin/env python3
"""Chapter 7 Lab: Field-Trace Transfer in Z[sqrt(2)] & 3D Base-d Disguise.

Verifies:
1. Exact arithmetic in Z[sqrt(2)]: unit powers (3 - 2*sqrt(2))^k and trace
   amplifiers w_q = 1 - (3 - 2*sqrt(2))^(2^(q-1)) with Tr(w_q*T) in 2^q Z.
2. Border-rank-2 W-tensor evaluated at algebraic unit tau in Z[sqrt(2)]
   (whose inverse tau^-1 is ALSO an algebraic integer), transferred via
   field trace + factor rounding (b = D*h) into W = Z + G + L.
3. 3D base-d rank-1 (slice-rank-1) disguise Z_{ijk} = 2^{q(i+d*j-(d+1)k)}
   for D_{ABC}(d) when denominator growth is unrestricted (b = q*(d^2 - 1)).
"""

from __future__ import annotations
import math
import numpy as np


def zsqrt2_mul(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
    """Exact product (a + b*sqrt(2))*(c + d*sqrt(2)) in Z[sqrt(2)]."""
    a, b = x
    c, d = y
    return (a * c + 2 * b * d, a * d + b * c)


def zsqrt2_pow(x: tuple[int, int], exp: int) -> tuple[int, int]:
    """Exact binary exponentiation in Z[sqrt(2)]."""
    res = (1, 0)
    base = x
    e = exp
    while e > 0:
        if e & 1:
            res = zsqrt2_mul(res, base)
        base = zsqrt2_mul(base, base)
        e >>= 1
    return res


def zsqrt2_embed(x: tuple[int, int], sign: int) -> float:
    """Evaluate real embedding sigma_+(x) (+1) or sigma_-(x) (-1)."""
    return float(x[0]) + float(sign) * math.sqrt(2.0) * float(x[1])


def main() -> None:
    # 1. Verify trace amplifier w_q = 1 - (3 - 2*sqrt(2))^(2^(q-1))
    xi0 = (3, -2)  # (1 - sqrt(2))^2 = 3 - 2*sqrt(2), inverse is (3, +2)
    assert zsqrt2_mul(xi0, (3, 2)) == (1, 0), "Unit inverse identity failed"

    print("[Ch07.1] Z[sqrt(2)] Trace Amplifiers w_q = 1 - xi0^(2^(q-1)):")
    for q in (1, 2, 3, 4):
        delta_q = zsqrt2_pow(xi0, 2 ** (q - 1))
        w_q = (1 - delta_q[0], -delta_q[1])
        for sample in ((1, 0), (0, 1), (7, -5), (-11, 13)):
            prod = zsqrt2_mul(w_q, sample)
            trace_val = 2 * prod[0]
            assert trace_val % (2**q) == 0
        dev = abs(1.0 - zsqrt2_embed(w_q, +1))
        print(
            f"         q={q}: w_q={w_q[0]}+({w_q[1]})*sqrt(2), "
            f"|1-sigma_+(w_q)|={dev:.3e}, Tr(w_q*O_K) subset 2^{q} Z"
        )

    # 2. Unit border-rank-2 W-tensor transfer + degree-3 factor rounding
    W = np.zeros((2, 2, 2), dtype=np.float64)
    W[1, 0, 0] = W[0, 1, 0] = W[0, 0, 1] = 1.0

    tau = zsqrt2_pow((3, -2), 3)     # sigma_+(tau) ~ 5.05e-3 in Z[sqrt(2)]
    tau_inv = zsqrt2_pow((3, 2), 3)  # tau^-1 in Z[sqrt(2)], no denominator
    assert zsqrt2_mul(tau, tau_inv) == (1, 0)

    q_tr = 3
    delta_tr = zsqrt2_pow(xi0, 2 ** (q_tr - 1))
    w_tr = (1 - delta_tr[0], -delta_tr[1])

    # T(tau) = tau^-1 * ((e0 + tau*e1)^x3 - e0^x3)
    tau2 = zsqrt2_mul(tau, tau)
    G_tensor = np.zeros((2, 2, 2), dtype=np.float64)
    for idx in np.ndindex(2, 2, 2):
        ones = sum(idx)
        if ones == 0:
            coeff = (0, 0)
        elif ones == 1:
            coeff = (1, 0)
        elif ones == 2:
            coeff = tau
        else:
            coeff = tau2
        wt = zsqrt2_mul(w_tr, coeff)
        tr_int = 2 * wt[0]
        assert tr_int % (2**q_tr) == 0
        G_tensor[idx] = float(tr_int)

    # Conjugate rank-2 real tensor V = -sigma_-(w_tr) * T(tau_-)
    w_minus = zsqrt2_embed(w_tr, -1)
    tau_minus = zsqrt2_embed(tau, -1)
    tau_inv_minus = zsqrt2_embed(tau_inv, -1)
    scale_c = -w_minus * tau_inv_minus
    h_fac = 24
    cbrt_s = math.copysign(abs(scale_c) ** (1.0 / 3.0), scale_c)
    grid = float(2**h_fac)
    f1 = np.rint(cbrt_s * np.array([1.0, tau_minus]) * grid) / grid
    f2 = np.rint(cbrt_s * np.array([1.0, 0.0]) * grid) / grid
    Z_round = (
        np.einsum("i,j,k->ijk", f1, f1, f1)
        - np.einsum("i,j,k->ijk", f2, f2, f2)
    )
    b_deg = 3 * h_fac
    L_rem = W - Z_round - G_tensor
    err_W = float(np.linalg.norm(L_rem.ravel()))
    assert err_W < 0.015
    print(
        f"[Ch07.2] W-Tensor Transfer (q={q_tr}, h={h_fac}, b=3h={b_deg}): "
        f"rank(Z)<=2, G in 2^{q_tr} Z, ||W-Z-G||_F={err_W:.5f}"
    )

    # 3. 3D base-d rank-1 disguise Z_{ijk} = 2^{q*(i + d*j - (d+1)*k)}
    d, q3 = 4, 3
    ii, jj, kk = np.ogrid[0:d, 0:d, 0:d]
    exponents = ii + d * jj - (d + 1) * kk
    Z3 = np.power(2.0, q3 * exponents)
    D_abc = np.zeros((d, d, d), dtype=np.float64)
    for k in range(d):
        D_abc[k, k, k] = 1.0
    G3 = np.where(exponents > 0, -Z3, 0.0)
    L3 = np.where(exponents < 0, -Z3, 0.0)
    assert np.allclose(Z3 + G3 + L3, D_abc, atol=0.0, rtol=0.0)
    assert np.all(np.rint(G3).astype(np.int64) % (2**q3) == 0)

    for axis in range(3):
        flat = np.moveaxis(Z3, axis, 0).reshape(d, d * d)
        assert int(np.linalg.matrix_rank(flat)) == 1
    b3 = q3 * (d * d - 1)
    assert np.allclose(Z3 * (2.0**b3), np.rint(Z3 * (2.0**b3)), atol=0.0)
    l3_ratio = float(np.linalg.norm(L3.ravel())) / math.sqrt(d)
    print(
        f"[Ch07.3] 3D Base-{d} Rank-1 Disguise (q={q3}): sr(Z)=1, "
        f"||L||_F/sqrt(d)={l3_ratio:.5f}, b={b3} (b/q={b3 // q3}) -- PASS"
    )


if __name__ == "__main__":
    main()
