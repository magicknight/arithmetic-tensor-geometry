#!/usr/bin/env python3
"""Chapter 5 Lab: Dyadic Rank-1 Disguise Matrix & Two-Error Rank Bound.

Verifies:
1. Explicit rank-1 dyadic disguise matrix Z_{ij} = 2^{q(i-j)} satisfying
   I_r = Z + G + L with G in 2^q Z^{r x r}, tiny ||L||_F, and b = q(r - 1).
2. Why naive SVD on B = Z + G sees full rank r while Z has exact rank 1.
3. Determinant sandwich 2^{qs-(q+b)R} <= |det B_{I,J}| <= (1+eps/sqrt(..))^s
   and Matrix Two-Error Rank Lower Bound across block-disguise b/q regimes.
4. Pigeonhole selection of a clean I_{r0} block in a flattened label tensor.
"""

from __future__ import annotations
import math
import numpy as np


def build_block_disguise(
    r: int, q: int, num_blocks: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Partition I_r into diagonal blocks disguised by rank-1 matrices."""
    Z = np.zeros((r, r), dtype=np.float64)
    G = np.zeros((r, r), dtype=np.float64)
    L = np.zeros((r, r), dtype=np.float64)
    splits = np.array_split(np.arange(r), num_blocks)
    max_block = max(len(idx) for idx in splits)
    b_exp = q * (max_block - 1)

    for idx in splits:
        diff = idx[:, None] - idx[None, :]
        Z_blk = np.power(2.0, q * diff)
        G_blk = np.where(diff > 0, -Z_blk, 0.0)
        L_blk = np.where(diff < 0, -Z_blk, 0.0)
        Z[np.ix_(idx, idx)] = Z_blk
        G[np.ix_(idx, idx)] = G_blk
        L[np.ix_(idx, idx)] = L_blk
    return Z, G, L, b_exp


def two_error_rank_lower_bound(s: int, q: int, b: int, eps: float) -> float:
    """Apply the nonnegative part of the determinant rank lower bound."""
    penalty = math.log2(1.0 + eps / math.sqrt(1.0 - eps * eps))
    return s * max(0.0, q - penalty) / (q + b)


def main() -> None:
    assert two_error_rank_lower_bound(1, 1, 0, 0.99) == 0.0
    # 1. Rank-1 disguise for r = 6, q = 4 (max exp q*(r-1) = 20, exact)
    r, q = 6, 4
    Z1, G1, L1, b1 = build_block_disguise(r=r, q=q, num_blocks=1)
    I_r = np.eye(r)
    assert np.allclose(Z1 + G1 + L1, I_r, atol=0.0, rtol=0.0)
    assert b1 == q * (r - 1) == 20

    # Verify exact dyadic denominator 2^b and 2^q integer divisibility
    Z1_scaled = np.rint(Z1 * (2**b1)).astype(np.int64)
    assert np.allclose(Z1_scaled / float(2**b1), Z1, atol=0.0, rtol=0.0)
    G1_int = np.rint(G1).astype(np.int64)
    assert np.all(G1_int % (2**q) == 0), "G must be divisible by 2^q"

    # Compare singular values of Z1 (rank 1) vs B1 = Z1 + G1 (full rank 6)
    sv_Z1 = np.linalg.svd(Z1, compute_uv=False)
    sv_B1 = np.linalg.svd(Z1 + G1, compute_uv=False)
    rank_Z1 = int(np.sum(sv_Z1 > 1e-9 * sv_Z1[0]))
    rank_B1 = int(np.sum(sv_B1 > 1e-9 * sv_B1[0]))
    eps1 = float(np.linalg.norm(L1, ord="fro")) / math.sqrt(r)
    assert rank_Z1 == 1 and rank_B1 == r
    assert eps1 < 2.0 ** (-q) / math.sqrt(1.0 - 2.0 ** (-2 * q))

    print(
        f"[Ch05.1] Rank-1 Disguise (r={r}, q={q}): "
        f"b={b1}, ||L||_F/sqrt(r)={eps1:.6f}"
    )
    print(
        f"         rank(Z)={rank_Z1} "
        f"(top-2 sv: {sv_Z1[0]:.2f}, {sv_Z1[1]:.2e}) vs "
        f"rank(Z+G)={rank_B1} (sv in [{sv_B1[-1]:.4f}, {sv_B1[0]:.4f}])"
    )

    # 2. Sweep block-disguise regimes R in {1, 2, 3, 6}
    print("[Ch05.2] Determinant Sandwich & Rank Bound across b/q regimes:")
    for true_R in (1, 2, 3, 6):
        Z, G, L, b = build_block_disguise(r=r, q=q, num_blocks=true_R)
        B = Z + G
        eps = float(np.linalg.norm(L, ord="fro")) / math.sqrt(r)
        s = int(np.linalg.matrix_rank(B))
        assert s >= math.ceil((1.0 - eps * eps) * r)

        det_B = abs(float(np.linalg.det(B)))
        det_low = 2.0 ** (q * s - (q + b) * true_R)
        det_high = (1.0 + eps / math.sqrt(1.0 - eps * eps)) ** s
        lb_R = two_error_rank_lower_bound(s=s, q=q, b=b, eps=eps)

        assert det_low <= det_B + 1e-12 and det_B <= det_high + 1e-12
        assert true_R + 1e-12 >= lb_R
        print(
            f"         R={true_R}, b={b:2d} (b/q={b/q:4.1f}): "
            f"low={det_low:.3e} <= |det B|={det_B:.6f} "
            f"<= {det_high:.6f}, R_lb={lb_R:.4f}"
        )

    # 3. Pigeonhole clean I_{r0} block extraction on 6 disjoint I_4 blocks
    m_a, m_ac, r0 = 2, 3, 4
    Y_flat = np.tile(np.eye(r0), (m_a, m_ac))
    rng = np.random.default_rng(202605)
    raw_noise = rng.normal(size=Y_flat.shape)
    eps_global = 0.08
    scale = (
        eps_global
        * np.linalg.norm(Y_flat, "fro")
        / np.linalg.norm(raw_noise, "fro")
    )
    L_flat = raw_noise * scale

    block_ratios = []
    for a in range(m_a):
        for c in range(m_ac):
            r_sl = slice(a * r0, (a + 1) * r0)
            c_sl = slice(c * r0, (c + 1) * r0)
            blk = L_flat[r_sl, c_sl]
            block_ratios.append(float(np.linalg.norm(blk, "fro") ** 2) / r0)
    min_eps_sq = min(block_ratios)
    avg_eps_sq = sum(block_ratios) / len(block_ratios)
    assert abs(avg_eps_sq - eps_global**2) < 1e-14
    assert min_eps_sq <= eps_global**2 + 1e-15
    print(
        f"[Ch05.3] Pigeonhole Block Selection (6 blocks of I_{r0}): "
        f"min eps_blk={math.sqrt(min_eps_sq):.5f} "
        f"<= global eps={eps_global:.5f} -- PASS"
    )


if __name__ == "__main__":
    main()
