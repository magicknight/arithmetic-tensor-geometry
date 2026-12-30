/-
Copyright (c) 2026 Zhihua Liang (梁植华). All rights reserved.
Companion Lean 4 + Mathlib Formal Certificate for:
《算术张量几何：从多体纠缠、克罗夫顿影子到阿代尔数论界》
(Arithmetic Tensor Geometry: Tensors, Crofton Shadows, and Adelic Bounds)

Scope & Academic Honesty Note:
This file provides zero-`sorry`, zero-custom-axiom formal proofs in Lean 4 (Mathlib)
for eighteen foundational algebraic, integral-geometric, variational, Diophantine,
and synthetic-cohomological identities underlying Chapters 1–12 of the book:
  1. `cut_rank_local_monotonicity` (Ch. 1: Matrix cut-rank monotonicity under local linear maps)
  2. `w_tensor_border_interpolation` (Ch. 2: Exact border-rank-2 trilinear polynomial family for W)
  3. `triangle_detour_rationalized` & `triangle_detour_quadratic_bounds` (Ch. 3 & 9: Detour bounds)
  4. `cauchy_crofton_unit_segment_integral` (Ch. 3: Cauchy-Crofton shadow integral 1/2 ∫_0^π |cos θ| dθ = 1)
  5. `gibbs_log_sum_exp_ge_branch` & `gibbs_variational_free_energy_le` (Ch. 4: LogSumExp & Gibbs principle)
  6. `two_error_rank_determinant_bound` (Ch. 5: 2-adic vs Archimedean determinant sandwich rank bound)
  7. `base_d_diagonal_uniqueness` (Ch. 7: Base-d digit uniqueness i + d*j = (d+1)*k ↔ i = k ∧ j = k)
  8. `conjugate_trace_elimination` & `pell_unit_even_power_norm` (Ch. 7: Z[√2] conjugate trace & unit norm)
  9. `rational_adelic_product_formula` & `abc_radical_cancellation` (Ch. 8 & 9: Prime-factor product formula)
  10. `filtration_order_sum_eq_tail_sum` (Ch. 10: Vanishing-order filtration summation-by-parts staircase)
  11. `simultaneous_scale_expected_loss_le` & `no_consecutive_even_powerful` (Ch. 11: Simultaneous all-scale expectation bound & mod-4 powerful progression obstruction)
  12. `sac_forest_vs_cycle_riemann_roch_det` & `bsd_split_torus_adelic_volume_cancellation` (Ch. 12: Multi-axis SAC Riemann-Roch forest determinant vs 3-cycle interference & split-torus adelic volume cancellation)
-/

import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Nat.Factorization.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

open scoped BigOperators Matrix

namespace ArithmeticTensorGeometry

/-! ### 1. Chapter 1: Cut-Rank Monotonicity under Local Linear Restrictions -/

/-- Under a local linear restriction across bipartition `A | Aᶜ`, the flattened matrix
transforms as `X_A = L * Y_A * Rᵀ`, so its cut rank cannot exceed `Y_A.rank`. -/
theorem cut_rank_local_monotonicity
    {K : Type*} [CommRing K] [StrongRankCondition K]
    {m₁ n₁ m₂ n₂ : Type*} [Fintype m₁] [Fintype n₁] [Fintype m₂] [Fintype n₂]
    [DecidableEq m₁] [DecidableEq n₁] [DecidableEq m₂] [DecidableEq n₂]
    (L : Matrix m₁ n₁ K) (Y_A : Matrix n₁ n₂ K) (R : Matrix m₂ n₂ K) :
    (L * Y_A * Rᵀ).rank ≤ Y_A.rank := by
  calc
    (L * Y_A * Rᵀ).rank = (L * (Y_A * Rᵀ)).rank := by rw [Matrix.mul_assoc]
    _ ≤ (Y_A * Rᵀ).rank := Matrix.rank_mul_le_right L (Y_A * Rᵀ)
    _ ≤ Y_A.rank := Matrix.rank_mul_le_left Y_A Rᵀ

/-! ### 2. Chapter 2: W-Tensor Border-Rank-2 Polynomial Family -/

/-- Difference of two rank-1 trilinear forms isolates the 3-site W functional
`x₁ y₀ z₀ + x₀ y₁ z₀ + x₀ y₀ z₁` at order `t¹`, establishing border rank ≤ 2. -/
theorem w_tensor_border_interpolation
    {R : Type*} [CommRing R] (x₀ x₁ y₀ y₁ z₀ z₁ t : R) :
    (x₀ + t * x₁) * (y₀ + t * y₁) * (z₀ + t * z₁) - x₀ * y₀ * z₀ =
      t * ((x₁ * y₀ * z₀ + x₀ * y₁ * z₀ + x₀ * y₀ * z₁) +
           t * (x₁ * y₁ * z₀ + x₁ * y₀ * z₁ + x₀ * y₁ * z₁) +
           t ^ 2 * (x₁ * y₁ * z₁)) := by
  ring

/-! ### 3. Chapters 3 & 9: Planar Triangle Detour Identity and Quadratic Sandwich -/

/-- Exact conjugate rationalization of the perpendicular third-station half-perimeter detour. -/
theorem triangle_detour_rationalized (h : ℝ) :
    Real.sqrt (1 + h ^ 2) - 1 = h ^ 2 / (Real.sqrt (1 + h ^ 2) + 1) := by
  have hpos : (0 : ℝ) < Real.sqrt (1 + h ^ 2) + 1 := by
    have : (0 : ℝ) ≤ Real.sqrt (1 + h ^ 2) := Real.sqrt_nonneg _
    linarith
  rw [eq_div_iff (ne_of_gt hpos)]
  have hsq : Real.sqrt (1 + h ^ 2) * Real.sqrt (1 + h ^ 2) = 1 + h ^ 2 := by
    refine Real.mul_self_sqrt ?_
    positivity
  calc
    (Real.sqrt (1 + h ^ 2) - 1) * (Real.sqrt (1 + h ^ 2) + 1)
      = Real.sqrt (1 + h ^ 2) * Real.sqrt (1 + h ^ 2) - 1 := by ring
    _ = (1 + h ^ 2) - 1 := by rw [hsq]
    _ = h ^ 2 := by ring

/-- For `0 < h < 1`, the triangle half-perimeter detour strictly satisfies `h²/3 < √(1+h²) - 1 < h²/2`. -/
theorem triangle_detour_quadratic_bounds {h : ℝ} (h0 : 0 < h) (h1 : h < 1) :
    h ^ 2 / 3 < Real.sqrt (1 + h ^ 2) - 1 ∧ Real.sqrt (1 + h ^ 2) - 1 < h ^ 2 / 2 := by
  rw [triangle_detour_rationalized]
  have hsq_pos : 0 < h ^ 2 := sq_pos_of_pos h0
  have h_gt1 : 1 < Real.sqrt (1 + h ^ 2) := by
    have : (1 : ℝ) = Real.sqrt 1 := by simp
    rw [this]
    apply Real.sqrt_lt_sqrt (by norm_num)
    linarith
  have h_lt2 : Real.sqrt (1 + h ^ 2) < 2 := by
    have hsq_lt1 : h ^ 2 < 1 := by nlinarith
    have h2 : (2 : ℝ) = Real.sqrt 4 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [h2]
    apply Real.sqrt_lt_sqrt (by positivity)
    linarith
  constructor
  · exact div_lt_div_of_pos_left hsq_pos (by linarith) (by linarith)
  · exact div_lt_div_of_pos_left hsq_pos (by norm_num) (by linarith)

/-! ### 4. Chapter 3: Cauchy–Crofton Planar Shadow Integral -/

/-- Fundamental Cauchy–Crofton normalization: the normalized mean directional shadow
`1/2 ∫₀^π |cos θ| dθ` of a unit-length planar segment equals `1`. -/
theorem cauchy_crofton_unit_segment_integral :
    (1 / 2 : ℝ) * (∫ θ in (0 : ℝ)..Real.pi, |Real.cos θ|) = 1 := by
  have hint1 : IntervalIntegrable (fun θ : ℝ => |Real.cos θ|) MeasureTheory.volume 0 (Real.pi / 2) :=
    (Real.continuous_cos.abs).intervalIntegrable _ _
  have hint2 : IntervalIntegrable (fun θ : ℝ => |Real.cos θ|) MeasureTheory.volume (Real.pi / 2) Real.pi :=
    (Real.continuous_cos.abs).intervalIntegrable _ _
  have hsplit :
      (∫ θ in (0 : ℝ)..Real.pi, |Real.cos θ|) =
        (∫ θ in (0 : ℝ)..(Real.pi / 2), |Real.cos θ|) +
        (∫ θ in (Real.pi / 2)..Real.pi, |Real.cos θ|) :=
    (intervalIntegral.integral_add_adjacent_intervals hint1 hint2).symm
  have h_ftc_cos : ∀ a b : ℝ, (∫ θ in a..b, Real.cos θ) = Real.sin b - Real.sin a := by
    intro a b
    exact intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun x _ => Real.hasDerivAt_sin x) (Real.continuous_cos.intervalIntegrable a b)
  have hleft : (∫ θ in (0 : ℝ)..(Real.pi / 2), |Real.cos θ|) = 1 := by
    have heq : Set.EqOn (fun θ : ℝ => |Real.cos θ|) Real.cos (Set.uIcc 0 (Real.pi / 2)) := by
      intro θ hθ
      rw [Set.uIcc_of_le (by positivity)] at hθ
      exact abs_of_nonneg (Real.cos_nonneg_of_mem_Icc ⟨by linarith [hθ.1, Real.pi_pos], hθ.2⟩)
    rw [intervalIntegral.integral_congr heq, h_ftc_cos, Real.sin_pi_div_two, Real.sin_zero]
    ring
  have hright : (∫ θ in (Real.pi / 2)..Real.pi, |Real.cos θ|) = 1 := by
    have heq : Set.EqOn (fun θ : ℝ => |Real.cos θ|) (fun θ => -Real.cos θ)
        (Set.uIcc (Real.pi / 2) Real.pi) := by
      intro θ hθ
      rw [Set.uIcc_of_le (by linarith [Real.pi_pos])] at hθ
      have hsub_nonneg : 0 ≤ Real.cos (Real.pi - θ) :=
        Real.cos_nonneg_of_mem_Icc ⟨by linarith [hθ.1, hθ.2, Real.pi_pos], by linarith [hθ.1, hθ.2]⟩
      rw [Real.cos_pi_sub] at hsub_nonneg
      exact abs_of_nonpos (by linarith)
    rw [intervalIntegral.integral_congr heq, intervalIntegral.integral_neg, h_ftc_cos,
      Real.sin_pi, Real.sin_pi_div_two]
    ring
  rw [hsplit, hleft, hright]
  norm_num

/-! ### 5. Chapter 4: Gibbs Smooth Maximum (LogSumExp) & Variational Free Energy -/

/-- Each branch value `b j` is upper-bounded by the temperature-`a` smooth maximum `a ln (∑ exp(b_i / a))`. -/
theorem gibbs_log_sum_exp_ge_branch
    {ι : Type*} [DecidableEq ι] (s : Finset ι) {a : ℝ} (ha : 0 < a)
    (b : ι → ℝ) {j : ι} (hj : j ∈ s) :
    b j ≤ a * Real.log (∑ i ∈ s, Real.exp (b i / a)) := by
  have hterm : Real.exp (b j / a) ≤ ∑ i ∈ s, Real.exp (b i / a) :=
    Finset.single_le_sum (fun i _ => le_of_lt (Real.exp_pos _)) hj
  have hlog : b j / a ≤ Real.log (∑ i ∈ s, Real.exp (b i / a)) := by
    rw [← Real.log_exp (b j / a)]
    exact Real.log_le_log (Real.exp_pos _) hterm
  have hmul := (div_le_iff₀ ha).mp hlog
  linarith

/-- Gibbs Variational Principle: for any strictly positive probability distribution `p` on `s`
(`∑ p_i = 1`), the free-energy functional `∑ p_i b_i - a ∑ p_i ln p_i` never exceeds
`a ln (∑ exp(b_i / a))`. -/
theorem gibbs_variational_free_energy_le
    {ι : Type*} (s : Finset ι) {a : ℝ} (ha : 0 < a)
    (b p : ι → ℝ) (hp_pos : ∀ i ∈ s, 0 < p i) (hp_sum : ∑ i ∈ s, p i = 1) :
    (∑ i ∈ s, p i * b i) - a * (∑ i ∈ s, p i * Real.log (p i)) ≤
      a * Real.log (∑ i ∈ s, Real.exp (b i / a)) := by
  have hs_ne : s.Nonempty := by
    by_contra h_empty
    rw [Finset.not_nonempty_iff_eq_empty] at h_empty
    subst h_empty
    simp at hp_sum
  set Z : ℝ := ∑ i ∈ s, Real.exp (b i / a)
  have hZ_pos : 0 < Z := Finset.sum_pos (fun i _ => Real.exp_pos _) hs_ne
  -- Apply `ln x ≤ x - 1` termwise to `x_i = (exp(b_i / a) / Z) / p_i`
  have hkl : ∑ i ∈ s, p i * Real.log ((Real.exp (b i / a) / Z) / p i) ≤ 0 := by
    have hbound : ∀ i ∈ s,
        p i * Real.log ((Real.exp (b i / a) / Z) / p i) ≤ (Real.exp (b i / a) / Z) - p i := by
      intro i hi
      have hpi : 0 < p i := hp_pos i hi
      have hxi : 0 < (Real.exp (b i / a) / Z) / p i := by positivity
      have hlog_le : Real.log ((Real.exp (b i / a) / Z) / p i) ≤
          (Real.exp (b i / a) / Z) / p i - 1 :=
        Real.log_le_sub_one_of_pos hxi
      have hmul := mul_le_mul_of_nonneg_left hlog_le (le_of_lt hpi)
      have hsimp : p i * ((Real.exp (b i / a) / Z) / p i - 1) =
          (Real.exp (b i / a) / Z) - p i := by
        field_simp [ne_of_gt hpi]
      linarith
    calc
      ∑ i ∈ s, p i * Real.log ((Real.exp (b i / a) / Z) / p i)
        ≤ ∑ i ∈ s, ((Real.exp (b i / a) / Z) - p i) := Finset.sum_le_sum hbound
      _ = (∑ i ∈ s, Real.exp (b i / a)) / Z - ∑ i ∈ s, p i := by
          rw [Finset.sum_sub_distrib, ← Finset.sum_div]
      _ = Z / Z - 1 := by rw [hp_sum]
      _ = 0 := by rw [div_self (ne_of_gt hZ_pos), sub_self]
  -- Expand `ln ((exp(b_i / a) / Z) / p_i) = b_i / a - ln Z - ln p_i`
  have hexpand :
      ∑ i ∈ s, p i * Real.log ((Real.exp (b i / a) / Z) / p i) =
        (∑ i ∈ s, p i * b i) / a - Real.log Z - ∑ i ∈ s, p i * Real.log (p i) := by
    have hterm_eq : ∀ i ∈ s,
        p i * Real.log ((Real.exp (b i / a) / Z) / p i) =
          (p i * b i) / a - p i * Real.log Z - p i * Real.log (p i) := by
      intro i hi
      have hpi : 0 < p i := hp_pos i hi
      have hq_ne : Real.exp (b i / a) / Z ≠ 0 := ne_of_gt (div_pos (Real.exp_pos _) hZ_pos)
      rw [Real.log_div hq_ne (ne_of_gt hpi),
        Real.log_div (ne_of_gt (Real.exp_pos _)) (ne_of_gt hZ_pos), Real.log_exp]
      ring
    rw [Finset.sum_congr rfl hterm_eq, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
      ← Finset.sum_div, ← Finset.sum_mul, hp_sum, one_mul]
  rw [hexpand] at hkl
  have hmul_a := mul_le_mul_of_nonneg_left hkl (le_of_lt ha)
  have hcancel : a * ((∑ i ∈ s, p i * b i) / a - Real.log Z - ∑ i ∈ s, p i * Real.log (p i)) =
      (∑ i ∈ s, p i * b i) - a * Real.log Z - a * (∑ i ∈ s, p i * Real.log (p i)) := by
    field_simp [ne_of_gt ha]
  linarith

/-! ### 6. Chapter 5: Two-Error Determinant Sandwich Rank Lower Bound -/

/-- Algebraic core of the Matrix Two-Error Rank Lower Bound: if a nonzero subdeterminant `D`
is simultaneously lower-bounded by the `2`-adic integrality floor `2^(q*s - (q+b)*R)` and
upper-bounded by the Archimedean Hadamard ceiling `M^s` (`M > 0`), then
`R ≥ s * (q - log₂ M) / (q + b)`. -/
theorem two_error_rank_determinant_bound
    {q b s R M D : ℝ} (hqb : 0 < q + b) (hM : 0 < M)
    (h_padic : (2 : ℝ) ^ (q * s - (q + b) * R) ≤ D)
    (h_arch : D ≤ M ^ s) :
    s * (q - Real.log M / Real.log 2) / (q + b) ≤ R := by
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hpow_pos : 0 < (2 : ℝ) ^ (q * s - (q + b) * R) := Real.rpow_pos_of_pos h2pos _
  have hineq : (2 : ℝ) ^ (q * s - (q + b) * R) ≤ M ^ s := le_trans h_padic h_arch
  have hlog_ineq := Real.log_le_log hpow_pos hineq
  rw [Real.log_rpow h2pos, Real.log_rpow hM] at hlog_ineq
  -- `(q * s - (q + b) * R) * ln 2 ≤ s * ln M`
  have hdiv : q * s - (q + b) * R ≤ s * (Real.log M / Real.log 2) := by
    rw [mul_div_assoc']
    exact (le_div_iff₀ hlog2).mpr hlog_ineq
  rw [div_le_iff₀ hqb]
  have : s * (q - Real.log M / Real.log 2) = q * s - s * (Real.log M / Real.log 2) := by ring
  linarith

/-! ### 7. Chapter 7: Base-`d` Digit Uniqueness & `ℤ[√2]` Conjugate Trace Elimination -/

/-- Base-`d` diagonal uniqueness underlying the 3D slice-rank disguise counterexample
`Z_{ijk} = M^{i + d*j - (d+1)*k}`: for `i, j, k < d`, the exponent vanishes iff `i = j = k`. -/
theorem base_d_diagonal_uniqueness {d i j k : ℕ}
    (hi : i < d) (_hj : j < d) (hk : k < d) :
    i + d * j = (d + 1) * k ↔ i = k ∧ j = k := by
  constructor
  · intro h
    have h_j_eq : j = k := by
      by_contra hne
      rcases lt_or_gt_of_ne hne with hlt | hgt
      · have hj1 : j + 1 ≤ k := Nat.succ_le_of_lt hlt
        have lhs_lt : i + d * j < d * (j + 1) := by
          calc
            i + d * j < d + d * j := Nat.add_lt_add_right hi (d * j)
            _ = d * (j + 1) := by ring
        have rhs_ge : d * (j + 1) ≤ (d + 1) * k := by
          calc
            d * (j + 1) ≤ d * k := Nat.mul_le_mul_left d hj1
            _ ≤ (d + 1) * k := Nat.mul_le_mul_right k (Nat.le_succ d)
        omega
      · have hk1 : k + 1 ≤ j := Nat.succ_le_of_lt hgt
        have rhs_lt : (d + 1) * k < d * (k + 1) := by
          calc
            (d + 1) * k = d * k + k := by ring
            _ < d * k + d := Nat.add_lt_add_left hk (d * k)
            _ = d * (k + 1) := by ring
        have lhs_ge : d * (k + 1) ≤ i + d * j := by
          calc
            d * (k + 1) ≤ d * j := Nat.mul_le_mul_left d hk1
            _ ≤ i + d * j := Nat.le_add_left (d * j) i
        omega
    subst h_j_eq
    have hi_eq : i = j := by
      have : (d + 1) * j = j + d * j := by ring
      omega
    exact ⟨hi_eq, rfl⟩
  · rintro ⟨rfl, rfl⟩
    ring

/-- Conjugate trace elimination in quadratic extensions: summing `a + s b` and `a - s b`
cancels the irrational radical and lands in `2 R`. -/
theorem conjugate_trace_elimination {R : Type*} [CommRing R] (a b s : R) :
    (a + s * b) + (a - s * b) = 2 * a := by
  ring

/-- Fundamental unit norm identity in `ℤ[√2]`: even powers `(1 + √2)^(2k)` and `(1 - √2)^(2k)`
are strictly positive multiplicative inverses (`u_k * ū_k = 1`). -/
theorem pell_unit_even_power_norm (k : ℕ) :
    ((1 + Real.sqrt 2) ^ (2 * k)) * ((1 - Real.sqrt 2) ^ (2 * k)) = 1 := by
  rw [← mul_pow]
  have hprod : (1 + Real.sqrt 2) * (1 - Real.sqrt 2) = -1 := by
    have hsq : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
    calc
      (1 + Real.sqrt 2) * (1 - Real.sqrt 2) = 1 - Real.sqrt 2 * Real.sqrt 2 := by ring
      _ = 1 - 2 := by rw [hsq]
      _ = -1 := by norm_num
  rw [hprod, pow_mul]
  norm_num

/-! ### 8. Chapters 8 & 9: Rational Adelic Product Formula & `abc` Cancellation -/

private lemma nat_prod_factorization_cast_real {n : ℕ} (hn : n ≠ 0) {S : Finset ℕ}
    (hS : n.factorization.support ⊆ S) :
    ∏ p ∈ S, (p : ℝ) ^ (n.factorization p) = (n : ℝ) := by
  have h_nat : ∏ p ∈ S, p ^ (n.factorization p) = n := by
    rw [← Finsupp.prod_of_support_subset n.factorization hS (fun p k => p ^ k)
      (fun p _ => pow_zero p)]
    exact Nat.prod_factorization_pow_eq_self hn
  exact_mod_cast h_nat

/-- Exact Rational Adelic Log-Product Formula over `ℚ_{>0}`: for any nonzero natural numbers `a, b`
representing `x = a / b`, the Archimedean log `ln(a/b)` plus the sum of `p`-adic log norms
`∑_{p ∈ supp(a) ∪ supp(b)} (-(v_p(a) - v_p(b))) ln p` vanishes identically. -/
theorem rational_adelic_product_formula {a b : ℕ} (ha : a ≠ 0) (hb : b ≠ 0) :
    let S := a.factorization.support ∪ b.factorization.support
    Real.log ((a : ℝ) / (b : ℝ)) +
      ∑ p ∈ S, (-(((a.factorization p : ℝ) - (b.factorization p : ℝ)))) * Real.log (p : ℝ) = 0 := by
  intro S
  have ha_pos : (0 : ℝ) < (a : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero ha)
  have hb_pos : (0 : ℝ) < (b : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hb)
  have ha_prod : ∏ p ∈ S, (p : ℝ) ^ (a.factorization p) = (a : ℝ) :=
    nat_prod_factorization_cast_real ha Finset.subset_union_left
  have hb_prod : ∏ p ∈ S, (p : ℝ) ^ (b.factorization p) = (b : ℝ) :=
    nat_prod_factorization_cast_real hb Finset.subset_union_right
  have hp_ne : ∀ p ∈ S, (p : ℝ) ≠ 0 := by
    intro p hp
    rcases Finset.mem_union.mp hp with hpa | hpb
    · exact Nat.cast_ne_zero.mpr (Nat.Prime.ne_zero (Nat.prime_of_mem_primeFactorsList
        (by simpa [Nat.support_factorization] using hpa)))
    · exact Nat.cast_ne_zero.mpr (Nat.Prime.ne_zero (Nat.prime_of_mem_primeFactorsList
        (by simpa [Nat.support_factorization] using hpb)))
  have hlog_a : Real.log (a : ℝ) = ∑ p ∈ S, (a.factorization p : ℝ) * Real.log (p : ℝ) := by
    rw [← ha_prod, Real.log_prod (fun p hp => pow_ne_zero _ (hp_ne p hp))]
    refine Finset.sum_congr rfl (fun p _ => ?_)
    rw [Real.log_pow]
  have hlog_b : Real.log (b : ℝ) = ∑ p ∈ S, (b.factorization p : ℝ) * Real.log (p : ℝ) := by
    rw [← hb_prod, Real.log_prod (fun p hp => pow_ne_zero _ (hp_ne p hp))]
    refine Finset.sum_congr rfl (fun p _ => ?_)
    rw [Real.log_pow]
  rw [Real.log_div (ne_of_gt ha_pos) (ne_of_gt hb_pos), hlog_a, hlog_b, ← Finset.sum_sub_distrib]
  have hsum_neg :
      ∑ p ∈ S, (-(((a.factorization p : ℝ) - (b.factorization p : ℝ)))) * Real.log (p : ℝ) =
        -(∑ p ∈ S, ((a.factorization p : ℝ) * Real.log (p : ℝ) -
          (b.factorization p : ℝ) * Real.log (p : ℝ))) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl (fun p _ => ?_)
    ring
  rw [hsum_neg]
  ring

/-- Elementary cancellation identity in the `abc` radical-vs-height relay (`Ch. 9`). -/
theorem abc_radical_cancellation (A B H R : ℝ) :
    (H + A) / 2 - ((A + B + H) - R) / 2 = (R - B) / 2 := by
  ring

/-! ### 9. Chapter 10: Vanishing-Order Filtration Staircase Dimension Identity -/

/-- Abel summation-by-parts identity for any descending subspace filtration `F⁰ ⊇ F¹ ⊇ ⋯ ⊇ F^{N+1} = 0`
(`d (N + 1) = 0`): the weighted sum of codimension jumps `∑_{k=0}^N k * (d_k - d_{k+1})` equals
the tail sum of subspace dimensions `∑_{j=1}^N d_j`. -/
theorem filtration_order_sum_eq_tail_sum (d : ℕ → ℤ) :
    ∀ N : ℕ, d (N + 1) = 0 →
      (∑ k ∈ Finset.range (N + 1), (k : ℤ) * (d k - d (k + 1))) =
        ∑ j ∈ Finset.range N, d (j + 1) := by
  have h_tele : ∀ m : ℕ,
      (∑ k ∈ Finset.range (m + 1), (k : ℤ) * (d k - d (k + 1))) =
        (∑ j ∈ Finset.range m, d (j + 1)) - ((m : ℤ) * d (m + 1)) := by
    intro m
    induction m with
    | zero => simp
    | succ m ih =>
        rw [Finset.sum_range_succ, ih, Finset.sum_range_succ]
        push_cast
        ring
  intro N hzero
  rw [h_tele N, hzero]
  ring

/-! ### 10. Chapter 11: Simultaneous All-Scale Expectation Bound & Powerful Progression Obstruction -/

/-- Universal Simultaneous All-Scale Expectation Bound (`Ch. 11`, Dec-14 `[SAC]` toy mechanism):
one single prime-local probability distribution `p` (`p_i ≥ 0`, `∑ p_i = 1`) with bounded expected
local excess `∑ p_i c_i ≤ C₀` simultaneously bounds expected local loss `∑ p_i ℓ(λ, i) ≤ λ L_∞ + C₀`
across all positive scales `λ > 0` whenever `ℓ(λ, i) ≤ λ L_∞ + c_i`. -/
theorem simultaneous_scale_expected_loss_le
    {ι : Type*} (s : Finset ι) (p c : ι → ℝ) (ell : ℝ → ι → ℝ)
    {L_inf C₀ : ℝ}
    (hp_nonneg : ∀ i ∈ s, 0 ≤ p i)
    (hp_sum : ∑ i ∈ s, p i = 1)
    (hc_exp : ∑ i ∈ s, p i * c i ≤ C₀)
    (h_env : ∀ (lam : ℝ), 0 < lam → ∀ i ∈ s, ell lam i ≤ lam * L_inf + c i) :
    ∀ (lam : ℝ), 0 < lam →
      ∑ i ∈ s, p i * ell lam i ≤ lam * L_inf + C₀ := by
  intro lam hlam
  have hterm : ∀ i ∈ s, p i * ell lam i ≤ p i * (lam * L_inf) + p i * c i := by
    intro i hi
    have hmul := mul_le_mul_of_nonneg_left (h_env lam hlam i hi) (hp_nonneg i hi)
    linarith
  calc
    ∑ i ∈ s, p i * ell lam i
      ≤ ∑ i ∈ s, (p i * (lam * L_inf) + p i * c i) := Finset.sum_le_sum hterm
    _ = (∑ i ∈ s, p i) * (lam * L_inf) + ∑ i ∈ s, p i * c i := by
        rw [Finset.sum_add_distrib, ← Finset.sum_mul]
    _ = 1 * (lam * L_inf) + ∑ i ∈ s, p i * c i := by rw [hp_sum]
    _ ≤ lam * L_inf + C₀ := by linarith

/-- Local `2`-adic (`mod 4`) obstruction to consecutive even powerful integers (`Ch. 11`, EMW route):
define a natural number `m` to be powerful when `m ≠ 0` and `p ∣ m → p² ∣ m` for every prime `p`.
Then no two consecutive even integers `2k` and `2k + 2` can both be powerful (immediately ruling out
any three consecutive powerful integers `(n - 1, n, n + 1)` with odd middle term `n = 2k + 1`). -/
theorem no_consecutive_even_powerful (k : ℕ) :
    ¬ ((2 * k ≠ 0 ∧ ∀ p : ℕ, Nat.Prime p → p ∣ 2 * k → p ^ 2 ∣ 2 * k) ∧
       (2 * k + 2 ≠ 0 ∧ ∀ p : ℕ, Nat.Prime p → p ∣ 2 * k + 2 → p ^ 2 ∣ 2 * k + 2)) := by
  rintro ⟨⟨_, hpow1⟩, ⟨_, hpow2⟩⟩
  have hdvd1 : 4 ∣ 2 * k := by
    have h := hpow1 2 Nat.prime_two ⟨k, rfl⟩
    simpa using h
  have hdvd2 : 4 ∣ 2 * k + 2 := by
    have h := hpow2 2 Nat.prime_two ⟨k + 1, by ring⟩
    simpa using h
  omega

/-! ### 11. Chapter 12: Synthetic Arithmetic Cohomology Forest Riemann–Roch & BSD Volume Cancellation -/

/-- Multi-Axis Synthetic Arithmetic Cohomology Riemann–Roch Determinant (`Ch. 12`, Dec-25 `[SAC I]`):
for the `3 × 3` symmetric section-complex matrix with adjusted pole widths `(w₁, w₂, w₃)` and pair
couplings `(s₁₂, s₂₃, s₃₁)`:
  (1) general triangle expansion exhibits the `+ 2 s₁₂ s₂₃ s₃₁` 3-cycle loop interference term;
  (2) on the path forest (`s₃₁ = 0`), the loop term vanishes and `det M` is a pure forest matching
      polynomial in the squared Artin zero energies `E_{ij} = s_{ij}²`;
  (3) setting `w₁ = 0` on an isolated 2-axis component (`s₂₃ = s₃₁ = 0, w₃ = 1`) yields `-s₁₂²`,
      recovering total zero-multiplicity energy `-E₁₂` independently of `w₂`. -/
theorem sac_forest_vs_cycle_riemann_roch_det
    {R : Type*} [CommRing R] (w₁ w₂ w₃ s₁₂ s₂₃ s₃₁ : R) :
    Matrix.det !![w₁, s₁₂, s₃₁; s₁₂, w₂, s₂₃; s₃₁, s₂₃, w₃] =
      w₁ * w₂ * w₃ - w₃ * s₁₂ ^ 2 - w₁ * s₂₃ ^ 2 - w₂ * s₃₁ ^ 2 + 2 * s₁₂ * s₂₃ * s₃₁ ∧
    Matrix.det !![w₁, s₁₂, (0 : R); s₁₂, w₂, s₂₃; (0 : R), s₂₃, w₃] =
      w₁ * w₂ * w₃ - w₃ * s₁₂ ^ 2 - w₁ * s₂₃ ^ 2 ∧
    Matrix.det !![(0 : R), s₁₂, (0 : R); s₁₂, w₂, (0 : R); (0 : R), (0 : R), (1 : R)] =
      -(s₁₂ ^ 2) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [Matrix.det_fin_three]
    simp
    ring
  · rw [Matrix.det_fin_three]
    simp
    ring
  · rw [Matrix.det_fin_three]
    simp
    ring

/-- Split-Torus Period–Height Determinant & Global Adelic Isogeny-Factor Cancellation
(`Ch. 12`, Dec-25 `[SAC III–IV]` & Strong BSD):
an upper-triangular `2 × 2` loop-path period–height block matrix packages `Ω * Reg` as its exact
determinant, and any nonzero rational change-of-basis determinant scalar `a / b ∈ ℚ_{>0}` cancels
identically across all places (`ln(a/b) + ∑_p (-v_p(a/b)) ln p = 0`), eliminating isogeny-basis
ambiguity from the global BSD leading volume ratio. -/
theorem bsd_split_torus_adelic_volume_cancellation
    (Ω Reg η : ℝ) {a b : ℕ} (ha : a ≠ 0) (hb : b ≠ 0) :
    Matrix.det !![Ω, η; (0 : ℝ), Reg] = Ω * Reg ∧
    (Real.log ((a : ℝ) / (b : ℝ)) +
      ∑ p ∈ (a.factorization.support ∪ b.factorization.support),
        (-(((a.factorization p : ℝ) - (b.factorization p : ℝ)))) * Real.log (p : ℝ) = 0) := by
  constructor
  · rw [Matrix.det_fin_two]
    simp
  · exact rational_adelic_product_formula ha hb

end ArithmeticTensorGeometry
