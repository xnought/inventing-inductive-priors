import Mathlib

/-!
# P24: two counts that decide when "fit inside the span of the support maps" recovers a task

Setting (general): hypotheses live in a finite-dimensional real space `M` (for filters, n x n
matrices). A task `W` is seen through `N` examples; example `k` is a linear map `L k : M → D k`
(for filters, `W ↦ W x_k ∈ ℝ^n`). The data map stacks them: `W ↦ (L k W)_k`.

* `rank_condition`  : the data map is injective on a prior `V` iff its rank equals `dim V`
                      (econometrics' rank condition, necessary and sufficient).
* `order_condition` : identification forces `dim V ≤ Σ_k rank (L k|V) ≤ N * n`
                      (the order condition, necessary only; the middle term is the sharper count).
* `support_certifies`: if `m` support maps lie in the family's subspace `F` and their span already
                      has `dim F`, the span is `F` (the support has "saturated").
* `overidentified_restricts`: with dim V below the number of observed numbers, an exact fit is a
                      real restriction (the overidentification test is informative).
* `recovery`        : saturation + rank condition on the span ⇒ any fit inside the span of the
                      support maps that matches the N examples is the true task.
-/

open Module

variable {M : Type*} [AddCommGroup M] [Module ℝ M] [FiniteDimensional ℝ M]

/-- Rank condition: injective iff rank = dimension of the prior. -/
theorem rank_condition {D : Type*} [AddCommGroup D] [Module ℝ D]
    (V : Submodule ℝ M) (f : V →ₗ[ℝ] D) :
    Function.Injective f ↔ finrank ℝ (LinearMap.range f) = finrank ℝ V := by
  have h := LinearMap.finrank_range_add_finrank_ker f
  rw [← LinearMap.ker_eq_bot]
  constructor
  · intro hk; rw [hk, finrank_bot] at h; omega
  · intro hr
    have : finrank ℝ (LinearMap.ker f) = 0 := by omega
    exact Submodule.finrank_eq_zero.mp this

/-- Order condition, sharpened: if the stacked data map is injective on `V`, then `dim V` is at most
the sum over examples of the rank each single example has on `V`. Each rank is at most `n`
(the outputs per example), so `dim V ≤ N * n` follows. -/
theorem order_condition {N : ℕ} {D : Fin N → Type*} [∀ k, AddCommGroup (D k)]
    [∀ k, Module ℝ (D k)] (V : Submodule ℝ M) (L : ∀ k, V →ₗ[ℝ] D k)
    (hinj : Function.Injective (LinearMap.pi L)) :
    finrank ℝ V ≤ ∑ k, finrank ℝ (LinearMap.range (L k)) := by
  let g : V →ₗ[ℝ] (∀ k, LinearMap.range (L k)) := LinearMap.pi (fun k => (L k).rangeRestrict)
  have hg : Function.Injective g := by
    intro a b hab
    apply hinj
    funext k
    have := congrFun hab k
    simpa [g] using congrArg Subtype.val this
  have := LinearMap.finrank_le_finrank_of_injective hg
  simpa [Module.finrank_pi_fintype] using this

omit [FiniteDimensional ℝ M] in
/-- Each single-example rank is at most the number of outputs. -/
theorem example_rank_le {n : ℕ} (V : Submodule ℝ M) (L : V →ₗ[ℝ] (Fin n → ℝ)) :
    finrank ℝ (LinearMap.range L) ≤ n := by
  have := Submodule.finrank_le (LinearMap.range L); simpa using this

/-- Support certification: support maps inside the family subspace `F` whose span already has
dimension `dim F` span all of `F`. -/
theorem support_certifies {m : ℕ} (F : Submodule ℝ M) (T : Fin m → M) (hT : ∀ i, T i ∈ F)
    (hdim : finrank ℝ (Submodule.span ℝ (Set.range T)) = finrank ℝ F) :
    Submodule.span ℝ (Set.range T) = F := by
  have hle : Submodule.span ℝ (Set.range T) ≤ F := by
    rw [Submodule.span_le]; rintro _ ⟨i, rfl⟩; exact hT i
  exact Submodule.eq_of_le_of_finrank_eq hle hdim

/-- End to end: if the support has saturated the family (`support_certifies`) and the data map is
injective on the support span (`rank_condition`), any member of the support span that reproduces
the N examples is the true task. -/
theorem recovery {m : ℕ} {D : Type*} [AddCommGroup D] [Module ℝ D]
    (F : Submodule ℝ M) (T : Fin m → M) (hT : ∀ i, T i ∈ F)
    (hdim : finrank ℝ (Submodule.span ℝ (Set.range T)) = finrank ℝ F)
    (data : M →ₗ[ℝ] D)
    (hinj : Function.Injective (data.domRestrict (Submodule.span ℝ (Set.range T))))
    {W W' : M} (hW : W ∈ F) (hW' : W' ∈ Submodule.span ℝ (Set.range T))
    (hfit : data W' = data W) : W' = W := by
  have hS := support_certifies F T hT hdim
  have hWS : W ∈ Submodule.span ℝ (Set.range T) := hS ▸ hW
  have := @hinj ⟨W', hW'⟩ ⟨W, hWS⟩ (by simpa using hfit)
  simpa using congrArg Subtype.val this

/-- Overidentification: when the prior has fewer dimensions than the observed numbers, an exact fit is a
real restriction: some data vectors are fitted by no member of the prior. (So an exact fit is evidence
that the task lies in the prior; Sargan/Hansen's test of overidentifying restrictions.) -/
theorem overidentified_restricts {D : Type*} [AddCommGroup D] [Module ℝ D] [FiniteDimensional ℝ D]
    (V : Submodule ℝ M) (f : V →ₗ[ℝ] D) (h : finrank ℝ V < finrank ℝ D) :
    ∃ y : D, y ∉ LinearMap.range f := by
  by_contra hall
  push Not at hall
  have htop : LinearMap.range f = ⊤ := eq_top_iff.mpr (fun y _ => hall y)
  have h1 := LinearMap.finrank_range_le f
  rw [htop, finrank_top] at h1
  omega

#print axioms overidentified_restricts
#print axioms rank_condition
#print axioms order_condition
#print axioms example_rank_le
#print axioms support_certifies
#print axioms recovery
