import Mathlib

/-!
# P14: when a linear hypothesis class is identifiable from N examples

A filters task is a matrix `W` seen only through its outputs `W x_k` on `N` training inputs.
A linear prior is a subspace `V` of matrices. We prove:
* `not_identifiable`: if `dim V > N * n`, two different maps in `V` agree on every input
  (no method restricted to `V` can recover the task from these inputs);
* `identifiable_of_injective`: if the data map is injective on `V`, the map in `V` that fits the data
  is unique, so least squares inside `V` returns the true task whenever the task lies in `V`;
* `span_finrank_le`: the span prior built from `m` support maps has dimension at most `m`, so with
  `m ≤ N * n` the counting obstruction of `not_identifiable` never applies to it.
-/

open Matrix Module

variable {n N : ℕ}

/-- The data map: a hypothesis `W` is seen only through its outputs on the training inputs. -/
def evalData (X : Fin N → Fin n → ℝ) :
    Matrix (Fin n) (Fin n) ℝ →ₗ[ℝ] (Fin N → Fin n → ℝ) where
  toFun W := fun k => W *ᵥ X k
  map_add' A B := by funext k; simp [Matrix.add_mulVec]
  map_smul' c A := by funext k; simp [Matrix.smul_mulVec]

theorem finrank_data : finrank ℝ (Fin N → Fin n → ℝ) = N * n := by
  rw [Module.finrank_pi_fintype]; simp [Module.finrank_fintype_fun_eq_card]

theorem not_identifiable (V : Submodule ℝ (Matrix (Fin n) (Fin n) ℝ)) (X : Fin N → Fin n → ℝ)
    (h : N * n < finrank ℝ V) :
    ∃ W₁ ∈ V, ∃ W₂ ∈ V, W₁ ≠ W₂ ∧ ∀ k, W₁ *ᵥ X k = W₂ *ᵥ X k := by
  have hlt : finrank ℝ (Fin N → Fin n → ℝ) < finrank ℝ V := by rwa [finrank_data]
  have hk := LinearMap.ker_ne_bot_of_finrank_lt (f := (evalData X).domRestrict V) hlt
  obtain ⟨⟨W, hW⟩, hmem, hne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hk
  refine ⟨W, hW, 0, V.zero_mem, ?_, ?_⟩
  · intro h0; apply hne; ext1; simpa using h0
  · intro k
    have := congrFun (LinearMap.mem_ker.mp hmem) k
    simpa [evalData] using this

theorem identifiable_of_injective (V : Submodule ℝ (Matrix (Fin n) (Fin n) ℝ))
    (X : Fin N → Fin n → ℝ) (hinj : Function.Injective ((evalData X).domRestrict V))
    {W T : Matrix (Fin n) (Fin n) ℝ} (hW : W ∈ V) (hT : T ∈ V)
    (hfit : ∀ k, W *ᵥ X k = T *ᵥ X k) : W = T := by
  have : (evalData X).domRestrict V ⟨W, hW⟩ = (evalData X).domRestrict V ⟨T, hT⟩ := by
    funext k; simpa [evalData] using hfit k
  simpa using congrArg Subtype.val (hinj this)

theorem span_finrank_le {m : ℕ} (T : Fin m → Matrix (Fin n) (Fin n) ℝ) :
    finrank ℝ (Submodule.span ℝ (Set.range T)) ≤ m := by
  have := finrank_range_le_card (R := ℝ) (b := T); simpa [Set.finrank] using this

#print axioms not_identifiable
#print axioms identifiable_of_injective
#print axioms span_finrank_le
