import Mathlib

/-!
# Shift-equivariant linear layers are circular convolutions

On signals indexed by `ZMod n` (a 1D circular grid), a linear layer given by a matrix `W`
commutes with the shift `(shift f) i = f (i - 1)` exactly when `W i j` depends only on `i - j`,
that is, when `W` applies a circular convolution with some kernel `k`.

This is the precise pass check for the "reinvent convolution" test (R2): a learned layer
has reinvented convolution when it is shift-equivariant, and then it *is* a convolution.
-/

open Matrix

variable {n : ℕ} [NeZero n]

/-- Circular shift of a signal by one position. -/
def shift (f : ZMod n → ℝ) : ZMod n → ℝ := fun i => f (i - 1)

/-- Entry form: shifting both indices leaves the matrix unchanged. -/
def EntryInvariant (W : Matrix (ZMod n) (ZMod n) ℝ) : Prop :=
  ∀ i j, W (i + 1) (j + 1) = W i j

omit [NeZero n] in
lemma entryInvariant_add (W : Matrix (ZMod n) (ZMod n) ℝ) (h : EntryInvariant W) :
    ∀ (m : ℕ) (i j : ZMod n), W (i + m) (j + m) = W i j := by
  intro m
  induction m with
  | zero => intro i j; simp
  | succ m ih =>
    intro i j
    have := h (i + m) (j + m)
    push_cast
    rw [← add_assoc, ← add_assoc, this, ih]

/-- Entry invariance is the same as being a circulant (convolution) matrix. -/
theorem entryInvariant_iff_circulant (W : Matrix (ZMod n) (ZMod n) ℝ) :
    EntryInvariant W ↔ ∃ k : ZMod n → ℝ, ∀ i j, W i j = k (i - j) := by
  constructor
  · intro h
    refine ⟨fun d => W d 0, fun i j => ?_⟩
    have := entryInvariant_add W h (-j).val (i) (j)
    have hv : ((-j).val : ZMod n) = -j := ZMod.natCast_zmod_val (-j)
    rw [hv] at this
    simp only [add_neg_cancel] at this
    rw [← this, sub_eq_add_neg]
  · rintro ⟨k, hk⟩ i j
    rw [hk, hk]
    congr 1
    ring

/-- Operator form: the layer commutes with the shift. -/
def ShiftEquivariant (W : Matrix (ZMod n) (ZMod n) ℝ) : Prop :=
  ∀ f : ZMod n → ℝ, W *ᵥ (shift f) = shift (W *ᵥ f)

omit [NeZero n] in
lemma shift_single (j : ZMod n) : shift (Pi.single j (1 : ℝ)) = Pi.single (j + 1) 1 := by
  funext l
  simp only [shift, Pi.single_apply, sub_eq_iff_eq_add]

/-- Operator form and entry form agree. -/
theorem shiftEquivariant_iff_entryInvariant (W : Matrix (ZMod n) (ZMod n) ℝ) :
    ShiftEquivariant W ↔ EntryInvariant W := by
  constructor
  · intro h i j
    have h1 := congrFun (h (Pi.single j 1)) (i + 1)
    rw [shift_single] at h1
    simpa [shift, Matrix.mulVec_single] using h1
  · intro h f
    obtain ⟨k, hk⟩ := (entryInvariant_iff_circulant W).1 h
    funext i
    simp only [mulVec, dotProduct, shift, hk]
    exact Fintype.sum_equiv (Equiv.subRight 1) _ _ (fun j => by
      simp only [Equiv.subRight_apply]
      congr 2
      ring)

/-- Main theorem: a linear layer is shift-equivariant iff it is a circular convolution. -/
theorem shiftEquivariant_iff_conv (W : Matrix (ZMod n) (ZMod n) ℝ) :
    ShiftEquivariant W ↔ ∃ k : ZMod n → ℝ, ∀ f i, (W *ᵥ f) i = ∑ j, k (i - j) * f j := by
  rw [shiftEquivariant_iff_entryInvariant, entryInvariant_iff_circulant]
  constructor
  · rintro ⟨k, hk⟩
    exact ⟨k, fun f i => by simp [mulVec, dotProduct, hk]⟩
  · rintro ⟨k, hk⟩
    refine ⟨k, fun i j => ?_⟩
    have := hk (Pi.single j 1) i
    simpa [Matrix.mulVec_single, Pi.single_apply] using this
