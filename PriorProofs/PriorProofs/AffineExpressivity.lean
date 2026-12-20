import Mathlib

/-!
# Exact expressivity of the three leading priors in the Experiment 1 grammar

Task family: all lines `y = m * x + c`. A prior `f x w b` *fits* the line `(m, c)` when some
weights make it equal to the line at every `x`.

* `full_affine`      : `w * x + b` fits every line.
* `reuse_iff`        : `w * x + w` (weight reuse, Experiment 1's winner) fits exactly the lines with `m = c`.
* `product_iff`      : `(x + b) * w` fits exactly the lines with `m ≠ 0`, plus the zero line.
  So it misses every constant line `y = c`, `c ≠ 0`.
-/

/-- `f` fits the line with slope `m` and intercept `c`. -/
def Fits (f : ℝ → ℝ → ℝ → ℝ) (m c : ℝ) : Prop :=
  ∃ w b : ℝ, ∀ x : ℝ, f x w b = m * x + c

theorem full_affine (m c : ℝ) : Fits (fun x w b => w * x + b) m c :=
  ⟨m, c, fun _ => rfl⟩

theorem reuse_iff (m c : ℝ) : Fits (fun x w _ => w * x + w) m c ↔ m = c := by
  constructor
  · rintro ⟨w, _, h⟩
    have h0 := h 0
    have h1 := h 1
    simp only at h0 h1
    linarith
  · rintro rfl
    exact ⟨m, 0, fun _ => rfl⟩

theorem product_iff (m c : ℝ) :
    Fits (fun x w b => (x + b) * w) m c ↔ (m ≠ 0 ∨ c = 0) := by
  constructor
  · rintro ⟨w, b, h⟩
    by_contra hne
    push Not at hne
    obtain ⟨hm, hc⟩ := hne
    have h0 := h 0
    have h1 := h 1
    simp only at h0 h1
    subst hm
    have hw : w = 0 := by linarith
    subst hw
    simp at h0
    exact hc h0.symm
  · rintro (hm | hc)
    · refine ⟨m, c / m, fun x => ?_⟩
      field_simp
    · subst hc
      exact ⟨m, 0, fun x => by ring⟩
