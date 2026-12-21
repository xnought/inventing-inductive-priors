import Mathlib

/-!
# Equivariant linear layers for any finite group action = orbit-tied weights

Generalizes `ShiftConv.lean` from the cyclic shift on `ZMod n` to an arbitrary group `G`
acting on a finite index set `X`. A linear layer `W : Matrix X X ℝ` commutes with every
permutation of inputs induced by `G` exactly when its entries are constant on the
`G`-orbits of pairs `(i, j)`. So the number of free parameters of the most general
`G`-equivariant layer is the number of orbits of `G` on `X × X`:
* cyclic shifts on `ZMod n`: `n` orbits (convolution kernel),
* all permutations of `Fin n`: 2 orbits (diagonal, off-diagonal), i.e. DeepSets `a • 1 + b • J`,
* trivial group: `|X|^2` orbits (dense MLP layer).
-/

open Matrix

variable {G X : Type*} [Group G] [MulAction G X] [Fintype X] [DecidableEq X]

/-- `G` acts on signals `f : X → ℝ` by moving the index. -/
def act (g : G) (f : X → ℝ) : X → ℝ := fun i => f (g⁻¹ • i)

/-- Operator form: the layer commutes with the group action. -/
def Equivariant (W : Matrix X X ℝ) : Prop :=
  ∀ (g : G) (f : X → ℝ), W *ᵥ act g f = act g (W *ᵥ f)

/-- Entry form: weights are tied along `G`-orbits of index pairs. -/
def OrbitTied (G : Type*) [Group G] [MulAction G X] (W : Matrix X X ℝ) : Prop :=
  ∀ (g : G) (i j : X), W (g • i) (g • j) = W i j

omit [Fintype X] in
lemma act_single (g : G) (j : X) :
    act g (Pi.single j (1 : ℝ)) = Pi.single (g • j) 1 := by
  funext l
  simp only [act, Pi.single_apply]
  congr 1
  apply propext
  constructor
  · intro h; rw [← h, smul_inv_smul]
  · intro h; rw [h, inv_smul_smul]

theorem equivariant_iff_orbitTied (W : Matrix X X ℝ) :
    Equivariant (G := G) W ↔ OrbitTied G W := by
  constructor
  · intro h g i j
    have h1 := congrFun (h g (Pi.single j 1)) (g • i)
    rw [act_single] at h1
    simpa [act, Matrix.mulVec_single] using h1
  · intro h g f
    funext i
    simp only [mulVec, dotProduct, act]
    refine Fintype.sum_equiv (MulAction.toPerm g⁻¹) _ _ (fun j => ?_)
    simp only [MulAction.toPerm_apply]
    rw [h g⁻¹ i j]

#print axioms equivariant_iff_orbitTied
