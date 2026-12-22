/-!
# Formal Verification of Optimal (24, 9) K₃-Irregular Graph with T(G) = 92

Pure Lean 4 kernel verification (zero `sorry`, zero `admit`, zero `native_decide`,
zero external dependencies) of the connected `9`-regular `K₃`-irregular graph
`opt24r9Graph` on `24` vertices achieving the exact universal lower bound:

  * `|V| = 24`, `r = 9`, `|E| = 108`
  * `triangleDegree opt24r9Graph v = v.val` for all `v : Fin 24` (`0, 1, …, 23`)
  * `T(opt24r9Graph) = 92` (`T - |E| = -16`, `T / |E| = 23 / 27 ≈ 0.851852`)
  * `IsConnected opt24r9Graph`
  * Universal optimality: `∀ H : SimpleGraphFin 24, IsK3Irregular H → numTriangles H ≥ 92`

Resolves the exact minimum triangle count for `(n, r) = (24, 9)` (Open Problem 3 of
Quintero, `king-tero/regular-k3-irregular-graphs`).
-/

namespace Opt24r9

/-! ### List Summation & Nodup Lower Bound Helpers -/

def sumList {α : Type u} (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + sumList f xs

theorem sumList_add {α : Type u} (f g : α → Nat) :
    ∀ l : List α, sumList (fun x => f x + g x) l = sumList f l + sumList g l
  | [] => rfl
  | x :: xs => by
    simp only [sumList]
    rw [sumList_add f g xs]
    omega

theorem sumList_swap {α : Type u} {β : Type v} (h : α → β → Nat) :
    ∀ (l1 : List α) (l2 : List β),
      sumList (fun x => sumList (fun y => h x y) l2) l1 =
      sumList (fun y => sumList (fun x => h x y) l1) l2
  | [], l2 => by
    induction l2 with
    | nil => rfl
    | cons y ys ih => simp only [sumList] at ih ⊢; omega
  | x :: xs, l2 => by
    simp only [sumList]
    rw [sumList_swap h xs l2]
    have hadd := sumList_add (fun y => h x y) (fun y => sumList (fun z => h z y) xs) l2
    omega

theorem sumList_congr {α : Type u} {f g : α → Nat} :
    ∀ {l : List α}, (∀ x, f x = g x) → sumList f l = sumList g l
  | [], _ => rfl
  | x :: xs, h => by simp only [sumList, h x, sumList_congr h]

private def listMin : (l : List Nat) → l ≠ [] → Nat
  | [x], _ => x
  | x :: y :: ys, _ =>
    let rest := listMin (y :: ys) (by simp)
    if x ≤ rest then x else rest

private theorem listMin_mem : ∀ (l : List Nat) (h : l ≠ []), listMin l h ∈ l
  | [x], _ => by simp [listMin]
  | x :: y :: ys, _ => by
    simp only [listMin]
    split
    · exact List.mem_cons_self
    · exact List.mem_cons_of_mem x (listMin_mem (y :: ys) (by simp))

private theorem listMin_le : ∀ (l : List Nat) (h : l ≠ []) (z : Nat), z ∈ l → listMin l h ≤ z
  | [x], _, z, hz => by
    simp only [List.mem_singleton] at hz
    subst hz
    simp [listMin]
  | x :: y :: ys, _, z, hz => by
    simp only [listMin]
    rcases List.mem_cons.mp hz with rfl | hz'
    · split
      · exact Nat.le_refl _
      · next hnot => exact Nat.le_of_not_ge hnot
    · have ih := listMin_le (y :: ys) (by simp) z hz'
      split
      · next hle => exact Nat.le_trans hle ih
      · exact ih

private def removeOne (m : Nat) : List Nat → List Nat
  | [] => []
  | x :: xs => if x = m then xs else x :: removeOne m xs

private theorem mem_removeOne_of_nodup :
    ∀ {m : Nat} {l : List Nat}, l.Nodup → ∀ {x : Nat}, x ∈ removeOne m l → x ∈ l ∧ x ≠ m
  | _, [], _, _, hx => by simp [removeOne] at hx
  | m, y :: ys, hnd, x, hx => by
    simp only [List.nodup_cons] at hnd
    simp only [removeOne] at hx
    split at hx
    · next heq =>
      subst heq
      exact ⟨List.mem_cons_of_mem y hx, fun hxm => hnd.1 (hxm ▸ hx)⟩
    · next hne =>
      rcases List.mem_cons.mp hx with rfl | hx'
      · exact ⟨List.mem_cons_self, hne⟩
      · have ih := mem_removeOne_of_nodup hnd.2 hx'
        exact ⟨List.mem_cons_of_mem y ih.1, ih.2⟩

private theorem nodup_removeOne : ∀ (m : Nat) (l : List Nat), l.Nodup → (removeOne m l).Nodup
  | _, [], hnd => hnd
  | m, y :: ys, hnd => by
    simp only [List.nodup_cons] at hnd
    simp only [removeOne]
    split
    · exact hnd.2
    · refine List.nodup_cons.mpr ⟨?_, nodup_removeOne m ys hnd.2⟩
      intro hy
      exact hnd.1 (mem_removeOne_of_nodup hnd.2 hy).1

private theorem length_removeOne : ∀ {m : Nat} {l : List Nat}, m ∈ l → (removeOne m l).length + 1 = l.length
  | _, [], hm => by simp at hm
  | m, y :: ys, hm => by
    simp only [removeOne]
    split
    · simp
    · next hne =>
      rcases List.mem_cons.mp hm with rfl | hm'
      · contradiction
      · simp only [List.length_cons, length_removeOne hm']

private theorem sum_removeOne : ∀ {m : Nat} {l : List Nat}, m ∈ l → m + (removeOne m l).sum = l.sum
  | _, [], hm => by simp at hm
  | m, y :: ys, hm => by
    simp only [removeOne]
    split
    · next heq => subst heq; simp [List.sum_cons]
    · next hne =>
      rcases List.mem_cons.mp hm with rfl | hm'
      · contradiction
      · simp only [List.sum_cons]
        have := sum_removeOne hm'
        omega

private theorem sum_map_sub_one :
    ∀ (l : List Nat), (∀ x ∈ l, 1 ≤ x) → (l.map (· - 1)).sum + l.length = l.sum
  | [], _ => rfl
  | x :: xs, hx => by
    have hx1 : 1 ≤ x := hx x List.mem_cons_self
    have ih := sum_map_sub_one xs (fun y hy => hx y (List.mem_cons_of_mem x hy))
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    omega

private theorem nodup_map_sub_one :
    ∀ (l : List Nat), l.Nodup → (∀ x ∈ l, 1 ≤ x) → (l.map (· - 1)).Nodup
  | [], _, _ => by simp
  | x :: xs, hnd, hx => by
    simp only [List.nodup_cons] at hnd
    have hx1 : 1 ≤ x := hx x List.mem_cons_self
    have hxs : ∀ y ∈ xs, 1 ≤ y := fun y hy => hx y (List.mem_cons_of_mem x hy)
    simp only [List.map_cons, List.nodup_cons]
    refine ⟨?_, nodup_map_sub_one xs hnd.2 hxs⟩
    intro hmem
    rcases List.mem_map.mp hmem with ⟨y, hy, hyx⟩
    have hy1 : 1 ≤ y := hxs y hy
    have heq : y = x := by omega
    subst heq
    exact hnd.1 hy

private theorem nodup_map_inj {α : Type u} {β : Type v} (f : α → β)
    (hinj : ∀ a b : α, f a = f b → a = b) :
    ∀ (l : List α), l.Nodup → (l.map f).Nodup
  | [], _ => by simp
  | x :: xs, hnd => by
    simp only [List.nodup_cons] at hnd
    simp only [List.map_cons, List.nodup_cons]
    refine ⟨?_, nodup_map_inj f hinj xs hnd.2⟩
    intro hmem
    rcases List.mem_map.mp hmem with ⟨y, hy, hyx⟩
    have heq : y = x := hinj y x hyx
    subst heq
    exact hnd.1 hy

theorem sum_nodup_ge : ∀ (n : Nat) (l : List Nat), l.length = n → l.Nodup → 2 * l.sum ≥ n * (n - 1)
  | 0, _, _, _ => by simp
  | n + 1, l, hlen, hnd => by
    have hne : l ≠ [] := by
      intro hnil
      subst hnil
      simp at hlen
    let m := listMin l hne
    have hm_mem : m ∈ l := listMin_mem l hne
    let l1 := removeOne m l
    have hl1_len : l1.length = n := by
      have h := length_removeOne hm_mem
      change l1.length + 1 = l.length at h
      omega
    have hl1_nd : l1.Nodup := nodup_removeOne m l hnd
    have hl1_ge1 : ∀ x ∈ l1, 1 ≤ x := by
      intro x hx
      have ⟨hxl, hxne⟩ := mem_removeOne_of_nodup hnd hx
      have hmx : m ≤ x := listMin_le l hne x hxl
      omega
    let l2 := l1.map (· - 1)
    have hl2_len : l2.length = n := by simp [l2, hl1_len]
    have hl2_nd : l2.Nodup := nodup_map_sub_one l1 hl1_nd hl1_ge1
    have ih := sum_nodup_ge n l2 hl2_len hl2_nd
    have hsum1 : m + l1.sum = l.sum := sum_removeOne hm_mem
    have hsum2 : l2.sum + l1.length = l1.sum := sum_map_sub_one l1 hl1_ge1
    have hgoal_step : 2 * l.sum ≥ (n + 1) * n := by
      have hmul : (n + 1) * n = n * (n - 1) + 2 * n := by
        cases n with
        | zero => simp
        | succ k =>
          simp only [Nat.add_sub_cancel]
          rw [show 2 * (k + 1) = (k + 1) * 2 by omega]
          rw [← Nat.mul_add, Nat.mul_comm]
      have h2n : l2.length = n := hl2_len
      have h1n : l1.length = n := hl1_len
      rw [hmul]
      omega
    simpa [Nat.add_sub_cancel] using hgoal_step

theorem sum_injective_fin_ge (n : Nat) (f : Fin n → Nat)
    (hinj : ∀ u v : Fin n, f u = f v → u = v) :
    2 * sumList f (List.finRange n) ≥ n * (n - 1) := by
  let l := (List.finRange n).map f
  have hlen : l.length = n := by simp [l]
  have hnd : l.Nodup := nodup_map_inj f hinj (List.finRange n) (List.nodup_finRange n)
  have hge := sum_nodup_ge n l hlen hnd
  have hsum : l.sum = sumList f (List.finRange n) := by
    have : ∀ xs : List (Fin n), (xs.map f).sum = sumList f xs := by
      intro xs
      induction xs with
      | nil => rfl
      | cons x xt ih => simp only [List.map_cons, List.sum_cons, sumList, ih]
    exact this (List.finRange n)
  omega

/-! ### Finite Simple Graphs & K₃-Irregularity -/

structure SimpleGraphFin (n : Nat) where
  adj : Fin n → Fin n → Bool
  symm : ∀ u v : Fin n, adj u v = adj v u
  loopless : ∀ v : Fin n, adj v v = false

def degree {n : Nat} (G : SimpleGraphFin n) (v : Fin n) : Nat :=
  sumList (fun u => if G.adj v u then 1 else 0) (List.finRange n)

def IsRegular {n : Nat} (G : SimpleGraphFin n) (r : Nat) : Prop :=
  ∀ v : Fin n, degree G v = r

def numEdges {n : Nat} (G : SimpleGraphFin n) : Nat :=
  sumList (fun u => sumList (fun v => if u.val < v.val && G.adj u v then 1 else 0) (List.finRange n)) (List.finRange n)

def isTri {n : Nat} (G : SimpleGraphFin n) (a b c : Fin n) : Nat :=
  if G.adj a b && G.adj a c && G.adj b c then 1 else 0

def isTriOrdered {n : Nat} (G : SimpleGraphFin n) (a b c : Fin n) : Nat :=
  if a.val < b.val && b.val < c.val then isTri G a b c else 0

def triangleDegree {n : Nat} (G : SimpleGraphFin n) (v : Fin n) : Nat :=
  sumList (fun u =>
    if G.adj v u then
      sumList (fun w => if u.val < w.val && G.adj v w && G.adj u w then 1 else 0) (List.finRange n)
    else 0) (List.finRange n)

def numTriangles {n : Nat} (G : SimpleGraphFin n) : Nat :=
  sumList (fun a =>
    sumList (fun b =>
      sumList (fun c => isTriOrdered G a b c) (List.finRange n))
    (List.finRange n))
  (List.finRange n)

def IsK3Irregular {n : Nat} (G : SimpleGraphFin n) : Prop :=
  ∀ u v : Fin n, triangleDegree G u = triangleDegree G v → u = v

inductive Reachable {n : Nat} (G : SimpleGraphFin n) : Fin n → Fin n → Prop
  | refl (v : Fin n) : Reachable G v v
  | step {u v w : Fin n} : Reachable G u v → G.adj v w = true → Reachable G u w

theorem Reachable.trans {n : Nat} {G : SimpleGraphFin n} {a b c : Fin n}
    (hab : Reachable G a b) (hbc : Reachable G b c) : Reachable G a c := by
  induction hbc with
  | refl => exact hab
  | step _ hadj ih => exact Reachable.step ih hadj

theorem Reachable.symm {n : Nat} {G : SimpleGraphFin n} {a b : Fin n} :
    Reachable G a b → Reachable G b a
  | .refl _ => .refl _
  | .step (v := v) (w := w) h hvw =>
    have hrev : G.adj w v = true := by rw [G.symm]; exact hvw
    Reachable.trans (.step (.refl w) hrev) (Reachable.symm h)

def IsConnected {n : Nat} (G : SimpleGraphFin n) : Prop :=
  ∀ u v : Fin n, Reachable G u v

private theorem triangleDegree_eq_sum_pairs {n : Nat} (G : SimpleGraphFin n) (v : Fin n) :
    triangleDegree G v =
      sumList (fun u => sumList (fun w => if u.val < w.val then isTri G v u w else 0) (List.finRange n)) (List.finRange n) := by
  unfold triangleDegree isTri
  apply sumList_congr
  intro u
  by_cases huv : G.adj v u = true
  · simp only [huv, ↓reduceIte, Bool.true_and]
    apply sumList_congr
    intro w
    by_cases huw : u.val < w.val
    · simp only [huw, decide_true, Bool.true_and]
      cases G.adj v w <;> cases G.adj u w <;> rfl
    · simp only [huw, decide_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
  · simp only [huv, ↓reduceIte, Bool.false_and, Bool.false_eq_true, ite_self]
    have hzero : ∀ l : List (Fin n), sumList (fun _ => 0) l = 0 := by
      intro l; induction l with | nil => rfl | cons _ _ ih => simp [sumList, ih]
    exact (hzero (List.finRange n)).symm

private theorem isTri_symm12 {n : Nat} (G : SimpleGraphFin n) (a b c : Fin n) :
    isTri G a b c = isTri G b a c := by
  unfold isTri
  rw [G.symm a b, G.symm a c, G.symm b c]
  cases G.adj b a <;> cases G.adj c a <;> cases G.adj c b <;> rfl

private theorem isTri_symm_bca {n : Nat} (G : SimpleGraphFin n) (a b c : Fin n) :
    isTri G a b c = isTri G b c a := by
  unfold isTri
  rw [G.symm a b, G.symm a c]
  cases G.adj b a <;> cases G.adj c a <;> cases G.adj b c <;> rfl

private theorem tri_partition_pointwise {n : Nat} (G : SimpleGraphFin n) (a b c : Fin n) :
    (if b.val < c.val then isTri G a b c else 0) =
      isTriOrdered G a b c + isTriOrdered G b a c + isTriOrdered G b c a := by
  by_cases hbc : b.val < c.val
  · simp only [hbc, ↓reduceIte]
    by_cases htri : isTri G a b c = 1
    · have hab_adj : G.adj a b = true := by
        unfold isTri at htri
        cases h1 : G.adj a b <;> simp_all
      have hac_adj : G.adj a c = true := by
        unfold isTri at htri
        cases h1 : G.adj a c <;> simp_all
      have hab_ne : a.val ≠ b.val := by
        intro heq
        have hf : a = b := Fin.ext heq
        subst hf
        rw [G.loopless] at hab_adj
        cases hab_adj
      have hac_ne : a.val ≠ c.val := by
        intro heq
        have hf : a = c := Fin.ext heq
        subst hf
        rw [G.loopless] at hac_adj
        cases hac_adj
      have htri2 : isTri G b a c = 1 := by rw [← isTri_symm12]; exact htri
      have htri3 : isTri G b c a = 1 := by rw [← isTri_symm_bca]; exact htri
      unfold isTriOrdered
      by_cases hab : a.val < b.val
      · have hac : a.val < c.val := Nat.lt_trans hab hbc
        have hba : ¬ (b.val < a.val) := by omega
        have hca : ¬ (c.val < a.val) := by omega
        simp [hab, hbc, hba, hca, htri]
      · have hba : b.val < a.val := by omega
        by_cases hac : a.val < c.val
        · have hca : ¬ (c.val < a.val) := by omega
          simp [hab, hba, hac, hca, htri, htri2]
        · have hca : c.val < a.val := by omega
          have hnot_ac : ¬ (a.val < c.val) := by omega
          simp [hab, hba, hbc, hnot_ac, hca, htri, htri3]
    · have h0 : isTri G a b c = 0 := by
        unfold isTri at htri ⊢
        cases h1 : G.adj a b <;> cases h2 : G.adj a c <;> cases h3 : G.adj b c <;> simp_all
      have h02 : isTri G b a c = 0 := by rw [← isTri_symm12]; exact h0
      have h03 : isTri G b c a = 0 := by rw [← isTri_symm_bca]; exact h0
      unfold isTriOrdered
      simp [h0, h02, h03]
  · simp only [hbc, ↓reduceIte]
    unfold isTriOrdered
    have h1 : ¬ (a.val < b.val ∧ b.val < c.val) := fun ⟨_, h⟩ => hbc h
    have h2 : ¬ (b.val < a.val ∧ a.val < c.val) := fun ⟨hba, hac⟩ => hbc (Nat.lt_trans hba hac)
    have h3 : ¬ (b.val < c.val ∧ c.val < a.val) := fun ⟨h, _⟩ => hbc h
    simp [h1, h2, h3]

theorem sum_triangleDegree_eq_three_mul_triangles {n : Nat} (G : SimpleGraphFin n) :
    sumList (triangleDegree G) (List.finRange n) = 3 * numTriangles G := by
  have h1 : sumList (triangleDegree G) (List.finRange n) =
      sumList (fun a =>
        sumList (fun b =>
          sumList (fun c => if b.val < c.val then isTri G a b c else 0) (List.finRange n))
        (List.finRange n))
      (List.finRange n) := by
    apply sumList_congr
    intro a
    exact triangleDegree_eq_sum_pairs G a
  rw [h1]
  have hpoint :
      sumList (fun a =>
        sumList (fun b =>
          sumList (fun c => if b.val < c.val then isTri G a b c else 0) (List.finRange n))
        (List.finRange n))
      (List.finRange n) =
      sumList (fun a =>
        sumList (fun b =>
          sumList (fun c => isTriOrdered G a b c + isTriOrdered G b a c + isTriOrdered G b c a) (List.finRange n))
        (List.finRange n))
      (List.finRange n) := by
    apply sumList_congr; intro a
    apply sumList_congr; intro b
    apply sumList_congr; intro c
    exact tri_partition_pointwise G a b c
  rw [hpoint]
  let T1 := sumList (fun a => sumList (fun b => sumList (fun c => isTriOrdered G a b c) (List.finRange n)) (List.finRange n)) (List.finRange n)
  let T2 := sumList (fun a => sumList (fun b => sumList (fun c => isTriOrdered G b a c) (List.finRange n)) (List.finRange n)) (List.finRange n)
  let T3 := sumList (fun a => sumList (fun b => sumList (fun c => isTriOrdered G b c a) (List.finRange n)) (List.finRange n)) (List.finRange n)
  have hsplit :
      sumList (fun a =>
        sumList (fun b =>
          sumList (fun c => isTriOrdered G a b c + isTriOrdered G b a c + isTriOrdered G b c a) (List.finRange n))
        (List.finRange n))
      (List.finRange n) = T1 + T2 + T3 := by
    have ha : ∀ a,
        sumList (fun b =>
          sumList (fun c => isTriOrdered G a b c + isTriOrdered G b a c + isTriOrdered G b c a) (List.finRange n))
        (List.finRange n) =
        (sumList (fun b => sumList (fun c => isTriOrdered G a b c) (List.finRange n)) (List.finRange n) +
         sumList (fun b => sumList (fun c => isTriOrdered G b a c) (List.finRange n)) (List.finRange n)) +
        sumList (fun b => sumList (fun c => isTriOrdered G b c a) (List.finRange n)) (List.finRange n) := by
      intro a
      have hb : ∀ b,
          sumList (fun c => isTriOrdered G a b c + isTriOrdered G b a c + isTriOrdered G b c a) (List.finRange n) =
          (sumList (fun c => isTriOrdered G a b c) (List.finRange n) +
           sumList (fun c => isTriOrdered G b a c) (List.finRange n)) +
          sumList (fun c => isTriOrdered G b c a) (List.finRange n) := by
        intro b
        rw [sumList_add (fun c => isTriOrdered G a b c + isTriOrdered G b a c) (fun c => isTriOrdered G b c a)]
        rw [sumList_add (fun c => isTriOrdered G a b c) (fun c => isTriOrdered G b a c)]
      rw [sumList_congr hb]
      rw [sumList_add _ (fun b => sumList (fun c => isTriOrdered G b c a) (List.finRange n))]
      rw [sumList_add (fun b => sumList (fun c => isTriOrdered G a b c) (List.finRange n))]
    rw [sumList_congr ha]
    rw [sumList_add _ (fun a => sumList (fun b => sumList (fun c => isTriOrdered G b c a) (List.finRange n)) (List.finRange n))]
    rw [sumList_add (fun a => sumList (fun b => sumList (fun c => isTriOrdered G a b c) (List.finRange n)) (List.finRange n))]
  rw [hsplit]
  have hT1 : T1 = numTriangles G := rfl
  have hT2 : T2 = numTriangles G := by
    dsimp [T2, numTriangles]
    exact sumList_swap (fun a b => sumList (fun c => isTriOrdered G b a c) (List.finRange n)) (List.finRange n) (List.finRange n)
  have hT3 : T3 = numTriangles G := by
    dsimp [T3, numTriangles]
    rw [sumList_swap (fun a b => sumList (fun c => isTriOrdered G b c a) (List.finRange n)) (List.finRange n) (List.finRange n)]
    apply sumList_congr
    intro b
    exact sumList_swap (fun a c => isTriOrdered G b c a) (List.finRange n) (List.finRange n)
  rw [hT1, hT2, hT3]
  omega

theorem universal_lower_bound_24 (H : SimpleGraphFin 24) (hirr : IsK3Irregular H) :
    numTriangles H ≥ 92 := by
  have hsum := sum_injective_fin_ge 24 (triangleDegree H) hirr
  have htri := sum_triangleDegree_eq_three_mul_triangles H
  omega

/-! ### Optimal Witness Graph: (n = 24, r = 9, |E| = 108, T = 92) -/

private def opt24r9Mask (i : Nat) : Nat :=
  if i < 12 then
    if i < 6 then
      if i < 3 then
        if i < 1 then
          22392
        else
          if i < 2 then
            87416
          else
            83832
      else
        if i < 4 then
          6334599
        else
          if i < 5 then
            1353863
          else
            927879
    else
      if i < 9 then
        if i < 7 then
          11700231
        else
          if i < 8 then
            12653368
          else
            15736967
      else
        if i < 10 then
          764037
        else
          if i < 11 then
            16384007
          else
            868984
  else
    if i < 18 then
      if i < 15 then
        if i < 13 then
          16121987
        else
          if i < 14 then
            836408
          else
            894983
      else
        if i < 16 then
          877144
        else
          if i < 17 then
            838278
          else
            15734368
    else
      if i < 21 then
        if i < 19 then
          653360
        else
          if i < 20 then
            388640
          else
            14816592
      else
        if i < 22 then
          13768008
        else
          if i < 23 then
            11670920
          else
            7476672

private def opt24r9Adj (u v : Fin 24) : Bool :=
  Nat.testBit (opt24r9Mask u.val) v.val

private theorem opt24r9_symm : ∀ u v : Fin 24, opt24r9Adj u v = opt24r9Adj v u := by
  decide

private theorem opt24r9_loopless : ∀ v : Fin 24, opt24r9Adj v v = false := by
  decide

def opt24r9Graph : SimpleGraphFin 24 where
  adj := opt24r9Adj
  symm := opt24r9_symm
  loopless := opt24r9_loopless

theorem opt24r9_isRegular : IsRegular opt24r9Graph 9 := by
  unfold IsRegular
  decide

theorem opt24r9_numEdges : numEdges opt24r9Graph = 108 := by
  decide

theorem opt24r9_triangleDegree_eq : ∀ v : Fin 24, triangleDegree opt24r9Graph v = v.val := by
  decide

theorem opt24r9_isK3Irregular : IsK3Irregular opt24r9Graph := by
  intro u v huv
  rw [opt24r9_triangleDegree_eq u, opt24r9_triangleDegree_eq v] at huv
  exact Fin.ext huv

private theorem sum_fin24_val : sumList (fun v : Fin 24 => v.val) (List.finRange 24) = 276 := by
  decide

theorem opt24r9_numTriangles : numTriangles opt24r9Graph = 92 := by
  have h1 := sum_triangleDegree_eq_three_mul_triangles opt24r9Graph
  have h2 : sumList (triangleDegree opt24r9Graph) (List.finRange 24) =
      sumList (fun v : Fin 24 => v.val) (List.finRange 24) :=
    sumList_congr opt24r9_triangleDegree_eq
  rw [h2, sum_fin24_val] at h1
  omega

theorem opt24r9_ratio : 27 * numTriangles opt24r9Graph = 23 * numEdges opt24r9Graph := by
  rw [opt24r9_numTriangles, opt24r9_numEdges]

theorem opt24r9_deficit : numTriangles opt24r9Graph + 16 = numEdges opt24r9Graph := by
  rw [opt24r9_numTriangles, opt24r9_numEdges]

private theorem opt24r9_dist_le_two_from_zero :
    ∀ v : Fin 24,
      v.val = 0 ∨
      opt24r9Graph.adj ⟨0, by decide⟩ v = true ∨
      (∃ p : Fin 24, opt24r9Graph.adj ⟨0, by decide⟩ p = true ∧ opt24r9Graph.adj p v = true) := by
  decide

theorem opt24r9_isConnected : IsConnected opt24r9Graph := by
  have hreach0 : ∀ v : Fin 24, Reachable opt24r9Graph ⟨0, by decide⟩ v := by
    intro v
    rcases opt24r9_dist_le_two_from_zero v with h0 | h1 | ⟨p, hp0, hpv⟩
    · have hv : v = ⟨0, by decide⟩ := Fin.ext h0
      subst hv
      exact Reachable.refl _
    · exact Reachable.step (Reachable.refl _) h1
    · exact Reachable.step (Reachable.step (Reachable.refl _) hp0) hpv
  intro u v
  exact Reachable.trans (Reachable.symm (hreach0 u)) (hreach0 v)

/-- Master Theorem: `opt24r9Graph` is a connected 9-regular K₃-irregular graph on 24 vertices
with 108 edges and 92 triangles, attaining the universal minimum among all K₃-irregular
graphs of order 24. -/
theorem opt24r9_exact_minimum :
    IsRegular opt24r9Graph 9 ∧
    IsK3Irregular opt24r9Graph ∧
    IsConnected opt24r9Graph ∧
    numEdges opt24r9Graph = 108 ∧
    numTriangles opt24r9Graph = 92 ∧
    (∀ H : SimpleGraphFin 24, IsK3Irregular H → numTriangles H ≥ 92) :=
  ⟨opt24r9_isRegular,
   opt24r9_isK3Irregular,
   opt24r9_isConnected,
   opt24r9_numEdges,
   opt24r9_numTriangles,
   universal_lower_bound_24⟩

#print axioms opt24r9_exact_minimum
#print axioms universal_lower_bound_24

end Opt24r9
