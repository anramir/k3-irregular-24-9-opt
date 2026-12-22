import Opt24r9

/-!
# Formal Verification of All Headline GPU Records

Pure Lean 4 kernel verification (zero `sorry`, zero `admit`, zero `native_decide`,
standard axioms only) combining:
1. `Opt24r9.opt24r9Graph` (`n = 24, r = 9, |E| = 108, T = 92` — exact universal minimum), and
2. `new36r16Graph` (`n = 36, r = 16, |E| = 288, T = 254, T - |E| = -34`), a new parameter
   pair outside the 24-witness table of Quintero (`king-tero/regular-k3-irregular-graphs`).
-/

namespace AllRecords

open Opt24r9

private def new36r16Mask (i : Nat) : Nat :=
  if i < 18 then
    if i < 9 then
      if i < 4 then
        if i < 2 then
          if i < 1 then
            2153447392
          else
            17185832928
        else
          if i < 3 then
            19329122272
          else
            19332268000
      else
        if i < 6 then
          if i < 5 then
            19333308384
          else
            2141519903
        else
          if i < 7 then
            5899616287
          else
            if i < 8 then
              35964387359
            else
              14858649631
    else
      if i < 13 then
        if i < 11 then
          if i < 10 then
            44420104223
          else
            48211755039
        else
          if i < 12 then
            48293543967
          else
            15015936031
      else
        if i < 15 then
          if i < 14 then
            48043982863
          else
            8566931487
        else
          if i < 16 then
            27634499615
          else
            if i < 17 then
              30069161952
            else
              46022328351
  else
    if i < 27 then
      if i < 22 then
        if i < 20 then
          if i < 19 then
            6511312864
          else
            66196865055
        else
          if i < 21 then
            65475444759
          else
            25784149984
      else
        if i < 24 then
          if i < 23 then
            25730023451
          else
            53694984160
        else
          if i < 25 then
            40941303776
          else
            if i < 26 then
              32750369504
            else
              34633874400
    else
      if i < 31 then
        if i < 29 then
          if i < 28 then
            11833769184
          else
            52148985824
        else
          if i < 30 then
            35741433120
          else
            62952887264
      else
        if i < 33 then
          if i < 32 then
            48515923997
          else
            19383811392
        else
          if i < 34 then
            3392913152
          else
            if i < 35 then
              40046788638
            else
              21300391552

private def new36r16Td (i : Nat) : Nat :=
  if i < 18 then
    if i < 9 then
      if i < 4 then
        if i < 2 then
          if i < 1 then
            3
          else
            4
        else
          if i < 3 then
            5
          else
            6
      else
        if i < 6 then
          if i < 5 then
            7
          else
            8
        else
          if i < 7 then
            9
          else
            if i < 8 then
              10
            else
              11
    else
      if i < 13 then
        if i < 11 then
          if i < 10 then
            12
          else
            13
        else
          if i < 12 then
            14
          else
            15
      else
        if i < 15 then
          if i < 14 then
            16
          else
            17
        else
          if i < 16 then
            18
          else
            if i < 17 then
              19
            else
              20
  else
    if i < 27 then
      if i < 22 then
        if i < 20 then
          if i < 19 then
            21
          else
            22
        else
          if i < 21 then
            23
          else
            24
      else
        if i < 24 then
          if i < 23 then
            25
          else
            26
        else
          if i < 25 then
            27
          else
            if i < 26 then
              28
            else
              29
    else
      if i < 31 then
        if i < 29 then
          if i < 28 then
            30
          else
            31
        else
          if i < 30 then
            32
          else
            34
      else
        if i < 33 then
          if i < 32 then
            37
          else
            39
        else
          if i < 34 then
            40
          else
            if i < 35 then
              41
            else
              46

private def new36r16Adj (u v : Fin 36) : Bool :=
  Nat.testBit (new36r16Mask u.val) v.val

private theorem new36r16_symm : ∀ u v : Fin 36, new36r16Adj u v = new36r16Adj v u := by
  decide

private theorem new36r16_loopless : ∀ v : Fin 36, new36r16Adj v v = false := by
  decide

def new36r16Graph : SimpleGraphFin 36 where
  adj := new36r16Adj
  symm := new36r16_symm
  loopless := new36r16_loopless

theorem new36r16_isRegular : IsRegular new36r16Graph 16 := by
  unfold IsRegular
  decide

theorem new36r16_numEdges : numEdges new36r16Graph = 288 := by
  decide

theorem new36r16_triangleDegree_eq : ∀ v : Fin 36, triangleDegree new36r16Graph v = new36r16Td v.val := by
  decide

private theorem new36r16Td_inj : ∀ u v : Fin 36, new36r16Td u.val = new36r16Td v.val → u = v := by
  decide

theorem new36r16_isK3Irregular : IsK3Irregular new36r16Graph := by
  intro u v huv
  rw [new36r16_triangleDegree_eq u, new36r16_triangleDegree_eq v] at huv
  exact new36r16Td_inj u v huv

private theorem sum_new36r16Td : sumList (fun v : Fin 36 => new36r16Td v.val) (List.finRange 36) = 762 := by
  decide

theorem new36r16_numTriangles : numTriangles new36r16Graph = 254 := by
  have h1 := sum_triangleDegree_eq_three_mul_triangles new36r16Graph
  have h2 : sumList (triangleDegree new36r16Graph) (List.finRange 36) =
      sumList (fun v : Fin 36 => new36r16Td v.val) (List.finRange 36) :=
    sumList_congr new36r16_triangleDegree_eq
  rw [h2, sum_new36r16Td] at h1
  omega

theorem new36r16_strict_deficit : numTriangles new36r16Graph + 34 = numEdges new36r16Graph := by
  rw [new36r16_numTriangles, new36r16_numEdges]

private theorem new36r16_dist_le_two_from_zero :
    ∀ v : Fin 36,
      v.val = 0 ∨
      new36r16Graph.adj ⟨0, by decide⟩ v = true ∨
      (∃ p : Fin 36, new36r16Graph.adj ⟨0, by decide⟩ p = true ∧ new36r16Graph.adj p v = true) := by
  decide

theorem new36r16_isConnected : IsConnected new36r16Graph := by
  have hreach0 : ∀ v : Fin 36, Reachable new36r16Graph ⟨0, by decide⟩ v := by
    intro v
    rcases new36r16_dist_le_two_from_zero v with h0 | h1 | ⟨p, hp0, hpv⟩
    · have hv : v = ⟨0, by decide⟩ := Fin.ext h0
      subst hv
      exact Reachable.refl _
    · exact Reachable.step (Reachable.refl _) h1
    · exact Reachable.step (Reachable.step (Reachable.refl _) hp0) hpv
  intro u v
  exact Reachable.trans (Reachable.symm (hreach0 u)) (hreach0 v)

/-- Combined Master Theorem certifying both `opt24r9Graph` (`T = 92` exact optimum)
and `new36r16Graph` (`|E| = 288, T = 254`). -/
theorem all_records_verified :
    (IsRegular opt24r9Graph 9 ∧
     IsK3Irregular opt24r9Graph ∧
     IsConnected opt24r9Graph ∧
     numEdges opt24r9Graph = 108 ∧
     numTriangles opt24r9Graph = 92 ∧
     (∀ H : SimpleGraphFin 24, IsK3Irregular H → numTriangles H ≥ 92)) ∧
    (IsRegular new36r16Graph 16 ∧
     IsK3Irregular new36r16Graph ∧
     IsConnected new36r16Graph ∧
     numEdges new36r16Graph = 288 ∧
     numTriangles new36r16Graph = 254 ∧
     numTriangles new36r16Graph < numEdges new36r16Graph) :=
  ⟨opt24r9_exact_minimum,
   ⟨new36r16_isRegular,
    new36r16_isK3Irregular,
    new36r16_isConnected,
    new36r16_numEdges,
    new36r16_numTriangles,
    by rw [new36r16_numTriangles, new36r16_numEdges]; omega⟩⟩

#print axioms new36r16_numTriangles
#print axioms new36r16_isK3Irregular
#print axioms new36r16_isConnected
#print axioms all_records_verified

end AllRecords
