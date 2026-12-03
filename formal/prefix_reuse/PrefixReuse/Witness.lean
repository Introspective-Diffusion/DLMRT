import PrefixReuse.Counter

/-!
# Theorem 6: non-vacuity

A concrete engine (block 4, the prefix-dependent pass `Fc`, a denoiser whose tokens read the arena and whose rounds
leave values no pass writes), one request from an empty provenance, then follow-up requests on the state it leaves.
The hypotheses of theorems 1 and 2 hold there (by theorem 3), the rule reuses a positive number of positions, and
the theorems are instantiated on exactly these states. The invariant is not trivially true: relabelling the last
canvas as a commit breaks it.
-/

namespace PrefixReuse

/-- Canvas tokens depend on the arena just below the canvas and on the ordinal; the rounds leave `1000 + p`. -/
def D6 : Denoise Nat := fun A o k => ([(if o = 0 then 0 else A (o - 1)) % 10 + k, 2, 3, 4], fun p => 1000 + p)

theorem D6_local : DLocal D6 := by
  intro A A' o k h
  simp only [D6]
  split
  · rfl
  · rw [h (o - 1) (by omega)]

theorem D6_len : ∀ A o k, (D6 A o k).1.length = 4 := fun _ _ _ => rfl

def ids6 : List Nat := [1, 2, 3, 4, 5, 6]

/-- Request 1 (any mode: nothing to reuse yet): two canvases, the first committed. -/
def out1 : Outcome Nat := serve Fc Fc D6 never 4 2 .exact [] zero ids6

theorem out1_after : out1.after =
    [⟨0, [1, 2, 3, 4], .prefill⟩, ⟨4, [5, 6], .prefill⟩, ⟨6, [2, 2, 3, 4], .commit⟩, ⟨10, [8, 2, 3, 4], .canvas⟩] := by
  decide

theorem inv1 : Inv Fc Fc 4 out1.after out1.arena :=
  serve_inv Fc_local Fc_local (by decide) D6_len never 2 (inv_nil Fc Fc 4 zero) .exact ids6

/-- A longer prompt, a multi-turn continuation through the committed canvas. -/
def idsLonger : List Nat := ids6 ++ [7, 8, 9]
def idsTurn : List Nat := ids6 ++ out1.canvases.head!.1 ++ [9]

/-- **Theorem 6 (non-vacuity).** Exact reuse of the same prompt reuses all of it (the partial last chunk included);
of a longer prompt, its whole chunks; extended reuse of a continuation also reuses the committed canvas (past the
prompt); never the last canvas. -/
theorem nonvacuous_reuse :
    reusable 4 out1.after ids6 .exact = 6 ∧
    reusable 4 out1.after idsLonger .exact = 4 ∧
    reusable 4 out1.after idsTurn .exact = 4 ∧
    reusable 4 out1.after idsTurn .extended = 10 ∧
    reusable 4 out1.after (idsTurn ++ out1.canvases[1]!.1) .extended = 10 ∧
    passes out1.after 10 = [(0, 4), (4, 2), (6, 4)] := by
  decide

/-- Theorem 1 instantiated on the same prompt again: the request reuses 6 > 0 positions and is bitwise a fresh one. -/
theorem w_exact_same :
    (serve Fc Fc D6 never 4 2 .exact out1.after out1.arena ids6).reused = 6 ∧
    (serve Fc Fc D6 never 4 2 .exact out1.after out1.arena ids6).canvases.map Prod.fst = [[2, 2, 3, 4], [8, 2, 3, 4]] ∧
    (serve Fc Fc D6 never 4 2 .exact out1.after out1.arena ids6).canvases =
      (serve Fc Fc D6 never 4 2 .off [] zero ids6).canvases ∧
    (serve Fc Fc D6 never 4 2 .exact out1.after out1.arena ids6).after =
      (serve Fc Fc D6 never 4 2 .off [] zero ids6).after :=
  ⟨by decide, by decide, (exact_reuse_bitwise Fc_local Fc_local D6_local never 2 (by decide) inv1 ids6 zero).2.1,
    (exact_reuse_bitwise Fc_local Fc_local D6_local never 2 (by decide) inv1 ids6 zero).2.2.2⟩

/-- Theorem 1 instantiated on a longer prompt: 4 > 0 positions reused. -/
theorem w_exact_longer :
    (serve Fc Fc D6 never 4 2 .exact out1.after out1.arena idsLonger).reused = 4 ∧
    (serve Fc Fc D6 never 4 2 .exact out1.after out1.arena idsLonger).canvases =
      (serve Fc Fc D6 never 4 2 .off [] zero idsLonger).canvases :=
  ⟨by decide, (exact_reuse_bitwise Fc_local Fc_local D6_local never 2 (by decide) inv1 idsLonger zero).2.1⟩

/-- Theorem 2 instantiated on the continuation: 10 positions reused (the prompt and the committed canvas), equal to
the reference schedule `[(0, 4), (4, 2), (6, 4), (10, 1)]`. -/
theorem w_extended_turn :
    (serve Fc Fc D6 never 4 2 .extended out1.after out1.arena idsTurn).reused = 10 ∧
    passes out1.after 10 ++ (serve Fc Fc D6 never 4 2 .extended out1.after out1.arena idsTurn).chunks =
      [(0, 4), (4, 2), (6, 4), (10, 1)] ∧
    (serve Fc Fc D6 never 4 2 .extended out1.after out1.arena idsTurn).canvases =
      (serveRef Fc Fc D6 never 4 2 [(0, 4), (4, 2), (6, 4), (10, 1)] [] zero idsTurn).canvases := by
  refine ⟨by decide, by decide, ?_⟩
  have h := (extended_reuse_refines Fc_local D6_local never 2 (by decide) rfl inv1 idsTurn zero).2.2.1
  have hs : passes out1.after (serve Fc Fc D6 never 4 2 .extended out1.after out1.arena idsTurn).reused ++
      (serve Fc Fc D6 never 4 2 .extended out1.after out1.arena idsTurn).chunks = [(0, 4), (4, 2), (6, 4), (10, 1)] := by
    decide
  rw [hs] at h
  exact h

/-- The extended reference differs from a fresh request here (so theorem 2 is not theorem 1 in disguise): the
continuation's canvases differ under the grid schedule. -/
theorem w_extended_not_fresh :
    (serve Fc Fc D6 never 4 2 .extended out1.after out1.arena idsTurn).arena 10 ≠
      (serve Fc Fc D6 never 4 2 .off [] zero idsTurn).arena 10 := by
  decide

/-- The invariant has teeth: marking the last canvas as a commit makes it false on the state request 1 leaves. -/
theorem w_inv_not_trivial :
    ¬ Inv Fc Fc 4 (out1.after.dropLast ++ [⟨10, [8, 2, 3, 4], .commit⟩]) out1.arena := by
  intro h
  have := (h.2 ⟨10, [8, 2, 3, 4], .commit⟩ (by decide)).2 rfl 10 (by decide) (by decide)
  revert this
  decide

/-! ## Extended reuse needs the carry graph's commit to be the prefill pass -/

/-- A commit pass that differs from the prefill pass. -/
def Gc : PassFn Nat := fun A o x p => Fc A o x p + 100

theorem Gc_local : Local Gc := by
  intro A A' o x p h
  simp only [Gc]
  rw [Fc_local A A' o x p h]

def out1G : Outcome Nat := serve Fc Gc D6 never 4 2 .exact [] zero ids6
def idsTurnG : List Nat := ids6 ++ out1G.canvases.head!.1 ++ [9]

/-- **`G = F` is needed for extended reuse.** If the carry graph's commit computed `Gc ≠ Fc`, the state request 1
leaves still satisfies the invariant and extended reuse still takes the committed canvas, but the K/V it keeps there
is not what the reference request (which prefills that canvas's tokens with `Fc`) computes, from any arena. Exact
reuse never takes a commit and does not need `G = F` (theorem 1 has no such hypothesis). -/
theorem carry_commit_needed :
    Inv Fc Gc 4 out1G.after out1G.arena ∧
    (serve Fc Gc D6 never 4 2 .extended out1G.after out1G.arena idsTurnG).reused = 10 ∧
    passes out1G.after 10 = [(0, 4), (4, 2), (6, 4)] ∧
    ∀ A0 : Arena Nat, prefill Fc 4 idsTurnG out1G.arena (chunks 4 10 idsTurnG.length) 6 ≠
      prefill Fc 4 idsTurnG A0 ([(0, 4), (4, 2), (6, 4)] ++ chunks 4 10 idsTurnG.length) 6 := by
  refine ⟨serve_inv Fc_local Gc_local (by decide) D6_len never 2 (inv_nil Fc Gc 4 zero) .exact ids6,
    by decide, by decide, ?_⟩
  intro A0
  have h1 : prefill Fc 4 idsTurnG out1G.arena (chunks 4 10 idsTurnG.length) 6 = 115 := by decide
  have h2 : prefill Fc 4 idsTurnG A0 ([(0, 4), (4, 2), (6, 4)] ++ chunks 4 10 idsTurnG.length) 6 = 15 := rfl
  rw [h1, h2]; decide

end PrefixReuse
