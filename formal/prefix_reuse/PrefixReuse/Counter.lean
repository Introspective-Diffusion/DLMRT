import PrefixReuse.Reuse

/-!
# Theorems 4 and 5: what the rule must not admit

`reusableV canvasOk partialOk` is `reusable` with one relaxation each (`reusableV false false = reusable`):
* `canvasOk`: also admit a whole `canvas` segment, as `extended` admits a whole `commit`;
* `partialOk`: in `exact` mode, admit an on-grid prefill chunk even when it is partial and the new prompt goes on.

Both counterexamples start from an arena state reached by a real request through `serve` (so the provenance
invariant holds, by theorem 3) and are stated on the K/V, for every reference schedule where that applies.
-/

namespace PrefixReuse

/-- `admits` with the two relaxations. -/
def admitsV (canvasOk partialOk : Bool) (block : Nat) (mode : Mode) (ids : List Nat) (reused : Nat)
    (s : Segment) : Bool :=
  if s.start != reused || s.end > ids.length || slice ids s.start s.end != s.tokens then false
  else
    let whole := s.tokens.length == block
    if s.kind == .prefill then
      !(mode == .exact && (s.start % block != 0 || !(whole || s.end == ids.length || partialOk)))
    else if canvasOk && s.kind == .canvas then !(mode == .exact || !whole)
    else !(s.kind != .commit || mode == .exact || !whole)

def reusableVLoop (canvasOk partialOk : Bool) (block : Nat) (mode : Mode) (ids : List Nat) :
    Nat → List Segment → Nat
  | reused, [] => reused
  | reused, s :: ss =>
    if admitsV canvasOk partialOk block mode ids reused s then reusableVLoop canvasOk partialOk block mode ids s.end ss
    else reused

def reusableV (canvasOk partialOk : Bool) (block : Nat) (segs : List Segment) (ids : List Nat) (mode : Mode) : Nat :=
  match mode with
  | .off => 0
  | _ => reusableVLoop canvasOk partialOk block mode ids 0 segs

theorem admitsV_ff : admitsV false false = admits := by
  funext block mode ids r s
  simp only [admitsV, admits, Bool.or_false, Bool.false_and, Bool.false_eq_true, ite_false]

theorem reusableV_ff : reusableV false false = reusable := by
  funext block segs ids mode
  have : ∀ r, reusableVLoop false false block mode ids r segs = reusableLoop block mode ids r segs := by
    induction segs with
    | nil => intro r; rfl
    | cons s ss ih => intro r; simp only [reusableVLoop, reusableLoop, admitsV_ff, ih]
  cases mode <;> simp [reusableV, reusable, this]

/-- `serve` with the relaxed rule. -/
def serveV {V : Type} (canvasOk partialOk : Bool) (F G : PassFn V) (D : Denoise V) (stop : List (List Nat) → Bool)
    (block fuel : Nat) (mode : Mode) (segs : List Segment) (A : Arena V) (ids : List Nat) : Outcome V :=
  let reused := reusableV canvasOk partialOk block segs ids mode
  runRequest F G D stop block fuel (kept segs reused) A ids reused (chunks block reused ids.length)

/-! ## A concrete causal pass -/

/-- Row `p` of a pass at `o`: 1 + its padded token + the value just below the pass (so it depends on the whole
prefix through the chain of passes). Never 0. -/
def Fc : PassFn Nat := fun A o x p => 1 + x.getD (p - o) 0 + (if o = 0 then 0 else A (o - 1))

theorem Fc_local : Local Fc := by
  intro A A' o x p h
  simp only [Fc]
  split
  · rfl
  · rw [h (o - 1) (by omega)]

theorem Fc_pos (A : Arena Nat) (o : Nat) (x : List Nat) (p : Nat) : 1 ≤ Fc A o x p := by
  simp only [Fc]; omega

def zero : Arena Nat := fun _ => 0
def never : List (List Nat) → Bool := fun _ => false

/-! ## Theorem 4: canvas K/V is not reusable -/

/-- Canvas tokens read the arena below the canvas; the rounds leave 0, a value no causal pass of `Fc` writes. -/
def D4 : Denoise Nat := fun A o _ => ([(if o = 0 then 0 else A (o - 1)) % 10 + 7, 8], fun _ => 0)

theorem D4_local : DLocal D4 := by
  intro A A' o k h
  simp only [D4]
  split
  · rfl
  · rw [h (o - 1) (by omega)]

/-- Request A: prompt `[5]`, one canvas (never committed), block 2. -/
def outA : Outcome Nat := serve Fc Fc D4 never 2 1 .extended [] zero [5]
/-- Request B continues A: its prompt is A's prompt and A's (last) canvas. -/
def idsB : List Nat := [5] ++ outA.canvases.head!.1

theorem outA_after : outA.after = [⟨0, [5], .prefill⟩, ⟨1, [13, 8], .canvas⟩] := by decide

theorem invA : Inv Fc Fc 2 outA.after outA.arena :=
  serve_inv (block := 2) Fc_local Fc_local (by decide) (fun _ _ _ => rfl) never 1 (inv_nil Fc Fc 2 zero) .extended [5]

/-- **Theorem 4 (canvas K/V is not reusable).** From the state request A leaves (which satisfies the invariant),
the real rule reuses only A's prompt for B, but a rule that admitted A's canvas segment would reuse all of B; the
K/V it leaves at position 1 differs from what *every* prefill schedule of B produces from *any* arena (so
theorems 1 and 2 fail for it), and B's first canvas comes out different from a fresh request's. -/
theorem canvas_not_reusable :
    Inv Fc Fc 2 outA.after outA.arena ∧
    reusable 2 outA.after idsB .extended = 1 ∧
    reusableV true false 2 outA.after idsB .extended = 3 ∧
    (∀ (sched : List (Nat × Nat)) (A0 : Arena Nat), ChunksTile 2 0 idsB.length sched →
      prefill Fc 2 idsB outA.arena (chunks 2 3 idsB.length) 1 ≠ prefill Fc 2 idsB A0 sched 1) ∧
    (serveV true false Fc Fc D4 never 2 1 .extended outA.after outA.arena idsB).canvases.map Prod.fst ≠
      (serve Fc Fc D4 never 2 1 .off [] zero idsB).canvases.map Prod.fst := by
  refine ⟨invA, by decide, by decide, ?_, by decide⟩
  intro sched A0 hs
  have h0 : prefill Fc 2 idsB outA.arena (chunks 2 3 idsB.length) 1 = 0 := by decide
  obtain ⟨A', o, x, hw⟩ := prefill_written (F := Fc) (ids := idsB) A0 hs 1 (by decide) (by decide)
  rw [h0, hw]
  have := Fc_pos A' o x 1
  omega

/-! ## Theorem 5: a partial chunk is not an exact-reuse pass for a longer prompt -/

/-- A pass whose every row depends on the whole padded input (as the MoE's token groups and the kernels' tiling
make the real one do). -/
def F5 : PassFn Nat := fun A o x _ => 1 + x.sum + (if o = 0 then 0 else A (o - 1))

theorem F5_local : Local F5 := by
  intro A A' o x p h
  simp only [F5]
  split
  · rfl
  · rw [h (o - 1) (by omega)]

def D5 : Denoise Nat := fun _ _ _ => ([1, 1], fun _ => 0)

/-- Request A: prompt `[3]` (one partial chunk), block 2. -/
def outA5 : Outcome Nat := serve F5 F5 D5 never 2 1 .exact [] zero [3]
/-- Request B: a longer prompt starting with A's. -/
def idsB5 : List Nat := [3, 4, 9]

theorem invA5 : Inv F5 F5 2 outA5.after outA5.arena :=
  serve_inv (block := 2) F5_local F5_local (by decide) (fun _ _ _ => rfl) never 1 (inv_nil F5 F5 2 zero) .exact [3]

/-- **Theorem 5 (counterexample).** Admitting A's partial chunk for the longer prompt B in `exact` mode (`partialOk`)
reuses position 0, whose K/V came from the pass over `[3, 0]`; a fresh B runs the pass over `[3, 4]` there, from any
arena, and gets a different value. The real rule reuses nothing here (`extended` would reuse the chunk and equal the
reference `[(0, 1), (1, 2)]` by theorem 2, not a fresh request). -/
theorem partial_chunk_exact_counterexample :
    Inv F5 F5 2 outA5.after outA5.arena ∧
    outA5.after.head? = some ⟨0, [3], .prefill⟩ ∧
    reusable 2 outA5.after idsB5 .exact = 0 ∧
    reusableV false true 2 outA5.after idsB5 .exact = 1 ∧
    reusable 2 outA5.after idsB5 .extended = 1 ∧
    ∀ A0 : Arena Nat, prefill F5 2 idsB5 outA5.arena (chunks 2 1 idsB5.length) 0 ≠
      prefill F5 2 idsB5 A0 (chunks 2 0 idsB5.length) 0 := by
  refine ⟨invA5, by decide, by decide, by decide, by decide, ?_⟩
  intro A0
  have h1 : prefill F5 2 idsB5 outA5.arena (chunks 2 1 idsB5.length) 0 = 4 := by decide
  have h2 : prefill F5 2 idsB5 A0 (chunks 2 0 idsB5.length) 0 = 8 := rfl
  rw [h1, h2]; decide

/-! ### The rule's condition is exactly what makes the passes equal -/

section characterization
variable {block : Nat}

theorem chunks_mem (hb : 0 < block) : ∀ (j pos n : Nat), pos + j * block < n →
    (pos + j * block, min block (n - (pos + j * block))) ∈ chunks block pos n
  | 0, pos, n, h => by
    rw [chunks_cons hb (by simpa using h)]
    simp
  | j + 1, pos, n, h => by
    rw [chunks_cons hb (by rw [Nat.succ_mul] at h; omega)]
    apply List.mem_cons_of_mem
    have := chunks_mem hb j (pos + block) n (by rw [Nat.succ_mul] at h; omega)
    rwa [show pos + block + j * block = pos + (j + 1) * block by rw [Nat.succ_mul]; omega] at this

/-- A fresh request's chunk at grid offset `o < n` is `(o, min 256 (n - o))`. -/
theorem fresh_chunk_at (hb : 0 < block) {o n : Nat} (hmod : o % block = 0) (h : o < n) :
    (o, min block (n - o)) ∈ chunks block 0 n := by
  have ho : o = 0 + (o / block) * block := by
    have := Nat.mod_add_div o block; rw [hmod] at this; rw [Nat.mul_comm]; omega
  have := chunks_mem hb (o / block) 0 n (by omega)
  rwa [← ho] at this

/-- A prefill chunk `(o, r)` at a grid offset is the fresh request's chunk there (same offset and rows) iff it is
whole or ends where the new prompt ends: the rule's condition. -/
theorem same_chunk_iff {o r n : Nat} (h0 : 0 < r) (hr : r ≤ block) (hon : o + r ≤ n) :
    min block (n - o) = r ↔ (r = block ∨ o + r = n) := by
  constructor
  · intro h; rw [Nat.min_def] at h; split at h <;> omega
  · intro h; rw [Nat.min_def]; split <;> omega

theorem slice_split {ids : List Nat} {o r m : Nat} (h : r ≤ m) :
    slice ids o (o + m) = slice ids o (o + r) ++ slice ids (o + r) (o + m) := by
  simp only [slice, Nat.add_sub_cancel_left]
  rw [show o + m - (o + r) = m - r by omega]
  conv => lhs; rw [show m = r + (m - r) by omega]
  rw [List.take_add, List.drop_drop]

/-- The two passes' padded inputs are equal iff the new prompt's tokens after the chunk, up to the fresh chunk's
end, are all the padding token 0. -/
theorem pad_slice_eq_iff {ids : List Nat} {o r m : Nat} (hrm : r ≤ m) (hm : m ≤ block)
    (hn : o + m ≤ ids.length) :
    pad block (slice ids o (o + r)) = pad block (slice ids o (o + m)) ↔
      slice ids (o + r) (o + m) = List.replicate (m - r) 0 := by
  rw [slice_split (o := o) hrm]
  have hx : (slice ids o (o + r)).length = r := by rw [slice_length (by omega) (by omega)]; omega
  have hy : (slice ids (o + r) (o + m)).length = m - r := by rw [slice_length (by omega) (by omega)]; omega
  simp only [pad, List.length_append, hx, hy, List.append_assoc, List.append_cancel_left_eq]
  rw [show block - r = (m - r) + (block - (r + (m - r))) by omega, ← List.replicate_append_replicate,
    List.append_cancel_right_eq, eq_comm]

/-- **Theorem 5 (characterization).** For a reused prefill chunk `(o, r)` on the grid whose tokens are the new
prompt's: if the rule's condition holds (whole, or ends where the prompt ends) the fresh request runs the same pass
there (same rows, same padded input); otherwise the passes coincide only if the prompt's next
`min(256, n - o) - r ≥ 1` tokens are all the padding token 0. -/
theorem rule_condition_exact {ids : List Nat} {o r : Nat} (h0 : 0 < r) (hr : r ≤ block)
    (hon : o + r ≤ ids.length) :
    ((r = block ∨ o + r = ids.length) →
      min block (ids.length - o) = r ∧
      pad block (slice ids o (o + r)) = pad block (slice ids o (o + min block (ids.length - o)))) ∧
    (¬ (r = block ∨ o + r = ids.length) →
      r < min block (ids.length - o) ∧
      (pad block (slice ids o (o + r)) = pad block (slice ids o (o + min block (ids.length - o))) ↔
        slice ids (o + r) (o + min block (ids.length - o)) =
          List.replicate (min block (ids.length - o) - r) 0)) := by
  constructor
  · intro hc
    have hm := (same_chunk_iff h0 hr hon).mpr hc
    exact ⟨hm, by rw [hm]⟩
  · intro hc
    have hne : min block (ids.length - o) ≠ r := fun h => hc ((same_chunk_iff h0 hr hon).mp h)
    have hle : r ≤ min block (ids.length - o) := by rw [Nat.min_def]; split <;> omega
    refine ⟨by omega, pad_slice_eq_iff hle (Nat.min_le_left _ _) ?_⟩
    rw [Nat.min_def]; split <;> omega

/-- A pass's values are determined by its padded input, and nothing weaker: two inputs give equal rows for every
pass function satisfying assumption P iff they are equal. -/
theorem pass_values_iff (x x' : List Nat) :
    (∀ (V : Type) (F : PassFn V), Local F → ∀ (A : Arena V) (o p : Nat), F A o x p = F A o x' p) ↔ x = x' := by
  constructor
  · intro h
    exact h (List Nat) (fun _ _ x _ => x) (fun _ _ _ _ _ _ => rfl) (fun _ => []) 0 0
  · intro h; subst h; intros; rfl

end characterization

end PrefixReuse
