/-!
# The rules of `dlmrt/models/diffusion_gemma/prefix.py`, transcribed

Tokens are `Nat` (token id 0 is the zero padding of a prefill chunk, as `GemmaEngine._prefill`'s
`self.canvas.zero_()`). `block` is `GemmaEngine.block` (256 for DiffusionGemma); it is a parameter so
that the concrete witnesses can use small blocks.

| prefix.py                    | here                          |
|------------------------------|-------------------------------|
| `MODES`, `KINDS`             | `Mode`, `Kind`                |
| `Segment`, `Segment.end`     | `Segment`, `Segment.end`      |
| `ids[a:b]`                   | `slice ids a b`               |
| `check_chunks`               | `checkChunks` (`true` = returns, `false` = raises) |
| `Arena.reusable`             | `reusablePy` (loop with `break`), `reusable` (recursive); `reusablePy_eq` |
| `Arena.kept` / its assertion | `kept` / `keptOk`             |
| `Arena.passes`               | `passes`                      |
| `Arena.chunks`               | `chunks`                      |
| `Arena.record` / its checks  | `recordSegs` / `recordOk`     |
-/

namespace PrefixReuse

inductive Kind where
  | prefill | commit | canvas
  deriving DecidableEq, Repr, Inhabited

inductive Mode where
  | off | exact | extended
  deriving DecidableEq, Repr, Inhabited

structure Segment where
  start : Nat
  tokens : List Nat
  kind : Kind
  deriving DecidableEq, Repr, Inhabited

def Segment.end (s : Segment) : Nat := s.start + s.tokens.length

/-- Python's `ids[a:b]` for nonnegative `a`, `b` (clamped like Python's slicing). -/
def slice (ids : List Nat) (a b : Nat) : List Nat := (ids.drop a).take (b - a)

/-! ## `check_chunks` -/

def checkChunksAux (block : Nat) : Nat → List (Nat × Nat) → Option Nat
  | pos, [] => some pos
  | pos, (offset, rows) :: cs =>
    if offset != pos || !(1 ≤ rows && rows ≤ block) then none else checkChunksAux block (pos + rows) cs

/-- `check_chunks(chunks, n, block)` returns (`true`) or raises (`false`). -/
def checkChunks (block n : Nat) (cs : List (Nat × Nat)) : Bool := checkChunksAux block 0 cs == some n

/-! ## `Arena.reusable` -/

/-- One iteration of `reusable`'s loop: `true` iff it does not `break` on segment `s`. -/
def admits (block : Nat) (mode : Mode) (ids : List Nat) (reused : Nat) (s : Segment) : Bool :=
  if s.start != reused || s.end > ids.length || slice ids s.start s.end != s.tokens then false
  else
    let whole := s.tokens.length == block
    if s.kind == .prefill then
      !(mode == .exact && (s.start % block != 0 || !(whole || s.end == ids.length)))
    else
      !(s.kind != .commit || mode == .exact || !whole)

def reusableLoop (block : Nat) (mode : Mode) (ids : List Nat) : Nat → List Segment → Nat
  | reused, [] => reused
  | reused, s :: ss => if admits block mode ids reused s then reusableLoop block mode ids s.end ss else reused

/-- `Arena.reusable(ids, mode)` on an arena whose `segments` are `segs`. -/
def reusable (block : Nat) (segs : List Segment) (ids : List Nat) (mode : Mode) : Nat :=
  match mode with
  | .off => 0
  | _ => reusableLoop block mode ids 0 segs

/-- `Arena.reusable` as written in prefix.py: a `for` loop with `break`. -/
def reusablePy (block : Nat) (segments : List Segment) (ids : List Nat) (mode : Mode) : Nat :=
  if mode == .off then 0 else Id.run do
    let mut reused := 0
    for s in segments do
      if s.start != reused || s.end > ids.length || slice ids s.start s.end != s.tokens then
        break
      let whole := s.tokens.length == block
      if s.kind == .prefill then
        if mode == .exact && (s.start % block != 0 || !(whole || s.end == ids.length)) then
          break
      else if s.kind != .commit || mode == .exact || !whole then
        break
      reused := s.end
    return reused

/-! ## `kept`, `passes`, `chunks`, `record` -/

/-- `Arena.kept(reused)`: the segments ending by `reused`. -/
def kept (segs : List Segment) (reused : Nat) : List Segment := segs.filter (fun s => decide (s.end ≤ reused))

/-- `kept`'s assertion: the kept segments' lengths sum to `reused`. -/
def keptOk (segs : List Segment) (reused : Nat) : Bool :=
  ((kept segs reused).map (fun s => s.tokens.length)).sum == reused

/-- A segment's pass as a prefill chunk `(offset, rows)`. -/
def Segment.pass (s : Segment) : Nat × Nat := (s.start, s.tokens.length)

/-- `Arena.passes(reused)`. -/
def passes (segs : List Segment) (reused : Nat) : List (Nat × Nat) := (kept segs reused).map Segment.pass

def chunksAux (block n : Nat) : Nat → Nat → List (Nat × Nat)
  | 0, _ => []
  | fuel + 1, offset =>
    if offset < n then (offset, min block (n - offset)) :: chunksAux block n fuel (offset + block) else []

/-- `Arena.chunks(reused, n)` = `[(offset, min(block, n - offset)) for offset in range(reused, n, block)]`
(`range` has at most `n - reused` elements for `block ≥ 1`). -/
def chunks (block reused n : Nat) : List (Nat × Nat) := chunksAux block n (n - reused) reused

/-- The prefill segments `record` appends: `Segment(offset, ids[offset:offset + rows], "prefill")`. -/
def chunkSegs (ids : List Nat) (cs : List (Nat × Nat)) : List Segment :=
  cs.map (fun c => ⟨c.1, slice ids c.1 (c.1 + c.2), .prefill⟩)

/-- The canvas segments `record` appends: canvas k at `n + 256 k`, `commit` unless it is the last. -/
def canvasSegs (block : Nat) : Nat → List (List Nat) → List Segment
  | _, [] => []
  | o, [t] => [⟨o, t, .canvas⟩]
  | o, t :: u :: us => ⟨o, t, .commit⟩ :: canvasSegs block (o + block) (u :: us)

/-- `Arena.record(kept, ids, chunks, canvases)`'s new `segments`. -/
def recordSegs (block : Nat) (keptSegs : List Segment) (ids : List Nat) (cs : List (Nat × Nat))
    (canvases : List (List Nat)) : List Segment :=
  keptSegs ++ chunkSegs ids cs ++ canvasSegs block ids.length canvases

def tilesFrom : Nat → List Segment → Bool
  | _, [] => true
  | pos, s :: ss => s.start == pos && tilesFrom s.end ss

/-- `record`'s checks: every canvas has `block` tokens; the segments cover `[0, end)` in order. -/
def recordOk (block : Nat) (segs : List Segment) (canvases : List (List Nat)) : Bool :=
  canvases.all (fun t => t.length == block) && tilesFrom 0 segs

/-! ## The rule's conditions as propositions -/

def KindOk (block : Nat) (mode : Mode) (ids : List Nat) (s : Segment) : Prop :=
  match mode with
  | .off => False
  | .exact => s.kind = .prefill ∧ s.start % block = 0 ∧ (s.tokens.length = block ∨ s.end = ids.length)
  | .extended => s.kind = .prefill ∨ (s.kind = .commit ∧ s.tokens.length = block)

/-- Segment `s` may be reused right after `pos` reused positions. -/
def Qualifies (block : Nat) (mode : Mode) (ids : List Nat) (pos : Nat) (s : Segment) : Prop :=
  s.start = pos ∧ s.end ≤ ids.length ∧ slice ids s.start s.end = s.tokens ∧ KindOk block mode ids s

def endFrom : Nat → List Segment → Nat
  | pos, [] => pos
  | _, s :: ss => endFrom s.end ss

/-- A list of segments each of which qualifies after the ones before it, from `pos`. -/
def QualChain (block : Nat) (mode : Mode) (ids : List Nat) : Nat → List Segment → Prop
  | _, [] => True
  | pos, s :: ss => Qualifies block mode ids pos s ∧ QualChain block mode ids s.end ss

theorem admits_iff {block : Nat} {mode : Mode} {ids : List Nat} {pos : Nat} {s : Segment} (hm : mode ≠ .off) :
    admits block mode ids pos s = true ↔ Qualifies block mode ids pos s := by
  obtain ⟨start, tokens, kind⟩ := s
  unfold admits Qualifies KindOk
  cases mode <;> cases kind <;> simp_all [Segment.end, and_assoc]

theorem reusableLoop_spec (block : Nat) (mode : Mode) (ids : List Nat) (hm : mode ≠ .off) :
    ∀ (segs : List Segment) (pos : Nat), ∃ pre rest, segs = pre ++ rest ∧ QualChain block mode ids pos pre ∧
      reusableLoop block mode ids pos segs = endFrom pos pre ∧
      (∀ s rest', rest = s :: rest' → ¬ Qualifies block mode ids (endFrom pos pre) s) := by
  intro segs
  induction segs with
  | nil => intro pos; exact ⟨[], [], rfl, trivial, rfl, by simp⟩
  | cons s ss ih =>
    intro pos
    by_cases h : admits block mode ids pos s = true
    · obtain ⟨pre, rest, h1, h2, h3, h4⟩ := ih s.end
      refine ⟨s :: pre, rest, by simp [h1], ⟨(admits_iff hm).mp h, h2⟩, ?_, h4⟩
      simp [reusableLoop, h, h3, endFrom]
    · refine ⟨[], s :: ss, rfl, trivial, by simp [reusableLoop, h, endFrom], ?_⟩
      intro s' rest' he
      simp only [List.cons.injEq] at he
      rw [← he.1]
      exact fun hq => h ((admits_iff hm).mpr hq)

theorem reusableLoop_maximal (block : Nat) (mode : Mode) (ids : List Nat) (hm : mode ≠ .off) :
    ∀ (segs : List Segment) (pos : Nat) (pre rest pre' rest' : List Segment),
      segs = pre ++ rest → QualChain block mode ids pos pre → reusableLoop block mode ids pos segs = endFrom pos pre →
      (∀ s r, rest = s :: r → ¬ Qualifies block mode ids (endFrom pos pre) s) →
      segs = pre' ++ rest' → QualChain block mode ids pos pre' → pre' <+: pre := by
  intro segs
  induction segs with
  | nil =>
    intro pos pre rest pre' rest' h1 _ _ _ h5 _
    have : pre' = [] := (List.append_eq_nil_iff.mp h5.symm).1
    simp [this]
  | cons s ss ih =>
    intro pos pre rest pre' rest' h1 h2 h3 h4 h5 h6
    cases pre' with
    | nil => exact List.nil_prefix
    | cons s' p' =>
      simp only [List.cons_append, List.cons.injEq] at h5
      obtain ⟨hs, h5⟩ := h5
      subst hs
      have hq : Qualifies block mode ids pos s := h6.1
      cases pre with
      | nil =>
        simp only [List.nil_append] at h1
        exact absurd hq (h4 s ss h1.symm)
      | cons t p =>
        simp only [List.cons_append, List.cons.injEq] at h1
        obtain ⟨rfl, h1⟩ := h1
        exact List.cons_prefix_cons.mpr ⟨rfl, ih s.end p rest p' rest' h1 h2.2
          (by simpa [reusableLoop, (admits_iff hm).mpr hq, endFrom] using h3)
          (by simpa [endFrom] using h4) h5 h6.2⟩

/-- **Theorem 7 (soundness and maximality of `reusable`).** For `exact` and `extended`, `reusable` returns the end
of a prefix `pre` of the segment list in which every segment satisfies the rule's conditions after the ones before
it; the next segment (if any) does not; and every such qualifying prefix is a prefix of `pre`. -/
theorem reusable_sound_maximal (block : Nat) (segs : List Segment) (ids : List Nat) (mode : Mode)
    (hm : mode ≠ .off) :
    ∃ pre rest, segs = pre ++ rest ∧ QualChain block mode ids 0 pre ∧
      reusable block segs ids mode = endFrom 0 pre ∧
      (∀ s rest', rest = s :: rest' → ¬ Qualifies block mode ids (endFrom 0 pre) s) ∧
      (∀ pre' rest', segs = pre' ++ rest' → QualChain block mode ids 0 pre' → pre' <+: pre) := by
  obtain ⟨pre, rest, h1, h2, h3, h4⟩ := reusableLoop_spec block mode ids hm segs 0
  have hr : reusable block segs ids mode = reusableLoop block mode ids 0 segs := by
    cases mode <;> simp_all [reusable]
  refine ⟨pre, rest, h1, h2, hr.trans h3, h4, ?_⟩
  intro pre' rest' h5 h6
  exact reusableLoop_maximal block mode ids hm segs 0 pre rest pre' rest' h1 h2 h3 h4 h5 h6

theorem reusable_off (block : Nat) (segs : List Segment) (ids : List Nat) : reusable block segs ids .off = 0 := rfl

/-! ## The `for`/`break` transcription equals the recursive one -/

/-- The body of `reusablePy`'s loop, as the `do` notation elaborates it. -/
def pyBody (block : Nat) (mode : Mode) (ids : List Nat) (s : Segment) (reused : Nat) : Id (ForInStep Nat) :=
  if (s.start != reused || decide (s.end > ids.length) || slice ids s.start s.end != s.tokens) = true then
    pure (.done reused)
  else if (s.kind == Kind.prefill) = true then
    if (mode == Mode.exact && (s.start % block != 0 ||
        !(s.tokens.length == block || s.end == ids.length))) = true then pure (.done reused)
    else pure (.yield s.end)
  else if (s.kind != Kind.commit || mode == Mode.exact || !(s.tokens.length == block)) = true then
    pure (.done reused)
  else pure (.yield s.end)

theorem pyBody_eq (block : Nat) (mode : Mode) (ids : List Nat) (s : Segment) (r : Nat) :
    pyBody block mode ids s r = if admits block mode ids r s then pure (.yield s.end) else pure (.done r) := by
  unfold pyBody admits
  simp only []
  generalize (s.start != r || decide (s.end > ids.length) || slice ids s.start s.end != s.tokens) = c1
  generalize (s.kind == Kind.prefill) = kp
  generalize (mode == Mode.exact && (s.start % block != 0 ||
    !(s.tokens.length == block || s.end == ids.length))) = c2
  generalize (s.kind != Kind.commit || mode == Mode.exact || !(s.tokens.length == block)) = c3
  cases c1 <;> cases kp <;> cases c2 <;> cases c3 <;> rfl

theorem pyBody_loop (block : Nat) (mode : Mode) (ids : List Nat) :
    ∀ (segs : List Segment) (r : Nat), (forIn segs r (pyBody block mode ids) : Id Nat).run =
      reusableLoop block mode ids r segs := by
  intro segs
  induction segs with
  | nil => intro r; rfl
  | cons s ss ih =>
    intro r
    simp only [List.forIn_cons, pyBody_eq, reusableLoop]
    cases admits block mode ids r s
    · rfl
    · exact ih _

/-- The literal `for`/`break` transcription computes the same function as `reusable`. -/
theorem reusablePy_eq (block : Nat) (segs : List Segment) (ids : List Nat) (mode : Mode) :
    reusablePy block segs ids mode = reusable block segs ids mode := by
  cases mode
  · rfl
  · show (forIn segs 0 (pyBody block .exact ids) : Id Nat).run = _
    exact pyBody_loop block .exact ids segs 0
  · show (forIn segs 0 (pyBody block .extended ids) : Id Nat).run = _
    exact pyBody_loop block .extended ids segs 0

end PrefixReuse
