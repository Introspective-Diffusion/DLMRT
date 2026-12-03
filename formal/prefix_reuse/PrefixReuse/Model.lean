import PrefixReuse.Rule

/-!
# The K/V arena, the forwards that write it, and a request

* The arena maps a position to its K/V (all layers, all ranks): `Arena V = Nat → V`.
* A causal pass (`runPass`) at `offset` over a padded 256-token input `x` writes rows `[offset, offset + 256)`
  with `F A offset x p`: `GemmaEngine._commit` (`m.forward(..., causal=True)` over `self.canvas`, `start = offset`,
  `end = offset + 256`). `_prefill` replays it as the `commit` graph for a prompt chunk (zero tokens after `rows`):
  pass function `F`. `_carry` runs it inside the separately captured `carry` graph for a canvas's 256 argmax tokens:
  pass function `G`. Only `extended` reuse needs `G = F` (a reused commit's reference pass is a prefill chunk); it is
  a hypothesis of the theorems that use it.
* **Assumption P** (`Local F`): a pass's rows are a function of the arena *below* its offset, the offset and the
  padded input. This is what "the same pass after the same K/V" means. Nothing is assumed about how rows depend
  on each other or on `rows` (no causal row-independence, no floating-point model): only the 256 padded tokens
  enter, as in the engine, where the commit graph has no `rows` input.
* Denoise rounds (`write`) write arbitrary values at `[offset, offset + 256)`. For the provenance theorems they
  are adversarial. For "later steps are identical" a canvas's rounds are `D A offset ordinal` with
  **assumption D** (`DLocal D`): its argmax tokens and written K/V are a function of the arena below its offset
  (and of the request's seed and the ordinal, fixed in `D`).
* A request (`runRequest`): prefill chunks, then canvases; canvas k's rounds write its window; if another canvas
  follows, canvas k is committed (in the engine, at the start of canvas k+1's graph: nothing touches the arena
  in between); the last canvas is never committed.
-/

namespace PrefixReuse

variable {V : Type}

abbrev Arena (V : Type) := Nat → V

/-- A causal pass's rows: `F A offset x p` is row `p` of the pass at `offset` over padded input `x`, run on arena
`A`. -/
abbrev PassFn (V : Type) := Arena V → Nat → List Nat → Nat → V

/-- **Assumption P** (for `F` and for `G`). Each row a pass writes depends only on the prior arena below its offset
(and the offset and padded input, which are arguments). -/
def Local (F : PassFn V) : Prop :=
  ∀ (A A' : Arena V) (o : Nat) (x : List Nat) (p : Nat), (∀ q, q < o → A q = A' q) → F A o x p = F A' o x p

/-- The pass input of a chunk: its tokens, then zero tokens up to 256 rows (`_prefill`). A commit's input is its
canvas's 256 tokens, which `pad` leaves unchanged. -/
def pad (block : Nat) (t : List Nat) : List Nat := t ++ List.replicate (block - t.length) 0

def runPass (F : PassFn V) (block : Nat) (A : Arena V) (o : Nat) (x : List Nat) : Arena V :=
  fun p => if o ≤ p ∧ p < o + block then F A o x p else A p

/-- Denoise rounds: arbitrary values `v` at `[o, o + 256)`. -/
def write (block : Nat) (A : Arena V) (o : Nat) (v : Nat → V) : Arena V :=
  fun p => if o ≤ p ∧ p < o + block then v p else A p

/-- `GemmaEngine._prefill(ids, chunks)`. -/
def prefill (F : PassFn V) (block : Nat) (ids : List Nat) : Arena V → List (Nat × Nat) → Arena V
  | A, [] => A
  | A, c :: cs => prefill F block ids (runPass F block A c.1 (pad block (slice ids c.1 (c.1 + c.2)))) cs

/-- A request's canvases from offset `o`, as (argmax tokens, round values): each canvas's rounds write its window;
every canvas but the last is then committed by the carry graph's pass `G`. -/
def runCanvases (G : PassFn V) (block : Nat) : Nat → List (List Nat × (Nat → V)) → Arena V → Arena V
  | _, [], A => A
  | o, [c], A => write block A o c.2
  | o, c :: d :: cs, A =>
    runCanvases G block (o + block) (d :: cs) (runPass G block (write block A o c.2) o (pad block c.1))

/-- A canvas's denoise loop: (argmax tokens, values its rounds leave at its window) from the arena at its start,
its offset and its ordinal. -/
abbrev Denoise (V : Type) := Arena V → Nat → Nat → List Nat × (Nat → V)

/-- **Assumption D.** A canvas reads the arena only below its offset. -/
def DLocal (D : Denoise V) : Prop :=
  ∀ (A A' : Arena V) (o k : Nat), (∀ q, q < o → A q = A' q) → D A o k = D A' o k

/-- `generate`'s canvas loop: at most `fuel` canvases (`ceil(max_new_tokens / 256)`), stopping after a canvas when
`stop` (EOS or the token budget) holds for the canvases so far; a canvas is committed iff another follows. -/
def genCanvases (G : PassFn V) (D : Denoise V) (stop : List (List Nat) → Bool) (block : Nat) :
    Nat → Nat → Nat → List (List Nat) → Arena V → List (List Nat × (Nat → V))
  | 0, _, _, _, _ => []
  | m + 1, o, k, w, A =>
    let c := D A o k
    if stop (w ++ [c.1]) || m == 0 then [c]
    else c :: genCanvases G D stop block m (o + block) (k + 1) (w ++ [c.1])
      (runPass G block (write block A o c.2) o (pad block c.1))

structure Outcome (V : Type) where
  reused : Nat
  chunks : List (Nat × Nat)
  canvases : List (List Nat × (Nat → V))
  arena : Arena V
  after : List Segment

/-- The body of `GemmaEngine.generate` after the reuse decision: prefill `ch`, run the canvases, record. -/
def runRequest (F G : PassFn V) (D : Denoise V) (stop : List (List Nat) → Bool) (block fuel : Nat)
    (keptSegs : List Segment) (A : Arena V) (ids : List Nat) (reused : Nat) (ch : List (Nat × Nat)) : Outcome V :=
  let A1 := prefill F block ids A ch
  let cs := genCanvases G D stop block fuel ids.length 0 [] A1
  { reused := reused, chunks := ch, canvases := cs, arena := runCanvases G block ids.length cs A1,
    after := recordSegs block keptSegs ids ch (cs.map Prod.fst) }

/-- `generate(ids)` with `prefill_chunks=None` on an engine whose arena holds `A` with provenance `segs`. -/
def serve (F G : PassFn V) (D : Denoise V) (stop : List (List Nat) → Bool) (block fuel : Nat) (mode : Mode)
    (segs : List Segment) (A : Arena V) (ids : List Nat) : Outcome V :=
  let reused := reusable block segs ids mode
  runRequest F G D stop block fuel (kept segs reused) A ids reused (chunks block reused ids.length)

/-- `generate(ids, prefill_chunks=sched)`: reuses nothing, prefills on `sched`. -/
def serveRef (F G : PassFn V) (D : Denoise V) (stop : List (List Nat) → Bool) (block fuel : Nat)
    (sched : List (Nat × Nat)) (segs : List Segment) (A : Arena V) (ids : List Nat) : Outcome V :=
  runRequest F G D stop block fuel (kept segs 0) A ids 0 sched

/-! ## The provenance invariant -/

/-- Segments tile `[pos, end)` in order, each of 1..256 tokens. -/
def WF (block : Nat) : Nat → List Segment → Prop
  | _, [] => True
  | pos, s :: ss => s.start = pos ∧ 0 < s.tokens.length ∧ s.tokens.length ≤ block ∧ WF block s.end ss

/-- Segment `s`'s positions hold what its pass produces after the arena below it. -/
def Holds (F : PassFn V) (block : Nat) (A : Arena V) (s : Segment) : Prop :=
  ∀ p, s.start ≤ p → p < s.end → A p = F A s.start (pad block s.tokens) p

/-- **The provenance invariant.** The segments tile `[0, end)`, and every `prefill` (resp. `commit`) segment holds
the values its pass `F` (resp. `G`) produced after the values of the segments before it (by `Local`, `F A s.start`
reads only the positions below `s.start`, i.e. the segments before `s`). `canvas` segments hold arbitrary values. -/
def Inv (F G : PassFn V) (block : Nat) (segs : List Segment) (A : Arena V) : Prop :=
  WF block 0 segs ∧ ∀ s ∈ segs, (s.kind = .prefill → Holds F block A s) ∧ (s.kind = .commit → Holds G block A s)

/-- A prefill schedule tiling `[pos, n)` in order, each chunk 1..256 rows. -/
def ChunksTile (block : Nat) : Nat → Nat → List (Nat × Nat) → Prop
  | pos, n, [] => pos = n
  | pos, n, c :: cs => c.1 = pos ∧ 0 < c.2 ∧ c.2 ≤ block ∧ ChunksTile block (pos + c.2) n cs

theorem inv_nil (F G : PassFn V) (block : Nat) (A : Arena V) : Inv F G block [] A :=
  ⟨trivial, by simp⟩

/-! ## Arena lemmas -/

section arena
variable {F : PassFn V} {block : Nat}

theorem runPass_below {A : Arena V} {o q : Nat} {x : List Nat} (h : q < o) : runPass F block A o x q = A q := by
  simp [runPass]; omega

theorem runPass_in {A : Arena V} {o q : Nat} {x : List Nat} (h1 : o ≤ q) (h2 : q < o + block) :
    runPass F block A o x q = F A o x q := by
  simp [runPass, h1, h2]

theorem write_below {A : Arena V} {o q : Nat} {v : Nat → V} (h : q < o) : write block A o v q = A q := by
  simp [write]; omega

theorem write_in {A : Arena V} {o q : Nat} {v : Nat → V} (h1 : o ≤ q) (h2 : q < o + block) :
    write block A o v q = v q := by
  simp [write, h1, h2]

theorem runPass_congr (hF : Local F) {A A' : Arena V} {o : Nat} (x : List Nat) (h : ∀ q, q < o → A q = A' q) :
    ∀ q, q < o + block → runPass F block A o x q = runPass F block A' o x q := by
  intro q hq
  by_cases h1 : q < o
  · rw [runPass_below h1, runPass_below h1]; exact h q h1
  · rw [runPass_in (by omega) hq, runPass_in (by omega) hq]; exact hF A A' o x q h

theorem write_congr {A A' : Arena V} {o : Nat} (v : Nat → V) (h : ∀ q, q < o → A q = A' q) :
    ∀ q, q < o + block → write block A o v q = write block A' o v q := by
  intro q hq
  by_cases h1 : q < o
  · rw [write_below h1, write_below h1]; exact h q h1
  · rw [write_in (by omega) hq, write_in (by omega) hq]

theorem holds_frame (hF : Local F) {A A' : Arena V} {s : Segment} (hs : Holds F block A s)
    (h : ∀ q, q < s.end → A q = A' q) : Holds F block A' s := by
  intro p h1 h2
  rw [← h p h2, hs p h1 h2]
  exact hF A A' s.start _ p (fun q hq => h q (by omega))

end arena

/-! ## Prefill -/

section prefill
variable {F : PassFn V} {block : Nat} {ids : List Nat}

theorem prefill_append (A : Arena V) (cs ds : List (Nat × Nat)) :
    prefill F block ids A (cs ++ ds) = prefill F block ids (prefill F block ids A cs) ds := by
  induction cs generalizing A with
  | nil => rfl
  | cons c cs ih => exact ih _

theorem chunksTile_le : ∀ {cs : List (Nat × Nat)} {pos n : Nat}, ChunksTile block pos n cs → pos ≤ n
  | [], _, _, h => by simp [ChunksTile] at h; omega
  | _ :: _, _, _, h => by have := chunksTile_le h.2.2.2; omega

theorem chunksTile_append : ∀ {cs ds : List (Nat × Nat)} {pos m n : Nat},
    ChunksTile block pos m cs → ChunksTile block m n ds → ChunksTile block pos n (cs ++ ds)
  | [], _, _, _, _, h1, h2 => by simp only [ChunksTile] at h1; subst h1; exact h2
  | _ :: _, _, _, _, _, h1, h2 => ⟨h1.1, h1.2.1, h1.2.2.1, chunksTile_append h1.2.2.2 h2⟩

theorem chunksTile_bound : ∀ {cs : List (Nat × Nat)} {pos n : Nat}, ChunksTile block pos n cs →
    ∀ c ∈ cs, pos ≤ c.1 ∧ c.1 + c.2 ≤ n
  | [], _, _, _, c, hc => by simp at hc
  | d :: cs, pos, n, h, c, hc => by
    have h' := chunksTile_le h.2.2.2
    have h1 := h.1
    rcases List.mem_cons.mp hc with rfl | hc
    · omega
    · have := chunksTile_bound h.2.2.2 c hc; omega

theorem prefill_below : ∀ {cs : List (Nat × Nat)} {pos n : Nat} (A : Arena V), ChunksTile block pos n cs →
    ∀ q, q < pos → prefill F block ids A cs q = A q
  | [], _, _, _, _, _, _ => rfl
  | c :: cs, pos, n, A, h, q, hq => by
    have h1 := h.1
    simp only [prefill]
    rw [prefill_below _ h.2.2.2 q (by omega), runPass_below (by omega)]

theorem prefill_congr (hF : Local F) : ∀ {cs : List (Nat × Nat)} {pos n : Nat} (A A' : Arena V),
    ChunksTile block pos n cs → (∀ q, q < pos → A q = A' q) →
    ∀ q, q < n → prefill F block ids A cs q = prefill F block ids A' cs q
  | [], pos, n, A, A', h, hA, q, hq => by simp only [ChunksTile] at h; subst h; exact hA q hq
  | c :: cs, pos, n, A, A', h, hA, q, hq => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    simp only [prefill]
    refine prefill_congr hF _ _ h4 ?_ q hq
    intro q' hq'
    have hA' : ∀ q, q < c.1 → A q = A' q := fun q hq => hA q (by omega)
    exact runPass_congr hF _ hA' q' (by omega)

theorem slice_length {a b : Nat} (h1 : a ≤ b) (h2 : b ≤ ids.length) : (slice ids a b).length = b - a := by
  simp [slice]; omega

/-- Every prefill chunk's segment holds its pass's values after the prefill. -/
theorem prefill_holds (hF : Local F) : ∀ {cs : List (Nat × Nat)} {pos n : Nat} (A : Arena V),
    ChunksTile block pos n cs → n ≤ ids.length → ∀ s ∈ chunkSegs ids cs, Holds F block (prefill F block ids A cs) s
  | [], _, _, _, _, _, s, hs => by simp [chunkSegs] at hs
  | c :: cs, pos, n, A, h, hn, s, hs => by
    simp only [chunkSegs, List.map_cons, List.mem_cons] at hs
    have hb := chunksTile_bound h c (List.mem_cons_self ..)
    rcases hs with rfl | hs
    · have h1' := h.1
      have h3' := h.2.2.1
      have hl : (slice ids c.1 (c.1 + c.2)).length = c.2 := by rw [slice_length (by omega) (by omega)]; omega
      intro p hp1 hp2
      simp only [Segment.end, hl] at hp1 hp2
      simp only [prefill]
      rw [prefill_below _ h.2.2.2 p (by omega), runPass_in (by omega) (by omega)]
      apply hF
      intro q hq
      rw [prefill_below _ h.2.2.2 q (by omega), runPass_below hq]
    · exact prefill_holds hF _ h.2.2.2 hn s hs

/-- Every position of `[pos, n)` holds a value some pass wrote. -/
theorem prefill_written : ∀ {cs : List (Nat × Nat)} {pos n : Nat} (A : Arena V), ChunksTile block pos n cs →
    ∀ q, pos ≤ q → q < n → ∃ (A' : Arena V) (o : Nat) (x : List Nat), prefill F block ids A cs q = F A' o x q
  | [], pos, n, _, h, q, h1, h2 => by simp only [ChunksTile] at h; omega
  | c :: cs, pos, n, A, h, q, h1, h2 => by
    simp only [prefill]
    have h1' := h.1
    have h3' := h.2.2.1
    by_cases hq : q < pos + c.2
    · refine ⟨A, c.1, pad block (slice ids c.1 (c.1 + c.2)), ?_⟩
      rw [prefill_below _ h.2.2.2 q hq, runPass_in (by omega) (by omega)]
    · exact prefill_written _ h.2.2.2 q (by omega) h2

end prefill

/-! ## Canvases -/

section canvases
variable {F : PassFn V} {block : Nat}

theorem runCanvases_below : ∀ (cs : List (List Nat × (Nat → V))) (o : Nat) (A : Arena V) (q : Nat),
    q < o → runCanvases F block o cs A q = A q
  | [], _, _, _, _ => rfl
  | [c], o, A, q, h => write_below h
  | c :: d :: cs, o, A, q, h => by
    simp only [runCanvases]
    rw [runCanvases_below (d :: cs) _ _ q (by omega), runPass_below h, write_below h]

theorem runCanvases_congr (hF : Local F) : ∀ (cs : List (List Nat × (Nat → V))) (o : Nat) (A A' : Arena V),
    (∀ q, q < o → A q = A' q) → ∀ q, q < o + block * cs.length →
      runCanvases F block o cs A q = runCanvases F block o cs A' q
  | [], o, A, A', h, q, hq => h q (by simpa using hq)
  | [c], o, A, A', h, q, hq => write_congr c.2 h q (by simpa using hq)
  | c :: d :: cs, o, A, A', h, q, hq => by
    simp only [runCanvases]
    refine runCanvases_congr hF (d :: cs) _ _ _ ?_ q (by simp [Nat.mul_add, Nat.add_assoc] at hq ⊢; omega)
    intro q' hq'
    exact runPass_congr hF _ (fun q'' hq'' => write_congr c.2 h q'' (by omega)) q' hq'

theorem runCanvases_holds (hF : Local F) : ∀ (cs : List (List Nat × (Nat → V))) (o : Nat) (A : Arena V),
    (∀ c ∈ cs, c.1.length = block) →
    ∀ s ∈ canvasSegs block o (cs.map Prod.fst), s.kind ≠ .canvas → Holds F block (runCanvases F block o cs A) s
  | [], _, _, _, s, hs, _ => by simp [canvasSegs] at hs
  | [c], o, A, _, s, hs, hk => by
    simp only [List.map, canvasSegs, List.mem_singleton] at hs; subst hs; exact absurd rfl hk
  | c :: d :: cs, o, A, hl, s, hs, hk => by
    simp only [List.map, canvasSegs, List.mem_cons] at hs
    simp only [runCanvases]
    have hc : c.1.length = block := hl c (List.mem_cons_self ..)
    rcases hs with rfl | hs
    · have hA : Holds F block (runPass F block (write block A o c.2) o (pad block c.1)) ⟨o, c.1, .commit⟩ := by
        intro p h1 h2
        simp only [Segment.end, hc] at h1 h2
        rw [runPass_in h1 h2]
        exact hF _ _ o _ p (fun q hq => (runPass_below hq).symm)
      exact holds_frame hF hA (fun q hq =>
        (runCanvases_below (d :: cs) _ _ q (by simpa [Segment.end, hc] using hq)).symm)
    · exact runCanvases_holds hF (d :: cs) _ _ (fun c' hc' => hl c' (List.mem_cons_of_mem _ hc'))
        s (by simpa [List.map] using hs) hk

theorem genCanvases_congr (hF : Local F) {D : Denoise V} (hD : DLocal D) (stop : List (List Nat) → Bool) :
    ∀ (m o k : Nat) (w : List (List Nat)) (A A' : Arena V), (∀ q, q < o → A q = A' q) →
      genCanvases F D stop block m o k w A = genCanvases F D stop block m o k w A'
  | 0, _, _, _, _, _, _ => rfl
  | m + 1, o, k, w, A, A', h => by
    simp only [genCanvases]
    rw [hD A A' o k h]
    split
    · rfl
    · congr 1
      apply genCanvases_congr hF hD stop m
      intro q hq
      exact runPass_congr hF _ (fun q' hq' => write_congr _ h q' (by omega)) q hq

theorem genCanvases_tokens {D : Denoise V} (hDl : ∀ A o k, (D A o k).1.length = block)
    (stop : List (List Nat) → Bool) : ∀ (m o k : Nat) (w : List (List Nat)) (A : Arena V),
      ∀ c ∈ genCanvases F D stop block m o k w A, c.1.length = block
  | 0, _, _, _, _, c, hc => by simp [genCanvases] at hc
  | m + 1, o, k, w, A, c, hc => by
    simp only [genCanvases] at hc
    split at hc
    · simp only [List.mem_singleton] at hc; subst hc; exact hDl _ _ _
    · rcases List.mem_cons.mp hc with rfl | hc
      · exact hDl _ _ _
      · exact genCanvases_tokens hDl stop m _ _ _ _ c hc

end canvases

/-! ## Segment lists -/

section segs
variable {block : Nat}

theorem endFrom_append : ∀ (l1 l2 : List Segment) (pos : Nat), endFrom pos (l1 ++ l2) = endFrom (endFrom pos l1) l2
  | [], _, _ => rfl
  | s :: l1, l2, _ => endFrom_append l1 l2 s.end

theorem wf_append : ∀ (l1 l2 : List Segment) (pos : Nat),
    WF block pos (l1 ++ l2) ↔ WF block pos l1 ∧ WF block (endFrom pos l1) l2
  | [], _, _ => by simp [WF, endFrom]
  | s :: l1, l2, pos => by
    simp only [List.cons_append, WF, endFrom, wf_append l1 l2 s.end, and_assoc]

theorem wf_lt_end : ∀ {segs : List Segment} {pos : Nat}, WF block pos segs → ∀ s ∈ segs, pos ≤ s.start ∧ pos < s.end
  | [], _, _, s, hs => by simp at hs
  | t :: ss, pos, h, s, hs => by
    have h1 := h.1
    have h2 := h.2.1
    rcases List.mem_cons.mp hs with rfl | hs
    · simp only [Segment.end]; omega
    · have := wf_lt_end h.2.2.2 s hs; simp only [Segment.end] at *; omega

theorem wf_end_le : ∀ {segs : List Segment} {pos : Nat}, WF block pos segs → ∀ s ∈ segs, s.end ≤ endFrom pos segs
  | [], _, _, s, hs => by simp at hs
  | t :: ss, pos, h, s, hs => by
    rcases List.mem_cons.mp hs with rfl | hs
    · simp only [endFrom]
      exact wf_pos_le h.2.2.2
    · exact wf_end_le h.2.2.2 s hs
where
  wf_pos_le : ∀ {segs : List Segment} {pos : Nat}, WF block pos segs → pos ≤ endFrom pos segs
    | [], _, _ => Nat.le_refl _
    | t :: ss, pos, h => by
      have := wf_pos_le h.2.2.2; have h1 := h.1; simp only [endFrom]; simp only [Segment.end] at *; omega

theorem wf_pos_le_end {segs : List Segment} {pos : Nat} (h : WF block pos segs) : pos ≤ endFrom pos segs :=
  wf_end_le.wf_pos_le h

theorem kept_split {pre rest : List Segment} (h : WF block 0 (pre ++ rest)) :
    kept (pre ++ rest) (endFrom 0 pre) = pre := by
  have h' := (wf_append pre rest 0).mp h
  simp only [kept, List.filter_append]
  rw [List.filter_eq_self.mpr (fun s hs => by simpa using wf_end_le h'.1 s hs),
    List.filter_eq_nil_iff.mpr (fun s hs => by have := wf_lt_end h'.2 s hs; simp; omega)]
  simp

theorem kept_takeWhile : ∀ {segs : List Segment} {pos : Nat} (r : Nat), WF block pos segs →
    kept segs r = segs.takeWhile (fun s => decide (s.end ≤ r))
  | [], _, _, _ => rfl
  | s :: ss, pos, r, h => by
    simp only [kept, List.filter_cons, List.takeWhile_cons]
    by_cases hs : s.end ≤ r
    · simp only [hs, decide_true, ite_true]
      exact congrArg _ (kept_takeWhile r h.2.2.2)
    · simp only [hs, decide_false, Bool.false_eq_true, ite_false]
      apply List.filter_eq_nil_iff.mpr
      intro t ht
      have := wf_lt_end h.2.2.2 t ht
      simp; omega

theorem wf_sum : ∀ {segs : List Segment} {pos : Nat}, WF block pos segs →
    pos + (segs.map (fun s => s.tokens.length)).sum = endFrom pos segs
  | [], _, _ => by simp [endFrom]
  | s :: ss, pos, h => by
    have ih := wf_sum h.2.2.2
    have h1 := h.1
    simp only [List.map_cons, List.sum_cons, endFrom]
    simp only [Segment.end] at ih ⊢
    omega

/-- With the segments tiling from 0, `kept`'s assertion passing means the kept segments are a prefix tiling
`[0, reused)`. -/
theorem kept_spec {segs : List Segment} {r : Nat} (h : WF block 0 segs) (hk : keptOk segs r = true) :
    ∃ rest, segs = kept segs r ++ rest ∧ WF block 0 (kept segs r) ∧ endFrom 0 (kept segs r) = r := by
  rw [kept_takeWhile r h]
  have hsplit := (List.takeWhile_append_dropWhile (p := fun s => decide (s.end ≤ r)) (l := segs)).symm
  refine ⟨_, hsplit, ((wf_append _ _ 0).mp (hsplit ▸ h)).1, ?_⟩
  have hw := ((wf_append _ _ 0).mp (hsplit ▸ h)).1
  have := wf_sum hw
  simp only [keptOk, beq_iff_eq] at hk
  rw [kept_takeWhile r h] at hk
  omega

theorem keptOk_of_split {pre rest : List Segment} (h : WF block 0 (pre ++ rest)) :
    keptOk (pre ++ rest) (endFrom 0 pre) = true := by
  simp only [keptOk, kept_split h, beq_iff_eq]
  have := wf_sum ((wf_append pre rest 0).mp h).1
  omega

theorem chunkSegs_wf {ids : List Nat} : ∀ {cs : List (Nat × Nat)} {pos n : Nat}, ChunksTile block pos n cs →
    n ≤ ids.length → WF block pos (chunkSegs ids cs) ∧ endFrom pos (chunkSegs ids cs) = n
  | [], pos, n, h, _ => ⟨trivial, by simp only [ChunksTile] at h; simp [chunkSegs, endFrom, h]⟩
  | c :: cs, pos, n, h, hn => by
    have hb := chunksTile_bound h c (List.mem_cons_self ..)
    have hl : (slice ids c.1 (c.1 + c.2)).length = c.2 := by rw [slice_length (by omega) (by omega)]; omega
    have hend : (⟨c.1, slice ids c.1 (c.1 + c.2), .prefill⟩ : Segment).end = pos + c.2 := by
      show c.1 + (slice ids c.1 (c.1 + c.2)).length = pos + c.2
      rw [hl, h.1]
    have ih := chunkSegs_wf (ids := ids) h.2.2.2 hn
    simp only [chunkSegs, List.map_cons, WF, endFrom] at ih ⊢
    rw [hend]
    exact ⟨⟨h.1, by rw [hl]; exact h.2.1, by rw [hl]; exact h.2.2.1, ih.1⟩, ih.2⟩

theorem canvasSegs_wf (hb : 0 < block) : ∀ (ts : List (List Nat)) (o : Nat), (∀ t ∈ ts, t.length = block) →
    WF block o (canvasSegs block o ts)
  | [], _, _ => trivial
  | [t], o, h => by
    have ht := h t (List.mem_singleton_self _)
    show o = o ∧ 0 < t.length ∧ t.length ≤ block ∧ True
    exact ⟨rfl, by omega, by omega, trivial⟩
  | t :: u :: us, o, h => by
    have ht := h t (List.mem_cons_self ..)
    show o = o ∧ 0 < t.length ∧ t.length ≤ block ∧
      WF block (⟨o, t, Kind.commit⟩ : Segment).end (canvasSegs block (o + block) (u :: us))
    refine ⟨rfl, by omega, by omega, ?_⟩
    have : (⟨o, t, Kind.commit⟩ : Segment).end = o + block := by simp [Segment.end, ht]
    rw [this]
    exact canvasSegs_wf hb (u :: us) _ (fun t' ht' => h t' (List.mem_cons_of_mem _ ht'))

theorem qualChain_end_le {mode : Mode} {ids : List Nat} : ∀ {pre : List Segment} {pos : Nat},
    QualChain block mode ids pos pre → pos ≤ ids.length → endFrom pos pre ≤ ids.length
  | [], _, _, h => h
  | s :: ss, _, hq, _ => by
    show endFrom s.end ss ≤ ids.length
    exact qualChain_end_le hq.2 hq.1.2.1

theorem tilesFrom_of_wf : ∀ {segs : List Segment} {pos : Nat}, WF block pos segs → tilesFrom pos segs = true
  | [], _, _ => rfl
  | s :: ss, pos, h => by simp [tilesFrom, h.1, tilesFrom_of_wf h.2.2.2]

theorem checkChunksAux_iff : ∀ (cs : List (Nat × Nat)) (pos n : Nat),
    checkChunksAux block pos cs = some n ↔ ChunksTile block pos n cs
  | [], pos, n => by simp [checkChunksAux, ChunksTile]
  | (o, r) :: cs, pos, n => by
    simp only [checkChunksAux, ChunksTile]
    by_cases h : o = pos ∧ 0 < r ∧ r ≤ block
    · have : (o != pos || !(decide (1 ≤ r) && decide (r ≤ block))) = false := by simp [h.1]; omega
      simp only [this, Bool.false_eq_true, ite_false]
      rw [checkChunksAux_iff cs (pos + r) n]
      exact ⟨fun h' => ⟨h.1, h.2.1, h.2.2, h'⟩, fun h' => h'.2.2.2⟩
    · have : (o != pos || !(decide (1 ≤ r) && decide (r ≤ block))) = true := by
        cases hc : (o != pos || !(decide (1 ≤ r) && decide (r ≤ block)))
        · simp at hc; exact absurd ⟨hc.1, by omega, hc.2.2⟩ h
        · rfl
      simp only [this, ite_true, reduceCtorEq, false_iff]
      intro h'; exact h ⟨h'.1, h'.2.1, h'.2.2.1⟩

theorem checkChunks_iff (cs : List (Nat × Nat)) (n : Nat) :
    checkChunks block n cs = true ↔ ChunksTile block 0 n cs := by
  simp only [checkChunks, beq_iff_eq]; exact checkChunksAux_iff cs 0 n

end segs

/-! ## `chunks` -/

section chunks
variable {block : Nat}

theorem chunksAux_fuel (hb : 0 < block) (n : Nat) : ∀ (f g o : Nat), n - o ≤ f → n - o ≤ g →
    chunksAux block n f o = chunksAux block n g o
  | 0, g, o, h1, _ => by
    cases g with
    | zero => rfl
    | succ g => simp [chunksAux]; omega
  | f + 1, 0, o, _, h2 => by simp [chunksAux]; omega
  | f + 1, g + 1, o, h1, h2 => by
    simp only [chunksAux]
    split
    · rw [chunksAux_fuel hb n f g (o + block) (by omega) (by omega)]
    · rfl

theorem chunks_cons (hb : 0 < block) {o n : Nat} (h : o < n) :
    chunks block o n = (o, min block (n - o)) :: chunks block (o + block) n := by
  unfold chunks
  obtain ⟨k, hk⟩ : ∃ k, n - o = k + 1 := ⟨n - o - 1, by omega⟩
  have e : chunksAux block n (n - o) o = chunksAux block n (k + 1) o := by rw [hk]
  rw [e]
  simp only [chunksAux, h, ite_true]
  rw [chunksAux_fuel hb n k (n - (o + block)) (o + block) (by omega) (by omega)]

theorem chunks_nil {o n : Nat} (h : n ≤ o) : chunks block o n = [] := by
  unfold chunks; rw [show n - o = 0 by omega]; rfl

theorem chunks_tile (hb : 0 < block) : ∀ (k o n : Nat), n - o ≤ k → o ≤ n → ChunksTile block o n (chunks block o n)
  | 0, o, n, h1, h2 => by rw [chunks_nil (by omega)]; simp [ChunksTile]; omega
  | k + 1, o, n, h1, h2 => by
    by_cases h : o < n
    · rw [chunks_cons hb h]
      refine ⟨rfl, by simp; omega, Nat.min_le_left _ _, ?_⟩
      by_cases h' : block ≤ n - o
      · rw [Nat.min_eq_left h']; exact chunks_tile hb k (o + block) n (by omega) (by omega)
      · rw [Nat.min_eq_right (by omega), chunks_nil (by omega)]; simp [ChunksTile]; omega
    · rw [chunks_nil (by omega)]; simp [ChunksTile]; omega

theorem chunks_tiles (hb : 0 < block) {o n : Nat} (h : o ≤ n) : ChunksTile block o n (chunks block o n) :=
  chunks_tile hb (n - o) o n (Nat.le_refl _) h

end chunks

/-! ## Theorem 3: `record` re-establishes the invariant -/

section record
variable {F G : PassFn V} {block : Nat}

theorem chunkSegs_kind {ids : List Nat} {ch : List (Nat × Nat)} {s : Segment} (hs : s ∈ chunkSegs ids ch) :
    s.kind = .prefill := by
  obtain ⟨c, _, rfl⟩ := List.mem_map.mp hs; rfl

theorem canvasSegs_kind : ∀ {ts : List (List Nat)} {o : Nat} {s : Segment}, s ∈ canvasSegs block o ts →
    s.kind ≠ .prefill
  | [], _, _, hs => by simp [canvasSegs] at hs
  | [_], _, _, hs => by simp only [canvasSegs, List.mem_singleton] at hs; subst hs; intro h; cases h
  | _ :: _ :: _, _, _, hs => by
    simp only [canvasSegs, List.mem_cons] at hs
    rcases hs with rfl | hs
    · intro h; cases h
    · exact canvasSegs_kind (by simpa [canvasSegs] using hs)

/-- After a request that kept `keptSegs` (a prefix of the old segments tiling `[0, reused)`), prefilled `ch` (tiling
`[reused, n)`) and ran canvases `cs` with arbitrary round values, the recorded segments satisfy the invariant
and pass `record`'s checks. -/
theorem record_inv_core (hF : Local F) (hG : Local G) (hb : 0 < block) {segs : List Segment} {A : Arena V}
    (hinv : Inv F G block segs A) {keptSegs : List Segment} {reused : Nat}
    (hk1 : WF block 0 keptSegs) (hk2 : endFrom 0 keptSegs = reused) (hk3 : ∀ s ∈ keptSegs, s ∈ segs ∧ s.end ≤ reused)
    {ids : List Nat} {ch : List (Nat × Nat)} (hch : ChunksTile block reused ids.length ch)
    (cs : List (List Nat × (Nat → V))) (hcs : ∀ c ∈ cs, c.1.length = block) :
    recordOk block (recordSegs block keptSegs ids ch (cs.map Prod.fst)) (cs.map Prod.fst) = true ∧
    Inv F G block (recordSegs block keptSegs ids ch (cs.map Prod.fst))
      (runCanvases G block ids.length cs (prefill F block ids A ch)) := by
  have hn := chunksTile_le hch
  have hcw := chunkSegs_wf (ids := ids) hch (Nat.le_refl _)
  have hts : ∀ t ∈ cs.map Prod.fst, t.length = block := by
    intro t ht
    obtain ⟨c, hc, rfl⟩ := List.mem_map.mp ht
    exact hcs c hc
  have hwf : WF block 0 (recordSegs block keptSegs ids ch (cs.map Prod.fst)) := by
    unfold recordSegs
    rw [List.append_assoc, wf_append, wf_append, hk2, hcw.2]
    exact ⟨hk1, hcw.1, canvasSegs_wf hb _ _ hts⟩
  refine ⟨?_, hwf, ?_⟩
  · simp only [recordOk, Bool.and_eq_true, List.all_eq_true, beq_iff_eq]
    exact ⟨hts, tilesFrom_of_wf hwf⟩
  · intro s hs
    simp only [recordSegs, List.mem_append] at hs
    rcases hs with (hs | hs) | hs
    · obtain ⟨hs1, hs2⟩ := hk3 s hs
      have hfr : ∀ q, q < s.end → A q = runCanvases G block ids.length cs (prefill F block ids A ch) q := by
        intro q hq
        rw [runCanvases_below _ _ _ q (by omega), prefill_below _ hch q (by omega)]
      exact ⟨fun hk => holds_frame hF ((hinv.2 s hs1).1 hk) hfr, fun hk => holds_frame hG ((hinv.2 s hs1).2 hk) hfr⟩
    · have hk := chunkSegs_kind hs
      refine ⟨fun _ => holds_frame hF (prefill_holds hF A hch (Nat.le_refl _) s hs) (fun q hq => ?_),
        fun h => absurd (h.symm.trans hk) (by decide)⟩
      have := wf_end_le hcw.1 s hs
      rw [hcw.2] at this
      rw [runCanvases_below _ _ _ q (by omega)]
    · exact ⟨fun h => absurd h (canvasSegs_kind hs),
        fun h => runCanvases_holds hG cs _ _ hcs s hs (by rw [h]; decide)⟩

/-- What the reuse decision guarantees about the kept segments. -/
theorem reuse_kept {segs : List Segment} (hwf : WF block 0 segs) (mode : Mode) (ids : List Nat) :
    ∃ pre rest, segs = pre ++ rest ∧ kept segs (reusable block segs ids mode) = pre ∧
      reusable block segs ids mode = endFrom 0 pre ∧ reusable block segs ids mode ≤ ids.length ∧
      WF block 0 pre ∧ keptOk segs (reusable block segs ids mode) = true ∧
      (mode ≠ .off → QualChain block mode ids 0 pre) := by
  by_cases hm : mode = .off
  · subst hm
    refine ⟨[], segs, rfl, ?_, rfl, Nat.zero_le _, trivial, ?_, fun h => absurd rfl h⟩
    · exact kept_split (pre := []) hwf
    · exact keptOk_of_split (pre := []) hwf
  · obtain ⟨pre, rest, h1, h2, h3, _, _⟩ := reusable_sound_maximal block segs ids mode hm
    have hwf' : WF block 0 (pre ++ rest) := h1 ▸ hwf
    refine ⟨pre, rest, h1, ?_, h3, ?_, ((wf_append pre rest 0).mp hwf').1, ?_, fun _ => h2⟩
    · rw [h3, h1]; exact kept_split hwf'
    · rw [h3]; exact qualChain_end_le h2 (Nat.zero_le _)
    · rw [h3, h1]; exact keptOk_of_split hwf'

/-- **Theorem 3 (invariant preservation).** If the arena satisfies the invariant, then after a request under any
mode (kept segments, its prefill chunks from `reused`, its canvases with arbitrary round values, every one but the
last committed) the segments `record` stores satisfy it again, and `kept`'s and `record`'s checks pass. -/
theorem record_inv (hF : Local F) (hG : Local G) (hb : 0 < block) {segs : List Segment} {A : Arena V}
    (hinv : Inv F G block segs A)
    (mode : Mode) (ids : List Nat) (cs : List (List Nat × (Nat → V))) (hcs : ∀ c ∈ cs, c.1.length = block) :
    keptOk segs (reusable block segs ids mode) = true ∧
    recordOk block (recordSegs block (kept segs (reusable block segs ids mode)) ids
      (chunks block (reusable block segs ids mode) ids.length) (cs.map Prod.fst)) (cs.map Prod.fst) = true ∧
    Inv F G block (recordSegs block (kept segs (reusable block segs ids mode)) ids
        (chunks block (reusable block segs ids mode) ids.length) (cs.map Prod.fst))
      (runCanvases G block ids.length cs
        (prefill F block ids A (chunks block (reusable block segs ids mode) ids.length))) := by
  obtain ⟨pre, rest, h1, h2, h3, h4, h5, h6, _⟩ := reuse_kept hinv.1 mode ids
  have hc := record_inv_core hF hG hb hinv (keptSegs := kept segs (reusable block segs ids mode))
    (by rw [h2]; exact h5) (by rw [h2, h3]) (fun s hs => ⟨(List.mem_filter.mp hs).1, by
      simpa [kept] using (List.mem_filter.mp hs).2⟩) (chunks_tiles hb h4) cs hcs
  exact ⟨h6, hc⟩

/-- Theorem 3 for `generate(prefill_chunks=sched)` (a reference run, which reuses nothing). -/
theorem record_inv_ref (hF : Local F) (hG : Local G) (hb : 0 < block) {segs : List Segment} {A : Arena V}
    (hinv : Inv F G block segs A) (ids : List Nat) (sched : List (Nat × Nat))
    (hs : checkChunks block ids.length sched = true)
    (cs : List (List Nat × (Nat → V))) (hcs : ∀ c ∈ cs, c.1.length = block) :
    Inv F G block (recordSegs block (kept segs 0) ids sched (cs.map Prod.fst))
      (runCanvases G block ids.length cs (prefill F block ids A sched)) := by
  have hk : kept segs 0 = [] := kept_split (pre := []) hinv.1
  rw [hk]
  exact (record_inv_core hF hG hb hinv (keptSegs := []) trivial rfl (by simp)
    ((checkChunks_iff sched _).mp hs) cs hcs).2

/-- Theorem 3 for a whole `serve`d request (canvases from a denoiser producing 256-token canvases). -/
theorem serve_inv (hF : Local F) (hG : Local G) (hb : 0 < block) {D : Denoise V}
    (hDl : ∀ A o k, (D A o k).1.length = block) (stop : List (List Nat) → Bool) (fuel : Nat) {segs : List Segment}
    {A : Arena V} (hinv : Inv F G block segs A) (mode : Mode) (ids : List Nat) :
    Inv F G block (serve F G D stop block fuel mode segs A ids).after
      (serve F G D stop block fuel mode segs A ids).arena :=
  (record_inv hF hG hb hinv mode ids _ (genCanvases_tokens hDl stop _ _ _ _ _)).2.2

end record

end PrefixReuse
