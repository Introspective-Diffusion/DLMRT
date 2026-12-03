import PrefixReuse.Reuse

/-!
# Checking `DLMRT_DG_PREFIX_LOG` lines with the verified definitions

`GemmaEngine._log` appends, after each request, `{mode, block, prompt, reused, chunks, before, after}` where
`before` / `after` are the arena's segments (`{start, kind, tokens}`) before the request and as `record` left them.

Per line (`lineOk`):
* `ruleOk`: `reused = reusable(before, prompt, mode)` and `chunks = chunks(reused, n)` (`generate(prompt)`), or, unless
  `strict`, `refOk`: `reused = 0` and `check_chunks` accepts `chunks` (`generate(prompt, prefill_chunks=…)`);
* `recordedOk`: `before` tiles from 0 with segments of 1..block tokens, `kept`'s assertion holds, and `after` is
  exactly `record(kept(before, reused), prompt, chunks, canvases)` for the canvases it lists (at least one, each of
  `block` tokens, at `n + block·k`, `commit` but the last, which is `canvas`), which also passes `record`'s checks.

Across lines (`chainOk`): each line's `before` is the previous line's `after` (same block), or empty (a fresh engine,
`reset_prefix`, or a request that failed after `arena.clear()`).

`log_inv`: if a log passes and the GPU arena follows the model (`ModelTrace`: each request's arena transition is its
logged prefill chunks and logged canvases, with arbitrary round values), the provenance invariant holds before every
line, so theorems 1 and 2 apply to every rule line (`log_exact_bitwise`, `log_reuse_refines`).
-/

namespace PrefixReuse

structure LogLine where
  mode : Mode
  block : Nat
  prompt : List Nat
  reused : Nat
  chunks : List (Nat × Nat)
  before : List Segment
  after : List Segment
  deriving DecidableEq, Repr, Inhabited

def LogLine.n (l : LogLine) : Nat := l.prompt.length

/-- The canvases' tokens as `after` lists them: what follows the kept segments and the prefill chunks. -/
def loggedCanvases (l : LogLine) : List (List Nat) :=
  (l.after.drop ((kept l.before l.reused).length + l.chunks.length)).map (·.tokens)

def wfB (block : Nat) : Nat → List Segment → Bool
  | _, [] => true
  | pos, s :: ss => s.start == pos && decide (0 < s.tokens.length) && decide (s.tokens.length ≤ block) &&
      wfB block s.end ss

def ruleOk (l : LogLine) : Bool :=
  l.reused == reusable l.block l.before l.prompt l.mode && l.chunks == chunks l.block l.reused l.n

def refOk (l : LogLine) : Bool := l.reused == 0 && checkChunks l.block l.n l.chunks

def recordedOk (l : LogLine) : Bool :=
  decide (0 < l.block) && wfB l.block 0 l.before && keptOk l.before l.reused && !(loggedCanvases l).isEmpty &&
    l.after == recordSegs l.block (kept l.before l.reused) l.prompt l.chunks (loggedCanvases l) &&
    recordOk l.block l.after (loggedCanvases l)

def lineOk (strict : Bool) (l : LogLine) : Bool := recordedOk l && (ruleOk l || (!strict && refOk l))

def chainOk (prev l : LogLine) : Bool := l.before.isEmpty || (l.before == prev.after && l.block == prev.block)

def logOk (strict : Bool) : List LogLine → Bool
  | [] => true
  | [l] => lineOk strict l
  | l :: l' :: ls => lineOk strict l && chainOk l l' && logOk strict (l' :: ls)

/-! ## What an accepted line guarantees -/

theorem wfB_iff {block : Nat} : ∀ (segs : List Segment) (pos : Nat), wfB block pos segs = true ↔ WF block pos segs
  | [], _ => by simp [wfB, WF]
  | s :: ss, pos => by simp [wfB, WF, wfB_iff ss, and_assoc]

theorem recordedOk_spec {l : LogLine} (h : recordedOk l = true) :
    0 < l.block ∧ WF l.block 0 l.before ∧ keptOk l.before l.reused = true ∧
    l.after = recordSegs l.block (kept l.before l.reused) l.prompt l.chunks (loggedCanvases l) ∧
    ∀ t ∈ loggedCanvases l, t.length = l.block := by
  simp only [recordedOk, recordOk, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, _⟩, h5⟩, h6, _⟩ := h
  exact ⟨h1, (wfB_iff _ _).mp h2, h3, h5, h6⟩

theorem lineOk_tile {strict : Bool} {l : LogLine} (h : lineOk strict l = true) :
    ChunksTile l.block l.reused l.n l.chunks := by
  simp only [lineOk, Bool.and_eq_true, Bool.or_eq_true] at h
  obtain ⟨h1, h2⟩ := h
  obtain ⟨hb, hwf, _⟩ := recordedOk_spec h1
  rcases h2 with h2 | h2
  · simp only [ruleOk, Bool.and_eq_true, beq_iff_eq] at h2
    obtain ⟨_, _, _, _, _, h4, _⟩ := reuse_kept hwf l.mode l.prompt
    rw [h2.2]
    exact chunks_tiles hb (h2.1 ▸ h4)
  · simp only [Bool.and_eq_true, Bool.not_eq_true', refOk, beq_iff_eq] at h2
    rw [h2.2.1]
    exact (checkChunks_iff _ _).mp h2.2.2

/-- One logged request in the model: its logged prefill chunks, then its logged canvases with round values. -/
def replay {V : Type} (F G : PassFn V) (l : LogLine) (cs : List (List Nat × (Nat → V))) (A : Arena V) : Arena V :=
  runCanvases G l.block l.n cs (prefill F l.block l.prompt A l.chunks)

theorem line_inv {V : Type} {F G : PassFn V} (hF : Local F) (hG : Local G) {strict : Bool} {l : LogLine}
    (hok : lineOk strict l = true) {A : Arena V} (hinv : Inv F G l.block l.before A)
    (cs : List (List Nat × (Nat → V))) (hcs : cs.map Prod.fst = loggedCanvases l) :
    Inv F G l.block l.after (replay F G l cs A) := by
  have hrec : recordedOk l = true := by simp only [lineOk, Bool.and_eq_true] at hok; exact hok.1
  obtain ⟨hb, hwf, hk, hafter, hlen⟩ := recordedOk_spec hrec
  obtain ⟨_, _, hk1, hk2⟩ := kept_spec hwf hk
  have hc := record_inv_core hF hG hb hinv hk1 hk2
    (fun s hs => ⟨(List.mem_filter.mp hs).1, by simpa using (List.mem_filter.mp hs).2⟩)
    (lineOk_tile hok) cs (fun c hc => hlen c.1 (hcs ▸ List.mem_map_of_mem hc))
  rw [hafter, ← hcs]
  exact hc.2

/-- The GPU arena follows the model along the log: each request's transition is `replay` with some round values,
unless the next line starts from an empty provenance. -/
def ModelTrace {V : Type} (F G : PassFn V) : List (Arena V × LogLine) → Prop
  | [] => True
  | [_] => True
  | (A, l) :: (A', l') :: rest =>
    (l'.before = [] ∨
      ∃ cs : List (List Nat × (Nat → V)), cs.map Prod.fst = loggedCanvases l ∧ A' = replay F G l cs A) ∧
      ModelTrace F G ((A', l') :: rest)

/-- **Binding.** In a log the checker accepts, whose first line's state satisfies the invariant (e.g. its `before`
is empty), and along which the arena follows the model, the invariant holds before every line. -/
theorem log_inv {V : Type} {F G : PassFn V} (hF : Local F) (hG : Local G) (strict : Bool) :
    ∀ (tr : List (Arena V × LogLine)), logOk strict (tr.map Prod.snd) = true →
      (∀ x ∈ tr.head?, Inv F G x.2.block x.2.before x.1) → ModelTrace F G tr →
      ∀ x ∈ tr, Inv F G x.2.block x.2.before x.1
  | [], _, _, _, x, hx => by simp at hx
  | [y], _, hh, _, x, hx => by
    simp only [List.mem_singleton] at hx; subst hx; exact hh _ rfl
  | (A, l) :: (A', l') :: rest, hok, hh, htr, x, hx => by
    simp only [List.map, logOk, Bool.and_eq_true] at hok
    obtain ⟨⟨hl, hc⟩, hrest⟩ := hok
    have h0 : Inv F G l.block l.before A := hh _ rfl
    have h1 : Inv F G l'.block l'.before A' := by
      rcases htr.1 with he | ⟨cs, hcs, hA⟩
      · rw [he]; exact inv_nil F G _ _
      · simp only [chainOk, Bool.or_eq_true, List.isEmpty_iff, Bool.and_eq_true, beq_iff_eq] at hc
        rcases hc with he | ⟨hb, hbl⟩
        · rw [he]; exact inv_nil F G _ _
        · rw [hb, hbl, hA]; exact line_inv hF hG hl h0 cs hcs
    rcases List.mem_cons.mp hx with rfl | hx
    · exact h0
    · exact log_inv hF hG strict ((A', l') :: rest) hrest (fun y hy => by
        simp only [List.head?_cons, Option.mem_def, Option.some.injEq] at hy; subst hy; exact h1) htr.2 x hx

/-- Theorem 1's prefill equality for every exact-mode rule line of an accepted log. -/
theorem log_exact_bitwise {V : Type} {F G : PassFn V} (hF : Local F) (hG : Local G) (strict : Bool)
    (tr : List (Arena V × LogLine)) (hok : logOk strict (tr.map Prod.snd) = true)
    (hh : ∀ x ∈ tr.head?, Inv F G x.2.block x.2.before x.1) (htr : ModelTrace F G tr) :
    ∀ x ∈ tr, ruleOk x.2 = true → x.2.mode = .exact → recordedOk x.2 = true → ∀ (A0 : Arena V) q, q < x.2.n →
      prefill F x.2.block x.2.prompt x.1 x.2.chunks q = prefill F x.2.block x.2.prompt A0 (chunks x.2.block 0 x.2.n) q := by
  intro x hx hr hm hrec A0 q hq
  have hinv := log_inv hF hG strict tr hok hh htr x hx
  obtain ⟨hb, _⟩ := recordedOk_spec hrec
  obtain ⟨pre, hqc, hw, _, hre, _, hpre⟩ := reuse_core hF hb hinv .exact (by decide) (Or.inl rfl) x.2.prompt
  simp only [ruleOk, Bool.and_eq_true, beq_iff_eq, LogLine.n] at hr hq ⊢
  rw [hr.2, hr.1, hm, hre, ← exact_grid hb hqc hw (Nat.zero_mod _)]
  exact hpre A0 q hq

/-- Theorem 2's prefill equality for every exact / extended rule line of an accepted log (extended: given `G = F`). -/
theorem log_reuse_refines {V : Type} {F G : PassFn V} (hF : Local F) (hG : Local G) (strict : Bool)
    (tr : List (Arena V × LogLine)) (hok : logOk strict (tr.map Prod.snd) = true)
    (hh : ∀ x ∈ tr.head?, Inv F G x.2.block x.2.before x.1) (htr : ModelTrace F G tr) :
    ∀ x ∈ tr, ruleOk x.2 = true → x.2.mode ≠ .off → (x.2.mode = .exact ∨ G = F) → recordedOk x.2 = true →
      checkChunks x.2.block x.2.n (passes x.2.before x.2.reused ++ x.2.chunks) = true ∧
      ∀ (A0 : Arena V) q, q < x.2.n → prefill F x.2.block x.2.prompt x.1 x.2.chunks q =
        prefill F x.2.block x.2.prompt A0 (passes x.2.before x.2.reused ++ x.2.chunks) q := by
  intro x hx hr hm hFG hrec
  have hinv := log_inv hF hG strict tr hok hh htr x hx
  obtain ⟨hb, _⟩ := recordedOk_spec hrec
  obtain ⟨pre, _, _, hk, hre, htile, hpre⟩ := reuse_core hF hb hinv x.2.mode hm hFG x.2.prompt
  simp only [ruleOk, Bool.and_eq_true, beq_iff_eq, LogLine.n] at hr ⊢
  simp only [passes]
  rw [hr.2, hr.1, hk, hre]
  exact ⟨(checkChunks_iff _ _).mpr htile, hpre⟩

end PrefixReuse
