import PrefixReuse.Model

/-!
# Theorems 1 and 2: what a reusing request equals

`serve … .exact` is bitwise a fresh request (`serve … .off []`, i.e. an engine with no provenance, on any arena
contents): the K/V after the prefill on `[0, n)`, every canvas (tokens and round values), the final arena on
`[0, n + 256 · canvases)` and the recorded segments.

`serve … mode` for `exact` / `extended` equals `serveRef` with `passes(reused) ++ chunks(reused, n)` (the engine's
`generate(prefill_chunks=…)`), which `check_chunks` accepts; the recorded segments agree in offsets and tokens
(a reused commit is recorded as a commit, the reference records a prefill chunk: the same pass).
-/

namespace PrefixReuse

variable {V : Type} {F G : PassFn V} {block : Nat}

/-- A segment's position and tokens (its pass), without its kind. -/
def Segment.content (s : Segment) : Nat × List Nat := (s.start, s.tokens)

theorem kindOk_not_canvas {mode : Mode} {ids : List Nat} {s : Segment} (h : KindOk block mode ids s) :
    s.kind ≠ .canvas := by
  cases mode with
  | off => exact absurd h id
  | exact => intro hc; have := h.1; rw [hc] at this; cases this
  | extended =>
    intro hc
    rcases h with h | h
    · rw [hc] at h; cases h
    · have h1 := h.1; rw [hc] at h1; cases h1

theorem qualChain_not_canvas {mode : Mode} {ids : List Nat} : ∀ {pre : List Segment} {pos : Nat},
    QualChain block mode ids pos pre → ∀ s ∈ pre, s.kind ≠ .canvas
  | [], _, _, s, hs => by simp at hs
  | t :: ts, _, hq, s, hs => by
    rcases List.mem_cons.mp hs with rfl | hs
    · exact kindOk_not_canvas hq.1.2.2.2
    · exact qualChain_not_canvas hq.2 s hs

theorem qualChain_mem {mode : Mode} {ids : List Nat} : ∀ {pre : List Segment} {pos : Nat},
    QualChain block mode ids pos pre → ∀ s ∈ pre, ∃ p, Qualifies block mode ids p s
  | [], _, _, s, hs => by simp at hs
  | t :: ts, pos, hq, s, hs => by
    rcases List.mem_cons.mp hs with rfl | hs
    · exact ⟨pos, hq.1⟩
    · exact qualChain_mem hq.2 s hs

/-- The reused segments hold their passes' values under `F`: exact reuse takes prefill chunks only; extended reuse
also takes commits, whose pass is `G`, so it needs `G = F`. -/
theorem chain_holds {segs : List Segment} {A : Arena V} (hinv : Inv F G block segs A) {mode : Mode}
    {ids : List Nat} {pre : List Segment} {pos : Nat} (hq : QualChain block mode ids pos pre)
    (hsub : ∀ s ∈ pre, s ∈ segs) (hFG : mode = .exact ∨ G = F) : ∀ s ∈ pre, Holds F block A s := by
  intro s hs
  obtain ⟨p, hqs⟩ := qualChain_mem hq s hs
  have hk := hqs.2.2.2
  have hi := hinv.2 s (hsub s hs)
  cases mode with
  | off => exact absurd hk id
  | exact => exact hi.1 hk.1
  | extended =>
    rcases hFG with h | h
    · cases h
    · rcases hk with hk | hk
      · exact hi.1 hk
      · rw [← h]; exact hi.2 hk.1

/-- The reused segments' passes reproduce the reused positions from any arena. -/
theorem passes_reproduce (hF : Local F) {A : Arena V} {mode : Mode} {ids : List Nat} :
    ∀ {pre : List Segment} {pos : Nat}, QualChain block mode ids pos pre → WF block pos pre →
      (∀ s ∈ pre, Holds F block A s) → ∀ (A0 : Arena V), (∀ q, q < pos → A0 q = A q) →
        ∀ q, q < endFrom pos pre → prefill F block ids A0 (pre.map Segment.pass) q = A q
  | [], _, _, _, _, _, h0, q, hq => h0 q hq
  | s :: ss, pos, hq, hw, hh, A0, h0, q, hlt => by
    simp only [List.map_cons, Segment.pass, prefill]
    obtain ⟨⟨hs1, _, hs3, _⟩, hq'⟩ := hq
    obtain ⟨_, _, hw3, hw'⟩ := hw
    refine passes_reproduce hF hq' hw' (fun t ht => hh t (List.mem_cons_of_mem _ ht)) _ ?_ q hlt
    intro q' hq''
    by_cases hlo : q' < s.start
    · rw [runPass_below hlo]; exact h0 q' (by omega)
    · have hin : q' < s.start + block := by simp only [Segment.end] at hq''; omega
      rw [runPass_in (by omega) hin]
      have hsl : slice ids s.start (s.start + s.tokens.length) = s.tokens := hs3
      rw [hsl, hh s (List.mem_cons_self ..) q' (by omega) hq'']
      exact hF A0 A s.start _ q' (fun q'' h'' => h0 q'' (by omega))

theorem passes_tile {mode : Mode} {ids : List Nat} : ∀ {pre : List Segment} {pos : Nat},
    QualChain block mode ids pos pre → WF block pos pre →
      ChunksTile block pos (endFrom pos pre) (pre.map Segment.pass)
  | [], _, _, _ => rfl
  | s :: ss, pos, hq, hw => by
    have ih := passes_tile hq.2 hw.2.2.2
    have he : s.end = pos + s.tokens.length := by simp only [Segment.end, hq.1.1]
    rw [he] at ih
    exact ⟨hq.1.1, hw.2.1, hw.2.2.1, by simpa [endFrom, he, Segment.pass] using ih⟩

theorem chunkSegs_append (ids : List Nat) (cs ds : List (Nat × Nat)) :
    chunkSegs ids (cs ++ ds) = chunkSegs ids cs ++ chunkSegs ids ds := List.map_append ..

theorem chunkSegs_passes_content {mode : Mode} {ids : List Nat} : ∀ {pre : List Segment} {pos : Nat},
    QualChain block mode ids pos pre →
      (chunkSegs ids (pre.map Segment.pass)).map Segment.content = pre.map Segment.content
  | [], _, _ => rfl
  | s :: ss, _, hq => by
    have ih := chunkSegs_passes_content hq.2
    have hs : slice ids s.start (s.start + s.tokens.length) = s.tokens := hq.1.2.2.1
    simpa [chunkSegs, Function.comp_def, Segment.pass, Segment.content, hs] using ih

theorem chunkSegs_passes_exact {ids : List Nat} : ∀ {pre : List Segment} {pos : Nat},
    QualChain block .exact ids pos pre → chunkSegs ids (pre.map Segment.pass) = pre
  | [], _, _ => rfl
  | ⟨st, tk, kd⟩ :: ss, _, hq => by
    have ih := chunkSegs_passes_exact hq.2
    simp only [chunkSegs] at ih ⊢
    simp only [List.map_cons, Segment.pass, List.cons.injEq]
    have hk : kd = .prefill := hq.1.2.2.2.1
    have hs : slice ids st (st + tk.length) = tk := hq.1.2.2.1
    rw [hk, hs]
    exact ⟨rfl, ih⟩

/-- Exact-mode reused segments are the first chunks of a fresh request's 256-row grid. -/
theorem exact_grid (hb : 0 < block) {ids : List Nat} : ∀ {pre : List Segment} {pos : Nat},
    QualChain block .exact ids pos pre → WF block pos pre → pos % block = 0 →
      pre.map Segment.pass ++ chunks block (endFrom pos pre) ids.length = chunks block pos ids.length
  | [], _, _, _, _ => rfl
  | s :: ss, pos, hq, hw, hmod => by
    obtain ⟨⟨hs1, hs2, _, _, _, hs5⟩, hq'⟩ := hq
    obtain ⟨_, hw2, hw3, hw'⟩ := hw
    simp only [Segment.end] at hs2 hs5
    conv => rhs; rw [chunks_cons hb (by omega)]
    simp only [List.map_cons, Segment.pass, List.cons_append, endFrom, hs1]
    by_cases hwhole : s.tokens.length = block
    · have hmin : min block (ids.length - pos) = s.tokens.length := by omega
      rw [hmin]
      have he : s.end = pos + block := by simp only [Segment.end, hs1, hwhole]
      have ih := exact_grid hb hq' hw' (by rw [he]; simp [Nat.add_mod_right, hmod])
      rw [he] at ih
      rw [he, ih]
    · have hend : s.start + s.tokens.length = ids.length := by omega
      have hmin : min block (ids.length - pos) = s.tokens.length := by omega
      rw [hmin]
      cases ss with
      | nil =>
        simp only [List.map_nil, List.nil_append, endFrom, Segment.end]
        rw [chunks_nil (by omega), chunks_nil (by omega)]
      | cons t ts =>
        exfalso
        have h1 := hq'.1.1
        have h2 := hq'.1.2.1
        have h3 := hw'.2.1
        simp only [Segment.end] at h1 h2
        omega

/-- The facts both theorems use: the reuse decision's kept prefix, its passes' schedule, and the prefill
equality. -/
theorem reuse_core (hF : Local F) (hb : 0 < block) {segs : List Segment} {A : Arena V}
    (hinv : Inv F G block segs A) (mode : Mode) (hm : mode ≠ .off) (hFG : mode = .exact ∨ G = F) (ids : List Nat) :
    ∃ pre, QualChain block mode ids 0 pre ∧ WF block 0 pre ∧
      kept segs (reusable block segs ids mode) = pre ∧ reusable block segs ids mode = endFrom 0 pre ∧
      ChunksTile block 0 ids.length (pre.map Segment.pass ++ chunks block (endFrom 0 pre) ids.length) ∧
      ∀ (A0 : Arena V) q, q < ids.length →
        prefill F block ids A (chunks block (endFrom 0 pre) ids.length) q =
          prefill F block ids A0 (pre.map Segment.pass ++ chunks block (endFrom 0 pre) ids.length) q := by
  obtain ⟨pre, rest, h1, h2, h3, h4, h5, _, h7⟩ := reuse_kept hinv.1 mode ids
  have hq := h7 hm
  have hR : endFrom 0 pre ≤ ids.length := h3 ▸ h4
  have hhold : ∀ s ∈ pre, Holds F block A s :=
    chain_holds hinv hq (fun s hs => h1 ▸ List.mem_append_left _ hs) hFG
  refine ⟨pre, hq, h5, h2, h3, chunksTile_append (passes_tile hq h5) (chunks_tiles hb hR), ?_⟩
  intro A0 q hq'
  rw [prefill_append]
  exact prefill_congr hF _ _ (chunks_tiles hb hR)
    (fun q' hq'' => (passes_reproduce hF hq h5 hhold A0 (by simp) q' hq'').symm) q hq'

/-- **Theorem 1 (exact reuse is bitwise a fresh request).** If the arena satisfies the provenance invariant, a
request under `exact` reuse equals a fresh request of the same prompt (no provenance, any arena contents `A0`,
prefill from 0 on the 256 grid): the K/V on `[0, n)` after the prefill, then (given assumption D) every canvas's
tokens and round values, the final arena on `[0, n + 256 · canvases)` and the recorded segments. -/
theorem exact_reuse_bitwise (hF : Local F) (hG : Local G) {D : Denoise V} (hD : DLocal D)
    (stop : List (List Nat) → Bool) (fuel : Nat) (hb : 0 < block) {segs : List Segment} {A : Arena V}
    (hinv : Inv F G block segs A) (ids : List Nat) (A0 : Arena V) :
    let r := serve F G D stop block fuel .exact segs A ids
    let f := serve F G D stop block fuel .off [] A0 ids
    (∀ p, p < ids.length → prefill F block ids A r.chunks p = prefill F block ids A0 f.chunks p) ∧
    r.canvases = f.canvases ∧
    (∀ p, p < ids.length + block * r.canvases.length → r.arena p = f.arena p) ∧
    r.after = f.after := by
  obtain ⟨pre, hq, hw, hk, hr, _, hpre⟩ := reuse_core hF hb hinv .exact (by decide) (Or.inl rfl) ids
  have hgrid := exact_grid hb hq hw (Nat.zero_mod _)
  dsimp only [serve, runRequest]
  rw [hk, hr, reusable_off]
  have hpre' : ∀ q, q < ids.length → prefill F block ids A (chunks block (endFrom 0 pre) ids.length) q =
      prefill F block ids A0 (chunks block 0 ids.length) q := by
    rw [← hgrid]; exact hpre A0
  have hgen := genCanvases_congr (block := block) hG hD stop fuel ids.length 0 [] _ _ hpre'
  refine ⟨hpre', hgen, ?_, ?_⟩
  · intro p hp
    rw [← hgen]
    exact runCanvases_congr hG _ _ _ _ hpre' p hp
  · rw [hgen, ← hgrid]
    simp only [recordSegs, chunkSegs_append, chunkSegs_passes_exact hq, kept, List.filter_nil, List.nil_append]

/-- **Theorem 2 (reuse refines the reference schedule).** Under `exact` or `extended` reuse, a request equals the
reference request `generate(prefill_chunks = passes(reused) ++ chunks(reused, n))` on any arena contents `A0`;
`check_chunks` accepts that schedule. -/
theorem reuse_refines (hF : Local F) (hG : Local G) {D : Denoise V} (hD : DLocal D)
    (stop : List (List Nat) → Bool) (fuel : Nat) (hb : 0 < block) {segs : List Segment} {A : Arena V}
    (hinv : Inv F G block segs A) (mode : Mode) (hm : mode ≠ .off) (hFG : mode = .exact ∨ G = F)
    (ids : List Nat) (A0 : Arena V) :
    let r := serve F G D stop block fuel mode segs A ids
    let sched := passes segs r.reused ++ r.chunks
    let f := serveRef F G D stop block fuel sched [] A0 ids
    checkChunks block ids.length sched = true ∧
    (∀ p, p < ids.length → prefill F block ids A r.chunks p = prefill F block ids A0 sched p) ∧
    r.canvases = f.canvases ∧
    (∀ p, p < ids.length + block * r.canvases.length → r.arena p = f.arena p) ∧
    r.after.map Segment.content = f.after.map Segment.content := by
  obtain ⟨pre, hq, _, hk, hr, htile, hpre⟩ := reuse_core hF hb hinv mode hm hFG ids
  dsimp only [serve, serveRef, runRequest]
  simp only [passes]
  rw [hk, hr]
  have hgen := genCanvases_congr (block := block) hG hD stop fuel ids.length 0 [] _ _ (hpre A0)
  refine ⟨(checkChunks_iff _ _).mpr htile, hpre A0, hgen, ?_, ?_⟩
  · intro p hp
    rw [← hgen]
    exact runCanvases_congr hG _ _ _ _ (hpre A0) p hp
  · rw [hgen]
    simp only [recordSegs, chunkSegs_append, kept, List.filter_nil, List.nil_append, List.map_append,
      chunkSegs_passes_content hq]

/-- **Theorem 2** as stated for `extended`: needs the carry graph's commit to be the commit graph's pass (`G = F`). -/
theorem extended_reuse_refines (hF : Local F) {D : Denoise V} (hD : DLocal D) (stop : List (List Nat) → Bool)
    (fuel : Nat) (hb : 0 < block) {segs : List Segment} {A : Arena V} (hFG : G = F) (hinv : Inv F G block segs A)
    (ids : List Nat) (A0 : Arena V) :
    let r := serve F G D stop block fuel .extended segs A ids
    let sched := passes segs r.reused ++ r.chunks
    let f := serveRef F G D stop block fuel sched [] A0 ids
    checkChunks block ids.length sched = true ∧
    (∀ p, p < ids.length → prefill F block ids A r.chunks p = prefill F block ids A0 sched p) ∧
    r.canvases = f.canvases ∧
    (∀ p, p < ids.length + block * r.canvases.length → r.arena p = f.arena p) ∧
    r.after.map Segment.content = f.after.map Segment.content :=
  reuse_refines hF (hFG ▸ hF) hD stop fuel hb hinv .extended (by decide) (Or.inr hFG) ids A0

/-- A session: requests served one after another on one engine from an empty provenance. -/
def session (F G : PassFn V) (D : Denoise V) (stop : List (List Nat) → Bool) (block fuel : Nat) :
    List Segment → Arena V → List (Mode × List Nat) → List (Outcome V)
  | _, _, [] => []
  | segs, A, (mode, ids) :: rs =>
    let r := serve F G D stop block fuel mode segs A ids
    r :: session F G D stop block fuel r.after r.arena rs

/-- In any session from an empty provenance (`reset_prefix`, a fresh engine) every request's arena state satisfies
the invariant, so theorems 1 and 2 apply to every request. -/
theorem session_inv (hF : Local F) (hG : Local G) (hb : 0 < block) {D : Denoise V}
    (hDl : ∀ A o k, (D A o k).1.length = block) (stop : List (List Nat) → Bool) (fuel : Nat) :
    ∀ (reqs : List (Mode × List Nat)) (segs : List Segment) (A : Arena V), Inv F G block segs A →
      ∀ r ∈ session F G D stop block fuel segs A reqs, Inv F G block r.after r.arena
  | [], _, _, _, r, hr => by simp [session] at hr
  | (mode, ids) :: rs, segs, A, hinv, r, hr => by
    simp only [session, List.mem_cons] at hr
    have h := serve_inv hF hG hb hDl stop fuel hinv mode ids
    rcases hr with rfl | hr
    · exact h
    · exact session_inv hF hG hb hDl stop fuel rs _ _ h r hr

end PrefixReuse
