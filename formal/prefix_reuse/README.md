# Prefix reuse in DiffusionGemma, in Lean 4

A Lean 4 model of the K/V prefix-reuse rules in `dlmrt/models/diffusion_gemma/prefix.py` and of how
`GemmaEngine` (`engine.py`) writes the K/V arena. It proves what `exact` and `extended` reuse equal, and it
includes a log checker (`prefixcheck`) that runs the same Lean definitions over `DLMRT_DG_PREFIX_LOG` lines.

The project uses core Lean 4.36 only: no Mathlib, no `sorry`, no `native_decide`, no axioms of its own. Every one
of the 110 theorems depends only on Lean's standard `propext`, `Quot.sound` and `Classical.choice`. A clean
`lake build` (library and executable) takes about 3.5 s on an M-series Mac, CPU only.

```
./check.sh          # clean build + timing, axiom audit of every theorem, sorry/axiom scan, line counts, checker demo
./check.sh --regen  # also regenerates the block-256 fixtures from the real prefix.py
```

## What is proved

Throughout, `F` is the prefill pass, `G` the commit pass inside the carry graph and `D` a canvas's denoise loop.
`Inv F G block segs A` is the provenance invariant: the segments tile `[0, end)`, and every `prefill` (resp. `commit`)
segment holds the values its pass `F` (resp. `G`) produced after the segments before it. `canvas` segments are
unconstrained.

| # | Theorem (file) | Statement |
|---|---|---|
| 1 | `exact_reuse_bitwise` (Reuse) | Given `Local F`, `Local G`, `DLocal D`, `0 < block` and `Inv F G block segs A`, `serve … .exact segs A ids` equals a fresh request `serve … .off [] A0 ids` for **any** arena contents `A0`. The equality covers the K/V on `[0, n)` after the prefill, every canvas (tokens and round values), the final arena on `[0, n + 256·canvases)`, and the recorded segments. |
| 2 | `extended_reuse_refines`, `reuse_refines` (Reuse) | The same hypotheses, plus **`G = F`** for `extended` (`reuse_refines`: `mode = exact ∨ G = F`). Then `check_chunks` accepts `passes(reused) ++ chunks(reused, n)`, and the request equals `serveRef` with that schedule (`generate(prefill_chunks=…)`) on any `A0`. The equality covers the K/V on `[0, n)`, the canvases, the final arena, and the recorded segments' offsets and tokens. |
| 3 | `record_inv` (Model); also `record_inv_ref`, `serve_inv`, `session_inv` | `Inv` before a request, under any mode and any (adversarial) round values, gives: `kept`'s assertion passes, `record`'s checks pass, and `Inv` holds for the segments `record` stores. Those segments are the kept ones, the new prefill chunks, the committed canvases (`commit`) and the last canvas (`canvas`). The same holds for reference runs, for `serve`d requests, and along any session from an empty provenance. |
| 4 | `canvas_not_reusable` (Counter) | Start from the state a real request leaves, which satisfies `Inv`. A rule that also admitted the `canvas` segment would reuse all of the next prompt. The K/V it keeps at position 1 differs from what **every** prefill schedule of that prompt produces from **any** arena, and the request's canvas comes out different. The real rule reuses only the prompt. |
| 5 | `partial_chunk_exact_counterexample`, `rule_condition_exact`, `pad_slice_eq_iff`, `same_chunk_iff`, `fresh_chunk_at`, `pass_values_iff` (Counter) | Admitting a partial chunk in `exact` mode for a longer prompt keeps the pass over `[3, 0]`. A fresh request runs `[3, 4]` there, from any arena, and gets a different value. In general, take an on-grid chunk `(o, r)`. If it is whole or ends at `n` (the rule's condition), the fresh request runs the same pass at `o`: same rows and the same padded input. Otherwise the padded inputs are equal **iff** the prompt's next `min(256, n−o) − r ≥ 1` tokens are all the padding token 0. Two padded inputs give equal rows for every `Local` pass iff they are equal. |
| 6 | `nonvacuous_reuse`, `w_exact_same`, `w_exact_longer`, `w_extended_turn`, `w_extended_not_fresh`, `w_inv_not_trivial`, `carry_commit_needed` (Witness) | Block 4, a prefix-dependent `F` and an arena-reading `D`. Exact reuse of the same prompt reuses all 6 positions, including the partial chunk. A longer prompt reuses the whole chunk (4). Extended reuse of a continuation reuses 10 positions, the committed canvas included. Theorems 1 and 2 are instantiated on exactly these states, and the extended reference differs from a fresh request. Relabelling the last canvas `commit` falsifies `Inv`. With `G ≠ F`, extended reuse of a commit breaks theorem 2's conclusion. |
| 7 | `reusablePy_eq`, `reusable_sound_maximal` (Rule) | `reusablePy` transcribes `Arena.reusable` line by line (a `for` loop with `break`) and is proved equal to the recursive `reusable`. `reusable` returns the end of a prefix of the segments in which every segment qualifies after the ones before it. The next segment does not qualify, and every qualifying prefix is a prefix of it. |
| — | `log_inv`, `log_exact_bitwise`, `log_reuse_refines` (Log) | **Binding to logs.** Take a log `prefixcheck` accepts, whose first state satisfies `Inv` (e.g. `before = []`), along which the GPU arena follows the model (`ModelTrace`). Then `Inv` holds before every line, every exact rule line satisfies theorem 1's prefill equality, and every exact or extended rule line satisfies theorem 2's (extended given `G = F`). |

Theorem 1 does not need `G = F`: exact reuse never takes a commit.

## The model and the code

| Lean (`PrefixReuse/`) | dlmrt |
|---|---|
| `Segment`, `Kind`, `Mode`, `slice` (Rule) | `prefix.py`: `Segment` (l.32), `KINDS`/`MODES`, `ids[a:b]` |
| `reusablePy` / `reusable`, `admits` | `prefix.py: Arena.reusable` (l.64–81) |
| `kept`, `keptOk`, `passes`, `chunks`, `checkChunks` | `Arena.kept` (l.88), `Arena.passes` (l.83), `Arena.chunks` (l.95), `check_chunks` (l.42) |
| `recordSegs`, `chunkSegs`, `canvasSegs`, `recordOk` | `Arena.record` (l.99–114); canvas `k` at `n + 256k`, `commit` unless last |
| `Arena V = Nat → V` | the K/V cache: all layers and ranks at one position |
| `runPass F block A o (pad block x)` | `engine.py: _commit` (l.114) = `model.forward(causal=True)` over `self.canvas` with `start = o`, `end = o + 256`. It writes `[o, o+256)`; each layer's `qkv_rope` writes the rows' K/V before attention reads `[0, end)` (`model.py:forward/layer`, l.223–253) |
| `prefill F` with `pad` | `engine.py: _prefill` (l.157–166): `canvas.zero_()`, the chunk's tokens, `start/end`, `graphs["commit"].replay()` |
| `runPass G …` in `runCanvases` / `genCanvases` | `engine.py: _carry` (l.119): the previous canvas's commit inside the `carry` graph, a separate capture |
| `write block A o v` (arbitrary `v`) | `engine.py: _round` (l.93): the bidirectional canvas forward's K/V at `[o, o+256)` |
| `D A o k` (`Denoise`) | the whole block graph of canvas `k` (`begin` → WHILE `round`): argmax tokens and the K/V its rounds leave |
| `genCanvases … fuel …`, `stop` | `generate`'s canvas loop (l.209–228): `canvases = ceil(max_new_tokens/256)`, EOS / budget `break` |
| `serve` / `runRequest` | `generate` (l.173–233) with `prefill_chunks=None`: `reusable` → `chunks` → `kept` → `clear` → prefill → canvases → `record` |
| `serveRef` | `generate(prefill_chunks=…)`: `reused = 0`, `check_chunks` |
| `LogLine`, `lineOk`, `chainOk` (Log); `Main.lean` | `engine.py: _log` (l.235–242): `{mode, block, prompt, reused, chunks, before, after}` |

The model places canvas `k`'s commit right after canvas `k`'s rounds, if another canvas follows. The engine runs it
at the start of canvas `k+1`'s graph. These are the same sequence of arena writes: between the two graphs the host
only copies tokens (l.213–228). In both, the last canvas is never committed.

## Assumptions and trusted base

**Explicit Lean hypotheses** (each is satisfied by the concrete witnesses, so none is vacuous):

- `Local F`, `Local G` (assumption P). Each row a pass writes is a function of the arena **below its offset**, the
  offset, and the 256 padded tokens. This is what "the same pass after the same K/V" means. It is not
  causal row-independence and not a floating-point model: rows may depend on each other and on the padding (MoE
  token groups, tiling), and `rows` is not an input, because the commit graph has none. Support in the code:
  - the causal path ignores `leftpad` (`attention.py:__call__`, l.62/64);
  - FA3's causal schedule depends only on `(rows, end)` (l.46);
  - every forward writes its own rows' K/V before reading them.
- `DLocal D` (assumption D, used only for "later steps are identical"): a canvas's tokens and K/V are a function of
  the arena below its offset, plus the seed and ordinal fixed in `D`. Per-canvas state is reset at step 0
  (`kernels.py`: `sc_probs` masks `step > 0`, adaptive temperature `first`), but that is not verified here.
- `G = F`, for `extended` only: the commit inside the `carry` graph computes the same function as the `commit`
  graph `_prefill` replays. They are captured from the same `_commit` but are separate CUDA graphs.
  `carry_commit_needed` shows the assumption is load-bearing.
- `0 < block`. The engine's block is 256.

**Engine facts assumed, not checked by Lean:**

1. Determinism: the same graph on the same inputs gives the same bits, run to run. This includes the
   deterministic MoE tactics and the rank-ordered TP reduction (`docs/architecture.md`).
2. No other writes to the arena: nothing between requests or between graphs writes K/V outside the windows
   modeled here. Graph capture runs before the arena provenance starts empty (`engine.py` l.84–85).
3. Exceptions are unmodeled. Note that `generate` calls `arena.clear()` before running (l.199), so a failed request
   leaves an empty provenance; `Inv` of `[]` holds trivially, and the checker accepts `before = []` as a reset.
4. The provenance-to-values link is the model itself: `ModelTrace` (each request's arena transition is its logged
   chunks and canvases) is what a real arena must satisfy for `log_inv` to apply.

**Unverified glue:** `Main.lean` (JSON via core `Lean.Json`, diagnostics, skipping identical consecutive lines,
the `_expect`/`_note` fixture keys) and the Lean compiler for the executable. The verdict itself is the verified
`lineOk`/`chainOk`.

**Python → Lean transcription:**

- `reusablePy` is proved equal to `reusable`.
- `chunks`, `kept`, `record` and `check_chunks` are transcribed by hand. They are cross-checked by
  `fixtures/gen.py`, which drives the **real** `prefix.py` (loaded by path) the way `generate`/`_log` do. The Lean
  checker accepts all 44 distinct block-256 lines it produces, with 21 reusing (16,422 positions, 6 committed
  canvases).

## The log checker

```
lake build
./.lake/build/bin/prefixcheck [--strict] LOG.jsonl...
```

Per line, it checks:

- **The rule:** `reused == reusable(before, prompt, mode)` and `chunks == chunks(reused, n)`. Without `--strict`,
  a reference line (`reused == 0` and `check_chunks` accepts `chunks`, i.e. `generate(prefill_chunks=…)`) also
  passes; the log does not say which call wrote a line.
- **The record:**
  - `before` tiles `[0, end)` with segments of 1..block tokens;
  - `kept`'s assertion holds;
  - `after == record(kept(before, reused), prompt, chunks, canvases)` for the canvases `after` lists, with at least
    one canvas, each of `block` tokens, at `n + block·k`, `commit` but the last, which is `canvas`;
  - `record`'s checks pass.
- **The chain:** `before` is the previous line's `after` (same block), or `[]` (new engine, `reset_prefix`, failed
  request). A file's first line with a non-empty `before` is flagged.

Exact consecutive duplicates are skipped: under TP every rank appends the same line, because `_log` has no rank
guard. The exit code is 0 iff every line's verdict is its `_expect` (default `pass`).

Demo (`./check.sh`, all verdicts as expected):

| Fixture | Lines | Result |
|---|---|---|
| `small_pass.jsonl` (hand-written, block 4) | 9 (+1 TP duplicate) | 9 pass: exact same prompt (6 reused), longer prompt (4), extended next turn reusing a commit (9), a reference line, off |
| `small_fail.jsonl` | 13 | 4 setup lines pass. 9 fail, each for its reason: exact partial chunk, canvas reused, last canvas recorded as commit, gap, chain break, 3-token canvas, wrong tokens, exact reusing a commit, skipped first chunk |
| `gen_b256.jsonl` (real `prefix.py`, block 256) | 44 (+7 TP duplicates) | 44 pass (39 rule, 5 reference, 21 reusing) |
| `gen_b256_mutants.jsonl` (broken variants of the rule or `record`) | 14 | 7 setup lines pass. All 7 mutants fail: loose exact, canvas admitted, exact admits commit, commit-for-canvas, prefill from 0, off-boundary reuse, chain break |

`--strict` additionally rejects the reference line in `small_pass.jsonl`.

## Size

| File | Lines (total / code) | Theorems |
|---|---|---|
| `PrefixReuse/Rule.lean` | 280 / 192 | 8 |
| `PrefixReuse/Model.lean` | 657 / 499 | 50 |
| `PrefixReuse/Reuse.lean` | 268 / 218 | 15 |
| `PrefixReuse/Counter.lean` | 246 / 164 | 18 |
| `PrefixReuse/Witness.lean` | 134 / 84 | 12 |
| `PrefixReuse/Log.lean` | 177 / 125 | 7 |
| `Main.lean` (checker glue) | 185 / 159 | 0 |

Total: 1,947 lines (1,441 code), 110 theorems. `check.sh` recomputes these numbers.

## Checked against GPU logs

`prefixcheck` over the `DLMRT_DG_PREFIX_LOG` files of `benchmarks/prefix_reuse.py` on one B200 (ORL checkpoint;
8 samples of a 2,613-token prompt and an 8-turn agent chat per mode):

| Run | Lines | Pass | Rule lines reusing | Reused positions | Reused commits |
|---|---:|---:|---:|---:|---:|
| BF16 | 57 | 57 | 21 | 88,638 | 0 |
| NVFP4 + FP8 KV | 57 | 57 | 21 | 88,600 | 0 |
| NVFP4, thinking on | 41 | 41 | 14 | 70,207 | 0 |

Every line passes; `--strict` rejects only the 7 per run that are `prefill_chunks=` reference requests, as designed.
No committed canvas was ever reused: the chat template re-renders assistant turns, so `extended` gains only the
previous prompt's last chunk over `exact`.
