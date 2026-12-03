"""Synthetic DLMRT_DG_PREFIX_LOG lines at block 256, written the way GemmaEngine.generate and GemmaEngine._log
write them, with every decision made by the real prefix.py (loaded by path; it imports nothing but dataclasses).
No GPU: a canvas's tokens are a deterministic function of (prompt, effective prefill schedule), which is what
theorems 1 and 2 say the engine's outputs depend on.

    python3 gen.py            # writes gen_b256.jsonl (expected to pass) and gen_b256_mutants.jsonl

The mutants come in pairs: a setup line from a new engine, then a request served by a deliberately broken variant
of the rule or of `record` (`_expect: fail`).
"""

import importlib.util
import json
import pathlib
import random

HERE = pathlib.Path(__file__).resolve().parent
PREFIX = HERE.parents[2] / "dlmrt" / "models" / "diffusion_gemma" / "prefix.py"
spec = importlib.util.spec_from_file_location("prefix", PREFIX)
prefix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prefix)

B = 256
VOCAB = 262144


def segments(ss):
    return [{"start": s.start, "kind": s.kind, "tokens": list(s.tokens)} for s in ss]


class Engine:
    """GemmaEngine's host logic around the arena (generate + _log), with `arena` swappable for broken variants."""

    def __init__(self, mode, out, arena=None):
        self.mode, self.out = mode, out
        self.arena = arena or prefix.Arena(B)

    def generate(self, ids, max_new_tokens, prefill_chunks=None, note="", expect=None, tp=1, eos=True):
        b = self.block = self.arena.block
        canvases = (max_new_tokens + b - 1) // b
        if prefill_chunks is None:
            reused = self.arena.reusable(ids, self.mode)
            chunks = self.arena.chunks(reused, len(ids))
        else:
            reused, chunks = 0, prefix.check_chunks(prefill_chunks, len(ids), b)
        before, kept = list(self.arena.segments), self.arena.kept(reused)
        self.arena.clear()
        schedule = [(s.start, len(s.tokens)) for s in kept] + list(chunks)
        rng = random.Random(repr((ids, schedule)))
        written, generated = [], 0
        for _ in range(canvases):
            canvas = [rng.randrange(1, VOCAB) for _ in range(b)]
            written.append(canvas)
            generated += b
            if eos and rng.random() < 0.15 or generated >= max_new_tokens:  # EOS or the budget
                break
        self.arena.record(kept, ids, chunks, written)
        line = {"mode": self.mode, "block": b, "prompt": list(ids), "reused": reused,
                "chunks": [list(c) for c in chunks], "before": segments(before),
                "after": segments(self.arena.segments)}
        if expect:
            line["_expect"] = expect
        if note:
            line["_note"] = note
        for _ in range(tp):
            self.out.append(line)
        return written


def tokens(rng, n):
    return [rng.randrange(1, VOCAB) for _ in range(n)]


def reply(ids, written, rng):
    """The next turn's prompt: the prompt, the emitted tokens (EOS inside the last canvas), new user tokens."""
    emitted = [t for c in written[:-1] for t in c] + written[-1][:rng.randrange(1, B + 1)]
    return ids + emitted + tokens(rng, rng.randrange(1, 200))


def session(mode, out, rng, turns=8):
    e = Engine(mode, out)
    ids = tokens(rng, rng.randrange(1, 700))
    written = e.generate(ids, rng.choice([256, 512, 768]), note=f"{mode}: new engine")
    for t in range(turns):
        action = rng.choice(["same", "longer", "turn", "turn", "ref", "reset", "tp"])
        if action == "same":
            written = e.generate(ids, rng.choice([256, 512]), note="same prompt again")
        elif action == "longer":
            ids = ids + tokens(rng, rng.randrange(1, 400))
            written = e.generate(ids, rng.choice([256, 512]), note="longer prompt")
        elif action == "turn":
            ids = reply(ids, written, rng)
            written = e.generate(ids, rng.choice([256, 512, 768]), note="next turn")
        elif action == "ref":
            ids2 = reply(ids, written, rng)
            reused = e.arena.reusable(ids2, mode if mode != "off" else "extended")
            sched = e.arena.passes(reused) + e.arena.chunks(reused, len(ids2))
            ids, written = ids2, e.generate(ids2, 256, prefill_chunks=sched,
                                            note="reference: prefill_chunks = passes(reused) + chunks(reused, n)")
        elif action == "reset":
            e.arena.clear()  # reset_prefix
            written = e.generate(ids, 256, note="after reset_prefix")
        else:
            ids = reply(ids, written, rng)
            written = e.generate(ids, 512, note="next turn, logged by 2 TP ranks", tp=2)


class LooseExact(prefix.Arena):
    """Exact mode also admits an on-grid partial prefill chunk when the prompt goes on."""

    def reusable(self, ids, mode):
        reused = 0
        for s in self.segments:
            if s.start != reused or s.end > len(ids) or tuple(ids[s.start:s.end]) != s.tokens:
                break
            whole = len(s.tokens) == self.block
            if s.kind == "prefill":
                if mode == "exact" and s.start % self.block:
                    break
            elif s.kind != "commit" or mode == "exact" or not whole:
                break
            reused = s.end
        return reused


class CanvasToo(prefix.Arena):
    """Extended mode also admits the last canvas."""

    def reusable(self, ids, mode):
        reused = 0
        for s in self.segments:
            if s.start != reused or s.end > len(ids) or tuple(ids[s.start:s.end]) != s.tokens:
                break
            if s.kind != "prefill" and len(s.tokens) != self.block:
                break
            reused = s.end
        return reused


class ExactCommits(prefix.Arena):
    """Exact mode also admits committed canvases."""

    def reusable(self, ids, mode):
        return super().reusable(ids, "extended")


class CommitAll(prefix.Arena):
    """record marks every canvas a commit, the last included."""

    def record(self, kept, ids, chunks, canvases):
        super().record(kept, ids, chunks, canvases)
        self.segments = [prefix.Segment(s.start, s.tokens, "commit" if s.kind == "canvas" else s.kind)
                         for s in self.segments]


class Unchecked(prefix.Arena):
    """record without its assertions (a broken engine would not trip them)."""

    def record(self, kept, ids, chunks, canvases):
        n, b = len(ids), self.block
        segs = list(kept) + [prefix.Segment(o, tuple(ids[o:o + r]), "prefill") for o, r in chunks]
        segs += [prefix.Segment(n + k * b, tuple(t), "commit" if k + 1 < len(canvases) else "canvas")
                 for k, t in enumerate(canvases)]
        self.segments = segs


class FromZero(Unchecked):
    """Claims a reuse but prefills from 0 anyway."""

    def chunks(self, reused, n):
        return super().chunks(0, n)


class OffBoundary(Unchecked):
    """Reuses one position fewer than the rule (not a segment boundary)."""

    def reusable(self, ids, mode):
        r = super().reusable(ids, mode)
        return r - 1 if r else r

    def kept(self, reused):
        return [s for s in self.segments if s.end <= reused]


def mutants(out, rng):
    def pair(arena_cls, mode, first, second_of, max_new, note):
        good = Engine(mode, out)
        written = good.generate(first, max_new, note=f"setup for: {note}", eos=False)
        bad = Engine(mode, out, arena_cls(B))
        bad.arena.segments = list(good.arena.segments)
        bad.generate(second_of(first, written), 256, note=note, expect="fail")

    a = tokens(rng, 300)  # chunks [0, 256) + [256, 300)
    pair(LooseExact, "exact", a, lambda ids, w: ids + tokens(rng, 100), 256,
         "exact admits the partial chunk [256, 300) for a longer prompt")
    pair(CanvasToo, "extended", a, lambda ids, w: ids + w[0] + w[1] + tokens(rng, 30), 512,
         "extended admits the last canvas")
    pair(ExactCommits, "exact", tokens(rng, 512), lambda ids, w: ids + w[0] + tokens(rng, 30), 512,
         "exact admits a committed canvas")
    pair(CommitAll, "exact", a, lambda ids, w: ids, 256, "the last canvas recorded as a commit")
    pair(FromZero, "exact", tokens(rng, 600), lambda ids, w: ids + tokens(rng, 50), 256,
         "claims a reuse but prefills from 0")
    pair(OffBoundary, "exact", tokens(rng, 600), lambda ids, w: ids + tokens(rng, 50), 256,
         "reused ends inside a segment")
    # chain break: the next line's before is not the previous after
    e = Engine("extended", out)
    w = e.generate(a, 512, note="setup for: chain break", eos=False)
    s = e.arena.segments
    e.arena.segments = s[:-1] + [prefix.Segment(s[-1].start, (s[-1].tokens[0] + 1,) + s[-1].tokens[1:], s[-1].kind)]
    e.generate(a + w[0] + tokens(rng, 10), 256, note="before is not the previous line's after", expect="fail")


def main():
    rng = random.Random(20261203)
    out = []
    for mode in ("exact", "extended", "off", "extended", "exact"):
        session(mode, out, rng)
    bad = []
    mutants(bad, rng)
    for name, lines in (("gen_b256.jsonl", out), ("gen_b256_mutants.jsonl", bad)):
        with open(HERE / name, "w") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")
        print(f"{name}: {len(lines)} lines, reusing {sum(1 for l in lines if l['reused'])}, "
              f"positions reused {sum(l['reused'] for l in lines)}")


if __name__ == "__main__":
    main()
