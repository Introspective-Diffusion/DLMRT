"""Which K/V a DiffusionGemma request may take over from the previous request on the same engine.

The arena keeps whatever the previous request wrote. Every position's K/V came from one forward:

    prefill  a causal commit pass over one prompt chunk of up to 256 rows (the rest of its 256 rows zero tokens)
    commit   the causal re-encode of a canvas's 256 argmax tokens, run at the start of the next canvas
    canvas   the last canvas's denoise rounds: bidirectional, self-conditioned, over noise and samples

A causal pass writes at each row a function of the tokens up to that row and of the K/V before its first row. The
values also depend on the pass's rows and offset (the kernels' tiling and the MoE's token groups), so equal K/V takes
the same pass over the same tokens, not only the same prefix. Canvas K/V matches no causal pass and is never reused.

A prefill chunk's pass is its tokens followed by zero padding to 256 rows; a commit's pass is its canvas's 256 tokens.
Positions are reused segment by segment from 0, while each segment's tokens are the new prompt's:

    exact     prefill chunks on the 256 grid, each a pass a fresh request of the new prompt also runs: a whole chunk,
              or the last chunk when the new prompt ends where it ends (the same prompt again, as for several samples).
              The new request then prefills from where a fresh request's chunks begin, after the same K/V, so its K/V
              and its outputs are bitwise a fresh request's.
    extended  also committed canvases (whole: 256 tokens) and prefill chunks of any length after them. The remaining
              prefill starts off the 256 grid: the outputs are those of a fresh request prefilled with the same chunk
              boundaries (the reused segments' passes, then this request's `chunks`), not bitwise a fresh request's.
"""

from dataclasses import dataclass

MODES = ("off", "exact", "extended")
KINDS = ("prefill", "commit", "canvas")


@dataclass(frozen=True)
class Segment:
    start: int
    tokens: tuple  # the pass's token rows at [start, start + len(tokens)); a prefill chunk's zero padding is not kept
    kind: str

    @property
    def end(self):
        return self.start + len(self.tokens)


def check_chunks(chunks, n, block):
    """`chunks` [(offset, rows)] as a prefill schedule of [0, n): contiguous from 0, 1 <= rows <= block."""
    at = 0
    for offset, rows in chunks:
        if offset != at or not 1 <= rows <= block:
            raise ValueError(f"Prefill chunks must tile [0, {n}) in order, each 1..{block} rows: {chunks}")
        at += rows
    if at != n:
        raise ValueError(f"Prefill chunks must tile [0, {n}) in order, each 1..{block} rows: {chunks}")
    return list(chunks)


class Arena:
    """Provenance of the K/V arena after the last completed request: segments in position order from 0."""

    def __init__(self, block):
        self.block = block
        self.segments = []

    def clear(self):
        self.segments = []

    def reusable(self, ids, mode):
        """Positions [0, reused) whose K/V the request `ids` takes over under `mode`; a prefix of `self.segments`."""
        if mode not in MODES:
            raise ValueError(f"prefix reuse {mode!r}: expected one of {MODES}")
        if mode == "off":
            return 0
        reused = 0
        for s in self.segments:
            if s.start != reused or s.end > len(ids) or tuple(ids[s.start:s.end]) != s.tokens:
                break
            whole = len(s.tokens) == self.block
            if s.kind == "prefill":
                if mode == "exact" and (s.start % self.block or not (whole or s.end == len(ids))):
                    break
            elif s.kind != "commit" or mode == "exact" or not whole:
                break
            reused = s.end
        return reused

    def passes(self, reused):
        """The reused segments' passes as prefill chunks [(offset, rows)]: with this request's `chunks`, the
        schedule of the fresh request an `extended` reuse equals."""
        return [(s.start, len(s.tokens)) for s in self.kept(reused)]

    def kept(self, reused):
        """The segments covering [0, reused)."""
        out = [s for s in self.segments if s.end <= reused]
        if sum(len(s.tokens) for s in out) != reused:
            raise AssertionError("reused positions do not end on a segment boundary")
        return out

    def chunks(self, reused, n):
        """The prefill schedule after `reused` positions: chunks of up to 256 rows from `reused` to n."""
        return [(offset, min(self.block, n - offset)) for offset in range(reused, n, self.block)]

    def record(self, kept, ids, chunks, canvases):
        """After a completed request: `kept` segments, the prefill `chunks` it ran over `ids`, and its canvases'
        full argmax tokens, canvas k at len(ids) + 256 k. Every canvas but the last was committed."""
        n, b = len(ids), self.block
        segments = list(kept)
        segments += [Segment(offset, tuple(ids[offset:offset + rows]), "prefill") for offset, rows in chunks]
        for k, tokens in enumerate(canvases):
            if len(tokens) != b:
                raise ValueError("a canvas has 256 tokens")
            segments.append(Segment(n + k * b, tuple(tokens), "commit" if k + 1 < len(canvases) else "canvas"))
        at = 0
        for s in segments:
            if s.start != at or s.kind not in KINDS:
                raise AssertionError(f"arena segments must cover [0, end) in order: {s}")
            at = s.end
        self.segments = segments
