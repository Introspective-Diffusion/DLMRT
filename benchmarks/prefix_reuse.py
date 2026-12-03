"""DiffusionGemma prefix reuse on a checkpoint: outputs against fresh requests and the time saved.

    python benchmarks/prefix_reuse.py --model CKPT [--role orl] [--precision nvfp4] --out results/prefix.json

samples    one prompt, several seeds (a group of rollouts): `exact` reuse against fresh requests, token for token.
multiturn  an agent-style chat (a long system prompt, tool-result turns); the conversation is fixed by a fresh run,
           then replayed with `exact` (against the fresh outputs) and `extended` (against fresh requests prefilled on
           the same chunk boundaries). Prefill and first-canvas times per turn.
"""

import argparse
import json
import time
from pathlib import Path

TOOLS = "\n".join(f"- tool_{i}(path: str, depth: int) -> str: lists the entries under `path`, {i} levels deep, "
                  f"with sizes and modification times; errors are returned as text." for i in range(60))
SYSTEM = f"You are a coding agent. Think step by step and call tools when needed.\nTools:\n{TOOLS}"
TASK = "Find why the integration test in tests/test_io.py is flaky and propose a fix."


def timed(engine, ids, new, seed, **kw):
    first = []
    out = engine.generate(ids, new, seed=seed, stop_on_eos=True,
                          on_block=lambda block, steps, elapsed, frames: first.append(elapsed) if not first else None,
                          **kw)
    return out, {"prompt": len(ids), "reused": out.prefix_reused, "prefill_s": out.prefill_s,
                 "first_canvas_s": first[0], "elapsed_s": out.elapsed_s, "tokens": len(out.token_ids),
                 "steps": out.denoise_steps}


def samples(llm, args):
    engine = llm.engine
    ids = llm.encode(messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}],
                     thinking=args.thinking)
    seeds = list(range(args.seed, args.seed + args.samples))
    rows = []
    for mode in ("off", "exact"):
        engine.prefix_reuse = mode
        engine.reset_prefix()
        for s in seeds:
            out, row = timed(engine, ids, args.max_new_tokens, s)
            rows.append({"mode": mode, "seed": s, **row, "token_ids": out.token_ids})
    ref = {r["seed"]: r["token_ids"] for r in rows if r["mode"] == "off"}
    for r in rows:
        r["same_as_fresh"] = r.pop("token_ids") == ref[r["seed"]]
    return rows


def multiturn(llm, args):
    engine = llm.engine
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}]
    prompts, outputs = [], []
    engine.prefix_reuse = "off"
    for turn in range(args.turns):  # the conversation, fixed by fresh requests
        engine.reset_prefix()
        ids = llm.encode(messages=messages, thinking=args.thinking)
        out = engine.generate(ids, args.max_new_tokens, seed=args.seed + turn)
        prompts.append(ids)
        outputs.append(out.token_ids)
        messages += [{"role": "assistant", "content": llm.decode(out.token_ids)},
                     {"role": "user", "content": f"Tool result {turn}:\n" + "\n".join(
                         f"tests/io/case_{turn}_{i}.py  {1000 + 37 * i} bytes" for i in range(40))}]
    rows, references = [], []
    for mode in ("off", "exact", "extended"):
        engine.prefix_reuse = mode
        engine.reset_prefix()
        for turn, ids in enumerate(prompts):
            if mode == "off":
                engine.reset_prefix()
            expected = engine.arena.reusable(ids, mode)
            schedule = engine.arena.passes(expected) + engine.arena.chunks(expected, len(ids))
            out, row = timed(engine, ids, args.max_new_tokens, args.seed + turn)
            row.update(mode=mode, turn=turn, same_as_fresh=out.token_ids == outputs[turn])
            if mode == "extended":
                references.append((row, ids, schedule, out.token_ids))
            rows.append(row)
    # After the replay (each reference request overwrites the arena): fresh requests on the same chunk boundaries.
    for row, ids, schedule, tokens in references:
        engine.reset_prefix()
        ref = engine.generate(ids, args.max_new_tokens, seed=args.seed + row["turn"], prefill_chunks=schedule)
        row["same_as_reference"] = tokens == ref.token_ids
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--role", choices=["base", "orl"], default="orl")
    p.add_argument("--precision", choices=["bf16", "nvfp4"])
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--scenarios", default="samples,multiturn")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    from dlmrt import LLM

    llm = LLM(args.model, role=args.role, precision=args.precision)
    warm = llm.encode("Hi!")
    llm.engine.generate(warm, 256, stop_on_eos=False)
    result = {"model": args.model, "role": args.role, "precision": args.precision, "args": vars(args),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for name in args.scenarios.split(","):
        result[name] = {"samples": samples, "multiturn": multiturn}[name](llm, args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    for name in args.scenarios.split(","):
        for mode in ("off", "exact", "extended"):
            rows = [r for r in result[name] if r["mode"] == mode]
            if rows:
                print(f"{name:9s} {mode:8s} prefill {sum(r['prefill_s'] for r in rows):7.3f}s  first canvas "
                      f"{sum(r['first_canvas_s'] for r in rows):7.3f}s  reused {sum(r['reused'] for r in rows):7d}  "
                      f"same as fresh {sum(r['same_as_fresh'] for r in rows)}/{len(rows)}" +
                      (f"  same as reference {sum(r.get('same_as_reference', True) for r in rows)}/{len(rows)}"
                       if mode == "extended" else ""))


if __name__ == "__main__":
    main()
