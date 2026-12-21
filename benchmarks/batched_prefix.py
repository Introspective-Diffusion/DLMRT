"""Reproducible prefix-cache workload; run each storage mode in a fresh process.

Example (same arguments for every mode):
  DLMRT_DG_ATTENTION=triton python benchmarks/batched_prefix.py --model CKPT \
      --mode warm --prefix-tokens 2048 --concurrency 4 --count 32 --out results/warm

Modes: contiguous (original), paged (no reuse), cold (cache cleared before each
trial), warm (prime each distinct prefix before each trial; priming cost reported).
This is a serving microbenchmark, not a reproduction of the paper's accuracy
table. --problems accepts chat-message JSONL rows for a separate quality run.
"""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DLMRT_DG_ATTENTION", "triton")

import numpy as np
import torch
import triton
from transformers import AutoTokenizer

from dlmrt.entrypoints.bench.diffusion_gemma import chat_ids
from dlmrt.models.diffusion_gemma import ROLES
from dlmrt.models.diffusion_gemma.batched import BatchedGemmaEngine


def percentile(values):
    return {f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--mode", choices=("contiguous", "paged", "cold", "warm"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefix-tokens", type=int, default=2048)
    p.add_argument("--groups", type=int, default=1, help="distinct prefixes; count gives a no-sharing workload")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--canvas", type=int, default=256)
    p.add_argument("--page-size", type=int, default=256)
    p.add_argument("--kv-num-blocks", type=int)
    p.add_argument("--prefill", type=int)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seeds", type=int, nargs="+", default=[1234, 1235, 1236])
    p.add_argument("--problems", type=Path)
    p.add_argument("--reference", type=Path, help="requests.jsonl from the matching no-cache run")
    args = p.parse_args()
    if args.groups < 1 or args.count < 1 or args.repeats < 1 or args.prefix_tokens < 0:
        p.error("groups, count and repeats must be positive, prefix-tokens nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    source = [json.loads(line) for line in args.problems.read_text().splitlines() if line] if args.problems else None
    if source is not None and len(source) < args.count:
        p.error(f"--problems has {len(source)} rows, fewer than --count {args.count}")
    if source:
        prompts = [chat_ids(tokenizer, row["messages"]) for row in source[:args.count]]
    else:
        prompts = []
        for i in range(args.count):
            group = i % args.groups
            text = (f"Reference document {group}. Plants absorb sunlight and water. "
                    "Use the reference to answer the final question. ")
            unit = tokenizer.encode(text, add_special_tokens=False)
            prefix = (unit * (args.prefix_tokens // len(unit) + 1))[:args.prefix_tokens]
            tail = chat_ids(tokenizer, [{"role": "user", "content":
                f"Question {i}: What do plants need to grow? Answer in one sentence."}])
            prompts.append(prefix + tail)
    digest = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    decoder = dataclasses.replace(ROLES["orl"], stop_rule="renoise" if args.canvas == 256 else "freeze_argmax")
    started = time.perf_counter()
    storage = {} if args.mode == "contiguous" else dict(
        prefix_cache=args.mode in ("cold", "warm"), paged_kv=True,
        kv_block_size=args.page_size, kv_num_blocks=args.kv_num_blocks)
    # Contiguous also runs on the unmodified upstream checkout.
    engine = BatchedGemmaEngine.load(
        args.model, decoder, args.concurrency, max_seq_len=args.max_seq_len, blocks=(args.canvas,),
        prefill=args.prefill, **storage)
    load_s = time.perf_counter() - started
    environment = dict(python=platform.python_version(), torch=torch.__version__, triton=triton.__version__,
                       cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), load_and_capture_s=load_s,
                       prompt_sha256=digest, decoder=dataclasses.asdict(decoder))
    environment["packages"] = {}
    for name in ("transformers", "sgl-deep-gemm", "sglang-kernel", "apache-tvm-ffi"):
        try:
            environment["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            environment["packages"][name] = None
    root = Path(__file__).resolve().parents[1]
    sources = {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
               for f in sorted((root / "dlmrt").rglob("*")) if f.suffix in (".py", ".cu", ".cuh", ".cpp", ".h")}
    environment["source_sha256"] = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    (args.out / "source_manifest.json").write_text(json.dumps(sources, indent=2))
    try:
        environment["commit"] = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        environment["commit"] = None
    kv_bytes = sum(t.numel() * t.element_size() for t in engine.model.k + engine.model.v)
    environment["allocated_kv_bytes"] = kv_bytes
    settings = dict(vars(args))
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in settings.items()}
    (args.out / "settings.json").write_text(json.dumps(dict(settings=settings, environment=environment), indent=2))
    # Exclude model loading, CUDA graph capture and JIT warmup from trials.
    engine.run(prompts[:args.concurrency], min(args.max_new_tokens, args.canvas), stop_on_eos=False)
    reference = {}
    if args.reference:
        reference = {(x["seed"], x["repeat"], x["rid"]): x for x in
                     map(json.loads, args.reference.read_text().splitlines())}
        ref_settings = json.loads(args.reference.with_name("settings.json").read_text())
        if ref_settings["environment"]["prompt_sha256"] != digest:
            raise ValueError("reference run used different prompts")
    summaries = []
    with (args.out / "requests.jsonl").open("w") as records:
        for seed in args.seeds:
            for repeat in range(args.repeats):
                if hasattr(engine, "clear_prefix_cache"):
                    engine.clear_prefix_cache()
                prime_s = 0.0
                if args.mode == "warm":
                    # Prime the exact prompt distribution, using the same
                    # concurrency so the prefill chunk shape is unchanged.
                    t0 = time.perf_counter()
                    engine.run(prompts, args.canvas, seed=seed, stop_on_eos=False)
                    prime_s = time.perf_counter() - t0
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = engine.run(prompts, args.max_new_tokens, seed=seed, stop_on_eos=bool(source))
                torch.cuda.synchronize()
                wall_s = time.perf_counter() - t0
                tokens = sum(len(r.token_ids) for r in out)
                tpf = tokens / max(1, sum(sum(r.denoise_steps) for r in out))
                exact, compared = 0, 0
                for r in out:
                    row = dataclasses.asdict(r)
                    row.update(seed=seed, repeat=repeat, prompt_tokens=len(prompts[r.rid]),
                               text=tokenizer.decode(r.token_ids), first_canvas_estimate_s=engine.first_canvas_s(r),
                               finish_type="eos" if r.token_ids[-1] in engine.model.config.eos_token_ids else "length")
                    ref = reference.get((seed, repeat, r.rid))
                    if ref is not None:
                        row["token_identical"] = r.token_ids == ref["token_ids"]
                        row["steps_identical"] = r.denoise_steps == ref["denoise_steps"]
                        exact += row["token_identical"]
                        compared += 1
                    if source:
                        row["gold"] = source[r.rid].get("gold")
                    records.write(json.dumps(row) + "\n")
                records.flush()
                metrics = dict(seed=seed, repeat=repeat, wall_s=wall_s, prime_s=prime_s,
                               aggregate_tps=tokens / wall_s, requests_per_s=len(out) / wall_s,
                               output_tokens=tokens, tokens_per_denoise_forward=tpf,
                               request_latency_s=percentile([r.elapsed_s for r in out]),
                               first_canvas_estimate_s=percentile([engine.first_canvas_s(r) for r in out]),
                               peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                               peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                               cache=engine.prefix_cache_metrics() if hasattr(engine, "prefix_cache_metrics") else {},
                               nan_positions=engine.nan_positions(),
                               identity=dict(compared=compared, token_identical=exact),
                               forwards=sum(t["forwards"] for t in engine.trace),
                               graph_ms_per_forward=1000 * sum(t["graph_s"] for t in engine.trace) /
                               max(1, sum(t["forwards"] for t in engine.trace)),
                               observed_batch_sizes=sorted({t["n"] for t in engine.trace}),
                               mode_shares=engine.mode_shares())
                summaries.append(metrics)
                (args.out / "summary.json").write_text(json.dumps(summaries, indent=2))
                print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
