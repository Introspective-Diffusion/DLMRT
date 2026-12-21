# Shared prefix KV for batched DiffusionGemma

`BatchedGemmaEngine` can retain causal prompt KV across runs and let concurrent
requests read the same physical prefix pages. Enable it explicitly:

```python
from dlmrt.models.diffusion_gemma import ROLES
from dlmrt.models.diffusion_gemma.batched import BatchedGemmaEngine

engine = BatchedGemmaEngine.load(
    "DG_CKPT", ROLES["orl"], max_batch=4, max_seq_len=4096,
    blocks=(256,), prefix_cache=True, kv_block_size=256,
    # Optional physical capacity, in pages across all requests:
    # kv_num_blocks=32,
)
results = engine.run(tokenized_prompts, 256, concurrency=4, seed=1234)
print(engine.prefix_cache_metrics())
print([r.cached_tokens for r in results])
engine.clear_prefix_cache()  # between runs
```

This path is TP=1 and uses Triton attention, including on Hopper. The default
engine still uses its contiguous arenas. `paged_kv=True, prefix_cache=False`
uses page tables without reuse, as a control for measuring paging overhead.
A paged model is for `BatchedGemmaEngine`, not `GemmaEngine`. A single engine
instance executes one `run` call at a time; concurrency is inside that call.

## Ownership and execution

The pool uses vLLM V1's `KVCacheBlock` and intrusive `FreeKVCacheBlockQueue`
(vendored from v0.11.2 with attribution). Acquiring a cached page increments its
reference count and removes it from the free queue if necessary. A zero-reference
cached page remains available until an allocation evicts it. Active pages cannot
be evicted. Requests release their pages in reverse order, placing suffix pages
before their prefixes in the eviction queue.

Each request has a logical-to-physical page table shared by every layer.
The fused Q/K norm + RoPE kernel translates writes; attention translates reads.
Positions, causal masks, sliding windows and diffusion canvas masks still use
logical positions. The table's address stays fixed during CUDA graph replay;
request admission only copies new page IDs into it.

Before admission the host reserves the request's entire possible writable span,
including padding and the maximum generation budget. This keeps page ownership
stable throughout the device's WHILE loop. When the pool cannot admit a request,
existing requests continue and release capacity; if an empty batch cannot fit
the next request, `run` raises `MemoryError`. There is no preemption or offload.
Callback and request-validation failures release outstanding request leases.
Padding rows have a permanent private lease.

Only complete pages spanning complete causal prefill chunks are published.
Keys hash the parent key, token IDs and the prefill chunk length. A partial prompt
page, padded final chunk, committed generated canvas and denoised canvas are
never published. Consequently a cache hit ends on both a page boundary and a
prefill chunk boundary, and the entire writable suffix is private. This removes
the need for copying a shared tail page before writing it.

Publication happens at existing host launch boundaries, after GPU completion.
Requests admitted together on a cold cache compute their own prefixes; as in
V1's append-only block tables, these racing misses keep their page IDs. Later
admissions can share published pages even while their original owner is active.
Prefixes also survive completed requests and subsequent `run` calls. This is
not a mechanism for deduplicating an in-flight, unfinished prefill.

The pool belongs to one loaded model and trusted request domain. Clear it when
changing weights or cache isolation domains. There is no cross-process cache or
server tenant routing in this API.

## Numerics

Paging changes addresses, not attention arithmetic or masks. Kernel tests compare
paged and contiguous reads/writes bit for bit, including full and sliding layers,
split-KV, unaligned positions, negative commit-lane indices and shared prefixes.

Prefix reuse can change which requests execute prefill, their row buckets, and
the MoE token grouping. Under the repository's numerics policy this is an opt-in
**numerics-changing** feature: equal tokens and equal chunk boundaries alone do
not promise bit-identical generations at changing batch shapes. Single-request,
fixed-shape cold/warm identity has a dedicated checkpoint test. Concurrent
quality and performance should be compared across multiple seeds.

## Measured on one H100

BF16 ORL, 256-token canvases, TP=1, Triton attention. The synthetic workload has
a 2048-token shared document followed by a distinct short question, 32 requests,
four concurrent requests, and exactly 256 generated tokens per request.
Seeds 1234–1236, three repetitions per seed; throughput is the mean of seed
means, with sample standard deviation across those three means.

| Storage | Output tok/s | P50 / P95 request latency | Prompt tokens reused |
|---|---:|---:|---:|
| Upstream `8baf12e`, contiguous | 2586 ± 53 | 383 / 471 ms | 0% |
| Paged, no reuse | 2476 ± 48 | 400 / 490 ms | 0% |
| Prefix cache, cold | 4648 ± 64 | 195 / 359 ms | 86.4% |
| Prefix cache, warm | 5181 ± 77 | 183 / 268 ms | 98.8% |

Warm throughput is 2.00× upstream, cold throughput 1.80×. Paging alone costs
4.2% on this workload, so this remains opt-in. All 288 request records in each
mode have identical output tokens and denoise steps to the paged/no-reuse
control, with zero NaN positions. Warm-cache priming is excluded from throughput
and reported separately in the raw trials.

On a separate 256-question, eight-shot GSM8K workload, all four modes score
237/234/236 correct over seeds 1234/1235/1236 (92.06% mean). Warm throughput
is 1786 ± 35 tok/s versus upstream's 1161 ± 18, a 1.54× gain. Cold/warm each
retain 766/768 token identity; the two changed explanations keep the same
answers. This is a custom subset with no length-capped outputs, not the paper's
full accuracy protocol or a statistical equivalence claim.

Reducing the synthetic workload's page pool from 80 to 20 pages cuts allocated
KV from 4400 to 1100 MiB while retaining four-request concurrency. Total peak
allocated memory falls from 54.34 to 51.12 GiB. The uncached 20-page control
serializes admission. Different batch shapes change some outputs in this
capacity comparison; the detailed report includes token agreement and TPF.

The baseline runs the unmodified upstream source, with the same benchmark
runner and environment. Source manifests, per-request outputs, per-seed
measurements and reproduction details are in
[the measurement artifacts](../benchmarks/data/prefix-cache-h100/README.md).

## Reproducing measurements

Use the paper's BF16 ORL checkpoint on H100:
`yifanyu/DiffusionGemma-26B-A4B-it-ORL`, revision
`a5f9c6d23c585eefacf3986a12c3e809061f01ce`. Keep the decoder and seeds fixed.
The prefix workload is a serving microbenchmark, not one of the paper's accuracy
benchmarks.

```bash
for mode in contiguous paged cold warm; do
  DLMRT_DG_ATTENTION=triton python benchmarks/batched_prefix.py \
    --model DG_CKPT --mode "$mode" --prefix-tokens 2048 --groups 1 \
    --concurrency 4 --count 32 --max-new-tokens 256 \
    --seeds 1234 1235 1236 --repeats 3 --out "results/$mode"
done
```

Run each mode in a fresh process. Sweep concurrency (1, 2, 4), prefix length
(0, 512, 2048), and prefix groups (1, 4, request count). Compare against the
contiguous baseline and the paged/no-reuse control. For pressure tests lower
`--kv-num-blocks`, and report observed batch sizes and admission serialization.
For quality use `--problems` with chat-message JSONL rows and score the outputs
with the appropriate task scorer. `prefix_quality.py prepare` builds a fixed
eight-shot GSM8K workload from the public train/test JSONL files; the protocol
records source digests and held-out IDs. This custom protocol is separate from
the paper's accuracy evaluation.
`--reference results/paged/requests.jsonl` records token/step agreement.

Every run writes its settings, software/GPU information, prompt digest,
per-request tokens and denoise steps, and per-trial metrics. Model loading,
capture and JIT warmup are excluded from trials. Warm runs report priming cost
separately. Latency is measured from admission to completion; queued requests
are not included in that request latency. Throughput uses all trial wall time.
First-canvas latency uses the existing engine's within-launch interpolation and
is explicitly labeled an estimate, not an instrumented TTFT.

Report:

- Aggregate output tokens/s, requests/s, P50/P95/P99 request latency.
- First-canvas latency estimate, executed forwards, tokens per denoise forward,
  NaN count, per-seed output/step agreement and task accuracy when scored.
- Prompt-token hit rate (`reused_tokens / prompt_tokens`), request hit rate,
  evictions, peak unique active pages and peak shared references.
- Allocated KV bytes, peak allocated/reserved CUDA memory, and page-pool capacity.

`cached_blocks` counts entries in the prefix lookup index. `evictions` counts
hashed physical pages recycled, including duplicate pages from racing cold
misses. These counters need not change by the same amount.

`peak_shared_blocks * kv_block_size` counts token slots whose duplicate storage
was avoided at peak sharing. It is not a reduction in reserved GPU memory: a
fixed-size pool reserves the same bytes at zero and full occupancy. To demonstrate
allocated-memory savings, configure a smaller pool and compare achieved
concurrency/throughput against the larger contiguous arenas.

## Tests

```bash
python -m pytest tests/test_prefix_cache.py -q
compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 1 \
  python -m pytest tests/test_gemma_paged_kernels.py -q
export DLMRT_DG_ATTENTION=triton DLMRT_DG_CHECKPOINT=DG_CKPT
python -m pytest tests/test_gemma_prefix_engine.py -q
python -m pytest tests/test_gemma_prefix_modes.py -q
```

Run checkpoint test modules in separate processes on an 80GB GPU so multiple
BF16 model fixtures do not remain resident together.
