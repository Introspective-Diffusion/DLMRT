# H100 shared-prefix measurements

One H100 80GB HBM3, BF16 `yifanyu/DiffusionGemma-26B-A4B-it-ORL` at revision
`a5f9c6d23c585eefacf3986a12c3e809061f01ce`, TP=1, Triton attention, ORL
renoise decoder, 256-token canvases and pages. These are custom serving
workloads; they do not reproduce the paper's accuracy table.

`runs.tar.gz` contains settings, production-source SHA256 manifests, trial
summaries, request tokens/text/denoise steps, and quality scores. Extract it and
run `python benchmarks/prefix_report.py PATH` to check record completeness and
reproduce the tables and token comparisons. `validation.txt` records the test
commands and outcomes. `manifest.json` contains SHA256 digests for every
archived file. Only machine-local input/output paths in settings are replaced
with portable paths; measurement values, request records, and source hashes
are unchanged. No model weights are included.

## Shared document, four concurrent requests

Each of 32 prompts contains the same 2048-token document and a distinct question.
Each response has exactly 256 tokens (EOS stopping disabled). Seeds 1234, 1235,
1236; three repetitions per seed. The contiguous control is unmodified upstream
`8baf12e3e7f2291250f6434374b7becb9c5cab22`, running the same benchmark script.

| Mode | Output tok/s | P50 / P95 latency (ms) | Prompt hit rate | Forwards/trial | Graph ms/forward |
|---|---:|---:|---:|---:|---:|
| Upstream contiguous | 2585.6 ± 53.1 | 383 / 471 | 0% | 108.7 | 28.96 |
| Paged, no reuse | 2475.9 ± 48.1 | 400 / 490 | 0% | 108.7 | 30.20 |
| Cache, cold | 4648.0 ± 63.9 | 195 / 359 | 86.4% | 52.7 | 32.86 |
| Cache, warm | 5180.8 ± 77.3 | 183 / 268 | 98.8% | 44.7 | 34.76 |

Throughput is the mean of three seed means ± sample SD across seed means, after
averaging repetitions within each seed. Latencies are means of each trial's
percentiles, measured from admission to completion. They exclude queue wait;
throughput includes the whole trial wall time.

The warm result is 2.00× upstream; the cold result is 1.80×. Paging without reuse
costs 4.2% here. All 288 records per mode are token- and denoise-step-identical
to the paged control. Tokens per denoise forward are 59.81 in all four modes.
The gain comes from skipping prefill forwards. Graph ms/forward divides launch
wall time by executed forwards and mixes prefill and denoising; it is **not**
a fixed-state kernel latency comparison. Skipping relatively cheap prefill
raises that average even as total request time falls.

Every cold trial clears the cache. The first concurrent requests each compute
their prefix; later admissions can reuse published pages. Every warm trial
clears and primes the complete prompt set before timing. Priming takes 1.764 s
on average and is excluded from warm throughput. This is a steady-state result,
not a claim that priming pays off for a single batch.

## Prefix length, concurrency, and negative controls

| Shared prefix | Concurrency | Requests/trial | Paged tok/s | Warm tok/s | Warm / paged |
|---|---:|---:|---:|---:|---:|
| 0 | 4 | 32 | 5983.8 ± 428.5 | 5976.6 ± 405.9 | 1.00× |
| 512 | 4 | 32 | 4299.8 ± 501.0 | 5707.1 ± 715.7 | 1.33× |
| 2048 | 1 | 16 | 1215.4 ± 78.6 | 2493.1 ± 316.3 | 2.05× |
| 2048 | 2 | 16 | 1926.6 ± 113.8 | 4137.2 ± 433.8 | 2.15× |
| 2048 | 4 | 32 | 2475.9 ± 48.1 | 5180.8 ± 77.3 | 2.09× |

With 32 distinct 2048-token prefixes and a cold cache, hit rate is zero:
1289.9 ± 47.0 tok/s versus 1290.2 ± 47.4 without reuse. Every record in these
prefix-length, concurrency, and unique-prefix comparisons is token- and
step-identical to its matched paged control. All runs have zero NaN positions.
The unique-prefix workload has different token content and denoising
trajectories, so its absolute throughput should not be compared with the shared
document workload to estimate cache cost.

## Physical capacity and backpressure

The standard four-request configuration reserves 80 pages, or 4400 MiB of KV.
The same workload can use 20 pages (1100 MiB) with sharing:

| 20-page mode | Output tok/s | Peak active pages | Observed batch sizes | Peak allocated GPU GiB |
|---|---:|---:|---|---:|
| Paged, no reuse | 1223.7 ± 47.9 | 11 | 1 | 51.11 |
| Cache, cold | 4254.4 ± 117.8 | 17 | 1–4 | 51.12 |
| Cache, warm | 4565.1 ± 259.0 | 17 | 1–4 | 51.12 |

This reduces **allocated KV by 75%**, and total peak allocated GPU memory from
54.34 to 51.12 GiB, about 3.22 GiB. The model weights remain allocated.
The small uncached pool serializes admission; sharing restores up to four
concurrent requests without copying prefix KV. Pages are reserved for the
entire potential writable request span; there is no preemption.

Batch shape changes affect numerics. Small-pool cold/warm outputs are respectively
132/288 and 129/288 token-identical to their serialized paged control; step
identity is 96/288 and 90/288. Mean tokens per denoise forward are 52.03
(paged), 51.55 (cold), and 50.79 (warm). These runs demonstrate memory and
admission behavior, not quality equivalence. The feature is conservatively
classified as opt-in numerics-changing.

## Quality protocol

The quality workload uses 256 held-out GSM8K questions with the first eight
training examples as a shared few-shot prefix. Held-out IDs are ordered by
SHA256 of `dlmrt-prefix-gsm8k-v1:{id}` before taking the subset; no selection uses
model outputs. The exact IDs and source digests are in `gsm8k256.protocol.json`.
The earlier 64-question pilot is the first 64 IDs of the same ordering and is
retained separately in the archive.

Prompts contain 1345–1510 tokens, with 1313 tokens in common, of which 1280
are reusable at 256-token page/chunk boundaries. Each mode generates at most
2048 tokens per question with EOS stopping, for seeds 1234–1236 and one
repetition per seed. Thus each mode has 768 generations over **256 distinct
questions**. The scorer extracts the last `####` number, falling back to a
numeric `\boxed{...}` answer. Missing, unparseable, and length-capped responses
count as incorrect. Per-seed results include these failure counts.

| Mode | Correct / 256, seeds 1234 / 1235 / 1236 | Mean accuracy | Output tok/s | Tokens/denoise forward | Graph ms/forward |
|---|---:|---:|---:|---:|---:|
| Upstream contiguous | 237 / 234 / 236 | 92.06% | 1160.7 ± 18.2 | 19.479 | 35.21 |
| Paged, no reuse | 237 / 234 / 236 | 92.06% | 1122.9 ± 17.5 | 19.479 | 36.39 |
| Cache, cold | 237 / 234 / 236 | 92.06% | 1760.6 ± 34.3 | 19.468 | 37.08 |
| Cache, warm | 237 / 234 / 236 | 92.06% | 1785.5 ± 35.0 | 19.468 | 37.22 |

Cold and warm throughput are respectively 1.52× and 1.54× upstream. P50/P95
admission-to-finish latency is 433/627 ms upstream, 447/647 ms for paged,
267/474 ms cold and 265/470 ms warm. Prompt-token hit rates are 91.2% cold
and 92.7% warm. Warm priming of all 256 prompts averages 18.90 s and is
excluded from the warm trial. There are no length-capped, unparsed, or NaN
outputs in these four modes.

All 768 paged outputs are token- and step-identical to upstream. Cold and warm
each have 766/768 token identity and 767/768 step identity against paged; their
answer scores are unchanged. The two differing outputs were checked directly:
they reword the last question's arithmetic explanation and retain the same
final answer. This supports the measured quality result, not a general
bit-identity guarantee.

The capacity check repeats the quality workload with 48 pages instead of 80:

| 48-page mode | Correct / 256, seeds 1234 / 1235 / 1236 | Output tok/s | Tokens/denoise forward | Max observed concurrency |
|---|---:|---:|---:|---:|
| Paged, no reuse | 237 / 234 / 236 | 865.5 ± 9.6 | 19.487 | 3 |
| Cache, warm | 237 / 234 / 236 | 1783.5 ± 36.1 | 19.468 | 4 |

Allocated KV falls 40%, from 4400 to 2640 MiB, and total peak allocated GPU
memory falls from 54.34 to 52.62 GiB. Warm throughput remains within 0.2% of the
80-page warm result. The small warm pool has 764/768 token identity and
765/768 step identity against its three-concurrent paged control. All individual
answer scores match the 80-page study, with no capped, unparsed, or NaN
outputs. Its graph time averages 37.19 ms/forward versus 35.46 for the small
paged control, and its excluded priming pass averages 18.92 s.

Across the six 256-question configurations, the archive contains 4608
generations, plus 576 pilot generations and 4320 synthetic requests:
9504 request records in total.

To regenerate the prompts, obtain the public
[GSM8K train/test JSONL files](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data)
and compare their SHA256 digests with the saved protocol:

```bash
python benchmarks/prefix_quality.py prepare --train train.jsonl --test test.jsonl \
  --count 256 --out gsm8k-prefix-256.jsonl
MODEL=/path/to/BF16-ORL OUT=/path/to/results PROBLEMS="$PWD/gsm8k-prefix-256.jsonl" \
  bash benchmarks/data/prefix-cache-h100/reproduce.sh
```

This measures quality on a custom shared-prefix workload. It is neither a
full-test-set result nor a statistical equivalence claim.

## Validation

- 46 paged attention/QKV/admission cases passed under Compute Sanitizer,
  including page sizes 16/64/256, 256/512-dimensional heads, split attention,
  row state, graph replay after page-table changes, shared prefixes and
  FP8-rounded writes: zero reported memory errors.
- Two real-checkpoint adaptive canvas/prefill/fused-commit cases passed under
  Compute Sanitizer: zero reported memory errors.
- Cache ownership, batched host/kernel, and Gemma kernel regression:
  95 passed, one invalid parameter combination skipped.
- The final CPU allocator suite passes all nine cases, including two added
  eviction regressions: resuming only at a complete prefill chunk after its
  tail is evicted, and preserving an active prefix index when a duplicate
  page from a cold miss is recycled.
- Eight prefix checkpoint cases passed, including warm identity, shared
  private tails, capacity backpressure, callback failures and reentrant calls.
- Three existing checkpoint tests passed: 256-token identity, adaptive identity,
  and batched execution.
- The existing `test_identity_32` **failed on both this change and unmodified
  upstream** in this environment. Both compare `GemmaEngine` with uncached
  `BatchedGemmaEngine`; the actual divergent outputs differ between the two
  failures. This is recorded as an unresolved baseline/environment limitation,
  not a passing regression check or proof of 32-token identity.

The prebuilt DeepGEMM ABI mismatch was fixed in the environment before the
reported measurements and final regression. An initial adaptive test requested
an unsupported 768-row BF16 bucket; its final configurations use supported row
budgets. The two adaptive configurations share one checkpoint fixture to avoid
keeping two approximately 50GB models resident simultaneously. Checkpoint
modules were run in separate processes.

## Environment and reproduction

- Python 3.11.2, PyTorch 2.11.0+cu129, Triton 3.9.0 (default FP fusion enabled).
- CUDA 12.9, NVIDIA driver 580.167.08, one H100 80GB HBM3.
- Transformers 5.27.1, sgl-deep-gemm 0.1.7+cu129, sglang-kernel 0.4.3+cu129,
  apache-tvm-ffi 0.1.16.
- DeepGEMM's TVM FFI binding was rebuilt against the installed Torch from
  `sgl-project/DeepGEMM` commit `85e9ca4a59b269191e24f20aff9517d9d61eab43`
  using its `deep_gemm._build_module(source/sgl_deep_gemm, CUDA_HOME)` helper.
  The prebuilt binding failed with a tensor-dimension ABI assertion.
  The installed package also needed `_find_cuda_home = find_cuda_home` for
  DLMRT's existing SM90 patch. Both controls and cache runs use this same
  environment and the same DLMRT SM90 patch.

Loading, CUDA graph capture, and JIT warmup are excluded from measurements.
Within each study, modes run serially in fresh processes on the same GPU, with
no parallel benchmark jobs. The synthetic matrix and 64-question pilot used
one allocation; the 256-question study used a replacement H100 allocation
after the original session disconnected. No paired mode comparison spans
allocations. This is a three-seed study on individual devices, not a hardware
fleet study. `settings.json` preserves each run's flags and decoder parameters;
source manifests identify the exact implementation.

```bash
MODEL=/path/to/BF16-ORL OUT=/path/to/results \
  bash benchmarks/data/prefix-cache-h100/reproduce.sh
```

The script makes an upstream checkout from the recorded base commit for the
contiguous control, and uses the current checkout for the other modes. Check
out the PR's measured revision before reproduction. Warm priming cost, P99,
first-canvas estimates, reserved memory, evictions and mode shares are in the
raw summaries. First-canvas latency is interpolated by the existing engine and
must not be interpreted as instrumented streaming TTFT.

The synthetic matrix contains 153 timed trials and 4320 request records. Its
production-source digest is
`29f57e8b8dea3dad9f70da0c955f257acb4fab33f40d8fd7115a2ab6cb1d02a9`;
the digest is SHA256 of the sorted JSON mapping of source paths to file SHA256
values. The archived `source_manifest.json` files permit a file-by-file check.
The final tree removes two trailing blank lines from `runtime/kv_blocks.py`; that
whitespace-only cleanup is the sole production-file difference from the
measured source. Benchmark and documentation changes are outside the digest.

Only H100 BF16 at TP=1 is validated. The paged API does not support TP>1.
FP8-rounded KV read/write kernels have unit coverage, but B200/NVFP4 end-to-end
performance and quality are not measured. Existing BF16 MoE routing requires
power-of-two row counts: an unrestricted fused/prefill configuration can
generate a 768-row bucket and fail in the original `_route_slots` kernel.
The adaptive/fused checkpoint tests use explicit row budgets compatible with
that existing constraint.
