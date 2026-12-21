#!/usr/bin/env bash
# MODEL=/path/to/checkpoint OUT=results bash benchmarks/data/prefix-cache-h100/reproduce.sh
# Set PROBLEMS to the 256-row JSONL produced by prefix_quality.py for quality runs.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
MODEL=${MODEL:?Set MODEL to the BF16 ORL checkpoint directory}
OUT=${OUT:-"$ROOT/results/prefix-cache"}
BASELINE=${BASELINE:-"$OUT/upstream"}
export DLMRT_DG_ATTENTION=triton
mkdir -p "$OUT" "$BASELINE"
git -C "$ROOT" archive 8baf12e3e7f2291250f6434374b7becb9c5cab22 | tar -x -C "$BASELINE"
cp "$ROOT/benchmarks/batched_prefix.py" "$BASELINE/benchmarks/"

run() {
    local name=$1 mode=$2
    shift 2
    local runner="$ROOT/benchmarks/batched_prefix.py"
    if [[ "$mode" == contiguous ]]; then runner="$BASELINE/benchmarks/batched_prefix.py"; fi
    python "$runner" --model "$MODEL" --mode "$mode" --max-seq-len 4096 \
        --seeds 1234 1235 1236 --out "$OUT/$name" "$@"
}
for mode in contiguous paged cold warm; do
    run "p2048-c4-$mode" "$mode" --prefix-tokens 2048 --concurrency 4 --count 32
done
for n in 1 2; do
    for mode in paged warm; do
        run "p2048-c$n-$mode" "$mode" --prefix-tokens 2048 --concurrency "$n" --count 16
    done
done
for length in 0 512; do
    for mode in paged warm; do
        run "p$length-c4-$mode" "$mode" --prefix-tokens "$length" --concurrency 4 --count 32
    done
done
for mode in paged cold warm; do
    run "p2048-c4-small-$mode" "$mode" --prefix-tokens 2048 --concurrency 4 --count 32 --kv-num-blocks 20
done
for mode in paged cold; do
    run "p2048-c4-unique-$mode" "$mode" --prefix-tokens 2048 --groups 32 --concurrency 4 --count 32
done
if [[ -n "${PROBLEMS:-}" ]]; then
    for mode in contiguous paged cold warm; do
        run "gsm8k256-c4-$mode" "$mode" --problems "$PROBLEMS" --concurrency 4 \
            --count 256 --max-new-tokens 2048 --repeats 1
        python "$ROOT/benchmarks/prefix_quality.py" score \
            --records "$OUT/gsm8k256-c4-$mode/requests.jsonl" --out "$OUT/gsm8k256-c4-$mode/quality.json"
    done
    for mode in paged warm; do
        run "gsm8k256-c4-small48-$mode" "$mode" --problems "$PROBLEMS" --concurrency 4 \
            --count 256 --max-new-tokens 2048 --kv-num-blocks 48 --repeats 1
        python "$ROOT/benchmarks/prefix_quality.py" score \
            --records "$OUT/gsm8k256-c4-small48-$mode/requests.jsonl" \
            --out "$OUT/gsm8k256-c4-small48-$mode/quality.json"
    done
fi
python "$ROOT/benchmarks/prefix_report.py" "$OUT"
