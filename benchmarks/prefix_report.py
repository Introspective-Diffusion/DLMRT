"""Summarize batched_prefix.py artifacts; seed means, then mean +/- sample SD.

Usage: python benchmarks/prefix_report.py results/prefix
Accepts requests.jsonl or requests.jsonl.gz. Identity compares matching
seed/repeat/request IDs only, after checking the prompt digest.
"""

import argparse
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path


def records(path):
    file = path / "requests.jsonl"
    if file.exists():
        text = file.read_text()
    else:
        with gzip.open(file.with_suffix(".jsonl.gz"), "rt") as f:
            text = f.read()
    rows = [json.loads(line) for line in text.splitlines()]
    result = {(r["seed"], r["repeat"], r["rid"]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate request records: {path}")
    return result


def mean_sd(trials, value):
    seeds = defaultdict(list)
    for t in trials:
        seeds[t["seed"]].append(value(t))
    means = [statistics.mean(v) for v in seeds.values()]
    return statistics.mean(means), statistics.stdev(means) if len(means) > 1 else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print("| Run | tok/s (seed mean ± SD) | Graph ms/forward | P50 / P95 latency (s) | "
          "Prompt hit % | KV MiB | Peak allocated GiB | NaN positions |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    runs = {}
    for file in sorted(args.root.glob("*/summary.json")):
        path = file.parent
        settings = json.loads((path / "settings.json").read_text())
        trials = json.loads(file.read_text())
        config = settings["settings"]
        expected = {(seed, repeat) for seed in config["seeds"] for repeat in range(config["repeats"])}
        if len(trials) != len(expected) or {(t["seed"], t["repeat"]) for t in trials} != expected:
            raise ValueError(f"incomplete trial summaries: {path}")
        expected_records = {(seed, repeat, rid) for seed, repeat in expected for rid in range(config["count"])}
        if records(path).keys() != expected_records:
            raise ValueError(f"incomplete request records: {path}")
        runs[path.name] = (path, settings)
        def avg(fn):
            return mean_sd(trials, fn)[0]
        tps, sd = mean_sd(trials, lambda t: t["aggregate_tps"])
        hit = avg(lambda t: 100 * t["cache"].get("reused_tokens", 0) / max(1, t["cache"].get("prompt_tokens", 0)))
        kv = settings["environment"]["allocated_kv_bytes"] / 2**20
        print(f"| {path.name} | {tps:.1f} ± {sd:.1f} | {avg(lambda t: t['graph_ms_per_forward']):.2f} | "
              f"{avg(lambda t: t['request_latency_s']['p50']):.3f} / "
              f"{avg(lambda t: t['request_latency_s']['p95']):.3f} | {hit:.1f} | {kv:.0f} | "
              f"{max(t['peak_allocated_bytes'] for t in trials) / 2**30:.2f} | "
              f"{sum(t['nan_positions'] for t in trials)} |")
    print("\nToken and denoise-step identity against matching paged/no-reuse runs:\n")
    for name, (path, settings) in runs.items():
        mode = settings["settings"]["mode"]
        if mode == "paged":
            continue
        control = name.removesuffix(mode) + "paged"
        if control not in runs:
            continue
        ref_path, ref_settings = runs[control]
        if settings["environment"]["prompt_sha256"] != ref_settings["environment"]["prompt_sha256"]:
            raise ValueError(f"prompt mismatch: {name} vs {control}")
        actual, ref = records(path), records(ref_path)
        if actual.keys() != ref.keys():
            raise ValueError(f"request set mismatch: {name} vs {control}")
        keys = actual.keys()
        tokens = sum(actual[k]["token_ids"] == ref[k]["token_ids"] for k in keys)
        steps = sum(actual[k]["denoise_steps"] == ref[k]["denoise_steps"] for k in keys)
        print(f"- {name}: {tokens}/{len(keys)} token-identical; {steps}/{len(keys)} step-identical.")


if __name__ == "__main__":
    main()
