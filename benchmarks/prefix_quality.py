"""Prepare a fixed GSM8K shared-prefix subset or score its generation records.

Input files: openai/grade-school-math, grade_school_math/data/{train,test}.jsonl.
Preparation records source SHA256 digests and exact held-out IDs. No generated
code is executed. Length-capped answers and missing/unparseable answers fail.
"""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    train = [json.loads(x) for x in args.train.read_text().splitlines()]
    test = [json.loads(x) for x in args.test.read_text().splitlines()]
    order = sorted(range(len(test)),
                   key=lambda i: hashlib.sha256(f"dlmrt-prefix-gsm8k-v1:{i}".encode()).digest())[:args.count]
    examples = "\n\n".join("Question: " + x["question"] + "\nAnswer: " + x["answer"] for x in train[:8])
    prefix = 'Solve the math problem. End with "####" followed by the numerical answer. Examples:\n\n' + examples + "\n\n"
    rows = [{"task_id": f"gsm8k/test/{i}",
             "messages": [{"role": "user", "content": prefix + "Question: " + test[i]["question"] + "\nAnswer:"}],
             "gold": test[i]["answer"].split("####")[-1].strip()} for i in order]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    args.out.with_suffix(".protocol.json").write_text(json.dumps({
        "dataset": "openai/grade-school-math", "train_sha256": digest(args.train),
        "test_sha256": digest(args.test), "train_examples": list(range(8)), "test_ids": order,
        "prompts_sha256": digest(args.out),
        "note": "Custom 8-shot shared-prefix workload; not the paper's original prompt protocol.",
    }, indent=2))


def answer(text):
    values = re.findall(r"####\s*([-+]?(?:\d[\d,]*)(?:\.\d+)?)", text)
    if not values:
        values = re.findall(r"\\boxed\{\s*([-+]?(?:\d[\d,]*)(?:\.\d+)?)\s*\}", text)
    if not values:
        return None
    try:
        return Decimal(values[-1].replace(",", ""))
    except InvalidOperation:
        return None


def score(args):
    groups = defaultdict(list)
    capped, unparsed = defaultdict(int), defaultdict(int)
    records = []
    for row in map(json.loads, args.records.read_text().splitlines()):
        prediction = answer(row["text"])
        correct = (row["finish_type"] != "length" and prediction is not None and
                   prediction == Decimal(str(row["gold"]).replace(",", "")))
        groups[row["seed"]].append(correct)
        capped[row["seed"]] += row["finish_type"] == "length"
        unparsed[row["seed"]] += prediction is None
        records.append(dict(seed=row["seed"], repeat=row["repeat"], rid=row["rid"], correct=correct,
                            prediction=None if prediction is None else str(prediction),
                            finish_type=row["finish_type"]))
    report = dict(records_sha256=digest(args.records), extraction="last #### number, else last boxed number",
                  capped_answers="incorrect", per_seed={
                      seed: dict(n=len(v), correct=sum(v), accuracy=sum(v) / len(v),
                                 length_capped=capped[seed], unparsed=unparsed[seed]) for seed, v in groups.items()},
                  records=records)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else score)(args)


if __name__ == "__main__":
    main()
