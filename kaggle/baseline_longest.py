#!/usr/bin/env python3
"""Step-1 baseline: pick the longest option (no model). ~30% on train.

Usage: python baseline_longest.py <data_dir> <out.csv>
"""
import json
import os
import sys

data, out = sys.argv[1], sys.argv[2]


def pick(opts):
    return "ABCDE"[max(range(5), key=lambda i: len(opts[i]))]


tr = [json.loads(l) for l in open(os.path.join(data, "train.jsonl"), encoding="utf-8")]
acc = sum(pick(r["options_bn"]) == r["answer"] for r in tr) / len(tr)
print(f"train accuracy {acc:.4f}")

with open(out, "w", encoding="utf-8") as f:
    f.write("id,answer\n")
    for l in open(os.path.join(data, "test.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        f.write(f"{r['id']},{pick(r['options_bn'])}\n")
print("wrote", out)
