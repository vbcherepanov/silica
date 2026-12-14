#!/usr/bin/env python3
# usage: compare.py DIR_A DIR_B [--boot 10000] [--effect 2] [--out FILE]
# Paired comparison of two run.py output directories on identical (task, seed) pairs. Markdown on stdout.
import argparse
import collections
import json
import math
import os
import sys

import stats
from run import load_items

CATS = ["arith", "logic", "code", "tools", "struct"]


def load(path):
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    return meta, load_items(os.path.join(path, "items.jsonl"))


def pair_up(a, b):
    """Pairs where both sides have a graded reply. Returns (pairs, n_unpaired_or_error)."""
    keys = sorted(set(a) | set(b))
    pairs = [(a[k], b[k]) for k in keys if k in a and k in b and a[k]["status"] == "ok" and b[k]["status"] == "ok"]
    return pairs, len(keys) - len(pairs)


def clusters(pairs, value):
    """Per-task (sum, count) of value(a, b), so the bootstrap resamples tasks, not (task, seed) rows."""
    acc = collections.defaultdict(lambda: [0.0, 0])
    for a, b in pairs:
        acc[a["task_id"]][0] += value(a, b)
        acc[a["task_id"]][1] += 1
    return list(acc.values())


def pct(x):
    return "n/a" if math.isnan(x) else f"{100 * x:.1f}"


def fmt(point, lo, hi, scale=100, digits=1, signed=False):
    if math.isnan(point):
        return "n/a"
    sign = "+" if signed else ""
    return f"{point * scale:{sign}.{digits}f} [{lo * scale:{sign}.{digits}f}, {hi * scale:{sign}.{digits}f}]"


def report(dir_a, dir_b, boot, effect):
    (ma, ia), (mb, ib) = load(dir_a), load(dir_b)
    pairs, dropped = pair_up(ia, ib)
    out = [f"# Quality comparison: A = {ma['label']}  vs  B = {mb['label']}", "",
           f"- A: `{dir_a}` (model {ma['model']}), B: `{dir_b}` (model {mb['model']})",
           f"- Pairs: {len(pairs)} identical (task, seed) pairs; {dropped} (task, seed) keys excluded (missing on one side or request error)",
           f"- Sampling A: {json.dumps(ma['sampling'])}", f"- Sampling B: {json.dumps(mb['sampling'])}"]
    if ma["battery_hash"] != mb["battery_hash"]:
        out.append(f"- WARNING: battery hashes differ ({ma['battery_hash']} vs {mb['battery_hash']}); pairs only match by id")
    if ma["sampling"] != mb["sampling"]:
        out.append("- WARNING: sampling settings differ between A and B")
    if not pairs:
        return "\n".join(out + ["", "No common graded pairs."])
    out += ["", "Confidence intervals are 95 % percentile bootstrap intervals that resample tasks (all seeds of a task stay together).", "",
            "## Accuracy (%)", "", "| category | pairs | A | B | B - A (points) | only A passes | only B passes | McNemar p |", "|---|---|---|---|---|---|---|---|"]
    rows = [(c, [p for p in pairs if p[0]["cat"] == c]) for c in CATS if any(p[0]["cat"] == c for p in pairs)] + [("overall", pairs)]
    for name, ps in rows:
        ca, cb = clusters(ps, lambda a, b: a["passed"]), clusters(ps, lambda a, b: b["passed"])
        cd = clusters(ps, lambda a, b: int(b["passed"]) - int(a["passed"]))
        only_a = sum(1 for a, b in ps if a["passed"] and not b["passed"])
        only_b = sum(1 for a, b in ps if b["passed"] and not a["passed"])
        out.append(f"| {name} | {len(ps)} | {fmt(*stats.cluster_bootstrap(ca, boot))} | {fmt(*stats.cluster_bootstrap(cb, boot))} | "
                   f"{fmt(*stats.cluster_bootstrap(cd, boot), signed=True)} | {only_a} | {only_b} | {stats.mcnemar_exact(only_a, only_b):.4f} |")
    only_a = sum(1 for a, b in pairs if a["passed"] and not b["passed"])
    only_b = sum(1 for a, b in pairs if b["passed"] and not a["passed"])
    out += ["", "## Cost per request (paired differences, B - A)", "", "| metric | A mean | B mean | B - A mean [95 % CI] |", "|---|---|---|---|"]
    for label, key, digits in (("output tokens", "tokens", 1), ("wall time (s)", "wall_s", 2)):
        ca, cb = clusters(pairs, lambda a, b: a[key]), clusters(pairs, lambda a, b: b[key])
        cd = clusters(pairs, lambda a, b: b[key] - a[key])
        out.append(f"| {label} | {stats.cluster_bootstrap(ca, boot)[0]:.{digits}f} | {stats.cluster_bootstrap(cb, boot)[0]:.{digits}f} | "
                   f"{fmt(*stats.cluster_bootstrap(cd, boot), scale=1, digits=digits, signed=True)} |")
    trunc_a = sum(1 for a, _ in pairs if a["finish"] == "length")
    trunc_b = sum(1 for _, b in pairs if b["finish"] == "length")
    out += ["", f"Replies cut off by the token limit: A {trunc_a}, B {trunc_b}.", "",
            "Note: the exact test treats every (task, seed) pair as independent; with several seeds per task it is slightly optimistic, the bootstrap intervals above are not.", "",
            "## Verdict", "", f"**{stats.verdict(only_a, only_b, len(pairs), effect)}**"]
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dir_a")
    p.add_argument("dir_b")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--effect", type=float, default=2.0, help="effect size in accuracy points used for the sample-size estimate")
    p.add_argument("--out", help="also write the markdown to this file")
    args = p.parse_args(argv)
    text = report(args.dir_a, args.dir_b, args.boot, args.effect)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
