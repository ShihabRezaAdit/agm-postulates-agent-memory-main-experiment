"""Time limit and task count for the main-run job arrays (slurm/array_*_minilm.slurm), from trial timings.

    python llm/plan_array.py --case-seconds C [--tasks 4] [--p 2] [--slowdown S] [--cases 210]
    python llm/plan_array.py --rows results_llm/<trial tag> [--rows results_llm/<mem0 trial tag>] --tasks 4 --p 2

Formula (one model, one encoder, all five systems; G = 1 GPU per task):
    N        = TASKS x P shards; shard k holds the cases at positions k, k+N, ... of the 210-case list
    n_max    = ceil(210 / N)                     cases in the largest shard
    wall     = n_max x c x s(P)                  hours of the busiest task
    --time   = wall x 1.5 + 0.5 h, rounded up to the next whole hour
    GPU-h    = TASKS x wall (upper bound)
where c is the model time per case summed over the five systems, measured with one process on one GPU (the trial's
"model seconds per case"), and s(P) is the slowdown of each process when P processes share one GPU. Without a
measurement s(P) = P (no throughput gain from sharing: pessimistic). The trials ran on an A100; using their c for the
H200 overestimates the time, which is the safe direction.
With --rows, c is computed from rows_*.csv: for each system, the summed llm_seconds divided by its number of cases,
summed over systems. When a later folder holds a system again (the Mem0-style trial with the released prompt), the
later folder's value replaces the earlier one for that system.
"""
import argparse
import csv
import glob
import math
import os
from collections import defaultdict


def case_seconds(dirs):
    per_sys = {}
    for d in dirs:
        secs, cases = defaultdict(float), defaultdict(set)
        for p in glob.glob(os.path.join(d, "rows_*.csv")):
            for r in csv.DictReader(open(p, newline="")):
                secs[r["system"]] += float(r["llm_seconds"])
                cases[r["system"]].add((r["seed"], r["case"]))
        for s in secs:
            per_sys[s] = (secs[s] / len(cases[s]), d)
    return per_sys


def hms(hours):
    h = math.ceil(hours)
    return f"{h // 24}-{h % 24:02d}:00:00"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-seconds", type=float, default=None)
    ap.add_argument("--rows", action="append", default=[])
    ap.add_argument("--tasks", type=int, default=4)
    ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--slowdown", type=float, default=None, help="s(P); default P (no gain from sharing a GPU)")
    ap.add_argument("--cases", type=int, default=210)
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--load-hours", type=float, default=0.5)
    a = ap.parse_args()
    if a.case_seconds is None:
        if not a.rows:
            raise SystemExit("give --case-seconds or --rows")
        per = case_seconds(a.rows)
        for s, (v, d) in sorted(per.items()):
            print(f"  {s}: {v:.1f} s per case (from {d})")
        c = sum(v for v, _ in per.values())
        if len(per) < 5:
            print(f"  WARNING: only {len(per)} of 5 systems timed")
    else:
        c = a.case_seconds
    s = a.slowdown if a.slowdown is not None else float(a.p)
    n = a.tasks * a.p
    n_max = math.ceil(a.cases / n)
    wall = n_max * c * s / 3600
    limit = wall * a.margin + a.load_hours
    print(f"c = {c:.1f} s per case; TASKS = {a.tasks}, P = {a.p}, N = {n} shards, largest shard {n_max} cases, s(P) = {s:g}")
    print(f"busiest task: {n_max} x {c:.1f} s x {s:g} = {wall:.2f} h; limit = {wall:.2f} x {a.margin:g} + {a.load_hours:g} "
          f"= {limit:.2f} h -> --time={hms(limit)}")
    print(f"array: --array=0-{a.tasks - 1}; GPU-hours at most {a.tasks * wall:.1f} per model")


if __name__ == "__main__":
    main()
