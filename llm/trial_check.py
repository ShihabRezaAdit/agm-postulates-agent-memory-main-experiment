"""Health check of a trial run (reporting rule of 23 December 2026).

    python llm/trial_check.py --tag trial_after_fix --expected-cases 7 [--systems all|"Mem0-style,..."]

Reads the rows_*.csv files of results_llm/<tag>/ and prints one line per system, then TRIAL PASSES or TRIAL FAILS.
The trial fails only on:
  - unparsed answers above 0% in rows read by option scoring (read_mode score; option scoring cannot leave an answer
    unparsed, so any nonzero count is a fault);
  - malformed write decisions above 5% for KernelWrite (model decides the writes), our own prompt;
  - missing or duplicated rows: every expected system needs exactly --expected-cases distinct (seed, case) keys.
Malformed decisions of every other system (Mem0-style with the released prompt in particular) are printed as reported
values and never fail the trial: they are part of that system's behaviour. Exit status: 0 pass, 1 fail.
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ALL_SYSTEMS = ["FullContext", "AppendRAG", "Mem0-style", "KernelWrite (model decides the writes)",
               "KernelWrite with exact writes (upper bound)"]
HEALTH_SYSTEM = "KernelWrite (model decides the writes)"
MALFORMED_LIMIT = 5.0    # percent, KernelWrite with model-made writes only


def check(outdir, expected_cases, systems):
    rows = []
    for p in sorted(glob.glob(os.path.join(outdir, "rows_*.csv"))):
        with open(p, newline="") as fh:
            rows += list(csv.DictReader(fh))
    lines, bad = [], []
    if not rows:
        return [], [f"no rows in {outdir}"]
    by = defaultdict(list)
    for r in rows:
        by[r["system"]].append(r)
    for s in systems:
        rs = by.get(s, [])
        keys = [(r["model"], r["embedder"], r["seed"], r["case"]) for r in rs]
        uniq = set(keys)
        ans = sum(int(r["answers"]) for r in rs)
        unp_score = sum(int(r["unparsed"]) for r in rs if (r.get("read_mode") or "score") == "score")
        unp_all = sum(int(r["unparsed"]) for r in rs)
        dec = sum(int(r["decisions"]) for r in rs)
        badj = sum(int(r["bad_json"]) for r in rs)
        mal = 100.0 * badj / dec if dec else None
        secs = sum(float(r["llm_seconds"]) for r in rs)
        per_case = secs / len(uniq) if uniq else None
        lines.append(f"{s}: cases {len(uniq)} of {expected_cases}; answers {ans}, unparsed {unp_all}"
                     f" (under option scoring {unp_score}); decisions {dec}, malformed {badj}"
                     + ("" if mal is None else f" = {mal:.1f}%") + (" [checked: limit 5%]" if s == HEALTH_SYSTEM else " [reported]")
                     + ("" if per_case is None else f"; model seconds per case {per_case:.1f}"))
        if len(uniq) != expected_cases:
            bad.append(f"{s}: {len(uniq)} of {expected_cases} cases")
        if len(keys) != len(uniq):
            bad.append(f"{s}: {len(keys) - len(uniq)} duplicated rows")
        if unp_score > 0:
            bad.append(f"{s}: {unp_score} unparsed answers under option scoring (must be 0)")
        if s == HEALTH_SYSTEM and mal is not None and mal > MALFORMED_LIMIT:
            bad.append(f"{s}: malformed decisions {mal:.1f}% > {MALFORMED_LIMIT:g}%")
    tot = [sum(float(r["llm_seconds"]) for r in by[s]) / len({(r["seed"], r["case"]) for r in by[s]})
           for s in systems if by.get(s)]
    if tot:
        lines.append(f"TIMING: model seconds per case summed over the checked systems = {sum(tot):.1f} "
                     "(input c of the job-array time formula, llm/plan_array.py)")
    extra = sorted(set(by) - set(systems))
    if extra:
        lines.append("rows of systems not checked: " + ", ".join(extra))
    return lines, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_llm"))
    ap.add_argument("--expected-cases", type=int, required=True)
    ap.add_argument("--systems", default="all")
    a = ap.parse_args()
    systems = ALL_SYSTEMS if a.systems == "all" else [x.strip() for x in a.systems.split(",")]
    unknown = [x for x in systems if x not in ALL_SYSTEMS]
    if unknown:
        sys.exit(f"unknown system(s) {unknown}")
    lines, bad = check(os.path.join(a.out, a.tag), a.expected_cases, systems)
    for ln in lines:
        print(ln)
    if bad:
        print("TRIAL FAILS: " + "; ".join(bad))
        sys.exit(1)
    print("TRIAL PASSES: all expected rows present, no unparsed answer under option scoring, "
          "KernelWrite (model decides the writes) malformed decisions at most 5%; malformed decisions of the other "
          "systems reported above")


if __name__ == "__main__":
    main()
