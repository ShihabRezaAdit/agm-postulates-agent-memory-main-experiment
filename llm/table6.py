"""Real-model table (Table 6) with the reporting rules fixed before any real-model output.

Usage: python llm/table6.py --tag main [--out results_llm] [--resamples 2000] [--boot-seed 20261221]

Rules implemented (internal plan, reporting rules 1-10):
- every system, model and encoder present is reported, whatever the direction of its results;
- added rate = layer minus FullContext with the same model, as a paired per-case difference (same seed and case);
- 95% percentile intervals from a bootstrap over seeds and from a case-level paired bootstrap;
- a run (model x encoder) with more than 5% unparsed answers is reported in full, but its added rates are left out
  of the estimate (column added_excluded);
- descriptive label for AppendRAG and Mem0-style on indirect, mixed and joint inputs: "positive" when the seed
  interval of the added consistency rate lies above zero, "not distinguishable from zero" when it includes zero,
  "negative" when it lies below zero; FullContext is "as inconsistent as the layers" when its rate lies inside the
  layer's seed interval;
- rows that do not use the encoder (FullContext and both KernelWrite rows, encoder label "none") are joined to
  every encoder block unchanged, so they are identical across encoders;
- completeness is checked by unique (system, seed, case) keys against the expected case count.
"""
import argparse, csv, glob, os, random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
POSTULATES = ["success", "consistency", "inclusion", "vacuity", "relevance"]
LAYERS = ["AppendRAG", "Mem0-style", "KernelWrite (model decides the writes)", "KernelWrite with exact writes (upper bound)"]
REFERENCE = "FullContext"
LABELLED = ["AppendRAG", "Mem0-style"]
TARGET_CLASSES = ("indirect", "mixed", "joint")
UNPARSED_LIMIT = 0.05


def as_flag(x):
    return None if x in ("", "None") else x == "True"


def load(outdir):
    rows = []
    for p in sorted(glob.glob(os.path.join(outdir, "rows_*.csv"))):
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                for k in POSTULATES:
                    r[k] = as_flag(r[k])
                for k in ("seed", "case", "answers", "unparsed", "decisions", "bad_json", "llm_calls"):
                    r[k] = int(r[k])
                r["llm_seconds"] = float(r["llm_seconds"])
                rows.append(r)
    return rows


def pct(v):
    return None if v is None else 100.0 * v


def rate(rs, k):
    xs = [r[k] for r in rs if r[k] is not None]
    return (sum(xs) / len(xs), len(xs)) if xs else (None, 0)


def boot(groups, stat, n, rng):
    """Percentile 95% interval: resample the groups (lists of items) with replacement, apply stat to the pooled items."""
    keys = list(groups)
    vals = []
    for _ in range(n):
        pool = []
        for _k in keys:
            pool += groups[rng.choice(keys)]
        v = stat(pool)
        if v is not None:
            vals.append(v)
    if not vals:
        return (None, None)
    vals.sort()
    return (vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))])


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_llm"))
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=20261221)
    ap.add_argument("--expected-cases", type=int, default=0, help="cases per model; default 210 (84 for qwen3-14b); mock: from data")
    a = ap.parse_args()
    outdir = os.path.abspath(os.path.join(a.out, a.tag))
    rows = load(outdir)
    if not rows:
        raise SystemExit(f"no rows in {outdir}")
    rng = random.Random(a.boot_seed)

    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    table, problems = [], []
    for model, mrows in sorted(by_model.items()):
        encs = sorted({r["embedder"] for r in mrows if r["embedder"] != "none"}) or ["none"]
        shared = [r for r in mrows if r["embedder"] == "none"]
        for enc in encs:
            block = shared + [r for r in mrows if r["embedder"] == enc and enc != "none"]
            # completeness by unique keys
            keys = defaultdict(set)
            dup = 0
            for r in block:
                k = (r["seed"], r["case"])
                dup += k in keys[r["system"]]
                keys[r["system"]].add(k)
            all_cases = set().union(*keys.values())
            expected = a.expected_cases or (84 if model == "qwen3-14b" else 210 if model != "mock" else len(all_cases))
            for sysname in [REFERENCE] + LAYERS:
                got = len(keys.get(sysname, ()))
                if got != expected:
                    problems.append(f"{model}/{enc}/{sysname}: {got} of {expected} cases")
            if dup:
                problems.append(f"{model}/{enc}: {dup} duplicate (system, seed, case) rows")
            ans = sum(r["answers"] for r in block)
            unp = sum(r["unparsed"] for r in block)
            run_unparsed = unp / ans if ans else None
            excluded = run_unparsed is not None and run_unparsed > UNPARSED_LIMIT
            ref = {(r["seed"], r["case"]): r for r in block if r["system"] == REFERENCE}
            for sysname in [REFERENCE] + LAYERS:
                srows = [r for r in block if r["system"] == sysname]
                if not srows:
                    continue
                rec = dict(model=model, encoder=enc, system=sysname, cases=len(srows),
                           encoder_used="no" if srows[0]["embedder"] == "none" else "yes",
                           run_unparsed_pct=pct(run_unparsed), added_excluded=excluded and sysname != REFERENCE)
                sa, su = sum(r["answers"] for r in srows), sum(r["unparsed"] for r in srows)
                sd, sb = sum(r["decisions"] for r in srows), sum(r["bad_json"] for r in srows)
                rec["unparsed_pct"] = pct(su / sa) if sa else None
                rec["malformed_decision_pct"] = pct(sb / sd) if sd else None
                rec["calls_per_case"] = mean([r["llm_calls"] for r in srows])
                calls = sum(r["llm_calls"] for r in srows)
                rec["seconds_per_call"] = sum(r["llm_seconds"] for r in srows) / calls if calls else None
                seeds = defaultdict(list)
                for r in srows:
                    seeds[r["seed"]].append(r)
                for k in POSTULATES:
                    v, n = rate(srows, k)
                    rec[f"{k}_pct"] = pct(v)
                    lo, hi = boot(seeds, lambda p, k=k: rate(p, k)[0], a.resamples, rng)
                    rec[f"{k}_seed_ci"] = (pct(lo), pct(hi))
                if sysname != REFERENCE:
                    for subset, cls_ok in (("all", None), ("indirect+mixed+joint", TARGET_CLASSES)):
                        diffs = defaultdict(list)       # seed -> per-case differences
                        cases = {}
                        for r in srows:
                            k = (r["seed"], r["case"])
                            if k not in ref or (cls_ok and r["cls"] not in cls_ok):
                                continue
                            x, y = r["consistency"], ref[k]["consistency"]
                            if x is None or y is None:
                                continue
                            d = int(x) - int(y)
                            diffs[r["seed"]].append(d)
                            cases[k] = [d]
                        allds = [d for v in diffs.values() for d in v]
                        est = pct(mean(allds))
                        s_ci = boot(diffs, mean, a.resamples, rng)
                        c_ci = boot(cases, mean, a.resamples, rng)
                        tag = "added_consistency_" + ("all" if subset == "all" else "imj")
                        rec[tag + "_pp"] = None if excluded else est
                        rec[tag + "_seed_ci"] = (None, None) if excluded else (pct(s_ci[0]), pct(s_ci[1]))
                        rec[tag + "_case_ci"] = (None, None) if excluded else (pct(c_ci[0]), pct(c_ci[1]))
                        rec[tag + "_n"] = len(allds)
                        if subset != "all" and sysname in LABELLED and not excluded and s_ci[0] is not None:
                            lo, hi = pct(s_ci[0]), pct(s_ci[1])
                            rec["label"] = "positive" if lo > 0 else ("negative" if hi < 0 else "not distinguishable from zero")
                    fc = [t for t in table if t["model"] == model and t["encoder"] == enc and t["system"] == REFERENCE]
                    if fc and sysname in LABELLED:
                        lo, hi = rec["consistency_seed_ci"]
                        f = fc[0]["consistency_pct"]
                        rec["fullcontext_as_inconsistent"] = (lo is not None and f is not None and lo <= f <= hi)
                table.append(rec)

    fields = sorted({k for t in table for k in t}, key=lambda k: (k not in ("model", "encoder", "system", "cases"), k))
    with open(os.path.join(outdir, "table6.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for t in table:
            w.writerow({k: (f"{v[0]:.2f}-{v[1]:.2f}" if isinstance(v, tuple) and None not in v else ("" if isinstance(v, tuple) else v)) for k, v in t.items()})
    f2 = lambda v: "" if v is None else f"{v:.1f}"
    ci = lambda c: "" if c is None or None in c else f"[{c[0]:.1f}, {c[1]:.1f}]"
    md = ["| Model | Encoder | System | Cases | Consistency viol. % | Added (all) pp [seed CI] [case CI] | Added (indirect, mixed, joint) pp [seed CI] | Label | Unparsed % | Malformed % | Calls/case | s/call |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        md.append("| " + " | ".join([t["model"], t["encoder"], t["system"] + (" (encoder not used)" if t["encoder_used"] == "no" else ""), str(t["cases"]),
                                      f2(t["consistency_pct"]) + " " + ci(t["consistency_seed_ci"]),
                                      ("excluded (run above 5% unparsed)" if t.get("added_excluded") else (f2(t.get("added_consistency_all_pp")) + " " + ci(t.get("added_consistency_all_seed_ci")) + " " + ci(t.get("added_consistency_all_case_ci")))) if t["system"] != REFERENCE else "reference",
                                      (f2(t.get("added_consistency_imj_pp")) + " " + ci(t.get("added_consistency_imj_seed_ci"))) if t["system"] != REFERENCE and not t.get("added_excluded") else "",
                                      t.get("label", ""), f2(t["unparsed_pct"]), f2(t["malformed_decision_pct"]), f2(t["calls_per_case"]),
                                      "" if t["seconds_per_call"] is None else f"{t['seconds_per_call']:.4f}"]) + " |")
    md.append("")
    md.append("Rows marked 'encoder not used' come from one run per model and are identical in every encoder block. "
              f"Intervals: 95% percentile bootstrap, {a.resamples} resamples, bootstrap seed {a.boot_seed}.")
    md.append("Completeness: " + ("all systems complete" if not problems else "; ".join(problems)))
    open(os.path.join(outdir, "table6.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    if problems:
        print("INCOMPLETE:", len(problems), "problem(s)")


if __name__ == "__main__":
    main()
