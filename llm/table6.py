"""Real-model table (Table 6) with the reporting rules fixed before any real-model output.

Usage: python llm/table6.py --tag main [--out results_llm] [--resamples 2000] [--boot-seed 20261221]

Rules implemented (internal plan, reporting rules 1-10):
- every system, model and encoder present is reported, whatever the direction of its results;
- added rate = layer minus FullContext with the same model, as a paired per-case difference (same seed and case);
- 95% percentile intervals from a bootstrap over seeds and from a case-level paired bootstrap;
- no run and no system is excluded (reporting rule of 23 December 2026): malformed write decisions are part of a
  system's behaviour and are reported per system and model (column malformed_decision_pct); the earlier 5%
  unparsed-answer exclusion is retired because option scoring makes unparsed answers impossible. The unparsed counter
  stays as a check: under option scoring (read_mode score) it must be 0, and any nonzero count is listed as a
  problem; under the generation robustness reading it is reported descriptively;
- descriptive label for AppendRAG and Mem0-style on indirect, mixed and joint inputs: "positive" when the seed
  interval of the added consistency rate lies above zero, "not distinguishable from zero" when it includes zero,
  "negative" when it lies below zero; FullContext is "as inconsistent as the layers" when its rate lies inside the
  layer's seed interval;
- rows that do not use the encoder (FullContext and both KernelWrite rows, encoder label "none") are joined to
  every encoder block unchanged, so they are identical across encoders;
- completeness is checked by unique (system, seed, case) keys against the expected case count;
- every answer-level postulate (success, consistency, inclusion, vacuity, non-interference; the row columns are
  violation flags) is reported per system with its violation rate [95% seed interval] and, for the layers, the added
  rate over FullContext (paired per case) with 95% seed and case intervals: table6_postulates.csv and a section of
  table6.md (added 25 December 2026; computed after H6 with its own bootstrap seed, so earlier numbers are unchanged).
  The real-model rows carry answer-level flags only; store-level rates come from the exact-reasoner runs.
- H6 (decided 22 December 2026, before any real-model test output): equivalence test of the repair. Per model,
  pooled over input classes, the added answer-level inconsistency of KernelWrite (model decides the writes) over
  FullContext (paired per case) is tested by two one-sided tests at 0.05, i.e. its 90% case-level paired bootstrap
  interval is compared with the margin of +/-5 percentage points: inside -> "equivalent within 5 points"; entirely
  at or above +5 -> "not removed"; entirely at or below -5 -> "lower than the reference beyond the margin
  (favourable)" (reporting correction, 25 December 2026; before it, this case was also labelled "not removed");
  otherwise -> "inconclusive". Per-class results are descriptive only (no label).
  Both systems are encoder-free, so the test uses the encoder label "none" once per model; it is never excluded.
  Output: h6_equivalence.csv and a section of table6.md. Checks (completeness, unparsed answers under option
  scoring) are also written to table6_checks.json.
"""
import argparse, csv, glob, os, random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
POSTULATES = ["success", "consistency", "inclusion", "vacuity", "relevance"]
LAYERS = ["AppendRAG", "Mem0-style", "KernelWrite (model decides the writes)", "KernelWrite with exact writes (upper bound)"]
REFERENCE = "FullContext"
LABELLED = ["AppendRAG", "Mem0-style"]
TARGET_CLASSES = ("indirect", "mixed", "joint")
H6_SYSTEM = "KernelWrite (model decides the writes)"
H6_MARGIN = 5.0          # percentage points, fixed before any real-model test output
H6_LEVEL = 0.90          # two one-sided tests at 0.05


POSTULATE_NAMES = {"success": "success", "consistency": "consistency", "inclusion": "inclusion", "vacuity": "vacuity",
                   "relevance": "non-interference"}      # row column "relevance" holds the non-interference flag
FAVOURABLE = "lower than the reference beyond the margin (favourable)"


def h6_label(lo, hi, margin=H6_MARGIN):
    """Equivalence label from a 90% interval (percentage points) of the added inconsistency (KernelWrite minus
    FullContext). Reporting correction of 25 December 2026 (the test is unchanged): the direction is kept apart.
    Whole interval inside (-margin, +margin) -> equivalent; whole interval at or above +margin -> not removed; whole
    interval at or below -margin -> lower than the reference beyond the margin (favourable); else inconclusive."""
    if lo is None or hi is None:
        return "no interval"
    if -margin < lo and hi < margin:
        return f"equivalent within {margin:g} points"
    if lo >= margin:
        return "not removed"
    if hi <= -margin:
        return FAVOURABLE
    return "inconclusive"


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


def boot(groups, stat, n, rng, level=0.95):
    """Percentile interval (default 95%): resample the groups (lists of items) with replacement, apply stat to the pooled items."""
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
    tail = (1 - level) / 2
    return (vals[int(tail * (len(vals) - 1))], vals[int((1 - tail) * (len(vals) - 1))])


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
            unp_score = sum(r["unparsed"] for r in block if (r.get("read_mode") or "score") == "score")
            if unp_score:
                problems.append(f"{model}/{enc}: {unp_score} unparsed answers under option scoring (must be 0)")
            ref = {(r["seed"], r["case"]): r for r in block if r["system"] == REFERENCE}
            for sysname in [REFERENCE] + LAYERS:
                srows = [r for r in block if r["system"] == sysname]
                if not srows:
                    continue
                rec = dict(model=model, encoder=enc, system=sysname, cases=len(srows),
                           encoder_used="no" if srows[0]["embedder"] == "none" else "yes",
                           run_unparsed_pct=pct(run_unparsed),
                           read_mode="/".join(sorted({r.get("read_mode") or "score" for r in srows})))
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
                        rec[tag + "_pp"] = est
                        rec[tag + "_seed_ci"] = (pct(s_ci[0]), pct(s_ci[1]))
                        rec[tag + "_case_ci"] = (pct(c_ci[0]), pct(c_ci[1]))
                        rec[tag + "_n"] = len(allds)
                        if subset != "all" and sysname in LABELLED and s_ci[0] is not None:
                            lo, hi = pct(s_ci[0]), pct(s_ci[1])
                            rec["label"] = "positive" if lo > 0 else ("negative" if hi < 0 else "not distinguishable from zero")
                    fc = [t for t in table if t["model"] == model and t["encoder"] == enc and t["system"] == REFERENCE]
                    if fc and sysname in LABELLED:
                        lo, hi = rec["consistency_seed_ci"]
                        f = fc[0]["consistency_pct"]
                        rec["fullcontext_as_inconsistent"] = (lo is not None and f is not None and lo <= f <= hi)
                table.append(rec)

    # H6 equivalence test, after the main table so that the main table's bootstrap draws are unchanged
    h6rows = []
    h6rng = random.Random(a.boot_seed)
    for model, mrows in sorted(by_model.items()):
        shared = [r for r in mrows if r["embedder"] == "none"]
        ref = {(r["seed"], r["case"]): r for r in shared if r["system"] == REFERENCE}
        kw = [r for r in shared if r["system"] == H6_SYSTEM]
        if not ref or not kw:
            continue
        both = kw + list(ref.values())
        sa, su = sum(r["answers"] for r in both), sum(r["unparsed"] for r in both)
        unparsed = su / sa if sa else None
        for subset in ["all classes (confirmatory)"] + sorted({r["cls"] for r in kw}):
            cases, seeds = {}, defaultdict(list)
            for r in kw:
                k = (r["seed"], r["case"])
                if k not in ref or (subset != "all classes (confirmatory)" and r["cls"] != subset):
                    continue
                x, y = r["consistency"], ref[k]["consistency"]
                if x is None or y is None:
                    continue
                d = int(x) - int(y)
                cases[k] = [d]
                seeds[r["seed"]].append(d)
            ds = [v[0] for v in cases.values()]
            c_lo, c_hi = boot(cases, mean, a.resamples, h6rng, level=H6_LEVEL)
            s_lo, s_hi = boot(seeds, mean, a.resamples, h6rng, level=H6_LEVEL)
            confirm = subset.startswith("all")
            lab = h6_label(pct(c_lo), pct(c_hi)) if confirm else "descriptive only"
            h6rows.append(dict(model=model, subset=subset, cases=len(ds), discordant=sum(1 for d in ds if d),
                               added_pp=pct(mean(ds)), ci90_case=(pct(c_lo), pct(c_hi)), ci90_seed=(pct(s_lo), pct(s_hi)),
                               unparsed_pct=pct(unparsed), label=lab))
    if h6rows:
        with open(os.path.join(outdir, "h6_equivalence.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(h6rows[0]))
            w.writeheader()
            for t in h6rows:
                w.writerow({k: (f"{v[0]:.2f}..{v[1]:.2f}" if isinstance(v, tuple) and None not in v else ("" if isinstance(v, tuple) else v)) for k, v in t.items()})

    # every answer-level postulate, after H6 with its own bootstrap seed (the numbers above are unchanged)
    prng = random.Random(a.boot_seed + 2)
    prows = []
    for t in table:
        model, enc, sysname = t["model"], t["encoder"], t["system"]
        block = [r for r in by_model[model] if r["embedder"] in ("none", enc)]
        ref = {(r["seed"], r["case"]): r for r in block if r["system"] == REFERENCE}
        srows = [r for r in block if r["system"] == sysname]
        for k in POSTULATES:
            rec = dict(model=model, encoder=enc, system=sysname, postulate=POSTULATE_NAMES[k], cases=len(srows),
                       violation_pct=t[f"{k}_pct"], violation_seed_ci=t[f"{k}_seed_ci"])
            if sysname != REFERENCE:
                diffs, cases = defaultdict(list), {}
                for r in srows:
                    kk = (r["seed"], r["case"])
                    if kk not in ref or r[k] is None or ref[kk][k] is None:
                        continue
                    d = int(r[k]) - int(ref[kk][k])
                    diffs[r["seed"]].append(d)
                    cases[kk] = [d]
                ds = [d for v in diffs.values() for d in v]
                rec.update(added_pp=pct(mean(ds)), added_seed_ci=tuple(pct(x) for x in boot(diffs, mean, a.resamples, prng)),
                           added_case_ci=tuple(pct(x) for x in boot(cases, mean, a.resamples, prng)), added_n=len(ds))
            prows.append(rec)
    with open(os.path.join(outdir, "table6_postulates.csv"), "w", newline="") as fh:
        pf = ["model", "encoder", "system", "postulate", "cases", "violation_pct", "violation_seed_ci", "added_pp",
              "added_seed_ci", "added_case_ci", "added_n"]
        w = csv.DictWriter(fh, fieldnames=pf)
        w.writeheader()
        for t in prows:
            w.writerow({k: (f"{v[0]:.2f}..{v[1]:.2f}" if isinstance(v, tuple) and None not in v else ("" if isinstance(v, tuple) else v))
                        for k, v in ((f, t.get(f)) for f in pf)})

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
                                      (f2(t.get("added_consistency_all_pp")) + " " + ci(t.get("added_consistency_all_seed_ci")) + " " + ci(t.get("added_consistency_all_case_ci"))) if t["system"] != REFERENCE else "reference",
                                      (f2(t.get("added_consistency_imj_pp")) + " " + ci(t.get("added_consistency_imj_seed_ci"))) if t["system"] != REFERENCE else "",
                                      t.get("label", ""), f2(t["unparsed_pct"]), f2(t["malformed_decision_pct"]), f2(t["calls_per_case"]),
                                      "" if t["seconds_per_call"] is None else f"{t['seconds_per_call']:.4f}"]) + " |")
    md.append("")
    md.append("Rows marked 'encoder not used' come from one run per model and are identical in every encoder block. "
              f"Intervals: 95% percentile bootstrap, {a.resamples} resamples, bootstrap seed {a.boot_seed}.")
    md.append("Malformed write decisions are reported per system and model; no run or system is excluded. "
              "Unparsed answers are a check: 0 under option scoring.")
    md.append("Checks: " + ("all systems complete, no unparsed answer under option scoring" if not problems else "; ".join(problems)))
    if h6rows:
        md += ["", f"H6, equivalence test of {H6_SYSTEM} against FullContext (added answer-level inconsistency, paired per case; "
                   f"two one-sided tests at 0.05 = 90% case-level paired bootstrap interval; margin +/-{H6_MARGIN:g} points; "
                   "per model, pooled over input classes; per-class rows are descriptive only). Labels: whole interval inside "
                   f"+/-{H6_MARGIN:g} -> equivalent; at or above +{H6_MARGIN:g} -> not removed; at or below -{H6_MARGIN:g} -> "
                   "lower than the reference beyond the margin (favourable); otherwise inconclusive.", "",
               "| Model | Subset | Cases | Discordant | Added pp | 90% CI (cases) | 90% CI (seeds) | Label |", "|---|---|---|---|---|---|---|---|"]
        for t in h6rows:
            md.append(f"| {t['model']} | {t['subset']} | {t['cases']} | {t['discordant']} | {f2(t['added_pp'])} | {ci(t['ci90_case'])} | {ci(t['ci90_seed'])} | {t['label']} |")
    if prows:
        md += ["", "Every answer-level postulate (violation % [95% seed CI]; for the layers, added pp over FullContext, paired per "
                   "case, [95% seed CI] [95% case CI]). The real-model rows carry answer-level flags only; store-level rates "
                   "come from the exact-reasoner runs.", "",
               "| Model | Encoder | System | Postulate | Violation % | Added pp [seed CI] [case CI] |", "|---|---|---|---|---|---|"]
        for t in prows:
            add = "reference" if t["system"] == REFERENCE else (f2(t.get("added_pp")) + " " + ci(t.get("added_seed_ci")) + " " + ci(t.get("added_case_ci")))
            md.append(f"| {t['model']} | {t['encoder']} | {t['system']} | {t['postulate']} | {f2(t['violation_pct'])} {ci(t['violation_seed_ci'])} | {add} |")
    open(os.path.join(outdir, "table6.md"), "w").write("\n".join(md) + "\n")
    import json
    with open(os.path.join(outdir, "table6_checks.json"), "w") as fh:
        json.dump({"problems": problems, "complete_and_unparsed_zero": not problems}, fh, indent=1)
    print("\n".join(md))
    if problems:
        print("CHECKS FAILED:", len(problems), "problem(s)")


if __name__ == "__main__":
    main()
