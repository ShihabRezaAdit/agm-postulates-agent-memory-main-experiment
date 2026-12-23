"""Descriptive analysis of the naturalness check (nothing in the study depends on it).

    python naturalness/analyze_ratings.py [--combined <csv>] [--out <folder>]
    (default --combined: ../Naturalness_Check/3_Internal_DO_NOT_SEND/ratings_combined.csv, relative to Experiment_Code)

Per question: distribution of the answers per rater and over both raters (the answers are categories, so no mean is
given). Agreement between the two raters: raw percent agreement, and Cohen's kappa, which corrects for the agreement
expected by chance from each rater's own answer frequencies. Clear (yes / no / unclear) is nominal, so the
unweighted kappa is used; Natural (natural / acceptable / awkward) is ordered, so a linearly weighted kappa is used,
in which "natural" against "awkward" counts as a larger disagreement than "natural" against "acceptable". Kappa
can be low when almost every answer falls into one category even if raw agreement is high, so both are reported.
95% intervals: percentile bootstrap over items, 2,000 resamples, seed 20261222. Flagged messages: Clear "no" or
"unclear", and Natural "awkward", by at least one rater (and by both), listed with both ratings; they are reported,
not dropped. Writes analysis.md and analysis.json next to the combined file (refused if they exist).
"""
import argparse, csv, json, os, random, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_workbook import CLEAR, NATURAL


def kappa(a, b, cats, weighted=False):
    k, n = len(cats), len(a)
    idx = {c: i for i, c in enumerate(cats)}
    w = [[1 - abs(i - j) / (k - 1) if weighted else float(i == j) for j in range(k)] for i in range(k)]
    po = sum(w[idx[x]][idx[y]] for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    pe = sum(w[i][j] * pa[ci] / n * pb[cj] / n for i, ci in enumerate(cats) for j, cj in enumerate(cats))
    return None if pe >= 1 else (po - pe) / (1 - pe)


def boot(a, b, f, n=2000, seed=20261222):
    rng = random.Random(seed)
    m = len(a)
    vals = []
    for _ in range(n):
        ix = [rng.randrange(m) for _ in range(m)]
        v = f([a[i] for i in ix], [b[i] for i in ix])
        if v is not None:
            vals.append(v)
    if not vals:
        return (None, None)
    vals.sort()
    return (vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined", default=os.path.join(HERE, "..", "..", "Naturalness_Check", "3_Internal_DO_NOT_SEND", "ratings_combined.csv"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.combined)))
    out = a.out or os.path.dirname(os.path.abspath(a.combined))
    paths = [os.path.join(out, "analysis.md"), os.path.join(out, "analysis.json")]
    if any(os.path.exists(p) for p in paths):
        sys.exit("refused: analysis files exist (never overwritten)")
    res, md = {"items": len(rows)}, [f"# Naturalness and clarity check: {len(rows)} messages, two raters (descriptive only)", ""]
    for q, cats, weighted in (("clear", CLEAR, False), ("natural", NATURAL, True)):
        A, B = [r[q + "_a"] for r in rows], [r[q + "_b"] for r in rows]
        dist = {"rater A": dict(Counter(A)), "rater B": dict(Counter(B)), "both raters": dict(Counter(A + B))}
        pct = sum(x == y for x, y in zip(A, B)) / len(rows)
        kp = kappa(A, B, cats, weighted)
        res[q] = dict(distribution=dist, percent_agreement=pct, percent_agreement_ci=boot(A, B, lambda x, y: sum(i == j for i, j in zip(x, y)) / len(x)),
                      kappa=kp, kappa_ci=boot(A, B, lambda x, y: kappa(x, y, cats, weighted)),
                      kappa_kind="linearly weighted Cohen's kappa" if weighted else "Cohen's kappa (unweighted)")
        md += [f"## {q.capitalize()} ({' / '.join(cats)})", ""]
        md += [f"- {who}: " + ", ".join(f"{c} {d.get(c, 0)}" for c in cats) for who, d in dist.items()]
        ci = lambda c: "" if None in c else f" [{c[0]:.2f}, {c[1]:.2f}]"
        md += [f"- Raw agreement: {100 * pct:.1f}%{ci(tuple(100 * x for x in res[q]['percent_agreement_ci']) if None not in res[q]['percent_agreement_ci'] else (None, None))}",
               f"- {res[q]['kappa_kind']}: " + ("not defined (all answers in one category)" if kp is None else f"{kp:.2f}{ci(res[q]['kappa_ci'])}"), ""]
    flag = {"clear: no or unclear": lambda r, s: r["clear_" + s] in ("no", "unclear"), "natural: awkward": lambda r, s: r["natural_" + s] == "awkward"}
    res["flagged"] = {}
    for name, f in flag.items():
        one = [r for r in rows if f(r, "a") or f(r, "b")]
        both = [r for r in rows if f(r, "a") and f(r, "b")]
        res["flagged"][name] = dict(at_least_one_rater=len(one), share=len(one) / len(rows), both_raters=len(both),
                                    items=[dict(id=r["id"], text=r["text"], kind=r["kind"], a=(r["clear_a"], r["natural_a"]), b=(r["clear_b"], r["natural_b"]),
                                                notes=[x for x in (r["note_a"], r["note_b"]) if x]) for r in one])
        md += [f"## Flagged, {name}: {len(one)} of {len(rows)} ({100 * len(one) / len(rows):.0f}%) by at least one rater, {len(both)} by both", ""]
        md += [f"- {r['id']} ({r['kind']}): \"{r['text']}\" | A: {r['clear_a']}, {r['natural_a']} | B: {r['clear_b']}, {r['natural_b']}" for r in one] or ["- none"]
        md.append("")
    json.dump(res, open(paths[1], "w"), indent=1)
    open(paths[0], "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
