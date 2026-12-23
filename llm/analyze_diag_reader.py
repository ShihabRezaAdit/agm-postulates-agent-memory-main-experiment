"""Analysis of the reader diagnosis log (llm/diag_reader.py): how often each reading gives the exact reasoner's answer.

    python llm/analyze_diag_reader.py <diag_*.jsonl> [--out <folder>]

Readings compared on the same calls: summed (main), length-normalised, lettered, and exact (the exact reasoner's
answer, which is correct by definition; its row is a check of the analysis).
Reports, per reading:
  - accuracy against the exact answers: overall, by system, by question type (question / probe), by stage
    (before / after the input), by role (focal / control person), by attribute, by the token length of the correct
    option, and by the correct answer (a value, "unknown", "yes", "no");
  - wrong "unknown" (chosen where the exact answer is something else), wrong "no" and wrong "yes" (probes), and
    wrong values (a value other than the exact one);
  - where the summed and length-normalised readings differ (and the lettered and summed): how often, by attribute,
    and which of the two is correct;
  - the answer-level postulate flags rebuilt from each reading's answers, exactly as run_llm.py builds them
    (question answers and probe answers of the focal and control person; "unknown" adds nothing), as violation
    rates per system.
Writes <out>/diag_reader_report.md and diag_reader_report.json (out defaults to the log's folder; refused if they
exist). Nothing is changed in the log.
"""
import argparse, collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from logic import ATTRS, Belief, Formula, VALID, lit_mask
from world import surf
import postulates as P

READINGS = [("summed", "answer_summed"), ("normalised", "answer_norm"), ("letter", "answer_letter"), ("exact", "exact")]
POSTULATES = ["success", "consistency", "inclusion", "vacuity", "relevance"]


def pct(k, n):
    return f"{100 * k / n:.1f}% ({k}/{n})" if n else "n/a"


def correct_class(r):
    x = r["exact"]
    return x if x in ("unknown", "yes", "no") else "a value"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.dirname(os.path.abspath(a.log))
    os.makedirs(out, exist_ok=True)
    paths = [os.path.join(out, "diag_reader_report.md"), os.path.join(out, "diag_reader_report.json")]
    if any(os.path.exists(p) for p in paths):
        sys.exit(f"refused: {paths} exist (never overwritten)")
    recs = [json.loads(l) for l in open(a.log, encoding="utf-8") if l.strip()]
    reads = [r for r in recs if r["kind"] in ("question", "probe")]
    cases = {(r["system"], r["case"]): r for r in recs if r["kind"] == "case"}
    if not reads:
        sys.exit("no questions in the log")
    res, md = {}, []
    md.append(f"# Reader diagnosis: {os.path.basename(a.log)}\n")
    md.append(f"{len(reads)} questions and probes, {len(cases)} system-cases. Correct = the exact reasoner's answer on "
              f"the same memory block. Internal diagnosis on a debugging seed; no number here goes into the paper.\n")

    groups = [("system", lambda r: r["system"]), ("question type", lambda r: r["kind"]), ("stage", lambda r: r["stage"]),
              ("role", lambda r: r["role"]), ("attribute", lambda r: r["attribute"] if r["kind"] == "question" else "probe"),
              ("tokens of the correct option", lambda r: r["tokens"].get(r["exact"], "?")),
              ("correct answer", correct_class)]
    for title, key in [("overall", lambda r: "all")] + groups:
        md.append(f"\n## Accuracy by {title}\n\n| {title} | n | " + " | ".join(k for k, _ in READINGS) + " |\n|---|---|" + "---|" * len(READINGS))
        tab = collections.defaultdict(list)
        for r in reads:
            tab[key(r)].append(r)
        res[f"accuracy_by_{title}"] = {}
        for g in sorted(tab, key=str):
            rs = tab[g]
            acc = {k: sum(r[f] == r["exact"] for r in rs) for k, f in READINGS}
            res[f"accuracy_by_{title}"][str(g)] = dict(n=len(rs), **acc)
            md.append(f"| {g} | {len(rs)} | " + " | ".join(f"{100 * acc[k] / len(rs):.1f}" for k, _ in READINGS) + " |")

    md.append("\n## Kinds of wrong answers\n\n| reading | wrong | wrong 'unknown' | wrong 'no' | wrong 'yes' | wrong value |\n|---|---|---|---|---|---|")
    res["wrong"] = {}
    for k, f in READINGS:
        w = [r for r in reads if r[f] != r["exact"]]
        d = dict(wrong=len(w), unknown=sum(r[f] == "unknown" for r in w), no=sum(r[f] == "no" for r in w),
                 yes=sum(r[f] == "yes" for r in w), value=sum(r[f] not in ("unknown", "yes", "no") for r in w))
        res["wrong"][k] = d
        md.append(f"| {k} | {pct(d['wrong'], len(reads))} | {d['unknown']} | {d['no']} | {d['yes']} | {d['value']} |")
    md.append("\nWrong 'unknown': the reading says unknown where the memories determine the answer. Wrong value: "
              "another value than the determined one, or a value where the exact answer is unknown.")

    for (ka, fa), (kb, fb) in ((READINGS[0], READINGS[1]), (READINGS[0], READINGS[2])):
        d = [r for r in reads if r[fa] != r[fb]]
        res[f"differ_{ka}_{kb}"] = dict(n=len(d), only_a_correct=sum(r[fa] == r["exact"] for r in d),
                                        only_b_correct=sum(r[fb] == r["exact"] for r in d))
        md.append(f"\n## Where the {ka} and {kb} readings differ\n\n{pct(len(d), len(reads))} of the calls; "
                  f"{ka} correct in {res[f'differ_{ka}_{kb}']['only_a_correct']}, {kb} correct in "
                  f"{res[f'differ_{ka}_{kb}']['only_b_correct']}, neither in "
                  f"{len(d) - res[f'differ_{ka}_{kb}']['only_a_correct'] - res[f'differ_{ka}_{kb}']['only_b_correct']}.\n")
        by = collections.Counter(r["attribute"] if r["kind"] == "question" else "probe" for r in d)
        md.append("By attribute: " + ", ".join(f"{g} {c}" for g, c in sorted(by.items())) + ".")
        pairs = collections.Counter((r[fa], r[fb], r["exact"]) for r in d)
        md.append(f"\nMost frequent ({ka}, {kb}, exact): " + "; ".join(f"{x} x{c}" for x, c in pairs.most_common(8)) + ".")

    # answer-level postulate flags rebuilt from each reading
    md.append("\n## Answer-level violation rates rebuilt from each reading (as run_llm.py builds them)\n")
    res["violations"] = {}
    to_v = {(a, surf(v)): v for a in ATTRS for v in ATTRS[a]}
    for k, f in READINGS:
        flags = collections.defaultdict(lambda: collections.Counter())
        n_sys = collections.Counter()
        for (system, case), c in sorted(cases.items(), key=str):
            phi = Formula.conj([Formula.literal(*l) for l in c["phi"]])
            beliefs = {}
            for stage in ("before", "after"):
                b = Belief({c["focal"]: VALID, c["control"]: VALID})
                for r in reads:
                    if r["system"] != system or r["case"] != case or r["stage"] != stage:
                        continue
                    ans = r[f]
                    if r["kind"] == "question" and ans != "unknown":
                        b.m[r["person"]] = b.get(r["person"]) & lit_mask(r["attribute"], to_v[(r["attribute"], ans)])
                    elif r["kind"] == "probe" and ans in ("yes", "no"):
                        b.m[r["person"]] = b.get(r["person"]) & lit_mask(r["attribute"], r["value"], ans == "no")
                beliefs[stage] = b
            chk = P.check_basic(beliefs["before"], beliefs["after"], phi)
            n_sys[system] += 1
            for p in POSTULATES:
                flags[system][p] += bool(chk[p])
            flags[system]["inconsistent before the input"] += not beliefs["before"].consistent()
        res["violations"][k] = {s: dict(cases=n_sys[s], **flags[s]) for s in n_sys}
        md.append(f"\n{k} reading\n\n| system | cases | " + " | ".join(POSTULATES) + " | inconsistent before the input |\n|---|---|" + "---|" * (len(POSTULATES) + 1))
        for s in n_sys:
            md.append(f"| {s} | {n_sys[s]} | " + " | ".join(str(flags[s][p]) for p in POSTULATES) + f" | {flags[s]['inconsistent before the input']} |")
    md.append("\nCounts are violations (as in the rows: success is counted as violated only when the belief set is "
              "consistent, so an inconsistent answer set never counts as a success violation).")
    open(paths[0], "w").write("\n".join(md) + "\n")
    json.dump(res, open(paths[1], "w"), indent=1)
    print("\n".join(md))
    print(f"\nwritten {paths[0]} and {paths[1]}")


if __name__ == "__main__":
    main()
