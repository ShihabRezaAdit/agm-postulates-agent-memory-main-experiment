"""Analysis of the second reader diagnosis (llm/diag_reader_variants.py) and the reader selection.

    python llm/analyze_reader_variants.py <variants_*.jsonl> [<variants_*.jsonl> ...] [--out <folder>]

Selection rule (PM, 23 December 2026, fixed before the job ran; internal plan, decisions log): the chosen reader is
the variant with the highest accuracy against the exact answers on KernelWrite with exact writes, averaged over the
two models (Qwen3-8B and Llama-3.1-8B-Instruct); variants within 1 point of the best average count as tied, and a tie
goes to the simpler variant (fewer changes from the current reader: a 0; b, c 1; d, e 2; f 3); among tied variants
with the same number of changes, the higher average wins (then the earlier letter). With fewer than two models the
selection is printed as provisional.

Reported for every variant and model: accuracy on KernelWrite with exact writes (selection), on the full-context
agent, on probes, and on calls whose exact answer is "unknown"; for lettered variants the letter-position check
(share of calls whose answer changes when "unknown" is shown first, and the accuracy in that order); and the
answer-level violation counts rebuilt from the variant's answers exactly as run_llm.py builds them, per system.
Writes <out>/reader_variants_report.md and .json (out defaults to the first log's folder; refused if they exist).
"""
import argparse, collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from logic import ATTRS, Belief, Formula, VALID, lit_mask
from world import surf
import postulates as P
import llm_backend as L

KW = "KernelWrite with exact writes (upper bound)"
FC = "FullContext"
POSTULATES = ["success", "consistency", "inclusion", "vacuity", "relevance"]
TO_V = {(a, surf(v)): v for a in ATTRS for v in ATTRS[a]}


def rebuild(reads, cases, answer):
    """Violation counts per system from the answers given by answer(record), as run_llm.py builds the flags."""
    flags = collections.defaultdict(collections.Counter)
    for (model, system, seed, case), c in cases.items():
        phi = Formula.conj([Formula.literal(*l) for l in c["phi"]])
        bel = {}
        for stage in ("before", "after"):
            b = Belief({c["focal"]: VALID, c["control"]: VALID})
            for r in reads[(model, system, seed, case, stage)]:
                ans = answer(r)
                if r["kind"] == "question" and ans != "unknown":
                    b.m[r["person"]] = b.get(r["person"]) & lit_mask(r["attribute"], TO_V[(r["attribute"], ans)])
                elif r["kind"] == "probe" and ans in ("yes", "no"):
                    b.m[r["person"]] = b.get(r["person"]) & lit_mask(r["attribute"], r["value"], ans == "no")
            bel[stage] = b
        chk = P.check_basic(bel["before"], bel["after"], phi)
        flags[(model, system)]["cases"] += 1
        for p in POSTULATES:
            flags[(model, system)][p] += bool(chk[p])
    return flags


def acc(rs, f):
    return 100 * sum(f(r) == r["exact"] for r in rs) / len(rs) if rs else float("nan")


def select(avg, n_models):
    best = max(avg.values())
    tied = [k for k in avg if avg[k] >= best - 1.0]
    changes = {k: L.READER_VARIANTS[k][4] for k in avg}
    m = min(changes[k] for k in tied)
    cands = sorted([k for k in tied if changes[k] == m], key=lambda k: (-avg[k], k))
    return cands[0], tied, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.dirname(os.path.abspath(a.logs[0]))
    os.makedirs(out, exist_ok=True)
    paths = [os.path.join(out, "reader_variants_report.md"), os.path.join(out, "reader_variants_report.json")]
    if any(os.path.exists(p) for p in paths):
        sys.exit(f"refused: {paths} exist (never overwritten)")
    recs = []
    for p in a.logs:
        recs += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    runs = [r for r in recs if r["kind"] == "run"]
    model_of_file = []
    reads_all = [r for r in recs if r["kind"] in ("question", "probe")]
    models = sorted({r["model"] for r in reads_all})
    cases = {}
    cur_model = None
    for r in recs:                                   # case lines carry no model: take it from the file's run line
        if r["kind"] == "run":
            cur_model = r["model"]
        elif r["kind"] == "case":
            cases[(cur_model, r["system"], r["seed"], r["case"])] = r
    reads = collections.defaultdict(list)
    for r in reads_all:
        reads[(r["model"], r["system"], r["seed"], r["case"], r["stage"])].append(r)
    V = list(L.READER_VARIANTS)
    res = dict(models=models, runs=[{k: r.get(k) for k in ("model", "model_id", "seeds", "git_commit", "git_commit_source",
                                                           "git_dirty_files", "slurm_job_id", "start_utc")} for r in runs],
               variants={k: L.READER_VARIANTS[k][0] for k in V}, per_model={}, rebuilt={})
    md = ["# Reader variants: selection\n",
          f"Logs: {', '.join(os.path.basename(p) for p in a.logs)}. Models: {', '.join(models)}. "
          f"{len(reads_all)} questions and probes. Internal diagnosis on debugging seeds; no number here goes into the paper.\n",
          "Variants: " + "; ".join(f"{k} = {L.READER_VARIANTS[k][0]} ({L.READER_VARIANTS[k][4]} changes)" for k in V) + ".\n"]
    for mdl in models:
        rs = [r for r in reads_all if r["model"] == mdl]
        kw = [r for r in rs if r["system"] == KW]
        fc = [r for r in rs if r["system"] == FC]
        pr = [r for r in rs if r["kind"] == "probe"]
        un = [r for r in rs if r["exact"] == "unknown"]
        d = {}
        for k in V:
            f = lambda r, k=k: r["variants"][k]["answer"]
            row = dict(kw=acc(kw, f), fc=acc(fc, f), probe=acc(pr, f), unknown=acc(un, f), all=acc(rs, f))
            if L.READER_VARIANTS[k][3] == "letter":
                f2 = lambda r, k=k: r["variants"][k]["answer_unknown_first"]
                row["position_changes_pct"] = 100 * sum(r["variants"][k]["answer"] != r["variants"][k]["answer_unknown_first"] for r in rs) / len(rs)
                row["kw_unknown_first"] = acc(kw, f2)
                row["mean_letter_mass"] = sum(r["variants"][k]["letter_mass"] for r in rs) / len(rs)
            else:
                f3 = lambda r, k=k: r["variants"][k]["answer_norm"]
                row["kw_length_normalised"] = acc(kw, f3)
            d[k] = row
        res["per_model"][mdl] = dict(n_kw=len(kw), n_fc=len(fc), n_probe=len(pr), n_unknown=len(un), variants=d)
        md.append(f"\n## {mdl}\n\nCalls: KernelWrite with exact writes {len(kw)}, full-context agent {len(fc)}, probes {len(pr)}, "
                  f"exact answer unknown {len(un)}.\n\n| variant | KernelWrite exact (selection) | full-context | probes | exact unknown | "
                  f"all | letter position: answers changed | KernelWrite exact, unknown first | mean letter mass |\n"
                  "|---|---|---|---|---|---|---|---|---|")
        for k in V:
            r = d[k]
            md.append(f"| {k} | {r['kw']:.1f} | {r['fc']:.1f} | {r['probe']:.1f} | {r['unknown']:.1f} | {r['all']:.1f} | "
                      + (f"{r['position_changes_pct']:.1f}% | {r['kw_unknown_first']:.1f} | {r['mean_letter_mass']:.3f} |"
                         if "position_changes_pct" in r else "- | - | - |"))
        # rebuilt violations
        md.append(f"\nRebuilt answer-level violation counts ({mdl}; exact = the exact answers, a check):\n\n| variant | system | cases | "
                  + " | ".join(POSTULATES) + " |\n|---|---|---|" + "---|" * len(POSTULATES))
        sub_cases = {k_: c for k_, c in cases.items() if k_[0] == mdl}
        res["rebuilt"][mdl] = {}
        for k in V + ["exact"]:
            ans = (lambda r: r["exact"]) if k == "exact" else (lambda r, k=k: r["variants"][k]["answer"])
            fl = rebuild(reads, sub_cases, ans)
            res["rebuilt"][mdl][k] = {s: dict(fl[(mdl, s)]) for (_, s) in fl}
            for (_, s) in sorted(fl):
                c = fl[(mdl, s)]
                md.append(f"| {k} | {'KernelWrite exact' if s == KW else 'full-context'} | {c['cases']} | " + " | ".join(str(c[p]) for p in POSTULATES) + " |")
    avg = {k: sum(res["per_model"][m]["variants"][k]["kw"] for m in models) / len(models) for k in V}
    chosen, tied, best = select(avg, len(models))
    provisional = len(models) < 2
    res["selection"] = dict(average_kw_accuracy=avg, best=best, tied_within_1_point=tied, chosen=chosen,
                            chosen_description=L.READER_VARIANTS[chosen][0], provisional=provisional)
    md.append("\n## Selection (accuracy on KernelWrite with exact writes, averaged over the models)\n\n| variant | changes | "
              + " | ".join(models) + " | average | within 1 point of the best |\n|---|---|" + "---|" * len(models) + "---|---|")
    for k in sorted(V, key=lambda k: -avg[k]):
        md.append(f"| {k} | {L.READER_VARIANTS[k][4]} | " + " | ".join(f"{res['per_model'][m]['variants'][k]['kw']:.1f}" for m in models)
                  + f" | {avg[k]:.1f} | {'yes' if k in tied else ''} |")
    md.append(f"\n**Chosen reader{' (PROVISIONAL: fewer than two models)' if provisional else ''}: {chosen}, "
              f"{L.READER_VARIANTS[chosen][0]}** (best average {best:.1f}; tied within 1 point: {', '.join(tied)}; the tie "
              f"goes to the fewest changes).")
    open(paths[0], "w").write("\n".join(md) + "\n")
    json.dump(res, open(paths[1], "w"), indent=1)
    print("\n".join(md))
    print(f"\nwritten {paths[0]} and {paths[1]}")


if __name__ == "__main__":
    main()
