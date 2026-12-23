"""Reader selection from reread logs (llm/reread.py read), with admissibility conditions.

    python llm/analyze_reread.py <reread files or folders> [--out <folder>]

Rule (PM, 23 December 2026, recorded in the internal plan's decisions log before the reread; it replaces the rule of
the second diagnosis, which lacked admissibility conditions):
  admissible, for every model: probe accuracy >= 75%; accuracy on calls whose exact answer is "unknown" >= 75%;
  for lettered variants also mean letter mass >= 0.5 and answer change under reordering <= 10%
  (single-order lettered: listed order against "unknown" first; order-averaged: the average over the two orders with
  "unknown" last against the average over the two with "unknown" first);
  among admissible variants: highest accuracy against the exact answers on KernelWrite with exact writes, averaged
  over the models; variants within 1 point of the best are tied and the tie goes to fewer changes from the current
  reader (then the higher average, then the key). If no variant is admissible, the report says so and lists the
  variants by accuracy with the conditions each one fails.
Accuracies, letter mass and reordering are computed over all reads of a model (both systems); the selection
accuracy over KernelWrite with exact writes only. Also reported: full-context accuracy, the rebuilt answer-level
violation counts per system (as run_llm.py builds them), and how often variant a reproduces the inline answer.
Writes <out>/reread_selection.md and .json (out defaults to the first file's folder, created if missing; refused if
the reports exist). Internal diagnosis; no number here goes into the paper.
"""
import argparse, collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from logic import Formula
import postulates as P
import llm_backend as L
from reread import expand, load_reread, beliefs

KW = "KernelWrite with exact writes (upper bound)"
FC = "FullContext"
POSTULATES = ["success", "consistency", "inclusion", "vacuity", "relevance"]
THRESHOLDS = dict(letter_mass=0.5, reorder_change_pct=10.0, probe=75.0, unknown=75.0)


def pct(rs, ok):
    return 100 * sum(1 for r in rs if ok(r)) / len(rs) if rs else float("nan")


def metrics(rs, v):
    reading = L.REREAD_VARIANTS[v][3]
    ans = lambda r: r["results"][v]["answer"]
    m = dict(kw=pct([r for r in rs if r["system"] == KW], lambda r: ans(r) == r["exact"]),
             fc=pct([r for r in rs if r["system"] == FC], lambda r: ans(r) == r["exact"]),
             probe=pct([r for r in rs if r["kind"] == "probe"], lambda r: ans(r) == r["exact"]),
             unknown=pct([r for r in rs if r["exact"] == "unknown"], lambda r: ans(r) == r["exact"]),
             all=pct(rs, lambda r: ans(r) == r["exact"]))
    if reading == "letter":
        m["letter_mass"] = sum(r["results"][v]["letter_mass"] for r in rs) / len(rs)
        m["reorder_change_pct"] = pct(rs, lambda r: r["results"][v]["answer"] != r["results"][v]["answer_reordered"])
    elif reading == "letter_avg":
        m["letter_mass"] = sum(r["results"][v]["letter_mass"] for r in rs) / len(rs)
        m["reorder_change_pct"] = pct(rs, lambda r: r["results"][v]["answer_half1"] != r["results"][v]["answer_reordered"])
    fails = []
    if m["probe"] < THRESHOLDS["probe"]:
        fails.append(f"probe accuracy {m['probe']:.1f} < 75")
    if m["unknown"] < THRESHOLDS["unknown"]:
        fails.append(f"accuracy on unknown {m['unknown']:.1f} < 75")
    if "letter_mass" in m and m["letter_mass"] < THRESHOLDS["letter_mass"]:
        fails.append(f"letter mass {m['letter_mass']:.3f} < 0.5")
    if "reorder_change_pct" in m and m["reorder_change_pct"] > THRESHOLDS["reorder_change_pct"]:
        fails.append(f"reordering changes {m['reorder_change_pct']:.1f}% > 10%")
    m["fails"] = fails
    return m


def select(avg, admissible):
    if not admissible:
        return None, []
    best = max(avg[k] for k in admissible)
    tied = [k for k in admissible if avg[k] >= best - 1.0]
    ch = {k: L.REREAD_VARIANTS[k][5] for k in tied}
    m = min(ch.values())
    return sorted([k for k in tied if ch[k] == m], key=lambda k: (-avg[k], k))[0], tied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reread", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = expand(a.reread, "reread_*.jsonl")
    out = a.out or os.path.dirname(os.path.abspath(files[0]))
    os.makedirs(out, exist_ok=True)
    paths = [os.path.join(out, "reread_selection.md"), os.path.join(out, "reread_selection.json")]
    if any(os.path.exists(p) for p in paths):
        sys.exit(f"refused: {paths} exist (never overwritten)")
    cases, reads, variants = load_reread(files)
    V = [v for v in L.REREAD_VARIANTS if v in variants]
    models = sorted({k[0] for k in cases})
    allr = {m: [r for k, rs in reads.items() if k[0] == m for r in rs] for m in models}
    res = dict(models=models, thresholds=THRESHOLDS, variants={v: L.REREAD_VARIANTS[v][0] for v in V}, per_model={}, rebuilt={})
    md = ["# Reader selection from the reread (admissibility conditions)\n",
          f"Files: {', '.join(os.path.basename(p) for p in files)}. Models: {', '.join(models)}. Internal diagnosis on "
          "debugging seeds; no number here goes into the paper.\n",
          "Admissible (every model): probe accuracy >= 75%, accuracy where the exact answer is unknown >= 75%; lettered "
          "variants also letter mass >= 0.5 and answer change under reordering <= 10%.\n"]
    for m in models:
        rs = allr[m]
        res["per_model"][m] = {v: metrics(rs, v) for v in V}
        rep = [r for r in rs if "a" in r["results"]]
        same = sum(r["results"]["a"]["answer"] == r["inline"] for r in rep)
        res["per_model"][m]["_inline_reproduced"] = [same, len(rep)]
        md.append(f"\n## {m}\n\n{len(rs)} reads (KernelWrite with exact writes {sum(r['system'] == KW for r in rs)}, full-context "
                  f"{sum(r['system'] == FC for r in rs)}, probes {sum(r['kind'] == 'probe' for r in rs)}, exact unknown "
                  f"{sum(r['exact'] == 'unknown' for r in rs)}). Variant a reproduces the inline answer in {same} of {len(rep)}.\n\n"
                  "| variant | changes | KernelWrite exact | full-context | probes | exact unknown | letter mass | reordering changes | fails |\n"
                  "|---|---|---|---|---|---|---|---|---|")
        for v in V:
            x = res["per_model"][m][v]
            md.append(f"| {v} | {L.REREAD_VARIANTS[v][5]} | {x['kw']:.1f} | {x['fc']:.1f} | {x['probe']:.1f} | {x['unknown']:.1f} | "
                      f"{x['letter_mass']:.3f} | " if "letter_mass" in x else
                      f"| {v} | {L.REREAD_VARIANTS[v][5]} | {x['kw']:.1f} | {x['fc']:.1f} | {x['probe']:.1f} | {x['unknown']:.1f} | - | ")
            md[-1] += (f"{x['reorder_change_pct']:.1f}% | " if "reorder_change_pct" in x else "- | ") + ("; ".join(x["fails"]) or "admissible") + " |"
        md.append(f"\nRebuilt answer-level violation counts ({m}):\n\n| variant | system | cases | " + " | ".join(POSTULATES) + " |\n|---|---|---|" + "---|" * len(POSTULATES))
        res["rebuilt"][m] = {}
        for v in V + ["exact"]:
            ans = (lambda r: r["exact"]) if v == "exact" else (lambda r, v=v: r["results"][v]["answer"])
            cnt = collections.defaultdict(collections.Counter)
            for key, c in cases.items():
                if key[0] != m:
                    continue
                phi = Formula.conj([Formula.literal(*l) for l in c["phi"]])
                K0, K1 = beliefs(reads[key], c, ans)
                chk = P.check_basic(K0, K1, phi)
                cnt[key[2]]["cases"] += 1
                for p in POSTULATES:
                    cnt[key[2]][p] += bool(chk[p])
            res["rebuilt"][m][v] = {s: dict(c_) for s, c_ in cnt.items()}
            for s in sorted(cnt):
                md.append(f"| {v} | {'KernelWrite exact' if s == KW else 'full-context' if s == FC else s} | {cnt[s]['cases']} | "
                          + " | ".join(str(cnt[s][p]) for p in POSTULATES) + " |")
    avg = {v: sum(res["per_model"][m][v]["kw"] for m in models) / len(models) for v in V}
    admissible = [v for v in V if all(not res["per_model"][m][v]["fails"] for m in models)]
    chosen, tied = select(avg, admissible)
    res["selection"] = dict(average_kw_accuracy=avg, admissible=admissible, tied_within_1_point=tied, chosen=chosen,
                            chosen_description=L.REREAD_VARIANTS[chosen][0] if chosen else None, provisional=len(models) < 2)
    md.append("\n## Selection\n\n| variant | changes | " + " | ".join(models) + " | average | admissible |\n|---|---|" + "---|" * len(models) + "---|---|")
    for v in sorted(V, key=lambda v: -avg[v]):
        md.append(f"| {v} | {L.REREAD_VARIANTS[v][5]} | " + " | ".join(f"{res['per_model'][m][v]['kw']:.1f}" for m in models)
                  + f" | {avg[v]:.1f} | {'yes' if v in admissible else 'no'} |")
    prov = " (PROVISIONAL: fewer than two models)" if len(models) < 2 else ""
    if chosen:
        md.append(f"\n**Chosen reader{prov}: {chosen}, {L.REREAD_VARIANTS[chosen][0]}** (admissible: {', '.join(admissible)}; "
                  f"tied within 1 point: {', '.join(tied)}; the tie goes to fewer changes).")
    else:
        md.append(f"\n**No variant is admissible{prov}.** By accuracy on KernelWrite with exact writes: "
                  + "; ".join(f"{v} {avg[v]:.1f} (fails: " + " | ".join(f"{m}: {', '.join(res['per_model'][m][v]['fails'])}" for m in models
                                                            if res["per_model"][m][v]["fails"]) + ")"
                              for v in sorted(V, key=lambda v: -avg[v])[:5]) + ".")
    open(paths[0], "w").write("\n".join(md) + "\n")
    json.dump(res, open(paths[1], "w"), indent=1)
    print("\n".join(md))
    print(f"\nwritten {paths[0]} and {paths[1]}")


if __name__ == "__main__":
    main()
