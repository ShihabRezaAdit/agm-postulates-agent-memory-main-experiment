"""Summary of a package check (llm/package_check_mem0.py): event agreement, disagreements by type, a sample.

    python llm/package_check_summary.py --tag pkgcheck_test [--out results_llm] [--sample 10] [--expected-cases 20]

Agreement = share of messages for which the re-implementation and the package produce the same multiset of write
events (ADD, UPDATE, DELETE; each named by the message that created the memory it touches); NONE = no event.
Also: the same share for the test inputs alone and for the messages where the package's extracted facts match the
facts given to the re-implementation (write step alone; the naming rule uses the main rate), malformed replies per
side, event counts per type on each side, and each disagreement
classified by the event types that occur on one side only. Only complete cases are counted; a case that is not
complete, or a missing expected case, is reported. Writes summary.json and summary.md into the tag folder; the
naming rule of the internal plan (real name at 90% agreement or more) is applied and printed.
"""
import argparse, collections, glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 0.90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_llm"))
    ap.add_argument("--sample", type=int, default=10)
    ap.add_argument("--expected-cases", type=int, default=0)
    a = ap.parse_args()
    d = os.path.abspath(os.path.join(a.out, a.tag))
    rows, complete = collections.defaultdict(dict), set()
    for p in sorted(glob.glob(os.path.join(d, "events_*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            key = (r["seed"], r["case"])
            if r.get("case_complete"):
                complete.add(key)
            else:
                rows[key][r["message"]] = r          # a resumed case keeps its last record per message
    incomplete = sorted(set(rows) - complete)
    msgs = [r for k in sorted(complete) for _, r in sorted(rows[k].items())]
    if not msgs:
        raise SystemExit(f"no complete case in {d}")
    agree = sum(r["agree"] for r in msgs)
    inputs = [r for r in msgs if r["is_input"]]
    fm = [r for r in msgs if r.get("facts_match")]
    mal = {side: sum(r.get(side + "_malformed", 0) for r in msgs) for side in ("ours", "package")}
    count = {side: collections.Counter(e[0] for r in msgs for e in r[side]) for side in ("ours", "package")}
    types, sample = collections.Counter(), []
    for r in msgs:
        if r["agree"]:
            continue
        o, p = collections.Counter(map(tuple, r["ours"])), collections.Counter(map(tuple, r["package"]))
        only_o, only_p = o - p, p - o
        label = "; ".join(sorted({f"{e[0]} only in the re-implementation" for e in only_o} | {f"{e[0]} only in the package" for e in only_p}))
        types[label] += 1
        if len(sample) < a.sample:
            sample.append(dict(seed=r["seed"], case=r["case"], message=r["message"], text=r["text"], gold_facts=r["gold_facts"],
                               ours=r["ours"], package=r["package"]))
    rate = agree / len(msgs)
    s = dict(tag=a.tag, complete_cases=len(complete), incomplete_cases=[list(k) for k in incomplete],
             expected_cases=a.expected_cases or None, messages=len(msgs), agreeing=agree, agreement=rate,
             inputs=len(inputs), inputs_agreeing=sum(r["agree"] for r in inputs),
             facts_match_messages=len(fm), facts_match_agreeing=sum(r["agree"] for r in fm),
             agreement_when_facts_match=(sum(r["agree"] for r in fm) / len(fm)) if fm else None,
             malformed_replies=dict(reimplementation=mal["ours"], package=mal["package"]),
             events_reimplementation=dict(count["ours"]), events_package=dict(count["package"]),
             disagreement_types=dict(types.most_common()), sample=sample,
             naming_rule=f"real name only at {THRESHOLD:.0%} agreement or more (naming rule, not a stopping rule)",
             name_in_paper="Mem0" if rate >= THRESHOLD else "Mem0-style")
    json.dump(s, open(os.path.join(d, "summary.json"), "w"), indent=1)
    md = [f"# Package check {a.tag}", "",
          f"Complete cases: {len(complete)}" + (f" of {a.expected_cases} expected" if a.expected_cases else "") +
          (f"; incomplete: {incomplete}" if incomplete else ""),
          f"Messages: {len(msgs)}; agreeing: {agree} ({100 * rate:.1f}%); test inputs: {s['inputs_agreeing']} of {len(inputs)}",
          f"Write step alone (messages where the package's extracted facts match the facts given to the re-implementation): "
          + (f"{s['facts_match_agreeing']} of {len(fm)} agree ({100 * s['agreement_when_facts_match']:.1f}%)" if fm else "no such message"),
          f"Malformed replies: re-implementation {mal['ours']}, package {mal['package']}",
          f"Events, re-implementation: {dict(count['ours'])}; package: {dict(count['package'])}",
          f"Name in the paper by the naming rule: {s['name_in_paper']}", "", "Disagreements by type:"]
    md += [f"- {k}: {v}" for k, v in types.most_common()] or ["- none"]
    md += ["", "Sample of disagreements:"]
    for x in sample:
        md.append(f"- seed {x['seed']} case {x['case']} message {x['message']}: \"{x['text']}\" | re-implementation {x['ours']} | package {x['package']}")
    open(os.path.join(d, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    if incomplete or (a.expected_cases and len(complete) != a.expected_cases):
        print("INCOMPLETE: not every expected case is complete")


if __name__ == "__main__":
    main()
