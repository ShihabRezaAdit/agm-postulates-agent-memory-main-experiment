"""Summary of the A-Mem package check (llm/package_check_amem.py) and the naming rule.

    python llm/package_check_amem_summary.py --tag amem_test [--out results_llm] [--expected-cases 20] [--sample 8]

Naming rule (PM, 23 December 2026): the real name "A-Mem" requires at least 90% of messages agreeing on content
events (ADD, UPDATE, DELETE, each named by the message that created the note) AND at least 90% agreeing on link
decisions (the links of every new note, as the set of messages that created the linked notes). Reported separately:
the package's evolution calls, how often the model asked to evolve and which actions, neighbour tag/context rewrites
and how many hit a note outside the retrieved neighbours (released quirk), unresolved link entries, malformed replies,
and the overlap of retrieved notes (package search against the A-Mem-style retriever) for the questions of the two
persons asked in the real-model runs. Only complete cases count; incomplete or missing expected cases are listed.
Writes summary.json and summary.md into the tag folder (refused if they exist).
"""
import argparse, collections, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 0.90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_llm"))
    ap.add_argument("--expected-cases", type=int, default=0)
    ap.add_argument("--sample", type=int, default=8)
    a = ap.parse_args()
    d = os.path.abspath(os.path.join(a.out, a.tag))
    outs = [os.path.join(d, "summary.json"), os.path.join(d, "summary.md")]
    if any(os.path.exists(p) for p in outs):
        sys.exit(f"refused: {outs} exist (never overwritten)")
    rows, complete = collections.defaultdict(dict), {}
    for p in sorted(glob.glob(os.path.join(d, "events_*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            key = (r["seed"], r["case"])
            if r.get("case_complete"):
                complete[key] = r
            else:
                rows[key][r["message"]] = r
    msgs = [r for k in sorted(complete) for _, r in sorted(rows[k].items())]
    if not msgs:
        sys.exit(f"no complete case in {d}")
    n = len(msgs)
    c = sum(r["agree_content"] for r in msgs) / n
    l = sum(r["agree_links"] for r in msgs) / n
    both = sum(r["agree_content"] and r["agree_links"] for r in msgs) / n
    actions = collections.Counter(x for r in msgs for e in r["evolution"] for x in (e.get("actions") or []))
    calls = sum(r["evolution_calls"] for r in msgs)
    res = dict(cases=len(complete), messages=n, content_agreement=c, link_agreement=l, both_agreement=both,
               named=c >= THRESHOLD and l >= THRESHOLD, threshold=THRESHOLD,
               evolution_calls=calls, should_evolve=sum(1 for r in msgs for e in r["evolution"] if e.get("should_evolve")),
               actions=dict(actions), malformed=sum(r["malformed"] for r in msgs),
               unresolved_links=sum(r["unresolved_links"] for r in msgs),
               neighbour_rewrites=sum(len(r["neighbour_rewrites"]) for r in msgs),
               rewrites_outside_retrieved=sum(r["rewrites_outside_retrieved"] for r in msgs),
               retrieval_overlap=sum(x["retrieval_overlap"] for x in complete.values()) / len(complete),
               incomplete_cases=sorted(map(list, set(rows) - set(complete))))
    if a.expected_cases:
        res["missing_expected_cases"] = a.expected_cases - len(complete)
    dis = [r for r in msgs if not (r["agree_content"] and r["agree_links"])][:a.sample]
    md = [f"# A-Mem package check: {a.tag}\n",
          f"{len(complete)} complete cases, {n} messages.\n",
          f"- Content events: {100 * c:.1f}% of messages agree",
          f"- Link decisions: {100 * l:.1f}% of messages agree",
          f"- Both: {100 * both:.1f}%",
          f"- Naming rule (content >= 90% AND links >= 90%): {'A-Mem (real name)' if res['named'] else 'A-Mem-style (name kept)'}",
          f"- Evolution calls {calls}; asked to evolve {res['should_evolve']}; actions {dict(actions)}; malformed replies {res['malformed']}",
          f"- Neighbour tag/context rewrites {res['neighbour_rewrites']}, of which {res['rewrites_outside_retrieved']} outside the retrieved "
          "neighbours (released neighbour-selection quirk)",
          f"- Unresolved link entries {res['unresolved_links']}",
          f"- Retrieval overlap (top 10, questions of the two persons asked): {100 * res['retrieval_overlap']:.1f}%"]
    if res["incomplete_cases"] or res.get("missing_expected_cases"):
        md.append(f"- Incomplete cases {res['incomplete_cases']}; missing expected cases {res.get('missing_expected_cases', 0)}")
    md.append("\nDisagreements (sample):\n")
    for r in dis:
        md.append(f"- seed {r['seed']} case {r['case']} message {r['message']}: content {r['package']} vs {r['ours']}; "
                  f"links {r['package_links']} vs {r['ours_links']}")
    json.dump(res, open(outs[0], "w"), indent=1)
    open(outs[1], "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
