"""Summary of saved raw model outputs (run_llm.py --save-raw): parse rates and failure types, with examples.

    python llm/raw_summary.py --tag diag_raw_seed2001 [--examples 3] [--width 220]

Reads <out>/<tag>/raw/*.jsonl and the provenance records of the tag. Prints the chat-template check (is thinking
really off), then per system and call kind: calls, parsed, "unknown", unparsed or malformed, share of outputs that
reached the token limit or contain thinking tags, and each failure type with examples (question, allowed options,
raw output). Reads only; writes nothing.
"""
import argparse, collections, glob, json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))


def failure_type(r):
    raw, text = r.get("raw") or "", r.get("text") or ""
    if "<think>" in raw or "</think>" in raw:
        return "thinking tags in the output"
    if r["kind"] == "decision":
        err = r.get("parse_error") or ""
        if r.get("hit_token_limit"):
            return "reached the token limit (JSON cut off)"
        if err.startswith("AttributeError"):
            return "no JSON object in the output"
        if err.startswith("JSONDecodeError"):
            return "invalid JSON" + (" (inside code fences)" if "```" in text else "")
        if err.startswith("KeyError"):
            return "JSON without the key 'memory'"
        return "other: " + err[:60]
    if not text.strip():
        return "empty output"
    if r.get("hit_token_limit"):
        return "reached the token limit (answer cut off)"
    if len(text.split()) > 3:
        return "sentence instead of one option"
    return "short answer that is not an allowed option"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_llm"))
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--width", type=int, default=220)
    a = ap.parse_args()
    d = os.path.abspath(os.path.join(a.out, a.tag))
    cut = lambda s: (s or "").replace("\n", "\\n")[:a.width]
    for p in sorted(glob.glob(os.path.join(d, "provenance_*.json")))[:1]:
        chk = json.load(open(p)).get("chat_template_check")
        print("CHAT TEMPLATE CHECK (" + os.path.basename(p) + "):")
        for k, v in (chk or {}).items():
            print(f"  {k}: {v!r}")
    recs = []
    for p in sorted(glob.glob(os.path.join(d, "raw", "*.jsonl"))):
        with open(p, encoding="utf-8") as fh:
            recs += [json.loads(l) for l in fh if l.strip()]
    if not recs:
        raise SystemExit(f"no raw records in {d}/raw")
    print(f"\nRAW RECORDS: {len(recs)} calls from {len(glob.glob(os.path.join(d, 'raw', '*.jsonl')))} file(s)")
    groups = collections.defaultdict(list)
    for r in recs:
        groups[(r.get("system"), r["kind"])].append(r)
    print(f"\n{'system':48} {'kind':9} {'calls':>6} {'parsed':>7} {'unknown':>8} {'failed':>7} {'failed%':>8} {'limit%':>7} {'think%':>7} {'mean new tok':>13}")
    for (sysn, kind), rs in sorted(groups.items()):
        failed = [r for r in rs if r.get("parse_error")]
        unk = [r for r in rs if r.get("parsed") == "unknown"]
        ok = len(rs) - len(failed) - len(unk)
        lim = sum(1 for r in rs if r.get("hit_token_limit"))
        th = sum(1 for r in rs if "<think>" in (r.get("raw") or "") or "</think>" in (r.get("raw") or ""))
        mt = sum(r.get("new_tokens") or 0 for r in rs) / len(rs)
        print(f"{sysn:48} {kind:9} {len(rs):6d} {ok:7d} {len(unk):8d} {len(failed):7d} {100 * len(failed) / len(rs):7.1f}% "
              f"{100 * lim / len(rs):6.1f}% {100 * th / len(rs):6.1f}% {mt:13.1f}")
    print("\nFAILURE TYPES (all systems), with examples:")
    by_type = collections.defaultdict(list)
    for r in recs:
        if r.get("parse_error"):
            by_type[(r["kind"], failure_type(r))].append(r)
    for (kind, t), rs in sorted(by_type.items(), key=lambda x: -len(x[1])):
        print(f"\n[{kind}] {t}: {len(rs)} calls; by system: " + ", ".join(f"{k}: {v}" for k, v in collections.Counter(r.get('system') for r in rs).most_common()))
        for r in rs[:a.examples]:
            q = re.search(r"Question: (.*)\nOptions: (.*)\n", r.get("prompt", ""))
            head = f"Q: {q.group(1)} | options: {q.group(2)}" if q else f"prompt {r.get('prompt_id')} ({len(r.get('prompt', ''))} chars)"
            print(f"   - {r.get('system')}, seed {r.get('seed')} case {r.get('case')}, call {r.get('call')}: {cut(head)}")
            print(f"     raw ({r.get('new_tokens')}/{r.get('max_new_tokens')} tokens): {cut(r.get('raw'))}")
            print(f"     error: {r.get('parse_error')}")
    dec = [r for r in recs if r["kind"] == "decision" and not r.get("parse_error")]
    if dec:
        evs = collections.Counter()
        for r in dec:
            for i, e in json.loads(r["parsed"]):
                evs["event " + (e.upper() if e.upper() in ("ADD", "UPDATE", "DELETE", "NONE") else "not allowed: " + e[:20])] += 1
                evs["id " + ("number" if i.isdigit() else "new" if i == "new" else "other")] += 1
        print("\nPARSED DECISIONS: " + ", ".join(f"{k}: {v}" for k, v in sorted(evs.items())))


if __name__ == "__main__":
    main()
