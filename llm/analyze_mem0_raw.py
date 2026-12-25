"""Classification of Mem0-style decision replies (mem0ai 1.0.0's released update message and parser) from saved raw
outputs (run_llm.py --save-raw). Reads only; writes a JSON report when --json is given (never overwritten).

    python llm/analyze_mem0_raw.py --raw results_llm/diag_mem0_llama3.1-8b_seed2002 [--model llama3.1-8b] [--json f]

The released parser (llm/mem0_released.parse_update_reply, unchanged): the reply, after removing ONE code block that
encloses the whole reply (```json ... ```, anchored at both ends), must be one JSON value; otherwise the reply is
malformed and the package applies no event. Each malformed reply gets one type, in this order:
  truncated at the reply limit     the reply reached max_new_tokens (2,000)
  empty                            no text
  code instead of JSON             the reply starts with a code block in another language, or with def/class/import
  JSON with text around it         a JSON object decodes from the first "{" but the whole reply is not one JSON value
                                   (prose before it, an explanation after it, or text after the closing fence)
  no JSON object                   no "{" in the reply
  invalid JSON                     anything else
Also counted on every reply: replies that begin with prose, replies with text after the JSON, code fences.
Explanatory analysis for the paper (the released prompt and parser stay as they are).
"""
import argparse, collections, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mem0_released as R

SYSTEM = "Mem0-style"
DEC = json.JSONDecoder()


def classify(r):
    text = r.get("text") if r.get("text") is not None else (r.get("raw") or "")
    events, malformed, err = R.parse_update_reply(text, 1000)
    s = text.strip()
    first = s.find("{")
    flags = dict(code_fences="```" in s,
                 prose_before=first > 0 and bool(re.sub(r"```[a-zA-Z0-9]*", "", s[:first]).strip()) or (first < 0 and bool(s)),
                 text_after=False)
    if first >= 0:
        try:
            _, end = DEC.raw_decode(s, first)
            flags["text_after"] = bool(re.sub(r"```", "", s[end:]).strip())
        except ValueError:
            pass
    if not malformed:
        return None, flags
    if r.get("hit_token_limit"):
        return "truncated at the reply limit", flags
    if not s:
        return "empty", flags
    if re.match(r"^```(?!json\b)[a-zA-Z0-9]+", s) or re.match(r"^(def |class |import |from \w+ import)", s):
        return "code instead of JSON", flags
    if first < 0:
        return "no JSON object", flags
    try:
        DEC.raw_decode(s, first)
        return "JSON with text around it", flags
    except ValueError:
        return "invalid JSON", flags


def load(paths, model):
    recs = []
    for p in paths:
        files = sorted(glob.glob(os.path.join(p, "raw", "*.jsonl")) + glob.glob(os.path.join(p, "*.jsonl"))) if os.path.isdir(p) else [p]
        for f in files:
            for line in open(f, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    if r.get("kind") == "decision" and r.get("system") == SYSTEM and (not model or r.get("model") == model):
                        recs.append(r)
    return recs


def analyse(recs, examples=3, width=300):
    rep = dict(replies=len(recs), malformed=0, types=collections.Counter(), flags=collections.Counter(),
               flags_malformed=collections.Counter(), examples=collections.defaultdict(list),
               models=sorted({r.get("model") for r in recs}), max_new_tokens=sorted({r.get("max_new_tokens") for r in recs}, key=str),
               mean_new_tokens=(sum(r.get("new_tokens") or 0 for r in recs) / len(recs)) if recs else None)
    cut = lambda s: (s or "").replace("\n", "\\n")[:width]
    for r in recs:
        t, flags = classify(r)
        for k, v in flags.items():
            if v:
                rep["flags"][k] += 1
                if t:
                    rep["flags_malformed"][k] += 1
        if t is None:
            continue
        rep["malformed"] += 1
        rep["types"][t] += 1
        if len(rep["examples"][t]) < examples:
            rep["examples"][t].append(dict(where=f"{r.get('model')} seed {r.get('seed')} case {r.get('case')} call {r.get('call')}",
                                           new_tokens=r.get("new_tokens"), raw=cut(r.get("text"))))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--width", type=int, default=300)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    recs = load(a.raw, a.model)
    if not recs:
        sys.exit("no Mem0-style decision records found")
    rep = analyse(recs, a.examples, a.width)
    n, m = rep["replies"], rep["malformed"]
    print(f"== {', '.join(a.raw)}: {n} Mem0-style decisions (models {rep['models']}; reply limit {rep['max_new_tokens']}; "
          f"mean new tokens {rep['mean_new_tokens']:.1f}); malformed under the released parser {m} ({100 * m / n:.1f}%)")
    for t, c in rep["types"].most_common():
        print(f"  {t}: {c} ({100 * c / max(m, 1):.1f}% of malformed)")
    print("flags (all replies / malformed): " + ", ".join(f"{k} {rep['flags'][k]}/{rep['flags_malformed'][k]}"
                                                          for k in ("code_fences", "prose_before", "text_after")))
    for t, exs in rep["examples"].items():
        print(f"examples, {t}:")
        for e in exs:
            print(f"  - {e['where']} ({e['new_tokens']} new tokens): {e['raw']}")
    if a.json:
        if os.path.exists(a.json):
            sys.exit(f"refused: {a.json} exists")
        json.dump(dict(rep, types=dict(rep["types"]), flags=dict(rep["flags"]), flags_malformed=dict(rep["flags_malformed"]),
                       examples=dict(rep["examples"]), sources=a.raw), open(a.json, "w"), indent=1)
        print(f"wrote {a.json}")
    return rep


if __name__ == "__main__":
    main()
