"""Classification of KernelWrite (model decides the writes) decision replies from saved raw outputs (run_llm.py
--save-raw), and the effect of one candidate uniform parser fix. Reads only; writes a JSON report when --json is given
(never overwritten).

    python llm/analyze_kernel_raw.py --raw results_llm/diag_kernel_phi4mini_seed2002 [more folders or files]
        [--model phi4-mini] [--examples 3] [--json <report.json>]

The current parser (llm_backend.LLMMem0._write_project, unchanged): the greedy span from the first "{" to the last
"}" must be valid JSON with a key "memory"; otherwise the reply is malformed and every new fact is added.
Each malformed reply gets one type, in this order:
  truncated at the reply limit   the reply reached max_new_tokens (256)
  empty                          no text
  no JSON object                 no "{ ... }" span in the reply
  wrong keys                     the span is valid JSON but has no list under "memory"
  more than one JSON object      the span is not valid JSON, but a valid object starts at the first "{" (text or a
                                 second object follows it)
  invalid JSON                   anything else that does not decode (with a hint: single quotes, trailing comma,
                                 comment, unescaped newline, other)
Independent flags on every reply: code fences, prose before the first "{", prose after the last "}".
KernelWrite v2 replies (records with a "prefill" field, 24 December 2026): the text is the pre-fill plus the
continuation; a reply is malformed only when the parser fails AND the v2 fallback (llm_backend.bare_list_events, the
same rule as fix B) does not read it; replies read by the fallback are counted separately. --gate P exits with status
1 when the malformed share of any model is above P percent (the validation gate of v2).
Candidate fix B (added 24 December 2026, also for the report only): where the current parser fails, a reply that
is, apart from code fences and white space, exactly one JSON array of objects is read as the memory list.
Candidate uniform fix A (not applied anywhere; for the report only): take the first JSON object, in reading order, that
decodes from a "{" (json.JSONDecoder.raw_decode) and has a list under "memory". For every reply the report gives:
recovered (malformed now, parsed by the candidate) and changed (parsed now, but the candidate reads different events),
so the effect on runs made with the current parser can be judged.
"""
import argparse, collections, glob, json, os, re, sys

SYSTEM = "KernelWrite (model decides the writes)"
DEC = json.JSONDecoder()


def current_parse(text):
    """The current parser's result: (events or None, error)."""
    try:
        ev = json.loads(re.search(r"\{.*\}", text, re.S).group(0))["memory"]
        return ev, None
    except Exception as ex:
        return None, f"{type(ex).__name__}: {str(ex)[:120]}"


def candidate_parse(text):
    """First object decodable from a '{' that has a list under 'memory'; None if there is none."""
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = DEC.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("memory"), list):
            return obj["memory"]
    return None


def bare_list_parse(text):
    """Second candidate, used only where the current parser fails: the reply is, apart from code fences and white
    space, exactly one JSON array whose items are all objects; it is read as the memory list ([] = nothing changes).
    Code, prose or anything else around the array is not read."""
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t).strip()
    try:
        obj = json.loads(t)
    except ValueError:
        return None
    if isinstance(obj, list) and all(isinstance(x, dict) for x in obj):
        return obj
    return None


def events_key(ev):
    out = []
    for r in ev or []:
        if isinstance(r, dict):
            out.append((str(r.get("id", "")), str(r.get("event", "NONE")).upper(), str(r.get("text", ""))))
        else:
            out.append(("not an object", str(r)[:40], ""))
    return out


def invalid_hint(span):
    if re.search(r"'\w+'\s*:", span):
        return "single quotes"
    if re.search(r",\s*[\]}]", span):
        return "trailing comma"
    if re.search(r"(^|\s)(//|#)", span):
        return "comment"
    if re.search(r'"[^"\n]*\n[^"]*"', span):
        return "unescaped newline in a string"
    return "other"


def classify(r):
    """(type or None if parsed now, flags, candidate events, current events)."""
    text = r.get("text") if r.get("text") is not None else (r.get("raw") or "")
    cur, err = current_parse(text)
    cand = candidate_parse(text)
    first, last = text.find("{"), text.rfind("}")
    flags = dict(code_fences="```" in text,
                 prose_before=first > 0 and bool(re.sub(r"```(json)?|[\[\s]", "", text[:first])),
                 prose_after=last >= 0 and bool(re.sub(r"```|[\]\s]", "", text[last + 1:]).replace("<|end|>", "")))
    if err is None:                      # the backend counts a reply as malformed only when this raises
        return None, flags, cand, cur
    if r.get("prefill") and bare_list_parse(text) is not None:
        return "read by the v2 fallback", flags, cand, None
    if r.get("hit_token_limit"):
        t = "truncated at the reply limit"
    elif not text.strip():
        t = "empty"
    elif first < 0 or last < first:
        t = "no JSON object"
    else:
        span = text[first:last + 1]
        try:
            obj = json.loads(span)
            t = "wrong keys" if not (isinstance(obj, dict) and isinstance(obj.get("memory"), list)) else "other"
        except ValueError:
            try:
                DEC.raw_decode(text, first)
                t = "more than one JSON object"
            except ValueError:
                t = "invalid JSON: " + invalid_hint(span)
    return t, flags, cand, None


def load(paths, model):
    recs = []
    for p in paths:
        files = sorted(glob.glob(os.path.join(p, "raw", "*.jsonl")) + glob.glob(os.path.join(p, "*.jsonl"))) if os.path.isdir(p) else [p]
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("kind") == "decision" and r.get("system") == SYSTEM and (not model or r.get("model") == model):
                        recs.append(r)
    return recs


def analyse(recs, examples=3, width=300):
    rep = dict(replies=len(recs), malformed=0, types=collections.Counter(), flags=collections.Counter(),
               flags_malformed=collections.Counter(), recovered_by_candidate=0, changed_by_candidate=0,
               truncated_recoverable=0, recovered_by_bare_list=0, recovered_bare_list_empty=0, examples=collections.defaultdict(list), changed_examples=[],
               max_new_tokens=sorted({r.get("max_new_tokens") for r in recs}, key=str),
               prefills=sorted({r.get("prefill") or "" for r in recs}), read_by_fallback=0,
               new_tokens_malformed=[], models=sorted({r.get("model") for r in recs}))
    cut = lambda s: (s or "").replace("\n", "\\n")[:width]
    for r in recs:
        t, flags, cand, cur = classify(r)
        for k, v in flags.items():
            if v:
                rep["flags"][k] += 1
                if t:
                    rep["flags_malformed"][k] += 1
        if t is None:
            if cand is None or events_key(cand) != events_key(cur):
                rep["changed_by_candidate"] += 1
                if len(rep["changed_examples"]) < examples:
                    rep["changed_examples"].append(dict(where=f"seed {r.get('seed')} case {r.get('case')} call {r.get('call')}",
                                                        raw=cut(r.get("text"))))
            continue
        if t == "read by the v2 fallback":
            rep["read_by_fallback"] += 1
            continue
        rep["malformed"] += 1
        rep["types"][t] += 1
        bl = bare_list_parse(r.get("text") if r.get("text") is not None else (r.get("raw") or ""))
        if bl is not None:
            rep["recovered_by_bare_list"] += 1
            rep["recovered_bare_list_empty"] += bl == []
        rep["new_tokens_malformed"].append(r.get("new_tokens"))
        if cand is not None:
            rep["recovered_by_candidate"] += 1
            if t.startswith("truncated"):
                rep["truncated_recoverable"] += 1
        if len(rep["examples"][t]) < examples:
            rep["examples"][t].append(dict(where=f"{r.get('model')} seed {r.get('seed')} case {r.get('case')} call {r.get('call')}",
                                           new_tokens=r.get("new_tokens"), raw=cut(r.get("text"))))
    return rep


def print_report(rep, label):
    n, m = rep["replies"], rep["malformed"]
    print(f"== {label}: {n} KernelWrite decisions (models {rep['models']}; reply limit {rep['max_new_tokens']}); "
          f"malformed {m} ({100 * m / n:.1f}%)" if n else f"== {label}: no KernelWrite decisions")
    if not n:
        return
    if any(rep["prefills"]):
        print(f"KernelWrite v2: pre-fill {rep['prefills']}; replies read by the fallback after the parser failed: "
              f"{rep['read_by_fallback']} (not malformed)")
    print("malformed by type:")
    for t, c in rep["types"].most_common():
        print(f"  {t}: {c} ({100 * c / max(m, 1):.1f}% of malformed)")
    print("flags (all replies / malformed replies): " + ", ".join(
        f"{k} {rep['flags'][k]}/{rep['flags_malformed'][k]}" for k in ("code_fences", "prose_before", "prose_after")))
    print(f"candidate fix (first decodable object with a 'memory' list): recovers {rep['recovered_by_candidate']} of {m} "
          f"malformed ({rep['truncated_recoverable']} of them truncated); changes {rep['changed_by_candidate']} of {n - m} "
          f"replies the current parser reads")
    print(f"candidate fix B (only where the current parser fails: the whole reply, apart from code fences, is one JSON "
          f"array of objects, read as the memory list): recovers {rep['recovered_by_bare_list']} of {m} malformed "
          f"({rep['recovered_bare_list_empty']} of them the empty array); changes none of the replies the current "
          f"parser reads (it is tried only after the current parser fails)")
    for t, exs in rep["examples"].items():
        print(f"examples, {t}:")
        for e in exs:
            print(f"  - {e['where']} ({e['new_tokens']} new tokens): {e['raw']}")
    for e in rep["changed_examples"]:
        print(f"  changed by the candidate - {e['where']}: {e['raw']}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True, help="run folders (with raw/) or raw .jsonl files")
    ap.add_argument("--model", default="")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--width", type=int, default=300)
    ap.add_argument("--json", default="")
    ap.add_argument("--gate", type=float, default=None, help="exit 1 if malformed%% of any model is above this")
    a = ap.parse_args(argv)
    recs = load(a.raw, a.model)
    if not recs:
        sys.exit("no KernelWrite decision records found")
    rep = analyse(recs, a.examples, a.width)
    print_report(rep, ", ".join(a.raw) + (f" [{a.model}]" if a.model else ""))
    if a.json:
        if os.path.exists(a.json):
            sys.exit(f"refused: {a.json} exists")
        out = dict(rep, types=dict(rep["types"]), flags=dict(rep["flags"]), flags_malformed=dict(rep["flags_malformed"]),
                   examples=dict(rep["examples"]), sources=a.raw)
        json.dump(out, open(a.json, "w"), indent=1)
        print(f"wrote {a.json}")
    if a.gate is not None:
        bad = []
        for m in sorted({r.get("model") for r in recs}):
            sub = analyse([r for r in recs if r.get("model") == m], 0)
            pct = 100 * sub["malformed"] / sub["replies"]
            print(f"gate {m}: malformed {sub['malformed']}/{sub['replies']} = {pct:.1f}% (limit {a.gate:g}%): "
                  + ("PASS" if pct <= a.gate else "FAIL"))
            if pct > a.gate:
                bad.append(m)
        if bad:
            sys.exit(f"gate failed for {bad}")
    return rep


if __name__ == "__main__":
    main()
