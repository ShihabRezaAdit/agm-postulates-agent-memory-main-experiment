"""Tests of llm/analyze_kernel_raw.py on synthetic raw records (one per reply type), offline:
    python llm/test_analyze_kernel_raw.py
Checks: each type is classified as intended; the current-parser rule equals llm_backend's (malformed exactly when
the backend's parse raises); the candidate fix recovers the replies it can and changes no reply the current parser
reads in the planted set except the one planted to differ; flags; JSON report refuses to overwrite."""
import json, os, re, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_kernel_raw as K

FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def backend_malformed(text):
    """llm_backend.LLMMem0._write_project's try block, verbatim."""
    try:
        json.loads(re.search(r"\{.*\}", text, re.S).group(0))["memory"]
        return False
    except Exception:
        return True


GOOD = '{"memory": [{"id": "new", "text": "Ana lives in Lima.", "event": "ADD"}]}'
CASES = [
    ("parsed", GOOD, False, None),
    ("parsed, fenced with prose", "Here is the JSON:\n```json\n" + GOOD + "\n```\nDone.", False, None),
    ("truncated", '```json\n{"memory": [{"id": "0", "text": "Ana li', True, "truncated at the reply limit"),
    ("empty", "   ", False, "empty"),
    ("no JSON", "No changes are needed.", False, "no JSON object"),
    ("wrong keys", '{"events": [{"id": "new", "event": "ADD"}]}', False, "wrong keys"),
    ("two objects", GOOD + "\nExplanation: {note}", False, "more than one JSON object"),
    ("single quotes", "{'memory': [{'id': 'new', 'text': 'x', 'event': 'ADD'}]}", False, "invalid JSON: single quotes"),
    ("bare list in fences", '```json\n[{"id": "new", "text": "x", "event": "ADD"}]\n```', False, "wrong keys"),
    ("bare empty list", '```json\n[]\n```', False, "no JSON object"),
    ("code with a list", '```python\nmemories = [{"id": 0}]\n```', False, "wrong keys"),
    ("trailing comma", '{"memory": [{"id": "new", "text": "x", "event": "ADD"},]}', False, "invalid JSON: trailing comma"),
]


def main():
    recs = [dict(model="phi4-mini", system=K.SYSTEM, kind="decision", seed=2002, case=0, call=i, text=t, raw=t,
                 new_tokens=256 if lim else 40, max_new_tokens=256, hit_token_limit=lim) for i, (_, t, lim, _) in enumerate(CASES)]
    ok = True
    for (name, t, lim, want), r in zip(CASES, recs):
        got, flags, cand, cur = K.classify(r)
        ok &= got == want and (got is not None) == backend_malformed(t)
        if got != want:
            print(f"  {name}: got {got!r}, want {want!r}")
    check(ok, "every planted reply gets its type; malformed exactly when the backend's parse raises")
    rep = K.analyse(recs)
    check(rep["malformed"] == 10 and rep["replies"] == 12, f"counts: {rep['malformed']} malformed of {rep['replies']}")
    check(rep["recovered_by_bare_list"] == 2 and rep["recovered_bare_list_empty"] == 1,
          "fix B recovers the fenced list and the fenced empty list, not a list inside code")
    check(rep["recovered_by_candidate"] == 1 and rep["changed_by_candidate"] == 0,
          f"candidate recovers only the reply with a second object ({rep['recovered_by_candidate']}) and changes no parsed reply")
    check(rep["flags"]["code_fences"] == 5 and rep["flags"]["prose_before"] == 2 and rep["flags"]["prose_after"] == 1,
          f"flags: {dict(rep['flags'])}")
    planted = dict(recs[0], text='{"memory": []} {"memory": [{"id": "new", "text": "x", "event": "ADD"}]}')
    planted["raw"] = planted["text"]
    t, _, cand, cur = K.classify(planted)
    check(t == "more than one JSON object" and cand == [], "two valid objects: malformed now, the candidate reads the first one")
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "raw"))
        with open(os.path.join(d, "raw", "raw_phi4-mini_x.jsonl"), "w") as fh:
            for r in recs + [dict(recs[0], system="Mem0-style")]:
                fh.write(json.dumps(r) + "\n")
        out = os.path.join(d, "rep.json")
        rep2 = K.main(["--raw", d, "--model", "phi4-mini", "--json", out])
        check(rep2["replies"] == 12 and json.load(open(out))["malformed"] == 10, "reads a run folder, only KernelWrite decisions; JSON report")
        try:
            K.main(["--raw", d, "--json", out])
            check(False, "JSON report refuses to overwrite")
        except SystemExit as ex:
            check("refused" in str(ex), "JSON report refuses to overwrite")
    print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
