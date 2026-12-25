"""Tests of llm/analyze_mem0_raw.py on synthetic Mem0-style replies (offline):  python llm/test_analyze_mem0_raw.py
Checks: malformed exactly when the released parser (mem0_released.parse_update_reply) says so; each type; flags."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_mem0_raw as A
import mem0_released as R

FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


J = '{"memory": [{"id": "0", "text": "Ana lives in Lima", "event": "UPDATE", "old_memory": "Ana lives in Paris"}]}'
CASES = [("fenced JSON", "```json\n" + J + "\n```", False, None),
         ("bare JSON", J, False, None),
         ("explanation after", J + "\n\nExplanation: Ana moved, so the memory is updated.", False, "JSON with text around it"),
         ("prose before", "Here is the updated memory:\n" + J, False, "JSON with text around it"),
         ("text after the fence", "```json\n" + J + "\n```\nI updated one memory.", False, "JSON with text around it"),
         ("python", "```python\nclass MemoryStore:\n    pass\n```", False, "code instead of JSON"),
         ("truncated", '```json\n{"memory": [{"id": "0", "text": "Ana', True, "truncated at the reply limit"),
         ("empty", "", False, "empty"),
         ("no JSON", "The memory does not need to change.", False, "no JSON object"),
         ("invalid", "{'memory': []}", False, "invalid JSON")]


def main():
    recs = [dict(model="llama3.1-8b", system=A.SYSTEM, kind="decision", seed=2002, case=0, call=i, text=t, raw=t,
                 new_tokens=2000 if lim else 50, max_new_tokens=2000, hit_token_limit=lim) for i, (_, t, lim, _) in enumerate(CASES)]
    ok = True
    for (name, t, lim, want), r in zip(CASES, recs):
        got, _ = A.classify(r)
        same = (got is not None) == R.parse_update_reply(t, 1000)[1]
        ok &= got == want and same
        if got != want or not same:
            print(f"  {name}: got {got!r}, want {want!r}, agrees with the released parser: {same}")
    check(ok, "every planted reply gets its type; malformed exactly when the released parser says so")
    rep = A.analyse(recs)
    check(rep["malformed"] == 8 and rep["types"]["JSON with text around it"] == 3, f"counts: {dict(rep['types'])}")
    check(rep["flags"]["text_after"] == 2 and rep["flags"]["prose_before"] == 3,
          f"flags: {dict(rep['flags'])}")
    print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
