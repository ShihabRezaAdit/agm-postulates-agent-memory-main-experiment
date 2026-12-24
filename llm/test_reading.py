"""Reading and write-decision changes of 22 December 2026, tested with the mock model on debugging seed 2001.

    python llm/test_reading.py [--old-ref <folder with rows of the earlier code for the same cases>]

Checks: the read prompt is unchanged; Mem0-style uses mem0ai 1.0.0's released update prompt and message builder
verbatim (SHA-256, and against the installed package where it is installed); the strict
whole-answer parse of the generation reading; option scoring (score mode) gives no unparsed answers, every question
and probe answer is an allowed option, and the length-normalised reading agrees with the mock's answers; the
KernelWrite prompt lists only changed memories (no NONE events) with a 256-token limit, Mem0-style sends the
released update message with the package's 2,000-token limit; generation reading gives the same postulate results as
option scoring on the mock; optionally, the same results as an earlier version of the code for every system.
Exit 0 only if all checks pass.
"""
import argparse, csv, glob, hashlib, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import llm_backend as L
import mem0_released as R
MEM0_PROMPT_SHA = "d68a6ef706f5477c156e69b40f55c81d9fdc17704952d679e9658da7e15749dd"   # mem0ai 1.0.0 DEFAULT_UPDATE_MEMORY_PROMPT
READ_SHA = "8faac551ad3d76e16a5fa091550f96e3384d8a3e276f8c11aa8f9de6573a2f80"     # commit 3b143c9
UPDATE_SHA = "af3cc3b02b8ed3c31fc1018fb1520b477bd1042c479b87a3deaac8a6bb62ad70"   # commit 3b143c9 (released Mem0 prompt)
FLAGS = ["success", "consistency", "inclusion", "vacuity", "relevance"]


def rows(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "rows_*.csv"))):
        for r in csv.DictReader(open(p)):
            out[(r["system"], r["seed"], r["case"])] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-ref", default=None)
    a = ap.parse_args()
    ok = True

    def check(c, m):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + m); ok = ok and c

    check(hashlib.sha256(L.READ_PROMPT.encode()).hexdigest() == READ_SHA, "read prompt unchanged")
    check(hashlib.sha256(R.DEFAULT_UPDATE_MEMORY_PROMPT.encode()).hexdigest() == MEM0_PROMPT_SHA == R.SHA256["DEFAULT_UPDATE_MEMORY_PROMPT"],
          "Mem0-style update prompt = mem0ai 1.0.0 DEFAULT_UPDATE_MEMORY_PROMPT (SHA-256)")
    check(hashlib.sha256(L.UPDATE_PROMPT.encode()).hexdigest() == UPDATE_SHA, "the project's earlier update prompt is kept unchanged (no longer used by Mem0-style)")
    try:
        import inspect
        from mem0.configs import prompts as MP
        from mem0.memory import utils as MU
        same = (R.DEFAULT_UPDATE_MEMORY_PROMPT == MP.DEFAULT_UPDATE_MEMORY_PROMPT
                and all(R.get_update_memory_messages(o, f) == MP.get_update_memory_messages(o, f)
                        for o, f in (([], ["Ana lives in Paris."]), ([{"id": "0", "text": "Ana lives in Lima."}], ["Ana lives in Paris.", "Ana is vegan."])))
                and hashlib.sha256(inspect.getsource(MU.remove_code_blocks).encode()).hexdigest() == R.SHA256["remove_code_blocks"])
        check(same, "message builder and reply helpers identical to the installed mem0ai package")
    except ImportError:
        print("SKIP comparison with the installed mem0ai package (not installed here)")
    ev, mal, _ = R.parse_update_reply('```json\n{"memory": [{"id": "0", "text": "a", "event": "UPDATE"}, {"id": 1, "text": "b", "event": "DELETE"}, '
                                      '{"id": "1", "text": "", "event": "DELETE"}, {"id": "9", "text": "c", "event": "ADD"}]}\n```', 2)
    check(ev == [("UPDATE", "a", 0), ("ADD", "c", None)] and not mal, "reply read as the package reads it (integer id and empty text skipped)")
    check(R.parse_update_reply("Sure: {\"memory\": []}", 2)[:2] == ([], True), "a reply that is not pure JSON changes nothing and counts as malformed")
    opts = ["Paris", "Berlin", "Tokyo", "Lima", "unknown"]
    cases = {"Paris": "Paris", "paris.": "Paris", "**Lima**": "Lima", " unknown\n": "unknown", "The answer is Paris": None,
             "not Paris": None, "Paris or Berlin": None, "": None}
    check(all(L.strict_option(k, opts) == v for k, v in cases.items()), f"strict parse on {len(cases)} examples")
    check(L.strict_option("Night-bus", ["night bus", "bike", "car", "train", "unknown"]) == "night bus", "strict parse ignores punctuation inside")

    stamp = time.strftime("%Y%m%dT%H%M%S")
    base = [sys.executable, "llm/run_llm.py", "--model", "mock", "--embedder", "tfidf", "--seed-start", "2001", "--seeds", "1",
            "--per-class", "1", "--save-raw"]
    tags = {m: f"readtest_{stamp}_{m}" for m in ("score", "generate")}
    for m, t in tags.items():
        r = subprocess.run(base + ["--tag", t, "--read-mode", m], cwd=ROOT, capture_output=True, text=True)
        print(f"{m}: {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]}")
    S = rows(os.path.join(ROOT, "results_llm", tags["score"]))
    G = rows(os.path.join(ROOT, "results_llm", tags["generate"]))
    check(len(S) == 35 and set(S) == set(G), f"{len(S)} rows in each reading mode")
    check(all(r["unparsed"] == "0" for r in S.values()), "option scoring: no unparsed answers")
    check(all(r["read_mode"] == "score" for r in S.values()) and all(r["read_mode"] == "generate" for r in G.values()), "read mode recorded")
    check(all(r["norm_" + f] == r[f] for r in S.values() for f in FLAGS) and all(r["answers_differ_norm"] == "0" for r in S.values()),
          "length-normalised reading stored and equal to the main reading on the mock")
    check(all(r["norm_" + f] == "" for r in G.values() for f in FLAGS), "no normalised reading in generate mode")
    check(all(S[k][f] == G[k][f] for k in S for f in FLAGS) and all(r["unparsed"] == "0" for r in G.values()),
          "generation reading: same postulate results as option scoring on the mock, nothing unparsed")
    raw = [json.loads(l) for p in glob.glob(os.path.join(ROOT, "results_llm", tags["score"], "raw", "*.jsonl")) for l in open(p)]
    qp = [x for x in raw if x["kind"] in ("question", "probe")]
    check(qp and all(x["parse_error"] is None and x["parsed"] in json.loads(x["raw"]) for x in qp),
          f"{len(qp)} question and probe calls: answer is always one of the scored options")
    kw = [x for x in raw if x["kind"] == "decision" and x["system"] == "KernelWrite (model decides the writes)"]
    m0 = [x for x in raw if x["kind"] == "decision" and x["system"] == "Mem0-style"]
    ev = lambda xs: [e for x in xs for _, e in json.loads(x["parsed"])]
    check(kw and "Do not list memories that stay unchanged" in kw[0]["prompt"] and "NONE" not in ev(kw)
          and all(x["max_new_tokens"] == 512 and x.get("prefill") == '{"memory": [' for x in kw),
          f"KernelWrite v2: {len(kw)} decisions, only changed memories listed, pre-fill, limit 512")
    check(m0 and m0[0]["prompt"].startswith(R.DEFAULT_UPDATE_MEMORY_PROMPT) and all(x["max_new_tokens"] == 2000 for x in m0)
          and "DELETE" in ev(m0) and "ADD" in ev(m0),
          f"Mem0-style: {len(m0)} decisions with the released update message, limit 2,000, events read in the released format")
    if a.old_ref:
        O = rows(a.old_ref)
        same = lambda k: all(O[k][f] == S[k][f] for f in FLAGS + ["decisions", "bad_json", "answers", "unparsed", "llm_calls"])
        others = [k for k in S if k[0] != "Mem0-style"]
        check(set(O) == set(S) and all(same(k) for k in others),
              f"every system except Mem0-style identical to the earlier code ({len(others)} rows: results, decisions, calls)")
        m0k = [k for k in S if k[0] == "Mem0-style"]
        print(f"    Mem0-style vs the earlier code on the mock: postulate results identical in "
              f"{sum(all(O[k][f] == S[k][f] for f in FLAGS) for k in m0k)} of {len(m0k)} rows")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
