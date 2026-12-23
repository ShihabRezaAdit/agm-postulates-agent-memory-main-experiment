"""Reading and write-decision changes of 22 December 2026, tested with the mock model on debugging seed 2001.

    python llm/test_reading.py [--old-ref <folder with rows of the earlier code for the same cases>]

Checks: the read prompt and the released Mem0 prompt are unchanged (SHA-256 of the earlier versions); the strict
whole-answer parse of the generation reading; option scoring (score mode) gives no unparsed answers, every question
and probe answer is an allowed option, and the length-normalised reading agrees with the mock's answers; the
KernelWrite prompt lists only changed memories (no NONE events) with a 256-token limit, Mem0-style keeps the released
prompt (NONE events present) with a 512-token limit; generation reading gives the same postulate results as option
scoring on the mock; optionally, the same postulate results as the earlier code. Exit 0 only if all checks pass.
"""
import argparse, csv, glob, hashlib, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import llm_backend as L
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
    check(hashlib.sha256(L.UPDATE_PROMPT.encode()).hexdigest() == UPDATE_SHA, "released Mem0 update prompt unchanged")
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
          and all(x["max_new_tokens"] == 256 for x in kw), f"KernelWrite: {len(kw)} decisions, only changed memories listed, limit 256")
    check(m0 and "Do not list" not in m0[0]["prompt"] and "NONE" in ev(m0) and all(x["max_new_tokens"] == 512 for x in m0),
          f"Mem0-style: {len(m0)} decisions with the released prompt (NONE events present), limit 512")
    if a.old_ref:
        O = rows(a.old_ref)
        check(set(O) == set(S) and all(O[k][f] == S[k][f] for k in S for f in FLAGS + ["decisions", "bad_json"]),
              f"same postulate results and decision counts as the earlier code ({len(O)} rows)")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
