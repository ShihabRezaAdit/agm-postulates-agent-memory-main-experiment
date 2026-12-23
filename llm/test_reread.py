"""Tests of saved read contexts (run_llm.py --save-contexts), rereading (llm/reread.py), the reread variants and the
admissibility selection (llm/analyze_reread.py), on the mock model (CPU, no download, a few minutes). Everything is
written to a temporary folder that is deleted at the end.

    python llm/test_reread.py

Checks:
  1. run_llm.py --save-contexts on the mock (all five systems, seed 2000) saves 30 reads per case with the memory
     block exactly as shown; rereading them with the current reader (variant a) reproduces the inline rows in every
     column, also with a planted reader whose summed and length-normalised answers differ (so the norm_* columns and
     answers_differ_norm are exercised and not all zero);
  2. the second diagnosis's log format is reread too;
  3. on the mock every reread variant gives the exact answer; order-averaged variants read four distinct orders;
  4. admissibility and selection on planted reread logs follow by hand: a variant failing one condition (letter mass,
     reordering, probes, unknown) is not admissible; the best admissible within 1 point with fewer changes is chosen;
     with nothing admissible the report says so;
  5. a context file with a missing read stops the tool; test seeds are refused without --test-seeds-ok;
     outputs are never overwritten.
Exit 0 only if every check passes.
"""
import contextlib, csv, io, json, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import llm_backend as L

ok = True
KW = "KernelWrite with exact writes (upper bound)"


def check(c, m):
    global ok
    print(("PASS " if c else "FAIL ") + m)
    ok = ok and c


class Planted(L.MockModel):
    """Summed reading: the first option; length-normalised reading: the exact answer (the exact answer gets a long
    token count). Letters: exact."""
    def choose(self, prompt, options, kind="question", prefix=None):
        ex = self._answer(prompt)
        first = options[0]
        sums, lengths = [], []
        for o in options:
            if o == first and o != ex:
                sums.append(-1.0); lengths.append(1)
            elif o == ex:
                sums.append(-2.0); lengths.append(8)
            else:
                sums.append(-20.0); lengths.append(1)
        self.log(kind, 0.0, 0, sum(lengths))
        return self._result(prompt, kind, options, sums, lengths)


def run(module, argv, planted=False):
    import importlib
    mod = importlib.import_module(module)
    old_argv, old = sys.argv, L.MockModel
    sys.argv = [module + ".py"] + argv
    if planted:
        L.MockModel = Planted
    try:
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            mod.main()
    finally:
        sys.argv, L.MockModel = old_argv, old
    return buf.getvalue()


def sh(args):
    return subprocess.run([sys.executable] + args, capture_output=True, text=True, cwd=ROOT)


def rows_equal(a_dir, b_dir, fields):
    bad, n = [], 0
    for f in sorted(os.listdir(a_dir)):
        if not (f.startswith("rows_") and f.endswith(".csv")):
            continue
        A = list(csv.DictReader(open(os.path.join(a_dir, f))))
        B = {(r["system"], r["case"]): r for r in csv.DictReader(open(os.path.join(b_dir, f)))}
        for r in A:
            n += 1
            for k in fields:
                if r[k] != B[(r["system"], r["case"])][k]:
                    bad.append((f, r["system"], r["case"], k, r[k], B[(r["system"], r["case"])][k]))
    return n, bad


def planted_log(src, dst, edits):
    """Copy a reread log, changing results per variant: edits[v] = function(record, result) -> None."""
    with open(dst, "w") as fh:
        for l in open(src):
            r = json.loads(l)
            if r["kind"] in ("question", "probe"):
                for v, f in edits.items():
                    f(r, r["results"][v])
            fh.write(json.dumps(r) + "\n")


def wrong(r):
    return [o for o in r["options"] if o != r["exact"]][0]


def main():
    tmp = tempfile.mkdtemp(prefix="reread_test_")
    fields = __import__("reread").RUN_FIELDS
    try:
        # 1. contexts and reproduction
        for name, planted in (("plain", False), ("planted", True)):
            run("run_llm", ["--model", "mock", "--embedder", "tfidf", "--seed-start", "2000", "--per-class", "1", "--tag", name,
                            "--out", tmp, "--save-contexts"], planted=planted)
            out = run("reread", ["read", "--contexts", os.path.join(tmp, name), "--model", "mock", "--variants", "a,b,b2,f2",
                                 "--out", os.path.join(tmp, name, "rr")], planted=planted)
            out = run("reread", ["rows", "--reread", os.path.join(tmp, name, "rr"), "--variant", "a", "--out", os.path.join(tmp, name, "rows_a"),
                                 "--inline-rows", os.path.join(tmp, name)])
            n, bad = rows_equal(os.path.join(tmp, name), os.path.join(tmp, name, "rows_a"), fields)
            check(n == 35 and not bad, f"{name}: rereading with the current reader reproduces all {n} inline rows in every column {bad[:3]}")
            check("reproduces the inline answer in 1050 of 1050 reads" in out, f"{name}: variant a reproduces all 1050 inline answers")
            if planted:
                rs = list(csv.DictReader(open(os.path.join(tmp, name, "rows_mock_none_seed2000.csv"))))
                check(any(int(r["answers_differ_norm"]) > 0 for r in rs) and any(r["norm_consistency"] != r["consistency"] or r["norm_success"] != r["success"] for r in rs),
                      "planted: summed and length-normalised readings differ in the inline rows (norm columns exercised)")
        recs = [json.loads(l) for l in open(os.path.join(tmp, "plain", "contexts_mock_none_seed2000.jsonl"))]
        mem = {r["id"]: r["text"] for r in recs if r["kind"] == "memory"}
        cs = [r for r in recs if r["kind"] == "case"]
        check(len(cs) == 21 and all(r["reads"] == 30 for r in cs) and all(r["memory_id"] in mem for r in recs if r["kind"] in ("question", "probe")),
              "contexts: 21 system-cases of 30 reads each, every read's memory block saved")
        # 2. diagnosis log format
        run("diag_reader_variants", ["--model", "mock", "--seeds", "2000", "--tag", "dv", "--out", tmp])
        out = run("reread", ["read", "--contexts", os.path.join(tmp, "dv"), "--model", "mock", "--out", os.path.join(tmp, "dv", "rr")])
        rr = [json.loads(l) for l in open(os.path.join(tmp, "dv", "rr", "reread_mock.jsonl"))]
        reads = [r for r in rr if r["kind"] in ("question", "probe")]
        check(len(reads) == 420, f"the second diagnosis's log is reread (420 reads, got {len(reads)})")
        # 3. all variants exact
        check(all(res["answer"] == r["exact"] for r in reads for res in r["results"].values()) and set(reads[0]["results"]) == set(L.REREAD_VARIANTS),
              "mock: all twelve reread variants give the exact answer")
        check(all(r["results"][v]["n_orders"] == 4 for r in reads for v in ("b2", "d2", "f2")), "order-averaged variants read four distinct orders (questions and probes)")
        # 4. admissibility and selection on planted logs
        src = os.path.join(tmp, "dv", "rr", "reread_mock.jsonl")
        sel_dir = os.path.join(tmp, "sel")
        os.makedirs(sel_dir)
        m1, m2 = os.path.join(sel_dir, "reread_m1.jsonl"), os.path.join(sel_dir, "reread_m2.jsonl")

        def lowmass(r, x):
            x["letter_mass"] = 0.3

        def reorder(r, x):
            if r["exact"] == "unknown":
                x["answer_reordered"] = wrong(r)

        def badprobe(r, x):
            if r["kind"] == "probe":
                x["answer"] = wrong(r)

        def badunknown(r, x):
            if r["exact"] == "unknown":
                x["answer"] = wrong(r)

        def kw_minus(n):
            st = {"k": 0}

            def f(r, x):
                if r["system"] == KW and r["kind"] == "question" and r["exact"] != "unknown" and st["k"] < n:
                    x["answer"] = wrong(r); st["k"] += 1
            return f
        # model 1: b low mass, d reordering, a bad probes, c bad unknown; a2 slightly worse (2 KW questions)
        planted_log(src, m1, {"b": lowmass, "d": reorder, "a": badprobe, "c": badunknown, "a2": kw_minus(2)})
        # model 2 (rename): same, plus e worse by 10 KW questions
        planted_log(src, m2, {"b": lowmass, "d": reorder, "a": badprobe, "c": badunknown, "a2": kw_minus(2), "e": kw_minus(10)})
        txt = open(m2).read().replace('"model": "mock"', '"model": "mock2"')
        open(m2, "w").write(txt)
        r = sh([os.path.join(HERE, "analyze_reread.py"), sel_dir, "--out", os.path.join(sel_dir, "out")])
        js = json.load(open(os.path.join(sel_dir, "out", "reread_selection.json"))) if r.returncode == 0 else {}
        s = js.get("selection", {})
        fails = {v: js["per_model"]["mock"][v]["fails"] for v in ("a", "b", "c", "d")} if js else {}
        check(r.returncode == 0 and all(fails[v] for v in fails) and "a" not in s["admissible"] and "b" not in s["admissible"]
              and "c" not in s["admissible"] and "d" not in s["admissible"],
              "variants failing one condition each (probes, letter mass, unknown, reordering) are not admissible")
        # a2 avg = 100 - 2 KW questions (within 1 point of 100), changes 1 -> chosen a2 over e (worse) and f, b2 (100, more changes)
        check(s.get("chosen") == "a2" and not s.get("provisional"), f"selection: a2 (within 1 point of the best admissible, fewest changes); got {s.get('chosen')}")
        # nothing admissible
        none_dir = os.path.join(tmp, "none")
        os.makedirs(none_dir)
        planted_log(src, os.path.join(none_dir, "reread_x.jsonl"), {v: badunknown for v in L.REREAD_VARIANTS})
        r = sh([os.path.join(HERE, "analyze_reread.py"), none_dir])
        check(r.returncode == 0 and "No variant is admissible" in r.stdout, "with nothing admissible the report says so and lists the best by accuracy")
        # 5. refusals
        bad_ctx = os.path.join(tmp, "badctx")
        os.makedirs(bad_ctx)
        lines = open(os.path.join(tmp, "plain", "contexts_mock_none_seed2000.jsonl")).read().splitlines()
        drop = next(i for i, l in enumerate(lines) if '"kind": "question"' in l)
        open(os.path.join(bad_ctx, "contexts_mock_none_seed2000.jsonl"), "w").write("\n".join(lines[:drop] + lines[drop + 1:]) + "\n")
        r = sh([os.path.join(HERE, "reread.py"), "read", "--contexts", bad_ctx, "--model", "mock", "--variants", "a", "--out", os.path.join(tmp, "x")])
        check(r.returncode != 0 and "saved reads" in (r.stdout + r.stderr), "a case with a missing saved read stops the tool")
        r = sh([os.path.join(HERE, "reread.py"), "read", "--contexts", os.path.join(tmp, "plain"), "--model", "mock", "--seeds", "1000", "--out", os.path.join(tmp, "y")])
        check(r.returncode != 0 and "refused" in (r.stdout + r.stderr), "test seeds are refused without --test-seeds-ok")
        r = sh([os.path.join(HERE, "reread.py"), "rows", "--reread", os.path.join(tmp, "plain", "rr"), "--variant", "a", "--out", os.path.join(tmp, "plain", "rows_a")])
        check(r.returncode != 0 and "refused" in (r.stdout + r.stderr), "existing rows are never overwritten")
    finally:
        shutil.rmtree(tmp)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
