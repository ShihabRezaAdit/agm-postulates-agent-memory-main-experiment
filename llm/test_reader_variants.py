"""Tests of the second reader diagnosis (llm/diag_reader_variants.py), its analysis and selection
(llm/analyze_reader_variants.py), the reader-variant prompts and the commit provenance, on the mock model (CPU, no
download, a few minutes). Everything is written to a temporary folder that is deleted at the end.

    python llm/test_reader_variants.py

Checks:
  1. mock, seeds 2000 and 2001: 840 questions and probes (2 seeds x 7 cases x 2 systems x 30); every variant and both
     letter orders give the exact answer; the commit recorded is GIT_COMMIT's;
  2. a planted reader (summed reading guesses the first option where the answer is unknown unless the prompt has the
     unknown rule; lettered reading picks the first letter there unless the prompt has the worked example):
     accuracies, letter-position changes and the selection follow by hand (c chosen: tied with e and f, fewest
     changes); with a second model on which c is 2.4 points worse, e is chosen; within 1 point, c stays;
  3. the violation counts rebuilt for variant a equal the flags run_llm.py writes with the same planted reader;
  4. variant_prompt changes only the Rules part; to_letter_prompt letters a second order; both refuse other prompts;
  5. the diagnosis refuses test seeds.
Exit 0 only if every check passes.
"""
import contextlib, csv, io, json, os, re, shutil, subprocess, sys, tempfile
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
    def choose(self, prompt, options, kind="question"):
        ans = self._answer(prompt)
        t = options[0] if (ans == "unknown" and L.READ_RULE not in prompt) else ans
        lengths = [len(o.split()) for o in options]
        self.log(kind, 0.0, 0, sum(lengths))
        return self._result(prompt, kind, options, [0.0 if o == t else -5.0 * n for o, n in zip(options, lengths)], lengths)

    def choose_letter(self, prompt, options, kind="question"):
        ans = self._answer(prompt)
        t = options[0] if (ans == "unknown" and L.READ_EXAMPLE not in prompt) else ans
        self.log(kind, 0.0, 0, 1)
        return self._letter_result(prompt, kind, options, [0.0 if o == t else -5.0 for o in options], 1.0)


def run_main(module, argv, planted=False):
    import importlib
    mod = importlib.import_module(module)
    old_argv, old_mock = sys.argv, L.MockModel
    sys.argv = [module + ".py"] + argv
    if planted:
        L.MockModel = Planted
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    finally:
        sys.argv, L.MockModel = old_argv, old_mock


def analyze(logs, out):
    os.makedirs(out, exist_ok=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_reader_variants.py")] + logs + ["--out", out],
                       capture_output=True, text=True, cwd=ROOT)
    js = json.load(open(os.path.join(out, "reader_variants_report.json"))) if r.returncode == 0 else None
    return r, js


def main():
    tmp = tempfile.mkdtemp(prefix="reader_variants_test_")
    os.environ["GIT_COMMIT"], os.environ["GIT_DIRTY"] = "0123456789abcdef", "0"
    try:
        # 1
        run_main("diag_reader_variants", ["--model", "mock", "--seeds", "2000,2001", "--tag", "mock", "--out", tmp])
        log = os.path.join(tmp, "mock", "variants_mock_seeds2000-2001.jsonl")
        recs = [json.loads(l) for l in open(log)]
        reads = [r for r in recs if r["kind"] in ("question", "probe")]
        check(len(reads) == 840, f"mock: 840 questions and probes (got {len(reads)})")
        check(all(v["answer"] == r["exact"] and v.get("answer_unknown_first", r["exact"]) == r["exact"] for r in reads for v in r["variants"].values())
              and all(set(r["variants"]) == set("abcdef") for r in reads), "mock: every variant and both letter orders give the exact answer")
        check(recs[0]["git_commit"] == "0123456789abcdef" and recs[0]["git_commit_source"] == "environment (login node)" and recs[0]["git_dirty_files"] == 0,
              "the commit recorded comes from GIT_COMMIT (login node)")
        # 2 planted
        run_main("diag_reader_variants", ["--model", "mock", "--seeds", "2000,2001", "--tag", "planted", "--out", tmp], planted=True)
        plog = os.path.join(tmp, "planted", "variants_mock_seeds2000-2001.jsonl")
        r, js = analyze([plog], os.path.join(tmp, "planted"))
        pr = [json.loads(l) for l in open(plog)]
        pr = [x for x in pr if x["kind"] in ("question", "probe")]
        kw = [x for x in pr if x["system"] == KW]
        hand = 100 * sum(x["exact"] != "unknown" for x in kw) / len(kw)
        v = js["per_model"]["mock"]["variants"]
        check(r.returncode == 0 and abs(v["a"]["kw"] - hand) < 1e-9 and abs(v["b"]["kw"] - hand) < 1e-9 and abs(v["d"]["kw"] - hand) < 1e-9
              and v["c"]["kw"] == v["e"]["kw"] == v["f"]["kw"] == 100.0 and v["c"]["unknown"] == 100.0 and v["a"]["unknown"] == 0.0,
              f"planted: accuracies as computed by hand (a, b, d {hand:.1f}; c, e, f 100.0)")
        share_unknown = 100 * sum(x["exact"] == "unknown" for x in pr) / len(pr)
        check(abs(v["b"]["position_changes_pct"] - share_unknown) < 1e-9 and v["f"]["position_changes_pct"] == 0.0 and v["b"]["kw_unknown_first"] == 100.0,
              f"letter-position check: b changes on every unknown call ({share_unknown:.1f}%), f on none")
        sel = js["selection"]
        check(sel["chosen"] == "c" and sorted(sel["tied_within_1_point"]) == ["c", "e", "f"] and sel["provisional"],
              "selection with one model: c (tied with e and f, fewest changes), marked provisional")
        # second model: c worse by 10 calls (2.4 points) -> e; by 4 calls (1.0 point) -> c
        for n_bad, want in ((10, "e"), (4, "c")):
            lines = open(plog).read().splitlines()
            out2 = os.path.join(tmp, f"two_{n_bad}")
            os.makedirs(out2)
            p2 = os.path.join(out2, "variants_mock2.jsonl")
            k = 0
            with open(p2, "w") as fh:
                for l in lines:
                    x = json.loads(l)
                    if x.get("model") == "mock":
                        x["model"] = "mock2"
                    if x["kind"] in ("question", "probe") and x["system"] == KW and k < n_bad:
                        x["variants"]["c"]["answer"] = [o for o in x["options"] if o != x["exact"]][0]
                        k += 1
                    fh.write(json.dumps(x) + "\n")
            r, js2 = analyze([plog, p2], out2)
            avg_c = js2["selection"]["average_kw_accuracy"]["c"]
            check(r.returncode == 0 and js2["selection"]["chosen"] == want and not js2["selection"]["provisional"],
                  f"two models, c average {avg_c:.2f}: chosen {js2['selection']['chosen']} (expected {want})")
        # 3 rebuilt flags against run_llm rows
        run_main("run_llm", ["--model", "mock", "--embedder", "tfidf", "--seed-start", "2000", "--seeds", "2", "--per-class", "1",
                             "--systems", f"FullContext,{KW}", "--tag", "rows", "--out", tmp], planted=True)
        rows = []
        for sd in (2000, 2001):
            rows += list(csv.DictReader(open(os.path.join(tmp, "rows", f"rows_mock_none_seed{sd}.csv"))))
        same = True
        for s in ("FullContext", KW):
            for p in ("success", "consistency", "inclusion", "vacuity", "relevance"):
                a_ = sum(x[p] == "True" for x in rows if x["system"] == s)
                b_ = js["rebuilt"]["mock"]["a"][s].get(p, 0)
                same &= a_ == b_
        check(same and sum(x["consistency"] == "True" for x in rows) + sum(x["success"] == "True" for x in rows) > 0,
              "rebuilt violation counts of variant a equal run_llm.py's rows (planted reader; not all zero)")
        # 4 prompts
        p = L.READ_PROMPT.format(mem="[t=1.000] Alice lives in Paris.", q="Where does Alice live?", opts="Paris, Berlin, unknown")
        vp = L.variant_prompt(p, True, True)
        check(vp.replace("\n" + L.READ_RULE, "").replace("\n" + L.READ_EXAMPLE, "") == p and vp.index(L.READ_RULE) < vp.index("Memories:")
              and vp.index(L.READ_EXAMPLE) < vp.index("Memories:"), "variant_prompt adds only the rule and the example, before the memories")
        lp = L.to_letter_prompt(vp, ["Paris", "Berlin", "unknown"], shown=["unknown", "Paris", "Berlin"])
        check(lp.endswith("Options:\nA. unknown\nB. Paris\nC. Berlin\nReply with the letter of exactly one option."), "second letter order: unknown first")
        bad = 0
        for f in (lambda: L.variant_prompt("x", True), lambda: L.to_letter_prompt(p, ["Paris", "Berlin", "unknown"], shown=["Paris", "Lima", "unknown"])):
            try:
                f()
            except ValueError:
                bad += 1
        check(bad == 2, "variant_prompt and to_letter_prompt refuse wrong input")
        # 5
        r = subprocess.run([sys.executable, os.path.join(HERE, "diag_reader_variants.py"), "--seeds", "2000,1001", "--tag", "x", "--out", tmp],
                           capture_output=True, text=True, cwd=ROOT)
        check(r.returncode != 0 and "refused" in (r.stdout + r.stderr), "the diagnosis refuses test seed 1001")
    finally:
        shutil.rmtree(tmp)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
