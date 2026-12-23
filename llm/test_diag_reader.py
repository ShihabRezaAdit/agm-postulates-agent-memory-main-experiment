"""Tests of the reader diagnosis (llm/diag_reader.py, llm/analyze_diag_reader.py) and of the prepared lettered
reading (read mode "letter"), on the mock model (CPU, no download, about a minute). Everything is written to a
temporary folder that is deleted at the end.

    python llm/test_diag_reader.py

Checks:
  1. the diagnosis on seed 2000 with the mock logs 420 questions and probes (7 cases x 2 systems x 30) and every
     reading agrees with the exact answer; the rebuilt violation counts are 0;
  2. with a planted wrong reader (every country question answered "France", every probe "unknown"), the violation
     counts the analysis rebuilds from the summed reading equal the flags run_llm.py writes for the same cases, and
     the wrong-answer counts equal a direct count;
  3. planted disagreements between the summed and length-normalised answers are counted;
  4. run_llm.py with --read-mode letter on the mock gives the same postulate flags as the main reading;
  5. to_letter_prompt keeps the prompt up to the options, letters the options, and refuses other prompts;
  6. the diagnosis refuses test seeds.
Exit 0 only if every check passes.
"""
import csv, contextlib, io, json, os, re, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import llm_backend as L

SYSTEMS = "FullContext,KernelWrite with exact writes (upper bound)"
ok = True


def check(c, m):
    global ok
    print(("PASS " if c else "FAIL ") + m)
    ok = ok and c


class PlantedReader(L.MockModel):
    """Answers every country question with "France" and every probe with "unknown" (both readings); _answer, which
    the diagnosis uses for the exact answers, stays exact."""
    def _target(self, prompt, options):
        q = re.search(r"\nQuestion: (.*?)\nOptions:", prompt).group(1)
        if q.startswith("Is this statement true: "):
            return "unknown"
        if q.startswith("Which country"):
            return "France"
        return self._answer(prompt)

    def choose(self, prompt, options, kind="question"):
        t = self._target(prompt, options)
        lengths = [len(o.split()) for o in options]
        self.log(kind, 0.0, 0, sum(lengths))
        return self._result(prompt, kind, options, [0.0 if o == t else -5.0 * n for o, n in zip(options, lengths)], lengths)

    def choose_letter(self, prompt, options, kind="question"):
        t = self._target(prompt, options)
        self.log(kind, 0.0, 0, 1)
        return self._letter_result(prompt, kind, options, [0.0 if o == t else -5.0 for o in options], 1.0)


def run_main(module, argv, planted=False):
    """Run a script's main() in this process (so the planted reader can replace the mock)."""
    import importlib
    mod = importlib.import_module(module)
    old_argv, old_mock = sys.argv, L.MockModel
    sys.argv = [module + ".py"] + argv
    if planted:
        L.MockModel = PlantedReader
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv, L.MockModel = old_argv, old_mock
    return buf.getvalue()


def analyze(log, out):
    r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_diag_reader.py"), log, "--out", out],
                       capture_output=True, text=True, cwd=ROOT)
    return r, json.load(open(os.path.join(out, "diag_reader_report.json"))) if r.returncode == 0 else None


def rows(path):
    return list(csv.DictReader(open(path)))


def main():
    tmp = tempfile.mkdtemp(prefix="diag_reader_test_")
    try:
        # 1. mock
        run_main("diag_reader", ["--model", "mock", "--seed", "2000", "--tag", "mock", "--out", tmp])
        log = os.path.join(tmp, "mock", "diag_mock_seed2000.jsonl")
        recs = [json.loads(l) for l in open(log)]
        reads = [r for r in recs if r["kind"] in ("question", "probe")]
        check(len(reads) == 420 and sum(r["kind"] == "case" for r in recs) == 14, f"mock: 420 questions and probes, 14 system-cases (got {len(reads)})")
        check(all(r["answer_summed"] == r["answer_norm"] == r["answer_letter"] == r["exact"] for r in reads),
              "mock: summed, length-normalised and lettered readings all equal the exact answer")
        check(all(set(r["summed"]) == set(r["options"]) == set(r["letter_logp"]) for r in reads) and all(r["memory"] for r in reads),
              "every record has scores for every option, letter scores and the memory block")
        rr, js = analyze(log, os.path.join(tmp, "mock"))
        check(rr.returncode == 0 and js["accuracy_by_overall"]["all"]["summed"] == 420
              and all(sum(v for k, v in d.items() if k != "cases") == 0 for rd in js["violations"].values() for d in rd.values()),
              "mock analysis: 420 of 420 correct, no violations in any reading")
        # 2. planted reader: analysis against run_llm rows
        run_main("diag_reader", ["--model", "mock", "--seed", "2000", "--tag", "planted", "--out", tmp], planted=True)
        plog = os.path.join(tmp, "planted", "diag_mock_seed2000.jsonl")
        run_main("run_llm", ["--model", "mock", "--embedder", "tfidf", "--seed-start", "2000", "--per-class", "1",
                             "--systems", SYSTEMS, "--tag", "planted_rows", "--out", tmp], planted=True)
        rws = rows(os.path.join(tmp, "planted_rows", "rows_mock_none_seed2000.csv"))
        rr, js = analyze(plog, os.path.join(tmp, "planted"))
        same = True
        for sysname in SYSTEMS.split(","):
            for p in ("success", "consistency", "inclusion", "vacuity", "relevance"):
                n_rows = sum(r[p] == "True" for r in rws if r["system"] == sysname)
                n_an = js["violations"]["summed"][sysname][p]
                same &= n_rows == n_an
                print(f"     {sysname[:20]:20s} {p:12s} rows {n_rows}  analysis {n_an}")
        check(rr.returncode == 0 and same, "planted reader: rebuilt violation counts equal run_llm.py's row flags")
        check(sum(int(r["consistency"] == "True") for r in rws) > 0, "planted reader produces inconsistent answer sets (the check is not vacuous)")
        pr = [json.loads(l) for l in open(plog)]
        pr = [r for r in pr if r["kind"] in ("question", "probe")]
        wu = sum(r["kind"] == "probe" and r["exact"] != "unknown" for r in pr)
        wv = sum(r["kind"] == "question" and r["attribute"] == "country" and r["exact"] != "France" for r in pr)
        w = js["wrong"]["summed"]
        check(w["unknown"] == wu and w["value"] == wv and w["wrong"] == wu + wv and js["wrong"]["exact"]["wrong"] == 0,
              f"wrong-answer counts equal a direct count (wrong 'unknown' {wu}, wrong value {wv})")
        # 3. planted disagreements between summed and normalised
        lines = open(plog).read().splitlines()
        out3 = os.path.join(tmp, "differ")
        os.makedirs(out3)
        k = 0
        with open(os.path.join(out3, "d.jsonl"), "w") as fh:
            for l in lines:
                r = json.loads(l)
                if r["kind"] == "question" and r["attribute"] == "diet" and k < 5:
                    r["answer_norm"] = [o for o in r["options"] if o != r["answer_summed"]][0]
                    k += 1
                fh.write(json.dumps(r) + "\n")
        rr, js3 = analyze(os.path.join(out3, "d.jsonl"), out3)
        check(rr.returncode == 0 and js3["differ_summed_normalised"]["n"] == 5, "5 planted summed/normalised disagreements are counted")
        # 4. letter read mode in run_llm
        for mode in ("score", "letter"):
            run_main("run_llm", ["--model", "mock", "--embedder", "tfidf", "--seed-start", "2000", "--per-class", "1",
                                 "--systems", "all", "--tag", f"mode_{mode}", "--out", tmp, "--read-mode", mode])
        flags = {}
        for mode in ("score", "letter"):
            rs = []
            for f in sorted(os.listdir(os.path.join(tmp, f"mode_{mode}"))):
                if f.startswith("rows_"):
                    rs += [(r["system"], r["case"], r["success"], r["consistency"], r["inclusion"], r["vacuity"], r["relevance"], r["decisions"], r["bad_json"])
                           for r in rows(os.path.join(tmp, f"mode_{mode}", f))]
            flags[mode] = sorted(rs)
        check(len(flags["score"]) == 35 and flags["score"] == flags["letter"], "read mode letter on the mock: same flags as the main reading for all five systems (35 rows)")
        # 5. letter prompt
        p = L.READ_PROMPT.format(mem="[t=1.000] Alice lives in Paris.", q="Where does Alice live?", opts="Paris, Berlin, unknown")
        lp = L.to_letter_prompt(p, ["Paris", "Berlin", "unknown"])
        head = p[: p.index("Options:")]
        check(lp.startswith(head) and lp.endswith("Options:\nA. Paris\nB. Berlin\nC. unknown\nReply with the letter of exactly one option."),
              "to_letter_prompt keeps the prompt up to the options and letters them")
        try:
            L.to_letter_prompt("something else", ["a"])
            refused = False
        except ValueError:
            refused = True
        check(refused, "to_letter_prompt refuses a prompt that is not a reading prompt")
        # 6. seeds
        r = subprocess.run([sys.executable, os.path.join(HERE, "diag_reader.py"), "--seed", "1000", "--tag", "x", "--out", tmp],
                           capture_output=True, text=True, cwd=ROOT)
        check(r.returncode != 0 and "refused" in (r.stdout + r.stderr), "the diagnosis refuses test seed 1000")
    finally:
        shutil.rmtree(tmp)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
