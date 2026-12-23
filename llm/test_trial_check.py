"""Test of llm/trial_check.py and of table6.py's checks under the reporting rule of 23 December 2026.

    python llm/test_trial_check.py

1. Runs the mock model through all five systems on debugging seed 2000, one case per input class (7 cases), into a
   temporary results folder (outside results_llm; TF-IDF retriever in place of the sentence encoder), then table6.py and trial_check.py: the clean run must pass.
2. Planted copies of the clean rows, each checked with trial_check.py:
   - Mem0-style with 40% malformed decisions        -> PASSES (reported only), and the value is printed;
   - KernelWrite (model decides) with 10% malformed -> FAILS;
   - one unparsed answer under option scoring       -> FAILS;
   - unparsed answers in rows read by generation     -> PASSES (robustness reading, reported only);
   - one missing row (a case of AppendRAG removed)   -> FAILS;
   - one duplicated row                              -> FAILS;
   - Mem0-only trial checked with --systems Mem0-style -> PASSES.
3. table6.py on the planted unparsed copy lists the problem in table6_checks.json and has no exclusion column.
Exit 0 only if every check passes. Nothing under results_llm/ is written.
"""
import csv, glob, json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
OK = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    OK.append(bool(cond))


def run(args, **kw):
    return subprocess.run([PY] + args, capture_output=True, text=True, **kw)


def rows_of(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "rows_*.csv"))):
        with open(p, newline="") as fh:
            rd = csv.DictReader(fh)
            out[p] = (rd.fieldnames, list(rd))
    return out


def write_rows(d, data):
    for p, (fields, rows) in data.items():
        q = os.path.join(d, os.path.basename(p))
        with open(q, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)


def planted(base, out, tag, edit):
    d = os.path.join(out, tag)
    os.makedirs(d)
    data = rows_of(os.path.join(out, base))
    edit(data)
    write_rows(d, data)
    return tag


def tc(out, tag, systems="all"):
    return run([os.path.join(HERE, "trial_check.py"), "--tag", tag, "--out", out, "--expected-cases", "7",
                "--systems", systems])


def main():
    out = tempfile.mkdtemp(prefix="trialcheck_")
    env = dict(os.environ, PYTHONHASHSEED="0")
    r = run([os.path.join(HERE, "run_llm.py"), "--model", "mock", "--mode", "debug", "--seed-start", "2000", "--seeds", "1",
             "--per-class", "1", "--embedder", "tfidf", "--tag", "clean", "--out", out], env=env)
    check(r.returncode == 0, "mock trial run (7 cases, five systems)" + ("" if r.returncode == 0 else ": " + r.stderr[-400:]))
    r = run([os.path.join(HERE, "table6.py"), "--tag", "clean", "--out", out, "--expected-cases", "7", "--resamples", "200"], env=env)
    check(r.returncode == 0, "table6.py on the clean mock run")
    chk = json.load(open(os.path.join(out, "clean", "table6_checks.json")))
    check(chk["complete_and_unparsed_zero"], "table6 checks: complete, no unparsed answer under option scoring")
    r = tc(out, "clean")
    check(r.returncode == 0 and "TRIAL PASSES" in r.stdout, "clean mock trial passes")
    check("TIMING:" in r.stdout, "trial check prints the timing input")

    def set_bad(system, frac):
        def f(data):
            for _, (_, rows) in data.items():
                for x in rows:
                    if x["system"] == system:
                        d = max(int(x["decisions"]), 10)
                        x["decisions"], x["bad_json"] = str(d), str(int(round(frac * d)))
        return f

    t = planted("clean", out, "mem0_malformed", set_bad("Mem0-style", 0.4))
    r = tc(out, t)
    import re
    m = re.search(r"Mem0-style: .*?malformed \d+ = ([0-9.]+)% \[reported\]", r.stdout)
    check(r.returncode == 0 and "TRIAL PASSES" in r.stdout and m is not None and 35.0 <= float(m.group(1)) <= 45.0,
          f"Mem0-style about 40% malformed ({m.group(1) if m else '?'}%): passes, value printed as reported")
    t = planted("clean", out, "kw_malformed", set_bad("KernelWrite (model decides the writes)", 0.1))
    r = tc(out, t)
    check(r.returncode == 1 and "TRIAL FAILS" in r.stdout, "KernelWrite (model decides) 10% malformed: fails")

    def one_unparsed(mode):
        def f(data):
            for _, (_, rows) in data.items():
                for x in rows:
                    if x["system"] == "AppendRAG":
                        x["unparsed"] = "1"
                        x["read_mode"] = mode
                        return
        return f

    t = planted("clean", out, "unparsed_score", one_unparsed("score"))
    r = tc(out, t)
    check(r.returncode == 1 and "unparsed answers under option scoring" in r.stdout, "one unparsed answer under option scoring: fails")
    r = run([os.path.join(HERE, "table6.py"), "--tag", t, "--out", out, "--expected-cases", "7", "--resamples", "200"], env=env)
    chk = json.load(open(os.path.join(out, t, "table6_checks.json")))
    check(any("unparsed answers under option scoring" in p for p in chk["problems"]), "table6_checks.json lists it")
    hdr = next(csv.reader(open(os.path.join(out, t, "table6.csv"))))
    check("added_excluded" not in hdr and "added_consistency_imj_pp" in hdr, "table6.csv: no exclusion column, added rate still reported")
    t = planted("clean", out, "unparsed_generate", one_unparsed("generate"))
    r = tc(out, t)
    check(r.returncode == 0, "unparsed answers in rows read by generation: reported, passes")

    def drop_one(data):
        for _, (_, rows) in data.items():
            for i, x in enumerate(rows):
                if x["system"] == "AppendRAG":
                    del rows[i]
                    return

    t = planted("clean", out, "missing_row", drop_one)
    r = tc(out, t)
    check(r.returncode == 1 and "6 of 7 cases" in r.stdout, "one missing row: fails")

    def dup_one(data):
        for _, (_, rows) in data.items():
            rows.append(dict(rows[0]))
            return

    t = planted("clean", out, "dup_row", dup_one)
    r = tc(out, t)
    check(r.returncode == 1 and "duplicated" in r.stdout, "one duplicated row: fails")

    def only_mem0(data):
        for _, (_, rows) in data.items():
            rows[:] = [x for x in rows if x["system"] == "Mem0-style"]

    t = planted("clean", out, "mem0_only", only_mem0)
    r = tc(out, t, "Mem0-style")
    check(r.returncode == 0 and "TRIAL PASSES" in r.stdout, "Mem0-only trial checked with --systems Mem0-style: passes")
    r = tc(out, t)
    check(r.returncode == 1, "the same Mem0-only rows checked for all systems: fails on missing rows")
    shutil.rmtree(out, ignore_errors=True)
    print("ALL PASS" if all(OK) else f"{OK.count(False)} FAILED")
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
