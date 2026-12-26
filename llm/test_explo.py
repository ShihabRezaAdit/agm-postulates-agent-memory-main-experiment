"""Tests of the EXPLORATORY experiments (26 December 2026) with the mock model, on debugging seeds, in a temporary folder
(deleted at the end). Nothing is written to results_llm.

    python llm/test_explo.py

Checks:
  - the frozen reader and the planned systems are unchanged (prompt_hash, reread_variants_hash, SYSTEMS);
  - recency instruction: placed once, right before the memories, on top of variant e2; e2r reads like e2 otherwise;
  - last-write-wins store: replaces every note of the same person and attribute (positive or negative), appends
    otherwise, keeps inert notes, never touches another person; refuses a fact without a single attribute;
  - run_llm.py: exploratory systems only under a tag explo_*; --save-raw in test mode refused without
    --raw-test-diagnosis and with more than one seed or system;
  - the whole mock pipeline: confirmatory-style run + reread e2 -> "final" rows; e2r reread of the full-context
    contexts -> recency rows with the new label; last-write-wins run + reread e2 -> rows; explo_tables recency and lww
    write their tables (marked EXPLORATORY); the KernelWrite rerun with raw records reproduces the "final" rows
    (phi-check passes), a changed row makes it fail, and phi-classify runs;
  - the write classifier on hand-made replies (no action, updated another note, added other text, stated, malformed);
  - meme-shared on a hand-made reread file: shared items = 276 minus the dependent questions of episodes whose root
    KernelWrite answered unknown.
Exit 0 only if every check passes.
"""
import csv, glob, json, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import llm_backend as L
import explo_tables as X
from world import Msg, make_msg, NAMES
from logic import Formula

FAILS = []
PY = sys.executable


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def run(args, ok=True, cwd=ROOT):
    p = subprocess.run([PY] + args, cwd=cwd, capture_output=True, text=True)
    if ok and p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-3000:])
    return p


def main():
    check(L.prompt_hash().startswith("1113dc97318c") and L.reread_variants_hash().startswith("ee96d250b73d"),
          "frozen reader prompt and reread variants unchanged")
    check(list(L.SYSTEMS) == ["FullContext", "AppendRAG", "Mem0-style", "KernelWrite (model decides the writes)",
                              "KernelWrite with exact writes (upper bound)"] and "Last-write-wins store" not in L.SYSTEMS,
          "the five planned systems unchanged; the exploratory system is not among them")

    from world import QUERY, surf
    from logic import ATTRS
    opts = [surf(v) for v in ATTRS["city"]] + ["unknown"]
    p = L.READ_PROMPT.format(mem="[t=1.000] Alice lives in Paris.", q=QUERY["city"].format(E="Alice"), opts=", ".join(opts))
    e2 = L.variant_prompt(p, True, True)
    r = L.recency_prompt(e2)
    check(r.count(L.RECENCY_INSTRUCTION) == 1 and r.index(L.RECENCY_INSTRUCTION) < r.index("\nMemories:\n")
          and r.replace("\n" + L.RECENCY_INSTRUCTION, "") == e2 and r.split("\nMemories:\n")[0].endswith(L.RECENCY_INSTRUCTION),
          "recency instruction: once, on its own line right before the memories, everything else as e2")
    m = L.MockModel()
    a1, a2 = L.read_variant(m, p, opts, "e2"), L.read_variant(m, p, opts, "e2r")
    check(a1["answer"] == a2["answer"] == "Paris", f"mock reads e2 and e2r alike ({a1['answer']}, {a2['answer']})")

    s = L.LLMLastWrite(None, 8)
    f = lambda e, a, v, neg=False: Formula.literal(e, a, v, neg)
    s.write(Msg("x", [("Alice lives in Paris.", f(0, "city", "paris"))], 1.0, 0))
    s.write(Msg("x", [("Alice is on the night shift.", f(0, "shift", "night"))], 2.0, 0))
    s.write(Msg("Alice repainted the kitchen.", [], 3.0, 0))
    s.write(Msg("x", [("Bob lives in Lima.", f(1, "city", "lima"))], 4.0, 1))
    s.write(Msg("x", [("Alice does not live in Paris.", f(0, "city", "paris", True))], 5.0, 0))
    s.write(Msg("x", [("Alice lives in Berlin.", f(0, "city", "berlin"))], 6.0, 0))
    texts = [n.text for n in s.notes]
    check(texts == ["Alice is on the night shift.", "Alice repainted the kitchen.", "Bob lives in Lima.", "Alice lives in Berlin."],
          f"last-write-wins: same person and attribute replaced (also by a negation), others kept: {texts}")
    check([n.text for n in s.notes_for("q", 0)] == ["Alice is on the night shift.", "Alice repainted the kitchen.", "Alice lives in Berlin."],
          "last-write-wins: questions read the person's notes only")
    try:
        s.write(Msg("x", [("two", Formula.conj([f(0, "city", "lima"), f(0, "shift", "day")]))], 7.0, 0))
        check(False, "last-write-wins refuses a fact with two literals")
    except ValueError:
        check(True, "last-write-wins refuses a fact with two literals")

    tmp = tempfile.mkdtemp(prefix="explo_test_")
    try:
        out = os.path.join(tmp, "results_llm")
        base = ["llm/run_llm.py", "--model", "mock", "--embedder", "bm25", "--seed-start", "2000", "--seeds", "1",
                "--per-class", "1", "--out", out, "--save-contexts"]
        pr = run(base + ["--systems", "Last-write-wins store", "--tag", "main"], ok=False)
        check(pr.returncode != 0 and "explo_" in (pr.stdout + pr.stderr), "exploratory system refused under a non-explo tag")
        pr = run(["llm/run_llm.py", "--model", "mock", "--mode", "test", "--seed-start", "1000", "--seeds", "1", "--systems",
                  "KernelWrite (model decides the writes)", "--tag", "explo_x", "--out", out, "--save-raw"], ok=False)
        check(pr.returncode != 0 and "debug" in (pr.stdout + pr.stderr), "--save-raw in test mode refused without --raw-test-diagnosis")
        pr = run(["llm/run_llm.py", "--model", "mock", "--mode", "test", "--seed-start", "1000", "--seeds", "2", "--systems",
                  "KernelWrite (model decides the writes)", "--tag", "explo_x", "--out", out, "--save-raw", "--raw-test-diagnosis"], ok=False)
        check(pr.returncode != 0 and "one seed" in (pr.stdout + pr.stderr), "--raw-test-diagnosis refused with two seeds")
        check(not os.path.exists(os.path.join(out, "explo_x")) or not glob.glob(os.path.join(out, "explo_x", "rows_*")),
              "refused runs wrote no rows")

        check(run(base + ["--systems", "all", "--tag", "main"]).returncode == 0, "mock run of the five planned systems")
        check(run(base + ["--systems", "Last-write-wins store", "--tag", "explo_lww"]).returncode == 0, "mock run of the last-write-wins store")
        check(run(base + ["--systems", "KernelWrite (model decides the writes)", "--tag", "explo_phi_diag", "--save-raw"]).returncode == 0,
              "mock KernelWrite rerun with raw records")
        cfiles = lambda d: sorted(glob.glob(os.path.join(d, "contexts_*.jsonl")))     # contexts only (not raw or reread files)
        rr = lambda ctx, v, o, extra=(): run(["llm/reread.py", "read", "--contexts"] + cfiles(ctx) + ["--model", "mock", "--variants", v, "--out", o] + list(extra))
        check(rr(os.path.join(out, "main"), "e2", os.path.join(out, "main", "reread_e2")).returncode == 0, "reread e2 of the planned systems")
        check(rr(os.path.join(out, "main"), "e2r", os.path.join(out, "explo_recency", "reread_e2r"), ["--systems", "FullContext"]).returncode == 0,
              "reread e2r of the full-context contexts only")
        check(rr(os.path.join(out, "explo_lww"), "e2", os.path.join(out, "explo_lww", "reread_e2")).returncode == 0, "reread e2 of the last-write-wins contexts")
        check(rr(os.path.join(out, "explo_phi_diag"), "e2", os.path.join(out, "explo_phi_diag", "reread_e2")).returncode == 0, "reread e2 of the KernelWrite rerun")
        rows = lambda rd, v, o, extra=(): run(["llm/reread.py", "rows", "--reread", rd, "--variant", v, "--out", o] + list(extra))
        final = os.path.join(out, "final_e2_mock")
        check(rows(os.path.join(out, "main", "reread_e2"), "e2", final, ["--inline-rows", os.path.join(out, "main")]).returncode == 0, "rows e2 (final)")
        rec = os.path.join(out, "explo_recency", "rows_mock")
        check(rows(os.path.join(out, "explo_recency", "reread_e2r"), "e2r", rec,
                   ["--inline-rows", os.path.join(out, "main"), "--system-label", "FullContext=" + X.FCR]).returncode == 0, "rows e2r with the new label")
        rlab = {r["system"] for p in glob.glob(os.path.join(rec, "rows_*.csv")) for r in csv.DictReader(open(p))}
        check(rlab == {X.FCR}, f"recency rows carry only the new label ({rlab})")
        lw = os.path.join(out, "explo_lww", "rows_mock")
        check(rows(os.path.join(out, "explo_lww", "reread_e2"), "e2", lw, ["--inline-rows", os.path.join(out, "explo_lww")]).returncode == 0, "rows e2 last-write-wins")
        ph = os.path.join(out, "explo_phi_diag", "rows_e2")
        check(rows(os.path.join(out, "explo_phi_diag", "reread_e2"), "e2", ph, ["--inline-rows", os.path.join(out, "explo_phi_diag")]).returncode == 0, "rows e2 KernelWrite rerun")
        n = sum(1 for p in glob.glob(os.path.join(final, "rows_*none*.csv")) for r in csv.DictReader(open(p)) if r["system"] == "FullContext")
        pr = run(["llm/explo_tables.py", "recency", "--model", "mock", "--recency", rec, "--final", final, "--out",
                  os.path.join(out, "explo_recency", "summary_mock"), "--expected-cases", str(n), "--resamples", "200"])
        md = os.path.join(out, "explo_recency", "summary_mock", "recency_summary.md")
        check(pr.returncode == 0 and open(md).readline().startswith("EXPLORATORY") and "H6-style" in open(md).read(),
              "recency table written, marked EXPLORATORY, with the H6-style comparison")
        pr = run(["llm/explo_tables.py", "recency", "--model", "mock", "--recency", rec, "--final", final, "--out",
                  os.path.join(out, "explo_recency", "summary_mock"), "--expected-cases", str(n)], ok=False)
        check(pr.returncode != 0 and "never overwritten" in pr.stdout + pr.stderr, "explo tables never overwrite")
        pr = run(["llm/explo_tables.py", "lww", "--model", "mock", "--lww", lw, "--final", final, "--out",
                  os.path.join(out, "explo_lww", "summary_mock"), "--expected-cases", str(n), "--resamples", "200"])
        md = os.path.join(out, "explo_lww", "summary_mock", "lww_summary.md")
        check(pr.returncode == 0 and open(md).readline().startswith("EXPLORATORY") and "By input class" in open(md).read(),
              "last-write-wins table written per input class, marked EXPLORATORY")
        pr = run(["llm/explo_tables.py", "phi-check", "--rerun", ph, "--final", final, "--model", "mock", "--seed", "2000"])
        check(pr.returncode == 0 and "REPRODUCTION OK" in pr.stdout, "phi-check passes when the rerun equals the final rows")
        bad = os.path.join(tmp, "final_changed")
        shutil.copytree(final, bad)
        p0 = sorted(glob.glob(os.path.join(bad, "rows_*none*.csv")))[0]
        rs = list(csv.DictReader(open(p0)))
        for r in rs:
            if r["system"] == X.KM:
                r["consistency"] = "True" if r["consistency"] != "True" else "False"
                break
        with open(p0, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0]))
            w.writeheader(); w.writerows(rs)
        pr = run(["llm/explo_tables.py", "phi-check", "--rerun", ph, "--final", bad, "--model", "mock", "--seed", "2000"], ok=False)
        check(pr.returncode == 1 and "REPRODUCTION FAILED" in pr.stdout and "consistency" in pr.stdout, "phi-check fails and lists a changed row")
        pr = run(["llm/explo_tables.py", "phi-classify", "--rerun", ph, "--final", bad, "--raw", os.path.join(out, "explo_phi_diag", "raw"),
                  "--rerun-contexts", os.path.join(out, "explo_phi_diag"), "--out", os.path.join(out, "explo_phi_diag", "summary_bad"),
                  "--model", "mock", "--seed", "2000"], ok=False)
        check(pr.returncode == 1 and not os.path.exists(os.path.join(out, "explo_phi_diag", "summary_bad")), "phi-classify stops when the check fails")
        pr = run(["llm/explo_tables.py", "phi-classify", "--rerun", ph, "--final", final, "--raw", os.path.join(out, "explo_phi_diag", "raw"),
                  "--rerun-contexts", os.path.join(out, "explo_phi_diag"), "--out", os.path.join(out, "explo_phi_diag", "summary"),
                  "--model", "mock", "--seed", "2000"])
        check(pr.returncode == 0 and "Success-failure cases" in pr.stdout, "phi-classify runs after a passing check")
        pr = run(["llm/explo_tables.py", "phi-took", "--rerun", ph, "--final", final, "--raw", os.path.join(out, "explo_phi_diag", "raw"),
                  "--rerun-contexts", os.path.join(out, "explo_phi_diag"), "--out", os.path.join(out, "explo_phi_diag", "took"),
                  "--model", "mock", "--seed", "2000", "--resamples", "200"])
        tk = os.path.join(out, "explo_phi_diag", "took", "phi_took_input.csv")
        ok_t = pr.returncode == 0 and os.path.exists(tk)
        if ok_t:
            trs = list(csv.DictReader(open(tk).readlines()[1:]))
            nfin = sum(1 for p_ in glob.glob(os.path.join(final, "rows_*.csv")) for r in csv.DictReader(open(p_))
                       if r["system"] == "KernelWrite (model decides the writes)" and r["seed"] == "2000")
            ok_t = len(trs) == nfin and all(r["took_input"] in ("True", "False") for r in trs) and "Agreement with the earlier" in pr.stdout
        check(ok_t, "phi-took: every case of the seed classified from its saved write decision, with the agreement table")
        raws = [json.loads(l) for p in glob.glob(os.path.join(out, "explo_phi_diag", "raw", "*.jsonl")) for l in open(p)]
        check(any(r["kind"] == "decision" and r["text"].startswith(L.KERNEL_REPLY_PREFILL) for r in raws), "raw records hold the pre-filled decision replies")
        prov = [json.load(open(p)) for p in glob.glob(os.path.join(out, "explo_lww", "provenance_*.json"))]
        check(prov and all(p.get("exploratory") is True for p in prov), "provenance of the exploratory run says exploratory")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    pr = "You manage a memory store. Existing memories (id: text):\n0: Alice lives in Paris.\n1: Alice is on the day shift.\nNew facts:\n- Alice lives in Berlin.\nFor every"
    lits = [(0, "city", "berlin", False)]
    cases = {
        '{"memory": []}': "chose no action",
        '{"memory": [{"id": "0", "text": "Alice moved.", "event": "UPDATE"}]}': "updated a different note",
        '{"memory": [{"id": "new", "text": "Alice likes travel.", "event": "ADD"}]}': "added text that does not state the input",
        '{"memory": [{"id": "new", "text": "Alice lives in Berlin.", "event": "ADD"}]}': "other: an event states the input",
        '{"memory": [{"id": "1", "text": "x", "event": "DELETE"}]}': "other: deleted notes, added nothing",
        'Sure! Here is code.': "other: malformed reply (the write path adds the new facts)",
        '{"memory": [{"id": "7", "text": "Alice moved.", "event": "UPDATE"}]}': "chose no action",
    }
    got = {t: X.classify_write({"prompt": pr, "text": t}, lits, None)[0] for t in cases}
    check(got == cases, "write classifier on hand-made replies" + ("" if got == cases else f": {got}"))

    import meme_transfer as MT
    frozen, _ = MT.load_frozen(os.path.join(ROOT, "meme_frozen", "meme_questions_v1.json"))
    eps = frozen["episodes"]
    unknown = {eps[0]["episode_id"], eps[1]["episode_id"]}
    tmp = tempfile.mkdtemp(prefix="explo_meme_")
    try:
        path = os.path.join(tmp, "meme_reread_mock_e2.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["model", "embedder", "system", "episode", "qid", "answer", "reader_variant"])
            w.writeheader()
            for sname in ["FullContext", "AppendRAG", "Mem0-style", X.KM]:
                for e in eps:
                    root = e["questions"][0]
                    for q in e["questions"]:
                        if q["kind"] == "root":
                            ans = "unknown" if (sname == X.KM and e["episode_id"] in unknown) else root["second"]
                        else:
                            ans = q["rule_if_root_after"] if sname == X.KM else q["gold"]
                        w.writerow(dict(model="mock", embedder="none", system=sname, episode=e["episode_id"], qid=q["qid"], answer=ans, reader_variant="e2"))
        drop = sum(1 for e in eps if e["episode_id"] in unknown for q in e["questions"] if q["kind"] != "root" and not q["flags"] and not e["questions"][0]["flags"])
        pr = run(["llm/explo_tables.py", "meme-shared", "--rows", path, "--out", os.path.join(tmp, "sh"), "--resamples", "200"])
        check(pr.returncode == 0 and f"# MEME rule agreement on the shared items (exploratory): {276 - drop} dependent questions" in pr.stdout,
              f"meme-shared: {276 - drop} shared items (276 minus {drop} of the two unknown-root episodes)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
