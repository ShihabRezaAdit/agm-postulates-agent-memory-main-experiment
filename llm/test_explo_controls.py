"""Tests of the EXPLORATORY controls (authors, 26 December 2026): person-filtered append-only store and random deletion
matched to KernelWrite. Mock model, debugging seed 2000, temporary folder (deleted at the end); nothing is written to
results_llm.

    python llm/test_explo_controls.py

Checks: frozen reader and planned systems unchanged; the person-filtered store keeps every note (inert ones too) and reads
only the person's notes; random deletion cuts to the matched count, is deterministic, draws the two stages separately,
keeps everything (and counts it) when the count is larger, and stops on a missing count or without counts; run_llm.py
refuses the random-deletion control without --matched-sizes, with another model's counts, or under a non-explo tag;
explo_kw_sizes.py reads KernelWrite's counts from saved contexts, refuses a duplicated case and never overwrites; in the
mock pipeline every random-deletion read shows min(KernelWrite count, store count) notes, two runs give identical
memories, and explo_tables controls writes its table (marked EXPLORATORY). Exit 0 only if every check passes.
"""
import csv, glob, json, os, re, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import llm_backend as L
from world import make_msg
from logic import Formula, lit_mask

FAILS = []
PY = sys.executable
PFA, RDM, KM = "Person-filtered append-only store", "Random deletion matched to KernelWrite", "KernelWrite (model decides the writes)"
LINE = re.compile(r"^\[t=[0-9.]+\] ", re.M)


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def run(args, ok=True):
    p = subprocess.run([PY] + args, cwd=ROOT, capture_output=True, text=True)
    if ok and p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-3000:])
    return p


class Msg:
    def __init__(self, entity, t, text, facts):
        self.entity, self.t, self.text, self.facts = entity, t, text, facts


def note_msg(e, t, text, attr=None, val=None):
    facts = [] if attr is None else [(text, Formula({e: lit_mask(attr, val)}, [(e, attr, val, False)]))]
    return Msg(e, t, text, facts)


def contexts(folder):
    return sorted(glob.glob(os.path.join(folder, "contexts_*.jsonl")))


def reads_of(paths, system):
    mems, out = {}, []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") == "memory":
                mems[r["id"]] = r["text"]
            elif r.get("kind") in ("question", "probe") and r.get("system") == system:
                t = mems[r["memory_id"]]
                out.append(((int(r["seed"]), int(r["case"]), int(r["person"]), r["stage"]), t))
    return out


def main():
    check(L.prompt_hash().startswith("1113dc97318c") and L.reread_variants_hash().startswith("ee96d250b73d"),
          "frozen reader prompt and reread variants unchanged")
    check(list(L.SYSTEMS) == ["FullContext", "AppendRAG", "Mem0-style", KM, "KernelWrite with exact writes (upper bound)"]
          and PFA not in L.SYSTEMS and RDM not in L.SYSTEMS and PFA in L.EXPLORATORY_SYSTEMS and RDM in L.EXPLORATORY_SYSTEMS,
          "planned systems unchanged; the two controls are exploratory only")

    # unit checks on hand-made messages
    try:
        city = next(a for a in L.ATTRS if "city" in a)
        vals = L.ATTRS[city]
        s = L.LLMPersonAppend(None, 3)
        s.write(note_msg(0, 1.0, "A lives in X.", city, vals[0]))
        s.write(note_msg(1, 2.0, "B lives in X.", city, vals[0]))
        s.write(note_msg(0, 3.0, "A lives in Y.", city, vals[1]))
        s.write(note_msg(0, 4.0, "A likes postcards."))
        got = [n.text for n in s.notes_for("q", 0)]
        check(got == ["A lives in X.", "A lives in Y.", "A likes postcards."] and len(s.notes) == 4,
              f"person-filtered store keeps every note of the person, inert ones too, and only that person's ({got})")
        r = L.LLMRandomDelete(None, 3)
        r.set_case("mock", 2000, 0)
        L.LLMRandomDelete.sizes = {"mock|2000|0|0|before": 2, "mock|2000|0|0|after": 9, "mock|2000|0|1|before": 0}
        for m in [note_msg(0, float(i), f"A note {i}.") for i in range(5)] + [note_msg(1, 9.0, "B note.")]:
            r.write(m)
        a1 = [n.text for n in r.notes_for("q", 0)]
        a2 = [n.text for n in r.notes_for("q2", 0)]
        b = r.notes_for("q", 1)
        r2 = L.LLMRandomDelete(None, 3); r2.set_case("mock", 2000, 0)
        for m in [note_msg(0, float(i), f"A note {i}.") for i in range(5)] + [note_msg(1, 9.0, "B note.")]:
            r2.write(m)
        check(len(a1) == 2 and a1 == a2 and set(a1) <= {f"A note {i}." for i in range(5)} and b == [] and
              [n.text for n in r2.notes_for("q", 0)] == a1, f"random deletion: matched count, same subset within a stage, deterministic ({a1})")
        r.write(note_msg(0, 10.0, "A input."))
        after = r.notes_for("q", 0)
        check(len(after) == 6 and r.capped == 1, "after the input the stage changes; a larger count keeps every note and is counted")
        try:
            r.notes_for("q", 2)
            check(False, "random deletion stops on a missing count")
        except KeyError:
            check(True, "random deletion stops on a missing count")
        L.LLMRandomDelete.sizes = None
        r3 = L.LLMRandomDelete(None, 3); r3.set_case("mock", 2000, 0)
        try:
            r3.notes_for("q", 0)
            check(False, "random deletion stops without counts")
        except RuntimeError:
            check(True, "random deletion stops without counts")
    except Exception as ex:
        check(False, f"unit checks raised {type(ex).__name__}: {ex}")

    tmp = tempfile.mkdtemp(prefix="explo_controls_test_")
    try:
        out = os.path.join(tmp, "results_llm")
        base = ["llm/run_llm.py", "--model", "mock", "--embedder", "bm25", "--seed-start", "2000", "--seeds", "1",
                "--per-class", "1", "--out", out, "--save-contexts"]
        check(run(base + ["--systems", "all", "--tag", "main"]).returncode == 0, "mock run of the five planned systems")
        sizes = os.path.join(out, "explo_controls", "kw_sizes_mock.json")
        pr = run(["llm/explo_kw_sizes.py", "--contexts", os.path.join(out, "main"), "--model", "mock", "--out", sizes])
        check(pr.returncode == 0 and "EXPLORATORY" in pr.stdout, "KernelWrite note counts extracted from its saved contexts")
        sz = json.load(open(sizes))
        kw = {}
        for key, t in reads_of(contexts(os.path.join(out, "main")), KM):
            kw[key] = 0 if t.strip() == "(none)" else len(LINE.findall(t))
        check(sz["model"] == "mock" and all(sz["sizes"][f"mock|{s_}|{c}|{p}|{st}"] == n for (s_, c, p, st), n in kw.items())
              and len(sz["sizes"]) == len(kw), "the counts equal the notes shown at every KernelWrite read")
        pr = run(["llm/explo_kw_sizes.py", "--contexts", os.path.join(out, "main"), "--model", "mock", "--out", sizes], ok=False)
        check(pr.returncode != 0 and "never overwritten" in pr.stdout + pr.stderr, "explo_kw_sizes never overwrites")
        cf = [p for p in contexts(os.path.join(out, "main")) if "_none_" in p][0]
        pr = run(["llm/explo_kw_sizes.py", "--contexts", cf, cf, "--model", "mock", "--out", os.path.join(tmp, "dup.json")], ok=False)
        check(pr.returncode != 0 and "appears twice" in pr.stdout + pr.stderr, "explo_kw_sizes stops on a duplicated case")

        pr = run(base + ["--systems", RDM, "--tag", "explo_controls"], ok=False)
        check(pr.returncode != 0 and "--matched-sizes" in pr.stdout + pr.stderr, "random deletion refused without --matched-sizes")
        bad = os.path.join(tmp, "other_model.json")
        json.dump(dict(sz, model="qwen3-8b"), open(bad, "w"))
        pr = run(base + ["--systems", RDM, "--tag", "explo_controls", "--matched-sizes", bad], ok=False)
        check(pr.returncode != 0 and "not 'mock'" in pr.stdout + pr.stderr, "random deletion refused with another model's counts")
        pr = run(base + ["--systems", PFA, "--tag", "main2"], ok=False)
        check(pr.returncode != 0 and "explo_" in pr.stdout + pr.stderr, "the controls refused under a non-explo tag")

        check(run(base + ["--systems", f"{PFA},{RDM}", "--tag", "explo_controls", "--matched-sizes", sizes]).returncode == 0,
              "mock run of the two controls")
        check(run(base + ["--systems", RDM, "--tag", "explo_controls_again", "--matched-sizes", sizes]).returncode == 0,
              "second mock run of the random-deletion control")
        pfa = dict(reads_of(contexts(os.path.join(out, "explo_controls")), PFA))
        rdm = reads_of(contexts(os.path.join(out, "explo_controls")), RDM)
        cnt = lambda t: 0 if t.strip() == "(none)" else len(LINE.findall(t))
        okc = all(cnt(t) == min(kw[k], cnt(pfa[k])) and set(t.splitlines()) <= set(pfa[k].splitlines()) | {"(none)"}
                  for k, t in rdm)
        check(bool(rdm) and okc, f"every random-deletion read shows min(KernelWrite count, store count) notes, all from the store ({len(rdm)} reads)")
        check(any(cnt(t) < cnt(pfa[k]) for k, t in rdm), "at least one random-deletion read is actually cut")
        again = reads_of(contexts(os.path.join(out, "explo_controls_again")), RDM)
        check(sorted(again) == sorted(rdm), "two runs of the random-deletion control show identical memories")
        caps = [json.loads(l).get("matched_capped") for p in contexts(os.path.join(out, "explo_controls")) for l in open(p)
                if json.loads(l).get("kind") == "case" and json.loads(l).get("system") == RDM]
        check(caps and all(isinstance(c, int) for c in caps), "case lines of the random-deletion control record matched_capped")
        prov = [json.load(open(p)) for p in glob.glob(os.path.join(out, "explo_controls", "provenance_*.json"))]
        check(prov and all(p["exploratory"] and p["matched_sizes_sha256"] for p in prov), "provenance: exploratory, counts file hashed")

        rr = lambda ctx, o: run(["llm/reread.py", "read", "--contexts"] + contexts(ctx) + ["--model", "mock", "--variants", "e2", "--out", o])
        check(rr(os.path.join(out, "main"), os.path.join(out, "main_reread")).returncode == 0, "reread e2 of the planned systems")
        check(rr(os.path.join(out, "explo_controls"), os.path.join(out, "explo_controls_e2", "reread")).returncode == 0, "reread e2 of the controls")
        rows = lambda rd, o, inl: run(["llm/reread.py", "rows", "--reread", rd, "--variant", "e2", "--out", o, "--inline-rows", inl])
        final = os.path.join(out, "final_e2_mock")
        check(rows(os.path.join(out, "main_reread"), final, os.path.join(out, "main")).returncode == 0, "rows e2 (final)")
        crow = os.path.join(out, "explo_controls_e2", "rows_mock")
        check(rows(os.path.join(out, "explo_controls_e2", "reread"), crow, os.path.join(out, "explo_controls")).returncode == 0, "rows e2 of the controls")
        n = sum(1 for p in glob.glob(os.path.join(final, "rows_*.csv")) for r in csv.DictReader(open(p)) if r["system"] == "FullContext")
        summ = os.path.join(out, "explo_controls_e2", "summary_mock")
        pr = run(["llm/explo_tables.py", "controls", "--model", "mock", "--controls", crow, "--final", final, "--out", summ,
                  "--expected-cases", str(n), "--resamples", "200"])
        md = os.path.join(summ, "controls_summary.md")
        txt = open(md).read() if os.path.exists(md) else ""
        check(pr.returncode == 0 and txt.startswith("EXPLORATORY") and "minus Person-filtered" in txt and "By input class" in txt and "Random deletion matched to KernelWrite on stored note count" in txt,
              "controls table written, marked EXPLORATORY, with KernelWrite minus each control and the per-class table")
        pr = run(["llm/explo_tables.py", "controls", "--model", "mock", "--controls", crow, "--final", final, "--out", summ,
                  "--expected-cases", str(n)], ok=False)
        check(pr.returncode != 0 and "never overwritten" in pr.stdout + pr.stderr, "controls table never overwritten")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
