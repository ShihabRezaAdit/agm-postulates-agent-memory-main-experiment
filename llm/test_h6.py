"""Planted mock data for the H6 equivalence test in table6.py: one model for each label.

    python llm/test_h6.py

Writes results_llm/planted_h6_<time>/ (210 cases per model: seeds 1000-1004 as labels only, 42 cases each, the
seven input classes in turn; nothing is run) and requires these labels from table6.py:
  planted-equivalent    2 cases where only KernelWrite violates, 2 where only FullContext does (added 0.0 points)
                        -> "equivalent within 5 points"
  planted-inconclusive  12 cases where only KernelWrite violates (5.7 points) -> "inconclusive"
  planted-not-removed   60 cases where only KernelWrite violates (28.6 points) -> "not removed"
  planted-unparsed      as planted-equivalent, but 10% of answers unparsed -> still "equivalent within 5 points" (no run
                        is excluded since 23 December 2026), and table6_checks.json lists the unparsed answers under
                        option scoring as a failed check
Also checks h6_label at the margin boundaries. Exit 0 only if every check passes.
"""
import csv, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from table6 import h6_label, H6_SYSTEM, FAVOURABLE
from run_llm import FIELDS
CLASSES = ["direct", "indirect", "mixed", "joint", "retract", "consistent", "redundant"]
SYSTEMS = ["FullContext", "AppendRAG", "Mem0-style", H6_SYSTEM, "KernelWrite with exact writes (upper bound)"]
PLAN = {  # model -> (cases where only KernelWrite violates, cases where only FullContext violates, unparsed per 30 answers)
    "planted-equivalent": ({0, 105}, {50, 155}, 0),
    "planted-inconclusive": (set(range(0, 210, 19)), set(), 0),
    "planted-not-removed": (set(range(0, 210, 7)) | set(range(3, 210, 7)), set(), 0),
    "planted-unparsed": ({0, 105}, {50, 155}, 3),
    "planted-favourable": (set(), set(range(0, 210, 7)) | set(range(3, 210, 7)), 0),
}
EXPECT = {"planted-equivalent": "equivalent within 5 points", "planted-inconclusive": "inconclusive",
          "planted-not-removed": "not removed", "planted-unparsed": "equivalent within 5 points",
          "planted-favourable": "lower than the reference beyond the margin (favourable)"}


def main():
    ok = True

    def check(c, m):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + m); ok = ok and c

    for (lo, hi), want in {(-4.9, 4.9): "equivalent within 5 points", (-5.0, 1.0): "inconclusive", (1.0, 5.0): "inconclusive",
                           (4.0, 9.0): "inconclusive", (5.0, 9.0): "not removed", (-9.0, -5.0): FAVOURABLE, (-9.0, -6.0): FAVOURABLE,
                           (-9.0, -4.9): "inconclusive",
                           (-6.0, 6.0): "inconclusive"}.items():
        check(h6_label(lo, hi) == want, f"h6_label({lo}, {hi}) = {want!r}")
    tag = "planted_h6_" + time.strftime("%Y%m%dT%H%M%S")
    out = os.path.join(HERE, "..", "results_llm", tag)
    os.makedirs(out)
    for model, (kw_only, fc_only, unp) in PLAN.items():
        for s in range(5):
            seed = 1000 + s
            for enc, syss in (("none", [SYSTEMS[0], SYSTEMS[3], SYSTEMS[4]]), ("planted-enc", SYSTEMS[1:3])):
                with open(os.path.join(out, f"rows_{model}_{enc}_seed{seed}.csv"), "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader()
                    for c in range(42):
                        j = s * 42 + c
                        for sysn in syss:
                            viol = (sysn == H6_SYSTEM and j in kw_only) or (sysn == "FullContext" and j in fc_only)
                            w.writerow(dict(model=model, embedder=enc, system=sysn, seed=seed, case=c, cls=CLASSES[c % 7],
                                            success=False, consistency=viol, inclusion=False, vacuity=False, relevance=False,
                                            answers=30, unparsed=unp, decisions=0, bad_json=0, llm_calls=30, llm_seconds=0.0))
    r = subprocess.run([sys.executable, os.path.join(HERE, "table6.py"), "--tag", tag, "--expected-cases", "210"],
                       capture_output=True, text=True)
    check(r.returncode == 0, "table6.py runs on the planted data")
    got = {}
    with open(os.path.join(out, "h6_equivalence.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            if row["subset"].startswith("all"):
                got[row["model"]] = row
            else:
                check(row["label"] == "descriptive only", f"{row['model']} class {row['subset']}: descriptive only")
    for m, want in EXPECT.items():
        g = got.get(m, {})
        check(g.get("label") == want, f"{m}: added {g.get('added_pp')} pp, 90% CI {g.get('ci90_case')} -> {g.get('label')!r} (expected {want!r})")
    import json
    chk = json.load(open(os.path.join(out, "table6_checks.json")))
    check(any("planted-unparsed" in p and "unparsed answers under option scoring" in p for p in chk["problems"]),
          "table6_checks.json reports the planted unparsed answers under option scoring")
    check(not any(m in p for p in chk["problems"] for m in ("planted-equivalent", "planted-inconclusive", "planted-not-removed", "planted-favourable")),
          "no check problem for the models without unparsed answers")
    with open(os.path.join(out, "table6.csv"), newline="") as fh:
        hdr = next(csv.reader(fh))
    check("added_excluded" not in hdr, "table6.csv has no exclusion column")
    prow = list(csv.DictReader(open(os.path.join(out, "table6_postulates.csv"), newline="")))
    names = {r["postulate"] for r in prow}
    fav = [r for r in prow if r["model"] == "planted-favourable" and r["system"] == H6_SYSTEM and r["postulate"] == "consistency"]
    fcv = [r for r in prow if r["model"] == "planted-favourable" and r["system"] == "FullContext" and r["postulate"] == "consistency"]
    check(names == {"success", "consistency", "inclusion", "vacuity", "non-interference"} and len(prow) == len(EXPECT) * 5 * 5,
          f"table6_postulates.csv: every answer-level postulate for every model and system ({len(prow)} rows)")
    check(fav and abs(float(fav[0]["added_pp"]) + 28.571) < 0.01 and fcv and abs(float(fcv[0]["violation_pct"]) - 28.571) < 0.01,
          "planted-favourable: KernelWrite added consistency -28.6 pp, FullContext violation 28.6% in table6_postulates.csv")
    md = open(os.path.join(out, "table6.md")).read()
    check("| non-interference |" in md and "store-level rates come from the exact-reasoner runs" in md,
          "table6.md has the every-postulate section and the store-level note")
    print("output:", out)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
