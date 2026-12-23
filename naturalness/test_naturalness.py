"""Tests of the naturalness workbook, import and analysis on FAKE filled sheets (made up, never kept).

    python naturalness/test_naturalness.py

Everything is written to a temporary folder that is deleted at the end; nothing goes into results_naturalness.
Checks: the workbook has 100 blinded items (neutral IDs, no class, system or seed words) and drop-down lists;
kappa against hand-computed values; import and analysis run on two fake filled sheets; the import stops on a
missing value, an unknown value and an edited sentence. Exit 0 only if every check passes.
"""
import csv, os, random, re, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from make_workbook import CLEAR, NATURAL
from analyze_ratings import kappa


def run(args):
    return subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED="0"))


def fill(src, dst, rng, mutate=None):
    from openpyxl import load_workbook
    wb = load_workbook(src)
    ws = wb["Ratings"]
    for i, row in enumerate(ws.iter_rows(min_row=2), 2):
        row[3].value = rng.choice(CLEAR + ["yes", "yes"])
        row[4].value = rng.choice(NATURAL + ["natural"])
        row[5].value = "FAKE TEST DATA"
    if mutate:
        mutate(ws)
    wb.save(dst)


def main():
    ok = True

    def check(c, m):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + m); ok = ok and c

    check(abs(kappa(["yes", "yes", "no", "no"], ["yes", "no", "no", "no"], CLEAR) - 0.5) < 1e-9, "Cohen's kappa = 0.50 on a hand-computed example")
    check(abs(kappa(["natural", "natural", "awkward"], ["natural", "acceptable", "awkward"], NATURAL, True) - 2 / 3) < 1e-9,
          "linearly weighted kappa = 0.67 on a hand-computed example")
    check(kappa(["yes"] * 5, ["yes"] * 5, CLEAR) is None, "kappa reported as not defined when every answer is the same")
    tmp = tempfile.mkdtemp(prefix="FAKE_naturalness_test_")
    try:
        wbdir = os.path.join(tmp, "workbook")
        r = run(["naturalness/make_workbook.py", "--out", wbdir])
        print("   ", r.stdout.strip().replace("\n", "\n    "))
        from openpyxl import load_workbook
        ws = load_workbook(os.path.join(wbdir, "Rater_A_ratings.xlsx"))["Ratings"]
        rows = list(ws.iter_rows(min_row=2, values_only=True))
        text = " ".join(str(x) for r_ in rows for x in r_[:3] if x)
        check(len(rows) == 100 and [r_[0] for r_ in rows] == [f"M{i:03d}" for i in range(1, 101)], "100 items with neutral IDs M001-M100")
        check(not re.search(r"\b(direct|indirect|mixed|joint|retract|redundant|seed|Mem0|KernelWrite|AppendRAG|FullContext|100[0-4])\b", text),
              "no class names, system names or seed numbers in the rater sheet")
        check(len(ws.data_validations.dataValidation) == 2, "drop-down lists for Clear and Natural")
        rA = load_workbook(os.path.join(wbdir, "Rater_B_ratings.xlsx"))["Ratings"]
        check([r_[:3] for r_ in rA.iter_rows(min_row=2, values_only=True)] == [r_[:3] for r_ in rows], "both raters get identical items in the same order")
        rng = random.Random(1)
        fa, fb = os.path.join(tmp, "FAKE_Rater_A.xlsx"), os.path.join(tmp, "FAKE_Rater_B.xlsx")
        fill(os.path.join(wbdir, "Rater_A_ratings.xlsx"), fa, rng)
        fill(os.path.join(wbdir, "Rater_B_ratings.xlsx"), fb, rng)
        r = run(["naturalness/import_ratings.py", "--a", fa, "--b", fb, "--dir", wbdir])
        check(r.returncode == 0 and "IMPORT OK" in r.stdout, "import of two complete fake sheets")
        r = run(["naturalness/analyze_ratings.py", "--combined", os.path.join(wbdir, "ratings_combined.csv")])
        check(r.returncode == 0 and os.path.exists(os.path.join(wbdir, "analysis.md")), "analysis runs (distributions, agreement, flagged messages)")
        print("    " + "\n    ".join(r.stdout.splitlines()[:16]))
        for name, mut in (("missing value", lambda ws_: setattr(ws_.cell(row=5, column=4), "value", None)),
                          ("unknown value", lambda ws_: setattr(ws_.cell(row=7, column=5), "value", "fine")),
                          ("edited sentence", lambda ws_: setattr(ws_.cell(row=9, column=2), "value", "Changed by a rater."))):
            bad = os.path.join(tmp, f"FAKE_bad_{name.replace(' ', '_')}.xlsx")
            fill(os.path.join(wbdir, "Rater_A_ratings.xlsx"), bad, random.Random(2), mut)
            r = run(["naturalness/import_ratings.py", "--a", bad, "--b", fb, "--dir", wbdir, "--out", os.path.join(tmp, "x.csv")])
            check(r.returncode == 1 and "IMPORT STOPPED" in r.stdout and not os.path.exists(os.path.join(tmp, "x.csv")),
                  f"import stops on a {name}: {r.stdout.strip().splitlines()[-1].strip()}")
    finally:
        shutil.rmtree(tmp)
    check(not os.path.exists(tmp), "fake sheets and their outputs deleted")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
