"""Compare two exact-reasoner result folders row by row.

Usage: python compare_result_folders.py <old folder> <new folder>

For every CSV present in both folders, rows are matched by their key (exp, cfg, system, level, seed, case; for
stream.csv: seed, step, system), every column present in both files is compared as text, and columns present in
only one file are listed. Also compares summary.json, diagnostic.json and the generated tables byte for byte.
Exit status 1 when any shared value differs, a key is missing on one side, or a key is duplicated.
Nothing is written.
"""
import csv
import filecmp
import glob
import os
import sys

KEYS = {"stream.csv": ("seed", "step", "system")}
DEFAULT_KEY = ("exp", "cfg", "system", "level", "seed", "case")


def load(path, key):
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        rows, dup = {}, 0
        for r in rd:
            k = tuple(r[c] for c in key)
            dup += int(k in rows)
            rows[k] = r
        return rd.fieldnames, rows, dup


def main(old, new):
    bad = 0
    for po in sorted(glob.glob(os.path.join(old, "*.csv"))):
        name = os.path.basename(po)
        pn = os.path.join(new, name)
        if not os.path.exists(pn):
            print(f"{name}: missing in the new folder"); bad += 1; continue
        key = KEYS.get(name, DEFAULT_KEY)
        fo, ro, do = load(po, key)
        fn, rn, dn = load(pn, key)
        shared = [c for c in fo if c in fn]
        only_new = [c for c in fn if c not in fo]
        only_old = [c for c in fo if c not in fn]
        miss = set(ro) ^ set(rn)
        diff = 0
        per_col = {}
        for k in set(ro) & set(rn):
            for c in shared:
                if ro[k][c] != rn[k][c]:
                    diff += 1
                    per_col[c] = per_col.get(c, 0) + 1
        ok = not (diff or miss or do or dn or only_old)
        bad += int(not ok)
        print(f"{name}: {len(ro)} / {len(rn)} rows, {len(shared)} shared columns, differing values {diff}, "
              f"keys on one side only {len(miss)}, duplicates {do}/{dn}, new columns {only_new}, "
              f"dropped columns {only_old} -> {'IDENTICAL' if ok else 'DIFFERENT'}")
        if per_col:
            print("   differing columns:", per_col)
    for rel in ["summary.json", "diagnostic.json"] + [os.path.relpath(p, old) for p in
                                                       sorted(glob.glob(os.path.join(old, "tables", "*")))]:
        a, b = os.path.join(old, rel), os.path.join(new, rel)
        if not os.path.exists(a):
            continue
        same = os.path.exists(b) and filecmp.cmp(a, b, shallow=False)
        bad += int(not same)
        print(f"{rel}: {'byte-identical' if same else 'DIFFERENT or missing'}")
    print("ALL SHARED VALUES IDENTICAL" if not bad else f"{bad} DIFFERENCE(S)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
