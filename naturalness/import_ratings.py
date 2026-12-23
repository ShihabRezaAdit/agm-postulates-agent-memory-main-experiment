"""Import the two filled rating workbooks of the naturalness check; stop on anything missing, unknown or changed.

    python naturalness/import_ratings.py [--a <Rater_A file>] [--b <Rater_B file>] [--dir <key folder>] [--out <csv>]

Defaults (relative to Experiment_Code): --a and --b read ../Naturalness_Check/2_Returned_ratings/Rater_A_ratings.xlsx
and Rater_B_ratings.xlsx; --dir (key) is ../Naturalness_Check/3_Internal_DO_NOT_SEND, where ratings_combined.csv is
also written. If a returned file has another name, pass it with --a or --b.

Checks for each file: sheet "Ratings" with the original header; exactly the item IDs of key_DO_NOT_SEND.csv, each
once, with its sentence unchanged; Clear in {yes, no, unclear} and Natural in {natural, acceptable, awkward}
(surrounding spaces and letter case ignored) for every item. Any problem is listed and the script exits with
status 1 without writing. On success writes <dir>/ratings_combined.csv (refused if it exists).
"""
import argparse, csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_workbook import CLEAR, NATURAL, RETURNED_DIR, INTERNAL_DIR

HEAD = ["Item", "Sentence", "Intended fact(s)", "Clear", "Natural", "Note (optional)"]


def read_rater(path, key, label):
    from openpyxl import load_workbook
    probs, out = [], {}
    wb = load_workbook(path, read_only=True, data_only=True)
    if "Ratings" not in wb.sheetnames:
        return None, [f"{label}: no sheet 'Ratings'"]
    rows = list(wb["Ratings"].iter_rows(values_only=True))
    if [str(x or "").strip() for x in rows[0][:6]] != HEAD:
        probs.append(f"{label}: header changed: {rows[0][:6]}")
    for i, r in enumerate(rows[1:], 2):
        r = list(r) + [None] * 6
        iid, text, _, clear, nat, note = r[:6]
        if iid is None and text is None and clear is None and nat is None:
            continue
        iid = str(iid or "").strip()
        if iid not in key:
            probs.append(f"{label} row {i}: unknown item {iid!r}")
            continue
        if iid in out:
            probs.append(f"{label} row {i}: item {iid} appears twice")
            continue
        if str(text or "") != key[iid]["text"]:
            probs.append(f"{label} {iid}: sentence changed")
        c = str(clear or "").strip().lower()
        n = str(nat or "").strip().lower()
        if c == "":
            probs.append(f"{label} {iid}: Clear missing")
        elif c not in CLEAR:
            probs.append(f"{label} {iid}: Clear has unknown value {clear!r}")
        if n == "":
            probs.append(f"{label} {iid}: Natural missing")
        elif n not in NATURAL:
            probs.append(f"{label} {iid}: Natural has unknown value {nat!r}")
        out[iid] = dict(clear=c, natural=n, note=str(note or "").strip())
    missing = sorted(set(key) - set(out))
    if missing:
        probs.append(f"{label}: {len(missing)} item(s) missing: {missing[:10]}")
    return out, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=os.path.join(RETURNED_DIR, "Rater_A_ratings.xlsx"))
    ap.add_argument("--b", default=os.path.join(RETURNED_DIR, "Rater_B_ratings.xlsx"))
    ap.add_argument("--dir", default=INTERNAL_DIR)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    missing = [p for p in (a.a, a.b) if not os.path.isfile(p)]
    if missing:
        here = sorted(os.listdir(RETURNED_DIR)) if os.path.isdir(RETURNED_DIR) else []
        print("IMPORT STOPPED (nothing written): file not found:\n  " + "\n  ".join(os.path.abspath(p) for p in missing)
              + f"\n  files in {os.path.abspath(RETURNED_DIR)}: {here or 'none'} (pass other names with --a / --b)")
        sys.exit(1)
    key = {r["id"]: r for r in csv.DictReader(open(os.path.join(a.dir, "key_DO_NOT_SEND.csv")))}
    A, pa = read_rater(a.a, key, "rater A")
    B, pb = read_rater(a.b, key, "rater B")
    probs = pa + pb
    if probs:
        print("IMPORT STOPPED (nothing written):\n  " + "\n  ".join(probs))
        sys.exit(1)
    out = a.out or os.path.join(a.dir, "ratings_combined.csv")
    if os.path.exists(out):
        print(f"IMPORT STOPPED: {out} exists (never overwritten)")
        sys.exit(1)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "text", "kind", "clear_a", "natural_a", "note_a", "clear_b", "natural_b", "note_b"])
        for iid in sorted(key):
            w.writerow([iid, key[iid]["text"], key[iid]["kind"], A[iid]["clear"], A[iid]["natural"], A[iid]["note"],
                        B[iid]["clear"], B[iid]["natural"], B[iid]["note"]])
    print(f"IMPORT OK: {len(key)} items from both raters; written {out}")


if __name__ == "__main__":
    main()
