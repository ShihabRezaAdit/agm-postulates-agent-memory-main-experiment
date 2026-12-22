"""Join <exp>.part<i>of<N>.csv files into <exp>.csv (header once, parts in order).
Usage: python3 merge_parts.py <exp> [<exp> ...]. Refuses if a part is missing or the result exists."""
import csv, glob, os, re, sys
from paths import RESULTS


def merge(exp):
    files = glob.glob(os.path.join(RESULTS, exp + ".part*of*.csv"))
    if not files:
        sys.exit(f"{exp}: no part files")
    ns = {int(re.search(r"of(\d+)\.csv$", f).group(1)) for f in files}
    if len(ns) != 1:
        sys.exit(f"{exp}: parts from different splits {sorted(ns)}")
    n = ns.pop()
    parts = [os.path.join(RESULTS, f"{exp}.part{i}of{n}.csv") for i in range(n)]
    missing = [p for p in parts if not os.path.exists(p)]
    if missing:
        sys.exit(f"{exp}: missing parts {missing}")
    out = os.path.join(RESULTS, exp + ".csv")
    if os.path.exists(out):
        sys.exit(f"{exp}: {out} exists; not overwritten")
    rows, header = 0, None
    with open(out, "w", newline="") as fo:
        w = None
        for p in parts:
            with open(p, newline="") as fi:
                r = csv.reader(fi)
                h = next(r)
                if header is None:
                    header = h; w = csv.writer(fo); w.writerow(h)
                elif h != header:
                    sys.exit(f"{exp}: header differs in {p}")
                for row in r:
                    w.writerow(row); rows += 1
    print(exp, "merged", n, "parts,", rows, "rows")


if __name__ == "__main__":
    for e in sys.argv[1:]:
        merge(e)
