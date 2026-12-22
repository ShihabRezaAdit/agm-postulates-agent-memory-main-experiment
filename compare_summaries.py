"""Compare two summary.json files field by field.
Usage: python3 compare_summaries.py <starting summary.json> <reproduced summary.json> <out prefix>
Writes <prefix>.csv (every numeric field) and <prefix>.md (headline fields). Nothing is adjusted."""
import csv, json, sys


def flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{p}/{k}"))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flat(v, f"{p}[{i}]"))
    else:
        out[p] = d
    return out


def main(a_path, b_path, prefix):
    A, B = json.load(open(a_path)), json.load(open(b_path))
    fa, fb = flat(A), flat(B)
    rows = []
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k), fb.get(k)
        num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (va, vb))
        diff = (vb - va) if num else None
        ci = None
        if num and not k.endswith(("]", "_n")):
            lo, hi = fa.get(k + "_ci[0]"), fa.get(k + "_ci[1]")
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
                ci = (lo, hi)
        rows.append(dict(field=k, starting=va, reproduced=vb, difference=diff,
                         equal=(num and abs(diff) < 1e-9) or (not num and va == vb),
                         starting_ci=f"{ci[0]:.2f}-{ci[1]:.2f}" if ci else "",
                         reproduced_in_starting_ci=(ci[0] - 1e-9 <= vb <= ci[1] + 1e-9) if ci else ""))
    with open(prefix + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    n = len(rows); eq = sum(r["equal"] for r in rows)
    withci = [r for r in rows if r["starting_ci"]]
    inci = sum(r["reproduced_in_starting_ci"] is True for r in withci)
    return rows, n, eq, len(withci), inci


if __name__ == "__main__":
    rows, n, eq, nci, inci = main(*sys.argv[1:4])
    print(f"fields {n}; equal {eq}; with a starting 95% interval {nci}; reproduced value inside it {inci}")
