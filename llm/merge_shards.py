"""Join the shard files of a parallel run into the usual per-seed files and check completeness by unique keys.

Usage (normally called by slurm/launch_parallel.sh):
    python llm/merge_shards.py --tag main --model qwen3-8b --embedder minilm --seed-start 1000 --seeds 5 [--per-class 6]

For every seed and encoder label (the encoder, and "none" for systems that do not use it) the expected keys
(system, seed, case) are regenerated from the case generator with the run's settings. Sources are the shard files
<out>/<tag>/shards/rows_<model>_<enc>_seed<seed>.shard*.csv and, if present, the merged file from an earlier merge
(for example encoder-free rows written by a run with another encoder). Rows that occur twice with identical content
count once; two different rows for the same key, a missing key or an unexpected key stop the merge (exit 1) and
nothing is written. The merged file is rows_<model>_<enc>_seed<seed>.csv in the case order of a single-process run;
an existing merged file with different content is moved aside (.bak-<time>), never overwritten. Per-call timing
files are joined in the same way without a completeness check.
"""
import argparse, csv, glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import determinism  # noqa: F401
from world import gen_cases
from paths import safe_path
import llm_backend as L
from run_llm import FIELDS, CALL_FIELDS


def read(paths):
    out = []
    for p in paths:
        if os.path.exists(p):
            with open(p, newline="") as fh:
                out += list(csv.DictReader(fh))
    return out


def write_if_changed(path, fields, rows):
    """Write rows; keep an identical existing file, move a different one aside. Returns 'unchanged' or 'written'."""
    if os.path.exists(path):
        with open(path, newline="") as fh:
            if list(csv.DictReader(fh)) == rows:
                return "unchanged"
        safe_path(path)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return "written"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_llm"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--embedder", required=True)
    ap.add_argument("--systems", default="all")
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--first-per-class", type=int, default=0,
                    help="keep only the first N cases of each input class in the case list (subsets of the main cases); 0 = all")
    ap.add_argument("--n-inert", type=int, default=20)
    a = ap.parse_args()
    outdir = os.path.abspath(os.path.join(a.out, a.tag))
    sharddir = os.path.join(outdir, "shards")
    names = list(L.SYSTEMS) if a.systems == "all" else [s.strip() for s in a.systems.split(",")]
    sys_order = {n: i for i, n in enumerate(names)}
    problems, report = [], []
    plan = []
    for seed in range(a.seed_start, a.seed_start + a.seeds):
        order, seen_cls = [], {}
        for ci, case in enumerate(gen_cases(seed, a.per_class, n_ent=8, p_told=0.6, n_inert=a.n_inert)):
            if a.max_cases and ci >= a.max_cases:
                break
            if a.first_per_class:
                seen_cls[case["cls"]] = seen_cls.get(case["cls"], 0) + 1
                if seen_cls[case["cls"]] > a.first_per_class:
                    continue
            order.append(str(case["id"]))
        pos = {c: i for i, c in enumerate(order)}
        for enc in sorted({(a.embedder if L.SYSTEMS[n][1] else "none") for n in names}):
            enc_sys = [n for n in names if (a.embedder if L.SYSTEMS[n][1] else "none") == enc]
            expected = {(n, str(seed), c) for n in enc_sys for c in order}
            base = f"rows_{a.model}_{enc}_seed{seed}"
            merged = os.path.join(outdir, base + ".csv")
            shard_files = sorted(glob.glob(os.path.join(sharddir, base + ".shard*.csv")))
            byk, dup_identical, conflicts = {}, 0, 0
            for r in read([merged] + shard_files):
                k = (r["system"], r["seed"], r["case"])
                if k in byk:
                    if byk[k] == r:
                        dup_identical += 1
                    else:
                        conflicts += 1
                    continue
                byk[k] = r
            observed = set(byk)
            missing, extra = expected - observed, observed - expected
            label = f"{a.model}/{enc}/seed{seed}"
            if conflicts:
                problems.append(f"{label}: {conflicts} keys with two different rows")
            if missing:
                problems.append(f"{label}: {len(missing)} of {len(expected)} expected rows missing")
            if extra:
                problems.append(f"{label}: {len(extra)} unexpected rows (other settings?)")
            report.append(f"{label}: expected {len(expected)}, observed {len(observed)}, identical repeats {dup_identical}, "
                          f"shard files {len(shard_files)}")
            plan.append((enc, seed, base, merged, byk, pos, sys_order))
    print("\n".join(report))
    if problems:
        print("MERGE REFUSED (nothing written):\n  " + "\n  ".join(problems))
        sys.exit(1)
    for enc, seed, base, merged, byk, pos, so in plan:
        rows = sorted(byk.values(), key=lambda r: (pos[r["case"]], so[r["system"]]))
        st = write_if_changed(merged, FIELDS, rows)
        cbase = f"calls_{a.model}_{enc}_seed{seed}"
        cpath = os.path.join(outdir, cbase + ".csv")
        # calls of a (system, case) come from the shard files when they hold that key, else from the earlier merged file
        from_shards = read(sorted(glob.glob(os.path.join(sharddir, cbase + ".shard*.csv"))))
        shard_keys = {(r["system"], r["case"]) for r in from_shards}
        calls = [r for r in read([cpath]) if (r["system"], r["case"]) not in shard_keys] + from_shards
        calls.sort(key=lambda r: (pos.get(r["case"], 10**9), so.get(r["system"], 99)))   # stable within a system
        cst = write_if_changed(cpath, CALL_FIELDS, calls)
        print(f"{merged}: {len(rows)} rows ({st}); calls {len(calls)} ({cst})")
    print("MERGE OK: every expected (system, seed, case) key present exactly once")


if __name__ == "__main__":
    main()
