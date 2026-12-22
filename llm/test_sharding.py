"""Sharded run = single-process run, with the mock model on debugging seeds (2000 and above).

    python llm/test_sharding.py [--seeds 3] [--per-class 6] [--embedder tfidf] [--g 2] [--p 3]

1. single-process run into results_llm/shardtest_<time>_single;
2. the same cases through slurm/launch_parallel.sh with G x P shards into results_llm/shardtest_<time>_sharded
   (merge included);
3. merged rows must equal the single-run rows field by field, except llm_seconds (wall time); per-call files must
   equal except seconds;
4. resubmission with the same and with a different number of shards writes no row and leaves the merge unchanged;
5. planted faults: a deleted row and a duplicated row with different content must make the merge refuse.
Exit 0 only if every check passes. Never touches the test seeds 1000-1004.
"""
import argparse, csv, glob, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "results_llm")


def rows(d, pat="rows_*.csv", drop=("llm_seconds",)):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, pat))):
        with open(p, newline="") as fh:
            out[os.path.basename(p)] = [{k: v for k, v in r.items() if k not in drop} for r in csv.DictReader(fh)]
    return out


def launch(tag, g, p, a, env_extra=None):
    env = dict(os.environ, MODEL="mock", EMBEDDER=a.embedder, MODE="debug", SEED_START=str(a.seed_start),
               SEEDS=str(a.seeds), PER_CLASS=str(a.per_class), TAG=tag, G=str(g), P=str(p), **(env_extra or {}))
    env.pop("CUDA_VISIBLE_DEVICES", None)
    return subprocess.run(["bash", "slurm/launch_parallel.sh"], cwd=ROOT, env=env, capture_output=True, text=True)


def merge(tag, a):
    return subprocess.run([sys.executable, "llm/merge_shards.py", "--tag", tag, "--model", "mock", "--embedder", a.embedder,
                           "--seed-start", str(a.seed_start), "--seeds", str(a.seeds), "--per-class", str(a.per_class)],
                          cwd=ROOT, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--embedder", default="tfidf")
    ap.add_argument("--g", type=int, default=2)
    ap.add_argument("--p", type=int, default=3)
    a = ap.parse_args()
    assert a.seed_start >= 2000
    stamp = time.strftime("%Y%m%dT%H%M%S")
    single, sharded = f"shardtest_{stamp}_single", f"shardtest_{stamp}_sharded"
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + msg)
        ok = ok and cond

    r = subprocess.run([sys.executable, "llm/run_llm.py", "--model", "mock", "--embedder", a.embedder, "--seed-start", str(a.seed_start),
                        "--seeds", str(a.seeds), "--per-class", str(a.per_class), "--tag", single], cwd=ROOT, capture_output=True, text=True)
    print("single:", r.stdout.strip().splitlines()[-1])
    r = launch(sharded, a.g, a.p, a)
    check(r.returncode == 0, f"parallel launch G={a.g} P={a.p} ({a.g * a.p} shards) and merge succeed")
    print("\n".join(l for l in r.stdout.splitlines() if l.startswith(("launch", "rows written", "MERGE"))))
    S, M = rows(os.path.join(OUT, single)), rows(os.path.join(OUT, sharded))
    n = sum(len(v) for v in S.values())
    check(set(S) == set(M), f"same per-seed files ({len(S)})")
    check(S == M, f"merged rows identical to the single run ({n} rows; all fields except llm_seconds)")
    shard_files = glob.glob(os.path.join(OUT, sharded, "shards", "rows_*.csv"))
    keys = [(r["system"], r["seed"], r["case"]) for p in shard_files for r in csv.DictReader(open(p))]
    check(len(keys) == len(set(keys)) == n, f"shards disjoint: {len(keys)} shard rows, {len(set(keys))} unique, {len(shard_files)} shard files")
    C1 = rows(os.path.join(OUT, single), "calls_*.csv", ("seconds",))
    C2 = rows(os.path.join(OUT, sharded), "calls_*.csv", ("seconds",))
    check(C1 == C2, f"per-call records identical except seconds ({sum(len(v) for v in C1.values())} calls)")

    before = rows(os.path.join(OUT, sharded), drop=())
    for g, p in ((a.g, a.p), (1, 4)):
        r = launch(sharded, g, p, a)
        written = sum(int(l.split()[2].rstrip(",")) for l in r.stdout.splitlines() if l.startswith("rows written"))
        logs = glob.glob(os.path.join(ROOT, "logs", f"local-mock-{a.embedder}", f"shard*of{g * p}.log"))
        written = sum(int(open(f).read().split("rows written ")[-1].split(",")[0]) for f in logs)
        check(r.returncode == 0 and written == 0 and rows(os.path.join(OUT, sharded), drop=()) == before,
              f"resubmission with {g * p} shards writes 0 rows and leaves the merged files unchanged")

    # planted faults on a copy
    for fault in ("missing", "conflict"):
        tag = f"shardtest_{stamp}_planted_{fault}"
        shutil.copytree(os.path.join(OUT, sharded, "shards"), os.path.join(OUT, tag, "shards"))
        p = max(sorted(glob.glob(os.path.join(OUT, tag, "shards", "rows_*.csv"))), key=lambda f: sum(1 for _ in open(f)))
        rs = list(csv.DictReader(open(p)))
        if fault == "missing":
            rs = rs[1:]
        else:
            x = dict(rs[0]); x["consistency"] = "True" if x["consistency"] != "True" else "False"; rs.append(x)
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
        r = merge(tag, a)
        refused = r.returncode == 1 and "MERGE REFUSED" in r.stdout and not glob.glob(os.path.join(OUT, tag, "rows_*.csv"))
        check(refused, f"planted {fault} row: merge refuses and writes nothing")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
