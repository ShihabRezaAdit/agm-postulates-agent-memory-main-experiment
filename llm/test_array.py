"""Job-array logic with the mock model on debugging seeds (2000 and above); runs the array tasks one after another.

    python llm/test_array.py [--tasks 4] [--p 2] [--seeds 3] [--per-class 6] [--embedder tfidf]

Checks, against a single-process run of the same cases (results_llm/arraytest_<time>_single):
 1. task t of TASKS runs exactly the shards t, t+TASKS, ... (N = TASKS x P), on one GPU, without merging;
 2. a merge before the last task has finished refuses and writes nothing;
 3. an interrupted task (its last case removed from one shard file, as if the job had been killed between cases)
    resumes on resubmission and writes exactly the missing rows; a finished task writes 0 rows when resubmitted;
 4. after all tasks, the merge succeeds and the merged rows equal the single run (all fields except llm_seconds);
 5. every task attempt leaves a timing record with its measured seconds per call.
Exit 0 only if every check passes.
"""
import argparse, csv, glob, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "results_llm")


def rows(d, pat="rows_*.csv", drop=("llm_seconds",)):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, pat))):
        with open(p, newline="") as fh:
            out[os.path.basename(p)] = [{k: v for k, v in r.items() if k not in drop} for r in csv.DictReader(fh)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=4)
    ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--seed-start", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--embedder", default="tfidf")
    a = ap.parse_args()
    assert a.seed_start >= 2000
    stamp = time.strftime("%Y%m%dT%H%M%S")
    single, tag = f"arraytest_{stamp}_single", f"arraytest_{stamp}_array"
    N = a.tasks * a.p
    ok = True

    def check(c, m):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + m); ok = ok and c

    common = ["--seed-start", str(a.seed_start), "--seeds", str(a.seeds), "--per-class", str(a.per_class)]
    r = subprocess.run([sys.executable, "llm/run_llm.py", "--model", "mock", "--embedder", a.embedder, "--tag", single] + common,
                       cwd=ROOT, capture_output=True, text=True)
    print("single:", r.stdout.strip().splitlines()[-1])

    def task(t):
        env = dict(os.environ, MODEL="mock", EMBEDDER=a.embedder, MODE="debug", SEED_START=str(a.seed_start), SEEDS=str(a.seeds),
                   PER_CLASS=str(a.per_class), TAG=tag, TASKS=str(a.tasks), P=str(a.p), G="1", MERGE="0",
                   SLURM_ARRAY_JOB_ID="test", SLURM_ARRAY_TASK_ID=str(t))
        env.pop("CUDA_VISIBLE_DEVICES", None)
        r = subprocess.run(["bash", "slurm/launch_parallel.sh"], cwd=ROOT, env=env, capture_output=True, text=True)
        line = [l for l in r.stdout.splitlines() if l.startswith("timing ")]
        written = int(line[0].split("rows written ")[1].split(",")[0]) if line else -1
        return r, written

    def merge():
        return subprocess.run([sys.executable, "llm/merge_shards.py", "--tag", tag, "--model", "mock", "--embedder", a.embedder] + common,
                              cwd=ROOT, capture_output=True, text=True)

    shard_of = lambda p: int(p.rsplit(".shard", 1)[1].split("of")[0])
    for t in range(a.tasks):
        before = set(glob.glob(os.path.join(OUT, tag, "shards", "rows_*.csv")))
        r, w = task(t)
        new = set(glob.glob(os.path.join(OUT, tag, "shards", "rows_*.csv"))) - before
        got = sorted({shard_of(p) for p in new})
        check(r.returncode == 0 and got == list(range(t, N, a.tasks)) and "no merge in this task" in r.stdout,
              f"task {t}: shards {got} of {N} (expected {list(range(t, N, a.tasks))}), {w} rows, no merge")
        if t == a.tasks - 2:
            m = merge()
            check(m.returncode == 1 and "MERGE REFUSED" in m.stdout and not glob.glob(os.path.join(OUT, tag, "rows_*.csv")),
                  "merge before the last task refuses and writes nothing")
    # interrupt task 1: remove the last case of its largest shard file (rows and calls), as if killed between cases
    target = max(glob.glob(os.path.join(OUT, tag, "shards", f"rows_mock_*_seed*.shard1of{N}.csv")), key=lambda f: sum(1 for _ in open(f)))
    rs = list(csv.DictReader(open(target)))
    last = rs[-1]["case"]
    keep = [x for x in rs if x["case"] != last]
    removed = len(rs) - len(keep)
    with open(target, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rs[0])); w.writeheader(); w.writerows(keep)
    cpath = target.replace(os.sep + "rows_", os.sep + "calls_")
    cs = list(csv.DictReader(open(cpath)))
    with open(cpath, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cs[0])); w.writeheader(); w.writerows([x for x in cs if x["case"] != last])
    r, w1 = task(1)
    check(r.returncode == 0 and w1 == removed, f"resubmitted interrupted task 1 writes exactly the {removed} missing rows (wrote {w1})")
    r, w2 = task(2)
    check(r.returncode == 0 and w2 == 0, f"resubmitted finished task 2 writes 0 rows (wrote {w2})")
    m = merge()
    check(m.returncode == 0 and "MERGE OK" in m.stdout, "merge after all tasks succeeds")
    S, M = rows(os.path.join(OUT, single)), rows(os.path.join(OUT, tag))
    check(S == M and len(S) > 0, f"merged rows identical to the single run ({sum(len(v) for v in S.values())} rows)")
    recs = [json.load(open(p)) for p in glob.glob(os.path.join(OUT, tag, "timing", "*.json"))]
    check(len(recs) == a.tasks + 2 and all(x["by_kind"] or x["rows_written"] == 0 for x in recs),
          f"{len(recs)} timing records (one per task attempt: {a.tasks} + 2 resubmissions)")
    first = [x for x in recs if x["rows_written"] > 0][0]
    print("example timing record:", json.dumps({k: first[k] for k in ("shards", "of", "processes_per_gpu", "rows_written", "calls")}),
          {k: round(v["mean_s"], 6) for k, v in first["by_kind"].items()})
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
