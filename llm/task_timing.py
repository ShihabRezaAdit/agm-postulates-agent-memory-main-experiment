"""Per-task timing record for parallel and array runs: measured seconds per call of the calls made in this task.

    python llm/task_timing.py snapshot --tag main --model qwen3-8b --shards 0,4 --of 8 --file <snap.json>
    ... run the shards ...
    python llm/task_timing.py report --tag main --model qwen3-8b --shards 0,4 --of 8 --file <snap.json> \
        --processes 2 --start <epoch s> --end <epoch s>

snapshot stores how many rows each calls and rows file of the task's shards already holds, so that report counts
only the calls made in this attempt (resumed attempts append to the same files). report writes
<out>/<tag>/timing/task_<model>_shards<...>of<N>_<job>_<time>.json and prints one line per call kind: calls, mean,
median and 90th percentile of seconds per call, plus the task's wall time and model calls per wall-clock second
for its GPU. Comparing these records between tasks with different numbers of processes per GPU (P) shows whether
P > 1 raises throughput.
"""
import argparse, csv, glob, json, os, socket, statistics as st, time
HERE = os.path.dirname(os.path.abspath(__file__))


ENCODERS = None      # encoder labels to count (None: all); set by --encoders


def files(outdir, model, shards, of, prefix):
    out = []
    for k in shards:
        for p in sorted(glob.glob(os.path.join(outdir, "shards", f"{prefix}_{model}_*_seed*.shard{k}of{of}.csv"))):
            enc = os.path.basename(p)[len(f"{prefix}_{model}_"):].rsplit("_seed", 1)[0]
            if ENCODERS is None or enc in ENCODERS:
                out.append(p)
    return out


def count(path):
    if not os.path.exists(path):
        return 0
    with open(path, newline="") as fh:
        return sum(1 for _ in csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["snapshot", "report"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_llm"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards", required=True, help="comma-separated shard indices of this task")
    ap.add_argument("--of", type=int, required=True, help="total number of shards")
    ap.add_argument("--file", required=True, help="snapshot file (outside the results folder)")
    ap.add_argument("--processes", type=int, default=0, help="processes on this task's GPU (P)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--encoders", default=None, help="comma-separated encoder labels of this run's files (e.g. minilm,none or "
                    "bge-small), so that another run of the same model in the same tag is not counted; default: all")
    a = ap.parse_args()
    global ENCODERS
    ENCODERS = set(a.encoders.split(",")) if a.encoders else None
    outdir = os.path.abspath(os.path.join(a.out, a.tag))
    shards = [int(x) for x in a.shards.split(",") if x != ""]
    if a.mode == "snapshot":
        snap = {p: count(p) for p in files(outdir, a.model, shards, a.of, "calls") + files(outdir, a.model, shards, a.of, "rows")}
        json.dump(snap, open(a.file, "w"), indent=1)
        return
    snap = json.load(open(a.file)) if os.path.exists(a.file) else {}
    secs, rows_new = {}, 0
    for p in files(outdir, a.model, shards, a.of, "calls"):
        with open(p, newline="") as fh:
            for i, r in enumerate(csv.DictReader(fh)):
                if i >= snap.get(p, 0):
                    secs.setdefault(r["kind"], []).append(float(r["seconds"]))
    for p in files(outdir, a.model, shards, a.of, "rows"):
        rows_new += max(0, count(p) - snap.get(p, 0))
    wall = a.end - a.start if a.end > a.start else None
    kinds = {}
    for k, v in sorted(secs.items()):
        v.sort()
        kinds[k] = dict(calls=len(v), mean_s=st.mean(v), median_s=st.median(v), p90_s=v[int(0.9 * (len(v) - 1))], total_s=sum(v))
    n_calls = sum(len(v) for v in secs.values())
    rec = dict(tag=a.tag, model=a.model, shards=shards, of=a.of, processes_per_gpu=a.processes, host=socket.gethostname(),
               slurm_job_id=os.environ.get("SLURM_JOB_ID"), array_job_id=os.environ.get("SLURM_ARRAY_JOB_ID"),
               array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
               wall_seconds=wall, rows_written=rows_new, calls=n_calls,
               calls_per_wall_second=(n_calls / wall) if wall else None, by_kind=kinds,
               written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    tdir = os.path.join(outdir, "timing")
    os.makedirs(tdir, exist_ok=True)
    name = f"task_{a.model}_shards{'-'.join(map(str, shards))}of{a.of}_job{rec['slurm_job_id'] or 'local'}_{time.strftime('%Y%m%dT%H%M%S')}_pid{os.getpid()}.json"
    json.dump(rec, open(os.path.join(tdir, name), "w"), indent=1)
    w = "" if wall is None else f", wall {wall / 3600:.2f} h, {rec['calls_per_wall_second']:.3f} calls per wall second on this GPU"
    print(f"timing {a.model} shards {shards} of {a.of}, P={a.processes}: rows written {rows_new}, calls {n_calls}{w}")
    for k, v in kinds.items():
        print(f"  {k}: calls {v['calls']}, mean s/call {v['mean_s']:.3f}, median {v['median_s']:.3f}, p90 {v['p90_s']:.3f}")
    print(f"  record: {os.path.join(tdir, name)}")


if __name__ == "__main__":
    main()
