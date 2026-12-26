"""EXPLORATORY (authors, 26 December 2026; not in the analysis plan). KernelWrite's stored note counts per read, from its
saved read contexts, for the control "Random deletion matched to KernelWrite" (llm_backend.LLMRandomDelete).

For every saved read (question or probe) of "KernelWrite (model decides the writes)" of one model, the memory block shown
is every stored note about the person asked about, one line "[t=...] text" per note ("(none)" when empty). The count of
such lines is recorded per (model, seed, case, person, stage); every read of the same person and stage must show the same
count (otherwise the script stops). A (seed, case) whose case line appears twice stops the script (v1 and v2 contexts
mixed, or a duplicated shard).

  python llm/explo_kw_sizes.py --contexts results_llm/main_kwv2/shards --model qwen3-8b --expect-cases 210 \
      --out results_llm/explo_controls/kw_sizes_qwen3-8b.json
"""
import argparse, glob, json, os, re, sys

KM = "KernelWrite (model decides the writes)"
LINE = re.compile(r"^\[t=[0-9.]+\] ", re.M)


def expand(paths):
    out = []
    for p in paths:
        out += sorted(glob.glob(os.path.join(p, "**", "contexts_*.jsonl"), recursive=True)) if os.path.isdir(p) else [p]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--expect-cases", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refused: {a.out} exists (never overwritten)")
    files = expand(a.contexts)
    mems, sizes, cases, nreads = {}, {}, {}, 0
    for path in files:
        cur = None
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            k = r.get("kind")
            if k == "run":
                cur = r.get("model")
            elif k == "memory":
                mems[r["id"]] = r["text"]
            elif k == "case":
                if r.get("model") != a.model or r.get("system") != KM:
                    continue
                key = (int(r["seed"]), int(r["case"]))
                if key in cases:
                    sys.exit(f"stopped: case {key} of {a.model} appears twice ({cases[key]} and {path})")
                cases[key] = path
            elif k in ("question", "probe"):
                if cur != a.model or r.get("system") != KM:
                    continue
                text = mems.get(r["memory_id"])
                if text is None:
                    sys.exit(f"stopped: {path}: memory {r['memory_id']} not found")
                n = 0 if text.strip() == "(none)" else len(LINE.findall(text))
                sk = f"{a.model}|{int(r['seed'])}|{int(r['case'])}|{int(r['person'])}|{r['stage']}"
                if sizes.setdefault(sk, n) != n:
                    sys.exit(f"stopped: {sk}: reads of the same person and stage show {sizes[sk]} and {n} notes")
                nreads += 1
    if not cases:
        sys.exit(f"stopped: no {KM} contexts of {a.model} in {files}")
    if a.expect_cases and len(cases) != a.expect_cases:
        sys.exit(f"stopped: {len(cases)} cases of {a.model}, expected {a.expect_cases}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(note="EXPLORATORY (not in the analysis plan): KernelWrite (model decides the writes) note counts per read",
                   model=a.model, cases=len(cases), reads=nreads, files=sorted(set(cases.values())), sizes=sizes),
              open(a.out, "w"), indent=0)
    vals = list(sizes.values())
    print(f"EXPLORATORY: {a.model}: {len(cases)} cases, {nreads} reads, {len(sizes)} (person, stage) counts; "
          f"notes per read min {min(vals)}, mean {sum(vals) / len(vals):.2f}, max {max(vals)}; written {a.out}")


if __name__ == "__main__":
    main()
