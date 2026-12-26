"""EXPLORATORY (authors, 26 December 2026; after the outside review; not in the analysis plan). CPU only, no model.

  unknown  "Always unknown" agent: answers "unknown" to every question and probe, so its belief set before and after
           the input is the trivial one for the focal and the control person; postulates by postulates.check_basic, as for
           every system. Cases regenerated exactly as llm/run_llm.py (gen_cases, per class 6, 8 persons, p_told 0.6, 20
           inert notes; PYTHONHASHSEED=0 is set by determinism.py), test seeds 1000-1004 (Qwen3-14B 1000-1001).
      python llm/explo_baselines.py unknown --final results_llm/final_e2_qwen3-8b ... --out results_llm/explo_baselines/unknown
  joint    from the final rows: "consistent and successful" (answers after the input consistent and entailing the input)
           per system and model, and each postulate among eligible cases: success and vacuity among cases whose answers
           after the input are consistent; inclusion among cases whose answers before the input are consistent (needs the
           reread files, --reread; the rows do not carry pre-input consistency).
      python llm/explo_baselines.py joint --final results_llm/final_e2_* --unknown results_llm/explo_baselines/unknown \
          [--reread results_llm/main/reread_e2 results_llm/main_kwv2/reread_e2] --out results_llm/explo_baselines/joint
Every output starts with "EXPLORATORY (not in the analysis plan)"; outputs are never overwritten. Intervals: 95% percentile
bootstrap over world seeds, 2,000 resamples, seed 20261226.
"""
import argparse, csv, glob, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import determinism  # noqa: F401  (re-executes with PYTHONHASHSEED=0, as every entry point)
import postulates as P
from logic import Belief, Formula, VALID
from world import gen_cases
import table6 as T6

HEADER = "EXPLORATORY (not in the analysis plan)"
UNK = "Always unknown"
POST = T6.POSTULATES
PNAME = {"success": "success", "consistency": "consistency", "inclusion": "inclusion", "vacuity": "vacuity",
         "relevance": "non-interference"}
ORDER = ["FullContext", "AppendRAG", "Mem0-style", "KernelWrite (model decides the writes)",
         "KernelWrite with exact writes (upper bound)", UNK]
SEED = 20261226
FIELDS = ["model", "embedder", "system", "seed", "case", "cls", "success", "consistency", "inclusion", "vacuity", "relevance",
          "pre_consistent", "reader_variant"]


def out_dir(path, names):
    os.makedirs(path, exist_ok=True)
    ps = [os.path.join(path, n) for n in names]
    for p in ps:
        if os.path.exists(p):
            sys.exit(f"refused: {p} exists (never overwritten)")
    return ps


def flag(x):
    return T6.as_flag(x) if not isinstance(x, bool) and x is not None else x


def load_final(folders):
    rows = []
    for f in folders:
        for p in sorted(glob.glob(os.path.join(f, "rows_*.csv"))):
            for r in csv.DictReader(open(p, newline="")):
                if r["embedder"] == "bge-small":        # main block: all-MiniLM-L6-v2 and the encoder-free systems
                    continue
                for k in POST:
                    r[k] = flag(r[k])
                r["seed"], r["case"] = int(r["seed"]), int(r["case"])
                rows.append(r)
    return rows


def boot_rate(rs, stat, rng, n=2000):
    groups = {}
    for r in rs:
        groups.setdefault(r["seed"], []).append(r)
    return T6.boot(groups, stat, n, rng)


def cmd_unknown(a):
    rows = load_final(a.final)
    models = sorted({r["model"] for r in rows})
    seeds = {m: sorted({r["seed"] for r in rows if r["model"] == m}) for m in models}
    csvp, mdp = out_dir(a.out, ["rows_always_unknown.csv", "always_unknown_summary.md"])
    out = []
    for m in models:
        for seed in seeds[m]:
            for case in gen_cases(seed, 6, n_ent=8, p_told=0.6, n_inert=20):
                ents = [case["entity"], (case["entity"] + 1) % case["n_ent"]]
                K0 = Belief({ents[0]: VALID, ents[1]: VALID})
                K1 = Belief({ents[0]: VALID, ents[1]: VALID})
                r = P.check_basic(K0, K1, case["phi"])
                out.append(dict(model=m, embedder="none", system=UNK, seed=seed, case=case["id"], cls=case["cls"],
                                success=r["success"], consistency=r["consistency"], inclusion=r["inclusion"],
                                vacuity=r["vacuity"], relevance=r["relevance"], pre_consistent=r["pre_consistent"],
                                reader_variant="none (no reading)"))
    # the regenerated cases must be the final rows' cases (same seed, case index and input class)
    fin = {(r["model"], r["seed"], r["case"]): r["cls"] for r in rows if r["system"] == "FullContext"}
    mine = {(r["model"], r["seed"], r["case"]): r["cls"] for r in out}
    if fin != mine:
        sys.exit(f"stopped: regenerated cases differ from the final rows ({len(set(fin) ^ set(mine))} keys, "
                 f"{sum(fin.get(k) != v for k, v in mine.items())} classes)")
    with open(csvp, "w", newline="") as fh:
        fh.write(HEADER + "\n")
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    rng = random.Random(SEED)
    L = [HEADER, "", "# Always-unknown agent (exploratory)", "",
         "Answers \"unknown\" to every question and probe; no model, no memory. Same cases as the final rows (checked: "
         "seed, case index and input class equal). Postulates by postulates.check_basic.", "",
         "| Model | Cases | " + " | ".join(f"{PNAME[k]} % [95% seed CI]" for k in POST) + " |", "|---|---|" + "---|" * len(POST)]
    for m in models:
        rs = [r for r in out if r["model"] == m]
        cells = []
        for k in POST:
            v, cnt = T6.rate(rs, k)
            lo, hi = boot_rate(rs, lambda pool, k=k: T6.rate(pool, k)[0], rng)
            cells.append("" if v is None else f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]" + (f" (n={cnt})" if cnt != len(rs) else ""))
        L.append(f"| {m} | {len(rs)} | " + " | ".join(cells) + " |")
    L += ["", "By input class (all models' cases are the same per seed; Qwen3-8B shown, seeds 1000-1004):", "",
          "| Input class | Cases | " + " | ".join(PNAME[k] for k in POST) + " |", "|---|---|" + "---|" * len(POST)]
    ref = "qwen3-8b" if "qwen3-8b" in models else models[0]
    for c in ["consistent", "redundant", "direct", "indirect", "mixed", "joint", "retract"]:
        rs = [r for r in out if r["model"] == ref and r["cls"] == c]
        cells = []
        for k in POST:
            v, cnt = T6.rate(rs, k)
            cells.append("" if v is None else f"{100 * v:.1f}" + (f" ({cnt})" if cnt != len(rs) else ""))
        L.append(f"| {c} | {len(rs)} | " + " | ".join(cells) + " |")
    open(mdp, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"written {csvp} and {mdp}")


def load_unknown(folder):
    p = os.path.join(folder, "rows_always_unknown.csv")
    with open(p, newline="") as fh:
        first = fh.readline()
        if not first.startswith("EXPLORATORY"):
            sys.exit(f"stopped: {p} is not the exploratory file")
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in POST + ["pre_consistent"]:
            r[k] = flag(r[k])
        r["seed"], r["case"] = int(r["seed"]), int(r["case"])
    return rows


def pre_consistency(reread_dirs):
    """(model, system, seed, case) -> answers before the input consistent, rebuilt from the reread files with the
    frozen reader e2, as llm/reread.py rows does."""
    import reread as RR
    cases, reads, _ = RR.load_reread(RR.expand(reread_dirs, "reread_*.jsonl"))
    out = {}
    for key, c in cases.items():
        if key[1] == "bge-small":
            continue
        K0, _ = RR.beliefs(reads[key], c, lambda r: r["results"]["e2"]["answer"])
        out[(key[0], key[2], key[3], key[4])] = K0.consistent()
    return out


def cmd_joint(a):
    rows = load_final(a.final) + (load_unknown(a.unknown) if a.unknown else [])
    pre = pre_consistency(a.reread) if a.reread else None
    mdp, csvp = out_dir(a.out, ["joint_summary.md", "joint_summary.csv"])
    rng = random.Random(SEED)
    models = [m for m in ["qwen3-8b", "llama3.1-8b", "mistral-7b", "phi4-mini", "qwen3-14b"] if any(r["model"] == m for r in rows)]
    L = [HEADER, "", "# Joint metric and postulates among eligible cases (exploratory)", "",
         "- Consistent and successful: answers after the input are consistent and entail the input (higher is better).",
         "- Success violation among consistent-after cases: answers after the input consistent but not entailing the input.",
         "- Vacuity violation among consistent-after cases where the answers before the input plus the input are consistent.",
         "- Inclusion violation among cases whose answers before the input are consistent" +
         ("." if pre else ": not computed (needs the reread files, --reread)."),
         "- Rates in %, [95% seed CI], (n eligible cases).", ""]
    recs = []
    head = ["Consistent and successful %", "Success violation given consistent after", "Vacuity violation given consistent after"] + \
           (["Inclusion violation given consistent before"] if pre else [])
    for m in models:
        L += [f"## {m}", "", "| System | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
        for s in ORDER:
            rs = [r for r in rows if r["model"] == m and r["system"] == s]
            if not rs:
                continue
            for r in rs:
                if pre is not None and s != UNK:
                    k = (m, s, r["seed"], r["case"])
                    if k not in pre:
                        sys.exit(f"stopped: no reread case for {k}")
                    r["pre_consistent"] = pre[k]
            metrics = [
                ("consistent and successful", rs, lambda r: (r["consistency"] is False) and (r["success"] is False)),
                ("success | consistent after", [r for r in rs if r["consistency"] is False], lambda r: r["success"] is True),
                ("vacuity | consistent after", [r for r in rs if r["consistency"] is False and r["vacuity"] is not None],
                 lambda r: r["vacuity"] is True)]
            if pre:
                metrics.append(("inclusion | consistent before", [r for r in rs if r.get("pre_consistent") is True],
                                lambda r: r["inclusion"] is True))
            cells = []
            for name, pool, f in metrics:
                if not pool:
                    cells.append("(n=0)")
                    recs.append(dict(model=m, system=s, metric=name, value="", n=0, seed_ci=""))
                    continue
                stat = lambda p, f=f: (sum(f(r) for r in p) / len(p)) if p else None
                v = stat(pool)
                lo, hi = boot_rate(pool, stat, rng)
                cells.append(f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] (n={len(pool)})")
                recs.append(dict(model=m, system=s, metric=name, value=v, n=len(pool), seed_ci=f"{lo}..{hi}"))
            L.append(f"| {s} | " + " | ".join(cells) + " |")
        L.append("")
    open(mdp, "w").write("\n".join(L) + "\n")
    with open(csvp, "w", newline="") as fh:
        fh.write(HEADER + "\n")
        w = csv.DictWriter(fh, fieldnames=["model", "system", "metric", "value", "n", "seed_ci"])
        w.writeheader()
        w.writerows(recs)
    print("\n".join(L))
    print(f"written {mdp} and {csvp}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("unknown"); p.add_argument("--final", nargs="+", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("joint"); p.add_argument("--final", nargs="+", required=True); p.add_argument("--unknown", default=None)
    p.add_argument("--reread", nargs="+", default=None); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"unknown": cmd_unknown, "joint": cmd_joint}[a.cmd](a)


if __name__ == "__main__":
    main()
