"""Re-read saved read contexts with any reader variant, and rebuild the result rows exactly as run_llm.py builds them.

Writing and reading are decoupled (PM decision, 23 December 2026): run_llm.py --save-contexts saves every read
context (memory block exactly as shown, question, options, the exact reasoner's answer, the inline answers); this
tool reads those contexts again with a reader variant of llm_backend.REREAD_VARIANTS and rebuilds the rows.
It also reads the logs of the second reader diagnosis (llm/diag_reader_variants.py), which hold the same fields.

Step 1, read (GPU for real models):
    python llm/reread.py read --contexts <files or folders> --model qwen3-8b --variants a,b2,... --out <folder>
        [--seeds 2000,2001] [--systems "FullContext,KernelWrite with exact writes (upper bound)"] [--label x]
  writes <out>/reread_<model>[_<label>].jsonl: one line per read context with the exact answer, the inline answer
  and, per variant, what llm_backend.read_variant returns (answer, scores, letter mass, position-check answers).
  The reading model must be the model that wrote the contexts (--allow-other-model to override).
Step 2, rows (CPU):
    python llm/reread.py rows --reread <reread files or folders> --variant a --out <folder>
        [--inline-rows <folder with the inline rows_*.csv>]
  writes <out>/rows_<model>_<enc>_seed<seed>.csv with run_llm.py's columns plus reader_variant. The answer-level
  columns (success ... relevance, answers, unparsed, read_mode, norm_*, answers_differ_norm) come from the variant's
  answers, built exactly as run_llm.py builds them; the other columns (decisions, malformed decisions, calls, seconds)
  are copied from the inline rows when given. Rereading with the current reader (variant a) reproduces the inline rows
  (llm/test_reread.py). Prints how many inline answers variant a reproduces.
Existing outputs are never overwritten. Context files: a later attempt of the same (system, seed, case) replaces an
earlier one (resumed runs), and a case whose number of saved reads differs from its "reads" count stops the tool.
"""
import argparse, csv, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from logic import ATTRS, Belief, Formula, VALID, lit_mask
from world import surf
import postulates as P
import llm_backend as L

RUN_FIELDS = ["model", "embedder", "system", "seed", "case", "cls", "success", "consistency", "inclusion", "vacuity",
              "relevance", "answers", "unparsed", "decisions", "bad_json", "llm_calls", "llm_seconds",
              "read_mode", "norm_success", "norm_consistency", "norm_inclusion", "norm_vacuity", "norm_relevance",
              "answers_differ_norm"]
FIELDS = RUN_FIELDS + ["reader_variant"]
TO_V = {(a, surf(v)): v for a in ATTRS for v in ATTRS[a]}
READ_MODE = {"summed": "score", "letter": "letter", "letter_avg": "letter_avg"}


def expand(paths, pattern):
    out = []
    for p in paths:
        out += sorted(glob.glob(os.path.join(p, "**", pattern), recursive=True)) if os.path.isdir(p) else [p]
    return out


def keep_embedder(key, embedder, shared=True):
    """--embedder E keeps the cases written under encoder label E and, unless --no-shared, the encoder-free systems
    (label "none"), so a run folder that also holds another encoder's runs (bge-small in results_llm/main) gives one
    encoder block. --no-shared keeps label E only (the bge-small block, added next to the main block)."""
    return embedder is None or key[1] == embedder or (shared and key[1] == "none")


def load_contexts(paths, seeds=None, systems=None):
    """cases[key], reads[key] with key = (model, embedder, system, seed, case); every read has memory, question,
    options, exact, inline (the inline answer) and inline_norm."""
    cases, reads = {}, {}
    for path in paths:
        model, enc, mem, key = None, "none", {}, None
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            k = r["kind"]
            if k == "run":
                model, enc = r["model"], r.get("embedder", "none")
            elif k == "memory":
                mem[r["id"]] = r["text"]
            elif k == "case":
                key = (r.get("model", model), r.get("embedder", enc), r["system"], int(r["seed"]), int(r["case"]))
                cases[key], reads[key] = r, []
            elif k in ("question", "probe"):
                if (seeds and int(r["seed"]) not in seeds) or (systems and r["system"] not in systems):
                    continue
                rk = (r.get("model", model), r.get("embedder", enc), r["system"], int(r["seed"]), int(r["case"]))
                if rk != key:
                    raise ValueError(f"{path}: read without its case line: {rk}")
                memory = r["memory"] if "memory" in r else mem[r["memory_id"]]
                if "variants" in r:          # second reader diagnosis log
                    inline, inline_n = r["variants"]["a"]["answer"], r["variants"]["a"].get("answer_norm")
                else:
                    inline, inline_n = r.get("answer"), r.get("answer_norm")
                reads[key].append(dict(kind=k, stage=r["stage"], person=r["person"], role=r["role"], attribute=r["attribute"],
                                       value=r.get("value"), negated=r.get("negated"), question=r["question"], memory=memory,
                                       options=r["options"], exact=r["exact"], inline=inline, inline_norm=inline_n))
    keep = {k: c for k, c in cases.items() if (not seeds or k[3] in seeds) and (not systems or k[2] in systems)}
    for k, c in keep.items():
        if "reads" in c and len(reads[k]) != c["reads"]:
            raise ValueError(f"case {k}: {len(reads[k])} saved reads, expected {c['reads']}")
    return keep, {k: reads[k] for k in keep}


def prompt_of(r):
    return L.READ_PROMPT.format(mem=r["memory"], q=r["question"], opts=", ".join(r["options"]))


def cmd_read(a):
    variants = [v.strip() for v in a.variants.split(",")]
    for v in variants:
        if v not in L.REREAD_VARIANTS and v not in L.EXTRA_READ_VARIANTS:
            sys.exit(f"unknown variant {v!r}; choose from {list(L.REREAD_VARIANTS) + list(L.EXTRA_READ_VARIANTS)}")
    seeds = {int(x) for x in a.seeds.split(",")} if a.seeds else None
    systems = {x.strip() for x in a.systems.split(",")} if a.systems else None
    if seeds and any(s < 2000 or 1000 <= s <= 1004 for s in seeds) and not a.test_seeds_ok:
        sys.exit("refused: rereading test seeds needs --test-seeds-ok (main runs, after the reader is frozen)")
    cases, reads = load_contexts(expand(a.contexts, "*.jsonl"), seeds, systems)
    if a.embedder:
        cases = {k: c for k, c in cases.items() if keep_embedder(k, a.embedder, not a.no_shared)}
        reads = {k: reads[k] for k in cases}
    if a.max_cases:                  # smoke checks: only the first N (system, seed, case) groups in sorted order
        keep = sorted(cases)[:a.max_cases]
        cases, reads = {k: cases[k] for k in keep}, {k: reads[k] for k in keep}
    if not cases:
        sys.exit("no read contexts found")
    if not a.allow_other_model:      # a folder may hold several models' contexts: keep the reading model's
        cases = {k: c for k, c in cases.items() if k[0] == a.model}
        reads = {k: reads[k] for k in cases}
        if not cases:
            sys.exit(f"refused: no contexts written by {a.model} here (use --allow-other-model to read another model's)")
    if not a.test_seeds_ok and any(1000 <= k[3] <= 1004 for k in cases):
        sys.exit("refused: the contexts include test seeds; use --test-seeds-ok (main runs, after the reader is frozen)")
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"reread_{a.model}{'_' + a.label if a.label else ''}.jsonl")
    if os.path.exists(out):
        sys.exit(f"refused: {out} exists (never overwritten)")
    llm = L.MockModel() if a.model == "mock" else L.HFModel(a.model)
    from run_llm import git_provenance, versions
    n = 0
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(kind="run", model=a.model, model_id=llm.name, model_revision=llm.revision, variants=variants,
                                 variant_descriptions={v: (L.REREAD_VARIANTS.get(v) or L.EXTRA_READ_VARIANTS[v])[0] for v in variants},
                                 extra_variants_sha256=L.extra_variants_hash(),
                                 recency_instruction=L.RECENCY_INSTRUCTION if any(v in L.EXTRA_READ_VARIANTS for v in variants) else None,
                                 reread_variants_sha256=L.reread_variants_hash(), read_prompt_sha256=L.prompt_hash(),
                                 contexts=a.contexts, seeds=sorted(seeds) if seeds else None, systems=sorted(systems) if systems else None,
                                 versions=versions(), slurm_job_id=os.environ.get("SLURM_JOB_ID"), **git_provenance())) + "\n")
        for key in sorted(cases):
            c = cases[key]
            fh.write(json.dumps(dict(kind="case", model=key[0], embedder=key[1], system=key[2], seed=key[3], case=key[4],
                                     cls=c.get("cls"), phi=c["phi"], focal=c["focal"], control=c["control"],
                                     reads=len(reads[key]))) + "\n")
            for i, r in enumerate(reads[key]):
                llm.context = dict(model=key[0], embedder=key[1], system=key[2], seed=key[3], case=key[4])
                p = prompt_of(r)
                res = {v: L.read_variant(llm, p, r["options"], v, kind=r["kind"]) for v in variants}
                llm.pop()
                rec = {k_: r[k_] for k_ in r if k_ != "memory"}
                rec.update(kind=r["kind"], read_kind=r["kind"], model=key[0], embedder=key[1], system=key[2], seed=key[3],
                           case=key[4], index=i, n_notes=0 if r["memory"] == "(none)" else len(r["memory"].splitlines()), results=res)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
            fh.flush()
            print(f"{key[2]} seed {key[3]} case {key[4]}: {len(reads[key])} reads", flush=True)
        fh.write(json.dumps(dict(kind="end", reads=n)) + "\n")
    print(f"written {out} ({n} reads)")


def load_reread(paths):
    """A (model, encoder, system, seed, case) found in two different reread files stops the tool: the files to
    combine must not overlap (KernelWrite v2: read the main contexts without KernelWrite (model decides the writes)
    and the v2 rerun's contexts with it only, by --systems)."""
    cases, reads, variants, origin = {}, {}, set(), {}
    for path in paths:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["kind"] == "run":
                variants |= set(r["variants"])
            elif r["kind"] == "case":
                key = (r["model"], r["embedder"], r["system"], int(r["seed"]), int(r["case"]))
                if key in origin and origin[key] != path:
                    sys.exit(f"refused: {key} is in two reread files ({origin[key]} and {path}); read each system from "
                             f"one run only (--systems)")
                origin[key] = path
                cases[key], reads[key] = r, []
            elif r["kind"] in ("question", "probe"):
                reads[(r["model"], r["embedder"], r["system"], int(r["seed"]), int(r["case"]))].append(r)
    return cases, reads, variants


def beliefs(rs, case, answer):
    """(belief before, belief after) from the answers, as LLMReaderMixin.readout_llm builds them."""
    out = {}
    for stage in ("before", "after"):
        b = Belief({case["focal"]: VALID, case["control"]: VALID})
        for r in rs:
            if r["stage"] != stage:
                continue
            ans = answer(r)
            if r["kind"] == "question":
                if ans is not None and ans != "unknown":
                    b.m[r["person"]] = b.get(r["person"]) & lit_mask(r["attribute"], TO_V[(r["attribute"], ans)])
            elif ans in ("yes", "no"):
                b.m[r["person"]] = b.get(r["person"]) & lit_mask(r["attribute"], r["value"], ans == "no")
        out[stage] = b
    return out["before"], out["after"]


def cmd_rows(a):
    v = a.variant
    if v not in L.REREAD_VARIANTS and v not in L.EXTRA_READ_VARIANTS:
        sys.exit(f"unknown variant {v!r}")
    relabel = {}
    for item in (a.system_label or []):      # exploratory: OLD=NEW renames a system in the written rows
        if "=" not in item:
            sys.exit(f"--system-label needs OLD=NEW, got {item!r}")
        old, new = item.split("=", 1)
        relabel[old] = new
    cases, reads, variants = load_reread(expand(a.reread, "reread_*.jsonl"))
    if a.embedder:
        cases = {k: c for k, c in cases.items() if keep_embedder(k, a.embedder, not a.no_shared)}
        reads = {k: reads[k] for k in cases}
    if a.model:
        cases = {k: c for k, c in cases.items() if k[0] == a.model}
        reads = {k: reads[k] for k in cases}
        if not cases:
            sys.exit(f"no reread cases of model {a.model}")
    per_sys = {}
    for k in cases:
        per_sys[(k[0], k[2])] = per_sys.get((k[0], k[2]), 0) + 1
    for (m, sysname), n in sorted(per_sys.items()):
        print(f"reread cases: {m} / {sysname}: {n}")
    if a.expect_cases:
        # with an encoder other than the main one only the encoder-dependent systems exist (bge-small runs)
        want = set(a.expect_systems.split(",")) if a.expect_systems else set(L.SYSTEMS)
        short = {k: n for k, n in per_sys.items() if n != a.expect_cases}
        if short or {k[1] for k in per_sys} != want:
            sys.exit(f"stopped: expected {a.expect_cases} cases for each of the {len(want)} systems; got {per_sys}")
    if v not in variants:
        sys.exit(f"variant {v} was not read in these files (read: {sorted(variants)})")
    reading = L.REREAD_VARIANTS[L.EXTRA_READ_VARIANTS[v][1] if v in L.EXTRA_READ_VARIANTS else v][3]
    inline = {}
    overridden = {}
    for folder in (a.inline_rows or []):   # merged rows of each run folder (not subfolders or shards); later folders win
        for p in sorted(glob.glob(os.path.join(folder, "rows_*.csv"))):
            for r in csv.DictReader(open(p)):
                key = (r["model"], r["embedder"], r["system"], int(r["seed"]), int(r["case"]))
                if key in inline:
                    overridden[r["system"]] = overridden.get(r["system"], 0) + 1
                inline[key] = r
    if overridden:
        print(f"inline rows replaced by a later folder, by system: {overridden}")
    os.makedirs(a.out, exist_ok=True)
    groups = {}
    for key in sorted(cases):
        groups.setdefault((key[0], key[1], key[3]), []).append(key)
    rep_same = rep_n = 0
    for (model, enc, seed), keys in sorted(groups.items()):
        path = os.path.join(a.out, f"rows_{model}_{enc}_seed{seed}.csv")
        if os.path.exists(path):
            sys.exit(f"refused: {path} exists (never overwritten)")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            for key in keys:
                c, rs = cases[key], reads[key]
                phi = Formula.conj([Formula.literal(*l) for l in c["phi"]])
                K0, K1 = beliefs(rs, c, lambda r: r["results"][v]["answer"])
                chk = P.check_basic(K0, K1, phi)
                row = {f: "" for f in FIELDS}
                row.update(model=model, embedder=enc, system=relabel.get(key[2], key[2]), seed=seed, case=key[4], cls=c.get("cls", ""))
                ir = inline.get(key)
                if ir:
                    for f in ("cls", "decisions", "bad_json", "llm_calls", "llm_seconds"):
                        row[f] = ir[f]
                row.update(success=chk["success"], consistency=chk["consistency"], inclusion=chk["inclusion"],
                           vacuity=chk["vacuity"], relevance=chk["relevance"], answers=len(rs), unparsed=0,
                           read_mode=READ_MODE[reading], reader_variant=v)
                if reading == "summed":
                    K0n, K1n = beliefs(rs, c, lambda r: r["results"][v]["answer_norm"])
                    cn = P.check_basic(K0n, K1n, phi)
                    row.update(norm_success=cn["success"], norm_consistency=cn["consistency"], norm_inclusion=cn["inclusion"],
                               norm_vacuity=cn["vacuity"], norm_relevance=cn["relevance"],
                               answers_differ_norm=sum(r["results"][v]["answer"] != r["results"][v]["answer_norm"] for r in rs))
                w.writerow(row)
                if v == "a":
                    rep_n += len(rs)
                    rep_same += sum(r["results"]["a"]["answer"] == r["inline"] for r in rs)
        print(f"written {path}")
    if v == "a":
        print(f"variant a (current reader) reproduces the inline answer in {rep_same} of {rep_n} reads")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("--contexts", nargs="+", required=True)
    r.add_argument("--model", required=True, choices=["mock"] + list(L.MODELS))
    r.add_argument("--variants", default=",".join(L.REREAD_VARIANTS))
    r.add_argument("--out", required=True)
    r.add_argument("--seeds", default=None)
    r.add_argument("--systems", default=None)
    r.add_argument("--embedder", default=None, help="only this encoder's cases and the encoder-free systems ('none')")
    r.add_argument("--no-shared", action="store_true", help="with --embedder: leave out the encoder-free systems")
    r.add_argument("--label", default=None)
    r.add_argument("--max-cases", type=int, default=0, help="smoke checks: reread only the first N system-cases")
    r.add_argument("--allow-other-model", action="store_true")
    r.add_argument("--test-seeds-ok", action="store_true")
    w = sub.add_parser("rows")
    w.add_argument("--reread", nargs="+", required=True)
    w.add_argument("--variant", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--model", default=None, help="only this model's cases (reread folders can hold several models)")
    w.add_argument("--embedder", default=None, help="only this encoder's cases and the encoder-free systems ('none')")
    w.add_argument("--no-shared", action="store_true", help="with --embedder: leave out the encoder-free systems")
    w.add_argument("--expect-systems", default=None, help="comma list of the systems --expect-cases requires (default: all five)")
    w.add_argument("--expect-cases", type=int, default=0,
                   help="stop unless every system has exactly this many (seed, case) rows (Qwen3-8B, Llama: 210)")
    w.add_argument("--inline-rows", nargs="+", default=None,
                   help="run folders with merged inline rows; for the same row a later folder wins (KernelWrite v2: "
                        "results_llm/main then results_llm/main_kwv2)")
    w.add_argument("--system-label", nargs="+", default=None,
                   help="EXPLORATORY: OLD=NEW renames a system in the written rows (e.g. FullContext=Full-context agent with recency instruction)")
    a = ap.parse_args()
    cmd_read(a) if a.cmd == "read" else cmd_rows(a)



if __name__ == "__main__":
    main()
