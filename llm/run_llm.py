"""Real-model runs: basic postulates with an open language model as write decider and reader.

Usage (debugging, the default mode, seeds 2000 and above only):
    python llm/run_llm.py --model mock --embedder minilm --seed-start 2000 --seeds 1 --per-class 1 --tag test
Test runs (seeds 1000-1004; Qwen3-14B uses seeds 1000-1001):
    python llm/run_llm.py --mode test --model qwen3-8b --embedder minilm --seed-start 1000 --seeds 5 --tag main

One result file per (model, encoder label, seed) shard: <out>/<tag>/rows_<model>_<enc>_seed<seed>.csv, with a
per-call timing file calls_<...>.csv next to it. Systems that do not use the encoder (FullContext and both
KernelWrite rows) are written under the encoder label "none" and are therefore run once per model and reused for
every encoder. Existing rows are never overwritten: a rerun skips every (system, case) already written (resume).
Every invocation writes a provenance record provenance_<model>_<enc>_<start time>[_shard<i>of<N>]_pid<pid>.json.

Parallel runs (slurm/launch_parallel.sh): --shard i/N keeps only the cases whose position in the ordered list of
(seed, case index) pairs is i modulo N, so N processes cover disjoint shards. Each process writes its own files
<out>/<tag>/shards/rows_<model>_<enc>_seed<seed>.shard<i>of<N>.csv (and calls_...), and llm/merge_shards.py joins
them into the usual rows_<model>_<enc>_seed<seed>.csv after checking completeness by unique keys. Case generation
does not depend on the shard, so a sharded run gives the same rows as a single-process run (llm/test_sharding.py).
Resume checks every existing rows file of the same (model, encoder label, seed), merged or sharded, so a case is
never run twice, even when the number of shards changes between attempts.
"""
import argparse, csv, datetime, glob, hashlib, json, os, platform, re, socket, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import determinism  # noqa: F401  (fixes PYTHONHASHSEED so that generated cases are identical across processes)
from world import gen_cases
from retrieval import make_emb, clear_cache
import postulates as P
import llm_backend as L

TEST_SEEDS = set(range(1000, 1005))
EXACT = L.MockModel()          # the exact reasoner's answer on each saved read context (the context's correct answer)
FIELDS = ["model", "embedder", "system", "seed", "case", "cls", "success", "consistency", "inclusion", "vacuity",
          "relevance", "answers", "unparsed", "decisions", "bad_json", "llm_calls", "llm_seconds",
          # reading rule, and the robustness reading by length-normalised option score (score mode only)
          "read_mode", "norm_success", "norm_consistency", "norm_inclusion", "norm_vacuity", "norm_relevance",
          "answers_differ_norm"]
CALL_FIELDS = ["model", "embedder", "system", "seed", "case", "kind", "seconds", "prompt_tokens", "new_tokens"]


class STEmb:
    """Sentence-transformers encoder with the interface of retrieval.py, at a pinned revision."""
    def __init__(self, key):
        from sentence_transformers import SentenceTransformer
        name, rev = L.EMBEDDERS[key]
        self.name, self.cache = key, {}
        self.m = SentenceTransformer(name, revision=rev)

    def embed(self, s):
        if s not in self.cache:
            self.cache[s] = self.m.encode(s, normalize_embeddings=True)
        return self.cache[s]

    @staticmethod
    def sim(q, d):
        return float(q @ d)


def check_seeds(mode, model, seeds):
    if mode == "debug":
        bad = sorted(set(seeds) & TEST_SEEDS) or sorted(s for s in seeds if s < 2000)
        if bad:
            sys.exit(f"refused: debug mode runs only on seeds 2000 and above (got {bad}); test seeds 1000-1004 stay untouched")
    else:
        allowed = {1000, 1001} if model == "qwen3-14b" else TEST_SEEDS
        if not set(seeds) <= allowed:
            sys.exit(f"refused: test mode for {model} allows seeds {sorted(allowed)} only (got {sorted(seeds)})")


def versions():
    out = {"python": platform.python_version()}
    for m in ("numpy", "torch", "transformers", "sentence_transformers", "accelerate"):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = None
    return out


def git_commit():
    """Commit of the code: GIT_COMMIT from the environment (recorded on the login node at submission, because git is
    not available inside the jobs), else git itself, else None."""
    env = os.environ.get("GIT_COMMIT", "").strip()
    if env:
        return env
    try:
        return subprocess.check_output(["git", "-C", HERE, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def git_provenance():
    """Commit, where it came from, and the number of changed or untracked files at submission (GIT_DIRTY, from
    `git status --porcelain | wc -l` on the login node; None when not given)."""
    src = "environment (login node)" if os.environ.get("GIT_COMMIT", "").strip() else "git in the job"
    c = git_commit()
    dirty = os.environ.get("GIT_DIRTY", "").strip()
    return dict(git_commit=c, git_commit_source=src if c else "not available",
                git_dirty_files=int(dirty) if dirty.isdigit() else None)


def file_hash(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


def done_keys(paths):
    """(system, case) keys already written in any of the files. Other processes of a parallel run may be writing to
    some of these files at this moment, so a file whose header is not complete yet and a last line that is still
    being written are ignored instead of stopping the run (they belong to other shards in any case)."""
    keys = set()
    for path in paths:
        if os.path.exists(path):
            with open(path, newline="") as fh:
                rd = csv.DictReader(fh)
                if not rd.fieldnames or "system" not in rd.fieldnames or "case" not in rd.fieldnames:
                    continue
                for r in rd:
                    if r.get("system") and r.get("case") and None not in r.values():
                        keys.add((r["system"], r["case"]))
    return keys


def parse_shard(text):
    if text is None:
        return None
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        sys.exit(f"--shard must look like i/N, got {text!r}")
    if not (n >= 1 and 0 <= i < n):
        sys.exit(f"--shard {text}: need 0 <= i < N")
    return i, n


def open_append(path, fields):
    new = not os.path.exists(path)
    fh = open(path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
        fh.flush()
    return fh, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mock", choices=["mock"] + list(L.MODELS))
    ap.add_argument("--embedder", default="minilm", help="minilm, bge-small, or a retrieval.py name (tfidf, hybrid, ...)")
    ap.add_argument("--systems", default="all", help="comma-separated names from llm_backend.SYSTEMS, or all")
    ap.add_argument("--mode", default="debug", choices=["debug", "test"])
    ap.add_argument("--seed-start", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=1, help="number of consecutive seeds from --seed-start")
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--max-cases", type=int, default=0, help="stop after this many cases per seed (trial runs); 0 = all")
    ap.add_argument("--first-per-class", type=int, default=0,
                    help="keep only the first N cases of each input class in the case list (subsets of the main cases); 0 = all")
    ap.add_argument("--n-inert", type=int, default=20)
    ap.add_argument("--tag", required=True, help="output tag, for example trial or main")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_llm"))
    ap.add_argument("--shard", default=None, help="i/N: run only shard i of N (disjoint by seed and case index)")
    ap.add_argument("--read-mode", default="score", choices=list(L.READ_MODES),
                    help="score: answers by option scoring (main); generate: by generation with a strict parse (robustness check)")
    ap.add_argument("--save-contexts", action="store_true",
                    help="save every read context (memory block as shown, question, options, exact answer, inline answers) to "
                         "contexts_<model>_<enc>_seed<seed>[.shard].jsonl next to the rows, so that the answers can be re-read "
                         "offline with any reader (llm/reread.py); written per case, together with the case's row")
    ap.add_argument("--save-raw", action="store_true",
                    help="diagnosis: write every call's prompt, raw output and parse result to <out>/<tag>/raw/*.jsonl "
                         "(debug mode only; never part of the result rows)")
    ap.add_argument("--raw-test-diagnosis", action="store_true",
                    help="EXPLORATORY (26 December 2026): allow --save-raw in test mode for one test seed and one system, under a "
                         "tag starting with explo_ (the Phi-4-mini KernelWrite diagnosis); results go only to that tag")
    ap.add_argument("--matched-sizes", default=None,
                    help="EXPLORATORY (26 December 2026): JSON from llm/explo_kw_sizes.py with KernelWrite's note counts per "
                         "(model, seed, case, person, stage); required by 'Random deletion matched to KernelWrite'")
    a = ap.parse_args()
    shard = parse_shard(a.shard)
    if a.save_raw and a.mode != "debug":
        if not a.raw_test_diagnosis:
            sys.exit("refused: --save-raw is for diagnosis on debugging seeds (debug mode) only")
        if a.seeds != 1 or not a.tag.startswith("explo_") or a.systems == "all" or "," in a.systems:
            sys.exit("refused: --raw-test-diagnosis needs one seed (--seeds 1), one named system and a tag starting with explo_")

    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    check_seeds(a.mode, a.model, seeds)
    names = list(L.SYSTEMS) if a.systems == "all" else [s.strip() for s in a.systems.split(",")]
    for n in names:
        if n not in L.ALL_SYSTEMS:
            sys.exit(f"unknown system {n!r}; choose from {list(L.ALL_SYSTEMS)}")
    exploratory = sorted(n for n in names if n in L.EXPLORATORY_SYSTEMS)
    sizes_sha = None
    if "Random deletion matched to KernelWrite" in names:
        if not a.matched_sizes:
            sys.exit("refused: 'Random deletion matched to KernelWrite' needs --matched-sizes (llm/explo_kw_sizes.py)")
        sizes_sha = file_hash(a.matched_sizes)
        sz = json.load(open(a.matched_sizes))
        if sz.get("model") != a.model:
            sys.exit(f"refused: {a.matched_sizes} holds KernelWrite counts of {sz.get('model')!r}, not {a.model!r}")
        L.LLMRandomDelete.sizes = sz["sizes"]
    if exploratory and not a.tag.startswith("explo_"):
        sys.exit(f"refused: exploratory systems {exploratory} write only under a tag starting with explo_ (got {a.tag!r})")

    outdir = os.path.abspath(os.path.join(a.out, a.tag))
    os.makedirs(outdir, exist_ok=True)
    sharddir = os.path.join(outdir, "shards")
    if shard:
        os.makedirs(sharddir, exist_ok=True)
    stag = f".shard{shard[0]}of{shard[1]}" if shard else ""
    started = datetime.datetime.now(datetime.timezone.utc)
    llm = L.MockModel() if a.model == "mock" else L.HFModel(a.model)
    llm.read_mode = a.read_mode
    emb = STEmb(a.embedder) if a.embedder in L.EMBEDDERS else make_emb(a.embedder)

    prov = dict(tag=a.tag, mode=a.mode, model_key=a.model, model_id=llm.name, model_revision=llm.revision,
                encoder_key=a.embedder, encoder_id=L.EMBEDDERS.get(a.embedder, (a.embedder, None))[0],
                encoder_revision=L.EMBEDDERS.get(a.embedder, (None, None))[1], systems=names, seeds=seeds,
                per_class=a.per_class, max_cases=a.max_cases, first_per_class=a.first_per_class, n_inert=a.n_inert, n_ent=8, p_told=0.6,
                python_hash_seed=os.environ.get("PYTHONHASHSEED"), versions=versions(), **git_provenance(),
                prompt_sha256=L.prompt_hash(), code_sha256={f: file_hash(os.path.join(HERE, f)) for f in ("llm_backend.py", "run_llm.py")},
                host=socket.gethostname(), slurm_job_id=os.environ.get("SLURM_JOB_ID"), gpu=gpu_name(),
                start_utc=started.isoformat(), argv=sys.argv,
                shard=None if not shard else dict(index=shard[0], count=shard[1], rule="position of (seed, case index) modulo count"),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                chat_template_check=getattr(llm, "template_check", None), raw_output_file=None,
                read_mode=a.read_mode, decision_tokens={n: getattr(L.ALL_SYSTEMS[n][0], "decision_tokens", None) for n in names},
                kernel_write=dict(version=L.KERNEL_WRITE_VERSION, prefill=L.KERNEL_REPLY_PREFILL, reply_limit=L.LLMKernelModel.decision_tokens,
                                  fallback="bare_list_events after the parser fails"),
                generation_max_new_tokens=L.GEN_MAX_NEW_TOKENS if a.read_mode == "generate" else None,
                save_contexts=a.save_contexts, exploratory=bool(exploratory) or bool(a.raw_test_diagnosis),
                extra_variants_sha256=L.extra_variants_hash(), matched_sizes=a.matched_sizes, matched_sizes_sha256=sizes_sha)
    prov_path = os.path.join(outdir, f"provenance_{a.model}_{a.embedder}_{started.strftime('%Y%m%dT%H%M%SZ')}"
                                     f"{stag.replace('.', '_')}_pid{os.getpid()}.json")
    if a.save_raw:
        rawdir = os.path.join(outdir, "raw")
        os.makedirs(rawdir, exist_ok=True)
        raw_path = os.path.join(rawdir, f"raw_{a.model}_{a.embedder}_seeds{seeds[0]}-{seeds[-1]}{stag}_pid{os.getpid()}.jsonl")
        llm.raw_fh = open(raw_path, "a", encoding="utf-8")
        prov["raw_output_file"] = raw_path
    json.dump(prov, open(prov_path, "w"), indent=1)

    written = skipped = 0
    fallback_tot = {}           # KernelWrite v2: decisions read by bare_list_events after the parser failed, per system
    position = -1                      # position of (seed, case index) in the ordered list of all cases of this run
    for seed in seeds:
        files, cfiles = {}, {}
        for enc in sorted({(a.embedder if L.ALL_SYSTEMS[n][1] else "none") for n in names}):
            base = f"rows_{a.model}_{enc}_seed{seed}"
            here = sharddir if shard else outdir
            rows = os.path.join(here, f"{base}{stag}.csv")
            calls = os.path.join(here, f"calls_{a.model}_{enc}_seed{seed}{stag}.csv")
            existing = [os.path.join(outdir, base + ".csv")] + sorted(glob.glob(os.path.join(sharddir, base + ".shard*.csv")))
            files[enc] = (rows, done_keys(existing), open_append(rows, FIELDS), open_append(calls, CALL_FIELDS))
            if a.save_contexts:
                cpath = os.path.join(here, f"contexts_{a.model}_{enc}_seed{seed}{stag}.jsonl")
                cfiles[enc] = open(cpath, "a", encoding="utf-8")
                cfiles[enc].write(json.dumps(dict(kind="run", model=a.model, embedder=enc, seed=seed, shard=prov["shard"],
                                                  provenance=os.path.basename(prov_path), read_mode=a.read_mode,
                                                  read_prompt_sha256=L.prompt_hash(), git_commit=prov["git_commit"],
                                                  start_utc=prov["start_utc"])) + "\n")
                cfiles[enc].flush()
        seen_cls = {}
        try:
            for ci, case in enumerate(gen_cases(seed, a.per_class, n_ent=8, p_told=0.6, n_inert=a.n_inert)):
                if a.max_cases and ci >= a.max_cases:
                    break
                if a.first_per_class:
                    seen_cls[case["cls"]] = seen_cls.get(case["cls"], 0) + 1
                    if seen_cls[case["cls"]] > a.first_per_class:
                        continue
                position += 1
                if shard and position % shard[1] != shard[0]:
                    continue
                ents = [case["entity"], (case["entity"] + 1) % case["n_ent"]]      # focal person and one control person
                for name in names:
                    cls, uses_enc = L.ALL_SYSTEMS[name]
                    enc = a.embedder if uses_enc else "none"
                    rows_path, done, (rfh, rw), (cfh, cw) = files[enc]
                    if (name, str(case["id"])) in done:
                        skipped += 1
                        continue
                    clear_cache()
                    s = cls(emb, case["n_ent"]); s.llm = llm; s.name = name
                    if hasattr(s, "set_case"):      # exploratory random-deletion control: case key for the matched counts
                        s.set_case(a.model, seed, case["id"])
                    buf, mems, stage = [], {}, {"now": "before"}
                    if a.save_contexts:
                        def sink(prompt, options, kind, ans, ans_n, name=name, ents=ents, case=case, seed=seed, buf=buf, mems=mems, stage=stage):
                            q = re.search(r"\nQuestion: (.*?)\nOptions:", prompt).group(1)
                            mem = re.search(r"Memories:\n(.*?)\nQuestion:", prompt, re.S).group(1)
                            mid = hashlib.sha256(mem.encode()).hexdigest()[:16]
                            mems[mid] = mem
                            qk, e, attr, val, neg = L.identify_question(q)
                            buf.append(dict(kind=qk, system=name, seed=seed, case=case["id"], stage=stage["now"], person=e,
                                            role="focal" if e == ents[0] else "control", attribute=attr, value=val, negated=neg,
                                            question=q, memory_id=mid, options=list(options), exact=EXACT._answer(prompt),
                                            answer=ans, answer_norm=ans_n))
                        s.context_sink = sink
                    llm.context = dict(model=a.model, embedder=enc, system=name, seed=seed, case=case["id"])
                    c0 = llm.calls
                    for m in case["hist"]:
                        s.write(m)
                    pr = [l[:3] for l in case["phi"].lits]
                    K0 = s.readout_llm(ents, pr)
                    K0n = s.belief_norm
                    stage["now"] = "after"
                    s.write(case["msg_phi"])
                    K1 = s.readout_llm(ents, pr)
                    K1n = s.belief_norm
                    r = P.check_basic(K0, K1, case["phi"])
                    rn = P.check_basic(K0n, K1n, case["phi"]) if K0n is not None else {}
                    recs = llm.pop()
                    for rec in recs:
                        cw.writerow(rec)
                    if a.save_contexts:          # contexts first, then the row: a case with a row always has its contexts
                        cf = cfiles[enc]
                        cf.write(json.dumps(dict(kind="case", model=a.model, embedder=enc, system=name, seed=seed, case=case["id"],
                                                 cls=case["cls"], phi=[list(l) for l in case["phi"].lits], focal=ents[0],
                                                 control=ents[1], reads=len(buf),
                                                 kernel_fallback=getattr(s, "fallback_used", 0),
                                                 **({"matched_capped": s.capped} if hasattr(s, "capped") else {}))) + "\n")
                        for mid, mem in mems.items():
                            cf.write(json.dumps(dict(kind="memory", id=mid, text=mem), ensure_ascii=False) + "\n")
                        for rec in buf:
                            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                    rw.writerow(dict(model=a.model, embedder=enc, system=name, seed=seed, case=case["id"], cls=case["cls"],
                                     success=r["success"], consistency=r["consistency"], inclusion=r["inclusion"],
                                     vacuity=r["vacuity"], relevance=r["relevance"], answers=s.answers, unparsed=s.unparsed,
                                     decisions=getattr(s, "decisions", 0), bad_json=getattr(s, "bad_json", 0),
                                     llm_calls=llm.calls - c0, llm_seconds=round(sum(x["seconds"] for x in recs), 4),
                                     read_mode=a.read_mode, norm_success=rn.get("success", ""), norm_consistency=rn.get("consistency", ""),
                                     norm_inclusion=rn.get("inclusion", ""), norm_vacuity=rn.get("vacuity", ""),
                                     norm_relevance=rn.get("relevance", ""),
                                     answers_differ_norm=getattr(s, "answers_differ_norm", 0) if a.read_mode == "score" else ""))
                    rfh.flush(); cfh.flush()
                    written += 1
                    if getattr(s, "fallback_used", 0):
                        fallback_tot[name] = fallback_tot.get(name, 0) + s.fallback_used
        finally:
            for (_, _, (rfh, _), (cfh, _)) in files.values():
                rfh.close(); cfh.close()
            for f in cfiles.values():
                f.close()
    if llm.raw_fh is not None:
        llm.flush_raw()
        llm.raw_fh.close()
    prov.update(end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), rows_written=written, rows_skipped_existing=skipped,
                kernel_fallback_used=fallback_tot)
    json.dump(prov, open(prov_path, "w"), indent=1)
    print(f"rows written {written}, skipped (already present) {skipped}; output {outdir}")


if __name__ == "__main__":
    main()
