"""Second reader diagnosis (debugging seeds only): six reader variants on the same calls, against the exact answers.

    python llm/diag_reader_variants.py --model qwen3-8b --seeds 2000,2001 --tag diag_variants
    python llm/diag_reader_variants.py --model mock --seeds 2000 --tag test --out /tmp/x        (tests)

Cases: gen_cases(seed, 1, n_ent=8, p_told=0.6, n_inert=20) for each seed (7 cases per seed, one per input class),
as in run_llm.py. Systems: KernelWrite with exact writes and the full-context agent (exact stores, so every wrong
answer is a reading error). The run is the run_llm.py loop; the run's own answers (which decide nothing here) are the
current reader's (variant a).

For every question and probe the current reading prompt (READ_PROMPT) is read with each variant of
llm_backend.READER_VARIANTS:
  a  current prompt, summed option scores           b  current prompt, lettered options
  c  + unknown rule, summed                          d  + unknown rule, lettered
  e  + unknown rule + worked example, summed         f  + unknown rule + worked example, lettered
"unknown" stays an option everywhere. Lettered variants are read twice: options in the usual order (unknown last)
and with unknown first (letter-position check); the usual order is the variant's answer.
One JSON line per question or probe in <out>/<tag>/variants_<model>_seeds<first>-<last>.jsonl with the system, case,
stage, person and role, attribute, the memory block, the options, the exact reasoner's answer and, per variant, the
answer and the scores (summed: summed and length-normalised score per option and the length-normalised answer;
lettered: letter log-probabilities, probability mass on the offered letters, and the same for the second order).
One "case" line per (system, case) and a "run" line with provenance (commit from GIT_COMMIT, recorded on the login
node). Analysis and selection: llm/analyze_reader_variants.py.
"""
import argparse, datetime, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import determinism  # noqa: F401
from world import gen_cases
from retrieval import clear_cache
import llm_backend as L
from diag_reader import identify
from run_llm import git_provenance, versions

TEST_SEEDS = set(range(1000, 1005))
SYSTEMS = ["KernelWrite with exact writes (upper bound)", "FullContext"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mock", choices=["mock"] + list(L.MODELS))
    ap.add_argument("--seeds", default="2000,2001")
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--n-inert", type=int, default=20)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_llm"))
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    bad = [s for s in seeds if s < 2000 or s in TEST_SEEDS]
    if bad:
        sys.exit(f"refused: diagnosis runs only on debugging seeds 2000 and above (got {bad})")
    outdir = os.path.abspath(os.path.join(a.out, a.tag))
    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, f"variants_{a.model}_seeds{seeds[0]}-{seeds[-1]}.jsonl")
    if os.path.exists(log_path):
        sys.exit(f"refused: {log_path} exists (never overwritten); use a new tag")

    llm = L.MockModel() if a.model == "mock" else L.HFModel(a.model)
    llm.read_mode = "score"
    exact = L.MockModel()
    fh = open(log_path, "w", encoding="utf-8")
    orig_choose = llm.choose

    def diag_choose(prompt, options, kind="question"):
        q = re.search(r"\nQuestion: (.*?)\nOptions:", prompt).group(1)
        mem = re.search(r"Memories:\n(.*?)\nQuestion:", prompt, re.S).group(1)
        qkind, e, attr, val, neg = identify(q)
        second = ["unknown"] + [o for o in options if o != "unknown"]
        var = {}
        run_res = None
        for key, (_, rule, example, reading, _) in L.READER_VARIANTS.items():
            p = L.variant_prompt(prompt, rule, example) if (rule or example) else prompt
            if reading == "summed":
                res = orig_choose(p, options, kind=kind)
                var[key] = dict(answer=res["answer"], answer_norm=res["answer_norm"],
                                summed={o: v[0] for o, v in res["scores"].items()},
                                normalised={o: v[1] for o, v in res["scores"].items()},
                                tokens={o: v[2] for o, v in res["scores"].items()})
                if key == "a":
                    run_res = res
            else:
                r1 = llm.choose_letter(L.to_letter_prompt(p, options), options, kind=kind)
                r2 = llm.choose_letter(L.to_letter_prompt(p, options, shown=second), second, kind=kind)
                var[key] = dict(answer=r1["answer"], letter_logp={o: v[1] for o, v in r1["scores"].items()},
                                letter_mass=r1["letter_mass"], answer_unknown_first=r2["answer"],
                                letter_logp_unknown_first={o: v[1] for o, v in r2["scores"].items()},
                                letter_mass_unknown_first=r2["letter_mass"])
        ctx = llm.context
        rec = dict(kind=qkind, model=a.model, system=ctx["system"], seed=ctx["seed"], case=ctx["case"], stage=ctx["stage"],
                   person=e, role="focal" if e == ctx["focal"] else "control", attribute=attr, value=val, negated=neg,
                   question=q, memory=mem, n_notes=0 if mem == "(none)" else len(mem.splitlines()), options=options,
                   exact=exact._answer(prompt), variants=var)
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        return run_res

    llm.choose = diag_choose
    started = datetime.datetime.now(datetime.timezone.utc)
    fh.write(json.dumps(dict(kind="run", model=a.model, model_id=llm.name, model_revision=llm.revision, seeds=seeds,
                             per_class=a.per_class, n_inert=a.n_inert, systems=SYSTEMS, start_utc=started.isoformat(),
                             argv=sys.argv, read_prompt_sha256=L.prompt_hash(), letter_tail_sha256=L.letter_prompt_hash(),
                             variants_sha256=L.variants_hash(), read_rule=L.READ_RULE, read_example=L.READ_EXAMPLE,
                             variants={k: v[0] for k, v in L.READER_VARIANTS.items()}, versions=versions(),
                             chat_template_check=getattr(llm, "template_check", None),
                             slurm_job_id=os.environ.get("SLURM_JOB_ID"), **git_provenance()), ensure_ascii=False) + "\n")
    n = 0
    for seed in seeds:
        for case in gen_cases(seed, a.per_class, n_ent=8, p_told=0.6, n_inert=a.n_inert):
            ents = [case["entity"], (case["entity"] + 1) % case["n_ent"]]
            for name in SYSTEMS:
                cls, _ = L.SYSTEMS[name]
                clear_cache()
                s = cls(None, case["n_ent"]); s.llm = llm; s.name = name
                fh.write(json.dumps(dict(kind="case", system=name, seed=seed, case=case["id"], cls=case["cls"],
                                         phi=[list(l) for l in case["phi"].lits], focal=ents[0], control=ents[1])) + "\n")
                llm.context = dict(model=a.model, embedder="none", system=name, seed=seed, case=case["id"],
                                   stage="before", focal=ents[0])
                for m in case["hist"]:
                    s.write(m)
                pr = [l[:3] for l in case["phi"].lits]
                s.readout_llm(ents, pr)
                s.write(case["msg_phi"])
                llm.context["stage"] = "after"
                s.readout_llm(ents, pr)
                llm.pop()
                n += 1
                print(f"seed {seed} case {case['id']} ({case['cls']}) {name}: done "
                      f"{datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S')}", flush=True)
    fh.write(json.dumps(dict(kind="end", end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), system_cases=n)) + "\n")
    fh.close()
    print(f"written {log_path} ({n} system-cases)")


if __name__ == "__main__":
    main()
