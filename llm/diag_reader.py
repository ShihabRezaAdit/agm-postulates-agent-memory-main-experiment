"""Reader diagnosis (debugging seeds only): every question and probe of the answer-level readout, logged with what
each reading picks and what the exact reasoner says is correct.

    python llm/diag_reader.py --model qwen3-8b --seed 2000 --per-class 1 --tag diag_reader_seed2000 [--save-raw]
    python llm/diag_reader.py --model mock --seed 2000 --per-class 1 --tag test --out /tmp/x      (tests)

Cases: gen_cases(seed, per-class, n_ent=8, p_told=0.6, n_inert=20), the same list as run_llm.py (with --per-class 1
and seed 2000: the 7 trial cases). Systems (default): the full-context agent and KernelWrite with exact writes, the
two systems whose store is exact, so every wrong answer is a reading error. The run itself is the run_llm.py loop
(history written, readout before the input, input written, readout after the input), with the main reading
(summed option scores) deciding the run's answers as in the trial.

For every question and probe one JSON line goes to <out>/<tag>/diag_<model>_seed<seed>.jsonl with:
  system, case, stage (before / after the input), person and role (focal / control), attribute (and value and
  polarity for a probe), the question, the memory block shown, the options;
  summed reading: every option's summed log-probability, length-normalised score and token count, and the winner;
  length-normalised reading: its winner;
  lettered reading (llm_backend.to_letter_prompt, the same prompt with options "A. Paris" ...): every letter's
  log-probability, the probability mass on the offered letters, and the winner;
  exact: the answer of the exact reasoner (llm_backend.MockModel) on the same memory block and question.
One line of kind "case" per (system, case) gives the class, the input's literals and the two persons asked.
The lettered reading costs one extra forward pass per question; it never changes the run's answers.
Analysis: llm/analyze_diag_reader.py.
"""
import argparse, datetime, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import determinism  # noqa: F401
from world import gen_cases, NAMES, QUERY
from logic import ATTR_LIST
from retrieval import make_emb, clear_cache
import llm_backend as L

TEST_SEEDS = set(range(1000, 1005))
DEFAULT_SYSTEMS = ["FullContext", "KernelWrite with exact writes (upper bound)"]


def identify(q):
    """(kind, person index, attribute, value, negated) of a question or probe text."""
    if q.startswith("Is this statement true: "):
        f = L.parse_text(q[len("Is this statement true: "):])
        e, a, v, neg = f.lits[0]
        return "probe", e, a, v, neg
    for e, nm in enumerate(NAMES):
        for a in ATTR_LIST:
            if QUERY[a].format(E=nm) == q:
                return "question", e, a, None, None
    raise ValueError(f"unknown question {q!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mock", choices=["mock"] + list(L.MODELS))
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--n-inert", type=int, default=20)
    ap.add_argument("--systems", default=",".join(DEFAULT_SYSTEMS))
    ap.add_argument("--embedder", default="minilm", help="only for systems that retrieve (not the defaults)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_llm"))
    ap.add_argument("--save-raw", action="store_true", help="also write every call's prompt and scores (raw/*.jsonl)")
    a = ap.parse_args()
    if a.seed < 2000 or a.seed in TEST_SEEDS:
        sys.exit(f"refused: diagnosis runs only on debugging seeds 2000 and above (got {a.seed})")
    names = [s.strip() for s in a.systems.split(",")]
    for n in names:
        if n not in L.SYSTEMS:
            sys.exit(f"unknown system {n!r}; choose from {list(L.SYSTEMS)}")
    outdir = os.path.abspath(os.path.join(a.out, a.tag))
    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, f"diag_{a.model}_seed{a.seed}.jsonl")
    if os.path.exists(log_path):
        sys.exit(f"refused: {log_path} exists (never overwritten); use a new tag")

    llm = L.MockModel() if a.model == "mock" else L.HFModel(a.model)
    llm.read_mode = "score"
    exact = L.MockModel()
    if a.save_raw:
        os.makedirs(os.path.join(outdir, "raw"), exist_ok=True)
        llm.raw_fh = open(os.path.join(outdir, "raw", f"raw_{a.model}_seed{a.seed}.jsonl"), "a", encoding="utf-8")
    emb = None
    if any(L.SYSTEMS[n][1] for n in names):
        from run_llm import STEmb
        emb = STEmb(a.embedder) if a.embedder in L.EMBEDDERS else make_emb(a.embedder)
    fh = open(log_path, "w", encoding="utf-8")
    orig_choose = llm.choose

    def diag_choose(prompt, options, kind="question"):
        res = orig_choose(prompt, options, kind=kind)
        lres = llm.choose_letter(L.to_letter_prompt(prompt, options), options, kind=kind)
        ex = exact._answer(prompt)
        q = re.search(r"\nQuestion: (.*?)\nOptions:", prompt).group(1)
        mem = re.search(r"Memories:\n(.*?)\nQuestion:", prompt, re.S).group(1)
        qkind, e, attr, val, neg = identify(q)
        ctx = llm.context
        rec = dict(kind=qkind, model=a.model, system=ctx["system"], seed=ctx["seed"], case=ctx["case"], stage=ctx["stage"],
                   person=e, role="focal" if e == ctx["focal"] else "control", attribute=attr, value=val, negated=neg,
                   question=q, memory=mem, n_notes=0 if mem == "(none)" else len(mem.splitlines()), options=options,
                   summed={o: v[0] for o, v in res["scores"].items()}, normalised={o: v[1] for o, v in res["scores"].items()},
                   tokens={o: v[2] for o, v in res["scores"].items()}, answer_summed=res["answer"], answer_norm=res["answer_norm"],
                   letter_logp={o: v[1] for o, v in lres["scores"].items()}, letter_mass=lres["letter_mass"],
                   answer_letter=lres["answer"], exact=ex)
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        return res

    llm.choose = diag_choose
    started = datetime.datetime.now(datetime.timezone.utc)
    head = dict(kind="run", model=a.model, model_id=llm.name, model_revision=llm.revision, seed=a.seed, per_class=a.per_class,
                n_inert=a.n_inert, systems=names, start_utc=started.isoformat(), argv=sys.argv,
                read_prompt_sha256=L.prompt_hash(), letter_tail_sha256=L.letter_prompt_hash(),
                chat_template_check=getattr(llm, "template_check", None), slurm_job_id=os.environ.get("SLURM_JOB_ID"))
    fh.write(json.dumps(head, ensure_ascii=False) + "\n")
    n = 0
    for case in gen_cases(a.seed, a.per_class, n_ent=8, p_told=0.6, n_inert=a.n_inert):
        ents = [case["entity"], (case["entity"] + 1) % case["n_ent"]]
        for name in names:
            cls, _ = L.SYSTEMS[name]
            clear_cache()
            s = cls(emb, case["n_ent"]); s.llm = llm; s.name = name
            fh.write(json.dumps(dict(kind="case", system=name, seed=a.seed, case=case["id"], cls=case["cls"],
                                     phi=[list(l) for l in case["phi"].lits], focal=ents[0], control=ents[1])) + "\n")
            llm.context = dict(model=a.model, embedder="none", system=name, seed=a.seed, case=case["id"],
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
            print(f"case {case['id']} ({case['cls']}) {name}: done", flush=True)
    fh.write(json.dumps(dict(kind="end", end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), system_cases=n)) + "\n")
    fh.close()
    if llm.raw_fh is not None:
        llm.flush_raw(); llm.raw_fh.close()
    print(f"written {log_path} ({n} system-cases)")


if __name__ == "__main__":
    main()
