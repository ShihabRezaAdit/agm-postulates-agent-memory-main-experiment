"""Benchmark transfer to MEME (nice tier; PM decision, 23 December 2026): the real-model systems on MEME's 100
no-filler episodes, read with the project's option scoring, with saved read contexts.

Subcommands
  run      (GPU) write every user turn of an episode, in order, as one message into each system, then ask the
           frozen questions (llm/meme_build_questions.py) and save every read context.
               python llm/meme_transfer.py run --model qwen3-8b --embedder minilm --data $MEME_DIR/meme_nofiller.json
                   --tag meme_qwen3_8b [--shard i/N] [--max-episodes 2] [--systems ...]
  reread   (GPU) read the saved contexts again with a reader variant (llm_backend.REREAD_VARIANTS; the frozen reader
           of the main study once it is chosen), write one answer row per question.
               python llm/meme_transfer.py reread --contexts <run folder> --model qwen3-8b --variant <v> --out <folder>
  summary  (CPU) rates per system from answer rows (inline rows of a run, or reread rows):
               python llm/meme_transfer.py summary --rows <files or folders> --out <folder> [--label x]

Systems: full-context agent, Append-only RAG, Mem0-style, KernelWrite (model decides the writes). KernelWrite with
exact writes and the exact reasoner are not applied: MEME's text has no formula the exact reasoner can read.
Messages: each user turn (assistant turns dropped; the stated dependency rules are part of the user turns), whitespace
collapsed to single spaces, time stamp t = its position 1, 2, ... in the episode; one person (entity 0), so the
KernelWrite window and its question context are every stored note. Mem0-style receives each message text as its fact
(no fact extraction), with mem0ai 1.0.0's released update message as in the main study. KernelWrite (model decides)
uses the main study's prompt with its Rules line replaced by a MEME one (the main study's world rules do not apply).
Reading: MEME_READ_PROMPT (the main study's reading prompt with the MEME wording and rule; READ_PROMPT's tail, so the
reread variants apply unchanged), options as frozen (two values and "unknown"). Inline reading uses --reader-variant
(default a = the main study's summed option scores); the reported reading is a reread with the frozen reader.
Outputs (never overwritten; a rerun skips every (system, episode) already written):
  <out>/<tag>/[shards/]meme_rows_<model>_<enc>[.shard].csv      one row per (system, episode, question)
  <out>/<tag>/[shards/]meme_episodes_<model>_<enc>[.shard].csv  one row per (system, episode): costs and counts
  <out>/<tag>/[shards/]meme_contexts_<model>_<enc>[.shard].jsonl read contexts (memory blocks stored once per episode)
  <out>/<tag>/provenance_meme_<model>_<enc>_<start>[_shard]_pid<pid>.json
Systems that do not use the encoder are written under the encoder label "none".
"""
import argparse, csv, datetime, glob, hashlib, json, os, random, re, socket, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import determinism  # noqa: F401
from retrieval import make_emb, clear_cache
from world import Msg
import llm_backend as L
import meme_build_questions as MB

FROZEN = os.path.join(HERE, "..", "meme_frozen", "meme_questions_v1.json")
MEME_READ_PROMPT = """You answer questions about the user using only the memories below, which are things the user said, in order. Each memory has a time stamp; if two memories cannot both be true, trust the more recent one. Use the rules listed under Rules.
Rules:
- A rule the user states (if one thing changes, another changes) applies when that thing changes later.
Memories:
{mem}
Question: {q}
Options: {opts}
Reply with exactly one option."""
MEME_KERNEL_UPDATE_PROMPT = L.KERNEL_UPDATE_PROMPT.replace(
    "Rules: same as common knowledge: one value per attribute; city determines country; on-site office determines city; "
    "vegan or vegetarian excludes steak and sushi, pescatarian excludes steak; on-site office plus night shift means "
    "commute by night bus.",
    "Rules: one value per attribute; a rule the user states (if one thing changes, another changes) applies when that "
    "thing changes.")
assert MEME_KERNEL_UPDATE_PROMPT != L.KERNEL_UPDATE_PROMPT, "KERNEL_UPDATE_PROMPT changed: update the MEME Rules line"
ROW_FIELDS = ["model", "embedder", "system", "episode", "domain", "qid", "kind", "hop", "entity", "answer", "answer_norm",
              "gold", "correct", "flagged", "reader_variant"]
EP_FIELDS = ["model", "embedder", "system", "episode", "messages", "notes_at_end", "questions", "decisions", "bad_json",
             "llm_calls", "llm_seconds", "reader_variant"]


class MemeReader:
    """Reading of one frozen question through the model, with the context hook of the main study."""
    def ask_meme(self, q, variant):
        ctx = self.notes_for(q["question"], 0)
        mem = "\n".join(f"[t={n.t:.3f}] {n.text}" for n in sorted(ctx, key=lambda n: n.t))
        opts = list(q["options"])
        prompt = MEME_READ_PROMPT.format(mem=mem or "(none)", q=q["question"], opts=", ".join(opts))
        res = L.read_variant(self.llm, prompt, opts, variant, kind="question")
        self.answers += 1
        sink = getattr(self, "context_sink", None)
        if sink is not None:
            sink(q, prompt, mem, opts, res)
        return res


class MFull(MemeReader, L.LLMFull):
    pass


class MRag(MemeReader, L.LLMRag):
    pass


class MMem0(MemeReader, L.LLMMem0):
    pass


class MKernel(MemeReader, L.LLMKernelModel):
    update_prompt = MEME_KERNEL_UPDATE_PROMPT


SYSTEMS = {"FullContext": (MFull, False), "AppendRAG": (MRag, True), "Mem0-style": (MMem0, True),
           "KernelWrite (model decides the writes)": (MKernel, False)}


class MemeMock(L.MockModel):
    """Tests only. Reading: the option (other than unknown) found in the most recent memory line that mentions one,
    else unknown. Mem0-style decision: ADD of every new fact, in the released format. KernelWrite decision: ADD of every
    new fact. Planted options: unknown_every (every k-th read answers unknown), wrong_every."""
    unknown_every = 0
    wrong_every = 0
    _reads = 0

    def _answer(self, prompt):
        if prompt.startswith("You answer questions about the user"):
            m = re.search(r"Memories:\n(.*?)\nQuestion: (.*?)\nOptions:(.*)", prompt, re.S)
            tail = m.group(3)
            if "\nA. " in tail:
                opts = [l[3:] for l in tail.splitlines() if re.match(r"^[A-J]\. ", l)]
            else:
                opts = tail.split("\n")[0].strip().split(", ")
            self._reads += 1
            vals = [o for o in opts if o != "unknown"]
            if self.unknown_every and self._reads % self.unknown_every == 0:
                return "unknown"
            best, bt = "unknown", -1.0
            for line in m.group(1).splitlines():
                mm = re.match(r"\[t=([0-9.]+)\] (.*)", line)
                if not mm:
                    continue
                for v in vals:
                    if v.lower() in mm.group(2).lower() and float(mm.group(1)) > bt:
                        best, bt = v, float(mm.group(1))
            if self.wrong_every and self._reads % self.wrong_every == 0 and best != "unknown":
                best = [v for v in vals if v != best][0]
            return best
        if "smart memory manager" in prompt:
            import ast
            blocks = re.findall(r"```\s*\n?(.*?)\n?\s*```", prompt, re.S)
            old = [] if "Current memory is empty" in prompt else ast.literal_eval(blocks[0].strip())
            new = ast.literal_eval(blocks[-1].strip())
            return json.dumps({"memory": [{"id": str(len(old) + j), "text": t, "event": "ADD"} for j, t in enumerate(new)]})
        news = re.search(r"New facts:\n(.*)\nFor every", prompt, re.S).group(1)
        return json.dumps({"memory": [{"id": "new", "text": l[2:], "event": "ADD"} for l in news.splitlines() if l.startswith("- ")]})


def load_frozen(path, sha_path=None):
    """The frozen question set; refuses a file whose SHA-256 differs from the one written next to it at build time."""
    sha_path = sha_path or os.path.splitext(path)[0] + ".sha256"
    if not os.path.exists(path) or not os.path.exists(sha_path):
        sys.exit(f"refused: the frozen question set {path} (and {os.path.basename(sha_path)}) must exist before any MEME run "
                 f"(llm/meme_build_questions.py)")
    want = open(sha_path).read().split()[0]
    got = MB.sha256_file(path)
    if want != got:
        sys.exit(f"refused: {path} has SHA-256 {got}, {sha_path} records {want}")
    return json.load(open(path, encoding="utf-8")), got


def episode_messages(ep):
    return [Msg(text, [], float(k + 1), 0) for k, text in enumerate(MB.user_turns(ep))]


def parse_shard(text):
    if text is None:
        return None
    i, n = (int(x) for x in text.split("/"))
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


def done_keys(paths):
    keys = set()
    for p in paths:
        if os.path.exists(p):
            with open(p, newline="") as fh:
                rd = csv.DictReader(fh)
                if not rd.fieldnames or "system" not in rd.fieldnames:
                    continue
                for r in rd:
                    if r.get("system") and r.get("episode") and None not in r.values():
                        keys.add((r["system"], r["episode"]))
    return keys


def make_llm(model):
    return MemeMock() if model == "mock" else L.HFModel(model)


def cmd_run(a):
    import run_llm as RL
    shard = parse_shard(a.shard)
    frozen, fsha = load_frozen(a.frozen)
    dsha = MB.sha256_file(a.data)
    if not a.allow_other_data and dsha != frozen["dataset"]["sha256_seen"]:
        sys.exit(f"refused: {a.data} has SHA-256 {dsha}; the frozen question set was built from {frozen['dataset']['sha256_seen']}")
    if a.reader_variant not in L.REREAD_VARIANTS:
        sys.exit(f"unknown reader variant {a.reader_variant!r}")
    data = {e["episode_id"]: e for e in json.load(open(a.data, encoding="utf-8"))}
    fq = frozen["episodes"]
    if sorted(data) != sorted(e["episode_id"] for e in fq):
        sys.exit("refused: the episodes of the data and of the frozen question set differ")
    names = list(SYSTEMS) if a.systems == "all" else [s.strip() for s in a.systems.split(",")]
    for n in names:
        if n not in SYSTEMS:
            sys.exit(f"unknown system {n!r}; choose from {list(SYSTEMS)}")
    outdir = os.path.abspath(os.path.join(a.out, a.tag))
    sharddir = os.path.join(outdir, "shards")
    os.makedirs(sharddir if shard else outdir, exist_ok=True)
    stag = f".shard{shard[0]}of{shard[1]}" if shard else ""
    here = sharddir if shard else outdir
    started = datetime.datetime.now(datetime.timezone.utc)
    llm = make_llm(a.model)
    llm.read_mode = "score"
    emb = RL.STEmb(a.embedder) if a.embedder in L.EMBEDDERS else make_emb(a.embedder)
    prov = dict(kind="meme_transfer_run", tag=a.tag, model_key=a.model, model_id=llm.name, model_revision=llm.revision,
                encoder_key=a.embedder, encoder_id=L.EMBEDDERS.get(a.embedder, (a.embedder, None))[0],
                encoder_revision=L.EMBEDDERS.get(a.embedder, (None, None))[1], systems=names,
                dataset=frozen["dataset"], data_sha256=dsha, frozen_questions_sha256=fsha,
                reader_variant=a.reader_variant, read_prompt_sha256=hashlib.sha256(MEME_READ_PROMPT.encode()).hexdigest(),
                kernel_prompt_sha256=hashlib.sha256(MEME_KERNEL_UPDATE_PROMPT.encode()).hexdigest(),
                main_prompt_sha256=L.prompt_hash(), reread_variants_sha256=L.reread_variants_hash(),
                code_sha256={f: RL.file_hash(os.path.join(HERE, f)) for f in ("llm_backend.py", "meme_transfer.py", "meme_build_questions.py")},
                python_hash_seed=os.environ.get("PYTHONHASHSEED"), versions=RL.versions(), **RL.git_provenance(),
                host=socket.gethostname(), slurm_job_id=os.environ.get("SLURM_JOB_ID"), gpu=RL.gpu_name(),
                start_utc=started.isoformat(), argv=sys.argv, max_episodes=a.max_episodes,
                shard=None if not shard else dict(index=shard[0], count=shard[1], rule="episode position modulo count"),
                decision_tokens={n: getattr(SYSTEMS[n][0], "decision_tokens", None) for n in names})
    prov_path = os.path.join(outdir, f"provenance_meme_{a.model}_{a.embedder}_{started.strftime('%Y%m%dT%H%M%SZ')}"
                                     f"{stag.replace('.', '_')}_pid{os.getpid()}.json")
    json.dump(prov, open(prov_path, "w"), indent=1)
    files = {}
    for enc in sorted({(a.embedder if SYSTEMS[n][1] else "none") for n in names}):
        base = f"{a.model}_{enc}"
        existing = [os.path.join(outdir, f"meme_episodes_{base}.csv")] + sorted(glob.glob(os.path.join(sharddir, f"meme_episodes_{base}.shard*.csv")))
        cf = open(os.path.join(here, f"meme_contexts_{base}{stag}.jsonl"), "a", encoding="utf-8")
        cf.write(json.dumps(dict(kind="run", model=a.model, embedder=enc, provenance=os.path.basename(prov_path),
                                 reader_variant=a.reader_variant, frozen_questions_sha256=fsha,
                                 git_commit=prov["git_commit"], start_utc=prov["start_utc"])) + "\n")
        cf.flush()
        files[enc] = (done_keys(existing), open_append(os.path.join(here, f"meme_rows_{base}{stag}.csv"), ROW_FIELDS),
                      open_append(os.path.join(here, f"meme_episodes_{base}{stag}.csv"), EP_FIELDS), cf)
    written = skipped = 0
    try:
        for pos, fe in enumerate(fq):
            if a.max_episodes and pos >= a.max_episodes:
                break
            if shard and pos % shard[1] != shard[0]:
                continue
            ep = data[fe["episode_id"]]
            msgs = episode_messages(ep)
            if len(msgs) != fe["messages"]:
                sys.exit(f"{fe['episode_id']}: {len(msgs)} user turns, the frozen set records {fe['messages']}")
            for name in names:
                cls, uses = SYSTEMS[name]
                enc = a.embedder if uses else "none"
                done, (rfh, rw), (efh, ew), cf = files[enc]
                if (name, fe["episode_id"]) in done:
                    skipped += 1
                    continue
                clear_cache()
                s = cls(emb, 1); s.llm = llm; s.name = name
                buf, mems = [], {}

                def sink(q, prompt, mem, opts, res, buf=buf, mems=mems, name=name, fe=fe):
                    mid = hashlib.sha256(mem.encode()).hexdigest()[:16]
                    mems[mid] = mem
                    buf.append(dict(kind="question", system=name, episode=fe["episode_id"], qid=q["qid"], question=q["question"],
                                    memory_id=mid, options=opts, variant=a.reader_variant, answer=res["answer"],
                                    answer_norm=res.get("answer_norm")))
                s.context_sink = sink
                llm.context = dict(model=a.model, embedder=enc, system=name, episode=fe["episode_id"])
                c0 = llm.calls
                for m in msgs:
                    s.write(m)
                rows = []
                for q in fe["questions"]:
                    res = s.ask_meme(q, a.reader_variant)
                    rows.append(dict(model=a.model, embedder=enc, system=name, episode=fe["episode_id"], domain=fe["domain"],
                                     qid=q["qid"], kind=q["kind"], hop=q["hop"], entity=q["entity"], answer=res["answer"],
                                     answer_norm=res.get("answer_norm", ""), gold=q["gold"], correct=res["answer"] == q["gold"],
                                     flagged=bool(q["flags"]), reader_variant=a.reader_variant))
                recs = llm.pop()
                cf.write(json.dumps(dict(kind="episode", model=a.model, embedder=enc, system=name, episode=fe["episode_id"],
                                         reads=len(buf), notes=[[n.t, n.text] for n in sorted(s.notes, key=lambda n: n.t)]),
                                    ensure_ascii=False) + "\n")
                for mid, mem in mems.items():
                    cf.write(json.dumps(dict(kind="memory", id=mid, text=mem), ensure_ascii=False) + "\n")
                for rec in buf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cf.flush()
                for r in rows:
                    rw.writerow(r)
                rfh.flush()
                ew.writerow(dict(model=a.model, embedder=enc, system=name, episode=fe["episode_id"], messages=len(msgs),
                                 notes_at_end=len(s.notes), questions=len(rows), decisions=getattr(s, "decisions", 0),
                                 bad_json=getattr(s, "bad_json", 0), llm_calls=llm.calls - c0,
                                 llm_seconds=round(sum(x["seconds"] for x in recs), 4), reader_variant=a.reader_variant))
                efh.flush()
                written += 1
    finally:
        for (_, (rfh, _), (efh, _), cf) in files.values():
            rfh.close(); efh.close(); cf.close()
    prov.update(end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), episodes_written=written, episodes_skipped=skipped)
    json.dump(prov, open(prov_path, "w"), indent=1)
    print(f"(system, episode) written {written}, skipped (already present) {skipped}; output {outdir}")


def load_contexts(paths):
    """reads[(model, embedder, system, episode)] = list of read records with their memory block; later attempts of the
    same (system, episode) replace earlier ones; a count that differs from the episode line's reads stops the tool."""
    eps, reads = {}, {}
    for p in paths:
        mem, key = {}, None
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            k = r["kind"]
            if k == "episode":
                key = (r["model"], r["embedder"], r["system"], r["episode"])
                eps[key], reads[key] = r, []
            elif k == "memory":
                mem[r["id"]] = r["text"]
            elif k == "question":
                if key is None or (r["system"], r["episode"]) != key[2:]:
                    raise ValueError(f"{p}: read without its episode line")
                reads[key].append(dict(r, memory=mem[r["memory_id"]]))
    for key, r in eps.items():
        if len(reads[key]) != r["reads"]:
            raise ValueError(f"{key}: {len(reads[key])} saved reads, the episode line says {r['reads']}")
    return reads


def expand(paths, pattern):
    out = []
    for p in paths:
        out += (sorted(glob.glob(os.path.join(p, pattern)) + glob.glob(os.path.join(p, "shards", pattern)))
                if os.path.isdir(p) else [p])
    return out


def cmd_reread(a):
    frozen, fsha = load_frozen(a.frozen)
    qmap = {q["qid"]: (e, q) for e in frozen["episodes"] for q in e["questions"]}
    if a.variant not in L.REREAD_VARIANTS:
        sys.exit(f"unknown variant {a.variant!r}")
    reads = load_contexts(expand(a.contexts, "meme_contexts_*.jsonl"))
    reads = {k: v for k, v in reads.items() if k[0] == a.model}
    if not reads:
        sys.exit(f"no saved contexts of model {a.model}")
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"meme_reread_{a.model}_{a.variant}{('_' + a.label) if a.label else ''}.csv")
    if os.path.exists(out):
        sys.exit(f"refused: {out} exists")
    llm = make_llm(a.model)
    n = same = 0
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ROW_FIELDS)
        w.writeheader()
        for key in sorted(reads):
            model, enc, system, episode = key
            for r in reads[key]:
                e, q = qmap[r["qid"]]
                if list(r["options"]) != list(q["options"]):
                    sys.exit(f"{r['qid']}: saved options differ from the frozen question set")
                prompt = MEME_READ_PROMPT.format(mem=r["memory"] or "(none)", q=r["question"], opts=", ".join(r["options"]))
                res = L.read_variant(llm, prompt, list(r["options"]), a.variant, kind="question")
                n += 1
                same += res["answer"] == r["answer"]
                w.writerow(dict(model=model, embedder=enc, system=system, episode=episode, domain=e["domain"], qid=q["qid"],
                                kind=q["kind"], hop=q["hop"], entity=q["entity"], answer=res["answer"],
                                answer_norm=res.get("answer_norm", ""), gold=q["gold"], correct=res["answer"] == q["gold"],
                                flagged=bool(q["flags"]), reader_variant=a.variant))
    json.dump(dict(kind="meme_reread", model=a.model, variant=a.variant, frozen_questions_sha256=fsha,
                   reread_variants_sha256=L.reread_variants_hash(), reads=n, same_as_inline=same,
                   contexts=expand(a.contexts, "meme_contexts_*.jsonl"), git_commit=os.environ.get("GIT_COMMIT"),
                   slurm_job_id=os.environ.get("SLURM_JOB_ID"), end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),
              open(out[:-4] + ".provenance.json", "w"), indent=1)
    print(f"reads {n}, answers equal to the inline answers {same}; wrote {out}")


def score_episode(qs, answers):
    """qs: the frozen questions of one episode; answers: qid -> answer. Returns per-question records with correct,
    rule and rule_agree: rule is the dependent answer the stated rule gives from the system's OWN root answer (root
    answered after -> rule_if_root_after; before -> rule_if_root_before; unknown -> None, not scored)."""
    root = qs[0]
    assert root["kind"] == "root"
    ra = answers.get(root["qid"])
    out = []
    for q in qs:
        rec = dict(qid=q["qid"], kind=q["kind"], hop=q["hop"], answer=answers.get(q["qid"]), gold=q["gold"],
                   flagged=bool(q["flags"]), root_flagged=bool(root["flags"]), root_answer=ra)
        rec["correct"] = rec["answer"] == q["gold"]
        if q["kind"] == "root":
            rec["rule"] = None
        elif ra == root["second"]:
            rec["rule"] = q["rule_if_root_after"]
        elif ra == root["before"]:
            rec["rule"] = q["rule_if_root_before"]
        else:
            rec["rule"] = None
        rec["rule_agree"] = None if rec["rule"] is None else rec["answer"] == rec["rule"]
        out.append(rec)
    return out


def load_rows(paths):
    """Answer rows (inline or reread); for each (model, embedder, system, episode, qid) the last row wins; inline rows
    count only when their (system, episode) has an episodes row next to them (complete episodes)."""
    rows = {}
    for p in paths:
        complete = None
        b = os.path.basename(p)
        if b.startswith("meme_rows_"):
            ep_file = os.path.join(os.path.dirname(p), b.replace("meme_rows_", "meme_episodes_"))
            complete = done_keys([ep_file])
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                if complete is not None and (r["system"], r["episode"]) not in complete:
                    continue
                rows[(r["model"], r["embedder"], r["system"], r["episode"], r["qid"])] = r
    return rows


def boot_ci(per_ep, stat, n_boot=2000, seed=0):
    """Percentile 95% interval of stat over episodes resampled with replacement (episode = unit)."""
    keys = sorted(per_ep)
    if not keys:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        smp = [per_ep[keys[rng.randrange(len(keys))]] for _ in keys]
        v = stat(smp)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]]


def rate(recs, field, pick):
    xs = [r[field] for r in recs if pick(r) and r[field] is not None]
    return (sum(1 for x in xs if x) / len(xs)) if xs else None, len(xs)


def cmd_summary(a):
    frozen, fsha = load_frozen(a.frozen)
    fq = {e["episode_id"]: e["questions"] for e in frozen["episodes"]}
    rows = load_rows(expand(a.rows, "meme_r*.csv"))
    if not rows:
        sys.exit("no answer rows")
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, "meme_summary" + (("_" + a.label) if a.label else ""))
    for ext in (".json", ".md"):
        if os.path.exists(base + ext):
            sys.exit(f"refused: {base + ext} exists")
    groups = {}
    for (model, enc, system, episode, qid), r in rows.items():
        groups.setdefault((model, system, enc), {}).setdefault(episode, {})[qid] = r["answer"]
    variants = sorted({r["reader_variant"] for r in rows.values()})
    full = {}
    for (model, system, enc), eps in groups.items():
        if system == "FullContext":
            full[model] = eps
    res = []
    for (model, system, enc), eps in sorted(groups.items()):
        missing = [e for e in fq if e not in eps or any(q["qid"] not in eps[e] for q in fq[e])]
        per_ep = {}
        for e, ans in eps.items():
            recs = score_episode(fq[e], ans)
            fa = full.get(model, {}).get(e)
            for rec in recs:
                rec["full_answer"] = fa.get(rec["qid"]) if fa else None
                rec["differs_from_full"] = None if fa is None else rec["answer"] != rec["full_answer"]
                rec["added_error"] = None if fa is None else (rec["full_answer"] == rec["gold"] and not rec["correct"])
            per_ep[e] = recs
        allr = [r for recs in per_ep.values() for r in recs]
        out = dict(model=model, system=system, embedder=enc, episodes=len(per_ep), missing_episodes=len(missing),
                   reader_variants=variants)
        for incl in (False, True):
            sfx = "_incl_flagged" if incl else ""
            ok = (lambda r: True) if incl else (lambda r: not r["flagged"])
            okr = (lambda r: True) if incl else (lambda r: not r["flagged"] and not r["root_flagged"])
            specs = [("root_accuracy", "correct", lambda r: r["kind"] == "root" and ok(r)),
                     ("cascade_accuracy", "correct", lambda r: r["kind"] == "Cas" and ok(r)),
                     ("absence_accuracy", "correct", lambda r: r["kind"] == "Abs" and ok(r)),
                     ("rule_agreement", "rule_agree", lambda r: r["kind"] != "root" and okr(r)),
                     ("rule_agreement_cascade", "rule_agree", lambda r: r["kind"] == "Cas" and okr(r)),
                     ("rule_agreement_absence", "rule_agree", lambda r: r["kind"] == "Abs" and okr(r)),
                     ("differs_from_full_context", "differs_from_full", lambda r: ok(r)),
                     ("added_errors_vs_full_context", "added_error", lambda r: r["kind"] != "root" and ok(r))]
            for name, field, pick in specs:
                v, n = rate(allr, field, pick)
                out[name + sfx] = v
                out[name + sfx + "_n"] = n
                if not incl:
                    out[name + "_ci95"] = boot_ci(per_ep, lambda smp, f=field, p=pick: rate([r for recs in smp for r in recs], f, p)[0])
        out["root_unknown"] = sum(1 for recs in per_ep.values() if recs[0]["answer"] == "unknown")
        res.append(out)
    doc = dict(kind="meme_summary", frozen_questions_sha256=fsha, rows=len(rows), reader_variants=variants,
               bootstrap=dict(unit="episode", resamples=2000, seed=0, interval="percentile 95%"), systems=res)
    json.dump(doc, open(base + ".json", "w"), indent=1)
    lines = ["| model | system | episodes | root acc. | Cascade acc. | Absence acc. | rule agreement | added errors vs full context |",
             "|---|---|---|---|---|---|---|---|"]
    f = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"
    for o in res:
        lines.append(f"| {o['model']} | {o['system']} | {o['episodes']} | {f(o['root_accuracy'])} | {f(o['cascade_accuracy'])} | "
                     f"{f(o['absence_accuracy'])} | {f(o['rule_agreement'])} (n={o['rule_agreement_n']}) | "
                     f"{f(o['added_errors_vs_full_context'])} |")
    open(base + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {base}.json and .md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--model", default="mock", choices=["mock"] + list(L.MODELS))
    r.add_argument("--embedder", default="minilm")
    r.add_argument("--data", required=True)
    r.add_argument("--frozen", default=FROZEN)
    r.add_argument("--systems", default="all")
    r.add_argument("--tag", required=True)
    r.add_argument("--out", default=os.path.join(HERE, "..", "results_llm"))
    r.add_argument("--shard", default=None)
    r.add_argument("--max-episodes", type=int, default=0, help="smoke runs: only the first n episodes")
    r.add_argument("--reader-variant", default="a")
    r.add_argument("--allow-other-data", action="store_true", help="tests only")
    r = sp.add_parser("reread")
    r.add_argument("--contexts", nargs="+", required=True)
    r.add_argument("--model", required=True, choices=["mock"] + list(L.MODELS))
    r.add_argument("--variant", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--label", default="")
    r.add_argument("--frozen", default=FROZEN)
    r = sp.add_parser("summary")
    r.add_argument("--rows", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--label", default="")
    r.add_argument("--frozen", default=FROZEN)
    a = ap.parse_args(argv)
    {"run": cmd_run, "reread": cmd_reread, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
