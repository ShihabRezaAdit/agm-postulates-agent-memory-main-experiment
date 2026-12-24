"""Check of the A-Mem-style re-implementation against the released A-Mem package (agiresearch/A-mem at the commit
fixed in the internal plan; specification approved by the PM on 23 December 2026).

    python llm/package_check_amem.py --model mock --mode debug --seed-start 2003 --cases 2 --tag amem_mock
    python llm/package_check_amem.py --model qwen3-8b --mode debug --seed-start 2003 --cases 2 --tag amem_debug
    python llm/package_check_amem.py --model qwen3-8b --mode test --seed-start 1000 --cases 20 --shard 0/4 --tag amem_test

For every case, each message of the history and the test input is written into (a) a fresh AgenticMemorySystem of
the package (add_note, released control flow unchanged: one note per call, the evolution call when neighbours exist)
and (b) a fresh A-Mem-style store of this project (systems.AMem). Both get the same items: the generator's facts of
the message (one add_note per fact), or the message text for a message that states no fact (design control, as in
the mem0ai check). After each message the harness reads:
  - content events (naming rule): ADD (a new note), UPDATE (a note's content changed), DELETE (a note removed), each
    named by the message that created the note; a message agrees when both multisets are equal;
  - link decisions (naming rule): the links of each new note, as the set of messages that created the linked notes;
    a message agrees when every new note has the same set on both sides. The package's suggested_connections are
    resolved as the package itself cannot: an entry that is a stored note id is that note; an entry that is a
    position ("0" to "4", as the evolution prompt shows neighbours by "memory index") is the neighbour at that
    position of the package's own search; anything else is counted as unresolved and kept as such;
  - reported separately: neighbour tag/context rewrites of the package (update_neighbor) and how many of them hit a
    note that was not among the retrieved neighbours (the released neighbour-selection quirk, kept as released),
    whether the model asked to evolve, malformed replies, and at the end of each case the overlap of the retrieved
    notes (package search against the A-Mem-style retriever, top 10) for the questions of the two persons asked in the
    real-model runs.
Naming rule (PM, 23 December 2026): the real name "A-Mem" requires at least 90% agreement on content events AND at
least 90% agreement on link decisions (llm/package_check_amem_summary.py applies it).

Same model and encoder on both sides: the package's OpenAI client is pointed at the in-process endpoint through
OPENAI_BASE_URL (the package passes no base URL; the OpenAI SDK reads the variable), requests decoded greedily
whatever temperature they ask (the package asks 0.7), JSON format not enforced; the package's Chroma embedding
function is replaced by an adapter around the project encoder (all-MiniLM-L6-v2 at its pinned revision, or a hashed
bag of words for the mock). Offline: ANONYMIZED_TELEMETRY=False (Chroma), Hugging Face offline, dummy API key,
network guard (llm/net_guard.py). The package is installed in its own venv (requirements-amem.txt) from the pinned
commit; the installed commit is checked (direct_url.json) and recorded. The check reads no answers, so it saves no
read contexts.

Outputs in <out>/<tag>/: events_<model>_seeds<a>-<b>[_shard]_pid.jsonl (one line per message, plus a case line with the
retrieval overlap), llm_<...>.jsonl (every request to the endpoint), provenance_<...>.json.
"""
import argparse, datetime, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import determinism  # noqa: F401
import package_check_mem0 as PC

AMEM_COMMIT = "ceffb860f0712bbae97b184d440df62bc910ca8d"     # internal plan, Checks Against the Real Packages
TEST_SEEDS = set(range(1000, 1005))
EVOLVE_MARK = "memory evolution agent"


def offline_env():
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["OPENAI_API_KEY"] = "local-no-key"
    import net_guard
    net_guard.block_dotenv()            # before any package is imported: no .env file is ever read
    net_guard.install()
    return net_guard


def swap_sqlite():
    """Chroma refuses an SQLite older than 3.35.0, and ARCC2's python/3.11.11 has an older one. In this A-Mem code path
    only, before chromadb is first imported, the sqlite3 module is replaced by pysqlite3 (pysqlite3-binary, which ships
    its own SQLite; requirements-amem.txt) when it is installed. Without it the standard module is kept if it is new
    enough, else the run stops. Returns (module name, SQLite version) for the provenance."""
    if "chromadb" in sys.modules:
        raise RuntimeError("swap_sqlite must run before chromadb is imported")
    try:
        import pysqlite3
    except ImportError:
        import sqlite3
        if sqlite3.sqlite_version_info < (3, 35, 0):
            sys.exit(f"stopped: SQLite {sqlite3.sqlite_version} is older than chromadb needs (3.35.0) and pysqlite3 is not "
                     f"installed (pip install -r requirements-amem.txt -c requirements-gpu.lock.txt)")
        return "sqlite3", sqlite3.sqlite_version
    sys.modules["sqlite3"] = pysqlite3
    sys.modules["sqlite3.dbapi2"] = pysqlite3.dbapi2
    return "pysqlite3", pysqlite3.sqlite_version


def installed_commit():
    """Commit of the installed agentic-memory package from pip's direct_url.json (None if not installed from git)."""
    import importlib.metadata as md
    try:
        d = json.loads(md.distribution("agentic-memory").read_text("direct_url.json") or "{}")
    except Exception:
        return None
    return (d.get("vcs_info") or {}).get("commit_id")


def make_adapter(enc):
    import numpy as np
    from chromadb import EmbeddingFunction

    class ProjectEncoder(EmbeddingFunction):
        """Chroma embedding function around the project encoder (replaces the package's SentenceTransformer one)."""
        def __init__(self, *a, **k):
            pass

        def __call__(self, input):
            return [np.asarray(enc.embed(s), dtype=np.float32) for s in input]

        @staticmethod
        def name():
            return "project-encoder"

        def get_config(self):
            return {}

        @staticmethod
        def build_from_config(config):
            return ProjectEncoder()
    return ProjectEncoder


def make_package(model_name, enc):
    import agentic_memory.retrievers as RT
    RT.SentenceTransformerEmbeddingFunction = make_adapter(enc)
    import agentic_memory.memory_system as MS
    MS.ChromaRetriever = RT.ChromaRetriever
    return MS.AgenticMemorySystem(model_name="project-encoder", llm_backend="openai", llm_model=model_name, api_key="local-no-key")


class MockAMemModel(PC.MockPkgModel):
    """Mock for the endpoint with the package's evolution prompt: links the new note to the neighbours about the same
    person (by position, as the prompt shows them); plants, for the tests, dropped links every N calls and
    neighbour rewrites every N calls."""
    def __init__(self, drop_links_every=0, rewrite_every=0):
        super().__init__()
        self.drop_links_every, self.rewrite_every, self.n_evolve = drop_links_every, rewrite_every, 0

    @staticmethod
    def person(text):
        import llm_backend as L
        from world import NAMES
        f = L.parse_text(text.strip())
        if f is not None:
            return f.lits[0][0]
        for w in re.findall(r"[A-Z][a-z]+", text):
            if w in NAMES:
                return NAMES.index(w)
        return None

    def chat(self, messages, max_new_tokens, context=None):
        user = messages[-1]["content"]
        if EVOLVE_MARK not in user:
            return super().chat(messages, max_new_tokens, context)
        self.n_evolve += 1
        new = re.search(r"^\s*content: (.*)$", user, re.M).group(1)
        nbs = re.findall(r"memory index:(\d+)\t.*?memory content: (.*?)\tmemory context:", user)
        p = self.person(new)
        links = [i for i, c in nbs if p is not None and self.person(c) == p]
        if self.drop_links_every and self.n_evolve % self.drop_links_every == 0:
            links = []
        actions = ["strengthen"] if links else []
        ctxs, tags = [], []
        if self.rewrite_every and self.n_evolve % self.rewrite_every == 0 and nbs:
            actions.append("update_neighbor")
            ctxs = [f"rewritten by call {self.n_evolve}" for _ in nbs]
            tags = [[f"tag{self.n_evolve}"] for _ in nbs]
        return json.dumps(dict(should_evolve=bool(actions), actions=actions, suggested_connections=links,
                               tags_to_update=[f"person{p}"], new_context_neighborhood=ctxs, new_tags_neighborhood=tags)), 0, 0


def snapshot(sysm):
    return {k: (n.content, tuple(n.tags) if isinstance(n.tags, list) else n.tags, n.context, tuple(n.links)) for k, n in sysm.memories.items()}


def resolve_links(entries, memories, pre_ids):
    """Package link entries -> (resolved note ids, number unresolved)."""
    ids, bad = [], 0
    for e in entries:
        s = str(e).strip()
        m = re.fullmatch(r"(?:memory index:?\s*)?(\d+)", s)
        if s in memories:
            ids.append(s)
        elif m and int(m.group(1)) < len(pre_ids):
            ids.append(pre_ids[int(m.group(1))])
        else:
            bad += 1
    return ids, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mock", help="mock or a key of llm_backend.MODELS")
    ap.add_argument("--encoder", default=None, help="minilm (default for real models) or hash (default for the mock)")
    ap.add_argument("--mode", default="debug", choices=["debug", "test"])
    ap.add_argument("--seed-start", type=int, default=2003)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--max-messages", type=int, default=0, help="tests only: stop each history after N messages")
    ap.add_argument("--shard", default=None)
    ap.add_argument("--drop-links-every", type=int, default=0, help="tests only (mock)")
    ap.add_argument("--rewrite-every", type=int, default=0, help="tests only (mock)")
    ap.add_argument("--allow-unpinned", action="store_true", help="tests only (mock): the installed package need not be the pinned commit")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results_llm"))
    a = ap.parse_args()
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    if a.mode == "debug" and (set(seeds) & TEST_SEEDS or min(seeds) < 2000):
        sys.exit("refused: debug mode runs only on seeds 2000 and above")
    if a.mode == "test" and not set(seeds) <= TEST_SEEDS:
        sys.exit("refused: test mode allows seeds 1000-1004 only")
    if a.model != "mock" and (a.drop_links_every or a.rewrite_every or a.max_messages or a.allow_unpinned):
        sys.exit("refused: planting options, --max-messages and --allow-unpinned are for mock tests only")
    commit = installed_commit()
    if commit != AMEM_COMMIT and not a.allow_unpinned:
        sys.exit(f"refused: installed agentic-memory commit {commit}, the plan fixes {AMEM_COMMIT}")
    outdir = os.path.abspath(os.path.join(a.out, a.tag))
    os.makedirs(outdir, exist_ok=True)
    sqlite_module, sqlite_version = swap_sqlite()          # before anything imports chromadb
    guard = offline_env()

    import llm_backend as L
    from systems import AMem
    from world import gen_cases, NAMES, QUERY
    from logic import ATTR_LIST
    from retrieval import clear_cache
    from run_llm import parse_shard, git_provenance, versions
    shard = parse_shard(a.shard)
    started = datetime.datetime.now(datetime.timezone.utc)
    stag = f"_shard{shard[0]}of{shard[1]}" if shard else ""
    stem = f"{a.model}_seeds{seeds[0]}-{seeds[-1]}{stag}_pid{os.getpid()}"
    enc = PC.make_encoder(a.encoder or ("hash" if a.model == "mock" else "minilm"))
    backend = MockAMemModel(a.drop_links_every, a.rewrite_every) if a.model == "mock" else L.HFModel(a.model)
    model_name = getattr(backend, "name", a.model)
    ep = PC.Endpoint(backend, os.path.join(outdir, f"llm_{stem}.jsonl"))
    os.environ["OPENAI_BASE_URL"] = ep.url

    cases = [(seed, c) for seed in seeds for c in gen_cases(seed, a.per_class, n_ent=8, p_told=0.6, n_inert=20)][:a.cases]
    if shard:
        cases = [x for i, x in enumerate(cases) if i % shard[1] == shard[0]]
    import importlib.metadata as md
    prov = dict(tag=a.tag, mode=a.mode, model_key=a.model, model_id=model_name, model_revision=getattr(backend, "revision", None),
                encoder=enc.name, package="agentic-memory (agiresearch/A-mem)", package_commit_installed=commit,
                package_commit_pinned=AMEM_COMMIT, chromadb_version=md.version("chromadb"),
                sqlite_module=sqlite_module, sqlite_version=sqlite_version,
                endpoint="in-process 127.0.0.1 via OPENAI_BASE_URL", seeds=seeds, per_class=a.per_class, cases_selected=a.cases,
                shard=a.shard, case_keys=[[s, c["id"]] for s, c in cases], max_messages=a.max_messages,
                planted=dict(drop_links_every=a.drop_links_every, rewrite_every=a.rewrite_every),
                settings=dict(ANONYMIZED_TELEMETRY=os.environ["ANONYMIZED_TELEMETRY"], HF_HUB_OFFLINE=os.environ["HF_HUB_OFFLINE"],
                              package_llm="openai backend, local endpoint, requests decoded greedily (package asks temperature 0.7, max_tokens 1000)",
                              package_embedder="Chroma embedding function replaced by the project encoder adapter",
                              ours="systems.AMem (A-Mem-style base variant)", json_format="not enforced"),
                versions=versions(), host=__import__("socket").gethostname(), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                start_utc=started.isoformat(), argv=sys.argv, **git_provenance())
    prov_path = os.path.join(outdir, f"provenance_{stem}.json")
    json.dump(prov, open(prov_path, "w"), indent=1)
    done = set()
    for p in glob.glob(os.path.join(outdir, f"events_{a.model}_*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("case_complete"):
                done.add((r["seed"], r["case"]))
    fh = open(os.path.join(outdir, f"events_{stem}.jsonl"), "a", encoding="utf-8")
    n = n_c = n_l = 0
    for seed, case in cases:
        if (seed, case["id"]) in done:
            print(f"case seed {seed} id {case['id']}: already complete, skipped")
            continue
        clear_cache()
        pkg = make_package(model_name, enc)
        ours = AMem(enc, case["n_ent"])
        msgs = list(case["hist"]) + [case["msg_phi"]]
        if a.max_messages:
            msgs = msgs[:a.max_messages - 1] + [case["msg_phi"]]
        o_pkg, o_ours = {}, {}
        for i, m in enumerate(msgs):
            items = [t for t, _ in m.facts] or [m.text]
            # package: one add_note per item
            ep.context = dict(seed=seed, case=case["id"], message=i, side="package")
            ep.recent.clear()
            before = snapshot(pkg)
            pkg_links, unresolved, rewrites, outside = [], 0, set(), 0
            for t in items:
                pre = snapshot(pkg)
                pre_ids = pkg.retriever.search(t, 5)["ids"][0] if pkg.memories else []
                nid = pkg.add_note(t)
                post = snapshot(pkg)
                o_pkg.setdefault(nid, i)
                ids, bad = resolve_links(pkg.memories[nid].links, pkg.memories, pre_ids)
                unresolved += bad
                pkg_links.append(sorted({o_pkg[x] for x in ids if x in o_pkg}))
                changed = {k for k in pre if k in post and k != nid and (pre[k][1], pre[k][2]) != (post[k][1], post[k][2])}
                rewrites |= changed
                outside += len(changed - set(pre_ids))
            after = snapshot(pkg)
            e_p = PC.events_from_diff({k: v[0] for k, v in before.items()}, {k: v[0] for k, v in after.items()}, dict(o_pkg), i)
            replies = [r for r in ep.recent if EVOLVE_MARK in r["messages"][-1]["content"]]
            malformed = 0
            evolve = []
            for r in replies:
                try:
                    j = json.loads(r["reply"])
                    evolve.append(dict(should_evolve=j.get("should_evolve"), actions=j.get("actions")))
                except Exception:
                    malformed += 1
            # ours
            nb = {x.id for x in ours.notes}
            b_o = {x.id: x.text for x in ours.notes}
            ours.write(m)
            new = [x for x in ours.notes if x.id not in nb]
            for x in new:
                o_ours[x.id] = i
            e_o = PC.events_from_diff(b_o, {x.id: x.text for x in ours.notes}, dict(o_ours), i)
            ours_links = [sorted({o_ours[l] for l in x.links if l in o_ours}) for x in new]
            agree_c = e_o == e_p
            agree_l = ours_links == pkg_links
            n += 1; n_c += agree_c; n_l += agree_l
            fh.write(json.dumps(dict(seed=seed, case=case["id"], cls=case["cls"], message=i, is_input=(i == len(msgs) - 1),
                                     items=items, package=e_p, ours=e_o, agree_content=agree_c, package_links=pkg_links,
                                     ours_links=ours_links, agree_links=agree_l, unresolved_links=unresolved,
                                     evolution_calls=len(replies), evolution=evolve, malformed=malformed,
                                     neighbour_rewrites=sorted(o_pkg.get(k, -1) for k in rewrites),
                                     rewrites_outside_retrieved=outside), ensure_ascii=False) + "\n")
            fh.flush()
        # retrieval overlap for the questions of the two persons asked in the real-model runs
        ents = [case["entity"], (case["entity"] + 1) % case["n_ent"]]
        k = ours.k_read
        ov = []
        for e in ents:
            for attr in ATTR_LIST:
                q = QUERY[attr].format(E=NAMES[e])
                pk = {o_pkg[x] for x in pkg.retriever.search(q, min(k, len(pkg.memories)))["ids"][0] if x in o_pkg}
                ok = {o_ours[x.id] for x in ours._search(q, k)}
                ov.append(len(pk & ok) / k)
        fh.write(json.dumps(dict(seed=seed, case=case["id"], case_complete=True, messages=len(msgs), retrieval_overlap=sum(ov) / len(ov),
                                 retrieval_k=k, questions=len(ov))) + "\n")
        fh.flush()
        print(f"case seed {seed} id {case['id']} ({case['cls']}): {len(msgs)} messages; running agreement content {n_c}/{n}, links {n_l}/{n}")
    fh.close()
    prov.update(end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), messages=n, agree_content=n_c, agree_links=n_l,
                network_attempts_blocked=len(guard.BLOCKED), blocked_hosts=sorted({h for h, _ in guard.BLOCKED}),
                dotenv_calls_blocked=len(guard.DOTENV_CALLS), dotenv_opens_refused=list(guard.DOTENV_OPENS))
    json.dump(prov, open(prov_path, "w"), indent=1)
    print(f"messages {n}, content agreement {n_c}, link agreement {n_l}; outside connections blocked: {len(guard.BLOCKED)}")


if __name__ == "__main__":
    main()
