"""Check of the Mem0-style re-implementation against the released mem0ai package (version fixed in the internal plan).

    python llm/package_check_mem0.py --model mock --mode debug --seed-start 2003 --cases 2 --tag pkgcheck_mock
    python llm/package_check_mem0.py --model qwen3-8b --mode debug --seed-start 2003 --cases 2 --tag pkgcheck_debug
    python llm/package_check_mem0.py --model qwen3-8b --mode test --seed-start 1000 --cases 20 --shard 0/4 --tag pkgcheck_test

For every case, the history and the test input are written message by message into (a) a fresh mem0ai Memory
(Memory.add with infer=True: the released fact-extraction and update prompts and control flow, unchanged) and (b) a
fresh Mem0-style store of this project (llm_backend.LLMMem0, the system of the real-model runs). After each message
the write events of both are read off the store: ADD (a new memory), UPDATE (a stored memory changed), DELETE (a
stored memory removed); NONE means no change. Each event is identified by the message that created the memory it
touches, so the two stores can be compared although their memory texts and ids differ. A message agrees when both
sides produce the same multiset of events. The share of agreeing messages is the event agreement of the internal
plan (naming rule: a real name in the paper only at 90% or more; a naming rule, not a stopping rule).

Same model on both sides: both send their requests to one OpenAI-compatible endpoint. By default the harness starts
that endpoint itself, inside this process, on 127.0.0.1, serving the project's model wrapper (the same weights,
chat template with thinking off and greedy decoding as the real-model runs); --llm-url uses an external endpoint
instead (for example a local vLLM server). Same encoder on both sides: one encoder object (all-MiniLM-L6-v2 at its
pinned revision, or a hashed bag-of-words encoder for the mock) is used by the Mem0-style store and, through an
adapter in place of the package's embedder, by the package. The package's vector store is a local Qdrant folder.

Offline: MEM0_TELEMETRY=False (the package's PostHog telemetry is otherwise on by default), MEM0_DIR inside the
output folder, HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1, a dummy API key, and a network guard (llm/net_guard.py)
that refuses every connection to a host other than this machine. Refused attempts are counted in the provenance.

Both sides use mem0ai's released update message (llm/mem0_released.py, verbatim) and read the reply as the package
does; the re-implementation gets the generator's facts where the package extracts facts with the model, so each
message also records the package's extracted facts and whether they match the facts given to the re-implementation
(same literal by the project's template parser, or the same text up to case and punctuation): the summary reports
the agreement on those messages separately (write step alone). Malformed replies (not valid JSON) are counted per
side; JSON format is not enforced on either side.

Outputs in <out>/<tag>/: events_<model>_seeds<a>-<b>[_shard]_pid.jsonl (one line per message: both event lists,
the package's extracted facts, the facts given to the re-implementation, facts_match, malformed replies per side,
agreement), llm_<...>.jsonl (every request to the endpoint), and provenance_<...>.json. Summary:
llm/package_check_summary.py --tag <tag>.
"""
import argparse, datetime, gc, json, os, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import determinism  # noqa: F401
MEM0_VERSION = "1.0.0"      # internal plan, Checks Against the Real Packages
TEST_SEEDS = set(range(1000, 1005))


def offline_env(outdir):
    os.environ["MEM0_TELEMETRY"] = "False"
    os.environ["MEM0_DIR"] = os.path.join(outdir, "mem0_home")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.pop("OPENAI_API_KEY", None)
    os.makedirs(os.environ["MEM0_DIR"], exist_ok=True)
    import net_guard
    net_guard.block_dotenv()            # before any package is imported: no .env file is ever read
    net_guard.install()
    return net_guard


# ---------------------------------------------------------------- encoders
class HashEmb:
    """Mock encoder: hashed bag of words, 384 dimensions, unit length (no download, deterministic)."""
    name, dims = "hash384", 384

    def __init__(self):
        self.cache = {}

    def embed(self, s):
        import hashlib, re
        import numpy as np
        if s not in self.cache:
            v = np.zeros(self.dims)
            for w in re.findall(r"[a-z0-9]+", s.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dims] += 1.0
            n = np.linalg.norm(v)
            self.cache[s] = v / n if n else v
        return self.cache[s]

    @staticmethod
    def sim(q, d):
        return float(q @ d)


def make_encoder(key):
    if key == "hash":
        return HashEmb()
    from run_llm import STEmb
    e = STEmb(key)
    e.dims = e.m.get_sentence_embedding_dimension()
    return e


# ---------------------------------------------------------------- models behind the endpoint
def hf_chat(hfm, messages, max_new_tokens):
    """Generation with the project's HFModel for a list of chat messages (system and user), as in HFModel.__call__:
    chat template with the model's template arguments (thinking off for Qwen3), greedy decoding."""
    import torch
    import llm_backend as L
    text = hfm.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **hfm.template_kw)
    enc = hfm.tok(text, return_tensors="pt", add_special_tokens=False).to(hfm.model.device)
    with torch.no_grad():
        out = hfm.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=hfm.tok.pad_token_id or hfm.tok.eos_token_id)
    gen = out[0, enc["input_ids"].shape[1]:]
    return L._THINK.sub("", hfm.tok.decode(gen, skip_special_tokens=True)).strip(), int(enc["input_ids"].shape[1]), int(gen.shape[0])


class MockPkgModel:
    """Mock for the endpoint: answers the package's fact-extraction and update prompts and the project's update
    prompt through the exact reasoner (via llm_backend.MockModel). Tests only."""
    name, revision = "mock", "none"

    def __init__(self, flip_every=0, malformed_every=0):
        import llm_backend as L
        self.L, self.m, self.flip_every, self.malformed_every, self.n_update = L, L.MockModel(), flip_every, malformed_every, 0

    def chat(self, messages, max_new_tokens, context=None):
        import re
        L = self.L
        user = messages[-1]["content"]
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        if "Personal Information Organizer" in system:                  # package fact extraction
            text = user.split("user:", 1)[1].strip() if "user:" in user else user
            facts = [s.strip() + "." for s in re.split(r"(?<=[.!?])\s+", text) if s.strip(" .")]
            facts = [f[:-1] if f.endswith("..") else f for f in facts]
            return json.dumps({"facts": facts}), 0, 0
        if "smart memory manager" in user:                               # released update message (both sides)
            reply = json.loads(self.m._answer(user))
            if (context or {}).get("side") == "package":
                self.n_update += 1
                if self.flip_every and self.n_update % self.flip_every == 0:   # planted disagreement for the tests
                    reply["memory"] = [dict(e, event="NONE") if e["event"] == "ADD" else e for e in reply["memory"]]
                if self.malformed_every and self.n_update % self.malformed_every == 0:   # planted malformed reply
                    return "Here is the updated memory: " + json.dumps(reply), 0, 0
            return json.dumps(reply), 0, 0
        return "{}", 0, 0


class Endpoint:
    """OpenAI-compatible chat-completions endpoint on 127.0.0.1 serving one model, one request at a time; every
    request and reply is logged. Requests are decoded greedily whatever temperature they ask for."""
    def __init__(self, backend, log_path):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        self.backend, self.lock, self.log = backend, threading.Lock(), open(log_path, "a", encoding="utf-8")
        ep = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                msgs = body.get("messages", [])
                max_new = int(body.get("max_tokens") or 2000)
                with ep.lock:
                    t0 = time.perf_counter()
                    if isinstance(ep.backend, MockPkgModel):
                        text, n_in, n_out = ep.backend.chat(msgs, max_new, dict(ep.context))
                    else:
                        text, n_in, n_out = hf_chat(ep.backend, msgs, max_new)
                    dt = time.perf_counter() - t0
                    rec = dict(context=dict(ep.context), messages=msgs, max_tokens=max_new,
                               temperature=body.get("temperature"), response_format=body.get("response_format"),
                               reply=text, prompt_tokens=n_in, new_tokens=n_out, seconds=round(dt, 4))
                    ep.recent.append(rec)
                    ep.log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ep.log.flush()
                out = json.dumps({"id": "local", "object": "chat.completion", "created": int(time.time()), "model": body.get("model", ""),
                                  "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.context, self.recent = {}, []
        # One serving thread, requests handled one at a time (they were serialised by ep.lock already): every model
        # call runs on the same thread, instead of a new thread per request (host memory growth on ARCC2, job 4332868).
        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


class EndpointModel:
    """The project's model interface (llm_backend.CallLog) on top of an OpenAI-compatible endpoint, so that the
    Mem0-style store is driven by exactly the same served model as the package."""
    def __init__(self, url, model_name):
        import llm_backend as L
        from openai import OpenAI
        self.log = L.CallLog()
        self.client, self.model_name = OpenAI(base_url=url, api_key="local-no-key"), model_name

    def __getattr__(self, k):
        return getattr(self.log, k)

    def __call__(self, prompt, max_new_tokens=256, kind="decision"):
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(model=self.model_name, messages=[{"role": "user", "content": prompt}],
                                                max_tokens=max_new_tokens, temperature=0.0)
        self.log.log(kind, time.perf_counter() - t0, r.usage.prompt_tokens, r.usage.completion_tokens)
        return r.choices[0].message.content or ""


def memory_line():
    """Host memory of this process (Linux /proc): resident set now, its peak, and the number of threads."""
    st = {}
    try:
        for line in open("/proc/self/status"):
            k, _, v = line.partition(":")
            st[k] = v.strip()
    except OSError:
        return "RSS n/a"
    mb = lambda k: int(st.get(k, "0 kB").split()[0]) // 1024
    return f"RSS {mb('VmRSS')} MB, peak {mb('VmHWM')} MB, threads {st.get('Threads', '?')}"


# ---------------------------------------------------------------- the two stores
def quiet_telemetry():
    """mem0ai 1.0.0 builds a new PostHog client (with its own background thread, never shut down) for every telemetry
    event: on every add, search and get_all. With MEM0_TELEMETRY=False each client is disabled and sends nothing, but the
    threads and clients pile up (about 565 threads per case in the mock). Every client the package asks for is replaced
    by one shared client that is disabled, synchronous (no background thread) and never sends. Telemetry has no effect
    on memories or replies, so the package's results are unchanged. Call before the first Memory is built."""
    import mem0.memory.telemetry as T
    if T.MEM0_TELEMETRY:
        raise RuntimeError("MEM0_TELEMETRY must be False before mem0 is imported")
    if getattr(T, "_pkgcheck_shared", None) is None:
        T._pkgcheck_shared = T.Posthog(project_api_key=T.PROJECT_API_KEY, host=T.HOST, disabled=True, sync_mode=True, send=False)
        T.Posthog = lambda *a, **k: T._pkgcheck_shared
    return T._pkgcheck_shared


def close_package_memory(m):
    """Releases one case's Memory: both local Qdrant clients (the store and the package's telemetry collection), the
    SQLite history database, and the object itself."""
    for vs in (getattr(m, "vector_store", None), getattr(m, "_telemetry_vector_store", None)):
        try:
            vs.client.close()
        except Exception:
            pass
    try:
        m.db.close()
    except Exception:
        pass


def make_package_memory(url, model_name, enc, folder):
    from mem0 import Memory
    import mem0
    quiet_telemetry()
    assert mem0.__version__ == MEM0_VERSION or __import__("importlib.metadata").metadata.version("mem0ai") == MEM0_VERSION, \
        "mem0ai version differs from the internal plan"
    cfg = {
        "llm": {"provider": "vllm", "config": {"model": model_name, "vllm_base_url": url, "api_key": "local-no-key",
                                                "temperature": 0.0}},
        # embedder replaced right after construction by the shared encoder (adapter below); the OpenAI client it
        # builds points at the local endpoint and is never called
        "embedder": {"provider": "openai", "config": {"api_key": "local-no-key", "openai_base_url": url, "embedding_dims": enc.dims}},
        "vector_store": {"provider": "qdrant", "config": {"path": os.path.join(folder, "qdrant"), "collection_name": "pkgcheck",
                                                          "embedding_model_dims": enc.dims, "on_disk": False}},
        "history_db_path": os.path.join(folder, "history.db"),
    }
    m = Memory.from_config(cfg)
    m.embedding_model.embed = lambda text, memory_action=None: [float(x) for x in enc.embed(text)]
    return m


def package_store(m):
    res = m.get_all(user_id="world", limit=100000)
    items = res["results"] if isinstance(res, dict) else res
    return {x["id"]: (x["memory"], x.get("updated_at")) for x in items}


def events_from_diff(before, after, origin, msg_index):
    """Multiset of events between two store snapshots {key: (text, stamp)}: ADD (new key), DELETE (key gone),
    UPDATE (text or stamp changed); targets named by the message that created the memory."""
    ev = []
    for k in after:
        if k not in before:
            origin[k] = msg_index
            ev.append(("ADD", msg_index))
        elif after[k] != before[k]:
            ev.append(("UPDATE", origin[k]))
    for k in before:
        if k not in after:
            ev.append(("DELETE", origin[k]))
    return sorted(ev)


def ours_store(s):
    return {n.id: (n.text, n.t) for n in s.notes}


def package_facts(reply):
    """Facts from the package's fact-extraction reply, read as mem0ai 1.0.0 reads them (remove_code_blocks, then
    json.loads(...)["facts"], falling back to extract_json); None when the package could not read them."""
    import mem0_released as R
    try:
        r = R.remove_code_blocks(reply)
        if not r.strip():
            return []
        try:
            return list(json.loads(r)["facts"])
        except json.JSONDecodeError:
            return list(json.loads(R.extract_json(r))["facts"])
    except Exception:
        return None


def fact_key(t):
    """Comparable form of a fact: its literal when the project's template parser reads it, else the text in lower
    case without punctuation."""
    import re
    import llm_backend as L
    f = L.parse_text(str(t))
    return ("literal", f.key()) if f is not None else ("text", " ".join(re.sub(r"[^\w\s]", " ", str(t).lower()).split()))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mock", help="mock or a key of llm_backend.MODELS")
    ap.add_argument("--encoder", default=None, help="minilm (default for real models) or hash (default for the mock)")
    ap.add_argument("--mode", default="debug", choices=["debug", "test"])
    ap.add_argument("--seed-start", type=int, default=2003)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--cases", type=int, default=20, help="first N cases of the case list, over the seeds in order")
    ap.add_argument("--max-messages", type=int, default=0, help="tests only: stop each history after N messages")
    ap.add_argument("--shard", default=None, help="i/N over the selected cases")
    ap.add_argument("--llm-url", default=None, help="external OpenAI-compatible endpoint; default: in-process endpoint")
    ap.add_argument("--flip-every", type=int, default=0, help="tests only (mock): plant a disagreement every N package updates")
    ap.add_argument("--malformed-every", type=int, default=0, help="tests only (mock): plant a malformed package reply every N updates")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results_llm"))
    a = ap.parse_args()
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    if a.mode == "debug" and (set(seeds) & TEST_SEEDS or min(seeds) < 2000):
        sys.exit("refused: debug mode runs only on seeds 2000 and above")
    if a.mode == "test" and not set(seeds) <= TEST_SEEDS:
        sys.exit("refused: test mode allows seeds 1000-1004 only")
    if a.model != "mock" and (a.flip_every or a.max_messages or a.malformed_every):
        sys.exit("refused: --flip-every and --max-messages are for mock tests only")
    outdir = os.path.abspath(os.path.join(a.out, a.tag))
    os.makedirs(outdir, exist_ok=True)
    guard = offline_env(outdir)

    import llm_backend as L
    from world import gen_cases
    from retrieval import clear_cache
    from run_llm import parse_shard, git_commit, versions
    shard = parse_shard(a.shard)
    started = datetime.datetime.now(datetime.timezone.utc)
    stag = f"_shard{shard[0]}of{shard[1]}" if shard else ""
    stem = f"{a.model}_seeds{seeds[0]}-{seeds[-1]}{stag}_pid{os.getpid()}"
    enc = make_encoder(a.encoder or ("hash" if a.model == "mock" else "minilm"))
    backend = MockPkgModel(a.flip_every, a.malformed_every) if a.model == "mock" else L.HFModel(a.model)
    model_name = getattr(backend, "name", a.model)
    ep = None
    if a.llm_url:
        url = a.llm_url
    else:
        ep = Endpoint(backend, os.path.join(outdir, f"llm_{stem}.jsonl"))
        url = ep.url
    ours_llm = EndpointModel(url, model_name)

    cases = []
    for seed in seeds:
        for c in gen_cases(seed, a.per_class, n_ent=8, p_told=0.6, n_inert=20):
            cases.append((seed, c))
    cases = cases[:a.cases]
    if shard:
        cases = [x for i, x in enumerate(cases) if i % shard[1] == shard[0]]
    import mem0, importlib.metadata as md
    prov = dict(tag=a.tag, mode=a.mode, model_key=a.model, model_id=model_name, model_revision=getattr(backend, "revision", None),
                encoder=enc.name, mem0ai_version=md.version("mem0ai"), endpoint=("external " + url) if a.llm_url else "in-process 127.0.0.1",
                seeds=seeds, per_class=a.per_class, cases_selected=a.cases, shard=a.shard, case_keys=[[s, c["id"]] for s, c in cases],
                max_messages=a.max_messages, flip_every=a.flip_every,
                settings=dict(MEM0_TELEMETRY=os.environ["MEM0_TELEMETRY"], MEM0_DIR=os.environ["MEM0_DIR"],
                              HF_HUB_OFFLINE=os.environ["HF_HUB_OFFLINE"], TRANSFORMERS_OFFLINE=os.environ["TRANSFORMERS_OFFLINE"],
                              package_llm="provider vllm, local endpoint, temperature 0 (decoded greedily), released max_tokens 2000",
                              package_embedder="shared encoder through an adapter", vector_store="qdrant, local folder per case",
                              ours="llm_backend.LLMMem0 (Mem0-style of the real-model runs: released update message, generator facts), decision limit %s tokens" % L.LLMMem0.decision_tokens,
                              json_format="not enforced on either side (in-process endpoint)"),
                versions=versions(), git_commit=git_commit(), prompt_sha256=L.prompt_hash(), host=__import__("socket").gethostname(),
                slurm_job_id=os.environ.get("SLURM_JOB_ID"), start_utc=started.isoformat(), argv=sys.argv)
    prov_path = os.path.join(outdir, f"provenance_{stem}.json")
    json.dump(prov, open(prov_path, "w"), indent=1)
    ev_path = os.path.join(outdir, f"events_{stem}.jsonl")
    done = set()
    for p in __import__("glob").glob(os.path.join(outdir, f"events_{a.model}_*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("case_complete"):
                done.add((r["seed"], r["case"]))
    fh = open(ev_path, "a", encoding="utf-8")
    n_msgs = n_agree = 0
    for seed, case in cases:
        if (seed, case["id"]) in done:
            print(f"case seed {seed} id {case['id']}: already complete, skipped")
            continue
        clear_cache()
        folder = os.path.join(outdir, "stores", f"{a.model}_seed{seed}_case{case['id']}_{os.getpid()}")
        os.makedirs(folder, exist_ok=True)
        pkg = make_package_memory(url, model_name, enc, folder)
        s = L.LLMMem0(enc, case["n_ent"])
        s.llm, s.name = ours_llm, "Mem0-style"
        msgs = list(case["hist"]) + [case["msg_phi"]]
        if a.max_messages:
            msgs = msgs[:a.max_messages - 1] + [case["msg_phi"]]
        o_pkg, o_ours = {}, {}
        import mem0_released as R
        for i, m in enumerate(msgs):
            if ep is not None:
                ep.recent.clear()
                ep.context = dict(seed=seed, case=case["id"], message=i, side="ours")
            b_o, bad0 = ours_store(s), s.bad_json
            s.write(m)
            e_o = events_from_diff(b_o, ours_store(s), o_ours, i)
            ours_malformed = s.bad_json - bad0
            if ep is not None:
                ep.context = dict(seed=seed, case=case["id"], message=i, side="package")
            b_p = package_store(pkg)
            ret = pkg.add([{"role": "user", "content": m.text}], user_id="world", infer=True)
            e_p = events_from_diff(b_p, package_store(pkg), o_pkg, i)
            ret_ev = sorted(r["event"] for r in (ret.get("results", []) if isinstance(ret, dict) else ret))
            pk = [r for r in (ep.recent if ep is not None else []) if r["context"].get("side") == "package"]
            fx = [r for r in pk if r["messages"] and r["messages"][0]["role"] == "system"]
            up = [r for r in pk if "smart memory manager" in r["messages"][-1]["content"]]
            pfacts = package_facts(fx[0]["reply"]) if fx else None
            ours_facts = [t for t, _ in m.facts] or [m.text]
            facts_match = pfacts is not None and sorted(map(fact_key, pfacts)) == sorted(map(fact_key, ours_facts))
            pkg_malformed = sum(1 for r in up if R.parse_update_reply(r["reply"], 0)[1]) + (1 if fx and pfacts is None else 0)
            agree = e_o == e_p
            n_msgs += 1
            n_agree += agree
            fh.write(json.dumps(dict(seed=seed, case=case["id"], cls=case["cls"], message=i, is_input=(i == len(msgs) - 1),
                                     text=m.text, gold_facts=[t for t, _ in m.facts], facts_given_to_reimplementation=ours_facts,
                                     package_facts=pfacts, facts_match=facts_match, ours=e_o, package=e_p,
                                     package_returned_events=ret_ev, ours_malformed=ours_malformed, package_malformed=pkg_malformed,
                                     package_update_called=bool(up), agree=agree), ensure_ascii=False) + "\n")
            fh.flush()
            if (i + 1) % 50 == 0:
                print(f"  seed {seed} case {case['id']} message {i + 1}/{len(msgs)}: {memory_line()}", flush=True)
        fh.write(json.dumps(dict(seed=seed, case=case["id"], case_complete=True, messages=len(msgs))) + "\n")
        fh.flush()
        close_package_memory(pkg)
        del pkg, s
        ours_llm.log.records.clear()            # per-call timing of our side is not used by the check
        if hasattr(backend, "records"):
            backend.records.clear()
        gc.collect()
        print(f"case seed {seed} id {case['id']} ({case['cls']}): {len(msgs)} messages done; running agreement {n_agree}/{n_msgs}; "
              f"{memory_line()}", flush=True)
    fh.close()
    prov.update(end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), messages=n_msgs, agreeing=n_agree,
                host_memory_at_end=memory_line(),
                network_attempts_blocked=len(guard.BLOCKED), blocked_hosts=sorted({h for h, _ in guard.BLOCKED}),
                dotenv_calls_blocked=len(guard.DOTENV_CALLS), dotenv_opens_refused=list(guard.DOTENV_OPENS))
    json.dump(prov, open(prov_path, "w"), indent=1)
    print(f"messages {n_msgs}, agreeing {n_agree}; outside connections blocked: {len(guard.BLOCKED)} {sorted({h for h, _ in guard.BLOCKED})}")


if __name__ == "__main__":
    main()
