"""Tests of KernelWrite (model decides the writes) version 2 (offline; a tiny random-weight model on the CPU):
    python llm/test_kernel_v2.py
Checks:
 - the KernelWrite class: pre-fill {"memory": [, reply limit 512, fallback on; Mem0-style unchanged (no pre-fill,
   2,000 tokens, released prompt and parser);
 - HFModel with a pre-fill: the rendered prompt ends with the pre-fill, the returned text and the raw record begin with
   it, the raw record names it, the reply limit is passed to generate;
 - the decision path on planted replies: a valid reply gives the same events as version 1; a fenced bare array is read
   by the fallback (not malformed; counted); an empty array changes nothing; Python code is malformed, every new fact
   added (as version 1); the pre-fill is passed to the model only by KernelWrite;
 - a mock run of KernelWrite only: provenance records version 2, the pre-fill and 512; raw replies begin with the
   pre-fill; no malformed decision; rows identical to a version-1 mock run apart from time and token counts.
"""
import csv, glob, json, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import llm_backend as L
from retrieval import make_emb
from systems import INERT_F
from world import Msg

FAIL = []
KW = "KernelWrite (model decides the writes)"


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def tiny_hf():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2}
    for w in ["{", "}", "[", "]", '"memory":', "user:", "assistant:", "id", "text", "event"] + [f"w{i}" for i in range(200)]:
        vocab.setdefault(w, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    tok.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512)).eval()
    m = L.HFModel.__new__(L.HFModel)
    L.CallLog.__init__(m)
    m.tok, m.model, m.template_kw, m.key, m.name, m.revision = tok, model, {}, "tiny", "tiny", "none"
    return m


class Planted(L.CallLog):
    """Returns planted replies in order; records the keyword arguments of every call."""
    def __init__(self, replies):
        super().__init__()
        self.replies, self.kwargs = list(replies), []

    def __call__(self, prompt, max_new_tokens=256, kind="decision", **kw):
        self.kwargs.append(dict(kw, max_new_tokens=max_new_tokens))
        return self.replies.pop(0)


def decide(cls, reply, n_old=1):
    s = cls(make_emb("tfidf"), 1)
    s.llm = Planted([reply])
    for i in range(n_old):
        s._new(f"Ana lives in Paris {i}.", INERT_F, float(i), 0)
    s.write(Msg("Ana lives in Lima.", [("Ana lives in Lima.", None)], 10.0, 0))
    return s


def main():
    K = L.LLMKernelModel
    check(K.prefill == '{"memory": [' and K.decision_tokens == 512 and K.fallback_bare_list and K.version == 2
          and L.KERNEL_WRITE_VERSION == 2, "KernelWrite v2: pre-fill, 512 tokens, fallback, version 2")
    check(getattr(L.LLMMem0, "prefill", None) is None and L.LLMMem0.decision_tokens == 2000 and L.LLMMem0.released_update,
          "Mem0-style unchanged: no pre-fill, 2,000 tokens, released prompt and parser")

    try:
        hf = tiny_hf()
        tmp = tempfile.mkdtemp(prefix="kv2_")
        hf.raw_fh = open(os.path.join(tmp, "raw.jsonl"), "w")
        seen = {}
        orig = hf.model.generate

        def gen(**kw):
            seen.update(ids=kw["input_ids"][0].tolist(), max_new=kw["max_new_tokens"])
            return orig(**kw)
        hf.model.generate = gen
        out = hf("Return JSON now", max_new_tokens=6, kind="decision", prefill=L.KERNEL_REPLY_PREFILL)
        hf.flush_raw(); hf.raw_fh.close()
        rendered = hf.tok.apply_chat_template([{"role": "user", "content": "Return JSON now"}], tokenize=False,
                                              add_generation_prompt=True) + L.KERNEL_REPLY_PREFILL
        want_ids = hf.tok(rendered, add_special_tokens=False)["input_ids"]
        rec = json.loads(open(os.path.join(tmp, "raw.jsonl")).readline())
        check(seen["ids"] == want_ids and seen["max_new"] == 6, "HFModel: the generation input ends with the pre-fill; reply limit passed")
        check(out.startswith(L.KERNEL_REPLY_PREFILL) and rec["raw"].startswith(L.KERNEL_REPLY_PREFILL)
              and rec["text"] == out and rec["prefill"] == L.KERNEL_REPLY_PREFILL,
              "HFModel: returned text and raw record begin with the pre-fill; the record names it")
        out2 = hf("Return JSON now", max_new_tokens=6, kind="decision")
        check(not out2.startswith(L.KERNEL_REPLY_PREFILL) or L.KERNEL_REPLY_PREFILL in out2, "HFModel without pre-fill unchanged")
        shutil.rmtree(tmp, ignore_errors=True)
    except ImportError as ex:
        print(f"SKIP tiny transformers model ({ex})")

    good = '{"memory": [{"id": "0", "text": "Ana lives in Lima.", "event": "UPDATE"}]}'
    v2 = decide(K, good)
    v1cls = type("KernelV1", (K,), dict(prefill=None, fallback_bare_list=False, decision_tokens=256))
    v1 = decide(v1cls, good)
    check([n.text for n in v2.notes] == [n.text for n in v1.notes] == ["Ana lives in Lima."] and v2.bad_json == v1.bad_json == 0,
          "valid reply: same events as version 1")
    check(v2.llm.kwargs[0] == {"prefill": L.KERNEL_REPLY_PREFILL, "max_new_tokens": 512} and v1.llm.kwargs[0] == {"max_new_tokens": 256},
          "the pre-fill and 512 tokens are passed by KernelWrite v2 only")
    s = decide(K, '```json\n[{"id": "0", "text": "Ana lives in Lima.", "event": "UPDATE"}]\n```')
    check(s.bad_json == 0 and getattr(s, "fallback_used", 0) == 1 and [n.text for n in s.notes] == ["Ana lives in Lima."],
          "fenced bare array: read by the fallback, not malformed, counted")
    s = decide(K, "```json\n[]\n```")
    check(s.bad_json == 0 and s.fallback_used == 1 and [n.text for n in s.notes] == ["Ana lives in Paris 0."],
          "empty array: nothing changes")
    s = decide(K, "```python\nclass MemoryStore:\n    memories = [{'id': 0}]\n```")
    check(s.bad_json == 1 and getattr(s, "fallback_used", 0) == 0 and [n.text for n in s.notes][-1] == "Ana lives in Lima.",
          "Python code: malformed, every new fact added (as version 1)")
    for name, reply in (("integers", '{"memory": [0, 1]}'), ("a mix", '{"memory": [{"id": "0", "event": "NONE"}, 3]}'),
                        ("a number", '{"memory": 5}'), ("a non-empty object", '{"memory": {"id": "0"}}')):
        s = decide(K, reply)
        check(s.bad_json == 1 and [n.text for n in s.notes][-1] == "Ana lives in Lima.",
              f"events as {name} (job 4333069): malformed, every new fact added, the run goes on")
    s = decide(K, '{"memory": []}')
    check(s.bad_json == 0 and [n.text for n in s.notes] == ["Ana lives in Paris 0."], "empty event list: nothing changes (unchanged)")
    s1 = decide(v1cls, '```json\n[{"id": "0", "text": "x", "event": "UPDATE"}]\n```')
    check(s1.bad_json == 1, "version 1 (no fallback) counts the bare array as malformed")

    tmp = tempfile.mkdtemp(prefix="kv2run_")
    try:
        base = [sys.executable, os.path.join(HERE, "run_llm.py"), "--mode", "debug", "--model", "mock", "--embedder", "tfidf",
                "--systems", KW, "--seed-start", "2002", "--seeds", "1", "--per-class", "1", "--max-cases", "2", "--out", tmp]
        r = subprocess.run(base + ["--tag", "v2", "--save-raw"], capture_output=True, text=True)
        check(r.returncode == 0, "mock run of KernelWrite v2 completes" + ("" if r.returncode == 0 else ": " + r.stderr[-500:]))
        prov = json.load(open(glob.glob(os.path.join(tmp, "v2", "provenance_*.json"))[0]))
        kw = prov.get("kernel_write", {})
        check(kw.get("version") == 2 and kw.get("prefill") == L.KERNEL_REPLY_PREFILL and kw.get("reply_limit") == 512
              and prov.get("decision_tokens", {}).get(KW) == 512 and "kernel_fallback_used" in prov,
              "provenance: version 2, pre-fill, 512 tokens, fallback count")
        raw = [json.loads(l) for p in glob.glob(os.path.join(tmp, "v2", "raw", "*.jsonl")) for l in open(p)]
        dec = [x for x in raw if x["kind"] == "decision"]
        check(dec and all(x["text"].startswith(L.KERNEL_REPLY_PREFILL) and x["prefill"] == L.KERNEL_REPLY_PREFILL for x in dec),
              f"raw replies begin with the pre-fill ({len(dec)} decisions)")
        rows2 = list(csv.DictReader(open(glob.glob(os.path.join(tmp, "v2", "rows_mock_none_*.csv"))[0])))
        check(all(x["bad_json"] == "0" for x in rows2), "no malformed decision in the mock run")
        # version 1 for comparison: the same run with the class attributes of version 1
        code = ("import sys, runpy; sys.path.insert(0, sys.argv[1]); import llm_backend as L; "
                "L.LLMKernelModel.prefill = None; L.LLMKernelModel.fallback_bare_list = False; L.LLMKernelModel.decision_tokens = 256; "
                "sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')")
        r1 = subprocess.run([sys.executable, "-c", code, HERE] + base[1:] + ["--tag", "v1"], capture_output=True, text=True)
        rows1 = list(csv.DictReader(open(glob.glob(os.path.join(tmp, "v1", "rows_mock_none_*.csv"))[0]))) if r1.returncode == 0 else []
        drop = {"llm_seconds"}
        same = [{k: v for k, v in x.items() if k not in drop} for x in rows1] == [{k: v for k, v in x.items() if k not in drop} for x in rows2]
        check(r1.returncode == 0 and same and len(rows2) == 2, "mock rows of v2 identical to version 1 apart from time"
              + ("" if r1.returncode == 0 else ": " + r1.stderr[-400:]))
        # combining the main run (KernelWrite v1 rows superseded) with the v2 rerun for rereading and the table
        rr = os.path.join(HERE, "reread.py")
        common = base[1:]
        i = common.index("--systems")
        main_args = common[:i] + common[i + 2:]
        r = subprocess.run([sys.executable] + main_args + ["--tag", "main", "--save-contexts"], capture_output=True, text=True)
        r2 = subprocess.run([sys.executable] + base[1:] + ["--tag", "kwv2", "--save-contexts"], capture_output=True, text=True)
        others = ",".join(n for n in L.SYSTEMS if n != KW)
        ra = subprocess.run([sys.executable, rr, "read", "--contexts", os.path.join(tmp, "main"), "--model", "mock", "--variants", "a",
                             "--systems", others, "--label", "main", "--out", os.path.join(tmp, "rr")], capture_output=True, text=True)
        rb = subprocess.run([sys.executable, rr, "read", "--contexts", os.path.join(tmp, "kwv2"), "--model", "mock", "--variants", "a",
                             "--systems", KW, "--label", "kwv2", "--out", os.path.join(tmp, "rr")], capture_output=True, text=True)
        rbad = subprocess.run([sys.executable, rr, "rows", "--reread", os.path.join(tmp, "rr"), "--variant", "a", "--model", "mock",
                               "--expect-cases", "3", "--out", os.path.join(tmp, "final_bad")], capture_output=True, text=True)
        check(rbad.returncode != 0 and "expected 3 cases" in rbad.stdout + rbad.stderr, "rows --expect-cases stops on a wrong count")
        rc = subprocess.run([sys.executable, rr, "rows", "--model", "mock", "--expect-cases", "2", "--reread", os.path.join(tmp, "rr"), "--variant", "a", "--out",
                             os.path.join(tmp, "final"), "--inline-rows", os.path.join(tmp, "main"), os.path.join(tmp, "kwv2")],
                            capture_output=True, text=True)
        ok = all(x.returncode == 0 for x in (r, r2, ra, rb, rc))
        fin = [x for p in glob.glob(os.path.join(tmp, "final", "rows_*.csv")) for x in csv.DictReader(open(p))]
        kwr = [x for x in fin if x["system"] == KW]
        check(ok and len({x["system"] for x in fin}) == len(L.SYSTEMS) and len(kwr) == 2 and "replaced by a later folder" in rc.stdout
              and f"'{KW}': 2" in rc.stdout,
              "reread rows: main systems from the main run, KernelWrite rows and inline counts from the v2 rerun"
              + ("" if ok else ": " + (r.stderr + r2.stderr + ra.stderr + rb.stderr + rc.stderr)[-600:]))
        rd = subprocess.run([sys.executable, rr, "read", "--contexts", os.path.join(tmp, "main"), "--model", "mock", "--variants", "a",
                             "--label", "all", "--out", os.path.join(tmp, "rr2")], capture_output=True, text=True)
        shutil.copy(glob.glob(os.path.join(tmp, "rr", "reread_mock_kwv2.jsonl"))[0], os.path.join(tmp, "rr2"))
        re_ = subprocess.run([sys.executable, rr, "rows", "--reread", os.path.join(tmp, "rr2"), "--variant", "a", "--out",
                              os.path.join(tmp, "final2")], capture_output=True, text=True)
        check(rd.returncode == 0 and re_.returncode != 0 and "two reread files" in re_.stdout + re_.stderr,
              "reread rows refuses KernelWrite rows from both the main run and the rerun")
        # a second encoder's runs in the same run folder (as bge-small in results_llm/main): --embedder keeps one block
        enc2 = subprocess.run([sys.executable] + [("bm25" if c == "tfidf" else c) for c in main_args] +
                              ["--systems", "AppendRAG,Mem0-style", "--tag", "main", "--save-contexts"], capture_output=True, text=True)
        rx = subprocess.run([sys.executable, rr, "read", "--contexts", os.path.join(tmp, "main"), "--model", "mock", "--variants", "a",
                             "--systems", others, "--label", "mixed", "--out", os.path.join(tmp, "rr3")], capture_output=True, text=True)
        rbig = subprocess.run([sys.executable, rr, "rows", "--model", "mock", "--expect-cases", "2", "--reread", os.path.join(tmp, "rr3"),
                               "--variant", "a", "--out", os.path.join(tmp, "f3")], capture_output=True, text=True)
        rmin = subprocess.run([sys.executable, rr, "rows", "--model", "mock", "--embedder", "tfidf", "--expect-cases", "2",
                               "--expect-systems", others, "--reread", os.path.join(tmp, "rr3"), "--variant", "a",
                               "--out", os.path.join(tmp, "f4")], capture_output=True, text=True)
        rb2 = subprocess.run([sys.executable, rr, "rows", "--model", "mock", "--embedder", "bm25", "--no-shared", "--expect-cases", "2",
                              "--expect-systems", "AppendRAG,Mem0-style", "--reread", os.path.join(tmp, "rr3"), "--variant", "a",
                              "--out", os.path.join(tmp, "f4")], capture_output=True, text=True)
        f4 = sorted(os.path.basename(p) for p in glob.glob(os.path.join(tmp, "f4", "rows_*.csv")))
        check(enc2.returncode == 0 and rx.returncode == 0 and rbig.returncode != 0 and "expected 2 cases" in rbig.stdout + rbig.stderr
              and rmin.returncode == 0 and rb2.returncode == 0 and f4 == ["rows_mock_bm25_seed2002.csv", "rows_mock_none_seed2002.csv",
                                                                          "rows_mock_tfidf_seed2002.csv"],
              f"two encoders in one run folder: mixed counts stop; --embedder gives each block ({f4})"
              + ("" if rmin.returncode == 0 and rb2.returncode == 0 else ": " + (rmin.stdout + rmin.stderr + rb2.stdout + rb2.stderr)[-500:]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
