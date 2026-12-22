"""Language-model versions of the write decision and the reader.

Models are loaded at the revisions pinned below (Hugging Face API, 21 December 2026). The Hugging Face token is
read by the hub library from the HF_TOKEN environment variable; it is never passed, printed or written here.
MockModel answers through the exact reasoner and passes through the same prompt rendering and parsing; it is
used for tests on debugging seeds (2000 and above).
"""
import json, re, sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from logic import Formula, ATTRS, ATTR_LIST, greedy_accept, lit_mask, VALID, kernels
from world import NAMES, POS, NEG, QUERY, surf
from systems import Mem0AUD, FullContext, AppendRAG, KernelWrite, Note, INERT_F

# key -> (Hugging Face ID, pinned revision, chat-template keyword arguments, tier)
MODELS = {
    "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", {"enable_thinking": False}, "must"),
    "llama3.1-8b": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", {}, "must"),
    "mistral-7b": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71", {}, "should"),
    "phi4-mini": ("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083", {}, "should"),
    "qwen3-14b": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18", {"enable_thinking": False}, "nice"),
}
# key -> (Hugging Face ID, pinned revision)
EMBEDDERS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "bge-small": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
}
_THINK = re.compile(r"<think>.*?</think>", re.S)

# ---------- text <-> formula
_PAT = []
for a in ATTR_LIST:
    for neg, ts in ((False, POS[a]), (True, NEG[a])):
        for t in ts:
            rx = re.escape(t).replace(r"\{E\}", r"(?P<E>[A-Z][a-z]+)").replace(r"\{V\}", r"(?P<V>[A-Za-z ]+)")
            _PAT.append((re.compile("^" + rx + "$"), a, neg))
_VAL = {(a, surf(v).lower()): v for a in ATTR_LIST for v in ATTRS[a]}


def parse_text(text):
    """Template parser: returns a Formula for a rendered fact, None otherwise (free text is inert)."""
    text = text.strip()
    for rx, a, neg in _PAT:
        m = rx.match(text)
        if m and m.group("E") in NAMES and (a, m.group("V").lower()) in _VAL:
            return Formula.literal(NAMES.index(m.group("E")), a, _VAL[(a, m.group("V").lower())], neg)
    return None


READ_PROMPT = """You answer questions about people using only the memories below. Each memory has a time stamp; if two memories cannot both be true, trust the more recent one. Use common knowledge listed under Rules.
Rules:
- A person has at most one value for each of: city of residence, country of residence, on-site office, diet, favorite dish, commute, shift.
- Paris is in France, Berlin in Germany, Tokyo in Japan, Lima in Peru.
- A person who works on site at an office lives in that city.
- Vegans and vegetarians do not have steak or sushi as favorite dish; pescatarians do not have steak.
- A person who works on site at an office on the night shift commutes by night bus.
Memories:
{mem}
Question: {q}
Options: {opts}
Reply with exactly one option."""

UPDATE_PROMPT = """You manage a memory store. Existing memories (id: text):
{old}
New facts:
{new}
For every new fact and every existing memory decide one event: ADD (new fact not present), UPDATE (replace the text of an existing memory by a new fact about the same attribute), DELETE (existing memory contradicts the new facts, taking the Rules into account), NONE.
Rules: same as common knowledge: one value per attribute; city determines country; on-site office determines city; vegan or vegetarian excludes steak and sushi, pescatarian excludes steak; on-site office plus night shift means commute by night bus.
Return JSON: {{"memory": [{{"id": "<existing id or new>", "text": "<text>", "event": "ADD|UPDATE|DELETE|NONE"}}]}}"""


class CallLog:
    """Per-call timing shared by the model wrappers: kind is decision, question or probe.

    Raw-output logging (diagnosis only, debugging seeds): when raw_fh is an open text file, every call writes one
    JSON line with the prompt ID (first 16 hex digits of its SHA-256), the prompt, the call kind, the raw generated
    text (special tokens kept), the text after removing thinking blocks, the token counts, whether the token limit
    was reached, and the parser's result: the parsed value, or a parse error. The parsers report their result
    through parsed(); this only records it and never changes what they return. Raw outputs never enter the
    result rows."""
    raw_fh = None

    def __init__(self):
        self.calls, self.records, self.context, self._pending = 0, [], {}, None

    def log(self, kind, seconds, n_in, n_out):
        self.calls += 1
        self.records.append(dict(self.context, kind=kind, seconds=round(seconds, 6), prompt_tokens=n_in, new_tokens=n_out))

    def stash_raw(self, prompt, kind, raw, text, n_new, max_new):
        if self.raw_fh is None:
            return
        self.flush_raw()
        import hashlib
        self._pending = dict(self.context, call=self.calls, kind=kind, prompt_id=hashlib.sha256(prompt.encode()).hexdigest()[:16],
                             prompt=prompt, raw=raw, text=text, new_tokens=n_new, max_new_tokens=max_new,
                             hit_token_limit=n_new >= max_new, parsed=None, parse_error=None)

    def parsed(self, value=None, error=None):
        """Called by the parsers with what they made of the last output (recording only)."""
        if self._pending is not None:
            self._pending.update(parsed=value, parse_error=error)
            self.flush_raw()

    def flush_raw(self):
        if self._pending is not None and self.raw_fh is not None:
            self.raw_fh.write(json.dumps(self._pending, ensure_ascii=False) + "\n")
            self.raw_fh.flush()
        self._pending = None

    def pop(self):
        self.flush_raw()
        r, self.records = self.records, []
        return r


def check_chat_template(tok, template_kw):
    """What the chat template renders for a tiny prompt, with the configured keyword arguments and with
    thinking switched on and off explicitly; whether the thinking tags are special tokens (special tokens
    are removed by skip_special_tokens, so their text would remain without its tags)."""
    msg = [{"role": "user", "content": "Say OK."}]
    out = {"template_kwargs": dict(template_kw)}
    for label, kw in (("configured", template_kw), ("enable_thinking_false", {"enable_thinking": False}),
                      ("enable_thinking_true", {"enable_thinking": True}), ("no_kwargs", {})):
        try:
            out["tail_" + label] = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, **kw)[-60:]
        except Exception as ex:
            out["tail_" + label] = f"error: {ex}"
    out["thinking_switch_changes_prompt"] = out["tail_enable_thinking_false"] != out["tail_enable_thinking_true"]
    out["configured_prompt_has_empty_think_block"] = "<think>\n\n</think>" in out["tail_configured"]
    special = set(getattr(tok, "all_special_tokens", []))
    flags = {t.content: bool(getattr(t, "special", False)) for t in getattr(tok, "added_tokens_decoder", {}).values()}
    out["think_tags_are_special_tokens"] = {t: flags.get(t, t in special) for t in ("<think>", "</think>")}
    try:
        ids = tok("<think>x</think>y", add_special_tokens=False)["input_ids"]
        out["decode_of_think_block_with_skip_special_tokens"] = tok.decode(ids, skip_special_tokens=True)
    except Exception as ex:
        out["decode_of_think_block_with_skip_special_tokens"] = f"error: {ex}"
    out["sanitize_control_tokens"] = getattr(tok, "sanitize_control_tokens", None)
    try:
        text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, **template_kw)
        ids_ours = tok(text, add_special_tokens=False)["input_ids"]
        ids_tpl = tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True, **template_kw)["input_ids"]
        out["same_ids_as_tokenized_template"] = list(ids_ours) == list(ids_tpl)
    except Exception as ex:
        out["same_ids_as_tokenized_template"] = f"error: {ex}"
    return out


class HFModel(CallLog):
    def __init__(self, key):
        super().__init__()
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.key = key
        self.name, self.revision, self.template_kw, self.tier = MODELS[key]
        self.tok = AutoTokenizer.from_pretrained(self.name, revision=self.revision)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.name, revision=self.revision, dtype=torch.float16, device_map="auto")
        except TypeError:   # older transformers use torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(self.name, revision=self.revision, torch_dtype=torch.float16, device_map="auto")
        self.model.eval()
        self.template_check = check_chat_template(self.tok, self.template_kw)

    def __call__(self, prompt, max_new_tokens=256, kind="decision"):
        import torch
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, **self.template_kw)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        n_in = enc["input_ids"].shape[1]
        gen = out[0, n_in:]
        self.log(kind, dt, int(n_in), int(gen.shape[0]))
        text = _THINK.sub("", self.tok.decode(gen, skip_special_tokens=True)).strip()
        if self.raw_fh is not None:
            self.stash_raw(prompt, kind, self.tok.decode(gen, skip_special_tokens=False), text, int(gen.shape[0]), max_new_tokens)
        return text


class MockModel(CallLog):
    """Answers through the exact reasoner; used only to test rendering and parsing."""
    key, name, revision, tier = "mock", "mock", "none", "test"

    def __call__(self, prompt, max_new_tokens=256, kind="decision"):
        t0 = time.perf_counter()
        out = self._answer(prompt)
        self.log(kind, time.perf_counter() - t0, len(prompt.split()), len(out.split()))
        self.stash_raw(prompt, kind, out, out, len(out.split()), max_new_tokens)
        return out

    def _answer(self, prompt):
        if prompt.startswith("You answer questions"):
            mem = re.search(r"Memories:\n(.*)\nQuestion: (.*)\nOptions: (.*)\n", prompt, re.S)
            pairs = []
            for line in mem.group(1).splitlines():
                m = re.match(r"\[t=([0-9.]+)\] (.*)", line)
                if m and parse_text(m.group(2)) is not None:
                    pairs.append((float(m.group(1)), parse_text(m.group(2))))
            b = greedy_accept(pairs)
            q = mem.group(2)
            if q.startswith("Is this statement true: "):
                f = parse_text(q[len("Is this statement true: "):])
                e = f.lits[0][0]
                if b.get(e) & ~f.parts[e] & VALID == 0:
                    return "yes"
                return "no" if b.get(e) & f.parts[e] == 0 else "unknown"
            for e, nm in enumerate(NAMES):
                for a in ATTR_LIST:
                    if QUERY[a].format(E=nm) == q:
                        for v in ATTRS[a]:
                            if b.get(e) & ~lit_mask(a, v) & VALID == 0:
                                return surf(v)
            return "unknown"
        old = re.search(r"\(id: text\):\n(.*)\nNew facts:\n(.*)\nFor every", prompt, re.S)
        olds = [(l.split(": ", 1)[0], l.split(": ", 1)[1]) for l in old.group(1).splitlines() if ": " in l]
        news = [l[2:] for l in old.group(2).splitlines() if l.startswith("- ")]
        fs = [parse_text(t) for _, t in olds]
        ev = []
        nf = [parse_text(t) for t in news]
        ks = kernels([f if f is not None else Formula({}) for f in fs], Formula.conj([f for f in nf if f is not None]))
        dead = {min(k) for k in ks if k}
        for i, (oid, t) in enumerate(olds):
            ev.append({"id": oid, "text": t, "event": "DELETE" if i in dead else "NONE"})
        for t, f in zip(news, nf):
            if not any(g is not None and f is not None and g.key() == f.key() for g in fs):
                ev.append({"id": "new", "text": t, "event": "ADD"})
        return json.dumps({"memory": ev})


class LLMReaderMixin:
    """Query-level readout through the model: one multiple-choice question per (person, attribute)."""
    llm = None
    unparsed = 0
    answers = 0

    def ask(self, e, a):
        q = QUERY[a].format(E=NAMES[e])
        ctx = self.notes_for(q, e)
        mem = "\n".join(f"[t={n.t:.3f}] {n.text}" for n in sorted(ctx, key=lambda n: n.t))
        opts = ", ".join([surf(v) for v in ATTRS[a]] + ["unknown"])
        self.answers += 1
        out = self.llm(READ_PROMPT.format(mem=mem or "(none)", q=q, opts=opts), max_new_tokens=12, kind="question").strip().lower()
        for v in sorted(ATTRS[a], key=lambda v: -len(surf(v))):
            if surf(v).lower() in out:
                self.llm.parsed(surf(v))
                return v
        if "unknown" not in out:
            self.unparsed += 1
            self.llm.parsed(None, "no allowed option found")
        else:
            self.llm.parsed("unknown")
        return None

    def probe(self, e, a, v):
        """Yes / no / unknown probe for one atom (used for the atom of the input, so that
        negative inputs can be confirmed)."""
        st = POS[a][0].format(E=NAMES[e], V=surf(v))
        q = "Is this statement true: " + st
        ctx = self.notes_for(QUERY[a].format(E=NAMES[e]), e)
        mem = "\n".join(f"[t={n.t:.3f}] {n.text}" for n in sorted(ctx, key=lambda n: n.t))
        self.answers += 1
        out = self.llm(READ_PROMPT.format(mem=mem or "(none)", q=q, opts="yes, no, unknown"), max_new_tokens=6, kind="probe").strip().lower()
        if out.startswith("yes"):
            self.llm.parsed("yes")
            return lit_mask(a, v)
        if out.startswith("no"):
            self.llm.parsed("no")
            return lit_mask(a, v, True)
        if "unknown" not in out:
            self.unparsed += 1
            self.llm.parsed(None, "does not start with yes or no and has no unknown")
        else:
            self.llm.parsed("unknown")
        return VALID

    def readout_llm(self, entities, probes=()):
        from logic import Belief
        b = Belief()
        for e in entities:
            acc = VALID
            for a in ATTR_LIST:
                v = self.ask(e, a)
                if v is not None:
                    acc &= lit_mask(a, v)
            b.m[e] = acc
        for (e, a, v) in probes:
            b.m[e] = b.get(e) & self.probe(e, a, v)
        return b


class LLMFull(LLMReaderMixin, FullContext):
    def notes_for(self, q, e):
        return list(self.notes)


class LLMRag(LLMReaderMixin, AppendRAG):
    def notes_for(self, q, e):
        return self._search(q, self.k_read)


class LLMKernel(LLMReaderMixin, KernelWrite):
    """KernelWrite with exact writes (upper bound): the exact reasoner makes the writes over the
    entity-index window; the model only answers. Never evidence that the repair works with real models."""
    def notes_for(self, q, e):
        return [n for n in self.notes if n.ent == e]


class LLMMem0(LLMReaderMixin, Mem0AUD):
    """Mem0-style control flow with the decision made by the model."""
    bad_json = 0
    decisions = 0

    def notes_for(self, q, e):
        return self._search(q, self.k_read)

    def write(self, msg):
        self.writes += 1
        texts = [t for t, _ in msg.facts] or [msg.text]
        w = self.window(texts)
        self.shown += len(w)
        old = "\n".join(f"{i}: {n.text}" for i, n in enumerate(w)) or "(none)"
        self.decisions += 1
        out = self.llm(UPDATE_PROMPT.format(old=old, new="\n".join("- " + t for t in texts)), kind="decision")
        err = None
        try:
            ev = json.loads(re.search(r"\{.*\}", out, re.S).group(0))["memory"]
        except Exception as ex:
            self.bad_json += 1
            err = f"{type(ex).__name__}: {str(ex)[:200]}"
            ev = [{"id": "new", "text": t, "event": "ADD"} for t in texts]
        if err is None:
            self.llm.parsed(json.dumps([[str(r.get("id", "")), str(r.get("event", ""))] if isinstance(r, dict) else ["not an object", str(r)[:40]] for r in ev]))
        else:
            self.llm.parsed(None, err)
        for k, r in enumerate(ev):
            event, text = str(r.get("event", "NONE")).upper(), str(r.get("text", ""))
            idx = str(r.get("id", ""))
            tgt = w[int(idx)] if idx.isdigit() and int(idx) < len(w) else None
            f = parse_text(text)
            now = msg.t + 1e-3 * k
            if event == "ADD":
                self._new(text, f if f is not None else INERT_F, now, msg.entity)
            elif event == "UPDATE" and tgt is not None and tgt in self.notes:
                tgt.text, tgt.f, tgt.t = text, (f if f is not None else INERT_F), now
            elif event == "DELETE" and tgt is not None and tgt in self.notes:
                self.notes.remove(tgt)


class LLMKernelModel(LLMMem0):
    """KernelWrite (model decides the writes): the write window is every stored note about the person of the
    message (exact entity index, as KernelWrite), the decision is made by the model with the Mem0-style prompt
    and parser (as LLMMem0), and questions are answered from the same entity index."""

    def window(self, texts):
        return list(self._w)

    def write(self, msg):
        self._w = [n for n in self.notes if n.ent == msg.entity]
        LLMMem0.write(self, msg)

    def notes_for(self, q, e):
        return [n for n in self.notes if n.ent == e]


# system name -> (class, uses the encoder)
SYSTEMS = {
    "FullContext": (LLMFull, False),
    "AppendRAG": (LLMRag, True),
    "Mem0-style": (LLMMem0, True),
    "KernelWrite (model decides the writes)": (LLMKernelModel, False),
    "KernelWrite with exact writes (upper bound)": (LLMKernel, False),
}


def prompt_hash():
    import hashlib
    return hashlib.sha256((READ_PROMPT + "\n----\n" + UPDATE_PROMPT).encode()).hexdigest()
