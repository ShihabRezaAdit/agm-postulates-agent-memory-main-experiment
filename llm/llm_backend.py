"""Language-model versions of the write decision and the reader.

Models are loaded at the revisions pinned below (Hugging Face API, 21 December 2026). The Hugging Face token is
read by the hub library from the HF_TOKEN environment variable; it is never passed, printed or written here.
MockModel answers through the exact reasoner and passes through the same prompt rendering and parsing; it is
used for tests on debugging seeds (2000 and above).
"""
import json, re, sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from logic import Formula, ATTRS, ATTR_LIST, greedy_accept, lit_mask, VALID, kernels
from world import NAMES, POS, NEG, QUERY, surf, article
from systems import Mem0AUD, FullContext, AppendRAG, KernelWrite, Note, INERT_F
import mem0_released as R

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
            rx = re.escape(t).replace(r"\{E\}", r"(?P<E>[A-Z][a-z]+)").replace(r"\{V\}", r"(?P<V>[A-Za-z ]+)").replace(r"\{A\}", r"an?")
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

# KernelWrite (model decides the writes) is our own repair; its prompt (decided 22 December 2026 on debugging seeds,
# before any test output) asks only for the memories that change, because listing NONE for every stored note made
# the reply grow with the window and 10% of the decisions were cut off at the token limit (diagnostic job 4332427).
# The output JSON keeps the shape of the Mem0 prompt. The Mem0-style system keeps UPDATE_PROMPT unchanged.
KERNEL_UPDATE_PROMPT = """You manage a memory store. Existing memories (id: text):
{old}
New facts:
{new}
For every new fact and every existing memory that changes, give one event: ADD (new fact not present), UPDATE (replace the text of an existing memory by a new fact about the same attribute), DELETE (existing memory contradicts the new facts, taking the Rules into account). Do not list memories that stay unchanged.
Rules: same as common knowledge: one value per attribute; city determines country; on-site office determines city; vegan or vegetarian excludes steak and sushi, pescatarian excludes steak; on-site office plus night shift means commute by night bus.
Return JSON: {{"memory": [{{"id": "<existing id or new>", "text": "<text>", "event": "ADD|UPDATE|DELETE"}}]}}; return {{"memory": []}} if nothing changes."""

# KernelWrite (model decides the writes), version 2 (PM decision, 24 December 2026, from malformed counts on debugging
# seed 2002 only, before any KernelWrite test output was looked at: Llama-3.1-8B 381/381 replies began with Python
# code, Phi-4-mini 283/381 returned a bare JSON array; Qwen3-8B 6/381, all truncated): the assistant reply is
# pre-filled with the JSON opening below after the chat template, so the model continues the required structure; the
# reply limit is 512 tokens; the parser is unchanged, with one fallback after it fails (bare_list_events). The prompt
# is unchanged. Version 1 (no pre-fill, 256 tokens, no fallback) is superseded for every model.
KERNEL_WRITE_VERSION = 2
KERNEL_REPLY_PREFILL = '{"memory": ['


def bare_list_events(text):
    """KernelWrite v2 fallback, tried only after the parser fails: a reply that is, apart from code fences and white
    space, exactly one JSON array whose items are all objects is read as the memory list ([] = nothing changes).
    Code, prose or anything else around the array is not read. Returns the list, or None."""
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t).strip()
    try:
        obj = json.loads(t)
    except ValueError:
        return None
    if isinstance(obj, list) and all(isinstance(x, dict) for x in obj):
        return obj
    return None


# Robustness check only (reading by generation): appended to READ_PROMPT; the reply must be an allowed option.
GEN_SUFFIX = "\nAnswer with the option only, with no other words."
GEN_MAX_NEW_TOKENS = 64
# Lettered multiple-choice reading (prepared 23 December 2026 for the reader diagnosis; NOT the main reading, which
# stays "score"): the same prompt, with the options shown as lettered lines and the last line asking for the letter;
# the answer is the option whose single letter token has the highest log-probability as the first token of the reply.
READ_MODES = ("score", "generate", "letter")
LETTERS = "ABCDEFGHIJ"
_PLAIN_TAIL = "Options: {opts}\nReply with exactly one option."
LETTER_TAIL = "Options:\n{opts}\nReply with the letter of exactly one option."


def to_letter_prompt(prompt, options, shown=None):
    """The READ_PROMPT text of `prompt` with its options shown as lettered lines ("A. Paris") and the last line
    asking for the letter; everything before the options is unchanged. `shown` (default: `options`) is the order in
    which the options are lettered (for the letter-position check). Stops if the prompt is not a READ_PROMPT."""
    tail = _PLAIN_TAIL.format(opts=", ".join(options))
    if not prompt.endswith(tail):
        raise ValueError("not a READ_PROMPT with these options")
    shown = list(options) if shown is None else list(shown)
    if sorted(shown) != sorted(options):
        raise ValueError("shown must be a reordering of the options")
    lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(shown))
    return prompt[: -len(tail)] + LETTER_TAIL.format(opts=lines)


# Reader variants for the second reader diagnosis (decided by the PM on 23 December 2026, debugging seeds only, before
# any test output; the main reading stays READ_PROMPT with summed option scores until a variant is chosen by the rule
# recorded in the decisions log). The rule line joins the Rules list; the worked example (an invented person who
# is not among the generated names) follows the Rules list. Neither changes the memories, the question or the options.
READ_RULE = "- If the memories and rules do not determine the answer, choose unknown. Do not guess."
READ_EXAMPLE = ('Example with an invented person who is not one of the people below: if the only memory were '
                '"[t=1.000] Pat lives in Lima.", the answer to "Which country does Pat reside in?" would be Peru, because '
                'the rules determine it, and the answer to "What diet does Pat follow?" would be unknown, because nothing '
                'determines it.')
# variant key -> (description, explicit rule, worked example, reading, number of changes from the current reader)
READER_VARIANTS = {
    "a": ("current prompt, summed option scores", False, False, "summed", 0),
    "b": ("current prompt, lettered options", False, False, "letter", 1),
    "c": ("prompt with the unknown rule, summed option scores", True, False, "summed", 1),
    "d": ("prompt with the unknown rule, lettered options", True, False, "letter", 2),
    "e": ("prompt with the unknown rule and a worked example, summed option scores", True, True, "summed", 2),
    "f": ("prompt with the unknown rule and a worked example, lettered options", True, True, "letter", 3),
}


def variant_prompt(prompt, rule=False, example=False):
    """A READ_PROMPT text with the unknown rule added as the last line of the Rules list and/or the worked example
    after it; everything else unchanged."""
    marker = "\nMemories:\n"
    if prompt.count(marker) != 1 or not prompt.startswith("You answer questions"):
        raise ValueError("not a READ_PROMPT")
    head, rest = prompt.split(marker)
    add = ("\n" + READ_RULE if rule else "") + ("\n" + READ_EXAMPLE if example else "")
    return head + add + marker + rest


# Reread variants (PM, 23 December 2026, debugging seeds only, before any test output): the six of the second
# diagnosis plus the same with an answer prefix ("Answer:" after the chat template, so the answer is the natural next
# token) and, for lettered reading, option-order averaging (every option's letter log-probability averaged over the
# distinct orders of ORDER_NAMES).
ANSWER_PREFIX = "Answer:"
ORDER_NAMES = ("listed", "unknown first", "values reversed", "unknown first, values reversed")
# key -> (description, rule, example, reading, answer prefix, changes from the current reader)
REREAD_VARIANTS = {
    "a": ("current prompt, summed option scores", False, False, "summed", False, 0),
    "b": ("current prompt, lettered options", False, False, "letter", False, 1),
    "c": ("unknown rule, summed", True, False, "summed", False, 1),
    "d": ("unknown rule, lettered", True, False, "letter", False, 2),
    "e": ("unknown rule and worked example, summed", True, True, "summed", False, 2),
    "f": ("unknown rule and worked example, lettered", True, True, "letter", False, 3),
    "a2": ("current prompt, summed, answer prefix", False, False, "summed", True, 1),
    "c2": ("unknown rule, summed, answer prefix", True, False, "summed", True, 2),
    "e2": ("unknown rule and worked example, summed, answer prefix", True, True, "summed", True, 3),
    "b2": ("current prompt, lettered, answer prefix, order averaging", False, False, "letter_avg", True, 3),
    "d2": ("unknown rule, lettered, answer prefix, order averaging", True, False, "letter_avg", True, 4),
    "f2": ("unknown rule and worked example, lettered, answer prefix, order averaging", True, True, "letter_avg", True, 5),
}


def option_orders(options):
    """The orders of ORDER_NAMES for one option list ("unknown" is always among the options, last in the listed
    order): the values in listed or reversed order, with "unknown" last or first (four distinct orders)."""
    rest = [o for o in options if o != "unknown"]
    return {"listed": rest + ["unknown"], "unknown first": ["unknown"] + rest, "values reversed": rest[::-1] + ["unknown"],
            "unknown first, values reversed": ["unknown"] + rest[::-1]}


def _argmax(scores, options):
    return max(options, key=lambda o: (scores[o], -options.index(o)))


def read_variant(llm, prompt, options, key, kind="question"):
    """Reads one READ_PROMPT text with a reread variant. Returns answer plus, by reading:
    summed: answer_norm and per-option [summed, normalised, tokens];
    letter: letter_mass, and answer_reordered / letter_mass_reordered with "unknown" first (position check);
    letter_avg: per-option average letter log-probability over the four orders, letter_mass (mean over the orders),
    answers per order, and answer_half1 (average over the two orders with "unknown" last) / answer_reordered (average
    over the two orders with "unknown" first) for the position check."""
    extra = key in EXTRA_READ_VARIANTS          # exploratory (26 December 2026): base variant plus the recency instruction
    _, rule, example, reading, prefix, _ = REREAD_VARIANTS[EXTRA_READ_VARIANTS[key][1] if extra else key]
    p = variant_prompt(prompt, rule, example) if (rule or example) else prompt
    if extra:
        p = recency_prompt(p)
    pre = ANSWER_PREFIX if prefix else None
    if reading == "summed":
        res = llm.choose(p, options, kind=kind, prefix=pre)
        return dict(answer=res["answer"], answer_norm=res["answer_norm"], scores=res["scores"])
    orders = option_orders(options)
    if reading == "letter":
        r1 = llm.choose_letter(to_letter_prompt(p, options), options, kind=kind, prefix=pre)
        u = orders["unknown first"]
        r2 = llm.choose_letter(to_letter_prompt(p, options, shown=u), u, kind=kind, prefix=pre)
        return dict(answer=r1["answer"], letter_mass=r1["letter_mass"], scores={o: v[1] for o, v in r1["scores"].items()},
                    answer_reordered=r2["answer"], letter_mass_reordered=r2["letter_mass"])
    per, done = {}, {}
    for name in ORDER_NAMES:
        shown = orders[name]
        t = tuple(shown)
        if t not in done:
            done[t] = llm.choose_letter(to_letter_prompt(p, options, shown=shown), shown, kind=kind, prefix=pre)
        per[name] = done[t]
    uniq = list(done.values())
    avg = {o: sum(r["scores"][o][1] for r in uniq) / len(uniq) for o in options}

    def half(names):
        rs = list({tuple(orders[n]): per[n] for n in names}.values())
        return _argmax({o: sum(r["scores"][o][1] for r in rs) / len(rs) for o in options}, options)
    return dict(answer=_argmax(avg, options), scores=avg, letter_mass=sum(r["letter_mass"] for r in uniq) / len(uniq),
                answers_by_order={n: per[n]["answer"] for n in ORDER_NAMES}, n_orders=len(uniq),
                answer_half1=half(["listed", "values reversed"]), answer_reordered=half(["unknown first", "unknown first, values reversed"]))


def identify_question(q):
    """(kind, person index, attribute, value, negated) of a question or probe text."""
    if q.startswith("Is this statement true: "):
        f = parse_text(q[len("Is this statement true: "):])
        e, a, v, neg = f.lits[0]
        return "probe", e, a, v, neg
    for e, nm in enumerate(NAMES):
        for a in ATTR_LIST:
            if QUERY[a].format(E=nm) == q:
                return "question", e, a, None, None
    raise ValueError(f"unknown question {q!r}")


def variants_hash():
    import hashlib
    return hashlib.sha256((READ_RULE + "\n" + READ_EXAMPLE).encode()).hexdigest()


def reread_variants_hash():
    import hashlib
    return hashlib.sha256((READ_RULE + "\n" + READ_EXAMPLE + "\n" + ANSWER_PREFIX + "\n" + "|".join(ORDER_NAMES)).encode()).hexdigest()


def letter_prompt_hash():
    import hashlib
    return hashlib.sha256(LETTER_TAIL.encode()).hexdigest()


def strict_option(out, options):
    """Generation reading (robustness check): the whole reply, lower-cased, without punctuation and with spaces
    collapsed, must equal one allowed option treated the same way; otherwise None (unparsed)."""
    norm = lambda x: " ".join(re.sub(r"[^\w\s]", " ", x.lower()).split())
    o = norm(out)
    hits = [opt for opt in options if norm(opt) == o]
    return hits[0] if len(hits) == 1 else None


class CallLog:
    """Per-call timing shared by the model wrappers: kind is decision, question or probe.

    Raw-output logging (diagnosis only, debugging seeds): when raw_fh is an open text file, every call writes one
    JSON line with the prompt ID (first 16 hex digits of its SHA-256), the prompt, the call kind, the raw generated
    text (special tokens kept), the text after removing thinking blocks, the token counts, whether the token limit
    was reached, and the parser's result: the parsed value, or a parse error. The parsers report their result
    through parsed(); this only records it and never changes what they return. Raw outputs never enter the
    result rows."""
    raw_fh = None
    read_mode = "score"         # how questions and probes are read: "score" (main) or "generate" (robustness check)

    def __init__(self):
        self.calls, self.records, self.context, self._pending = 0, [], {}, None

    def log(self, kind, seconds, n_in, n_out):
        self.calls += 1
        self.records.append(dict(self.context, kind=kind, seconds=round(seconds, 6), prompt_tokens=n_in, new_tokens=n_out))

    def stash_raw(self, prompt, kind, raw, text, n_new, max_new, prefill=None):
        if self.raw_fh is None:
            return
        self.flush_raw()
        import hashlib
        self._pending = dict(self.context, call=self.calls, kind=kind, prompt_id=hashlib.sha256(prompt.encode()).hexdigest()[:16],
                             prompt=prompt, raw=raw, text=text, new_tokens=n_new, max_new_tokens=max_new,
                             hit_token_limit=(max_new is not None and n_new >= max_new), parsed=None, parse_error=None,
                             prefill=prefill)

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

    def _result(self, prompt, kind, options, sums, lengths):
        norms = [s_ / max(1, n) for s_, n in zip(sums, lengths)]
        best = max(range(len(options)), key=lambda i: (sums[i], -i))
        best_n = max(range(len(options)), key=lambda i: (norms[i], -i))
        res = dict(answer=options[best], answer_norm=options[best_n],
                   scores={o: [round(s_, 6), round(n_, 6), k] for o, s_, n_, k in zip(options, sums, norms, lengths)})
        if self.raw_fh is not None:
            self.stash_raw(prompt, kind, json.dumps(res["scores"]), options[best], 0, None)
        return res

    def _letter_result(self, prompt, kind, options, logps, mass):
        best = max(range(len(options)), key=lambda i: (logps[i], -i))
        res = dict(answer=options[best], letter=LETTERS[best], letter_mass=round(mass, 6),
                   scores={o: [LETTERS[i], round(lp, 6)] for i, (o, lp) in enumerate(zip(options, logps))})
        if self.raw_fh is not None:
            self.stash_raw(prompt, kind, json.dumps(res["scores"]), options[best], 0, None)
        return res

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

    def choose(self, prompt, options, kind="question", prefix=None):
        """Option scoring: score(o) = sum over the tokens o_1..o_m of option o (tokenized on its own, no special
        tokens) of log p(o_j | rendered prompt, o_1..o_{j-1}), from one forward pass over all options (left-padded,
        explicit position ids, logits of the last tokens only, log-softmax in float32 over the whole vocabulary).
        The answer is the option with the highest summed score (ties: the earlier option); the length-normalised
        score (sum / m) and its winner are returned for the robustness report.
        prefix (reader variants with an answer prefix, e.g. "Answer:"): appended to the rendered prompt as the start
        of the reply; each option is then scored as the continuation " <option>", tokenized together with the prefix
        (the prefix's tokens must stay unchanged, else the call stops)."""
        import torch
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, **self.template_kw)
        if prefix:
            text = text + prefix
        pre = list(self.tok(text, add_special_tokens=False)["input_ids"])
        if prefix:
            opt_ids = []
            for o in options:
                full = list(self.tok(text + " " + o, add_special_tokens=False)["input_ids"])
                if full[:len(pre)] != pre or len(full) == len(pre):
                    raise ValueError(f"answer prefix and option {o!r} do not tokenize separately")
                opt_ids.append(full[len(pre):])
        else:
            opt_ids = [list(self.tok(o, add_special_tokens=False)["input_ids"]) for o in options]
        mmax = max(len(o) for o in opt_ids)
        seqs = [pre + o for o in opt_ids]
        L = max(len(x) for x in seqs)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        ids = torch.tensor([[pad] * (L - len(x)) + x for x in seqs], device=self.model.device)
        mask = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in seqs], device=self.model.device)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        K = mmax + 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            try:
                logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=K).logits
            except TypeError:       # transformers without logits_to_keep
                logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, -K:, :]
            logp = torch.log_softmax(logits.float(), dim=-1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sums = []
        for i, o in enumerate(opt_ids):
            m = len(o)
            # every row ends at position L-1; token j of the option sits at L-m+j and is predicted by the logits at
            # L-m+j-1, which is kept index K-m+j-1
            sums.append(float(sum(logp[i, K - m + j - 1, o[j]].item() for j in range(m))))
        self.log(kind, dt, len(pre), sum(len(o) for o in opt_ids))
        return self._result(prompt, kind, options, sums, [len(o) for o in opt_ids])

    def letter_ids(self, n):
        """Token id of each of the first n letters as the first token of a reply; each letter must be one token that
        decodes back to the letter (not an unknown-token id), and the ids must differ."""
        ids = []
        for c in LETTERS[:n]:
            t = self.tok(c, add_special_tokens=False)["input_ids"]
            if len(t) != 1 or self.tok.decode(t).strip() != c:
                raise ValueError(f"letter {c!r} is not a single token of its own: {t}")
            ids.append(t[0])
        if len(set(ids)) != len(ids):
            raise ValueError(f"letters share token ids: {ids}")
        return ids

    def letter_cands(self, n):
        """After an answer prefix the letter may come as "A" or " A": every single-token form of each letter that
        decodes back to it; forms shared by two letters stop the call."""
        out, seen = [], {}
        for c in LETTERS[:n]:
            ids = []
            for form in (" " + c, c):
                t = self.tok(form, add_special_tokens=False)["input_ids"]
                if len(t) == 1 and self.tok.decode(t).strip() == c and t[0] not in ids:
                    ids.append(t[0])
            if not ids:
                raise ValueError(f"letter {c!r} has no single-token form")
            for i in ids:
                if seen.setdefault(i, c) != c:
                    raise ValueError(f"letters {seen[i]!r} and {c!r} share token {i}")
            out.append(ids)
        return out

    def choose_letter(self, prompt, options, kind="question", prefix=None):
        """Lettered reading: prompt = to_letter_prompt(...); one forward pass over the rendered prompt; the
        log-probability (float32 log-softmax over the whole vocabulary) of each option's letter token as the first
        reply token; the answer is the option with the highest one (ties: the earlier option). letter_mass is the
        total probability of the offered letters. With prefix (e.g. "Answer:") the prefix is appended to the
        rendered prompt and each letter's score is the log of the summed probability of its forms "A" and " A"."""
        import math
        import torch
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, **self.template_kw)
        if prefix:
            text = text + prefix
        pre = list(self.tok(text, add_special_tokens=False)["input_ids"])
        lid = self.letter_cands(len(options)) if prefix else [[i] for i in self.letter_ids(len(options))]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            ids = torch.tensor([pre], device=self.model.device)
            try:
                logits = self.model(input_ids=ids, logits_to_keep=1).logits[0, -1]
            except TypeError:
                logits = self.model(input_ids=ids).logits[0, -1]
            logp = torch.log_softmax(logits.float(), dim=-1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        lps = [float(torch.logsumexp(logp[torch.tensor(ids, device=logp.device)], 0).item()) for ids in lid]
        self.log(kind, dt, len(pre), 1)
        return self._letter_result(prompt, kind, options, lps, sum(math.exp(x) for x in lps))

    def __call__(self, prompt, max_new_tokens=256, kind="decision", prefill=None):
        """Greedy generation. prefill (KernelWrite v2): appended to the rendered prompt as the start of the reply;
        the returned text (and the raw record) is prefill + the generated continuation."""
        import torch
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, **self.template_kw)
        if prefill:
            text = text + prefill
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
        if prefill:
            text = prefill + text
        if self.raw_fh is not None:
            self.stash_raw(prompt, kind, (prefill or "") + self.tok.decode(gen, skip_special_tokens=False), text,
                           int(gen.shape[0]), max_new_tokens, prefill)
        return text


class MockModel(CallLog):
    """Answers through the exact reasoner; used only to test rendering and parsing."""
    key, name, revision, tier = "mock", "mock", "none", "test"

    def __call__(self, prompt, max_new_tokens=256, kind="decision", prefill=None):
        """prefill: the mock's reply must begin with it (it is the start of the reply; the mock writes the whole
        reply), else the call stops; the returned text is the whole reply, as from HFModel."""
        t0 = time.perf_counter()
        out = self._answer(prompt)
        if prefill and not out.startswith(prefill):
            raise ValueError(f"mock reply does not begin with the pre-fill {prefill!r}: {out[:60]!r}")
        self.log(kind, time.perf_counter() - t0, len(prompt.split()), len(out.split()))
        self.stash_raw(prompt, kind, out, out, len(out.split()), max_new_tokens, prefill)
        return out

    def choose(self, prompt, options, kind="question", prefix=None):
        """Mock option scoring: the exact-reasoner answer gets log-probability 0, every other option -5 per word."""
        t0 = time.perf_counter()
        ans = self._answer(prompt)
        lengths = [len(o.split()) for o in options]
        sums = [0.0 if o == ans else -5.0 * n for o, n in zip(options, lengths)]
        self.log(kind, time.perf_counter() - t0, len(prompt.split()), sum(lengths))
        return self._result(prompt, kind, options, sums, lengths)

    def choose_letter(self, prompt, options, kind="question", prefix=None):
        """Mock lettered reading: the exact-reasoner answer's letter gets log-probability 0, every other letter -5."""
        t0 = time.perf_counter()
        ans = self._answer(prompt)
        self.log(kind, time.perf_counter() - t0, len(prompt.split()), 1)
        return self._letter_result(prompt, kind, options, [0.0 if o == ans else -5.0 for o in options], 1.0)

    def _answer(self, prompt):
        if prompt.startswith("You answer questions"):
            mem = re.search(r"Memories:\n(.*?)\nQuestion: (.*?)\nOptions:", prompt, re.S)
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
        if "smart memory manager" in prompt:
            return self._answer_released(prompt)
        old = re.search(r"\(id: text\):\n(.*)\nNew facts:\n(.*)\nFor every", prompt, re.S)
        olds = [(l.split(": ", 1)[0], l.split(": ", 1)[1]) for l in old.group(1).splitlines() if ": " in l]
        news = [l[2:] for l in old.group(2).splitlines() if l.startswith("- ")]
        fs = [parse_text(t) for _, t in olds]
        ev = []
        nf = [parse_text(t) for t in news]
        ks = kernels([f if f is not None else Formula({}) for f in fs], Formula.conj([f for f in nf if f is not None]))
        dead = {min(k) for k in ks if k}
        only_changes = "Do not list memories that stay unchanged" in prompt
        for i, (oid, t) in enumerate(olds):
            if i in dead or not only_changes:
                ev.append({"id": oid, "text": t, "event": "DELETE" if i in dead else "NONE"})
        for t, f in zip(news, nf):
            if not any(g is not None and f is not None and g.key() == f.key() for g in fs):
                ev.append({"id": "new", "text": t, "event": "ADD"})
        return json.dumps({"memory": ev})


def _mock_released(prompt):
    """Mock reply to mem0ai's released update message: the retrieved memories and the new facts are read from the
    message, kernels decided by the exact reasoner; DELETE for the oldest memory of every kernel, NONE for the
    others, ADD for every new fact not stored yet, in the released JSON format."""
    import ast
    blocks = re.findall(r"```\s*\n?(.*?)\n?\s*```", prompt, re.S)
    old = [] if "Current memory is empty" in prompt else ast.literal_eval(blocks[0].strip())
    new = ast.literal_eval(blocks[-1].strip())
    fs = [parse_text(o["text"]) for o in old]
    nf = [parse_text(t) for t in new]
    ks = kernels([f if f is not None else Formula({}) for f in fs], Formula.conj([f for f in nf if f is not None]))
    dead = {min(k) for k in ks if k}
    ev = [{"id": o["id"], "text": o["text"], "event": "DELETE" if i in dead else "NONE"} for i, o in enumerate(old)]
    for j, (t, f) in enumerate(zip(new, nf)):
        if not any(g is not None and f is not None and g.key() == f.key() for g in fs):
            ev.append({"id": str(len(old) + j), "text": t, "event": "ADD"})
    return json.dumps({"memory": ev})


MockModel._answer_released = staticmethod(_mock_released)


class LLMReaderMixin:
    """Query-level readout through the model: one multiple-choice question per (person, attribute)."""
    llm = None
    unparsed = 0
    answers = 0
    answers_differ_norm = 0     # questions and probes where the length-normalised score picks another option

    def _read(self, prompt, options, kind):
        """Returns (answer, answer by length-normalised score) as option strings, or None where unparsed.
        score mode: option scoring, so every answer is an allowed option and nothing can be unparsed;
        generate mode (robustness check): generation with GEN_SUFFIX and a strict whole-answer parse."""
        self.answers += 1
        ans, ans_n = self._read_inner(prompt, options, kind)
        sink = getattr(self, "context_sink", None)
        if sink is not None:            # saved read contexts (run_llm.py --save-contexts), for rereading offline
            sink(prompt, options, kind, ans, ans_n)
        return ans, ans_n

    def _read_inner(self, prompt, options, kind):
        if self.llm.read_mode == "letter":
            res = self.llm.choose_letter(to_letter_prompt(prompt, options), options, kind=kind)
            self.llm.parsed(res["answer"])
            return res["answer"], None
        if self.llm.read_mode == "score":
            res = self.llm.choose(prompt, options, kind=kind)
            self.llm.parsed(res["answer"])
            self.answers_differ_norm += res["answer"] != res["answer_norm"]
            return res["answer"], res["answer_norm"]
        out = self.llm(prompt + GEN_SUFFIX, max_new_tokens=GEN_MAX_NEW_TOKENS, kind=kind)
        hit = strict_option(out, options)
        if hit is None:
            self.unparsed += 1
            self.llm.parsed(None, "reply is not exactly one allowed option")
        else:
            self.llm.parsed(hit)
        return hit, None

    def ask(self, e, a):
        q = QUERY[a].format(E=NAMES[e])
        ctx = self.notes_for(q, e)
        mem = "\n".join(f"[t={n.t:.3f}] {n.text}" for n in sorted(ctx, key=lambda n: n.t))
        options = [surf(v) for v in ATTRS[a]] + ["unknown"]
        to_v = {surf(v): v for v in ATTRS[a]}
        ans, ans_n = self._read(READ_PROMPT.format(mem=mem or "(none)", q=q, opts=", ".join(options)), options, "question")
        self._last_norm = to_v.get(ans_n)
        return to_v.get(ans)

    def probe(self, e, a, v):
        """Yes / no / unknown probe for one atom (used for the atom of the input, so that
        negative inputs can be confirmed)."""
        st = POS[a][0].format(E=NAMES[e], V=surf(v), A=article(surf(v)))
        q = "Is this statement true: " + st
        ctx = self.notes_for(QUERY[a].format(E=NAMES[e]), e)
        mem = "\n".join(f"[t={n.t:.3f}] {n.text}" for n in sorted(ctx, key=lambda n: n.t))
        ans, ans_n = self._read(READ_PROMPT.format(mem=mem or "(none)", q=q, opts="yes, no, unknown"), ["yes", "no", "unknown"], "probe")
        to_m = {"yes": lit_mask(a, v), "no": lit_mask(a, v, True)}
        self._last_norm = to_m.get(ans_n, VALID)
        return to_m.get(ans, VALID)

    def readout_llm(self, entities, probes=()):
        """Belief set from the answers; in score mode also the belief set from the length-normalised answers
        (self.belief_norm, robustness report), None in generate mode."""
        from logic import Belief
        b, bn = Belief(), Belief()
        for e in entities:
            acc = accn = VALID
            for a in ATTR_LIST:
                v = self.ask(e, a)
                if v is not None:
                    acc &= lit_mask(a, v)
                if self._last_norm is not None:
                    accn &= lit_mask(a, self._last_norm)
            b.m[e], bn.m[e] = acc, accn
        for (e, a, v) in probes:
            b.m[e] = b.get(e) & self.probe(e, a, v)
            bn.m[e] = bn.get(e) & self._last_norm
        self.belief_norm = bn if self.llm.read_mode == "score" else None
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
    """Mem0-style control flow with the decision made by the model. Since 23 December 2026 (decided on debugging
    seeds, before any test output) the decision uses mem0ai 1.0.0's released update message verbatim
    (mem0_released.get_update_memory_messages with DEFAULT_UPDATE_MEMORY_PROMPT; retrieved memories numbered 0, 1,
    ... as in the package; new facts = the generator's facts, a stated design control in place of the package's
    model-based fact extraction), the package's reply limit (2,000 tokens; greedy decoding = temperature 0), no
    background rules, and the package's way of reading the reply (mem0_released.parse_update_reply: a reply that is
    not valid JSON changes nothing and is counted as malformed)."""
    bad_json = 0
    decisions = 0
    released_update = True
    update_prompt = UPDATE_PROMPT     # the project's earlier prompt; used only by KernelWrite's path (its own prompt)
    decision_tokens = 2000            # mem0ai 1.0.0 default max_tokens

    def notes_for(self, q, e):
        return self._search(q, self.k_read)

    def write(self, msg):
        if self.released_update:
            return self._write_released(msg)
        return self._write_project(msg)

    def _write_released(self, msg):
        self.writes += 1
        texts = [t for t, _ in msg.facts] or [msg.text]
        w = self.window(texts)
        self.shown += len(w)
        old = [{"id": str(i), "text": n.text} for i, n in enumerate(w)]
        self.decisions += 1
        out = self.llm(R.get_update_memory_messages(old, texts), max_new_tokens=self.decision_tokens, kind="decision")
        events, malformed, err = R.parse_update_reply(out, len(w))
        if malformed:
            self.bad_json += 1
            self.llm.parsed(None, err)
        else:
            self.llm.parsed(json.dumps([[str(i) if i is not None else "new", e] for e, _, i in events]))
        for k, (event, text, i) in enumerate(events):
            f = parse_text(text)
            now = msg.t + 1e-3 * k
            if event == "ADD":
                self._new(text, f if f is not None else INERT_F, now, msg.entity)
            elif event == "UPDATE" and w[i] in self.notes:
                w[i].text, w[i].f, w[i].t = text, (f if f is not None else INERT_F), now
            elif event == "DELETE" and w[i] in self.notes:
                self.notes.remove(w[i])

    def _write_project(self, msg):
        self.writes += 1
        texts = [t for t, _ in msg.facts] or [msg.text]
        w = self.window(texts)
        self.shown += len(w)
        old = "\n".join(f"{i}: {n.text}" for i, n in enumerate(w)) or "(none)"
        self.decisions += 1
        kw = {"prefill": self.prefill} if getattr(self, "prefill", None) else {}
        out = self.llm(self.update_prompt.format(old=old, new="\n".join("- " + t for t in texts)),
                       max_new_tokens=self.decision_tokens, kind="decision", **kw)
        err = None
        try:
            ev = json.loads(re.search(r"\{.*\}", out, re.S).group(0))["memory"]
            # an event that is not an object (Phi-4-mini, job 4333069: {"memory": [0, 1, ...]}) used to stop the run in
            # the loop below; such a reply is malformed (a reply whose events would all have been read is unchanged)
            if not isinstance(ev, (list, tuple, dict, str)) or any(not isinstance(r, dict) for r in ev):
                raise ValueError(f"memory is not a list of objects: {str(ev)[:80]}")
        except Exception as ex:
            fb = bare_list_events(out) if getattr(self, "fallback_bare_list", False) else None
            if fb is not None:
                ev = fb
                self.fallback_used = getattr(self, "fallback_used", 0) + 1
            else:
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
    and parser (as LLMMem0), and questions are answered from the same entity index. Its prompt asks only for the
    memories that change (KERNEL_UPDATE_PROMPT); reply limit 256 tokens; unchanged on 23 December 2026 (it keeps the
    project's prompt format and parser, not the released mem0ai message).
    Version 2 (24 December 2026, KERNEL_WRITE_VERSION): the reply is pre-filled with KERNEL_REPLY_PREFILL, the reply
    limit is 512 tokens, and bare_list_events is tried after the parser fails (counted in fallback_used, not as
    malformed). The prompt is unchanged."""
    released_update = False
    update_prompt = KERNEL_UPDATE_PROMPT
    decision_tokens = 512
    prefill = KERNEL_REPLY_PREFILL
    fallback_bare_list = True
    version = KERNEL_WRITE_VERSION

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
    return hashlib.sha256("\n----\n".join([READ_PROMPT, UPDATE_PROMPT, KERNEL_UPDATE_PROMPT, GEN_SUFFIX,
                                            R.DEFAULT_UPDATE_MEMORY_PROMPT, KERNEL_REPLY_PREFILL,
                                            f"kernel write version {KERNEL_WRITE_VERSION}"]).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# EXPLORATORY additions (authors' decision, 26 December 2026; not in the analysis plan; answers to likely reviewer
# objections). Nothing here changes the frozen reader (variant e2), the five planned systems, READ_PROMPT or
# prompt_hash(); the confirmatory results are not touched.
#
# (1) Full-context agent with recency instruction: the full-context agent's saved read contexts read again with the
#     frozen reader e2 plus one fixed instruction placed immediately before the memories (the history). READ_PROMPT
#     already says "Each memory has a time stamp; if two memories cannot both be true, trust the more recent one."; the
#     instruction states it once more, before the history, and names conflicts through the rules explicitly.
RECENCY_INSTRUCTION = ("The memories are listed in time order. If a later memory contradicts an earlier one, directly "
                       "or through the rules, the later memory is correct and the earlier information no longer holds.")
# key -> (description, base reread variant)
EXTRA_READ_VARIANTS = {"e2r": ("frozen reader e2 with the recency instruction before the memories (exploratory)", "e2")}


def recency_prompt(prompt):
    """A READ_PROMPT text (any reread variant of it) with RECENCY_INSTRUCTION on its own line right before the memories;
    everything else unchanged."""
    marker = "\nMemories:\n"
    if prompt.count(marker) != 1:
        raise ValueError("not a READ_PROMPT")
    head, rest = prompt.split(marker)
    return head + "\n" + RECENCY_INSTRUCTION + marker + rest


def extra_variants_hash():
    import hashlib
    return hashlib.sha256((RECENCY_INSTRUCTION + "|" + "|".join(f"{k}:{v[1]}" for k, v in sorted(EXTRA_READ_VARIANTS.items()))).encode()).hexdigest()


# (2) Last-write-wins store: deterministic writes, no model and no kernels. Every fact of a message is one literal
#     (world.make_msg), so its attribute is known (Note.attr); a new fact note replaces every stored note about the same
#     person and the same attribute (positive or negative), and is otherwise appended; a message without facts (inert)
#     is appended. Questions are answered from all of the person's notes, in the same store-context format as
#     KernelWrite (every stored note about the person, in time order).
class LastWriteWins(FullContext):
    name = "Last-write-wins store"

    def write(self, msg):
        self.writes += 1
        if not msg.facts:
            self._new(msg.text, INERT_F, msg.t, msg.entity)
            return
        for i, (text, f) in enumerate(msg.facts):
            if len(f.lits) != 1:
                raise ValueError(f"last-write-wins store: a fact with {len(f.lits)} literals has no single attribute: {text!r}")
            (_, attr, _, _) = f.lits[0]
            self.notes = [n for n in self.notes if not (n.ent == msg.entity and n.attr == attr)]
            self._new(text, f, msg.t + 1e-3 * i, msg.entity)


class LLMLastWrite(LLMReaderMixin, LastWriteWins):
    """Last-write-wins store (exploratory): deterministic writes; the model only answers, from the person's notes."""
    def notes_for(self, q, e):
        return [n for n in self.notes if n.ent == e]


# (A) Person-filtered append-only store (exploratory; authors, 26 December 2026; review point: KernelWrite reads only
#     the notes about the person asked about, the full-context agent the whole history). Writes as the full-context
#     agent (every message appended, nothing replaced or deleted, no model in the write path); questions are answered
#     from every stored note about the person of the question, in the same store-context format as KernelWrite.
class LLMPersonAppend(LLMReaderMixin, FullContext):
    """Person-filtered append-only store (exploratory)."""
    name = "Person-filtered append-only store"

    def notes_for(self, q, e):
        return [n for n in self.notes if n.ent == e]


# (B) Random deletion matched to KernelWrite (exploratory; authors, 26 December 2026; review point: does KernelWrite
#     just forget?). The store is the person-filtered append-only store; at each read the person's notes are cut, at
#     random, to the number of notes about that person that KernelWrite (model decides the writes, version 2) held at
#     the same read (same model, seed, case, person and stage, before or after the input), taken from KernelWrite's
#     saved read contexts (llm/explo_kw_sizes.py). The number of individual DELETE events is not saved in the rows or
#     contexts, so the match is on the stored note count. Random choice: random.Random(f"20261226|model|seed|case|
#     person|stage") over the person's notes ordered by time and text; one subset per (person, stage), drawn
#     independently for the two stages. Where KernelWrite held more notes than the store has, every note is kept
#     (counted in `capped`).
class LLMRandomDelete(LLMPersonAppend):
    """Random deletion matched to KernelWrite (exploratory)."""
    name = "Random deletion matched to KernelWrite"
    sizes = None        # {"model|seed|case|person|stage": number of notes}, set by run_llm.py --matched-sizes
    seed_tag = "20261226"

    def set_case(self, model, seed, case):
        self.key = (model, int(seed), int(case))
        self._first_read_writes = None
        self._subsets = {}
        self.capped = 0

    def notes_for(self, q, e):
        if self.sizes is None:
            raise RuntimeError("Random deletion matched to KernelWrite needs run_llm.py --matched-sizes")
        if self._first_read_writes is None:
            self._first_read_writes = self.writes
        stage = "before" if self.writes == self._first_read_writes else "after"
        if (e, stage) not in self._subsets:
            model, seed, case = self.key
            k = f"{model}|{seed}|{case}|{e}|{stage}"
            if k not in self.sizes:
                raise KeyError(f"no KernelWrite note count for {k}")
            m = int(self.sizes[k])
            pool = sorted((n for n in self.notes if n.ent == e), key=lambda n: (n.t, n.text))
            if m >= len(pool):
                self.capped += m > len(pool)
                keep = pool
            else:
                import random
                keep = random.Random(f"{self.seed_tag}|{model}|{seed}|{case}|{e}|{stage}").sample(pool, m)
            self._subsets[(e, stage)] = keep
        return list(self._subsets[(e, stage)])


# exploratory systems: run only when named (run_llm.py --systems); never part of "all", of table6.py or of the
# confirmatory rows
EXPLORATORY_SYSTEMS = {"Last-write-wins store": (LLMLastWrite, False),
                       "Person-filtered append-only store": (LLMPersonAppend, False),
                       "Random deletion matched to KernelWrite": (LLMRandomDelete, False)}
ALL_SYSTEMS = dict(SYSTEMS, **EXPLORATORY_SYSTEMS)
