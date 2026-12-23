"""Reader checks for a model's tokenizer and chat template (tokenizer only, no weights; CPU, seconds once cached).

    python llm/check_model_reader.py --model mistral-7b      (or phi4-mini, qwen3-8b, llama3.1-8b, qwen3-14b)

Checks, each printed with PASS or FAIL (exit 1 on any FAIL):
  1. how the prompts are placed: every project prompt is ONE user turn (no system message anywhere: READ_PROMPT,
     the Mem0-style released update message, the KernelWrite prompt), rendered with add_generation_prompt; the tail
     of the rendered text is printed; whether the template accepts a system role is printed for information (the
     Mistral template has none, which the project does not need);
  2. lettered reading without the prefix: the letters A-E are single tokens of their own (HFModel.letter_ids);
  3. lettered reading after the answer prefix "Answer:": every letter has a single-token form ("A" or " A") and no
     two letters share one (HFModel.letter_cands);
  4. summed reading after the answer prefix: for every option of every question and of the probes, the rendered
     prompt + "Answer:" tokenizes to the same ids with and without " <option>" appended (the option's tokens are a
     clean continuation), and the option has at least one token;
  5. the project's chat-template report (llm_backend.check_chat_template).
The check functions take a tokenizer and the template keyword arguments, so the tests run them on a toy tokenizer.
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import llm_backend as L
from logic import ATTRS
from world import surf


class _TokOnly(L.HFModel):
    def __init__(self, tok, template_kw):            # no weights: only what the token checks use
        L.CallLog.__init__(self)
        self.tok, self.template_kw = tok, template_kw


def option_lists():
    out = [[surf(v) for v in ATTRS[a]] + ["unknown"] for a in ATTRS]
    return out + [["yes", "no", "unknown"]]


def run_checks(tok, template_kw, prompt="Where does Alice live?"):
    res, m = [], _TokOnly(tok, template_kw)

    def rec(name, ok, detail=""):
        res.append((name, bool(ok), detail))
    user = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True, **template_kw)
        rec("one user turn renders with the generation prompt", True, repr(text[-80:]))
    except Exception as ex:
        rec("one user turn renders with the generation prompt", False, str(ex)[:200])
        return res
    try:
        tok.apply_chat_template([{"role": "system", "content": "x"}] + user, tokenize=False, add_generation_prompt=True, **template_kw)
        rec("information: the template accepts a system role (not used by the project)", True, "yes")
    except Exception as ex:
        rec("information: the template accepts a system role (not used by the project)", True, f"no ({str(ex)[:80]})")
    try:
        ids = m.letter_ids(5)
        rec("letters A-E are single tokens of their own (no prefix)", True, str(ids))
    except Exception as ex:
        rec("letters A-E are single tokens of their own (no prefix)", False, str(ex)[:200])
    try:
        c = m.letter_cands(5)
        rec('letters A-E after "Answer:" have single-token forms, none shared', True, str(c))
    except Exception as ex:
        rec('letters A-E after "Answer:" have single-token forms, none shared', False, str(ex)[:200])
    pre_text = text + L.ANSWER_PREFIX
    pre = list(tok(pre_text, add_special_tokens=False)["input_ids"])
    bad = []
    for opts in option_lists():
        for o in opts:
            full = list(tok(pre_text + " " + o, add_special_tokens=False)["input_ids"])
            if full[:len(pre)] != pre or len(full) == len(pre):
                bad.append(o)
    rec('every option is a clean continuation after "Answer:"', not bad, f"failing: {bad}" if bad else f"{sum(len(x) for x in option_lists())} options")
    try:
        rep = L.check_chat_template(tok, template_kw)
        rec("chat-template report", True, json.dumps({k: rep[k] for k in ("thinking_switch_changes_prompt", "same_ids_as_tokenized_template") if k in rep}))
    except Exception as ex:
        rec("chat-template report", False, str(ex)[:200])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(L.MODELS))
    a = ap.parse_args()
    from transformers import AutoTokenizer
    name, rev, kw, _ = L.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    ok = True
    print(f"model {a.model}: {name} at {rev}; template keyword arguments {kw}")
    for n, good, d in run_checks(tok, kw):
        print(f"{'PASS' if good else 'FAIL'} {n}: {d}")
        ok &= good
    print("READER CHECKS PASS" if ok else "READER CHECKS FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
