"""Test of llm/check_model_reader.py's checks on toy word-level tokenizers (needs transformers and tokenizers; no
download, no weights, CPU, seconds).

    python llm/test_check_model_reader.py

A tokenizer with every option word, the letters and "Answer:" passes every check; one without letters fails the two
letter checks; a template without a system role still passes (the project uses one user turn only); a tokenizer that
merges "Answer:" with the following word fails the continuation check. Exit 0 only if every expectation holds.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
import check_model_reader as C

WORDS = ("<pad> <s> </s> [INST] [/INST] Where does Alice live? Answer: Paris Berlin Tokyo Lima France Germany Japan Peru vegan "
         "vegetarian omnivore pescatarian steak sushi lentil curry tofu bowls night bus bike car train day unknown yes no").split()


def toy(letters=True, system=True, glue=False):
    words = list(WORDS) + (list("ABCDE") if letters else [])
    vocab = {w: i for i, w in enumerate(dict.fromkeys(words))}
    vocab["[UNK]"] = len(vocab)
    if glue:
        vocab["Answer: Paris"] = len(vocab)
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="[UNK]", eos_token="</s>")
    if system:
        tok.chat_template = "{% for m in messages %}[INST] {{ m['content'] }} [/INST] {% endfor %}"
    else:
        tok.chat_template = ("{% for m in messages %}{% if m['role'] == 'system' %}{{ raise_exception('no system role') }}{% endif %}"
                             "[INST] {{ m['content'] }} [/INST] {% endfor %}")
    if glue:
        # a tokenizer whose pre-tokenizer keeps "Answer: Paris" together breaks the continuation
        tk.pre_tokenizer = pre_tokenizers.Split("Answer: Paris", behavior="isolated")
        tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="[UNK]", eos_token="</s>")
        tok.chat_template = "{% for m in messages %}[INST] {{ m['content'] }} [/INST] {% endfor %}"
    return tok


def by_name(res):
    return {n: ok for n, ok, _ in res}


def main():
    ok = True

    def check(c, m):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + m); ok = ok and c
    r = by_name(C.run_checks(toy(), {}))
    check(all(r.values()), f"full toy tokenizer: every check passes ({sum(r.values())}/{len(r)})")
    r = by_name(C.run_checks(toy(letters=False), {}))
    letter_checks = [n for n in r if n.startswith("letters")]
    check(len(letter_checks) == 2 and not any(r[n] for n in letter_checks), "without letters: both letter checks fail")
    res = C.run_checks(toy(system=False), {})
    info = [d for n, _, d in res if n.startswith("information")]
    check(all(ok_ for _, ok_, _ in res) and info and info[0].startswith("no"), "template without a system role: passes, reported as information")
    r = by_name(C.run_checks(toy(glue=True), {}))
    check(not r['every option is a clean continuation after "Answer:"'], 'a tokenizer that merges "Answer:" with an option fails the continuation check')
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
