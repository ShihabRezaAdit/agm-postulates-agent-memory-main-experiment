"""Lettered reading (HFModel.choose_letter) against a direct computation, on a tiny randomly initialised Qwen3-style
model with a toy word-level tokenizer (CPU, seconds, nothing downloaded). Needs torch and transformers.

    python llm/test_letter_reading.py

choose_letter() takes the log-probability of each offered letter as the first token of the reply from one forward
pass with only the last logits kept; the reference runs the full forward pass and reads the last position. Scores
(tolerance 1e-4), the winner, the probability mass on the letters and the refusal of a letter that is not a single
token are checked; and the same with the answer prefix (reread variants), for letters and for summed option scores. Exit 0 only if every check passes.
"""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import llm_backend as L
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM


def build(letters=True):
    words = ("<pad> <|im_start|> <|im_end|> user assistant Paris Berlin Tokyo Lima unknown yes no Where does Ana live ? "
             "Options : Reply with the letter of exactly one option . Answer:").split()
    if letters:
        words += list("ABCDE")
    vocab = {w: i for i, w in enumerate(words)}
    vocab["[UNK]"] = len(vocab)
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="[UNK]", eos_token="<|im_end|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> {% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}")
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=256, pad_token_id=0)
    model = Qwen3ForCausalLM(cfg).eval()
    m = L.HFModel.__new__(L.HFModel)
    L.CallLog.__init__(m)
    m.tok, m.model, m.template_kw = tok, model, {}
    return m, tok, model


def main():
    ok = True
    m, tok, model = build()
    for prompt, options in (("Where does Ana live ? Options : A . Paris B . Berlin C . Tokyo D . Lima E . unknown "
                             "Reply with the letter of exactly one option .", ["Paris", "Berlin", "Tokyo", "Lima", "unknown"]),
                            ("Options : A . yes B . no C . unknown Reply with the letter of exactly one option .", ["yes", "no", "unknown"])):
        res = m.choose_letter(prompt, options)
        pre = tok(tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True),
                  add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            lp = torch.log_softmax(model(input_ids=torch.tensor([pre])).logits.float(), -1)[0, -1]
        ref = [lp[tok(c, add_special_tokens=False)["input_ids"][0]].item() for c in "ABCDE"[:len(options)]]
        for o, r in zip(options, ref):
            letter, s = res["scores"][o]
            good = abs(s - r) < 1e-4
            ok &= good
            print(f"{'PASS' if good else 'FAIL'} {letter} {o:8s} choose_letter {s:10.5f}  direct {r:10.5f}")
        best = options[max(range(len(options)), key=lambda i: (ref[i], -i))]
        mass = sum(math.exp(x) for x in ref)
        good = res["answer"] == best and abs(res["letter_mass"] - mass) < 1e-4
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} winner {res['answer']} ({res['letter']}), letter mass {res['letter_mass']:.5f} (direct {mass:.5f})")
    # answer prefix (reread variants): letters after "Answer:" and options scored as continuations
    prompt, options = ("Where does Ana live ? Options : A . Paris B . Berlin C . unknown Reply with the letter of exactly one option .",
                       ["Paris", "Berlin", "unknown"])
    res = m.choose_letter(prompt, options, prefix="Answer:")
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True) + "Answer:"
    pre = tok(text, add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=torch.tensor([pre])).logits.float(), -1)[0, -1]
    good = all(abs(res["scores"][o][1] - lp[tok(c, add_special_tokens=False)["input_ids"][0]].item()) < 1e-4 for o, c in zip(options, "ABC"))
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} lettered reading after the answer prefix equals a direct forward pass")
    res = m.choose("Where does Ana live ? Options : Paris , Berlin , unknown", ["Paris", "lentil curry", "unknown"], prefix="Answer:")
    text = tok.apply_chat_template([{"role": "user", "content": "Where does Ana live ? Options : Paris , Berlin , unknown"}], tokenize=False,
                                   add_generation_prompt=True) + "Answer:"
    pre = tok(text, add_special_tokens=False)["input_ids"]
    good = True
    for o in ["Paris", "lentil curry", "unknown"]:
        oi = tok(text + " " + o, add_special_tokens=False)["input_ids"][len(pre):]
        with torch.no_grad():
            lq = torch.log_softmax(model(input_ids=torch.tensor([pre + oi])).logits.float(), -1)[0]
        ref = sum(lq[len(pre) + j - 1, oi[j]].item() for j in range(len(oi)))
        good &= abs(res["scores"][o][0] - ref) < 1e-4 and res["scores"][o][2] == len(oi)
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} summed option scores after the answer prefix equal a direct computation")
    m2, _, _ = build(letters=False)
    try:
        m2.choose_letter("Options : Paris Berlin", ["Paris", "Berlin"])
        refused = False
    except ValueError:
        refused = True
    ok &= refused
    print(f"{'PASS' if refused else 'FAIL'} a letter that is not a single token is refused")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
