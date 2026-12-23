"""Option scoring (HFModel.choose) against a direct computation, on a tiny randomly initialised Qwen3-style model
with a toy word-level tokenizer (CPU, seconds, nothing downloaded). Needs torch and transformers.

    python llm/test_option_scoring.py

choose() scores all options in one left-padded batch with explicit position ids and keeps only the last logits;
the reference runs one unpadded forward pass per option and sums the log-probabilities of the option's tokens.
Both sums, the length-normalised scores and both winners must agree (tolerance 1e-4). Exit 0 only if they do.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import llm_backend as L
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM


def main():
    words = ("<pad> <|im_start|> <|im_end|> user assistant Paris Berlin Tokyo Lima unknown lentil curry tofu bowls yes no "
             "Where does Ana live ? Options : , Reply with exactly one option").split()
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
    ok = True
    for prompt, options in (("Where does Ana live ? Options : Paris , Berlin , lentil curry , tofu bowls , unknown",
                             ["Paris", "Berlin", "lentil curry", "tofu bowls", "unknown"]),
                            ("Reply with exactly one option : yes , no , unknown", ["yes", "no", "unknown"])):
        res = m.choose(prompt, options)
        pre = tok(tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True),
                  add_special_tokens=False)["input_ids"]
        ref = []
        for o in options:
            oi = tok(o, add_special_tokens=False)["input_ids"]
            with torch.no_grad():
                lp = torch.log_softmax(model(input_ids=torch.tensor([pre + oi])).logits.float(), -1)[0]
            ref.append((sum(lp[len(pre) + j - 1, oi[j]].item() for j in range(len(oi))), len(oi)))
        for o, (b, k) in zip(options, ref):
            s, n, kk = res["scores"][o]
            good = abs(s - b) < 1e-4 and abs(n - b / k) < 1e-4 and kk == k
            ok &= good
            print(f"{'PASS' if good else 'FAIL'} {o:14s} batched {s:10.5f}  direct {b:10.5f}  tokens {k}")
        best = options[max(range(len(options)), key=lambda i: (ref[i][0], -i))]
        bestn = options[max(range(len(options)), key=lambda i: (ref[i][0] / ref[i][1], -i))]
        good = res["answer"] == best and res["answer_norm"] == bestn
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} winners: summed {res['answer']}, length-normalised {res['answer_norm']}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
