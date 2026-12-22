"""Checks what the chat template of a model renders (tokenizer only: no GPU, no model weights).

    python llm/check_chat_template.py --model qwen3-8b

Prints, for the pinned revision: the end of the rendered prompt with the configured template arguments and with
thinking switched on, off and not set; whether switching thinking changes the prompt; whether the configured prompt
ends with the empty thinking block that switches thinking off in Qwen3; whether <think> and </think> are special
tokens (decode with skip_special_tokens=True would then drop the tags but keep the thinking text); the tokenizer's
sanitize_control_tokens setting; and whether tokenizing the rendered text gives the same ids as the template's own
tokenization. Also shows the end of a rendered question prompt. Exit 1 if a model with enable_thinking=False in its
template arguments does not get the empty thinking block.
"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llm_backend as L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b", choices=list(L.MODELS))
    a = ap.parse_args()
    import transformers
    from transformers import AutoTokenizer
    name, rev, kw, _ = L.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    print(f"model {name} @ {rev}; transformers {transformers.__version__}")
    chk = L.check_chat_template(tok, kw)
    for k, v in chk.items():
        print(f"  {k}: {v!r}")
    q = L.READ_PROMPT.format(mem="[t=0.001] Ana lives in Paris.", q="Where does Ana live?", opts="Paris, Berlin, Tokyo, Lima, unknown")
    text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, **kw)
    print("end of a rendered question prompt:", repr(text[-160:]))
    if kw.get("enable_thinking") is False and not chk.get("configured_prompt_has_empty_think_block"):
        print("PROBLEM: enable_thinking=False does not produce the empty thinking block; thinking may be on")
        sys.exit(1)
    print("OK" if kw.get("enable_thinking") is False else "no thinking switch configured for this model")


if __name__ == "__main__":
    main()
