"""Rating workbook for the naturalness and clarity check of generated messages (internal plan, decisions log,
22 December 2026): 100 messages drawn at random from all generated messages that state facts (history facts, test
inputs and their restatements) of the test cases, two raters who are not authors, blinded, two questions:
Clear (does the message state exactly the intended fact: yes / no / unclear) and Natural (natural / acceptable /
awkward), plus an optional note. Descriptive only; nothing depends on it.

    python naturalness/make_workbook.py [--out results_naturalness]

Pool: the main real-model case list (test seeds 1000-1004, 6 cases per input class, 8 persons, 20 inert notes);
per case the history messages that state at least one fact, the test input, its restatement (paraphrase or
rule-equivalent) and the two-fact input; inert notes are left out (they state no intended fact, so Clear cannot be
judged). Identical texts count once. Sample (random.Random(SAMPLING_SEED), pool in sorted order): first one text
of each message kind at random (history fact, test input, paraphrase restatement, rule-equivalent restatement,
two-fact input), so that every kind named in the plan appears even where it is rare (the rule-equivalent
restatements are 5 of 947 texts), then the remaining texts at random from the rest of the pool; the script stops if
the sample misses one of the seven attributes. Order: shuffled with the same generator; neutral IDs M001-M100.

Writes (never overwriting; an existing folder is refused):
  Rater_A_ratings.xlsx, Rater_B_ratings.xlsx   identical items; send one to each rater
  Instructions_for_raters.txt                  the instruction text (also the first sheet of each workbook)
  key_DO_NOT_SEND.csv                          item ID -> seed, case, class, message kind, attributes (for analysis)
  manifest.json                                sampling seed, pool size, counts, SHA-256 of the item list
"""
import argparse, csv, hashlib, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
import determinism  # noqa: F401
from world import gen_cases, NAMES, surf
from logic import ATTR_LIST

SAMPLING_SEED = 20261222
N_ITEMS = 100
TEST_SEEDS = range(1000, 1005)
PER_CLASS, N_ENT, P_TOLD, N_INERT = 6, 8, 0.6, 20
ATTR_WORDS = {"city": "city of residence", "country": "country of residence", "office": "on-site office", "diet": "diet",
              "dish": "favourite dish", "commute": "commute", "shift": "shift"}
CLEAR = ["yes", "no", "unclear"]
NATURAL = ["natural", "acceptable", "awkward"]
INSTRUCTIONS = """Rating generated sentences: instructions

Thank you for helping. You will read 100 short sentences that a computer program generated. Each sentence is meant to
state one or two simple facts about a fictional person (for example where the person lives, their diet or their
commute). The facts it is meant to state are shown next to it, under "Intended fact(s)". Please answer two
questions for every sentence. There are no right or wrong answers about your taste; we want your honest reading.

Question 1, Clear: does the sentence state exactly the intended fact(s)?
  yes      - the sentence says the intended fact(s), nothing more and nothing different
  no       - the sentence says something else, leaves a fact out, or adds a different fact
  unclear  - you cannot tell what the sentence means, or it could mean more than one thing

Question 2, Natural: does the sentence read like something a person would write?
  natural     - a person could well have written it
  acceptable  - understandable and correct, but a person would probably phrase it differently
  awkward     - clumsy, odd or ungrammatical

Note (optional): anything you want to tell us about a sentence.

How to fill in the sheet "Ratings":
  - Choose a value from the drop-down list in the columns "Clear" and "Natural" for every row; leave none empty.
  - Do not change the columns "Item", "Sentence" or "Intended fact(s)" (they are locked against accidental edits).
  - Rate on your own; please do not discuss the sentences with the other rater until you have both returned the file.
  - It takes about one hour. You may stop and continue later; save the file and send it back when every row is done.
No information about you is collected: the file contains only your answers about the sentences.
"""


def fact_words(f):
    out = []
    for (e, a, v, neg) in f.lits:
        out.append(f"{NAMES[e]}, {ATTR_WORDS[a]}: {'not ' if neg else ''}{surf(v)}")
    return out


def pool():
    items = {}
    for seed in TEST_SEEDS:
        for c in gen_cases(seed, PER_CLASS, n_ent=N_ENT, p_told=P_TOLD, n_inert=N_INERT):
            msgs = [("history fact", m) for m in c["hist"] if m.facts]
            msgs += [("test input", c["msg_phi"]), (f"restatement ({c['ext_kind']})", c["msg_psi"]), ("two-fact input", c["msg_conj"])]
            for kind, m in msgs:
                facts = [x for _, f in m.facts for x in fact_words(f)]
                attrs = sorted({lit[1] for _, f in m.facts for lit in f.lits})
                if m.text not in items:
                    items[m.text] = dict(text=m.text, facts=facts, attrs=attrs, kind=kind, seed=seed, case=c["id"], cls=c["cls"])
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results_naturalness"))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        sys.exit(f"refused: {out} exists (never overwritten); move it aside first")
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, Protection
    from openpyxl.worksheet.datavalidation import DataValidation
    P = pool()
    rng = random.Random(SAMPLING_SEED)
    texts = sorted(P)
    chosen = []
    for kind in sorted({P[t]["kind"] for t in texts}):
        chosen.append(rng.choice([t for t in texts if P[t]["kind"] == kind]))
    rest = [t for t in texts if t not in chosen]
    chosen += rng.sample(rest, N_ITEMS - len(chosen))
    rng.shuffle(chosen)
    attrs = {x for t in chosen for x in P[t]["attrs"]}
    if attrs != set(ATTR_LIST):
        sys.exit(f"sample misses attributes {sorted(set(ATTR_LIST) - attrs)}; stop (sampling seed {SAMPLING_SEED})")
    items = [dict(id=f"M{i + 1:03d}", **P[t]) for i, t in enumerate(chosen)]
    os.makedirs(out)
    open(os.path.join(out, "Instructions_for_raters.txt"), "w").write(INSTRUCTIONS)
    for rater in ("A", "B"):
        wb = Workbook()
        ws0 = wb.active
        ws0.title = "Instructions"
        for i, line in enumerate(INSTRUCTIONS.split("\n"), 1):
            ws0.cell(row=i, column=1, value=line)
        ws0.column_dimensions["A"].width = 120
        ws = wb.create_sheet("Ratings")
        head = ["Item", "Sentence", "Intended fact(s)", "Clear", "Natural", "Note (optional)"]
        ws.append(head)
        for c in ws[1]:
            c.font = Font(bold=True)
        for it in items:
            ws.append([it["id"], it["text"], "; ".join(it["facts"]), None, None, None])
        for col, w in zip("ABCDEF", (8, 70, 55, 11, 13, 40)):
            ws.column_dimensions[col].width = w
        n = len(items) + 1
        for row in ws.iter_rows(min_row=2, max_row=n):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
            for c in row[3:6]:
                c.protection = Protection(locked=False)
        for col, opts in (("D", CLEAR), ("E", NATURAL)):
            dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True, showErrorMessage=True,
                                errorTitle="Not an allowed value", error="Please choose a value from the list.")
            ws.add_data_validation(dv)
            dv.add(f"{col}2:{col}{n}")
        ws.freeze_panes = "B2"
        ws.protection.sheet = True          # locks the item columns against accidental edits; no password
        wb.active = 1
        wb.save(os.path.join(out, f"Rater_{rater}_ratings.xlsx"))
    with open(os.path.join(out, "key_DO_NOT_SEND.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "text", "facts", "attrs", "kind", "seed", "case", "cls"])
        w.writeheader()
        for it in items:
            w.writerow(dict(it, facts="; ".join(it["facts"]), attrs=",".join(it["attrs"])))
    from collections import Counter
    digest = hashlib.sha256("\n".join(f"{it['id']}\t{it['text']}" for it in items).encode()).hexdigest()
    json.dump(dict(sampling_seed=SAMPLING_SEED, n_items=N_ITEMS, test_seeds=list(TEST_SEEDS), per_class=PER_CLASS,
                   pool_unique_texts=len(P), pool_by_kind=dict(Counter(v["kind"] for v in P.values())),
                   sample_by_kind=dict(Counter(it["kind"] for it in items)), sample_by_attribute=dict(Counter(x for it in items for x in it["attrs"])),
                   items_sha256=digest, clear_options=CLEAR, natural_options=NATURAL), open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(f"pool {len(P)} unique texts, by kind {dict(Counter(v['kind'] for v in P.values()))}")
    print(f"pool {len(P)} unique texts; sample {N_ITEMS}; by kind {dict(Counter(it['kind'] for it in items))}")
    print(f"by attribute {dict(Counter(x for it in items for x in it['attrs']))}; written to {out}")


if __name__ == "__main__":
    main()
