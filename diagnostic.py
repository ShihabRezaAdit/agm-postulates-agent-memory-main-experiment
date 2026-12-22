"""Retrieval diagnostic behind Table 4: for each retriever, how many of a person's fact notes does a question
about that person retrieve in the top-10, and how much of the top-10 is about other persons.
Writes results/diagnostic.json."""
import determinism  # noqa: F401  (fixes PYTHONHASHSEED; see determinism.py)
import json, os, random
from world import gen_cases, QUERY, NAMES
from logic import ATTR_LIST
from retrieval import make_emb, clear_cache
from systems import make_systems

out = {}
for en in ("tfidf", "bm25", "hybrid", "static"):
    emb = make_emb(en)
    rec = oth = n = 0
    full = 0
    for seed in range(400, 404):
        for case in gen_cases(seed, 5, n_ent=8, p_told=0.6, n_inert=20):
            clear_cache()
            s = make_systems(emb, 8, which=["AppendRAG"])[0]
            for m in case["hist"]:
                s.write(m)
            s.write(case["msg_phi"])
            e = case["entity"]
            facts = {x.id for x in s.notes if x.ent == e and x.f.parts}
            for a in ATTR_LIST:
                got = s._search(QUERY[a].format(E=NAMES[e]), 10)
                ids = {x.id for x in got}
                r = len(ids & facts) / len(facts)
                rec += r; full += int(r == 1.0)
                oth += sum(1 for x in got if x.ent != e) / 10
                n += 1
    out[en] = {"fact_recall_at_10": 100 * rec / n, "all_facts_retrieved": 100 * full / n, "other_person_share": 100 * oth / n, "questions": n}
    print(en, out[en], flush=True)
from paths import RESULTS
os.makedirs(RESULTS, exist_ok=True)
json.dump(out, open(os.path.join(RESULTS, "diagnostic.json"), "w"), indent=1)
