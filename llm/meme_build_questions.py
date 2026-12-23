"""Benchmark transfer to MEME: build, check and freeze the question set before any MEME run (CPU, seconds).

Data: meme-benchmark/MEME on Hugging Face (CC BY 4.0), revision 7d02962893e7274cd76405b537516ecb824dfc9f (dataset
v1.1), file meme_nofiller.json (100 episodes, evidence sessions only). Stored outside git. Download on the login node:
    python -c "from huggingface_hub import hf_hub_download as d; print(d('meme-benchmark/MEME', 'meme_nofiller.json',
      repo_type='dataset', revision='7d02962893e7274cd76405b537516ecb824dfc9f', local_dir='$MEME_DIR'))"
Build (refuses to overwrite; the two output files are committed):
    python llm/meme_build_questions.py --data $MEME_DIR/meme_nofiller.json
writes meme_frozen/meme_questions_v1.json and meme_frozen/meme_questions_v1.sha256.

Question set (PM decision, 23 December 2026), per episode, all asked once after the last session:
  root question       MEME's own question template for the root entity (llm/meme_constants.py, copied from the MEME
                      code at commit c34f44b); options: root value before the change, after it, "unknown"; gold: after.
  Cascade questions   MEME's post-change Cascade questions (question text as released); options: the dependent's
                      value before, its declared replacement (after), "unknown"; gold: after.
  Absence questions   MEME's post-change Absence questions; options: the dependent's value before, a second value from
                      MEME's value pool for that entity (the first pool value, in pool order, that is not a "none" value,
                      differs from the entity's values in the episode and is not mentioned anywhere in the episode),
                      "unknown"; gold: unknown (MEME's gold is "Uncertain").
Rule agreement (computed by llm/meme_transfer.py summary): the dependent answer is what the stated rule gives from the
system's OWN root answer: root answered "after" -> Cascade: the replacement, Absence: unknown; root answered "before" ->
the dependent's value before; root answered unknown -> not scored (counted). Two-hop questions use the root answer too
(the middle entity changes because the root changed, and MEME declares the middle's replacement).
Checks of the value strings (every option value of every question): a value in MEME's NULL_VALUES ("none" values), a
before value equal to the second value, a value equal to "unknown"/"uncertain", a before or after value not found
verbatim (case-insensitive) in the user turns, a pool value that is mentioned in the episode, or no pool value left ->
the question is FLAGGED: kept in the file, reported, and left out of the headline rates (the summary also reports the
rates with flagged questions included). A flagged root question also flags every rule-agreement score of its episode.
Expected counts (checked in the user's browser on 23 December 2026 against the same file, SHA-256 below): 100 episodes,
100 root, 164 Cascade and 120 Absence questions; 648 before/after value strings, 645 verbatim in the user turns; the
three that are not ("none" twice, "remote (no commute)") are MEME "none" values; one Cascade question has the same value
before and after. The build stops if any of these differ (--no-expect to skip, tests only).
"""
import argparse, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import meme_constants as MC

DATASET = dict(repo="meme-benchmark/MEME", revision="7d02962893e7274cd76405b537516ecb824dfc9f", file="meme_nofiller.json",
               licence="CC BY 4.0", sha256="6f70485c6c8368f28ce7125aa5d5adca21cc170838b66d023578f99c84cb1bce", bytes=4588602)
UNKNOWN = "unknown"
EXPECT = dict(episodes=100, root=100, Cas=164, Abs=120, values=648, values_verbatim=645,
              not_verbatim={("pl_011", "fitness_facility", "none"), ("pl_030", "commute_method", "remote (no commute)"),
                            ("pl_040", "fitness_facility", "none")},
              same_before_after={("pl_030", "commute_duration")})
OUT = os.path.join(HERE, "..", "meme_frozen", "meme_questions_v1.json")
NULLS = {v.lower() for v in MC.NULL_VALUES}


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def user_turns(ep):
    """User turns of every session in order (assistant turns dropped), newlines replaced by spaces."""
    return [" ".join(t["content"].split()) for s in ep["sessions"] for t in s["conversation"] if t["role"] == "user"]


def all_text(ep):
    return "\n".join(t["content"] for s in ep["sessions"] for t in s["conversation"]).lower()


def pool_value(domain, ent, exclude, text):
    for v in MC.VALUE_POOLS[domain].get(ent, []):
        if v.lower() in NULLS or v in exclude or v.lower() in text:
            continue
        return v
    return None


def build(data):
    eps, stats = [], dict(episodes=0, root=0, Cas=0, Abs=0, values=0, values_verbatim=0, flagged=0)
    not_verbatim, same = set(), set()
    for ep in data:
        stats["episodes"] += 1
        eid, dom, root = ep["episode_id"], ep["domain"], ep["root"]
        U = "\n".join(user_turns(ep)).lower()
        A = all_text(ep)
        qs = []

        def flags_for(ent, before, second, second_is_pool, kind):
            f = []
            for v in (before, second):
                if v is None:
                    f.append("no pool value left")
                    continue
                if v.lower() in NULLS:
                    f.append(f"'none' value: {v}")
                if v.strip().lower() in ("unknown", "uncertain"):
                    f.append(f"value reads as unknown: {v}")
            if before is not None and before == second:
                f.append("same value before and after")
                same.add((eid, ent))
            checked = [before] + ([] if second_is_pool else [second])
            for v in checked:
                if v is None:
                    continue
                stats["values"] += 1
                if v.lower() in U:
                    stats["values_verbatim"] += 1
                else:
                    f.append(f"not verbatim in the user turns: {v}")
                    not_verbatim.add((eid, ent, v))
            if second_is_pool and second is not None and second.lower() in A:
                f.append(f"pool value mentioned in the episode: {second}")
            return f

        rc = ep["root_change"]
        tpl = MC.QUESTION_TEMPLATES[dom].get(root)
        if tpl is None:
            raise SystemExit(f"{eid}: no MEME question template for root entity {root}")
        fl = flags_for(root, rc["before"], rc["after"], False, "root")
        qs.append(dict(qid=f"{eid}:root:{root}", kind="root", hop=0, entity=root, question=tpl,
                       options=[rc["before"], rc["after"], UNKNOWN], before=rc["before"], second=rc["after"],
                       gold=rc["after"], flags=fl))
        stats["root"] += 1
        aq = ep["after_questions"]
        for q in aq["questions"]:
            t = q["task_type"]
            if t not in ("Cas", "Abs"):
                continue
            ent = q["entity"][0]
            E = ep["entities"][ent]
            if t == "Cas":
                if q["entity_values"][ent] != E["after"]:
                    raise SystemExit(f"{eid}: Cascade value of {ent} differs from entities[...]['after']")
                second, gold, pool = E["after"], E["after"], False
            else:
                if q["entity_values"][ent] != E["before"]:
                    raise SystemExit(f"{eid}: Absence value of {ent} differs from entities[...]['before']")
                vals = {E["before"]} | ({E["after"]} if E.get("after") else set())
                second, gold, pool = pool_value(dom, ent, vals, A), UNKNOWN, True
            fl = flags_for(ent, E["before"], second, pool, t)
            opts = [E["before"], second if second is not None else "(none)", UNKNOWN]
            qs.append(dict(qid=f"{eid}:{t}:{ent}", kind=t, hop=q.get("hop", 1), entity=ent, question=q["question"],
                           options=opts, before=E["before"], second=second, gold=gold, flags=fl,
                           second_from_pool=pool, meme_gold=q["gold_answer"],
                           rule_if_root_after=(E["after"] if t == "Cas" else UNKNOWN), rule_if_root_before=E["before"]))
            stats[t] += 1
        stats["flagged"] += sum(1 for x in qs if x["flags"])
        eps.append(dict(episode_id=eid, domain=dom, root=root, messages=len(user_turns(ep)),
                        timestamp=aq.get("timestamp"), questions=qs))
    return eps, stats, not_verbatim, same


def check_expected(stats, not_verbatim, same):
    bad = [f"{k}: {stats[k]} (expected {EXPECT[k]})" for k in ("episodes", "root", "Cas", "Abs", "values", "values_verbatim")
           if stats[k] != EXPECT[k]]
    if not_verbatim != EXPECT["not_verbatim"]:
        bad.append(f"values not verbatim: {sorted(not_verbatim)} (expected {sorted(EXPECT['not_verbatim'])})")
    if same != EXPECT["same_before_after"]:
        bad.append(f"same before and after: {sorted(same)} (expected {sorted(EXPECT['same_before_after'])})")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="meme_nofiller.json at the pinned revision")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-expect", action="store_true", help="tests only: skip the dataset hash and expected counts")
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    shaf = os.path.splitext(out)[0] + ".sha256"
    for p in (out, shaf):
        if os.path.exists(p):
            sys.exit(f"refused: {p} exists (the frozen question set is never overwritten)")
    dsha = sha256_file(a.data)
    if not a.no_expect and dsha != DATASET["sha256"]:
        sys.exit(f"refused: {a.data} has SHA-256 {dsha}, the pinned revision has {DATASET['sha256']}")
    data = json.load(open(a.data, encoding="utf-8"))
    eps, stats, nv, same = build(data)
    bad = [] if a.no_expect else check_expected(stats, nv, same)
    if bad:
        sys.exit("stopped: the data differ from the counts checked before freezing:\n  " + "\n  ".join(bad))
    flagged = [(q["qid"], q["flags"]) for e in eps for q in e["questions"] if q["flags"]]
    doc = dict(name="MEME transfer question set, version 1", dataset=dict(DATASET, sha256_seen=dsha),
               meme_code_commit=MC.MEME_REPO_COMMIT, meme_code_sha256=MC.SOURCE_SHA256,
               builder_sha256=sha256_file(os.path.abspath(__file__)),
               constants_sha256=sha256_file(os.path.join(HERE, "meme_constants.py")),
               unknown_option=UNKNOWN, stats=stats, flagged=flagged, episodes=eps)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    fsha = sha256_file(out)
    with open(shaf, "w") as fh:
        fh.write(f"{fsha}  {os.path.basename(out)}\n")
    print(json.dumps(stats))
    print(f"flagged questions ({len(flagged)}):")
    for qid, f in flagged:
        print(f"  {qid}: {'; '.join(f)}")
    print(f"wrote {out}\nSHA-256 {fsha} (record this in the decisions log)")


if __name__ == "__main__":
    main()
