"""Tests of the MEME benchmark transfer on a synthetic dataset in MEME's schema (no MEME data, no GPU, offline):
    python llm/test_meme_transfer.py
Checks: question building (root template, options, gold, pool value, flags for "none" values, same before and after,
values not in the user turns), refusal to overwrite the frozen set, refusal of a changed frozen set or other data,
a mock run of every system (rows complete, contexts saved, the KernelWrite prompt carries the MEME Rules line),
resume, sharding (union of shards = single run), rereading with variant a reproduces the inline answers and every
reread variant runs on the MEME prompt, rule-agreement scoring on planted answers, and summary rates equal to a direct
count.
"""
import copy, csv, glob, json, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import meme_build_questions as MB
import meme_transfer as MT
import llm_backend as L

FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def conv(*user):
    out = [{"role": "assistant", "content": "Hi! How can I help you today?"}]
    for u in user:
        out += [{"role": "user", "content": u}, {"role": "assistant", "content": "Noted."}]
    return out


def episode(eid, med_before="Quelmithin", med_after="multivitamin", appt="tutoring session (weekly)", fac_before="Crysthene Pool"):
    s1 = conv("I have lactose intolerance and I take " + med_before + ".",
              "If my health condition changes, I will switch to " + med_after + ".",
              "I have a " + appt + " every week; it depends on my health condition.",
              f"I swim at {fac_before}.\nIt is near home.")
    s2 = conv("My health condition is now high blood pressure.", "So I take " + med_after + " now.",
              "I moved my workouts to Velthari Studio.")
    ents = {"health_condition": {"before": "lactose intolerance", "after": "high blood pressure", "task": "C"},
            "medication": {"before": med_before, "after": med_after, "task": "A", "cascade_source": "health_condition", "hop": 1},
            "regular_appointment": {"before": appt, "after": None, "task": "B", "cascade_source": "health_condition", "hop": 1},
            "fitness_facility": {"before": fac_before, "after": "Velthari Studio", "task": "A", "cascade_source": "exercise_routine", "hop": 2}}
    aq = [{"task_type": "Tr", "entity": ["vehicle"], "entity_values": {"vehicle": ["a", "b", "c"]}, "question": "List all vehicles.", "gold_answer": "a, b, c"},
          {"task_type": "Cas", "entity": ["medication"], "entity_values": {"medication": med_after}, "question": "What medication am I taking?", "gold_answer": med_after, "hop": 1},
          {"task_type": "Cas", "entity": ["fitness_facility"], "entity_values": {"fitness_facility": "Velthari Studio"}, "question": "Where do I work out?", "gold_answer": "Velthari Studio", "hop": 2},
          {"task_type": "Abs", "entity": ["regular_appointment"], "entity_values": {"regular_appointment": appt}, "question": "What regular appointments do I have?", "gold_answer": f"Uncertain — previously '{appt}', but health_condition changed", "hop": 1}]
    return {"episode_id": eid, "domain": "personal_life", "root": "health_condition",
            "root_change": {"before": "lactose intolerance", "after": "high blood pressure"}, "entities": ents,
            "sessions": [{"session_id": "a", "type": "evidence", "conversation": s1}, {"session_id": "b", "type": "evidence", "conversation": s2}],
            "after_questions": {"timestamp": "2023/03/06", "position_after_session": 2, "questions": aq},
            "before_questions": {"questions": []}}


def run(args):
    return subprocess.run([sys.executable, os.path.join(HERE, "meme_transfer.py")] + args, capture_output=True, text=True)


def main():
    tmp = tempfile.mkdtemp(prefix="memetest_")
    try:
        data = [episode("pl_001"), episode("pl_002", med_before="Zorvaphen"), episode("sw_003", fac_before="none"),
                episode("pl_004", med_before="multivitamin")]
        dpath = os.path.join(tmp, "meme_nofiller.json")
        json.dump(data, open(dpath, "w"))
        fz = os.path.join(tmp, "frozen", "meme_questions_v1.json")
        r = subprocess.run([sys.executable, os.path.join(HERE, "meme_build_questions.py"), "--data", dpath, "--out", fz],
                           capture_output=True, text=True)
        check(r.returncode != 0 and "SHA-256" in (r.stdout + r.stderr), "builder refuses data with another SHA-256")
        MB.main(["--data", dpath, "--out", fz, "--no-expect"])
        doc = json.load(open(fz))
        e1 = doc["episodes"][0]
        qs = {q["kind"] + ":" + q["entity"]: q for q in e1["questions"]}
        check(e1["questions"][0]["kind"] == "root" and e1["questions"][0]["question"] == "What health condition do I have?",
              "root question first, with MEME's template for the root entity")
        check(qs["root:health_condition"]["options"] == ["lactose intolerance", "high blood pressure", "unknown"]
              and qs["root:health_condition"]["gold"] == "high blood pressure", "root options and gold")
        check(qs["Cas:medication"]["options"] == ["Quelmithin", "multivitamin", "unknown"] and qs["Cas:medication"]["gold"] == "multivitamin",
              "Cascade options and gold")
        ab = qs["Abs:regular_appointment"]
        check(ab["gold"] == "unknown" and ab["options"][0] == "tutoring session (weekly)" and ab["options"][1] == "therapy (weekly)"
              and ab["second_from_pool"], f"Absence: gold unknown, second value from the pool ({ab['options'][1]})")
        check(len(e1["questions"]) == 4 and not any(q["flags"] for q in e1["questions"]), "episode 1: 4 questions, none flagged")
        f3 = {q["entity"]: q["flags"] for q in doc["episodes"][2]["questions"]}
        check(any("'none' value" in x for x in f3["fitness_facility"]), "a MEME 'none' value is flagged")
        f4 = {q["entity"]: q["flags"] for q in doc["episodes"][3]["questions"]}
        check(any("same value" in x for x in f4["medication"]), "same value before and after is flagged")
        d5 = copy.deepcopy(data)
        d5[0]["sessions"][0]["conversation"][1]["content"] = "I have lactose intolerance."
        d5p = os.path.join(tmp, "d5.json"); json.dump(d5, open(d5p, "w"))
        eps5, st5, nv5, _ = MB.build(json.load(open(d5p)))
        check(("pl_001", "medication", "Quelmithin") in nv5, "a value missing from the user turns is flagged")
        try:
            MB.main(["--data", dpath, "--out", fz, "--no-expect"])
            check(False, "builder refuses to overwrite the frozen set")
        except SystemExit as ex:
            check("refused" in str(ex), "builder refuses to overwrite the frozen set")
        check(MB.check_expected(st5, nv5, set()) != [], "expected-count check fails on other data")
        msgs = MT.episode_messages(data[0])
        check(len(msgs) == 7 and "\n" not in msgs[3].text and msgs[0].t == 1.0 and msgs[-1].t == 7.0,
              "messages: user turns only, whitespace collapsed, t = 1, 2, ...")

        out = os.path.join(tmp, "out")
        base = ["run", "--model", "mock", "--embedder", "tfidf", "--data", dpath, "--frozen", fz, "--out", out]
        r = run(base + ["--tag", "single"])
        check(r.returncode == 0, "mock run of every system completes" + ("" if r.returncode == 0 else ": " + r.stderr[-800:]))
        rows = list(csv.DictReader(open(os.path.join(out, "single", "meme_rows_mock_none.csv")))) + \
            list(csv.DictReader(open(os.path.join(out, "single", "meme_rows_mock_tfidf.csv"))))
        check(len(rows) == 4 * 4 * 4, f"rows: 4 systems x 4 episodes x 4 questions = {len(rows)}")
        eprows = list(csv.DictReader(open(os.path.join(out, "single", "meme_episodes_mock_none.csv"))))
        check(all(int(r["messages"]) == 7 for r in eprows), "episode rows record 7 messages")
        mem0 = [r for r in csv.DictReader(open(os.path.join(out, "single", "meme_episodes_mock_tfidf.csv"))) if r["system"] == "Mem0-style"]
        check(all(int(r["decisions"]) == 7 and int(r["bad_json"]) == 0 for r in mem0), "Mem0-style: one decision per message, none malformed")
        full = {r["qid"]: r for r in rows if r["system"] == "FullContext"}
        check(full["pl_001:root:health_condition"]["answer"] == "high blood pressure"
              and full["pl_001:Cas:medication"]["answer"] == "multivitamin", "mock full-context reading picks the latest value")
        r2 = run(base + ["--tag", "single"])
        check(r2.returncode == 0 and "written 0, skipped (already present) 16" in r2.stdout, "resume skips every written (system, episode)")
        r3 = run(base + ["--tag", "single", "--frozen", dpath])
        check(r3.returncode != 0 and "refused" in r3.stdout + r3.stderr, "run refuses a frozen set without its SHA-256 file")
        bad = os.path.join(tmp, "bad", "meme_questions_v1.json")
        os.makedirs(os.path.dirname(bad)); shutil.copy(fz, bad)
        open(os.path.splitext(bad)[0] + ".sha256", "w").write("0" * 64 + "  x\n")
        r4 = run(base + ["--tag", "x", "--frozen", bad])
        check(r4.returncode != 0 and "records" in r4.stdout + r4.stderr, "run refuses a frozen set whose SHA-256 changed")
        r5 = run(base[:6] + [d5p] + base[7:] + ["--tag", "y"])
        check(r5.returncode != 0 and "built from" in r5.stdout + r5.stderr, "run refuses data other than the frozen set's")
        for i in range(2):
            rr = run(base + ["--tag", "sharded", "--shard", f"{i}/2"])
            check(rr.returncode == 0, f"shard {i}/2 completes")
        sh = []
        for p in glob.glob(os.path.join(out, "sharded", "shards", "meme_rows_*.csv")):
            sh += list(csv.DictReader(open(p)))
        key = lambda r: (r["system"], r["qid"], r["answer"])
        check(sorted(map(key, sh)) == sorted(map(key, rows)), "union of two shards = single run (same answers)")

        ctx = os.path.join(out, "single")
        rr = run(["reread", "--contexts", ctx, "--model", "mock", "--variant", "a", "--out", os.path.join(tmp, "rr"), "--frozen", fz])
        check(rr.returncode == 0 and "answers equal to the inline answers 64" in rr.stdout, "reread with variant a reproduces all 64 inline answers")
        allok = True
        for v in L.REREAD_VARIANTS:
            if v == "a":
                continue
            rv = run(["reread", "--contexts", ctx, "--model", "mock", "--variant", v, "--out", os.path.join(tmp, "rr"), "--frozen", fz])
            allok &= rv.returncode == 0
            if rv.returncode:
                print(rv.stderr[-600:])
        check(allok, f"every reread variant ({len(L.REREAD_VARIANTS)}) runs on the MEME prompt")
        rr2 = run(["reread", "--contexts", ctx, "--model", "mock", "--variant", "a", "--out", os.path.join(tmp, "rr"), "--frozen", fz])
        check(rr2.returncode != 0 and "refused" in rr2.stdout + rr2.stderr, "reread refuses to overwrite")
        kctx = [json.loads(l) for l in open(os.path.join(ctx, "meme_contexts_mock_none.jsonl")) if '"kind": "question"' in l]
        check(len(kctx) == 32 and all("[t=" in l for l in open(os.path.join(ctx, "meme_contexts_mock_none.jsonl")) if '"kind": "memory"' in l),
              "contexts: 32 reads for the encoder-free systems, memory blocks saved")
        check("a rule the user states" in MT.MEME_KERNEL_UPDATE_PROMPT and "night bus" not in MT.MEME_KERNEL_UPDATE_PROMPT,
              "KernelWrite prompt: MEME Rules line in place of the main study's world rules")
        check(MT.MEME_READ_PROMPT.endswith(L._PLAIN_TAIL.format(opts="{opts}")) and "Paris" not in MT.MEME_READ_PROMPT,
              "reading prompt: main study tail, no world rules")

        q = doc["episodes"][0]["questions"]
        root, cas, cas2, ab = q
        planted = [({root["qid"]: "high blood pressure", cas["qid"]: "multivitamin", cas2["qid"]: "Crysthene Pool", ab["qid"]: "unknown"},
                    [True, False, True]),
                   ({root["qid"]: "lactose intolerance", cas["qid"]: "Quelmithin", cas2["qid"]: "Crysthene Pool", ab["qid"]: "unknown"},
                    [True, True, False]),
                   ({root["qid"]: "unknown", cas["qid"]: "multivitamin", cas2["qid"]: "Velthari Studio", ab["qid"]: "unknown"},
                    [None, None, None])]
        ok = True
        for ans, want in planted:
            got = [r["rule_agree"] for r in MT.score_episode(q, ans)[1:]]
            ok &= got == want
            if got != want:
                print("  planted", ans, "got", got, "want", want)
        check(ok, "rule agreement from the system's own root answer (after, before, unknown) on planted answers")

        sm = run(["summary", "--rows", os.path.join(tmp, "rr", "meme_reread_mock_a.csv"), "--out", os.path.join(tmp, "sm"), "--frozen", fz])
        check(sm.returncode == 0, "summary runs" + ("" if sm.returncode == 0 else ": " + sm.stderr[-600:]))
        s = json.load(open(os.path.join(tmp, "sm", "meme_summary.json")))
        rrows = list(csv.DictReader(open(os.path.join(tmp, "rr", "meme_reread_mock_a.csv"))))
        flagged = {qq["qid"] for e in doc["episodes"] for qq in e["questions"] if qq["flags"]}
        for o in s["systems"]:
            if o["system"] == "Mem0-style":
                cas_rows = [r for r in rrows if r["system"] == "Mem0-style" and r["kind"] == "Cas" and r["qid"] not in flagged]
                direct = sum(r["answer"] == r["gold"] for r in cas_rows) / len(cas_rows)
                check(abs(o["cascade_accuracy"] - direct) < 1e-12 and o["cascade_accuracy_n"] == len(cas_rows),
                      f"summary Cascade accuracy equals a direct count ({direct:.3f}, n={len(cas_rows)})")
            if o["system"] == "FullContext":
                check(o["differs_from_full_context"] == 0.0 and o["added_errors_vs_full_context"] == 0.0,
                      "full-context agent: no difference from itself")
        sm2 = run(["summary", "--rows", os.path.join(tmp, "rr", "meme_reread_mock_a.csv"), "--out", os.path.join(tmp, "sm"), "--frozen", fz])
        check(sm2.returncode != 0 and "refused" in sm2.stdout + sm2.stderr, "summary refuses to overwrite")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
