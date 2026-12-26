"""EXPLORATORY tables (authors' decision, 26 December 2026; not in the analysis plan). Four experiments that answer likely
reviewer objections; nothing here reads or writes the confirmatory final_e2_* folders except to read them.

Subcommands (CPU; every output file starts with the line "EXPLORATORY (not in the analysis plan)"; outputs are never
overwritten):
  recency       full-context agent with recency instruction: five postulates and added rates against both the
                full-context agent and this stronger reference; KernelWrite's H6-style comparison against it
      python llm/explo_tables.py recency --model qwen3-8b --recency results_llm/explo_recency/rows_qwen3-8b \
          --final results_llm/final_e2_qwen3-8b --out results_llm/explo_recency/summary_qwen3-8b
  lww           last-write-wins store: five postulates overall and per input class, next to KernelWrite with exact
                writes (same reader, kernel writes) and the full-context agent
      python llm/explo_tables.py lww --model qwen3-8b --lww results_llm/explo_lww/rows_qwen3-8b \
          --final results_llm/final_e2_qwen3-8b --out results_llm/explo_lww/summary_qwen3-8b
  controls      person-filtered append-only store and random deletion matched to KernelWrite (review points: reading
                only the person's notes; "does KernelWrite just forget?"): five postulates overall and per input class,
                added over the full-context agent, and KernelWrite (model decides the writes) minus each control
      python llm/explo_tables.py controls --model qwen3-8b --controls results_llm/explo_controls_e2/rows_qwen3-8b \
          --final results_llm/final_e2_qwen3-8b --out results_llm/explo_controls_e2/summary_qwen3-8b
  phi-check     the Phi-4-mini KernelWrite rerun on test seed 1000 against the stored final rows (exit 1 on any
                difference, with the differences listed)
      python llm/explo_tables.py phi-check --rerun results_llm/explo_phi_diag/rows_e2 --final results_llm/final_e2_phi4-mini
  phi-classify  what the input's own write did in every success-failure case of the rerun (runs phi-check first and
                stops if it fails)
      python llm/explo_tables.py phi-classify --rerun results_llm/explo_phi_diag/rows_e2 --final results_llm/final_e2_phi4-mini \
          --raw results_llm/explo_phi_diag/raw --rerun-contexts results_llm/explo_phi_diag --out results_llm/explo_phi_diag/summary
  meme-shared   MEME rule agreement on the dependent questions scorable for all four systems, KernelWrite minus each
                system with a paired episode bootstrap (the planned per-system rates come from meme_transfer.py summary)
      python llm/explo_tables.py meme-shared --rows results_llm/meme_llama3.1-8b/reread/meme_reread_llama3.1-8b_e2.csv \
          --out results_llm/meme_llama3.1-8b/summary_shared
Intervals: 95% percentile bootstrap, 2,000 resamples, seed 20261226 (exploratory); seed intervals resample world
seeds, case intervals resample cases (paired for differences); the H6-style comparison uses the 90% case interval and
the planned margin of +/-5 points with table6.h6_label.
"""
import argparse, csv, glob, json, os, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import table6 as T6

HEADER = "EXPLORATORY (not in the analysis plan)"
POST = T6.POSTULATES
PNAME = {"success": "success", "consistency": "consistency", "inclusion": "inclusion", "vacuity": "vacuity",
         "relevance": "non-interference"}
FC, KM, KX = "FullContext", "KernelWrite (model decides the writes)", "KernelWrite with exact writes (upper bound)"
FCR = "Full-context agent with recency instruction"
LWW = "Last-write-wins store"
PFA = "Person-filtered append-only store"
RDM = "Random deletion matched to KernelWrite"
RDM_LABEL = "Random deletion matched to KernelWrite on stored note count"   # display label (authors, 26 December 2026)
CLASSES = ["consistent", "redundant", "direct", "indirect", "mixed", "joint", "retract"]
SEED = 20261226
COMPARE = ("success", "consistency", "inclusion", "vacuity", "relevance", "answers", "decisions", "bad_json")


def out_paths(out, names):
    os.makedirs(out, exist_ok=True)
    paths = [os.path.join(out, n) for n in names]
    for p in paths:
        if os.path.exists(p):
            sys.exit(f"refused: {p} exists (never overwritten)")
    return paths


def expected(model):
    return 84 if model == "qwen3-14b" else 210


def load(folder):
    """table6.load, tolerant of empty count columns (rows rebuilt without inline rows)."""
    rows = []
    for p in sorted(glob.glob(os.path.join(folder, "rows_*.csv"))):
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                for k in POST:
                    r[k] = T6.as_flag(r[k])
                for k in ("seed", "case", "answers", "unparsed", "decisions", "bad_json", "llm_calls"):
                    r[k] = int(r[k] or 0)
                rows.append(r)
    if not rows:
        sys.exit(f"stopped: no rows_*.csv in {folder}")
    return rows


def by_sys(rows, model):
    d = {}
    for r in rows:
        if r["model"] == model:
            d.setdefault(r["system"], {})[(r["seed"], r["case"])] = r
    return d


def ci_str(lo, hi):
    return "" if lo is None else f"[{100 * lo:.1f}, {100 * hi:.1f}]"


def rate_ci(rs, k, rng, n):
    v, cnt = T6.rate(rs, k)
    groups = {}
    for r in rs:
        groups.setdefault(r["seed"], []).append(r)
    lo, hi = T6.boot(groups, lambda pool: T6.rate(pool, k)[0], n, rng)
    return v, cnt, lo, hi


def added(a, b, k, rng, n, level=0.95):
    """Paired per-case difference a - b of flag k (cases where both are defined); seed and case intervals."""
    pairs = [(key, a[key][k], b[key][k]) for key in a if key in b and a[key][k] is not None and b[key][k] is not None]
    if not pairs:
        return None
    d = [(key, float(x) - float(y)) for key, x, y in pairs]
    stat = lambda pool: sum(v for _, v in pool) / len(pool) if pool else None
    seeds = {}
    for key, v in d:
        seeds.setdefault(key[0], []).append((key, v))
    cases = {key: [(key, v)] for key, v in d}
    return dict(pp=stat(d), n=len(d), seed=T6.boot(seeds, stat, n, rng, level), case=T6.boot(cases, stat, n, rng, level))


def check_complete(d, systems, model, want=0):
    want = want or expected(model)
    bad = {s: len(d.get(s, {})) for s in systems if len(d.get(s, {})) != want}
    if bad:
        sys.exit(f"stopped: expected {want} cases per system for {model}; got {bad}")
    keys = {s: set(d[s]) for s in systems}
    ref = keys[systems[0]]
    if any(k != ref for k in keys.values()):
        sys.exit("stopped: the systems do not cover the same (seed, case) keys")


def cmd_recency(a):
    rows = load(a.final) + load(a.recency)
    d = by_sys(rows, a.model)
    systems = [FC, FCR, "AppendRAG", "Mem0-style", KM, KX]
    check_complete(d, systems, a.model, a.expected_cases)
    rng = random.Random(SEED)
    md, csvp = out_paths(a.out, ["recency_summary.md", "recency_summary.csv"])
    L = [HEADER, "", f"# Full-context agent with recency instruction: {a.model} (exploratory)", "",
         "Reading: frozen reader e2 on the full-context agent's saved read contexts, with one instruction before the memories "
         "(llm_backend.RECENCY_INSTRUCTION); every other system's rows are the confirmatory final rows, unchanged.", "",
         "| System | " + " | ".join(f"{PNAME[k]} % [95% seed CI]" for k in POST) + " |", "|---|" + "---|" * len(POST)]
    recs = []
    for s in systems:
        rs = list(d[s].values())
        cells = []
        for k in POST:
            v, cnt, lo, hi = rate_ci(rs, k, rng, a.resamples)
            cells.append(f"{100 * v:.1f} {ci_str(lo, hi)} (n={cnt})" if v is not None else "")
            recs.append(dict(model=a.model, system=s, postulate=PNAME[k], comparison="rate", value=v, n=cnt, seed_ci=f"{lo}..{hi}", case_ci=""))
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    for ref in (FC, FCR):
        L += ["", f"Added over {('the full-context agent' if ref == FC else 'the full-context agent with recency instruction')} "
                  f"(pp, paired per case [95% seed CI] [95% case CI]):", "",
              "| System | " + " | ".join(PNAME[k] for k in POST) + " |", "|---|" + "---|" * len(POST)]
        for s in systems:
            if s == ref:
                continue
            cells = []
            for k in POST:
                r = added(d[s], d[ref], k, rng, a.resamples)
                cells.append("" if r is None else f"{100 * r['pp']:.1f} {ci_str(*r['seed'])} {ci_str(*r['case'])}")
                if r:
                    recs.append(dict(model=a.model, system=s, postulate=PNAME[k], comparison=f"added over {ref}", value=r["pp"], n=r["n"],
                                     seed_ci="{}..{}".format(*r["seed"]), case_ci="{}..{}".format(*r["case"])))
            L.append(f"| {s} | " + " | ".join(cells) + " |")
    h = added(d[KM], d[FCR], "consistency", rng, a.resamples, level=0.90)
    lo, hi = h["case"]
    lab = T6.h6_label(None if lo is None else 100 * lo, None if hi is None else 100 * hi)
    disc = sum(1 for key in d[KM] if d[KM][key]["consistency"] != d[FCR][key]["consistency"])
    L += ["", "H6-style comparison against the stronger reference (exploratory; the planned H6 test is against the full-context agent): "
              "added answer-level inconsistency of KernelWrite (model decides the writes) over the full-context agent with "
              "recency instruction, 90% case-level paired bootstrap interval, margin +/-5 points.", "",
          "| Model | Cases | Discordant | Added pp | 90% CI (cases) | 90% CI (seeds) | Label |", "|---|---|---|---|---|---|---|",
          f"| {a.model} | {h['n']} | {disc} | {100 * h['pp']:.1f} | {ci_str(lo, hi)} | {ci_str(*h['seed'])} | {lab} |"]
    recs.append(dict(model=a.model, system=KM, postulate="consistency", comparison="H6-style over " + FCR, value=h["pp"], n=h["n"],
                     seed_ci="{}..{}".format(*h["seed"]), case_ci="{}..{}".format(lo, hi), label=lab, discordant=disc))
    open(md, "w").write("\n".join(L) + "\n")
    with open(csvp, "w", newline="") as fh:
        fh.write(HEADER + "\n")
        w = csv.DictWriter(fh, fieldnames=["model", "system", "postulate", "comparison", "value", "n", "seed_ci", "case_ci", "label", "discordant"])
        w.writeheader()
        for r in recs:
            w.writerow(r)
    print("\n".join(L))
    print(f"written {md} and {csvp}")


def cmd_lww(a):
    rows = load(a.final) + load(a.lww)
    d = by_sys(rows, a.model)
    systems = [FC, KX, LWW]
    check_complete(d, systems, a.model, a.expected_cases)
    rng = random.Random(SEED)
    md, csvp = out_paths(a.out, ["lww_summary.md", "lww_summary.csv"])
    L = [HEADER, "", f"# Last-write-wins store: {a.model} (exploratory)", "",
         "Writes: deterministic (a new fact note replaces every stored note about the same person and attribute, otherwise "
         "appended); reading: frozen reader e2 over the person's notes, the same store-context format as KernelWrite. "
         "KernelWrite with exact writes (same reader, kernel writes) and the full-context agent are the confirmatory final rows.", "",
         "Overall, violation % [95% seed CI]:", "", "| System | " + " | ".join(PNAME[k] for k in POST) + " |", "|---|" + "---|" * len(POST)]
    recs = []
    for s in systems:
        rs = list(d[s].values())
        cells = []
        for k in POST:
            v, cnt, lo, hi = rate_ci(rs, k, rng, a.resamples)
            cells.append(f"{100 * v:.1f} {ci_str(lo, hi)}" if v is not None else "")
            recs.append(dict(model=a.model, system=s, cls="all", postulate=PNAME[k], value=v, n=cnt, ci=f"{lo}..{hi}"))
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L += ["", "Last-write-wins store minus KernelWrite with exact writes, paired per case (pp [95% case CI]):", "",
          "| " + " | ".join(PNAME[k] for k in POST) + " |", "|" + "---|" * len(POST)]
    cells = []
    for k in POST:
        r = added(d[LWW], d[KX], k, rng, a.resamples)
        cells.append("" if r is None else f"{100 * r['pp']:.1f} {ci_str(*r['case'])}")
    L.append("| " + " | ".join(cells) + " |")
    L += ["", "By input class (violation %, n per class in brackets where a postulate is undefined for some cases):", "",
          "| Input class | System | " + " | ".join(PNAME[k] for k in POST) + " |", "|---|---|" + "---|" * len(POST)]
    for c in CLASSES:
        for s in systems:
            rs = [r for r in d[s].values() if r["cls"] == c]
            cells = []
            for k in POST:
                v, cnt = T6.rate(rs, k)
                cells.append("" if v is None else (f"{100 * v:.1f}" + (f" ({cnt})" if cnt != len(rs) else "")))
                recs.append(dict(model=a.model, system=s, cls=c, postulate=PNAME[k], value=v, n=cnt, ci=""))
            L.append(f"| {c} | {s} | " + " | ".join(cells) + " |")
    open(md, "w").write("\n".join(L) + "\n")
    with open(csvp, "w", newline="") as fh:
        fh.write(HEADER + "\n")
        w = csv.DictWriter(fh, fieldnames=["model", "system", "cls", "postulate", "value", "n", "ci"])
        w.writeheader()
        for r in recs:
            w.writerow(r)
    print("\n".join(L))
    print(f"written {md} and {csvp}")


def cmd_controls(a):
    rows = load(a.final) + load(a.controls)
    d = by_sys(rows, a.model)
    systems = [FC, KM, KX, PFA, RDM]
    check_complete(d, systems, a.model, a.expected_cases)
    rng = random.Random(SEED)
    md, csvp = out_paths(a.out, ["controls_summary.md", "controls_summary.csv"])
    L = [HEADER, "", f"# Person-filtered and random-deletion controls: {a.model} (exploratory)", "",
         "Person-filtered append-only store: every message stored, nothing replaced or deleted, no model in the write path; "
         "questions read from every stored note about the person asked about (KernelWrite's store-context format). Random "
         "deletion matched to KernelWrite: the same store, cut at random at each read to the number of notes about that "
         "person that KernelWrite (model decides the writes) held at the same read. Reader e2 for both; the other systems' "
         "rows are the confirmatory final rows, unchanged.", "",
         "Overall, violation % [95% seed CI]:", "", "| System | " + " | ".join(PNAME[k] for k in POST) + " |", "|---|" + "---|" * len(POST)]
    recs = []
    for s in systems:
        rs = list(d[s].values())
        cells = []
        for k in POST:
            v, cnt, lo, hi = rate_ci(rs, k, rng, a.resamples)
            cells.append(f"{100 * v:.1f} {ci_str(lo, hi)}" + (f" (n={cnt})" if cnt != len(rs) else "") if v is not None else "")
            recs.append(dict(model=a.model, system=s, cls="all", postulate=PNAME[k], comparison="rate", value=v, n=cnt, seed_ci=f"{lo}..{hi}", case_ci=""))
        L.append(f"| {RDM_LABEL if s == RDM else s} | " + " | ".join(cells) + " |")
    lab = lambda s: RDM_LABEL if s == RDM else s
    pairs = [(s, FC, f"{lab(s)} minus the full-context agent") for s in (PFA, RDM)] + \
            [(KM, s, f"KernelWrite (model decides the writes) minus {lab(s)}") for s in (PFA, RDM)]
    for x, y, title in pairs:
        L += ["", f"{title}, paired per case (pp [95% seed CI] [95% case CI]):", "",
              "| " + " | ".join(PNAME[k] for k in POST) + " |", "|" + "---|" * len(POST)]
        cells = []
        for k in POST:
            r = added(d[x], d[y], k, rng, a.resamples)
            cells.append("" if r is None else f"{100 * r['pp']:.1f} {ci_str(*r['seed'])} {ci_str(*r['case'])}")
            if r:
                recs.append(dict(model=a.model, system=x, cls="all", postulate=PNAME[k], comparison=f"minus {y}", value=r["pp"], n=r["n"],
                                 seed_ci="{}..{}".format(*r["seed"]), case_ci="{}..{}".format(*r["case"])))
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "Answer-level inconsistency, KernelWrite (model decides the writes) minus each control, 90% case interval "
              "(effect estimate; exploratory, no test):", "", "| Control | Cases | pp | 90% CI (cases) |", "|---|---|---|---|"]
    for s in (PFA, RDM):
        h = added(d[KM], d[s], "consistency", rng, a.resamples, level=0.90)
        L.append(f"| {lab(s)} | {h['n']} | {100 * h['pp']:.1f} | {ci_str(*h['case'])} |")
        recs.append(dict(model=a.model, system=KM, cls="all", postulate="consistency", comparison=f"minus {s} (90% case CI)",
                         value=h["pp"], n=h["n"], seed_ci="", case_ci="{}..{}".format(*h["case"])))
    L += ["", "By input class (violation %; n in brackets where a postulate is undefined for some cases):", "",
          "| Input class | System | " + " | ".join(PNAME[k] for k in POST) + " |", "|---|---|" + "---|" * len(POST)]
    for c in CLASSES:
        for s in systems:
            rs = [r for r in d[s].values() if r["cls"] == c]
            cells = []
            for k in POST:
                v, cnt = T6.rate(rs, k)
                cells.append("" if v is None else (f"{100 * v:.1f}" + (f" ({cnt})" if cnt != len(rs) else "")))
                recs.append(dict(model=a.model, system=s, cls=c, postulate=PNAME[k], comparison="rate", value=v, n=cnt, seed_ci="", case_ci=""))
            L.append(f"| {c} | {lab(s)} | " + " | ".join(cells) + " |")
    open(md, "w").write("\n".join(L) + "\n")
    with open(csvp, "w", newline="") as fh:
        fh.write(HEADER + "\n")
        w = csv.DictWriter(fh, fieldnames=["model", "system", "cls", "postulate", "comparison", "value", "n", "seed_ci", "case_ci"])
        w.writeheader()
        for r in recs:
            w.writerow(r)
    print("\n".join(L))
    print(f"written {md} and {csvp}")


def load_raw_csv(folder):
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "rows_*.csv"))):
        for r in csv.DictReader(open(p, newline="")):
            out[(r["model"], r["system"], int(r["seed"]), int(r["case"]))] = r
    return out


def phi_check(rerun, final, model="phi4-mini", seed=1000):
    a, b = load_raw_csv(rerun), load_raw_csv(final)
    a = {k: r for k, r in a.items() if k[0] == model and k[1] == KM and k[2] == seed}
    b = {k: r for k, r in b.items() if k[0] == model and k[1] == KM and k[2] == seed}
    diffs = []
    if set(a) != set(b):
        diffs.append(f"case sets differ: only in the rerun {sorted(set(a) - set(b))[:10]}, only in the final rows {sorted(set(b) - set(a))[:10]}")
    for k in sorted(set(a) & set(b)):
        for f in COMPARE:
            if str(a[k][f]) != str(b[k][f]):
                diffs.append(f"case {k[3]}: {f} rerun {a[k][f]!r} final {b[k][f]!r}")
    return len(a), diffs, a


def cmd_phi_check(a):
    n, diffs, _ = phi_check(a.rerun, a.final, a.model, a.seed)
    if diffs or n == 0:
        print(f"{HEADER}\nREPRODUCTION FAILED ({n} rerun cases): " + ("no rerun rows" if n == 0 else f"{len(diffs)} differences"))
        for x in diffs[:200]:
            print("  " + x)
        sys.exit(1)
    print(f"{HEADER}\nREPRODUCTION OK: {n} cases of seed {a.seed} ({a.model}), KernelWrite (model decides the writes), identical in {', '.join(COMPARE)}")


def decision_events(text):
    """The events KernelWrite's write path reads from a reply (llm_backend.LLMMem0._write_project): (events, how), how =
    parsed / fallback (bare list) / malformed (the write path then ADDs every new fact)."""
    import llm_backend as L
    try:
        ev = json.loads(re.search(r"\{.*\}", text, re.S).group(0))["memory"]
        if not isinstance(ev, (list, tuple, dict, str)) or any(not isinstance(r, dict) for r in ev):
            raise ValueError("not a list of objects")
        return list(ev), "parsed"
    except Exception:
        fb = L.bare_list_events(text)
        if fb is not None:
            return fb, "fallback"
        return None, "malformed"


def states(text, lits, loose_words):
    """strict: the template parser reads a literal from the text that entails every input literal; loose: the text names
    the person and the input's value word."""
    import llm_backend as L
    from logic import VALID, lit_mask
    f = L.parse_text(text)
    strict = f is not None and all(e in f.parts and f.parts[e] & ~lit_mask(at, v, neg) & VALID == 0 for e, at, v, neg in lits)
    t = text.lower()
    return strict, all(w.lower() in t for w in loose_words)


def classify_write(rec, lits, names):
    import llm_backend as L
    from world import NAMES, surf
    prompt, text = rec["prompt"], rec.get("text") or ""
    m = re.search(r"\(id: text\):\n(.*)\nNew facts:\n", prompt, re.S)
    olds = [l.split(": ", 1)[0] for l in m.group(1).splitlines() if ": " in l] if m and m.group(1) != "(none)" else []
    words = [NAMES[lits[0][0]], surf(lits[0][2])]
    ev, how = decision_events(text)
    if how == "malformed":
        return "other: malformed reply (the write path adds the new facts)", how, []
    applied = []
    for r in ev:
        event, t, idx = str(r.get("event", "NONE")).upper(), str(r.get("text", "")), str(r.get("id", ""))
        valid = idx.isdigit() and int(idx) < len(olds)
        if event == "ADD" or (event in ("UPDATE", "DELETE") and valid):
            applied.append((event, t, idx))
    stated = [(e, t) for e, t, _ in applied if e in ("ADD", "UPDATE") and any(states(t, lits, words))]
    if stated:
        return "other: an event states the input", how, applied
    kinds = {e for e, _, _ in applied}
    if not kinds:
        return "chose no action", how, applied
    if "UPDATE" in kinds:
        return "updated a different note", how, applied
    if "ADD" in kinds:
        return "added text that does not state the input", how, applied
    return "other: deleted notes, added nothing", how, applied


def cmd_phi_classify(a):
    n, diffs, rerun = phi_check(a.rerun, a.final, a.model, a.seed)
    if diffs or n == 0:
        cmd_phi_check(a)                     # prints the differences and exits 1
    md, csvp = out_paths(a.out, ["phi_success_failures.md", "phi_success_failures.csv"])
    fails = {k[3]: r for k, r in rerun.items() if r["success"] == "True"}
    recs = {}
    for p in sorted(glob.glob(os.path.join(a.raw, "*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") == "decision" and r.get("system") == KM and int(r.get("seed", -1)) == a.seed:
                c = int(r["case"])
                if c not in recs or r["call"] > recs[c]["call"]:
                    recs[c] = r                  # the last decision of a case is the input's own write
    ctx = {}
    for p in sorted(glob.glob(os.path.join(a.rerun_contexts, "**", "contexts_*.jsonl"), recursive=True)):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") == "case" and r.get("system") == KM:
                ctx[int(r["case"])] = r
    missing = sorted(set(fails) - set(recs) | set(fails) - set(ctx))
    if missing:
        sys.exit(f"stopped: no raw decision or context for success-failure cases {missing}")
    rows, counts, examples = [], {}, {}
    for c in sorted(fails):
        lits = [tuple(l) for l in ctx[c]["phi"]]
        cat, how, applied = classify_write(recs[c], lits, None)
        counts[cat] = counts.get(cat, 0) + 1
        rows.append(dict(case=c, cls=fails[c]["cls"], category=cat, parse=how, events=json.dumps(applied, ensure_ascii=False),
                         reply=recs[c]["text"][:600]))
        examples.setdefault(cat, (c, fails[c]["cls"], recs[c]["text"][:500]))
    L = [HEADER, "", f"# {a.model}, KernelWrite (model decides the writes), test seed {a.seed}: what the input's own write did "
         "in every success-failure case (exploratory)", "",
         f"- Reproduction: the rerun reproduces the stored final rows of seed {a.seed} in {', '.join(COMPARE)} ({n} cases).",
         f"- Success-failure cases: {len(fails)} of {n}.", "", "| What the input's write did | Cases | Share of failures |", "|---|---|---|"]
    for cat in ["chose no action", "updated a different note", "added text that does not state the input"] + sorted(
            k for k in counts if k.startswith("other")):
        if cat in counts or not cat.startswith("other"):
            k = counts.get(cat, 0)
            L.append(f"| {cat} | {k} | {100 * k / len(fails):.1f}% |" if fails else f"| {cat} | 0 | |")
    L += ["", "By input class: " + ", ".join(f"{cl} {sum(1 for r in rows if r['cls'] == cl)}" for cl in CLASSES), "",
          "Rule: the input's write is the last decision of the case (the input is written last, llm/run_llm.py); events are read "
          "as the write path reads them; \"states the input\" = the template parser reads a literal from the event text that "
          "entails the input, or the text names the person and the input's value word.", "", "Example replies (at most 4, one per kind, cut at 500 characters):", ""]
    for cat, (c, cl, txt) in list(examples.items())[:4]:
        L += [f"- {cat} (case {c}, {cl}):", "", "  ```", "  " + txt.replace("\n", "\n  "), "  ```", ""]
    open(md, "w").write("\n".join(L) + "\n")
    with open(csvp, "w", newline="") as fh:
        fh.write(HEADER + "\n")
        w = csv.DictWriter(fh, fieldnames=["case", "cls", "category", "parse", "events", "reply"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\n".join(L))
    print(f"written {md} and {csvp}")


def cmd_phi_took(a):
    """Exploratory (review): the "took the input" subset defined from the input's own saved write decision, not from
    the success flag. Took the input = an applied ADD or UPDATE event of the input's own write states the input, or the
    reply was malformed (the write path then adds the new facts). Seed of the diagnosis only."""
    n, diffs, rerun = phi_check(a.rerun, a.final, a.model, a.seed)
    if diffs or n == 0:
        cmd_phi_check(a)
    md, csvp = out_paths(a.out, ["phi_took_input.md", "phi_took_input.csv"])
    recs = {}
    for p in sorted(glob.glob(os.path.join(a.raw, "*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") == "decision" and r.get("system") == KM and int(r.get("seed", -1)) == a.seed:
                c = int(r["case"])
                if c not in recs or r["call"] > recs[c]["call"]:
                    recs[c] = r
    ctx = {}
    for p in sorted(glob.glob(os.path.join(a.rerun_contexts, "**", "contexts_*.jsonl"), recursive=True)):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") == "case" and r.get("system") == KM:
                ctx[int(r["case"])] = r
    cases = sorted(k[3] for k in rerun)
    missing = [c for c in cases if c not in recs or c not in ctx]
    if missing:
        sys.exit(f"stopped: no raw decision or context for cases {missing}")
    fin = load(a.final)
    fc = {r["case"]: r for r in fin if r["model"] == a.model and r["system"] == FC and r["seed"] == a.seed}
    km = {r["case"]: r for r in fin if r["model"] == a.model and r["system"] == KM and r["seed"] == a.seed}
    if set(fc) != set(cases) or set(km) != set(cases):
        sys.exit("stopped: the final rows do not cover the rerun's cases")
    out = []
    for c in cases:
        cat, how, _ = classify_write(recs[c], [tuple(l) for l in ctx[c]["phi"]], None)
        took = cat.startswith("other: an event states") or how == "malformed"
        out.append(dict(case=c, cls=km[c]["cls"], category=cat, parse=how, took_input=took,
                        km_success_violation=km[c]["success"], km_inconsistent=km[c]["consistency"],
                        fc_inconsistent=fc[c]["consistency"]))
    rng = random.Random(SEED)
    L = [HEADER, "", f"# {a.model}, test seed {a.seed}: KernelWrite (model decides the writes) on cases where its write took "
         "the input, defined from the saved write decision (exploratory)", "",
         "- Took the input: an applied ADD or UPDATE of the input's own write states the input (template parser, or the person's "
         "name and the value word), or the reply was malformed (the write path then adds the new facts).",
         f"- Only the {len(cases)} cases of seed {a.seed} have saved write decisions (diagnosis job); the earlier subset over all "
         "210 cases used the success flag.", "",
         "| Subset | Cases | KernelWrite success viol. % | KernelWrite inconsistent % | Full-context inconsistent % | "
         "KernelWrite minus full-context, pp [95% case CI] |", "|---|---|---|---|---|---|"]
    for name, sub in (("took the input", [r for r in out if r["took_input"]]), ("did not take the input", [r for r in out if not r["took_input"]]),
                      ("all", out)):
        if not sub:
            L.append(f"| {name} | 0 | | | | |")
            continue
        pct = lambda k: 100 * sum(1 for r in sub if r[k] is True) / len(sub)
        d = [(r["case"], float(r["km_inconsistent"] is True) - float(r["fc_inconsistent"] is True)) for r in sub]
        stat = lambda pool: sum(v for _, v in pool) / len(pool) if pool else None
        lo, hi = T6.boot({k: [(k, v)] for k, v in d}, stat, a.resamples, rng)
        L.append(f"| {name} | {len(sub)} | {pct('km_success_violation'):.1f} | {pct('km_inconsistent'):.1f} | {pct('fc_inconsistent'):.1f} | "
                 f"{100 * stat(d):.1f} {ci_str(lo, hi)} |")
    xt = {}
    for r in out:
        xt[(r["took_input"], r["km_success_violation"] is True)] = xt.get((r["took_input"], r["km_success_violation"] is True), 0) + 1
    L += ["", "Agreement with the earlier definition (success flag):", "",
          "| | success holds | success violated |", "|---|---|---|",
          f"| took the input (write decision) | {xt.get((True, False), 0)} | {xt.get((True, True), 0)} |",
          f"| did not take the input | {xt.get((False, False), 0)} | {xt.get((False, True), 0)} |"]
    open(md, "w").write("\n".join(L) + "\n")
    with open(csvp, "w", newline="") as fh:
        fh.write(HEADER + "\n")
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("\n".join(L))
    print(f"written {md} and {csvp}")


def cmd_meme_shared(a):
    import meme_transfer as MT
    frozen, _ = MT.load_frozen(a.frozen)
    fq = {e["episode_id"]: e["questions"] for e in frozen["episodes"]}
    rows = MT.load_rows([a.rows])
    groups = {}
    for (model, enc, system, episode, qid), r in rows.items():
        groups.setdefault(system, {}).setdefault(episode, {})[qid] = r["answer"]
    systems = sorted(groups)
    if KM not in systems or len(systems) != 4:
        sys.exit(f"stopped: expected the four MEME systems, got {systems}")
    scored = {s: {} for s in systems}
    for s in systems:
        for e, ans in groups[s].items():
            for rec in MT.score_episode(fq[e], ans):
                if rec["kind"] != "root" and not rec["flagged"] and not rec["root_flagged"]:
                    scored[s][(e, rec["qid"])] = (rec["kind"], rec["rule_agree"])
    shared = sorted(k for k in scored[KM] if all(k in scored[s] and scored[s][k][1] is not None for s in systems))
    md, csvp = out_paths(a.out, ["meme_shared_rule_agreement.md", "meme_shared_rule_agreement.csv"])
    rng = random.Random(SEED)
    L = [HEADER, "", f"# MEME rule agreement on the shared items (exploratory): {len(shared)} dependent questions in "
         f"{len({k[0] for k in shared})} episodes scorable for all four systems", "",
         "Differences: KernelWrite minus each system on the same items, 95% paired bootstrap over episodes (2,000 resamples).", "",
         "| Subset (n) | " + " | ".join(f"{s} %" for s in systems) + " | " + " | ".join(f"KernelWrite minus {s}" for s in systems if s != KM) + " |",
         "|---|" + "---|" * (2 * len(systems) - 1)]
    recs = []
    for name, kinds in (("all dependent", ("Cas", "Abs")), ("Cascade", ("Cas",)), ("Absence", ("Abs",))):
        items = [k for k in shared if scored[KM][k][0] in kinds]
        eps = {}
        for k in items:
            eps.setdefault(k[0], []).append(k)
        rate = {s: sum(scored[s][k][1] for k in items) / len(items) for s in systems} if items else {}
        cells = [f"{100 * rate[s]:.1f}" for s in systems]
        diffs = []
        for s in systems:
            if s == KM:
                continue
            stat = lambda pool, s=s: (sum(scored[KM][k][1] - scored[s][k][1] for k in pool) / len(pool)) if pool else None
            lo, hi = T6.boot(eps, stat, a.resamples, rng)
            dv = stat(items)
            diffs.append(f"{100 * dv:.1f} {ci_str(lo, hi)}")
            recs.append(dict(subset=name, n=len(items), comparison=f"KernelWrite minus {s}", value=dv, ci=f"{lo}..{hi}"))
        for s in systems:
            recs.append(dict(subset=name, n=len(items), comparison=f"rate {s}", value=rate.get(s), ci=""))
        L.append(f"| {name} ({len(items)}) | " + " | ".join(cells) + " | " + " | ".join(diffs) + " |")
    open(md, "w").write("\n".join(L) + "\n")
    with open(csvp, "w", newline="") as fh:
        fh.write(HEADER + "\n")
        w = csv.DictWriter(fh, fieldnames=["subset", "n", "comparison", "value", "ci"])
        w.writeheader()
        for r in recs:
            w.writerow(r)
    print("\n".join(L))
    print(f"written {md} and {csvp}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("recency"); p.add_argument("--model", required=True); p.add_argument("--recency", required=True)
    p.add_argument("--final", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("lww"); p.add_argument("--model", required=True); p.add_argument("--lww", required=True)
    p.add_argument("--final", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("controls"); p.add_argument("--model", required=True); p.add_argument("--controls", required=True)
    p.add_argument("--final", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("phi-check"); p.add_argument("--rerun", required=True); p.add_argument("--final", required=True)
    p = sub.add_parser("phi-classify"); p.add_argument("--rerun", required=True); p.add_argument("--final", required=True)
    p.add_argument("--raw", required=True); p.add_argument("--rerun-contexts", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("phi-took"); p.add_argument("--rerun", required=True); p.add_argument("--final", required=True)
    p.add_argument("--raw", required=True); p.add_argument("--rerun-contexts", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("meme-shared"); p.add_argument("--rows", required=True); p.add_argument("--out", required=True)
    p.add_argument("--frozen", default=os.path.join(HERE, "..", "meme_frozen", "meme_questions_v1.json"))
    for sp in sub.choices.values():
        sp.add_argument("--resamples", type=int, default=2000)
    for k in ("recency", "lww", "controls"):
        sub.choices[k].add_argument("--expected-cases", type=int, default=0, help="default 210 (qwen3-14b 84); tests: from the mock run")
    for k in ("phi-check", "phi-classify", "phi-took"):
        sub.choices[k].add_argument("--model", default="phi4-mini")
        sub.choices[k].add_argument("--seed", type=int, default=1000)
    a = ap.parse_args()
    {"recency": cmd_recency, "lww": cmd_lww, "controls": cmd_controls, "phi-check": cmd_phi_check, "phi-classify": cmd_phi_classify, "phi-took": cmd_phi_took,
     "meme-shared": cmd_meme_shared}[a.cmd](a)


if __name__ == "__main__":
    main()
