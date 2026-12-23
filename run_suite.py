"""Run the postulate suite.  Usage: python run_suite.py <experiment> [--quick]
Experiments: main, sweep_s, sweep_k, sweep_inert, sweep_limit, emb, noise, stream, scale.
Every row of every CSV is produced by this file; nothing is hand-entered."""
import determinism  # noqa: F401  (fixes PYTHONHASHSEED; see determinism.py)
import sys, os, csv, time, random, itertools
from multiprocessing import Pool
from logic import kernels, belief_of, Formula, ATTRS, ATTR_LIST
from world import gen_cases, sample_world, make_msg, classify, CLASSES
from retrieval import make_emb, clear_cache
from systems import make_systems, Backend, Mem0AUD
import postulates as P

from paths import RESULTS as OUT, WORKERS, safe_path
os.makedirs(OUT, exist_ok=True)
_EMB = {}


def emb(name):
    if name not in _EMB:
        _EMB[name] = make_emb(name)
    return _EMB[name]


def window_flags(full_k, ids, window_ids):
    """Two flags of a write against the kernels of the store before it (full_k: kernels as index sets over the
    store's formula-bearing notes; ids: their note ids; window_ids: ids of the notes in the write window).
    covered: every kernel lies inside the window (kernel coverage).
    kernel_outside_window: some kernel lies entirely outside the window (disjoint from it). This is the quantity of
    the bounded-window statement: such a write cannot both accept the input and leave the store consistent, so the
    share of these cases is a lower bound on the share in which success or consistency fails, for any decider.
    An empty kernel (an input inconsistent with R; never generated) counts as outside."""
    w = set(window_ids)
    covered = all(all(ids[i] in w for i in k) for k in full_k)
    outside = any(not any(ids[i] in w for i in k) for k in full_k)
    return covered, outside


def eval_case(case, systems):
    rows = []
    for s in systems:
        for m in case["hist"]:
            s.write(m)
        K = {"query": s.readout_query(), "store": s.readout_store()}
        store0 = s.store_formulas()
        full_k = kernels(store0, case["phi"])
        s1 = s.copy(); s1.write(case["msg_phi"])
        s2 = s.copy(); s2.write(case["msg_psi"])
        s3 = s.copy(); s3.write(case["msg_conj"])
        s4 = s.copy(); s4.write(case["msg_conj_r"])
        covered = outside = None
        if isinstance(s1, Mem0AUD) and hasattr(s1, "last_w"):
            ids = [n.id for n in s.notes if n.f.parts]
            covered, outside = window_flags(full_k, ids, s1.last_w)
        for lvl in ("query", "store"):
            rd = (lambda x: x.readout_query()) if lvl == "query" else (lambda x: x.readout_store())
            K0, K1, K2, K3, K4 = K[lvl], rd(s1), rd(s2), rd(s3), rd(s4)
            r = P.check_basic(K0, K1, case["phi"])
            r["extensionality"] = P.check_ext(K1, K2)
            r["ext_order"] = P.check_ext(K3, K4)
            r["superexpansion"], r["subexpansion"] = P.check_supp(K1, K3, case["chi"])
            if lvl == "store":
                r["lost"], r["lost_outside_kernel"], r["mhs"] = P.core_retainment(store0, K1, case["phi"])
            else:
                r["lost"] = r["lost_outside_kernel"] = r["mhs"] = None
            r.update(system=s.name, level=lvl, case=case["id"], seed=case["seed"], cls=case["cls"],
                     ext_kind=case["ext_kind"], n_store=len(s.notes), shown=s.shown / max(1, s.writes),
                     n_kernels=len(full_k), covered=covered, kernel_outside_window=outside)
            rows.append(r)
    return rows


FIELDS = ["exp", "cfg", "system", "level", "seed", "case", "cls", "ext_kind", "pre_consistent", "success", "consistency",
          "inclusion", "vacuity", "relevance", "extensionality", "ext_order", "superexpansion", "subexpansion",
          "lost", "lost_outside_kernel", "mhs", "n_store", "shown", "n_kernels", "covered", "kernel_outside_window"]


def job(args):
    (exp, cfg, seed, n_per, embname, which, over, world, noise) = args
    rows = []
    e = emb(embname)
    for case in gen_cases(seed, n_per, **world):
        clear_cache()
        be = Backend(noise[0], noise[1], seed=seed * 100003 + case["id"]) if noise else None
        systems = make_systems(e, case["n_ent"], backend=be, which=which, **over)
        for r in eval_case(case, systems):
            r["exp"], r["cfg"] = exp, cfg
            rows.append(r)
    return rows


def _part():
    """--part i/N runs every N-th job starting at i (0-based) and writes <exp>.part<i>of<N>.csv;
    merge_parts.py joins the parts. Rows are identical to a single run (each job is seeded)."""
    for a in sys.argv:
        if a.startswith("--part="):
            i, n = a.split("=", 1)[1].split("/")
            return int(i), int(n)
    return None


def run(exp, jobs, fname=None):
    t0 = time.time()
    fname = fname or exp
    part = _part()
    if part:
        jobs = jobs[part[0]::part[1]]
        fname = f"{fname}.part{part[0]}of{part[1]}"
    with Pool(WORKERS) as p, open(safe_path(os.path.join(OUT, fname + ".csv")), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        n = 0
        for rows in p.imap_unordered(job, jobs):
            for r in rows:
                w.writerow({k: r.get(k) for k in FIELDS})
            n += len(rows)
    print(exp, "rows", n, "sec", round(time.time() - t0, 1), flush=True)


W0 = dict(n_ent=8, p_told=0.6, n_inert=20)
EMB0 = "hybrid"


def stream_job(args):
    """Iterated revision: a stream of inputs on one world; after each input record, per system,
    whether the query-level belief set is consistent and how it compares with FullContext."""
    (seed, T, embname, which) = args
    rng = random.Random(seed)
    told, hist = sample_world(rng, 8, W0["p_told"], W0["n_inert"])
    e = emb(embname)
    systems = make_systems(e, 8, which=which)
    for s in systems:
        for m in hist:
            s.write(m)
    rows = []
    t = len(hist)
    for step in range(1, T + 1):
        t += 1
        ent = rng.randrange(8)
        a = rng.choice(ATTR_LIST)
        v = rng.choice(ATTRS[a])
        phi = Formula.literal(ent, a, v, rng.random() < 0.15)
        msg = make_msg(phi, t, rng)
        ref = None
        clear_cache()
        for s in systems:
            s.write(msg)
            if step % 5 == 0:
                Kq = s.readout_query()
                if s.name == "FullContext":
                    ref = Kq
                bad = sum(1 for x in range(8) if Kq.get(x) == 0)
                # agreement with the reference revision on positive atoms
                tot = agree = stale = 0
                for x in range(8):
                    for b in ATTR_LIST:
                        for w in ATTRS[b]:
                            f = Formula.literal(x, b, w)
                            if ref.entails(f):
                                tot += 1
                                agree += int(Kq.get(x) != 0 and Kq.entails(f))
                            elif Kq.get(x) != 0 and Kq.entails(f) and ref.entails(Formula.literal(x, b, w, True)):
                                stale += 1
                rows.append(dict(seed=seed, step=step, system=s.name, incons_entities=bad, ref_atoms=tot,
                                 agree=agree, stale=stale, store_incons=int(not s.readout_store().consistent()),
                                 n_store=len(s.notes) + len(getattr(s, "arch", []))))
    return rows


def main():
    exp = sys.argv[1]
    quick = "--quick" in sys.argv
    if exp == "main":
        S = range(4) if quick else range(20)
        n = 5 if quick else 12
        run(exp, [(exp, "default", sd, n, EMB0, None, {}, W0, None) for sd in S])
        return
    S = range(100, 102) if quick else range(100, 108)
    n = 3 if quick else 8
    if exp == "main":
        pass
    elif exp == "sweep_s":
        jobs = []
        for en in ("hybrid", "bm25", "tfidf"):
            for s_w in (1, 2, 3, 5, 10, 20, 40, None):
                jobs += [(exp, f"{en}|{s_w}", sd, n, en, ["Mem0-AUD"], {"Mem0-AUD": {"s_write": s_w}}, W0, None) for sd in S]
        run(exp, jobs)
    elif exp == "sweep_k":
        jobs = []
        for k in (3, 5, 10, 20, 40, None):
            jobs += [(exp, str(k), sd, n, EMB0, ["AppendRAG", "Mem0-AUD", "Mem0-Add", "A-Mem", "A-Mem+links", "A-Mem+flag", "Mem0-AUD+entity"],
                      {"*": {"k_read": k}}, W0, None) for sd in S]
        run(exp, jobs)
    elif exp == "sweep_inert":
        jobs = []
        for d in (0, 2, 6, 12, 20):
            jobs += [(exp, str(d), sd, n, EMB0, ["AppendRAG", "Mem0-AUD", "Mem0-Add", "A-Mem+links", "Letta(1.2k)", "KernelWrite"], {},
                      dict(n_ent=8, p_told=0.6, n_inert=d), None) for sd in S]
        run(exp, jobs)
    elif exp == "sweep_limit":
        jobs = []
        for L in (500, 1000, 1500, 2000, 3000, 4000, 20000):
            for ov in ("evict", "drop"):
                jobs += [(exp, f"{L}/{ov}", sd, n, EMB0, ["Letta(20k)"], {"Letta(20k)": {"limit": L, "overflow": ov}}, W0, None) for sd in S]
        run(exp, jobs)
    elif exp == "emb":
        jobs = []
        for en in ("tfidf", "bm25", "static", "hybrid"):
            jobs += [(exp, en, sd, n, en, ["FullContext", "AppendRAG", "Mem0-AUD", "Mem0-Add", "Letta(1.2k)", "A-Mem", "A-Mem+links", "A-Mem+flag", "KernelWrite"], {}, W0, None) for sd in S]
        run(exp, jobs)
    elif exp == "noise":
        jobs = []
        for eps in (0.0, 0.05, 0.1, 0.2):
            jobs += [(exp, str(eps), sd, n, EMB0, ["FullContext", "Mem0-AUD", "Mem0-Add", "Letta(1.2k)", "A-Mem+links", "KernelWrite"], {}, W0, (eps, eps)) for sd in S]
        run(exp, jobs)
    elif exp == "scale":
        jobs = [(exp, "60 entities", sd, 2 if not quick else 1, EMB0, ["FullContext", "Mem0-AUD", "Letta(20k)", "KernelWrite"], {},
                 dict(n_ent=60, p_told=0.6, n_inert=6), None) for sd in (range(200, 202) if quick else range(200, 206))]
        run(exp, jobs)
    elif exp == "stream":
        t0 = time.time()
        which = ["FullContext", "AppendRAG", "Mem0-AUD", "Mem0-Add", "Letta(20k)", "Letta(1.2k)", "A-Mem+links", "A-Mem+flag", "KernelWrite"]
        seeds = list(range(300, 304) if quick else range(300, 330))
        part = _part()
        fname = "stream"
        if part:
            seeds = seeds[part[0]::part[1]]
            fname = f"stream.part{part[0]}of{part[1]}"
        with Pool(WORKERS) as p:
            res = p.map(stream_job, [(sd, 60, EMB0, which) for sd in seeds])
        with open(safe_path(os.path.join(OUT, fname + ".csv")), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(res[0][0].keys()))
            w.writeheader()
            for rows in res:
                w.writerows(rows)
        print("stream sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
