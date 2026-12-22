"""Independent checks of the exact machinery.  Run: python test_logic.py
1. The model table equals the set of models of a CNF encoding of R (PySAT enumeration).
2. Bitset consistency / entailment agree with PySAT on random literal sets.
3. Kernel enumeration agrees with brute-force minimal-inconsistent-subset search via PySAT.
4. The postulate checks flag three deliberately wrong operators and pass Dalal-free references.
"""
import determinism  # noqa: F401  (fixes PYTHONHASHSEED; see determinism.py)
import random, itertools
from pysat.solvers import Glucose3
from logic import *
import postulates as P

VAR = {}
for a in ATTR_LIST:
    for v in ATTRS[a]:
        VAR[(a, v)] = len(VAR) + 1


def cnf_R():
    c = []
    for a in ATTR_LIST:
        vs = [VAR[(a, v)] for v in ATTRS[a]]
        for x, y in itertools.combinations(vs, 2):
            c.append([-x, -y])
        if a in EXACTLY_ONE:
            c.append(vs)
    for city, ct in CTRY.items():
        c.append([-VAR[("city", city)], VAR[("country", ct)]])
        c.append([-VAR[("office", city)], VAR[("city", city)]])
        c.append([-VAR[("office", city)], -VAR[("shift", "night")], VAR[("commute", "night_bus")]])
    for d in ("vegan", "vegetarian"):
        for x in ("steak", "sushi"):
            c.append([-VAR[("diet", d)], -VAR[("dish", x)]])
    c.append([-VAR[("diet", "pescatarian")], -VAR[("dish", "steak")]])
    return c


def sat(lits):
    with Glucose3(bootstrap_with=cnf_R()) as g:
        return g.solve(assumptions=lits)


def t1():
    with Glucose3(bootstrap_with=cnf_R()) as g:
        n = sum(1 for _ in g.enum_models())
    assert n == NM, (n, NM)
    print("1 ok: models of R =", n)


def rand_lits(rng, k):
    out = []
    for _ in range(k):
        a = rng.choice(ATTR_LIST); v = rng.choice(ATTRS[a]); neg = rng.random() < 0.3
        out.append((a, v, neg))
    return out


def t2(n=3000):
    rng = random.Random(1)
    for _ in range(n):
        ls = rand_lits(rng, rng.randint(1, 6))
        K = belief_of([Formula.literal(0, a, v, ng) for a, v, ng in ls])
        ps = [(-1 if ng else 1) * VAR[(a, v)] for a, v, ng in ls]
        assert K.consistent() == sat(ps)
        a, v, ng = rand_lits(rng, 1)[0]
        q = (-1 if ng else 1) * VAR[(a, v)]
        assert K.entails(Formula.literal(0, a, v, ng)) == (not sat(ps + [-q]))
    print("2 ok: consistency and entailment agree with PySAT on", n, "random sets")


def t3(n=1500):
    rng = random.Random(2)
    for _ in range(n):
        ls = rand_lits(rng, rng.randint(2, 7))
        fs = [Formula.literal(0, a, v, ng) for a, v, ng in ls]
        ps = [(-1 if ng else 1) * VAR[(a, v)] for a, v, ng in ls]
        a, v, ng = rand_lits(rng, 1)[0]
        phi = Formula.literal(0, a, v, ng); q = (-1 if ng else 1) * VAR[(a, v)]
        if not sat([q]):
            continue
        brute = set()
        for r in range(1, len(ps) + 1):
            for comb in itertools.combinations(range(len(ps)), r):
                if any(k <= set(comb) for k in brute):
                    continue
                if not sat([ps[i] for i in comb] + [q]):
                    brute.add(frozenset(comb))
        assert set(kernels(fs, phi)) == brute
    print("3 ok: kernels agree with brute-force PySAT search")


def t4(n=2000):
    rng = random.Random(3)
    flags = {"ignore": 0, "wipe": 0, "append": 0}
    okref = tested = 0
    for _ in range(n):
        fs = []
        while True:
            fs = [Formula.literal(0, a, v, ng) for a, v, ng in rand_lits(rng, 4)]
            if belief_of(fs).consistent():
                break
        a, v, ng = rand_lits(rng, 1)[0]
        phi = Formula.literal(0, a, v, ng)
        if not belief_of([phi]).consistent():
            continue
        K = belief_of(fs)
        tested += 1
        r = P.check_basic(K, K, phi)                         # operator that ignores the input
        flags["ignore"] += int(r["success"])
        r = P.check_basic(K, belief_of([phi]), phi)          # operator that forgets everything else
        flags["wipe"] += int(bool(r["vacuity"]))
        r = P.check_basic(K, K.add(phi), phi)                # expansion without resolution
        flags["append"] += int(r["consistency"])
        ref = greedy_accept([(10, phi)] + [(i, f) for i, f in enumerate(fs)])
        r = P.check_basic(K, ref, phi)
        okref += int(not (r["success"] or r["consistency"] or r["inclusion"] or r["vacuity"]))
    assert all(x > 0 for x in flags.values()) and okref == tested
    print("4 ok: wrong operators flagged", flags, "| recency-prioritised reference clean on", okref, "cases")


if __name__ == "__main__":
    t1(); t2(); t3(); t4()
