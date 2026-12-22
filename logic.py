"""Exact propositional belief machinery for the memory-layer AGM suite.

Vocabulary (per entity): seven functional attributes with finite domains.
Background theory R (per entity, identical for all entities):
  AMO   at most one value per attribute; exactly one value for `shift`
  R1    city=c            -> country=ctry(c)
  R2    office=c          -> city=c
  R3    diet in {vegan, vegetarian} -> dish not in {steak, sushi};
        diet = pescatarian          -> dish != steak
  R4    office=c and shift=night    -> commute=night_bus
All formulas used in the suite are conjunctions of entity-local formulas, and R
is entity-local, so a belief state is a product of per-entity model sets.  A
per-entity model set is stored as a Python integer bitset over the table of all
valuations that satisfy R (TABLE).  Every check below is therefore an exact
model-theoretic check, not a sample.
"""
from itertools import product, combinations

ATTRS = {
    "city": ["paris", "berlin", "tokyo", "lima"],
    "country": ["france", "germany", "japan", "peru"],
    "office": ["paris", "berlin", "tokyo", "lima"],
    "diet": ["vegan", "vegetarian", "omnivore", "pescatarian"],
    "dish": ["steak", "sushi", "curry", "tofu"],
    "commute": ["night_bus", "bike", "car", "train"],
    "shift": ["day", "night"],
}
ATTR_LIST = list(ATTRS)
CTRY = {"paris": "france", "berlin": "germany", "tokyo": "japan", "lima": "peru"}
EXACTLY_ONE = {"shift"}


def _satisfies_R(m):
    if m["city"] is not None and m["country"] != CTRY[m["city"]]:
        return False
    if m["office"] is not None and m["city"] != m["office"]:
        return False
    if m["diet"] in ("vegan", "vegetarian") and m["dish"] in ("steak", "sushi"):
        return False
    if m["diet"] == "pescatarian" and m["dish"] == "steak":
        return False
    if m["office"] is not None and m["shift"] == "night" and m["commute"] != "night_bus":
        return False
    return True


def _build_table():
    doms = []
    for a in ATTR_LIST:
        doms.append(ATTRS[a] if a in EXACTLY_ONE else [None] + ATTRS[a])
    table = []
    for vals in product(*doms):
        m = dict(zip(ATTR_LIST, vals))
        if _satisfies_R(m):
            table.append(m)
    return table


TABLE = _build_table()
NM = len(TABLE)
VALID = (1 << NM) - 1
ATOM = {}
for _a in ATTR_LIST:
    for _v in ATTRS[_a]:
        bits = 0
        for i, m in enumerate(TABLE):
            if m[_a] == _v:
                bits |= 1 << i
        ATOM[(_a, _v)] = bits


def lit_mask(attr, val, neg=False):
    m = ATOM[(attr, val)]
    return (VALID & ~m) if neg else m


class Formula:
    """Conjunction of entity-local constraints: parts = {entity: bitset}."""
    __slots__ = ("parts", "lits")

    def __init__(self, parts, lits=()):
        self.parts = dict(parts)
        self.lits = tuple(lits)   # ((entity, attr, val, neg), ...) for text rendering

    @staticmethod
    def literal(e, attr, val, neg=False):
        return Formula({e: lit_mask(attr, val, neg)}, ((e, attr, val, neg),))

    @staticmethod
    def conj(fs):
        parts, lits = {}, []
        for f in fs:
            for e, m in f.parts.items():
                parts[e] = parts.get(e, VALID) & m
            lits.extend(f.lits)
        return Formula(parts, lits)

    def key(self):
        return tuple(sorted(self.parts.items()))


class Belief:
    """Belief set Cn(A u R) as a product of per-entity model sets."""
    __slots__ = ("m",)

    def __init__(self, m=None):
        self.m = dict(m or {})

    def get(self, e):
        return self.m.get(e, VALID)

    def add(self, f):
        """Expansion K + f (returns a new Belief)."""
        b = Belief(self.m)
        for e, mk in f.parts.items():
            b.m[e] = b.get(e) & mk
        return b

    def consistent(self):
        return all(v != 0 for v in self.m.values())

    def entails(self, f):
        if not self.consistent():
            return True
        return all(self.get(e) & ~mk & VALID == 0 for e, mk in f.parts.items())

    def consistent_with(self, f):
        return self.add(f).consistent()

    def subset_models(self, other):
        """Mod(self) subseteq Mod(other), i.e. other's theory is included in self's."""
        if not self.consistent():
            return True
        if not other.consistent():
            return False
        ents = set(self.m) | set(other.m)
        return all(self.get(e) & ~other.get(e) & VALID == 0 for e in ents)

    def equivalent(self, other):
        return self.subset_models(other) and other.subset_models(self)

    def restrict_except(self, ents):
        return Belief({e: v for e, v in self.m.items() if e not in ents})


def belief_of(formulas):
    b = Belief()
    for f in formulas:
        for e, mk in f.parts.items():
            b.m[e] = b.get(e) & mk
    return b


def kernels(formulas, phi, max_size=None):
    """All minimal subsets X of `formulas` (list of Formula) with X u {phi} u R
    inconsistent.  Exact; exploits entity locality of R and of every formula.
    Returns a list of frozensets of indices."""
    out = []
    for e, pm in phi.parts.items():
        idx = [i for i, f in enumerate(formulas) if e in f.parts]
        masks = {i: formulas[i].parts[e] for i in idx}
        if pm == 0:
            out.append(frozenset())
            continue
        found = []
        top = len(idx) if max_size is None else min(max_size, len(idx))
        for r in range(1, top + 1):
            for comb in combinations(idx, r):
                s = set(comb)
                if any(k <= s for k in found):
                    continue
                acc = pm
                for i in comb:
                    acc &= masks[i]
                    if acc == 0:
                        break
                if acc == 0:
                    found.append(frozenset(comb))
        out.extend(found)
    return out


def greedy_accept(notes):
    """Recency-prioritised base revision used by the ideal reader: scan notes
    from newest to oldest and accept a note iff it is consistent with R and
    with the notes accepted so far.  `notes` = iterable of (priority, Formula);
    higher priority first.  Returns the resulting Belief."""
    b = Belief()
    for _, f in sorted(notes, key=lambda x: -x[0]):
        if not f.parts:
            continue
        ok = all(b.get(e) & mk for e, mk in f.parts.items())
        if ok:
            for e, mk in f.parts.items():
                b.m[e] = b.get(e) & mk
    return b
