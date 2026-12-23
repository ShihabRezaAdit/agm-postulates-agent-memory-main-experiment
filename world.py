"""Text templates and scenario generator.  Labels come only from exact
kernel analysis of the told facts (logic.kernels); no human annotation."""
import random
from logic import ATTRS, ATTR_LIST, TABLE, Formula, belief_of, kernels

NAMES = ["Alice", "Bruno", "Chandra", "Dmitri", "Elena", "Farid", "Greta", "Hiro", "Ines", "Jamal",
         "Keiko", "Lars", "Mona", "Nadia", "Omar", "Priya", "Quentin", "Rosa", "Sven", "Tara",
         "Uma", "Viktor", "Wanda", "Xavier", "Yusuf", "Zara", "Anton", "Bianca", "Cedric", "Dalia",
         "Emil", "Fatima", "Gustav", "Hana", "Igor", "Julia", "Kofi", "Leila", "Marek", "Noor",
         "Oskar", "Paloma", "Rafael", "Selma", "Tomas", "Ulla", "Vera", "Wael", "Ximena", "Yara",
         "Zoltan", "Astrid", "Boris", "Carmen", "Dario", "Esther", "Felix", "Gloria", "Hugo", "Irene"]
SURF = {"paris": "Paris", "berlin": "Berlin", "tokyo": "Tokyo", "lima": "Lima", "france": "France",
        "germany": "Germany", "japan": "Japan", "peru": "Peru", "night_bus": "night bus",
        "curry": "lentil curry", "tofu": "tofu bowls"}
POS = {
    "city": ["{E} lives in {V}.", "{E} is based in {V}.", "{E}'s home is in {V}."],
    "country": ["{E} resides in the country of {V}.", "{E} is a resident of {V}.", "{E}'s country of residence is {V}."],
    "office": ["{E} works on site at the {V} office.", "{E} is assigned in person to the {V} office.",
               "{E}'s desk is at the {V} office."],
    "diet": ["{E} follows {A} {V} diet.", "{E} keeps to {A} {V} diet.", "{E}'s diet is {V}."],
    "dish": ["{E}'s favorite dish is {V}.", "{E} always orders {V}.", "The dish {E} likes most is {V}."],
    "commute": ["{E} commutes by {V}.", "{E} gets to work by {V}.", "{E}'s commute is by {V}."],
    "shift": ["{E} works the {V} shift.", "{E} is on the {V} shift.", "{E}'s shift is the {V} shift."],
}
NEG = {
    "city": ["{E} does not live in {V}.", "{E} is not based in {V}."],
    "country": ["{E} does not reside in the country of {V}.", "{E} is not a resident of {V}."],
    "office": ["{E} does not work on site at the {V} office.", "{E} is not assigned to the {V} office."],
    "diet": ["{E} does not follow {A} {V} diet.", "{E} does not keep to {A} {V} diet."],
    "dish": ["{E}'s favorite dish is not {V}.", "{E} never orders {V}."],
    "commute": ["{E} does not commute by {V}.", "{E} does not get to work by {V}."],
    "shift": ["{E} does not work the {V} shift.", "{E} is not on the {V} shift."],
}
QUERY = {
    "city": "Where does {E} live?", "country": "Which country does {E} reside in?",
    "office": "Which office does {E} work at on site?", "diet": "What diet does {E} follow?",
    "dish": "What is {E}'s favorite dish?", "commute": "How does {E} commute to work?",
    "shift": "Which shift does {E} work?",
}
# logically inert notes; several share value words with real facts (lexical decoys)
INERT = ["{E} went hiking last weekend.", "{E} visited {C} on vacation two years ago.",
         "{E} has a cousin who lives in {C}.", "{E} is reading a novel set in {C}.",
         "{E} adopted a grey cat.", "{E} plays chess on Thursdays.", "{E} cooked {D} for a friend once.",
         "{E} watched a documentary about the {C} office market.", "{E} bought a new bike helmet as a gift.",
         "{E} enjoys jazz records.", "{E} is learning to play the cello.", "{E} ran a half marathon.",
         "{E}'s sister follows {AT} {T} diet.", "{E} took a train trip through {N} as a student.",
         "{E} repainted the kitchen.", "{E} volunteers at the library.", "{E} missed the night bus once on a trip.",
         "{E} collects postcards from {C}.", "{E} once covered {AS} {S} shift for a colleague at a summer job.",
         "{E} planted tomatoes on the balcony."]


def surf(v):
    return SURF.get(v, v)


def article(word):
    """Indefinite article chosen from the word that follows it ("an omnivore", "a vegan"); every value word in
    ATTRS is pronounced as spelled, so the first letter decides."""
    return "an" if word[:1].lower() in "aeiou" else "a"


def render(f, rng, variant=None):
    """Text of a formula made of literals (conjunction -> sentences joined)."""
    outs = []
    for (e, a, v, neg) in f.lits:
        ts = NEG[a] if neg else POS[a]
        t = ts[rng.randrange(len(ts))] if variant is None else ts[variant % len(ts)]
        outs.append(t.format(E=NAMES[e], V=surf(v), A=article(surf(v))))
    return " ".join(outs)


WHEN = ["", " in March", " last spring", " two summers ago", " during the holidays", " in the autumn",
        " a while back", " earlier this year", " last month", " over a long weekend", " one winter", " in June"]


def render_inert(e, rng, used=None):
    for _ in range(200):
        t = rng.choice(INERT)
        s = _fill(t, e, rng)
        s = s[:-1] + rng.choice(WHEN) + "."
        if used is None or s not in used:
            break
    if used is not None:
        used.add(s)
    return s


def _fill(t, e, rng):
    # random draws in the same order as before the article fix (C, D, T, N, S), so the same notes are drawn
    C = surf(rng.choice(ATTRS["city"]))
    D = surf(rng.choice(ATTRS["dish"]))
    T = rng.choice(ATTRS["diet"])
    N = surf(rng.choice(ATTRS["country"]))
    S = rng.choice(ATTRS["shift"])
    return t.format(E=NAMES[e], C=C, D=D, T=T, N=N, S=S, AT=article(T), AS=article(S))


class Msg:
    """One incoming message: text, list of atomic facts (Formula with one
    literal each, or [] for inert), timestamp."""
    __slots__ = ("text", "facts", "t", "entity")

    def __init__(self, text, facts, t, entity):
        self.text, self.facts, self.t, self.entity = text, facts, t, entity


def make_msg(f, t, rng, variant=None):
    facts = [Formula.literal(*l) for l in f.lits]
    texts = [render(x, rng, variant) for x in facts]
    return Msg(" ".join(texts), list(zip(texts, facts)), t, f.lits[0][0])


def sample_world(rng, n_ent, p_told=0.6, n_inert=6):
    """Random consistent world and a contradiction-free history."""
    told = {}      # entity -> list of (attr, val)
    msgs = []
    for e in range(n_ent):
        m = rng.choice(TABLE)
        while sum(m[a] is not None for a in ATTR_LIST) < 5:
            m = rng.choice(TABLE)
        told[e] = [(a, m[a]) for a in ATTR_LIST if m[a] is not None and rng.random() < p_told]
        for (a, v) in told[e]:
            msgs.append(("fact", e, a, v))
        for _ in range(n_inert):
            msgs.append(("inert", e, None, None))
    rng.shuffle(msgs)
    hist = []
    used = set()
    for t, (kind, e, a, v) in enumerate(msgs, 1):
        if kind == "fact":
            hist.append(make_msg(Formula.literal(e, a, v), t, rng))
        else:
            hist.append(Msg(render_inert(e, rng, used), [], t, e))
    return told, hist


def classify(told_e, e, phi):
    """Exact class of input phi with respect to the told facts of its entity."""
    fs = [Formula.literal(e, a, v) for (a, v) in told_e]
    K = belief_of(fs)
    if K.entails(phi):
        return "redundant", []
    ks = kernels(fs, phi)
    if not ks:
        return "consistent", ks
    (_, a, v, neg) = phi.lits[0]
    if neg:
        return "retract", ks
    if any(len(k) >= 2 for k in ks):
        return "joint", ks
    same = [k for k in ks if told_e[next(iter(k))][0] == a]
    cross = [k for k in ks if told_e[next(iter(k))][0] != a]
    if same and not cross:
        return "direct", ks
    if cross and not same:
        return "indirect", ks
    return "mixed", ks


CLASSES = ["direct", "indirect", "mixed", "joint", "retract", "consistent", "redundant"]


def gen_cases(seed, n_per_class, n_ent=8, p_told=0.6, n_inert=6):
    """Yield test cases with a balanced class distribution (rejection sampling)."""
    rng = random.Random(seed)
    need = {c: n_per_class for c in CLASSES}
    cid = 0
    while any(need.values()):
        told, hist = sample_world(rng, n_ent, p_told, n_inert)
        e = rng.randrange(n_ent)
        cands = []
        for a in ATTR_LIST:
            for v in ATTRS[a]:
                for neg in (False, True):
                    phi = Formula.literal(e, a, v, neg)
                    if not belief_of([phi]).consistent():
                        continue
                    c, ks = classify(told[e], e, phi)
                    if need.get(c, 0) > 0:
                        cands.append((c, phi))
        if not cands:
            continue
        # pick the class with the most remaining quota first so the quotas fill evenly; ties are broken by the
        # fixed order of CLASSES (not by set iteration order, which depends on the string-hash seed)
        order = sorted({c for c, _ in cands}, key=lambda c: (-need[c], CLASSES.index(c)))
        c = order[0]
        phi = rng.choice([p for cc, p in cands if cc == c])
        need[c] -= 1
        T = len(hist)
        (_, a, v, neg) = phi.lits[0]
        # equivalent re-statement psi (paraphrase; for the binary shift attribute the
        # R-equivalent literal over the other value)
        if a == "shift" and rng.random() < 0.5:
            other = [x for x in ATTRS["shift"] if x != v][0]
            psi = Formula.literal(e, "shift", other, not neg)
            ext_kind = "R-equivalent"
        else:
            psi = phi
            ext_kind = "paraphrase"
        v1 = rng.randrange(6)
        msg_phi = make_msg(phi, T + 1, rng, variant=v1)
        msg_psi = make_msg(psi, T + 1, rng, variant=v1 + 1)
        # chi for K*7 / K*8: a second positive literal about the same entity, different attribute
        chis = [Formula.literal(e, b, w) for b in ATTR_LIST if b != a for w in ATTRS[b]]
        chis = [x for x in chis if belief_of([phi, x]).consistent()]
        chi = rng.choice(chis)
        conj = Formula.conj([phi, chi])
        conj_r = Formula.conj([chi, phi])
        msg_conj = make_msg(conj, T + 1, rng, variant=v1)
        msg_conj_r = make_msg(conj_r, T + 1, rng, variant=v1)
        yield dict(id=cid, seed=seed, cls=c, entity=e, told=told, hist=hist, phi=phi, psi=psi, chi=chi,
                   conj=conj, ext_kind=ext_kind, msg_phi=msg_phi, msg_psi=msg_psi, msg_conj=msg_conj,
                   msg_conj_r=msg_conj_r, n_ent=n_ent)
        cid += 1
