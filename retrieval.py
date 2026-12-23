"""Embedders and a small exact top-k index (cosine or BM25)."""
import math, re
import numpy as np
from world import NAMES, POS, NEG, QUERY, INERT, ATTRS, surf, article

_TOK = re.compile(r"[a-z0-9]+")


def _stem(w):
    """Minimal plural / third-person suffix stripper (lives -> live, resides -> reside)."""
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tok(s):
    return [_stem(w) for w in _TOK.findall(s.lower().replace("'s", ""))]


def reference_corpus():
    """All template instantiations for one placeholder name; used to fit IDF so
    that the weighting does not depend on the test stream."""
    docs = []
    for a in ATTRS:
        for v in ATTRS[a]:
            for t in POS[a] + NEG[a]:
                docs.append(t.format(E="NAME", V=surf(v), A=article(surf(v))))
        docs.append(QUERY[a].format(E="NAME"))
    for t in INERT:
        docs.append(t.format(E="NAME", C="Paris", D="steak", T="vegan", N="France", S="night", AT="a", AS="a"))
    return docs


class TfidfEmb:
    name = "tfidf"

    def __init__(self, bigrams=True):
        self.bigrams = bigrams
        docs = [self._terms(d) for d in reference_corpus()]
        df = {}
        for d in docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        n = len(docs)
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        self.default_idf = math.log(1 + n) + 1          # unseen terms (person names)
        self.cache = {}

    def _terms(self, s):
        t = tok(s)
        return t + ([a + "_" + b for a, b in zip(t, t[1:])] if self.bigrams else [])

    def embed(self, s):
        v = self.cache.get(s)
        if v is None:
            tf = {}
            for w in self._terms(s):
                tf[w] = tf.get(w, 0.0) + 1.0
            d = {w: (1.0 + math.log(c)) * self.idf.get(w, self.default_idf) for w, c in tf.items()}
            nrm = math.sqrt(sum(x * x for x in d.values())) or 1.0
            v = {w: x / nrm for w, x in d.items()}
            self.cache[s] = v
        return v

    @staticmethod
    def sim(q, d):
        if len(q) > len(d):
            q, d = d, q
        return sum(x * d.get(j, 0.0) for j, x in q.items())


class Bm25Emb(TfidfEmb):
    """BM25 with k1=1.2, b=0.75; document length normalised by the reference corpus mean."""
    name = "bm25"

    def __init__(self):
        super().__init__(bigrams=False)
        docs = [self._terms(d) for d in reference_corpus()]
        self.avgdl = sum(len(d) for d in docs) / len(docs)
        n = len(docs)
        df = {}
        for d in docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        self.bidf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.bdef = math.log(1 + (n + 0.5) / 0.5)

    def embed(self, s):
        v = self.cache.get(s)
        if v is None:
            t = self._terms(s)
            tf = {}
            for w in t:
                tf[w] = tf.get(w, 0) + 1
            v = (tf, len(t))
            self.cache[s] = v
        return v

    def sim(self, q, d):
        tfq, _ = q
        tfd, dl = d
        s = 0.0
        for w in tfq:
            f = tfd.get(w)
            if f:
                s += self.bidf.get(w, self.bdef) * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * dl / self.avgdl))
        return s


class StaticVecEmb:
    """Mean of pretrained static word vectors (spaCy en_core_web_md 3.8.0)."""
    name = "static"
    _nlp = None

    def __init__(self):
        if StaticVecEmb._nlp is None:
            import spacy
            StaticVecEmb._nlp = spacy.load("en_core_web_md", disable=["tagger", "parser", "ner", "lemmatizer", "attribute_ruler"])
        self.cache = {}

    def embed(self, s):
        v = self.cache.get(s)
        if v is None:
            d = StaticVecEmb._nlp.make_doc(s)
            v = np.asarray(d.vector, dtype=np.float32)
            n = float(np.linalg.norm(v)) or 1.0
            v = v / n
            self.cache[s] = v
        return v

    @staticmethod
    def sim(q, d):
        return float(q @ d)


class HybridEmb:
    """Equal-weight sum of TF-IDF cosine and static-vector cosine."""
    name = "hybrid"

    def __init__(self):
        self.a, self.b = TfidfEmb(), StaticVecEmb()

    def embed(self, s):
        return (self.a.embed(s), self.b.embed(s))

    def sim(self, q, d):
        return self.a.sim(q[0], d[0]) + self.b.sim(q[1], d[1])


def make_emb(name):
    return {"tfidf": TfidfEmb, "bm25": Bm25Emb, "static": StaticVecEmb, "hybrid": HybridEmb}[name]()


_SC = {}


def clear_cache():
    _SC.clear()


def topk(emb, qtext, items, k):
    """items: list of (id, text, recency).  Exact top-k by similarity; ties are
    broken in favour of the more recent item, then by id (deterministic)."""
    if k is None or k >= len(items):
        k = len(items)
    q = None
    sc = []
    for (i, t, r) in items:
        key = (emb.name, qtext, t)
        v = _SC.get(key)
        if v is None:
            if q is None:
                q = emb.embed(qtext)
            v = emb.sim(q, emb.embed(t))
            _SC[key] = v
        sc.append((-v, -r, i))
    sc.sort()
    return [i for (_, _, i) in sc[:k]]
