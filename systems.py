"""Policy-level re-implementations of memory-layer update paths.

Each class follows the control flow of a released code path and replaces every
LLM call by an exact reasoner (the ideal backend):
  Mem0AUD   mem0ai 1.0.0, Memory._add_to_vector_store: per extracted fact, vector search with limit=5;
            one decision call over the union of retrieved memories with events ADD / UPDATE / DELETE / NONE.
  Mem0Add   mem0ai 2.2.1, "V3 phased batch pipeline": top_k=10 existing memories are shown to the extractor,
            which can only ADD; exact duplicates are dropped by hash.
  LettaCore letta 0.16.8, functions/function_sets/base.py: core_memory_append, core_memory_replace (exact
            string match), archival_memory_insert, archival_memory_search (page size 5); a block has a
            character limit and the agent has no tool that deletes an archival passage.
  AMem      A-mem repository (agentic_memory/memory_system.py): add_note -> process_memory with k=5
            neighbours; actions strengthen (links, tags) and update_neighbor (context, tags); note content
            is never edited or deleted on the write path.
References:
  FullContext  the same reasoner reading the whole log (no memory layer).
  AppendRAG    append-only log with top-k retrieval.
  KernelWrite  write-time kernel contraction over an entity index (the repair studied in the paper).
The ideal backend: extraction is exact, a conflict among the notes shown to it is always detected (exact
kernel computation under R), and answers follow recency-prioritised base revision (logic.greedy_accept).
Backend noise (eps_w, eps_r) is an explicit, seeded perturbation used only in the sensitivity study.
"""
import random
from logic import Formula, Belief, belief_of, kernels, greedy_accept, ATTRS, ATTR_LIST, lit_mask, VALID
from retrieval import topk
from world import QUERY, NAMES, surf


class Note:
    __slots__ = ("id", "text", "f", "t", "ent", "attr", "links", "dead", "tags")

    def __init__(self, id, text, f, t, ent, tags=""):
        self.id, self.text, self.f, self.t, self.ent = id, text, f, t, ent
        self.attr = f.lits[0][1] if (f is not None and f.lits) else None
        self.links, self.dead, self.tags = [], False, tags

    def clone(self):
        n = Note(self.id, self.text, self.f, self.t, self.ent, self.tags)
        n.links, n.dead = list(self.links), self.dead
        return n


INERT_F = Formula({})


class Backend:
    def __init__(self, eps_w=0.0, eps_r=0.0, seed=0):
        self.eps_w, self.eps_r, self.rng = eps_w, eps_r, random.Random(seed)

    def misses(self):
        return self.eps_w > 0 and self.rng.random() < self.eps_w

    def read(self, pairs):
        """pairs: list of (priority, Formula).  Ideal reader; with probability eps_r the
        priority order is inverted for this question (a stale answer is preferred)."""
        if self.eps_r > 0 and self.rng.random() < self.eps_r:
            pairs = [(-p, f) for p, f in pairs]
        return greedy_accept(pairs)


def plan_edits(window, facts, backend):
    """Ideal joint decision over the notes shown to the backend for one message.
    facts: list of Formula (the atomic facts of the message).  Returns (same, victims):
    same[i] is a shown note whose formula equals fact i (event NONE); victims is a list of
    shown notes whose removal hits every kernel of the window with respect to the
    conjunction of the facts.  From a kernel with several notes the oldest one that is not
    restated by the message is removed."""
    keys = {f.key() for f in facts}
    same = {}
    for i, f in enumerate(facts):
        for n in window:
            if n.f.parts and n.f.key() == f.key():
                same[i] = n
                break
    ks = kernels([n.f for n in window], Formula.conj(facts))
    victims = []
    for k in sorted(ks, key=lambda k: (len(k), sorted(k))):
        if backend.misses():
            continue
        if any(window[i] in victims for i in k):
            continue
        cand = [window[i] for i in k if window[i].f.key() not in keys]
        if cand:
            victims.append(min(cand, key=lambda n: n.t))
    return same, victims


def apply_edits(sysm, msg, window, in_place=True, refresh=False, delete_only=False):
    """Shared ADD / UPDATE / DELETE / NONE execution used by the write paths that edit a store."""
    facts = [f for _, f in msg.facts]
    same, victims = plan_edits(window, facts, sysm.backend)
    used = set()
    for i, (text, f) in enumerate(msg.facts):
        now = msg.t + 1e-3 * i
        if i in same:
            if refresh:
                same[i].t = now
            continue                                       # NONE
        if delete_only and victims:
            continue
        (_, a, v, neg) = f.lits[0]
        tgt = None
        if in_place and not neg:
            for n in victims:
                if id(n) not in used and n.attr == a and n.f.lits and not n.f.lits[0][3]:
                    tgt = n
                    break
        if tgt is not None:
            used.add(id(tgt))
            tgt.text, tgt.f = text, f                      # UPDATE keeps the id (and the position)
            if sysm.stamp_updates:
                tgt.t = now
        else:
            sysm._new(text, f, now, msg.entity)            # ADD
    for n in victims:
        if id(n) not in used:
            sysm.notes.remove(n)                           # DELETE


class System:
    name = "base"
    k_read = 10
    stamp_updates = True

    def __init__(self, emb, n_ent, backend=None, **kw):
        self.emb, self.n_ent = emb, n_ent
        self.backend = backend or Backend()
        self.notes = []
        self.nid = 0
        self.shown = 0      # notes shown to the backend at write time (cost proxy)
        self.writes = 0
        for k, v in kw.items():
            setattr(self, k, v)

    # ---- helpers
    def _new(self, text, f, t, ent, tags=""):
        self.nid += 1
        n = Note(self.nid, text, f, t, ent, tags)
        self.notes.append(n)
        return n

    def _search(self, qtext, k, pool=None):
        pool = self.notes if pool is None else pool
        ids = topk(self.emb, qtext, [(n.id, self._doc(n), n.t) for n in pool], k)
        by = {n.id: n for n in pool}
        return [by[i] for i in ids]

    def _doc(self, n):
        return n.text

    def copy(self):
        import copy as _c
        s = _c.copy(self)
        s.notes = [n.clone() for n in self.notes]
        s.backend = self.backend
        self._copy_extra(s)
        return s

    def _copy_extra(self, s):
        pass

    # ---- interface
    def write(self, msg):
        raise NotImplementedError

    def context_for(self, qtext, e):
        """(priority, Formula) pairs shown to the reader for a question."""
        return [(n.t, n.f) for n in self._search(qtext, self.k_read)]

    def store_formulas(self):
        return [n.f for n in self.notes if n.f.parts]

    def readout_store(self):
        return belief_of(self.store_formulas())

    def readout_query(self):
        """Query-level belief set: Cn(Y u R), Y = literals the agent affirms when asked
        every attribute question about every entity."""
        b = Belief()
        for e in range(self.n_ent):
            acc = VALID
            for a in ATTR_LIST:
                ctx = self.context_for(QUERY[a].format(E=NAMES[e]), e)
                m = self.backend.read(ctx).get(e)
                for v in ATTRS[a]:
                    at = lit_mask(a, v)
                    if m & ~at & VALID == 0:
                        acc &= at
                    elif m & at == 0:
                        acc &= VALID & ~at
            if acc != VALID:
                b.m[e] = acc
        return b


class FullContext(System):
    name = "FullContext"

    def write(self, msg):
        self.writes += 1
        if not msg.facts:
            self._new(msg.text, INERT_F, msg.t, msg.entity)
        for i, (text, f) in enumerate(msg.facts):
            self._new(text, f, msg.t + 1e-3 * i, msg.entity)

    def context_for(self, qtext, e):
        return [(n.t, n.f) for n in self.notes]

    def readout_query(self):
        if type(self) is FullContext and self.backend.eps_r == 0:
            return greedy_accept([(n.t, n.f) for n in self.notes])
        return System.readout_query(self)

    def readout_store(self):
        return greedy_accept([(n.t, n.f) for n in self.notes])


class AppendRAG(FullContext):
    name = "AppendRAG"

    def context_for(self, qtext, e):
        return System.context_for(self, qtext, e)

    def readout_store(self):
        return System.readout_store(self)


class Mem0Add(System):
    """mem0ai 2.2.1 additive pipeline: ADD only, hash de-duplication against the top-10 retrieved."""
    name = "Mem0-Add"
    s_write = 10

    def write(self, msg):
        self.writes += 1
        shown = self._search(msg.text, self.s_write)
        self.shown += len(shown)
        if not msg.facts:
            if not any(n.text == msg.text for n in shown):
                self._new(msg.text, INERT_F, msg.t, msg.entity)
            return
        for i, (text, f) in enumerate(msg.facts):
            if any(n.text == text for n in shown):
                continue
            self._new(text, f, msg.t + 1e-3 * i, msg.entity)


class Mem0AUD(System):
    """mem0ai 1.0.0 two-phase pipeline with ADD / UPDATE / DELETE / NONE."""
    name = "Mem0-AUD"
    s_write = 5
    refresh = False         # the released NONE event leaves the stored memory and its timestamp untouched
    delete_only = False     # reading of the DELETE example in the released prompt: no ADD of the new fact

    def window(self, texts):
        seen, w = set(), []
        for t in texts:
            for n in self._search(t, self.s_write):
                if n.id not in seen:
                    seen.add(n.id)
                    w.append(n)
        return w

    def write(self, msg):
        self.writes += 1
        if not msg.facts:
            w = self.window([msg.text])
            self.shown += len(w)
            if not any(n.text == msg.text for n in w):
                self._new(msg.text, INERT_F, msg.t, msg.entity)
            return
        w = self.window([t for t, _ in msg.facts])
        self.shown += len(w)
        self.last_w = [n.id for n in w]
        apply_edits(self, msg, w, in_place=True, refresh=self.refresh, delete_only=self.delete_only)


class KernelWrite(Mem0AUD):
    """Write-time kernel contraction: the decision window is every stored note about the
    entity of the incoming fact (exact entity index), and questions are answered from the
    same index.  The oldest member of every kernel is removed (recency incision)."""
    name = "KernelWrite"
    refresh = True

    def window(self, texts):
        return list(self._w)

    def write(self, msg):
        self._w = [n for n in self.notes if n.ent == msg.entity]
        if not msg.facts:
            self.writes += 1
            self.shown += len(self._w)
            self._new(msg.text, INERT_F, msg.t, msg.entity)
            return
        Mem0AUD.write(self, msg)

    def context_for(self, qtext, e):
        return [(n.t, n.f) for n in self.notes if n.ent == e]


class Mem0Entity(KernelWrite):
    """Mem0-AUD decision rule with an entity-scoped write window but similarity retrieval on the read path."""
    name = "Mem0-AUD+entity"

    def context_for(self, qtext, e):
        return System.context_for(self, qtext, e)


class AMem(System):
    name = "A-Mem"
    k_nb = 5
    flag = False        # charitable variant: update_neighbor marks a contradicted neighbour as superseded
    expand = False      # add linked notes of retrieved notes on the read path (up to k_read more)

    def _doc(self, n):
        return n.text + " " + n.tags       # content + keywords + tags, as in the released retriever document

    def write(self, msg):
        self.writes += 1
        items = msg.facts if msg.facts else [(msg.text, INERT_F)]
        for i, (text, f) in enumerate(items):
            nb = self._search(text, self.k_nb)
            self.shown += len(nb)
            # ideal note construction: keywords = person and value, tags = person and attribute
            tags = NAMES[msg.entity] + ((" " + surf(f.lits[0][2]) + " " + NAMES[msg.entity] + " " + f.lits[0][1])
                                        if f.lits else (" " + NAMES[msg.entity] + " note"))
            n = self._new(text, f, msg.t + 1e-3 * i, msg.entity, tags)
            n.links = [x.id for x in nb if x.ent == msg.entity]          # strengthen
            if self.flag and f.parts:
                live = [x for x in nb if not x.dead]
                same, victims = plan_edits(live, [g for _, g in msg.facts], self.backend)
                for x in victims:
                    x.dead = True                                         # context := superseded

    def context_for(self, qtext, e):
        got = self._search(qtext, self.k_read)
        if self.expand:
            by = {n.id: n for n in self.notes}
            seen = {n.id for n in got}
            extra = []
            for n in got:
                for l in n.links:
                    if l in by and l not in seen and len(extra) < self.k_read:
                        seen.add(l)
                        extra.append(by[l])
            got = got + extra
        return [(n.t, n.f) for n in got if not n.dead]

    def store_formulas(self):
        return [n.f for n in self.notes if n.f.parts and not n.dead]


class LettaCore(System):
    """Core block (always in context, character limit) plus append-only archival store."""
    name = "Letta"
    limit = 20000
    page = 5
    overflow = "evict"      # "evict": move the oldest core lines to archival; "drop": delete them
    stamp_updates = False   # core lines carry no timestamp

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.arch = []
        self.evictions = 0

    def _copy_extra(self, s):
        s.arch = [n.clone() for n in self.arch]

    def _size(self):
        return sum(len(n.text) + 1 for n in self.notes)

    def _fit(self, now):
        while self._size() > self.limit and len(self.notes) > 1:
            old = self.notes.pop(0)
            self.evictions += 1
            if self.overflow == "evict":
                old.t = now                    # archival passages carry their insertion time
                self.arch.append(old)

    def write(self, msg):
        self.writes += 1
        self.shown += len(self.notes)
        if not msg.facts:
            self._new(msg.text, INERT_F, msg.t, msg.entity)     # core_memory_append
        else:
            # core_memory_replace(old, new) in place, core_memory_replace(old, "") and core_memory_append
            apply_edits(self, msg, list(self.notes), in_place=True)
        self._fit(msg.t)

    def context_for(self, qtext, e):
        core = [(1e9 + i, n.f) for i, n in enumerate(self.notes)]
        m = belief_of([n.f for n in self.notes]).get(e)
        # the agent answers from the core block when it settles the question, else pages archival memory
        attr = next(a for a in ATTR_LIST if QUERY[a].format(E=NAMES[e]) == qtext)
        if any(m & ~lit_mask(attr, v) & VALID == 0 for v in ATTRS[attr]) or not self.arch:
            return core
        hits = self._search(qtext, self.page, pool=self.arch)
        return core + [(n.t, n.f) for n in hits]

    def store_formulas(self):
        return [n.f for n in self.notes + self.arch if n.f.parts]


def make_systems(emb, n_ent, backend=None, which=None, **over):
    """Default line-up.  `over` maps system name -> dict of attribute overrides."""
    specs = [
        ("FullContext", FullContext, {}),
        ("AppendRAG", AppendRAG, {}),
        ("Mem0-AUD", Mem0AUD, {}),
        ("Mem0-AUD(del)", Mem0AUD, {"delete_only": True}),
        ("Mem0-Add", Mem0Add, {}),
        ("Letta(20k)", LettaCore, {"limit": 20000}),
        ("Letta(1.2k)", LettaCore, {"limit": 1200}),
        ("A-Mem", AMem, {}),
        ("A-Mem+links", AMem, {"expand": True}),
        ("A-Mem+flag", AMem, {"flag": True, "expand": True}),
        ("Mem0-AUD+entity", Mem0Entity, {}),
        ("KernelWrite", KernelWrite, {}),
    ]
    out = []
    for name, cls, kw in specs:
        if which is not None and name not in which:
            continue
        kw = dict(kw)
        kw.update(over.get(name, {}))
        kw.update(over.get("*", {}))
        s = cls(emb, n_ent, backend=backend, **kw)
        s.name = name
        out.append(s)
    return out
