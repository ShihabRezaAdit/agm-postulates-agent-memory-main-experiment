"""Builds every table (results/tables/*.tex), figure (figures/*.pdf) and results/summary.json from the CSVs."""
import determinism  # noqa: F401  (fixes PYTHONHASHSEED; see determinism.py)
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import RESULTS as R, TABLES as T, FIGURES as F
os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
POST = ["success", "consistency", "inclusion", "vacuity", "relevance", "extensionality", "superexpansion", "subexpansion"]
ORDER = ["FullContext", "AppendRAG", "Mem0-AUD", "Mem0-AUD(del)", "Mem0-Add", "Letta(20k)", "Letta(1.2k)", "A-Mem",
         "A-Mem+links", "A-Mem+flag", "Mem0-AUD+entity", "KernelWrite"]
SUM = {}
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
COL = {"AppendRAG": "#666666", "Mem0-AUD": "#0072B2", "Mem0-Add": "#56B4E9", "A-Mem": "#D55E00", "A-Mem+links": "#D55E00",
       "A-Mem+flag": "#E69F00", "Letta(1.2k)": "#009E73", "Letta(20k)": "#009E73", "KernelWrite": "#000000",
       "FullContext": "#999999", "Mem0-AUD+entity": "#CC79A7"}


def load(name):
    d = pd.read_csv(os.path.join(R, name + ".csv"), keep_default_na=False, na_values=[""])
    for c in POST + ["ext_order", "covered", "pre_consistent"]:
        if c in d:
            d[c] = d[c].map({"True": 1.0, "False": 0.0, True: 1.0, False: 0.0})
    return d


def rate(x):
    x = x.dropna()
    return (100 * x.mean(), len(x)) if len(x) else (np.nan, 0)


def boot_ci(d, col, B=2000, seed=0):
    """Percentile bootstrap over seeds (clusters) for a violation rate in percent."""
    g = d.dropna(subset=[col]).groupby("seed")[col].agg(["sum", "count"]).values
    if len(g) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(B, len(g)))
    s = g[idx]
    r = 100 * s[:, :, 0].sum(1) / s[:, :, 1].sum(1)
    return (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)))


def fmt(v):
    if v != v:
        return "--"
    return "0" if v == 0 else f"{v:.1f}"


def main_tables():
    d = load("main")
    SUM["main_cases"] = int(d[d.system == "FullContext"].case.count() / 2)
    SUM["main_seeds"] = int(d.seed.nunique())
    SUM["main_store_mean"] = float(d[d.system == "FullContext"].n_store.mean())
    out = {}
    lines = []
    for s in ORDER:
        q = d[(d.system == s) & (d.level == "query")]
        st = d[(d.system == s) & (d.level == "store")]
        if not len(q):
            continue
        row = [s.replace("(", " (")]
        out[s] = {}
        for p in POST:
            v, n = rate(q[p])
            out[s]["q_" + p] = v; out[s]["q_" + p + "_n"] = n
            out[s]["q_" + p + "_ci"] = boot_ci(q, p)
            row.append(fmt(v))
        v, n = rate(st["consistency"]); out[s]["s_consistency"] = v; out[s]["s_consistency_ci"] = boot_ci(st, "consistency")
        row.append(fmt(v))
        v, n = rate(st["extensionality"]); out[s]["s_extensionality"] = v
        row.append(fmt(v))
        lost = st.dropna(subset=["lost"])
        out[s]["s_lost_outside"] = float(lost.lost_outside_kernel.sum()); out[s]["s_lost"] = float(lost.lost.sum())
        out[s]["s_excess"] = float((lost.lost - lost.mhs).clip(lower=0).sum())
        out[s]["shown"] = float(q.shown.mean()); out[s]["n_store"] = float(q.n_store.mean())
        any_q = q[["success", "consistency", "inclusion", "vacuity", "relevance", "extensionality", "superexpansion", "subexpansion"]].fillna(0).max(axis=1)
        out[s]["q_any"] = 100 * float(any_q.mean())
        qq = q.assign(anyv=any_q); out[s]["q_any_ci"] = boot_ci(qq, "anyv")
        row.append(fmt(out[s]["q_any"]))
        row.append(f"{out[s]['shown']:.1f}")
        lines.append(" & ".join(row) + r" \\")
        if s in ("FullContext", "AppendRAG", "Mem0-Add", "Letta (1.2k)", "A-Mem+flag", "Letta(1.2k)"):
            pass
    SUM["main"] = out
    open(os.path.join(T, "t_main.tab"), "w").write("\n".join(lines) + "\n")
    # by class
    lines = []
    cls = ["direct", "indirect", "mixed", "joint", "retract", "consistent", "redundant"]
    bc = {}
    full = []
    for s in ORDER:
        q = d[(d.system == s) & (d.level == "query")]
        st = d[(d.system == s) & (d.level == "store")]
        if not len(q):
            continue
        row = [s.replace("(", " (")]
        bc[s] = {}
        hide = s in ("Mem0-AUD(del)", "A-Mem", "Mem0-AUD+entity", "Mem0-Add", "Letta(20k)")
        for c in cls[:5]:
            v, _ = rate(q[q.cls == c]["consistency"]); bc[s]["q_" + c] = v; row.append(fmt(v))
        for c in cls[:5]:
            v, _ = rate(st[st.cls == c]["consistency"]); bc[s]["s_" + c] = v; row.append(fmt(v))
        v, _ = rate(q[q.cls == "consistent"]["vacuity"]); bc[s]["q_vac_consistent"] = v; row.append(fmt(v))
        v, _ = rate(q[q.cls == "redundant"]["vacuity"]); bc[s]["q_vac_redundant"] = v; row.append(fmt(v))
        full.append(" & ".join(row) + r" \\")
        if not hide:
            lines.append(" & ".join(row) + r" \\")
    SUM["by_class"] = bc
    SUM["class_n"] = {c: int(((d.system == "FullContext") & (d.level == "query") & (d.cls == c)).sum()) for c in cls}
    open(os.path.join(T, "t_byclass.tab"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(T, "t_byclass_full_supplement.tab"), "w").write("% all twelve systems; columns as in Table 3\n" + "\n".join(full) + "\n")
    # Proposition 1 check
    m = d[(d.system == "Mem0-AUD") & (d.level == "store")]
    ct = pd.crosstab(m.covered, m.consistency)
    SUM["prop1"] = {f"covered={int(a)},violated={int(b)}": int(ct.loc[a, b]) for a in ct.index for b in ct.columns}
    SUM["prop1_coverage_rate"] = 100 * float(m.covered.mean())
    e = d[(d.level == "query")].groupby(["system", "ext_kind"])["extensionality"].mean().mul(100).round(2)
    SUM["ext_kind"] = {f"{a}|{b}": float(v) for (a, b), v in e.items()}
    SUM["ext_order"] = {s: 100 * float(d[(d.system == s) & (d.level == "query")]["ext_order"].mean()) for s in d.system.unique()}


def sweeps():
    fig, ax = plt.subplots(1, 4, figsize=(7.1, 1.62))
    # (a) write window
    d = load("sweep_s")
    d[["emb", "s"]] = d.cfg.str.split("|", expand=True)
    d["s"] = d.s.replace("None", "200").astype(int)
    st = d[d.level == "store"]
    g = st.groupby(["emb", "s"]).agg(v=("consistency", "mean"), c=("covered", "mean"), sh=("shown", "mean")).reset_index()
    SUM["sweep_s"] = {f"{r.emb}|{r.s}": {"store_incons": 100 * r.v, "coverage": 100 * r.c, "shown": r.sh} for r in g.itertuples()}
    qg = d[d.level == "query"].groupby(["emb", "s"])["consistency"].mean().mul(100)
    SUM["sweep_s_query"] = {f"{a}|{b}": float(v) for (a, b), v in qg.items()}
    for en, ls in (("hybrid", "-"), ("bm25", "--"), ("tfidf", ":")):
        x = g[g.emb == en]
        ax[0].plot(range(len(x)), 100 * x.v, ls, color="#0072B2", marker="o", ms=2.5, label=en)
    ax[0].set_xticks(range(8)); ax[0].set_xticklabels(["1", "2", "3", "5", "10", "20", "40", "all"])
    ax[0].set_xlabel("Mem0-AUD write window $s$"); ax[0].set_ylabel("store inconsistent (%)"); ax[0].legend(frameon=False, fontsize=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=0.8, handlelength=1.6)
    # (b) read k
    d = load("sweep_k"); d["k"] = d.cfg.astype(str).replace("None", "400").astype(int)
    q = d[d.level == "query"].groupby(["system", "k"])["consistency"].mean().mul(100).reset_index()
    SUM["sweep_k"] = {f"{r.system}|{r.k}": r.consistency for r in q.itertuples()}
    for s in ["AppendRAG", "Mem0-AUD", "A-Mem+links", "A-Mem+flag", "Mem0-AUD+entity"]:
        x = q[q.system == s]
        ax[1].plot(range(len(x)), x.consistency, "-" if s != "A-Mem+flag" else "--", color=COL[s], marker="o", ms=2.5, label=s)
    ax[1].set_xticks(range(6)); ax[1].set_xticklabels(["3", "5", "10", "20", "40", "all"])
    ax[1].set_xlabel("read depth $k$"); ax[1].set_ylabel("answers inconsistent (%)"); ax[1].legend(frameon=False, fontsize=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=0.8, handlelength=1.6)
    # (c) inert density
    d = load("sweep_inert"); d["dn"] = d.cfg.astype(int)
    q = d[d.level == "query"].groupby(["system", "dn"])["consistency"].mean().mul(100).reset_index()
    SUM["sweep_inert"] = {f"{r.system}|{r.dn}": r.consistency for r in q.itertuples()}
    s2 = d[(d.level == "store") & (d.system == "Mem0-AUD")].groupby("dn")["consistency"].mean().mul(100)
    SUM["sweep_inert_mem0_store"] = {int(k): float(v) for k, v in s2.items()}
    for s in ["AppendRAG", "Mem0-AUD", "A-Mem+links", "Letta(1.2k)", "KernelWrite"]:
        x = q[q.system == s]
        ax[2].plot(range(len(x)), x.consistency, "-", color=COL[s], marker="o", ms=2.5, label=s)
    ax[2].set_xticks(range(5)); ax[2].set_xticklabels(["0", "2", "6", "12", "20"])
    ax[2].set_xlabel("inert notes per person"); ax[2].legend(frameon=False, fontsize=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=0.8, handlelength=1.6)
    # (d) Letta limit
    d = load("sweep_limit"); d[["L", "ov"]] = d.cfg.str.split("/", expand=True); d["L"] = d.L.astype(int)
    out = {}
    for ov, ls in (("evict", "-"), ("drop", "--")):
        x = d[d.ov == ov]
        sc = x[x.level == "store"].groupby("L")["consistency"].mean().mul(100)
        qv = x[x.level == "query"].groupby("L")["vacuity"].mean().mul(100)
        qc = x[x.level == "query"].groupby("L")["consistency"].mean().mul(100)
        qs = x[x.level == "query"].groupby("L")["success"].mean().mul(100)
        out[ov] = {int(L): {"store_incons": float(sc[L]), "q_vacuity": float(qv[L]), "q_incons": float(qc[L]), "q_success": float(qs[L])} for L in sc.index}
        ax[3].plot(range(len(sc)), sc.values, ls, color="#009E73", marker="o", ms=2.5, label=f"store incons. ({ov})")
        ax[3].plot(range(len(qv)), qv.values, ls, color="#D55E00", marker="s", ms=2.5, label=f"vacuity ({ov})")
    SUM["sweep_limit"] = out
    ax[3].set_xticks(range(7)); ax[3].set_xticklabels(["0.5", "1", "1.5", "2", "3", "4", "20"])
    ax[3].set_xlabel("Letta core limit (k chars)"); ax[3].set_ylabel("violations (%)"); ax[3].legend(frameon=False, fontsize=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=0.8, handlelength=1.6)
    for a, lab in zip(ax, "abcd"):
        a.set_ylim(bottom=-2)
        a.text(-0.2, -0.3, "(" + lab + ")", transform=a.transAxes, fontsize=7, ha="left", va="top")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(os.path.join(F, "sweeps.pdf")); plt.close(fig)


def emb_table():
    d = load("emb")
    lines = []; out = {}
    diag = json.load(open(os.path.join(R, "diagnostic.json"))) if os.path.exists(os.path.join(R, "diagnostic.json")) else {}
    SUM["diagnostic"] = diag
    sysl = ["AppendRAG", "Mem0-AUD", "Mem0-Add", "Letta(1.2k)", "A-Mem+links", "A-Mem+flag", "KernelWrite"]
    show = ["AppendRAG", "Mem0-AUD", "Letta(1.2k)", "A-Mem+links"]
    for en in ("tfidf", "bm25", "hybrid", "static"):
        row = [{"tfidf": "TF-IDF", "bm25": "BM25", "hybrid": "Hybrid", "static": "Static"}[en]]
        row.append(f"{diag[en]['all_facts_retrieved']:.1f}" if diag else "--")
        for s in sysl:
            q = d[(d.cfg == en) & (d.system == s) & (d.level == "query")]
            a, _ = rate(q.consistency); b, _ = rate(q.success)
            out[f"{en}|{s}"] = {"q_incons": a, "q_success": b, "q_vacuity": rate(q.vacuity)[0],
                                "s_incons": rate(d[(d.cfg == en) & (d.system == s) & (d.level == "store")].consistency)[0]}
            if s in show:
                row.append(f"{fmt(a)}/{fmt(b)}")
        row.append(fmt(out[f"{en}|Mem0-AUD"]["s_incons"]))
        lines.append(" & ".join(row) + r" \\")
    fc = d[(d.system == "FullContext") & (d.level == "query")]
    SUM["emb_fullcontext_any"] = float(fc[POST].fillna(0).values.sum())
    SUM["emb"] = out
    open(os.path.join(T, "t_emb.tab"), "w").write("\n".join(lines) + "\n")


def noise_table():
    d = load("noise")
    lines = []; out = {}
    sysl = ["FullContext", "Mem0-AUD", "Mem0-Add", "Letta(1.2k)", "A-Mem+links", "KernelWrite"]
    for eps in sorted(d.cfg.unique()):
        row = [f"{float(eps):.2f}"]
        for s in sysl:
            q = d[(d.cfg == eps) & (d.system == s) & (d.level == "query")]
            a = 100 * q.consistency.mean(); b = 100 * q.success.mean()
            anyv = 100 * q[POST].fillna(0).max(axis=1).mean()
            out[f"{eps}|{s}"] = {"q_incons": a, "q_success": b, "q_any": anyv}
            row.append(f"{fmt(b)}/{fmt(a)}")
        lines.append(" & ".join(row) + r" \\")
    SUM["noise"] = out
    open(os.path.join(T, "t_noise.tab"), "w").write("\n".join(lines) + "\n")


def stream_fig():
    d = pd.read_csv(os.path.join(R, "stream.csv"))
    d["any_incons"] = (d.incons_entities > 0).astype(float)
    d["recall"] = d.agree / d.ref_atoms
    g = d.groupby(["system", "step"]).agg(inc=("any_incons", "mean"), ent=("incons_entities", "mean"), rec=("recall", "mean"),
                                           stale=("stale", "mean"), st=("store_incons", "mean"), n=("n_store", "mean")).reset_index()
    SUM["stream"] = {f"{r.system}|{r.step}": {"any_incons": 100 * r.inc, "incons_entities": r.ent, "recall": 100 * r.rec, "stale": r.stale,
                                               "store_incons": 100 * r.st, "n": r.n} for r in g.itertuples() if r.step in (5, 20, 40, 60)}
    SUM["stream_seeds"] = int(d.seed.nunique())
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.65))
    hs = []
    for s in ["FullContext", "AppendRAG", "Mem0-AUD", "Mem0-Add", "Letta(1.2k)", "A-Mem+links", "A-Mem+flag", "KernelWrite"]:
        x = g[g.system == s]
        ls = "--" if s in ("A-Mem+flag", "Mem0-Add") else "-"
        h, = ax[0].plot(x.step, x.ent, ls, color=COL[s], lw=1, label=s)
        ax[1].plot(x.step, 100 * x.rec, ls, color=COL[s], lw=1)
        hs.append(h)
    ax[0].set_xlabel("inputs"); ax[0].set_ylabel("inconsistent persons", fontsize=7)
    ax[1].set_xlabel("inputs"); ax[1].set_ylabel("agreement (%)", fontsize=7)
    fig.legend(handles=hs, frameon=False, fontsize=5.5, ncol=4, loc="upper center", columnspacing=0.8, handlelength=1.5)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.82))
    fig.savefig(os.path.join(F, "stream.pdf")); plt.close(fig)


def scale():
    p = os.path.join(R, "scale.csv")
    if not os.path.exists(p):
        return
    d = load("scale")
    out = {}
    for s in d.system.unique():
        q = d[(d.system == s) & (d.level == "query")]; st = d[(d.system == s) & (d.level == "store")]
        out[s] = {"q_incons": 100 * q.consistency.mean(), "q_success": 100 * q.success.mean(), "q_vacuity": rate(q.vacuity)[0],
                  "s_incons": 100 * st.consistency.mean(), "n_store": float(q.n_store.mean()), "n": int(len(q)),
                  "q_any": 100 * q[POST].fillna(0).max(axis=1).mean()}
    SUM["scale"] = out


if __name__ == "__main__":
    for fn in (main_tables, sweeps, emb_table, noise_table, stream_fig, scale):
        try:
            fn()
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)
    json.dump(SUM, open(os.path.join(R, "summary.json"), "w"), indent=1, default=float)
    print("summary written")
