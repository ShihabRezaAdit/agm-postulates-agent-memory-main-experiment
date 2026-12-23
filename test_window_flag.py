"""Test of the write-window flags of run_suite.py (kernel coverage and 'some kernel lies entirely outside the write
window').  Run: python test_window_flag.py   (prints ALL PASS or exits with an error)

1. Unit cases of run_suite.window_flags, including a kernel that lies only partly outside the window (covered is
   False, outside is False: it must not count toward the lower bound).
2. The flag can fail: a planted wrong definition ("not covered" used as "outside") is caught by case 1.
3. Generated cases (seeds 3000-3001, not used by any experiment) through eval_case:
   - KernelWrite never has a kernel outside its window (its window holds every note about the person);
   - for every system that records a write window, a kernel outside the window implies that success or consistency
     fails at store level (the bounded-window statement), and implies "not covered";
   - systems without a write window report None for both flags.
"""
import determinism  # noqa: F401  (fixes PYTHONHASHSEED; see determinism.py)
import sys

import run_suite as RS
from retrieval import make_emb, clear_cache
from systems import make_systems
from world import gen_cases

FAIL = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


# 1. unit cases: ids are note ids of the store's formula-bearing notes; kernels are index sets into that list
ids = [11, 12, 13, 14]
cases = [
    ("no kernel", [], [11], (True, False)),
    ("kernel inside", [frozenset({0, 1})], [11, 12], (True, False)),
    ("kernel partly outside", [frozenset({0, 1})], [11], (False, False)),
    ("kernel entirely outside", [frozenset({2})], [11, 12], (False, True)),
    ("two kernels, one inside, one outside", [frozenset({0}), frozenset({3})], [11], (False, True)),
    ("empty window", [frozenset({1})], [], (False, True)),
    ("empty kernel (input inconsistent with R)", [frozenset()], [11, 12, 13, 14], (True, True)),
]
for name, ks, w, want in cases:
    check(RS.window_flags(ks, ids, w) == want, f"window_flags: {name} -> {want}")


# 2. the unit cases catch a planted wrong definition
def wrong(full_k, ids_, window_ids):
    covered, _ = RS.window_flags(full_k, ids_, window_ids)
    return covered, (not covered) and bool(full_k)


caught = any(wrong(ks, ids, w) != want for _, ks, w, want in cases)
check(caught, "planted fault ('not covered' used as 'outside') is caught by the unit cases")

# 3. generated cases through eval_case
emb = make_emb("tfidf")
which = ["FullContext", "AppendRAG", "Mem0-AUD", "Mem0-AUD(del)", "Mem0-AUD+entity", "KernelWrite"]
n_rows = n_out = n_kw_out = n_bound_bad = n_out_covered = n_none_bad = 0
for seed in (3000, 3001):
    for case in gen_cases(seed, 1, n_ent=8, p_told=0.6, n_inert=20):
        clear_cache()
        systems = make_systems(emb, case["n_ent"], which=which)
        for r in RS.eval_case(case, systems):
            if r["level"] != "store":
                continue
            n_rows += 1
            out, cov = r["kernel_outside_window"], r["covered"]
            if r["system"] in ("FullContext", "AppendRAG"):
                n_none_bad += int(out is not None or cov is not None)
                continue
            if out:
                n_out += 1
                n_kw_out += int(r["system"] == "KernelWrite")
                n_bound_bad += int(not (r["success"] or r["consistency"]))
                n_out_covered += int(bool(cov))
check(n_rows > 0, f"eval_case produced {n_rows} store-level rows")
check(n_kw_out == 0, "KernelWrite never has a kernel outside its write window")
check(n_bound_bad == 0, f"a kernel outside the window always comes with a success or consistency failure ({n_out} such rows)")
check(n_out_covered == 0, "a kernel outside the window never coexists with full coverage")
check(n_none_bad == 0, "systems without a write window report None for both flags")
check("kernel_outside_window" in RS.FIELDS and RS.FIELDS[-1] == "kernel_outside_window",
      "the new column is the last field, so every earlier column keeps its position")

print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
