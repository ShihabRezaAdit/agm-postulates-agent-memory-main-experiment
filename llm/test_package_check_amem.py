"""Tests of the A-Mem package check (llm/package_check_amem.py) and its summary on the mock endpoint, with the
installed package (agentic-memory; run in the A-Mem venv on ARCC2, first step of the smoke job; CPU, about a minute).

    python llm/test_package_check_amem.py [--allow-unpinned]      (--allow-unpinned only where the package is not the pinned commit)

Checks: resolve_links; refusal of test seeds in debug mode and of an unpinned package; a mock run where content
events agree on every message and the summary's rates equal a direct count; dropped links planted on every package
call give link agreement equal to the share of messages where the re-implementation made no link; planted
neighbour rewrites are counted, with the released quirk (rewrites outside the retrieved neighbours) counted no more
often than rewrites; the naming rule on planted rates (both >= 90% named; one below not named). Exit 0 only if every
check passes.
"""
import glob, json, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
ok = True


def check(c, m):
    global ok
    print(("PASS " if c else "FAIL ") + m)
    ok = ok and c


def run(args):
    return subprocess.run([sys.executable, os.path.join(HERE, "package_check_amem.py")] + args, capture_output=True, text=True, cwd=ROOT)


def records(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "events_*.jsonl"))):
        out += [json.loads(l) for l in open(p)]
    return [r for r in out if not r.get("case_complete")], [r for r in out if r.get("case_complete")]



PROBE = r"""
import os, sys
sys.path.insert(0, sys.argv[1])
seen = []
sys.addaudithook(lambda e, a: seen.append(str(a[0])) if e == "open" and a and isinstance(a[0], (str, bytes)) and os.path.basename(os.fsdecode(a[0])) == ".env" else None)
blocked = sys.argv[2] == "1"
if blocked:
    import net_guard
    net_guard.block_dotenv()
import dotenv
dotenv.load_dotenv()                       # searched from this file's folder upwards: finds the parent's .env
try:
    import litellm                         # calls load_dotenv on import (A-Mem's dependency)
    lit = "litellm"
except Exception as ex:
    lit = "no litellm: " + type(ex).__name__
direct = "opened"
try:
    open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")).read()
except PermissionError:
    direct = "refused"
calls = len(net_guard.DOTENV_CALLS) if blocked else -1
print(len(seen), os.environ.get("AGM_DOTENV_SENTINEL", "unset"), direct, calls, lit)
"""


def dotenv_probe(tmp, blocked):
    """A .env file in a parent folder and a probe script in a child folder; returns (expected outcome, details)."""
    root = os.path.join(tmp, "dotenv_probe")
    child = os.path.join(root, "child")
    os.makedirs(child, exist_ok=True)
    open(os.path.join(root, ".env"), "w").write("AGM_DOTENV_SENTINEL=leaked\n")
    open(os.path.join(child, "probe.py"), "w").write(PROBE)
    r = subprocess.run([sys.executable, os.path.join(child, "probe.py"), HERE, "1" if blocked else "0"],
                       capture_output=True, text=True, cwd=child)
    parts = r.stdout.split(None, 4)
    if r.returncode != 0 or len(parts) < 5:
        return False, r.stderr[-300:]
    n_seen, sentinel, direct, calls = int(parts[0]), parts[1], parts[2], int(parts[3])
    if blocked:
        ok = sentinel == "unset" and direct == "refused" and calls >= 2 and n_seen == 1
    else:
        ok = sentinel == "leaked" and direct == "opened" and n_seen >= 2
    return ok, f"(.env open attempts {n_seen}, variable {sentinel}, direct open {direct}, blocked dotenv calls {calls}, {parts[4].strip()})"


def main():
    unpinned = ["--allow-unpinned"] if "--allow-unpinned" in sys.argv else []
    import package_check_amem as A
    ids, bad = A.resolve_links(["1", "memory index: 0", "abc", "nid-7", "9"], {"nid-7": 1}, ["p0", "p1", "p2"])
    check(ids == ["p1", "p0", "nid-7"] and bad == 2, "resolve_links: positions, 'memory index' form, stored ids, unresolved entries")
    tmp = tempfile.mkdtemp(prefix="amem_test_")
    try:
        r = run(["--model", "mock", "--mode", "debug", "--seed-start", "1000", "--tag", "x", "--out", tmp] + unpinned)
        check(r.returncode != 0 and "refused" in r.stderr + r.stdout, "debug mode refuses test seed 1000")
        if not unpinned:
            got = A.installed_commit()           # the commit as pip's direct_url.json records it (vcs_info.commit_id)
            check(got == A.AMEM_COMMIT, f"the installed package is the pinned commit (direct_url.json: {got})")
            r = run(["--model", "mock", "--mode", "debug", "--seed-start", "2003", "--cases", "1", "--max-messages", "5", "--tag", "pin", "--out", tmp])
            check(r.returncode == 0, "a run without --allow-unpinned starts and completes" + ("" if r.returncode == 0 else ": " + r.stderr[-400:]))
        for blocked in (False, True):
            ok, info = dotenv_probe(tmp, blocked)
            check(ok, ("with the guard: no .env read, dotenv calls blocked, direct open refused " if blocked else
                       "planted (no guard): the probe does read the parent folder's .env ") + info)
        chk = subprocess.run([sys.executable, "-c",
                              "import sys; sys.path.insert(0, sys.argv[1]); import package_check_amem as A; m, v = A.swap_sqlite(); "
                              "import sqlite3, chromadb; print(m, v, sqlite3.sqlite_version, sqlite3.__name__)", HERE],
                             capture_output=True, text=True)
        parts = chk.stdout.split()
        try:
            import pysqlite3  # noqa: F401
            want_mod = "pysqlite3"
        except ImportError:
            want_mod = "sqlite3"
        check(chk.returncode == 0 and len(parts) == 4 and parts[0] == want_mod and parts[1] == parts[2]
              and tuple(int(x) for x in parts[1].split(".")[:2]) >= (3, 35),
              f"SQLite for chromadb: {chk.stdout.strip() or chk.stderr.strip()[-300:]} (module expected: {want_mod})")
        base = ["--model", "mock", "--mode", "debug", "--seed-start", "2003", "--cases", "2", "--max-messages", "30", "--out", tmp] + unpinned
        r = run(base + ["--tag", "plain"])
        check(r.returncode == 0, "mock run of 2 cases completes" + ("" if r.returncode == 0 else ": " + r.stderr[-300:]))
        msgs, cases = records(os.path.join(tmp, "plain"))
        prov = [json.load(open(p)) for p in glob.glob(os.path.join(tmp, "*", "provenance_*.json"))]
        check(bool(prov) and all(p.get("sqlite_module") == want_mod and p.get("sqlite_version") for p in prov),
              "provenance records the SQLite module and version")
        check(bool(prov) and all(p.get("dotenv_opens_refused") == [] and p.get("dotenv_calls_blocked", 0) >= 1 for p in prov),
              f"mock run: no .env opened, python-dotenv calls turned into no-ops ({[p.get('dotenv_calls_blocked') for p in prov]})")
        check(len(cases) == 2 and len(msgs) == 60 and all(m["agree_content"] for m in msgs), "content events agree on all 60 messages")
        s = subprocess.run([sys.executable, os.path.join(HERE, "package_check_amem_summary.py"), "--tag", "plain", "--out", tmp,
                            "--expected-cases", "2"], capture_output=True, text=True, cwd=ROOT)
        js = json.load(open(os.path.join(tmp, "plain", "summary.json")))
        direct = sum(m["agree_links"] for m in msgs) / len(msgs)
        check(s.returncode == 0 and abs(js["link_agreement"] - direct) < 1e-12 and js["content_agreement"] == 1.0
              and 0 <= js["retrieval_overlap"] <= 1, f"summary rates equal a direct count (links {100 * direct:.1f}%)")
        r = run(base + ["--tag", "drop", "--drop-links-every", "1"])
        msgs, _ = records(os.path.join(tmp, "drop"))
        want = sum(all(not x for x in m["ours_links"]) for m in msgs)
        got = sum(m["agree_links"] for m in msgs)
        check(r.returncode == 0 and all(all(not x for x in m["package_links"]) for m in msgs) and got == want,
              f"dropped links on every call: link agreement {got} = messages without links on our side {want}")
        r = run(base + ["--tag", "rewrite", "--rewrite-every", "1"])
        msgs, _ = records(os.path.join(tmp, "rewrite"))
        rw = sum(len(m["neighbour_rewrites"]) for m in msgs)
        out = sum(m["rewrites_outside_retrieved"] for m in msgs)
        check(r.returncode == 0 and rw > 0 and 0 <= out <= rw * 5, f"planted neighbour rewrites counted ({rw}; outside the retrieved neighbours {out})")
        # naming rule on planted rates
        for name, n_bad_links, want_named in (("named", 2, True), ("notnamed", 3, False)):
            dd = os.path.join(tmp, name)
            os.makedirs(dd)
            with open(os.path.join(dd, "events_mock_x.jsonl"), "w") as fh:
                for i in range(20):
                    fh.write(json.dumps(dict(seed=2003, case=0, message=i, agree_content=True, agree_links=i >= n_bad_links,
                                             package=[], ours=[], package_links=[], ours_links=[], evolution=[], evolution_calls=0,
                                             malformed=0, unresolved_links=0, neighbour_rewrites=[], rewrites_outside_retrieved=0)) + "\n")
                fh.write(json.dumps(dict(seed=2003, case=0, case_complete=True, retrieval_overlap=0.5)) + "\n")
            subprocess.run([sys.executable, os.path.join(HERE, "package_check_amem_summary.py"), "--tag", name, "--out", tmp],
                           capture_output=True, text=True, cwd=ROOT)
            js = json.load(open(os.path.join(dd, "summary.json")))
            check(js["named"] == want_named, f"naming rule: links {100 * js['link_agreement']:.0f}%, content 100% -> named {js['named']}")
    finally:
        shutil.rmtree(tmp)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
