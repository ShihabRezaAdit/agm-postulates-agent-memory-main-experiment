"""Tests of the mem0ai package check with the mock model, offline (debugging seed 2003).

    python llm/test_package_check.py [--out /tmp/pkgcheck_tests]

The output folder must allow file deletion (SQLite journals of the package's stores); a folder outside a synced or
connected drive is safest. Checks:
 1. offline settings: the package's telemetry is off after import, and the network guard refuses a connection to an
    outside host (and records it) while allowing 127.0.0.1;
 2. two full cases through the released package and the Mem0-style store with the same mock model and encoder:
    every message compared, both sides produce DELETE and ADD events, no outside connection attempted;
 3. a planted disagreement (the mock turns the package's ADD events into NONE at every 7th update call) lowers the
    agreement and is classified as "ADD only in the re-implementation";
 4. resubmission skips complete cases; sharding splits the cases without overlap;
 5. the summary applies the 90% naming rule.
Exit 0 only if every check passes.
"""
import argparse, glob, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")


def run(args):
    return subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED="0"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/pkgcheck_tests")
    a = ap.parse_args()
    ok = True

    def check(c, m):
        nonlocal ok
        print(("PASS " if c else "FAIL ") + m); ok = ok and c

    stamp = time.strftime("%Y%m%dT%H%M%S")
    u = run(["-c", "import sys; sys.path.insert(0, 'llm'); import package_check_mem0 as P; o = {}; "
             "print(P.events_from_diff({}, {'a': ('x', 1), 'b': ('y', 1)}, o, 0), P.events_from_diff({'a': ('x', 1), 'b': ('y', 1)}, "
             "{'a': ('x2', 2), 'c': ('z', 3)}, o, 5))"])
    check(u.stdout.strip() == "[('ADD', 0), ('ADD', 0)] [('ADD', 5), ('DELETE', 0), ('UPDATE', 0)]",
          f"event extraction from store snapshots (ADD, UPDATE, DELETE with the creating message): {u.stdout.strip()}")
    probe = run(["-c", """
import os, sys, socket
sys.path.insert(0, 'llm')
os.environ['MEM0_TELEMETRY'] = 'False'; os.environ['MEM0_DIR'] = '%s/mem0_home_probe'
import net_guard; net_guard.install()
import mem0.memory.telemetry as t
blocked = []
for host in ('us.i.posthog.com', '8.8.8.8', 'api.openai.com'):
    try:
        socket.create_connection((host, 443), timeout=2)
    except ConnectionRefusedError as e:
        blocked.append(host)
s = socket.socket(); 
try:
    s.connect(('127.0.0.1', 9)); local = 'connected'
except ConnectionRefusedError as e:
    local = 'guard' if 'guard' in str(e) else 'refused by the system'
except OSError:
    local = 'other'
print(t.MEM0_TELEMETRY, t.client_telemetry.posthog.disabled, ','.join(blocked), len(net_guard.BLOCKED), local)
""" % a.out])
    out = probe.stdout.split()
    check(probe.returncode == 0 and out[:2] == ["False", "True"], f"package telemetry off after import (MEM0_TELEMETRY, posthog.disabled): {out[:2]}")
    check(len(out) >= 5 and out[2] == "us.i.posthog.com,8.8.8.8,api.openai.com" and out[3] == "3" and out[4] != "guard",
          f"guard refuses outside hosts and records them, lets 127.0.0.1 through: {out[2:]}")

    base = ["llm/package_check_mem0.py", "--model", "mock", "--seed-start", "2003", "--out", a.out]
    t1 = f"pkgtest_{stamp}_full"
    r = run(base + ["--cases", "2", "--tag", t1])
    import re as _re
    thr = [int(x) for x in _re.findall(r"threads (\d+)", r.stdout)]
    rss = [int(x) for x in _re.findall(r"; RSS (\d+) MB", r.stdout)]
    # threads: growth over the first memory line (printed after the model is loaded and 50 messages are done; torch
    # alone runs about 30 threads on a GPU node), at most +10; RSS: growth from case 1 to case 2 under 20 MB
    check(len(rss) == 2 and len(thr) >= 2 and max(thr) - thr[0] <= 10 and rss[1] - rss[0] < 20,
          f"host memory line per case; threads stay within +10 of the first line ({thr}) and RSS does not grow by case ({rss} MB)")
    print("   ", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-400:])
    s = run(["llm/package_check_summary.py", "--tag", t1, "--out", a.out, "--expected-cases", "2"])
    summ = json.load(open(os.path.join(a.out, t1, "summary.json")))
    prov = [json.load(open(p)) for p in glob.glob(os.path.join(a.out, t1, "provenance_*.json"))][0]
    check(r.returncode == 0 and summ["complete_cases"] == 2 and summ["messages"] == prov["messages"] > 300,
          f"two full cases, {summ['messages']} messages compared")
    check(summ["events_reimplementation"].get("DELETE", 0) > 0 and summ["events_package"].get("DELETE", 0) > 0,
          f"both sides delete as well as add: re-implementation {summ['events_reimplementation']}, package {summ['events_package']}")
    check(prov["network_attempts_blocked"] == 0 and prov["mem0ai_version"] == "1.0.0", "mem0ai 1.0.0; no outside connection attempted")
    check(prov.get("dotenv_opens_refused") == [] and "dotenv_calls_blocked" in prov,
          f"no .env file opened; python-dotenv calls turned into no-ops: {prov.get('dotenv_calls_blocked')}")
    print(f"    mock agreement: {summ['agreeing']}/{summ['messages']} = {100 * summ['agreement']:.1f}%; types: {summ['disagreement_types']}")
    check(summ["name_in_paper"] == ("Mem0" if summ["agreement"] >= 0.9 else "Mem0-style"), "naming rule applied")
    check(summ["facts_match_messages"] == summ["messages"] and summ["agreement_when_facts_match"] == summ["agreement"]
          and summ["malformed_replies"] == {"reimplementation": 0, "package": 0},
          f"package's extracted facts logged and compared (match in {summ['facts_match_messages']} of {summ['messages']} on the mock); no malformed replies")
    ev = [json.loads(l) for p in glob.glob(os.path.join(a.out, t1, "events_*.jsonl")) for l in open(p)]
    check(all("package_facts" in r and "ours_malformed" in r for r in ev if "message" in r), "every message record carries the package's facts and malformed counts")

    t2 = f"pkgtest_{stamp}_planted"
    r = run(base + ["--cases", "1", "--flip-every", "7", "--tag", t2])
    run(["llm/package_check_summary.py", "--tag", t2, "--out", a.out])
    s2 = json.load(open(os.path.join(a.out, t2, "summary.json")))
    check(s2["agreeing"] < s2["messages"] and any("ADD only in the re-implementation" in k for k in s2["disagreement_types"]),
          f"planted disagreement found: {s2['agreeing']}/{s2['messages']}, types {s2['disagreement_types']}")

    t4 = f"pkgtest_{stamp}_malformed"
    run(base + ["--cases", "1", "--max-messages", "60", "--malformed-every", "5", "--tag", t4])
    run(["llm/package_check_summary.py", "--tag", t4, "--out", a.out])
    s4 = json.load(open(os.path.join(a.out, t4, "summary.json")))
    check(s4["malformed_replies"]["package"] == 12 and s4["malformed_replies"]["reimplementation"] == 0 and s4["agreeing"] < s4["messages"],
          f"planted malformed package replies counted per side: {s4['malformed_replies']}, agreement {s4['agreeing']}/{s4['messages']}")
    r = run(base + ["--cases", "2", "--tag", t1])
    check(r.returncode == 0 and r.stdout.count("already complete, skipped") == 2, "resubmission skips the two complete cases")
    t3 = f"pkgtest_{stamp}_shards"
    for k in (0, 1):
        run(base + ["--cases", "2", "--max-messages", "20", "--shard", f"{k}/2", "--tag", t3])
    keys = [tuple(json.load(open(p))["case_keys"][0]) for p in sorted(glob.glob(os.path.join(a.out, t3, "provenance_*.json")))]
    check(sorted(keys) == [(2003, 0), (2003, 1)], f"two shards, one case each, no overlap: {keys}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
