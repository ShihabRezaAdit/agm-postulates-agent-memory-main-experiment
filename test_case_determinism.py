"""Test: the generated case set does not depend on Python's string-hash seed.

Generates cases in child processes under PYTHONHASHSEED = 1, 2 and 12345 (the child imports world.py directly,
without determinism.py, so the hash seed really differs) and compares a SHA-256 digest of every case field.
Usage: python3 test_case_determinism.py [--code-dir DIR]   (DIR defaults to this folder; pointing it at a copy of
an older world.py shows that the test can fail). Exit 1 if the digests differ."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHILD = r'''
import hashlib, sys
sys.path.insert(0, sys.argv[1])
from world import gen_cases
h = hashlib.sha256()
n = 0
for seed, per in ((0, 12), (19, 12), (100, 8), (200, 2), (1000, 6), (1004, 6), (2000, 1)):
    kw = dict(n_ent=60, p_told=0.6, n_inert=6) if seed == 200 else dict(n_ent=8, p_told=0.6, n_inert=20)
    for c in gen_cases(seed, per, **kw):
        n += 1
        parts = [c["id"], c["seed"], c["cls"], c["entity"], c["ext_kind"], c["phi"].key(), c["psi"].key(), c["chi"].key(),
                 [(m.text, m.t, m.entity) for m in c["hist"]],
                 [(m.text, m.t) for m in (c["msg_phi"], c["msg_psi"], c["msg_conj"], c["msg_conj_r"])]]
        h.update(repr(parts).encode())
print(n, h.hexdigest())
'''


def digest(code_dir, hash_seed):
    env = dict(os.environ, PYTHONHASHSEED=str(hash_seed))
    out = subprocess.check_output([sys.executable, "-c", CHILD, code_dir], env=env, cwd=code_dir)
    return out.decode().strip()


def main():
    code_dir = HERE
    if "--code-dir" in sys.argv:
        code_dir = os.path.abspath(sys.argv[sys.argv.index("--code-dir") + 1])
    res = {s: digest(code_dir, s) for s in (1, 2, 12345)}
    for s, d in res.items():
        print(f"PYTHONHASHSEED={s}: cases and digest {d}")
    if len(set(res.values())) == 1:
        print("PASS: identical case set under every hash seed")
        return 0
    print("FAIL: the case set depends on the hash seed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
