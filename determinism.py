"""Fixes Python's string-hash seed for every entry point.

The case generator breaks ties between input classes by the iteration order of a set of class names
(world.py, gen_cases), which depends on PYTHONHASHSEED. Without a fixed seed the generated cases differ
from run to run and between worker processes started by different commands. Importing this module
re-executes the current script with PYTHONHASHSEED=0 if it is not already set to 0. Results are
therefore reproducible for a given Python version (the string hash differs between some versions,
so the interpreter version is recorded in every provenance record)."""
import os, sys

HASH_SEED = "0"
if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
    os.environ["PYTHONHASHSEED"] = HASH_SEED
    os.execv(sys.executable, [sys.executable] + sys.argv)
