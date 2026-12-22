# AGM postulate audit of agent memory layers: experiment code

Private working repository. Exact postulate checks for the update paths of agent memory layers
(Mem0-style, A-Mem-style and Letta-style re-implementations, the full-context reference agent and KernelWrite),
with an exact reasoner or an open language model as backend.

## Layout
- `logic.py` vocabulary, background theory, model table, exact kernels, recency reader
- `world.py` synthetic worlds, histories and input classes
- `retrieval.py` TF-IDF, BM25, static-vector and hybrid retrievers
- `systems.py` re-implemented update paths with the exact reasoner
- `postulates.py` postulate checks
- `run_suite.py`, `merge_parts.py`, `diagnostic.py`, `analyze.py`, `run_all.sh` exact-reasoner experiments (CPU)
- `test_logic.py` independent checks against a SAT encoding (PySAT)
- `compare_summaries.py` field-by-field comparison of two result summaries
- `paths.py`, `determinism.py` output folders; fixed string-hash seed
- `llm/llm_backend.py`, `llm/run_llm.py`, `llm/table6.py` real-model runs and their table
- `slurm/` job scripts for the cluster

## Exact-reasoner suite (CPU)
    python3 -m venv venv169 && source venv169/bin/activate && pip install -r requirements-cpu.txt
    python3 test_logic.py
    bash run_all.sh                      # or one experiment at a time: python3 run_suite.py main --part=0/2
Outputs go to `results_repro/` (or `$AGM_RESULTS`). Every entry point fixes `PYTHONHASHSEED=0` itself, so a
given Python version reproduces the same cases.

## Real-model runs (GPU)
    pip install -r requirements-gpu.txt
    python llm/run_llm.py --model mock --embedder hybrid --seed-start 2000 --seeds 1 --per-class 1 --tag test   # plumbing test
    python llm/table6.py --tag test
Debug mode (default) runs only on seeds 2000 and above; test mode only on seeds 1000-1004 (1000-1001 for
Qwen3-14B). The Hugging Face token is read from the `HF_TOKEN` environment variable and never written anywhere.

Changes from the starting code are listed in `CHANGELOG.md`.
