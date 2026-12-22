# Changes from the starting code

The starting code is the `code/` folder of the advisor's starting package; that folder is not modified.
All changes below were made in this repository.

## 21 December 2026
- Moved out (not part of this repository): `build_main.py`, `sections.py`, `main_template.txt` (paper text
  generation), kept in the project's `previous/2026-12-21_experiment_code_not_in_repo/`.
- `paths.py` (new): one place for output folders. Results go to `results_repro/` (or `$AGM_RESULTS`), never to
  the starting code's `results/`; number of worker processes from `$AGM_WORKERS` (default 2); existing result
  files are moved aside (`.bak-<time>`), never overwritten.
- `determinism.py` (new), imported by every entry point: re-executes the script with `PYTHONHASHSEED=0`.
  Reason: `world.gen_cases` breaks ties between input classes by the iteration order of a set of class names,
  which depends on the string-hash seed, so without a fixed seed the generated cases changed from run to run
  (checked: different hash seeds gave different retrieval diagnostics). The generator itself is unchanged.
- `run_suite.py`: output path from `paths.py`; worker count from `$AGM_WORKERS`; option `--part=i/N` runs every
  N-th job (rows identical to a single run because every job is seeded) so that a long experiment can run in
  pieces; `stream` honours `--part` too.
- `merge_parts.py` (new): joins part files into one CSV, refusing missing parts, mixed splits or an existing output.
- `analyze.py`, `diagnostic.py`: output paths from `paths.py`.
- `run_all.sh`: no longer builds the paper; writes to `results_repro/`.
- `compare_summaries.py` (new): field-by-field comparison of two `summary.json` files.
- `llm/llm_backend.py`: model table replaced by Qwen/Qwen3-8B, meta-llama/Llama-3.1-8B-Instruct,
  mistralai/Mistral-7B-Instruct-v0.3, microsoft/Phi-4-mini-instruct and optional Qwen/Qwen3-14B, each at a pinned
  revision; Qwen3 chat template with `enable_thinking=False` and any thinking block stripped from outputs; encoders
  at pinned revisions; greedy decoding with explicit sampling parameters unset; per-call timing (seconds, prompt and
  generated tokens, call kind); answer and decision counters for unparsed and malformed rates; new system
  `KernelWrite (model decides the writes)` (entity-index window, Mem0-style decision prompt and parser);
  the existing exact-write KernelWrite labelled as the upper bound; system table `SYSTEMS` with the
  encoder-use flag; prompt hash.
- `llm/run_llm.py` (rewritten): debug and test modes (debug refuses seeds below 2000 and the test seeds
  1000-1004; test mode allows only 1000-1004, and 1000-1001 for Qwen3-14B); output tag; one file per
  (model, encoder label, seed); encoder-independent systems written under the label `none` and reused for every
  encoder; resume by skipping (system, case) rows already written, never overwriting; per-call timing file;
  provenance record per invocation (model ID and revision, encoder and revision, package versions, git commit,
  prompt and code hashes, seeds, host, Slurm job ID, GPU, start and end time).
- `llm/table6.py` (new, replaces the missing `fill_table.py`): the real-model table with the fixed reporting rules.
- `slurm/trial_qwen3_8b.slurm` (new): timed trial run on ARCC2.
- `requirements-cpu.txt`, `requirements-gpu.txt`, `.gitignore`, `README.md`, this file.
