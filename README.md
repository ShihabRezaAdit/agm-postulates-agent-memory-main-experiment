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
- `llm/llm_backend.py`, `llm/run_llm.py`, `llm/table6.py` real-model runs and their table (with the H6 equivalence test)
- `llm/merge_shards.py` joins the shards of a parallel run and checks completeness; `llm/test_sharding.py` and
  `llm/test_h6.py` test sharding and the equivalence test with the mock model or planted data;
  `llm/test_array.py` tests the job-array logic; `llm/task_timing.py` records measured seconds per call per task
- `slurm/` job scripts: `common_env.sh` (environment), `launch_parallel.sh` (shards of one job or one array task),
  `trial_qwen3_8b.slurm`, `array_qwen3_8b_minilm.slurm`, `array_llama31_8b_minilm.slurm`

## Exact-reasoner suite (CPU)
    python3 -m venv venv169 && source venv169/bin/activate && pip install -r requirements-cpu.txt
    python3 test_logic.py
    bash run_all.sh                      # or one experiment at a time: python3 run_suite.py main --part=0/2
Outputs go to `results_repro/` (or `$AGM_RESULTS`). Every entry point fixes `PYTHONHASHSEED=0` itself, so a
given Python version reproduces the same cases.
Each exact-reasoner CSV has a `covered` column (every kernel inside the write window) and a `kernel_outside_window`
column (some kernel entirely outside it, the quantity of the bounded-window statement); `test_window_flag.py` tests
both, and `compare_result_folders.py <old> <new>` compares two result folders row by row.

## Real-model runs (GPU)
    pip install -r requirements-gpu.txt
    python llm/run_llm.py --model mock --embedder hybrid --seed-start 2000 --seeds 1 --per-class 1 --tag test   # plumbing test
    python llm/table6.py --tag test
Debug mode (default) runs only on seeds 2000 and above; test mode only on seeds 1000-1004 (1000-1001 for
Qwen3-14B). The Hugging Face token is read from the `HF_TOKEN` environment variable or, in job scripts, from
`~/.hf_token` when the variable is unset; it is never printed or written anywhere.

Parallel runs: a job script sets G and P; `slurm/launch_parallel.sh` starts G x P processes, each on a disjoint
shard of the cases (`--shard i/N`), then `llm/merge_shards.py` joins the shards. Resubmitting a job resumes it.
    python llm/test_sharding.py          # mock model, seeds 2000-2002: sharded run must equal a single run
    python llm/test_h6.py                # planted data: one case for each H6 label
    python llm/test_array.py             # mock model: array tasks, early merge refused, resume, merge = single run

Diagnosis of parse failures (debugging seeds only): `--save-raw` writes every call's prompt, raw output and parse
result to `results_llm/<tag>/raw/`; `python llm/raw_summary.py --tag <tag>` prints parse rates and failure types;
`python llm/check_chat_template.py --model qwen3-8b` checks the chat template (thinking off) from the tokenizer alone;
`sbatch slurm/diag_raw_qwen3_8b.slurm` runs two debugging cases on one H200 with raw outputs.

Reading answers: questions and yes/no probes are answered by option scoring (the allowed option with the highest
summed log-probability after the prompt; the length-normalised winner is stored as a robustness reading).
`--read-mode generate` reads by generation with a strict whole-answer parse (robustness check,
`slurm/robust_generation_qwen3_8b.slurm`). Tests: `python llm/test_reading.py` (mock model) and
`python llm/test_option_scoring.py` (needs torch and transformers; CPU, seconds).

### How the answer-level flags are computed (rows_*.csv)

- Persons asked: the focal person of the input and one control person (the next person index). For each, all seven
  attribute questions (options: the four values, or two for shift, and "unknown") and, for each literal of the
  input, one probe "Is this statement true: <the positive template of that atom>" (yes / no / unknown): 15 calls
  before the input and 15 after it, 30 per case and system.
- Belief set per person: the conjunction of the answered literals (a value answer adds attribute = value; "yes" adds
  the probed atom, "no" its negation; "unknown" adds nothing), closed under the background rules (logic.Belief).
  No answer is compared with an expected answer: every flag is a property of the answers' belief sets.
- The columns success, consistency, inclusion, vacuity, relevance are VIOLATION flags (postulates.check_basic):
  True means the postulate failed. consistency True: the answers after the input contradict each other under the
  rules for one of the two persons. success True: the answers after the input are consistent but do not entail
  the input; when they are inconsistent, success is written False (an inconsistent set entails everything), so
  success is informative only in consistent cases. inclusion True: the answers after the input hold something
  that is not in (answers before) + input. vacuity (empty when the input contradicts the answers before): True
  when the answers after the input lose something of (answers before) + input. relevance (non-interference) True:
  the control person's beliefs changed.
- table6 "Consistency viol. %" is the share of cases with consistency True; "added" rates subtract the full-context
  agent's rate case by case.
- Reader diagnosis: llm/diag_reader.py logs every question and probe with each reading's answer and the exact
  reasoner's answer; llm/analyze_diag_reader.py reports accuracy and rebuilds the flags (job
  slurm/diag_reader_qwen3_8b.slurm). Read mode "letter" (lettered options, answer = most probable letter token) is
  prepared for comparison; the main reading stays "score".
- Second reader diagnosis (six variants, selection rule): llm/diag_reader_variants.py, llm/analyze_reader_variants.py,
  slurm/diag_reader_variants.slurm. Submit every job with GIT_COMMIT (and GIT_DIRTY) exported from the login node.
- Saved read contexts and rereading: run_llm.py --save-contexts (SAVE_CONTEXTS=1 in launch_parallel.sh; on in the
  main-run arrays); llm/reread.py read / rows rebuilds the rows with any reader variant; llm/analyze_reread.py selects
  the reader under the admissibility conditions (slurm/reread_diag_variants.slurm for the diagnosis contexts).

## Job arrays (real-model runs on ARCC2)
One array task = one H200 with P processes (default 2), each on its own shard; TASKS tasks cover all
TASKS x P shards; task t runs shards t, t+TASKS, ... Tasks never merge. Every main run of a model runs entirely on
gpu-h200. The two main-run scripts are filled from the trial timings (TASKS=4, P=2, --array=0-3, --time=2-08:00:00;
formula and values in their headers, from `python llm/plan_array.py`), save every read context, and refuse to start
without GIT_COMMIT. Each task writes a timing record
(`results_llm/<tag>/timing/*.json`: seconds per call by kind, wall time, calls per wall second) so that tasks with
different P can be compared.
    python llm/plan_array.py --rows results_llm/<trial tag> --rows results_llm/<Mem0 trial tag> --tasks 4 --p 2
    sbatch --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/array_qwen3_8b_minilm.slurm
    sbatch --array=2 --export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l) slurm/array_qwen3_8b_minilm.slurm   # resume one task
    sacct -X -j <array job ID> --format=JobID,State,Elapsed        # all tasks COMPLETED before the merge
Should and nice tiers (same submission form): slurm/array_mistral7b_minilm.slurm and slurm/array_phi4mini_minilm.slurm
(after slurm/smoke_should_models.slurm), slurm/array_qwen3_8b_bge.slurm and slurm/array_llama31_8b_bge.slurm (merge with
--embedder bge-small --systems AppendRAG,Mem0-style), slurm/array_qwen3_14b_minilm.slurm (merge with --seeds 2). After the
reader is frozen: slurm/reread_main.slurm per model (MODEL, VARIANT), then reread.py rows and table6 (header of the script).
Environment lock: requirements-gpu.lock.txt (written on ARCC2, copied to the laptop by scp and committed).
    module load python/3.11.11 && source /N/lustre/project/proj-606/rezamb/venv169/bin/activate
    python llm/merge_shards.py --tag main --model qwen3-8b --embedder minilm --seed-start 1000 --seeds 5
    python llm/table6.py --tag main                                # after both models are merged
The merge is a command run on the login node (a few seconds, no GPU), not a dependent job.
Trial health check: `python llm/trial_check.py --tag <tag> --expected-cases 7 [--systems ...]` (end of the trial job):
fails only on unparsed answers under option scoring, KernelWrite (model decides the writes) malformed decisions above
5%, or missing rows; malformed decisions of the other systems are reported. No run is excluded in `llm/table6.py`.

Changes from the starting code are listed in `CHANGELOG.md`.

## Check against the released mem0ai package
    python llm/test_package_check.py --out /tmp/pkgcheck_tests          # mock, offline
    sbatch slurm/pkgcheck_mem0_debug_qwen3_8b.slurm                     # Qwen3-8B, debugging seed 2003, 2 cases
    sbatch slurm/pkgcheck_mem0_test_qwen3_8b.slurm                      # Qwen3-8B, test subset, array of 4 tasks
    python llm/package_check_summary.py --tag <tag> --expected-cases <n>
Both sides send mem0ai's released update message (`llm/mem0_released.py`); the summary also reports agreement on
messages where the package's extracted facts match the facts given to the re-implementation. Needs `pip install -r requirements-package-check.txt` (mem0ai 1.0.0). Runs offline (telemetry off, Hugging Face
offline, network guard). Output folders need file deletion (SQLite journals of the package's stores).

## KernelWrite v2 (24 December 2026)
KernelWrite (model decides the writes) pre-fills the reply with `{"memory": [` after the chat template, allows 512
tokens and, only after the parser fails, reads a reply that is exactly one fenced JSON array of objects
(`llm_backend.bare_list_events`). Nothing else changed. Validation per model (debugging seed 2002, gate <= 5%
malformed): `slurm/diag_kernel_raw.slurm`. Rerun of the main runs' KernelWrite rows (Qwen3-8B, Llama-3.1-8B):
`slurm/array_kwv2_rerun.slurm` (tag `main_kwv2`); the v1 rows in `main` are superseded. Rereading and Table 6
combine both runs (`slurm/reread_main.slurm`, header). Tests: `python llm/test_kernel_v2.py`.

## Check against the released A-Mem package
    python llm/test_package_check_amem.py                               # mock endpoint, installed package, offline
    sbatch slurm/pkgcheck_amem_debug_qwen3_8b.slurm                     # Qwen3-8B, debugging seed 2003, 2 cases
    sbatch slurm/pkgcheck_amem_test_qwen3_8b.slurm                      # Qwen3-8B, test seed 1000, 20 cases, 4 tasks
    python llm/package_check_amem_summary.py --tag <tag> --expected-cases <n>
The released A-Mem package (agiresearch/A-mem at commit ceffb860f0712bbae97b184d440df62bc910ca8d, MIT licence) and the
A-Mem-style store receive the same items, with the same model and encoder. Naming rule: the real name needs at least
90% agreement on content events and at least 90% on link decisions; neighbour tag/context rewrites and retrieval overlap
are reported separately, and the released neighbour-selection quirk is kept. Its own venv (`requirements-amem.txt`,
build commands in the file; jobs use `VENV=.../venv169amem`). Offline (Chroma telemetry off, Hugging Face offline,
network guard). The Letta-style re-implementation is not checked against the released Letta package (Letta needs a
model server with tool calling), so it keeps its "-style" name.

## Benchmark transfer to MEME
    python llm/test_meme_transfer.py                                    # synthetic data, mock model, offline
    python llm/meme_build_questions.py --data <meme_nofiller.json>      # once, before any MEME run (CPU, seconds)
    sbatch slurm/meme_smoke.slurm                                       # 2 episodes, all systems, every reader variant
    sbatch slurm/meme_array.slurm                                       # 100 episodes, array of 4 tasks
    sbatch slurm/meme_reread.slurm                                      # frozen reader (VARIANT), then the summary
MEME (meme-benchmark/MEME, CC BY 4.0, revision 7d02962893e7274cd76405b537516ecb824dfc9f, dataset v1.1; Jung et al.,
NeurIPS 2026 Evaluations and Datasets Track), no-filler version, all 100 episodes; the data stay outside this
repository. Each user turn is one message (assistant turns dropped); Mem0-style receives each message text as its
fact. Systems: full-context agent, Append-only RAG, Mem0-style, KernelWrite (model decides the writes); KernelWrite
with exact writes and the exact reasoner are not applied. Questions (`meme_frozen/meme_questions_v1.json`, frozen with
its SHA-256 before any run): a root-entity question from MEME's own question template, and MEME's post-change Cascade
and Absence questions, each with two values and "unknown" as options. Reported: accuracy against MEME's gold answers,
rule agreement (the dependent answer equals what the stated rule gives from the system's own root answer), and
answers that differ from the full-context agent's, with episode-level bootstrap intervals. `llm/meme_constants.py`
holds the constants copied from MEME's reference code (MIT licence, commit c34f44b).

## Naturalness check of generated messages
    python naturalness/make_workbook.py            # workbooks -> ../Naturalness_Check/1_To_send_to_raters/,
                                                   # key, manifest, instructions -> ../Naturalness_Check/3_Internal_DO_NOT_SEND/
    python naturalness/import_ratings.py           # reads ../Naturalness_Check/2_Returned_ratings/Rater_{A,B}_ratings.xlsx
    python naturalness/analyze_ratings.py          # reads ratings_combined.csv in 3_Internal_DO_NOT_SEND/
    python naturalness/test_naturalness.py         # fake filled sheets in a temporary folder, deleted afterwards
    # (results_naturalness/ holds superseded workbooks: do not send)

