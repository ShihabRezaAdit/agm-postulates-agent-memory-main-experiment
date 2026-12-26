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

## 22 December 2026
- `world.py`, `gen_cases`: the class chosen for the next case is the still-needed class with the largest remaining
  quota, and ties are now broken by the fixed order of `CLASSES` (direct, indirect, mixed, joint, retract,
  consistent, redundant) instead of the iteration order of a set of class names. The case set therefore no longer
  depends on the string-hash seed or the Python version. `PYTHONHASHSEED=0` (`determinism.py`) stays as an extra
  safeguard. Generated cases differ from those of the earlier code; results from before this change are not reused.
- `test_case_determinism.py` (new, also run by `run_all.sh`): generates 329 cases under three different hash seeds
  in child processes and requires identical digests; with the earlier `world.py` it fails, as it should.
- `.gitattributes` (new): LF line endings for every text file, so that shell and Slurm scripts keep working when the
  repository is used from Windows.
- `.gitignore`: local `_backup/` folder excluded.
- 2026-12-22: slurm/trial_qwen3_8b.slurm loads python/3.11.11 before activating the venv (ARCC2 system python3 is 3.6.8). Change made by the PM.

## 22 December 2026 (parallel runs and H6)
- `slurm/common_env.sh` (new), sourced by every job script: takes `HF_TOKEN` from the environment or, when it is
  unset, from `~/.hf_token` with whitespace removed (never printed); exits if neither exists; sets `HF_HOME`,
  `PYTHONHASHSEED=0` and `TRITON_DEFAULT_FP_FUSION=1`; loads `python/3.11.11` before activating the venv.
- `slurm/trial_qwen3_8b.slurm`: default partition `gpu-h200`; `#SBATCH --export=ALL`; environment from
  `common_env.sh` (the token is no longer required in the submitting shell).
- `llm/run_llm.py`: option `--shard i/N` keeps the cases whose position in the ordered list of (seed, case index)
  pairs is i modulo N; shard files go to `<tag>/shards/` with the shard in the file name; the provenance record
  stores the shard, the rule and `CUDA_VISIBLE_DEVICES`, and its file name carries the shard and process ID. Resume
  now checks every existing rows file of the same model, encoder label and seed (merged or any shard), so a case
  is never run twice, even when the number of shards changes. Case generation is unchanged.
- `llm/merge_shards.py` (new): joins shard files into `rows_<model>_<enc>_seed<seed>.csv` in single-run order;
  regenerates the expected (system, seed, case) keys and requires expected = observed with no conflicting
  duplicates, else writes nothing (exit 1); keeps an identical merged file, moves a different one aside.
- `slurm/launch_parallel.sh` (new): G GPUs x P processes per GPU, one shard each, per-process logs, merge only if
  every process succeeded.
- `slurm/main_qwen3_8b_minilm.slurm`, `slurm/main_llama31_8b_minilm.slurm` (new, not yet submitted): test seeds
  1000-1004, all-MiniLM-L6-v2, five systems, G=4, P=2, time limit 27 h (derivation in the script header).
- `llm/table6.py`: H6 equivalence test (two one-sided tests at 0.05 = 90% case-level paired bootstrap interval,
  margin +/-5 points, per model pooled over input classes; labels "equivalent within 5 points", "inconclusive",
  "not removed"; per-class rows descriptive only; excluded when more than 5% of the two systems' answers are
  unparsed). Output `h6_equivalence.csv` and a section of `table6.md`. `boot()` takes the interval level. The main
  table is unchanged (byte-identical `table6.csv` on the earlier mock output).
- `llm/test_sharding.py`, `llm/test_h6.py` (new): see README.

## 22 December 2026 (job arrays)
- `slurm/array_qwen3_8b_minilm.slurm`, `slurm/array_llama31_8b_minilm.slurm` (new, not yet submitted) replace the
  two four-GPU job scripts (moved to the local `_backup/`, never committed): one array task = one H200 with P
  processes (default 2); TASKS tasks (default 4, array 0-3) cover all TASKS x P shards; task t runs shards
  t, t+TASKS, ...; each task starts when one H200 is free; time limit 27 h per task (derivation in the script).
- `slurm/launch_parallel.sh`: `TASKS` and `TASK_INDEX` (default `SLURM_ARRAY_TASK_ID`) select this task's shards;
  `MERGE` (default 1 for a single job, 0 in an array); per-task timing record before and after the shards.
- `llm/task_timing.py` (new): measured seconds per call by kind (mean, median, 90th percentile), wall time and
  calls per wall second for the calls made in one task attempt (resumed attempts counted separately).
- `llm/run_llm.py`: fixes a race found by the tests: a process that read another shard's file while that shard was
  writing its header stopped with KeyError (2 of 4 local runs with 6 concurrent processes). The resume check now
  skips a file with an incomplete header and a line that is still being written; new files flush their header at
  once. With the fix, 4 of 4 runs and both sharding tests passed. The commit b7a83a7 contains the version without
  this fix.
- `llm/test_array.py` (new): array tasks run one after another with the mock model; checks the shards of every
  task, that a merge before the last task refuses, that an interrupted task resumes with exactly the missing rows,
  that a finished task writes nothing on resubmission, that the merge equals a single run, and the timing records.
- The merge of an array is a command run on the login node after every task has finished (README).

## 22 December 2026 (diagnosis of unparsed answers; prompts and parsers unchanged)
The H200 trial (job 4332281, debugging seed 2000) had unparsed answers far above 5% in every system. Nothing in the
prompts or parsers is changed until the raw outputs have been read; the changes below only record outputs.
- `llm/llm_backend.py`: optional raw-output record (`CallLog.raw_fh`): one JSON line per call with prompt ID
  (first 16 hex digits of its SHA-256), prompt, call kind, raw generated text with special tokens, text after removing
  thinking blocks, token counts, whether the token limit was reached, and the parser's result or error. The parsers
  report their result through `parsed()`, which only records it; their return values are unchanged.
  `check_chat_template()`: what the chat template renders with the configured arguments and with thinking on, off
  and unset; whether the thinking tags are special tokens; what decoding with skip_special_tokens does to a thinking
  block; `sanitize_control_tokens`; whether the rendered text tokenizes to the template's own ids. Stored in every
  provenance record of a real model.
- `llm/run_llm.py`: `--save-raw` (debug mode only) writes `<tag>/raw/raw_<model>_<enc>_seeds<a>-<b>[shard]_pid<pid>.jsonl`;
  result rows are identical with and without it (checked with the mock model).
- `llm/raw_summary.py` (new): parse rates per system and call kind, failure types with examples; reads only.
- `llm/check_chat_template.py` (new): the template check from the tokenizer alone (no GPU).
- `slurm/diag_raw_qwen3_8b.slurm` (new): Qwen3-8B, debugging seed 2001, first 2 cases, five systems, raw outputs,
  two processes on one H200, 50-minute limit.
- `slurm/trial_qwen3_8b.slurm`: output tag from `TAG` (default `trial`), so that the trial can be rerun under a new tag.

## 22 December 2026 (reading and write-decision fixes; decided on debugging seeds, before any test output)
Diagnostic job 4332427 (gpu-a100, debugging seed 2001, 2 cases, 1,052 raw calls): thinking mode is off (the
template adds the empty thinking block; no thinking tags in any output). The failures were token-limit cut-offs:
25-45% of the question answers per system began an explanation ("To determine ... we need to analyze ...") and were
cut at 12 tokens, one yes/no probe likewise at 6; 10.1% of the KernelWrite (model decides the writes) decisions
were cut at 256 tokens because the prompt asks for an event for every stored note of the person; 0.5% of the
Mem0-style decisions were cut. Changes (user decisions, logged in the internal plan's decisions log):
- Questions and yes/no probes are read by option scoring (`HFModel.choose`): for each allowed option o (the
  attribute's values plus "unknown"; or yes, no, unknown), score(o) = sum of log p(token | rendered prompt, earlier
  option tokens) over the option's own tokens; the answer is the option with the highest summed score (ties: the
  earlier option). The prompts and options are unchanged. Every answer is an allowed option, so unparsed answers
  cannot occur (the counters stay and read 0). The length-normalised score (sum / number of tokens) and its winner
  are stored as a robustness reading: rows carry `norm_success` ... `norm_relevance` (postulate checks on the
  normalised answers) and `answers_differ_norm`. Rows also carry `read_mode`.
- KernelWrite (model decides the writes), our own repair, uses `KERNEL_UPDATE_PROMPT`: only memories that change
  (ADD, UPDATE, DELETE) are listed, `{"memory": []}` when nothing changes; same JSON shape; reply limit 256 tokens.
- Mem0-style keeps the released Mem0 prompt unchanged (checked by hash); its reply limit is raised from 256 to 512.
- Robustness check (exploratory): `--read-mode generate` reads questions and probes by generation with the
  instruction "Answer with the option only, with no other words." (appended), up to 64 new tokens, and a strict
  parse: the whole reply, lower-cased and without punctuation, must equal one allowed option.
  `slurm/robust_generation_qwen3_8b.slurm` (not run): Qwen3-8B, all-MiniLM-L6-v2, five systems, test seed 1000, the
  first two cases of each class of the main case list (14 cases). New option `--first-per-class` in run_llm.py and
  merge_shards.py selects such subsets.
- `prompt_hash()` covers the read prompt, both update prompts and the generation instruction.
- `slurm/trial_qwen3_8b.slurm`: time limit 8 h, set for the A100 (diagnostic timing: about 2,500 s per case and
  process with two processes on an A100; 7 x 2,512 s x 1.5 + 0.5 h); runs on gpu-h200 by default or on gpu-a100 with
  `--partition=gpu-a100`; ends with a pass/fail line (every system at most 5% unparsed answers and 5% malformed
  decisions).
- Tests: `llm/test_reading.py` (mock: prompts unchanged, strict parse, no unparsed answers, KernelWrite lists only
  changes, Mem0 keeps NONE events, generation and scoring agree on the mock, same postulate results as the earlier
  code); `llm/test_option_scoring.py` (tiny random Qwen3-style model on CPU: batched option scoring equals one
  unpadded forward pass per option; fails when the position arithmetic is broken).

## 26 December 2026 (EXPLORATORY controls after the outside review; not in the analysis plan; decided by the authors)

Exploratory and labelled so in every output; the confirmatory results and the final_e2_* folders are not changed.
- `llm/llm_backend.py`: two exploratory systems (in `EXPLORATORY_SYSTEMS`, not in `SYSTEMS`).
  "Person-filtered append-only store" (`LLMPersonAppend`): writes as the full-context agent (every message appended,
  nothing replaced or deleted, no model in the write path); questions read from every stored note about the person
  asked about, in KernelWrite's store-context format. Review point: KernelWrite reads only the person's notes.
  "Random deletion matched to KernelWrite" (`LLMRandomDelete`): the same store, cut at random at each read to the
  number of notes about that person that KernelWrite (model decides the writes, v2) held at the same read (model, seed,
  case, person, stage). Review point: does KernelWrite just forget? The number of individual DELETE events is not
  saved in the rows or contexts, so the match is on KernelWrite's stored note count (net of its ADD, UPDATE and DELETE
  events). Fixed seed: random.Random("20261226|model|seed|case|person|stage"); one subset per person and stage, the
  two stages drawn independently; where KernelWrite held more notes than the store, every note is kept (case line
  field `matched_capped`). `prompt_hash()`, `reread_variants_hash()` and `SYSTEMS` are unchanged.
- `llm/run_llm.py`: `--matched-sizes` (required by the random-deletion control; the file's model must match; its hash
  goes into the provenance record); the case key is passed to a system that has `set_case`.
- `llm/explo_kw_sizes.py` (new): KernelWrite's note count per read from its saved read contexts; stops on unequal
  counts for one person and stage, on a case found twice, and never overwrites.
- `llm/explo_tables.py`: subcommand `controls` (five postulates overall and per input class; each control minus the
  full-context agent; KernelWrite minus each control, 95% seed and case intervals, and a 90% case interval for
  answer-level inconsistency as an effect estimate).
- `llm/test_explo_controls.py` (new, mock model): ALL PASS. test_explo, test_reread and test_kernel_v2 still ALL PASS.
- `slurm/explo_controls.slurm` (new): array of 22 (model x seed): KernelWrite counts from results_llm/main_kwv2/shards
  when it holds the model and seed, else results_llm/main/shards; run of both controls; e2 reread.
- `llm/explo_baselines.py` (new, CPU, no model): `unknown` (always-unknown agent from the regenerated cases, checked
  equal to the final rows' seeds, case indices and input classes) and `joint` (consistent and successful; success and
  vacuity among cases consistent after the input; with --reread, inclusion among cases consistent before the input).
  Run on the laptop: results_llm/explo_baselines/unknown and joint_rows_only (an earlier joint output with a broken
  table header is in results_llm/explo_baselines/_to_delete).
- Submitted (26 December 2026): `sbatch --cpus-per-task=2 --nice=0 --time=01:30:00 --array=0-21%10` with the
  GIT_COMMIT and GIT_DIRTY exports, without a dependency on the running jobs (the 10-GPU cap is enforced by Slurm; the
  recency arrays 4333735 and 4333736 run at nice 10000, so the controls go first).
- Display label of the second control, decided by the authors: "Random deletion matched to KernelWrite on stored note
  count" (`explo_tables.RDM_LABEL`; the system key in the code and the rows stays "Random deletion matched to
  KernelWrite").
- `llm/explo_tables.py`: subcommand `phi-took` (Phi-4-mini "took the input" from the saved write decision of the input's
  own write, not from the success flag; seed of the diagnosis only). `llm/test_explo.py` covers it: ALL PASS.

## 26 December 2026 (four EXPLORATORY experiments, not in the analysis plan; decided by the authors)

All four are exploratory and are labelled so in every output; the confirmatory results and the final_e2_* folders
are not changed. Test seeds 1000-1004 (Qwen3-14B 1000-1001), same cases (fingerprint checked at the start of every
job), frozen reader e2, MiniLM, gpu-h200.
- `llm/llm_backend.py`: `RECENCY_INSTRUCTION` and read variant `e2r` (in `EXTRA_READ_VARIANTS`, not in
  `REREAD_VARIANTS`): the frozen reader e2 with one fixed instruction on its own line right before the memories.
  New system "Last-write-wins store" (`LastWriteWins`, `LLMLastWrite`): no model in the write path, no kernels; a new
  note replaces every stored note about the same person and attribute, otherwise it is appended; read through the
  store-context format of KernelWrite. It is in `EXPLORATORY_SYSTEMS` / `ALL_SYSTEMS`, not in `SYSTEMS`.
  `prompt_hash()` and `reread_variants_hash()` are unchanged.
- `llm/run_llm.py`: exploratory systems run only under a tag starting with `explo_`; `--raw-test-diagnosis` allows
  `--save-raw` in test mode for one seed, one system and an `explo_` tag only; provenance records `exploratory` and
  `extra_variants_sha256`.
- `llm/reread.py`: read accepts `e2r` (records the instruction and its hash); rows accepts `e2r` and
  `--system-label OLD=NEW`.
- `llm/explo_tables.py` (new): recency, lww, phi-check, phi-classify and meme-shared summaries; every output starts
  with "EXPLORATORY (not in the analysis plan)"; existing outputs are never overwritten; exploratory bootstrap seed
  20261226.
- `llm/test_explo.py` (new, mock model): ALL PASS. test_reread, test_kernel_v2, test_reading still ALL PASS;
  test_case_determinism PASS (329 cases, c6e3b041...a831).
- `slurm/explo_recency_reread.slurm`, `slurm/explo_lww.slurm` (arrays of 22: model x seed), `slurm/explo_phi_diag.slurm`
  (Phi-4-mini, seed 1000).
- Recency instruction approved by the authors as written in `llm_backend.RECENCY_INSTRUCTION` before submission.
- Submitted (26 December 2026) from one commit (this code and the first version of this entry), with command-line overrides of
  the scripts' #SBATCH values: --cpus-per-task=2 (project CPU quota) and --nice=0 for every job; recency as two
  arrays, tasks 0-19 with --array=0-19%4 --time=01:00:00 and tasks 20-21 (Qwen3-14B) with --array=20-21
  --time=02:00:00; last-write-wins --array=0-21%3 --time=01:30:00; Phi diagnosis --time=03:00:00. The script files
  keep their own values.
- The fourth exploratory experiment, the MEME transfer on Llama-3.1-8B-Instruct, is deferred and not run (authors,
  26 December 2026); it would use the existing `slurm/meme_array.slurm` and `slurm/meme_reread.slurm`.

## 25 December 2026 (MEME reread with the KernelWrite v2 rerun; mem0ai naming recorded)

- `slurm/meme_reread.slurm`: reads results_llm/<run>_kwv2 after the main run's contexts when it exists, so the
  KernelWrite v2 rerun of MEME shard 0 replaces the v1 contexts of the same (system, episode). Mock check on the real
  data (shard 0, 7 episodes, then a KernelWrite-only rerun): 28 reads, 7 per system, no duplicate question.
- Decisions log (internal plan): mem0ai package check, write-event agreement 72.9%, write step alone 73.3%, below the
  90% rule fixed before the run: the name stays "Mem0-style".

## 25 December 2026 (encoder blocks in rereads; table6 postulates and H6 direction; Phi crash; Mem0 diagnosis)

- Qwen3-8B rows stopped (AppendRAG 351, Mem0-style 344 cases): the reread of results_llm/main also took the bge-small
  contexts written there by the bge-small runs (incomplete at the time). `llm/reread.py` read and rows: --embedder E
  (cases of label E plus the encoder-free systems) and --no-shared (label E only); rows --expect-systems (the systems
  --expect-cases requires; the bge-small block has AppendRAG and Mem0-style only). `slurm/reread_main.slurm`: EMBEDDER
  (minilm, or bge-small with its own output folder). The minilm block is rebuilt from the existing reread files (CPU);
  the bge-small block is reread separately after its run is complete.
- `llm/table6.py`: table6_postulates.csv and a table6.md section with every answer-level postulate (success,
  consistency, inclusion, vacuity, non-interference): violation % with 95% seed interval and, for the layers, the added
  rate over FullContext paired per case with 95% seed and case intervals (own bootstrap seed, after H6: earlier numbers
  unchanged, table6.csv byte-identical on the planted data). Store-level rates are not in the real-model rows (note in
  table6.md). H6 label, reporting correction (the test is unchanged): a 90% interval entirely at or below -5 points is
  now "lower than the reference beyond the margin (favourable)"; before, it was labelled "not removed" like an interval
  entirely at or above +5. `llm/test_h6.py`: planted favourable model and boundary cases; ALL PASS.
- Phi-4-mini array 4333069 stopped in every task after 16 rows ("'int' object has no attribute 'get'"):
  `llm/llm_backend.py` KernelWrite parser: a reply whose "memory" holds anything but objects (for example
  {"memory": [0, 1]}) is malformed (every new fact added) instead of stopping the run; replies that were read before
  are read the same way (only replies that used to stop the run change). `llm/test_kernel_v2.py`: integers, a mix,
  a number and a non-empty object; ALL PASS.
- `llm/analyze_mem0_raw.py`, `llm/test_analyze_mem0_raw.py` (new) and `slurm/diag_mem0_raw.slurm` (new): Mem0-style
  replies classified under the released parser (truncated, empty, code instead of JSON, JSON with text around it, no
  JSON object, invalid JSON), debugging seed 2002, to explain Llama-3.1-8B's 54.3% malformed Mem0-style decisions; the
  released prompt and parser are unchanged.

## 24 December 2026 (rereads and reruns after the v2 gates)

- KernelWrite v2 gates on ARCC2 (debugging seed 2002): Qwen3-8B 0/381, Llama-3.1-8B 9/381 (2.4%), Phi-4-mini 0/381,
  Mistral-7B 1/381 (0.3%): all within 5%.
- `llm/reread.py rows`: --model (one model's cases from reread folders that hold several) and --expect-cases N (stops
  unless each of the five systems has exactly N cases); prints the number of cases per model and system.
- `slurm/reread_main.slurm`: PART=without_kernelwrite or PART=kernelwrite_only (sbatch --export cannot carry the comma
  list of SYSTEMS).
- `slurm/meme_kwv2_rerun.slurm` (new): KernelWrite (model decides the writes) only, v2, for the MEME shards that ran v1
  (array task id = shard), tag meme_<model>_kwv2.
- `llm/test_kernel_v2.py`: --model and --expect-cases checks; ALL PASS. `llm/test_reread.py` ALL PASS.

## 24 December 2026 (KernelWrite v2)

- PM decision (from the malformed counts of the debugging-seed diagnoses only, before any KernelWrite test result was
  looked at): KernelWrite v2, uniform for every model. `llm/llm_backend.py`: KERNEL_WRITE_VERSION = 2; the assistant
  reply is pre-filled with `{"memory": [` after the chat template (HFModel.__call__ prefill; the returned text and the
  raw record are pre-fill + continuation, the record names the pre-fill); reply limit 512 tokens; the parser is
  unchanged, and `bare_list_events` (a reply that is, apart from code fences, exactly one JSON array of objects) is
  tried only after it fails (counted in fallback_used, not malformed). The prompt and every other system are
  unchanged; prompt_hash includes the pre-fill and the version. MockModel accepts the pre-fill (its reply must begin
  with it). The MEME transfer's KernelWrite (subclass) uses v2 too.
- `llm/run_llm.py`: provenance records kernel_write (version, pre-fill, reply limit, fallback) and, at the end, the
  fallback count per system; the context file's case line records kernel_fallback.
- `llm/analyze_kernel_raw.py`: v2 records (pre-fill) count a reply read by the fallback as not malformed; --gate P
  exits 1 above P percent malformed per model.
- `llm/reread.py rows`: --inline-rows takes several run folders (a later folder wins for the same row; replaced rows
  are counted by system); a (system, seed, case) found in two reread files stops the tool.
- `slurm/diag_kernel_raw.slurm`: v2 validation (tag diag_kernelv2_<model>_seed2002, gate 5%, runs the v2 tests, 2 h).
  `slurm/array_kwv2_rerun.slurm` (new): KernelWrite (model decides the writes) only, test seeds, same shards as the
  main arrays, contexts saved, tag main_kwv2, MODEL at submission. `slurm/reread_main.slurm`: SYSTEMS at submission and
  the v2 combination in its header. `slurm/array_phi4mini_minilm.slurm`: resubmission note.
- The KernelWrite v1 rows of the main runs (tag main) are kept and superseded; Table 6 and the rereads use the v2 rows.
- Tests: `llm/test_kernel_v2.py` (new; class settings, a tiny transformers model with the pre-fill, planted replies,
  mock run, rows identical to v1 on the mock, combination of the two runs for rereading) and `llm/test_reading.py`
  (limit 512 and pre-fill) ALL PASS; the other suites unchanged and passing.

## 24 December 2026 (KernelWrite raw diagnoses read; A-Mem check summarised)

- KernelWrite (model decides the writes), debugging seed 2002, 2 cases, 381 decisions each, current prompt and parser
  (jobs 4332977-4332979): Phi-4-mini 289 malformed (75.9%): 242 "no JSON object" (all a fenced empty array []),
  28 "more than one JSON object" and 13 "wrong keys" (a fenced array of event objects instead of {"memory": [...]}),
  6 truncated at 256 tokens. Qwen3-8B 6 malformed (1.6%), all truncated. Llama-3.1-8B-Instruct 381 malformed (100%),
  all truncated at 256 tokens: 364 replies start with Python code (```python ... class MemoryStore ...); no parser
  reads them. Candidate fix A (first decodable object with a "memory" list) recovers 0 for Phi and Qwen and 2 for Llama.
- `llm/analyze_kernel_raw.py`: candidate fix B for the report (tried only where the current parser fails: a reply that
  is, apart from code fences and white space, exactly one JSON array of objects is read as the memory list); flags
  ignore the array brackets. On the raw replies: Phi 283 of 289 recovered (242 empty arrays), Qwen 0 of 6, Llama 0 of
  381, Qwen 22 December (seed 2001) 0 of 38; it reads no reply the current parser reads differently (by construction).
  `llm/test_analyze_kernel_raw.py`: fenced array, fenced empty array, array inside code (not read); ALL PASS.
  Nothing is applied to llm_backend; PM decision pending.
- A-Mem check, Qwen3-8B, test seed 1000, 20 cases, 3,756 messages (jobs 4332958, 4332959; summary computed on the laptop
  copy from the four shard files, no merge needed): content events 100%, link decisions 5.4% (exact set per message),
  both 5.4%: below the 90% rule, the name stays "A-Mem-style". Package evolution calls 3,736 (strengthen 3,726,
  update_neighbor 10), malformed replies 0, neighbour tag/context rewrites 30, all 30 outside the retrieved neighbours
  (released neighbour-selection quirk), retrieval overlap 79.6%. Descriptive (not a test): both sides link on most
  messages (package 3,726, ours 3,465), 2.64 and 2.89 links per message; on the 3,459 messages where both link the
  mean Jaccard overlap is 0.27. Debugging run (seed 2003, 2 cases): content 100%, links 5.6%.

## 23 December 2026 (mem0ai thread check fixed; KernelWrite diagnosis for Phi-4-mini prepared)

- mem0ai debugging job 4332945 (commit 4e090bc) failed only the new host-memory check: threads 33 on every line (torch's
  own threads on the GPU node), RSS flat at 770 MB. `llm/test_package_check.py`: threads may grow at most 10 over the
  first memory line (printed after the model is loaded and 50 messages are done); the RSS check is unchanged. The
  ARCC2 pattern passes and the thread growth seen before the fix still fails (checked on both lists).
- Phi-4-mini smoke job 4332872 failed the KernelWrite gate (malformed 289/381 = 75.9%, limit 5%; Mem0-style 0.5%, reader
  checks passed, 594.9 s per case). PM decision: no parser or prompt change yet (Qwen and Llama main runs use the
  current parser; any change must be uniform); the Phi full array is not submitted.
- `llm/analyze_kernel_raw.py` (new): classifies KernelWrite decision replies from saved raw outputs with the current
  parser's rule (malformed exactly when llm_backend's parse raises): truncated at the reply limit, empty, no JSON
  object, wrong keys, more than one JSON object, invalid JSON (with a hint); flags for code fences and prose before or
  after; examples; and the effect of one candidate uniform fix (the first object decodable from a "{" with a list
  under "memory"): replies it would recover and replies it would read differently. `llm/test_analyze_kernel_raw.py`
  (new): synthetic replies of every type; ALL PASS.
- On the Qwen3-8B diagnosis raw outputs of 22 December (seed 2001, the earlier KernelWrite prompt that listed every
  memory): 376 decisions, 38 malformed (10.1%), all truncated at the 256-token limit; the candidate fix recovers none
  and reads none of the 338 parsed replies differently.
- `slurm/diag_kernel_raw.slurm` (new): KernelWrite only, debugging seed 2002, first 2 cases, --save-raw, two processes
  on one H200, then the classification; MODEL defaults to phi4-mini (qwen3-8b or llama3.1-8b for the comparison on the
  current prompt); GIT_COMMIT required; --nice=100. Mock run of the same command: 381 decisions, all parsed.

## 23 December 2026 (package checks never read a .env file)

- A-Mem tests on ARCC2 (commit 35e9273; SQLite and pinned commit now pass) failed in the two mock runs: litellm, imported
  by the A-Mem package, calls python-dotenv's load_dotenv() on import, which searches the parent folders of the
  installed package and tried to open a shared project folder's .env (another user's file; PermissionError).
- `llm/net_guard.py`: `block_dotenv()`, called first in the offline setup of both package checks, before any package is
  imported: python-dotenv's load_dotenv, dotenv_values and find_dotenv become no-ops (counted), and an audit hook
  refuses any open of a file named .env or .env.* by the process (recorded). Provenance of both checks records the
  number of blocked dotenv calls and any refused opens. Only the two package checks use net_guard; venv169's runs
  and the other code paths are unchanged. mem0ai 1.0.0 and its dependencies make no dotenv call in the mock (0 recorded);
  the guard is installed there too.
- Tests: `llm/test_package_check_amem.py` runs a probe with a .env file in a parent folder: without the guard it reads
  the file (variable set), with the guard nothing is read, litellm's load_dotenv call is blocked, and a direct open is
  refused; the mock runs record no refused open and at least one blocked dotenv call. `llm/test_package_check.py`
  checks the same provenance fields for the mem0ai check. Both ALL PASS on the mock.

## 23 December 2026 (mem0ai package check: host memory)

- Debugging job 4332868 (gpu-h200, --mem=48G, commit 989fb4f) was killed for host memory (oom_kill) after 41 min, after
  every package-check test had passed; its log warned of many active PostHog clients. The test array 4332869 was
  cancelled by the user.
- Found on the mock and on a tiny CPU transformers model behind the in-process endpoint (4 cases): mem0ai 1.0.0 makes a
  new PostHog client, each with a background thread that is never shut down, for every telemetry event (every add,
  search and get_all: about 565 threads per case in the mock; RSS +30 MB per case), and the endpoint ran every model
  call on a new thread (ThreadingHTTPServer); the case's Memory was closed only partly (store client only). The ARCC2
  growth itself (above 48 GB in 41 min) is not reproduced on CPU; one thread per model call on the GPU is the
  remaining suspect, and the fix removes it.
- `llm/package_check_mem0.py`: the endpoint serves on one thread (requests were already serialised by its lock); every
  PostHog client the package asks for is one shared client, disabled, synchronous and never sending (telemetry is off
  and has no effect on memories or replies); each case's Memory is closed (store and telemetry Qdrant clients, history
  database) and collected, with the per-call timing lists cleared; a host-memory line (RSS, peak, threads) every 50
  messages and per case, and at the end in the provenance. Outputs unchanged: on the mock (4 full cases, 751 messages)
  the events file is byte-identical and every endpoint request identical apart from timing. After the fix RSS stays at
  about 0.9 GB with 3-6 threads over 4 cases (mock and tiny model). The A-Mem check uses the same endpoint.
- `llm/test_package_check.py`: checks the host-memory line per case, bounded threads and no RSS growth by case (the
  version before the fix has 580 threads after one case, so the check fails on it). ALL PASS; A-Mem tests ALL PASS.
- `slurm/pkgcheck_mem0_debug_qwen3_8b.slurm`, `slurm/pkgcheck_mem0_test_qwen3_8b.slurm`: --mem 64G (the real model's peak
  is measured by the debugging job's RSS lines; the test array's value to be revised from it).

## 23 December 2026 (A-Mem check: SQLite for Chroma on ARCC2; pinned-commit test)

- On ARCC2, venv169amem passed pip check and recorded the pinned commit, but the A-Mem tests failed: Chroma refuses
  python/3.11.11's SQLite (older than 3.35.0), and the pinned-commit test, which ran a whole mock check, failed with it.
- `requirements-amem.txt`: pysqlite3-binary 0.5.4.post2 (ships its own SQLite; installed with the main lock file as
  constraint, which does not pin it).
- `llm/package_check_amem.py`: `swap_sqlite()` replaces the sqlite3 module by pysqlite3 before chromadb is imported
  (only in this script; stops with a message if pysqlite3 is missing and the standard SQLite is too old); the SQLite
  module and version are recorded in the provenance. venv169 and every other code path are unchanged.
- `llm/test_package_check_amem.py`: the pinned-commit check reads the commit from direct_url.json itself (the same
  function the check uses), separately from the mock run without --allow-unpinned; new checks: chromadb imports with
  an SQLite of at least 3.35 after the swap, provenance records the SQLite module. ALL PASS (mock, package at the
  pinned commit, pysqlite3 installed); the stop path checked by hand with pysqlite3 hidden and SQLite set to 3.26.0.

## 23 December 2026 (frozen MEME question set built)

- `meme_frozen/meme_questions_v1.json` (SHA-256 d59b5c7efcdd512bafdf341b6a335d31266a07e0ec82eebeb198ce2a8301a695) and its
  `.sha256`, built with `llm/meme_build_questions.py` from meme_nofiller.json at the pinned revision (SHA-256 checked;
  every expected count held): 384 questions (100 root, 164 Cascade, 120 Absence; every Absence question has a pool
  value). The flag rule flags 8 questions (7 with a MEME "none" value, 3 of them also not verbatim in the user turns;
  1 with the same value before and after), 276 dependent questions in the headline rates. Recorded in the internal
  plan's decisions log. A mock run on the real data (3 episodes, all systems) loads the frozen set and completes.

## 23 December 2026 (A-Mem package check and MEME benchmark transfer implemented; not submitted)

- PM decisions on the specification: A-Mem check approved (commit ceffb860f0712bbae97b184d440df62bc910ca8d, MIT
  licence, own venv and lock file, test seed 1000 first 20 cases, debugging seed 2003 2 cases, Qwen3-8B,
  all-MiniLM-L6-v2; real name only with >= 90% agreement on content events AND >= 90% on link decisions; neighbour
  tag/context rewrites and retrieval overlap reported separately; the released neighbour-selection quirk kept and
  reported). Letta check not run before 2 January (no tool-call server): Letta-style keeps its "-style" name. MEME
  transfer approved (revision 7d02962893e7274cd76405b537516ecb824dfc9f, CC BY 4.0, 100 episodes, no filler; Qwen3-8B
  first, Llama-3.1-8B if time allows; Mem0-style receives each message text as its fact; KernelWrite with exact writes
  and the exact reasoner not applied; question template and value strings frozen before any MEME run).
- `llm/package_check_amem.py`, `llm/package_check_amem_summary.py`, `llm/test_package_check_amem.py` (new): the A-Mem
  check (package through OPENAI_BASE_URL to the in-process endpoint, Chroma embedding function replaced by an adapter
  around the project encoder, installed commit checked from direct_url.json; links resolved from ids, positions or
  "memory index: n"; content and link agreement per message; rewrites, rewrites outside the retrieved neighbours,
  evolution calls, malformed replies, unresolved links, retrieval overlap per case). Tests ALL PASS in a container
  with the package installed from the pinned commit (pinned-commit check, planted dropped links and rewrites, naming
  rule on planted rates, summary equal to a direct count).
- `requirements-amem.txt` (new): the package at the pinned commit plus chromadb 1.5.9 and its other dependencies, installed
  with the main lock file as constraint (build commands in the file; lock file requirements-amem.lock.txt from pip
  freeze on ARCC2).
- `slurm/pkgcheck_amem_debug_qwen3_8b.slurm`, `slurm/pkgcheck_amem_test_qwen3_8b.slurm` (new): gpu-h200, venv169amem,
  GIT_COMMIT required; the debugging job runs the tests first; the test array (4 x 5 cases) is gated by afterok on it;
  both submitted with --nice=100 (PM decision for A-Mem; MEME uses --nice=200).
- `llm/meme_constants.py` (new): MEME's per-entity question templates, NULL_VALUES and value pools, read with ast from
  MEME's reference code (MIT licence, commit c34f44b; source file hashes recorded).
- `llm/meme_build_questions.py` (new): builds the frozen question set from meme_nofiller.json (SHA-256 checked): per
  episode a root-entity question (MEME's template; options before, after, unknown; gold after), MEME's post-change
  Cascade questions (options before, declared replacement, unknown; gold replacement) and Absence questions (options
  before, the first unused pool value, unknown; gold unknown), with the rule expectations; flags questions with a MEME
  "none" value, the same value before and after, or a value not verbatim in the user turns; stops unless the counts
  checked beforehand hold (100 episodes, 164 Cascade, 120 Absence, 648 value strings, 645 verbatim in the user turns,
  the three others MEME "none" values, one Cascade question with the same value before and after); never overwrites.
- `llm/meme_transfer.py` (new): `run` (four systems, user turns as messages, frozen questions, read contexts saved,
  resume, shards), `reread` (any reader variant on the saved contexts), `summary` (root, Cascade and Absence accuracy,
  rule agreement from each system's own root answer, answers differing from the full-context agent and errors the
  full-context agent does not make; episode bootstrap 95% intervals; flagged questions out of the headline rates and
  in a second set of rates). Reading prompt: the main study's with MEME wording and no world rules; KernelWrite prompt:
  the main study's with a MEME Rules line.
- `llm/test_meme_transfer.py` (new): synthetic data in MEME's schema, mock model: ALL PASS (building and flags, refusals,
  every system, resume, shards, reread variant a reproduces the inline answers and all twelve variants run, planted
  rule-agreement cases, summary equal to a direct count).
- `slurm/meme_smoke.slurm`, `slurm/meme_array.slurm` (4 tasks, afterok on the smoke job), `slurm/meme_reread.slurm`
  (VARIANT required): gpu-h200, GIT_COMMIT required, --nice=200, contexts saved.
- `.gitignore`: `meme_frozen/*.json` is committed (frozen question set). README sections for both checks.

## 23 December 2026 (should and nice tiers prepared, not submitted; reread of the main runs prepared)

- Main runs submitted by the user at 954032c (Qwen3-8B and Llama-3.1-8B arrays on gpu-h200), reader reread on
  gpu-a100. The user made the should and nice tiers required. Account cap: 10 GPUs at once across all types.
- New array scripts (gpu-h200, contexts saved, refuse to start without GIT_COMMIT): `slurm/array_mistral7b_minilm.slurm`,
  `slurm/array_phi4mini_minilm.slurm` (five systems, 210 cases, TASKS=4, P=2, --time 2-08:00:00 from the Qwen3-8B
  trial timing, no own timing yet), `slurm/array_qwen3_8b_bge.slurm`, `slurm/array_llama31_8b_bge.slurm`
  (bge-small-en-v1.5, only Append-only RAG and Mem0-style; the encoder-independent rows are reused under the label
  none; c = 1,837.3 s, --time 1-18:00:00), `slurm/array_qwen3_14b_minilm.slurm` (84 cases on seeds 1000-1001 as the
  plan fixes; c scaled to 4,403 s; --time 1-17:00:00; P=2 fits one H200: about 59 GB of float16 weights).
- `slurm/smoke_should_models.slurm` (new): Mistral-7B and Phi-4-mini on debugging seed 2002, 2 cases, all systems,
  then the trial check and a reread of one case with all twelve variants; runs `llm/check_model_reader.py` first.
  MODEL, EMBEDDER and SYSTEMS at submission make it the smoke job of any new model or encoder (Qwen3-14B, bge-small).
  Later tiers are queued early with `sbatch --nice=100` (should) and `--nice=200` (nice); the must tier has no nice.
- `llm/check_model_reader.py` (new): tokenizer-only checks per model: prompts are one user turn (no system role is
  used anywhere, so Mistral's template needs nothing special), letters A-E single tokens, letter forms after
  "Answer:", every option a clean continuation after "Answer:", the chat-template report. Test on toy tokenizers:
  `llm/test_check_model_reader.py` ALL PASS.
- `slurm/reread_main.slurm` (new): reread of one model's test-seed contexts with the frozen reader (array over
  seeds; MODEL and VARIANT at submission), then `reread.py rows` and table6 on the login node.
- `llm/reread.py`: `--max-cases` (smoke checks); a contexts folder may hold several models (the reading model's are
  kept); inline rows taken only from the run folder itself (not its subfolders).
- `llm/task_timing.py` and `slurm/launch_parallel.sh`: `--encoders` / ENC_LABELS so that a bge-small run and a
  minilm run of the same model in the same tag keep separate timing records.
- `slurm/robust_generation_qwen3_8b.slurm`: gpu-h200 only, contexts saved, GIT_COMMIT required.
  `slurm/pkgcheck_mem0_debug_qwen3_8b.slurm`, `slurm/pkgcheck_mem0_test_qwen3_8b.slurm`: gpu-h200 only, GIT_COMMIT
  required; the debug job runs `llm/test_package_check.py` first (mem0ai 1.0.0 now in venv169). The package check
  reads no answers, so it has no read contexts.
- Tests: test_reread, test_array, test_trial_check ALL PASS (mock); sharded reread of a launch_parallel run
  reproduces the merged rows.

## 23 December 2026 (writing and reading decoupled; reread with admissibility conditions; main-run arrays filled)

- Second reader diagnosis (`results_llm/diag_variants/`): the fixed rule picked variant f, which fails validity checks
  the rule lacked (Qwen3-8B letter mass 0.07; answers change in 20-24% of calls when "unknown" is shown first;
  Qwen3-8B probe accuracy 17.9%). PM decision, recorded as a deviation in the internal plan's decisions log before
  the reread (debugging seeds only, before any test output): admissibility conditions and a reread.
- `llm/run_llm.py`: `--save-contexts` saves every read context (system, case, stage, person and role, kind,
  attribute, the memory block exactly as shown, question, options, the exact reasoner's answer, the inline summed
  and length-normalised answers) to `contexts_<model>_<enc>_seed<seed>[.shard].jsonl` next to the rows; memory
  blocks stored once per case; written per case just before the case's row (a case with a row has its contexts).
- `llm/llm_backend.py`: the reader's answer counter and a context hook in `_read` (`context_sink`); the read itself
  moved unchanged to `_read_inner`. Answer prefix ("Answer:" appended after the chat template) for summed scoring
  (options scored as the continuation " <option>"; the prefix's tokens must stay unchanged) and for lettered
  scoring (each letter scored as the summed probability of its single-token forms "A" and " A"); `option_orders`
  (values listed or reversed, "unknown" last or first: four distinct orders); `REREAD_VARIANTS` (a-f; a2, c2, e2
  summed with the prefix; b2, d2, f2 lettered with the prefix and averaging over the four orders), `read_variant`,
  `identify_question`, `reread_variants_hash`. Main reading unchanged (READ_PROMPT, summed scores, no prefix;
  prompt_hash unchanged).
- `llm/reread.py` (new): `read` rereads saved contexts (run_llm.py contexts or the second diagnosis's logs) with any
  variants; `rows` rebuilds run_llm.py's rows from one variant's answers, copying decisions, malformed decisions,
  calls and seconds from the inline rows. Rereading with the current reader (variant a) reproduces the inline rows
  in every column (mock, also with summed and length-normalised readings that differ).
- `llm/analyze_reread.py` (new): admissibility (per model: probe accuracy >= 75%, accuracy where the exact answer is
  unknown >= 75%, lettered: letter mass >= 0.5 and answer change under reordering <= 10%) and selection among
  admissible variants (best average accuracy on KernelWrite with exact writes; within 1 point fewer changes);
  reports when none is admissible; rebuilt violation counts; inline answers reproduced by variant a.
- `llm/analyze_reader_variants.py`, `llm/analyze_diag_reader.py`: create the --out folder (the crash of 23 December).
- `slurm/reread_diag_variants.slurm` (new): gpu-a100, 8 tasks (model x seed x system), limit 3 hours.
- `slurm/launch_parallel.sh`: SAVE_CONTEXTS=1 passes --save-contexts. `slurm/array_qwen3_8b_minilm.slurm`,
  `slurm/array_llama31_8b_minilm.slurm`: filled from the trial timings (TASKS=4, P=2, --array=0-3,
  --time=2-08:00:00: c = 2,439.4 s per case, n_max = 27, wall 36.6 h, x 1.5 + 0.5 h), save contexts, refuse to start
  without GIT_COMMIT (submit with GIT_COMMIT and GIT_DIRTY exported). Not submitted.
- Tests: `llm/test_reread.py` (mock) ALL PASS; `llm/test_letter_reading.py` extended with the answer prefix (letters
  and summed scores against a direct forward pass) ALL PASS; test_option_scoring, test_diag_reader,
  test_reader_variants, test_reading, test_array, test_sharding ALL PASS.

## 23 December 2026 (second reader diagnosis: six reader variants and a fixed selection rule; commit provenance)

- First reader diagnosis (job 4332571, `results_llm/diag_reader_seed2000/`): the main failure is a value guessed
  where the exact answer is "unknown". PM decision (debugging seeds only, before any test output): one more
  reader-variant diagnosis, then freeze the reader; the main reader is not switched yet.
- `llm/llm_backend.py`: `READ_RULE` ("If the memories and rules do not determine the answer, choose unknown. Do not
  guess.", added as the last line of the Rules list), `READ_EXAMPLE` (one worked example with an invented person,
  Pat, not a generated name: a determined answer and an "unknown" answer), `variant_prompt`, `READER_VARIANTS`
  (a-f: current / + rule / + rule and example, each summed or lettered, with the number of changes from the current
  reader), `variants_hash`; `to_letter_prompt` takes a second display order (`shown`). READ_PROMPT and the main
  reading are unchanged (prompt_hash unchanged).
- `llm/diag_reader_variants.py` (new): seeds 2000 and 2001, KernelWrite with exact writes and the full-context agent;
  every question and probe read with all six variants (lettered ones also with "unknown" first), logged with the
  exact answer and every score.
- `llm/analyze_reader_variants.py` (new): per variant and model, accuracy on KernelWrite with exact writes
  (selection), full-context agent, probes and exact-unknown calls; letter-position changes; rebuilt violation
  counts; the selection by the rule recorded in the internal plan's decisions log (best average over the two
  models; within 1 point the fewest changes wins); provisional with one model.
- Provenance: `run_llm.git_commit` reads GIT_COMMIT from the environment first (git is not available inside jobs:
  "git: command not found"), and `git_provenance` also records the source and GIT_DIRTY (changed or untracked files
  at submission); used by run_llm.py, the package check and the new diagnosis. Jobs are submitted with
  `--export=ALL,GIT_COMMIT=$(git rev-parse HEAD),GIT_DIRTY=$(git status --porcelain | wc -l)`; the new job script
  refuses to start without GIT_COMMIT. Main-run array scripts unchanged (they take the commit the same way when
  submitted with these variables).
- `slurm/diag_reader_variants.slurm` (new): gpu-a100, array of two tasks (Qwen3-8B, Llama-3.1-8B-Instruct), limit
  3.5 hours, expected 1.5-2 hours per task; provisional selection per model at the end.
- Tests: `llm/test_reader_variants.py` (mock; planted reader with hand-computed accuracies, letter-position changes
  and selections with one and two models; rebuilt flags equal run_llm.py's rows; prompts; seed refusal; commit from
  GIT_COMMIT) ALL PASS; test_diag_reader, test_reading, test_letter_reading, test_option_scoring ALL PASS.
- Internal plan: one decisions-log row (selection rule fixed before the job), PDF regenerated; backup in
  `previous/2026-12-23_before_reader_variants_decision/`.

## 23 December 2026 (reader diagnosis after the trial; lettered reading prepared, not switched on)

- Trial outputs (jobs 4332439, 4332497, commit 2fbc0a4) copied to `results_llm/trial_after_fix/` and
  `results_llm/trial_mem0_released/`. Both pass the health check; the answer-level consistency violation rate is
  71.4% (5 of 7 cases) for the full-context agent and for KernelWrite with exact writes, whose stores are exact.
  The row columns are violation flags (True = violated), so table6's 71.4 is right; success False means "not
  violated", and it is written False whenever the answers are inconsistent. H200 main runs on hold (PM).
- `llm/diag_reader.py` (new): debugging seeds only; runs the run_llm.py loop for the full-context agent and
  KernelWrite with exact writes and logs every question and probe: memory block, options, summed and
  length-normalised scores, lettered reading, all answers and the exact reasoner's answer on the same memory block.
  The run's own answers stay the summed reading.
- `llm/analyze_diag_reader.py` (new): accuracy against the exact answers by system, question type, stage, role,
  attribute, token length of the correct option and kind of correct answer; wrong "unknown" / "no" / "yes" /
  value; where the summed and normalised (and lettered) readings differ; violation flags rebuilt from each reading
  exactly as run_llm.py builds them.
- `llm/llm_backend.py`: read mode "letter" prepared (READ_MODES; `to_letter_prompt`: same prompt, options as
  "A. Paris" lines, last line "Reply with the letter of exactly one option."; `HFModel.choose_letter`: one forward
  pass, log-probability of each offered letter as the first reply token, letters must be single tokens of their own;
  `MockModel.choose_letter`). The main reading stays "score"; prompt_hash unchanged (letter_prompt_hash separate).
  MockModel's prompt parser accepts both option formats.
- `slurm/diag_reader_qwen3_8b.slurm` (new): Qwen3-8B, seed 2000, 7 cases, gpu-a100 by default (gpu-h200 with
  --partition), 1 hour limit, analysis at the end.
- Tests: `llm/test_diag_reader.py` (mock and a planted wrong reader: rebuilt flags equal run_llm.py's rows; wrong
  answers counted; planted disagreements counted; letter mode gives the main reading's flags on the mock; seed
  refusal) ALL PASS; `llm/test_letter_reading.py` (tiny Qwen3-style model: letter scores equal a direct forward
  pass; a letter that is not a token of its own is refused) ALL PASS, and `llm/test_option_scoring.py` ALL PASS
  (both run with torch 2.16.0 and transformers 5.27.1, the cluster's versions); test_reading, test_sharding,
  test_h6, test_trial_check ALL PASS. Main-run arrays unchanged.

## 23 December 2026 (article fix in the case generator; exact-reasoner rerun results_repro_v4)

- `world.py`: the indefinite article before a value word is chosen from the following word (`article()`; "an
  omnivore diet", "a vegan diet") in both diet templates (positive and negative) and in the background notes
  ("{E}'s sister follows ... diet", "covered ... shift"). `_fill` draws its random values in the same order as
  before, so the same notes are drawn. Case structure is unchanged; 1,559 of 92,321 texts change, each only
  "a" -> "an" before a vowel.
- `retrieval.py` (IDF reference corpus) and `llm/llm_backend.py` (text parser accepts "a" or "an"; probe statement)
  fill the new article placeholder.
- `test_case_determinism.py`: now also checks the fingerprint against EXPECTED =
  `329 c6e3b041c8291a268994119f0f612a360294e92402ee8438c5c634bbd0f4a831` (before: `329 2aefdb91...0817`); pointing
  it at the old world.py fails, as it should.
- `naturalness/make_workbook.py`: the pool is sorted by the text with the article change undone (`sampling_key`),
  so seed 20261222 draws the same 100 items in the same order; only M004 and M005 read "an omnivore" now.
  Workbooks regenerated into `../Naturalness_Check/` (items SHA-256 60ef1338...).
- Rerun of the exact-reasoner suite into `results_repro_v4/`; comparison with v3 in
  `results_repro_v4/COMPARISON_WITH_V3.md` (Full-context agent and exact KernelWrite unchanged; differences only in
  text-dependent systems).
- Tests: test_logic, test_case_determinism, test_window_flag, llm/test_reading, llm/test_sharding, llm/test_array,
  llm/test_h6, llm/test_trial_check, naturalness/test_naturalness ALL PASS on the laptop. llm/test_option_scoring
  (needs torch) and llm/test_package_check (needs mem0ai and openai) cannot run on the laptop; run them on ARCC2.

## 23 December 2026 (naturalness check folders)

- `naturalness/make_workbook.py`: by default writes the two rater workbooks to `../Naturalness_Check/1_To_send_to_raters/`
  and the key, manifest and instruction text to `../Naturalness_Check/3_Internal_DO_NOT_SEND/` (paths relative to
  Experiment_Code, outside the repository). Refuses the run if any of these files already exists; other files in the
  send folder (the rating guide) are never touched. `--out <new folder>` keeps the one-folder mode for tests.
- `naturalness/import_ratings.py`: `--a`/`--b` default to `../Naturalness_Check/2_Returned_ratings/Rater_A_ratings.xlsx`
  and `Rater_B_ratings.xlsx`, `--dir` (key and output) to `3_Internal_DO_NOT_SEND/`; stops with a clear message if a
  returned file is missing. `naturalness/analyze_ratings.py` reads `ratings_combined.csv` from the internal folder.
- `naturalness/test_naturalness.py`: new checks for the default folders, the split run, the untouched guide, the
  refused second run, import from the internal folder and a missing returned file (ALL PASS).
- `results_naturalness/` is superseded (note `SUPERSEDED_DO_NOT_SEND.txt`); it is gitignored and may be deleted.

## 23 December 2026 (check against the released mem0ai package; naturalness workbook)
- `llm/package_check_mem0.py` (new): feeds the history and test input of each case, message by message, to the
  released mem0ai 1.0.0 (`Memory.add`, infer=True: its own fact-extraction and update prompts and control flow,
  unchanged) and to the project's Mem0-style store (`llm_backend.LLMMem0`, as in the real-model runs). After each
  message the write events of both are read off the stores (ADD, UPDATE, DELETE; NONE = no change), each named by
  the message that created the memory it touches; a message agrees when both sides produce the same events. Same
  model on both sides through one OpenAI-compatible endpoint (in-process on 127.0.0.1 by default, serving the
  project's model wrapper with thinking off and greedy decoding; `--llm-url` for an external local server); same
  encoder on both sides (the package's embedder replaced by an adapter to the shared encoder); local Qdrant folder
  per case. Offline: `MEM0_TELEMETRY=False` (the package sends PostHog telemetry by default), `MEM0_DIR` in the
  output folder, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, dummy API key, and `llm/net_guard.py` (new), which
  refuses and counts every connection to a host other than this machine. Debug seeds 2000+ and test seeds 1000-1004
  are guarded as in run_llm.py; sharding by case; a resubmission skips complete cases.
- `llm/package_check_summary.py` (new): agreement (share of messages with identical events), test inputs alone,
  event counts per side, disagreements by type, a sample, and the 90% naming rule.
- `llm/test_package_check.py` (new): mock tests (offline settings, guard, two full cases, planted disagreement,
  resume, sharding, event extraction).
- `slurm/pkgcheck_mem0_debug_qwen3_8b.slurm`, `slurm/pkgcheck_mem0_test_qwen3_8b.slurm` (new, not submitted).
- `requirements-package-check.txt` (new): mem0ai==1.0.0.
- `naturalness/make_workbook.py`, `import_ratings.py`, `analyze_ratings.py`, `test_naturalness.py` (new): the
  naturalness and clarity check as fixed in the internal plan's decisions log (100 messages at random from all
  generated messages that state facts, test cases, all attributes, two blinded raters, Clear yes/no/unclear and
  Natural natural/acceptable/awkward, optional note); sampling seed 20261222; one random message of each kind first
  so that the rare rule-equivalent restatements appear; import stops on missing, unknown or changed values;
  analysis: distributions, raw agreement, Cohen's kappa (Clear) and linearly weighted kappa (Natural) with bootstrap
  intervals, flagged messages listed. Workbook, key and ratings go to `results_naturalness/` (git-ignored).
- `requirements-cpu.txt`: openpyxl==3.1.5. `.gitignore`: `results_naturalness/`.

## 23 December 2026 (Mem0-style uses the released mem0ai update message; decided on debugging seeds, before any test output)
Correction of the entry of 22 December: the Mem0-style system did not use mem0ai's released prompt. Its prompt
(`UPDATE_PROMPT`, about 800 characters) was a condensed paraphrase of mem0ai 1.0.0's `DEFAULT_UPDATE_MEMORY_PROMPT`
(5,310 characters) with the project's background rules added; "unchanged" meant unchanged project prompt.
Decisions (PM, delegated by the user):
- `llm/mem0_released.py` (new): verbatim copy, made programmatically from the installed mem0ai 1.0.0, of
  `DEFAULT_UPDATE_MEMORY_PROMPT`, `get_update_memory_messages`, `remove_code_blocks` and `extract_json`, with their
  SHA-256 values, and `parse_update_reply`, which reads a reply as the package does (whole reply after
  remove_code_blocks must be JSON, else no events and the reply counts as malformed; items without text skipped;
  UPDATE and DELETE use the item's id exactly as given, unknown ids skipped; NONE changes nothing).
- `llm/llm_backend.py`: Mem0-style (`LLMMem0`) sends the released update message verbatim (retrieved memories as
  `{"id": "0", "text": ...}` in retrieval order, new facts = the generator's facts, a stated design control that
  isolates the write step), with the package's reply limit of 2,000 tokens (greedy decoding = temperature 0), no
  background rules, and reads the reply with `parse_update_reply`. Earlier, a malformed reply added all new facts;
  now, as in the package, it changes nothing (still counted in `bad_json`). KernelWrite (model decides the writes)
  keeps its own prompt, 256-token limit and parser (`_write_project`, unchanged); option scoring and all other
  systems are unchanged (checked against commit dbdd752 with the mock model). The mock model answers the released
  message. `prompt_hash()` also covers the released prompt.
- `llm/package_check_mem0.py`: both sides now send the released update message; per message it also logs the
  package's extracted facts (read as the package reads them), whether they match the facts given to the
  re-implementation (same literal by the template parser, or same text up to case and punctuation), and malformed
  replies per side; JSON format is not enforced on either side (in-process endpoint; no vLLM). Mock options
  `--malformed-every` (tests only). `llm/package_check_summary.py`: agreement on messages whose facts match (write
  step alone) beside the main rate (the naming rule uses the main rate); malformed replies per side.
- Tests: `llm/test_reading.py` checks the released prompt (SHA-256 and against the installed package), the reply
  reading, the 2,000-token limit, and that every other system is identical to commit dbdd752 on the mock;
  `llm/test_package_check.py` adds fact matching and planted malformed replies.
- `slurm/trial_qwen3_8b.slurm`: `SYSTEMS` selects systems (default all).


## 23 December 2026 (write-window flag for the bounded-window statement; exact-reasoner suite rerun)
- `run_suite.py`: new function `window_flags` and new last column `kernel_outside_window` in every exact-reasoner
  CSV: True when some kernel of the store (for the input) lies entirely outside the write window (disjoint from it),
  for the systems that record a write window (Mem0-style and its variants, KernelWrite); empty for the others,
  like `covered`. This is the quantity of the bounded-window statement (any decider: such a write cannot both accept
  the input and leave the store consistent); `covered` (every kernel inside the window) is a different quantity.
  Requested by the proof audit (Paper/proof_audit/Proof_Audit.md, result 6). No other column, generator, system or
  check changed; the real-model code (llm/) does not use run_suite.py.
- `test_window_flag.py` (new): unit cases including a kernel only partly outside the window; a planted wrong
  definition is caught; generated cases (seeds 3000-3001) through eval_case: KernelWrite never flags, a flagged
  write always fails success or consistency, never together with full coverage; systems without a window give None.
  ALL PASS on the laptop.
- `compare_result_folders.py` (new): row-by-row comparison of two result folders by key, plus summary, diagnostic
  and tables.
- Rerun of the whole exact-reasoner suite on the laptop into `results_repro_v3/` (Python 3.10.12, PYTHONHASHSEED=0,
  4 workers; test_logic and test_case_determinism passed first; per-part times in `results_repro_v3/runtime.log`;
  sum of wall times 1,689 s including diagnostic and analysis, about 28 min). Compared with `results_repro_v2/`: every shared value of every CSV
  identical (9 files, 196,552 rows, keys matched one to one), diagnostic.json and all five tables byte-identical;
  summary.json differs only in the 15th-16th significant digit of three `shown` means (row order of the merged
  parts differs: 3 parts of main instead of 2). `results_repro_v2/` is unchanged.

## 23 December 2026 (reporting rule for malformed decisions; main-run arrays on gpu-h200 prepared, not submitted)
- `llm/table6.py`: no run or system is excluded any more (reporting rule decided 23 December 2026): the 5%
  unparsed-answer exclusion, the `added_excluded` column and the H6 "excluded" label are removed; added rates and
  H6 labels are always computed. The unparsed counter stays as a check: unparsed answers in rows read by option
  scoring must be 0 and are otherwise listed as a problem (also in the new `table6_checks.json`); rows read by
  generation (robustness check) report them descriptively. Malformed decisions stay in `malformed_decision_pct`,
  per system and model. New column `read_mode`.
- `llm/trial_check.py` (new): the trial health check. Fails only on unparsed answers above 0% under option scoring,
  KernelWrite (model decides the writes) malformed decisions above 5%, or missing or duplicated rows (with
  `--systems` for a trial of some systems only); prints every system's malformed decisions as reported values and
  the model seconds per case (input of the array time formula).
- `slurm/trial_qwen3_8b.slurm`: the inline pass/fail block (5% for every system) is replaced by
  `llm/trial_check.py`. The running trials 4332439 and 4332497 are not affected (ARCC2 is not pulled until they end).
- `llm/test_h6.py`: the planted "excluded" model becomes "planted-unparsed": its H6 label is computed as usual and
  the unparsed answers are reported as a failed check; no exclusion column. ALL PASS.
- `llm/test_trial_check.py` (new): mock trial (five systems, debugging seed 2000, TF-IDF retriever) and planted
  copies (Mem0-style 40% malformed passes and is reported; KernelWrite 10% malformed fails; an unparsed answer under
  option scoring fails and is listed by table6; unparsed answers under generation pass; a missing or duplicated row
  fails; a Mem0-only trial passes with `--systems Mem0-style`). ALL PASS. test_sharding, test_array and
  test_reading still ALL PASS.
- `llm/plan_array.py` (new): time limit and task count of the main-run arrays from trial timings:
  N = TASKS x P, n_max = ceil(210 / N), wall = n_max x c x s(P), --time = wall x 1.5 + 0.5 h (whole hours up);
  c = model seconds per case summed over the five systems, s(P) = P unless measured.
- `slurm/array_qwen3_8b_minilm.slurm`, `slurm/array_llama31_8b_minilm.slurm`: gpu-h200 for every main run of the
  model; `--time`, `--array` and `TASKS` are marked placeholders (sbatch rejects them, and a guard stops the job if
  TASKS is not a number) until filled from the trial timings. Not submitted.
