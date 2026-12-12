# Reproduce the benchmarks

Run these commands from the directory containing `pyproject.toml`. Use Linux or macOS for the archive runners that require POSIX file locking. The GPU recipes use Linux and CUDA. A **replay** computes statistics from saved verdicts. A **regrade** executes an already generated answer against its tests. A **refit** starts from the original model and training examples and produces new predictions.

| Goal | Start here | Required inputs |
| --- | --- | --- |
| Check all tables and figures against the manuscript | [Paper evidence index](paper_evidence/README.md) | Bundled records, the Python standard library and the standalone TeX file |
| Replay paired results across private coding functions, public functions, contest problems and LP studies | [Grade-ledger analysis](../analysis/paired.py) | Bundled anonymous outcomes |
| Regrade or refit the 48-problem external panels | [35B rival update](rival_update/README.md), [35B LoReFT](loreft/README.md), [30B routed MoE](second_moe/README.md) | For execution, the pinned external tests, tokenizer and WASI guest. For new predictions, the named checkpoint and native runtime. |
| Repeat a complete public experiment on a CPU | [ARC-Challenge](arc/README.md) | Public, pinned ARC-Challenge, Pythia-70M and Qwen3-0.6B-Base snapshots |
| Reproduce historical binary or private coding runs | [Binary comparison](binary.md) and the two private archive workflows below | Author-held files for the exact archived run |

The [evidence index](paper_evidence/README.md) identifies the source for each displayed result, including tables whose timing or interval estimates survive as summary measurements. For the manuscript audit, run `python benchmarks/paper_evidence/verify.py --tex paper/DGME-paper.tex`.

## Second public mixture of experts

The [48-problem routed Qwen study](second_moe/README.md) reproduces Table A7. The unedited model answered each problem once. Each of three rank-16 methods answered the same problems for three new draws of 64 MBPP training examples. The replay uses all 480 evaluations. It pairs the three draws within each problem and reports multiplicity-adjusted intervals for DGME versus each control.

## Rival update on external Python problems

The [rank-16 comparison](rival_update/README.md) contains the private pilot and the preregistered external replication. The external 35B study includes grades and refitting code for all three methods. Of those three, only ordinary DGME has archived answers for regrading. They appear in the LoReFT comparison, which reused them. The 30B study includes archived answers for all four methods. The external runner reconstructs its 48 prompts and 4,316 held-out checks from a pinned LeetCodeDataset release. Each block pairs all three methods on one problem across three new training draws. The replay script checks the reported pass counts and intervals from the exported grade ledger.

## Recorded donor, placement and NF4 comparisons

Run `python benchmarks/panel_checks/verify.py` for the six task-level ledgers and their 69 registered contrasts. The underlying rows include each decoding budget and distinguish a time-limited continuation from a natural stop. [Outcome definitions and pairing](panel_checks/README.md)

## Local matrix-product benchmark

Run `python benchmarks/linear_algebra.py --tinygrad --threads 1 --repeats 9 --json times.json` after installing the `kernels` extra. This checks two distinct inputs against FP64 NumPy and measures warm products at the dimensions of the initial gradient, rank-8 and rank-16 reader projections, and a rank-16 merge. JIT setup, host transfers and correctness checks occur outside the timed interval. The backends both receive contiguous inputs. End-to-end fit time also includes feature preparation, the eigensolver and convex optimization.

## Recalculate the coding and LP results

```sh
python -m pip install numpy
python analysis/paired.py
python analysis/paired.py --study private-code --json comparison.json
```

Each row in the [evidence directory](evidence/) records one anonymous task, method, draw and endpoint. The unedited model appears once per task and budget. A comparison pairs methods on the same task and draw. Confidence intervals resample tasks with their training draws kept together. The external study uses its registered 97.5% intervals for the unedited and same-site comparisons and 95% for attention LoRA. The eight-function LP generation pilot reports its paired counts. Read the [evidence guide](evidence/README.md) for panel sizes, controls and endpoint definitions.

The analysis checks the ledger digest, complete method-by-task coverage and termination records. Verifying the original execution verdicts requires the private cases. With access to the completed study tree, `python analysis/check_sources.py --source-root SOURCE` compares the published effects and intervals with their original summaries. `analysis/export_grades.py --source-root SOURCE --output DIRECTORY` rebuilds the anonymous ledgers. The [manifest](evidence/manifest.json) records the source paths and hashes.

## External 35B contest benchmark

The complete author archive `DGME-35B-external-coding-complete-private.zip` supplies the exact inputs, corrected reference programs, frozen donor selections, executable tests, WASI interpreter, study registration and original numerical routines. The archive is a separate access requirement. The released scripts contain no test fixtures or model weights. Obtain access to the archive to reproduce the registered comparison. Its SHA-256 is `465a63ef72ebc58cdd1d63a5b94d36f8e2138972f73b2a366d48a5e6d0d6baf7`.

### Analyze the recorded run

Use Python 3.12 on Linux or macOS. NumPy 2.3.5 reproduces the archived task-paired intervals. Executing saved Python answers requires Wasmtime 51.0.0. The archive supplies the pinned CPython 3.13.15 WASI guest. Generated programs run inside the guest.

```sh
python -m pip install 'numpy==2.3.5' 'wasmtime==51.0.0'
python benchmarks/external.py prepare --archive DGME-35B-external-coding-complete-private.zip --workspace run
python benchmarks/external.py replay --workspace run
python benchmarks/check.py --workspace run
python benchmarks/external.py replay --workspace run --regrade
```

`prepare` authenticates and unpacks the archive in a new directory. `replay` reads the saved predictions and verdicts, verifies the completed block membership, and recomputes `run/replay/recomputed/tasks.csv` and `summary.json`. With `--regrade`, it executes the saved responses on the registered fixtures using an empty grade cache and writes to `run/replay/regraded/`. Both modes require a byte-for-byte match to the recorded task table and summary. `check.py` runs a passing reference and a wrong answer in the guest. It also checks one-device admission, restart behavior, the registered fitting functions and the entire 216-row schedule with a synthetic decoder. Add `--optimizer` in an environment with PyTorch and SciPy to test interrupted optimizer-state restoration and the native merge on a tiny CPU model.

### Repeat training and generation

Use one allocated GPU and the native BF16 weights for `Qwen/Qwen3.6-35B-A3B`, revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`. The reference run used a single 96 GB-class NVIDIA RTX PRO 6000 Blackwell Server Edition with PyTorch `2.15.0+cu132`, CUDA runtime `13.2`, Transformers `5.22.2`, SDPA attention and grouped matrix multiplication for routed experts. The training environment also needs NumPy, SciPy, the Transformers tokenizer and safetensors. The loader verifies the local checkpoint against the frozen model-file hashes. GPU availability, wall time and exact sequences can vary across hardware and numerical-library builds.

```sh
# In the GPU environment, after preparing the same workspace
CUDA_VISIBLE_DEVICES=0 python benchmarks/external.py run --workspace run --checkpoint /models/Qwen3.6-35B-A3B

# In the grading environment, after the first complete block or after all 24 problems
python benchmarks/external.py score --workspace run
```

Use the device granted by the compute host. `run` starts from the original weights and fits four adapters on each of two complementary 64-program draws from the corrected MBPP pool. The unedited model runs once. Conventional LoRA targets the query and value projections in ten attention layers. Same-site LoRA and DGME target the final shared expert's down projection. The decoder uses greedy, non-thinking generation, batch size one and up to 2,048 decoding decisions. The identical 24 prompts yield 216 task-by-model predictions.

New data go in `run/fresh/`, separately from the evidence in `run/reference/`. Adapters and fit receipts are in `fresh/export/fits/`, prediction and completion receipts in `fresh/export/blocks/`, and graded tasks and contrasts in `fresh/scored/`. Running the same command after an interruption resumes verified optimizer steps and completed predictions inside the original window. DGME recomputes an unfinished capture. A fresh workspace creates a new experiment. The registered elapsed allowance is 12 hours with the final 20 minutes reserved for scoring and export. The launcher stops GPU work at the compute deadline and releases its process lock. CPU scoring can run concurrently in a separate process and can be repeated after later blocks close.

The first matched block has four problems. Later blocks have four if measured first-block generation totals at most 720 seconds, and two otherwise. Each closed block contains an unedited prediction and both draws of every fitted method for every problem. The registration, model configuration and version/timing records can be inspected under `reference/work/external35b/`.

## Optional checks with the original evidence archive

The commands in this section require the author’s historical study checkout. That checkout includes earlier analysis scripts, private inputs and run logs. For a self-contained verification of the released results, use the [manuscript checks](paper_evidence/README.md). Only run the following scripts on a trusted original checkout.

```sh
python -m pip install -r /path/to/evidence/requirements.txt
python benchmarks/paper.py --repo /path/to/evidence
```

| Profile | Evidence checked |
| --- | --- |
| `binary` | Dense and MoE sequential edits, mixed cues, continuation and historical fit plans |
| `coding` | 64-family confirmation, extended decoding, reference scaling, the 128-family study, rank and dose sweeps, training draws |
| `transfer` | Four-way choices, HumanEval transfer, IFEval and compressed-model healing |
| `decoding` | Repetition, first differing tokens, early stopping and measured time limits |

Use `--study coding` to run a single profile. Each historical script checks the released evidence at its recorded granularity. For example, anonymous pass flags reproduce paired comparisons on the private coding families. New model fits or the execution of the confidential programs require the original training and grading inputs. The external procedure above includes those inputs in its authenticated private archive.

## Repeat the mixed study of 59 public and 69 private functions

This is the mixed panel used in the rank-one repetition analysis. Table 1 covers a separate set of 128 private functions. Run `python analysis/paired.py --study private-code` to reproduce Table 1 from this checkout.

The six-state experiment has one unedited model, ordinary DGME, two registered DGME weighting controls, and conventional LoRA at ranks 8 and 16. The GPU worker reads the 128 training programs and evaluation prompts. The grader uses 128 held-out families, 59 public and 69 private, on the analysis machine. Each of the 32 blocks contains four families, all six models and identical token budgets. The primary outcome is passing all cases at 2,048 decoding decisions. The grader also returns results at 256, 512 and 1,024 decisions.

Prepare the external workspace first. Its frozen kernel is the original implementation of this six-state experiment. In addition, obtain the author archive `DGME-final-35B-private-export.zip`, SHA-256 `5bbf63498269c731eb8720995ae817e1bcd57e4056ee2d40631293e993d616ef`, and the `tokenizer.json` from the pinned Qwen checkpoint. The four registered grading dependencies are checked against the original grader receipt. The two sources in `benchmarks/frozen/` supply the original comparator for public tests and the fallback that reruns bounded groups of calls after a guest error. The analysis environment needs `tokenizers==0.22.2` in addition to the WASI dependencies above.

```sh
python -m pip install 'tokenizers==0.22.2'
python benchmarks/primary128.py prepare --workspace run --archive DGME-final-35B-private-export.zip --tokenizer /models/Qwen3.6-35B-A3B/tokenizer.json
python benchmarks/primary128.py regrade --workspace run --block 0
CUDA_VISIBLE_DEVICES=0 python benchmarks/primary128.py run --workspace run --checkpoint /models/Qwen3.6-35B-A3B
python benchmarks/primary128.py score --workspace run
```

`regrade` executes the saved programs and requires every graded row and block receipt to match the original, including partial-credit case counts at all four token budgets. Omit `--block` to regrade all 768 saved programs. `run` starts from the original weights, executes the archived native fitting and generation code and records fresh responses in `run/primary128/fresh/export/`. Each block can be graded as soon as its six states close. The terminal prints pass counts for each model, and `fresh/grading/grades/block-*.jsonl` contains the individual evaluations. The original allowance is 23 hours 50 minutes, including a 90-minute reserve for scoring and export. Restarting uses its original deadline and checkpoint directory. Allocate separate windows when repeating the two studies.

For the original eight-task binary comparison, see the [binary benchmark guide](binary.md). Run `python benchmarks/binary.py ARCHIVE` on the retained binary evidence tree.
