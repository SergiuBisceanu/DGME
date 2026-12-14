# What can be reproduced

The [paper evidence index](benchmarks/paper_evidence/README.md) maps each exhibit to its records. From the repository root, run `python benchmarks/paper_evidence/verify.py --tex paper/DGME-paper.tex`. This checks the manuscript against the bundled observations and measurements. It does not execute generated code or measure GPU time.

## Binary classification

The [grouped counts](benchmarks/binary-counts.json) reproduce the original rank-one DGME versus same-site LoRA comparison on eight tasks and three models. Run `python benchmarks/binary.py` to recover the scores, paired wins and losses, and confidence intervals. The [binary guide](benchmarks/binary.md) explains how source groups enter the bootstrap. Checking the counts against the original logits still requires the retained archive.

## Coding panels

A **problem** is a test prompt with a fixed set of grading cases. A **draw** selects training programs for one fit. An **evaluation** applies one fitted model to one problem. In comparisons with three draws, 48 problems give 144 evaluations per edit. A second token limit on the same response is another score for that response. It is not an independent sample. The parent answers each problem once. The paired analyses reuse that answer across draws and keep the draws together when resampling problems.

| Panel | Included | Needed to execute answers again |
| --- | --- | --- |
| [35B, 24 private functions](benchmarks/panel_checks/README.md) · Table 1 | Donor and matched random selection over three draws, with paired grades at 512 and 2,048 tokens and totals at 256 and 1,024 | Author-held programs, prompts and tests |
| [35B, 128 private functions](benchmarks/evidence/private-code.csv) · Table 3 | Paired grades by function, draw and token limit | Author-held programs, prompts and tests |
| [35B, 48 LeetCode problems](benchmarks/rival_update/README.md#regrade-the-archived-35b-answers) · Tables 2 and B2–B4 | 432 answers for DGME, two-step DGME and same-site LoRA at 512 and 2,048 tokens | Public test split, tokenizer and pinned CPython WASI runtime |
| [35B, same 48 problems](benchmarks/loreft/README.md) · Table A7 | 144 additional LoReFT answers paired with the same 144 DGME answers | Same public inputs and runtime as Table 2 |
| [30B, same 48 problems](benchmarks/second_moe/README.md) · Table A8 | 480 answers across the parent and three edits, with verdicts at 2,048 tokens | The same tests and runtime, with the 30B tokenizer |
| [35B, 24 contest problems](benchmarks/README.md#external-35b-contest-benchmark) · Table B1 | Original grades and continuation outcomes | Separate author archive |
| [35B, 59 public and 69 private functions](benchmarks/README.md#repeat-the-mixed-study-of-59-public-and-69-private-functions) · Table E2 and Figure 5 | Repetition counts, steps saved and four example timelines | Separate author archives |
| [35B, 24 sequence problems](benchmarks/paper_evidence/README.md#live-repetition-stopping) · Table E2 | 48 pairs of live decodes, with stop reasons, steps, times and grades | Author-held programs, prompts and tests |

The 48-problem comparisons share 4,316 test cases. The scripts rebuild those cases from a pinned public source. The three trace files hold 1,056 distinct evaluation records. The 35B records have two verdicts per answer and the 30B records have one, giving 1,632 scored endpoints. A program may recur across records. Treat decoded answers as [untrusted code](SECURITY.md) and use the isolated grader. The repository excludes model weights, private test fixtures and the upstream LeetCode prompt and test corpus.

## Training inputs and scope

The [training pool](benchmarks/rival_update/train.json.gz) contains 128 adapted MBPP programs. The [donor annotations](benchmarks/rival_update/donor.json.gz) record positions selected before fitting. The [reference audit](benchmarks/rival_update/README.md#reference-program-checks) identifies the affected training draws for MBPP/780, which handles only pairs, and the whitespace convention for MBPP/800. Keeping these historical targets intact makes the original fits reproducible. A corrected pool belongs in a separately labeled replication.

Outcome ledgers are sufficient for many paired comparisons. Some historical measurements survive only as recorded summaries. The [evidence index](benchmarks/paper_evidence/README.md) distinguishes those from individual outcomes. For a full CPU study from public model weights and test inputs, use [ARC-Challenge](benchmarks/arc/README.md).

[Attribution and source terms](NOTICE) · [Current distribution terms](LICENSE)
