# Evidence for the manuscript

Run these commands on CPU from the companion root. The first replays the archived results. The second checks **all 30 tables and five figures** in this edition of the paper.

```sh
python benchmarks/paper_evidence/verify.py
python benchmarks/paper_evidence/verify.py --tex paper/DGME-paper.tex --json table-results.json
```

The archive and the optional JSON output use the earlier 28-table layout. Of the 536 quantities recalculated in that layout, 25 were duplicate binary and four-bit counts that now appear only once. With `--tex`, the verifier maps the archived results to the current tables, checks the three differences and six interval bounds in Table A8 against the routed-model scorecard, and runs a [supplementary check](supplement.py) for Tables 1 and E2.

The manuscript check compares numeric cells, row and column headings, training draws and highlighted results. It also checks the shared contest score beneath Table B1 and the markings in all five figures.

In the index below, a **recount** starts from individual outcomes. A **summary** starts from a measured point estimate, fit receipt, energy measurement or already-calculated interval. A **refit** starts from model weights and training inputs. The published draws and artifacts determine which of these operations a reader can repeat. The main coding studies reuse some of the same tasks and fits across tables.

| Exhibit | What can be checked | Evidence or additional entry point |
| --- | --- | --- |
| 1 | Passes and differences by draw for donor and matched random selection on 24 private functions. | [Paired grades at 512 and 2,048 tokens](../panel_checks/donor24.csv.gz), [aggregates at 256 and 1,024](supplement.json) |
| 2 | Counts for ordinary DGME, two-step DGME and same-site LoRA on all four Python panels, including the 4,096-token contest continuation. | [48-problem regrading](../rival_update/README.md#regrade-the-archived-35b-answers), [16-function grade replay](../rival_update/README.md), [placement records](../panel_checks/README.md), supplemental contest and rival verdicts |
| 3 | Passes for each method and token limit on 128 private functions, one parent and three fitted draws. The paired analysis resamples functions within domain. | [Private coding ledger](../evidence/private-code.csv), [paired analysis](../../analysis/paired.py) |
| A1 | Equal-rank passes for public MBPP, the private 32-function subset, both sequence draws and both integer panels. | [Public records](../evidence/public-code.csv), supplemental private32, sequence and integer panels |
| A2 | Public and private passes across ranks and decoding budgets in the displayed training draws. | [Public coding ledger](../evidence/public-code.csv), [private short-cap ledger](../evidence/private-short.csv), supplemental private32 panel |
| A3 | Equal-program reference accuracy and log loss, the 16-function continuation through 2,048 tokens and passes on each 24-function draw. | [16-function ledger](../evidence/rank-budget.csv), supplemental reference_59 and sequence panels |
| A4 | Passes and capped answers on the fresh 24-function sequence test. | Supplemental fresh_sequence panel |
| A5 | Passes on both 96-function integer panels, including every archived cap. Each program faced 1,089 input pairs. | Supplemental integer_initial and integer_new panels |
| A6 | HumanEval+ and private rank-one pass counts for each of the same three training draws. | Supplemental humaneval and rank_one_private panels |
| A7 | DGME and single-site LoReFT passes, discordant cases and task-clustered intervals at two caps. The native runner supports the tested prompt intervention. | [LoReFT replication](../loreft/README.md) |
| A8 | On the routed Qwen3 30B, recount passes and token-limit stops, then average the answer and fitting times. The 48 parent answers are counted once. Each edit has 144 answers from three fits. DGME and same-site LoRA both include the shared feature capture in their fit times. The benchmark replay also reconstructs the three task-paired intervals. | [Second MoE coding replication](../second_moe/README.md) |
| B1 | Private 24-function fit variants and the harder 24-problem contest, including the extended contest outcomes. | [Donor and placement ledgers](../panel_checks/README.md), supplemental protected, rival_private24 and contest_4096 panels |
| B2 | Accuracy and mean answer time from per-generation records. Fit time from three fitted-adapter receipts per method and panel. | [Rank-16 two-step trials](../rival_update/README.md), site_fitting_seconds in the supplementary summaries |
| B3 | Paired wins and losses and gain in percentage points on both panels. The dedicated replay calculates the registered intervals. | [Paired two-step analysis](../rival_update/replay.py) |
| B4 | Pass counts by draw and by difficulty. | [Public LeetCode grades](../rival_update/external-grades.csv.gz), [task roster](../rival_update/external.json) |
| B5 | Timings and throughput. Original placement arms use verified clock summaries. For two-step DGME and the fit with a retention penalty, throughput is total steps divided by total generation seconds. | [Placement checks](../panel_checks/README.md), supplemental fit clocks and generation records |
| B6 | Passes before and after fallback, plus extra calls on 24 functions. If any of four fresh checks fails, the parent gets one call at the same token limit. | Supplemental fallback panel. The hidden tests and the generated candidate programs remain with the author. |
| C1 | Correct choices for five methods on 2,560 binary decisions in each of three models. | [Original binary procedure](../binary.md), supplemental eight-task binary panels |
| C2 | Paired gains over same-site LoRA for ordinary and two-step DGME on the questions in Table C1. Group counts reproduce the bootstrap for ordinary DGME. | [Binary replay](../binary.md), supplementary paired contrast summaries and per-model verdicts |
| C3 | Two-choice ARC accuracy across selectors and 16 fits, plus individual and both-order repair accuracy on 96 Python questions. | Supplemental selector, repair_choice and repair_both panels |
| C4 | Original methods use the four task-level counts in each order and the recorded board-energy and time measurements. Two-step DGME has one aggregate per order. | dense_four_tasks in the supplementary summaries |
| C5 | Original and rotated four-choice accuracy, including all-rival and strongest-rival losses at ranks 1 and 3. | [Public ARC native refit, scoring and pinned inputs](../arc/README.md), supplemental arc_rotation panel |
| C6 | Five spelling-transfer experiments. The table uses aggregate counts and denominators from the independently replayed upstream archive. The companion implements the constrained rank-one writer. The five native training/evaluation jobs require the original archive. | [Binary writer](../../method/binary.py), spelling_transfer in the supplementary summaries |
| C7 | IFEval passes per prompt and instruction, NeuBAROCO conclusions and groups under two answer protocols, and exact-answer arithmetic. | Supplemental ifeval, syllogism_fixed, syllogism_groups and arithmetic panels |
| D1 | Paired-label and first-token accuracy, label loss, teacher matches and off-task KL after pruning. | Supplemental pruning_task and pruning_retain panels. See [pruning and healing](../healing/README.md) for the fitting protocol |
| D2 | NF4 passes at both limits on eight functions, including the unedited parent and four rank-16 edits. | [Four-bit grade ledger](../panel_checks/README.md), supplemental two-step QDGME outcomes |
| D3 | BF16 passes at both limits on the same eight functions. | [Placement records](../panel_checks/README.md), supplemental two-step DGME outcomes |
| D4 | Fit clocks, recovery of F24, net pass-rate gain and gain per GiB of NF4 weights plus one adapter. Bytes are divided by 2³⁰. | [Registered quantization comparisons](../panel_checks/README.md), quant_cost in the supplementary summaries |
| E1 | Passes by budget and draw, and the number of 1,024-token answers that triggered repetition. | [LP fitter](../../method/lp.py), supplemental lp_35b panel |
| E2 | Early stops, steps saved and grade changes in a replay of 128 answers and 48 pairs of live decodes. | [Replay totals](supplement.json), [live stopping](#live-repetition-stopping), [paired decodes](../../analysis/repetition-pairs.csv) |

| Figure | Source and interpretation |
| --- | --- |
| 1 | Binary and code supervision schematic. The four displayed questions illustrate the selector. The [method guide](../../METHOD.md) and [CPU example](../../method/example.py) implement the fitting steps. |
| 2 | Private clustered pass-rate differences and intervals plus empirical cumulative completion events on the 64 shared public functions. The verifier checks the interval bars, estimate positions, and every step in each public curve. The rank-16 public trace ends at 1,024. |
| 3 | Recorded unscaled singular values for the three fitted ranks. The verifier applies the published half-dose, checks each plotted ordinate and identifies the corresponding rank by marker. |
| 4 | Recounted IFEval prompts, six-answer-order syllogism groups and exact-answer arithmetic. All three models use the same denominator in each row. Table C7 also reports a separate, fixed-order syllogism evaluation. |
| 5 | Four measured completion and repeat events in rescued rank-one answers. The verifier checks both endpoints and their numerical labels on each timeline. The [repeat detector](../../analysis/repetition.py) can be applied to a token trace. The private text and original full trajectories are excluded. |

## File formats

[observations.json](observations.json) stores numeric measurement series indexed by anonymous observations within each study. A series with `indices` covers the listed subset. Other series cover every observation in order. Fit-specific answers count separately when indicated in the study name or series key. The 48 external problems in the LoReFT comparison yield 144 problem/draw observations. A first-token verdict, an all-tests pass and a group of three valid conclusions are distinct units.

[summaries.json](summaries.json) stores named aggregate and cost records, including the measured singular spectrum and plot events. [receipts.json](receipts.json) pins the two local evidence files and the routed-model outcome and fit ledgers, alongside the source exports. [collect.py](collect.py) documents the projection of original records into the release format. Authors with the original archive can regenerate the two data files and their receipts with `python benchmarks/paper_evidence/collect.py ORIGINAL_STUDY_ROOT EMPTY_DIRECTORY`. The paper's historical checkouts and private grading material are required for that operation. [reference.json](reference.json) preserves the comparison values, row identities and numeric cells of the earlier 28-table edition. In `summaries.json`, the historical key `figure2` holds the singular values for Figure 3 and `figure3` holds the data for Figure 2.

[supplement.json](supplement.json) gives passes by draw at 256 and 1,024 tokens for Table 1 and separate public and private replay totals for Table E2. Its `ledger_sha256` fields identify the original study ledgers. The [donor manifest](../panel_checks/manifest.json) also records the digest of the published grade file.

Running the replay requires no model download or GPU. It does not rerun Transformer inference, re-execute private programs, or independently measure hardware timings. Those are distinct reproduction goals with their own entry points and input requirements above.

## Which answers caught up by 1,024 tokens?

Each row of [donor-pairs.csv](donor-pairs.csv) counts pairs of answers to the same function on the same training draw. The first three columns say which fits passed at each cutoff. In all seven pairs where only the donor fit passed at 512 tokens, both passed at 1,024 and 2,048. Of the two early wins for random selection, one persisted at both later cutoffs.

The verifier checks the joint outcomes at 512 and 2,048 tokens against the [individual grades](../panel_checks/donor24.csv.gz) and the totals at 1,024 against the [draw counts](supplement.json). The intermediate outcomes come from grading the prefixes. The grader accepts a passing program even if the answer has yet to end.

## Live repetition stopping

Run `python analysis/repetition.py` from the companion root to replay the [48 paired decodes](../../analysis/repetition-pairs.csv). The rank-one DGME edit of Qwen3.6-35B-A3B answered 24 integer-sequence problems under each of two fixed training draws. Both policies used greedy decoding, batch size one and a 2,048-decision cap. The run order alternated by task and reversed between draws. Elapsed generation time includes prompt prefill and the live detector. The clock excludes tokenization, merging and grading.

The ordinary decoder took 1,358.6 seconds over 23,310 decisions. Live stopping took 955.2 seconds over 16,356 decisions. It stopped six answers at the first qualifying repeated block. Both policies passed the same 37 of 48 evaluations. The ledger contains task and draw identifiers, stopping reasons, decisions, seconds and pass outcomes. It projects the `dgme1` rows of the source execution ledger `research/replicate-loop-35b/coding.csv` (SHA-256 `dc5e1cde9f5264618633c797b99dd8628cda183a1b6359213efc18f895e9b7cb`). The [detector](../../analysis/repetition.py) implements the corresponding exact-token rule.

## Token limits on the contest panel

In the original 24-problem contest run, 45 of 216 answers reached 2,048 decoding decisions. None of those 45 triggered the exact repetition rule. The [contest grades](../evidence/contest.csv) give the stop reason for every answer. To repeat the token-level check, prepare the [original contest archive](../README.md#external-35b-contest-benchmark) and run the following command from the companion root.

```sh
python analysis/repetition.py --contest-export run/reference/work/external35b/export
```

The check verifies the recorded file hashes and examines only the original capped traces. The later continuation through 4,096 tokens is scored separately in Table B1.

## Correct programs lost at 2,048 tokens

Run `python analysis/parent_comparison.py` to compare DGME with the unedited models in Tables 3 and A8. A loss is one problem and training draw for which the parent passed and rank-16 DGME failed. All 22 such losses on the 35B private functions and all 11 on the 30B LeetCode panel ended with the model's end token. These comparisons use different problems. An end token rules out truncation by the decoder but does not identify the cause of the wrong answer.
