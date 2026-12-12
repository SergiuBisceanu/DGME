# Evidence for the manuscript

To verify the published results on CPU, run the following from the companion root. The first command checks the companion on its own. The second also checks the standalone TeX supplied with this edition.

```sh
python benchmarks/paper_evidence/verify.py
python benchmarks/paper_evidence/verify.py --tex paper/DGME-paper.tex --json table-results.json
```

The replay independently reconstructs 536 reported quantities across 28 tables. It reads anonymized observations, named aggregate measurements and the shared benchmark ledgers. Every reconstructed quantity is checked against its printed row and column. The TeX check also verifies the shared contest score beneath Table B1, the training-draw labels, and the placement of scores that span columns. It compares the remaining numeric cells, headings and highlighted results with the archived edition, rejects duplicate table labels and checks all five figures. Changing the manuscript snapshot alone cannot change a reconstructed result. Figures 2–5 can be typeset directly from the standalone TeX.

In the index below, a **recount** starts from individual outcomes. A **summary** starts from a measured point estimate, fit receipt, energy measurement or already-calculated interval. A **refit** starts from model weights and training inputs. The published draws and artifacts determine which of these operations a reader can repeat. The main coding studies reuse some of the same tasks and fits across tables.

| Exhibit | What can be checked | Evidence or additional entry point |
| --- | --- | --- |
| 1 | Passes for each method and token limit on 128 private functions, one parent and three fitted draws. The paired analysis resamples functions within domain. | [Private coding ledger](../evidence/private-code.csv), [paired analysis](../../analysis/paired.py) |
| 2 | Counts for ordinary DGME, rival-update DGME and same-site LoRA on all four Python panels, including the 4,096-token contest continuation. | [48-problem regrading](../rival_update/README.md#regrade-the-archived-35b-answers), [16-function grade replay](../rival_update/README.md), [placement records](../panel_checks/README.md), supplemental contest and rival verdicts |
| 3 | Equal-rank passes for public MBPP, the private 32-function subset, both sequence draws and both integer panels. | [Public records](../evidence/public-code.csv), supplemental private32, sequence and integer panels |
| 4 | Five methods on 2,560 binary decisions in each of three models. The anonymized observations reproduce the counts. Published group counts reproduce the paired bootstrap for ordinary DGME versus same-site LoRA on all three models. | [Original binary procedure](../binary.md), supplemental eight-task binary panels |
| 5 | Four-bit pass counts at both budgets. The observed recovery and fit-time records are shared with D2–D3. | [Four-bit grade ledger](../panel_checks/README.md), supplemental rival-QDGME outcomes |
| 6 | Raw passes, passes after fallback, and extra calls per arm and cap on 24 functions. We recompute fallback when fewer than four fresh checks pass. The parent is called at most once per answer. | Supplemental fallback panel. The hidden tests and the generated candidate programs remain with the author. |
| A1 | Public and private passes across ranks and decoding budgets in the displayed training draws. | [Public coding ledger](../evidence/public-code.csv), [private short-cap ledger](../evidence/private-short.csv), supplemental private32 panel |
| A2 | Equal-program reference accuracy and log loss, the 16-function continuation through 2,048 tokens and passes on each 24-function draw. | [16-function ledger](../evidence/rank-budget.csv), supplemental reference_59 and sequence panels |
| A3 | Passes and capped answers on the fresh 24-function sequence test. | Supplemental fresh_sequence panel |
| A4 | Passes on both 96-function integer panels, including every archived cap. Each program faced 1,089 input pairs. | Supplemental integer_initial and integer_new panels |
| A5 | HumanEval+ and private rank-one pass counts for each of the same three training draws. | Supplemental humaneval and rank_one_private panels |
| A6 | DGME and single-site LoReFT passes, discordant cases and task-clustered intervals at two caps. The native runner supports the tested prompt intervention. | [LoReFT replication](../loreft/README.md) |
| A7 | On the routed Qwen3 30B, recount passes and token-limit stops, then average the answer and fitting times. The 48 parent answers are counted once. Each edit has 144 answers from three fits. DGME and same-site LoRA both include the shared feature capture in their fit times. The benchmark replay also reconstructs the three task-paired intervals. | [Second MoE coding replication](../second_moe/README.md) |
| B1 | Private 24-function fit variants and the harder 24-problem contest, including the extended contest outcomes. | [Donor and placement ledgers](../panel_checks/README.md), supplemental protected, rival_private24 and contest_4096 panels |
| B2 | Accuracy and mean answer time from per-generation records. Fit time from three fitted-adapter receipts per method and panel. | [Rank-16 rival-update trials](../rival_update/README.md), site_fitting_seconds in the supplementary summaries |
| B3 | Paired wins and losses and gain in percentage points on both panels. The dedicated rival-update replay calculates the registered intervals. | [Paired rival analysis](../rival_update/replay.py) |
| B4 | Pass counts by draw and by difficulty. | [Public LeetCode grades](../rival_update/external-grades.csv.gz), [task roster](../rival_update/external.json) |
| B5 | Timings and throughput. Original placement arms use verified clock summaries. Rival and protected throughput divides total steps by total generation seconds. | [Placement checks](../panel_checks/README.md), supplemental fit clocks and generation records |
| C1 | Two-choice ARC accuracy across selectors and 16 fits, plus individual and both-order repair accuracy on 96 Python questions. | Supplemental selector, repair_choice and repair_both panels |
| C2 | Successive binary edits, same population as Table 4. | [Binary replay](../binary.md), supplementary paired contrast summaries and per-model verdicts |
| C3 | Original methods use the four task-level counts in each order and the recorded board-energy and time measurements. The rival arm has one aggregate per order. | dense_four_tasks in the supplementary summaries |
| C4 | Original and rotated four-choice accuracy, including all-rival and strongest-rival losses at ranks 1 and 3. | [Public ARC native refit, scoring and pinned inputs](../arc/README.md), supplemental arc_rotation panel |
| C5 | Five spelling-transfer experiments. The table uses aggregate counts and denominators from the independently replayed upstream archive. The companion implements the constrained rank-one writer; the five native training/evaluation jobs require the original archive. | [Binary writer](../../method/binary.py), spelling_transfer in the supplementary summaries |
| C6 | IFEval passes per prompt and instruction, NeuBAROCO conclusions and groups under two answer protocols, and exact-answer arithmetic. | Supplemental ifeval, syllogism_fixed, syllogism_groups and arithmetic panels |
| D1 | Paired-label and first-token accuracy, label loss, teacher matches and off-task KL after pruning. | Supplemental pruning_task and pruning_retain panels; see [pruning and healing](../healing/README.md) for the fitting protocol |
| D2 | BF16 and NF4 passes at both limits, including rival updates and the unedited parents. | [Quantization outcome replay](../panel_checks/README.md), supplemental rival precision subsets |
| D3 | Fit clocks, net pass-rate gain and gain per GiB of NF4 weights plus one adapter. Bytes are divided by 2³⁰. | [Registered quantization comparisons](../panel_checks/README.md), quant_cost in the supplementary summaries |
| D4 | Passes by budget and draw, and the number of 1,024-token answers that triggered repetition. | [LP fitter](../../method/lp.py), supplemental lp_35b panel |

| Figure | Source and interpretation |
| --- | --- |
| 1 | Binary and code supervision schematic. The four displayed questions illustrate the selector. The [method guide](../../METHOD.md) and [CPU example](../../method/example.py) implement the fitting steps. |
| 2 | Recorded unscaled singular values for the three fitted ranks. The verifier applies the published half-dose, checks each plotted ordinate and identifies the corresponding rank by marker. |
| 3 | Private clustered pass-rate differences and intervals plus empirical cumulative completion events on the 64 shared public functions. The verifier checks the interval bars, estimate positions, and every step in each public curve. The rank-16 public trace ends at 1,024. |
| 4 | Recounted IFEval prompts, six-answer-order syllogism groups and exact-answer arithmetic; all three models use the same denominator in each row. C6 also reports a separate, fixed-order syllogism evaluation. |
| 5 | Four measured completion and repeat events in rescued rank-one answers. The verifier checks both endpoints and their numerical labels on each timeline. The [repeat detector](../../analysis/repetition.py) can be applied to a token trace. The private text and original full trajectories are excluded. |

## File formats

[observations.json](observations.json) stores numeric measurement series indexed by anonymous observations within each study. A series with `indices` covers the listed subset; otherwise it covers every observation in order. Fit-specific answers count separately when indicated in the study name or series key. The 48 external problems in the LoReFT comparison yield 144 problem/draw observations. A first-token verdict, an all-tests pass and a group of three valid conclusions are distinct units.

[summaries.json](summaries.json) stores named aggregate and cost records, including the measured singular spectrum and plot events. [receipts.json](receipts.json) pins the two local evidence files and the routed-model outcome and fit ledgers, alongside the source exports. [collect.py](collect.py) documents the projection of original records into the release format. Authors with the original archive can regenerate the two data files and their receipts with `python benchmarks/paper_evidence/collect.py ORIGINAL_STUDY_ROOT EMPTY_DIRECTORY`. The paper's historical checkouts and private grading material are required for that operation. [reference.json](reference.json) stores the fixed comparison values, row identities, and numeric cells from the audited manuscript. It is separate from the archived observations.

Running the replay requires no model download or GPU. It does not rerun Transformer inference, re-execute private programs, or independently measure hardware timings. Those are distinct reproduction goals with their own entry points and input requirements above.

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

Run `python analysis/parent_comparison.py` to check Section 7. A loss is one problem and training draw for which the parent passed and rank-16 DGME failed. All 22 such losses on the 35B private functions and all 11 on the 30B LeetCode panel ended with the model's end token. These comparisons use different problems. An end token rules out truncation by the decoder but does not identify the cause of the wrong answer.
