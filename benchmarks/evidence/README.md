# Paired outcomes

The CSV files contain executable pass/fail verdicts or four-choice correctness, with one anonymous identifier per task within each file. The manifest binds them to the frozen protocol and source ledger or scored report. No private prompts, tests, responses, model weights or answer keys are included.

| File | Test sample | Comparison | Endpoint |
| --- | --- | --- | --- |
| private-code | 128 private Python functions in four domains, three fixed training draws | DGME 16, attention LoRA 16 and shared unedited 35B | 256, 512, 1,024 and 2,048 generated decisions |
| private-short | The same 128 functions and the same three draws | DGME versus attention LoRA at ranks 8 and 16, plus shared parent | 256 decisions |
| public-code | 64 public Python functions, one training draw | DGME versus attention LoRA at ranks 8 and 16, plus parent | 256, 512 and 1,024 decisions |
| rank-budget | Table A2, 16 Python functions, one fixed fit per method | DGME versus attention LoRA at ranks 8 and 16, plus parent | 256, 512, 1,024 and 2,048 decisions |
| contest | 12 Medium and 12 Hard LeetCode problems, two training draws | DGME 16, attention LoRA 8 and 16, same-site LoRA 16, shared parent | 2,048 decisions |
| lp-choice-r1 and lp-choice-r3 | The same 96 ARC-Challenge questions, three training draws | Ordinary and linear-program readers with one or three allowed writers, plus shared parent | Highest-scoring offered answer |
| lp-size-r3 | A second set of 96 ARC-Challenge questions, three training draws | Ordinary, raw LP, Frobenius-matched LP and shared parent | Highest-scoring offered answer |
| lp-code | Eight held-out Python functions, one training draw | Ordinary and raw LP at rank ceiling eight, plus parent | 512 decisions |

A coding pass means the extracted program passed every registered execution check at that budget. `eos` denotes a natural stop, and `limit` denotes exhaustion of the budget. A capped answer can pass if it already contains a complete correct program. On the four-choice panels, `stop` and `steps` are empty and `stratum` identifies the answer-position group used for resampling.

At the 256-token limit on the 128 private functions, the ledger counts 248 rank-16 DGME failures that reached the cap. Inspection of their original responses found 245 with an opening code fence and no closing fence. Regrading after appending the closing fence recovered four passes. This diagnosis uses the author-held responses and fixtures. The ledger reports the original grades. The [training-reference audit](../rival_update/README.md#reference-program-checks) identifies which draws included MBPP/780.

Rank is per updated matrix. The conventional 35B LoRA writes to query and value projections in the attention layers. Same-site LoRA and coding DGME write to the output matrix in the final shared expert. Gains count a paired success unique to the first method and losses count a paired success unique to the comparator. The underlying function is the sampling unit across fits.

`private-short` overlaps `private-code` at rank 16 and 256 decisions. The two LP choice-rank files share tasks. Each pair of panels measures a change in rank or budget on the same sample. Outcomes from the eight-function LP generation pilot belong to the 0.6B model.

The longer budgets in `rank-budget` were chosen after the 512-token results. Nine DGME generations were extended after reproducing all 512 saved token IDs. Answers that had already stopped retain their grades. The unedited and attention LoRA controls use the original longer generations. The replay reports matched gains and losses at every budget.
