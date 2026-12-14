# Original binary comparison

Table C1 gives correct answers after four successive rank-one edits in the forward order on each of two panels. Table C2 gives paired differences from same-site LoRA. Each model answered 320 questions per task, 2,560 in total. The model chose the answer token with the higher logit and took the first on a tie. This replay covers the unedited model, fixed hinge, same-site LoRA 1 and ordinary DGME 1. The [paper evidence check](paper_evidence/README.md) also covers two-step DGME.

## Reproduce the paired comparison on CPU

With NumPy installed, run this command from the repository root.

```sh
python benchmarks/binary.py
```

The script recomputes all four scores and the paired bootstrap intervals from [public counts](binary-counts.json). The file omits question text, identifiers, source names and individual predictions. The columns **DGME only** and **LoRA only** count questions for which exactly one of ordinary DGME and same-site LoRA was correct.

| Grafted model | DGME only | LoRA only | DGME minus LoRA in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Arete-27B | 59 | 67 | −0.31 | [−1.33, 0.65] |
| Qwen3.6-35B-A3B | 243 | 131 | +4.38 | [2.85, 5.91] |
| Qwen3-30B-A3B-Instruct-2507 | 194 | 113 | +3.16 | [1.55, 4.76] |

Each model has eight task records in study order. For each task, `correct` stores the total for each method. The paired score of one question is +1 for a DGME-only success, −1 for a LoRA-only success and zero otherwise. Each row of `patterns` holds five integers `[n0, n1, d0, d1, count]`. The first pair gives the number of questions with each reference label in a source group. The next pair gives the summed paired score for each label. The final integer counts source groups with exactly those four values.

Groups with the same four values contribute identically to a bootstrap draw. The script samples these patterns in proportion to their counts, retaining all questions from each sampled group. Where each source contributes just one question, it samples separately within each label. Each label has equal weight within a task and all eight tasks have equal weight. The 100,000 replicates use the original random streams. The intervals measure variation across evaluation sources with the fitted weights fixed.

## Check the original margins

Holders of the original archive can also regenerate the counts from the signed logit margins.

```sh
python benchmarks/binary.py DGME-binary-original-eight-replay-private.zip
```

The optional argument also accepts the original evidence directory. The scorer checks all ten input hashes, verifies that the methods used the same questions and labels, and compares the reconstructed counts with the public file before replaying the bootstrap. This extra check requires the private inputs.

## Original native fitting programs

The historical study workspace contains the sibling directories `arete-replication/` and `arete-breadth/`. In the first directory, `runner.py` fits the primary Arete arms, `matched-lora/matched_runner.py` fits the matched Arete LoRA controls, `moe-transfer/run_moe.py` fits the shared-expert 35B, and `moe-routed-only/run_routed.py` fits the routed-only 30B. These scripts use the native dense or expert-specific write sites and the historical donor planner. Each supports `--help`. A full refit needs the historical checkout, frozen panels including training and development examples, pinned parent helpers and the original donor and grafted checkpoints. The compact ZIP supplies the inputs for scoring saved predictions.

For the shared-expert 35B, the original coordinator first verifies every checkpoint shard and records fingerprints for its fitting worker. It then fits, scores and repeats the registered cost measurements. Run it from inside `arete-replication/` with the historical GPU environment active, the physical GPU UUID in `CUDA_VISIBLE_DEVICES`, and the donor checkpoint at the path expected by the pinned helpers. Set `SHARED35_CHECKPOINT` to the verified grafted model and `RUN_DIR` to a new directory outside the archive.

```sh
mkdir -p "$RUN_DIR/panel-a/run" "$RUN_DIR/panel-b/run"
python moe-transfer/run_moe.py --mode all --parent-dir ../arete-breadth \
  --target "$SHARED35_CHECKPOINT" --panel-dir panel-a --output "$RUN_DIR/panel-a/run"
python moe-transfer/run_moe.py --mode all --parent-dir ../arete-breadth \
  --target "$SHARED35_CHECKPOINT" --panel-dir panel-b --output "$RUN_DIR/panel-b/run"
```

The four historical CLI entry points and parent-helper manifest were checked locally. The CPU replay above uses their recorded outputs. The native fitting example requires the original GPU environment.
