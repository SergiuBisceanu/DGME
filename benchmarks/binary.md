# Original binary comparison

The first binary table scores each grafted model on 2,560 questions, with four successive task edits in each of two panels. The forward sequence is the reported endpoint. The original replay covers the unedited checkpoint, fixed hinge, same-site LoRA 1 and DGME 1. The [paper evidence check](paper_evidence/README.md) also covers the rival-update row. At each position the native BF16 model scores the two answer tokens. A negative first-minus-second logit margin selects the second answer. A tie selects the first.

## Reproduce the table on CPU

With NumPy installed, run the following command from the `dgme` directory. The private archive `DGME-binary-original-eight-replay-private.zip` contains the two frozen test panels, eight model prediction files and their SHA-256 manifest. The same command accepts the original `arete-replication` directory or the study kit’s `inputs/archive` directory.

```sh
python benchmarks/binary.py DGME-binary-original-eight-replay-private.zip
```

The scorer checks all ten input hashes and verifies the question identities and labels across all arms. It returns correct answers, DGME-only and LoRA-only successes, the paired difference in percentage points, and the original 95% interval. Within each task, the bootstrap samples repeated source groups jointly and gives the two labels equal weight. Each of the eight tasks has equal weight in the final estimate. The 100,000 replicates use the study's registered random streams. These intervals describe variation across evaluation sources with the fitted edit held fixed.

| Grafted model | Unedited | Fixed hinge | Same-site LoRA 1 | DGME 1 | DGME minus LoRA in percentage points |
|---|---:|---:|---:|---:|---:|
| Arete-27B | 2,122 | 2,252 | 2,314 | 2,306 | −0.31 |
| Qwen3.6-35B-A3B | 1,808 | 2,086 | 2,025 | 2,137 | +4.38 |
| Qwen3-30B-A3B-Instruct-2507 | 1,859 | 2,174 | 2,080 | 2,161 | +3.16 |

We independently replayed the loose archive and the compact ZIP. Both reproduced the original counts, discordant pairs and interval endpoints for all three models.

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
