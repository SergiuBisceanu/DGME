# Two-step DGME on Python

Tables 2 and B2–B4 compare three rank-16 edits to the final shared-expert output matrix of Qwen3.6-35B-A3B. The archived name for [two-step DGME](../../METHOD.md#refresh-the-competing-token) is *rival-update DGME*. Each fit generates one answer per problem. A pass requires the submitted function to return the required values on every registered case.

## Replay the reported comparisons

From the companion root, install the project with `python -m pip install .`. These commands require NumPy and work on a CPU.

```sh
python benchmarks/rival_update/replay.py private
python benchmarks/rival_update/replay.py external
```

Each completed study ships its `*-grades.csv.gz` ledger and a matching results manifest. The program checks the ledger digest, recovers paired totals and discordant outcomes for every contrast, and verifies all six reported intervals. `private` covers 16 author-written functions with 96 withheld cases each. The private prompts and cases remain with the author. `external` covers 48 functions from the published LeetCodeDataset test split. Its 4,316 retained cases were withheld from fitting and generation. They can be reconstructed from the public source.

A block is one function, three training draws and three methods. A frozen greedy trace supplies the 512- and 2,048-decision endpoints. EOS consumes one decision. A complete program that passes at a cap earns credit even when the generation hit that cap. At 2,048 decisions the two primary contrasts compare two-step DGME with ordinary DGME and with same-site LoRA. The analysis averages paired differences over draws within each function and resamples functions within their registered strata. The two primary intervals use 97.5% coverage each. Other intervals use 95%. This inference conditions on the three training draws.

| Method at rank 16 | Private, 512 tokens | Private, 2,048 tokens | LeetCode, 512 tokens | LeetCode, 2,048 tokens |
| --- | ---: | ---: | ---: | ---: |
| Ordinary DGME | 32 | 41 | 59 | **83** |
| Two-step DGME | **33** | **42** | **60** | 78 |
| Same-site LoRA | **33** | 39 | 56 | 72 |

Entries count passing evaluations out of 48 on the private panel and 144 on LeetCode. At 2,048 tokens on LeetCode, ordinary DGME gained 15 passes and lost four against same-site LoRA, a difference of 7.64 percentage points (descriptive 95% interval 2.08 to 13.19). Updating the rival raised the private count by one and lowered the external count by five relative to ordinary DGME.

## Regrade the archived 35B answers

This study and the LoReFT comparison share 48 problems, three training draws and the same ordinary DGME answers. [The additional records](external-traces.json.gz) contain the 144 same-site LoRA answers and 144 two-step DGME answers. [The shared records](../loreft/traces.json) contain the 144 ordinary DGME answers and 144 LoReFT answers. Each record contains a public task ID, training draw, method, token IDs, decoding steps, stop reason and elapsed seconds.

**Check the records without executing the answers.** The following command uses the Python standard library. It checks the hashes, problem and draw identities, token ranges, stopping rules, timing records and agreement on the shared DGME grades.

```sh
python benchmarks/regrade_35b.py
```

**Run the answers against the tests.** This takes a CPU and the following three inputs. Keep the tests separate from the model. Read [Safe execution](../../SECURITY.md) before grading.

1. Save the [pinned LeetCodeDataset test split](https://huggingface.co/datasets/newfacade/LeetCodeDataset/tree/215604aeed660029df7de2fea5a4d7b6ed476a08) as `LeetCodeDataset-test.jsonl`. The input builder checks its hash, reads literal test arguments and expected values, then verifies each reconstructed prompt and set of cases.
2. Obtain [tokenizer.json](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/tokenizer.json) from the registered model snapshot. Regrading needs no model weights.
3. Save `python-3.13.15-wasi_sdk-24.zip` from the [CPython WASI release](https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.13.15) as `grader-python-3.13.15.zip`. The installer verifies SHA-256 `67e1c32a85d5e0600c0939f5fd4023ca0127f1a9e81f5499697467bda67af78d` before unpacking into a new directory. Keep the ZIP beside the directory. The grader checks every runtime file before use.

```sh
python -m pip install 'wasmtime==51.0.0' 'tokenizers==0.23.3'
python benchmarks/rival_update/prepare_wasi.py wasi
python benchmarks/rival_update/inputs.py LeetCodeDataset-test.jsonl inputs
python benchmarks/regrade_35b.py --fixtures inputs/grading/fixtures.json \
  --tokenizer /path/to/snapshot/tokenizer.json --wasi-dir wasi
```

The grader decodes each answer at 512 and 2,048 decisions and compares all 1,152 verdicts individually. Identical source text for the same task shares one execution. A different task always uses its own tests. The command stops on any discrepancy.

## Refit the three editors

For new predictions, obtain the complete [35B snapshot](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7). `training.json` pins the model and runtime. Install `python -m pip install '.[native]'` with the registered software versions (PyTorch 2.15.0+cu132, Transformers 5.22.2, CUDA 13.2). The original run used one 96 GB RTX PRO 6000 Blackwell. Only `prompts.json` goes to the inference machine.

```sh
CUDA_VISIBLE_DEVICES=0 python benchmarks/rival_update/generate.py external \
  --model /path/to/snapshot --prompts inputs/prompts.json --out run --hours 18
```

The first eight greedy decisions provide a timing sample. The final ten minutes are reserved for copying receipts and predictions. The runner writes fit receipts, optimizer checkpoints, token IDs, elapsed times and a digest for each completed block. Repeating the command resumes under the original absolute deadline. Each edit is temporarily merged into a copy of the same matrix. The runner checks that it has restored the original weights before the next method. Different hardware or numerical libraries can change a greedy choice at close logits.

Return the run directory to the grading machine. Use the same reconstructed tests and verified WASI runtime as above, with NumPy installed.

```sh
python benchmarks/rival_update/grade_run.py --run run --prompts inputs/prompts.json \
  --fixtures inputs/grading/fixtures.json --tokenizer /path/to/snapshot/tokenizer.json \
  --wasi-dir wasi --out reproduced-grades.csv
```

## Fits and data provenance

Before grading any programs, `grade_run.py` checks all nine fit records against the registered source order, projection, rank and deployment scale. Each refreshed edit must identify the ordinary edit for its own draw. The grader hashes each fitted adapter once and compares every prediction with that digest.

`training.json` gives the six ordered 64-program draws. For each external draw, sort all source IDs by the SHA-256 digest of `external-rival-35b-v1:<draw>:<source ID>` encoded in UTF-8, and keep the first 64. The three external draws use 111 distinct sources from the original 128-program pool. Their pairwise overlaps in the order listed are 26, 36 and 31. The three methods share the exact same draw in each comparison. The external fits are newly trained and use the deployment settings fixed in the preceding private study. The pilot development panel selected a positive rival step and LoRA scale for the head-to-head comparison. Its separately registered guarded choice kept ordinary DGME on a development tie. `private.json` preserves both decisions.

Ordinary DGME fits the selected token margins using a rank-16 edit, a target margin of 2 and a ridge penalty calibrated on the same captured activations. It deploys the edit at half strength. Two-step DGME starts there, finds the current strongest incorrect token at each selected reference prefix and differentiates the squared margin shortfall through the final normalization. It moves by 0.125 times the deployed edit's norm and projects back to rank 16 within the original norm bound. Same-site LoRA trains two factors on the full reference tokens by cross-entropy, using seed 188, AdamW at 0.0002, batches of four and two epochs. The deployment scale is 1.125. The exact numerical and decoding routines live in `kernels/`, with original source digests in `kernels/lineage.json`.

`train.json.gz` contains adapted prompts and reference programs from Austin et al.'s Mostly Basic Python Problems, licensed under CC BY 4.0. The adaptations add the callable signature and domain clarifications and normalize reference line endings. `donor.json.gz` records the frozen transfer from donor token positions to recipient token positions, including EOS. Reusing these files isolates the edit comparison from a second round of source selection. [MBPP at the registered revision](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Reference-program checks

The shared pool contained 128 distinct MBPP training programs. Each passed its original source assertions and added edge cases (398 assertions of each kind). A separate check compared the archived targets with the MBPP+ v0.2.0 reference implementations wherever the release covered a training task. The implementations agreed on 188 of 189 base inputs across 59 programs and on 5,990 of 6,095 additional inputs across 58. Both sources descend from MBPP.

Two tasks account for every disagreement. MBPP/780 asked for componentwise sums of tuples, but its reference unpacked exactly two coordinates. It raised an exception on 63 external inputs. This target appeared in one of the three training draws for the 128 private functions (seed 2188), two of the three 35B LeetCode draws and none of the three 30B draws. A separate panel of 59 public and 69 private functions used a corrected training pool. On MBPP/800 the local target followed its prompt by removing all whitespace. The external reference retained some whitespace and gave different answers on 43 inputs. All edited methods within a draw trained on the same references. The study did not isolate the effect of MBPP/780 on scores.

To inspect the exact archived target and its use in the private and LeetCode panels, run this from the companion root:

```sh
python3 - <<'PYCODE'
import gzip
import json
import random
from pathlib import Path

root = Path("benchmarks")
shared = root / "rival_update"
with gzip.open(shared / "train.json.gz", "rt") as source:
    programs = json.load(source)["programs"]
print(next(row["target"] for row in programs if row["id"] == "mbpp-780"))
all_draws = json.loads((shared / "training.json").read_text())["draws"]
external = json.loads((shared / "external.json").read_text())["draws"]
routed = json.loads((root / "second_moe/draws.json").read_text())
for seed in (188, 1188, 2188):
    ordered_ids = [row["id"] for row in programs]
    random.Random(seed).shuffle(ordered_ids)
    print("Private 35B", seed, "included" if "mbpp-780" in ordered_ids[:64] else "absent")
print("LeetCode 35B", [seed for seed in external if "mbpp-780" in all_draws[seed]])
print("LeetCode 30B", [seed for seed, roster in routed.items() if "mbpp-780" in roster])
PYCODE
```
