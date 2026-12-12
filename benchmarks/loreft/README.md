# Single-site LoReFT and DGME at rank 16

This directory reproduces Appendix Table A6. Both methods used Qwen3.6-35B-A3B and the same three 64-program draws from MBPP. They answered 48 public LeetCode problems with greedy decoding. Each of the 144 evaluations per method passes only when the program passes every registered test for that problem. The primary limit was 2,048 decoding decisions. The 512-decision result grades a prefix of the same trace. EOS consumes one decision.

## Reproduce the table on CPU

From the repository root, install the companion and run:

```sh
python -m pip install .
python benchmarks/loreft/replay.py
```

| Token limit | DGME passes | LoReFT passes | Only DGME | Only LoReFT | DGME lead in percentage points, paired 95% interval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | **59** | 43 | 22 | 6 | +11.1 [4.2, 18.8] |
| 2,048 | **83** | 43 | 42 | 2 | +27.8 [19.4, 36.8] |

The replay checks the stored problem-by-draw outcomes and recomputes 20,000 percentile bootstrap replicates, resampling whole problems within Easy, Medium and Hard strata. The intervals condition on these three training draws and this LoReFT configuration.

## Grade the original answers independently

The original generated token IDs for both methods are included. Restore the 4,316 test cases using the public dataset and obtain the pinned tokenizer and WASI grader as described in the [external benchmark instructions](../rival_update/README.md). Place the pinned CPython WASI archive alongside its extracted directory. The grading environment requires NumPy, tokenizers and wasmtime 51.0.0.

```sh
python benchmarks/rival_update/inputs.py LeetCodeDataset-test.jsonl inputs
python benchmarks/loreft/replay.py --fixtures inputs/grading/fixtures.json \
  --tokenizer /path/to/snapshot/tokenizer.json --wasi-dir wasi
```

This mode decodes all 288 native answers, executes the two token budgets in the isolated guest, and checks all 576 pass indicators against the release. A repeated code string on the same task needs only one execution. Different tasks are graded separately. Programs are never executed by the host interpreter.

## Refit LoReFT

Follow the same model and runtime setup as the [external DGME benchmark](../rival_update/README.md). The original run used a single 96 GB RTX PRO 6000 Blackwell, PyTorch 2.15.0+cu132, Transformers 5.22.2 and CUDA 13.2. The reference fitter applies the intervention at the final prompt token after decoder block 20, counting from zero. The low-rank map is `h + Q (W h + b − Qᵀ h)`, with 16 orthonormal columns in Q. The fit minimizes cross-entropy over every reference token and EOS, averaged first within each program. The frozen parent receives no weight updates. The intervention runs once on the prompt, with later generation using the ordinary decoding cache. [Wu et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/75008a0fba53bf13b0bb3b7bff986e0e-Abstract-Conference.html)

```sh
CUDA_VISIBLE_DEVICES=0 python benchmarks/loreft/refit.py --model /path/to/snapshot \
  --prompts inputs/prompts.json --out loreft-run --hours 3
python benchmarks/loreft/replay.py --new-fit loreft-run \
  --fixtures inputs/grading/fixtures.json --tokenizer /path/to/snapshot/tokenizer.json --wasi-dir wasi
```

The runner compares learning rates 0.001 and 0.004 on the first draw with the same initialization and ordering. The lower mean reference loss on 12 separate MBPP programs selects the rate for all draws, with ties going to 0.001. The reported mean losses were 0.4272 at 0.001 and 0.4144 at 0.004. The replay verifies the selection from the 24 per-program losses in `validation.json`. It uses two epochs, batches of four, seed 188 and zero weight decay. Each optimizer step and finished prediction is checkpointed. Restart with the same output directory and wall-time allowance. Five minutes of the allowance are set aside for finishing and export; an incomplete run does not receive a full-panel score. The final grading command compares the new fits against the released DGME traces and reports the measured result even if the new hardware or software yields different predictions. To regenerate DGME too, use the external benchmark's generation and grading commands and compare its DGME task/draw outcomes with those in `outcomes.json`.

```sh
python benchmarks/loreft/test_loreft.py
```

The CPU tests verify the intervention formula, gradient propagation from a later answer token, equivalence of cached and full-prefix decoding on a small Qwen model, preservation of the frozen parent, and optimizer-step restart.

## Data and attribution

`traces.json` contains generated answer token IDs, public task IDs, training-draw labels, method, stopping reason, decoding steps and elapsed seconds. It contains no prompts, reference solutions, grading cases, or model weights. `outcomes.json` contains paired pass indicators in registered problem/draw order and the manuscript scores. `protocol.json` pins the inputs and native run. The intact model, tokenizer, underlying LeetCodeDataset and adapted MBPP training pool retain their original terms and attribution. Model and upstream dataset revisions, MBPP attribution, and test reconstruction are listed in the [shared benchmark documentation](../rival_update/README.md). The LoReFT implementation follows Wu et al. and uses the frozen fitter from the study.
