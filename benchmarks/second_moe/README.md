# Rank-16 editing on a second public mixture of experts

Appendix Table A7 uses Qwen3-30B-A3B-Instruct-2507, a 48-layer model that routes each token to eight of 128 experts. The 48 LeetCode problems and 4,316 execution tests are the ones used for the 35B comparison. Each of three new training draws supplied the same 64 MBPP reference programs to DGME, attention LoRA and same-site LoRA. The unedited model generated one answer per problem. The experiment produced 480 answers on one RTX PRO 6000 Blackwell.

## Reproduce the table from the exported grades

From the companion root, use Python 3.11 or later with NumPy installed.

```sh
python benchmarks/second_moe/replay.py
```

| Method | Passes | Pass rate | Capped answers | Mean fit, s | Mean answer, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unedited | 27/48 | 56.25% | 2 | — | 16.9 |
| DGME 16 | 76/144 | 52.78% | **5** | **6.1** | **17.5** |
| Attention LoRA 16 | 54/144 | 37.50% | 25 | 57.1 | 21.3 |
| Same-site LoRA 16 | **81/144** | **56.25%** | **5** | **6.1** | 19.0 |

Bold marks the best value among edited models in each column, including ties at the precision shown. Fit times average the nine records in [fits.json](fits.json) within method. Each DGME or same-site LoRA fit is charged the full measured time to capture its draw's activations. All training draws reuse the same checkpoint. Answer times include prompt processing and autoregressive generation with physically merged weights. EOS consumes one decoding decision. None of the cap-limited answers passed all tests.

DGME gained 24 paired passes and lost two against attention LoRA. Its 15.28-point advantage had a family-adjusted interval of 5.56 to 27.08 points. Against both the parent and same-site LoRA it gained six and lost eleven. The adjusted intervals were −13.19 to 5.56 points and −12.50 to 4.86 points, respectively. Parent comparisons reuse the observed parent outcome in each of the three paired draws. The replay averages pass differences within each problem and resamples whole problems within difficulty 20,000 times. It reports descriptive 95% intervals and Bonferroni-adjusted 98⅓% intervals for the three prespecified contrasts. These intervals condition on the three fitted draws.

## Regrade the 480 generated answers

Obtain the pinned LeetCodeDataset test JSONL and the CPython WASI bundle as specified in the [shared grading instructions](../rival_update/README.md). Place the original WASI ZIP alongside its unpacked directory. Obtain the tokenizer for the 30B revision specified in [model-pins.json](model-pins.json). The original grader used NumPy, tokenizers and wasmtime 51.0.0.

```sh
python benchmarks/second_moe/prepare.py LeetCodeDataset-test.jsonl inputs30
python benchmarks/second_moe/replay.py \
  --fixtures inputs30/grading/fixtures.json \
  --tokenizer qwen30/tokenizer.json --wasi-dir wasi
```

The first command reconstructs the original prompts and test cases. It recomputes the three draw memberships and the donor spans from the shared MBPP source pool and donor records. It verifies all four prepared input files against their registered hashes. The second command decodes the archived token IDs, executes the programs in the WASI guest and compares each verdict with the archived grade. Identical answers to the same problem share one execution. The package carries no benchmark test cases or upstream problem statements.

## Refit the three editors and generate new answers

Use the public model at revision `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`. Put only the model and tokenizer files listed in [model-pins.json](model-pins.json) in the model directory. Install the project and its native dependencies. The measured runtime used PyTorch 2.15.0+cu132, Transformers 5.22.2, CUDA 13.2, BF16 weights, SDPA and grouped expert matrix multiplication. The worker verifies every model file and the native tokenization of all prompts and marked training positions.

```sh
python -m pip install '.[native]'
python -c 'import time; print(time.time() + 23.75 * 3600)' > deadline.txt
CUDA_VISIBLE_DEVICES=0 python benchmarks/second_moe/run.py \
  --model qwen30 --inputs inputs30 --out run30 --deadline "$(cat deadline.txt)"
python benchmarks/second_moe/replay.py --new-fit run30 \
  --fixtures inputs30/grading/fixtures.json \
  --tokenizer qwen30/tokenizer.json --wasi-dir wasi
```

For a restart use the original deadline and output directory. The worker checkpoints optimizer steps and individual predictions. A single problem with one draw and all four methods supplies the first matched comparison. Each problem contributes ten evaluations across the three draws, including the single unedited answer. The replay checks each fit's identity, rank, deployment scale and parameter counts before scoring all 48 problems. It reports the new scores and paired differences among methods. Run the archived replay above to compare them with the original study.

DGME fits a rank-16 update tied across the final layer's routed expert output projections. Its writer comes from the donor-marked margin gradient. Its regularized reader uses margin 2 and ridge multiplier 0.03. It deploys at half dose. Same-site LoRA trains both factors of the same tied update by cross-entropy, with the original 1.125 deployment multiplier. Attention LoRA trains query and value factors at all 48 attention layers and deploys at unit scale. Both LoRA arms use two epochs, batches of four programs and AdamW at 0.0002. Equal rank corresponds to 45,056 factor entries at the tied site and 6,684,672 across attention. DGME optimizes 12,288 reader entries.

The three saved draws cover 113 distinct programs from the 128-program pool. Sixteen did not occur in the three earlier 35B training draws. [Data registration and draw overlap](protocol-data.json) · [Native configuration](protocol.json) · [Archive checksums](receipts.json)

The local tests exercise the paired inference, an altered study ledger, exact parent restoration, cached greedy decoding, and recovery after interruption.

```sh
python benchmarks/second_moe/test_replay.py
python benchmarks/second_moe/test_fit.py
python benchmarks/second_moe/test_worker.py
```
