# DGME · Donor-guided margin editing

**Sergiu Alexandru Bîsceanu** · [Cloudbase Solutions](https://cloudbase.it/about-2/)

[Paper](paper/DGME-paper.pdf) · [LaTeX](paper/DGME-paper.tex) · [Method](METHOD.md) · [Data](DATA.md) · [Evidence for each table and figure](benchmarks/paper_evidence/README.md)

**Can a small language model help train a larger one by choosing where it should learn?** In DGME, a donor model selects labeled questions or marks tokens it finds difficult to predict in reference programs. The training set supplies the answers. The model being edited supplies the activations and output weights. We fit a low-rank change to its final feed-forward projection and merge it into the model. The donor has no role at inference.

With Pythia-70M selecting the training positions, Qwen3.6-35B-A3B passed **56 of 72** evaluations at 512 tokens, compared with **51** for matched random selection (24 private Python functions, three training draws). Qwen finished five more answers with Pythia’s marks (62 versus 57), with six failures among the completed answers in each group. At the prespecified 2,048-token limit, random selection led by one pass (63 to 62). [Donor comparison](benchmarks/panel_checks/README.md)

On **48 LeetCode problems**, rank-16 DGME on the same model passed **83 of 144 evaluations** across three training draws. Rank-16 LoRA at the same projection passed 72. After model loading and token selection, the two implementations averaged **8.7 and 64.7 seconds per fit**, respectively. Both generated about 16.6 tokens per second.

## How the edit works

A token’s **margin** is its score minus the score of a competing token. With two fixed labels, the difference between their output vectors gives a single direction in which to move the hidden state. A learned **reader** sets the size and sign of that movement for each input.

![Figure 1. The donor marks questions q2 and q4, or tokens in a reference program. The binary edit shifts the prediction for q4 from B to A. The code edit fits up to r directions and is evaluated by running the generated program.](paper/figure-1.png)

In code, both the reference token and its strongest competitor change with the prefix. DGME finds up to *r* directions from the gradient of the margin loss, then fits their readers jointly by convex optimization. The [method guide](METHOD.md) derives the update and shows how to fit and merge it.

## Coding results

Each count gives the number of programs that passed every test. Each rank-16 method used three training draws of 64 programs and answered each problem once per draw. The methods shared draws within each panel. The 30B replication used new draws from the same training pool. Bold marks the better score between the two edits in each row.

| Model and test set | Token cap | DGME passes | LoRA passes | LoRA placement |
| --- | ---: | ---: | ---: | --- |
| 35B · 128 private functions | 256 | 130/384 | **232/384** | Attention |
| 35B · 128 private functions | 2,048 | **343/384** | 239/384 | Attention |
| 35B · 48 LeetCode problems | 2,048 | **83/144** | 72/144 | Same projection |
| 30B · same 48 LeetCode problems | 2,048 | **76/144** | 54/144 | Attention |
| 30B · same 48 LeetCode problems | 2,048 | 76/144 | **81/144** | Same projection |

At 2,048 tokens DGME gained **27.1 percentage points** over attention LoRA on the private 35B panel (paired 95% interval 20.1 to 34.1). On the public 30B panel it gained **15.3 points** (adjusted interval 5.6 to 27.1). The intervals resample problems, keeping the three draws together.

The unedited 35B solved 115/128 private functions. The unedited 30B solved 27/48 LeetCode problems. Each answered once per problem. The 35B LeetCode study compared edited models only.

### What changes the result?

**Token budget.** Attention LoRA led at 256 tokens on the private functions. DGME led at 512, 1,024 and 2,048. Of the 124 evaluations where attention LoRA passed and DGME ran out of tokens at 256, DGME passed 110 at 2,048. [Paired analysis](analysis/paired.py)

**Placement.** On the 35B, DGME changes the output projection of the final shared expert. Same-site LoRA trains both low-rank factors at that projection. The attention baseline trains query and value projections in ten layers. Its adapter stores 2,048,000 numbers, against 40,960 for DGME at the same rank.

**Feature reuse.** On the 35B, DGME captured features once and same-site LoRA recomputed them in each of two epochs. On Qwen3-30B-A3B-Instruct-2507, both methods shared one update across the final layer’s routed experts and reused cached features. Each averaged 6.1 seconds per fit including feature capture. Attention LoRA across all 48 layers took 57.1 seconds.

### When to use DGME

DGME is a good candidate when you need several small edits to a loaded model and have labeled examples or reference programs. Check the unedited model and LoRA at the same projection under your deployment token limit. Count both newly solved problems and previously correct answers the edit breaks. [Comparison with the unedited model](analysis/parent_comparison.py)

## Verify the paper

From the repository root, the following command checks the tables and figures against the bundled records. It needs Python 3.11 or later and runs without a GPU, model weights or network access.

```sh
python benchmarks/paper_evidence/verify.py --tex paper/DGME-paper.tex
```

The [evidence index](benchmarks/paper_evidence/README.md) distinguishes individual observations from historical summaries. [Data and access](DATA.md) lists the inputs needed to execute the tests again.

## Fit an edit on CPU

From the directory containing `pyproject.toml`, install the package with Python 3.11 or later. This example creates synthetic feature data, fits a rank-16 edit and writes its two factors to an NPZ file.

```sh
python -m pip install .
dgme-example --save-cache example-features.npz
dgme-fit example-features.npz example-edit.npz --rank 16
```

For a model checkpoint, install the native dependencies with `python -m pip install '.[native]'`. Use `dgme-select` to choose reference positions, `dgme-capture` to collect the grafted model’s features, and `dgme-fit` to fit the update. The method guide lists supported architectures and shows how to apply the edit. The routed 30B benchmark supplies its own capture and fitting code. [Method guide](METHOD.md) · [30B benchmark](benchmarks/second_moe/README.md)

## Reproduce the results

Run these commands on CPU from the source checkout. They read the benchmark records included here. The first command reports the paired differences and uncertainty intervals for Table 3. The second reconstructs the original binary comparison from grouped counts. The remaining commands replay the 35B and 30B Python results.

```sh
python analysis/paired.py --study private-code
python benchmarks/binary.py
python benchmarks/rival_update/replay.py external
python benchmarks/loreft/replay.py
python benchmarks/second_moe/replay.py
```

| What to inspect | Where to start |
| --- | --- |
| The fitting algorithm and how to install an edit | [Fitter](method/fit.py) · [Binary update](method/binary.py) · [Feature capture](method/capture.py) |
| The second public MoE model | [30B replication, grades and test reconstruction](benchmarks/second_moe/README.md) |
| Same-site LoRA, two-step DGME and LoReFT | [35B comparison](benchmarks/rival_update/README.md) · [LoReFT replication](benchmarks/loreft/README.md) |
| Donor selection, placement and four-bit fits | [Paired benchmark results](benchmarks/panel_checks/README.md) |
| Binary classification, expert pruning and repetition | [Binary edits](benchmarks/binary.md) · [Pruning and repair](benchmarks/healing/README.md) · [Live stopping analysis](analysis/repetition.py) |
| A complete small-model fit and evaluation on CPU | [Public ARC-Challenge protocol](benchmarks/arc/README.md) |
| All other panels, including transfer and constrained updates | [Benchmark directory](benchmarks/README.md) · [Table and figure index](benchmarks/paper_evidence/README.md) |

The public 48-problem benchmark includes **576 answers from the 35B** and **480 from the 30B**. Each answer is stored as a sequence of token IDs. Run `python benchmarks/regrade_35b.py` to check the four 35B methods against the recorded grades without executing any generated code. To run the programs against all 4,316 test cases, follow the [35B](benchmarks/rival_update/README.md#regrade-the-archived-35b-answers) or [30B](benchmarks/second_moe/README.md#regrade-the-480-generated-answers) instructions. Both use a separate WebAssembly runtime.

The private coding panels include per-problem grades for paired analysis. Running those programs again requires the author's fixtures. The [evidence index](benchmarks/paper_evidence/README.md) lists which results can be reconstructed and which survive as summary statistics. The [reference-program audit](benchmarks/rival_update/README.md#reference-program-checks) records the affected training draws for one MBPP reference with an overly narrow input assumption.

Read [Safe execution](SECURITY.md) before running downloaded models, archives or generated programs.

## Test the installation

Install from this directory in a fresh virtual environment. The verification script checks the installed sources, fits a small example and replays the benchmark records. Use the second pair of commands for the tests that also construct small transformer models locally.

```sh
python -m pip install .
python scripts/verify.py

python -m pip install '.[native]'
python scripts/verify.py --native
```

Reinstall after changing the implementation. The verifier compares installed source bytes with the checkout to catch an older copy on the Python path.

## Citation

Sergiu Alexandru Bîsceanu. *Donor-guided margin editing*. Research manuscript, 2026. [Citation metadata](CITATION.cff)

## Attribution and reuse

Sergiu Alexandru Bîsceanu developed DGME using computing resources at Cloudbase Solutions. The original paper, software and research material are available for public review with rights reserved. Third-party material retains its own terms, including CC BY 4.0 for the underlying MBPP examples. [Copyright and reuse](LICENSE) · [Sources and attribution](NOTICE)
