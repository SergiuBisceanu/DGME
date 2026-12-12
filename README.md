# DGME · Donor-guided margin editing

**Sergiu Alexandru Bîsceanu** · [Cloudbase Solutions](https://cloudbase.it/about-2/)

[Paper (PDF)](paper/DGME-paper.pdf) · [LaTeX source](paper/DGME-paper.tex) · [Method and implementation](METHOD.md) · [Evidence for every table and figure](benchmarks/paper_evidence/README.md)

DGME fits a low-rank change to the final feed-forward projection of a language model. On the 35B model, this changes one matrix. On the routed 30B model, the same change applies to every final-layer expert. A **donor model** selects labeled questions or marks tokens it finds difficult to predict in reference programs. The **grafted model** supplies the activations and output weights for the fit. Training uses the answers in the dataset. At inference the edited model runs on its own.

For a decision between two labels, their output weights determine one direction in the hidden state. DGME fits how far to move in that direction for each input. For code, the reference token and its strongest rival can change at every position. DGME takes up to the requested number of directions from the gradient of the margin loss, then solves a convex fit for their coefficients. The implementation supports rank one, eight, sixteen and other ranks up to the dimensions of the chosen matrix.

## Check the paper

From the repository root, one command verifies the printed tables and figures using the included records. It requires Python 3.11 or later and runs without a GPU, model weights or network access.

```sh
python benchmarks/paper_evidence/verify.py --tex paper/DGME-paper.tex
```

The [evidence index](benchmarks/paper_evidence/README.md) identifies which entries come from individual answers and which come from recorded summaries. [Data and access](DATA.md) lists the inputs needed to execute the tests again.

## Coding results

Each count gives the number of answers that passed every execution test. Within a panel, the rank-16 methods used the same three draws of 64 training programs. Each fitted model answered every problem once. The 30B replication used fresh draws. Bold marks the higher score among the two edits in each row.

| Model and test set | Token cap | DGME passes | LoRA placement | LoRA passes |
| --- | ---: | ---: | --- | ---: |
| 35B · 128 private functions | 256 | 130/384 | Attention | **232/384** |
| 35B · 128 private functions | 2,048 | **343/384** | Attention | 239/384 |
| 35B · 48 LeetCode problems | 2,048 | **83/144** | Same site | 72/144 |
| 30B · same 48 LeetCode problems | 2,048 | **76/144** | Attention | 54/144 |
| 30B · same 48 LeetCode problems | 2,048 | 76/144 | Same site | **81/144** |

At 2,048 tokens DGME gained **27.1 percentage points** over attention LoRA on the private 35B panel (paired 95% interval 20.1 to 34.1). On the public 30B panel it gained **15.3 points** (adjusted interval 5.6 to 27.1). The unedited checkpoints were evaluated once per problem and passed 115/128 and 27/48, respectively. The 35B LeetCode study compared edited models only. The reported intervals resample problems while keeping their training draws together.

**Placement and cost.** On Qwen3.6-35B-A3B, DGME updates the final shared expert’s output projection. Same-site LoRA trains both low-rank factors at that projection. Attention LoRA trains query and value projections in ten layers. On the 35B LeetCode panel, DGME and same-site LoRA took 8.7 and 64.7 seconds per fit after loading and token selection. Both generated about 16.6 tokens per second. On Qwen3-30B-A3B-Instruct-2507, the single-site methods share one update across the final layer’s routed experts. Both fitted in 6.1 seconds, compared with 57.1 for attention LoRA across all 48 layers.

### When to use DGME

DGME is a good candidate when you need several edits to a loaded model, can access the final feed-forward projection and have labeled examples or reference programs. On the 35B, the rank-16 factors stored 40,960 entries, one fiftieth of the tested attention LoRA adapter. The time to fit an edit and the time to generate an answer measure different costs.

Test at the token limit you plan to serve. On the private 35B panel the lead changed hands between 256 and 512 tokens. Among the 124 evaluations that only attention LoRA passed while DGME hit the 256-token limit, DGME passed 110 at 2,048. Include the unedited checkpoint and a LoRA fit at the same projection when choosing an edit. The [paired analysis](analysis/paired.py) reports all four measured budgets.

## Fit an edit on CPU

From the directory containing `pyproject.toml`, install the package with Python 3.11 or later. This example creates synthetic feature data, fits a rank-16 edit and writes its two factors to an NPZ file.

```sh
python -m pip install .
dgme-example --save-cache example-features.npz
dgme-fit example-features.npz example-edit.npz --rank 16
```

For a model checkpoint, install the native dependencies with `python -m pip install '.[native]'`. Use `dgme-select` to choose reference positions, `dgme-capture` to collect the grafted model’s features, and `dgme-fit` to fit the update. The method guide lists supported architectures and shows how to apply the edit. The routed 30B benchmark supplies its own capture and fitting code. [Method guide](METHOD.md) · [30B benchmark](benchmarks/second_moe/README.md)

## Reproduce the results

Run these commands on CPU from the source checkout. They read the benchmark records included here. The first prints the paired differences and uncertainty intervals for Table 1. The next three replay the 35B same-site and LoReFT comparisons and the 30B replication.

```sh
python analysis/paired.py --study private-code
python benchmarks/rival_update/replay.py external
python benchmarks/loreft/replay.py
python benchmarks/second_moe/replay.py
```

| What to inspect | Where to start |
| --- | --- |
| The fitting algorithm and how to install an edit | [Fitter](method/fit.py) · [Binary update](method/binary.py) · [Feature capture](method/capture.py) |
| The second public MoE model | [30B replication, grades and test reconstruction](benchmarks/second_moe/README.md) |
| Same-site LoRA, rival updates and LoReFT | [35B comparison](benchmarks/rival_update/README.md) · [LoReFT replication](benchmarks/loreft/README.md) |
| Donor selection, placement and four-bit fits | [Paired benchmark results](benchmarks/panel_checks/README.md) |
| Binary classification, expert pruning and repetition | [Binary edits](benchmarks/binary.md) · [Pruning and repair](benchmarks/healing/README.md) · [Live stopping analysis](analysis/repetition.py) |
| A complete small-model fit and evaluation on CPU | [Public ARC-Challenge protocol](benchmarks/arc/README.md) |
| All other panels, including transfer and constrained updates | [Benchmark directory](benchmarks/README.md) · [Table and figure index](benchmarks/paper_evidence/README.md) |

The companion includes per-problem grades for paired analysis. The public LeetCode evaluation uses 4,316 scoring cases across the 48 problems. Its reproduction guides identify the pinned public inputs needed to execute the generated code. Regrading the private problems requires the author’s fixtures. The evidence index distinguishes results reconstructed from individual outcomes from historical measurements available in aggregate. The [reference-program audit](benchmarks/rival_update/README.md#reference-program-checks) records the affected training draws for one MBPP reference with an overly narrow input assumption.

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

## Attribution and terms

Sergiu Alexandru Bîsceanu developed DGME using computing resources at Cloudbase Solutions. This is a private review copy. The current [distribution terms](LICENSE) reserve rights in the original work. Upstream code, model and dataset attributions are listed separately. [License](LICENSE) · [Source notices](NOTICE)
