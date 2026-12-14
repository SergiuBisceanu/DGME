# Fitting and applying DGME

DGME uses a donor model to select supervision. The grafted model supplies the features and token contrasts used to fit its own weight update. For a binary task, the difference between the two answer-token output vectors determines a single writer. A coding edit can use several writers because the reference token and its strongest competitor change with the prefix.

## Quickstart

Install from this directory. The default installation needs Python 3.11 or later, NumPy and SciPy. It runs on CPU.

```sh
python -m pip install .
dgme-example --save-cache example.npz
dgme-fit example.npz rank16.npz --rank 16
```

The example fits the binary edit and coding ranks 1, 8 and 16 on numerical inputs generated from a fixed seed. It also fits two LP readers at rank 8. The columns give the requested rank, the realized rank of the stored update, the mean training hinge at unit dose and the update's Frobenius norm. Each of the eight synthetic programs contributes equal weight. Executable benchmark scores have their own [reproduction commands](benchmarks/README.md).

## Fitting a coding edit on a checkpoint

For donor selection, native feature capture and installation, install the model dependencies. The commands below use the installed entry points and local model checkpoints.

```sh
python -m pip install '.[native]'
```

The CPU test suite passed with Python 3.11.18, NumPy 2.4.6, SciPy 1.17.1, PyTorch 2.15.0 and Transformers 5.22.2. Earlier checks also used PyTorch 2.6.0 and Transformers 4.57.6. The 35B runs used PyTorch 2.15.0 with CUDA 13.2, Transformers 5.22.2, BF16 and grouped expert matrix multiplication. Use a Transformers build with native support for your checkpoint.

A training file contains `{"split":"train","programs":[...]}`. Each program has a unique string `id`, a user `prompt` and a verified reference `target`. The selector loads a local donor checkpoint and ranks the target tokens by reference-minus-best-other logit margin within four consecutive bands. It takes the lower half of each band, rounded up, transfers the selected character spans to the grafted tokenizer, and includes EOS. Both tokenizers must supply character offsets for the same reference text.

```sh
dgme-select --programs train.json --donor-model "$DONOR_MODEL" \
  --recipient-tokenizer "$GRAFTED_MODEL/tokenizer.json" --recipient-eos-id "$EOS_ID" \
  > selection.json
dgme-capture --model "$GRAFTED_MODEL" --programs train.json \
  --selection selection.json --out features.npz
dgme-fit features.npz edit.npz --rank 16
```

`DONOR_MODEL` and `GRAFTED_MODEL` are checkpoint directories. `EOS_ID` is the grafted tokenizer's EOS ID; the capture checks it against the tokenizer. The paper's coding donor was Pythia-70M. For the registered comparisons, use the frozen masks, training rosters and model revision supplied with the benchmark. The optional selector flag `--drop-equivalent-wrapper` uses a training-grader receipt for each reference before omitting its first token. The 35B capture uses the chat template, thinking disabled, the full training reference, and native EOS. Pass `--protocol protocol.json --draw A` to use a named training roster. Plain-text models accept `--prompt-format plain`. The base-model coding pilot used `--prompt-format python-prefix`, which appends two newlines and a Python opening fence. An explicit per-program position list in a registered draw is checked against the donor mask and retained exactly. The alternative `--content-positions 3` takes up to three evenly spaced noninitial positions from each donor mask and includes EOS. On CPU use `--device cpu --dtype float32`.

For the example in Section 1, look up `programs["mbpp-619"]` in the [donor annotations](benchmarks/rival_update/donor.json.gz) alongside the [reference program](benchmarks/rival_update/train.json.gz). Pythia marks positions 32 and 33 (`.` and `isd`). Both overlap position 28 in Qwen (`.isdigit`), so the fitter uses that position once. The indices are zero-based.

The capture adapter handles the final GPT-NeoX and dense Qwen3 MLPs, and Qwen3.5-family dense or sigmoid-gated shared-expert projections. For MoE it records the actual shared-expert gate on each prefix. To use another architecture, supply the cache below after verifying the normalization, output head and route to the edited projection in that architecture.

### Feature archive and fit

The fitter accepts an NPZ with one row per selected target position. In the paper, $x_i$ is the effective projection input, including its expert gate when present, and $s_i$ is the parent model's final normalization denominator. The archive key `x` stores $a_i=\frac{x_i}{s_i}$. NumPy pickle loading is disabled.

| Array | Shape | Meaning |
| --- | --- | --- |
| `x` | positions × projection input width | Normalized effective input $a_i$ |
| `d` | positions × projection output width | Native output-head row for the gold token minus the strongest competing row, adjusted by the normalization gain and centered for LayerNorm |
| `m` | positions | Parent logit gap for that token pair |
| `example` | positions | Integer reference-program ID. All selected rows of one program share one unit of weight |
| `weights` | positions | Optional per-position weights, nonnegative and summing to one within each program. The default gives the selected positions equal weight within a program |
| `binding` | scalar JSON string | Optional capture provenance. Native installation checks the target projection name, dimensions, dtype, normalization and original weight checksum |

For row weights $p_i$ and margin $M$, define $G=\sum_i p_i[M-m_i]_+d_i a_i^T$. The leading left singular vectors of $G$ form the columns of $U$. They maximize the initial rate of loss reduction among unit steps of the chosen rank. The subsequent fit optimizes the reader with those directions held fixed. For fixed $U$, the unique reader $C$ minimizes

$$
\frac{1}{2}\sum_i p_i[M-m_i-d_i^T U C a_i]_+^2+\frac{\rho}{2}\|C\|_F^2.
$$

The default margin is 2. The physical ridge is 0.03 times the weighted mean squared norm of the **rank-one** restricted features $(d_i^T u_1)a_i$. The fitter uses this same ridge at every requested rank on a given cache. For an independently registered physical coefficient, pass `--physical-ridge VALUE`. `--rank` accepts any positive integer through the smaller projection dimension. A numerically rank-deficient gradient can yield fewer writers. A zero gradient yields a zero update. Inspect `requested_rank`, `writer_rank` and `numerical_rank` separately. The last measures the factor product after FP32 storage and before installation. BF16 rounding of the merged matrix can change its numerical rank.

`dgme.method.fit.fit_token_edit` returns two FP32 factor arrays and a diagnostics dictionary. The L-BFGS reader fit takes place in float64. Its gradient gives a bound on optimization error of $\frac{\|\nabla L(C)\|^2}{2\rho}$. The certificate concerns the fixed-writer objective on training prefixes. Accuracy is measured separately by executing generated programs. The historical rank-one fit used a damped Newton solve for this objective. The portable solver uses L-BFGS at all ranks. If its first fit fails the bound, it solves the same objective in rescaled reader coordinates and checks the bound again. The objective and gap refer to the optimized FP64 reader before the factors are rounded for storage.

To find the writer directions, the fitter forms the smaller of $G^TG$ and $GG^T$. It retains a direction when the squared singular value relative to the leading one exceeds FP64 machine epsilon times the larger dimension of $G$. For a wide feed-forward layer this replaces an input-width-square eigensystem with an output-width-square one. A singular vector has an arbitrary sign, and equal singular values allow several orthonormal bases. If the two largest eigenvalues tie to numerical precision, the fitter computes a direct SVD of the gradient for every requested rank. This keeps the leading writer used for ridge calibration consistent across the rank sweep on a given system. Compare the subspaces and installed updates across implementations.

The default initial product uses NumPy BLAS. The optional tinygrad CPU implementation computes the same FP64 product by fusing a broadcast multiplication with its reduction. Install `python -m pip install '.[kernels]'` and pass `--gradient-backend tinygrad-cpu` to `dgme-fit` to use it on a real fit. All subsequent operations use the same solver. The [kernel benchmark](benchmarks/linear_algebra.py) times both implementations on shapes from the 35B study. [George Hotz’s description](https://geohot.github.io/blog/jekyll/update/2023/05/24/the-tiny-corp-raised-5M.html)

### LP-DGME

Let $C_0$ be the ordinary reader on this cache and let $g_i(C)=d_i^T U C a_i$ denote the fitted gap correction. Keep the stored writer basis $U$, target margin, examples and weights fixed. Fitting the raw LP reader first solves

$$
h_* = \min_{\|C\|_1\leq \|C_0\|_1}\sum_i p_i[M-m_i-g_i(C)]_+ .
$$

Here $\|C\|_1$ is the sum of absolute coefficients in this basis. Its value can change under a rotation of the writer basis. A second LP finds the smallest coefficient sum attaining $h_*$ within $10^{-7}$ in weighted hinge. The HiGHS solver checks the omitted columns in both stages. The returned certificate records the first minimum, final hinge, coefficient budget, and maximum remaining reduced-cost excess. The optional norm control rescales the raw reader to the ordinary update's Frobenius norm before the deployment dose. This rescaling generally changes the achieved hinge. An LP time limit ends the fit with an error when the certificates are incomplete.

```sh
dgme-fit features.npz ordinary.npz --rank 8
dgme-fit features.npz lp.npz --rank 8 --objective lp --lp-seconds 600
dgme-fit features.npz lp-norm.npz --rank 8 --objective lp_norm --lp-seconds 600
```

All three commands call `dgme.method.fit.fit_token_edit`. The LP outputs retain the ordinary optimization certificate under `ordinary_reference`. Use `raw_lp_certificate` for the LP optimality checks and `frobenius_norm`, `norm_scale` and `numerical_rank` for the edit actually stored. The ordinary squared-hinge objective and the LP's linear hinge have different scales.

### Refresh the competing token

Ordinary DGME selects each competing token from the unedited grafted model. That choice can change after the first fit. **Two-step DGME** scores the **same reference prefixes** again with the ordinary edit installed, then takes one step against the new highest-scoring wrong token at each selected position. The result still fits in a single edited matrix.

Let $h$ be the final residual before RMS normalization, $p$ its dimension, $s=\sqrt{\|h\|^2/p+\epsilon}$, $x$ the input to the edited matrix including the expert gate, and $d$ the reference-minus-rival output row multiplied by the learned normalization gain. The continuous margin is $m=d^T h/s$. The local derivative with respect to the edited matrix is

$$\nabla_B m=\left(\frac{d}{s}-\frac{m h}{p s^2}\right)x^T.$$

At ties the native scorer picks the lowest rival ID. With target margin $M$ and $n_g$ marked positions in program $g$, the descent direction for the squared shortfall is $G=\sum_g (1/n_g)\sum_{i\in g}[M-m_i]_+\nabla_Bm_i$. Starting from the **deployed** ordinary edit $B_0=\eta UC$, take the best rank-$r$ approximation to $B_0+\alpha\|B_0\|_F G/\|G\|_F$ by truncated SVD. Rescale if its Frobenius norm exceeds $\|B_0\|_F$. These constraints apply to the mathematical change before merging into the checkpoint dtype. We scored rivals with the native output head and differentiated the continuous RMS-normalized margin at the recorded residual. The paper's implementation uses a bias-free head and the last shared-expert projection. A zero gradient, step or initial edit preserves the ordinary factors and dose.

After `dgme-fit`, rerun capture with the ordinary edit and the same model, donor mask, roster and prompt format. For example, with the default chat format:

```sh
dgme-refresh --model MODEL --programs programs.json --selection selection.json --protocol draws.json --draw DRAW --base-edit ordinary.npz --base-dose 0.5 --step 0.125 --out refreshed.npz
```

A refreshed NPZ stores its deployment dose. Use `edited_model(model, 'refreshed.npz')` to install it directly on the original checkpoint. New native captures record a digest of the ordered prompt tokens, reference tokens and selected positions. The refresh checks that digest as well as the projection and training metadata. Older captures support the recorded count and metadata checks. If an ordinary fit stores explicit position weights, the refresh uses the same weights. The original weights are restored after capture. Use the same frozen checkpoint for both passes. A change to the output head can alter the rivals while leaving the projection checksum unchanged. Historical edits without stored weights use the registered uniform weighting when refreshed. The reported 35B fit times include a separate parent pass to count rival changes. The portable refresh skips that diagnostic pass. The pilot compared two selection rules. Both zero and a step of 1/8 passed all 12 development evaluations. The rule allowing zero retained the ordinary edit. The positive-only rule selected 1/8 for the external comparison.

### Native installation

At inference, the projection becomes $W+\eta U C$. The study used $\eta=0.5$. The context manager checks its target binding, merges into the native weight, and restores the original parameter when the scope ends. Use the same full checkpoint revision as for capture. The projection checksum covers the write site alone. Use the same model revision to keep all other layers fixed. For an external cache without a binding, inspect the factors with `numpy.load` and supply the correct installation site.

```python
from dgme.method.capture import edited_model

# model and tokens are the grafted model and its tokenized prompt.
with edited_model(model, 'edit.npz', dose=0.5):
    answer_ids = model.generate(**tokens, do_sample=False, max_new_tokens=2048)
```

## Original binary rank-one edit

`dgme.method.binary.fit_reader` fits a signed binary squared hinge on donor-selected examples. The supplied `features` are normalized grafted-model inputs, `margins` are first-answer minus second-answer gaps, and `labels` use +1 for the first answer and −1 for the second. `dgme.method.binary.write_direction` calculates the minimum-norm writer for a fixed answer contrast and can preserve earlier contrast directions. Its argument already includes the native normalization gain. For a single unprotected contrast $d$, the writer is $d/(d^T d)$.

```python
import numpy as np
from dgme.method.binary import fit_reader, write_direction

reader = fit_reader(features, margins, labels, target=target, multiplier=ridge_multiplier)
writer = write_direction(contrast, protected=previous_contrasts)
update = np.outer(writer, reader)
```

For the original donor policy, prepare one donor NPZ with `kernel`, `margins`, `labels`, `valid_labels` and `ids`. The kernel is the Gram matrix of the donor's normalized final projection inputs, in training order followed by validation order. Margins have the same ordering. Training uses 40 examples per class. Validation has its own binary labels. The reported comparisons used 32 validation examples. For both label arrays use zero for the first answer and one for the second. Store the 80 training IDs as NumPy strings. The donor compares four orderings on the validation examples and returns a nested roster with margin and ridge settings for each training budget.

For supported native models, `dgme.method.capture.binary_features(model, prompts, answer_tokens)` captures the features, margins, fixed contrast and site binding directly. Each prompt is the sequence of token IDs before the answer. Supply the two distinct next-token IDs for that model. For the donor, concatenate training and validation prompts and form `kernel = donor["features"] @ donor["features"].T`. For the grafted model, capture the training prompts and save these arrays with the training IDs and **signed** labels (+1 first answer, −1 second). Pass prior contrasts as optional rows of `protected`. The donor and grafted model can have different tokenizers and feature dimensions. They must agree on source identity and answer labels. New donor plans include the signed labels in ranked order. After matching the selected IDs, the binary fitter checks those labels against the grafted data. For older plans that contain only IDs and fit settings, verify label agreement separately.

```sh
dgme-select-binary donor.npz > plan.json
dgme-binary grafted.npz binary-edit.npz --plan plan.json --budget 32
```

Alternatively, fit a preselected roster with `dgme-binary grafted.npz binary-edit.npz --target 2 --multiplier 0.03`. Both binary commands write the same projection-oriented factors that the native installation API expects. At rank one, the binary edit uses a single answer-token contrast, while the coding edit pools varying contrasts to estimate its writer. The [binary benchmark guide](benchmarks/binary.md) gives the historical routed-only implementation and exact eight-task protocol.

For sequential binary edits, the fitter projects each new answer contrast twice against the protected span to reduce rounding error, scales by its measured response, and verifies unit gain and small leakage in FP64. A nearly dependent contrast can make these constraints impossible at the working precision; the routine rejects such an update. These checks occur before casting a write to the checkpoint dtype.

## Correct-parent protection

The protected-reader comparison keeps the ordinary coding writers and fits their coefficients again. Supply gate-adjusted inputs divided by the parent normalization denominator for both the labeled training set and the correct parent programs used as anchors. Each program contributes equal total weight within its set. For the reported study, take up to 32 evenly spaced positions from each verified anchor, including its first and last position. The anchor set contains 28 programs and 804 positions.

```python
from dgme.method.protected import protected_reader

protected_C, report = protected_reader(x, d, margins, program_ids, U, C,
                                       fit["physical_ridge"], anchor_x, anchor_program_ids)
```

The protected fit normalizes the anchor second moment to mean eigenvalue one and adds a quadratic penalty for movement on anchor inputs. The solver tries coefficients $\rho$, $\rho/4$, $\rho/16$, $\rho/64$, $\rho/256$ and zero, in that order. It selects the strongest penalty retaining at least 95% of the ordinary reduction in squared hinge loss at half dose. Both readers use the same gradient-based convergence check and retry in rescaled coordinates if needed. Use the original writers and dose with the returned reader. The spelling experiment in Table C6 constrains the *writer* instead. To preserve uppercase/lowercase contrasts in a binary edit, pass those contrast rows to `write_direction` via `protected`.

## Four-bit QDGME on Qwen 35B

The NF4 study encoded weights in groups of 64 using the nearest of 16 levels and one FP32 group scale. This included the vocabulary input and output, linear text projections and the fused expert banks. The quality run decoded the stored weights to BF16 for the native operators. Its storage figures measure the packed checkpoint on disk. A reader reproducing the computation can start with the local source checkpoint and reconstruct those values with `load_qwen_nf4`. Its working memory includes the resident BF16 checkpoint. The reconstruction keeps the original files intact and does not export a packed model.

```sh
dgme-capture --nf4 --model "$GRAFTED_MODEL" --programs train.json --selection selection.json --out nf4-features.npz
dgme-fit nf4-features.npz qdgme16.npz --rank 16
```

Use the original draw and selected positions for a matched published fit. To refresh rivals, pass `--nf4` to `dgme-refresh` with that same draw and selection. At inference, the projection computes its native BF16 output. The sidecar computes the correction from the projection input in FP32, adds it to that output, then casts the sum back to BF16. The 35B study used a half dose on the ordinary reader. An edit captured with `--nf4` selects this application rule automatically:

```python
from dgme.method.capture import edited_model
from dgme.method.quantized import load_qwen_nf4

model = load_qwen_nf4(checkpoint, device="cuda:0")
with edited_model(model, "qdgme16.npz"):
    answer = model.generate(**prompt, do_sample=False, max_new_tokens=2048)
```

Binary BF16 fits use the full reader as derived in the two-token formula. Ordinary coding fits use half the fitted reader. New binary adapters record their dose explicitly. The loader also recognizes the diagnostics in binary adapters written before this field existed.

## Numerical verification

We checked this implementation against the frozen study solvers on activations from a pretrained Pythia-70M. We used the same checkpoint for donor and grafted model and selected 171 next-token positions from six Python functions. The rank-1, rank-8 and rank-16 factor products agreed with the frozen rank-sweep solver to relative Frobenius error below $10^{-6}$. The rank-one result also agreed with the original damped Newton fit to that tolerance. Each edit had the requested numerical rank. After each native merge, leaving the context restored the original projection bit for bit. These checks cover solver agreement and installation on CPU. The 35B benchmark scores come from the separate experiment records.


Run the installed checks with `python -m unittest -v dgme.method.test_method dgme.method.test_rival dgme.method.test_extensions` after installing the native extra. They compare spectral writers with a direct SVD, check the ordinary and LP certificates, donor source and position selection, fixed two-token gaps against the full logits, and native capture and restoration. We also exercised all three coding objectives on a pretrained dense Qwen3-0.6B CPU checkpoint, revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, with four short Python references and 16 selected positions. Each merged edit changed the measured logits and restored the original projection. This is an installation check.

On a deterministic binary fixture with 80 training and 32 validation examples, all donor orderings chosen for transfer, roster IDs and fit settings agreed with the frozen planner. For its selected 32 rows, the fitted reader agreed with the original Newton solution to a relative error of $1.9\times 10^{-11}$.

An independent comparison used 64 physical feature rows from 16 programs on the 35B grafted model. The fixed spectral basis had seven writers. Both the raw and norm-matched LP updates produced the same FP32 factor products as the frozen benchmark implementation. The raw LP update had numerical rank three.
