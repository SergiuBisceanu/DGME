# Repairing a pruned mixture of experts (Table D1)

The 35B experiment used Qwen3.6-35B-A3B revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`. In each of 40 layers, the fixed mask removes one original expert ID in every group of eight. Router rows and both fused expert tensors are sliced in the same order. The shared expert remains present, and the router still chooses eight experts per token. [Original mask](mask.json)

The study fitted four tasks in order: MNLI, FEVER, Amazon and DBpedia. Each task had 16 donor-selected binary training questions, eight of each class. All arms used the same FEVER label correction. There were 128 development decisions and 64 off-task evaluation prompts, distinct from the 64 fitting examples. A table replay uses saved outcomes; a fresh native fit on the original panel also needs its exact prompts, source IDs, training order, answer-token mappings and teacher scores or the ability to recapture them. This directory contains the mask and executable method. It does not redistribute the text panel.

## Native capture and fitting

Install the native extra from the source distribution. Run examples below from this directory. Load the local checkpoint with `AutoModelForImageTextToText.from_pretrained`, BF16, `attn_implementation="sdpa"`, `experts_implementation="grouped_mm"`, then call `.eval().requires_grad_(False)`. Pass native token ID lists in the original singleton, unpadded prompt order. Save the intact teacher's logits **before** compressing. Use a disposable in-memory model for compression; the weight files on disk are never changed.

```python
from capture import capture, logits
from pruning import compress
from dgme.method.fit import save_npz

teacher = {task: logits(model, data["prefixes"]) for task, data in tasks.items()}
mask = compress(model)
pruned = {task: logits(model, data["prefixes"]) for task, data in tasks.items()}

data = tasks["mnli"]
cache = capture(model, data["prefixes"], data["pair_ids"], data["labels"],
                teacher["mnli"], pruned["mnli"], prior_pairs=[])
save_npz("mnli.npz", **cache)
```

```sh
python fit.py mnli.npz mnli-reader.npz --arm distill
```

The other choices are `--arm dgme` and `--arm joint`. For each arm, start from the same unedited pruned model. For each task after the first, keep that arm's preceding updates installed using nested `dgme.method.capture.edited_model` contexts and pass the previous tasks' ordered token pairs as `prior_pairs`. Recapture the features on the resulting model. Each new writer gives the current answer pair unit response and earlier answer pairs zero response before RMS normalization. The saved reader uses unit dose. Grade each arm after the fourth update.

## Captured features and objective

`a` contains the gated projection input divided by the current RMS denominator. `logits` holds the current student logits, `teacher` the intact model's, and `pruned` the unedited compressed model's, on exactly the same ordered fitting prefixes. All three have shape prefixes × vocabulary. `margin` is the current first-label minus second-label logit difference, and `signs` is +1 for the first label or −1 for the second. For writer $q$, final residual $v$, RMS denominator $s$, and width $h$, `cross` contains $q^T v/(hs)$ and `norm_sq` is $q^T q/h$. `direction` contains the vocabulary head applied to the gain-weighted writer. For a normalized reader prediction $u$, the fitted logits are $(z+u\,\mathrm{direction})/\sqrt{1+2u\,\mathrm{cross}+u^2\,\mathrm{norm\_sq}}$.

DGME minimizes the summed squared margin shortfall with target 12 and a ridge of 0.03 times the mean squared input norm. Distillation uses full-vocabulary forward KL from teacher to student with temperature 2, multiplied by $2^2$. The task's KL coefficient is 72 divided by the larger of 0.01 and the mean temperature-scaled KL on the unedited compressed fitting prefixes. It is fixed before sequential edits begin. The joint fit averages the label and scaled KL objectives. Both use the same ridge and optimize in the span of the training features. The nonlinear teacher fit reports the attained loss and gradient; it carries no global optimality claim. Off-task evaluation uses forward KL at temperature one. A correct choice between two offered labels and a correct unrestricted first token are separate outcomes.
