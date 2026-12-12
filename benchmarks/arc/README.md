# Fresh training and evaluation on ARC-Challenge

This replication uses public data and ordinary CPU inference. Pythia-70M selects 32 labeled training questions for each of three disjoint draws. Qwen3-0.6B-Base supplies its own activations for the edits. The four fitted conditions per draw cross one or three writer directions with the strongest rival or all rivals. The same 192 held-out four-choice questions are evaluated in their original and rotated order. The unedited model is the control. This is the paper’s multiple-choice experiment; the LoRA comparisons use the separate 35B coding panels.

From the repository root, use Python 3.11 in a fresh environment. The reference build used FP32 on CPU. After installing the dependencies, run `inputs.py` to download the frozen [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge), [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42) and [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) snapshots.

```sh
python -m pip install -r benchmarks/arc/requirements.txt
python benchmarks/arc/inputs.py --output arc-inputs
python benchmarks/arc/run.py --arc arc-inputs/arc --donor arc-inputs/donor --recipient arc-inputs/recipient --output arc-run
python benchmarks/arc/score.py --run arc-run
```

The runner validates row, model and protocol hashes, checks merged-weight predictions on eight questions per fit, and saves the predictions, factors and fit receipt in `arc-run/`. Use an empty output directory for each new run. Add `--exact` to the scoring command to require the reference choices, aggregate results and factor bytes. Floating-point libraries can change generated weights across machines. The [protocol](protocol.txt) records task exclusions, selection, scoring and uncertainty. [Input hashes](inputs.json) and the [reference environment](environment.json) identify the original build.

If the public snapshots are already available, pass their model directories directly. To convert a local dataset snapshot without network access, run `python benchmarks/arc/inputs.py --data-snapshot DATASET_SNAPSHOT --output arc-inputs`.
