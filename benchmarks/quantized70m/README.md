# Rank-one DGME on a four-bit Pythia checkpoint

This CPU reference quantizes 26 matrices, including the embeddings and output head, in groups of 64. Each group uses a 16-level NF4 codebook and one FP32 absolute-maximum scale. Biases and normalization vectors remain FP32. The program writes the packed checkpoint, reloads it into an FP32 model, captures training features in that reconstructed model and fits the binary DGME reader. The encoder's disk size and the runtime's dense memory footprint are distinct.

Install the `native` extra. Use the [registered Pythia-70M revision](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42). Prepare two JSON arrays of records. Each record supplies a unique `id`, a `task`, the native `prompt_ids` ending immediately before the answer, and `options` listing two distinct token IDs in a fixed order. Training records additionally supply `targets`, a list containing the single correct token ID. The donor selects the training sources upstream. Evaluation records require no labels.

```sh
python benchmarks/quantized70m/run.py --model path/to/pythia-70m \
  --train train.json --test test.json --task mnli \
  --target-margin 6 --relative-ridge 0.3 --output pythia-nf4-run
```

The margin and ridge shown are the first registered MNLI draw's settings. The command accepts other tasks and matching labeled examples. It writes one FP32 rank-one adapter, paired two-token choices and logits, and a receipt identifying the model and packed storage. Exact replication of a published training draw requires its original sources and prompts. For the original 32-question MNLI training draw the reference recovered the stored adapter bytes and all 128 edited and unedited pairs of logits exactly. To reproduce the reported comparisons from anonymous outcomes, run the [panel verifier](../panel_checks/README.md).
