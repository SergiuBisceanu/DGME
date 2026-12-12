"""Fit rank-one binary DGME on a physically packed NF4 Pythia-70M checkpoint."""

import argparse
import json
from pathlib import Path
import sys
import time

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from transformers import GPTNeoXForCausalLM

import nf4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from method.binary import fit_binary_edit

SITE = "gpt_neox.layers.5.mlp.dense_4h_to_h"
MODEL_SHA = "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"


def selected(path, task, *, train):
    rows = [r for r in json.loads(path.read_bytes()) if r["task"] == task]
    ids = {r["id"] for r in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("Supply at least one uniquely identified row for this task")
    options = rows[0]["options"]
    if (
        len(options) != 2
        or len(set(options)) != 2
        or any(type(i) is not int or i < 0 for i in options)
    ):
        raise ValueError("Two distinct single-token answer IDs are required")
    for row in rows:
        if (
            row["options"] != options
            or not row["prompt_ids"]
            or any(type(i) is not int or i < 0 for i in row["prompt_ids"])
        ):
            raise ValueError("Different answer tokens or invalid prompt")
        if train and (len(row["targets"]) != 1 or row["targets"][0] not in options):
            raise ValueError("A training answer must be one offered token")
    return rows


@torch.no_grad()
def capture(model, rows):
    """Match the study's eight-question batches, LayerNorm features and native label logits."""
    site = model.get_submodule(SITE)
    norm = model.gpt_neox.final_layer_norm
    observed = {}
    records = {}

    def before_site(module, args):
        observed["input"] = args[0]

    def before_norm(module, args):
        observed["residual"] = args[0]

    options = rows[0]["options"]
    with (
        site.register_forward_pre_hook(before_site),
        norm.register_forward_pre_hook(before_norm),
    ):
        ordered = sorted(rows, key=lambda row: len(row["prompt_ids"]))
        for start in range(0, len(ordered), 8):
            group = ordered[start : start + 8]
            lengths = torch.tensor([len(row["prompt_ids"]) for row in group])
            tokens = torch.zeros(len(group), int(lengths.max()), dtype=torch.long)
            for i, row in enumerate(group):
                tokens[i, : lengths[i]] = torch.tensor(row["prompt_ids"])
            mask = torch.arange(tokens.shape[1])[None, :] < lengths[:, None]
            last = (torch.arange(len(group)), lengths - 1)
            hidden = model.gpt_neox(
                input_ids=tokens, attention_mask=mask.long(), use_cache=False
            ).last_hidden_state[last]
            logits = F.linear(hidden, model.embed_out.weight[options])
            for i, row in enumerate(group):
                pos = lengths[i] - 1
                records[row["id"]] = (
                    observed["input"][i, pos].clone(),
                    observed["residual"][i, pos].clone(),
                    logits[i].clone(),
                )
    return tuple(torch.stack([records[r["id"]][i] for r in rows]) for i in range(3))


def run(args):
    if nf4.sha(args.model / "model.safetensors") != MODEL_SHA:
        raise ValueError("Use the pinned EleutherAI Pythia-70M checkpoint")
    train = selected(args.train, args.task, train=True)
    test = selected(args.test, args.task, train=False)
    if train[0]["options"] != test[0]["options"] or {r["id"] for r in train} & {
        r["id"] for r in test
    }:
        raise ValueError(
            "Train and evaluation need disjoint IDs and the same answer tokens"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("Use an empty output directory")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(188)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    model = (
        GPTNeoXForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .requires_grad_(False)
        .eval()
    )
    packed = args.output / "pythia-nf4.safetensors"
    start = time.perf_counter()
    storage = nf4.encode_model(model, packed)
    nf4.load_reference(model, packed)
    if storage["matrix_count"] != 26:
        raise ValueError(
            "Expected 26 packed matrices including both embedding and output"
        )
    packing = time.perf_counter() - start

    options = train[0]["options"]
    base = capture(model, test)[2]
    start = time.perf_counter()
    x, raw, logits = capture(model, train)
    norm = model.gpt_neox.final_layer_norm
    centered = raw.double() - raw.double().mean(1, keepdim=True)
    x = x.double() / (centered.square().mean(1, keepdim=True) + norm.eps).sqrt()
    gap = (logits[:, 0] - logits[:, 1]).double().numpy()
    labels = [1 if r["targets"][0] == options[0] else -1 for r in train]
    contrast = (
        model.embed_out.weight[options[0]] - model.embed_out.weight[options[1]]
    ).double() * norm.weight.double()
    contrast -= contrast.mean()
    left, right, _ = fit_binary_edit(
        x.numpy(),
        gap,
        labels,
        contrast.numpy(),
        target=args.target_margin,
        multiplier=args.relative_ridge,
    )
    saved = args.output / "adapter.safetensors"
    save_file(
        {
            SITE + ".b": torch.as_tensor(left, dtype=torch.float32).contiguous(),
            SITE + ".a": torch.as_tensor(right, dtype=torch.float32).contiguous(),
        },
        str(saved),
    )
    factors = load_file(str(saved))
    elapsed = time.perf_counter() - start

    def sidecar(module, inputs, output):
        return output + F.linear(
            F.linear(inputs[0], factors[SITE + ".a"]), factors[SITE + ".b"]
        )

    with model.get_submodule(SITE).register_forward_hook(sidecar):
        edited = capture(model, test)[2]
    outcomes = [
        {
            "id": row["id"],
            "unedited": int(p.argmax()),
            "dgme": int(q.argmax()),
            "unedited_logits": p.tolist(),
            "dgme_logits": q.tolist(),
        }
        for row, p, q in zip(test, base, edited)
    ]
    report = {
        "task": args.task,
        "training_examples": len(train),
        "evaluation_examples": len(test),
        "model_sha256": MODEL_SHA,
        "group_size": 64,
        "execution_dtype": "decoded FP32 CPU",
        "packed_bytes": packed.stat().st_size,
        "packed_sha256": nf4.sha(packed),
        "adapter_bytes": saved.stat().st_size,
        "adapter_sha256": nf4.sha(saved),
        "target_margin": args.target_margin,
        "relative_ridge": args.relative_ridge,
        "capture_fit_and_save_seconds": elapsed,
        "pack_and_reload_seconds": packing,
        "predictions": outcomes,
    }
    (args.output / "result.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"Fitted one rank-one edit from {len(train)} examples and wrote {len(test)} paired label choices."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "train", "test", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--task", required=True)
    cli.add_argument("--target-margin", required=True, type=float)
    cli.add_argument("--relative-ridge", required=True, type=float)
    run(cli.parse_args())
