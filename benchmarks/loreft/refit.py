"""Refit the single-site LoReFT comparator and generate its registered LeetCode predictions."""

import argparse
import json
import math
import time
from pathlib import Path

from registration import (
    PINS,
    registered,
    require,
    sha,
    shared_metadata,
)


def read_completed(out):
    """Check all sealed traces and adapter files from an original or reproduced run."""
    spec = registered("protocol.json")
    key = PINS["protocol.json"]
    closure = json.loads((out / "complete.json").read_bytes())
    selection = json.loads((out / "selection.json").read_bytes())
    require(
        selection["protocol"] == key and selection["rate"] in spec["rates"],
        "Unrecognized selection",
    )
    require(
        selection["validation_ids"] == spec["validation_ids"]
        and selection["draw"] == spec["draws"][0],
        "Different validation data",
    )
    rates = spec["rates"]
    loss = {}
    for rate in rates:
        folder = out / "fits" / spec["draws"][0] / f"lr-{rate:g}"
        val = json.loads((folder / "development.json").read_bytes())
        identity = sha((folder / "adapter.pt").read_bytes())
        require(
            identity == selection["fits"][f"{rate:g}"] == val["fit_sha256"]
            and val["protocol"] == key
            and val["ids"] == spec["validation_ids"]
            and val["rate"] == rate,
            "Invalid validation binding",
        )
        scores = val["cross_entropies"]
        require(
            len(scores) == len(val["ids"])
            and all(math.isfinite(x) and x >= 0 for x in scores),
            "Incomplete validation losses",
        )
        loss[rate] = math.fsum(scores) / len(scores)
    require(
        min(rates, key=lambda lr: (loss[lr], lr)) == selection["rate"]
        and {f"{r:g}": v for r, v in loss.items()} == selection["mean_program_ce"],
        "Adapter selection differs from the validation rule",
    )
    tasks = registered("outcomes.json")["problems"]
    draws = spec["draws"]
    info = shared_metadata("training.json")
    require(
        closure["protocol"] == key
        and closure["draws"] == draws
        and closure["tasks"] == len(tasks)
        and set(closure["blocks"]) == {f"{i:03}" for i in range(len(tasks))},
        "Incomplete run",
    )
    fits = {}
    for d in draws:
        folder = out / "fits" / d / f"lr-{selection['rate']:g}"
        receipt = json.loads((folder / "fit.json").read_bytes())
        ident = json.loads((folder / "identity.json").read_bytes())
        fits[d] = sha((folder / "adapter.pt").read_bytes())
        require(
            receipt["sha256"] == fits[d]
            and receipt["identity_sha256"]
            == sha((folder / "identity.json").read_bytes())
            and ident["row_ids"] == info["draws"][d]
            and ident["layer_index"] == 20
            and ident["seed"] == 188
            and ident["rank"] == 16
            and ident["epochs"] == 2
            and ident["batch_size"] == 4
            and ident["rate"] == selection["rate"]
            and ident["position"] == "last_prompt_token"
            and ident["identity"]["protocol"] == key,
            "Unrecognized training fit",
        )
    predictions = []
    for i, t in enumerate(tasks):
        folder = out / "blocks" / f"{i:03}"
        seal = (folder / "complete.json").read_bytes()
        block = json.loads(seal)
        require(
            sha(seal) == closure["blocks"][folder.name]
            and block["task"] == t
            and block["protocol"] == key
            and block["block"] == i
            and set(block["files"]) == {f"{d}-loreft16.json" for d in draws},
            "Incomplete or different task block",
        )
        for d in draws:
            p = folder / f"{d}-loreft16.json"
            raw = p.read_bytes()
            r = json.loads(raw)
            require(
                sha(raw) == block["files"][p.name]
                and r["fit_sha256"] == fits[d]
                and (r["task"], r["draw"], r["arm"], r["protocol"], r["block"])
                == (t, d, "loreft16", key, i)
                and r["prompt_tokens"] == spec["prompt_tokens"][t],
                "Changed evaluation or adapter",
            )
            predictions.append(r)
    return predictions


def run(model_path, prompts_path, out, hours):
    import torch
    import transformers
    from dgme.method.capture import encoded_examples
    from generate import registered_inputs
    from kernels import training as native
    from loreft import evaluate_adapter, fit_adapter, prompt_intervention
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    spec = registered("protocol.json")
    key = PINS["protocol.json"]
    draws = spec["draws"]
    window = out / "window.json"
    if not window.exists():
        native.bind(window, {"hours": hours, "end": time.time() + 3600 * hours})
    saved = native.read(window)
    require(saved["hours"] == hours, "Resume using the same wall-time allowance")
    end = time.monotonic() + saved["end"] - time.time() - 300

    def check():
        if time.monotonic() >= end:
            raise TimeoutError(
                "Reached the compute deadline. Completed fits and answers are checkpointed."
            )

    check()
    info, programs, donor, panel = registered_inputs("external", prompts_path)
    require(
        info == shared_metadata("training.json"), "The registered training data changed"
    )
    shared_metadata("external-inputs.json")
    rosters = {d: info["draws"][d] for d in draws}
    require(
        sha((json.dumps(rosters, indent=2, sort_keys=True) + "\n").encode())
        == spec["files"]["rosters.json"],
        "Different training draws",
    )
    require(
        info["train_sha256"] == spec["files"]["train.json"]
        and info["donor_sha256"] == spec["files"]["donor.json"]
        and info["model_revision"] == spec["revision"],
        "Different source data or checkpoint",
    )
    require(torch.cuda.device_count() == 1, "Expose precisely one GPU")
    require(
        info["runtime"] == spec["runtime"]
        and spec["runtime"]
        == {
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
        },
        "Different native software versions",
    )
    for filename, digest in info["model_sha256"].items():
        check()
        require(
            native.digest(model_path / filename) == digest,
            "Changed model file: " + filename,
        )
    model, report = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        experts_implementation="grouped_mm",
        output_loading_info=True,
    )
    require(
        not any(
            report.get(k)
            for k in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ),
        "Incomplete checkpoint",
    )
    model.requires_grad_(False).eval().to("cuda:0")
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    require(
        len(model.model.language_model.layers) == 40
        and sorted(native.eos_set(model, tok)) == [248044, 248046],
        "Different model layout or EOS tokens",
    )
    validation = spec["validation_ids"]
    require(
        not set(validation).intersection(
            q for roster in rosters.values() for q in roster
        ),
        "Training and validation overlap",
    )
    ids = list(
        dict.fromkeys([q for roster in rosters.values() for q in roster] + validation)
    )
    encoded = encoded_examples(programs, donor, tok, ids, chat=True)
    examples = {
        q: {"id": q, "ids": prefix, "target_ids": answer}
        for q, (prefix, answer, _) in zip(ids, encoded, strict=True)
    }

    def fit(draw, rate):
        folder = out / "fits" / draw / f"lr-{rate:g}"
        identity = {
            "protocol": key,
            "draw": draw,
            "source_ids": rosters[draw],
            "layer_index": 20,
            "rate": rate,
        }
        return fit_adapter(
            model,
            [examples[q] for q in rosters[draw]],
            folder,
            identity,
            check,
            native._fitting_mode,
            rank=spec["rank"],
            layer_index=20,
            rate=rate,
            seed=spec["seed"],
            epochs=spec["epochs"],
            batch_size=spec["batch_size"],
        )

    losses, candidates = {}, {}
    for rate in spec["rates"]:
        name = f"{rate:g}"
        adapter, receipt = fit(draws[0], rate)
        candidates[rate] = adapter, receipt
        path = out / "fits" / draws[0] / f"lr-{name}" / "development.json"
        identity = {
            "protocol": key,
            "ids": validation,
            "fit_sha256": receipt["sha256"],
            "rate": rate,
        }
        if not path.exists():
            values = evaluate_adapter(
                model, adapter, [examples[q] for q in validation], check
            )
            native.bind(path, dict(**identity, cross_entropies=values))
        dev = native.read(path)
        require(
            all(dev[k] == v for k, v in identity.items()), "Different saved validation"
        )
        values = dev["cross_entropies"]
        require(
            len(values) == len(validation)
            and all(math.isfinite(x) and x >= 0 for x in values),
            "Invalid validation results",
        )
        losses[name] = math.fsum(values) / len(values)
    rate = min(spec["rates"], key=lambda lr: (losses[f"{lr:g}"], lr))
    native.bind(
        out / "selection.json",
        {
            "protocol": key,
            "validation_ids": validation,
            "draw": draws[0],
            "rate": rate,
            "mean_program_ce": losses,
            "fits": {
                f"{lr:g}": receipt["sha256"] for lr, (_, receipt) in candidates.items()
            },
        },
    )
    fits = {draws[0]: candidates[rate]}
    blocks = {}
    for i, task in enumerate(panel):
        prefix = tok.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        tokens = tok.encode(prefix, add_special_tokens=False)
        require(
            len(tokens) == spec["prompt_tokens"][task["id"]], "Prompt length changed"
        )
        folder = out / "blocks" / f"{i:03}"
        members = {}
        for draw in draws:
            if draw not in fits:
                fits[draw] = fit(draw, rate)
            adapter, receipt = fits[draw]
            path = folder / f"{draw}-loreft16.json"
            identity = {
                "protocol": key,
                "block": i,
                "draw": draw,
                "task": task["id"],
                "arm": "loreft16",
                "fit_sha256": receipt["sha256"],
                "prompt_tokens": len(tokens),
            }
            if not path.exists():
                check()
                with (
                    prompt_intervention(model, adapter, len(tokens)),
                    torch.inference_mode(),
                ):
                    gen = native.generate(model, tok, {"ids": tokens}, 2048, check)
                native.bind(path, dict(**identity, **gen))
            record = native.read(path)
            require(
                all(record.get(k) == v for k, v in identity.items()),
                "Different saved prediction",
            )
            ids = record["token_ids"]
            steps = record["steps"]
            valid_end = (record["stop"] == "eos" and len(ids) + 1 == steps) or (
                record["stop"] == "limit" and len(ids) == steps == 2048
            )
            require(
                type(steps) is int
                and 1 <= steps <= 2048
                and valid_end
                and all(
                    type(t) is int and 0 <= t < len(tok) and t not in (248044, 248046)
                    for t in ids
                )
                and tok.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                == record["completion"],
                "Changed decoded text or stopping condition",
            )
            members[path.name] = native.digest(path)
        seal = folder / "complete.json"
        native.bind(
            seal, {"protocol": key, "block": i, "task": task["id"], "files": members}
        )
        blocks[folder.name] = native.digest(seal)
    native.bind(
        out / "complete.json",
        {"protocol": key, "tasks": len(panel), "draws": draws, "blocks": blocks},
    )
    read_completed(out)


if __name__ == "__main__":
    import fcntl

    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prompts", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--hours", type=float, default=3)
    args = cli.parse_args()
    require(0 < args.hours <= 3, "Choose a positive time allowance up to three hours")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.model, args.prompts, args.out, args.hours)
