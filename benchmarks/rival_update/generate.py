"""Refit the three 35B methods and generate each nine-way block on one GPU."""

import argparse
import fcntl
import gzip
import json
from pathlib import Path
import time
from types import SimpleNamespace

from inputs import HERE, canonical, require, sha

ARMS = ("dgme16", "site_lora16", "rival_dgme16")
DRAWS = {
    "private": ("914137", "914143", "914149"),
    "external": ("202612101", "202612102", "202612103"),
}


def registered_inputs(study, prompts_path):
    info = json.loads((HERE / "training.json").read_bytes())
    raw = {k: gzip.decompress((HERE / f"{k}.json.gz").read_bytes()) for k in ("train", "donor")}
    for key in raw:
        require(sha(raw[key]) == info[f"{key}_sha256"], "Changed " + key + " input")
    prompts = json.loads(prompts_path.read_bytes())
    expected = json.loads((HERE / f"{study}-inputs.json").read_bytes())["tasks"]
    require(
        [(r["id"], sha(r["prompt"].encode())) for r in prompts]
        == [(r["id"], r["prompt_sha256"]) for r in expected],
        "Use the registered prompts in their original order",
    )
    return info, json.loads(raw["train"]), json.loads(raw["donor"]), prompts


def run(study, prompts_path, model_path, out, hours):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from dgme.method.capture import encoded_examples
    from kernels import training as w, fits, model_site, spectral

    window_file = out / "window.json"
    if not window_file.exists():
        start = time.time()
        w.bind(window_file, {"hours": hours, "start": start, "end": start + 3600 * hours})
    window = w.read(window_file)
    require(
        window["hours"] == hours and window["end"] == window["start"] + hours * 3600,
        "Resume with the original absolute time allowance",
    )
    deadline = time.monotonic() + (window["end"] - 600 - time.time())

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "Time limit reached. Completed predictions and fitting checkpoints have been saved."
            )

    check()
    info, programs, donor, prompts = registered_inputs(study, prompts_path)
    require(torch.cuda.device_count() == 1, "Expose precisely one GPU for this command")
    for name, pin in info["model_sha256"].items():
        check()
        require(w.digest(model_path / name) == pin, "Model snapshot differs: " + name)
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
            for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ),
        "Incomplete checkpoint",
    )
    model.requires_grad_(False).eval().to("cuda:0")
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    require(
        str(torch.__version__) == info["runtime"]["torch"]
        and transformers.__version__ == info["runtime"]["transformers"]
        and torch.version.cuda == info["runtime"]["cuda"],
        "Use the pinned native software versions in training.json",
    )
    require(sorted(w.eos_set(model, tok)) == [248044, 248046], "Different ending tokens")
    down = model_site._sites(model)[1]
    layers = model.model.language_model.layers
    site = f"layers.{len(layers) - 1}.mlp.shared_expert.down_proj"
    require(
        site == "layers.39.mlp.shared_expert.down_proj"
        and down is layers[-1].mlp.shared_expert.down_proj
        and down.weight.shape == (2048, 512),
        "Unexpected edit site",
    )
    source = down.weight
    untouched = source.detach().clone()

    def restored():
        require(down.weight is source and torch.equal(source, untouched), "Backbone changed")

    trio = SimpleNamespace(
        target_modules=lambda m: {site: down},
        _fitting_mode=w._fitting_mode,
        _adapter_hook=w._adapter_hook,
        _copy_optimizer=w._copy_optimizer,
    )
    settings = {
        "study": study,
        "model_revision": info["model_revision"],
        "train_sha256": info["train_sha256"],
        "donor_sha256": info["donor_sha256"],
        "prompts_sha256": sha(canonical(prompts)),
        "draws": {k: info["draws"][k] for k in DRAWS[study]},
        "arms": list(ARMS),
        "cap": 2048,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
    }
    w.bind(out / "protocol.json", settings)
    key = w.digest(out / "protocol.json")
    states = {}

    def mark(phase, **detail):
        w.save(out / "status.json", dict(phase=phase, **detail))

    if not (out / "timing.json").exists():
        first_source = info["draws"][DRAWS[study][0]][:1]
        prefix, _, _ = next(encoded_examples(programs, donor, tok, first_source, chat=True))
        with torch.inference_mode():
            warm = w.generate(model, tok, {"ids": prefix}, 8, check)
        w.bind(out / "timing.json", {"steps": warm["steps"], "elapsed_s": warm["elapsed_s"]})

    for block_index, task in enumerate(prompts):
        pref = tok.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        ids = tok.encode(pref, add_special_tokens=False)
        require(0 < len(ids) <= 2048, "Invalid tokenized prompt")
        block = out / "blocks" / f"{block_index:03}"
        members = {}
        for draw_offset in range(3):
            draw = DRAWS[study][(block_index + draw_offset) % 3]
            if draw not in states:
                roster = settings["draws"][draw]
                encoded = encoded_examples(programs, donor, tok, roster, chat=True)
                rows = [
                    dict(id=source_id, ids=prefix, target_ids=target, positions=positions)
                    for source_id, (prefix, target, positions) in zip(roster, encoded, strict=True)
                ]
                states[draw] = fits.fit_all(
                    w,
                    model_site,
                    spectral,
                    model,
                    trio,
                    rows,
                    out,
                    key,
                    draw,
                    site,
                    restored,
                    check,
                    mark,
                )
            for arm_offset in range(3):
                arm = ARMS[(block_index + draw_offset + arm_offset) % 3]
                state, receipt = states[draw][arm]
                rel = f"{draw}/{arm}/{task['id']}.json"
                dest = block / rel
                identity = dict(
                    protocol=key,
                    block=block_index,
                    task=task["id"],
                    draw=draw,
                    arm=arm,
                    fit_sha256=receipt["sha256"],
                    prompt_tokens=len(ids),
                )
                if not dest.exists():
                    check()
                    restored()
                    mark("decode", task=task["id"], arm=arm, draw=draw)
                    with (
                        model_site.merged(model, state, dose=receipt["dose"]),
                        torch.inference_mode(),
                    ):
                        answer = w.generate(model, tok, {"ids": ids}, 2048, check)
                    restored()
                    w.bind(dest, {**identity, **answer})
                answer = w.read(dest)
                require(
                    all(answer[k] == v for k, v in identity.items()),
                    "Cannot resume a different saved generation",
                )
                members[rel] = w.digest(dest)
        w.bind(block / "complete.json", dict(protocol=key, task=task["id"], members=members))
        print(f"{block_index + 1}/{len(prompts)} blocks closed.", flush=True)
    w.bind(
        out / "complete.json",
        dict(
            protocol=key,
            blocks={
                f"{i:03}": w.digest(out / "blocks" / f"{i:03}" / "complete.json")
                for i in range(len(prompts))
            },
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=tuple(DRAWS))
    cli.add_argument("--prompts", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--hours", type=float, default=18)
    args = cli.parse_args()
    require(
        1 / 6 < args.hours <= 24,
        "Choose more than 10 minutes and at most 24 hours, including the 10-minute reserve",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.study, args.prompts, args.model, args.out, args.hours)
