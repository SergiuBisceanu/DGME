"""Generate the matched Qwen3-30B-A3B-Instruct-2507 LeetCode blocks on one GPU."""

import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import math
from pathlib import Path
import signal
import statistics
import time

from kernels import training as native

HERE = Path(__file__).resolve().parent
REVISION = "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"
SEEDS = (202612111, 202612112, 202612113)
METHODS = ("dgme16", "attention_lora16", "site_lora16")
CAP = 2048
RESERVE = 600


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_checkpoint(root, pins, check):
    require(pins["revision"] == REVISION, "Wrong model revision")
    files = pins["files"]
    index = "model.safetensors.index.json"
    required = {index, "config.json", "generation_config.json", "tokenizer.json",
                "tokenizer_config.json"}
    require(required <= files.keys(), "Missing checkpoint or tokenizer metadata")
    shards = set(native.read(root / index)["weight_map"].values())
    require(shards and shards <= files.keys(), "Incomplete weight manifest")
    # Extra tokenizer files, especially chat_template.jinja, can override the pinned template.
    used = {p.name for p in root.iterdir()
            if p.is_file() and p.name != "verified-recovery.json" and (p.suffix in {".json", ".jinja", ".model", ".tiktoken"}
                                or p.name in {"merges.txt", "vocab.txt", "tokenizer.model"})}
    require(used <= files.keys(), f"Unpinned checkpoint inputs: {sorted(used - files.keys())}")
    for name in sorted(files):
        require(Path(name).name == name, "Expected flat model snapshot")
        check()
        require(native.digest(root / name) == files[name], "Checkpoint checksum changed: " + name)


def validate_prediction(answer, identity, tokenizer, eos, vocab_size):
    require(all(answer.get(k) == v for k, v in identity.items()), "Mismatched prediction identity")
    ids, steps, stop = answer["token_ids"], answer["steps"], answer["stop"]
    require(type(steps) is int and 0 < steps <= CAP, "Invalid step count")
    require(isinstance(ids, list) and all(type(x) is int and 0 <= x < vocab_size
                                         and x not in eos for x in ids), "Invalid emitted IDs")
    require((stop == "eos" and len(ids) + 1 == steps) or
            (stop == "limit" and len(ids) == steps == CAP), "Invalid stop or token allowance")
    require(tokenizer.decode(ids, skip_special_tokens=False,
                             clean_up_tokenization_spaces=False) == answer["text"],
            "Emitted IDs and saved completion differ")
    for field in ("ttft_s", "elapsed_s", "after_first_s"):
        require(math.isfinite(answer[field]) and answer[field] >= 0, "Invalid generation clock")


def schedule(block):
    """One parent per problem; rotate the order of the draws and fits across problems."""
    for offset in range(3):
        draw = (block + offset) % 3
        arms = [METHODS[(block + offset + i) % 3] for i in range(3)]
        yield draw, arms


def stage_blocks(out, key, tasks, tokenizer, eos, vocab_size, backend, check, remaining):
    """Save each prediction, close each four-way draw, then seal the ten unique answers."""
    observed = {method: [] for method in ("parent", *METHODS)}
    blocks = {}
    for index, task in enumerate(tasks):
        ids = backend.prompt(task)
        require(0 < len(ids) <= 2048, "Unexpected external prompt length")
        task_id = task["id"]
        blockname = f"{index:03}"
        folder = out / "blocks" / blockname
        identity = dict(index=index, task=task_id, protocol=key)
        members = {}

        def produce(method, draw):
            parent = method == "parent"
            seed = None if parent else SEEDS[draw]
            name = "parent.json" if parent else f"d{draw}_{method}.json"
            dest = folder / name
            start_identity = dict(**identity, method=method, draw=draw, seed=seed,
                                  cap=CAP, prompt_tokens=len(ids))
            fit_id = None if parent else backend.fit_digest(method, draw)
            if not dest.exists():
                check()
                backend.status("decode", index=index, task=task_id, method=method, draw=draw)
                answer = backend.generate(method, draw, ids)
                answer["text"] = answer.pop("completion")
                end_identity = dict(**start_identity, fit_sha256=fit_id)
                record = {**end_identity, **answer}
                validate_prediction(record, end_identity, tokenizer, eos, vocab_size)
                native.bind(dest, record)
            record = native.read(dest)
            validate_prediction(record, dict(**start_identity, fit_sha256=fit_id),
                                tokenizer, eos, vocab_size)
            members[name] = native.digest(dest)
            observed[method].append(float(record["elapsed_s"]))
            return name

        parent_name = produce("parent", None)
        for draw, arms in schedule(index):
            draw_file = folder / f"draw-{draw}.complete.json"
            if not draw_file.exists():
                check()
                if all(observed[a] for a in METHODS):
                    # Fit costs for all nine edits are known after the first full block.
                    # At earlier points the absolute deadline still applies inside every fit.
                    pending = [a for a in arms if not (folder / f"d{draw}_{a}.json").exists()]
                    expected = sum(statistics.median(observed[a]) for a in pending)
                    if pending and expected > remaining():
                        raise TimeoutError("Insufficient measured time for the next matched draw")
            names = [parent_name] + [produce(arm, draw) for arm in arms]
            native.bind(draw_file, dict(**identity, draw=draw, seed=SEEDS[draw],
                                        members={name: members[name] for name in names}))
            print(f"Matched {blockname}, draw {draw + 1}/3 complete", flush=True)
        require(len(members) == 10, "Incomplete ten-answer block")
        closed = folder / "complete.json"
        native.bind(closed, dict(**identity, members=members))
        blocks[blockname] = native.digest(closed)
        backend.status("block-complete", index=index, task=task_id, completed=len(blocks))
        if index == 0 and not (out / "timing.json").exists():
            backend.timing(observed, len(tasks) - 1)
    native.bind(out / "complete.json", dict(protocol=key, blocks=blocks))
    backend.status("complete", completed=len(blocks))


class NativeBackend:
    def __init__(self, model, tokenizer, out, rows, prefixes, check, load_seconds):
        import fit
        self.model, self.tokenizer, self.out = model, tokenizer, out
        self.rows, self.prefixes, self.states = rows, prefixes, {}
        self.fit, self.check = fit, check
        self.load_seconds = load_seconds

    def status(self, phase, **details):
        native.save(self.out / "status.json", dict(phase=phase, utc=time.time(), **details))

    def prompt(self, task):
        return self.prefixes[task["id"]]

    def fit_digest(self, method, draw):
        key = (method, draw)
        if key not in self.states:
            self.check()
            seed = SEEDS[draw]
            dest = self.out / "fits" / f"d{draw}_{method}"
            self.status("prepare-fit", draw=draw, method=method)
            state = self.fit.get_edit(self.model, self.tokenizer, self.rows[draw],
                                      method, seed, dest, self.check)
            receipt = native.read(dest / "fit.json")
            require(native.digest(dest / "adapter.pt") == receipt["sha256"],
                    "Fitted adapter checksum differs")
            self.states[key] = (state, receipt["sha256"])
        return self.states[key][1]

    def generate(self, method, draw, ids):
        import torch
        context = nullcontext() if method == "parent" else self.fit.use_edit(
            self.model, method, self.states[method, draw][0])
        with context, torch.inference_mode():
            return native.generate(self.model, self.tokenizer, {"ids": ids}, CAP, self.check)

    def timing(self, observed, remaining_blocks):
        per_block = sum(statistics.mean(v) * (1 if k == "parent" else 3)
                        for k, v in observed.items())
        fit_seconds = {p.parent.name: native.read(p)["fit_seconds"]
                       for p in (self.out / "fits").glob("d*_*/fit.json")}
        native.bind(self.out / "timing.json", dict(fit_seconds=fit_seconds,
            evidence="First registered ten-answer block; lengths on later problems may differ",
            measured_decode_seconds=observed, seconds_per_ten_answers=per_block,
            projected_remaining_generation_s=per_block * remaining_blocks,
            measured_checkpoint_load_s=self.load_seconds, closeout_reserve_s=RESERVE))


def run(args):
    import data
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = args.out
    now = time.time()
    window_path = out / "worker-window.json"
    if not window_path.exists():
        require(0 < args.deadline - now <= args.hours * 3600 + 1,
                "Deadline must be within the registered window, measured from admission")
        native.bind(window_path, dict(start=now, end=args.deadline, hours=args.hours,
                                      reserve_s=RESERVE))
    window = native.read(window_path)
    require(window["end"] == args.deadline and window["hours"] == args.hours
            and window["reserve_s"] == RESERVE, "Resume using the original deadline")
    end = time.monotonic() + (args.deadline - RESERVE - time.time())
    def remaining():
        return end - time.monotonic()
    def check():
        if remaining() <= 0:
            raise TimeoutError("Registered generation window ended")
    check()
    require(torch.cuda.device_count() == 1, "Expose exactly one idle GPU")
    require(torch.cuda.is_bf16_supported(), "Native BF16 is required")

    inputs = {k: args.inputs / f"{k}.json" for k in ("draws", "training", "prompts", "protocol-data")}
    draws, programs, tasks = (native.read(inputs[k]) for k in ("draws", "training", "prompts"))
    require(set(draws) == {str(seed) for seed in SEEDS}, "Unregistered draw keys")
    require(all(len(ids) == len(set(ids)) == 64 and set(ids) <= programs.keys()
                for ids in draws.values()), "Missing or duplicate training rows")
    require(len(tasks) == len({t["id"] for t in tasks}) == 48, "Unexpected external tasks")
    manifest = native.read(inputs["protocol-data"])
    require(manifest["revision"] == REVISION and manifest["cap"] == CAP
            and manifest["files"] == {p.name: native.digest(p) for k, p in inputs.items()
                                      if k != "protocol-data"}, "Data registration changed")
    pins = native.read(args.model_pins)
    verify_checkpoint(args.model, pins, check)
    check()
    started = time.monotonic()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prefixes = {t["id"]: data.render_prefix(tok, t["prompt"]) for t in tasks}
    rows = {i: data.prepare_training_rows(tok, programs, draws[str(seed)]) for i, seed in enumerate(SEEDS)}
    def digest_json(obj):
        return hashlib.sha256(native.canonical(obj)).hexdigest()
    require(digest_json(prefixes) == manifest["prompt_ids_sha256"] and
            {str(seed): digest_json(rows[i]) for i, seed in enumerate(SEEDS)} == manifest["native_rows_sha256"],
            "Native prompt IDs or marked positions differ from registration")
    check()
    model, report = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", experts_implementation="grouped_mm", output_loading_info=True)
    require(not any(report.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys",
                                             "error_msgs")), "Incomplete model load")
    require(model.config.model_type == "qwen3_moe" and len(model.model.layers) == 48,
            "Expected registered 48-layer routed Qwen architecture")
    model.requires_grad_(False).eval().to("cuda:0")
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - started
    eos = sorted(native.eos_set(model, tok))
    software = [HERE / x for x in ("run.py", "fit.py", "data.py")]
    software.extend(sorted((HERE / "kernels").glob("*.py")))
    protocol = dict(model="Qwen/Qwen3-30B-A3B-Instruct-2507", revision=REVISION,
                    checkpoint_manifest_sha256=native.digest(args.model_pins), cap=CAP,
                    seeds=list(SEEDS), methods=list(METHODS), eos_ids=eos, decode="singleton greedy, native cache",
                    inputs={k: native.digest(p) for k, p in inputs.items()},
                    code={str(p.relative_to(HERE)): native.digest(p) for p in software},
                    torch=torch.__version__, transformers=transformers.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))
    native.bind(out / "protocol.json", protocol)
    key = native.digest(out / "protocol.json")
    backend = NativeBackend(model, tok, out, rows, prefixes, check, load_seconds)
    if not (out / "warmup.json").exists():
        first = rows[0][0]
        with torch.inference_mode():
            sample = native.generate(model, tok, {"ids": first["ids"]}, 8, check)
        native.bind(out / "warmup.json", dict(protocol=key, steps=sample["steps"],
                    elapsed_s=sample["elapsed_s"], measured_load_s=load_seconds))
    stage_blocks(out, key, tasks, tok, eos, model.config.vocab_size, backend, check, remaining)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-pins", type=Path, default=HERE / "model-pins.json")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=23.75)
    parser.add_argument("--deadline", type=float, required=True, help="Original UTC Unix deadline")
    args = parser.parse_args()
    require(math.isfinite(args.hours) and RESERVE < args.hours * 3600 <= 23.75 * 3600,
            "The maximum window is 23 hours and 45 minutes")
    require(math.isfinite(args.deadline), "Invalid deadline")
    args.out.mkdir(parents=True, exist_ok=True)
    def interrupted(*_):
        raise TimeoutError("Interrupted; resume from the last saved prediction or optimizer step")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with (args.out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except TimeoutError as exc:
            native.save(args.out / "status.json", {"phase": "paused", "reason": str(exc),
                                                   "utc": time.time()})
            return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
