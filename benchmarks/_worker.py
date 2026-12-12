"""Run two new four-fit draws against one shared parent on external coding prompts."""

from contextlib import nullcontext
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def site_training(rt, fit):
    """Use the verified CE implementation with exactly the native DGME projection."""

    def sites(model):
        down = fit._sites(model)[1]
        text = model.model.language_model
        if down is not text.layers[-1].mlp.shared_expert.down_proj:
            raise ValueError("DGME projection and LoRA projection differ")
        return {f"layers.{len(text.layers) - 1}.mlp.shared_expert.down_proj": down}

    return SimpleNamespace(
        target_modules=sites,
        _fitting_mode=rt._fitting_mode,
        _adapter_hook=rt._adapter_hook,
        _copy_optimizer=rt._copy_optimizer,
    )


def fit_dgme(model, train, fit, w, folder, identity, check):
    import torch
    import spectral64
    from solver import solve_ranks

    path, receipt = folder / "adapter.pt", folder / "fit.json"
    w.bind(folder / "identity.json", identity)
    if not receipt.exists():
        t = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        source = [(r["ids"], r["target_ids"], r["positions"]) for r in train]
        cache = fit.collect(model, source, check=check)
        captured = time.monotonic() - t
        ridge = spectral64.solve(cache)["metrics"]["penalty"]
        arrays = (cache[k].numpy() for k in ("x", "d", "m", "example"))
        left, right, metrics = solve_ranks(*arrays, [16], ridge)[16]
        metrics.update(normalization=cache["norm"])
        state = dict(
            schema="code-margin-v1",
            metrics=metrics,
            left=torch.from_numpy(left),
            right=torch.from_numpy(right),
        )
        w.atomic(path, lambda f: torch.save(state, f))
        w.save(
            receipt,
            dict(
                sha256=w.digest(path),
                seconds=time.monotonic() - t,
                capture_seconds=captured,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                source_count=len(source),
                selected_tokens=len(cache["m"]),
                stored_factor_coefficients=int(left.size + right.size),
                reader_coefficients_optimized=int(right.size),
                spectral_writer_coefficients=int(left.size),
                metrics=metrics,
                identity=identity,
            ),
        )
    if (
        w.read(receipt)["sha256"] != w.digest(path)
        or w.read(receipt)["identity"] != identity
    ):
        raise ValueError(
            "DGME fit receipt differs from stored factors or training draw"
        )
    return path


def run(registered_inputs, kernel, output, checkpoint):
    """Use the frozen numerical kernels with caller-supplied filesystem locations."""
    sys.path.insert(0, str(registered_inputs))
    import torch
    import transformers

    sys.path.insert(0, str(kernel))
    import run as frozen
    import worker64 as w

    spec, clock = (
        w.read(registered_inputs / "protocol.json"),
        w.read(output / "window.json"),
    )
    key = w.digest(registered_inputs / "protocol.json")
    check = lambda: w.old.check_time(clock["compute_end"])

    def mark(phase, **detail):
        w.save(output / "status.json", dict(utc=time.time(), phase=phase, **detail))

    check()
    frozen.verify_release(kernel)
    if (
        w.digest(kernel / "inputs/train.json") != spec["training_sha256"]
        or w.digest(registered_inputs / "donor-full.json") != spec["donor_sha256"]
        or w.digest(registered_inputs / "panel.json") != spec["panel_sha256"]
        or os.environ.get("CUDA_VISIBLE_DEVICES") != clock["gpu"]
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("Unregistered inputs or GPU")
    fit = w.known_module("external_dgme", w.fit_path, w.OLD_FIT)
    rt = w.old.load_module(
        "external_lora", w.VENDOR / "rank8_lora.py", w.old.KIT_HASHES["rank8_lora"]
    )
    verifier = w.old.load_module(
        "external_verify",
        w.VENDOR / "checkpoint_verify.py",
        w.old.KIT_HASHES["checkpoint_verify"],
    )
    mark("loading")
    start = time.monotonic()
    model, tok = w.old.load35(checkpoint, w.VENDOR / "model.json", verifier, output)
    load_seconds = time.monotonic() - start
    site = site_training(rt, fit)
    ordinary_sites, terminal = rt.target_modules(model), site.target_modules(model)
    if len(ordinary_sites) != 20 or len(terminal) != 1 or tok.eos_token_id != 248046:
        raise ValueError("Wrong baseline architecture or tokenizer")
    if (
        model.get_input_embeddings().weight.dtype != torch.bfloat16
        or w.old.REVISION != spec["revision"]
    ):
        raise ValueError("Different native checkpoint or precision")
    train, _, _ = w.encode(
        dict(
            train=w.read(kernel / "inputs/train.json"),
            donor=w.read(registered_inputs / "donor-full.json"),
            rosters={"blocks": spec["draws"]},
        ),
        tok,
    )
    rows = []
    limit = spec["decoder"]["limit"]
    for row in w.read(registered_inputs / "panel.json")["programs"]:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )
        ids = tok.encode(prompt, add_special_tokens=False)
        if (
            not ids
            or len(ids) + limit
            > model.model.language_model.config.max_position_embeddings
        ):
            raise ValueError(
                "External prompt and full token allowance must fit without truncation"
            )
        rows.append(dict(id=row["id"], ids=ids))
    runtime = dict(
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
        revision=w.old.REVISION,
        gpu=clock["gpu"],
        device=torch.cuda.get_device_name(),
        device_total_bytes=torch.cuda.get_device_properties(0).total_memory,
        cuda_runtime=torch.version.cuda,
        bf16=True,
        attention="sdpa",
        experts="grouped_mm",
        eos=sorted(w.old.eos_set(model, tok)),
        conventional_sites=list(ordinary_sites),
        same_dgme_and_lora_site=list(terminal),
        prompt_tokens={r["id"]: len(r["ids"]) for r in rows},
        protocol=key,
    )
    w.bind(output / "runtime.json", runtime)
    warm = rows[0]
    with torch.inference_mode():
        z = w.old.generate(model, tok, warm, 16, check)
    w.save(
        output / "restart-cost-latest.json",
        dict(
            load_seconds=load_seconds,
            warm_seconds=z["elapsed_s"],
            warm_steps=z["steps"],
        ),
    )
    methods = spec["arms"][1:]
    states, hashes = {}, {}

    def load_fit(draw, arm):
        index = (draw, arm)
        if index in states:
            return
        group = [train[ident] for ident in spec["draws"][draw]]
        folder = output / "fits" / draw / arm
        identity = dict(
            protocol=key, draw=draw, arm=arm, source_ids=spec["draws"][draw]
        )
        check()
        mark("fit", draw=draw, arm=arm)
        if arm == "dgme16":
            path = fit_dgme(model, group, fit, w, folder, identity, check)
        else:
            api = site if arm == "site_lora16" else rt
            rank = 8 if arm == "lora8" else 16
            rate = spec["recipe"]["lora_rates"][arm]
            path = w.fit_ce(
                model,
                api,
                group,
                rank,
                rate,
                spec["recipe"]["optimizer_seed"],
                folder,
                check,
                identity,
            )
        state = torch.load(path, weights_only=True, map_location="cpu")
        h = w.digest(path)
        receipt = w.read(folder / "fit.json")
        if receipt["sha256"] != h or receipt["source_count"] != 64:
            raise ValueError("Unverified or incomplete fresh fit")
        if arm == "dgme16":
            if state["metrics"]["numerical_factor_rank"] != 16:
                raise ValueError("DGME writer rank changed")
        else:
            expected = terminal if arm == "site_lora16" else ordinary_sites
            if set(state) != set(expected) or receipt["steps"] != 32:
                raise ValueError(
                    "Incomplete LoRA training or different target matrices"
                )
            for name, (b, a) in state.items():
                m = expected[name]
                if b.shape != (m.out_features, rank) or a.shape != (
                    rank,
                    m.in_features,
                ):
                    raise ValueError("Incorrect LoRA shape on " + name)
        hashes[index], states[index] = h, state

    def context(draw, arm):
        if arm == "parent":
            return nullcontext()
        state = states[draw, arm]
        if arm == "dgme16":
            return fit.merged(model, state, dose=0.5)
        if arm == "site_lora16":
            b, a = state[next(iter(terminal))]
            # Use the same native matrix merge as DGME; LoRA alpha/r = 1.
            return fit.merged(
                model,
                dict(
                    schema="code-margin-v1",
                    metrics={"normalization": "rms"},
                    left=b,
                    right=a,
                ),
                dose=1.0,
            )
        return rt.native_rank8_lora(model, state, rank=8 if arm == "lora8" else 16)

    def verify(z, r, identity):
        if any(z.get(k) != v for k, v in identity.items()) or z["prompt_tokens"] != len(
            r["ids"]
        ):
            raise ValueError("Prediction metadata does not match this protocol")
        tokens, steps = z["token_ids"], z["steps"]
        if (
            steps < 1
            or steps > limit
            or not (
                (z["stop"] == "limit" and steps == len(tokens) == limit)
                or (z["stop"] == "eos" and steps == len(tokens) + 1)
            )
            or tok.decode(
                tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            != z["completion"]
        ):
            raise ValueError("Prediction tokenization or endpoint is inconsistent")

    def predictions(block, ib, draw, arm, group):
        if arm != "parent":
            load_fit(draw, arm)
        members = {}
        digest = hashes.get((draw, arm))
        with context(draw, arm), torch.inference_mode():
            for r in group:
                identity = dict(
                    task=r["id"], draw=draw, arm=arm, protocol=key, fit_sha256=digest
                )
                rel = str(Path(draw) / arm / (w.shatext(r["id"]) + ".json"))
                p = block / rel
                if not p.exists():
                    check()
                    mark("generating", block=ib, draw=draw, arm=arm, task=r["id"])
                    out = w.old.generate(model, tok, r, limit, check)
                    w.bind(p, dict(**identity, prompt_tokens=len(r["ids"]), **out))
                verify(w.read(p), r, identity)
                members[rel] = w.digest(p)
        return members

    offset, ib, n, blocks = 0, 0, 4, {}
    while offset < len(rows):
        check()
        block = output / "blocks" / f"{ib:03d}"
        group = rows[offset : offset + n]
        ids = [r["id"] for r in group]
        parent = predictions(block, ib, "shared", "parent", group)
        files = dict(parent)
        shift = ib % len(methods)
        for draw in ("A", "B") if ib % 2 == 0 else ("B", "A"):
            subset = dict(parent)
            for arm in methods[shift:] + methods[:shift]:
                subset.update(predictions(block, ib, draw, arm, group))
            w.bind(
                block / (draw + "-complete.json"),
                dict(protocol=key, tasks=ids, files=subset),
            )
            files.update(subset)
        w.bind(block / "complete.json", dict(protocol=key, tasks=ids, files=files))
        blocks[block.name] = w.digest(block / "complete.json")
        if ib == 0:
            timing = sum(w.read(block / p)["elapsed_s"] for p in files)
            new_size = 4 if timing <= 720 else 2
            if not (output / "calibration.json").exists():
                fits = {
                    f"{d}/{a}": w.read(output / "fits" / d / a / "fit.json")["seconds"]
                    for d, a in states
                }
                w.bind(
                    output / "calibration.json",
                    dict(
                        first_matched_block_tasks=len(group),
                        generation_seconds=timing,
                        remaining_decode_estimate_seconds=1.5
                        * timing
                        * (len(rows) - len(group))
                        / len(group),
                        fit_seconds=fits,
                        original_load_seconds=load_seconds,
                        grader_runs_off_gpu=True,
                        recovery_upper_estimate_seconds=load_seconds
                        + max(fits.values()) / 32
                        + max(w.read(block / p)["elapsed_s"] for p in files),
                        subsequent_block_size=new_size,
                        protocol=key,
                    ),
                )
            n = w.read(output / "calibration.json")["subsequent_block_size"]
        offset += len(group)
        ib += 1
    w.bind(output / "complete.json", dict(protocol=key, blocks=blocks))
    mark("closed")
