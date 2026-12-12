"""Exercise the complete external block and resume loop using deterministic stand-ins for model operations."""

from collections import Counter
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import _worker


def check_blocks(kit, kernel, w):
    fit = SimpleNamespace()
    projection = SimpleNamespace(in_features=24, out_features=24)
    conventional = {f"qv-{i}": projection for i in range(20)}
    model = SimpleNamespace(
        model=SimpleNamespace(
            language_model=SimpleNamespace(
                layers=[
                    SimpleNamespace(
                        mlp=SimpleNamespace(
                            shared_expert=SimpleNamespace(down_proj=projection)
                        )
                    )
                ],
                config=SimpleNamespace(max_position_embeddings=8192),
            )
        ),
        get_input_embeddings=lambda: SimpleNamespace(
            weight=SimpleNamespace(dtype="bf16")
        ),
    )
    fit._sites = lambda model: (None, projection)
    fit.merged = lambda *args, **kwargs: nullcontext()
    adapter = SimpleNamespace(
        target_modules=lambda model: conventional,
        _fitting_mode=None,
        _adapter_hook=None,
        _copy_optimizer=None,
        native_rank8_lora=fit.merged,
    )
    tok = SimpleNamespace(
        eos_token_id=248046,
        apply_chat_template=lambda rows, **kw: rows[0]["content"],
        encode=lambda prompt, **kw: [1, 2],
        decode=lambda tokens, **kw: "".join(map(str, tokens)),
    )
    cuda = SimpleNamespace(
        device_count=lambda: 1,
        get_device_name=lambda: "toy",
        get_device_properties=lambda n: SimpleNamespace(total_memory=0),
    )
    states = {}

    def record(folder, state, seconds=0.0):
        artifact = folder / "adapter.pt"
        w.save(artifact, {"fixture": folder.parent.name + "/" + folder.name})
        states[artifact] = state
        w.save(
            folder / "fit.json",
            {
                "seconds": seconds,
                "source_count": 64,
                "steps": 32,
                "sha256": w.digest(artifact),
            },
        )
        return artifact

    def ce(model, api, rows, rank, rate, seed, folder, check, identity):
        pair = (SimpleNamespace(shape=(24, rank)), SimpleNamespace(shape=(rank, 24)))
        return record(folder, {name: pair for name in api.target_modules(model)})

    def dgme(model, rows, fit, w, folder, identity, check):
        return record(folder, {"metrics": {"numerical_factor_rank": 16}})

    torch = SimpleNamespace(
        __version__="toy",
        cuda=cuda,
        version=SimpleNamespace(cuda="toy"),
        bfloat16="bf16",
        inference_mode=nullcontext,
        load=lambda path, **kw: states[path],
    )

    def encode(panels, tok):
        return {r["id"]: {} for r in panels["train"]["programs"]}, None, None

    emitted = Counter()

    def generate(model, tok, row, limit, check):
        if limit != 16:
            if sum(emitted.values()) == 5 and not resume:
                raise TimeoutError(
                    "synthetic interruption between two completed predictions"
                )
            emitted[row["id"]] += 1
        return dict(
            completion="2",
            token_ids=[2],
            steps=2,
            stop="eos",
            ttft_s=0.0,
            after_first_s=0.0,
            elapsed_s=0.01,
        )

    with tempfile.TemporaryDirectory() as temp, ExitStack() as edits:
        out = Path(temp)
        w.save(out / "window.json", {"compute_end": time.time() + 300, "gpu": "0"})
        edits.enter_context(
            patch.dict(
                sys.modules,
                torch=torch,
                transformers=SimpleNamespace(__version__="toy"),
            )
        )
        edits.enter_context(patch.dict(_worker.os.environ, CUDA_VISIBLE_DEVICES="0"))
        replacements = [
            (w, "encode", encode),
            (w, "known_module", lambda *args: fit),
            (w, "fit_ce", ce),
            (w.old, "load_module", lambda *args: adapter),
            (w.old, "load35", lambda *args: (model, tok)),
            (w.old, "eos_set", lambda *args: {248046}),
            (w.old, "generate", generate),
            (_worker, "fit_dgme", dgme),
        ]
        for module, name, value in replacements:
            edits.enter_context(patch.object(module, name, value))
        resume = False
        try:
            _worker.run(kit, kernel, out, out / "model")
        except TimeoutError as error:
            assert "synthetic interruption" in str(error)
        else:
            raise AssertionError("Expected interrupted first invocation")
        before = {p: w.digest(p) for p in (out / "blocks").glob("*/*/*/*.json")}
        assert len(before) == 5
        resume = True
        _worker.run(kit, kernel, out, out / "model")
        sealed = w.read(out / "complete.json")["blocks"]
        cells = 0
        for block, digest in sealed.items():
            location = out / "blocks" / block
            assert w.digest(location / "complete.json") == digest
            receipt = w.read(location / "complete.json")
            assert len(receipt["files"]) == 9 * len(receipt["tasks"])
            for name, h in receipt["files"].items():
                assert w.digest(location / name) == h
            cells += len(receipt["files"])
        assert (
            len(sealed) == 6
            and cells == 216
            and len(emitted) == 24
            and set(emitted.values()) == {9}
        )
        assert all(w.digest(p) == h for p, h in before.items())
        victim = next(iter(before))
        row = w.read(victim)
        row["completion"] = "changed"
        victim.write_text(json.dumps(row))
        try:
            _worker.run(kit, kernel, out, out / "model")
        except ValueError as error:
            assert "tokenization" in str(error)
        else:
            raise AssertionError("Changed saved completion was accepted")
    print(
        "Synthetic decoder resumed after 5 rows, closed 216 unique cells, and rejected an altered saved completion.",
        flush=True,
    )
