"""Read the four-arm problem blocks and the nine fitted-adapter receipts."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "rival_update"
ARMS = ("parent", "dgme16", "attention_lora16", "site_lora16")
DRAWS = (0, 1, 2)


def read(path):
    return json.loads(path.read_bytes())


def require(valid, message):
    if not valid:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(r):
    return r["task"], r["method"], r["draw"]


def panel():
    return read(SHARED / "external-inputs.json")["tasks"]


def verify_registration():
    proto = read(HERE / "protocol.json")
    pins = read(HERE / "receipts.json")
    for name, digest in {**proto["code"], **pins["artifacts"]}.items():
        require(sha(HERE / name) == digest, f"Changed registered file {name}")
    require(
        sha(HERE / "protocol.json") == pins["native_protocol_sha256"],
        "Changed native protocol",
    )
    require(
        sha(SHARED / "external-inputs.json")
        == read(HERE / "protocol-data.json")["data"]["external_input_manifest_sha256"],
        "Different problem panel",
    )
    return proto


def from_native(export):
    """Read a completed refit; verify its model, inputs, fits, draws and prediction seals."""
    cfg = read(export / "protocol.json")
    orig = read(HERE / "protocol.json")
    for k in (
        "cap",
        "checkpoint_manifest_sha256",
        "code",
        "decode",
        "eos_ids",
        "inputs",
        "methods",
        "model",
        "revision",
        "seeds",
    ):
        require(cfg[k] == orig[k], f"Different registered {k}")
    run_digest = sha(export / "protocol.json")
    final = read(export / "complete.json")
    require(
        final["protocol"] == run_digest
        and set(final["blocks"]) == {f"{i:03d}" for i in range(48)},
        "Incomplete native study",
    )
    rosters = read(HERE / "draws.json")
    registered = {(f["draw"], f["method"]): f for f in read(HERE / "fits.json")}
    fits = []
    adapters = {}
    for d, seed in enumerate(cfg["seeds"]):
        for arm in ARMS[1:]:
            location = export / "fits" / f"d{d}_{arm}"
            fit = read(location / "fit.json")
            identity = read(location / "identity.json")
            reference = registered[d, arm]
            require(
                fit["source_ids"] == rosters[str(seed)]
                and fit["source_count"] == 64
                and fit["registration"] == identity
                and identity["arm"] == arm
                and identity["draw"] == seed
                and identity["rank"] == 16
                and identity["deployment_scale"] == reference["deployment_scale"]
                and all(
                    fit[field] == reference[field]
                    for field in ("tied_expert_matrices", "factor_entries", "optimized_entries")
                ),
                "Unexpected training draw or adapter",
            )
            adapter = location / "adapter.pt"
            adapters[d, arm] = sha(adapter)
            require(
                fit["sha256"] == adapters[d, arm] and fit["bytes"] == adapter.stat().st_size,
                "Changed fitted adapter",
            )
            fields = (
                "capture_seconds",
                "fit_seconds",
                "incremental_wall_seconds",
                "bytes",
                "tied_expert_matrices",
                "factor_entries",
                "optimized_entries",
                "sha256",
            )
            fits.append(
                dict(
                    draw=d,
                    seed=seed,
                    method=arm,
                    receipt_sha256=sha(location / "fit.json"),
                    deployment_scale=identity["deployment_scale"],
                    **{f: fit[f] for f in fields},
                )
            )
    predictions = []
    for i, task in enumerate(panel()):
        block = export / "blocks" / f"{i:03d}"
        require(
            sha(block / "complete.json") == final["blocks"][block.name],
            "Wrong block receipt",
        )
        seal = read(block / "complete.json")
        identity = dict(index=i, task=task["id"], protocol=run_digest)
        ordered = [("parent", None, "parent.json")]
        ordered += [(arm, d, f"d{d}_{arm}.json") for d in DRAWS for arm in ARMS[1:]]
        require(
            all(seal[k] == v for k, v in identity.items())
            and set(seal["members"]) == {f for _, _, f in ordered},
            "Unexpected problem members",
        )
        for d in DRAWS:
            paths = ["parent.json"] + [f"d{d}_{arm}.json" for arm in ARMS[1:]]
            expected = dict(
                **identity,
                draw=d,
                seed=cfg["seeds"][d],
                members={f: seal["members"][f] for f in paths},
            )
            require(
                read(block / f"draw-{d}.complete.json") == expected,
                "Different matched draw",
            )
        for arm, d, name in ordered:
            path = block / name
            digest = sha(path)
            require(digest == seal["members"][name], "Changed generation")
            answer = read(path)
            expected = dict(
                **identity,
                method=arm,
                draw=d,
                cap=2048,
                fit_sha256=adapters.get((d, arm)),
                seed=None if d is None else cfg["seeds"][d],
            )
            require(
                all(answer[k] == v for k, v in expected.items()),
                "Wrong generation identity",
            )
            fields = (
                "task",
                "draw",
                "method",
                "stop",
                "steps",
                "ttft_s",
                "elapsed_s",
                "after_first_s",
                "prompt_tokens",
                "token_ids",
            )
            predictions.append(
                dict(
                    stratum=task["stratum"],
                    trace_sha256=digest,
                    **{k: answer[k] for k in fields},
                )
            )
    return predictions, fits
