"""Fit each registered conventional and rival-update adapter on one source draw."""

import time
from .training import require
from .solver import solve_ranks
from .refresh import build

CANDIDATES = {"dgme16": "dgme_a0", "rival_dgme16": "dgme_a125", "site_lora16": "lora_s1125"}


def fit_dgme(w, fit, spectral, model, rows, directory, identity, check):
    import torch

    adapter, receipt = directory / "adapter.pt", directory / "fit.json"
    masks = [row["positions"] for row in rows]
    mask_file = directory / "positions.json"
    w.bind(
        mask_file,
        dict(protocol=identity["protocol"], source_ids=identity["source_ids"], positions=masks),
    )
    if not receipt.exists():
        start = time.monotonic()
        examples = [(row["ids"], row["target_ids"], row["positions"]) for row in rows]
        capture = fit.collect(model, examples, check=check)
        capture_s = time.monotonic() - start
        start = time.monotonic()
        # Same donor-calibrated regularization as the original head-to-head study.
        cache = fit.select(capture, masks)
        ridge = spectral.solve(cache, margin=2.0, ridge=0.03)["metrics"]["penalty"]
        left, right, metrics = solve_ranks(
            *(cache[k].numpy() for k in ("x", "d", "m", "example")), [16], ridge, margin=2.0
        )[16]
        metrics["normalization"] = cache["norm"]
        require(
            metrics["numerical_factor_rank"] == 16 and ridge > 0, "Invalid fitted ordinary edit"
        )
        state = dict(
            schema="code-margin-v1",
            metrics=metrics,
            left=torch.from_numpy(left.copy()),
            right=torch.from_numpy(right.copy()),
        )
        w.atomic(adapter, lambda f: torch.save(state, f))
        solve_s = time.monotonic() - start
        w.bind(
            receipt,
            dict(
                **identity,
                sha256=w.digest(adapter),
                bytes=adapter.stat().st_size,
                dose=0.5,
                original_fit_seconds=capture_s + solve_s,
                incremental_training_seconds=0.0,
                ancestor_sha256=None,
                capture_seconds=capture_s,
                solve_seconds=solve_s,
                metrics=metrics,
                positions=sum(map(len, masks)),
                masks_sha256=w.digest(mask_file),
            ),
        )


def fit_all(w, fit, spectral, model, rt, rows, out, protocol, draw, site, restored, check, mark):
    import torch

    location = out / "fits" / draw
    source_ids = [r["id"] for r in rows]

    def ident(arm):
        return dict(
            protocol=protocol,
            draw=draw,
            arm=arm,
            source_ids=source_ids,
            site=site,
            rank=16,
            candidate=CANDIDATES[arm],
        )

    def load(arm):
        folder = location / arm
        path = folder / "adapter.pt"
        receipt = w.read(folder / "fit.json")
        require(
            all(receipt.get(k) == v for k, v in ident(arm).items())
            and receipt["sha256"] == w.digest(path)
            and receipt["bytes"] == path.stat().st_size,
            "Fit binding differs",
        )
        state = torch.load(path, weights_only=True, map_location="cpu")
        require(
            state["left"].shape == (2048, 16)
            and state["right"].shape == (16, 512)
            and all(torch.isfinite(state[k]).all() for k in ("left", "right")),
            "Invalid rank-16 factors",
        )
        return state, receipt

    check()
    restored()
    mark("fitting", draw=draw, arm="dgme16")
    fit_dgme(w, fit, spectral, model, rows, location / "dgme16", ident("dgme16"), check)
    ordinary, ordinary_rec = load("dgme16")
    check()
    restored()
    mark("fitting", draw=draw, arm="rival_dgme16")
    # The refreshed state includes the half-dose baseline in its factors.
    rec = build(model, fit, w, out, protocol, draw, rows, ordinary, check)
    restored()
    root = out / "refresh" / draw
    source = root / "dgme_a125.pt"
    folder = location / "rival_dgme16"
    path = folder / "adapter.pt"
    if not (folder / "fit.json").exists():
        w.atomic(path, lambda f: f.write(source.read_bytes()))
        w.bind(
            folder / "fit.json",
            dict(
                **ident("rival_dgme16"),
                sha256=w.digest(path),
                bytes=path.stat().st_size,
                dose=rec["candidates"]["dgme_a125"]["dose"],
                original_fit_seconds=ordinary_rec["original_fit_seconds"],
                incremental_training_seconds=rec["parent_capture_seconds_charged"]
                + rec["rival_gradient_capture_seconds"]
                + rec["projection_seconds"],
                ancestor_sha256=ordinary_rec["sha256"],
                refresh_receipt_sha256=w.digest(root / "complete.json"),
            ),
        )
    rival, rival_rec = load("rival_dgme16")
    require(
        rival_rec["sha256"] == w.digest(source)
        and rival_rec["ancestor_sha256"] == ordinary_rec["sha256"],
        "Rival edit lineage differs",
    )
    check()
    restored()
    mark("fitting", draw=draw, arm="site_lora16")
    folder = location / "site_lora16"
    # The upstream training loop saves the AdamW state after every four programs.
    train_folder = location / "lora-training"
    if not (folder / "fit.json").exists():
        lora_path = w.fit_ce(
            model, rt, rows, 16, 0.0002, 188, train_folder, check, ident("site_lora16")
        )
        training = w.read(train_folder / "fit.json")
        raw = torch.load(lora_path, map_location="cpu", weights_only=True)
        require(
            set(raw) == {site}
            and training["sha256"] == w.digest(lora_path)
            and training["steps"] == 32
            and training["source_count"] == 64
            and training["trainable_parameters"] == 40960,
            "Wrong same-site LoRA recipe",
        )
        left, right = raw[site]
        state = dict(
            schema="code-margin-v1", metrics={"normalization": "rms"}, left=left, right=right
        )
        path = folder / "adapter.pt"
        w.atomic(path, lambda f: torch.save(state, f))
        w.bind(
            folder / "fit.json",
            dict(
                **ident("site_lora16"),
                sha256=w.digest(path),
                bytes=path.stat().st_size,
                dose=1.125,
                original_fit_seconds=training["seconds"],
                incremental_training_seconds=0.0,
                ancestor_sha256=None,
                optimizer_receipt_sha256=w.digest(train_folder / "fit.json"),
                lora_source_sha256=training["sha256"],
            ),
        )
    lora, lora_rec = load("site_lora16")
    restored()
    return dict(
        dgme16=(ordinary, ordinary_rec),
        rival_dgme16=(rival, rival_rec),
        site_lora16=(lora, lora_rec),
    )
