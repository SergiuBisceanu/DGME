"""Grade an independently generated study in the pinned CPython WASI guest."""

import argparse
import csv
import json
from pathlib import Path
from functools import lru_cache

from inputs import HERE, canonical, require, sha


def read(p):
    return json.loads(Path(p).read_bytes())


def portable_study(settings, panel, training):
    from generate import ARMS, DRAWS

    study = settings["study"]
    require(study in DRAWS, "Unknown study")
    expected_draws = {draw: training["draws"][draw] for draw in DRAWS[study]}
    require(settings["draws"] == expected_draws, "Training roster or program order differs")
    require(
        tuple(settings["arms"]) == ARMS and settings["cap"] == 2048,
        "Different study arms or decoder budget",
    )
    require(settings["prompts_sha256"] == sha(canonical(panel)), "Prompt registration differs")
    for field in ("model_revision", "train_sha256", "donor_sha256"):
        require(settings[field] == training[field], f"Different registered {field}")
    for field in ("torch", "transformers", "cuda"):
        require(settings[field] == training["runtime"][field], f"Different native {field} version")
    return study


def verified_fits(run, protocol, rosters, pilot_hashes=None):
    """Check each fitted edit once, before running any submitted programs."""
    candidates = {
        "dgme16": ("dgme_a0", 0.5),
        "rival_dgme16": ("dgme_a125", 1.0),
        "site_lora16": ("lora_s1125", 1.125),
    }
    hashes = {}
    for draw, sources in rosters.items():
        receipts = {arm: read(run / "fits" / draw / arm / "fit.json") for arm in candidates}
        require(
            receipts["rival_dgme16"]["ancestor_sha256"] == receipts["dgme16"]["sha256"],
            "Rival update started from a different ordinary edit",
        )
        for arm, (candidate, dose) in candidates.items():
            directory = run / "fits" / draw / arm
            fit = receipts[arm]
            # A zero refresh reuses the ordinary factors at their original half dose.
            if arm == "rival_dgme16" and fit["dose"] == 0.5:
                refresh = read(run / "refresh" / draw / "complete.json")
                require(
                    refresh["candidates"][candidate].get("zero_step") is True
                    and refresh["files"][candidate + ".pt"] == fit["sha256"],
                    "Unverified zero-step refresh",
                )
                dose = 0.5
            require(
                fit["protocol"] == protocol
                and fit["draw"] == draw
                and fit["source_ids"] == sources
                and fit["arm"] == arm
                and fit["candidate"] == candidate
                and fit["dose"] == dose
                and fit["site"] == "layers.39.mlp.shared_expert.down_proj"
                and fit["rank"] == 16,
                f"Different fit registration for {draw}/{arm}",
            )
            if pilot_hashes is None:
                adapter = directory / "adapter.pt"
                require(
                    fit["bytes"] == adapter.stat().st_size
                    and fit["sha256"] == sha(adapter.read_bytes()),
                    "Changed adapter",
                )
            else:
                require(
                    fit["sha256"] == pilot_hashes[draw][arm],
                    "Pilot fit differs from independently verified archive",
                )
            hashes[draw, arm] = fit["sha256"]
    return hashes


def grade(run, fixtures_path, prompts_path, tokenizer_file, wasi_dir, dest):
    from tokenizers import Tokenizer
    import guest
    from grading import source_check
    from replay import summarize

    from generate import ARMS, DRAWS

    panel = read(prompts_path)
    close = read(run / "complete.json")
    train = read(HERE / "training.json")
    portable = (run / "protocol.json").exists()
    if portable:
        settings = read(run / "protocol.json")
        key = sha((run / "protocol.json").read_bytes())
        study = portable_study(settings, panel, train)
    else:
        # Original native exports bind the run to its published inference protocol.
        registration = read(run / "binding.json")
        key = registration["protocol"]
        studies = [
            s
            for s in DRAWS
            if (HERE / (s + ".json")).exists()
            and read(HERE / (s + ".json"))["evidence_sha256"]["inference_protocol"] == key
        ]
        require(len(studies) == 1, "Unknown native protocol")
        (study,) = studies
    draws = DRAWS[study]
    require(
        sha(tokenizer_file.read_bytes()) == train["model_sha256"]["tokenizer.json"],
        "Different tokenizer JSON",
    )
    tok = Tokenizer.from_file(str(tokenizer_file))
    vocab = tok.get_vocab_size()
    fixtures = read(fixtures_path)
    require(close["protocol"] == key, "Different study protocol")
    expected = read(HERE / (study + "-inputs.json"))["tasks"]
    require(
        [r["id"] for r in panel] == [r["id"] for r in expected]
        and set(fixtures) == {r["id"] for r in panel},
        "Different task set",
    )
    for info, task in zip(expected, panel, strict=True):
        require(
            sha(task["prompt"].encode()) == info["prompt_sha256"]
            and task["entry_point"] == info["entry_point"]
            and task["stratum"] == info["stratum"],
            "Prompt or function interface differs",
        )
    require(set(close["blocks"]) == {f"{i:03}" for i in range(len(expected))}, "Incomplete study")
    pilot = not portable and study == "private"
    hashes = verified_fits(
        run,
        key,
        {draw: train["draws"][draw] for draw in draws},
        read(HERE / "private.json")["native_fit_sha256"] if pilot else None,
    )
    guest.RUNTIME = wasi_dir.resolve()
    guest.machine.cache_clear()
    guest.machine()
    entries = {r["id"]: r["entry_point"] for r in panel}
    for t in expected:
        f = fixtures[t["id"]]
        cases = f["cases"] if study == "external" else f
        require(sha(canonical(cases)) == t["cases_sha256"], "Different tests for " + t["id"])
        if study == "external":
            require(f["method"] == entries[t["id"]], "Different Solution method")

    @lru_cache(maxsize=384)
    def evaluate(tid, code):
        if study == "external":
            return source_check(code, entries[tid], fixtures[tid]["cases"])["passed"]
        return all(guest.fixtures(code, entries[tid], fixtures[tid]))

    rows = []
    for i, t in enumerate(panel):
        block = run / "blocks" / f"{i:03}"
        seal = read(block / "complete.json")
        require(
            close["blocks"][f"{i:03}"] == sha((block / "complete.json").read_bytes())
            and seal["protocol"] == key
            and seal.get("tasks", [seal.get("task")]) == [t["id"]],
            "Block identity differs",
        )
        members = seal.get("members", seal.get("files"))
        require(
            set(members) == {f"{d}/{arm}/{t['id']}.json" for d in draws for arm in ARMS},
            "Partial or extended block",
        )
        for draw in draws:
            for arm in ARMS:
                rel = f"{draw}/{arm}/{t['id']}.json"
                p = block / rel
                r = read(p)
                ids = r["token_ids"]
                steps = r["steps"]
                require(
                    members[rel] == sha(p.read_bytes())
                    and (r["protocol"], r["draw"], r["arm"], r["task"], r["block"])
                    == (key, draw, arm, t["id"], i),
                    "Trace identity differs",
                )
                require(
                    type(steps) is int
                    and all(
                        type(j) is int and 0 <= j < vocab and j not in {248044, 248046} for j in ids
                    )
                    and 1 <= steps <= 2048
                    and (
                        (r["stop"] == "eos" and len(ids) + 1 == steps)
                        or (r["stop"] == "limit" and len(ids) == steps == 2048)
                    ),
                    "Invalid EOS or capped response",
                )
                require(r["fit_sha256"] == hashes[draw, arm], "Trace and saved fit differ")
                for cap in (512, 2048):
                    code = tok.decode(ids[:cap], skip_special_tokens=False)
                    if cap == 2048:
                        require(code == r["completion"], "Decoded text differs")
                    rows.append(
                        dict(
                            task=t["id"],
                            draw=draw,
                            arm=arm,
                            cap=cap,
                            passed=str(int(evaluate(t["id"], code))),
                            endpoint_stop="eos" if r["stop"] == "eos" and steps <= cap else "limit",
                            steps_at_cap=min(steps, cap),
                            full_elapsed_s=r["elapsed_s"],
                        )
                    )
    with dest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    strata = (
        ["calendar", "images", "accounting", "formats"]
        if study == "private"
        else ["Easy", "Medium", "Hard"]
    )
    return summarize(
        rows,
        dict(
            tasks=expected,
            draws=draws,
            bootstrap_seed=2026121007 if study == "private" else 2026121061,
            stratum_order=strata,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "fixtures", "prompts", "tokenizer", "wasi-dir", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    print(
        json.dumps(
            grade(args.run, args.fixtures, args.prompts, args.tokenizer, args.wasi_dir, args.out),
            indent=2,
        )
    )
