"""Rebuild the registered prompts, training rows and three rosters from the public inputs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

from records import HERE, SHARED, read, require, sha, verify_registration

sys.path.insert(0, str(SHARED))
from inputs import canonical, restore

sys.path.insert(0, str(HERE.parents[1] / "method"))
from selector import canonical_reference, transfer, validate_receipt


def prepare(corpus, output):
    verify_registration()
    reg = read(HERE / "protocol-data.json")
    count, checks = restore(corpus, output)
    require((count, checks) == (48, 4316), "Benchmark coverage changed")
    source = {}
    for kind in ("train", "donor"):
        raw = gzip.decompress((SHARED / f"{kind}.json.gz").read_bytes())
        require(
            hashlib.sha256(raw).hexdigest() == reg["data"][f"{kind}_sha256"],
            "Different MBPP source or donor",
        )
        source[kind] = json.loads(raw)["programs"]
    training = {}
    for row in source["train"]:
        uid = row["id"]
        d = source["donor"][uid]
        ref = canonical_reference(row["target"])
        receipt = row["wrapper_verification"]
        validate_receipt(ref, receipt)
        result = transfer(
            ref,
            d["donor_ids"],
            d["donor_offsets"],
            d["donor_gold_minus_best_other"],
            d["donor_ids"],
            d["donor_offsets"],
            10**8,
        )
        spans = result["selected_character_spans"]
        require(spans == d["selected_character_spans"], "Different marked positions")
        training[uid] = dict(
            prompt=row["prompt"],
            reference=ref,
            spans=spans,
            drop_initial=bool(
                d["wrapper_policy"]["requested"]
                and receipt["plain_pass"]
                and receipt["fenced_pass"]
            ),
        )
    draws = {}
    for seed in reg["draws"]:

        def order(uid):
            return hashlib.sha256(f"{reg['study']}:{seed}:{uid}".encode()).digest(), uid

        draws[seed] = sorted(training, key=order)[: reg["programs_per_draw"]]
    require(
        len(training) == 128 and draws == read(HERE / "draws.json"),
        "Different MBPP sampling",
    )
    for name, obj in (("draws", draws), ("training", training), ("protocol-data", reg)):
        file = output / f"{name}.json"
        data = canonical(obj) + b"\n"
        require(
            not file.exists() or file.read_bytes() == data,
            f"Existing file differs: {file}",
        )
        file.write_bytes(data)
    for name, digest in read(HERE / "protocol.json")["inputs"].items():
        require(
            sha(output / f"{name}.json") == digest, "Different registered model inputs"
        )
    print(
        f"Restored {count} prompts, {checks} test cases, and three matched 64-program draws."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path, help="Pinned LeetCodeDataset test JSONL")
    cli.add_argument(
        "output", type=Path, help="Directory for inputs and local grading fixtures"
    )
    args = cli.parse_args()
    prepare(args.corpus, args.output)
