"""Validate the public 35B traces and optionally score each prefix inside WASI."""

from functools import lru_cache
from itertools import product
import json
import math

from inputs import canonical, require, sha

CAPS = (512, 2048)
EOS = {248044, 248046}
VOCAB = 248070  # Includes added tokens in the registered 35B tokenizer.


def trace_index(traces, tasks, draws, arms):
    """Check all identities and stop conditions before decoding any answers."""
    expected = set(product(tasks, draws, arms))
    records = {}
    for r in traces:
        key = (r["task"], r["draw"], r["arm"])
        require(key in expected and key not in records, f"Unexpected or duplicate trace: {key}")
        steps, ids = r["steps"], r["token_ids"]
        require(
            type(steps) is int and 1 <= steps <= CAPS[-1]
            and isinstance(ids, list)
            and ((r["stop"] == "eos" and len(ids) + 1 == steps)
                 or (r["stop"] == "limit" and len(ids) == steps == CAPS[-1]))
            and all(type(t) is int and 0 <= t < VOCAB and t not in EOS for t in ids),
            f"Malformed decoding trace: {key}",
        )
        seconds = r["elapsed_s"]
        require(
            type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0,
            f"Invalid elapsed time: {key}",
        )
        records[key] = r
    require(records.keys() == expected, "Missing traces")
    return records


def score(records, tasks, fixtures_path, tokenizer_file, wasi_dir, tokenizer_sha):
    """Return one binary verdict per problem, draw, method and token limit."""
    from tokenizers import Tokenizer
    import guest
    from grading import source_check

    raw = tokenizer_file.read_bytes()
    require(sha(raw) == tokenizer_sha, "Tokenizer changed")
    tokenizer = Tokenizer.from_buffer(raw)
    require(tokenizer.get_vocab_size() == VOCAB, "Different tokenizer vocabulary")
    fixtures = json.loads(fixtures_path.read_bytes())
    require(set(fixtures) == {t["id"] for t in tasks}, "Incomplete task fixtures")
    for t in tasks:
        f = fixtures[t["id"]]
        require(
            f["method"] == t["entry_point"] and sha(canonical(f["cases"])) == t["cases_sha256"],
            "Different tests for " + t["id"],
        )
    guest.RUNTIME = wasi_dir.resolve(strict=True)
    guest.machine.cache_clear()
    guest.machine()

    @lru_cache(maxsize=1152)
    def grade(task, source):
        f = fixtures[task]
        return int(source_check(source, f["method"], f["cases"])["passed"])

    return {
        (*key, cap): grade(key[0], tokenizer.decode(r["token_ids"][:cap], skip_special_tokens=False))
        for key, r in records.items()
        for cap in CAPS
    }
