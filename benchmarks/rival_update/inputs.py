"""Restore the published external roster and registered test subset from a pinned JSONL."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(x):
    return json.dumps(
        x, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def make_prompt(row):
    statement, split, limits = (
        row["problem_description"].replace("\xa0", " ").partition("Constraints:")
    )
    require(split, "Missing domain constraints")
    statement = statement.replace("109 + 7", "10^9 + 7")
    if row["task_id"] == "longest-subsequence-with-decreasing-adjacent-difference":
        statement = re.sub(
            r"\bseq([012m])\b", r"seq[\1]", statement.replace("seqm - 1", "seq[m-1]")
        )
    if row["task_id"] == "maximum-multiplication-score":
        statement = re.sub(r"\bi([0-3])\b", r"i_\1", statement)
    limits = re.sub(r"(?<!\d)10(15|[3-9])(?!\d)", r"10^\1", limits)
    return (
        "Implement the specified Solution method in Python. Return the complete class and any imports as "
        "Python code only. Python standard-library imports are available.\n\n"
        + (statement + split + limits).strip()
        + "\n\n"
        + row["starter_code"].strip()
    )


def literals(node):
    require(
        isinstance(node, ast.Assert)
        and isinstance(node.test, ast.Compare)
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.Eq),
        "Unsupported case predicate",
    )
    call = node.test.left
    require(
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "candidate"
        and not call.args,
        "Expected a literal keyword call",
    )
    kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    require(None not in kwargs and len(kwargs) == len(call.keywords), "Unsupported kwargs")
    value = ast.literal_eval(node.test.comparators[0])
    require(type(value) in (bool, int), "Unexpected answer type")
    return dict(kwargs=kwargs, value=value)


def restore(corpus, output):
    spec = json.loads((HERE / "external-inputs.json").read_bytes())
    raw = corpus.read_bytes()
    require(sha(raw) == spec["corpus_sha256"], "Use the dataset revision in external-inputs.json")
    rows = {r["task_id"]: r for r in map(json.loads, raw.splitlines())}
    prompts = []
    fixtures = {}
    for t in spec["tasks"]:
        row = rows[t["id"].removeprefix("lc-")]
        prompt = make_prompt(row)
        require(sha(prompt.encode()) == t["prompt_sha256"], "Prompt differs: " + t["id"])
        prompts.append(
            dict(
                id=t["id"],
                prompt=prompt,
                entry_point=t["entry_point"],
                stratum=t["stratum"],
                family_id=t["family_id"],
            )
        )
        nodes = ast.parse(row["test"]).body
        require(
            len(nodes) == 1 and isinstance(nodes[0], ast.FunctionDef) and nodes[0].name == "check",
            "Unrecognized released tests",
        )
        cases = [literals(nodes[0].body[i]) for i in t["assertion_indices"]]
        require(
            len(cases) == len(t["assertion_indices"])
            and sha(canonical(cases)) == t["cases_sha256"],
            "Case order or literals changed",
        )
        fixtures[t["id"]] = dict(method=t["entry_point"], cases=cases)
    for dest, obj in (
        (output / "prompts.json", prompts),
        (output / "grading/fixtures.json", fixtures),
    ):
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = canonical(obj) + b"\n"
        require(
            not dest.exists() or dest.read_bytes() == data, f"Refusing to overwrite changed {dest}"
        )
        dest.write_bytes(data)
    return len(prompts), sum(len(f["cases"]) for f in fixtures.values())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("jsonl", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    print("Recovered %s functions and %s registered checks." % restore(args.jsonl, args.output))
