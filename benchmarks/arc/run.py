"""Fit and natively check a four-choice DGME comparison on official ARC-Challenge."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import scipy.linalg as la
import torch
import transformers
from scipy.optimize import nnls
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "inputs.json").read_bytes())
LETTERS = "ABCD"
PROTOCOL = "0600b0584d5ee43015c6eeaa534d930ba10734bb51860bc2e52fb9a9b9278abb"
ARMS = ("frozen1", "all1", "frozen3", "all3")
EXCLUDE = re.compile(
    r"\b(?:(?:all|none|both|either|neither) (?:of (?:the |these |those )?)?(?:above|below|other|options|choices|answers)|(?:choices?|options?|answers?|statements?)\s+\(?[A-D]\)?\s*(?:and|or|only|are|is|,)|[A-D]\s+(?:and|or)\s+[A-D])\b",
    re.IGNORECASE,
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Features:
    def __init__(self, path, is_donor):
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
        ).eval()
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tok.padding_side = "left"
        self.tok.truncation_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        if is_donor:
            self.body = model.gpt_neox
            self.norm = self.body.final_layer_norm
            self.site = self.body.layers[-1].mlp.dense_4h_to_h
            self.eps = self.norm.eps
        else:
            self.body = model.model
            self.norm = self.body.norm
            self.site = self.body.layers[-1].mlp.down_proj
            self.eps = self.norm.variance_epsilon
        self.head = model.get_output_embeddings().weight.detach()


def stable(*parts):
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def roster(arc, excluded):
    splits = {}
    for split in ("train", "test"):
        records = (
            pa.ipc.open_stream(arc / f"ai2_arc-{split}.arrow").read_all().to_pylist()
        )
        raw = json.dumps(
            records, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        if hashlib.sha256(raw).hexdigest() != PINS["arc_sha"][split]:
            raise ValueError('Source data checksum differs')
        eligible = {}
        for row in records:
            choices = row["choices"]
            opts = [s.strip() for s in choices["text"]]
            key = row["answerKey"]
            if len(opts) != 4 or len(set(opts)) != 4 or key not in choices["label"]:
                continue
            q = row["question"].strip()
            if row["id"] in excluded or any(EXCLUDE.search(s) for s in [q, *opts]):
                continue
            stem = " ".join(re.findall(r"\w+", q.lower()))
            eligible.setdefault(
                stem,
                {
                    "id": row["id"],
                    "q": q,
                    "options": opts,
                    "y": choices["label"].index(key),
                },
            )
        splits[split] = eligible
    overlap = set(splits["train"]) & set(splits["test"])
    used = set()
    batches = []
    for split, count, seed in [
        ("train", 16, 6070),
        ("train", 16, 6071),
        ("train", 16, 6072),
        ("test", 48, 6073),
    ]:
        rows = [
            r
            for s, r in splits[split].items()
            if s not in overlap and r["id"] not in used
        ]
        ordered = sorted(rows, key=lambda r: stable(seed, r["id"]))
        group = [
            r for y in range(4) for r in [x for x in ordered if x["y"] == y][:count]
        ]
        if len(group) != 4 * count:
            raise ValueError('Not enough questions in an answer stratum')
        group.sort(key=lambda r: stable("order", seed, r["id"]))
        batches.append(group)
        used.update(row["id"] for row in group)
    return batches


def prompt(row, rot):
    options = row["options"][rot:] + row["options"][:rot]
    parts = ["Choose the correct option.", row["q"]]
    return "\n".join(
        parts
        + [f"{letter}. {text}" for letter, text in zip(LETTERS, options)]
        + ["Answer:"]
    )


@torch.inference_mode()
def capture(model, rows, rotation=0):
    label_ids = [model.tok.encode(" " + l, add_special_tokens=False) for l in LETTERS]
    if any(len(q) != 1 for q in label_ids):
        raise ValueError('Each ARC answer label must be one token')
    head = model.head[[q[0] for q in label_ids]]
    records = []
    saved = {}

    def before(_, args):
        saved["x"] = args[0][:, -1].clone()

    def residual(_, args):
        saved["h"] = args[0][:, -1].clone()

    hooks = [
        model.site.register_forward_pre_hook(before),
        model.norm.register_forward_pre_hook(residual),
    ]
    try:
        for i in range(0, len(rows), 8):
            texts = [prompt(r, rotation) for r in rows[i : i + 8]]
            batch = model.tok(
                texts, padding=True, return_tensors="pt", add_special_tokens=False
            )
            mask = batch["attention_mask"]
            h = model.body(
                input_ids=batch["input_ids"],
                attention_mask=mask,
                position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
                use_cache=False,
            ).last_hidden_state[:, -1]
            records.append((saved["x"], saved["h"], h @ head.T))
    finally:
        for hook in hooks:
            hook.remove()
    return tuple(torch.cat(t).numpy() for t in zip(*records)), head


def pair_features(a, scores, y, centered_head, basis, all_rivals):
    rows, rivals, weights = [], [], []
    for i, correct in enumerate(y):
        others = [j for j in range(4) if j != correct]
        if not all_rivals:
            others = [max(others, key=lambda j: scores[i, j])]
        for j in others:
            rows.append(i)
            rivals.append(j)
            weights.append(1 / len(others))
    iy = np.array(rows)
    coef = (centered_head[y[iy]] - centered_head[rivals]) @ basis
    return a[iy], coef, 2 - (scores[iy, y[iy]] - scores[iy, rivals]), np.array(weights)


def solve(a, scores, y, centered_head, basis, rho, arm):
    x, c, b, p = pair_features(
        a, scores, y, centered_head, basis, arm.startswith("all")
    )
    u = basis
    if arm.endswith("1"):
        gradient = c.T @ ((p * np.maximum(b, 0))[:, None] * x)
        left = np.linalg.svd(gradient, full_matrices=False)[0][:, :1]
        u = basis @ left
        c = c @ left
    s = np.sqrt(p)
    gram = (x @ x.T) * (c @ c.T)
    chol = np.linalg.cholesky(np.eye(len(p)) + s[:, None] * gram * s[None, :] / rho)
    dual = nnls(chol.T, la.solve_triangular(chol, s * b, lower=True))[0]
    readers = (c.T * (s * dual)) @ x / rho
    resid = np.maximum(b - np.sum(c * (x @ readers.T), axis=1), 0)
    if not np.max(np.abs(dual - s * resid)) < 1e-8:
        raise ValueError('Reader optimization did not close')
    return u.astype("f4"), readers.astype("f4")


def json_save(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def run(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("A fresh fit needs a new or empty output directory")
    torch.set_num_threads(4)
    torch.manual_seed(6070)
    if digest(HERE / "protocol.txt") != PROTOCOL:
        raise ValueError('Study protocol changed')
    for name, p in [("donor", args.donor), ("recipient", args.recipient)]:
        if any(digest(p / n) != h for n, h in PINS["model_files"][name].items()):
            raise ValueError('Source checkpoint differs')
    draws = roster(args.arc, set(PINS["excluded_ids"]))
    train = [row for draw in draws[:3] for row in draw]
    test = draws[3]
    donor = Features(args.donor, True)
    logits = capture(donor, train)[0][2]
    selected = []
    for i, draw in enumerate(draws[:3]):
        priorities = []
        for j, candidate in enumerate(draw):
            gold = candidate["y"]
            scores = logits[len(draw) * i + j]
            margin = scores[gold] - max(scores[k] for k in range(4) if k != gold)
            priorities.append((margin, candidate["id"]))
        sample = []
        for gold in range(4):
            eligible = [j for j, row in enumerate(draw) if row["y"] == gold]
            chosen = sorted(eligible, key=priorities.__getitem__)[:8]
            sample.extend(draw[j] for j in chosen)
        selected.append(sample)
    del donor
    model = Features(args.recipient, False)
    print("Capturing native recipient activations", flush=True)
    records, head = capture(model, [row for draw in selected for row in draw])
    test_data = {r: capture(model, test, r)[0] for r in (0, 1)}
    e = (head * model.norm.weight.detach()).double().numpy()
    centered = e - e.mean(axis=0)
    _, sig, vt = np.linalg.svd(centered, full_matrices=False)
    if not (sig[2] > 1e-6 and sig[3] < sig[0] * 1e-12):
        raise ValueError('Choice-contrast rank differs')
    basis = vt[:3].T
    outcomes = []
    audits = []
    factors = {}
    allrhos = []
    for seed, rows in enumerate(selected):
        x, h, scores = [v[seed * 32 : (seed + 1) * 32].astype("d") for v in records]
        a = x / np.sqrt((h * h).mean(axis=1, keepdims=True) + model.eps)
        y = np.array([r["y"] for r in rows])
        px, c, _, p = pair_features(a, scores, y, centered, basis, True)
        rho = 0.03 * np.average((px * px).sum(1) * (c * c).sum(1), weights=p)
        allrhos.append(rho)
        for arm in ("parent", *ARMS):
            if arm != "parent":
                u, v = solve(a, scores, y, centered, basis, rho, arm)
                left = torch.from_numpy(u.copy())
                right = torch.from_numpy(v.copy())
                factors[f"{seed}_{arm}_left"] = u
                factors[f"{seed}_{arm}_right"] = v
            for rot, (x0, h0, base) in test_data.items():
                logits = base
                if arm != "parent":
                    with torch.inference_mode():
                        hid = (
                            torch.from_numpy(h0)
                            + 0.5 * (torch.from_numpy(x0) @ right.T) @ left.T
                        )
                        logits = (model.norm(hid) @ head.T).numpy()
                pred = logits.argmax(1)
                for i, (r, answer) in enumerate(zip(test, pred)):
                    outcomes.append(
                        [i, r["id"], seed, arm, rot, (r["y"] - rot) % 4, int(answer)]
                    )
                if rot == 0 and arm != "parent":
                    with torch.no_grad():
                        old = model.site.weight.detach().clone()
                        try:
                            model.site.weight.add_(0.5 * (left @ right))
                            check = capture(model, test[:8])[0][2]
                        finally:
                            model.site.weight.copy_(old)
                    if (not np.array_equal(check.argmax(1), pred[:8])
                            or not np.max(np.abs(check - logits[:8])) < 0.001):
                        raise ValueError('Edited forward pass disagrees with factored replay')
                    audits.append(
                        {
                            "draw": seed,
                            "arm": arm,
                            "native_rows": 8,
                            "max_logit_error": float(
                                np.max(np.abs(check - logits[:8]))
                            ),
                            "realized_rank": int(np.linalg.matrix_rank(right)),
                        }
                    )
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    with (out / "choices.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["source", "arc_id", "draw", "arm", "rotation", "correct", "predicted"]
        )
        w.writerows(outcomes)
    json_save(
        out / "fit-receipt.json",
        {
            "protocol_sha256": PROTOCOL,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "model_revisions": PINS["model_revisions"],
            "model_files": PINS["model_files"],
            "arc_sha": PINS["arc_sha"],
            "selected_ids": [[r["id"] for r in group] for group in selected],
            "ridge": allrhos,
            "merged_checks": audits,
        },
    )
    np.savez(out / "factors.npz", **factors)
    print("Native checks complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("donor", "recipient", "arc", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(parser.parse_args())
