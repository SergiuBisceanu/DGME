"""Maintainer tool: project archived scores onto anonymous numeric records.

The public replay uses verify.py. Regenerating this projection requires the original
study workspace and the private original binary evaluation archive.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read_flag(value):
    if str(value) in {"True", "1"}:
        return 1
    if str(value) in {"False", "0"}:
        return 0
    raise ValueError(f"Unknown pass flag: {value!r}")


class Projection:
    def __init__(self, root):
        self.root = root
        self.sources = {}
        self.groups = defaultdict(list)

    def raw(self, name):
        data = (self.root / name).read_bytes()
        self.sources[name] = sha(data)
        return data

    def json(self, name):
        return json.loads(self.raw(name))

    def csv(self, name):
        raw = self.raw(name)
        if name.endswith(".gz"):
            raw = gzip.decompress(raw)
        return list(csv.DictReader(io.StringIO(raw.decode())))

    def add(self, study, group, task, value):
        self.groups[study, str(group)].append((str(task), value))

    def serialize(self):
        # The same ordinal denotes the same observation across arms within a study.
        panels = {}
        for study, group in sorted(self.groups):
            if study not in panels:
                ids = sorted(
                    {
                        t
                        for (s, g), data in self.groups.items()
                        if s == study
                        for t, _ in data
                    }
                )
                panels[study] = {"observations": len(ids), "series": {}}
                index = {t: i for i, t in enumerate(ids)}
            rows = sorted(self.groups[study, group], key=lambda tv: index[tv[0]])
            if len({t for t, v in rows}) != len(rows):
                raise ValueError(f"Duplicate observation in {study}: {group}")
            if len(rows) == len(index):
                series = {"values": [v for _, v in rows]}
            else:
                series = {
                    "indices": [index[t] for t, _ in rows],
                    "values": [v for _, v in rows],
                }
            panels[study]["series"][group] = series
        return panels


def binary(p):
    from sys import path

    path.insert(0, str(HERE.parent))
    from binary import MODELS, PANELS, read_frozen

    archive = "outputs/DGME-binary-original-eight-replay-private.zip"
    p.raw(archive)
    frozen = read_frozen(p.root / archive)
    for model, (prefix, control, name, _) in MODELS.items():
        native_model = {
            "Arete-27B": "arete",
            "Qwen3.6-35B-A3B": "shared35",
            "Qwen3-30B-A3B-Instruct-2507": "routed30",
        }[model]
        for panel in PANELS:
            bank = frozen[f"{panel}/panel.json"]["test"]
            pg = frozen[f"{prefix}{panel}/run/predictions.json"]
            cg = frozen[f"{control}{panel}/run/predictions.json"]
            if pg["test"] != cg["test"] or [r["id"] for r in bank] != [
                r["id"] for r in pg["test"]
            ]:
                raise ValueError("Binary control prompt mismatch")
            by_arm = {
                "parent": pg["margins"]["base"],
                "fixed_hinge": pg["margins"]["forward"]["native-hinge32"],
                "same_site_lora": cg["margins"]["forward"]["native-lora32"],
                "dgme": pg["margins"]["forward"][name],
            }
            new = {}
            base = "work/rival-table-eight/export"
            seal = p.json(f"{base}/results/{native_model}/{panel}.json")
            for filename, digest in seal["blocks"].items():
                blob = p.raw(f"{base}/blocks/{native_model}/{panel}/{filename}")
                if sha(blob) != digest:
                    raise ValueError("Binary rival block hash")
                b = json.loads(blob)
                for key, margin in zip(b["ids"], b["margins"], strict=True):
                    if key in new:
                        raise ValueError("Duplicate rival prediction")
                    new[key] = margin
            by_arm["rival_update"] = [new[q["id"]] for q in bank]
            for arm, scores in by_arm.items():
                for q, margin in zip(bank, scores, strict=True):
                    p.add(
                        "eight_binary_" + native_model,
                        arm,
                        q["id"],
                        int((margin < 0) == q["y"]),
                    )


def code(p):
    for draw, directory in (
        ("188", "private-budget"),
        ("1188", "private-budget-1188"),
        ("2188", "private-budget-2188"),
    ):
        for r in p.csv(f"work/matched-original/{directory}/scored/paired-tasks.csv"):
            if r["method"] == "parent" and draw != "188":
                continue
            p.add(
                "private32",
                f"{r['method']}/{draw}/{r['cap']}",
                r["task"],
                read_flag(r["passed"]),
            )
    for r in p.json("work/loreft35/scored/rows.json"):
        if r["arm"] in {"dgme16", "loreft16"}:
            p.add(
                "loreft",
                f"{r['arm']}/{r['cap']}",
                f"{r['task']}/{r['draw']}",
                int(r["passed"]),
            )
    for row in p.csv("work/fresh-sequence/scored/tasks.csv"):
        for cap in (256, 2048):
            p.add(
                "fresh_sequence",
                f"{row['method']}/{cap}",
                row["contract"],
                int(row[f"pass_{cap}"]),
            )
        p.add(
            "fresh_sequence",
            row["method"] + "/capped",
            row["contract"],
            int(row["stop"] == "limit"),
        )
    data = p.json("work/matched-functions-extension/scored/ledger.json")
    for cap, rows in data.items():
        for r in rows:
            for arm, verdict in r["arms"].items():
                if verdict["total_cases"] != 1089:
                    raise ValueError("Integer case count")
                p.add(
                    "integer_" + r["panel"],
                    f"{arm}/{cap}",
                    r["id"],
                    read_flag(verdict["passed"]),
                )
    for r in p.json("work/sequence-rank8/scored/tasks.json"):
        for arm in ("parent", "dgme8", "dgme16", "lora8"):
            p.add(
                "sequence_by_draw",
                f"{arm}/{r['draw']}",
                r["task"],
                read_flag(r[arm]["passed"]),
            )
    for r in p.csv("research/rank-placement-loops/trajectories.csv"):
        if r["panel"] == "contracts" and r["arm"] == "lora16" and r["cap"] == "2048":
            p.add("sequence_lora16", r["draw"], r["task"], int(r["passed"]))
    for arm in ("parent", "dgme8", "dgme16", "lora8", "lora16"):
        for r in p.json(f"work/rank-sweep/mirror/teacher/{arm}.json")["rows"]:
            p.add(
                "reference_59",
                arm + "/accuracy",
                r["id"],
                r["content_correct"] / r["content"],
            )
            p.add(
                "reference_59",
                arm + "/log_loss",
                r["id"],
                r["content_nll"] / r["content"],
            )
    for arm, records in p.json(
        "research/confirmation64-humaneval/pass-flags.json"
    ).items():
        if "lora" not in arm:
            for task, flag in records.items():
                p.add("humaneval", arm, task, read_flag(flag))
    for row in p.csv("research/confirmation64-public/pass-flags.csv"):
        for arm in ("parent", "dgme_188", "dgme_1188", "dgme_2188"):
            p.add("rank_one_private", arm, row["problem"], read_flag(row[arm]))
    for study, src, arm in (
        ("protected", "protected-site35", "protected_dgme16"),
        ("rival_private24", "rival-table4-private", "rival_dgme16"),
        ("rival_nf4", "rival-table-quant35", "rival_qdgme16"),
    ):
        for r in p.csv(f"work/{src}/scored/task-grades.csv"):
            if r["arm"] != arm or read_flag(r["pass_all"]) != (
                int(r["passed_cases"]) == int(r["total_cases"])
            ):
                raise ValueError("Program verdict differs from its test count")
            g = f"{r['draw']}/{r['cap']}"
            p.add(study, g, r["task"], read_flag(r["pass_all"]))
            if r["cap"] == "2048":
                p.add(study, g + "/steps", r["task"], int(r["steps_at_cap"]))
                p.add(
                    study,
                    g + "/seconds",
                    r["task"],
                    float(r["full_generation_seconds"]),
                )
    for r in p.json("work/rival-completion/bf16-eight.json")["grades"]:
        p.add(
            "rival_bf16_subset",
            f"{r['draw']}/{r['cap']}",
            r["task"],
            read_flag(r["pass_all"]),
        )
    for r in p.json("work/rival-table-contest/scored/summary.json")["rows"]:
        for arm in ("rival_dgme16", "dgme16", "site_lora16"):
            p.add("contest_4096", f"{arm}/{r['draw']}", r["task"], read_flag(r[arm]))
    for r in p.csv("work/external35b-4096/scored/tasks.csv"):
        if r["cap"] == "4096" and r["arm"] in {"parent", "lora16"}:
            p.add(
                "contest_4096",
                f"{r['arm']}/{r['draw']}",
                r["task"],
                read_flag(r["passed"]),
            )
    for r in p.csv("work/protected-site35/public-checks/paired-decisions.csv"):
        first = read_flag(r["raw"])
        fallback = int(r["arm"] != "parent" and int(r["smoke_passes"]) != 4)
        after = read_flag(r["parent_correct"]) if fallback else first
        if fallback != read_flag(r["fallback"]) or after != read_flag(
            r["policy_correct"]
        ):
            raise ValueError("Fallback disagreement")
        for metric, val in (
            ("edit", first),
            ("with_fallback", after),
            ("extra_calls", fallback),
        ):
            p.add(
                "fallback",
                f"{r['arm']}/{r['cap']}/{metric}",
                f"{r['task']}/{r['draw']}",
                val,
            )
    for r in p.csv("work/lp-dgme-35b/scored/tasks.csv"):
        group = f"{r['arm']}/{r['draw']}/{r['cap']}"
        p.add("lp_35b", group, r["task"], read_flag(r["passed"]))
        if r["cap"] == "1024":
            p.add(
                "lp_35b",
                group + "/repeat",
                r["task"],
                int(bool(r["first_repeat_step"])),
            )


def transfer(p):
    for r in p.csv("research/ifeval35-public/scores.csv"):
        for field in ("prompt_strict", "instructions_passed", "instructions"):
            p.add("ifeval", r["arm"] + "/" + field, r["key"], int(r[field]))
    for r in p.csv("research/everyday-math/paired-tasks.csv"):
        p.add("arithmetic", r["method"], r["task"], int(r["correct"]))
    groups = defaultdict(list)
    for r in p.json("work/syllogism-generation-2048/scored.json")["rows"]:
        for name in ("direct", "generated"):
            correct = r[name + "_label"] == r["gold"]
            if correct != r[name]:
                raise ValueError("Syllogism verdict")
            p.add("syllogism_fixed", r["arm"] + "/" + name, r["case"], int(correct))
            groups[r["arm"] + "/" + name, r["group"]].append(correct)
    for r in p.json("work/syllogism-transfer/scored/item-grades.json"):
        groups[r["arm"] + "/six_orders", r["group"]].append(r["passed"])
    for (arm, group), verdicts in groups.items():
        if len(verdicts) != 3:
            raise ValueError("Expected three conclusions per group")
        p.add(
            "syllogism_six_orders"
            if arm.endswith("/six_orders")
            else "syllogism_groups",
            arm,
            group,
            int(all(verdicts)),
        )
    for r in p.csv("research/coverage-selector/outcomes.csv.gz"):
        for arm, margin in r.items():
            if arm not in {"id", "y"}:
                p.add("selector", arm, r["id"], int(float(margin) * int(r["y"]) > 0))
    pairs = defaultdict(list)
    for r in p.csv("work/rival-table-repair/scores.csv"):
        for arm in (
            "unedited",
            "original_donor",
            "original_random",
            "paired_donor",
            "paired_random",
            "lora1_donor",
            "rival_update",
        ):
            margin = float(r[arm])
            pair = (arm, r["source"])
            flag = margin != 0 and ((margin > 0) == (int(r["gold"]) == 0))
            pairs[pair].append(flag)
            p.add("repair_choice", arm, r["source"] + "/" + r["order"], int(flag))
    for (arm, source), flags in pairs.items():
        if len(flags) != 2:
            raise ValueError("Unpaired presentation order")
        p.add("repair_both", arm, source, int(all(flags)))
    for r in p.csv("research/four-choice-arc/choices.csv"):
        p.add(
            "arc_rotation",
            f"{r['arm']}/{r['draw']}/{r['rotation']}",
            r["source"],
            int(r["predicted"] == r["correct"]),
        )
    for r in p.csv("research/compressed-healing-public/prefix-scores.csv"):
        if r["split"] == "task":
            metrics = {
                "pair": read_flag(r["pair_correct"]),
                "first_token": read_flag(r["greedy_correct"]),
                "label_nll": float(r["gold_nll"]),
            }
        else:
            metrics = {
                "teacher_top1": read_flag(r["teacher_top1_match"]),
                "teacher_kl": float(r["teacher_kl"]),
            }
        for name, value in metrics.items():
            p.add("pruning_" + r["split"], r["arm"] + "/" + name, r["prefix"], value)


def aggregates(p):
    dense = p.json("work/final-presentation/evidence/dense-four-new-tasks.json")
    recent = p.json("work/rival-table-binary/scored/paper-row.json")
    dense_table = {
        order: {
            method: [r["solved"] for r in result["per_task"]]
            for method, result in dense["counts"][order].items()
        }
        for order in ("forward", "reverse")
    }
    dense_table["rival_passes"] = {
        order: recent[order] for order in ("forward", "reverse")
    }
    dense_table["energy"] = dense["energy"]["policies"]
    c = p.json("work/dec11-final-results/crystal-receipt.json")
    with ZipFile(io.BytesIO(p.raw(c["archive"]))) as z:
        if p.sources[c["archive"]] != c["archive_sha256"] or any(
            sha(z.read(k)) != d for k, d in c["summary_sha256"].items()
        ):
            raise ValueError("Spelling-transfer study changed")
    fit = p.json("work/rank-sweep/mirror/fit-receipt.json")
    curves = p.json("work/fig3-rank16/public-curves.json")
    fig = p.json("work/final-presentation/figure-data.json")["figures"]
    protected = p.json("work/protected-site35/scored/summary.json")
    quant = p.json("work/qdgme35-final/scored/summary.json")
    extra = p.json("work/rival-table-quant35/scored/summary.json")
    fit_times = {}
    for dataset, src in (
        ("external", "external-rival-35b"),
        ("private", "rival-update-35b"),
    ):
        fits = p.json(f"work/{src}/scored/summary.json")["fit_seconds_by_arm_and_draw"]
        fit_times[dataset] = {
            arm: {
                draw: r.get(
                    "charged_total_fit_seconds",
                    r["original_fit_seconds"] + r["incremental_training_seconds"],
                )
                for draw, r in by_draw.items()
            }
            for arm, by_draw in fits.items()
        }
    protected_fits = {
        str(d): p.json(f"work/protected-site35/export/fits/{d}/fit.json")[
            "full_fit_seconds"
        ]
        for d in (914137, 914143, 914149)
    }
    return {
        "dense_four_tasks": dense_table,
        "site_fitting_seconds": fit_times,
        "protected_fit_seconds": protected_fits,
        "spelling_transfer": {
            k: c[k]
            for k in (
                "table_columns",
                "table_correct",
                "table_denominators",
                "table_order",
                "movement_matched_kl_reduction_percent",
                "movement_matched_ci95_percent",
            )
        },
        "figure2": {
            "dose": 0.5,
            "unscaled_singular_values": {
                str(n): fit["arms"][f"dgme{n}"]["singular_values"] for n in (1, 8, 16)
            },
        },
        "figure3": {
            "paired_difference_pp": fig["3"][
                "private_paired_estimate_and_95pct_interval_pp"
            ],
            "cumulative_eos_and_pass": {
                k: {kk: v[kk] for kk in ("cap", "events", "at_budget")}
                for k, v in curves["series"].items()
            },
        },
        "figure4": fig["4"],
        "figure5": fig["5"],
        "quant_cost": {
            "nf4_weight_bytes": quant["deployment"]["base_file_bytes"],
            "adapter_bytes": extra["adapter_bytes"],
            "fit_seconds_by_draw": quant["quant_fit_seconds"],
            "rival_mean_fit_seconds": extra["mean_end_to_end_fit_seconds"],
            "rival_recovered": extra["caps"]["2048"]["restores"],
            "rival_gib_gain": extra["caps"]["2048"]["net_gain_pp_per_deployed_GiB"],
        },
        "rival_private24_fit_seconds": p.json(
            "work/rival-table4-private/scored/summary.json"
        )["mean_fit_s"],
        "protected_private24_2048": protected["caps"]["2048"],
        "placement": p.json("work/final-presentation/transfer-table-audit.json")[
            "verified_rows"
        ]["native-fit-cost"],
        "paired_binary": {
            m: x["orders"]["forward"]["contrasts"]
            for m, x in p.json("research/original-rank-one.json")["models"].items()
        },
    }


def routed_receipts(p):
    """Match the second model's portable ledgers to its original execution grades and fit clocks."""
    study = "work/second-moe-python"
    summary = p.json(f"{study}/graded/summary.json")
    released_summary = json.loads(
        (HERE.parent / "second_moe/receipts.json").read_bytes()
    )["summary"]
    if summary != released_summary:
        raise ValueError(
            "Released routed-model summary differs from the original scorecard"
        )
    outcomes = {}
    for block in p.json(f"{study}/graded/grades.json")["blocks"]:
        for arm, grade in block["arms"].items():
            draw = None if arm == "parent" else block["draw"]
            key = (block["task"], arm, draw)
            record = {
                field: grade[field]
                for field in ("passed", "steps", "stop", "elapsed_s", "ttft_s")
            }
            record["stratum"] = block["stratum"]
            if outcomes.setdefault(key, record) != record:
                raise ValueError(f"Inconsistent original answer {key}")
    released = {}
    for row in json.loads((HERE.parent / "second_moe/outcomes.json").read_bytes()):
        key = (row["task"], row["method"], row["draw"])
        if key in released:
            raise ValueError(f"Duplicate released answer {key}")
        released[key] = {field: row[field] for field in outcomes[key]}
    if len(released) != 480 or released != outcomes:
        raise ValueError("Routed MoE response ledger differs from original grades")
    fits = json.loads((HERE.parent / "second_moe/fits.json").read_bytes())
    for row in fits:
        fit = p.json(f"{study}/export/fits/d{row['draw']}_{row['method']}/fit.json")
        for field in (
            "fit_seconds",
            "capture_seconds",
            "optimized_entries",
            "factor_entries",
            "sha256",
        ):
            if row[field] != fit[field]:
                raise ValueError(
                    f"Routed MoE fit receipt differs for {row['method']}, draw {row['draw']}, {field}"
                )
    return {
        f"../second_moe/{name}": sha((HERE.parent / "second_moe" / name).read_bytes())
        for name in ("outcomes.json", "fits.json")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument(
        "destination", type=Path, help="empty directory for projected JSON files"
    )
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    if any(args.destination.iterdir()):
        parser.error("Use an empty destination directory.")
    p = Projection(args.archive_root)
    binary(p)
    code(p)
    transfer(p)
    parts = {"observations.json": p.serialize(), "summaries.json": aggregates(p)}
    digests = routed_receipts(p)
    for name, obj in parts.items():
        raw = (
            json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        ).encode()
        (args.destination / name).write_bytes(raw)
        digests[name] = sha(raw)
    (args.destination / "receipts.json").write_text(
        json.dumps({"sha256": digests, "sources": p.sources}, indent=2, sort_keys=True)
        + "\n"
    )


if __name__ == "__main__":
    main()
