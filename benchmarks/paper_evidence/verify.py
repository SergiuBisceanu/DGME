"""Recount manuscript outcomes from public score ledgers. Python 3.10+."""

import argparse
import copy
import csv
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

from table_cells import crosscheck

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
ARMS = ("parent", "dgme8", "lora8", "dgme16", "lora16")
RANK16 = ("dgme16", "rival_dgme16", "site_lora16")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def rows(file):
    with gzip.open(file, "rt") if file.suffix == ".gz" else file.open() as stream:
        return list(csv.DictReader(stream))


def normalized_table_cells(tex):
    """Treat table counts, fractions, and interval limits as numbers; ignore emphasis."""
    tables = {}
    for block in re.findall(r"\\begin\{tabblock\}.*?\\end\{tabblock\}", tex, re.DOTALL):
        label = re.search(r"\\tabcaption\{tab:([^}]+)\}", block)[1]
        tables[label] = []
        for panel in re.findall(
            r"\\begin\{tabular\}.*?\\end\{tabular\}", block, re.DOTALL
        ):
            body = panel.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
            current = []
            for row in body.split(r"\\"):
                if not row.strip():
                    continue
                cells = row.replace(r"\midrule", "").strip().split("&")
                # A spanning cell can carry the parent result shared by two draws.
                values = [
                    re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}\{", "", cell).strip()
                    for cell in cells[1:]
                ]
                current.append(
                    [
                        re.findall(
                            r"[+-]?(?:\d+(?:\.\d+)?)",
                            cell if "[" in cell else re.sub(r"(?<=\d),(?=\d{3}\b)", "", cell),
                        )
                        for cell in values
                    ]
                )
            tables[label].append(current)
    return tables


def routed_coding():
    """Recount the routed MoE panel. The parent generated one answer per problem."""
    directory = BENCH / "second_moe"
    outcomes = read(directory / "outcomes.json")
    fits = read(directory / "fits.json")
    methods = ("parent", "dgme16", "attention_lora16", "site_lora16")
    task_keys = {row["task"] for row in outcomes}
    keys = {(r["task"], r["method"], r["draw"]) for r in outcomes}
    require(len(task_keys) == 48, "Unexpected number of routed MoE problems")
    required = {
        (task, method, draw)
        for task in task_keys
        for method in methods
        for draw in ([None] if method == "parent" else range(3))
    }
    require(
        keys == required and len(keys) == len(outcomes), "Incomplete routed MoE ledger"
    )
    fit_by = {(r["method"], r["draw"]): r for r in fits}
    require(
        set(fit_by) == {(m, d) for m in methods[1:] for d in range(3)}
        and len(fits) == 9,
        "Incomplete routed MoE fit ledger",
    )
    for draw in range(3):
        capture = fit_by["dgme16", draw]["capture_seconds"]
        require(
            fit_by["site_lora16", draw]["capture_seconds"] == capture > 0,
            "Same-site fits have different shared capture times",
        )
    groups = {}
    for method in methods:
        rows = [r for r in outcomes if r["method"] == method]
        require(
            all(
                type(r["passed"]) is bool
                and r["stop"] in {"limit", "eos"}
                and 0 < r["steps"] <= 2048
                and (r["steps"] == 2048 or r["stop"] == "eos")
                and math.isfinite(r["elapsed_s"])
                and r["elapsed_s"] > 0
                for r in rows
            ),
            "Invalid routed MoE pass, termination or timing",
        )
        passed = sum(r["passed"] for r in rows)
        fit_seconds = None
        if method != "parent":
            training = [fit_by[method, d] for d in range(3)]
            require(
                all(r["fit_seconds"] >= r["capture_seconds"] >= 0 for r in training),
                "A fit clock must include capture",
            )
            fit_seconds = round(mean(r["fit_seconds"] for r in training), 1)
        groups[method] = {
            "passes": passed,
            "denominator": len(rows),
            "rate": round(100 * passed / len(rows), 2),
            "at_cap": sum(r["stop"] == "limit" for r in rows),
            "fit_s": fit_seconds,
            "answer_s": round(mean(r["elapsed_s"] for r in rows), 1),
        }
    require(
        not any(r["passed"] for r in outcomes if r["stop"] == "limit"),
        "The routed-model table states that every capped answer failed",
    )
    return groups


def routed_contrasts(summary_hash):
    """Return the gain and Bonferroni interval for each baseline in Table A8."""
    summary = read(BENCH / "second_moe/receipts.json")["summary"]
    encoded = (
        json.dumps(summary, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()
    require(
        hashlib.sha256(encoded).hexdigest() == summary_hash,
        "Routed-model scorecard changed",
    )
    return {
        arm: [f"{c['gain_pp']:+.2f}", *(f"{x:.2f}" for x in c["ci_bonferroni_pp"])]
        for arm, c in summary["dgme_minus"].items()
    }


def reconstruct(panels, summary):
    result = {}

    def record(label, data):
        result[label] = data

    def values(panel, group):
        return panels[panel]["series"][group]["values"]

    def total(panel, group):
        return sum(values(panel, group))

    def pooled(panel, ending):
        return sum(
            sum(record["values"])
            for key, record in panels[panel]["series"].items()
            if key.endswith(ending)
        )

    standard = {}
    for study in ("private-code", "public-code", "private-short", "rank-budget"):
        r = rows(BENCH / "evidence" / (study + ".csv"))
        standard[study] = {
            (arm, cap): sum(
                int(x["passed"]) for x in r if (x["method"], x["budget"]) == (arm, cap)
            )
            for arm, cap in {(x["method"], x["budget"]) for x in r}
        }
    external = {
        s: rows(BENCH / "rival_update" / (s + "-grades.csv.gz"))
        for s in ("private", "external")
    }
    quant = rows(BENCH / "panel_checks/quant35b.csv.gz")
    placements = rows(BENCH / "panel_checks/placement24.csv.gz")
    donor = rows(BENCH / "panel_checks/donor24.csv.gz")

    def count(records, field, **where):
        return sum(
            int(x[field]) for x in records if all(x[k] == v for k, v in where.items())
        )

    record(
        "code-budget",
        {
            cap: [
                standard["private-code"][arm, cap]
                for arm in ("parent", "dgme16", "lora16")
            ]
            for cap in ("256", "512", "1024", "2048")
        },
    )
    external_counts = [
        count(external["external"], "passed", arm=a, cap="2048") for a in RANK16
    ]
    record(
        "code-site",
        [
            external_counts,
            [
                sum(total("contest_4096", f"{a}/{d}") for d in ("A", "B"))
                for a in RANK16
            ],
            [
                count(placements, "pass", method="dgme16", cap="2048"),
                pooled("rival_private24", "/2048"),
                count(placements, "pass", method="site_lora16", cap="2048"),
            ],
            [count(external["private"], "passed", arm=a, cap="2048") for a in RANK16],
        ],
    )
    seq = []
    draws = ("1411073", "907631")
    for d in draws:
        seq.append(
            [
                total("sequence_lora16", d)
                if a == "lora16"
                else total("sequence_by_draw", f"{a}/{d}")
                for a in ARMS
            ]
        )
    require(
        panels["sequence_by_draw"]["series"]["parent/" + draws[0]]
        == panels["sequence_by_draw"]["series"]["parent/" + draws[1]],
        "The two sequence draws no longer share the same parent grades",
    )
    p32 = [
        sum(
            total("private32", f"{a}/{d}/1024")
            for d in (("188",) if a == "parent" else ("188", "1188", "2188"))
        )
        for a in ARMS
    ]
    ints = [
        [total("integer_" + panel, f"{a}/512") for a in ARMS]
        for panel in ("initial", "new")
    ]
    record(
        "code-ranks",
        [
            [standard["public-code"][a, "1024"] for a in ARMS],
            p32,
            [seq[0][0], *[x + y for x, y in zip(seq[0][1:], seq[1][1:])]],
            *ints,
        ],
    )
    binary = [
        [total("eight_binary_" + m, a) for m in ("arete", "shared35", "routed30")]
        for a in ("parent", "fixed_hinge", "same_site_lora", "dgme", "rival_update")
    ]
    record("moe", binary)
    nf4methods = (
        "nf4_parent",
        "qdgme16",
        "rival_qdgme16",
        "qlora_site16",
        "loftq_site16",
    )

    def quant_pass(arm, cap):
        if arm.startswith("rival"):
            return pooled(
                "rival_nf4" if arm == "rival_qdgme16" else "rival_bf16_subset",
                "/" + cap,
            )
        return count(quant, "pass", method=arm, cap=cap)

    four = [[quant_pass(a, cap) for cap in ("512", "2048")] for a in nf4methods]
    record("fourbit-comparison", four)
    record(
        "parent-checks",
        [
            [
                total("fallback", f"{a}/{cap}/{stat}")
                for cap in ("512", "2048")
                for stat in ("edit", "with_fallback", "extra_calls")
            ]
            for a in RANK16
        ],
    )
    record(
        "original-public",
        [
            [
                *[standard["public-code"][a, c] for c in ("256", "512", "1024")],
                standard["private-short"][a, "256"],
                p32[i],
            ]
            for i, a in enumerate(ARMS)
        ],
    )
    record(
        "ranks",
        [
            [
                round(100 * mean(values("reference_59", a + "/accuracy")), 2)
                for a in ARMS
            ],
            [round(mean(values("reference_59", a + "/log_loss")), 3) for a in ARMS],
            *[
                [standard["rank-budget"][a, c] for a in ARMS]
                for c in ("256", "512", "1024", "2048")
            ],
            *seq,
        ],
    )
    record(
        "fresh-sequence",
        [
            [total("fresh_sequence", a + "/" + m) for m in ("256", "2048", "capped")]
            for a in ("parent", "dgme16", "lora16", "lora8")
        ],
    )
    record(
        "small-functions",
        [
            [
                total("integer_" + panel, a + "/" + cap)
                for panel in ("initial", "new")
                for cap in ("96", "512")
            ]
            for a in ("parent", "dgme1", *ARMS[1:])
        ],
    )
    record(
        "rank-one-generalization",
        [
            [
                total("humaneval", a)
                for a in ("parent", "188-dgme", "1188-dgme", "2188-dgme")
            ],
            [
                total("rank_one_private", a)
                for a in ("parent", "dgme_188", "dgme_1188", "dgme_2188")
            ],
        ],
    )
    lor = {}
    for cap in ("512", "2048"):
        a, b = [values("loreft", m + "/" + cap) for m in ("dgme16", "loreft16")]
        discord = [x - y for x, y in zip(a, b, strict=True)]
        lor[cap] = [sum(a), sum(b), discord.count(1), discord.count(-1)]
    record("loreft", lor)
    record("routed-code", routed_coding())
    record(
        "external",
        {
            "donor_and_refit": {
                arm: [
                    count(records, "pass", method=arm, cap=c) for c in ("512", "2048")
                ]
                for records in (donor, placements)
                for arm in sorted({r["method"] for r in records})
            },
            "protected": [pooled("protected", "/" + c) for c in ("512", "2048")],
            "rival_update": [
                pooled("rival_private24", "/" + c) for c in ("512", "2048")
            ],
            "contest_at_4096": {
                k: sum(v["values"]) for k, v in panels["contest_4096"]["series"].items()
            },
        },
    )
    paired, perf = {}, {}
    for panel, r in external.items():
        by = {
            (x["task"], x["draw"], x["arm"]): int(x["passed"])
            for x in r
            if x["cap"] == "2048"
        }
        keys = sorted({(t, d) for t, d, _ in by})
        paired[panel] = {}
        for lhs, rhs in (
            ("rival_dgme16", "dgme16"),
            ("rival_dgme16", "site_lora16"),
            ("dgme16", "site_lora16"),
        ):
            diffs = [by[t, d, lhs] - by[t, d, rhs] for t, d in keys]
            paired[panel][lhs + " minus " + rhs] = [
                diffs.count(1),
                diffs.count(-1),
                round(100 * mean(diffs), 2),
            ]
        perf[panel] = {
            a: [
                count(r, "passed", arm=a, cap="512"),
                count(r, "passed", arm=a, cap="2048"),
                round(mean(summary["site_fitting_seconds"][panel][a].values()), 1),
                round(
                    mean(
                        float(x["full_elapsed_s"])
                        for x in r
                        if x["cap"] == "2048" and x["arm"] == a
                    ),
                    1,
                ),
            ]
            for a in RANK16
        }
    record("rival", perf)
    record("rival-paired", paired)
    spec = read(BENCH / "rival_update/external.json")
    difficulty = {t["id"]: t["stratum"] for t in spec["tasks"]}
    record(
        "rival-splits",
        [
            [
                *[
                    count(external["external"], "passed", draw=d, arm=a, cap="2048")
                    for d in spec["draws"]
                ],
                *[
                    sum(
                        int(x["passed"])
                        for x in external["external"]
                        if x["cap"] == "2048"
                        and x["arm"] == a
                        and difficulty[x["task"]] == h
                    )
                    for h in spec["stratum_order"]
                ],
            ]
            for a in RANK16
        ],
    )
    costs = {r[0]: list(map(float, r[1:])) for r in summary["placement"]}
    for panel, fit in (
        ("rival_private24", summary["rival_private24_fit_seconds"]),
        ("protected", mean(summary["protected_fit_seconds"].values())),
    ):
        records = panels[panel]["series"]
        seconds = sum(
            sum(v["values"]) for k, v in records.items() if k.endswith("/seconds")
        )
        steps = sum(
            sum(v["values"]) for k, v in records.items() if k.endswith("/steps")
        )
        n = sum(len(v["values"]) for k, v in records.items() if k.endswith("/seconds"))
        costs[panel] = [round(fit, 1), round(seconds / n, 1), round(steps / seconds, 1)]
    record("native-cost", costs)
    sel = panels["selector"]["series"]
    record(
        "selector-repair",
        {
            "selection_percent": [
                round(
                    100
                    * mean(
                        v
                        for k, r in sel.items()
                        if k.split(".")[0] == arm
                        for v in r["values"]
                    ),
                    2,
                )
                for arm in ("parent_gap", "archived", "random", "form", "form_donor")
            ],
            "repairs": {
                arm: [total("repair_choice", arm), total("repair_both", arm)]
                for arm in panels["repair_both"]["series"]
            },
        },
    )
    record("binary", binary)
    dense = summary["dense_four_tasks"]
    require(dense["forward"]["base"] == dense["reverse"]["base"],
            "Unedited task counts differ across presentation orders")
    record(
        "fresh-binary",
        {
            **{
                arm: [sum(dense[o][arm]) for o in ("forward", "reverse")]
                for arm in dense["forward"]
            },
            "rival_update": [dense["rival_passes"][o] for o in ("forward", "reverse")],
            "energy_and_seconds": {
                a: [round(v["board_kj"], 2), round(v["wall_s"], 1)]
                for a, v in dense["energy"].items()
            },
        },
    )
    record(
        "choices",
        [
            [
                round(
                    100
                    * mean(
                        v
                        for d in (0, 1, 2)
                        for v in values("arc_rotation", f"{a}/{d}/{rot}")
                    ),
                    2,
                )
                for rot in (0, 1)
            ]
            for a in ("parent", "frozen1", "all1", "frozen3", "all3")
        ],
    )
    record(
        "spelling-transport",
        {
            k: summary["spelling_transfer"][k]
            for k in ("table_correct", "table_denominators")
        },
    )
    arms = ("parent", "dgme16", "lora16")
    record(
        "noncoding",
        [
            [total(p, a + s) for a in arms]
            for p, s in (
                ("ifeval", "/prompt_strict"),
                ("ifeval", "/instructions_passed"),
                ("syllogism_fixed", "/direct"),
                ("syllogism_fixed", "/generated"),
                ("syllogism_groups", "/direct"),
                ("syllogism_groups", "/generated"),
                ("arithmetic", ""),
            )
        ],
    )
    record(
        "pruning",
        [
            [
                total("pruning_task", a + "/pair"),
                total("pruning_task", a + "/first_token"),
                round(mean(values("pruning_task", a + "/label_nll")), 3),
                total("pruning_retain", a + "/teacher_top1"),
                round(mean(values("pruning_retain", a + "/teacher_kl")), 4),
            ]
            for a in ("intact", "unhealed", "dgme", "distill", "joint")
        ],
    )
    record(
        "quant-coding",
        {
            "NF4": four,
            "BF16": [
                [quant_pass(a, c) for c in ("512", "2048")]
                for a in (
                    "bf16_parent",
                    "bf16_dgme16",
                    "rival_dgme16",
                    "bf16_site_lora16",
                    "bf16_attention_lora16",
                )
            ],
        },
    )
    q = summary["quant_cost"]
    base = quant_pass("nf4_parent", "2048")
    n = 8
    costs = {}
    for arm in nf4methods[1:]:
        fit = (
            q["rival_mean_fit_seconds"]
            if arm == "rival_qdgme16"
            else mean(r[arm] for r in q["fit_seconds_by_draw"].values())
        )
        delta = 100 * (quant_pass(arm, "2048") / (3 * n) - base / n)
        costs[arm] = [
            round(fit, 1),
            round(delta, 2),
            round(delta / ((q["nf4_weight_bytes"] + q["adapter_bytes"]) / 2**30), 3),
        ]
    record("quant-cost", costs)
    lp = panels["lp_35b"]
    require(lp["observations"] == 32 and all(len(series["values"]) == 32
            for series in lp["series"].values()), "Incomplete 32-function LP panel")
    record("lp-output", {
        f"{arm}/{draw}": [total("lp_35b", f"{arm}/{draw}/{metric}")
                          for metric in ("256", "1024", "1024/repeat")]
        for arm in ("parent", "ordinary8", "lp8", "lp8_norm")
        for draw in (("shared",) if arm == "parent" else ("188", "1188"))
    })
    return result


def verify_transfer_counts(panels, summary):
    groups = {
        "Instruction prompts": ("ifeval", "/prompt_strict"),
        "Syllogism groups": ("syllogism_six_orders", "/six_orders"),
        "Arithmetic answers": ("arithmetic", ""),
    }
    for label, (panel, suffix) in groups.items():
        data = panels[panel]
        counts = {"total": data["observations"]}
        for name, arm in (
            ("unedited", "parent"),
            ("dgme16", "dgme16"),
            ("attention_lora16", "lora16"),
        ):
            counts[name] = sum(data["series"][arm + suffix]["values"])
        require(
            counts == summary["figure4"][label], f"Figure 4 source differs for {label}"
        )


def chart_for(tex, figure):
    label = tex.index(r"\label{fig:" + figure + "}")
    return tex[tex.rindex(r"\begin{tikzpicture}", 0, label) : label]


def verify_pipeline(chart):
    """Match Figure 1 underlines to the labels in each row, independent of spacing."""
    rows = re.split(r"\\foreach\s+\\x/\\i(?:/\\v)?\s+in\s*\{", chart)[1:]
    require(len(rows) == 2, "Figure 1 needs a question row and a token row")
    for row, name, labels, selected, nodes in (
        (rows[0], "question", ["1/A", "2/B", "3/B", "4/A"], ["2/B", "4/A"],
         (r"$q_{\i}$", r"$\v$")),
        (rows[1], "token", ["1", "2", "3"], ["2", "3"], (r"$t_{\i}$",)),
    ):
        entries, _, body = row.partition("}")
        points = []
        for entry in entries.split(","):
            x, _, label = entry.partition("/")
            points.append((float(x), label.strip()))
        positions = dict(points)
        require(
            len(positions) == len(labels)
            and [label for _, label in sorted(points)] == labels
            and all(node in body for node in nodes),
            f"Figure 1 {name} labels differ",
        )
        marks = re.findall(
            r"\\foreach\s+\\x\s+in\s*\{([^}]+)\}\s*\{\s*\\draw\[selectedmark\]", body
        )
        require(len(marks) == 1, f"Figure 1 needs one set of {name} underlines")
        marked = sorted(float(x) for x in marks[0].split(","))
        require(
            [positions.get(x) for x in marked] == selected,
            f"Figure 1 {name} underlines differ",
        )


def verify_figures(tex, data):
    require(
        re.findall(r"\\label\{fig:([^}]+)\}", tex)
        == ["pipeline", "budget", "rank", "transfer", "loop-direction"],
        "Missing, duplicate or reordered figure labels",
    )
    verify_pipeline(chart_for(tex, "pipeline"))
    # The archived summaries number the rank spectrum before the budget plot.
    chart = chart_for(tex, "rank")
    markers = {"1": " +(0,2.7pt)", "8": " +(-1.6pt,-1.6pt)", "16": " circle (1.65pt)"}
    for rank, values in data["figure2"]["unscaled_singular_values"].items():
        for i, v in enumerate(values):
            point = (
                f"({9.5 + 4.4 * i:.4f},{0.84 + 2.35 * data['figure2']['dose'] * v:.4f})"
            )
            require(
                point + markers[rank] in chart,
                "Figure 3 spectrum or marker differs at rank " + rank,
            )
    chart = chart_for(tex, "budget")
    for cap, y in ((256, 3.57), (512, 2.88), (1024, 2.19), (2048, 1.50)):
        d, lo, hi = data["figure3"]["paired_difference_pp"][str(cap)]
        require(
            f"({29 + 0.45 * d:.4f},{y:.4f}) circle" in chart
            and f"({29 + 0.45 * lo:.4f},{y:.4f})--({29 + 0.45 * hi:.4f},{y:.4f})"
            in chart,
            "Figure 2 interval or estimate differs",
        )
    for arm, curve in data["figure3"]["cumulative_eos_and_pass"].items():
        vals = [(16, 0)] + [
            (s, n) for s, n in curve["events"] if 16 < s <= curve["cap"]
        ]
        if vals[-1][0] < curve["cap"]:
            vals.append((curve["cap"], vals[-1][1]))
        vertices = " -| ".join(
            f"({58.6 + 39.6 * math.log2(s / 16) / 7:.4f},{1.06 + 2.48 * n / 64:.4f})"
            for s, n in vals
        )
        require(vertices in chart, "Figure 2 completion curve differs for " + arm)
    chart = chart_for(tex, "transfer")
    for label, series in data["figure4"].items():
        require(
            "{"
            + label
            + "}/"
            + "/".join(
                str(series[k])
                for k in ("total", "unedited", "dgme16", "attention_lora16")
            )
            in chart,
            "Figure 4 counts differ",
        )
    chart = chart_for(tex, "loop-direction")
    for idx, row in enumerate(data["figure5"]["passing_responses_with_a_flag"]):
        y = 2.57 - 0.44 * idx
        ready = row["program_ready_at_emitted_id"]
        flag = row["repeat_certified_at_emitted_id"]
        code_x = 1 + 65 * ready / 2048
        flag_x = 1 + 65 * flag / 2048
        marks = [
            f"(1,{y - 0.067:.3f}) rectangle ({code_x:.4f},{y + 0.067:.3f})",
            f"({code_x:.4f},{y - 0.067:.3f}) rectangle (66,{y + 0.067:.3f})",
            f"({flag_x:.4f},{y - 0.14:.3f}) -- ({flag_x:.4f},{y + 0.14:.3f})",
            f"(82,{y:.3f}) {{{ready:,}}}",
            f"(100,{y:.3f}) {{{flag:,}}}",
        ]
        require(
            all(mark in chart for mark in marks),
            f"Figure 5 event or bar differs on timeline {idx + 1}",
        )


def column_span(cell):
    merged = re.search(r"\\multicolumn\{(\d+)\}", cell)
    return int(merged[1]) if merged else 1


def verify_contest_baseline(tex, panel):
    block = tex.split(r"\tabcaption{tab:external}", 1)[1].split(r"\end{tabblock}", 1)[0]
    note = block.split(r"\end{tabular}", 2)[-1].split(r"\end{minipage}", 1)[0]
    values = panel["series"]["parent/shared"]["values"]
    text = " ".join(note.split())
    require(not re.search(r"\\(?:textbf|mathbf|bfseries)\b", text),
            "The shared contest baseline must use plain type")
    require(f"The unedited model passed {sum(values)} of {len(values)} problems in one run." in text,
            "The shared contest baseline is missing or disagrees with the 4,096-token grades")


def table_layout(tex):
    """Check table identities, headers, order, and the emphasis assigned to results."""
    layouts = {}
    for block in re.findall(r"\\begin\{tabblock\}.*?\\end\{tabblock\}", tex, re.DOTALL):
        label = re.search(r"\\tabcaption\{tab:([^}]+)\}", block)[1]
        require(label not in layouts, f"Duplicate evidence table: {label}")
        layouts[label] = []
        for panel in re.findall(
            r"\\begin\{tabular\}.*?\\end\{tabular\}", block, re.DOTALL
        ):
            header, body = panel.split(r"\toprule", 1)[1].split(r"\midrule", 1)
            # The last header row names the columns below any grouped headings.
            headings = header.strip().rstrip("\\").splitlines()[-1].split("&")
            baseline_columns = {
                i for i, heading in enumerate(headings)
                if re.match(r"(?:Unedited|Parent)\b", heading.strip())
            }
            expected_width = sum(column_span(cell) for cell in headings)
            row_names = []
            emphasized_cells = {}
            for row in body.split(r"\bottomrule", 1)[0].split(r"\\"):
                if not row.strip():
                    continue
                cells = row.replace(r"\midrule", "").split("&")
                name = " ".join(cells[0].split())
                row_names.append(name)
                require(sum(column_span(cell) for cell in cells) == expected_width,
                        f"Column count differs in {label}, row {name}")
                if label == "lp-output":
                    draw_labels = (r"\textemdash", "A", "A", "A", "B", "B", "B")
                    require(len(row_names) <= len(draw_labels) and cells[1].strip() == draw_labels[len(row_names) - 1],
                            f"Training draw differs in {label}, row {name}")
                if label == "fresh-binary" and name == "Unedited":
                    require(column_span(cells[1]) == 2,
                            "The unedited result must span the two task-order columns")
                if label == "routed-code":
                    gain = cells[-1].strip()
                    if name == "DGME 16":
                        require(gain == r"\textemdash", "Unexpected DGME self-comparison")
                    else:
                        require(
                            re.search(r"\[[+-]?[0-9.]+,\s*[+-]?[0-9.]+\]\$$", gain),
                            f"Missing routed-model interval for {name}",
                        )
                baseline_row = name in {"Unedited", "Parent", "NF4 parent", "Intact teacher", "Pruned"}
                for i, cell in enumerate(cells[1:], 1):
                    if re.search(r"\\(?:textbf|mathbf|bfseries)\b", cell):
                        # Preserve both positions when one of two equal draw scores is bold.
                        emphasized_cells[f"{len(row_names)},{i}"] = "".join(cell.split())
                    if baseline_row or i in baseline_columns:
                        require(
                            not re.search(r"\\(?:textbf|mathbf|bfseries)\b", cell),
                            f"Unfitted reference has bold emphasis in {label}, row {name}",
                        )
            layouts[label].append(
                {"header": " ".join(header.split()), "rows": row_names, "emphasis": emphasized_cells}
            )
    return layouts


def current_layout(archived):
    """Apply the published heading and panel changes to the archived layout."""
    layout = copy.deepcopy(archived)
    layout["moe"][0]["rows"] = layout["moe"][0]["rows"][:5]
    paired = layout["binary"][0]
    paired["rows"] = paired["rows"][6:]
    paired["emphasis"] = {}  # The emphasized counts now appear only in C1.
    nf4, bf16 = layout["quant-coding"]
    layout["fourbit-comparison"], layout["quant-coding"] = [nf4], [bf16]

    labels = {
        "Rival-update": "Two-step",
        r"Rival update vs.\ ordinary DGME": r"Two-step DGME vs.\ DGME",
        r"Rival update vs.\ same-site LoRA": r"Two-step DGME vs.\ same-site LoRA",
        "Worse order,": "Paired loss,",
        "DGME, protected": "DGME, retention penalty",
        "DGME, refit reader": "DGME, refitted $C$",
        "DGME, reader refitted by cross-entropy": "DGME, $C$ refitted by cross-entropy",
    }
    for panels in layout.values():
        for panel in panels:
            for old, new in labels.items():
                panel["rows"] = [row.replace(old, new) for row in panel["rows"]]
    for table, old, new in (
        ("binary", "Correct choices, of 2,560", "Method"),
        ("code-site", "Rival-update DGME & Same-site LoRA", "Two-step DGME & LoRA"),
        ("rival", "Private functions, 48 evaluations", "16 private functions (48 trials)"),
        ("rival", "LeetCode, 144 evaluations", "48 LeetCode problems (144 trials)"),
        ("spelling-transport", "Transported DGME", "Case adjustment"),
        ("quant-cost", "Recovery draws & Gain over NF4, pp & Gain per GiB",
         "F24 passes & Gain, pp & Gain, pp/GiB"),
        ("routed-code", r"Pass rate, \% & Hit token limit & Fit, s & Answer, s",
         r"Rate, \% & At limit & Fit, s & Answer, s & DGME gain, pp"),
    ):
        panel = layout[table][0]
        require(panel["header"].count(old) == 1, f"Archived heading changed in {table}")
        panel["header"] = panel["header"].replace(old, new)
    return layout


def verify_tables(tex, reference, calculated, summary_hash):
    """Replay the original cell checks against the consolidated manuscript."""
    layout = table_layout(tex)
    expected = current_layout(reference["layout"])
    labels = re.findall(r"\\tabcaption\{tab:([^}]+)\}", tex)
    require(sorted(labels) == sorted([*expected, "marks", "repeat-stopping"]),
            "Missing, duplicate or unexpected table caption")
    require(layout.keys() == expected.keys(), "Missing or unexpected evidence table")
    for name in expected:
        require(layout[name] == expected[name],
                f"Header, row identity or highlighted result differs in {name}")

    # A8 moved the paired analysis from the caption to each baseline row.
    cells = normalized_table_cells(tex)
    contrasts = routed_contrasts(summary_hash)
    gains = {
        "Unedited": contrasts["parent"],
        "DGME 16": [],
        "Attention LoRA 16": contrasts["attention_lora16"],
        "Same-site LoRA 16": contrasts["site_lora16"],
    }
    names = layout["routed-code"][0]["rows"]
    for name, row in zip(names, cells["routed-code"][0], strict=True):
        require(row.pop() == gains[name], f"Routed-model contrast differs for {name}")

    # Expand the displayed values into the archived positions. Each occurrence
    # of a repeated result must agree, including signs, bounds and denominators.
    counts, paired = cells["moe"][0], cells["binary"][0]
    cells["moe"] = [[*counts, [c[:1] for c in paired[0]], [c[1:] for c in paired[0]]]]
    cells["binary"] = [[*counts, [[], [], []], *paired]]  # Empty subheading row.

    # D2 and D3 split NF4 and BF16. Recovery and fit time appear only in D4.
    nf4, bf16 = cells["fourbit-comparison"][0], cells["quant-coding"][0]
    costs = cells["quant-cost"][0]
    cells["quant-coding"] = [nf4, bf16]
    comparison = [nf4[0] + [[]]]  # The parent has no recovery or fit time.
    for passes, cost in zip(nf4[1:], costs, strict=True):
        comparison.append(passes + [cost[1], cost[0]])
    cells["fourbit-comparison"] = [comparison]

    archived = reference["manuscript_cells"]
    require(cells.keys() == archived.keys(), "Table identities differ from the archive")
    for name in archived:
        require(cells[name] == archived[name], f"Numeric cells differ in {name}")
    crosscheck(cells, calculated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tex",
        type=Path,
        help="Compare the supplied standalone manuscript with the archived table cells and figure marks",
    )
    parser.add_argument(
        "--json", type=Path, help="Write the independently reconstructed statistics"
    )
    args = parser.parse_args()
    receipt = read(HERE / "receipts.json")
    for name, expected in receipt["sha256"].items():
        require(digest(HERE / name) == expected, "Evidence changed: " + name)
    panels = read(HERE / "observations.json")
    for study, p in panels.items():
        for g, series in p["series"].items():
            v = series["values"]
            indices = series.get("indices", range(p["observations"]))
            require(
                len(indices) == len(v) > 0
                and len(set(indices)) == len(indices)
                and min(indices) >= 0
                and max(indices) < p["observations"]
                and all(math.isfinite(x) for x in v),
                f"Malformed series: {study}/{g}",
            )
    summary = read(HERE / "summaries.json")
    verify_transfer_counts(panels, summary)
    calculated = reconstruct(panels, summary)
    reference = read(HERE / "reference.json")
    require(
        calculated == reference["statistics"],
        "Recalculated statistics disagree with recorded results",
    )
    counts = crosscheck(reference["manuscript_cells"], calculated)
    if args.tex:
        from supplement import verify_supplement

        tex = args.tex.read_text()
        verify_tables(
            tex, reference, calculated,
            receipt["sources"]["work/second-moe-python/graded/summary.json"],
        )
        verify_supplement(tex)
        verify_contest_baseline(tex, panels["contest_4096"])
        verify_figures(tex, summary)
        print("Verified all 30 manuscript tables and five figures.")
    if args.json:
        args.json.write_text(json.dumps(calculated, indent=2, sort_keys=True) + "\n")
    print(
        f"Verified {sum(counts.values())} archived quantities across {len(counts)} tables using {len(panels)} supplemental observation panels, the published summaries and shared benchmark ledgers."
    )


if __name__ == "__main__":
    main()
