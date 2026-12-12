"""Match recalculated quantities to their printed rows, columns and panels."""


def crosscheck(tables, stats):
    checked = {}

    def row(label, i, values, start=0, panel=0, positions=None):
        target = tables[label][panel][i]
        positions = (
            positions
            if positions is not None
            else [(j + start, 0) for j in range(len(values))]
        )
        if len(positions) != len(values):
            raise ValueError(f"Bad layout for {label} row {i}")
        for (c, n), expected in zip(positions, values):
            observed = float(target[c][n])
            if abs(observed - expected) > 1e-8:
                raise ValueError(
                    f"{label} panel {panel + 1} row {i + 1} column {c + 1}: derived {expected}; printed {observed}"
                )
            checked[label] = checked.get(label, 0) + 1

    for label in (
        "code-site",
        "code-ranks",
        "moe",
        "binary",
        "fourbit-comparison",
        "parent-checks",
        "original-public",
        "fresh-sequence",
        "small-functions",
        "rank-one-generalization",
        "rival-splits",
        "choices",
        "noncoding",
        "pruning",
    ):
        start = {
            "code-site": 2,
            "code-ranks": 1,
            "rank-one-generalization": 1,
            "noncoding": 1,
        }.get(label, 0)
        for i, values in enumerate(stats[label]):
            row(label, i, values, start=start)
    ranks = stats["ranks"]
    for i, values in enumerate(ranks[:-2]):
        row("ranks", i, values)
    draw_a, draw_b = ranks[-2:]
    sequence_row = len(ranks) - 2
    row("ranks", sequence_row, draw_a)
    row("ranks", sequence_row, draw_b[1:], positions=[(col, 1) for col in range(1, len(draw_b))])
    for i, cap in enumerate(("256", "512", "1024", "2048")):
        row("code-budget", i, stats["code-budget"][cap])
    for i, cap in enumerate(("512", "2048")):
        row("loreft", i, stats["loreft"][cap])
    for i, method in enumerate(("parent", "dgme16", "attention_lora16", "site_lora16")):
        result = stats["routed-code"][method]
        row(
            "routed-code",
            i,
            [
                result["passes"],
                result["denominator"],
                result["rate"],
                result["at_cap"],
                result["answer_s"],
            ],
            positions=[(0, 0), (0, 1), (1, 0), (2, 0), (4, 0)],
        )
        if method != "parent":
            row("routed-code", i, [result["fit_s"]], start=3)
    ar = ("dgme16", "rival_dgme16", "site_lora16")
    ext = stats["external"]
    for i, arm in enumerate(
        (
            "parent",
            "donor",
            "rival_update",
            "protected",
            "random",
            "dgme_reader_ce16",
            "attention_lora16",
            "site_lora16",
        )
    ):
        r = ext.get(arm, ext["donor_and_refit"].get(arm))
        row("external", i, r)
    for i, arm in enumerate(("dgme16", "rival_dgme16", "lora16", "site_lora16")):
        row("external", i, [ext["contest_at_4096"][arm + "/" + draw] for draw in ("A", "B")], panel=1)
    for i, a in enumerate(ar):
        row("rival", i, stats["rival"]["private"][a] + stats["rival"]["external"][a])
    for i, contrast in enumerate(
        (
            "rival_dgme16 minus dgme16",
            "rival_dgme16 minus site_lora16",
            "dgme16 minus site_lora16",
        )
    ):
        for j, p in enumerate(("private", "external")):
            wins, losses, delta = stats["rival-paired"][p][contrast]
            # TeX's double dash separates a positive count from the next count.
            row(
                "rival-paired",
                i,
                [wins, -losses, delta],
                positions=[(2 * j, 0), (2 * j, 1), (2 * j + 1, 0)],
            )
    for i, a in enumerate(
        (
            "Unedited",
            "DGME, donor selection",
            "rival_private24",
            "protected",
            "DGME, reader refitted by cross-entropy",
            "Attention LoRA",
            "Same-site LoRA",
        )
    ):
        row("native-cost", i, stats["native-cost"][a])
    for i, value in enumerate(stats["selector-repair"]["selection_percent"]):
        row("selector-repair", i, [value])
    for i, a in enumerate(
        (
            "unedited",
            "original_donor",
            "original_random",
            "paired_donor",
            "paired_random",
            "rival_update",
            "lora1_donor",
        )
    ):
        row("selector-repair", i, stats["selector-repair"]["repairs"][a], panel=1)
    for i, a in enumerate(
        (
            "base",
            "hinge32",
            "rival_update",
            "ordinary32",
            "ordinary48",
            "shortfall32",
            "lora-packed",
            "lora",
        )
    ):
        correct = stats["fresh-binary"][a]
        row(
            "fresh-binary",
            i,
            (correct[:1] if a == "base" else correct)
            + stats["fresh-binary"]["energy_and_seconds"].get(a, []),
        )
    for i, vals in enumerate(stats["spelling-transport"]["table_correct"]):
        row("spelling-transport", i, vals)
        row(
            "spelling-transport",
            i,
            stats["spelling-transport"]["table_denominators"][i],
            positions=[(j, 1) for j in range(3)],
        )
    for panel, name in enumerate(("NF4", "BF16")):
        for i, vals in enumerate(stats["quant-coding"][name]):
            row("quant-coding", i, vals, panel=panel)
    for i, a in enumerate(("qdgme16", "rival_qdgme16", "qlora_site16", "loftq_site16")):
        row("quant-cost", i, stats["quant-cost"][a], positions=[(0, 0), (2, 0), (3, 0)])
    row("lp-output", 0, stats["lp-output"]["parent/shared"], start=1)
    for draw_index, draw in enumerate(("188", "1188")):
        for arm_index, arm in enumerate(("ordinary8", "lp8", "lp8_norm")):
            row("lp-output", 1 + 3 * draw_index + arm_index, stats["lp-output"][f"{arm}/{draw}"], start=1)
    if set(checked) != set(tables):
        raise ValueError(
            "Missing or unexpected exhibit: " + str(set(checked) ^ set(tables))
        )
    return checked
