"""Verify the bundled analysis against the completed source studies when supplied."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from paired import EVIDENCE, analyze


def compare(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def verify(source, evidence):
    def read_source(name):
        return json.loads((source / name).read_text())

    manifest = json.loads((evidence / "manifest.json").read_text())
    for study in manifest.values():
        for name, digest in study["evidence_sha256"].items():
            if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
                raise ValueError("Source file checksum changed: " + name)
    got = {k: analyze(k, v, evidence) for k, v in manifest.items()}
    totals = 0
    screen = got["rank-budget"]["budgets"]
    old = read_source("research/dgme-rank-sweep-35b/results.json")["generation_counts"]
    extended = read_source("work/a2-budget-followup/scored/summary.json")
    for cap, counts in {**old, **extended["passes"]}.items():
        for key, cell in screen[cap]["by_draw"].items():
            arm = key.split("/")[1]
            np.testing.assert_equal(cell["passed"], counts[arm])
            if cap in extended["stops"]:
                np.testing.assert_equal(
                    cell["capped"], extended["stops"][cap][arm]["limit"]
                )
            totals += 1
    for cap, comparisons in extended["paired"].items():
        for arm, controls in comparisons.items():
            for other, outcome in controls.items():
                observed = screen[cap]["paired"][f"{arm}_minus_{other}"]
                for key in ("gains", "losses", "difference_pp"):
                    compare(observed[key], outcome[key])
    s = read_source("work/matched-original/private-2048/scored/summary.json")
    for b, reference in s["endpoints"].items():
        z = got["private-code"]["budgets"][b]
        for d, cell in reference["by_draw"].items():
            for a, n in cell.items():
                np.testing.assert_equal(
                    z["by_draw"][("shared" if a == "parent" else d) + "/" + a][
                        "passed"
                    ],
                    n,
                )
                totals += 1
        for k, p in reference["paired"].items():
            q = z["paired"][k]
            np.testing.assert_equal(
                (q["gains"], q["losses"]), (p["gains"], p["losses"])
            )
            compare(q["ci95_pp"], p["paired_95_pp"])
            compare(q["difference_pp"], p["difference_pp"])
    s = read_source("work/matched-original/short/scored/summary.json")
    for rank in ("8", "16"):
        e = s["endpoints"]["private/256/rank" + rank]
        z = got["private-short"]["budgets"]["256"]
        for draw, counts in e["draws"].items():
            for arm in ("dgme", "lora"):
                np.testing.assert_equal(
                    z["by_draw"][draw + "/" + arm + rank]["passed"], counts[arm]
                )
                totals += 1
        q = z["paired"]["dgme" + rank + "_minus_lora" + rank]
        p = e["aggregate"]
        compare(q["ci95_pp"], p["task_paired_95_pp"])
        compare(q["difference_pp"], p["delta_pp"])
        np.testing.assert_equal((q["gains"], q["losses"]), (p["gains"], p["losses"]))
    s = read_source("work/matched-original/public-budget/scored/summary.json")
    for ref in s["endpoints"].values():
        b, r = str(ref["cap"]), str(ref["rank"])
        z = got["public-code"]["budgets"][b]
        a = ref["aggregate"]
        methods = z["by_draw"]
        for arm, tag in [
            ("dgme" + r, "dgme"),
            ("lora" + r, "lora"),
            ("parent", "parent"),
        ]:
            np.testing.assert_equal(
                methods[("shared" if arm == "parent" else "public") + "/" + arm][
                    "passed"
                ],
                a[tag],
            )
            totals += 1
        for key, p in [
            ("dgme" + r + "_minus_lora" + r, a),
            ("dgme" + r + "_minus_parent", a["dgme_vs_parent"]),
        ]:
            q = z["paired"][key]
            np.testing.assert_equal(
                (q["gains"], q["losses"]), (p["gains"], p["losses"])
            )
            compare(q["ci95_pp"], p["task_paired_95_pp"])
            compare(q["difference_pp"], p["delta_pp"])
    s = read_source("work/external35b/scored/summary.json")
    z = got["contest"]["budgets"]["2048"]
    for n, y in s["methods"].items():
        q = z["by_draw"][n]
        np.testing.assert_equal(
            (q["passed"], q["tested"], q["capped"]),
            (
                y["all"]["passes"],
                y["all"]["n"],
                y["all"]["capped"],
            ),
        )
        totals += 1
    for n, ref in s["comparisons"].items():
        q = z["paired"][n]
        compare(q["difference_pp"], ref["task_mean_difference_pp"])
        compare(q["ci95_pp"], ref["ci95_pp"])
        if "ci97_5_pp" in ref:
            compare(q["ci97_5_pp"], ref["ci97_5_pp"])
    s = read_source("research/lp-dgme-pilot/arc-results.json")
    for r in (1, 3):
        z = got["lp-choice-r" + str(r)]["budgets"]["choice"]
        k = s["panels"]["fresh/r" + str(r)]
        q = z["paired"]["lp_minus_ordinary"]
        compare(q["ci95_pp"], k["ci95_pp"])
        compare(q["difference_pp"], k["lp_minus_ordinary_pp"])
        np.testing.assert_equal(
            (q["gains"], q["losses"]), (sum(k["gains"]), sum(k["losses"]))
        )
        for arm, vals in k["counts"].items():
            for d, v in enumerate(vals):
                np.testing.assert_equal(
                    z["by_draw"][("shared" if arm == "parent" else str(d)) + "/" + arm][
                        "passed"
                    ],
                    v,
                )
                totals += 1
    s = read_source("research/lp-dgme-pilot/scale-results.json")
    z = got["lp-size-r3"]["budgets"]["choice"]
    for name, ref in s["effects"].items():
        q = z["paired"][name.replace("scaled", "lp_norm")]
        compare(q["ci95_pp"], ref["ci95_pp"])
        compare(q["difference_pp"], ref["delta_pp"])
        np.testing.assert_equal(
            (q["gains"], q["losses"]), (sum(ref["gains"]), sum(ref["losses"]))
        )
    for arm, vals in s["counts"].items():
        for d, v in enumerate(vals):
            np.testing.assert_equal(
                z["by_draw"][
                    ("shared" if arm == "parent" else str(d))
                    + "/"
                    + arm.replace("scaled", "lp_norm")
                ]["passed"],
                v,
            )
            totals += 1
    s = read_source("research/lp-dgme-generation/results.json")
    z = got["lp-code"]["budgets"]["512"]
    for n, ref in s["paired"].items():
        q = z["paired"][n]
        np.testing.assert_equal((q["gains"], q["losses"]), (ref["won"], ref["lost"]))
        compare(q["difference_pp"], ref["pass_difference_pp"])
    for arm, ref in s["states"].items():
        q = z["by_draw"][("shared" if arm == "parent" else "pilot") + "/" + arm]
        np.testing.assert_equal(
            (q["passed"], q["capped"]), (ref["passes"], ref["capped"])
        )
        totals += 1
    print(
        "All source counts, paired estimates, available discordant pairs, 95% and registered 97.5% intervals agree; "
        + str(totals)
        + " per-draw count cross-checks."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = ap.parse_args()
    verify(args.source_root, args.evidence)
