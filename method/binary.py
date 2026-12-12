"""NumPy reference for the recipient-side DGME equations. Run with Python 3.

fit_reader uses normalized recipient features a_i=x_i/s_i, parent binary
logit gaps m_i (first token minus second), and labels y_i in {-1,+1}.
The caller supplies the donor's selected rows, target and penalty multiplier.
write_direction returns the left factor u of the update u w^T. Its argument
d is the difference of the two unembedding rows times the final RMSNorm gain.

This independent implementation uses cyclic dual coordinate descent. The
study used a damped Newton fit in the training span and native model merges.
The example below verifies the equations in float64. It requires no model,
dataset or accelerator and does not reproduce benchmark or energy results.
"""

import numpy as np


def fit_reader(features, margins, labels, target, multiplier, *,
               tolerance=1e-10, max_sweeps=50000):
    """Return the unique penalized squared-hinge reader on the selected rows."""
    features = np.asarray(features, dtype=np.float64)
    margins = np.asarray(margins, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if features.ndim != 2 or not features.size:
        raise ValueError("features must be a nonempty matrix with one row per example")
    if margins.shape != (len(features),) or labels.shape != margins.shape:
        raise ValueError("margins and labels must each contain one value per row")
    if not np.isfinite(features).all() or not np.isfinite(margins).all():
        raise ValueError("features and margins must be finite")
    if not np.isin(labels, (-1, 1)).all():
        raise ValueError("use +1 for the first answer and -1 for the second")
    if not np.isfinite([target, multiplier, tolerance]).all():
        raise ValueError("target, multiplier and tolerance must be finite")
    if target <= 0 or multiplier <= 0 or tolerance <= 0 or max_sweeps < 1:
        raise ValueError("target, multiplier, tolerance and the sweep limit must be positive")

    signed_features = labels[:, None] * features
    gram = signed_features @ signed_features.T
    penalty = multiplier * np.diag(gram).mean()
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("the paper's penalty requires a nonzero finite mean feature norm")
    hessian = np.eye(len(features)) + gram / penalty
    offset = target - labels * margins
    shortfalls = np.zeros(len(features))
    threshold = tolerance * (1.0 + np.max(np.abs(offset)))

    # Minimize 1/2 r^T H r - b^T r over r>=0 by exact coordinate updates.
    # At the optimum, r>=0, H r-b>=0 and their coordinatewise product is zero.
    for _ in range(max_sweeps):
        for i in range(len(shortfalls)):
            gradient_i = hessian[i] @ shortfalls - offset[i]
            shortfalls[i] = max(0.0, shortfalls[i] - gradient_i / hessian[i, i])
        gradient = hessian @ shortfalls - offset
        residual = np.max(np.abs(np.minimum(shortfalls, gradient)))
        if residual <= threshold:
            return signed_features.T @ shortfalls / penalty
    raise RuntimeError("dual optimality tolerance was not reached within max_sweeps")


def write_direction(contrast, protected=(), *, rcond=1e-12):
    """Minimum-norm u with d^T u=1 and zero response to each protected row.

    For one unprotected edit u=d/(d^T d). Protection projects d away from
    the previous contrast span before scaling. rcond sets the relative SVD
    rank threshold and the threshold for an unusably small residual direction.
    """
    contrast = np.asarray(contrast, dtype=np.float64)
    previous = np.asarray(protected, dtype=np.float64)
    if contrast.ndim != 1 or not contrast.size or not np.isfinite(contrast).all():
        raise ValueError("contrast must be a finite vector")
    if not np.isfinite(rcond) or not 0 < rcond < 1:
        raise ValueError("rcond must lie between zero and one")
    # The constraints are directions: rescaling any protected row must not
    # change the subspace that the new writer is required to preserve.
    scale = np.max(np.abs(contrast))
    if scale == 0:
        raise ValueError("the answer contrast is zero")
    scaled = contrast / scale
    direction = scaled.copy()
    if previous.size:
        if previous.ndim != 2 or previous.shape[1] != len(contrast) or not np.isfinite(previous).all():
            raise ValueError("protected must contain one finite contrast per row")
        row_scale = np.max(np.abs(previous), axis=1)
        keep = row_scale > 0
        previous = previous[keep] / row_scale[keep, None]
    if previous.size:
        previous /= np.linalg.norm(previous, axis=1, keepdims=True)
        _, singular_values, right = np.linalg.svd(previous, full_matrices=False)
        basis = right[singular_values > rcond * singular_values[0]]
        direction -= basis.T @ (basis @ direction)
        direction -= basis.T @ (basis @ direction)

    length = np.linalg.norm(direction)
    threshold = rcond * np.linalg.norm(scaled)
    if length <= threshold:
        raise ValueError("no numerically independent write direction for this contrast")
    unit = direction / length
    gain = float(scaled @ unit)
    if gain <= threshold:
        raise ValueError("the protected contrast has insufficient numerical gain")
    unit_writer = unit / gain
    if previous.size and np.max(np.abs(previous @ unit_writer)) * np.linalg.norm(scaled) > 1e-7:
        raise ArithmeticError("protected writer constraints cannot be represented accurately")
    with np.errstate(over="ignore"):
        writer = unit_writer / scale
    if not np.isfinite(writer).all() or abs(contrast @ writer - 1.0) > 1e-7:
        raise ArithmeticError("the binary writer cannot be represented accurately")
    return writer


def fit_binary_edit(features, margins, labels, contrast, *, target, multiplier, protected=()):
    """Return rank-one factors in projection orientation and the achieved training correction."""
    reader = fit_reader(features, margins, labels, target, multiplier)
    writer = write_direction(contrast, protected)
    x = np.asarray(features, dtype=np.float64)
    m = np.asarray(margins, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    rho = float(multiplier * np.mean(np.sum(x * x, axis=1)))
    remaining = np.maximum(target - y * (m + x @ reader), 0.0)
    return (
        writer[:, None],
        reader[None, :],
        dict(
            numerical_rank=int(bool(np.any(reader))),
            target_margin=float(target),
            penalty=rho,
            programs=len(x),
            objective=float(0.5 * (remaining @ remaining + rho * (reader @ reader))),
        ),
    )


def worked_example():
    # One unit feature, positive label, parent margin -1, target 2 and rho=1.
    # The scalar objective is proportional to [3-w]_+^2 + w^2.
    w = fit_reader([[1.0]], [-1.0], [+1], target=2.0, multiplier=1.0)
    np.testing.assert_allclose(w, [1.5], rtol=0, atol=1e-12)
    d = np.array([1.0, 1.0])
    u = write_direction(d, protected=[[1.0, 0.0]])
    np.testing.assert_allclose(u, [0.0, 1.0], rtol=0, atol=1e-12)
    update = np.outer(u, w)
    parent_residual, x = np.array([-1.0, 0.0]), np.array([1.0])
    eps = 0.5
    old_scale = np.sqrt(np.mean(parent_residual**2) + eps)
    new_residual = parent_residual + update @ x
    new_scale = np.sqrt(np.mean(new_residual**2) + eps)
    native_gap = d @ new_residual / new_scale
    predicted_gap = old_scale / new_scale * (-1.0 + w @ (x / old_scale))
    np.testing.assert_allclose(native_gap, predicted_gap, rtol=0, atol=1e-12)
    print(f"One-example check passed. Reader {w[0]:.1f}, corrected native gap {native_gap:.6f}.")


def main():
    import argparse
    import json
    from pathlib import Path
    from .fit import save_npz

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "features", type=Path, nargs="?", help="NPZ with features, margins, signed labels and contrast"
    )
    cli.add_argument("edit", type=Path, nargs="?")
    cli.add_argument(
        "--plan", type=Path, help="donor selection JSON; recipient IDs in the NPZ are then required"
    )
    cli.add_argument("--budget", type=int, default=32)
    cli.add_argument("--target", type=float)
    cli.add_argument("--multiplier", type=float)
    args = cli.parse_args()
    if args.features is None and args.edit is None:
        worked_example()
        return
    if args.features is None or args.edit is None or any(
        path is not None and path.resolve() == args.edit.resolve() for path in (args.features, args.plan)
    ):
        cli.error("specify an output distinct from the feature archive and donor plan")
    with np.load(args.features, allow_pickle=False) as cache:
        x, m, y = (cache[k] for k in ("features", "margins", "labels"))
        idx = np.arange(len(x))
        target = args.target
        multiplier = args.multiplier
        if args.plan:
            if target is not None or multiplier is not None:
                cli.error("the donor plan already specifies target and multiplier")
            plan = json.loads(args.plan.read_bytes())
            ids = cache["ids"].tolist()
            ordered = plan["ranked_ids"]
            if args.budget < 1 or str(args.budget) not in plan["by_budget"] or args.budget > len(ordered):
                cli.error("choose a positive budget present in the donor plan")
            if (
                len(ids) != len(x)
                or len(set(ids)) != len(ids)
                or len(set(ordered)) != len(ordered)
                or not set(ordered[: args.budget]) <= set(ids)
            ):
                cli.error("recipient archive and donor plan contain duplicate or missing source IDs")
            lookup = {item: i for i, item in enumerate(ids)}
            idx = [lookup[item] for item in ordered[: args.budget]]
            if "ranked_signs" in plan:
                signs = plan["ranked_signs"]
                if len(signs) != len(ordered) or not np.array_equal(y[idx], signs[: args.budget]):
                    cli.error("donor and grafted model disagree on the selected answer labels")
            settings = plan["by_budget"][str(args.budget)]
            target = settings["target_margin"]
            multiplier = settings["ridge"]
        if target is None or multiplier is None:
            cli.error("give --target and --multiplier, or a donor --plan")
        left, right, stats = fit_binary_edit(
            x[idx],
            m[idx],
            y[idx],
            cache["contrast"],
            target=target,
            multiplier=multiplier,
            protected=cache["protected"] if "protected" in cache else (),
        )
        binding = cache["binding"].item() if "binding" in cache else "{}"
    save_npz(args.edit, left=left, right=right, deployment_dose=1.0,
             metrics=json.dumps(stats, allow_nan=False), binding=binding)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
