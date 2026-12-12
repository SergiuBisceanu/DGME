"""Choose a nested set of recipient fitting examples using only the frozen donor."""

import hashlib

import numpy as np

BUDGETS = (0, 2, 4, 8, 16, 24, 32, 48, 64, 80)
LANDMARKS = (4, 16, 32, 64)
RIDGES = (0.003, 0.03, 0.3)
MARGINS = (2.0, 6.0, 12.0)


def choices(scores, eligible, stable_ties):
    """Break equal scores by the hash of the item ID, independent of input order."""
    return max(eligible, key=lambda i: (float(scores[i]), -int(stable_ties[i])))


def balanced_hash(labels, ties):
    ranked = [sorted(np.flatnonzero(labels == y), key=ties.__getitem__) for y in (0, 1)]
    return [int(i) for pair in zip(*ranked) for i in pair]


def herd_order(cosine, labels, ties):
    """Greedily approximate each class mean in donor feature space."""
    n = len(labels)
    available = np.ones(n, dtype=bool)
    means = [cosine[:, labels == y].mean(axis=1) for y in (0, 1)]
    totals = np.zeros((2, n))
    selected = []
    for step in range(n):
        y = step % 2
        score = (1 + step // 2) * means[y] - totals[y]
        j = choices(score, np.flatnonzero(available & (labels == y)), ties)
        selected.append(int(j))
        available[j] = False
        totals[y] += cosine[:, j]
    return selected


def greedy_order(kernel, labels, ties, fitted=None):
    """Select balanced pivots for explained feature variance or fitted signal."""
    # Last-token features arrive through BF16/FP32 forwards. Make near-dependent
    # pivots positive and bounded when the cosine Gram has numerical null modes.
    eig, basis = np.linalg.eigh((kernel + kernel.T) * 0.5)
    remaining = (basis * np.maximum(eig, 1e-6)) @ basis.T
    signal = None if fitted is None else fitted.copy()
    available = np.ones(len(labels), dtype=bool)
    selected = []
    for step in range(len(labels)):
        diagonal = np.maximum(np.diag(remaining), 1e-12)
        if signal is None:
            scores = np.square(remaining).sum(axis=0) / diagonal
        else:
            scores = np.square(signal).sum(axis=1) / diagonal
        j = choices(scores, np.flatnonzero(available & (labels == step % 2)), ties)
        selected.append(int(j))
        available[j] = False
        axis = remaining[:, j].copy()
        denom = max(remaining[j, j], 1e-12)
        if signal is not None:
            signal -= np.outer(axis, signal[j].copy()) / denom
        remaining -= np.outer(axis, axis) / denom
    return selected


def rankings(gram, labels, baselines, ties):
    scale = np.sqrt(np.maximum(gram.diagonal(), 1e-12))
    cosine = np.clip(gram / np.outer(scale, scale), -1.0, 1.0)
    signs = 1.0 - 2.0 * labels
    # Seek features representing both the class decision and the residual error of
    # the current donor. Full ridge predictions denoise the two training targets.
    target = np.stack((signs, signs - baselines / 12.0), axis=1)
    fitted = cosine @ np.linalg.solve(cosine + 0.03 * np.eye(len(labels)), target)
    fitted /= np.maximum(np.linalg.norm(fitted, axis=0), 1e-12)
    return {
        "class_mean": herd_order(cosine, labels, ties),
        "supervised_pivots": greedy_order(cosine, labels, ties, fitted),
        "variance_pivots": greedy_order(cosine, labels, ties),
        "balanced_hash": balanced_hash(labels, ties),
    }


def eval_settings(indices, kernel, cross, fit_margins, valid_margins, signs, valid_signs):
    idx = np.asarray(sorted(indices), dtype=int)
    if not len(idx):
        predictions = valid_margins[:, None, None]
        ridge_grid, margin_grid = (0.0,), (0.0,)
    else:
        gram = kernel[np.ix_(idx, idx)]
        eig, basis = np.linalg.eigh(gram)
        shrink = gram.diagonal().mean() * np.asarray(RIDGES)
        denom = np.maximum(eig, 0.0)[:, None] + shrink[None, :]
        residual = signs[idx, None] * np.asarray(MARGINS) - fit_margins[idx, None]
        rotated = basis.T @ residual
        # Axes of the result are donor validation item, ridge coefficient, desired margin.
        predictions = valid_margins[:, None, None] + np.einsum(
            "vn,nrm->vrm", cross[:, idx] @ basis, rotated[:, None, :] / denom[:, :, None]
        )
        ridge_grid, margin_grid = RIDGES, MARGINS
    aligned = valid_signs[:, None, None] * predictions
    hit = ((predictions >= 0) == (valid_signs[:, None, None] > 0)).sum(axis=0)
    ce = np.logaddexp(0.0, -aligned).mean(axis=0)
    r, m = max(np.ndindex(hit.shape), key=lambda pair: (hit[pair], -ce[pair]))
    return dict(
        ridge=ridge_grid[r],
        target_margin=margin_grid[m],
        dev_correct=int(hit[r, m]),
        dev_ce=float(ce[r, m]),
        dev_n=len(valid_signs),
    )


def select_plan(kernel, labels, valid_labels, margins, ids):
    """Select the registered donor policy on 80 class-balanced training examples.

    Kernel and margins follow training order, then validation order. Labels are
    0 for answer A and 1 for B. Return ranked training IDs and per-budget fit
    settings; the grafted model needs only those IDs and settings.
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    labels = np.asarray(labels)
    valid_labels = np.asarray(valid_labels)
    margins = np.asarray(margins, dtype=np.float64)
    n = len(labels)
    if n != 80 or labels.shape != (n,) or not np.isin(labels, (0, 1)).all() or np.sum(labels == 0) != 40:
        raise ValueError("the registered four-policy selection uses 40 examples per class")
    if (
        valid_labels.ndim != 1
        or not len(valid_labels)
        or not np.isin(valid_labels, (0, 1)).all()
        or len(ids) != n
        or len(set(ids)) != n
        or any(not isinstance(i, str) or not i for i in ids)
    ):
        raise ValueError("expected nonempty binary validation labels and one distinct ID per training item")
    size = n + len(valid_labels)
    if (
        kernel.shape != (size, size)
        or margins.shape != (size,)
        or not np.isfinite(kernel).all()
        or not np.isfinite(margins).all()
        or not np.allclose(kernel, kernel.T)
        or np.any(kernel.diagonal()[:n] <= 0)
    ):
        raise ValueError("expected a finite donor Gram matrix and corresponding native margins")
    ties = [int.from_bytes(hashlib.sha256(item.encode()).digest(), "big") for item in ids]
    options = rankings(kernel[:n, :n], labels, margins[:n], ties)
    grid_args = (
        kernel[:n, :n],
        kernel[n:, :n],
        margins[:n],
        margins[n:],
        1.0 - 2.0 * labels,
        1.0 - 2.0 * valid_labels,
    )
    landmarks = {}
    for selector, prefix in options.items():
        landmarks[selector] = [eval_settings(prefix[:k], *grid_args) for k in LANDMARKS]

    def selector_score(name):
        records = landmarks[name]
        return (sum(row["dev_correct"] for row in records), -sum(row["dev_ce"] for row in records))

    selected_name = max(landmarks, key=selector_score)
    rank = options[selected_name]
    by_budget = {}
    for k in BUDGETS:
        by_budget[str(k)] = (
            landmarks[selected_name][LANDMARKS.index(k)]
            if k in LANDMARKS
            else eval_settings(rank[:k], *grid_args)
        )
    best = max(row["dev_correct"] for row in by_budget.values())
    auto = min(k for k in BUDGETS if by_budget[str(k)]["dev_correct"] >= best - 1)
    return dict(
        ranked_ids=[ids[i] for i in rank],
        ranked_signs=[1 - 2 * int(labels[i]) for i in rank],
        by_budget=by_budget,
        auto_budget=auto,
        selector=selected_name,
        selection_landmarks=list(LANDMARKS),
        donor_validation_by_selector=landmarks,
    )


def main():
    import argparse
    import json
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "features", type=Path, help="NPZ with kernel, margins, labels, valid_labels and non-object string ids"
    )
    args = cli.parse_args()
    with np.load(args.features, allow_pickle=False) as archive:
        result = select_plan(
            archive["kernel"],
            archive["labels"],
            archive["valid_labels"],
            archive["margins"],
            archive["ids"].tolist(),
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
