"""Discrimination and calibration metrics for three-regime probabilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from . import REGIMES

ECE_BINS = 10


def expected_calibration_error(y: np.ndarray, probs: np.ndarray, bins: int = ECE_BINS) -> float:
    """Top-label ECE: weighted mean |accuracy - confidence| over equal-width confidence bins."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def evaluate(labels: Sequence[str], probs: np.ndarray) -> dict:
    """ROC-AUC / PR-AUC (one-vs-rest, per regime and macro), top-label ECE, accuracy, Brier score.

    Raises if a regime is absent from `labels` (the one-vs-rest curves would be undefined).
    """
    y = np.array([REGIMES.index(label) for label in labels])
    probs = np.asarray(probs, dtype=float)
    if probs.shape != (len(y), len(REGIMES)):
        raise ValueError(f"probs must have shape ({len(y)}, {len(REGIMES)}), got {probs.shape}")
    missing = [r for i, r in enumerate(REGIMES) if not (y == i).any()]
    if missing:
        raise ValueError(f"regimes absent from the evaluation set: {missing}")
    roc = {r: float(roc_auc_score(y == i, probs[:, i])) for i, r in enumerate(REGIMES)}
    pr = {r: float(average_precision_score(y == i, probs[:, i])) for i, r in enumerate(REGIMES)}
    onehot = np.eye(len(REGIMES))[y]
    return {
        "n": int(len(y)),
        "roc_auc": roc,
        "roc_auc_macro": float(np.mean(list(roc.values()))),
        "pr_auc": pr,
        "pr_auc_macro": float(np.mean(list(pr.values()))),
        "ece": expected_calibration_error(y, probs),
        "accuracy": float((probs.argmax(axis=1) == y).mean()),
        "brier": float(((probs - onehot) ** 2).sum(axis=1).mean()),
    }


def repo_bootstrap_ci(
    repos: Sequence[str],
    labels: Sequence[str],
    probs: np.ndarray,
    *,
    draws: int = 200,
    seed: int = 0,
) -> dict:
    """95% interval of macro ROC-AUC, resampling whole repositories (files are not iid)."""
    rng = np.random.default_rng(seed)
    repos_arr = np.asarray(repos)
    unique = np.unique(repos_arr)
    idx_by_repo = {r: np.flatnonzero(repos_arr == r) for r in unique}
    stats = []
    for _ in range(draws):
        pick = np.concatenate([idx_by_repo[r] for r in rng.choice(unique, len(unique))])
        try:
            stats.append(
                evaluate([labels[i] for i in pick], np.asarray(probs)[pick])["roc_auc_macro"]
            )
        except ValueError:  # a resample missed a regime entirely
            continue
    if len(stats) < draws // 2:
        raise ValueError("too few valid bootstrap resamples; need more repositories per regime")
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"roc_auc_macro_ci95": [float(lo), float(hi)], "valid_draws": len(stats)}
