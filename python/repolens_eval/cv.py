"""Repository-grouped cross-validation and out-of-distribution evaluation.

Every split is checked with `assert_repo_disjoint`: no repository ever contributes files to both
the training and the test side, which would otherwise inflate scores through near-duplicate files.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from . import runner
from .manifest import Row, absolutize, assert_repo_disjoint, read_manifest, write_manifest
from .metrics import evaluate, repo_bootstrap_ci


def train_and_score(
    train: Sequence[Row], test: Sequence[Row], workdir: Path, tag: str
) -> tuple[list[Row], np.ndarray]:
    """Trains on `train` with the Rust CLI and scores `test`; returns test rows and probs."""
    assert_repo_disjoint(train, test)
    workdir.mkdir(parents=True, exist_ok=True)
    paths = {
        k: workdir / f"{tag}-{k}" for k in ("train.csv", "test.csv", "model.json", "preds.jsonl")
    }
    write_manifest(train, paths["train.csv"], relative_to_manifest=True)
    write_manifest(test, paths["test.csv"], relative_to_manifest=True)
    runner.run("train", "--manifest", paths["train.csv"], "--out-model", paths["model.json"])
    runner.run(
        "predict",
        "--manifest",
        paths["test.csv"],
        "--model",
        paths["model.json"],
        "--out",
        paths["preds.jsonl"],
    )
    preds, probs = runner.read_predictions(paths["preds.jsonl"])
    if len(preds) != len(test):
        raise RuntimeError(f"scored {len(preds)} of {len(test)} test files")
    # Probabilities must line up with the test rows; a silent reordering would invert every metric.
    for r, p in zip(test, preds, strict=True):
        if (os.path.relpath(r.path, workdir.resolve()), p["label"]) != (p["path"], r.label):
            raise RuntimeError(f"prediction order differs from the manifest at {r.repo}/{r.path}")
    return list(test), probs


def grouped_folds(rows: Sequence[Row], k: int, seed: int) -> list[tuple[list[Row], list[Row]]]:
    """Stratified-by-label folds in which every repository lives entirely on one side."""
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    labels = [r.label for r in rows]
    groups = [r.repo for r in rows]
    folds = []
    for tr, te in splitter.split(rows, labels, groups):
        train, test = [rows[i] for i in tr], [rows[i] for i in te]
        assert_repo_disjoint(train, test)
        folds.append((train, test))
    return folds


def oof_predictions(
    manifest: str | Path, workdir: str | Path, folds: int = 5, seed: int = 0
) -> tuple[list[Row], np.ndarray]:
    """Out-of-fold probabilities per file; each repo is scored by a model that never saw it."""
    rows = absolutize(read_manifest(manifest), manifest)
    scored: list[Row] = []
    chunks = []
    for i, (train, test) in enumerate(grouped_folds(rows, folds, seed)):
        t, p = train_and_score(train, test, Path(workdir), f"fold{i}")
        scored += t
        chunks.append(p)
    return scored, np.vstack(chunks)


def cross_validate(
    manifest: str | Path, workdir: str | Path, folds: int = 5, seed: int = 0
) -> dict:
    scored, probs = oof_predictions(manifest, workdir, folds, seed)
    labels = [r.label for r in scored]
    result = evaluate(labels, probs)
    result.update(repo_bootstrap_ci([r.repo for r in scored], labels, probs, seed=seed))
    result["folds"] = folds
    result["repos"] = len({r.repo for r in scored})
    return result


def leave_group_out(
    manifest: str | Path, column: str, workdir: str | Path, min_train_repos: int = 4
) -> dict:
    """Out-of-distribution test: for each value of `column` (language or generator), train on the
    rest and test on that value. A split that cannot be evaluated is reported with its reason."""
    if column not in {"language", "generator"}:
        raise ValueError("column must be 'language' or 'generator'")
    rows = absolutize(read_manifest(manifest), manifest)
    get: Callable[[Row], str] = lambda r: getattr(r, column)  # noqa: E731
    # Human rows have generator "human"; for the generator test a repo-disjoint human subset
    # joins every fold's test side, else the test set has one class and metrics are undefined.
    human_repos = sorted({r.repo for r in rows if r.label == "human"})
    human_test = set(human_repos[::4]) if column == "generator" else set()
    results: dict[str, dict] = {}
    for value in sorted({get(r) for r in rows if get(r)} - {"human"}):
        test = [r for r in rows if get(r) == value or r.repo in human_test]
        test_repos = {r.repo for r in test}
        train = [r for r in rows if r.repo not in test_repos]
        try:
            if len({r.repo for r in train}) < min_train_repos:
                raise ValueError(f"only {len({r.repo for r in train})} training repositories")
            t, p = train_and_score(train, test, Path(workdir), f"ood-{column}-{value}")
            results[value] = evaluate([r.label for r in t], p)
        except (ValueError, RuntimeError) as e:
            results[value] = {"error": str(e)}
    return {"held_out": column, "results": results}
