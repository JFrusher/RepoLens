"""Per-feature ROC-AUC (human vs ai_generated) on a corpus directory, overall and per language.

AUC 0.5 means no signal, above 0.5 means higher in AI repos, below 0.5 means higher in human
repos. Files are pooled, so treat the numbers as descriptive (repo-level clustering inflates
confidence). Reads `repolens analyze --format json` for every `<root>/<label>/<repo>`.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from sklearn.metrics import roc_auc_score

from .runner import binary

MIN_PER_CLASS = 20


def collect(root: str | Path) -> list[tuple[str, str, dict[str, float]]]:
    """(label, language, features) for every analysable file under root/<label>/<repo>."""
    rows = []
    for label in ("human", "ai_generated"):
        for repo in sorted(p for p in (Path(root) / label).iterdir() if p.is_dir()):
            out = subprocess.run(
                [binary(), "analyze", str(repo), "--format", "json"],
                capture_output=True,
                text=True,
                check=False,
            )
            if out.returncode:  # a repo with no supported source files has nothing to score
                continue
            rows += [(label, f["language"], f["features"]) for f in json.loads(out.stdout)["files"]]
    return rows


def feature_aucs(rows: list[tuple[str, str, dict[str, float]]], languages: set[str] | None) -> dict:
    sub = [r for r in rows if languages is None or r[1] in languages]
    y = [r[0] == "ai_generated" for r in sub]
    if sum(y) < MIN_PER_CLASS or len(y) - sum(y) < MIN_PER_CLASS:
        raise ValueError(f"fewer than {MIN_PER_CLASS} files in a class for {languages or 'all'}")
    return {k: round(roc_auc_score(y, [r[2][k] for r in sub]), 2) for k in sub[0][2]}
