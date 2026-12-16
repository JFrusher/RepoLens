"""Thin wrapper around the `repolens` binary used by cross-validation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np


def binary() -> str:
    exe = os.environ.get("REPOLENS_BIN") or shutil.which("repolens")
    if not exe:
        raise FileNotFoundError("set REPOLENS_BIN to the repolens binary (cargo build --release)")
    return exe


def run(*args: str | Path) -> str:
    p = subprocess.run([binary(), *map(str, args)], capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"repolens {' '.join(map(str, args))} failed:\n{p.stderr.strip()}")
    return p.stdout


def read_predictions(path: str | Path) -> tuple[list[dict], np.ndarray]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    probs = np.array([[r["p_human"], r["p_ai_generated"], r["p_hybrid"]] for r in rows])
    return rows, probs
