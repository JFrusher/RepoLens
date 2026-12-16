"""Labeled-dataset manifests (the CSV schema read by `repolens train` / `repolens predict`)."""

from __future__ import annotations

import csv
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

from . import REGIMES

LANGUAGES = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
}


SKIPPED_DIRS = {".git", "node_modules", "vendor", "target", "dist", "build"}


@dataclass(frozen=True)
class Row:
    repo: str
    path: str  # relative to the manifest's directory, or absolute
    label: str
    language: str = ""
    generator: str = ""

    def __post_init__(self) -> None:
        if self.label not in REGIMES:
            raise ValueError(f"label must be one of {REGIMES}, got {self.label!r}")


def read_manifest(path: str | Path) -> list[Row]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [
            Row(**{k: (v or "") for k, v in r.items() if k in {x.name for x in fields(Row)}})
            for r in csv.DictReader(f)
        ]
    if not rows:
        raise ValueError(f"manifest {path} has no rows")
    return rows


def write_manifest(rows: Iterable[Row], path: str | Path, *, relative_to_manifest: bool) -> None:
    """Writes `rows`; with `relative_to_manifest`, paths become relative to `path`'s directory."""
    path = Path(path)
    base = path.parent.resolve()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([x.name for x in fields(Row)])
        for r in rows:
            p = os.path.relpath(r.path, base) if relative_to_manifest else r.path
            w.writerow([r.repo, p, r.label, r.language, r.generator])


def absolutize(rows: Sequence[Row], manifest: str | Path) -> list[Row]:
    base = Path(manifest).resolve().parent
    return [
        Row(r.repo, str((base / r.path).resolve()), r.label, r.language, r.generator) for r in rows
    ]


def assert_repo_disjoint(train: Iterable[Row], test: Iterable[Row]) -> None:
    """Raises if any repository appears on both sides of a split (leakage)."""
    shared = {r.repo for r in train} & {r.repo for r in test}
    if shared:
        raise ValueError(f"repositories leak across the split: {sorted(shared)[:5]}")


def _has_utf8_text(f: Path) -> bool:
    """True for a UTF-8 file with non-whitespace content (the Rust side rejects other encodings)."""
    try:
        return bool(f.read_text(encoding="utf-8").strip())
    except UnicodeDecodeError:
        return False


def ingest_directory(root: str | Path, out: str | Path) -> list[Row]:
    """Builds a manifest from `root/<label>/<repo>/**/<source files>`.

    An optional `generator.txt` inside a repo directory names the tool that produced it.
    """
    root = Path(root)
    real_root = root.resolve()  # a file reached through a symlink resolves elsewhere: skip it
    rows: list[Row] = []
    for label in REGIMES:
        for repo_dir in sorted(p for p in (root / label).glob("*") if p.is_dir()):
            gen_file = repo_dir / "generator.txt"
            generator = gen_file.read_text(encoding="utf-8").strip() if gen_file.exists() else ""
            for f in sorted(repo_dir.rglob("*")):
                lang = LANGUAGES.get(f.suffix)
                if (
                    f.is_file()
                    and f.resolve() == real_root / f.relative_to(root)
                    and lang
                    and _has_utf8_text(f)
                    and not SKIPPED_DIRS.intersection(f.parts)
                ):
                    rows.append(Row(f"{label}/{repo_dir.name}", str(f), label, lang, generator))
    if not rows:
        raise ValueError(f"no source files found under {root}/{{{','.join(REGIMES)}}}/<repo>/")
    write_manifest(rows, out, relative_to_manifest=True)
    return rows
