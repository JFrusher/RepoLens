"""Builds a labelled corpus of real repositories, with labels checked against git history.

Input CSV columns: `url,label,name[,rev]`; label is `human`, `hybrid` or `ai_generated`, and rev
pins a snapshot commit. Each repo is cloned in full, then its commit trailers decide whether the label is believable:

- `ai_generated`: at least MIN_AI_SHARE of commits carry an AI co-author or "generated with"
  trailer.
- `hybrid`: between MIN_HYBRID_SHARE and MIN_AI_SHARE of commits carry one, over at least
  MIN_HYBRID_COMMITS commits (mixed human and AI authorship, as disclosed).
- `human`: no commit carries one, and the newest commit predates PRE_AI_CUTOFF.

A repo that fails its check raises; nothing is relabelled or skipped silently.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from .manifest import ingest_directory

MIN_AI_SHARE = 0.5
MIN_HYBRID_SHARE = 0.02
MIN_HYBRID_COMMITS = 30
PRE_AI_CUTOFF = 1669766400  # 2022-11-30 UTC, the month ChatGPT launched
TRAILER = re.compile(
    r"co-authored-by:.*(claude|copilot|codex|cursor|gemini|aider)|generated with .*(claude|codex)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RepoCheck:
    name: str
    label: str
    commits: int
    ai_trailer_share: float
    newest_commit: int
    head: str


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed in {repo}: {out.stderr.strip()}")
    return out.stdout


def check_repo(
    repo: Path, name: str, label: str, pre_ai_cutoff: int | None = PRE_AI_CUTOFF
) -> RepoCheck:
    """Counts AI trailers over all commits and enforces the label's rule."""
    messages = _git(repo, "log", "--format=%B%x00").split("\x00")
    messages = [m for m in messages if m.strip()]
    if not messages:
        raise ValueError(f"{name}: repository has no commits")
    share = sum(bool(TRAILER.search(m)) for m in messages) / len(messages)
    newest = int(_git(repo, "log", "-1", "--format=%ct").strip())
    if label == "ai_generated" and share < MIN_AI_SHARE:
        raise ValueError(
            f"{name}: labelled ai_generated but only {share:.0%} of commits have trailers"
        )
    if label == "hybrid" and not (
        MIN_HYBRID_SHARE <= share < MIN_AI_SHARE and len(messages) >= MIN_HYBRID_COMMITS
    ):
        raise ValueError(
            f"{name}: labelled hybrid but trailer share is {share:.0%} over {len(messages)} commits"
        )
    if label == "human" and (share > 0 or (pre_ai_cutoff is not None and newest >= pre_ai_cutoff)):
        raise ValueError(
            f"{name}: labelled human but has AI trailers ({share:.0%}) or post-2022 commits"
        )
    return RepoCheck(
        name, label, len(messages), share, newest, _git(repo, "rev-parse", "HEAD").strip()
    )


def build(
    repos_csv: str | Path, out: str | Path, pre_ai_cutoff: int | None = PRE_AI_CUTOFF
) -> list[RepoCheck]:
    out = Path(out)
    with open(repos_csv, newline="", encoding="utf-8") as f:
        specs = list(csv.DictReader(f))
    if not specs:
        raise ValueError(f"{repos_csv} lists no repositories")
    checks = []
    for s in specs:
        if s["label"] not in {"human", "hybrid", "ai_generated"}:
            raise ValueError(
                f"{s['name']}: label must be human, hybrid or ai_generated, got {s['label']!r}"
            )
        dest = out / s["label"] / s["name"]
        if dest.exists():
            raise FileExistsError(f"{dest} already exists; remove it or choose another --out")
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", s["url"], str(dest)], check=True)
        if s.get("rev"):  # snapshot an active repo at a pinned commit, history intact
            _git(dest, "checkout", "--quiet", s["rev"])
        checks.append(check_repo(dest, s["name"], s["label"], pre_ai_cutoff))
    (out / "corpus.json").write_text(json.dumps([asdict(c) for c in checks], indent=2))
    ingest_directory(out, out / "manifest.csv")
    return checks
