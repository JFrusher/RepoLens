"""Signals from outside the code: development speed, commit rhythm, message style, repo makeup.

Everything here is read from `git log` and `git ls-files`; none of it looks at source text. AI
trailers are never used as a feature (they define the labels). Agent config files (CLAUDE.md,
AGENTS.md, ...) are reported separately because they are direct markers, not subtle signals.
"""

from __future__ import annotations

import math
import re
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from .corpus import TRAILER

AGENT_FILES = re.compile(
    r"(^|/)(CLAUDE\.md|AGENTS\.md|GEMINI\.md|\.cursorrules|\.cursor/|\.claude/|\.aider"
    r"|copilot-instructions\.md)",
    re.IGNORECASE,
)
CONVENTIONAL = re.compile(
    r"^(feat|fix|docs|chore|refactor|test|style|perf|build|ci)(\([^)]*\))?!?:"
)
EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿]")
SOURCE_EXT = (".py", ".js", ".mjs", ".ts", ".tsx", ".rs", ".go", ".java", ".c", ".h", ".cc", ".cpp")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout


def _entropy(counts: Counter, bins: int) -> float:
    n = sum(counts.values())
    return -sum(c / n * math.log(c / n) for c in counts.values()) / math.log(bins)


def repo_signals(repo: Path) -> dict[str, float]:
    """Outside-the-code signals for one repository (oldest commit first, all history)."""
    raw = _git(
        repo, "log", "--reverse", "--no-renames", "--numstat",
        "--format=%x01%ct%x02%ci%x02%ae%x02%s%x02%b%x03",
    )  # fmt: skip
    commits = []
    for block in re.split(r"\x01(?=\d+\x02)", raw)[1:]:  # messages may hold stray \x01
        head, _, stat = block.partition("\x03")
        ct, ci, email, subject, body = head.split("\x02", 4)
        added = files = 0
        for line in stat.strip().splitlines():
            a, _, _ = line.partition("\t")
            if a.isdigit():
                added += int(a)
                files += 1
        # the label is defined by trailers in the body, so they must not count as a body
        body = "\n".join(ln for ln in body.splitlines() if not TRAILER.search(ln)).strip()
        commits.append((int(ct), ci, email, subject, body, added, files))
    n = len(commits)
    if n < 2:
        raise ValueError(f"{repo}: needs at least 2 commits")
    t0 = commits[0][0]
    span = max(commits[-1][0] - t0, 1)
    added = np.array([c[5] for c in commits], float)
    total = max(added.sum(), 1.0)
    day_lines: Counter = Counter()
    for c in commits:
        day_lines[c[0] // 86400] += c[5]
    cum = np.cumsum(added) / total
    times = np.array([c[0] for c in commits], float)
    half_pos = float((times[int(np.searchsorted(cum, 0.5))] - t0) / span)
    hour_of = [int(c[1][11:13]) for c in commits]
    weekend = [datetime.strptime(c[1][:10], "%Y-%m-%d").weekday() >= 5 for c in commits]
    subj = [c[3] for c in commits]
    files_ls = _git(repo, "ls-files").splitlines()
    src = [f for f in files_ls if f.endswith(SOURCE_EXT)]
    authors = Counter(c[2] for c in commits)
    return {
        "commits_per_active_day": n / len(day_lines),
        "lines_per_active_day": total / len(day_lines),
        "max_day_line_share": max(day_lines.values()) / total,
        "first_day_line_share": day_lines[t0 // 86400] / total,
        "first_commit_line_share": added[0] / total,
        "half_lines_position": half_pos,
        "files_per_commit": float(np.mean([c[6] for c in commits])),
        "lines_per_commit_median": float(np.median(added)),
        "subject_len_mean": float(np.mean([len(s) for s in subj])),
        "body_share": float(np.mean([bool(c[4]) for c in commits])),
        "conventional_share": float(np.mean([bool(CONVENTIONAL.match(s)) for s in subj])),
        "emoji_subject_share": float(np.mean([bool(EMOJI.search(s)) for s in subj])),
        "capitalised_share": float(np.mean([s[:1].isupper() for s in subj])),
        "trailing_period_share": float(np.mean([s.endswith(".") for s in subj])),
        "night_share": float(np.mean([h >= 22 or h < 5 for h in hour_of])),
        "weekend_share": float(np.mean(weekend)),
        "hour_entropy": _entropy(Counter(hour_of), 24),
        "authors": float(len(authors)),
        "top_author_share": max(authors.values()) / n,
        "test_file_share": sum("test" in f.lower() for f in src) / max(len(src), 1),
        "markdown_share": sum(f.lower().endswith(".md") for f in files_ls) / max(len(files_ls), 1),
        "has_agent_file": float(any(AGENT_FILES.search(f) for f in files_ls)),
    }


def collect(cohort_roots: dict[str, Path]) -> list[dict]:
    """`repo_signals` for every clone under `<root>/<label>/<repo>`, with cohort and label."""
    rows = []
    for cohort, root in cohort_roots.items():
        for label_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            for repo in sorted(label_dir.iterdir()):
                if (repo / ".git").exists():
                    rows.append(
                        {"cohort": cohort, "label": label_dir.name, "repo": repo.name}
                        | repo_signals(repo)
                    )
    return rows
