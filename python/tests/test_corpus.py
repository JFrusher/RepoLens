import subprocess
from pathlib import Path

import pytest

from repolens_eval.corpus import check_repo


def make_repo(path: Path, messages: list[str], date: str) -> Path:
    path.mkdir()
    env = {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date, "PATH": "/usr/bin:/bin"}
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    for i, m in enumerate(messages):
        (path / "a.py").write_text(f"x = {i}\n")
        subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
        subprocess.run(
            ["git", "-C", str(path), *ident, "commit", "-q", "-m", m], check=True, env=env
        )
    return path


AI = "work\n\nCo-Authored-By: Claude <noreply@anthropic.com>"


def test_ai_repo_with_trailers_passes(tmp_path):
    r = make_repo(tmp_path / "r", [AI, AI, "plain"], "2025-01-01T00:00:00+0000")
    assert check_repo(r, "r", "ai_generated").ai_trailer_share == pytest.approx(2 / 3)


def test_ai_label_without_trailers_is_rejected(tmp_path):
    r = make_repo(tmp_path / "r", ["a", "b"], "2025-01-01T00:00:00+0000")
    with pytest.raises(ValueError, match="ai_generated"):
        check_repo(r, "r", "ai_generated")


def test_human_label_needs_pre_2023_history_and_no_trailers(tmp_path):
    ok = make_repo(tmp_path / "ok", ["a"], "2020-01-01T00:00:00+0000")
    assert check_repo(ok, "ok", "human").ai_trailer_share == 0
    late = make_repo(tmp_path / "late", ["a"], "2024-01-01T00:00:00+0000")
    with pytest.raises(ValueError, match="human"):
        check_repo(late, "late", "human")


def test_rev_column_pins_a_snapshot(tmp_path):
    from repolens_eval.corpus import build

    src = make_repo(tmp_path / "src", ["old", "new"], "2020-01-01T00:00:00+0000")
    first = subprocess.run(
        ["git", "-C", str(src), "rev-list", "--max-parents=0", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    csv_path = tmp_path / "r.csv"
    csv_path.write_text(f"url,label,name,rev\n{src},human,snap,{first}\n")
    (check,) = build(csv_path, tmp_path / "out")
    assert check.head == first
    assert check.commits == 1
