import subprocess

import numpy as np

from repolens_eval.analysis import outside_model
from repolens_eval.outside import repo_signals


def _commit(repo, name, msg):
    (repo / name).write_text(name)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", msg], check=True)


def test_trailer_alone_does_not_count_as_a_body(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for k in ("user.name=a", "user.email=a@b.c"):
        subprocess.run(["git", "-C", str(tmp_path), "config", *k.split("=")], check=True)
    _commit(tmp_path, "a.py", "fix: one\n\nCo-Authored-By: Claude <noreply@anthropic.com>")
    _commit(tmp_path, "b.py", "two\n\nreal explanation")
    s = repo_signals(tmp_path)
    assert s["body_share"] == 0.5
    assert s["conventional_share"] == 0.5


def test_outside_model_separates_a_planted_signal():
    rng = np.random.default_rng(0)

    def rows(cohort, label, shift, n=30):
        return [
            {
                "cohort": cohort,
                "label": label,
                "repo": f"{cohort}{label}{i}",
                "x": rng.normal(shift),
            }
            for i in range(n)
        ]

    data = (
        rows("matched", "human", 0)
        + rows("matched", "ai_generated", 3)
        + rows("heldout", "human", 0)
        + rows("heldout", "ai_generated", 3)
        + rows("eraA", "human", 0)
        + rows("eraC", "human", 0)
        + rows("agh", "human", 0)
    )
    for r in data:
        r["x"] = abs(r["x"])
    m = outside_model(data, ("x",), n_boot=50)
    assert m["heldout_auc"] > 0.9
    assert abs(m["drift_eraA"] - 0.5) < 0.2
