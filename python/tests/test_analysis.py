import numpy as np

from repolens_eval.analysis import KINEMATIC_KEYS as _KEYS  # noqa: E402
from repolens_eval.analysis import (
    git_signal_aucs,
    onset_test,
    permutation_test,
    power_curve,
    repo_table,
)

FEATS = {"p_logic": 0.5}


def _rows(separable: bool, n_repos: int = 8, files: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_repos * 3):
        k = i % 3
        base = np.eye(3)[k] * 0.6 + 0.2 if separable else np.full(3, 1 / 3)
        for j in range(files):
            p = np.clip(base + rng.normal(0, 0.03, 3), 0.01, None)
            p /= p.sum()
            rows.append(
                {
                    "repo": f"r{i}",
                    "path": f"f{j}.py",
                    "label": ("human", "ai_generated", "hybrid")[k],
                    "language": "python",
                    "p_human": p[0],
                    "p_ai_generated": p[1],
                    "p_hybrid": p[2],
                    "features": FEATS,
                }
            )
    return rows


def test_permutation_rejects_for_separable_predictions():
    out = permutation_test(_rows(True), draws=200)
    assert out["observed"] > 0.95
    assert out["p_value"] < 0.05


def test_permutation_does_not_reject_uninformative_predictions():
    rows = _rows(False)
    rng = np.random.default_rng(1)
    for r in rows:  # noise unrelated to the label
        p = rng.dirichlet(np.ones(3))
        r["p_human"], r["p_ai_generated"], r["p_hybrid"] = p
    assert permutation_test(rows, draws=200)["p_value"] > 0.05


def test_repo_table_one_row_per_repo():
    assert len(repo_table(_rows(True, n_repos=4))) == 12


def test_power_is_high_when_separable():
    out = power_curve(repo_table(_rows(True, n_repos=10)), sizes=(5,), draws=100)
    assert out[5] > 0.9


def test_onset_test_detects_shifts_after_onset():
    results = [{"onset": 0.3, "shifts": [0.32, 0.35]} for _ in range(10)]
    out = onset_test(results, draws=500)
    assert out["observed_share"] == 1.0
    assert out["p_value"] < 0.01


def test_git_signal_aucs_flags_a_separating_signal():
    kin = []
    for cohort in ("matched", "heldout", "eraA", "eraC"):
        for i in range(5):
            human = {"cohort": cohort, "label": "human", "repo": f"h{i}"}
            ai = {"cohort": cohort, "label": "ai_generated", "repo": f"a{i}"}
            kin += [human | dict.fromkeys(_KEYS, i), ai | dict.fromkeys(_KEYS, i + 10)]
    out = git_signal_aucs(kin)["diff_size_median"]
    assert out["matched_ai_vs_human"] == 1.0
    assert out["eraA_vs_human_2019_22"] == 0.5
