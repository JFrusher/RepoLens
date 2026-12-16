import os

import numpy as np
import pytest

from repolens_eval import REGIMES
from repolens_eval.cv import cross_validate, leave_group_out
from repolens_eval.manifest import Row, assert_repo_disjoint, read_manifest
from repolens_eval.metrics import evaluate, expected_calibration_error
from repolens_eval.synthetic import generate


def test_ece_zero_when_confidence_matches_accuracy():
    probs = np.array([[1.0, 0, 0]] * 4)
    assert expected_calibration_error(np.zeros(4, dtype=int), probs) == 0.0


def test_ece_full_when_confidently_wrong():
    probs = np.array([[1.0, 0, 0]] * 4)
    assert expected_calibration_error(np.ones(4, dtype=int), probs) == pytest.approx(1.0)


def test_evaluate_perfect_scores():
    labels = list(REGIMES) * 2
    probs = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    out = evaluate(labels, probs)
    assert out["accuracy"] == 1.0
    assert all(v == 1.0 for v in out["roc_auc"].values())


def test_evaluate_rejects_absent_regime():
    with pytest.raises(ValueError, match="absent"):
        evaluate(["human", "human", "hybrid"], np.full((3, 3), 1 / 3))


def test_repo_leakage_is_rejected():
    a = Row("r1", "a.py", "human", "python", "human")
    with pytest.raises(ValueError):
        assert_repo_disjoint([a], [Row("r1", "b.py", "human", "python", "human")])


def test_synthetic_is_deterministic_and_covers_both_languages_per_class(tmp_path):
    a = generate(tmp_path / "a", repos_per_class=3, seed=7)
    b = generate(tmp_path / "b", repos_per_class=3, seed=7)
    assert [(r.repo, r.label, r.language) for r in a] == [(r.repo, r.label, r.language) for r in b]
    for label in REGIMES:
        assert {r.language for r in a if r.label == label} == {"python", "javascript"}


needs_bin = pytest.mark.skipif("REPOLENS_BIN" not in os.environ, reason="REPOLENS_BIN not set")


@needs_bin
def test_cv_and_ood_end_to_end(tmp_path):
    generate(tmp_path / "d", repos_per_class=9, seed=1)
    manifest = tmp_path / "d" / "manifest.csv"
    assert len(read_manifest(manifest)) > 0
    cv = cross_validate(manifest, tmp_path / "w", folds=3)
    assert cv["roc_auc_macro"] > 0.7
    ood = leave_group_out(manifest, "generator", tmp_path / "w")
    assert "human" not in ood["results"]
    assert all("error" not in v for v in ood["results"].values()), ood


def test_ncd_orders_near_duplicates_before_unrelated_text():
    from repolens_eval.figures import _ncd

    a = "def f(x):\n    return x + 1\n" * 4
    b = "def f(y):\n    return y + 1\n" * 4
    c = "import os, sys\nprint(sorted(os.environ), sys.argv, 'unrelated words here')\n"
    assert _ncd(a, b) < _ncd(a, c)


def test_feature_aucs_direction_and_minimum():
    from repolens_eval.univariate import feature_aucs

    rows = [("human", "python", {"f": 0.1}) for _ in range(20)]
    rows += [("ai_generated", "python", {"f": 0.9}) for _ in range(20)]
    assert feature_aucs(rows, None) == {"f": 1.0}
    with pytest.raises(ValueError, match="fewer than"):
        feature_aucs(rows[:25], None)
