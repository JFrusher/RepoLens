"""Runs every analysis in `analysis.py` and draws the figures; writes results to JSON.

Expected inputs (all produced by earlier steps, see docs/analysis-results.md):
  <oof_dir>/fold*-preds.jsonl   cross-validated predictions on the matched corpus
  <heldout>, <era_a>, <era_c>    `repolens predict` output of the frozen model on other corpora
  <matched_root>/corpus.json    commit counts per repo; <matched_root>/hybrid/* are git clones
  <lolo_json>                   leave-one-language-out result from `cv.leave_group_out`
  <unmatched_features>          per-file features of the first, unmatched corpus (JSON list)
  <kinematics_json>             `repolens_eval kinematics` output for all four corpora
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import analysis as an
from . import analysis_figures as fig


def _ci(d: dict) -> tuple[float, float, float]:
    lo, hi = d["roc_auc_macro_ci95"]
    return d["roc_auc_macro"], lo, hi


def run(
    oof_dir: Path,
    heldout: Path,
    era_a: Path,
    era_c: Path,
    matched_root: Path,
    lolo_json: Path,
    unmatched_features: Path,
    kinematics_json: Path,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    oof = an.load_preds(*sorted(oof_dir.glob("fold*-preds.jsonl")))
    held = an.load_preds(heldout)
    by_name = {
        c["name"]: c["commits"] for c in json.loads((matched_root / "corpus.json").read_text())
    }
    commits = {r["repo"]: by_name[r["repo"].split("/")[-1]] for r in oof}

    res: dict = {}
    res["cv_file"] = an.summarize(oof)
    res["cv_repo"] = an.repo_level(oof)
    res["heldout_file"] = an.summarize(held)
    res["heldout_repo"] = an.repo_level(held)
    lolo = json.loads(lolo_json.read_text())["results"]
    res["lolo"] = lolo
    null = an.permutation_test(oof)
    res["permutation"] = {k: v for k, v in null.items() if k != "null_dist"}
    res["feature_effects"] = an.feature_effects(oof)
    res["ablation"] = an.ablation(oof)
    res["calibration_slices"] = an.calibration_slices(oof, commits)
    table = an.repo_table(oof)
    res["power"] = an.power_curve(table)

    # Era placebo: reference cohort first.
    reference = [r for r in held if r["label"] == "human"]
    cohorts = {
        "human 2014-18": an.load_preds(era_a),
        "human 2019-22 (held-out)": reference,
        "no trailers 2023-24": an.load_preds(era_c),
        "hybrid (held-out)": [r for r in held if r["label"] == "hybrid"],
        "AI (held-out)": [r for r in held if r["label"] == "ai_generated"],
    }
    res["era"] = an.era_comparison(
        {"human 2019-22 (held-out)": reference}
        | {k: v for k, v in cohorts.items() if v is not reference}
    )

    res["git_signals"] = an.git_signal_aucs(json.loads(kinematics_json.read_text()))
    res["origin"] = an.origin_test(oof, matched_root)

    # Trailer onset on real histories.
    hybrids = sorted((matched_root / "hybrid").iterdir())
    with ThreadPoolExecutor(6) as ex:
        found = dict(zip((h.name for h in hybrids), ex.map(an.trailer_onset, hybrids), strict=True))
    found = {k: v for k, v in found.items() if v}
    res["onset"] = an.onset_test(list(found.values())) | {"hybrid_repos": len(hybrids)}

    # Figures.
    fig.curves_and_reliability(oof, out_dir)
    unmatched = [
        {"repo": r[1], "label": r[0], "language": r[2], "features": r[3]}
        for r in json.loads(unmatched_features.read_text())
    ]
    unmatched_auc = {k: v["auc"] for k, v in an.feature_auc_ci(unmatched, draws=2).items()}
    # The first corpus predates the git inputs, so the comparison covers style features only.
    matched_auc = {k: v for k, v in an.feature_auc_ci(oof).items() if k in unmatched_auc}
    by_lang = {}
    for lang in fig.LANG_MARKER:
        sub = [r for r in oof if r["language"] == lang]
        by_lang[lang] = {
            k: v["auc"] for k, v in an.feature_auc_ci(sub, draws=2).items() if k in unmatched_auc
        }
    fig.forest(matched_auc, unmatched_auc, by_lang, out_dir)
    fig.embedding(oof, out_dir)
    fig.timelines(found, out_dir)
    fig.eras(
        {k: np.array([r["p_ai_generated"] for r in an.repo_table(v)]) for k, v in cohorts.items()},
        out_dir,
    )
    summary = {
        "cross-validation, files": _ci(res["cv_file"]),
        "cross-validation, repos": _ci(res["cv_repo"]),
        "held-out repos, files": _ci(res["heldout_file"]),
        "held-out repos, repos": _ci(res["heldout_repo"]),
    }
    fig.validation(summary, null, res["power"], out_dir)
    names, X, values = an.shap_values(oof)
    fig.drivers(res["ablation"], names, X, values, out_dir)
    fig.slices(res["calibration_slices"], out_dir)
    (out_dir / "analysis-results.json").write_text(json.dumps(res, indent=1, default=float))
    return res
