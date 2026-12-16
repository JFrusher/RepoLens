"""Statistical analyses over scored files: robustness, confounds, effect sizes, power.

Inputs are `repolens predict` JSONL files (one object per file with probabilities and the 16
features). Cross-validated inputs come from `cv.oof_predictions`, so every probability was produced
by a model that never saw that repository. All resampling is by repository, never by file.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from . import REGIMES
from .metrics import evaluate, expected_calibration_error, repo_bootstrap_ci
from .runner import binary

PROB_KEYS = ("p_human", "p_ai_generated", "p_hybrid")
FEATURE_GROUPS = {
    "composition": ["p_logic", "p_boilerplate", "p_guard", "p_comment", "p_literal", "p_import"],
    "error handling": ["guard_to_logic", "error_uniformity", "comment_alignment"],
    "style spread": ["naming_entropy", "line_length_cv", "nesting_variance", "halstead_cv"],
    "structure": ["clone_fraction", "orphan_ratio", "glue_prevalence"],
    "git history": ["repo_diff_size_median", "repo_large_commit_fraction"],
}
TRAILER = re.compile(
    r"co-authored-by:.*(claude|copilot|codex|cursor|gemini|aider)|generated with .*(claude|codex)",
    re.IGNORECASE,
)


def load_preds(*paths: str | Path) -> list[dict]:
    rows = []
    for p in paths:
        rows += [json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines()]
    return rows


def probs_of(rows: list[dict]) -> np.ndarray:
    return np.array([[r[k] for k in PROB_KEYS] for r in rows])


def by_repo(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        out[r["repo"]].append(r)
    return out


def repo_table(rows: list[dict]) -> list[dict]:
    """One row per repo: mean probabilities and mean features over its files."""
    table = []
    for repo, rs in by_repo(rows).items():
        feats = {k: float(np.mean([r["features"][k] for r in rs])) for k in rs[0]["features"]}
        p = probs_of(rs).mean(axis=0)
        table.append(
            {
                "repo": repo,
                "label": rs[0]["label"],
                "language": rs[0]["language"],
                "files": len(rs),
                **dict(zip(PROB_KEYS, p, strict=True)),
                "features": feats,
            }
        )
    return table


def summarize(rows: list[dict], seed: int = 0) -> dict:
    """Macro ROC-AUC etc., with repo-bootstrap CI."""
    labels = [r["label"] for r in rows]
    probs = probs_of(rows)
    out = evaluate(labels, probs)
    out.update(repo_bootstrap_ci([r["repo"] for r in rows], labels, probs, seed=seed))
    return out


def repo_level(rows: list[dict], seed: int = 0) -> dict:
    """Same metrics after averaging each repository's file probabilities into one score."""
    return summarize(repo_table(rows), seed)


def permutation_test(rows: list[dict], draws: int = 2000, seed: int = 0) -> dict:
    """Null distribution of file-level macro ROC-AUC when whole repos swap labels.

    Repo labels are shuffled (class counts preserved); the predictions are held fixed. A small
    p-value says the observed AUC is not reachable by chance given the repository clustering.
    """
    rng = np.random.default_rng(seed)
    repos = sorted({r["repo"] for r in rows})
    label_of = {r["repo"]: r["label"] for r in rows}
    labels = np.array([label_of[x] for x in repos])
    idx = {x: i for i, x in enumerate(repos)}
    file_repo = np.array([idx[r["repo"]] for r in rows])
    probs = probs_of(rows)

    def macro(repo_labels: np.ndarray) -> float:
        y = np.array([REGIMES.index(v) for v in repo_labels])[file_repo]
        return float(np.mean([roc_auc_score(y == i, probs[:, i]) for i in range(3)]))

    observed = macro(labels)
    null = np.array([macro(rng.permutation(labels)) for _ in range(draws)])
    return {
        "observed": observed,
        "null_mean": float(null.mean()),
        "null_p95": float(np.quantile(null, 0.95)),
        "p_value": float((1 + (null >= observed).sum()) / (draws + 1)),
        "draws": draws,
        "null_dist": null.tolist(),
    }


def feature_effects(rows: list[dict]) -> list[dict]:
    """Per-feature odds ratio (per 1 SD), AI vs human, with repo-clustered sandwich errors.

    Univariate on purpose: the six composition parts sum to one, so a joint model is singular.
    Benjamini-Hochberg adjusted p-values are across the features tested.
    """
    import statsmodels.api as sm

    sub = [r for r in rows if r["label"] in ("human", "ai_generated")]
    y = np.array([r["label"] == "ai_generated" for r in sub], dtype=float)
    groups = np.array([r["repo"] for r in sub])
    order = np.argsort(groups, kind="stable")  # GEE expects clusters contiguous
    out = []
    for name in sub[0]["features"]:
        x = np.array([r["features"][name] for r in sub])
        sd = x.std()
        if sd < 1e-12:
            continue
        z = (x - x.mean()) / sd
        fit = sm.GEE(
            y[order],
            sm.add_constant(z[order]),
            groups=groups[order],
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Independence(),  # label is constant within a repo
        ).fit()
        lo, hi = fit.conf_int()[1]
        out.append(
            {
                "feature": name,
                "odds_ratio": float(np.exp(fit.params[1])),
                "ci95": [float(np.exp(lo)), float(np.exp(hi))],
                "p": float(fit.pvalues[1]),
                "auc": float(roc_auc_score(y, x)),
            }
        )
    out.sort(key=lambda o: o["p"])
    m = len(out)
    adj = np.minimum.accumulate([o["p"] * m / (i + 1) for i, o in enumerate(out)][::-1])[::-1]
    for o, a in zip(out, adj, strict=True):
        o["p_bh"] = float(min(a, 1.0))
    return out


def feature_auc_ci(rows: list[dict], draws: int = 300, seed: int = 0) -> dict[str, dict]:
    """Per-feature human-vs-AI ROC-AUC with a repo-bootstrap interval."""
    sub = [r for r in rows if r["label"] in ("human", "ai_generated")]
    names = list(sub[0]["features"])
    y = np.array([r["label"] == "ai_generated" for r in sub])
    X = np.array([[r["features"][n] for n in names] for r in sub])
    repos = np.array([r["repo"] for r in sub])
    uniq = np.unique(repos)
    members = {u: np.flatnonzero(repos == u) for u in uniq}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(draws):
        idx = np.concatenate([members[u] for u in rng.choice(uniq, len(uniq))])
        if y[idx].all() or not y[idx].any():
            continue
        boots.append([roc_auc_score(y[idx], X[idx, j]) for j in range(len(names))])
    boots = np.array(boots)
    return {
        n: {
            "auc": float(roc_auc_score(y, X[:, j])),
            "ci95": [float(np.quantile(boots[:, j], q)) for q in (0.025, 0.975)],
        }
        for j, n in enumerate(names)
    }


def _grouped_cv_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0) -> float:
    P = np.zeros((len(y), 3))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        clf = HistGradientBoostingClassifier(max_iter=120, max_depth=3, random_state=seed)
        P[te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])
    return float(np.mean([roc_auc_score(y == i, P[:, i]) for i in range(3)]))


def ablation(rows: list[dict], seed: int = 0) -> dict:
    """Macro ROC-AUC of a boosted model without each feature group, and with only that group."""
    names = list(rows[0]["features"])
    X = np.array([[r["features"][n] for n in names] for r in rows])
    y = np.array([REGIMES.index(r["label"]) for r in rows])
    g = np.array([r["repo"] for r in rows])
    cols = {k: [names.index(n) for n in v] for k, v in FEATURE_GROUPS.items()}
    out = {"all": _grouped_cv_auc(X, y, g, seed), "drop": {}, "only": {}}
    for k, c in cols.items():
        keep = [j for j in range(len(names)) if j not in c]
        out["drop"][k] = _grouped_cv_auc(X[:, keep], y, g, seed)
        out["only"][k] = _grouped_cv_auc(X[:, c], y, g, seed)
    return out


def shap_values(rows: list[dict], sample: int = 1500, seed: int = 0):
    """SHAP values for a boosted human-vs-AI model: (feature names, feature matrix, values)."""
    import shap

    sub = [r for r in rows if r["label"] in ("human", "ai_generated")]
    names = list(sub[0]["features"])
    X = np.array([[r["features"][n] for n in names] for r in sub])
    y = np.array([r["label"] == "ai_generated" for r in sub])
    clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=seed).fit(X, y)
    pick = np.random.default_rng(seed).choice(len(sub), min(sample, len(sub)), replace=False)
    values = shap.TreeExplainer(clf).shap_values(X[pick])
    return names, X[pick], np.asarray(values)


def calibration_slices(rows: list[dict], commits: dict[str, int]) -> dict:
    """Top-label ECE, accuracy and mean confidence by language, repo size and history length."""
    size = {repo: len(rs) for repo, rs in by_repo(rows).items()}
    size_cuts = np.quantile(list(size.values()), [1 / 3, 2 / 3])
    commit_cuts = np.quantile(list(commits.values()), [1 / 3, 2 / 3])

    def tercile(v: float, cuts: np.ndarray) -> str:
        return "small" if v <= cuts[0] else "medium" if v <= cuts[1] else "large"

    slicers = {
        "language": lambda r: r["language"],
        "repo size (files)": lambda r: tercile(size[r["repo"]], size_cuts),
        "history (commits)": lambda r: tercile(commits[r["repo"]], commit_cuts),
    }
    out: dict[str, dict] = {}
    for name, key in slicers.items():
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            groups[key(r)].append(r)
        out[name] = {}
        for g, rs in sorted(groups.items()):
            p = probs_of(rs)
            y = np.array([REGIMES.index(r["label"]) for r in rs])
            out[name][g] = {
                "n_files": len(rs),
                "n_repos": len({r["repo"] for r in rs}),
                "ece": expected_calibration_error(y, p),
                "accuracy": float((p.argmax(1) == y).mean()),
                "mean_confidence": float(p.max(1).mean()),
            }
    return out


def power_curve(
    table: list[dict], sizes=(5, 8, 12, 20, 30, 45), draws: int = 400, seed: int = 0
) -> dict:
    """Chance that n repos per class show human-vs-AI separation at one-sided p<0.05.

    Subsamples repo-level scores (1 - p_human) from cross-validated predictions, so it reflects the
    effect the model has actually shown, not an assumed one.
    """
    rng = np.random.default_rng(seed)
    score = {c: np.array([1 - r["p_human"] for r in table if r["label"] == c]) for c in REGIMES}
    out = {}
    for n in sizes:
        if n > min(len(score["human"]), len(score["ai_generated"])):
            continue
        hits = 0
        for _ in range(draws):
            a = rng.choice(score["ai_generated"], n, replace=False)
            h = rng.choice(score["human"], n, replace=False)
            hits += stats.mannwhitneyu(a, h, alternative="greater").pvalue < 0.05
        out[n] = hits / draws
    return out


def era_comparison(cohorts: dict[str, list[dict]]) -> dict:
    """Repo-level P(AI) per cohort, and each cohort's AUC against the first (reference) cohort."""
    ref_name = next(iter(cohorts))
    ref = np.array([r["p_ai_generated"] for r in repo_table(cohorts[ref_name])])
    out = {}
    for name, rows in cohorts.items():
        v = np.array([r["p_ai_generated"] for r in repo_table(rows)])
        u = stats.mannwhitneyu(v, ref, alternative="two-sided")
        out[name] = {
            "repos": len(v),
            "mean_p_ai": float(v.mean()),
            "median_p_ai": float(np.median(v)),
            "auc_vs_reference": float(u.statistic / (len(v) * len(ref))),
            "p_vs_reference": float(u.pvalue),
        }
    return out


def trailer_onset(repo_dir: Path, max_commits: int = 300) -> dict | None:
    """First AI-trailer commit position vs detected style shifts, as fractions of the history.

    Uses the same window `analyze` sees (the latest `max_commits` first-parent commits). Returns
    None when the window holds no trailer commit or the analysis found no shifts.
    """
    log = subprocess.run(
        ["git", "-C", str(repo_dir), "log", "--first-parent", f"-{max_commits}"]
        + ["--format=%H%x01%B%x00"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\x00")
    commits = []
    for entry in reversed([e for e in log if e.strip()]):
        sha, _, msg = entry.strip().partition("\x01")
        commits.append((sha, bool(TRAILER.search(msg))))
    onset = next((i for i, (_, t) in enumerate(commits) if t), None)
    out = subprocess.run(
        [binary(), "analyze", str(repo_dir), "--format", "json"], capture_output=True, text=True
    )
    if onset is None or out.returncode:
        return None
    shifts = json.loads(out.stdout)["style_shifts"]
    pos = {sha: i for i, (sha, _) in enumerate(commits)}
    kept = [s for s in shifts if s["commit"] in pos]
    if not kept:
        return None
    n = len(commits)
    return {
        "commits": n,
        "onset": onset / n,
        "trailer_commits": [i / n for i, (_, t) in enumerate(commits) if t],
        "shifts": [pos[s["commit"]] / n for s in kept],
        "shift_magnitudes": [s["magnitude"] for s in kept],
    }


def onset_test(results: list[dict], window: float = 0.1, draws: int = 5000, seed: int = 0) -> dict:
    """Do shifts land within `window` (fraction of history) after the first AI trailer?

    Observed: share of shifts in [onset, onset + window], averaged over repos. Null: the same repos'
    shifts at uniformly random positions. One-sided.
    """
    rng = np.random.default_rng(seed)

    def hit(r: dict, shifts: np.ndarray) -> float:
        return float(np.mean((shifts >= r["onset"]) & (shifts <= r["onset"] + window)))

    observed = float(np.mean([hit(r, np.array(r["shifts"])) for r in results]))
    null = np.array(
        [
            np.mean([hit(r, rng.uniform(0, 1, len(r["shifts"]))) for r in results])
            for _ in range(draws)
        ]
    )
    return {
        "repos": len(results),
        "window": window,
        "observed_share": observed,
        "null_mean": float(null.mean()),
        "p_value": float((1 + (null >= observed).sum()) / (draws + 1)),
    }


def _git(repo_dir: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args], capture_output=True, text=True, check=True
    ).stdout


def added_files(repo_dir: Path) -> dict[str, tuple[int, bool]]:
    """Path -> (time, AI-trailer flag) of the commit that first added each file."""
    meta = {}
    for entry in _git(repo_dir, "log", "--format=%H%x01%ct%x01%B%x00").split("\x00"):
        if entry.strip():
            sha, ts, msg = entry.strip().split("\x01", 2)
            meta[sha] = (int(ts), bool(TRAILER.search(msg)))
    added: dict[str, tuple[int, bool]] = {}
    for block in _git(
        repo_dir, "log", "--no-renames", "--diff-filter=A", "--name-only", "--format=%x01%H"
    ).split("\x01")[1:]:
        sha, *paths = block.strip().split("\n")
        for p in filter(None, paths):
            if p not in added or meta[sha][0] < added[p][0]:
                added[p] = meta[sha]
    return added


def origin_test(rows: list[dict], repos_root: Path, min_files: int = 3) -> dict:
    """Era-controlled test inside hybrid repos: files first added in AI-trailer commits versus
    files added before the first trailer, from the same project and period. The control splits
    every human repo's files at the median add time (early vs late); it should show no gap.
    """
    table = by_repo(rows)

    def gap(repo: str, grouper) -> float | None:
        name = repo.split("/", 1)[1]
        added = added_files(repos_root / repo.split("/", 1)[0] / name)
        a, b = [], []
        for r in table[repo]:
            rel = r["path"].split(f"{name}/", 1)[-1]
            if rel in added and (g := grouper(added, rel)) is not None:
                (a if g else b).append(r["p_ai_generated"])
        return float(np.mean(a) - np.mean(b)) if min(len(a), len(b)) >= min_files else None

    def trailer_group(added, rel):
        first = min((t for t, ai in added.values() if ai), default=None)
        if first is None:
            return None
        t, ai = added[rel]
        return True if ai else (False if t < first else None)

    def late_group(added, rel):
        return added[rel][0] > float(np.median([t for t, _ in added.values()]))

    out = {}
    for name, label, grouper in (
        ("hybrid_trailer_vs_pre", "hybrid", trailer_group),
        ("human_late_vs_early", "human", late_group),
    ):
        d = np.array(
            [g for r in table if r.startswith(label + "/") and (g := gap(r, grouper)) is not None]
        )
        rng = np.random.default_rng(0)
        means = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        out[name] = {
            "repos": len(d),
            "mean_gap": float(d.mean()),
            "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
            "median_gap": float(np.median(d)),
            "share_positive": float((d > 0).mean()),
            "p_value": float(stats.wilcoxon(d, alternative="greater").pvalue),
        }
    return out


KINEMATIC_KEYS = (
    "commits",
    "span_days",
    "burstiness",
    "mean_gap_seconds",
    "diff_size_mean",
    "diff_size_median",
    "diff_size_p90",
    "large_commit_fraction",
    "revert_commits",
    "files_created",
    "rapid_patch_rate",
)


def kinematics(cohort_roots: dict[str, Path], max_commits: int = 300) -> list[dict]:
    """Git kinematics from `repolens analyze` for every clone under `<root>/<label>/<repo>`."""
    out = []
    for cohort, root in cohort_roots.items():
        for label_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            for repo in sorted(label_dir.iterdir()):
                run = subprocess.run(
                    [binary(), "analyze", str(repo), "--format", "json"]
                    + ["--max-commits", str(max_commits)],
                    capture_output=True,
                    text=True,
                )
                if run.returncode:
                    raise RuntimeError(f"analyze {repo} failed: {run.stderr.strip()}")
                out.append(
                    {"cohort": cohort, "label": label_dir.name, "repo": repo.name}
                    | json.loads(run.stdout)["git"]["kinematics"]
                )
    return out


def git_signal_aucs(
    kin: list[dict], keys: tuple[str, ...] = KINEMATIC_KEYS
) -> dict[str, dict[str, float]]:
    """Per kinematic: AI-vs-human AUC (matched, held-out) and human-cohort drift AUCs.

    A usable signal separates AI from human in both corpora yet sits near 0.5 in the drift columns
    (human 2014-18, and trailer-free 2023-24, each against held-out human 2019-22).
    """

    def vals(cohort: str, label: str, key: str) -> np.ndarray:
        return np.array([r[key] for r in kin if r["cohort"] == cohort and r["label"] == label])

    def auc(a: np.ndarray, b: np.ndarray) -> float:
        return float(roc_auc_score([1] * len(a) + [0] * len(b), np.r_[a, b]))

    out = {}
    for k in keys:
        ref = vals("heldout", "human", k)
        out[k] = {
            "matched_ai_vs_human": auc(
                vals("matched", "ai_generated", k), vals("matched", "human", k)
            ),
            "heldout_ai_vs_human": auc(vals("heldout", "ai_generated", k), ref),
            "eraA_vs_human_2019_22": auc(vals("eraA", "human", k), ref),
            "eraC_vs_human_2019_22": auc(vals("eraC", "human", k), ref),
        }
    return out


def blame_ai_share(repo_dir: Path, ai_shas: set[str], rel: str) -> tuple[int, float]:
    """(lines, share of the file's surviving lines introduced by AI-trailer commits)."""
    out = _git(repo_dir, "blame", "--porcelain", "--", rel)
    shas = re.findall(r"^([0-9a-f]{40}) \d+ \d+", out, re.MULTILINE)
    return len(shas), sum(s in ai_shas for s in shas) / max(len(shas), 1)


def file_ai_shares(
    rows: list[dict], repos_root: Path, labels=("hybrid", "ai_generated")
) -> list[dict]:
    """Per-file disclosed-AI line share via git blame, for files of repos with the given labels.

    This is the best ground truth the history gives, and it covers disclosed AI use only: a file
    with share 0 is "no disclosed AI", not "certainly human".
    """
    out = []
    for repo, rs in by_repo(rows).items():
        label, name = repo.split("/", 1)
        if label not in labels:
            continue
        rd = repos_root / label / name
        ai_shas = {
            sha
            for sha, msg in (
                e.split("\x01", 1)
                for e in _git(rd, "log", "--format=%H%x01%B%x00").split("\x00")
                if e.strip()
            )
            if TRAILER.search(msg)
        }
        for r in rs:
            rel = r["path"].split(f"{name}/", 1)[-1]
            n, share = blame_ai_share(rd, ai_shas, rel)
            out.append(
                {"repo": repo, "path": rel, "lines": n, "ai_share": share}
                | {k: r[k] for k in ("p_ai_generated", "p_human", "p_hybrid", "language")}
            )
    return out


def blame_test(files: list[dict], hi: float = 0.9, lo: float = 0.0, min_files: int = 3) -> dict:
    """Within-repo: files that are (almost) entirely AI-trailer lines vs files with none.

    Per repo, mean P(AI) of the two groups; one-sided Wilcoxon on the per-repo gaps, plus the
    pooled within-repo AUC (P(AI) is demeaned per repo first).
    """
    gaps, centred, y = [], [], []
    for repo in sorted({f["repo"] for f in files}):
        fs = [f for f in files if f["repo"] == repo]
        a = [f["p_ai_generated"] for f in fs if f["ai_share"] >= hi]
        b = [f["p_ai_generated"] for f in fs if f["ai_share"] <= lo]
        if min(len(a), len(b)) < min_files:
            continue
        gaps.append(np.mean(a) - np.mean(b))
        m = np.mean(a + b)
        centred += [v - m for v in a + b]
        y += [1] * len(a) + [0] * len(b)
    d = np.array(gaps)
    rng = np.random.default_rng(0)
    means = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    return {
        "repos": len(d),
        "files_ai": int(sum(y)),
        "files_none": int(len(y) - sum(y)),
        "mean_gap": float(d.mean()),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        "share_positive": float((d > 0).mean()),
        "p_value": float(stats.wilcoxon(d, alternative="greater").pvalue),
        "within_repo_auc": float(roc_auc_score(y, centred)),
    }


def outside_model(
    rows: list[dict], keys: tuple[str, ...], n_boot: int = 1000, seed: int = 0
) -> dict[str, float | list[float]]:
    """Logistic model on outside-the-code signals: fit on matched AI-vs-human, test on held-out.

    Signals are log1p-transformed and standardised on the training cohort. Reports held-out AUC
    with a repo-bootstrap CI, and the score's drift AUC for each human-only cohort against
    held-out human repos (0.5 means the score does not see the cohort as AI-like).
    """

    def xy(cohort: str, labels: tuple[str, ...]):
        sel = [r for r in rows if r["cohort"] == cohort and r["label"] in labels]
        x = np.log1p(np.array([[r[k] for k in keys] for r in sel]))
        return x, np.array([r["label"] == "ai_generated" for r in sel], int)

    xtr, ytr = xy("matched", ("human", "ai_generated"))
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-9
    clf = LogisticRegression(C=0.3, max_iter=1000).fit((xtr - mu) / sd, ytr)

    def score(x):
        return clf.decision_function((x - mu) / sd)

    xte, yte = xy("heldout", ("human", "ai_generated"))
    s = score(xte)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(s), len(s))
        if 0 < yte[i].sum() < len(i):
            boots.append(roc_auc_score(yte[i], s[i]))
    out: dict = {
        "heldout_auc": float(roc_auc_score(yte, s)),
        "heldout_auc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    }
    ref = s[yte == 0]
    for cohort in ("eraA", "eraC", "agh"):
        x, _ = xy(cohort, ("human",))
        c = score(x)
        out[f"drift_{cohort}"] = float(roc_auc_score([1] * len(c) + [0] * len(ref), np.r_[c, ref]))
    return out
