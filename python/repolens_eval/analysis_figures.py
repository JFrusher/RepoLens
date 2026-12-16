"""Figures for the statistical analyses (see `analysis.py`). Same palette and caption rules as
`figures.py`: Okabe-Ito colours, titles that state the finding, a footer that says what the
figure cannot show."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from . import REGIMES  # noqa: E402
from .analysis import probs_of, repo_table  # noqa: E402
from .figures import AI, HUMAN  # noqa: E402
from .figures import _save as _save_with_note  # noqa: E402

NOTE = "Style evidence on a trailer-labelled corpus; AI labels cover disclosed use only."


def _save(fig, out, name, caption=""):
    return _save_with_note(fig, out, name, caption, NOTE)


HYBRID = "#009E73"
CLASS_COLOR = {"human": HUMAN, "hybrid": HYBRID, "ai_generated": AI}
LANG_MARKER = {"python": "o", "typescript": "s", "javascript": "^", "go": "D", "rust": "P"}


def _boot_curves(rows, kind, draws=150, seed=0):
    """Per-class ROC or PR curve on a fixed grid, with a repo-bootstrap 95% band."""
    rng = np.random.default_rng(seed)
    y = np.array([REGIMES.index(r["label"]) for r in rows])
    p = probs_of(rows)
    repos = np.array([r["repo"] for r in rows])
    uniq = np.unique(repos)
    members = {u: np.flatnonzero(repos == u) for u in uniq}
    grid = np.linspace(0, 1, 101)

    def curve(idx, c):
        if kind == "roc":
            fpr, tpr, _ = roc_curve(y[idx] == c, p[idx, c])
            return np.interp(grid, fpr, tpr)
        prec, rec, _ = precision_recall_curve(y[idx] == c, p[idx, c])
        return np.interp(grid, rec[::-1], prec[::-1])

    out = {}
    everyone = np.arange(len(y))
    for c, name in enumerate(REGIMES):
        boots = []
        for _ in range(draws):
            idx = np.concatenate([members[u] for u in rng.choice(uniq, len(uniq))])
            boots.append(curve(idx, c))
        boots = np.array(boots)
        out[name] = (curve(everyone, c), np.quantile(boots, 0.025, 0), np.quantile(boots, 0.975, 0))
    return grid, out


def curves_and_reliability(rows: list[dict], out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, kind in zip(axes[:2], ("roc", "pr"), strict=True):
        grid, curves = _boot_curves(rows, kind)
        for name, (mid, lo, hi) in curves.items():
            ax.plot(grid, mid, color=CLASS_COLOR[name], lw=2, label=name.replace("_", " "))
            ax.fill_between(grid, lo, hi, color=CLASS_COLOR[name], alpha=0.18, lw=0)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color="#888888", lw=1, ls=":")
            ax.set(xlabel="false positive rate", ylabel="true positive rate")
            ax.set_title("ROC, one class against the rest")
        else:
            base = {n: np.mean([r["label"] == n for r in rows]) for n in REGIMES}
            ax.axhline(base["human"], color="#888888", lw=1, ls=":")
            ax.set(xlabel="recall", ylabel="precision", ylim=(0, 1.02))
            ax.set_title("Precision-recall (dotted: chance)")
        ax.legend(frameon=False)
    ax = axes[2]
    p = probs_of(rows)
    y = np.array([REGIMES.index(r["label"]) for r in rows])
    conf, hit = p.max(1), p.argmax(1) == y
    edges = np.linspace(conf.min(), conf.max(), 9)
    mid, acc, n = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf >= lo) & (conf <= hi)
        if m.sum() >= 20:
            mid.append(conf[m].mean())
            acc.append(hit[m].mean())
            n.append(m.sum())
    ax.plot([0, 1], [0, 1], color="#888888", lw=1, ls=":")
    ax.scatter(mid, acc, s=np.sqrt(n) * 2, color="#222222")
    ax.plot(mid, acc, color="#222222", lw=1)
    ax.set(xlim=(0.25, 0.8), ylim=(0.25, 0.8), xlabel="stated confidence", ylabel="actual accuracy")
    ax.set_title("Reliability (dot size = files)")
    fig.suptitle(
        "Cross-validated curves: bands are 95% intervals from resampling repositories",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    return _save(fig, out, "5_curves_reliability")


def forest(matched: dict, unmatched: dict, by_language: dict, out: Path) -> Path:
    """Per-feature human-vs-AI AUC: matched corpus with interval, unmatched corpus, per language."""
    names = sorted(matched, key=lambda n: matched[n]["auc"])
    fig, ax = plt.subplots(figsize=(8, 6))
    ys = np.arange(len(names))
    for lang, vals in by_language.items():
        ax.scatter(
            [vals[n] for n in names],
            ys,
            s=14,
            marker=LANG_MARKER[lang],
            color="#bbbbbb",
            zorder=1,
            label=lang,
        )
    ax.errorbar(
        [matched[n]["auc"] for n in names],
        ys,
        xerr=[
            [matched[n]["auc"] - matched[n]["ci95"][0] for n in names],
            [matched[n]["ci95"][1] - matched[n]["auc"] for n in names],
        ],
        fmt="o",
        color=AI,
        ms=6,
        lw=1.5,
        zorder=3,
        label="matched corpus (95% CI)",
    )
    ax.scatter(
        [unmatched[n] for n in names],
        ys,
        marker="D",
        facecolor="white",
        edgecolor=HUMAN,
        s=34,
        zorder=4,
        label="first, unmatched corpus",
    )
    ax.axvline(0.5, color="#555555", lw=1, ls=":")
    ax.set_yticks(ys, names)
    ax.set_xlabel("ROC-AUC, human vs AI-generated (above 0.5: higher in AI repos)")
    ax.set_title("Same features, two corpora: matching flips the comment signal")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    return _save(fig, out, "6_feature_forest")


def embedding(rows: list[dict], out: Path) -> Path:
    t = repo_table(rows)
    names = list(t[0]["features"])
    X = np.array([[r["features"][n] for n in names] for r in t])
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    pca = PCA(2).fit(X)
    Z = pca.transform(X)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for label in ("human", "hybrid", "ai_generated"):
        for lang, mk in LANG_MARKER.items():
            m = np.array([r["label"] == label and r["language"] == lang for r in t])
            if m.any():
                ax.scatter(
                    Z[m, 0],
                    Z[m, 1],
                    marker=mk,
                    s=42,
                    color=CLASS_COLOR[label],
                    alpha=0.75,
                    lw=0,
                    label=f"{label.replace('_', ' ')}" if lang == "python" else None,
                )
    ev = pca.explained_variance_ratio_
    ax.set(xlabel=f"PC1 ({ev[0]:.0%} of variance)", ylabel=f"PC2 ({ev[1]:.0%})")
    ax.set_title("One dot per repository: the classes overlap heavily")
    h1 = ax.legend(frameon=False, loc="upper left")
    ax.add_artist(h1)
    ax.legend(
        [plt.Line2D([], [], marker=m, ls="", color="#555555") for m in LANG_MARKER.values()],
        list(LANG_MARKER),
        frameon=False,
        loc="upper right",
        title="language",
        fontsize=8,
    )
    return _save(
        fig, out, "7_repo_map", "PCA of per-repo mean features (16 features, standardised)."
    )


def timelines(results: dict[str, dict], out: Path, limit: int = 10) -> Path:
    """Where AI-trailer commits and detected style shifts sit in each hybrid repo's history."""
    names = sorted(results, key=lambda n: -results[n]["commits"])[:limit]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 1.6))
    for i, n in enumerate(names):
        r = results[n]
        y = len(names) - i
        ax.hlines(y, 0, 1, color="#dddddd", lw=1)
        ax.vlines(r["trailer_commits"], y - 0.22, y + 0.22, color=AI, lw=1.2, alpha=0.8)
        ax.scatter(
            r["shifts"],
            [y] * len(r["shifts"]),
            marker="v",
            color="black",
            s=[25 + 25 * m for m in r["shift_magnitudes"]],
            zorder=3,
        )
        ax.axvline(
            r["onset"],
            ymin=(y - 0.45) / (len(names) + 1),
            ymax=(y + 0.45) / (len(names) + 1),
            color=AI,
            lw=2,
            ls="--",
        )
    ax.set_yticks(range(len(names), 0, -1), [n.split("__")[-1][:26] for n in names])
    ax.set(xlim=(0, 1), xlabel="position in history (oldest to newest)")
    ax.set_title("Hybrid repos: AI-trailer commits (orange) and detected style shifts (black)")
    return _save(
        fig,
        out,
        "8_trailer_timelines",
        "Triangle size = shift magnitude; dashed line = first AI trailer. Latest 300 commits.",
    )


def eras(cohorts: dict[str, np.ndarray], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    rng = np.random.default_rng(0)
    colors = [HUMAN, HUMAN, "#999999", HYBRID, AI]
    for i, v in enumerate(cohorts.values()):
        ax.scatter(
            i + rng.uniform(-0.2, 0.2, len(v)),
            v,
            s=22,
            color=colors[i % len(colors)],
            alpha=0.7,
            lw=0,
        )
        ax.hlines(np.median(v), i - 0.3, i + 0.3, color="black", lw=2)
    ax.set_xticks(range(len(cohorts)), [n.replace(" | ", "\n") for n in cohorts], fontsize=8)
    ax.set_ylabel("repo-level P(AI)")
    ax.set_title("Does time alone move the score? Human-era and later repos, no AI trailers")
    return _save(
        fig,
        out,
        "9_era_placebo",
        "2023-24 'trailer-free' repos may contain undisclosed AI code, so this bounds "
        "drift from above only.",
    )


def validation(summary: dict, null: dict, power: dict, out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    ax = axes[0]
    labels, vals = list(summary), list(summary.values())
    ys = np.arange(len(labels))[::-1]
    ax.errorbar(
        [v[0] for v in vals],
        ys,
        xerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
        fmt="o",
        color="#222222",
        capsize=3,
    )
    ax.axvline(0.5, color="#555555", ls=":", lw=1)
    ax.set_yticks(ys, labels, fontsize=8)
    ax.set(xlabel="macro ROC-AUC (95% repo-bootstrap interval)", xlim=(0.4, 1.0))
    ax.set_title("Same model, four tests")
    ax = axes[1]
    ax.hist(null["null_dist"], bins=40, color="#bbbbbb")
    ax.axvline(null["observed"], color=AI, lw=2)
    ax.text(
        null["observed"],
        ax.get_ylim()[1] * 0.9,
        f" observed {null['observed']:.2f}\n p = {null['p_value']:.4f}",
        color=AI,
        fontsize=8,
        va="top",
    )
    ax.set(xlabel="macro ROC-AUC with repo labels shuffled", ylabel="shuffles")
    ax.set_title("Permutation null")
    ax = axes[2]
    ns = sorted(power)
    ax.plot(ns, [power[n] for n in ns], "o-", color="#222222")
    ax.axhline(0.8, color="#555555", ls=":", lw=1)
    ax.set(
        xlabel="repositories per class", ylabel="chance of detecting human vs AI", ylim=(0, 1.02)
    )
    ax.set_title("Power at the effect size observed")
    fig.tight_layout()
    return _save(fig, out, "10_validation")


def drivers(ablation: dict, names, X, values, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    groups = list(ablation["drop"])
    ys = np.arange(len(groups))
    ax.barh(
        ys + 0.18, [ablation["only"][g] for g in groups], 0.34, color=AI, label="only this group"
    )
    ax.barh(
        ys - 0.18,
        [ablation["drop"][g] for g in groups],
        0.34,
        color=HUMAN,
        label="all but this group",
    )
    ax.axvline(ablation["all"], color="black", lw=1.2, ls="--")
    ax.axvline(0.5, color="#555555", lw=1, ls=":")
    ax.set_yticks(ys, groups)
    ax.set(
        xlim=(0.45, ablation["all"] + 0.05), xlabel="macro ROC-AUC, boosted model, repo-grouped CV"
    )
    ax.set_title(f"Feature groups (dashed: all features, {ablation['all']:.2f})")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    plt.sca(axes[1])
    import shap

    shap.summary_plot(values, X, feature_names=names, show=False, plot_size=None, max_display=16)
    axes[1].set_title("SHAP: what pushes a file toward AI (right) or human (left)")
    fig.tight_layout()
    return _save(fig, out, "11_drivers")


def slices(sl: dict, out: Path) -> Path:
    fig, axes = plt.subplots(1, len(sl), figsize=(12, 3.8), sharey=True)
    for ax, (name, groups) in zip(axes, sl.items(), strict=True):
        keys = list(groups)
        xs = np.arange(len(keys))
        ax.bar(
            xs - 0.2,
            [groups[k]["mean_confidence"] for k in keys],
            0.4,
            color="#bbbbbb",
            label="stated confidence",
        )
        ax.bar(
            xs + 0.2, [groups[k]["accuracy"] for k in keys], 0.4, color="#222222", label="accuracy"
        )
        ax.set_xticks(
            xs,
            [f"{k}\nn={groups[k]['n_repos']}" for k in keys],
            fontsize=7,
            rotation=45,
            ha="right",
        )
        ax.set_title(name, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("three-way (chance 0.33)")
    fig.suptitle(
        "Where is the model over- or under-confident?",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    return _save(fig, out, "12_calibration_slices")


def outside(aucs: dict[str, dict[str, float]], out: Path) -> Path:
    """Per outside-the-code signal: held-out AI-vs-human AUC against human-cohort drift AUCs."""
    keys = sorted(aucs, key=lambda k: abs(aucs[k]["heldout_ai_vs_human"] - 0.5))
    ys = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.axvline(0.5, color="#999999", lw=1)
    ax.hlines(ys, 0.5, [aucs[k]["heldout_ai_vs_human"] for k in keys], color=AI, lw=2, alpha=0.5)
    ax.scatter(
        [aucs[k]["heldout_ai_vs_human"] for k in keys], ys, color=AI, s=40, zorder=3,
        label="AI vs human, held-out",
    )  # fmt: skip
    drifts = (
        ("eraA_vs_human_2019_22", "s", "human 2014-18"),
        ("eraC_vs_human_2019_22", "^", "human 2023-24, no trailer"),
    )
    for col, mark, name in drifts:
        xs = [aucs[k][col] for k in keys]
        ax.scatter(xs, ys, marker=mark, color=HUMAN, s=22, zorder=3, label=f"drift: {name}")
    ax.set_yticks(ys, [k.replace("_", " ") for k in keys], fontsize=8)
    ax.set_xlabel("ROC-AUC (0.5 = no information)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Signals from outside the code", loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return _save(fig, out, "13_outside_signals")
