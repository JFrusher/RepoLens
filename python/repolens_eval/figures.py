"""Evidence figures: fixture and corpus metrics, human vs AI-glue style, drawn from CLI output.

Every number plotted comes from `repolens analyze --format json` or, for the clone matrix, from
zlib applied directly to function source. Nothing is hand-entered.
"""

from __future__ import annotations

import ast
import json
import subprocess
import tempfile
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .runner import binary  # noqa: E402

HUMAN, AI = "#0072B2", "#D55E00"  # Okabe-Ito blue / vermillion: distinguishable without hue
PARTS = ["logic", "boilerplate", "guard", "comment", "literal", "import"]
PART_COLORS = ["#222222", "#9a9a9a", "#D55E00", "#56B4E9", "#E69F00", "#009E73"]
NOTE = "Style evidence on fixtures and a synthetic corpus; it is not proof of provenance."

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)


def _analyze(path: Path) -> dict:
    out = subprocess.run(
        [binary(), "analyze", str(path), "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode:
        raise RuntimeError(f"analyze {path} failed: {out.stderr.strip()}")
    return json.loads(out.stdout)


def _save(fig: plt.Figure, out: Path, name: str, caption: str = "", note: str = NOTE) -> Path:
    fig.text(0.01, -0.02, f"{caption}\n{note}".strip(), fontsize=7, color="#555555", va="top")
    path = out / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def composition(fixtures: Path, out: Path) -> Path:
    """Where each file's tokens go. AI glue is comment- and guard-heavy; human code is logic."""
    rows = []
    for kind in ("human", "ai_glue"):
        for f in _analyze(fixtures / kind)["files"]:
            rows.append((kind, f["path"], f["composition"], f["probabilities"]["human"]))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ys = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for part, color in zip(PARTS, PART_COLORS, strict=True):
        w = np.array([r[2][part] for r in rows])
        ax.barh(ys, w, left=left, color=color, label=part, height=0.7, edgecolor="white")
        left += w
    ax.set_yticks(ys, [r[1] for r in rows])
    for y, r in zip(ys, rows, strict=True):
        ax.text(
            1.01,
            y,
            f"P(human) {r[3]:.2f}",
            va="center",
            fontsize=8,
            color=HUMAN if r[0] == "human" else AI,
        )
    ax.axhline(2.5, color="#555555", lw=0.8, ls=":")
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of tokens")
    ax.set_title("Where the tokens go: AI glue spends them on comments and guards")
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    return _save(fig, out, "1_composition")


FEATURES = [
    ("guard_to_logic", "guard : logic"),
    ("error_uniformity", "error-handling uniformity"),
    ("glue_prevalence", "glue-function share"),
    ("clone_fraction", "cloned-function share"),
    ("orphan_ratio", "orphan ratio"),
    ("nesting_variance", "nesting variance"),
    ("halstead_cv", "Halstead volume spread"),
    ("line_length_cv", "line-length spread"),
]


def feature_contrast(corpus: Path, out: Path) -> Path:
    """Per-file feature values over the synthetic corpus, one dot per file."""
    pts: dict[str, dict[str, list[float]]] = {"human": {}, "ai_generated": {}}
    for label in pts:
        for repo in sorted((corpus / label).iterdir()):
            for f in _analyze(repo)["files"]:
                for key, _ in FEATURES:
                    pts[label].setdefault(key, []).append(f["features"][key])
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5), sharey=True)
    for ax, (key, name) in zip(axes.flat, FEATURES, strict=True):
        for x, (label, color) in enumerate((("human", HUMAN), ("ai_generated", AI))):
            v = np.array(pts[label][key])
            ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=color, alpha=0.55, lw=0)
            ax.hlines(np.median(v), x - 0.3, x + 0.3, color="black", lw=1.6)
        ax.set_xticks([0, 1], ["human", "AI"])
        ax.set_title(name, fontsize=9)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(-0.03, 1.03)
    axes[0, 0].set_ylabel("feature value (0 to 1)")
    axes[1, 0].set_ylabel("feature value (0 to 1)")
    n = {k: len(v["guard_to_logic"]) for k, v in pts.items()}
    fig.suptitle(
        f"Eight features, one dot per file ({n['human']} human, {n['ai_generated']} AI; "
        "black bar = median)",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    caption = (
        "Separating: guard : logic, Halstead spread, orphan ratio (AI higher), "
        "nesting variance (AI lower).\n"
        "Not separating or inverted: cloned share (the synthetic human generator reuses four "
        "templates, so its files really are clones), glue share, line-length spread."
    )
    return _save(fig, out, "2_feature_contrast", caption)


def _functions(folder: Path) -> list[str]:
    funcs = []
    for p in sorted(folder.glob("*.py")):
        src = p.read_text()
        funcs += [
            ast.get_source_segment(src, n) or ""
            for n in ast.parse(src).body
            if isinstance(n, ast.FunctionDef)
        ]
    return funcs


def _ncd(a: str, b: str) -> float:
    ca, cb = (len(zlib.compress(s.encode(), 9)) for s in (a, b))
    cab = len(zlib.compress((a + b).encode(), 9))
    return (cab - min(ca, cb)) / max(ca, cb)


def clone_matrix(fixtures: Path, out: Path) -> Path:
    """Pairwise normalised compression distance between functions (dark = near duplicate)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6))
    image = None
    for ax, (kind, color) in zip(axes, (("human", HUMAN), ("ai_glue", AI)), strict=True):
        fns = _functions(fixtures / kind)
        m = np.array([[_ncd(a, b) for b in fns] for a in fns])
        off = m[~np.eye(len(fns), dtype=bool)]
        image = ax.imshow(m, vmin=0.2, vmax=1.0, cmap="viridis")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"{kind.replace('_', ' ')}: {len(fns)} functions, mean NCD {off.mean():.2f}",
            color=color,
        )
        ax.spines[:].set_visible(False)
    axes[1].set_xlabel(
        "functions in file order; the repeating 5-block pattern is the same five\n"
        "functions (validate, process, transform, ...) rewritten per entity"
    )
    fig.colorbar(image, ax=axes, shrink=0.8, label="NCD (0 = identical, 1 = unrelated)")
    fig.suptitle(
        "Do the functions in a codebase resemble each other?",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=10,
    )
    return _save(fig, out, "3_clone_matrix")


def style_shift(repo: Path, out: Path) -> Path:
    """Composition of one growing file at each commit, with the detected change point."""
    log = subprocess.run(
        ["git", "-C", str(repo), "log", "--reverse", "--format=%H"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    shifts = _analyze(repo)["style_shifts"]
    if not shifts:
        raise RuntimeError(f"no style shift detected in {repo}; nothing to plot")
    top = max(shifts, key=lambda s: s["magnitude"])
    series: dict[str, list[float]] = {p: [] for p in PARTS}
    with tempfile.TemporaryDirectory() as tmp:
        for sha in log:
            src = subprocess.run(
                ["git", "-C", str(repo), "show", f"{sha}:{top['path']}"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            (Path(tmp) / "f.py").write_text(src)
            comp = _analyze(Path(tmp))["files"][0]["composition"]
            for p in PARTS:
                series[p].append(comp[p])
    x = np.arange(1, len(log) + 1)
    cp = next(i for i, sha in enumerate(log, 1) if sha.startswith(top["commit"][:7]))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for p, color in zip(PARTS, PART_COLORS, strict=True):
        if p in ("logic", "guard", "comment"):
            ax.plot(x, series[p], color=color, lw=2, marker="o", ms=3.5, label=p)
    ax.axvline(cp - 0.5, color="black", lw=1, ls="--")
    ax.text(
        cp - 0.4,
        ax.get_ylim()[1] * 0.97,
        f"detected shift at {top['commit'][:7]}\nmagnitude {top['magnitude']:.1f}, "
        f"{top['dominant_change']}",
        va="top",
        fontsize=8,
    )
    ax.set_xticks(x)
    ax.set_xlabel("commit (one function appended per commit)")
    ax.set_ylabel("share of tokens in file")
    ax.legend(frameon=False, loc="center left")
    ax.set_title("One file over time: six human-style functions, then six glue-style ones")
    return _save(fig, out, "4_style_shift")


def build_all(fixtures: Path, corpus: Path, hybrid_repo: Path, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [
        composition(fixtures, out),
        feature_contrast(corpus, out),
        clone_matrix(fixtures, out),
        style_shift(hybrid_repo, out),
    ]
