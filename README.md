<div align="center">

# RepoLens

**A forensic codebase analyzer.** Decompose any repository into structure, composition, topology and
git history, estimate whether it reads as human-written, AI-generated or hybrid, and say how sure it is.

[![CI](https://github.com/JFrusher/RepoLens/actions/workflows/ci.yml/badge.svg)](https://github.com/JFrusher/RepoLens/actions/workflows/ci.yml)
![Rust](https://img.shields.io/badge/core-Rust-b7410e)
![Python](https://img.shields.io/badge/eval-Python-3776ab)
![No LLM at runtime](https://img.shields.io/badge/runtime-no%20LLM-444)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

</div>

<p align="center">
  <img src="docs/figures/analysis/10_validation.png" alt="Held-out validation, permutation null and power" width="100%">
</p>

RepoLens is deterministic: tree-sitter parsing, `git2` history and a small calibrated classifier,
with no model calls. It reports a probability per file and per repository, finds near-duplicate
functions and orphan code, flags style change points in a file's history, and ships as a CLI, a
SARIF/HTML reporter and a GitHub Action. A Python package re-runs every claim on a labelled corpus.

## The result, stated plainly

| Test | Macro ROC-AUC (95% repo-bootstrap CI) |
|---|---|
| Cross-validation, per file (177 repos) | **0.71** (0.65 to 0.76) |
| Cross-validation, per repo | 0.74 (0.69 to 0.79) |
| Frozen held-out set, per file (84 repos) | **0.79** (0.73 to 0.84) |
| Frozen held-out set, per repo | 0.76 (0.69 to 0.83) |
| Permutation null (labels shuffled) | 0.50, observed p = 0.0005 |

- **Modest, real, and mostly project-level.** 78% of the variance in a file's score is between
  repositories. A within-repo test (files added by AI-trailer commits against earlier files) found
  no difference, so RepoLens tells you what *kind of project* a file lives in better than who wrote it.
- **Era did not move the score.** Human repos from 2014-18, 2019-22 and trailer-free 2023-24 all
  sit at mean P(AI) 0.16 to 0.19, AUC about 0.50 against each other.
- **Per-function scores are chance-level** (AUC 0.53, CI 0.44 to 0.66) and are marked experimental.
- **Labels are disclosed AI use only** (commit trailers). The numbers measure a style, not provenance.

<p align="center">
  <img src="docs/figures/analysis/9_era_placebo.png" alt="Repo-level P(AI) by cohort" width="80%">
</p>

> **Read this first.** Output is a statistical signal about *style*, not proof of authorship.
> The first model failed its first real test (chance-level AUC on an unmatched corpus). Use
> `--model models/matched-v2.json` and treat the result as modest evidence. Full detail:
> [analysis results](docs/analysis-results.md), [matched corpus](docs/matched-corpus-results.md),
> [first real corpus](docs/real-corpus-results.md).

## What the evidence looks like

<table>
<tr>
<td width="50%"><img src="docs/figures/1_composition.png" alt="Token composition of human and AI-glue fixtures"><br><sub><b>Where the tokens go.</b> Hand-written fixtures spend 0-4% of tokens on comments and guards; the AI-glue fixtures spend about 30% and 18%. Fixtures, not real code.</sub></td>
<td width="50%"><img src="docs/figures/3_clone_matrix.png" alt="Pairwise compression distance between functions"><br><sub><b>Rewritten, not reused.</b> The AI fixture repeats the same five functions per entity (mean NCD 0.57 against 0.74).</sub></td>
</tr>
<tr>
<td><img src="docs/figures/4_style_shift.png" alt="Style shift through a file history"><br><sub><b>Change points.</b> Guard and comment share step up at the first glue-style commit, which is the commit PELT reports.</sub></td>
<td><img src="docs/figures/analysis/5_curves_reliability.png" alt="ROC, precision-recall and reliability curves"><br><sub><b>Calibration.</b> ROC, PR and reliability on held-out repositories (ECE 0.054).</sub></td>
</tr>
</table>

### Signals from outside the code

Development speed and commit habits correlate with AI use more strongly than the code does
(held-out AUC 0.94 for speed, 0.89 for repo makeup, 0.58 for time-of-day rhythm). Message style
scores 0.999, but that is the same commits that carry the label, so read it as a label-adjacent
signal, not a detector. It is an analysis result and is **not** part of the shipped model.

<p align="center">
  <img src="docs/figures/analysis/13_outside_signals.png" alt="Outside-the-code signals" width="70%">
</p>

More figures: [feature forest](docs/figures/analysis/6_feature_forest.png),
[repo map](docs/figures/analysis/7_repo_map.png),
[trailer timelines](docs/figures/analysis/8_trailer_timelines.png),
[drivers](docs/figures/analysis/11_drivers.png),
[calibration slices](docs/figures/analysis/12_calibration_slices.png).

## Quick start

```bash
cargo build --release
target/release/repolens analyze path/to/repo                     # markdown report
target/release/repolens analyze path/to/repo --format json --out report.json
target/release/repolens analyze path/to/repo --model model.json  # trained model
target/release/repolens diff path/to/repo --base main            # style/structure drift vs HEAD
scripts/demo.sh /tmp/repolens-demo                               # histories + CV, end to end
```

| command | purpose |
|---|---|
| `analyze <path> [--model] [--format json\|markdown\|table\|sarif\|html] [--out] [--max-commits]` | full report; needs git history (two classifier inputs come from it) |
| `train --manifest m.csv --out-model model.json` | fit archetypes + classifier from a labelled manifest |
| `predict --manifest m.csv --model model.json --out p.jsonl` | per-file probabilities (used by the eval package) |
| `diff <path> [--base HEAD~1] [--model] [--format] [--out]` | files whose style or structure moved between a base revision and HEAD |

Errors print as `error: ...` and exit 1. There are no silent fallbacks: a missing model file,
a manifest with a missing regime, or an unparsable path is an error.

## Layout

```
crates/core-parser  tree-sitter parsing (Python, JS, TS/TSX, Rust, Go, Java, C, C++) -> per-file counts + per-function metrics
crates/features     file features, redundancy/clones, topology, git kinematics, naming entropy
crates/stats        simplex maths, SBP-ILR, NMF, softmax + temperature scaling, PELT, model JSON
crates/cli          `repolens` binary (library crate name `repolens`): pipeline, report, manifest, diff
python/repolens_eval  evaluation: ingest, synthetic corpus, grouped CV, OOD tests, metrics, figures
docs/figures/       evidence figures (PNG)
fixtures/           human / AI-glue / hybrid source fixtures
scripts/            make_histories.sh (synthetic git histories), demo.sh
```

**Python bridge.** I chose a JSON/CSV bridge over pyo3: the CLI is the single implementation, and
`python/repolens_eval` drives it through `train` / `predict` / `analyze --format json`. There is
one code path, no ABI matrix, and numpy/scipy/sklearn are used only for evaluation.

## What is measured

**1. Composition (a 6-part simplex).** Every leaf token is assigned to one of
`[logic, boilerplate, guard, comment, literal, import]`. Comments weigh their word count,
literals weigh 1, punctuation is boilerplate. A *guard* is an assertion, a handler clause
(`except`/`catch`/`finally`), or an `if` with no `else` whose only statement is an early exit.
Derived: guard-to-logic ratio, error-handling uniformity `p·(1−H₂(p))` (rewards *consistently
wrapping* functions, not merely consistent ones), comment-vs-cognitive-complexity alignment
(Spearman ρ and rank-tercile mutual information), ABC metrics, and glue-orchestrator prevalence
(≥3 calls, at most one non-guard condition, little arithmetic, assignments ≤ calls).

**2. Redundancy.** NCD (zlib, best level) and Jaccard similarity of identifier- and literal-blind
AST-subtree shingles, found through an inverted index (posting cap 64) over cross-file,
same-language functions of ≥5 lines / ≥20 nodes (Jaccard ≥ 0.6, NCD ≤ 0.6), merged by union-find
into consolidation clusters with file and line. Also: identifier naming-template entropy
(normalised by a 4-bit cap), and line-length / nesting / Halstead-volume variation.

**3. Topology.** A name-resolved call graph and a path-suffix-resolved import graph: fan-in/out,
call depth (iterative DFS), zero-in-degree **orphan** ratio (unexported, non-exempt functions
with no callers), and the spectrum of the normalised Laplacian `L = I − D^{-1/2} A D^{-1/2}` of
the file graph (capped at 1200 nodes; truncation is flagged in the report).

**4. Git kinematics.** First-parent history, per-file composition trajectories, Goh–Barabási
burstiness `B = (σ−μ)/(σ+μ)` of inter-commit gaps, diff-size quantiles, and add-then-patch churn
(a file touched again within 3 commits).

The 18-feature vector used by the classifier (all in [0,1]): the six parts, `guard_to_logic`
(`x/(1+x)`), error uniformity, comment alignment (`(ρ+1)/2`), glue prevalence, naming entropy,
line-length CV, nesting variance, Halstead CV, clone fraction, orphan ratio, and two repo-level
git signals shared by every file of a repo: median diff size (`x/(1+x)` of median/20 changed
lines) and the fraction of large commits. These two were chosen because they separated classes on
held-out repos *and* did not drift across human-only cohorts from different eras
([docs/analysis-results.md](docs/analysis-results.md)). Span, commit count and commit gaps were
rejected: they mostly measure repository age. `analyze` therefore errors on a directory with no
git history.

<details>
<summary><b>Mathematical notes</b> (SBP-ILR, NMF archetypes, calibration, PELT, risk)</summary>


- **Closure and zeros.** `closure(x) = x/Σx`. Zeros are removed by multiplicative replacement
  with `δ = 0.65/total` clamped to `[1e-6, 1e-2]`: zeros become `δ`, non-zeros are shrunk by
  `1 − Σδ` so the composition still sums to one and ratios between non-zero parts are preserved
  (property-tested: positivity, sum-to-one, ratio preservation).
- **SBP-ILR.** Coordinates come from a sequential binary partition. For a split of parts into
  groups `R` (size r) and `S` (size s): `z = √(rs/(r+s)) · ln(g(x_R)/g(x_S))`. The partition is
  `(logic,guard | rest)`, `(logic | guard)`, `(boilerplate,import | comment,literal)`,
  `(boilerplate | import)`, `(comment | literal)`. The basis Ψ is validated at construction
  (`ΨΨᵀ = I`), and tests check orthonormality, the ILR round trip, and isometry with the
  Aitchison distance.
- **NMF archetypes.** Lee–Seung multiplicative updates on the (non-negative) feature matrix,
  monotone loss (tested). Archetypes are anchored on the prior `H`; per-file weights come from
  convex (simplex-constrained) inference. Four archetypes: hand-crafted domain logic, standard
  boilerplate, LLM-synthesised glue, agentic patchwork.
- **Classifier.** Multinomial softmax on the archetype weights and the normalised features, class-balanced, L2-regularised, then
  **temperature scaling** fit on held-out calibration repositories (within each regime, every 4th
  repo by sorted name starting at the second; each regime needs ≥2 repos so both splits have it,
  else training errors).
- **Change points (PELT).** Per-file ILR trajectories; cost is the multivariate normal mean-shift
  cost with a robust (MAD) noise scale floored at 0.1; penalty `2·d·ln n`; minimum segment 2;
  trajectories need ≥6 versions. Reported with commit SHA, magnitude (Euclidean in ILR), and the
  dominant CLR part.
- **Risk.** `risk = (1−p_human) × (1 − (1−c)(1−h)(1−s))` with `c = cog/(cog+15)`,
  `h = churn/(churn+10)`, `s = min(1, sinks/2)`; high ≥ 0.5, medium ≥ 0.25.

</details>

## Evaluation

```bash
export REPOLENS_BIN=$PWD/target/release/repolens PYTHONPATH=python
python3 -m repolens_eval synth  --out data --repos-per-class 12
python3 -m repolens_eval cv     --manifest data/manifest.csv --workdir work
python3 -m repolens_eval ood    --manifest data/manifest.csv --workdir work --by language
python3 -m repolens_eval ood    --manifest data/manifest.csv --workdir work --by generator
python3 -m repolens_eval ingest --root my_corpus --out my_manifest.csv   # my_corpus/<label>/<repo>/**
```

Splits are always **by repository** (StratifiedGroupKFold), and a leak check raises if a repo
appears on both sides. Metrics: one-vs-rest ROC-AUC and PR-AUC per regime and macro, top-label
ECE, accuracy, Brier, and a repository-level bootstrap CI.

Synthetic corpus, 12 repos/class, 4 folds: macro ROC-AUC ≈ 0.93–0.95 (95% CI ≈ 0.87–0.98), hybrid
is the weakest class (ROC-AUC ≈ 0.86), ECE ≈ 0.09. **These repos are generated by templates that
the prior was tuned against, so this is a plumbing test, not a performance claim.** OOD runs
(hold out one language, or one synthetic "generator" dialect with a disjoint human subset in the
test side) show ECE rising to 0.1–0.3: calibration does not transfer across distributions.

Figures 1-4 regenerate with `python3 -m repolens_eval figures --fixtures fixtures --corpus <synth dir>
--hybrid-repo <make_histories.sh output>/hybrid --out docs/figures` (`scripts/demo.sh` builds the
inputs); figures 5-13 come from `python3 -m repolens_eval stats` and `outside`-signal rows via
`analysis_figures.outside`. These figures show the metrics move in the stated direction on code
written to be typical of each style, not that real AI code looks like this.

Manifest format: CSV or JSONL with `repo, path, label, language, generator`. Ingestion layout is
`<root>/<human|ai_generated|hybrid>/<repo>/**` with an optional `generator.txt` per repo.

## Building a real labelled corpus

```bash
python3 -m repolens_eval corpus --repos repos.csv --out corpus   # repos.csv: url,label,name
```

Labels are checked against history, and a failed check raises: an `ai_generated` repo needs at
least half its commits to carry an AI co-author or "generated with" trailer; a `human` repo needs
no such trailer and a newest commit before 2022-12. This labels only *disclosed* AI authorship,
so a model trained on it learns agentic-style disclosed code, not AI use in general. Hybrid repos
are those with 2-50% trailer share. The repo list used so far is `corpus/repos.csv`; results are
in [docs/real-corpus-results.md](docs/real-corpus-results.md).

## Outputs and CI

- `analyze --format html` writes one self-contained page (no scripts, no network).
- `analyze --format sarif` writes SARIF 2.1.0 for code scanning. Severity never exceeds `warning`.
- `analyze --format json` includes `functions`: every function of at least 8 lines, scored
  by re-parsing it as a standalone file. **Experimental**: on held-out repositories function scores
  separate AI from human no better than chance (see [docs/analysis-results.md](docs/analysis-results.md)).
- `action.yml` is a composite GitHub Action: it builds the CLI, uploads SARIF to code scanning and
  keeps one pull-request comment up to date with `repolens diff`.

```yaml
permissions: { contents: read, pull-requests: write, security-events: write }
steps:
  - uses: actions/checkout@v4
    with: { fetch-depth: 0 }
  - uses: jfrusher/repolens@main
    with: { model: models/matched-v2.json }
```

## Limitations and false-positive caveats

- **The prior failed its first real test** (chance-level AUC on an unmatched corpus). Use
  `--model models/matched-v2.json`, and even then treat 0.71 AUC as modest evidence about a file.
  Its probabilities are less well calibrated than the style-only model's (ECE 0.054 vs 0.017).
- **Formulaic human code** (generated stubs, strict house style, framework boilerplate, teaching
  code) looks like AI glue. **Heavily edited AI code** looks human. Both are expected.
- **Small samples.** Naming entropy and the rank-based alignment statistics are biased low/noisy
  for files with few functions; tiny repos should be read as "insufficient evidence".
- **Call and import resolution is name-based.** No type information, no rename tracking across
  commits; ambiguous names (>8 candidates) are dropped.
- **Orphans** ignore dynamic dispatch, reflection, decorators/registries and callers outside the
  analysed tree. Treat them as review candidates, never as safe deletions.
- **Language coverage.** `.h` is parsed as C. Files in other languages are not analysed.
- **Style shifts are per file** and need ≥6 versions. A file that simply grows can show a small
  secondary shift (the `make_histories.sh` hybrid history shows one at magnitude 0.93 next to the
  real one at 3.02). Magnitude, not mere presence, is the signal. Squash-merged or rebased history
  hides real transitions.
- **Authorship regimes are about style, not provenance.** A formatter, a linter autofix or a
  codemod will move the composition just like a model would.
- **The Laplacian spectrum is truncated** at 1200 file nodes; the report flags it.

## Development

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
ruff format --check python && ruff check python
REPOLENS_BIN=$PWD/target/release/repolens python3 -m pytest
```

Property tests (proptest) cover multiplicative replacement, ILR round trip/isometry, basis
orthonormality, PELT ordering and NMF monotonicity.

## License

MIT.
