# Statistical analysis of the matched corpus

Reproduce: `python -m repolens_eval stats ...` (see `python/repolens_eval/run_analysis.py`);
kinematics come from `python -m repolens_eval kinematics`. Install extras with
`pip install -e python[stats]`. Raw numbers: `docs/figures/analysis/analysis-results.json`.

Corpus: 177 matched repos (59 per class), plus a frozen held-out set of 84 repos (28 per class,
disjoint, scored by the frozen `models/matched-v2.json`). Labels come from commit trailers, so
"AI" means *disclosed* AI use. Human repos pre-date 2022-11-30; AI repos are 2025+. **Era is
confounded with label.** The era placebo and the within-repo test below probe that, and the
within-repo test is the more worrying result.

The model has 18 inputs: 16 style features plus two repo-level git signals (median diff size,
large-commit fraction). Numbers below are for this model; the earlier style-only model scored 0.638
file-level CV and 0.618 held-out (`docs/matched-corpus-results.md`).

## Does it beat chance, and does it hold out?

| Test | Macro ROC-AUC (95% repo-bootstrap) | Human / AI / hybrid | Accuracy |
|---|---|---|---|
| CV, files | 0.707 (0.647–0.755) | 0.859 / 0.708 / 0.554 | 0.507 |
| CV, repos (mean of file probs) | 0.743 (0.694–0.789) | 0.873 / 0.723 / 0.631 | 0.554 |
| Held-out, files | 0.786 (0.726–0.841) | 0.886 / 0.772 / 0.701 | 0.571 |
| Held-out, repos | 0.764 (0.694–0.828) | 0.849 / 0.772 / 0.670 | 0.548 |

Held-out is at least as good as CV, so CV is not optimistic. Repo-label permutation (2000
shuffles): null mean 0.501, 95th percentile 0.558, observed 0.707, p = 0.0005 (figure 10).

**Calibration got worse with the git inputs.** File-level ECE rose from 0.017 (style only) to
0.054 in CV, and per-language ECE for the large languages is now 0.05–0.15 (figure 12). Treat the
probabilities as ranking scores more than as calibrated frequencies.

## Which inputs carry it

GEE (binomial, independence working correlation, repo-clustered robust SEs), odds ratio per SD,
AI vs human, Benjamini–Hochberg adjusted:

| Input | OR | p (BH) |
|---|---|---|
| repo_diff_size_median | 11.8 | 2e-7 |
| repo_large_commit_fraction | 9.9 | 1e-3 |
| guard_to_logic | 1.92 | 3e-5 |
| halstead_cv | 1.78 | 2e-7 |
| naming_entropy | 1.77 | 2e-6 |
| p_guard | 1.70 | 2e-4 |
| p_comment | 1.58 | 0.02 |
| nesting_variance | 1.47 | 6e-4 |
| glue_prevalence | 1.40 | 2e-4 |
| comment_alignment | 1.17 | 0.02 |
| orphan_ratio | 0.79 | 0.04 |
| clone_fraction | 0.77 | 8e-3 |
| p_logic | 0.63 | 5e-5 |

Not significant: p_import, error_uniformity, line_length_cv, p_boilerplate, p_literal. The two git
odds ratios are huge because they are constant within a repo; the cluster-robust SEs account for
that, but they are effectively repo-level contrasts.

Ablation with a boosted model (macro AUC 0.661 with everything): composition alone 0.667, git
history alone 0.640, structure 0.604, error handling 0.621, style spread 0.585. Dropping the git
group *raises* the boosted model to 0.693: trees can memorise repos through repo-constant inputs.
The regularised logistic classifier does not have that problem (figure 11).

## Git signals: how they were chosen

Per-repo kinematics, AUC of AI vs human, and drift AUC of human cohorts from other eras against
held-out human 2019–22:

| Signal | AI vs human (matched) | AI vs human (held-out) | human 2014–18 | trailer-free 2023–24 |
|---|---|---|---|---|
| diff_size_median | 0.84 | 0.86 | 0.53 | 0.52 |
| large_commit_fraction | 0.83 | 0.79 | 0.38 | 0.52 |
| diff_size_p90 | 0.77 | 0.75 | 0.44 | 0.54 |
| span_days | 0.10 | 0.15 | 0.41 | 0.30 |
| mean_gap_seconds | 0.12 | 0.19 | 0.34 | 0.34 |
| commits | 0.41 | 0.37 | 0.56 | 0.50 |

The first two separate classes in both corpora and do not drift across human eras, so they were
used. Span, gaps and commit count separate classes but also drift (repo age), so they were rejected.
In a repo-level logistic check, style features alone scored 0.780 on held-out repos and style plus
the two git signals 0.830; the paired gain was +0.049 (bootstrap CI 0.014–0.089).

## Era placebo

Repo-level mean P(AI): human 2019–22 0.185 (reference), human 2014–18 0.162 (AUC vs reference
0.50), trailer-free 2023–24 0.178 (0.50, p 0.99). Held-out hybrid 0.348 and AI 0.439 separate
(AUC 0.78 and 0.87). No measurable score drift across human cohorts. The 2023–24 cohort may contain
undisclosed AI, so this bounds drift from above only.

## Within-repo test: the unfavourable result

Era is held fixed by comparing files inside one hybrid repo: files first added in AI-trailer
commits versus files added before the first trailer (18 repos with at least 3 files each side).
Mean gap in P(AI): **−0.004, 95% CI −0.022 to +0.013** (p = 0.62). The control (late vs early files
in human repos, 50 repos) is also null (−0.004, CI −0.016 to +0.007).

For the style-only model the human-to-AI gap in mean file P(AI) was 0.074, so a file-level
difference of that size is excluded. The current model's class gap is larger (0.18 vs 0.43), but
that includes the repo-constant git inputs, which this test cannot probe.

### Why it is null (investigated)

Four checks on the cross-validated predictions (ad-hoc scripts, not committed):

1. **Style is a project fingerprint.** 78% of the variance in file-level P(AI) lies *between*
   repos (η² = 0.78); within a single class it is still 0.77 (human), 0.66 (hybrid), 0.58 (AI). A
   within-repo contrast starts with little to work with.
2. **The "before" files already look AI.** In hybrid repos, files added before the first trailer
   score 0.388, files added by trailer commits 0.376, later non-trailer files 0.392, against 0.183
   for human repos. The whole project scores alike.
3. **No gap even where AI use is certain.** In the AI-generated repos (≥50% trailers),
   trailer-added files score 0.418 and other files 0.435 (58 and 34 repos with ≥3 files).
4. **No dose-response.** Repo P(AI) is uncorrelated with trailer share within hybrid repos
   (Spearman 0.11, p = 0.42) and within AI repos (−0.10, p = 0.44).

What this supports: the score separates AI-era projects from pre-2022 projects, but it does not
track per-file provenance or how much AI was used. Trailer share measures *disclosure*, so it may
simply be a poor intensity proxy; and the AI-era projects may be AI-assisted throughout.

### Retest with human-written agent-tooling repos

The open question was domain: half of the AI-era repos are agent tooling, none of the human ones.
So `corpus/repos_agent_human.csv` adds 69 human repos from the same domain (chatbots, assistants,
NLP/LLM and RL-agent libraries, bot frameworks), each pinned to its last commit before 2022-11-30
(`rev` column; history kept, no trailers, labels verified by `check_repo`). 8 generated C header
tables were dropped. Scored with style features only (repo-level logistic model fit on the matched
corpus, out-of-fold for matched repos), so the git inputs cannot carry the result:

| Contrast | AUC |
|---|---|
| human agent tooling vs other human (held-out 2019–22): does domain matter? | 0.59 |
| AI-era agent tooling (n=95) vs human agent tooling (n=69) | **0.915** |
| AI-era agent tooling vs non-tooling human | 0.897 |
| same, Python only (28 vs 51) | 0.900 |
| same, JavaScript only (30 vs 12) | 0.947 |

Domain-matched human repos score human-like (full model P(AI) 0.140 vs 0.185 for other human, 0.393
for AI-era held-out), and the human/AI-era separation does not shrink when domain is held fixed.
**Project domain is not the explanation.**

Left standing: AI-era projects are AI-assisted *throughout*, including files committed before the
first trailer and commits without trailers. That fits all four checks above and the within-repo null,
but it is not directly tested: it needs ground truth on which files were AI-written, which
trailers do not give. The snapshot human repos are older and mostly Python (51 of 69), and domain
was matched by repo-name keywords only.

## Git timeline

Of 59 hybrid repos, 49 had a trailer inside the 300-commit window and style shifts. Share of
detected shifts landing within 10% of history after the first trailer: 0.150 vs 0.099 under random
placement, p = 0.0036. Significant but weak.

## Per-function attribution

Every function of at least 8 lines in the held-out repos (51k functions; the 31k from human and
AI repos were used for the test) was scored by re-parsing it standalone with the frozen
style-only model. AI-vs-human AUC is **0.534 (repo-bootstrap CI 0.44–0.66)**, falling from 0.55 for
8–14 line functions to 0.52 for 30+ lines. That is indistinguishable from chance, so the feature
is shipped as experimental and the report says so. Not re-run with the v2 model; functions inherit
their file's git inputs, which are constant within a repo and so add no function-level signal.

## Power and leave-one-language-out

At the observed effect, human-vs-AI is detected with probability 0.73 at 5 repos per class, 0.93 at
8, 0.998 at 12. Leave-one-language-out macro AUC on the held-out language: go 0.739, javascript
0.680, python 0.755, rust 0.613, typescript 0.713, tsx 0.882. Java (4 repos), c and cpp are too
small or lack a regime.

## Caveats

- Era is confounded with label. The placebo is clean; the within-repo test is a null.
- Trailers capture disclosed AI use only; undisclosed AI in "human" repos would shrink the effect.
- The git signals may reflect workflow (large dumps, squash merges) rather than authorship.
- Hybrid is the weakest class. Calibration worsened when the git inputs were added.
- Features and git signals were chosen while looking at the matched corpus. The held-out set is the
  clean check, and it is small (84 repos).
- Style evidence, not proof of provenance. Do not use it to accuse an individual.

Figures: `docs/figures/analysis/5..12_*.png`.

## Labelling which files the AI wrote (blame)

`file_ai_shares` runs `git blame` on every file of the hybrid and AI repos and counts the share of
surviving lines introduced by a trailer commit. The result is too thin to use as ground truth:
only 16 of 5,869 hybrid files and 15 of 5,927 AI files have share ≥ 0.9, from 2 repos each, and
almost every file (99%) has share 0. Trailers mark the commits where an agent was disclosed, but
the lines survive under later human or undisclosed commits, or the history was squashed. The
`blame_test` on those 2 repos per class is not interpretable (hybrid gap −0.012, AI gap +0.049,
within-repo AUC 0.48 and 0.59, n = 2). Share 0 means "no disclosed AI", never "certainly human".
No label file is shipped.

## Signals from outside the code

`python/repolens_eval/outside.py` reads 22 signals per repo from `git log --numstat` and
`git ls-files` (speed, message style, commit rhythm, repo makeup). Trailer lines are stripped from
commit bodies first, because the labels are defined by them (the unstripped `body_share` scored
AUC 1.00 on held-out, a pure label leak). 390 repos: matched, held-out, eraA, eraC, agh.

Univariate AUC, AI vs human (matched / held-out), with drift AUC of each human-only cohort against
held-out human 2019-22 (eraA 2014-18, eraC 2023-24 trailer-free):

| Signal | matched | held-out | eraA | eraC |
|---|---|---|---|---|
| subject_len_mean | 0.96 | 0.98 | 0.53 | 0.37 |
| body_share | 0.88 | 0.97 | 0.56 | 0.47 |
| commits_per_active_day | 0.86 | 0.85 | 0.53 | 0.52 |
| markdown_share | 0.89 | 0.84 | 0.36 | 0.46 |
| conventional_share | 0.85 | 0.83 | 0.42 | 0.56 |
| lines_per_commit_median | 0.88 | 0.81 | 0.54 | 0.48 |
| test_file_share | 0.73 | 0.75 | 0.44 | 0.44 |
| lines_per_active_day | 0.77 | 0.68 | 0.37 | 0.48 |
| authors | 0.21 | 0.32 | 0.49 | 0.42 |
| night_share, hour_entropy, weekend_share | 0.4-0.6 | 0.35-0.68 | 0.4-0.5 | 0.4-0.5 |

Held-out AUC of a logistic model fit on matched (repo-bootstrap CI), with drift AUC of its score
on human-only cohorts (0.5 = not AI-like):

| Feature set | held-out AUC | eraA | eraC | agh |
|---|---|---|---|---|
| all 21 | 0.977 (0.927-1.000) | 0.44 | 0.46 | 0.21 |
| message style (6) | 0.999 (0.992-1.000) | 0.49 | 0.44 | 0.69 |
| speed (8) | 0.936 (0.865-0.983) | 0.46 | 0.47 | 0.27 |
| makeup (4) | 0.892 (0.800-0.962) | 0.47 | 0.53 | 0.15 |
| rhythm (3) | 0.579 (0.420-0.721) | 0.43 | 0.49 | 0.23 |

What this says, and does not:
- Yes, there is strong correlation with AI outside the code. Speed and message style separate AI
  repos far better than the code-style model does (repo-level held-out 0.76), and 2023-24
  trailer-free human repos are not scored AI-like, so it is not just "recent".
- Message style is not independent of the label. The commits that carry the trailer are the ones
  an agent wrote, message included; long subjects and bodies are what agent commits look like.
  The 0.69 drift on agh (human agent-tooling repos) shows it partly tracks tooling-project norms.
- Day-of-week and hour-of-day rhythm carry nothing (CI spans 0.5).
- Agent config files (CLAUDE.md, AGENTS.md, ...) are present in 0% of human, 63-75% of hybrid and
  71-80% of AI repos; a direct marker, not used in the model.
- n is 56 held-out repos; the 0.999 is an upper bound on a label-adjacent signal, not a detector.
  Not combined with the code-style model, and not added to the shipped CLI.
