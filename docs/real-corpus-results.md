# First results on real repositories

> Superseded by [matched-corpus-results.md](matched-corpus-results.md): the comment-signal
> inversion below was a language/project-type confound.

Corpus: `corpus/repos.csv`, built with `python3 -m repolens_eval corpus` (labels verified from
commit trailers). 34 analysable repos: 19 human (archived, last commit before 2022-12),
5 hybrid (2-30% of commits carry an AI trailer), 10 AI-generated (55-100% of commits). Python,
JS/TS, Go and Rust; 4,863 files. Pull date: 2026-12.

## Result: the current model does not work on real code

Repo-grouped 4-fold CV on the real corpus (`python3 -m repolens_eval cv`):

| metric | value |
|---|---|
| macro ROC-AUC | 0.47 (95% repo-bootstrap CI 0.40-0.59) |
| ROC-AUC human / AI / hybrid | 0.56 / 0.44 / 0.41 |
| accuracy | 0.27 |

That is chance. The 0.93-0.95 on the synthetic corpus measured how well the model recognises
*my own generator's templates*, not authorship.

## Why, per feature

Per-feature ROC-AUC, human vs AI-generated (`python3 -m repolens_eval univariate`). 0.5 = no
signal; above 0.5 = higher in AI repos.

| feature | all | python | js/ts |
|---|---|---|---|
| p_boilerplate | 0.72 | 0.82 | 0.78 |
| p_import | 0.66 | 0.75 | 0.95 |
| halstead_cv | 0.64 | 0.54 | 0.73 |
| guard_to_logic | 0.58 | 0.68 | 0.62 |
| glue_prevalence | 0.56 | 0.66 | 0.48 |
| clone_fraction | 0.43 | 0.42 | 0.47 |
| **p_comment** | **0.22** | **0.21** | **0.34** |
| p_logic | 0.45 | 0.31 | 0.28 |

- The prior assumed AI code is comment-heavy. In this corpus the **human** repos are more
  commented (AUC 0.22 means human is higher). Pre-2022 library code is documentation-heavy; the
  trailer-labelled AI repos are mostly application code.
- Guard and glue signals point the assumed way but weakly (0.56-0.68).
- The strongest signals (boilerplate, imports) are likely confounded with language, framework and
  project type: AI repos are mostly TypeScript apps, human repos are mostly older libraries.
  `p_import` at 0.95 on JS/TS is not evidence about AI.

## What this does and does not show

- Not shown: that AI code cannot be detected. Trailer-labelled repos are agentic code that
  has usually been reviewed, and 10 AI repos is a small sample.
- Shown: the hand-set prior and its synthetic validation do not transfer. Next steps are a larger,
  era- and type-matched corpus, retraining on it, and re-checking each feature's direction before
  trusting any of them. I did not tune features against this corpus.
