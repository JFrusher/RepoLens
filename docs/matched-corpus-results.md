# Matched corpus: results and retraining

Follow-up to [real-corpus-results.md](real-corpus-results.md), which found chance-level
performance on a small unmatched corpus.

## Corpus

`corpus/repos_matched.csv`: 177 repos, 59 per class, 16,738 source files. Built from GitHub search
candidates, each screened from a blobless clone (commit-trailer share, commit count, newest commit,
source-file count). Repos were sampled **within strata of language x size**
(python, typescript, javascript, go, rust; 15-40, 40-120, 120-400 source files), at most 4 per
class per stratum, so every class has the same language and size mix.

- `human`: no AI trailer in any commit, at least 30 commits, newest commit before 2022-12.
- `hybrid`: 2-50% of commits carry an AI trailer, at least 30 commits.
- `ai_generated`: at least 50% of commits carry an AI trailer, at least 30 commits.

Matching removes language and size as explanations. **It does not remove era**: human repos are all
pre-2022 and AI repos are all 2025+. Style drift over those years is confounded with authorship
and cannot be separated with this data.

## What matching changed

Per-feature ROC-AUC, human vs AI (above 0.5 = higher in AI repos):

| feature | unmatched (35 repos) | matched (118 repos) |
|---|---|---|
| p_comment | 0.22 | 0.70 |
| guard_to_logic | 0.58 | 0.68 |
| p_guard | 0.58 | 0.67 |
| halstead_cv | 0.64 | 0.65 |
| naming_entropy | 0.49 | 0.64 |
| error_uniformity | 0.46 | 0.62 |
| glue_prevalence | 0.56 | 0.61 |
| p_logic | 0.45 | 0.35 |
| p_boilerplate | 0.72 | 0.46 |
| p_import | 0.66 | 0.44 |

The comment signal was not "backwards" in general; it was inverted by comparing documentation-heavy
older libraries against application code. Once language and size are matched, the directions agree
with the original design (AI code: more comments, more guards, more uniform error handling).
The strong boilerplate and import signals of the unmatched corpus vanish, which supports reading
them as language/project-type artefacts.

Effects are moderate (single-feature AUC 0.6-0.7) and vary by language (Rust is weakest).

## The model was throwing signal away

The classifier read only the four NMF archetype weights. The archetype matrix is anchored on a
hand-set prior, so the bottleneck discarded information. Diagnostic on the same repo-grouped
folds (5-fold, file-level):

| classifier | macro ROC-AUC |
|---|---|
| RepoLens as before (archetype weights only) | 0.573 |
| logistic regression on the 16 raw features | 0.653 |
| gradient boosting on the 16 raw features | 0.691 |

The classifier input is now the archetype weights **plus** the normalised features (archetypes stay
for interpretation and the residual). Model version 2.

## Result

Repo-grouped 5-fold CV, matched corpus, `python3 -m repolens_eval cv`:

| metric | before (archetype only) | after |
|---|---|---|
| macro ROC-AUC | 0.573 | **0.638** (95% repo-bootstrap CI 0.60-0.68) |
| ROC-AUC human / AI / hybrid | 0.63 / 0.55 / 0.54 | 0.72 / 0.62 / 0.58 |
| macro PR-AUC | | 0.45 |
| ECE | 0.025 | 0.017 |
| accuracy (3-way, chance 0.33) | 0.38 | 0.45 |

This document describes the style-only (16-feature) model, which has been superseded by
`models/matched-v2.json` (18 inputs, adds two git signals); see `docs/analysis-results.md`.

## What this does and does not show

- There is a real but modest file-level signal that survives matching on language and size.
  It is not a detector: 0.64 AUC is far from useful for individual files, and hybrid (label =
  "some commits carry a trailer") is barely above chance.
- Era is confounded (above). A formatter-era or style-guide change would look the same.
- AI labels come from trailers, so they cover disclosed agentic coding only. Repos that
  strip or never add trailers are absent from the AI class.
- Not run: leave-one-language-out on this corpus, per-function scoring, and a held-out test set
  that was never used while choosing features. The univariate table above was computed on the
  same corpus used for CV, so treat the CV number as slightly optimistic.
